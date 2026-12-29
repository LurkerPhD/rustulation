//! Agent-friendly failure diagnostic probe & executable `next_tools` recovery engine.
//!
//! When an MCP tool call (especially `solve`) fails, `diagnose_tool_failure` runs a
//! strictly **read-only**, **time-bounded** diagnostic probe ("试算") without mutating
//! the active `ControlSession` snapshot tree. It attaches an `AgentRecovery` payload
//! (`root_cause`, `summary`, `probe_elapsed_ms`, `probe_evidence`, and priority-ranked
//! executable `next_tools`) to the MCP error's `structuredContent` so an external AI
//! Agent can inspect *why* the failure happened and recover in a single follow-up tool call.

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use control::{
    ConstraintMethod, ControlSession, EntitySelector, LinearSolverChoice, ModelMutation,
    PrecondChoice, SubcaseSolveConfig,
};
use kernel::data_plane::MatrixStorage;
use kernel::session::{Budget, CancellationToken};
use kernel::telemetry::{DiagnosticError, ErrorCode};
use kits::variational::{AnalysisSequence, CaseIR, ConstraintRowKind, DofKind, SolutionType};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

/// Maximum DOF scale for running an in-memory read-only trial re-solve during failure diagnosis.
/// Metadata/preflight/BC-coverage probes still run at any model scale in O(nodes + BCs).
const MAX_TRIAL_SOLVE_DOFS: usize = 10_000;

/// Strict cooperative wall-clock cap (ms) for any single read-only diagnostic trial solve.
const TRIAL_SOLVE_WALL_MS: u64 = 250;

/// A ready-to-execute MCP `tools/call` suggestion returned to the Agent on failure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NextToolHint {
    pub priority: u8,
    pub tool: String,
    pub arguments: Value,
    pub reason: String,
    pub verified_by_trial: bool,
}

/// Structured diagnostic & recovery payload attached to failed MCP tool responses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AgentRecovery {
    pub root_cause: String,
    pub summary: String,
    pub probe_elapsed_ms: f64,
    pub probe_evidence: Value,
    pub next_tools: Vec<NextToolHint>,
}

/// Runs a strictly read-only, budget-bounded diagnostic probe for a failed MCP tool call.
pub fn diagnose_tool_failure(
    tool_name: &str,
    args: &Map<String, Value>,
    diag: &DiagnosticError,
    session: Option<&ControlSession>,
    active_sessions: &[String],
) -> Option<AgentRecovery> {
    if args.get("auto_diagnose").and_then(Value::as_bool) == Some(false) {
        return None;
    }

    let t0 = Instant::now();
    let code = diag.code.as_str();
    let msg_lower = diag.message.to_ascii_lowercase();
    let sid = args
        .get("session_id")
        .and_then(Value::as_str)
        .map(str::to_string);

    // 1. Session not found -> point agent to active sessions or `load_deck`
    if code == "SESSION_NOT_FOUND" {
        let mut next_tools = Vec::new();
        if let Some(first_active) = active_sessions.first() {
            next_tools.push(NextToolHint {
                priority: 1,
                tool: "catalog".to_string(),
                arguments: json!({ "session_id": first_active }),
                reason: format!(
                    "Inspect active session '{first_active}' instead of missing session_id."
                ),
                verified_by_trial: false,
            });
        }
        next_tools.push(NextToolHint {
            priority: (next_tools.len() + 1) as u8,
            tool: "load_deck".to_string(),
            arguments: json!({
                "preset": "uniaxial_quad4",
                "session_id": sid.unwrap_or_else(|| "session_1".to_string())
            }),
            reason: "Load a deck or preset into a new ControlSession before solving.".to_string(),
            verified_by_trial: false,
        });
        return Some(AgentRecovery {
            root_cause: "session_not_found".to_string(),
            summary: format!(
                "Requested session does not exist. {} active session(s) are currently resident.",
                active_sessions.len()
            ),
            probe_elapsed_ms: elapsed_ms(t0),
            probe_evidence: json!({ "active_sessions": active_sessions }),
            next_tools,
        });
    }

    // 2. SQLite store not attached
    if code == "SQLITE_NOT_ATTACHED" {
        return Some(AgentRecovery {
            root_cause: "sqlite_not_attached".to_string(),
            summary: "Session history queries require attaching a SQLite store via `load_deck`."
                .to_string(),
            probe_elapsed_ms: elapsed_ms(t0),
            probe_evidence: json!({ "session_id": sid }),
            next_tools: vec![NextToolHint {
                priority: 1,
                tool: "load_deck".to_string(),
                arguments: json!({
                    "preset": "uniaxial_quad4",
                    "session_id": format!("{}_sqlite", sid.as_deref().unwrap_or("session")),
                    "sqlite_path": "session_history.sqlite"
                }),
                reason: "Create a session with `sqlite_path` enabled for persistent history & FTS5 search."
                    .to_string(),
                verified_by_trial: false,
            }],
        });
    }

    let Some(sess) = session else {
        return None;
    };
    let sid_str = sid.as_deref().unwrap_or_else(|| sess.session_id());

    // 3. Solve-specific probes (the highest-value engineering failures)
    if tool_name == "solve" {
        if msg_lower.contains("positivesemidefinite") {
            return Some(probe_singular_or_indefinite(sess, sid_str, t0));
        }

        if code == ErrorCode::CAPABILITY_MISMATCH
            || code == "UNKNOWN_RECIPE"
            || (code != ErrorCode::NUMERICAL_FAILURE && msg_lower.contains("incompatible"))
        {
            return Some(probe_capability_mismatch(sess, sid_str, t0));
        }

        if code == ErrorCode::BUDGET_EXHAUSTED
            || msg_lower.contains("budget")
            || msg_lower.contains("timeout")
            || msg_lower.contains("memory limit")
        {
            return Some(probe_budget_exhausted(sess, sid_str, t0));
        }

        let is_sol106 = args.get("sol").and_then(Value::as_u64) == Some(106)
            || sess
                .current_case()
                .ok()
                .is_some_and(|c| c.sol_type == SolutionType::NonlinearStatic106);

        if is_sol106
            && (code == ErrorCode::NUMERICAL_FAILURE
                || msg_lower.contains("newton")
                || msg_lower.contains("cutback")
                || msg_lower.contains("converg"))
        {
            return Some(probe_sol106_divergence(sess, sid_str, args, t0));
        }

        let is_iter_nonconv = msg_lower.contains("did not converge")
            || msg_lower.contains("max_iters")
            || msg_lower.contains("iterations")
            || msg_lower.contains("pcg")
            || msg_lower.contains("gmres")
            || msg_lower.contains("minres");

        if is_iter_nonconv {
            return Some(probe_iterative_nonconvergence(sess, sid_str, t0));
        }

        if code == ErrorCode::NUMERICAL_FAILURE
            || msg_lower.contains("singular")
            || msg_lower.contains("cholesky")
            || msg_lower.contains("not positive definite")
            || msg_lower.contains("pivot")
            || msg_lower.contains("factor")
        {
            return Some(probe_singular_or_indefinite(sess, sid_str, t0));
        }
    }

    // 4. Generic fallback for any session-scoped error -> suggest preflight / catalog
    Some(AgentRecovery {
        root_cause: diag.code.as_str().to_ascii_lowercase(),
        summary: format!(
            "Tool '{tool_name}' failed with [{}]. Inspect `preflight` or `catalog` before retrying.",
            diag.code
        ),
        probe_elapsed_ms: elapsed_ms(t0),
        probe_evidence: json!({
            "failed_tool": tool_name,
            "error_code": diag.code.as_str(),
        }),
        next_tools: vec![
            NextToolHint {
                priority: 1,
                tool: "preflight".to_string(),
                arguments: json!({ "session_id": sid_str }),
                reason: "Inspect model scale, warnings, and validator-certified solver recipes."
                    .to_string(),
                verified_by_trial: false,
            },
            NextToolHint {
                priority: 2,
                tool: "catalog".to_string(),
                arguments: json!({ "session_id": sid_str }),
                reason: "Verify exact material, load, region, and constraint identifiers."
                    .to_string(),
                verified_by_trial: false,
            },
        ],
    })
}

/// Probe A: Incompatible solver/constraint/preconditioner combination.
fn probe_capability_mismatch(
    session: &ControlSession,
    sid: &str,
    t0: Instant,
) -> AgentRecovery {
    let pf = session.preflight().ok();
    let mut next_tools = Vec::new();
    let mut trial_ok = false;
    let mut trial_bwe: Option<f64> = None;
    let mut trial_recipe_id: Option<String> = None;

    if let Some(ref report) = pf {
        let rec = &report.recommended_recipe;
        trial_recipe_id = Some(rec.recipe_id.clone());
        if report.summary.num_dofs <= MAX_TRIAL_SOLVE_DOFS {
            if let Ok(case) = session.current_case() {
                if let Some(bwe) = run_trial_sol101(case, rec.config.clone()) {
                    trial_ok = true;
                    trial_bwe = Some(bwe);
                }
            }
        }
        next_tools.push(NextToolHint {
            priority: 1,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "recipe_id": rec.recipe_id,
            }),
            reason: if trial_ok {
                format!(
                    "Read-only trial solve verified certified recipe '{}' converges (backward_error={:.2e}).",
                    rec.recipe_id,
                    trial_bwe.unwrap_or(0.0)
                )
            } else {
                format!(
                    "Use validator-certified preflight recipe '{}': {}",
                    rec.recipe_id, rec.rationale
                )
            },
            verified_by_trial: trial_ok,
        });
    }

    next_tools.push(NextToolHint {
        priority: (next_tools.len() + 1) as u8,
        tool: "solve".to_string(),
        arguments: json!({
            "session_id": sid,
            "solver": "auto",
        }),
        reason: "Delegate backend selection to O(nnz) adaptive `solver.auto` with automatic fallback."
            .to_string(),
        verified_by_trial: false,
    });

    AgentRecovery {
        root_cause: "incompatible_solver_or_constraint_recipe".to_string(),
        summary: if trial_ok {
            format!(
                "Requested solver/constraint combination is incompatible. Trial probe verified recipe '{}' succeeds.",
                trial_recipe_id.as_deref().unwrap_or("recommended")
            )
        } else {
            "Requested solver/constraint combination failed capability validation. Switch to a preflight-certified recipe or `solver=\"auto\"`."
                .to_string()
        },
        probe_elapsed_ms: elapsed_ms(t0),
        probe_evidence: json!({
            "recommended_recipe_id": trial_recipe_id,
            "compatible_recipe_count": pf.as_ref().map(|p| p.compatible_recipes.len()),
            "trial_solve_verified": trial_ok,
            "trial_backward_error": trial_bwe,
        }),
        next_tools,
    }
}

/// Probe B: Singular / underconstrained stiffness OR non-SPD Cholesky failure.
fn probe_singular_or_indefinite(
    session: &ControlSession,
    sid: &str,
    t0: Instant,
) -> AgentRecovery {
    let Ok(case) = session.current_case() else {
        return AgentRecovery {
            root_cause: "numerical_failure".to_string(),
            summary: "Linear solve failed numerically; inspect model via `preflight`.".to_string(),
            probe_elapsed_ms: elapsed_ms(t0),
            probe_evidence: json!({}),
            next_tools: vec![NextToolHint {
                priority: 1,
                tool: "preflight".to_string(),
                arguments: json!({ "session_id": sid }),
                reason: "Inspect model DOFs and warnings.".to_string(),
                verified_by_trial: false,
            }],
        };
    };

    let (active_cset_id, dof_counts, is_3d) = inspect_support_coverage(case);
    let required_trans: Vec<DofKind> = if is_3d {
        vec![DofKind::Tx, DofKind::Ty, DofKind::Tz]
    } else {
        vec![DofKind::Tx, DofKind::Ty]
    };
    let missing_trans: Vec<DofKind> = required_trans
        .iter()
        .copied()
        .filter(|d| dof_counts.get(d).copied().unwrap_or(0) == 0)
        .collect();

    let num_dofs_est = session
        .preflight()
        .map(|p| p.summary.num_dofs)
        .unwrap_or(case.mesh.coords.len() * if is_3d { 3 } else { 2 });

    // Case B1: Missing rigid-body translational support(s) -> propose & trial-verify `update_bc`!
    if !missing_trans.is_empty() {
        let (candidate_group, candidate_ext_nodes) = pick_candidate_support_target(case);
        let mut trial_ok = false;
        let mut trial_bwe: Option<f64> = None;

        let target_cset_id = active_cset_id
            .or_else(|| case.constraint_sets.keys().next().copied());

        if let Some(cset_raw) = target_cset_id {
            let mutation = ModelMutation::UpdateBc {
                target: EntitySelector::InternalId(u64::from(cset_raw)),
                node_group: candidate_group
                    .as_ref()
                    .map(|g| EntitySelector::Name(g.clone())),
                external_node_ids: if candidate_group.is_none() {
                    Some(candidate_ext_nodes.clone())
                } else {
                    None
                },
                dofs: missing_trans.clone(),
                value: 0.0,
                replace_existing: false,
            };

            if num_dofs_est <= MAX_TRIAL_SOLVE_DOFS {
                if let Some(bwe) = run_trial_mutation_and_sol101(case, &mutation) {
                    trial_ok = true;
                    trial_bwe = Some(bwe);
                }
            }

            let target_desc = candidate_group
                .as_deref()
                .map(|g| format!("region '{g}'"))
                .unwrap_or_else(|| format!("min-X boundary nodes ({} nodes)", candidate_ext_nodes.len()));
            let mut next_tools = vec![
                NextToolHint {
                    priority: 1,
                    tool: "apply_mutation".to_string(),
                    arguments: json!({
                        "session_id": sid,
                        "mutation": mutation,
                        "message": format!("Constrain missing rigid-body DOFs {:?} on {}", missing_trans, target_desc),
                    }),
                    reason: if trial_ok {
                        format!(
                            "Read-only trial solve verified that constraining {:?} on {} removes the rigid-body singularity (backward_error={:.2e}).",
                            missing_trans,
                            target_desc,
                            trial_bwe.unwrap_or(0.0)
                        )
                    } else {
                        format!(
                            "Constrain missing translational DOF(s) {:?} on {} to eliminate rigid-body motion.",
                            missing_trans, target_desc
                        )
                    },
                    verified_by_trial: trial_ok,
                },
                NextToolHint {
                    priority: 2,
                    tool: "solve".to_string(),
                    arguments: json!({
                        "session_id": sid,
                        "solver": "auto",
                    }),
                    reason: "Re-solve with `solver=\"auto\"` after committing the boundary condition fix."
                        .to_string(),
                    verified_by_trial: false,
                },
            ];
            if !trial_ok {
                next_tools.push(NextToolHint {
                    priority: 3,
                    tool: "solve".to_string(),
                    arguments: json!({
                        "session_id": sid,
                        "solver": "faer_lu",
                        "enable_auto_spc": true,
                    }),
                    reason: "Alternatively enable AutoSPC with general LU factorization to diagnose unconstrained DOFs."
                        .to_string(),
                    verified_by_trial: false,
                });
            }

            return AgentRecovery {
                root_cause: "underconstrained_rigid_body_mode".to_string(),
                summary: format!(
                    "Stiffness matrix is singular: 0 supports found on {:?}. {}",
                    missing_trans,
                    if trial_ok {
                        format!(
                            "Trial probe verified pinning {:?} on {} restores convergence (backward_error={:.2e}).",
                            missing_trans,
                            target_desc,
                            trial_bwe.unwrap_or(0.0)
                        )
                    } else {
                        format!("Apply boundary conditions on {:?} before re-solving.", missing_trans)
                    }
                ),
                probe_elapsed_ms: elapsed_ms(t0),
                probe_evidence: json!({
                    "is_3d": is_3d,
                    "dof_support_counts": dof_counts_json(&dof_counts),
                    "missing_rigid_body_dofs": missing_trans,
                    "candidate_support_region": candidate_group,
                    "candidate_boundary_node_count": candidate_ext_nodes.len(),
                    "trial_solve_verified": trial_ok,
                    "trial_backward_error": trial_bwe,
                }),
                next_tools,
            };
        }
    }

    // Case B2: Supports exist, yet factorization failed (indefinite / saddle-point / singular internal DOF)
    let mut lu_ok = false;
    let mut lu_bwe: Option<f64> = None;
    let mut autospc_ok = false;
    let mut autospc_bwe: Option<f64> = None;

    if num_dofs_est <= MAX_TRIAL_SOLVE_DOFS {
        let lu_cfg = SubcaseSolveConfig {
            solver: LinearSolverChoice::FaerLu,
            storage: MatrixStorage::General,
            ..SubcaseSolveConfig::default()
        };
        if let Some(bwe) = run_trial_sol101(case, lu_cfg) {
            lu_ok = true;
            lu_bwe = Some(bwe);
        }

        let autospc_cfg = SubcaseSolveConfig {
            solver: LinearSolverChoice::FaerLu,
            storage: MatrixStorage::General,
            enable_auto_spc: true,
            ..SubcaseSolveConfig::default()
        };
        if !lu_ok {
            if let Some(bwe) = run_trial_sol101(case, autospc_cfg) {
                autospc_ok = true;
                autospc_bwe = Some(bwe);
            }
        }
    }

    let mut next_tools = Vec::new();
    if lu_ok {
        next_tools.push(NextToolHint {
            priority: 1,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "solver": "faer_lu",
            }),
            reason: format!(
                "Read-only trial probe verified general LU factorization solves this non-SPD/indefinite system (backward_error={:.2e}).",
                lu_bwe.unwrap_or(0.0)
            ),
            verified_by_trial: true,
        });
    } else if autospc_ok {
        next_tools.push(NextToolHint {
            priority: 1,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "solver": "faer_lu",
                "enable_auto_spc": true,
            }),
            reason: format!(
                "Read-only trial probe verified AutoSPC + LU eliminates the singular DOF and converges (backward_error={:.2e}).",
                autospc_bwe.unwrap_or(0.0)
            ),
            verified_by_trial: true,
        });
    } else {
        next_tools.push(NextToolHint {
            priority: 1,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "solver": "auto",
            }),
            reason: "Retry with adaptive `solver=\"auto\"` (automatic Cholesky -> LU fallback)."
                .to_string(),
            verified_by_trial: false,
        });
        next_tools.push(NextToolHint {
            priority: 2,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "solver": "faer_lu",
                "enable_auto_spc": true,
            }),
            reason: "Enable AutoSPC with general LU to stabilize singular rotational/drilling DOFs."
                .to_string(),
            verified_by_trial: false,
        });
    }

    AgentRecovery {
        root_cause: if lu_ok {
            "indefinite_or_non_spd_stiffness".to_string()
        } else {
            "singular_stiffness_matrix".to_string()
        },
        summary: if lu_ok {
            format!(
                "Cholesky/SPD solve failed despite existing supports. Trial probe verified `faer_lu` succeeds (backward_error={:.2e}).",
                lu_bwe.unwrap_or(0.0)
            )
        } else if autospc_ok {
            format!(
                "Local singular DOF detected. Trial probe verified `enable_auto_spc=true` + `faer_lu` converges (backward_error={:.2e}).",
                autospc_bwe.unwrap_or(0.0)
            )
        } else {
            "Matrix factorization failed. Inspect supports/mechanisms or retry with AutoSPC + LU."
                .to_string()
        },
        probe_elapsed_ms: elapsed_ms(t0),
        probe_evidence: json!({
            "dof_support_counts": dof_counts_json(&dof_counts),
            "trial_lu_verified": lu_ok,
            "trial_lu_backward_error": lu_bwe,
            "trial_autospc_verified": autospc_ok,
            "trial_autospc_backward_error": autospc_bwe,
        }),
        next_tools,
    }
}

/// Probe C: Iterative solver did not converge within `max_iters`.
fn probe_iterative_nonconvergence(
    session: &ControlSession,
    sid: &str,
    t0: Instant,
) -> AgentRecovery {
    let pf = session.preflight().ok();
    let num_dofs = pf.as_ref().map(|p| p.summary.num_dofs).unwrap_or(usize::MAX);

    let mut amg_ok = false;
    let mut amg_bwe: Option<f64> = None;
    let mut direct_ok = false;
    let mut direct_bwe: Option<f64> = None;

    if num_dofs <= MAX_TRIAL_SOLVE_DOFS {
        if let Ok(case) = session.current_case() {
            let amg_cfg = SubcaseSolveConfig {
                constraint_method: ConstraintMethod::Elimination,
                solver: LinearSolverChoice::Pcg {
                    tol: 1e-10,
                    max_iters: 500,
                    precond: PrecondChoice::Amg,
                },
                storage: MatrixStorage::SymmetricLower,
                ..SubcaseSolveConfig::default()
            };
            if let Some(bwe) = run_trial_sol101(case, amg_cfg) {
                amg_ok = true;
                amg_bwe = Some(bwe);
            }

            let direct_cfg = SubcaseSolveConfig {
                constraint_method: ConstraintMethod::Elimination,
                solver: LinearSolverChoice::FaerLlt,
                storage: MatrixStorage::SymmetricLower,
                ..SubcaseSolveConfig::default()
            };
            if let Some(bwe) = run_trial_sol101(case, direct_cfg) {
                direct_ok = true;
                direct_bwe = Some(bwe);
            }
        }
    }

    let mut next_tools = Vec::new();
    if amg_ok {
        next_tools.push(NextToolHint {
            priority: 1,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "solver": "pcg",
                "precond": "amg",
                "tol": 1e-10,
                "max_iters": 500,
            }),
            reason: format!(
                "Read-only trial probe verified upgrading preconditioner to SA-AMG (`precond=\"amg\"`) converges cleanly (backward_error={:.2e}).",
                amg_bwe.unwrap_or(0.0)
            ),
            verified_by_trial: true,
        });
    }
    if direct_ok {
        next_tools.push(NextToolHint {
            priority: (next_tools.len() + 1) as u8,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "solver": "faer_llt",
            }),
            reason: format!(
                "Read-only trial probe verified direct Cholesky (`faer_llt`) converges in one shot (backward_error={:.2e}).",
                direct_bwe.unwrap_or(0.0)
            ),
            verified_by_trial: true,
        });
    }
    if next_tools.is_empty() {
        next_tools.push(NextToolHint {
            priority: 1,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "solver": "pcg",
                "precond": "amg",
                "max_iters": 1000,
            }),
            reason: "Upgrade preconditioner to algebraic multigrid (`precond=\"amg\"`) and increase `max_iters`."
                .to_string(),
            verified_by_trial: false,
        });
        next_tools.push(NextToolHint {
            priority: 2,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "solver": "auto",
            }),
            reason: "Let `solver=\"auto\"` choose a direct or preconditioned backend automatically."
                .to_string(),
            verified_by_trial: false,
        });
    }

    AgentRecovery {
        root_cause: "iterative_solver_nonconvergence".to_string(),
        summary: if amg_ok {
            format!(
                "Iterative solve failed to converge with current settings. Trial probe verified `pcg` + `precond=\"amg\"` converges (backward_error={:.2e}).",
                amg_bwe.unwrap_or(0.0)
            )
        } else if direct_ok {
            format!(
                "Iterative solve failed to converge. Trial probe verified direct `faer_llt` succeeds (backward_error={:.2e}).",
                direct_bwe.unwrap_or(0.0)
            )
        } else {
            "Iterative solver exceeded iteration limit; switch to `precond=\"amg\"` or direct solver."
                .to_string()
        },
        probe_elapsed_ms: elapsed_ms(t0),
        probe_evidence: json!({
            "num_dofs": num_dofs,
            "trial_amg_verified": amg_ok,
            "trial_amg_backward_error": amg_bwe,
            "trial_direct_verified": direct_ok,
            "trial_direct_backward_error": direct_bwe,
        }),
        next_tools,
    }
}

/// Probe D: SOL 106 nonlinear Newton divergence or cutback exhaustion.
fn probe_sol106_divergence(
    session: &ControlSession,
    sid: &str,
    args: &Map<String, Value>,
    t0: Instant,
) -> AgentRecovery {
    let prev_step = args
        .get("initial_step_size")
        .and_then(Value::as_f64)
        .unwrap_or(0.5);
    let suggested_step = (prev_step * 0.25).clamp(0.02, 0.25);
    let load_name = session
        .catalog()
        .ok()
        .and_then(|c| c.loads.first().map(|l| l.name.clone()));

    let mut next_tools = vec![NextToolHint {
        priority: 1,
        tool: "solve".to_string(),
        arguments: json!({
            "session_id": sid,
            "sol": 106,
            "line_search": true,
            "initial_step_size": suggested_step,
            "min_step_size": 1e-4,
            "max_cutbacks": 12,
            "method": "full_newton",
        }),
        reason: "Enable backtracking line search, reduce initial load increment, and allow adaptive cutbacks."
            .to_string(),
        verified_by_trial: false,
    }];

    if let Some(lname) = load_name {
        next_tools.push(NextToolHint {
            priority: 2,
            tool: "apply_mutation".to_string(),
            arguments: json!({
                "session_id": sid,
                "mutation": {
                    "op": "scale_load",
                    "target": { "by": "name", "value": lname },
                    "factor": 0.5
                },
                "message": "Diagnostic load reduction (0.5x) to bound collapse load"
            }),
            reason: "Halve applied load to check whether the structure exceeded its physical limit load."
                .to_string(),
            verified_by_trial: false,
        });
    }

    AgentRecovery {
        root_cause: "nonlinear_newton_divergence".to_string(),
        summary: "Nonlinear SOL 106 failed to converge. Retry with line search + smaller increments, or scale load down to probe limit load."
            .to_string(),
        probe_elapsed_ms: elapsed_ms(t0),
        probe_evidence: json!({
            "previous_initial_step_size": prev_step,
            "suggested_initial_step_size": suggested_step,
            "current_snapshot_id": session.current_snapshot_id().0,
        }),
        next_tools,
    }
}

/// Probe E: Memory or wall-clock budget exhausted -> switch to lowest-memory iterative recipe.
fn probe_budget_exhausted(
    session: &ControlSession,
    sid: &str,
    t0: Instant,
) -> AgentRecovery {
    let pf = session.preflight().ok();
    let iter_recipe = pf.as_ref().and_then(|p| {
        p.compatible_recipes
            .iter()
            .find(|r| matches!(r.precond, Some(PrecondChoice::Amg)))
            .or_else(|| {
                p.compatible_recipes.iter().find(|r| {
                    matches!(
                        r.solver,
                        LinearSolverChoice::Pcg { .. } | LinearSolverChoice::Gmres { .. }
                    )
                })
            })
            .map(|r| r.recipe_id.clone())
    });

    let mut next_tools = Vec::new();
    if let Some(ref rid) = iter_recipe {
        next_tools.push(NextToolHint {
            priority: 1,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "recipe_id": rid,
            }),
            reason: format!(
                "Switch to low-memory iterative preflight recipe '{rid}' to avoid direct-factor fill-in."
            ),
            verified_by_trial: false,
        });
    } else {
        next_tools.push(NextToolHint {
            priority: 1,
            tool: "solve".to_string(),
            arguments: json!({
                "session_id": sid,
                "solver": "pcg",
                "precond": "amg",
            }),
            reason: "Switch to matrix-light PCG + SA-AMG preconditioner to stay within memory budget."
                .to_string(),
            verified_by_trial: false,
        });
    }

    AgentRecovery {
        root_cause: "budget_exhausted".to_string(),
        summary: "Solve exceeded configured memory or wall-clock budget; use a low-memory iterative recipe."
            .to_string(),
        probe_elapsed_ms: elapsed_ms(t0),
        probe_evidence: json!({
            "recommended_low_mem_recipe": iter_recipe,
            "memory_estimate": pf.as_ref().map(|p| &p.memory_estimate),
        }),
        next_tools,
    }
}

// ============================================================================
// Strictly Read-Only Trial Helpers (never touch active session!)
// ============================================================================

fn trial_budget() -> Budget {
    Budget {
        max_threads: 2,
        max_wall_ms: Some(TRIAL_SOLVE_WALL_MS),
        ..Budget::default()
    }
}

fn run_trial_sol101(case: &CaseIR, cfg: SubcaseSolveConfig) -> Option<f64> {
    let mut trial_sess = ControlSession::new(case.clone())
        .ok()?
        .with_budget(trial_budget());
    let cancel = CancellationToken::with_budget(trial_sess.budget());
    let mut overrides = BTreeMap::new();
    match &case.analysis {
        AnalysisSequence::IndependentCases(lcs) => {
            for lc in lcs {
                overrides.insert(lc.id, cfg.clone());
            }
        }
        AnalysisSequence::SequentialSteps(steps) => {
            for st in steps {
                overrides.insert(st.id, cfg.clone());
            }
        }
    }
    let res = trial_sess
        .solve_sol101_with_configs(None, Some(&overrides), Some(&cancel))
        .ok()?;
    let bwe = res
        .first_subcase()
        .map(|sc| sc.backward_error)
        .unwrap_or(0.0);
    (bwe.is_finite() && bwe < 1e-6).then_some(bwe)
}

fn run_trial_mutation_and_sol101(case: &CaseIR, mutation: &ModelMutation) -> Option<f64> {
    let mut trial_sess = ControlSession::new(case.clone())
        .ok()?
        .with_budget(trial_budget());
    trial_sess
        .apply_mutation(mutation.clone(), "read-only diagnostic probe")
        .ok()?;
    let cancel = CancellationToken::with_budget(trial_sess.budget());
    let res = trial_sess
        .solve_sol101_with_configs(None, None, Some(&cancel))
        .ok()?;
    let bwe = res
        .first_subcase()
        .map(|sc| sc.backward_error)
        .unwrap_or(0.0);
    (bwe.is_finite() && bwe < 1e-6).then_some(bwe)
}

fn inspect_support_coverage(
    case: &CaseIR,
) -> (Option<u32>, BTreeMap<DofKind, usize>, bool) {
    let mut counts: BTreeMap<DofKind, usize> = BTreeMap::new();
    let active_cid = match &case.analysis {
        AnalysisSequence::IndependentCases(lcs) => lcs.first().and_then(|lc| lc.constraint_set_id),
        AnalysisSequence::SequentialSteps(steps) => {
            steps.first().and_then(|st| st.constraint_set_id)
        }
    };

    if let Some(cid) = active_cid {
        if let Some(cset) = case.constraint_sets.get(&cid) {
            for row in &cset.rows {
                if row.kind == ConstraintRowKind::Support {
                    for term in &row.terms {
                        *counts.entry(term.dof).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    // Infer 3D vs 2D from Z-coordinate span
    let (mut z_min, mut z_max) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in &case.mesh.coords {
        z_min = z_min.min(p[2]);
        z_max = z_max.max(p[2]);
    }
    let is_3d = (z_max - z_min).abs() > 1e-9;
    (active_cid, counts, is_3d)
}

fn pick_candidate_support_target(case: &CaseIR) -> (Option<String>, Vec<i64>) {
    // Prefer a semantically named boundary node group if present
    let keywords = ["left", "fix", "support", "clamp", "base", "wall", "bc"];
    for kw in keywords {
        if let Some(grp) = case
            .mesh
            .groups
            .iter()
            .find(|grp| !grp.nodes.is_empty() && grp.name.to_ascii_lowercase().contains(kw))
        {
            let ext: Vec<i64> = grp
                .nodes
                .iter()
                .filter_map(|nid| case.mesh.external_ids.node_int_to_ext.get(nid.0).copied())
                .collect();
            return (Some(grp.name.clone()), ext);
        }
    }

    // Fallback: nodes on the minimum-X boundary plane
    let x_min = case
        .mesh
        .coords
        .iter()
        .map(|p| p[0])
        .fold(f64::INFINITY, f64::min);
    let x_max = case
        .mesh
        .coords
        .iter()
        .map(|p| p[0])
        .fold(f64::NEG_INFINITY, f64::max);
    let tol = ((x_max - x_min).abs() * 1e-6).max(1e-9);
    let mut ext_ids = BTreeSet::new();
    for (idx, p) in case.mesh.coords.iter().enumerate() {
        if (p[0] - x_min).abs() <= tol {
            let ext = case
                .mesh
                .external_ids
                .node_int_to_ext
                .get(idx)
                .copied()
                .unwrap_or((idx + 1) as i64);
            ext_ids.insert(ext);
        }
    }
    (None, ext_ids.into_iter().collect())
}

fn dof_counts_json(counts: &BTreeMap<DofKind, usize>) -> Value {
    let mut map = Map::new();
    for (k, v) in counts {
        map.insert(format!("{k:?}"), json!(v));
    }
    Value::Object(map)
}

fn elapsed_ms(t0: Instant) -> f64 {
    (t0.elapsed().as_secs_f64() * 1e3 * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use crate::McpServer;

    fn rpc_call(srv: &mut McpServer, id: u64, tool: &str, args: Value) -> Value {
        let req = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": tool, "arguments": args }
        });
        srv.handle_value(req).expect("response")["result"].clone()
    }

    fn init_server() -> McpServer {
        let mut srv = McpServer::new();
        srv.handle_value(json!({
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": { "name": "diag-test", "version": "1.0" }
            }
        }));
        srv
    }

    #[test]
    fn probe_recovers_incompatible_solver_in_one_agent_followup() {
        let mut srv = init_server();
        let loaded = rpc_call(
            &mut srv,
            1,
            "load_deck",
            json!({ "preset": "uniaxial_quad4", "session_id": "s_compat" }),
        );
        assert_eq!(loaded["isError"], false);

        // Deliberately trigger an incompatible config: Lagrange multiplier (saddle point) + Cholesky
        let failed = rpc_call(
            &mut srv,
            2,
            "solve",
            json!({
                "session_id": "s_compat",
                "constraint": "lagrange",
                "solver": "faer_llt"
            }),
        );
        assert_eq!(failed["isError"], true);
        let rec = &failed["structuredContent"]["agent_recovery"];
        assert_eq!(rec["root_cause"], "incompatible_solver_or_constraint_recipe");
        assert_eq!(rec["probe_evidence"]["trial_solve_verified"], true);
        let next0 = &rec["next_tools"][0];
        assert_eq!(next0["tool"], "solve");
        assert_eq!(next0["verified_by_trial"], true);

        // Agent blindly executes next_tools[0] verbatim -> succeeds!
        let healed = rpc_call(
            &mut srv,
            3,
            next0["tool"].as_str().unwrap(),
            next0["arguments"].clone(),
        );
        assert_eq!(healed["isError"], false, "verbatim next_tools[0] should heal: {healed}");
    }

    #[test]
    fn probe_recovers_iterative_nonconvergence_via_trial_verified_amg() {
        let mut srv = init_server();
        rpc_call(
            &mut srv,
            1,
            "load_deck",
            json!({
                "preset": "uniaxial_quad4",
                "preset_params": { "nx": 20, "ny": 6 },
                "session_id": "s_iter"
            }),
        );

        // Deliberately starve PCG with identity preconditioner & max_iters=2
        let failed = rpc_call(
            &mut srv,
            2,
            "solve",
            json!({
                "session_id": "s_iter",
                "solver": "pcg",
                "precond": "identity",
                "max_iters": 2,
                "tol": 1e-12
            }),
        );
        assert_eq!(failed["isError"], true);
        let rec = &failed["structuredContent"]["agent_recovery"];
        assert_eq!(rec["root_cause"], "iterative_solver_nonconvergence");
        assert_eq!(rec["probe_evidence"]["trial_amg_verified"], true);
        let next0 = &rec["next_tools"][0];
        assert_eq!(next0["tool"], "solve");
        assert_eq!(next0["arguments"]["precond"], "amg");
        assert_eq!(next0["verified_by_trial"], true);

        // Execute next_tools[0] verbatim -> converges!
        let healed = rpc_call(
            &mut srv,
            3,
            next0["tool"].as_str().unwrap(),
            next0["arguments"].clone(),
        );
        assert_eq!(healed["isError"], false, "verbatim AMG next_tools[0] should converge: {healed}");
    }

    #[test]
    fn probe_detects_missing_bc_runs_readonly_trial_and_heals_rigid_body_singularity() {
        let mut srv = init_server();
        let loaded = rpc_call(
            &mut srv,
            1,
            "load_deck",
            json!({ "preset": "uniaxial_quad4", "session_id": "s_rbm" }),
        );
        let bc_id = loaded["structuredContent"]["catalog"]["boundary_conditions"][0]["internal_id"]
            .as_u64()
            .unwrap();

        // Deliberately strip all boundary conditions -> singular rigid-body mode!
        let stripped = rpc_call(
            &mut srv,
            2,
            "apply_mutation",
            json!({
                "session_id": "s_rbm",
                "mutation": {
                    "op": "remove_bc",
                    "target": { "by": "internal_id", "value": bc_id }
                },
                "message": "strip all supports to simulate unrestrained model"
            }),
        );
        assert_eq!(stripped["isError"], false);
        let snaps_before = rpc_call(&mut srv, 3, "snapshot_list", json!({ "session_id": "s_rbm" }))
            ["structuredContent"]["snapshots"]
            .as_array()
            .unwrap()
            .len();

        let failed = rpc_call(
            &mut srv,
            4,
            "solve",
            json!({ "session_id": "s_rbm", "solver": "faer_llt" }),
        );
        assert_eq!(failed["isError"], true);

        // Read-only guarantee: live session snapshot count did NOT change during trial probe!
        let snaps_after = rpc_call(&mut srv, 5, "snapshot_list", json!({ "session_id": "s_rbm" }))
            ["structuredContent"]["snapshots"]
            .as_array()
            .unwrap()
            .len();
        assert_eq!(snaps_before, snaps_after);

        let rec = &failed["structuredContent"]["agent_recovery"];
        assert_eq!(rec["root_cause"], "underconstrained_rigid_body_mode", "failed={failed}");
        assert_eq!(rec["probe_evidence"]["trial_solve_verified"], true);
        let next0 = &rec["next_tools"][0];
        let next1 = &rec["next_tools"][1];
        assert_eq!(next0["tool"], "apply_mutation");
        assert_eq!(next0["verified_by_trial"], true);
        assert_eq!(next1["tool"], "solve");

        // Agent executes next_tools[0] (update_bc) then next_tools[1] (solve) verbatim!
        let mutated = rpc_call(
            &mut srv,
            6,
            next0["tool"].as_str().unwrap(),
            next0["arguments"].clone(),
        );
        assert_eq!(mutated["isError"], false, "verbatim update_bc failed: {mutated}");
        let healed = rpc_call(
            &mut srv,
            7,
            next1["tool"].as_str().unwrap(),
            next1["arguments"].clone(),
        );
        assert_eq!(healed["isError"], false, "verbatim follow-up solve failed: {healed}");
    }

    #[test]
    fn auto_diagnose_false_opt_out_suppresses_agent_recovery() {
        let mut srv = init_server();
        rpc_call(
            &mut srv,
            1,
            "load_deck",
            json!({ "preset": "uniaxial_quad4", "session_id": "s_optout" }),
        );
        let failed = rpc_call(
            &mut srv,
            2,
            "solve",
            json!({
                "session_id": "s_optout",
                "constraint": "lagrange",
                "solver": "faer_llt",
                "auto_diagnose": false
            }),
        );
        assert_eq!(failed["isError"], true);
        assert!(failed["structuredContent"].get("agent_recovery").is_none());
    }
}
