use super::*;

// ============================================================================
// 4b. Fine-Grained Direct Solver Micro-Operators:
//     `solver.analyze` -> `solver.factorize` -> `solver.solve`
// ============================================================================

struct ExtractedAlgebraicInput {
    subcase_id: u32,
    reduced: ReducedSystem,
    versions: VersionChain,
    /// Stable pre-pass pattern/numeric versions (from `PhysicalSystemArtifact` when present,
    /// else `reduced.versions`) so multi-subcase workflows sharing `(K, constraints)` hit
    /// symbolic and numeric reuse even though `pass.apply` stamps fresh per-subcase pass versions.
    reuse_pattern_version: PatternVersion,
    reuse_numeric_version: NumericVersion,
    constraint_sig: u64,
    custom_pass_modified: bool,
    preload_cache_hit: Option<u32>,
}

fn extract_algebraic_input(
    ctx: &OperatorContext<'_>,
    op_name: &str,
    alg_slot: &str,
    phys_slot: &str,
) -> KernelResult<ExtractedAlgebraicInput> {
    let phys_opt = ctx.state_bag.get::<PhysicalSystemArtifact>(phys_slot);
    if let Some(alg) = ctx.state_bag.get::<AlgebraicSystemArtifact>(alg_slot) {
        let subcase_id = phys_opt.map(|p| p.subcase_id).unwrap_or(alg.reduced.subcase_id);
        let versions = alg.pre_custom_versions.unwrap_or(alg.reduced.versions);
        let (reuse_pattern_version, reuse_numeric_version, constraint_sig) =
            if let Some(phys) = phys_opt {
                let has_local_frames = ctx
                    .host_ref::<crate::ControlSession>()
                    .and_then(|s| s.current_case().ok())
                    .map(|c| !c.mesh.node_frames.is_empty())
                    .unwrap_or(false);
                let sig_cfg = phys.effective_config.clone().unwrap_or_else(|| SubcaseSolveConfig {
                    constraint_method: alg.constraint_method,
                    solver: LinearSolverChoice::FaerLlt,
                    storage: phys.storage,
                    deterministic: phys.deterministic,
                    enable_local_rotation: alg.enable_local_rotation,
                    enable_auto_spc: alg.enable_auto_spc,
                    auto_spc_tol: alg.auto_spc_tol,
                    enable_scaling: alg.enable_scaling,
                    enable_reordering: alg.enable_reordering,
                });
                (
                    phys.versions.pattern,
                    phys.versions.numeric,
                    constraint_structure_signature(
                        phys.constraint_set.as_ref(),
                        &sig_cfg,
                        has_local_frames,
                    ),
                )
            } else {
                (alg.reduced.versions.pattern, alg.reduced.versions.numeric, 0)
            };
        let preload_cache_hit = phys_opt
            .and_then(|p| p.preload_cache_hit)
            .or(alg.preload_cache_hit);
        return Ok(ExtractedAlgebraicInput {
            subcase_id,
            reduced: alg.reduced.clone(),
            versions,
            reuse_pattern_version,
            reuse_numeric_version,
            constraint_sig,
            custom_pass_modified: alg.custom_pass_modified,
            preload_cache_hit,
        });
    }
    if let Some(red) = ctx.state_bag.get::<ReducedSystemArtifact>(alg_slot) {
        return Ok(ExtractedAlgebraicInput {
            subcase_id: red.0.subcase_id,
            reduced: red.0.clone(),
            versions: red.0.versions,
            reuse_pattern_version: red.0.versions.pattern,
            reuse_numeric_version: red.0.versions.numeric,
            constraint_sig: 0,
            custom_pass_modified: false,
            preload_cache_hit: None,
        });
    }
    Err(control_error(
        control_error_code::INVALID_WORKFLOW,
        format!(
            "Operator '{op_name}' missing AlgebraicSystemArtifact or ReducedSystemArtifact in slot '{alg_slot}'"
        ),
    ))
}

/// Stage 1 of direct sparse linear solving: symbolic analysis (`PatternVersion -> SymbolicFactor`).
///
/// Works both inside a FEM `ControlSession` workflow (`sol.algebraic`) and in pure algebraic /
/// FVM / MPM workflows (`algebra.reduced_system`) with zero physics coupling. Reuses an existing
/// `SymbolicFactorArtifact` in the output slot when `reuse=true` (default) and
/// `(solver_id, pattern_version, dim, nnz, storage)` match.
#[derive(Debug, Default)]
pub struct SolverAnalyzeOperator;

impl WorkflowOperator for SolverAnalyzeOperator {
    fn op_id(&self) -> &str {
        "solver.analyze"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let out_slot = slot_out(ctx, "symbolic", "solver.symbolic").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if input.preload_cache_hit.is_some() {
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
                "reused": true,
            }));
        }

        let phys_cfg = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .and_then(|p| p.effective_config.as_ref());

        let solver_choice = if ctx.params.get("solver").is_some() {
            parse_solver_choice(ctx.params)?
        } else if let Some(cfg) = phys_cfg {
            cfg.solver
        } else {
            LinearSolverChoice::FaerLlt
        };

        if !solver_choice.is_direct() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "Operator 'solver.analyze' requires a direct LinearSolver plugin, got '{}'",
                    solver_choice.plugin_id()
                ),
            ));
        }

        let solver_id = solver_choice.plugin_id().to_string();
        let dim = input.reduced.active_dof_count;
        let nnz = input.reduced.matrix.nnz();
        let storage = input.reduced.matrix.storage();
        let pattern_version = input.reuse_pattern_version;
        let constraint_sig = input.constraint_sig;
        let allow_reuse = param_bool(ctx.params, "reuse", true) && !input.custom_pass_modified;

        if allow_reuse {
            if let Some(existing) = ctx.state_bag.get::<SymbolicFactorArtifact>(&out_slot) {
                if existing.solver_id == solver_id
                    && existing.pattern_version == pattern_version
                    && existing.constraint_sig == constraint_sig
                    && existing.dim == dim
                    && existing.nnz == nnz
                    && existing.storage == storage
                {
                    let mut updated = existing.clone();
                    updated.reused = true;
                    let analyze_count = updated.solver.symbolic_analyze_count();
                    ctx.state_bag.insert(out_slot, Arc::new(updated));
                    return Ok(serde_json::json!({
                        "subcase_id": input.subcase_id,
                        "solver_id": solver_id,
                        "dim": dim,
                        "nnz": nnz,
                        "reused": true,
                        "symbolic_analyze_count": analyze_count,
                    }));
                }
            }
        }

        let registry = cached_default_plugin_registry()?;
        registry.validate_solver_compatibility(&input.reduced.properties, &solver_id, None)?;

        let default_threads = ctx
            .host_ref::<crate::ControlSession>()
            .map(|s| s.budget().max_threads.max(1))
            .unwrap_or(1);
        let deterministic = param_bool(
            ctx.params,
            "deterministic",
            phys_cfg.map(|c| c.deterministic).unwrap_or(false),
        );
        let threads = param_usize(ctx.params, "threads", default_threads).max(1);
        let solver: Arc<dyn LinearSolver> =
            Arc::from(solvers().direct(&solver_id, SolverOptions::new(deterministic, threads))?);

        let pattern = input.reduced.matrix.pattern();
        let symbolic: Arc<dyn SymbolicFactor> =
            Arc::from(solver.analyze(&pattern, pattern_version)?);
        let analyze_count = solver.symbolic_analyze_count();

        ctx.state_bag.insert(
            out_slot,
            Arc::new(SymbolicFactorArtifact {
                solver_id: solver_id.clone(),
                pattern_version,
                constraint_sig,
                dim,
                nnz,
                storage,
                solver,
                symbolic,
                reused: false,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "solver_id": solver_id,
            "dim": dim,
            "nnz": nnz,
            "reused": false,
            "symbolic_analyze_count": analyze_count,
        }))
    }
}

/// Stage 2 of direct sparse linear solving: numeric factorization (`(SymbolicFactor, A) -> NumericFactor`).
///
/// Consumes the zero-copy `SymbolicFactorArtifact` produced by `solver.analyze` and reuses an
/// existing `NumericFactorArtifact` in the output slot when `reuse=true` (default) and
/// `(solver_id, pattern_version, numeric_version, dim, nnz, storage)` match.
#[derive(Debug, Default)]
pub struct SolverFactorizeOperator;

impl WorkflowOperator for SolverFactorizeOperator {
    fn op_id(&self) -> &str {
        "solver.factorize"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let sym_slot = slot_in(ctx, "symbolic", "solver.symbolic");
        let out_slot = slot_out(ctx, "numeric", "solver.numeric").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if input.preload_cache_hit.is_some() {
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
                "reused": true,
            }));
        }

        let sym = ctx
            .state_bag
            .get::<SymbolicFactorArtifact>(sym_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'solver.factorize' missing SymbolicFactorArtifact in slot '{sym_slot}'"
                    ),
                )
            })?
            .clone();

        let dim = input.reduced.active_dof_count;
        let nnz = input.reduced.matrix.nnz();
        let storage = input.reduced.matrix.storage();
        let numeric_version = input.reuse_numeric_version;
        let constraint_sig = input.constraint_sig;
        let allow_reuse = param_bool(ctx.params, "reuse", true) && !input.custom_pass_modified;

        if allow_reuse {
            if let Some(existing) = ctx.state_bag.get::<NumericFactorArtifact>(&out_slot) {
                if existing.solver_id == sym.solver_id
                    && existing.pattern_version == sym.pattern_version
                    && existing.numeric_version == numeric_version
                    && existing.constraint_sig == constraint_sig
                    && existing.dim == dim
                    && existing.nnz == nnz
                    && existing.storage == storage
                {
                    let mut updated = existing.clone();
                    updated.reused = true;
                    updated.symbolic_reused = true;
                    ctx.state_bag.insert(out_slot, Arc::new(updated));
                    return Ok(serde_json::json!({
                        "subcase_id": input.subcase_id,
                        "solver_id": sym.solver_id,
                        "dim": dim,
                        "nnz": nnz,
                        "symbolic_reused": true,
                        "reused": true,
                    }));
                }
            }
        }

        let factor: Arc<dyn NumericFactor> = Arc::from(sym.solver.factorize(
            sym.symbolic.as_ref(),
            &input.reduced.matrix,
            numeric_version,
        )?);

        ctx.state_bag.insert(
            out_slot,
            Arc::new(NumericFactorArtifact {
                solver_id: sym.solver_id.clone(),
                pattern_version: sym.pattern_version,
                numeric_version,
                constraint_sig,
                dim,
                nnz,
                storage,
                reduced_matrix: input.reduced.matrix.clone(),
                factor,
                symbolic_reused: sym.reused,
                reused: false,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "solver_id": sym.solver_id,
            "dim": dim,
            "nnz": nnz,
            "symbolic_reused": sym.reused,
            "reused": false,
        }))
    }
}

/// Stage 3 of direct sparse linear solving: triangular back-substitution (`(NumericFactor, b) -> x`).
///
/// Consumes the zero-copy `NumericFactorArtifact` from `solver.factorize` and writes a standard
/// `LinearSolutionArtifact` into `sol.solution` (drop-in compatible with `pass.recover` and
/// `fem.recover_fields`), verifying exact §7.2 `linear_backward_error` on every RHS solve.
#[derive(Debug, Default)]
pub struct SolverSolveOperator;

impl WorkflowOperator for SolverSolveOperator {
    fn op_id(&self) -> &str {
        "solver.solve"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let num_slot = slot_in(ctx, "numeric", "solver.numeric");
        let out_slot = slot_out(ctx, "solution", "sol.solution").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if let Some(hit_id) = input.preload_cache_hit {
            ctx.state_bag.insert(
                out_slot,
                Arc::new(LinearSolutionArtifact {
                    subcase_id: input.subcase_id,
                    u_red: Vec::new(),
                    backward_error: 0.0,
                    symbolic_reused: true,
                    factorization_reused: true,
                    versions: input.versions,
                    preload_cache_hit: Some(hit_id),
                }),
            );
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
            }));
        }

        let num = ctx
            .state_bag
            .get::<NumericFactorArtifact>(num_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!(
                        "Operator 'solver.solve' missing NumericFactorArtifact in slot '{num_slot}'"
                    ),
                )
            })?
            .clone();

        let (u_red, berr) = if input.reduced.active_dof_count == 0 {
            (Vec::new(), 0.0)
        } else {
            let mut u = vec![0.0_f64; input.reduced.active_dof_count];
            num.factor.solve(&input.reduced.rhs, &mut u)?;
            let berr = fem_ir::linear_backward_error(
                &num.reduced_matrix,
                &u,
                &input.reduced.rhs,
            )?;
            (u, berr)
        };

        kits::algebra::verify_linear_backward_error(berr)?;
        ctx.state_bag.insert(
            out_slot,
            Arc::new(LinearSolutionArtifact {
                subcase_id: input.subcase_id,
                u_red,
                backward_error: berr,
                symbolic_reused: num.symbolic_reused,
                factorization_reused: num.reused,
                versions: input.versions,
                preload_cache_hit: None,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "solver_id": num.solver_id,
            "backward_error": berr,
            "symbolic_reused": num.symbolic_reused,
            "factorization_reused": num.reused,
        }))
    }
}

// ============================================================================
// 4c. Fine-Grained Iterative Micro-Operators (`precond.setup` -> `solver.iterative`)
//     and Adaptive Matrix Selector (`solver.select` / `solver.auto`)
// ============================================================================

/// Builds and caches a reusable orthogonal `Preconditioner` (`identity`, `jacobi`, `ic0`, `ilu0`,
/// `amg`) in `StateBag` (`solver.precond`) for zero-copy reuse across multiple RHS solves,
/// subcases, or time steps. Physics-agnostic (`requires_session = false`).
#[derive(Debug, Default)]
pub struct PrecondSetupOperator;

impl WorkflowOperator for PrecondSetupOperator {
    fn op_id(&self) -> &str {
        "precond.setup"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let out_slot = slot_out(ctx, "precond", "solver.precond").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if input.preload_cache_hit.is_some() {
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
                "reused": true,
            }));
        }

        let phys_cfg = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .and_then(|p| p.effective_config.as_ref());

        let precond_choice = if let Some(p) = ctx.params.get("precond").and_then(|v| v.as_str()) {
            parse_precond(p)?
        } else if let Some(pid) = phys_cfg.and_then(|c| c.solver.precond_id()) {
            parse_precond(pid)?
        } else {
            PrecondChoice::Amg
        };

        let precond_id = precond_choice.plugin_id().to_string();
        let dim = input.reduced.active_dof_count;
        let nnz = input.reduced.matrix.nnz();
        let storage = input.reduced.matrix.storage();
        let pattern_version = input.reuse_pattern_version;
        let numeric_version = input.reuse_numeric_version;
        let constraint_sig = input.constraint_sig;
        let allow_reuse = param_bool(ctx.params, "reuse", true) && !input.custom_pass_modified;

        if allow_reuse {
            if let Some(existing) = ctx.state_bag.get::<PreconditionerArtifact>(&out_slot) {
                if existing.precond_id == precond_id
                    && existing.pattern_version == pattern_version
                    && existing.numeric_version == numeric_version
                    && existing.constraint_sig == constraint_sig
                    && existing.dim == dim
                    && existing.nnz == nnz
                    && existing.storage == storage
                {
                    let mut updated = existing.clone();
                    updated.reused = true;
                    ctx.state_bag.insert(out_slot, Arc::new(updated));
                    return Ok(serde_json::json!({
                        "subcase_id": input.subcase_id,
                        "precond_id": precond_id,
                        "dim": dim,
                        "nnz": nnz,
                        "reused": true,
                    }));
                }
            }
        }

        let built = build_preconditioner(precond_choice, &input.reduced.matrix)?.ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to build preconditioner '{precond_id}'"),
            )
        })?;

        ctx.state_bag.insert(
            out_slot,
            Arc::new(PreconditionerArtifact {
                precond_id: precond_id.clone(),
                pattern_version,
                numeric_version,
                constraint_sig,
                dim,
                nnz,
                storage,
                precond: Arc::from(built),
                reused: false,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "precond_id": precond_id,
            "dim": dim,
            "nnz": nnz,
            "reused": false,
        }))
    }
}

/// Iterative Krylov linear solve micro-operator (`solver.iterative`).
///
/// Consumes an optional cached `PreconditionerArtifact` from `solver.precond` (zero-copy `Arc`
/// reuse across RHS solves/subcases) or constructs the requested preconditioner on demand,
/// verifies true convergence & backward error, and writes a standard `LinearSolutionArtifact` to
/// `sol.solution`. Physics-agnostic (`requires_session = false`).
#[derive(Debug, Default)]
pub struct SolverIterativeOperator;

impl WorkflowOperator for SolverIterativeOperator {
    fn op_id(&self) -> &str {
        "solver.iterative"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let pc_slot = slot_in(ctx, "precond", "solver.precond");
        let out_slot = slot_out(ctx, "solution", "sol.solution").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if let Some(hit_id) = input.preload_cache_hit {
            ctx.state_bag.insert(
                out_slot,
                Arc::new(LinearSolutionArtifact {
                    subcase_id: input.subcase_id,
                    u_red: Vec::new(),
                    backward_error: 0.0,
                    symbolic_reused: true,
                    factorization_reused: true,
                    versions: input.versions,
                    preload_cache_hit: Some(hit_id),
                }),
            );
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
            }));
        }

        let phys_cfg = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .and_then(|p| p.effective_config.as_ref());

        let solver_name = if let Some(s) = ctx.params.get("solver").and_then(|v| v.as_str()) {
            s.to_string()
        } else if let Some(cfg) = phys_cfg.filter(|c| !c.solver.is_direct()) {
            cfg.solver.plugin_id().to_string()
        } else {
            "pcg".to_string()
        };
        let tol = param_f64(ctx.params, "tol", 1e-10);
        let max_iters = param_usize(ctx.params, "max_iters", 2000);
        let restart = param_usize(ctx.params, "restart", 50);

        let cached_pc = ctx
            .state_bag
            .get::<PreconditionerArtifact>(pc_slot)
            .cloned();

        let (pc_id_str, pc_arc, precond_reused): (
            String,
            Option<Arc<dyn Preconditioner>>,
            bool,
        ) = if let Some(art) = cached_pc {
            (art.precond_id.clone(), Some(Arc::clone(&art.precond)), art.reused)
        } else {
            let pc_choice = parse_precond(param_str(ctx.params, "precond", "identity"))?;
            let built = build_preconditioner(pc_choice, &input.reduced.matrix)?;
            (
                pc_choice.plugin_id().to_string(),
                built.map(Arc::from),
                false,
            )
        };

        let pc_choice_for_choice = parse_precond(&pc_id_str)?;
        let solver_choice = LinearSolverChoice::from_plugin_id(
            &solver_name,
            tol,
            max_iters,
            restart,
            pc_choice_for_choice,
        )?;
        if solver_choice.is_direct() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "Operator 'solver.iterative' requires an iterative Krylov plugin, got '{}'",
                    solver_choice.plugin_id()
                ),
            ));
        }

        let solver_id = solver_choice.plugin_id();
        let registry = cached_default_plugin_registry()?;
        let precond_check = (pc_id_str != "precond.identity").then_some(pc_id_str.as_str());
        registry.validate_solver_compatibility(
            &input.reduced.properties,
            solver_id,
            precond_check,
        )?;

        let deterministic = param_bool(
            ctx.params,
            "deterministic",
            phys_cfg.map(|c| c.deterministic).unwrap_or(true),
        );
        let threads = param_usize(ctx.params, "threads", 1).max(1);
        let mut opts = SolverOptions::new(deterministic, threads);
        opts.restart = restart;

        let (u_red, iterations, berr) = if input.reduced.active_dof_count == 0 {
            (Vec::new(), 0usize, 0.0)
        } else {
            let solver = solvers().iterative(solver_id, opts)?;
            let mut u = vec![0.0_f64; input.reduced.active_dof_count];
            let stats = solver.solve_assembled(
                &input.reduced.matrix,
                pc_arc,
                &input.reduced.rhs,
                &mut u,
                tol,
                max_iters,
            )?;
            stats.require_convergence(tol)?;
            let berr = fem_ir::linear_backward_error(
                &input.reduced.matrix,
                &u,
                &input.reduced.rhs,
            )?;
            let berr_limit = (1e3 * tol).max(1e-3);
            if !berr.is_finite() || berr > berr_limit {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    format!(
                        "{}: backward error {:.3e} exceeds limit {:.3e}",
                        solver_id, berr, berr_limit
                    ),
                ));
            }
            (u, stats.iterations, berr)
        };

        ctx.state_bag.insert(
            out_slot,
            Arc::new(LinearSolutionArtifact {
                subcase_id: input.subcase_id,
                u_red,
                backward_error: berr,
                symbolic_reused: precond_reused,
                factorization_reused: precond_reused,
                versions: input.versions,
                preload_cache_hit: None,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "solver_id": solver_id,
            "precond_id": pc_id_str,
            "iterations": iterations,
            "backward_error": berr,
            "precond_reused": precond_reused,
        }))
    }
}

fn parse_selection_hints(ctx: &OperatorContext<'_>) -> SelectionHints {
    let default_threads = ctx
        .host_ref::<crate::ControlSession>()
        .map(|s| s.budget().max_threads.max(1))
        .unwrap_or(1);
    let default_mem_bytes = ctx
        .host_ref::<crate::ControlSession>()
        .and_then(|s| s.budget().max_memory_mb)
        .map(|mb| (mb as usize).saturating_mul(1024 * 1024));
    let memory_budget_bytes = param_opt_usize(ctx.params, "memory_budget_bytes")
        .or_else(|| {
            param_opt_usize(ctx.params, "memory_budget_mb")
                .map(|mb| mb.saturating_mul(1024 * 1024))
        })
        .or(default_mem_bytes);

    SelectionHints {
        expected_rhs_count: param_usize(ctx.params, "expected_rhs_count", 1).max(1),
        tol: param_f64(ctx.params, "tol", 1e-10),
        max_iters: param_usize(ctx.params, "max_iters", 2000).max(1),
        restart: param_usize(ctx.params, "restart", 50).max(1),
        memory_budget_bytes,
        allow_ooc: param_bool(ctx.params, "allow_ooc", false),
        deterministic: param_bool(ctx.params, "deterministic", false),
        thread_budget: param_usize(ctx.params, "threads", default_threads).max(1),
        prefer_iterative: param_bool(ctx.params, "prefer_iterative", false),
        ooc_scratch_dir: ctx
            .params
            .get("ooc_scratch_dir")
            .and_then(|v| v.as_str())
            .map(PathBuf::from),
        ..SelectionHints::default()
    }
}

/// Matrix-driven adaptive solver selector micro-operator (`solver.select`).
///
/// Accepts a bare `CscMatrix` (from `AlgebraicSystemArtifact`, `ReducedSystemArtifact`, or
/// `MatrixArtifact`), extracts $O(\text{nnz})$ matrix features, produces a ranked primary+fallback
/// `SolverPlanArtifact`, and stores it in `solver.plan`. Physics-agnostic (`requires_session = false`).
#[derive(Debug, Default)]
pub struct SolverSelectOperator;

impl WorkflowOperator for SolverSelectOperator {
    fn op_id(&self) -> &str {
        "solver.select"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let out_slot = slot_out(ctx, "plan", "solver.plan").to_string();

        let matrix: CscMatrix = if let Some(mat_art) = ctx.state_bag.get::<MatrixArtifact>(alg_slot)
        {
            (*mat_art.matrix).clone()
        } else {
            extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?
                .reduced
                .matrix
        };

        let mut hints = parse_selection_hints(ctx);
        let mut calibration_source = "heuristic";
        if let Some(store) = ctx
            .host_ref::<crate::ControlSession>()
            .and_then(|s| s.sqlite_store())
        {
            if let Ok(prof) = plugin_solvers::MatrixProfile::extract(&matrix) {
                let cls = format!("{:?}", prof.inferred_class);
                if let Ok(Some(rec)) =
                    store.recommend_calibrated_solver(&cls, prof.dim, prof.estimated_graph_dim)
                {
                    hints.calibrated_solver_id = Some(rec.solver_id);
                    hints.calibrated_precond_id = rec.precond_id;
                    calibration_source = "sqlite_history";
                }
            }
        }
        let plan = select_solver_for_matrix(&matrix, &hints)?;
        let mut out_json = serde_json::to_value(&plan).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to serialize SolverPlan: {e}"),
            )
        })?;
        if let Some(obj) = out_json.as_object_mut() {
            obj.insert(
                "calibration_source".to_string(),
                serde_json::json!(calibration_source),
            );
        }
        ctx.state_bag
            .insert(out_slot, Arc::new(SolverPlanArtifact(plan)));
        Ok(out_json)
    }
}

/// Adaptive linear solve micro-operator (`solver.auto`).
///
/// Extracts matrix features, plans primary + fallback backends from `SolverCatalog`, executes with
/// automatic storage promotion and verified fallback, writes `SolverPlanArtifact` to `solver.plan`
/// and a drop-in `LinearSolutionArtifact` to `sol.solution`. Physics-agnostic
/// (`requires_session = false`).
#[derive(Debug, Default)]
pub struct SolverAutoOperator;

impl WorkflowOperator for SolverAutoOperator {
    fn op_id(&self) -> &str {
        "solver.auto"
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let plan_slot = slot_out(ctx, "plan", "solver.plan").to_string();
        let sol_slot = slot_out(ctx, "solution", "sol.solution").to_string();

        let input = extract_algebraic_input(ctx, self.op_id(), alg_slot, phys_slot)?;
        if let Some(hit_id) = input.preload_cache_hit {
            ctx.state_bag.insert(
                sol_slot,
                Arc::new(LinearSolutionArtifact {
                    subcase_id: input.subcase_id,
                    u_red: Vec::new(),
                    backward_error: 0.0,
                    symbolic_reused: true,
                    factorization_reused: true,
                    versions: input.versions,
                    preload_cache_hit: Some(hit_id),
                }),
            );
            return Ok(serde_json::json!({
                "subcase_id": input.subcase_id,
                "preload_cache_hit": true,
            }));
        }

        let mut hints = parse_selection_hints(ctx);
        let sqlite_store = ctx
            .host_ref::<crate::ControlSession>()
            .and_then(|s| s.sqlite_store())
            .cloned();
        let mut calibration_source = "heuristic";
        if let Some(ref store) = sqlite_store {
            if let Ok(prof) = plugin_solvers::MatrixProfile::extract(&input.reduced.matrix) {
                let cls = format!("{:?}", prof.inferred_class);
                if let Ok(Some(rec)) =
                    store.recommend_calibrated_solver(&cls, prof.dim, prof.estimated_graph_dim)
                {
                    hints.calibrated_solver_id = Some(rec.solver_id);
                    hints.calibrated_precond_id = rec.precond_id;
                    calibration_source = "sqlite_history";
                }
            }
        }

        let t0 = Instant::now();
        let mut u_red = vec![0.0_f64; input.reduced.active_dof_count];
        let report = auto_solve_csc(&input.reduced.matrix, &input.reduced.rhs, &mut u_red, &hints)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

        if let Some(ref store) = sqlite_store {
            let prof = &report.plan.profile;
            let cls = format!("{:?}", prof.inferred_class);
            let _ = store.record_solver_benchmark(
                &cls,
                prof.dim,
                prof.nnz,
                prof.estimated_graph_dim,
                prof.diag_spread,
                &report.selected_solver_id,
                report.selected_precond_id.as_deref(),
                wall_ms,
                None,
                report.iterations,
                Some(report.backward_error),
                true,
            );
        }

        ctx.state_bag
            .insert(plan_slot, Arc::new(SolverPlanArtifact(report.plan.clone())));
        ctx.state_bag.insert(
            sol_slot,
            Arc::new(LinearSolutionArtifact {
                subcase_id: input.subcase_id,
                u_red,
                backward_error: report.backward_error,
                symbolic_reused: false,
                factorization_reused: false,
                versions: input.versions,
                preload_cache_hit: None,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": input.subcase_id,
            "inferred_class": report.plan.profile.inferred_class,
            "selected_solver_id": report.selected_solver_id,
            "selected_precond_id": report.selected_precond_id,
            "calibration_source": calibration_source,
            "wall_ms": wall_ms,
            "used_fallback": report.used_fallback,
            "iterations": report.iterations,
            "backward_error": report.backward_error,
            "attempts": report.attempts,
            "rationale": report.plan.rationale,
            "warnings": report.plan.warnings,
        }))
    }
}


// ============================================================================
// 5. `solver.linear`
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverLinearOperator;

impl WorkflowOperator for SolverLinearOperator {
    fn op_id(&self) -> &str {
        "solver.linear"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.linear' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let thread_budget = session.budget().max_threads.max(1);

        let phys_slot = slot_in(ctx, "physical", "sol.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol.algebraic");
        let out_slot = slot_out(ctx, "solution", "sol.solution").to_string();

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.linear' missing physical system in slot '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.linear' missing algebraic system in slot '{alg_slot}'"),
                )
            })?
            .clone();

        // Short-circuit if SOL 105 preload was already solved & cached.
        if let Some(hit_id) = phys.preload_cache_hit.or(alg.preload_cache_hit) {
            ctx.state_bag.insert(
                out_slot,
                Arc::new(LinearSolutionArtifact {
                    subcase_id: phys.subcase_id,
                    u_red: Vec::new(),
                    backward_error: 0.0,
                    symbolic_reused: true,
                    factorization_reused: true,
                    versions: phys.versions,
                    preload_cache_hit: Some(hit_id),
                }),
            );
            return Ok(serde_json::json!({
                "subcase_id": phys.subcase_id,
                "preload_cache_hit": true,
            }));
        }

        let cfg = match &phys.effective_config {
            Some(c) => c.clone(),
            None => SubcaseSolveConfig {
                constraint_method: alg.constraint_method,
                solver: parse_solver_choice(ctx.params)?,
                storage: phys.storage,
                deterministic: param_bool(ctx.params, "deterministic", phys.deterministic),
                enable_local_rotation: alg.enable_local_rotation,
                enable_auto_spc: alg.enable_auto_spc,
                auto_spc_tol: alg.auto_spc_tol,
                enable_scaling: alg.enable_scaling,
                enable_reordering: alg.enable_reordering,
            },
        };
        validate_subcase_solve_config(&cfg)?;

        let has_local_frames = !case.mesh.node_frames.is_empty();
        let cache = session.solver_cache();
        let (sym_key, num_key) = build_cache_keys(
            phys.versions,
            &cfg,
            phys.constraint_set.as_ref(),
            has_local_frames,
            thread_budget,
        );

        let registry = cached_default_plugin_registry()?;

        // Check SolverCache numeric hit (both pure-SPC fast path AND general direct reuse when
        // custom_pass_modified is false and reduced matrix dims match!).
        let (u_red, berr, sym_reused, fac_reused) = if alg.reduced.active_dof_count == 0 {
            (Vec::new(), 0.0, false, false)
        } else if !alg.custom_pass_modified
            && cfg.solver.is_direct()
            && cache.get_factor(&num_key).is_some_and(|e| {
                e.reduced_matrix.nrows() == alg.reduced.active_dof_count
                    && e.reduced_matrix.nnz() == alg.reduced.matrix.nnz()
            })
        {
            let entry = cache.get_factor(&num_key).expect("checked is_some");
            cache.record_numeric_and_symbolic_hit();
            let mut u_free = vec![0.0_f64; alg.reduced.active_dof_count];
            entry.factor.solve(&alg.reduced.rhs, &mut u_free)?;
            let berr = fem_ir::linear_backward_error(
                &entry.reduced_matrix,
                &u_free,
                &alg.reduced.rhs,
            )?;
            (u_free, berr, true, true)
        } else {
            registry.validate_solver_compatibility(
                &alg.reduced.properties,
                cfg.solver.plugin_id(),
                cfg.solver.precond_id(),
            )?;
            ctx.cancel.check()?;
            let mut u_red = vec![0.0_f64; alg.reduced.active_dof_count];
            let (berr, sym_reused, factor_opt) = solve_reduced_system(
                &alg.reduced,
                phys.versions,
                &cfg,
                &sym_key,
                cache,
                thread_budget,
                &mut u_red,
            )?;

            // Cache numeric factorization for subsequent subcases sharing (K, constraints, solver)!
            if !alg.custom_pass_modified {
                if let Some(factor_arc) = factor_opt {
                    let base_tok = if can_use_rhs_only_fast_path(
                        &cfg,
                        phys.is_pure_spc,
                        has_local_frames,
                    ) {
                        alg.spc_pass_for_cache.as_ref().map(|(_, t)| t.clone())
                    } else {
                        None
                    };
                    let est_bytes =
                        alg.reduced.matrix.nnz() * 24 + phys.physical.stiffness.nnz() * 16 + 4096;
                    cache.insert_factor(
                        num_key,
                        Arc::new(CachedFactorization {
                            factor: factor_arc,
                            reduced_matrix: alg.reduced.matrix.clone(),
                            physical_k: phys.physical.stiffness.clone(),
                            physical_dof_layout: phys.physical.dof_layout.clone(),
                            base_spc_token: base_tok,
                            estimated_bytes: est_bytes,
                        }),
                    );
                }
            }
            (u_red, berr, sym_reused, false)
        };

        kits::algebra::verify_linear_backward_error(berr)?;
        let sol_versions = alg.pre_custom_versions.unwrap_or(alg.reduced.versions);
        ctx.state_bag.insert(
            out_slot,
            Arc::new(LinearSolutionArtifact {
                subcase_id: phys.subcase_id,
                u_red,
                backward_error: berr,
                symbolic_reused: sym_reused,
                factorization_reused: fac_reused,
                versions: sol_versions,
                preload_cache_hit: None,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "backward_error": berr,
            "symbolic_reused": sym_reused,
            "factorization_reused": fac_reused,
        }))
    }
}

// ============================================================================
// 6. `solver.eigen`
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverEigenOperator;

impl WorkflowOperator for SolverEigenOperator {
    fn op_id(&self) -> &str {
        "solver.eigen"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref().and_then(|h| h.downcast_ref::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.eigen' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let eff_threads = session.budget().max_threads.max(1);

        let phys_slot = slot_in(ctx, "physical", "sol103.physical");
        let alg_slot = slot_in(ctx, "algebraic", "sol103.algebraic");
        let out_slot = slot_out(ctx, "eigen_solution", "sol103.eigen_solution").to_string();

        let phys = ctx
            .state_bag
            .get::<PhysicalSystemArtifact>(phys_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.eigen' missing physical system in slot '{phys_slot}'"),
                )
            })?
            .clone();
        let alg = ctx
            .state_bag
            .get::<AlgebraicSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Operator 'solver.eigen' missing algebraic system in slot '{alg_slot}'"),
                )
            })?
            .clone();

        let mode = param_str(ctx.params, "mode", "modes").trim().to_ascii_lowercase();
        let reduced_b = alg.companion_matrix.as_ref().ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Operator 'solver.eigen' (mode='{mode}') requires companion matrix (M or K_g) in algebraic system"),
            )
        })?;

        if alg.reduced.active_dof_count == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("Eigen subcase {} has 0 free DOFs after constraints", phys.subcase_id),
            ));
        }

        let method = resolve_eigen_method(case, &phys.load_case);
        let solver = solvers().eigen(SOLVER_EIGEN_LANCZOS_ID)?;

        let sol = match mode.as_str() {
            "modes" | "normal_modes" | "sol_103" => {
                let ov = ctx
                    .state_bag
                    .get::<Sol103ConfigArtifact>(SLOT_SOL103_CONFIG_OVERRIDE);
                let ov111 = ctx
                    .state_bag
                    .get::<Sol111ConfigArtifact>(SLOT_SOL111_CONFIG_OVERRIDE);
                let ov112 = ctx
                    .state_bag
                    .get::<Sol112ConfigArtifact>(SLOT_SOL112_CONFIG_OVERRIDE);
                let v1_raw = ov
                    .and_then(|c| c.0.v1_hz)
                    .or_else(|| ov111.and_then(|c| c.0.v1_hz))
                    .or_else(|| ov112.and_then(|c| c.0.v1_hz))
                    .or_else(|| param_opt_f64(ctx.params, "v1_hz"))
                    .or_else(|| method.and_then(|m| m.v1));
                let v2_raw = ov
                    .and_then(|c| c.0.v2_hz)
                    .or_else(|| ov111.and_then(|c| c.0.v2_hz))
                    .or_else(|| ov112.and_then(|c| c.0.v2_hz))
                    .or_else(|| param_opt_f64(ctx.params, "v2_hz"))
                    .or_else(|| method.and_then(|m| m.v2));
                let min_hz = v1_raw.and_then(|v| if v <= 0.0 { None } else { Some(v) });
                let max_hz = v2_raw.map(|v| v.max(0.0));
                let window = if min_hz.is_some() || max_hz.is_some() {
                    EigenWindow::FrequencyHz { min_hz, max_hz }
                } else {
                    EigenWindow::Unbounded
                };
                let requested_nd = ov
                    .and_then(|c| c.0.num_modes)
                    .or_else(|| ov111.and_then(|c| c.0.num_modes))
                    .or_else(|| ov112.and_then(|c| c.0.num_modes))
                    .or_else(|| param_opt_usize(ctx.params, "num_modes"))
                    .or_else(|| method.and_then(|m| m.nd))
                    .or_else(|| if max_hz.is_some() { None } else { Some(10) });
                let clamped_nd =
                    requested_nd.map(|nd| nd.min(alg.reduced.active_dof_count).max(1));
                let norm = method
                    .map(|m| map_norm_spec(m.norm))
                    .unwrap_or(EigenNormalization::MassNormalized);
                let tol = ov
                    .map(|c| c.0.tol)
                    .or_else(|| ov111.map(|c| c.0.eigen_tol))
                    .or_else(|| ov112.map(|c| c.0.eigen_tol))
                    .unwrap_or_else(|| param_f64(ctx.params, "tol", 1e-6));
                let shift = ov
                    .and_then(|c| c.0.shift)
                    .or_else(|| ov111.and_then(|c| c.0.shift))
                    .or_else(|| ov112.and_then(|c| c.0.shift))
                    .or_else(|| param_opt_f64(ctx.params, "shift"));
                let det = ov
                    .map(|c| c.0.deterministic)
                    .or_else(|| ov111.map(|c| c.0.deterministic))
                    .or_else(|| ov112.map(|c| c.0.deterministic))
                    .unwrap_or_else(|| param_bool(ctx.params, "deterministic", true))
                    || eff_threads <= 1;

                let mut eigen_cfg = EigenConfig::normal_modes(clamped_nd.unwrap_or(10))
                    .with_num_modes(clamped_nd)
                    .with_window(window)
                    .with_normalization(norm)
                    .with_tol(tol);
                eigen_cfg.shift = shift;
                eigen_cfg.deterministic = det;
                eigen_cfg.thread_budget = eff_threads;

                solver.solve(&alg.reduced.matrix, reduced_b, &eigen_cfg)?
            }
            "buckling" | "linear_buckling" | "sol_105" => {
                let ov = ctx
                    .state_bag
                    .get::<Sol105ConfigArtifact>(SLOT_SOL105_CONFIG_OVERRIDE);
                let v1 = ov
                    .and_then(|c| c.0.v1)
                    .or_else(|| param_opt_f64(ctx.params, "v1"))
                    .or_else(|| method.and_then(|m| m.v1));
                let v2 = ov
                    .and_then(|c| c.0.v2)
                    .or_else(|| param_opt_f64(ctx.params, "v2"))
                    .or_else(|| method.and_then(|m| m.v2));
                let window = if v1.is_some() || v2.is_some() {
                    EigenWindow::Eigenvalue { min: v1, max: v2 }
                } else {
                    EigenWindow::Unbounded
                };
                let requested_nd = ov
                    .and_then(|c| c.0.num_modes)
                    .or_else(|| param_opt_usize(ctx.params, "num_modes"))
                    .or_else(|| method.and_then(|m| m.nd))
                    .or_else(|| if v2.is_some() { None } else { Some(5) });
                let clamped_nd =
                    requested_nd.map(|nd| nd.min(alg.reduced.active_dof_count).max(1));
                let norm = method
                    .map(|m| map_norm_spec(m.norm))
                    .unwrap_or(EigenNormalization::MaxNormalized);
                let tol = ov
                    .map(|c| c.0.tol)
                    .unwrap_or_else(|| param_f64(ctx.params, "tol", 1e-6));
                let shift = ov
                    .and_then(|c| c.0.shift)
                    .or_else(|| param_opt_f64(ctx.params, "shift"));
                let det = ov
                    .map(|c| c.0.deterministic)
                    .unwrap_or_else(|| param_bool(ctx.params, "deterministic", true))
                    || eff_threads <= 1;

                let mut eigen_cfg = EigenConfig::linear_buckling(clamped_nd.unwrap_or(5))
                    .with_num_modes(clamped_nd)
                    .with_window(window)
                    .with_normalization(norm)
                    .with_tol(tol);
                eigen_cfg.shift = shift;
                eigen_cfg.deterministic = det;
                eigen_cfg.thread_budget = eff_threads;

                // In SOL 105 linear buckling, when no negative lower bound V1 is specified
                // (V1 blank or V1 >= 0) and V2 is not negative, prioritize positive compressive
                // buckling load factors λ > 0 first (matching NASTRAN/MYSTRAN EIGRL/EIGB
                // conventions on symmetric ±λ problems such as lateral-torsional buckling),
                // falling back to SmallestMagnitude only if the structure has no positive modes.
                let prefer_positive = v1.map_or(true, |lo| lo >= 0.0)
                    && v2.map_or(true, |hi| hi > 0.0)
                    && shift.map_or(true, |s| s >= 0.0);
                if prefer_positive {
                    let mut pos_cfg = eigen_cfg.clone().with_target(EigenTarget::SmallestPositive);
                    pos_cfg.require_convergence = false;
                    match solver.solve(&alg.reduced.matrix, reduced_b, &pos_cfg) {
                        Ok(pos_sol) if !pos_sol.modes.is_empty() && pos_sol.stats.converged => {
                            pos_sol
                        }
                        _ => solver.solve(&alg.reduced.matrix, reduced_b, &eigen_cfg)?,
                    }
                } else {
                    solver.solve(&alg.reduced.matrix, reduced_b, &eigen_cfg)?
                }
            }
            other => {
                return Err(control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Unknown solver.eigen mode '{other}' (expected 'modes' or 'buckling')"),
                ));
            }
        };

        let num_modes = sol.modes.len();
        let max_res = sol.stats.max_residual;
        ctx.state_bag.insert(
            out_slot,
            Arc::new(EigenSolutionArtifact {
                subcase_id: phys.subcase_id,
                mode: mode.clone(),
                solution: sol,
                coupled_mass: alg.companion_coupled_mass,
                preload_subcase_id: alg.companion_preload_subcase_id,
            }),
        );

        Ok(serde_json::json!({
            "subcase_id": phys.subcase_id,
            "mode": mode,
            "num_modes": num_modes,
            "max_eigen_residual": max_res,
        }))
    }
}


// ============================================================================
// 10. `solver.nonlinear_loop` (SOL 106 Incremental Newton + LineSearch + Cutback)
// ============================================================================

#[derive(Debug, Default)]
pub struct SolverNonlinearLoopOperator;

impl WorkflowOperator for SolverNonlinearLoopOperator {
    fn op_id(&self) -> &str {
        "solver.nonlinear_loop"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.host.as_deref_mut().and_then(|h| h.downcast_mut::<crate::ControlSession>()).ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'solver.nonlinear_loop' requires an active ControlSession",
            )
        })?;
        let case = session.current_case()?;
        let thread_budget = session.budget().max_threads.max(1);

        let cfg = if let Some(ov) =
            ctx.state_bag.get::<Sol106ConfigArtifact>(SLOT_SOL106_CONFIG_OVERRIDE)
        {
            ov.0.clone()
        } else {
            let load_targets: Vec<f64> = ctx
                .params
                .get("load_targets")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|x| x.as_f64()).collect())
                .filter(|v: &Vec<f64>| !v.is_empty())
                .unwrap_or_else(|| vec![1.0]);
            Sol106Config {
                load_targets,
                method: param_str(ctx.params, "method", "full_newton").to_string(),
                solver: param_str(ctx.params, "solver", "faer_lu").to_string(),
                rel_tol: param_f64(ctx.params, "rel_tol", 1e-8),
                abs_tol: param_f64(ctx.params, "abs_tol", 1e-12),
                max_iters: param_usize(ctx.params, "max_iters", 25),
                line_search: param_bool(ctx.params, "line_search", true),
                initial_step_size: param_f64(ctx.params, "initial_step_size", 0.25),
                min_step_size: param_f64(ctx.params, "min_step_size", 1e-4),
                max_step_size: param_f64(ctx.params, "max_step_size", 1.0),
                cutback_factor: param_f64(ctx.params, "cutback_factor", 0.5),
                growth_factor: param_f64(ctx.params, "growth_factor", 1.5),
                growth_iter_threshold: param_usize(ctx.params, "growth_iter_threshold", 5),
                max_cutbacks: param_usize(ctx.params, "max_cutbacks", 12),
                subcase_id: param_opt_u32(ctx.params, "subcase_id"),
                deterministic: param_bool(ctx.params, "deterministic", false),
                use_bbar: param_bool(ctx.params, "use_bbar", false),
                max_anchors: param_usize(ctx.params, "max_anchors", 3),
                nlgeom: param_bool(ctx.params, "nlgeom", false),
            }
        };

        let mut cfg = cfg;
        if let Some(ids) = ctx.params.get("subcases") {
            let ids = serde_json::from_value::<Vec<u32>>(ids.clone()).map_err(|_| {
                control_error(control_error_code::INVALID_WORKFLOW, "Expected SOL 106 subcase IDs")
            })?;
            let [id] = ids.as_slice() else {
                return Err(control_error(control_error_code::INVALID_WORKFLOW,
                    "SOL 106 returns one result. Select one independent subcase or one terminal step"));
            };
            if cfg.subcase_id.is_some_and(|selected| selected != *id) {
                return Err(control_error(control_error_code::INVALID_WORKFLOW, "Conflicting SOL 106 step selections"));
            }
            cfg.subcase_id = Some(*id);
        }
        let mut recovery = None;
        let result = run_sol106_bounded(
            case, &cfg, thread_budget, ctx.cancel, session.anchor_budget(), &mut recovery,
        );
        session.recovery_anchor = recovery;
        let res = Arc::new(result?);
        let summary = serde_json::json!({
            "final_load_factor": res.final_load_factor,
            "increments": res.increments.len(),
            "total_iterations": res.total_iterations,
            "total_cutbacks": res.total_cutbacks,
            "total_factorizations": res.total_factorizations,
            "max_displacement": res.fields.max_displacement,
            "max_kappa": res.fields.max_kappa,
            "retained_anchors": res.anchors.len(),
            "equilibrium_force_error": res.fields.equilibrium.force_error,
        });

        let out_slot = slot_out(ctx, "result", SLOT_SOL106_RESULT).to_string();
        ctx.state_bag
            .insert(out_slot, Arc::new(Sol106ResultArtifact(Arc::clone(&res))));
        ctx.state_bag
            .insert(SLOT_SOL106_RESULT, Arc::new(Sol106ResultArtifact(res)));

        Ok(summary)
    }
}

