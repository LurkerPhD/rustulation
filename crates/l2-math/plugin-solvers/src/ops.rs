//! Pure-L2 domain-agnostic mathematical & field-transfer `WorkflowOperator`s (`plugin_solvers::ops`).
//!
//! Operates strictly on L1 `StateBag` + L2 `kits::algebra` / `kits::transfer` artifacts with
//! **ZERO** dependency on `fem-ir`, `plugin-fem`, or `control`. Any numerical method (FVM, MPM,
//! FDM, FEM, custom Python PDEs) can register and execute these micro-operators via
//! `kernel::operator::{OperatorRegistry, MicroPipeline}`:
//! - `solver.analyze` (`MathSolverAnalyzeOperator`)
//! - `solver.factorize` (`MathSolverFactorizeOperator`)
//! - `solver.solve` (`MathSolverSolveOperator`)
//! - `precond.setup` (`MathPrecondSetupOperator`)
//! - `solver.iterative` (`MathSolverIterativeOperator`)
//! - `solver.select` (`MathSolverSelectOperator`)
//! - `solver.auto` (`MathSolverAutoOperator`)
//! - `transfer.map_field` (`MathTransferMapFieldOperator`)
//! - `optim.lbfgsb` (`MathOptimLbfgsbOperator`)
//! - `optim.mma` (`MathOptimMmaOperator`)

use std::any::Any;
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, LocationTag, MatrixStorage};
use kernel::operator::{OperatorContext, OperatorRegistry, WorkflowOperator};
use kernel::state_bag::StateArtifact;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::algebra::{
    linear_backward_error, IdentityPreconditioner, LinearSolutionArtifact, NumericFactorArtifact,
    PrecondChoice, Preconditioner, PreconditionerArtifact, ReducedSystemArtifact,
    SymbolicFactorArtifact,
};
use kits::transfer::{FieldBufferArtifact, FieldTransferPlan, PointCloudFieldArtifact, TransferMethod};
use serde_json::{json, Value};

use crate::optim::{
    LbfgsbConfig, LbfgsbOptimizer, MmaConfig, MmaOptimizer, MmaResultArtifact, MmaStateArtifact,
    MmaStepInputArtifact, OptimProblemArtifact, OptimResultArtifact, OPTIM_LBFGSB_ID,
    OPTIM_MMA_ID,
};
use crate::{
    auto_solve_csc, select_solver_for_matrix, solvers, AmgConfig, AmgPrecondPlugin,
    SelectionHints, SolverOptions, SolverPlan,
};

const DEFAULT_LLT_ID: &str = "solver.faer_llt";
const DEFAULT_LU_ID: &str = "solver.faer_lu";
const DEFAULT_PCG_ID: &str = "solver.pcg";

/// Error domain for L2 pure-math micro-operators.
pub const DOMAIN_MATH_OPS: &str = "plugin.solvers.ops";

fn math_op_err(code: impl Into<String>, msg: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(ErrorDomain::new(DOMAIN_MATH_OPS).as_str(), code, msg)
}

fn slot_in<'a>(ctx: &'a OperatorContext<'_>, key: &str, default: &'a str) -> &'a str {
    ctx.inputs.get(key).map(String::as_str).unwrap_or(default)
}

fn slot_out<'a>(ctx: &'a OperatorContext<'_>, key: &str, default: &'a str) -> &'a str {
    ctx.outputs.get(key).map(String::as_str).unwrap_or(default)
}

fn param_str<'a>(params: &'a Value, key: &str, default: &'a str) -> &'a str {
    params.get(key).and_then(Value::as_str).unwrap_or(default)
}

fn param_bool(params: &Value, key: &str, default: bool) -> bool {
    params.get(key).and_then(Value::as_bool).unwrap_or(default)
}

fn param_usize(params: &Value, key: &str, default: usize) -> usize {
    params
        .get(key)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(default)
}

fn param_f64(params: &Value, key: &str, default: f64) -> f64 {
    params.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn parse_precond_choice(s: &str) -> KernelResult<PrecondChoice> {
    match s.trim().to_ascii_lowercase().as_str() {
        "identity" | "none" | "precond.identity" => Ok(PrecondChoice::Identity),
        "jacobi" | "diag" | "precond.jacobi" => Ok(PrecondChoice::Jacobi),
        "ic0" | "precond.ic0" => Ok(PrecondChoice::Ic0),
        "ilu0" | "precond.ilu0" => Ok(PrecondChoice::Ilu0),
        "amg" | "sa_amg" | "precond.amg" => Ok(PrecondChoice::Amg),
        other => Err(math_op_err(
            ErrorCode::INVALID_ARGUMENT,
            format!("Unknown preconditioner choice '{other}'"),
        )),
    }
}

fn build_precond_from_csc(
    matrix: &CscMatrix,
    choice: PrecondChoice,
) -> KernelResult<Arc<dyn Preconditioner>> {
    match choice {
        PrecondChoice::Identity => Ok(Arc::new(IdentityPreconditioner)),
        PrecondChoice::Amg => Ok(Arc::new(AmgPrecondPlugin::try_from_csc(
            matrix,
            AmgConfig::default(),
        )?)),
        #[cfg(feature = "backend-faer")]
        PrecondChoice::Jacobi => Ok(Arc::new(crate::JacobiPrecondPlugin::try_from_csc(matrix)?)),
        #[cfg(feature = "backend-faer")]
        PrecondChoice::Ic0 => Ok(Arc::new(crate::Ic0PrecondPlugin::try_from_csc(matrix)?)),
        #[cfg(feature = "backend-faer")]
        PrecondChoice::Ilu0 => Ok(Arc::new(crate::Ilu0PrecondPlugin::try_from_csc(matrix)?)),
        #[cfg(not(feature = "backend-faer"))]
        PrecondChoice::Jacobi | PrecondChoice::Ic0 | PrecondChoice::Ilu0 => Err(math_op_err(
            ErrorCode::PLUGIN_NOT_FOUND,
            format!(
                "Preconditioner '{}' requires the `backend-faer` feature on `plugin-solvers`",
                choice.plugin_id()
            ),
        )),
    }
}

fn resolve_direct_solver_id(params: &Value, storage: MatrixStorage) -> String {
    let raw = param_str(params, "solver", "");
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => match storage {
            MatrixStorage::General => DEFAULT_LU_ID.to_string(),
            MatrixStorage::SymmetricLower | MatrixStorage::SymmetricUpper => {
                DEFAULT_LLT_ID.to_string()
            }
        },
        "llt" | "cholesky" | "faer_llt" => DEFAULT_LLT_ID.to_string(),
        "lu" | "faer_lu" => DEFAULT_LU_ID.to_string(),
        other => other.to_string(),
    }
}

/// Ranked matrix-driven solver plan artifact stored in `StateBag` by `solver.select` / `solver.auto`.
#[derive(Debug, Clone)]
pub struct MathSolverPlanArtifact(pub SolverPlan);

impl StateArtifact for MathSolverPlanArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.plan"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + 512
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Pure-L2 Stage 1 direct solver micro-operator (`solver.analyze`):
/// `ReducedSystemArtifact` -> reusable `SymbolicFactorArtifact` in `StateBag`.
#[derive(Debug, Default)]
pub struct MathSolverAnalyzeOperator;

impl WorkflowOperator for MathSolverAnalyzeOperator {
    fn op_id(&self) -> &str {
        "solver.analyze"
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "algebra.reduced_system");
        let out_slot = slot_out(ctx, "symbolic", "solver.symbolic").to_string();
        let reduced = ctx
            .state_bag
            .get::<ReducedSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'solver.analyze' missing ReducedSystemArtifact in '{alg_slot}'"),
                )
            })?
            .0
            .clone();

        let solver_id = resolve_direct_solver_id(ctx.params, reduced.matrix.storage());
        let reuse = param_bool(ctx.params, "reuse", true);
        let dim = reduced.matrix.nrows();
        let nnz = reduced.matrix.nnz();
        let storage = reduced.matrix.storage();

        if reuse {
            if let Some(existing) = ctx.state_bag.get::<SymbolicFactorArtifact>(&out_slot) {
                if existing.solver_id == solver_id
                    && existing.pattern_version == reduced.versions.pattern
                    && existing.dim == dim
                    && existing.nnz == nnz
                    && existing.storage == storage
                {
                    return Ok(json!({
                        "solver_id": solver_id,
                        "reused": true,
                        "dim": dim,
                        "nnz": nnz,
                        "slot": out_slot,
                    }));
                }
            }
        }

        let opts = SolverOptions::new(
            param_bool(ctx.params, "deterministic", true),
            param_usize(ctx.params, "threads", 1).max(1),
        );
        let solver: Arc<dyn kits::algebra::LinearSolver> =
            Arc::from(solvers().direct(&solver_id, opts)?);
        let sym: Arc<dyn kits::algebra::SymbolicFactor> =
            Arc::from(solver.analyze(&reduced.matrix.pattern(), reduced.versions.pattern)?);

        ctx.state_bag.insert(
            out_slot.clone(),
            Arc::new(SymbolicFactorArtifact {
                solver_id: solver_id.clone(),
                pattern_version: reduced.versions.pattern,
                constraint_sig: 0,
                dim,
                nnz,
                storage,
                solver,
                symbolic: sym,
                reused: false,
            }),
        );

        Ok(json!({
            "solver_id": solver_id,
            "reused": false,
            "dim": dim,
            "nnz": nnz,
            "slot": out_slot,
        }))
    }
}

/// Pure-L2 Stage 2 direct solver micro-operator (`solver.factorize`):
/// `(ReducedSystemArtifact, SymbolicFactorArtifact)` -> reusable `NumericFactorArtifact`.
#[derive(Debug, Default)]
pub struct MathSolverFactorizeOperator;

impl WorkflowOperator for MathSolverFactorizeOperator {
    fn op_id(&self) -> &str {
        "solver.factorize"
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "algebra.reduced_system");
        let sym_slot = slot_in(ctx, "symbolic", "solver.symbolic");
        let out_slot = slot_out(ctx, "numeric", "solver.numeric").to_string();

        let reduced = ctx
            .state_bag
            .get::<ReducedSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'solver.factorize' missing ReducedSystemArtifact in '{alg_slot}'"),
                )
            })?
            .0
            .clone();
        let sym_art = ctx
            .state_bag
            .get::<SymbolicFactorArtifact>(sym_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'solver.factorize' missing SymbolicFactorArtifact in '{sym_slot}'"),
                )
            })?
            .clone();

        let reuse = param_bool(ctx.params, "reuse", true);
        let dim = reduced.matrix.nrows();
        let nnz = reduced.matrix.nnz();
        let storage = reduced.matrix.storage();

        if reuse {
            if let Some(existing) = ctx.state_bag.get::<NumericFactorArtifact>(&out_slot) {
                if existing.solver_id == sym_art.solver_id
                    && existing.pattern_version == reduced.versions.pattern
                    && existing.numeric_version == reduced.versions.numeric
                    && existing.dim == dim
                    && existing.nnz == nnz
                    && existing.storage == storage
                {
                    return Ok(json!({
                        "solver_id": existing.solver_id,
                        "reused": true,
                        "dim": dim,
                        "nnz": nnz,
                        "slot": out_slot,
                    }));
                }
            }
        }

        let factor: Arc<dyn kits::algebra::NumericFactor> = Arc::from(sym_art.solver.factorize(
            sym_art.symbolic.as_ref(),
            &reduced.matrix,
            reduced.versions.numeric,
        )?);

        ctx.state_bag.insert(
            out_slot.clone(),
            Arc::new(NumericFactorArtifact {
                solver_id: sym_art.solver_id.clone(),
                pattern_version: reduced.versions.pattern,
                numeric_version: reduced.versions.numeric,
                constraint_sig: 0,
                dim,
                nnz,
                storage,
                reduced_matrix: reduced.matrix,
                factor,
                symbolic_reused: sym_art.reused,
                reused: false,
            }),
        );

        Ok(json!({
            "solver_id": sym_art.solver_id,
            "reused": false,
            "dim": dim,
            "nnz": nnz,
            "slot": out_slot,
        }))
    }
}

/// Pure-L2 Stage 3 direct solver micro-operator (`solver.solve`):
/// `(ReducedSystemArtifact, NumericFactorArtifact)` -> `LinearSolutionArtifact`.
#[derive(Debug, Default)]
pub struct MathSolverSolveOperator;

impl WorkflowOperator for MathSolverSolveOperator {
    fn op_id(&self) -> &str {
        "solver.solve"
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "algebra.reduced_system");
        let num_slot = slot_in(ctx, "numeric", "solver.numeric");
        let out_slot = slot_out(ctx, "solution", "solver.solution").to_string();

        let reduced = ctx
            .state_bag
            .get::<ReducedSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'solver.solve' missing ReducedSystemArtifact in '{alg_slot}'"),
                )
            })?
            .0
            .clone();
        let num_art = ctx
            .state_bag
            .get::<NumericFactorArtifact>(num_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'solver.solve' missing NumericFactorArtifact in '{num_slot}'"),
                )
            })?
            .clone();

        let mut u = vec![0.0_f64; reduced.rhs.len()];
        num_art.factor.solve(&reduced.rhs, &mut u)?;
        let berr = linear_backward_error(&num_art.reduced_matrix, &u, &reduced.rhs)?;

        ctx.state_bag.insert(
            out_slot.clone(),
            Arc::new(LinearSolutionArtifact {
                subcase_id: reduced.subcase_id,
                u_red: u,
                backward_error: berr,
                symbolic_reused: num_art.symbolic_reused,
                factorization_reused: num_art.reused,
                versions: reduced.versions,
                preload_cache_hit: None,
            }),
        );

        Ok(json!({
            "solver_id": num_art.solver_id,
            "backward_error": berr,
            "slot": out_slot,
        }))
    }
}

/// Pure-L2 preconditioner setup micro-operator (`precond.setup`).
#[derive(Debug, Default)]
pub struct MathPrecondSetupOperator;

impl WorkflowOperator for MathPrecondSetupOperator {
    fn op_id(&self) -> &str {
        "precond.setup"
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "algebra.reduced_system");
        let out_slot = slot_out(ctx, "precond", "solver.precond").to_string();

        let reduced = ctx
            .state_bag
            .get::<ReducedSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'precond.setup' missing ReducedSystemArtifact in '{alg_slot}'"),
                )
            })?
            .0
            .clone();

        let choice = parse_precond_choice(param_str(ctx.params, "precond", "amg"))?;
        let precond_id = choice.plugin_id().to_string();
        let reuse = param_bool(ctx.params, "reuse", true);
        let dim = reduced.matrix.nrows();
        let nnz = reduced.matrix.nnz();
        let storage = reduced.matrix.storage();

        if reuse {
            if let Some(existing) = ctx.state_bag.get::<PreconditionerArtifact>(&out_slot) {
                if existing.precond_id == precond_id
                    && existing.pattern_version == reduced.versions.pattern
                    && existing.numeric_version == reduced.versions.numeric
                    && existing.dim == dim
                    && existing.nnz == nnz
                    && existing.storage == storage
                {
                    return Ok(json!({
                        "precond_id": precond_id,
                        "reused": true,
                        "dim": dim,
                        "slot": out_slot,
                    }));
                }
            }
        }

        let precond = build_precond_from_csc(&reduced.matrix, choice)?;
        ctx.state_bag.insert(
            out_slot.clone(),
            Arc::new(PreconditionerArtifact {
                precond_id: precond_id.clone(),
                pattern_version: reduced.versions.pattern,
                numeric_version: reduced.versions.numeric,
                constraint_sig: 0,
                dim,
                nnz,
                storage,
                precond,
                reused: false,
            }),
        );

        Ok(json!({
            "precond_id": precond_id,
            "reused": false,
            "dim": dim,
            "slot": out_slot,
        }))
    }
}

/// Pure-L2 iterative Krylov micro-operator (`solver.iterative`).
#[derive(Debug, Default)]
pub struct MathSolverIterativeOperator;

impl WorkflowOperator for MathSolverIterativeOperator {
    fn op_id(&self) -> &str {
        "solver.iterative"
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "algebra.reduced_system");
        let precond_slot = slot_in(ctx, "precond", "solver.precond");
        let out_slot = slot_out(ctx, "solution", "solver.solution").to_string();

        let reduced = ctx
            .state_bag
            .get::<ReducedSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'solver.iterative' missing ReducedSystemArtifact in '{alg_slot}'"),
                )
            })?
            .0
            .clone();

        let solver_id = param_str(ctx.params, "solver", DEFAULT_PCG_ID).to_string();
        let mut opts = SolverOptions::new(
            param_bool(ctx.params, "deterministic", true),
            param_usize(ctx.params, "threads", 1).max(1),
        );
        opts.restart = param_usize(ctx.params, "restart", 50);
        let tol = param_f64(ctx.params, "tol", 1e-10);
        let max_iters = param_usize(ctx.params, "max_iters", 2000);
        let iter_solver = solvers().iterative(&solver_id, opts)?;
        let precond_art = ctx.state_bag.get::<PreconditionerArtifact>(precond_slot).cloned();
        let precond_arc = precond_art.as_ref().map(|p| Arc::clone(&p.precond));

        let mut u = vec![0.0_f64; reduced.rhs.len()];
        let stats = iter_solver.solve_assembled(
            &reduced.matrix,
            precond_arc,
            &reduced.rhs,
            &mut u,
            tol,
            max_iters,
        )?;
        let berr = linear_backward_error(&reduced.matrix, &u, &reduced.rhs)?;

        ctx.state_bag.insert(
            out_slot.clone(),
            Arc::new(LinearSolutionArtifact {
                subcase_id: reduced.subcase_id,
                u_red: u,
                backward_error: berr,
                symbolic_reused: false,
                factorization_reused: precond_art.is_some(),
                versions: reduced.versions,
                preload_cache_hit: None,
            }),
        );

        Ok(json!({
            "solver_id": solver_id,
            "iterations": stats.iterations,
            "backward_error": berr,
            "slot": out_slot,
        }))
    }
}

/// Pure-L2 matrix-feature adaptive solver selector (`solver.select`).
#[derive(Debug, Default)]
pub struct MathSolverSelectOperator;

impl WorkflowOperator for MathSolverSelectOperator {
    fn op_id(&self) -> &str {
        "solver.select"
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "algebra.reduced_system");
        let out_slot = slot_out(ctx, "plan", "solver.plan").to_string();

        let reduced = ctx
            .state_bag
            .get::<ReducedSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'solver.select' missing ReducedSystemArtifact in '{alg_slot}'"),
                )
            })?;

        let hints = SelectionHints {
            expected_rhs_count: param_usize(ctx.params, "num_rhs", 1).max(1),
            thread_budget: param_usize(ctx.params, "threads", 1).max(1),
            deterministic: param_bool(ctx.params, "deterministic", true),
            tol: param_f64(ctx.params, "tol", 1e-10),
            max_iters: param_usize(ctx.params, "max_iters", 2000),
            restart: param_usize(ctx.params, "restart", 50),
            ..Default::default()
        };
        let plan = select_solver_for_matrix(&reduced.0.matrix, &hints)?;
        let val = serde_json::to_value(&plan).map_err(|e| {
            math_op_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Failed to serialize SolverPlan: {e}"),
            )
        })?;
        ctx.state_bag
            .insert(out_slot, Arc::new(MathSolverPlanArtifact(plan)));
        Ok(val)
    }
}

/// Pure-L2 adaptive auto-solver with automatic fallback (`solver.auto`).
#[derive(Debug, Default)]
pub struct MathSolverAutoOperator;

impl WorkflowOperator for MathSolverAutoOperator {
    fn op_id(&self) -> &str {
        "solver.auto"
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let alg_slot = slot_in(ctx, "algebraic", "algebra.reduced_system");
        let out_slot = slot_out(ctx, "solution", "solver.solution").to_string();
        let plan_slot = slot_out(ctx, "plan", "solver.plan").to_string();

        let reduced = ctx
            .state_bag
            .get::<ReducedSystemArtifact>(alg_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'solver.auto' missing ReducedSystemArtifact in '{alg_slot}'"),
                )
            })?
            .0
            .clone();

        let hints = SelectionHints {
            expected_rhs_count: param_usize(ctx.params, "num_rhs", 1).max(1),
            thread_budget: param_usize(ctx.params, "threads", 1).max(1),
            deterministic: param_bool(ctx.params, "deterministic", true),
            tol: param_f64(ctx.params, "tol", 1e-10),
            max_iters: param_usize(ctx.params, "max_iters", 2000),
            restart: param_usize(ctx.params, "restart", 50),
            ..Default::default()
        };
        let mut u = vec![0.0_f64; reduced.rhs.len()];
        let report = auto_solve_csc(&reduced.matrix, &reduced.rhs, &mut u, &hints)?;
        let val = serde_json::to_value(&report).map_err(|e| {
            math_op_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Failed to serialize AutoSolveReport: {e}"),
            )
        })?;
        ctx.state_bag
            .insert(plan_slot, Arc::new(MathSolverPlanArtifact(report.plan)));
        ctx.state_bag.insert(
            out_slot,
            Arc::new(LinearSolutionArtifact {
                subcase_id: reduced.subcase_id,
                u_red: u,
                backward_error: report.backward_error,
                symbolic_reused: false,
                factorization_reused: false,
                versions: reduced.versions,
                preload_cache_hit: None,
            }),
        );
        Ok(val)
    }
}

/// Pure-L2 spatial point-cloud field transfer micro-operator (`transfer.map_field`).
#[derive(Debug, Default)]
pub struct MathTransferMapFieldOperator;

impl WorkflowOperator for MathTransferMapFieldOperator {
    fn op_id(&self) -> &str {
        "transfer.map_field"
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let src_slot = slot_in(ctx, "source", "transfer.source");
        let dst_slot = slot_in(ctx, "target_points", "transfer.target");
        let out_slot = slot_out(ctx, "mapped", "transfer.mapped_field").to_string();

        let src = ctx
            .state_bag
            .get::<PointCloudFieldArtifact>(src_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'transfer.map_field' missing source PointCloudFieldArtifact in '{src_slot}'"),
                )
            })?
            .clone();
        let dst = ctx
            .state_bag
            .get::<PointCloudFieldArtifact>(dst_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'transfer.map_field' missing target PointCloudFieldArtifact in '{dst_slot}'"),
                )
            })?;

        let method = match param_str(ctx.params, "method", "inverse_distance")
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "nearest" => TransferMethod::Nearest,
            "shepard" | "shepard_radius" => TransferMethod::ShepardRadius {
                radius: param_f64(ctx.params, "radius", 1.0),
                power: param_f64(ctx.params, "power", 2.0),
            },
            _ => TransferMethod::InverseDistance {
                k: param_usize(ctx.params, "k", 4).max(1),
                power: param_f64(ctx.params, "power", 2.0),
            },
        };
        let dst_name = param_str(ctx.params, "field_name", "mapped_field");
        let dst_loc = ctx
            .params
            .get("location")
            .and_then(Value::as_str)
            .map(LocationTag::new)
            .unwrap_or_else(|| dst.field.meta().location.clone());

        let plan = FieldTransferPlan::build(&src.points, &dst.points, method)?;
        let (mapped_buf, report) = plan.apply(&src.field, dst_name, dst_loc)?;
        let out_json = serde_json::to_value(&report).map_err(|e| {
            math_op_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Failed to serialize TransferReport: {e}"),
            )
        })?;
        ctx.state_bag.insert(
            out_slot,
            Arc::new(FieldBufferArtifact {
                field: mapped_buf,
                transfer_report: Some(report),
            }),
        );
        Ok(out_json)
    }
}

/// Pure-L2 bound-constrained L-BFGS-B optimization micro-operator (`optim.lbfgsb`).
///
/// Reads [`OptimProblemArtifact`] from `inputs["problem"]` (default `"optim.problem"`),
/// runs [`LbfgsbOptimizer::minimize_objective`], and writes [`OptimResultArtifact`] to
/// `outputs["result"]` (default `"optim.result"`).
#[derive(Debug, Default)]
pub struct MathOptimLbfgsbOperator;

impl WorkflowOperator for MathOptimLbfgsbOperator {
    fn op_id(&self) -> &str {
        OPTIM_LBFGSB_ID
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let prob_slot = slot_in(ctx, "problem", "optim.problem");
        let out_slot = slot_out(ctx, "result", "optim.result").to_string();

        let prob = ctx
            .state_bag
            .get::<OptimProblemArtifact>(prob_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'optim.lbfgsb' missing OptimProblemArtifact in '{prob_slot}'"),
                )
            })?
            .clone();

        let defaults = LbfgsbConfig::default();
        let cfg = LbfgsbConfig {
            memory: param_usize(ctx.params, "memory", defaults.memory),
            max_iters: param_usize(ctx.params, "max_iters", defaults.max_iters),
            grad_tol: param_f64(ctx.params, "grad_tol", defaults.grad_tol),
            f_tol: param_f64(ctx.params, "f_tol", defaults.f_tol),
            c1: param_f64(ctx.params, "c1", defaults.c1),
            c2: param_f64(ctx.params, "c2", defaults.c2),
            max_ls_evals: param_usize(ctx.params, "max_ls_evals", defaults.max_ls_evals),
            record_history: param_bool(ctx.params, "record_history", defaults.record_history),
        };
        let optimizer = LbfgsbOptimizer::new(cfg)?;
        let result = optimizer.minimize_objective(
            &prob.x0,
            &prob.lower,
            &prob.upper,
            prob.objective.as_ref(),
        )?;

        let summary = json!({
            "converged": result.converged,
            "iterations": result.iterations,
            "f_val": result.f_val,
            "grad_norm": result.grad_norm,
            "func_evals": result.func_evals,
            "slot": out_slot,
        });
        ctx.state_bag
            .insert(out_slot, Arc::new(OptimResultArtifact(result)));
        Ok(summary)
    }
}

/// Pure-L2 Svanberg (1987) MMA outer-step micro-operator (`optim.mma`).
///
/// Reads [`MmaStepInputArtifact`] from `inputs["input"]` (default `"optim.mma_input"`),
/// loads or initializes stateful [`MmaStateArtifact`] in `inputs["state"]` / `outputs["state"]`
/// (default `"optim.mma_state"`), executes one MMA step, and stores [`MmaResultArtifact`] in
/// `outputs["result"]` (default `"optim.mma_result"`).
#[derive(Debug, Default)]
pub struct MathOptimMmaOperator;

impl WorkflowOperator for MathOptimMmaOperator {
    fn op_id(&self) -> &str {
        OPTIM_MMA_ID
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let input_slot = slot_in(ctx, "input", "optim.mma_input");
        let state_in_slot = slot_in(ctx, "state", "optim.mma_state");
        let state_out_slot = slot_out(ctx, "state", state_in_slot).to_string();
        let out_slot = slot_out(ctx, "result", "optim.mma_result").to_string();

        let step_input = ctx
            .state_bag
            .get::<MmaStepInputArtifact>(input_slot)
            .ok_or_else(|| {
                math_op_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Operator 'optim.mma' missing MmaStepInputArtifact in '{input_slot}'"),
                )
            })?
            .0
            .clone();

        let reset = param_bool(ctx.params, "reset", false);
        let mut optimizer = if !reset {
            if let Some(existing) = ctx.state_bag.get::<MmaStateArtifact>(state_in_slot) {
                existing.0.clone()
            } else {
                build_mma_from_params(ctx.params, step_input.x.len(), step_input.g.len())?
            }
        } else {
            build_mma_from_params(ctx.params, step_input.x.len(), step_input.g.len())?
        };

        let result = optimizer.step(&step_input)?;
        let summary = json!({
            "outer_iter": result.outer_iter,
            "step_norm": result.step_norm,
            "kkt_norm": result.kkt_norm,
            "dual_grad_norm": result.dual_grad_norm,
            "dual_iters": result.dual_iters,
            "dual_converged": result.dual_converged,
            "max_constraint_violation": result.max_constraint_violation,
            "state_slot": state_out_slot,
            "slot": out_slot,
        });

        ctx.state_bag
            .insert(state_out_slot, Arc::new(MmaStateArtifact(optimizer)));
        ctx.state_bag
            .insert(out_slot, Arc::new(MmaResultArtifact(result)));
        Ok(summary)
    }
}

fn build_mma_from_params(params: &Value, n: usize, m: usize) -> KernelResult<MmaOptimizer> {
    let defaults = MmaConfig::default();
    let cfg = MmaConfig {
        asy_init: param_f64(params, "asy_init", defaults.asy_init),
        asy_incr: param_f64(params, "asy_incr", defaults.asy_incr),
        asy_decr: param_f64(params, "asy_decr", defaults.asy_decr),
        asy_min_factor: param_f64(params, "asy_min_factor", defaults.asy_min_factor),
        asy_max_factor: param_f64(params, "asy_max_factor", defaults.asy_max_factor),
        move_limit: param_f64(params, "move_limit", defaults.move_limit),
        albefa: param_f64(params, "albefa", defaults.albefa),
        raa0: param_f64(params, "raa0", defaults.raa0),
        c_penalty: param_f64(params, "c_penalty", defaults.c_penalty),
        d_penalty: param_f64(params, "d_penalty", defaults.d_penalty),
        auto_scale_penalty: param_bool(params, "auto_scale_penalty", defaults.auto_scale_penalty),
        dual_tol: param_f64(params, "dual_tol", defaults.dual_tol),
        dual_max_iters: param_usize(params, "dual_max_iters", defaults.dual_max_iters),
    };
    MmaOptimizer::new(n, m, cfg)
}

/// Registers all 10 pure-L2 math, field-transfer, and optimization micro-operators into an L1
/// [`OperatorRegistry`].
pub fn register_math_operators(registry: &mut OperatorRegistry) {
    let _ = registry.register(Arc::new(MathSolverAnalyzeOperator));
    let _ = registry.register(Arc::new(MathSolverFactorizeOperator));
    let _ = registry.register(Arc::new(MathSolverSolveOperator));
    let _ = registry.register(Arc::new(MathPrecondSetupOperator));
    let _ = registry.register(Arc::new(MathSolverIterativeOperator));
    let _ = registry.register(Arc::new(MathSolverSelectOperator));
    let _ = registry.register(Arc::new(MathSolverAutoOperator));
    let _ = registry.register(Arc::new(MathTransferMapFieldOperator));
    let _ = registry.register(Arc::new(MathOptimLbfgsbOperator));
    let _ = registry.register(Arc::new(MathOptimMmaOperator));
}

#[cfg(all(test, feature = "backend-faer", feature = "backend-krylov"))]
mod tests {
    use super::*;
    use kernel::data_plane::FieldBuffer;
    use kernel::operator::{MicroPipeline, PipelineStep};
    use kernel::pass::VersionChain;
    use kernel::plugin::{ExpectedDefiniteness, Symmetry, SystemProperties};
    use kernel::session::CancellationToken;
    use kernel::state_bag::StateBag;
    use kits::algebra::ReducedSystem;

    fn tridiag_spd(n: usize) -> CscMatrix {
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push((i, i, 4.0));
            if i + 1 < n {
                triplets.push((i + 1, i, -1.0));
            }
        }
        CscMatrix::from_triplets(n, n, MatrixStorage::SymmetricLower, &triplets).unwrap()
    }

    #[test]
    fn pure_l2_micro_pipeline_reuses_factors_and_maps_fields_without_control_or_fem() {
        let mut reg = OperatorRegistry::with_core_builtins();
        register_math_operators(&mut reg);

        let n = 16usize;
        let v0 = VersionChain::new();
        let mat = tridiag_spd(n);
        let rhs1: Vec<f64> = (1..=n).map(|i| i as f64).collect();
        let mut props = SystemProperties::default();
        props.symmetry = Symmetry::Symmetric;
        props.expected_definiteness = ExpectedDefiniteness::PositiveDefinite;
        props.storage = MatrixStorage::SymmetricLower;

        let mut bag = StateBag::new();
        bag.insert(
            "algebra.reduced_system",
            Arc::new(ReducedSystemArtifact(ReducedSystem {
                versions: v0,
                subcase_id: 1,
                matrix: mat.clone(),
                rhs: rhs1,
                properties: props.clone(),
                active_dof_count: n,
            })),
        );

        let mut pipe = MicroPipeline::new("l2_direct_3stage");
        pipe.push(PipelineStep::new("a", "solver.analyze"))
            .push(PipelineStep::new("f", "solver.factorize"))
            .push(PipelineStep::new("s", "solver.solve"));
        let cancel = CancellationToken::new();
        let out1 = pipe.execute(&reg, &mut bag, &cancel).unwrap();
        assert_eq!(out1["a"]["reused"], json!(false));
        assert_eq!(out1["f"]["reused"], json!(false));
        assert!(out1["s"]["backward_error"].as_f64().unwrap() < 1e-14);

        // Bump RHS only -> analyze & factorize both HIT zero-copy Arc reuse!
        let v1 = v0.bump_rhs_only();
        bag.insert(
            "algebra.reduced_system",
            Arc::new(ReducedSystemArtifact(ReducedSystem {
                versions: v1,
                subcase_id: 2,
                matrix: mat,
                rhs: vec![1.0; n],
                properties: props,
                active_dof_count: n,
            })),
        );
        let out2 = pipe.execute(&reg, &mut bag, &cancel).unwrap();
        assert_eq!(out2["a"]["reused"], json!(true));
        assert_eq!(out2["f"]["reused"], json!(true));
        assert!(out2["s"]["backward_error"].as_f64().unwrap() < 1e-14);

        // Verify `transfer.map_field` runs standalone inside L2 with zero FEM/control!
        let src_pts: Arc<[[f64; 3]]> = Arc::from(vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]);
        let dst_pts: Arc<[[f64; 3]]> = Arc::from(vec![[0.5, 0.0, 0.0]]);
        bag.insert(
            "transfer.source",
            Arc::new(PointCloudFieldArtifact {
                points: src_pts,
                field: FieldBuffer::new_f64(
                    "T",
                    vec![2],
                    LocationTag::new("Cell"),
                    None,
                    vec![100.0, 200.0],
                )
                .unwrap(),
            }),
        );
        bag.insert(
            "transfer.target",
            Arc::new(PointCloudFieldArtifact {
                points: dst_pts,
                field: FieldBuffer::new_f64(
                    "dummy",
                    vec![1],
                    LocationTag::new("Node"),
                    None,
                    vec![0.0],
                )
                .unwrap(),
            }),
        );
        let mut tpipe = MicroPipeline::new("l2_transfer");
        tpipe.push(PipelineStep::new("map", "transfer.map_field"));
        tpipe.execute(&reg, &mut bag, &cancel).unwrap();
        let mapped = bag
            .get::<FieldBufferArtifact>("transfer.mapped_field")
            .unwrap();
        assert!((mapped.field.as_f64_slice().unwrap()[0] - 150.0).abs() < 1e-12);
    }
}

#[cfg(test)]
mod optim_op_tests {
    use super::*;
    use crate::optim::{MmaStepInput, OptimObjective};
    use kernel::operator::{MicroPipeline, PipelineStep};
    use kernel::session::CancellationToken;
    use kernel::state_bag::StateBag;

    struct BoundedQuadObj;

    impl OptimObjective for BoundedQuadObj {
        fn eval(&self, x: &[f64]) -> KernelResult<(f64, Vec<f64>)> {
            let f = 0.5 * (x[0] - 2.5).powi(2) + 0.5 * (x[1] + 1.5).powi(2);
            let g = vec![x[0] - 2.5, x[1] + 1.5];
            Ok((f, g))
        }
    }

    #[test]
    fn pure_l2_optim_micro_operators_execute_without_third_party_backends() {
        let mut reg = OperatorRegistry::with_core_builtins();
        register_math_operators(&mut reg);

        let mut bag = StateBag::new();
        bag.insert(
            "optim.problem",
            Arc::new(OptimProblemArtifact {
                x0: vec![0.0, 0.0],
                lower: vec![-1.0, -1.0],
                upper: vec![1.0, 1.0],
                objective: Arc::new(BoundedQuadObj),
            }),
        );

        let mut pipe = MicroPipeline::new("l2_lbfgsb_pipe");
        pipe.push(
            PipelineStep::new("opt", OPTIM_LBFGSB_ID).with_params(json!({ "grad_tol": 1e-10 })),
        );
        let cancel = CancellationToken::new();
        let out = pipe.execute(&reg, &mut bag, &cancel).unwrap();
        assert_eq!(out["opt"]["converged"], json!(true));
        let res = bag.get::<OptimResultArtifact>("optim.result").unwrap();
        assert!((res.0.x[0] - 1.0).abs() < 1e-10);
        assert!((res.0.x[1] - (-1.0)).abs() < 1e-10);

        // Stateful optim.mma micro-operator loop on min x0^2 + x1^2 s.t. 1 - x0 - x1 <= 0
        let mut mma_pipe = MicroPipeline::new("l2_mma_step");
        mma_pipe.push(
            PipelineStep::new("mma", OPTIM_MMA_ID).with_params(json!({ "move_limit": 0.5 })),
        );
        let mut x = vec![2.0, 3.0];
        for _ in 0..40 {
            let input = MmaStepInput {
                x: x.clone(),
                x_min: vec![0.0, 0.0],
                x_max: vec![5.0, 5.0],
                f0: x[0] * x[0] + x[1] * x[1],
                df0_dx: vec![2.0 * x[0], 2.0 * x[1]],
                g: vec![1.0 - x[0] - x[1]],
                dg_dx: vec![vec![-1.0, -1.0]],
            };
            bag.insert("optim.mma_input", Arc::new(MmaStepInputArtifact(input)));
            mma_pipe.execute(&reg, &mut bag, &cancel).unwrap();
            let mres = bag.get::<MmaResultArtifact>("optim.mma_result").unwrap();
            x = mres.0.x_next.clone();
        }
        assert!((x[0] - 0.5).abs() < 1e-3, "x0={}", x[0]);
        assert!((x[1] - 0.5).abs() < 1e-3, "x1={}", x[1]);
    }
}
