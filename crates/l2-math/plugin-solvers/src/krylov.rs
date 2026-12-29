//! Iterative Krylov linear solver adapters quarantined behind Cargo feature `backend-krylov`:
//! - `KrystPcgSolver` (`solver.pcg`, SPD symmetric systems + SPD/identity precond, via `kryst 4.3.0`)
//! - `KrystGmresSolver` (`solver.gmres`, general unsymmetric/indefinite systems, via `kryst 4.3.0`)
//! - `OxiblasMinresSolver` (`solver.minres`, symmetric SPD/indefinite systems + SPD/identity precond,
//!   via `oxiblas-sparse 0.2.4` — NEVER using `kryst`'s broken MINRES per #5!)

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::plugin::{
    CommSideEffect, ExpectedDefiniteness, PluginDescriptor, PluginLifecycle, PrecondRequirement,
    RuntimeNumericalDiagnostic, SolverCapability, Symmetry, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult, Suggestion};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use kits::algebra::{
    IterativeLinearSolver, IterativeSolveStats, LinearOperator, Preconditioner,
};
use kryst::error::KError;
use kryst::matrix::op::LinOp as KrystLinOp;
use kryst::parallel::{NoComm, UniverseComm};
use kryst::preconditioner::{PcSide, Preconditioner as KrystPreconditioner};
use kryst::solver::gmres::GmresSolver;
use kryst::solver::pcg::PcgSolver;
use kryst::solver::LinearSolver as KrystLinearSolver;
use kryst::utils::convergence::ConvergedReason;
use oxiblas_sparse::linalg::iterative::{minres, pminres, IterativeError};
use oxiblas_sparse::CsrMatrix as OxiCsrMatrix;
use serde::{Deserialize, Serialize};

/// Canonical plugin slot name for iterative linear solvers.
pub const ITERATIVE_SOLVER_SLOT: &str = "linear_solver";

pub const SOLVER_PCG_ID: &str = "solver.pcg";
pub const SOLVER_GMRES_ID: &str = "solver.gmres";
pub const SOLVER_MINRES_ID: &str = "solver.minres";

const MAX_MINRES_PROBE_DIM: usize = 2048;

pub fn pcg_solver_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_PCG_ID,
        ITERATIVE_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Preconditioned Conjugate Gradient (PCG) iterative solver backed by kryst 4.3 (SPD symmetric systems + SPD/identity preconditioner)",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "deterministic": { "type": "boolean", "default": true }
        },
        "additionalProperties": false
    });
    desc.provides = vec![
        ITERATIVE_SOLVER_SLOT.to_string(),
        SOLVER_PCG_ID.to_string(),
    ];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::from(["system_solution".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc.solver_capability = Some(SolverCapability {
        supported_symmetries: vec![Symmetry::Symmetric],
        supported_definiteness: vec![ExpectedDefiniteness::PositiveDefinite],
        supports_partial_pivoting: false,
        supports_block_2x2_pivoting: false,
        required_precond: PrecondRequirement::SymmetricPositiveDefinite,
        supported_storages: vec![
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ],
        supported_devices: vec![DeviceKind::Cpu],
        is_iterative: true,
    });
    desc
}

pub fn gmres_solver_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_GMRES_ID,
        ITERATIVE_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Restarted GMRES iterative solver backed by kryst 4.3 (General storage; supports unsymmetric & indefinite systems)",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "restart": { "type": "integer", "minimum": 1, "default": 30 },
            "deterministic": { "type": "boolean", "default": true }
        },
        "additionalProperties": false
    });
    desc.provides = vec![
        ITERATIVE_SOLVER_SLOT.to_string(),
        SOLVER_GMRES_ID.to_string(),
    ];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::from(["system_solution".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc.solver_capability = Some(SolverCapability {
        supported_symmetries: vec![Symmetry::Unsymmetric, Symmetry::Symmetric],
        supported_definiteness: vec![
            ExpectedDefiniteness::PositiveDefinite,
            ExpectedDefiniteness::PositiveSemiDefinite,
            ExpectedDefiniteness::Indefinite,
            ExpectedDefiniteness::Unknown,
        ],
        supports_partial_pivoting: false,
        supports_block_2x2_pivoting: false,
        required_precond: PrecondRequirement::Any,
        supported_storages: vec![MatrixStorage::General],
        supported_devices: vec![DeviceKind::Cpu],
        is_iterative: true,
    });
    desc
}

pub fn minres_solver_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_MINRES_ID,
        ITERATIVE_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Minimum Residual (MINRES/PMINRES) iterative solver backed by oxiblas-sparse 0.2 (symmetric SPD/indefinite systems + SPD/identity preconditioner)",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "symmetry_tol": { "type": "number", "minimum": 0.0, "default": 1e-12 }
        },
        "additionalProperties": false
    });
    desc.provides = vec![
        ITERATIVE_SOLVER_SLOT.to_string(),
        SOLVER_MINRES_ID.to_string(),
    ];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::from(["system_solution".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc.solver_capability = Some(SolverCapability {
        supported_symmetries: vec![Symmetry::Symmetric],
        supported_definiteness: vec![
            ExpectedDefiniteness::PositiveDefinite,
            ExpectedDefiniteness::PositiveSemiDefinite,
            ExpectedDefiniteness::Indefinite,
        ],
        supports_partial_pivoting: false,
        supports_block_2x2_pivoting: false,
        required_precond: PrecondRequirement::SymmetricPositiveDefinite,
        supported_storages: vec![
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ],
        supported_devices: vec![DeviceKind::Cpu],
        is_iterative: true,
    });
    desc
}

// ============================================================================
// Thin safe adapters bridging kits::LinearOperator / kits::Preconditioner to kryst
// ============================================================================
//
// `kryst::matrix::op::LinOp` requires `'static` (`Any`). We support:
// - `solve_with_arc(Arc<dyn LinearOperator>, Option<Arc<dyn Preconditioner>>, ...)`
//   for zero-probing matrix-free operators & preconditioners of arbitrary dimension.
// - `solve_csc(&CscMatrix, Option<Arc<dyn Preconditioner>>, ...)` for zero-probing CSC matrices.
// - `IterativeLinearSolver::solve(&dyn LinearOperator, Option<&dyn Preconditioner>, ...)`
//   using bounded probing (`n <= MAX_KRYST_BORROW_PROBE_DIM`) with zero `unsafe`.

const MAX_KRYST_BORROW_PROBE_DIM: usize = 512;

struct ArcLinearOpAdapter {
    op: std::sync::Arc<dyn LinearOperator>,
    last_err: Mutex<Option<DiagnosticError>>,
}

impl KrystLinOp for ArcLinearOpAdapter {
    type S = f64;

    fn dims(&self) -> (usize, usize) {
        (self.op.nrows(), self.op.ncols())
    }

    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        if let Err(err) = self.op.apply(x, y) {
            y.fill(f64::NAN);
            if let Ok(mut guard) = self.last_err.lock() {
                *guard = Some(err);
            }
        }
    }

    fn try_matvec(&self, x: &[f64], y: &mut [f64]) -> Result<(), KError> {
        self.op.apply(x, y).map_err(|err| {
            let msg = err.to_string();
            if let Ok(mut guard) = self.last_err.lock() {
                *guard = Some(err);
            }
            KError::InvalidInput(msg)
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct CscKrystOp {
    matrix: CscMatrix,
}

impl KrystLinOp for CscKrystOp {
    type S = f64;

    fn dims(&self) -> (usize, usize) {
        (self.matrix.nrows(), self.matrix.ncols())
    }

    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        if self.matrix.spmv(x, y).is_err() {
            y.fill(f64::NAN);
        }
    }

    fn try_matvec(&self, x: &[f64], y: &mut [f64]) -> Result<(), KError> {
        self.matrix
            .spmv(x, y)
            .map_err(|e| KError::InvalidInput(e.to_string()))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct ArcPrecondAdapter {
    dim: usize,
    pc: std::sync::Arc<dyn Preconditioner>,
}

impl KrystPreconditioner for ArcPrecondAdapter {
    fn dims(&self) -> (usize, usize) {
        (self.dim, self.dim)
    }

    fn setup(&mut self, _a: &dyn KrystLinOp<S = f64>) -> Result<(), KError> {
        Ok(())
    }

    fn apply(&self, _side: PcSide, x: &[f64], y: &mut [f64]) -> Result<(), KError> {
        self.pc
            .apply(x, y)
            .map_err(|e| KError::InvalidInput(e.to_string()))
    }
}

/// Owned dense matrix representation of a small borrowed `&dyn Preconditioner` (`y = M^{-1} x`).
struct ProbedPrecondAdapter {
    dim: usize,
    /// Column-major `n x n` action of `M^{-1}`.
    cols: Vec<f64>,
}

impl ProbedPrecondAdapter {
    fn probe(pc: &dyn Preconditioner, n: usize, solver_id: &str) -> KernelResult<Self> {
        if n > MAX_KRYST_BORROW_PROBE_DIM {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "{}: borrowed &dyn Preconditioner probe limit ({}) exceeded for dim {}; use solve_with_arc for large systems",
                    solver_id, MAX_KRYST_BORROW_PROBE_DIM, n
                ),
            ));
        }
        let mut cols = vec![0.0_f64; n * n];
        let mut e_j = vec![0.0_f64; n];
        for j in 0..n {
            e_j[j] = 1.0;
            pc.apply(&e_j, &mut cols[j * n..(j + 1) * n])?;
            e_j[j] = 0.0;
        }
        Ok(Self { dim: n, cols })
    }
}

impl KrystPreconditioner for ProbedPrecondAdapter {
    fn dims(&self) -> (usize, usize) {
        (self.dim, self.dim)
    }

    fn setup(&mut self, _a: &dyn KrystLinOp<S = f64>) -> Result<(), KError> {
        Ok(())
    }

    fn apply(&self, _side: PcSide, x: &[f64], y: &mut [f64]) -> Result<(), KError> {
        let n = self.dim;
        y.fill(0.0);
        for j in 0..n {
            let xj = x[j];
            if xj != 0.0 {
                let col = &self.cols[j * n..(j + 1) * n];
                for i in 0..n {
                    y[i] += col[i] * xj;
                }
            }
        }
        Ok(())
    }
}

fn validate_iterative_inputs(
    solver_id: &str,
    nrows: usize,
    ncols: usize,
    device: DeviceKind,
    rhs: &[f64],
    x: &[f64],
    tol: f64,
) -> KernelResult<usize> {
    if device != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!("{} supports CPU only, got {:?}", solver_id, device),
        ));
    }
    if nrows != ncols {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!("{} requires a square operator, got {}x{}", solver_id, nrows, ncols),
        ));
    }
    if rhs.len() != nrows || x.len() != nrows {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "{} dimension mismatch: op {}x{}, rhs {}, x {}",
                solver_id,
                nrows,
                ncols,
                rhs.len(),
                x.len()
            ),
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("{} tolerance must be finite and > 0, got {}", solver_id, tol),
        ));
    }
    if rhs.iter().any(|v| !v.is_finite()) || x.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("{}: non-finite entry in rhs or initial guess x", solver_id),
        ));
    }
    Ok(nrows)
}

fn check_spd_preconditioner(solver_id: &str, precond: Option<&dyn Preconditioner>) -> KernelResult<()> {
    if let Some(pc) = precond {
        if !pc.is_spd() {
            let pc_id = pc.descriptor().id;
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "{} requires an SPD preconditioner (or None for identity), but '{}' is not guaranteed SPD",
                    solver_id, pc_id
                ),
            )
            .with_context_str("solver_id", solver_id)
            .with_context_str("precond_id", pc_id)
            .with_suggestion(
                Suggestion::new(
                    "use_preconditioner",
                    format!("Use SPD preconditioner 'precond.ic0' or 'precond.jacobi' with '{}'", solver_id),
                )
                .with_slot("preconditioner")
                .with_plugin("precond.ic0"),
            ));
        }
    }
    Ok(())
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

fn probe_op_to_csc(solver_id: &str, op: &dyn LinearOperator, max_dim: usize) -> KernelResult<CscMatrix> {
    let n = op.nrows();
    if n > max_dim {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "{}: borrowed &dyn LinearOperator probe limit ({}) exceeded for dim {}; use solve_with_arc / solve_csc",
                solver_id, max_dim, n
            ),
        ));
    }
    let mut col_ptrs = Vec::with_capacity(n + 1);
    col_ptrs.push(0usize);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    let mut e_j = vec![0.0_f64; n];
    let mut col = vec![0.0_f64; n];

    for j in 0..n {
        e_j[j] = 1.0;
        op.apply(&e_j, &mut col)?;
        e_j[j] = 0.0;
        for (r, &v) in col.iter().enumerate() {
            if !v.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("{}: non-finite operator entry at ({}, {})", solver_id, r, j),
                ));
            }
            if v != 0.0 {
                row_indices.push(r);
                values.push(v);
            }
        }
        col_ptrs.push(row_indices.len());
    }

    CscMatrix::try_new(
        n,
        n,
        MatrixStorage::General,
        DeviceKind::Cpu,
        col_ptrs,
        row_indices,
        values,
    )
}

fn check_kryst_outcome(
    solver_id: &str,
    stats: &kryst::utils::convergence::SolveStats<f64>,
    x: &[f64],
    true_res: f64,
    rhs_norm: f64,
    tol: f64,
) -> KernelResult<IterativeSolveStats> {
    if x.iter().any(|v| !v.is_finite()) || !true_res.is_finite() {
        return Err(RuntimeNumericalDiagnostic::IterativeBreakdown {
            backend: solver_id.to_string(),
            iteration: stats.iterations,
            residual: true_res,
            entity_context: BTreeMap::from([(
                "reason".to_string(),
                serde_json::Value::String(format!("{:?}", stats.reason)),
            )]),
        }
        .into_diagnostic_error());
    }

    let rel_res = if rhs_norm > 0.0 {
        true_res / rhs_norm
    } else {
        true_res
    };

    match stats.reason {
        ConvergedReason::ConvergedRtol
        | ConvergedReason::ConvergedAtol
        | ConvergedReason::ConvergedHappyBreakdown
        | ConvergedReason::ConvergedTrustRegion => Ok(IterativeSolveStats {
            iterations: stats.iterations,
            final_residual: rel_res,
            converged: rel_res <= tol * 10.0 || true_res <= 1e-14,
        }),
        ConvergedReason::DivergedMaxIts => Ok(IterativeSolveStats {
            iterations: stats.iterations,
            final_residual: rel_res,
            converged: rel_res <= tol,
        }),
        ConvergedReason::DivergedNan
        | ConvergedReason::DivergedInf
        | ConvergedReason::DivergedDtol
        | ConvergedReason::DivergedBreakdown
        | ConvergedReason::DivergedBreakdownBiCG
        | ConvergedReason::DivergedArnoldiRankLoss
        | ConvergedReason::DivergedReducedSystemSingular
        | _ => Err(RuntimeNumericalDiagnostic::IterativeBreakdown {
            backend: solver_id.to_string(),
            iteration: stats.iterations,
            residual: rel_res,
            entity_context: BTreeMap::from([(
                "kryst_reason".to_string(),
                serde_json::Value::String(format!("{:?}", stats.reason)),
            )]),
        }
        .into_diagnostic_error()),
    }
}

// ============================================================================
// 1. KrystPcgSolver (`solver.pcg` — SPD only, SPD/identity precond)
// ============================================================================

/// Configuration for `KrystPcgSolver`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KrystPcgConfig {
    /// Enables deterministic Kahan dot products in `kryst` (§3.6).
    pub deterministic: bool,
}

impl Default for KrystPcgConfig {
    fn default() -> Self {
        Self {
            deterministic: true,
        }
    }
}

/// Preconditioned Conjugate Gradient (`PCG`) iterative solver backed by `kryst 4.3.0`.
#[derive(Debug, Clone, Default)]
pub struct KrystPcgSolver {
    config: KrystPcgConfig,
}

impl KrystPcgSolver {
    pub fn new(config: KrystPcgConfig) -> Self {
        Self { config }
    }

    /// Zero-probe solve using `Arc<dyn LinearOperator>` and optional `Arc<dyn Preconditioner>`.
    pub fn solve_with_arc(
        &self,
        op: std::sync::Arc<dyn LinearOperator>,
        precond: Option<std::sync::Arc<dyn Preconditioner>>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        let n = validate_iterative_inputs(
            SOLVER_PCG_ID,
            op.nrows(),
            op.ncols(),
            op.device(),
            rhs,
            x,
            tol,
        )?;
        check_spd_preconditioner(SOLVER_PCG_ID, precond.as_deref())?;

        let rhs_norm = l2_norm(rhs);
        if n == 0 || rhs_norm == 0.0 {
            x.fill(0.0);
            return Ok(IterativeSolveStats {
                iterations: 0,
                final_residual: 0.0,
                converged: true,
            });
        }

        let op_adapter = ArcLinearOpAdapter {
            op: std::sync::Arc::clone(&op),
            last_err: Mutex::new(None),
        };
        let mut pc_adapter = precond.map(|pc| ArcPrecondAdapter { dim: n, pc });

        let mut pcg = PcgSolver::new(tol, max_iters).with_reproducible_dot(self.config.deterministic);
        pcg.set_tolerances(tol, 0.0, 1e8, max_iters);

        let comm = UniverseComm::NoComm(NoComm);
        let stats = KrystLinearSolver::solve(
            &mut pcg,
            &op_adapter,
            pc_adapter
                .as_mut()
                .map(|p| p as &mut dyn KrystPreconditioner),
            rhs,
            x,
            PcSide::Left,
            &comm,
            None,
            None,
        )
            .map_err(|e| {
                RuntimeNumericalDiagnostic::IterativeBreakdown {
                    backend: SOLVER_PCG_ID.to_string(),
                    iteration: 0,
                    residual: f64::NAN,
                    entity_context: BTreeMap::from([(
                        "kryst_error".to_string(),
                        serde_json::Value::String(e.to_string()),
                    )]),
                }
                .into_diagnostic_error()
            })?;

        if let Ok(guard) = op_adapter.last_err.lock() {
            if let Some(err) = guard.as_ref() {
                return Err(err.clone());
            }
        }

        let mut ax = vec![0.0_f64; n];
        op.apply(x, &mut ax)?;
        let true_res = ax
            .iter()
            .zip(rhs.iter())
            .map(|(a, b)| (b - a).powi(2))
            .sum::<f64>()
            .sqrt();
        check_kryst_outcome(SOLVER_PCG_ID, &stats, x, true_res, rhs_norm, tol)
    }

    /// Convenience solve directly on `&CscMatrix` without probing.
    pub fn solve_csc(
        &self,
        matrix: &CscMatrix,
        precond: Option<std::sync::Arc<dyn Preconditioner>>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        self.solve_with_arc(
            std::sync::Arc::new(matrix.clone()),
            precond,
            rhs,
            x,
            tol,
            max_iters,
        )
    }
}

impl IterativeLinearSolver for KrystPcgSolver {
    fn solve_assembled(
        &self,
        matrix: &CscMatrix,
        precond: Option<std::sync::Arc<dyn Preconditioner>>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        self.solve_csc(matrix, precond, rhs, x, tol, max_iters)
    }

    fn descriptor(&self) -> PluginDescriptor {
        let mut desc = pcg_solver_descriptor();
        desc.deterministic = self.config.deterministic;
        desc
    }

    fn solve(
        &self,
        op: &dyn LinearOperator,
        precond: Option<&dyn Preconditioner>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        let n = validate_iterative_inputs(
            SOLVER_PCG_ID,
            op.nrows(),
            op.ncols(),
            op.device(),
            rhs,
            x,
            tol,
        )?;
        check_spd_preconditioner(SOLVER_PCG_ID, precond)?;

        let rhs_norm = l2_norm(rhs);
        if n == 0 || rhs_norm == 0.0 {
            x.fill(0.0);
            return Ok(IterativeSolveStats {
                iterations: 0,
                final_residual: 0.0,
                converged: true,
            });
        }

        let csc = probe_op_to_csc(SOLVER_PCG_ID, op, MAX_KRYST_BORROW_PROBE_DIM)?;
        let kryst_op = CscKrystOp { matrix: csc };
        let mut pc_adapter = match precond {
            Some(pc) => Some(ProbedPrecondAdapter::probe(pc, n, SOLVER_PCG_ID)?),
            None => None,
        };

        let mut pcg = PcgSolver::new(tol, max_iters).with_reproducible_dot(self.config.deterministic);
        pcg.set_tolerances(tol, 0.0, 1e8, max_iters);

        let comm = UniverseComm::NoComm(NoComm);
        let stats = KrystLinearSolver::solve(
            &mut pcg,
            &kryst_op,
            pc_adapter
                .as_mut()
                .map(|p| p as &mut dyn KrystPreconditioner),
            rhs,
            x,
            PcSide::Left,
            &comm,
            None,
            None,
        )
            .map_err(|e| {
                RuntimeNumericalDiagnostic::IterativeBreakdown {
                    backend: SOLVER_PCG_ID.to_string(),
                    iteration: 0,
                    residual: f64::NAN,
                    entity_context: BTreeMap::from([(
                        "kryst_error".to_string(),
                        serde_json::Value::String(e.to_string()),
                    )]),
                }
                .into_diagnostic_error()
            })?;

        let mut ax = vec![0.0_f64; n];
        op.apply(x, &mut ax)?;
        let true_res = ax
            .iter()
            .zip(rhs.iter())
            .map(|(a, b)| (b - a).powi(2))
            .sum::<f64>()
            .sqrt();
        check_kryst_outcome(SOLVER_PCG_ID, &stats, x, true_res, rhs_norm, tol)
    }
}

// ============================================================================
// 2. KrystGmresSolver (`solver.gmres` — general unsymmetric / indefinite)
// ============================================================================

/// Configuration for `KrystGmresSolver`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KrystGmresConfig {
    /// Krylov subspace restart dimension (`>= 1`, default `30`).
    pub restart: usize,
    pub deterministic: bool,
}

impl Default for KrystGmresConfig {
    fn default() -> Self {
        Self {
            restart: 30,
            deterministic: true,
        }
    }
}

/// Restarted GMRES iterative solver backed by `kryst 4.3.0`.
#[derive(Debug, Clone, Default)]
pub struct KrystGmresSolver {
    config: KrystGmresConfig,
}

impl KrystGmresSolver {
    pub fn try_new(config: KrystGmresConfig) -> KernelResult<Self> {
        if config.restart == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "KrystGmresConfig restart must be >= 1",
            ));
        }
        Ok(Self { config })
    }

    /// Zero-probe solve using `Arc<dyn LinearOperator>` and optional `Arc<dyn Preconditioner>`.
    pub fn solve_with_arc(
        &self,
        op: std::sync::Arc<dyn LinearOperator>,
        precond: Option<std::sync::Arc<dyn Preconditioner>>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        let n = validate_iterative_inputs(
            SOLVER_GMRES_ID,
            op.nrows(),
            op.ncols(),
            op.device(),
            rhs,
            x,
            tol,
        )?;

        let rhs_norm = l2_norm(rhs);
        if n == 0 || rhs_norm == 0.0 {
            x.fill(0.0);
            return Ok(IterativeSolveStats {
                iterations: 0,
                final_residual: 0.0,
                converged: true,
            });
        }

        let op_adapter = ArcLinearOpAdapter {
            op: std::sync::Arc::clone(&op),
            last_err: Mutex::new(None),
        };
        let mut pc_adapter = precond.map(|pc| ArcPrecondAdapter { dim: n, pc });

        let mut gmres = GmresSolver::new(self.config.restart, tol, max_iters);
        gmres.conv.atol = 0.0;
        gmres.conv.dtol = 1e8;

        let comm = UniverseComm::NoComm(NoComm);
        let stats = KrystLinearSolver::solve(
            &mut gmres,
            &op_adapter,
            pc_adapter
                .as_mut()
                .map(|p| p as &mut dyn KrystPreconditioner),
            rhs,
            x,
            PcSide::Right,
            &comm,
            None,
            None,
        )
            .map_err(|e| {
                RuntimeNumericalDiagnostic::IterativeBreakdown {
                    backend: SOLVER_GMRES_ID.to_string(),
                    iteration: 0,
                    residual: f64::NAN,
                    entity_context: BTreeMap::from([(
                        "kryst_error".to_string(),
                        serde_json::Value::String(e.to_string()),
                    )]),
                }
                .into_diagnostic_error()
            })?;

        if let Ok(guard) = op_adapter.last_err.lock() {
            if let Some(err) = guard.as_ref() {
                return Err(err.clone());
            }
        }

        let mut ax = vec![0.0_f64; n];
        op.apply(x, &mut ax)?;
        let true_res = ax
            .iter()
            .zip(rhs.iter())
            .map(|(a, b)| (b - a).powi(2))
            .sum::<f64>()
            .sqrt();
        check_kryst_outcome(SOLVER_GMRES_ID, &stats, x, true_res, rhs_norm, tol)
    }

    /// Convenience solve directly on `&CscMatrix` without probing (enforces `General` storage).
    pub fn solve_csc(
        &self,
        matrix: &CscMatrix,
        precond: Option<std::sync::Arc<dyn Preconditioner>>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        if matrix.storage() != MatrixStorage::General {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "solver.gmres requires MatrixStorage::General, got {:?}; insert ExpandSymmetryPass explicitly",
                    matrix.storage()
                ),
            )
            .with_context_str("backend", SOLVER_GMRES_ID)
            .with_suggestion(
                Suggestion::new(
                    "insert_pass",
                    "Insert ExpandSymmetryPass to convert half-triangle storage to General for solver.gmres",
                )
                .with_plugin("pass.expand_symmetry"),
            ));
        }
        self.solve_with_arc(
            std::sync::Arc::new(matrix.clone()),
            precond,
            rhs,
            x,
            tol,
            max_iters,
        )
    }
}

impl IterativeLinearSolver for KrystGmresSolver {
    fn solve_assembled(
        &self,
        matrix: &CscMatrix,
        precond: Option<std::sync::Arc<dyn Preconditioner>>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        self.solve_csc(matrix, precond, rhs, x, tol, max_iters)
    }

    fn descriptor(&self) -> PluginDescriptor {
        let mut desc = gmres_solver_descriptor();
        desc.deterministic = self.config.deterministic;
        desc
    }

    fn solve(
        &self,
        op: &dyn LinearOperator,
        precond: Option<&dyn Preconditioner>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        let n = validate_iterative_inputs(
            SOLVER_GMRES_ID,
            op.nrows(),
            op.ncols(),
            op.device(),
            rhs,
            x,
            tol,
        )?;

        let rhs_norm = l2_norm(rhs);
        if n == 0 || rhs_norm == 0.0 {
            x.fill(0.0);
            return Ok(IterativeSolveStats {
                iterations: 0,
                final_residual: 0.0,
                converged: true,
            });
        }

        let csc = probe_op_to_csc(SOLVER_GMRES_ID, op, MAX_KRYST_BORROW_PROBE_DIM)?;
        let kryst_op = CscKrystOp { matrix: csc };
        let mut pc_adapter = match precond {
            Some(pc) => Some(ProbedPrecondAdapter::probe(pc, n, SOLVER_GMRES_ID)?),
            None => None,
        };

        let mut gmres = GmresSolver::new(self.config.restart, tol, max_iters);
        gmres.conv.atol = 0.0;
        gmres.conv.dtol = 1e8;

        let comm = UniverseComm::NoComm(NoComm);
        let stats = KrystLinearSolver::solve(
            &mut gmres,
            &kryst_op,
            pc_adapter
                .as_mut()
                .map(|p| p as &mut dyn KrystPreconditioner),
            rhs,
            x,
            PcSide::Right,
            &comm,
            None,
            None,
        )
            .map_err(|e| {
                RuntimeNumericalDiagnostic::IterativeBreakdown {
                    backend: SOLVER_GMRES_ID.to_string(),
                    iteration: 0,
                    residual: f64::NAN,
                    entity_context: BTreeMap::from([(
                        "kryst_error".to_string(),
                        serde_json::Value::String(e.to_string()),
                    )]),
                }
                .into_diagnostic_error()
            })?;

        let mut ax = vec![0.0_f64; n];
        op.apply(x, &mut ax)?;
        let true_res = ax
            .iter()
            .zip(rhs.iter())
            .map(|(a, b)| (b - a).powi(2))
            .sum::<f64>()
            .sqrt();
        check_kryst_outcome(SOLVER_GMRES_ID, &stats, x, true_res, rhs_norm, tol)
    }
}

// ============================================================================
// 3. OxiblasMinresSolver (`solver.minres` — symmetric + SPD/identity precond ONLY)
// ============================================================================

/// Configuration for `OxiblasMinresSolver`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OxiblasMinresConfig {
    /// Tolerance for symmetry check on `General` input matrices.
    pub symmetry_tol: f64,
}

impl Default for OxiblasMinresConfig {
    fn default() -> Self {
        Self {
            symmetry_tol: 1e-12,
        }
    }
}

/// Minimum Residual (`MINRES` / `PMINRES`) iterative solver backed by `oxiblas-sparse 0.2.4`.
///
/// Uses mathematically verified M-inner-product MINRES/PMINRES (never `kryst`'s broken MINRES
/// per #5), supports symmetric SPD and symmetric indefinite (saddle-point) systems, and strictly
/// enforces SPD (or identity `None`) preconditioners.
#[derive(Debug, Clone, Default)]
pub struct OxiblasMinresSolver {
    config: OxiblasMinresConfig,
}

impl OxiblasMinresSolver {
    pub fn try_new(config: OxiblasMinresConfig) -> KernelResult<Self> {
        if !config.symmetry_tol.is_finite() || config.symmetry_tol < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "OxiblasMinresConfig symmetry_tol must be finite and non-negative",
            ));
        }
        Ok(Self { config })
    }

    /// Fast O(nnz) solve directly from a `CscMatrix` (`SymmetricLower`, `SymmetricUpper`, or symmetric `General`).
    pub fn solve_csc(
        &self,
        matrix: &CscMatrix,
        precond: Option<&dyn Preconditioner>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        let n = validate_iterative_inputs(
            SOLVER_MINRES_ID,
            matrix.nrows(),
            matrix.ncols(),
            matrix.device(),
            rhs,
            x,
            tol,
        )?;
        check_spd_preconditioner(SOLVER_MINRES_ID, precond)?;

        if matrix.values().iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite entry in matrix passed to solver.minres",
            ));
        }

        let rhs_norm = l2_norm(rhs);
        if n == 0 || rhs_norm == 0.0 {
            x.fill(0.0);
            return Ok(IterativeSolveStats {
                iterations: 0,
                final_residual: 0.0,
                converged: true,
            });
        }

        // Convert to full symmetric oxiblas CSR (verifying symmetry if General).
        let oxi_csr = csc_to_oxiblas_symmetric_csr(matrix, self.config.symmetry_tol)?;
        // Restart from the current iterate when finite precision stalls a full
        // Krylov space. OxiBLAS still owns every iteration. Never reset the budget.
        let mut used = 0;
        let mut residual = vec![0.0; n];
        loop {
            let limit = (max_iters - used).min(n.saturating_mul(2).max(32));
            let stats = self.run_oxiblas_minres(&oxi_csr, precond, rhs, x, tol, limit)?;
            used += stats.iterations;
            matrix.spmv(x, &mut residual)?;
            for (r, b) in residual.iter_mut().zip(rhs) {
                *r -= b;
            }
            let relative = l2_norm(&residual) / rhs_norm;
            if stats.converged || used >= max_iters || stats.iterations == 0 || !relative.is_finite() {
                return Ok(IterativeSolveStats {
                    iterations: used,
                    final_residual: relative,
                    converged: stats.converged && relative.is_finite() && relative <= tol * 10.0,
                });
            }
        }
    }

    fn run_oxiblas_minres(
        &self,
        csr: &OxiCsrMatrix<f64>,
        precond: Option<&dyn Preconditioner>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        let n = csr.nrows();
        let x0 = x.to_vec();
        let rhs_norm = l2_norm(rhs);

        let res = match precond {
            None => minres(csr, rhs, &x0, tol, max_iters),
            Some(pc) => {
                let pc_err: Mutex<Option<DiagnosticError>> = Mutex::new(None);
                let out = pminres(
                    csr,
                    rhs,
                    &x0,
                    |r: &[f64]| {
                        let mut z = vec![0.0_f64; n];
                        if let Err(err) = pc.apply(r, &mut z) {
                            z.fill(f64::NAN);
                            if let Ok(mut guard) = pc_err.lock() {
                                *guard = Some(err);
                            }
                        }
                        z
                    },
                    tol,
                    max_iters,
                );
                if let Ok(guard) = pc_err.lock() {
                    if let Some(err) = guard.as_ref() {
                        return Err(err.clone());
                    }
                }
                out
            }
        };

        match res {
            Ok(mres) => {
                if mres.x.iter().any(|v| !v.is_finite()) || !mres.residual_norm.is_finite() {
                    return Err(RuntimeNumericalDiagnostic::IterativeBreakdown {
                        backend: SOLVER_MINRES_ID.to_string(),
                        iteration: mres.iterations,
                        residual: mres.residual_norm,
                        entity_context: BTreeMap::from([(
                            "reason".to_string(),
                            serde_json::Value::String("non-finite MINRES solution".to_string()),
                        )]),
                    }
                    .into_diagnostic_error());
                }
                x.copy_from_slice(&mres.x);
                let rel_res = if rhs_norm > 0.0 {
                    mres.residual_norm / rhs_norm
                } else {
                    mres.residual_norm
                };
                Ok(IterativeSolveStats {
                    iterations: mres.iterations,
                    final_residual: rel_res,
                    converged: mres.converged,
                })
            }
            Err(IterativeError::MaxIterations {
                iterations,
                residual,
            }) => {
                let parsed_res = residual.parse::<f64>().unwrap_or(f64::NAN);
                let rel_res = if rhs_norm > 0.0 && parsed_res.is_finite() {
                    parsed_res / rhs_norm
                } else {
                    parsed_res
                };
                Ok(IterativeSolveStats {
                    iterations,
                    final_residual: rel_res,
                    converged: false,
                })
            }
            Err(IterativeError::Breakdown {
                iteration,
                description,
            }) => Err(RuntimeNumericalDiagnostic::IterativeBreakdown {
                backend: SOLVER_MINRES_ID.to_string(),
                iteration,
                residual: f64::NAN,
                entity_context: BTreeMap::from([(
                    "oxiblas_error".to_string(),
                    serde_json::Value::String(description),
                )]),
            }
            .into_diagnostic_error()),
            Err(IterativeError::DimensionMismatch { expected, actual }) => Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "solver.minres dimension mismatch: expected {}, actual {}",
                    expected, actual
                ),
            )),
        }
    }
}

fn csc_to_oxiblas_symmetric_csr(
    matrix: &CscMatrix,
    sym_tol: f64,
) -> KernelResult<OxiCsrMatrix<f64>> {
    let general = match matrix.storage() {
        MatrixStorage::General => {
            // Verify numerical symmetry before handing to MINRES.
            let n = matrix.nrows();
            for col in 0..n {
                for idx in matrix.col_ptrs()[col]..matrix.col_ptrs()[col + 1] {
                    let row = matrix.row_indices()[idx];
                    if row != col {
                        let a_rc = matrix.values()[idx];
                        let start_r = matrix.col_ptrs()[row];
                        let end_r = matrix.col_ptrs()[row + 1];
                        let a_cr = match matrix.row_indices()[start_r..end_r].binary_search(&col) {
                            Ok(off) => matrix.values()[start_r + off],
                            Err(_) => 0.0,
                        };
                        let diff = (a_rc - a_cr).abs();
                        let scale = 1.0 + a_rc.abs().max(a_cr.abs());
                        if diff > sym_tol * scale {
                            return Err(DiagnosticError::new(
                                ErrorDomain::PLUGIN,
                                ErrorCode::CAPABILITY_MISMATCH,
                                format!(
                                    "solver.minres requires a symmetric operator; entry ({}, {}) has A_ij={} vs A_ji={}",
                                    row, col, a_rc, a_cr
                                ),
                            )
                            .with_context_str("backend", SOLVER_MINRES_ID)
                            .with_suggestion(
                                Suggestion::new(
                                    "use_plugin",
                                    "Switch to 'solver.gmres' or 'solver.faer_lu' for unsymmetric operators",
                                )
                                .with_slot(ITERATIVE_SOLVER_SLOT)
                                .with_plugin(SOLVER_GMRES_ID),
                            ));
                        }
                    }
                }
            }
            matrix.clone()
        }
        MatrixStorage::SymmetricLower | MatrixStorage::SymmetricUpper => {
            matrix.expand_to_general()?
        }
    };

    let csr = general.to_csr()?;
    OxiCsrMatrix::new(
        csr.nrows(),
        csr.ncols(),
        csr.row_ptrs().to_vec(),
        csr.col_indices().to_vec(),
        csr.values().to_vec(),
    )
    .map_err(|e| {
        DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!("Failed to construct oxiblas CSR matrix: {:?}", e),
        )
    })
}

impl IterativeLinearSolver for OxiblasMinresSolver {
    fn solve_assembled(
        &self,
        matrix: &CscMatrix,
        precond: Option<std::sync::Arc<dyn Preconditioner>>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        self.solve_csc(matrix, precond.as_deref(), rhs, x, tol, max_iters)
    }

    fn descriptor(&self) -> PluginDescriptor {
        minres_solver_descriptor()
    }

    fn solve(
        &self,
        op: &dyn LinearOperator,
        precond: Option<&dyn Preconditioner>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        let n = validate_iterative_inputs(
            SOLVER_MINRES_ID,
            op.nrows(),
            op.ncols(),
            op.device(),
            rhs,
            x,
            tol,
        )?;
        check_spd_preconditioner(SOLVER_MINRES_ID, precond)?;

        let rhs_norm = l2_norm(rhs);
        if n == 0 || rhs_norm == 0.0 {
            x.fill(0.0);
            return Ok(IterativeSolveStats {
                iterations: 0,
                final_residual: 0.0,
                converged: true,
            });
        }

        let csc = probe_op_to_csc(SOLVER_MINRES_ID, op, MAX_MINRES_PROBE_DIM)?;
        self.solve_csc(&csc, precond, rhs, x, tol, max_iters)
    }
}
