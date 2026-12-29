//! Domain-agnostic pure algebraic solver protocols (`kits::algebra`, §8.1 #4).
//!
//! Houses matrix-free `LinearOperator`, three-stage direct `LinearSolver` (`SymbolicFactor`,
//! `NumericFactor`), orthogonal `Preconditioner` (plus `IdentityPreconditioner`), and
//! Krylov `IterativeLinearSolver` decoupled from FEM/variational concepts so FEM, FVM, FDM,
//! and implicit MPM methods can share one solver substrate.

use std::any::Any;
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, CsrMatrix, DeviceKind, MatrixStorage, SparsityPattern};
use kernel::pass::{NumericVersion, PatternVersion, VersionChain};
use kernel::plugin::{PluginDescriptor, SystemProperties};
use kernel::state_bag::StateArtifact;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use serde::{Deserialize, Serialize};

use crate::diagnostics::{domain_error, DomainErrorCode, DOMAIN_ALGEBRA};

pub use kernel::plugin::{PrecondCapability, SolverCapability};

/// Canonical plugin IDs for built-in algebraic preconditioners.
pub const PRECOND_IDENTITY_ID: &str = "precond.identity";
pub const PRECOND_JACOBI_ID: &str = "precond.jacobi";
pub const PRECOND_IC0_ID: &str = "precond.ic0";
pub const PRECOND_ILU0_ID: &str = "precond.ilu0";
pub const PRECOND_AMG_ID: &str = "precond.amg";

/// Orthogonal preconditioner selection for iterative Krylov solvers across all numerical methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrecondChoice {
    #[default]
    Identity,
    Jacobi,
    Ic0,
    Ilu0,
    Amg,
}

impl PrecondChoice {
    pub fn plugin_id(&self) -> &'static str {
        match self {
            Self::Identity => PRECOND_IDENTITY_ID,
            Self::Jacobi => PRECOND_JACOBI_ID,
            Self::Ic0 => PRECOND_IC0_ID,
            Self::Ilu0 => PRECOND_ILU0_ID,
            Self::Amg => PRECOND_AMG_ID,
        }
    }
}

/// Alias for `kernel::plugin::SolverCapability` exposed at the `kits::algebra` boundary.
pub type SolverCapabilities = SolverCapability;

/// Abstract linear operator (`y = A * x`) supporting both assembled sparse matrices and
/// future GPU matrix-free operators.
pub trait LinearOperator: Send + Sync {
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn device(&self) -> DeviceKind;
    fn apply(&self, x: &[f64], y: &mut [f64]) -> KernelResult<()>;
}

impl LinearOperator for CscMatrix {
    fn nrows(&self) -> usize {
        self.nrows()
    }

    fn ncols(&self) -> usize {
        self.ncols()
    }

    fn device(&self) -> DeviceKind {
        self.device()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) -> KernelResult<()> {
        self.spmv(x, y)
    }
}

impl LinearOperator for CsrMatrix {
    fn nrows(&self) -> usize {
        self.nrows()
    }

    fn ncols(&self) -> usize {
        self.ncols()
    }

    fn device(&self) -> DeviceKind {
        self.device()
    }

    fn apply(&self, x: &[f64], y: &mut [f64]) -> KernelResult<()> {
        self.spmv(x, y)
    }
}

/// Reusable symbolic analysis handle stamped with its `PatternVersion`.
pub trait SymbolicFactor: Send + Sync + std::any::Any {
    fn pattern_version(&self) -> PatternVersion;
    fn backend_id(&self) -> &str;
}

/// Reusable numeric factorization handle stamped with its `NumericVersion`.
pub trait NumericFactor: Send + Sync {
    fn numeric_version(&self) -> NumericVersion;
    fn backend_id(&self) -> &str;
    fn solve(&self, rhs: &[f64], out: &mut [f64]) -> KernelResult<()>;

    fn solve_multi(&self, rhs_cols: &[&[f64]], out_cols: &mut [&mut [f64]]) -> KernelResult<()> {
        if rhs_cols.len() != out_cols.len() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "solve_multi column count mismatch: {} rhs vs {} out",
                    rhs_cols.len(),
                    out_cols.len()
                ),
            ));
        }
        for (rhs, out) in rhs_cols.iter().zip(out_cols.iter_mut()) {
            self.solve(rhs, out)?;
        }
        Ok(())
    }
}

/// Three-stage direct / assembled linear solver protocol (`analyze -> factorize -> solve`).
pub trait LinearSolver: Send + Sync + std::any::Any {
    /// Optional backend counter for symbolic cache telemetry.
    fn symbolic_analyze_count(&self) -> Option<usize> {
        None
    }

    fn descriptor(&self) -> PluginDescriptor;

    fn analyze(
        &self,
        pattern: &SparsityPattern,
        pattern_version: PatternVersion,
    ) -> KernelResult<Box<dyn SymbolicFactor>>;

    fn factorize(
        &self,
        symbolic: &dyn SymbolicFactor,
        matrix: &CscMatrix,
        numeric_version: NumericVersion,
    ) -> KernelResult<Box<dyn NumericFactor>>;
}

/// Orthogonal preconditioner slot (`z = M^-1 r`) decoupled from Krylov solvers.
pub trait Preconditioner: Send + Sync {
    fn descriptor(&self) -> PluginDescriptor;

    /// Returns `true` only when the preconditioner is mathematically guaranteed SPD.
    fn is_spd(&self) -> bool;

    fn setup(&mut self, op: &dyn LinearOperator) -> KernelResult<()>;

    fn apply(&self, r: &[f64], z: &mut [f64]) -> KernelResult<()>;
}

/// Built-in identity preconditioner (`z = r`, guaranteed SPD; default for MINRES/PCG when none specified).
#[derive(Debug, Default, Clone, Copy)]
pub struct IdentityPreconditioner;

impl Preconditioner for IdentityPreconditioner {
    fn descriptor(&self) -> PluginDescriptor {
        let mut desc = PluginDescriptor::new(
            "precond.identity",
            "preconditioner",
            "0.1.0",
            "Identity preconditioner (M = I, guaranteed SPD)",
        );
        desc.precond_capability = Some(PrecondCapability {
            guaranteed_spd: true,
            supported_devices: vec![DeviceKind::Cpu],
            supported_storages: vec![
                MatrixStorage::General,
                MatrixStorage::SymmetricUpper,
                MatrixStorage::SymmetricLower,
            ],
        });
        desc
    }

    fn is_spd(&self) -> bool {
        true
    }

    fn setup(&mut self, _op: &dyn LinearOperator) -> KernelResult<()> {
        Ok(())
    }

    fn apply(&self, r: &[f64], z: &mut [f64]) -> KernelResult<()> {
        if r.len() != z.len() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("IdentityPreconditioner len mismatch: {} vs {}", r.len(), z.len()),
            ));
        }
        z.copy_from_slice(r);
        Ok(())
    }
}

/// Convergence metrics reported by an iterative linear solver.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IterativeSolveStats {
    pub iterations: usize,
    pub final_residual: f64,
    pub converged: bool,
}

impl IterativeSolveStats {
    /// A completed iteration is not necessarily a converged solution. Backends
    /// report the recomputed residual and may return Ok on iteration exhaustion.
    pub fn require_convergence(self, tol: f64) -> KernelResult<()> {
        if !self.converged || !self.final_residual.is_finite()
            || self.final_residual > (10.0 * tol).max(1e-14)
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("Krylov solver did not converge after {} iterations (true residual {:.3e}, tolerance {:.3e})",
                    self.iterations, self.final_residual, tol),
            )
            .with_context_usize("iterations", self.iterations)
            .with_context_f64("final_residual", self.final_residual)
            .with_context_f64("tolerance", tol));
        }
        Ok(())
    }
}

/// Reject inaccurate direct, cached and iterative results before publication.
/// The ceiling matches the absolute SOL 101 regression gate.
pub fn verify_linear_backward_error(error: f64) -> KernelResult<()> {
    if !error.is_finite() || !(0.0..=1e-6).contains(&error) {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!("Linear backward error {error:.3e} exceeds the SOL 101 limit 1e-6"),
        ).with_context_f64("backward_error", error));
    }
    Ok(())
}

/// Matrix-free Krylov / iterative linear solver slot taking an orthogonal `Preconditioner`.
pub trait IterativeLinearSolver: Send + Sync {
    /// Use the assembled sparse matrix directly when the backend supports it.
    /// Owned preconditioners may be passed through to libraries requiring 'static adapters.
    fn solve_assembled(
        &self,
        matrix: &CscMatrix,
        precond: Option<std::sync::Arc<dyn Preconditioner>>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats> {
        self.solve(matrix, precond.as_deref(), rhs, x, tol, max_iters)
    }

    fn descriptor(&self) -> PluginDescriptor;

    fn solve(
        &self,
        op: &dyn LinearOperator,
        precond: Option<&dyn Preconditioner>,
        rhs: &[f64],
        x: &mut [f64],
        tol: f64,
        max_iters: usize,
    ) -> KernelResult<IterativeSolveStats>;
}

fn max_propagate_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Linear system backward error `||Ax - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)` per §7.2.
///
/// Rejects dimension mismatches and any non-finite entries in `a`, `x`, `b`, or the result.
pub fn linear_backward_error(a: &CscMatrix, x: &[f64], b: &[f64]) -> KernelResult<f64> {
    use crate::diagnostics::{domain_error, DomainErrorCode, DOMAIN_ALGEBRA};
    if b.len() != a.nrows() {
        return Err(domain_error(
            DOMAIN_ALGEBRA,
            DomainErrorCode::InvalidTopology,
            format!("RHS length {} != A.nrows() {}", b.len(), a.nrows()),
        ));
    }
    if a.values().iter().any(|v| !v.is_finite())
        || x.iter().any(|v| !v.is_finite())
        || b.iter().any(|v| !v.is_finite())
    {
        return Err(domain_error(
            DOMAIN_ALGEBRA,
            DomainErrorCode::NonFiniteValue,
            "Non-finite entry in A, x, or b during linear_backward_error",
        ));
    }
    let mut ax = vec![0.0; a.nrows()];
    a.spmv(x, &mut ax)?;
    let res_inf = ax
        .iter()
        .zip(b.iter())
        .map(|(v, bi)| (v - bi).abs())
        .fold(0.0_f64, max_propagate_nan);
    let a_inf = a.norm_inf();
    let x_inf = x.iter().map(|v| v.abs()).fold(0.0_f64, max_propagate_nan);
    let b_inf = b.iter().map(|v| v.abs()).fold(0.0_f64, max_propagate_nan);
    let denom = a_inf * x_inf + b_inf;
    if !res_inf.is_finite() || !denom.is_finite() {
        return Err(domain_error(
            DOMAIN_ALGEBRA,
            DomainErrorCode::NonFiniteValue,
            "Non-finite residual or denominator in linear_backward_error",
        ));
    }
    if denom == 0.0 && res_inf == 0.0 {
        return Ok(0.0);
    }
    let err = res_inf / denom;
    if !err.is_finite() {
        return Err(domain_error(
            DOMAIN_ALGEBRA,
            DomainErrorCode::NonFiniteValue,
            "Non-finite backward error computed",
        ));
    }
    Ok(err)
}

// ============================================================================
// Domain-Agnostic Algebraic SystemPass / RecoveryStack Protocol
// ============================================================================

/// Transformed solve-space linear system passed through `SystemPass` stages and linear solvers.
#[derive(Debug, Clone)]
pub struct ReducedSystem {
    pub versions: VersionChain,
    pub subcase_id: u32,
    pub matrix: CscMatrix,
    pub rhs: Vec<f64>,
    pub properties: SystemProperties,
    pub active_dof_count: usize,
}

/// Solution vector carried backward through `RecoveryStack` from solve space to original space.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemSolution {
    pub versions: VersionChain,
    pub subcase_id: u32,
    pub u: Vec<f64>,
    pub lambda_support: Option<Vec<f64>>,
    pub lambda_mpc: Option<Vec<f64>>,
}

/// Structured inverse-transform data carried inside an `UndoToken`.
#[derive(Clone)]
pub enum UndoPayload {
    /// Prescribed DOF elimination (`K_ff u_f = f_f - K_fc g`).
    DofElimination {
        full_dim: usize,
        free_to_full: Vec<usize>,
        prescribed: Vec<(usize, f64)>,
    },
    /// Lagrange multiplier augmentation splitting primal DOFs and multipliers.
    LagrangeAugmentation {
        primal_dim: usize,
        support_range: Option<(usize, usize)>,
        mpc_range: Option<(usize, usize)>,
    },
    /// Diagonal row/column equilibration scaling (`D_r A D_c y = D_r b`, `u = D_c y`).
    Scaling {
        row_scale: Vec<f64>,
        col_scale: Vec<f64>,
    },
    /// Symmetric or unsymmetric DOF permutation.
    Permutation {
        perm_to_orig: Vec<usize>,
    },
    /// Orthogonal local coordinate frame rotation blocks `(dof_indices, row_major_R)`.
    LocalRotation {
        blocks: Vec<(Vec<usize>, Vec<f64>)>,
    },
    /// Extension point for custom passes without modifying `kits`.
    Custom(Arc<dyn Any + Send + Sync>),
}

/// Version- and subcase-stamped undo token produced by `SystemPass::forward`.
#[derive(Clone)]
pub struct UndoToken {
    pub pass_id: String,
    pub before_versions: VersionChain,
    pub after_versions: VersionChain,
    pub subcase_id: u32,
    pub payload: UndoPayload,
}

/// Bidirectional algebraic system transformation pass (LLVM-style forward + recovery).
pub trait SystemPass: Send + Sync {
    fn id(&self) -> &str;

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)>;

    fn backward(&self, sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution>;
}

/// Strictly LIFO recovery stack that unwinds `SystemPass` transforms while forbidding
/// cross-version or cross-subcase token misuse.
#[derive(Default)]
pub struct RecoveryStack {
    frames: Vec<(Arc<dyn SystemPass>, UndoToken)>,
}

impl RecoveryStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, pass: Arc<dyn SystemPass>, token: UndoToken) {
        self.frames.push((pass, token));
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Recovers full original-space solution and available multipliers in strict reverse order.
    pub fn recover(&self, mut sol: SystemSolution) -> KernelResult<SystemSolution> {
        for (pass, token) in self.frames.iter().rev() {
            if sol.subcase_id != token.subcase_id {
                return Err(domain_error(
                    DOMAIN_ALGEBRA,
                    DomainErrorCode::UndoTokenMismatch,
                    format!(
                        "UndoToken for pass '{}' belongs to subcase {}, cannot recover subcase {}",
                        token.pass_id, token.subcase_id, sol.subcase_id
                    ),
                ));
            }
            if sol.versions.topology != token.after_versions.topology
                || sol.versions.dof_layout != token.after_versions.dof_layout
                || sol.versions.pattern != token.after_versions.pattern
                || sol.versions.numeric != token.after_versions.numeric
                || sol.versions.rhs != token.after_versions.rhs
            {
                return Err(domain_error(
                    DOMAIN_ALGEBRA,
                    DomainErrorCode::UndoTokenMismatch,
                    format!(
                        "UndoToken for pass '{}' version mismatch (expected numeric {:?}/rhs {:?}, got {:?}/{:?})",
                        token.pass_id,
                        token.after_versions.numeric.id,
                        token.after_versions.rhs.id,
                        sol.versions.numeric.id,
                        sol.versions.rhs.id
                    ),
                ));
            }
            sol = pass.backward(sol, token)?;
            sol.versions = token.before_versions;
        }
        Ok(sol)
    }
}

/// Computes support reactions `R_s = (f_int - f_ext) - q_m` where `q_m = -C_m^T lambda_m`.
///
/// Follows the exact §4.3 convention `f_int - f_ext + C^T lambda = 0`.
pub fn compute_support_reactions(
    f_int: &[f64],
    f_ext: &[f64],
    c_m: Option<&CscMatrix>,
    lambda_m: Option<&[f64]>,
) -> KernelResult<Vec<f64>> {
    if f_int.len() != f_ext.len() {
        return Err(domain_error(
            DOMAIN_ALGEBRA,
            DomainErrorCode::InvalidTopology,
            format!(
                "f_int length {} != f_ext length {}",
                f_int.len(),
                f_ext.len()
            ),
        ));
    }
    if f_int.iter().any(|v| !v.is_finite()) || f_ext.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_ALGEBRA,
            DomainErrorCode::NonFiniteValue,
            "Non-finite value in f_int or f_ext during reaction recovery",
        ));
    }

    let n = f_int.len();
    let mut r_s: Vec<f64> = f_int
        .iter()
        .zip(f_ext.iter())
        .map(|(fi, fe)| fi - fe)
        .collect();

    match (c_m, lambda_m) {
        (Some(cm), Some(lm)) => {
            let mut cm_t_lm = vec![0.0; n];
            cm.spmv_transpose(lm, &mut cm_t_lm)?;
            for i in 0..n {
                r_s[i] += cm_t_lm[i];
            }
        }
        (None, None) => {}
        _ => {
            return Err(domain_error(
                DOMAIN_ALGEBRA,
                DomainErrorCode::AmbiguousReactionDistribution,
                "Both C_m and lambda_m must be provided together to separate internal MPC forces",
            ));
        }
    }

    Ok(r_s)
}

/// Computes penalty method Lagrange multipliers `lambda = alpha * (C u - g)`.
pub fn compute_penalty_multipliers(
    c: &CscMatrix,
    u: &[f64],
    g: &[f64],
    alpha: f64,
) -> KernelResult<Vec<f64>> {
    if g.len() != c.nrows() {
        return Err(domain_error(
            DOMAIN_ALGEBRA,
            DomainErrorCode::InvalidTopology,
            format!("Constraint RHS length {} != C.nrows() {}", g.len(), c.nrows()),
        ));
    }
    let mut cu = vec![0.0; c.nrows()];
    c.spmv(u, &mut cu)?;
    Ok(cu
        .into_iter()
        .zip(g.iter())
        .map(|(v, &gi)| alpha * (v - gi))
        .collect())
}

// ============================================================================
// Domain-Agnostic Algebraic `StateArtifact`s for L1 `StateBag`
// ============================================================================

/// Physics-agnostic reduced algebraic system `(A, b)` stored in `StateBag` so ANY numerical
/// method (FEM, FVM, FDM, MPM, Python) can invoke L2 `solver.*` micro-operators zero-copy.
#[derive(Debug, Clone)]
pub struct ReducedSystemArtifact(pub ReducedSystem);

impl StateArtifact for ReducedSystemArtifact {
    fn type_tag(&self) -> &'static str {
        "algebra.reduced_system"
    }

    fn memory_bytes(&self) -> usize {
        self.0.matrix.nnz() * 16 + self.0.rhs.len() * 8
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Reduced-space linear solution stored in `StateBag` by `solver.solve` / `solver.iterative` /
/// `solver.auto` / `solver.linear`.
#[derive(Debug, Clone)]
pub struct LinearSolutionArtifact {
    pub subcase_id: u32,
    pub u_red: Vec<f64>,
    pub backward_error: f64,
    pub symbolic_reused: bool,
    pub factorization_reused: bool,
    pub versions: VersionChain,
    pub preload_cache_hit: Option<u32>,
}

impl StateArtifact for LinearSolutionArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.linear_solution"
    }

    fn memory_bytes(&self) -> usize {
        self.u_red.len() * 8
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Reusable direct-solver symbolic analysis handle stored in `StateBag` by `solver.analyze`
/// and consumed zero-copy via `Arc` by `solver.factorize`.
#[derive(Clone)]
pub struct SymbolicFactorArtifact {
    pub solver_id: String,
    pub pattern_version: PatternVersion,
    pub constraint_sig: u64,
    pub dim: usize,
    pub nnz: usize,
    pub storage: MatrixStorage,
    pub solver: Arc<dyn LinearSolver>,
    pub symbolic: Arc<dyn SymbolicFactor>,
    pub reused: bool,
}

impl StateArtifact for SymbolicFactorArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.symbolic"
    }

    fn memory_bytes(&self) -> usize {
        self.nnz * 8 + 256
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Reusable direct-solver numeric factorization handle stored in `StateBag` by `solver.factorize`
/// and consumed zero-copy via `Arc` by `solver.solve` across multiple RHS vectors / steps.
#[derive(Clone)]
pub struct NumericFactorArtifact {
    pub solver_id: String,
    pub pattern_version: PatternVersion,
    pub numeric_version: NumericVersion,
    pub constraint_sig: u64,
    pub dim: usize,
    pub nnz: usize,
    pub storage: MatrixStorage,
    pub reduced_matrix: CscMatrix,
    pub factor: Arc<dyn NumericFactor>,
    pub symbolic_reused: bool,
    pub reused: bool,
}

impl StateArtifact for NumericFactorArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.numeric"
    }

    fn memory_bytes(&self) -> usize {
        self.nnz * 24 + 256
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Reusable orthogonal preconditioner handle stored in `StateBag` by `precond.setup` and consumed
/// zero-copy via `Arc` by `solver.iterative` across multiple RHS solves / steps.
#[derive(Clone)]
pub struct PreconditionerArtifact {
    pub precond_id: String,
    pub pattern_version: PatternVersion,
    pub numeric_version: NumericVersion,
    pub constraint_sig: u64,
    pub dim: usize,
    pub nnz: usize,
    pub storage: MatrixStorage,
    pub precond: Arc<dyn Preconditioner>,
    pub reused: bool,
}

impl StateArtifact for PreconditionerArtifact {
    fn type_tag(&self) -> &'static str {
        "solver.precond"
    }

    fn memory_bytes(&self) -> usize {
        self.nnz * 16 + 256
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
