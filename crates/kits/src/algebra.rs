//! Domain-agnostic pure algebraic solver protocols (`kits::algebra`, §8.1 #4).
//!
//! Houses matrix-free `LinearOperator`, three-stage direct `LinearSolver` (`SymbolicFactor`,
//! `NumericFactor`), orthogonal `Preconditioner` (plus `IdentityPreconditioner`), and
//! Krylov `IterativeLinearSolver` decoupled from FEM/variational concepts so FEM, FVM, FDM,
//! and implicit MPM methods can share one solver substrate.

use kernel::data_plane::{CscMatrix, CsrMatrix, DeviceKind, MatrixStorage, SparsityPattern};
use kernel::pass::{NumericVersion, PatternVersion};
use kernel::plugin::PluginDescriptor;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use serde::{Deserialize, Serialize};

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
