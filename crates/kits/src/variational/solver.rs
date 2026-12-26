//! Three-stage `LinearSolver`, orthogonal `Preconditioner`, matrix-free `LinearOperator`,
//! and pluggable `ResultSink` protocols.

use kernel::data_plane::{
    CscMatrix, CsrMatrix, DeviceKind, FieldBuffer, LocationTag, MatrixStorage, SparsityPattern,
};
use kernel::pass::{NumericVersion, PatternVersion};
use kernel::plugin::{PluginDescriptor, PrecondCapability};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use serde::{Deserialize, Serialize};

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
pub trait SymbolicFactor: Send + Sync {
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
pub trait LinearSolver: Send + Sync {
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

/// Matrix-free Krylov / iterative linear solver slot taking an orthogonal `Preconditioner`.
pub trait IterativeLinearSolver: Send + Sync {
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

/// Unified result export address `(branch_id, subcase_id, step_id, location)` per §5.2.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ResultKey {
    pub branch_id: String,
    pub subcase_id: u32,
    pub step_id: u32,
    pub location: LocationTag,
}

/// Pluggable field result sink (VTU/PVD, CSV, MemoryProbe, HDF5+XDMF).
pub trait ResultSink: Send + Sync {
    fn id(&self) -> &str;

    fn write_field(&mut self, key: &ResultKey, field: &FieldBuffer) -> KernelResult<()>;

    fn flush(&mut self) -> KernelResult<()> {
        Ok(())
    }
}
