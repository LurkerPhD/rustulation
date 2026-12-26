//! Orthogonal `Preconditioner` plugins backed by `faer-precond 0.2.0`:
//! - `JacobiPrecondPlugin` (`precond.jacobi`, guaranteed SPD when all diagonals > 0)
//! - `Ic0PrecondPlugin` (`precond.ic0`, guaranteed SPD incomplete Cholesky `L L^T`)
//! - `Ilu0PrecondPlugin` (`precond.ilu0`, general nonsymmetric `L U`, `guaranteed_spd = false`)
//!
//! Strictly quarantined behind Cargo feature `backend-faer`.

use std::collections::{BTreeMap, BTreeSet};

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::matrix_free::LinOp as FaerLinOpTrait;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{MatMut, MatRef, Par};
use faer_precond::{Ic0, Ic0Error, Ilu0, Ilu0Error, JacobiPrecond};
use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::plugin::{
    CommSideEffect, PluginDescriptor, PluginLifecycle, PrecondCapability,
    RuntimeNumericalDiagnostic, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use kits::variational::solver::{LinearOperator, Preconditioner};

/// Canonical plugin slot name for orthogonal preconditioners.
pub const PRECOND_SLOT: &str = "preconditioner";

pub const PRECOND_JACOBI_ID: &str = "precond.jacobi";
pub const PRECOND_IC0_ID: &str = "precond.ic0";
pub const PRECOND_ILU0_ID: &str = "precond.ilu0";

/// Maximum dimension allowed for matrix-free column probing inside `Preconditioner::setup(&dyn LinearOperator)`.
/// Larger matrices should call `setup_from_csc(&CscMatrix)` directly for O(nnz) setup.
const MAX_LINEAR_OP_PROBE_DIM: usize = 2048;

fn make_precond_descriptor(
    id: &str,
    description: &str,
    guaranteed_spd: bool,
    supported_storages: Vec<MatrixStorage>,
) -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(id, PRECOND_SLOT, env!("CARGO_PKG_VERSION"), description);
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {},
        "additionalProperties": false
    });
    desc.provides = vec![PRECOND_SLOT.to_string(), id.to_string()];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::new();
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc.precond_capability = Some(PrecondCapability {
        guaranteed_spd,
        supported_devices: vec![DeviceKind::Cpu],
        supported_storages,
    });
    desc
}

pub fn jacobi_precond_descriptor() -> PluginDescriptor {
    make_precond_descriptor(
        PRECOND_JACOBI_ID,
        "SPD point-Jacobi diagonal preconditioner backed by faer-precond (requires strictly positive diagonal)",
        true,
        vec![
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ],
    )
}

pub fn ic0_precond_descriptor() -> PluginDescriptor {
    make_precond_descriptor(
        PRECOND_IC0_ID,
        "Zero-fill incomplete Cholesky IC(0) SPD preconditioner backed by faer-precond",
        true,
        vec![
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ],
    )
}

pub fn ilu0_precond_descriptor() -> PluginDescriptor {
    make_precond_descriptor(
        PRECOND_ILU0_ID,
        "Zero-fill incomplete LU ILU(0) general preconditioner backed by faer-precond (non-SPD)",
        false,
        vec![
            MatrixStorage::General,
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
        ],
    )
}

fn validate_csc_for_precond(id: &str, matrix: &CscMatrix) -> KernelResult<usize> {
    if matrix.device() != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!("{} supports CPU only, got {:?}", id, matrix.device()),
        ));
    }
    if matrix.nrows() != matrix.ncols() {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!(
                "{} requires square matrix, got {}x{}",
                id,
                matrix.nrows(),
                matrix.ncols()
            ),
        ));
    }
    if let Some((idx, &v)) = matrix.values().iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("{}: non-finite matrix entry ({}) at index {}", id, v, idx),
        ));
    }
    Ok(matrix.nrows())
}

fn probe_linear_op_to_csc(id: &str, op: &dyn LinearOperator) -> KernelResult<CscMatrix> {
    if op.device() != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!("{} supports CPU only, got {:?}", id, op.device()),
        ));
    }
    let n = op.nrows();
    if n != op.ncols() {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!("{} requires square operator, got {}x{}", id, n, op.ncols()),
        ));
    }
    if n > MAX_LINEAR_OP_PROBE_DIM {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "{} matrix-free probe limit ({}) exceeded for dim {}; call setup_from_csc(&CscMatrix) directly",
                id, MAX_LINEAR_OP_PROBE_DIM, n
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
                    format!("{}: non-finite operator entry at ({}, {})", id, r, j),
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

fn transpose_upper_to_lower(matrix: &CscMatrix) -> KernelResult<CscMatrix> {
    let n = matrix.nrows();
    let mut triplets = Vec::with_capacity(matrix.nnz());
    for col in 0..n {
        for idx in matrix.col_ptrs()[col]..matrix.col_ptrs()[col + 1] {
            let row = matrix.row_indices()[idx];
            // Upper entry (row <= col) becomes lower entry (col >= row).
            triplets.push((col, row, matrix.values()[idx]));
        }
    }
    CscMatrix::from_triplets(n, n, MatrixStorage::SymmetricLower, &triplets)
}

// ============================================================================
// 1. JacobiPrecondPlugin (`precond.jacobi` — guaranteed SPD)
// ============================================================================

/// SPD Point-Jacobi preconditioner (`M = diag(A)`) backed by `faer_precond::JacobiPrecond`.
///
/// Enforces strictly positive diagonal entries so `M^{-1}` is guaranteed SPD (`is_spd() == true`)
/// and safe for PCG and MINRES (§3.1).
#[derive(Debug, Default, Clone)]
pub struct JacobiPrecondPlugin {
    inner: Option<JacobiPrecond<f64>>,
}

impl JacobiPrecondPlugin {
    pub fn new() -> Self {
        Self::default()
    }

    /// Zero-probe O(nnz) setup directly from a `CscMatrix`.
    pub fn try_from_csc(matrix: &CscMatrix) -> KernelResult<Self> {
        let mut pc = Self::new();
        pc.setup_from_csc(matrix)?;
        Ok(pc)
    }

    /// Zero-probe O(nnz) setup directly from a `CscMatrix`.
    pub fn setup_from_csc(&mut self, matrix: &CscMatrix) -> KernelResult<()> {
        let n = validate_csc_for_precond(PRECOND_JACOBI_ID, matrix)?;
        let mut diag = vec![0.0_f64; n];
        for j in 0..n {
            let start = matrix.col_ptrs()[j];
            let end = matrix.col_ptrs()[j + 1];
            let rows = &matrix.row_indices()[start..end];
            if let Ok(offset) = rows.binary_search(&j) {
                diag[j] = matrix.values()[start + offset];
            }
        }
        self.setup_from_diagonal(&diag)
    }

    fn setup_from_diagonal(&mut self, diag: &[f64]) -> KernelResult<()> {
        for (idx, &d) in diag.iter().enumerate() {
            if !d.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("precond.jacobi: non-finite diagonal entry ({}) at index {}", d, idx),
                ));
            }
            if d <= 0.0 {
                return Err(RuntimeNumericalDiagnostic::NotPositiveDefinite {
                    backend: PRECOND_JACOBI_ID.to_string(),
                    index: idx,
                    value: d,
                    entity_context: BTreeMap::from([(
                        "reason".to_string(),
                        serde_json::Value::String(
                            "SPD Jacobi preconditioner requires strictly positive diagonal entries"
                                .to_string(),
                        ),
                    )]),
                }
                .into_diagnostic_error());
            }
        }
        let inner = JacobiPrecond::try_from_diagonal(diag).map_err(|e| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("faer-precond Jacobi setup failed: {:?}", e),
            )
            .with_context_str("backend", PRECOND_JACOBI_ID)
        })?;
        self.inner = Some(inner);
        Ok(())
    }

    pub fn dim(&self) -> Option<usize> {
        self.inner.as_ref().map(JacobiPrecond::dim)
    }
}

impl Preconditioner for JacobiPrecondPlugin {
    fn descriptor(&self) -> PluginDescriptor {
        jacobi_precond_descriptor()
    }

    fn is_spd(&self) -> bool {
        true
    }

    fn setup(&mut self, op: &dyn LinearOperator) -> KernelResult<()> {
        if op.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!("precond.jacobi supports CPU only, got {:?}", op.device()),
            ));
        }
        let n = op.nrows();
        if n != op.ncols() {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_SPARSE_MATRIX,
                format!("precond.jacobi requires square operator, got {}x{}", n, op.ncols()),
            ));
        }
        if n > MAX_LINEAR_OP_PROBE_DIM {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "precond.jacobi matrix-free diagonal probe limit ({}) exceeded for dim {}; call setup_from_csc(&CscMatrix) directly",
                    MAX_LINEAR_OP_PROBE_DIM, n
                ),
            ));
        }
        let mut diag = vec![0.0_f64; n];
        let mut e_j = vec![0.0_f64; n];
        let mut col = vec![0.0_f64; n];
        for j in 0..n {
            e_j[j] = 1.0;
            op.apply(&e_j, &mut col)?;
            e_j[j] = 0.0;
            diag[j] = col[j];
        }
        self.setup_from_diagonal(&diag)
    }

    fn apply(&self, r: &[f64], z: &mut [f64]) -> KernelResult<()> {
        let inner = self.inner.as_ref().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "precond.jacobi must be set up before apply",
            )
        })?;
        let n = inner.dim();
        if r.len() != n || z.len() != n {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "precond.jacobi apply dimension mismatch: dim {}, r {}, z {}",
                    n,
                    r.len(),
                    z.len()
                ),
            ));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite input vector in precond.jacobi::apply",
            ));
        }
        if n == 0 {
            return Ok(());
        }
        let req = inner.apply_scratch(1, Par::Seq);
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);
        let rhs = MatRef::from_column_major_slice(r, n, 1);
        let out = MatMut::from_column_major_slice_mut(z, n, 1);
        inner.apply(out, rhs, Par::Seq, stack);
        Ok(())
    }
}

// ============================================================================
// 2. Ic0PrecondPlugin (`precond.ic0` — guaranteed SPD)
// ============================================================================

/// Zero-fill incomplete Cholesky (`IC(0)`) SPD preconditioner backed by `faer_precond::Ic0`.
#[derive(Debug, Default)]
pub struct Ic0PrecondPlugin {
    inner: Option<Ic0<usize, f64>>,
    dim: usize,
}

impl Ic0PrecondPlugin {
    pub fn new() -> Self {
        Self::default()
    }

    /// Zero-copy O(nnz) setup directly from a `CscMatrix` (`SymmetricLower`, `SymmetricUpper`, or `General`).
    pub fn try_from_csc(matrix: &CscMatrix) -> KernelResult<Self> {
        let mut pc = Self::new();
        pc.setup_from_csc(matrix)?;
        Ok(pc)
    }

    /// Builds `IC(0)` from a `CscMatrix` (zero-copy for `SymmetricLower` / `General`).
    pub fn setup_from_csc(&mut self, matrix: &CscMatrix) -> KernelResult<()> {
        let n = validate_csc_for_precond(PRECOND_IC0_ID, matrix)?;
        self.dim = n;
        if n == 0 {
            self.inner = None;
            return Ok(());
        }

        let owned_lower;
        let target = match matrix.storage() {
            MatrixStorage::SymmetricLower | MatrixStorage::General => matrix,
            MatrixStorage::SymmetricUpper => {
                owned_lower = transpose_upper_to_lower(matrix)?;
                &owned_lower
            }
        };

        let sym_ref = SymbolicSparseColMatRef::new_checked(
            n,
            n,
            target.col_ptrs(),
            None,
            target.row_indices(),
        );
        let mat_ref = SparseColMatRef::new(sym_ref, target.values());
        let ic0 = Ic0::try_new(mat_ref).map_err(map_ic0_error)?;
        self.inner = Some(ic0);
        Ok(())
    }

    /// Zero-allocation numeric refactorization preserving the existing `IC(0)` sparsity pattern.
    pub fn refactorize_from_csc(&mut self, matrix: &CscMatrix) -> KernelResult<()> {
        let n = validate_csc_for_precond(PRECOND_IC0_ID, matrix)?;
        if n == 0 {
            self.dim = 0;
            self.inner = None;
            return Ok(());
        }
        let ic0 = self.inner.as_mut().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "precond.ic0 must be initialized before refactorize_from_csc",
            )
        })?;
        let owned_lower;
        let target = match matrix.storage() {
            MatrixStorage::SymmetricLower | MatrixStorage::General => matrix,
            MatrixStorage::SymmetricUpper => {
                owned_lower = transpose_upper_to_lower(matrix)?;
                &owned_lower
            }
        };
        let sym_ref = SymbolicSparseColMatRef::new_checked(
            n,
            n,
            target.col_ptrs(),
            None,
            target.row_indices(),
        );
        let mat_ref = SparseColMatRef::new(sym_ref, target.values());
        ic0.refactorize(mat_ref).map_err(map_ic0_error)
    }
}

fn map_ic0_error(err: Ic0Error) -> DiagnosticError {
    match err {
        Ic0Error::NotPositiveDefinite { col } => RuntimeNumericalDiagnostic::NotPositiveDefinite {
            backend: PRECOND_IC0_ID.to_string(),
            index: col,
            value: 0.0,
            entity_context: BTreeMap::from([(
                "faer_precond_error".to_string(),
                serde_json::Value::String("NotPositiveDefinite".to_string()),
            )]),
        }
        .into_diagnostic_error(),
        Ic0Error::MissingDiagonal { col } => RuntimeNumericalDiagnostic::ZeroPivot {
            backend: PRECOND_IC0_ID.to_string(),
            pivot_index: col,
            value: 0.0,
            entity_context: BTreeMap::from([(
                "faer_precond_error".to_string(),
                serde_json::Value::String("MissingDiagonal".to_string()),
            )]),
        }
        .into_diagnostic_error(),
        Ic0Error::PatternMismatch => DiagnosticError::new(
            ErrorDomain::PASS,
            ErrorCode::VERSION_MISMATCH,
            "IC(0) refactorization pattern does not match symbolic structure",
        )
        .with_context_str("backend", PRECOND_IC0_ID),
        other => DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!("precond.ic0 failed: {}", other),
        )
        .with_context_str("backend", PRECOND_IC0_ID),
    }
}

impl Preconditioner for Ic0PrecondPlugin {
    fn descriptor(&self) -> PluginDescriptor {
        ic0_precond_descriptor()
    }

    fn is_spd(&self) -> bool {
        true
    }

    fn setup(&mut self, op: &dyn LinearOperator) -> KernelResult<()> {
        let csc = probe_linear_op_to_csc(PRECOND_IC0_ID, op)?;
        self.setup_from_csc(&csc)
    }

    fn apply(&self, r: &[f64], z: &mut [f64]) -> KernelResult<()> {
        let n = self.dim;
        if r.len() != n || z.len() != n {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "precond.ic0 apply dimension mismatch: dim {}, r {}, z {}",
                    n,
                    r.len(),
                    z.len()
                ),
            ));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite input vector in precond.ic0::apply",
            ));
        }
        if n == 0 {
            return Ok(());
        }
        let inner = self.inner.as_ref().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "precond.ic0 must be set up before apply",
            )
        })?;
        let req = inner.apply_scratch(1, Par::Seq);
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);
        let rhs = MatRef::from_column_major_slice(r, n, 1);
        let out = MatMut::from_column_major_slice_mut(z, n, 1);
        inner.apply(out, rhs, Par::Seq, stack);
        Ok(())
    }
}

// ============================================================================
// 3. Ilu0PrecondPlugin (`precond.ilu0` — general, NOT guaranteed SPD)
// ============================================================================

/// Zero-fill incomplete LU (`ILU(0)`) general preconditioner backed by `faer_precond::Ilu0`.
///
/// Declares `guaranteed_spd = false` (`is_spd() == false`), so Stage 2 capability validation
/// and runtime solver checks reject pairing `precond.ilu0` with `solver.minres` or `solver.pcg`.
#[derive(Debug, Default)]
pub struct Ilu0PrecondPlugin {
    inner: Option<Ilu0<usize, f64>>,
    dim: usize,
}

impl Ilu0PrecondPlugin {
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds `ILU(0)` directly from a `CscMatrix` (expanding half-triangle symmetric storage
    /// internally to full `General` so no off-diagonal entries are lost).
    pub fn try_from_csc(matrix: &CscMatrix) -> KernelResult<Self> {
        let mut pc = Self::new();
        pc.setup_from_csc(matrix)?;
        Ok(pc)
    }

    pub fn setup_from_csc(&mut self, matrix: &CscMatrix) -> KernelResult<()> {
        let n = validate_csc_for_precond(PRECOND_ILU0_ID, matrix)?;
        self.dim = n;
        if n == 0 {
            self.inner = None;
            return Ok(());
        }

        let expanded;
        let target = if matrix.storage() == MatrixStorage::General {
            matrix
        } else {
            expanded = matrix.expand_to_general()?;
            &expanded
        };

        let sym_ref = SymbolicSparseColMatRef::new_checked(
            n,
            n,
            target.col_ptrs(),
            None,
            target.row_indices(),
        );
        let mat_ref = SparseColMatRef::new(sym_ref, target.values());
        let ilu0 = Ilu0::try_new(mat_ref).map_err(map_ilu0_error)?;
        self.inner = Some(ilu0);
        Ok(())
    }

    /// Zero-allocation numeric refactorization preserving the existing `ILU(0)` sparsity pattern.
    pub fn refactorize_from_csc(&mut self, matrix: &CscMatrix) -> KernelResult<()> {
        let n = validate_csc_for_precond(PRECOND_ILU0_ID, matrix)?;
        if n == 0 {
            self.dim = 0;
            self.inner = None;
            return Ok(());
        }
        let ilu0 = self.inner.as_mut().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "precond.ilu0 must be initialized before refactorize_from_csc",
            )
        })?;
        let expanded;
        let target = if matrix.storage() == MatrixStorage::General {
            matrix
        } else {
            expanded = matrix.expand_to_general()?;
            &expanded
        };
        let sym_ref = SymbolicSparseColMatRef::new_checked(
            n,
            n,
            target.col_ptrs(),
            None,
            target.row_indices(),
        );
        let mat_ref = SparseColMatRef::new(sym_ref, target.values());
        ilu0.refactorize(mat_ref).map_err(map_ilu0_error)
    }
}

fn map_ilu0_error(err: Ilu0Error) -> DiagnosticError {
    match err {
        Ilu0Error::ZeroPivot { col } => RuntimeNumericalDiagnostic::ZeroPivot {
            backend: PRECOND_ILU0_ID.to_string(),
            pivot_index: col,
            value: 0.0,
            entity_context: BTreeMap::from([(
                "faer_precond_error".to_string(),
                serde_json::Value::String("ZeroPivot".to_string()),
            )]),
        }
        .into_diagnostic_error(),
        Ilu0Error::MissingDiagonal { col } => RuntimeNumericalDiagnostic::ZeroPivot {
            backend: PRECOND_ILU0_ID.to_string(),
            pivot_index: col,
            value: 0.0,
            entity_context: BTreeMap::from([(
                "faer_precond_error".to_string(),
                serde_json::Value::String("MissingDiagonal".to_string()),
            )]),
        }
        .into_diagnostic_error(),
        Ilu0Error::PatternMismatch => DiagnosticError::new(
            ErrorDomain::PASS,
            ErrorCode::VERSION_MISMATCH,
            "ILU(0) refactorization pattern does not match symbolic structure",
        )
        .with_context_str("backend", PRECOND_ILU0_ID),
        other => DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!("precond.ilu0 failed: {}", other),
        )
        .with_context_str("backend", PRECOND_ILU0_ID),
    }
}

impl Preconditioner for Ilu0PrecondPlugin {
    fn descriptor(&self) -> PluginDescriptor {
        ilu0_precond_descriptor()
    }

    fn is_spd(&self) -> bool {
        false
    }

    fn setup(&mut self, op: &dyn LinearOperator) -> KernelResult<()> {
        let csc = probe_linear_op_to_csc(PRECOND_ILU0_ID, op)?;
        self.setup_from_csc(&csc)
    }

    fn apply(&self, r: &[f64], z: &mut [f64]) -> KernelResult<()> {
        let n = self.dim;
        if r.len() != n || z.len() != n {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "precond.ilu0 apply dimension mismatch: dim {}, r {}, z {}",
                    n,
                    r.len(),
                    z.len()
                ),
            ));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite input vector in precond.ilu0::apply",
            ));
        }
        if n == 0 {
            return Ok(());
        }
        let inner = self.inner.as_ref().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "precond.ilu0 must be set up before apply",
            )
        })?;
        let req = inner.apply_scratch(1, Par::Seq);
        let mut mem = MemBuffer::new(req);
        let stack = MemStack::new(&mut mem);
        let rhs = MatRef::from_column_major_slice(r, n, 1);
        let out = MatMut::from_column_major_slice_mut(z, n, 1);
        inner.apply(out, rhs, Par::Seq, stack);
        Ok(())
    }
}
