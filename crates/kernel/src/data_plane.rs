//! Zero-copy self-describing data plane: devices, field buffers, and validated CSC/CSR matrices.
//!
//! All numeric arrays use `f64`, indices use zero-based `usize`, and shared buffers
//! are `Send + Sync` with controlled Copy-on-Write (CoW) updates that bump buffer versions.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

/// Execution/storage device identifier.
///
/// v0.1 implements CPU execution only; CUDA and WGPU variants are reserved for future tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DeviceKind {
    #[default]
    Cpu,
    Cuda(usize),
    Wgpu(usize),
}

/// Open location tag string owned by higher layers (kernel attaches no domain semantics).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LocationTag(pub String);

impl LocationTag {
    pub fn new(tag: impl Into<String>) -> Self {
        Self(tag.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Scalar entry type stored in a `FieldBuffer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    F64,
    Usize,
}

/// Monotonic version counter incremented on every controlled CoW write of a `FieldBuffer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
pub struct BufferVersion(pub u64);

/// Self-describing metadata for a flat `FieldBuffer`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FieldMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub device: DeviceKind,
    pub location: LocationTag,
    pub units: Option<String>,
    pub version: BufferVersion,
}

#[derive(Debug, Clone)]
enum FieldStorage {
    F64(Arc<[f64]>),
    Usize(Arc<[usize]>),
}

/// Flat zero-copy self-describing data buffer.
///
/// Read-only views (`as_f64_slice`, `as_f64_arc`, etc.) share ownership without copying.
/// Mutations go exclusively through controlled CoW helpers that produce a new buffer
/// with an incremented `BufferVersion`, leaving existing views pointing to the old data.
#[derive(Debug, Clone)]
pub struct FieldBuffer {
    meta: FieldMeta,
    storage: FieldStorage,
}

fn checked_shape_len(shape: &[usize]) -> KernelResult<usize> {
    let mut total: usize = 1;
    for &dim in shape {
        total = total.checked_mul(dim).ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INDEX_OVERFLOW,
                "FieldBuffer shape product overflows usize",
            )
        })?;
    }
    Ok(total)
}

impl FieldBuffer {
    /// Constructs a CPU `f64` buffer after validating `shape` against `data.len()`.
    pub fn new_f64(
        name: impl Into<String>,
        shape: Vec<usize>,
        location: LocationTag,
        units: Option<String>,
        data: Vec<f64>,
    ) -> KernelResult<Self> {
        let expected = checked_shape_len(&shape)?;
        if expected != data.len() {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "FieldBuffer data length {} does not match shape product {}",
                    data.len(),
                    expected
                ),
            )
            .with_context_usize("data_len", data.len())
            .with_context_usize("expected_len", expected));
        }
        Ok(Self {
            meta: FieldMeta {
                name: name.into(),
                dtype: DType::F64,
                shape,
                device: DeviceKind::Cpu,
                location,
                units,
                version: BufferVersion(1),
            },
            storage: FieldStorage::F64(Arc::from(data)),
        })
    }

    /// Constructs a CPU `usize` index buffer after validating `shape` against `data.len()`.
    pub fn new_usize(
        name: impl Into<String>,
        shape: Vec<usize>,
        location: LocationTag,
        units: Option<String>,
        data: Vec<usize>,
    ) -> KernelResult<Self> {
        let expected = checked_shape_len(&shape)?;
        if expected != data.len() {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "FieldBuffer data length {} does not match shape product {}",
                    data.len(),
                    expected
                ),
            )
            .with_context_usize("data_len", data.len())
            .with_context_usize("expected_len", expected));
        }
        Ok(Self {
            meta: FieldMeta {
                name: name.into(),
                dtype: DType::Usize,
                shape,
                device: DeviceKind::Cpu,
                location,
                units,
                version: BufferVersion(1),
            },
            storage: FieldStorage::Usize(Arc::from(data)),
        })
    }

    pub fn meta(&self) -> &FieldMeta {
        &self.meta
    }

    pub fn version(&self) -> BufferVersion {
        self.meta.version
    }

    pub fn device(&self) -> DeviceKind {
        self.meta.device
    }

    pub fn len(&self) -> usize {
        match &self.storage {
            FieldStorage::F64(a) => a.len(),
            FieldStorage::Usize(a) => a.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Zero-copy read-only slice view for `f64` buffers.
    pub fn as_f64_slice(&self) -> KernelResult<&[f64]> {
        match &self.storage {
            FieldStorage::F64(arc) => Ok(arc),
            FieldStorage::Usize(_) => Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_ARGUMENT,
                format!("FieldBuffer '{}' has dtype Usize, expected F64", self.meta.name),
            )),
        }
    }

    /// Zero-copy read-only shared ownership handle for `f64` buffers.
    pub fn as_f64_arc(&self) -> KernelResult<Arc<[f64]>> {
        match &self.storage {
            FieldStorage::F64(arc) => Ok(Arc::clone(arc)),
            FieldStorage::Usize(_) => Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_ARGUMENT,
                format!("FieldBuffer '{}' has dtype Usize, expected F64", self.meta.name),
            )),
        }
    }

    /// Zero-copy read-only slice view for `usize` buffers.
    pub fn as_usize_slice(&self) -> KernelResult<&[usize]> {
        match &self.storage {
            FieldStorage::Usize(arc) => Ok(arc),
            FieldStorage::F64(_) => Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_ARGUMENT,
                format!("FieldBuffer '{}' has dtype F64, expected Usize", self.meta.name),
            )),
        }
    }

    /// Zero-copy read-only shared ownership handle for `usize` buffers.
    pub fn as_usize_arc(&self) -> KernelResult<Arc<[usize]>> {
        match &self.storage {
            FieldStorage::Usize(arc) => Ok(Arc::clone(arc)),
            FieldStorage::F64(_) => Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_ARGUMENT,
                format!("FieldBuffer '{}' has dtype F64, expected Usize", self.meta.name),
            )),
        }
    }

    /// Controlled CoW update for `f64` buffers: copies the underlying data, applies `f`,
    /// and returns a new `FieldBuffer` with `version + 1`. Existing views stay intact.
    pub fn cow_update_f64<F>(&self, f: F) -> KernelResult<Self>
    where
        F: FnOnce(&mut [f64]),
    {
        let mut owned = self.as_f64_slice()?.to_vec();
        f(&mut owned);
        let mut new_meta = self.meta.clone();
        new_meta.version = BufferVersion(self.meta.version.0 + 1);
        Ok(Self {
            meta: new_meta,
            storage: FieldStorage::F64(Arc::from(owned)),
        })
    }

    /// Controlled CoW update for `usize` buffers: copies the underlying data, applies `f`,
    /// and returns a new `FieldBuffer` with `version + 1`. Existing views stay intact.
    pub fn cow_update_usize<F>(&self, f: F) -> KernelResult<Self>
    where
        F: FnOnce(&mut [usize]),
    {
        let mut owned = self.as_usize_slice()?.to_vec();
        f(&mut owned);
        let mut new_meta = self.meta.clone();
        new_meta.version = BufferVersion(self.meta.version.0 + 1);
        Ok(Self {
            meta: new_meta,
            storage: FieldStorage::Usize(Arc::from(owned)),
        })
    }

    /// Explicit device transfer boundary. v0.1 supports `DeviceKind::Cpu` only.
    pub fn to_device(&self, target: DeviceKind) -> KernelResult<Self> {
        if target == self.meta.device {
            return Ok(self.clone());
        }
        Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!(
                "Device transfer from {:?} to {:?} is not supported in v0.1 (CPU only)",
                self.meta.device, target
            ),
        ))
    }
}

/// Storage symmetry convention for sparse matrices.
///
/// Storage convention does NOT imply definiteness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum MatrixStorage {
    #[default]
    General,
    SymmetricUpper,
    SymmetricLower,
}

/// Checked cast from `usize` to `i32` for third-party solver backend interop.
pub fn checked_usize_to_i32(value: usize) -> KernelResult<i32> {
    i32::try_from(value).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INDEX_OVERFLOW,
            format!("Index {} overflows i32 backend representation", value),
        )
        .with_context_usize("value", value)
    })
}

/// Checked cast from `usize` to `i64` for third-party solver backend interop.
pub fn checked_usize_to_i64(value: usize) -> KernelResult<i64> {
    i64::try_from(value).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INDEX_OVERFLOW,
            format!("Index {} overflows i64 backend representation", value),
        )
        .with_context_usize("value", value)
    })
}

/// Checked slice cast from `&[usize]` to `Vec<i32>`.
pub fn checked_indices_to_i32(indices: &[usize]) -> KernelResult<Vec<i32>> {
    indices.iter().copied().map(checked_usize_to_i32).collect()
}

/// Checked slice cast from `&[usize]` to `Vec<i64>`.
pub fn checked_indices_to_i64(indices: &[usize]) -> KernelResult<Vec<i64>> {
    indices.iter().copied().map(checked_usize_to_i64).collect()
}

/// Validated compressed-column sparsity pattern shared between symbolic analysis and matrices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparsityPattern {
    nrows: usize,
    ncols: usize,
    device: DeviceKind,
    storage: MatrixStorage,
    col_ptrs: Arc<[usize]>,
    row_indices: Arc<[usize]>,
}

impl SparsityPattern {
    pub fn try_new(
        nrows: usize,
        ncols: usize,
        storage: MatrixStorage,
        device: DeviceKind,
        col_ptrs: Vec<usize>,
        row_indices: Vec<usize>,
    ) -> KernelResult<Self> {
        validate_csc_structure(nrows, ncols, storage, device, &col_ptrs, &row_indices)?;
        Ok(Self {
            nrows,
            ncols,
            device,
            storage,
            col_ptrs: Arc::from(col_ptrs),
            row_indices: Arc::from(row_indices),
        })
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn nnz(&self) -> usize {
        self.row_indices.len()
    }

    pub fn device(&self) -> DeviceKind {
        self.device
    }

    pub fn storage(&self) -> MatrixStorage {
        self.storage
    }

    pub fn col_ptrs(&self) -> &[usize] {
        &self.col_ptrs
    }

    pub fn row_indices(&self) -> &[usize] {
        &self.row_indices
    }
}

fn validate_device_cpu(device: DeviceKind) -> KernelResult<()> {
    if device != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!("Device {:?} is not supported in v0.1 (CPU only)", device),
        ));
    }
    Ok(())
}

fn validate_square_for_symmetric(
    nrows: usize,
    ncols: usize,
    storage: MatrixStorage,
) -> KernelResult<()> {
    if storage != MatrixStorage::General && nrows != ncols {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!(
                "Symmetric storage {:?} requires a square matrix, got {}x{}",
                storage, nrows, ncols
            ),
        )
        .with_context_usize("nrows", nrows)
        .with_context_usize("ncols", ncols));
    }
    Ok(())
}

fn validate_csc_structure(
    nrows: usize,
    ncols: usize,
    storage: MatrixStorage,
    device: DeviceKind,
    col_ptrs: &[usize],
    row_indices: &[usize],
) -> KernelResult<()> {
    validate_device_cpu(device)?;
    validate_square_for_symmetric(nrows, ncols, storage)?;

    let expected_ptrs = ncols.checked_add(1).ok_or_else(|| {
        DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INDEX_OVERFLOW,
            "ncols + 1 overflows usize",
        )
    })?;
    if col_ptrs.len() != expected_ptrs {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!(
                "CSC col_ptrs length {} does not match ncols + 1 ({})",
                col_ptrs.len(),
                expected_ptrs
            ),
        ));
    }
    if col_ptrs[0] != 0 {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!("CSC col_ptrs[0] must be 0, got {}", col_ptrs[0]),
        ));
    }
    for j in 0..ncols {
        if col_ptrs[j] > col_ptrs[j + 1] {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_SPARSE_MATRIX,
                format!(
                    "CSC col_ptrs is not monotonic at column {}: {} > {}",
                    j,
                    col_ptrs[j],
                    col_ptrs[j + 1]
                ),
            ));
        }
    }
    let nnz = col_ptrs[ncols];
    if row_indices.len() != nnz {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!(
                "CSC row_indices length {} does not match col_ptrs[ncols] ({})",
                row_indices.len(),
                nnz
            ),
        ));
    }

    for j in 0..ncols {
        let start = col_ptrs[j];
        let end = col_ptrs[j + 1];
        let mut prev_row: Option<usize> = None;
        for &row in &row_indices[start..end] {
            if row >= nrows {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::INVALID_SPARSE_MATRIX,
                    format!("CSC row index {} out of bounds (nrows = {}) in col {}", row, nrows, j),
                ));
            }
            if let Some(prev) = prev_row {
                if row <= prev {
                    return Err(DiagnosticError::new(
                        ErrorDomain::DATA_PLANE,
                        ErrorCode::INVALID_SPARSE_MATRIX,
                        format!(
                            "CSC row indices in col {} are not strictly increasing ({} followed by {})",
                            j, prev, row
                        ),
                    ));
                }
            }
            match storage {
                MatrixStorage::General => {}
                MatrixStorage::SymmetricUpper => {
                    if row > j {
                        return Err(DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INVALID_SPARSE_MATRIX,
                            format!(
                                "CSC SymmetricUpper entry ({}, {}) lies in strict lower triangle",
                                row, j
                            ),
                        ));
                    }
                }
                MatrixStorage::SymmetricLower => {
                    if row < j {
                        return Err(DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INVALID_SPARSE_MATRIX,
                            format!(
                                "CSC SymmetricLower entry ({}, {}) lies in strict upper triangle",
                                row, j
                            ),
                        ));
                    }
                }
            }
            prev_row = Some(row);
        }
    }
    Ok(())
}

fn validate_csr_structure(
    nrows: usize,
    ncols: usize,
    storage: MatrixStorage,
    device: DeviceKind,
    row_ptrs: &[usize],
    col_indices: &[usize],
) -> KernelResult<()> {
    validate_device_cpu(device)?;
    validate_square_for_symmetric(nrows, ncols, storage)?;

    let expected_ptrs = nrows.checked_add(1).ok_or_else(|| {
        DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INDEX_OVERFLOW,
            "nrows + 1 overflows usize",
        )
    })?;
    if row_ptrs.len() != expected_ptrs {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!(
                "CSR row_ptrs length {} does not match nrows + 1 ({})",
                row_ptrs.len(),
                expected_ptrs
            ),
        ));
    }
    if row_ptrs[0] != 0 {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!("CSR row_ptrs[0] must be 0, got {}", row_ptrs[0]),
        ));
    }
    for i in 0..nrows {
        if row_ptrs[i] > row_ptrs[i + 1] {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_SPARSE_MATRIX,
                format!(
                    "CSR row_ptrs is not monotonic at row {}: {} > {}",
                    i,
                    row_ptrs[i],
                    row_ptrs[i + 1]
                ),
            ));
        }
    }
    let nnz = row_ptrs[nrows];
    if col_indices.len() != nnz {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!(
                "CSR col_indices length {} does not match row_ptrs[nrows] ({})",
                col_indices.len(),
                nnz
            ),
        ));
    }

    for i in 0..nrows {
        let start = row_ptrs[i];
        let end = row_ptrs[i + 1];
        let mut prev_col: Option<usize> = None;
        for &col in &col_indices[start..end] {
            if col >= ncols {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::INVALID_SPARSE_MATRIX,
                    format!("CSR col index {} out of bounds (ncols = {}) in row {}", col, ncols, i),
                ));
            }
            if let Some(prev) = prev_col {
                if col <= prev {
                    return Err(DiagnosticError::new(
                        ErrorDomain::DATA_PLANE,
                        ErrorCode::INVALID_SPARSE_MATRIX,
                        format!(
                            "CSR col indices in row {} are not strictly increasing ({} followed by {})",
                            i, prev, col
                        ),
                    ));
                }
            }
            match storage {
                MatrixStorage::General => {}
                MatrixStorage::SymmetricUpper => {
                    if col < i {
                        return Err(DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INVALID_SPARSE_MATRIX,
                            format!(
                                "CSR SymmetricUpper entry ({}, {}) lies in strict lower triangle",
                                i, col
                            ),
                        ));
                    }
                }
                MatrixStorage::SymmetricLower => {
                    if col > i {
                        return Err(DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INVALID_SPARSE_MATRIX,
                            format!(
                                "CSR SymmetricLower entry ({}, {}) lies in strict upper triangle",
                                i, col
                            ),
                        ));
                    }
                }
            }
            prev_col = Some(col);
        }
    }
    Ok(())
}

/// Validated Compressed Sparse Column (`CSC`) matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct CscMatrix {
    nrows: usize,
    ncols: usize,
    device: DeviceKind,
    storage: MatrixStorage,
    col_ptrs: Arc<[usize]>,
    row_indices: Arc<[usize]>,
    values: Arc<[f64]>,
}

impl CscMatrix {
    /// Strict constructor validating all CSC structural and storage invariants.
    pub fn try_new(
        nrows: usize,
        ncols: usize,
        storage: MatrixStorage,
        device: DeviceKind,
        col_ptrs: Vec<usize>,
        row_indices: Vec<usize>,
        values: Vec<f64>,
    ) -> KernelResult<Self> {
        validate_csc_structure(nrows, ncols, storage, device, &col_ptrs, &row_indices)?;
        if values.len() != row_indices.len() {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_SPARSE_MATRIX,
                format!(
                    "CSC values length {} does not match nnz {}",
                    values.len(),
                    row_indices.len()
                ),
            ));
        }
        Ok(Self {
            nrows,
            ncols,
            device,
            storage,
            col_ptrs: Arc::from(col_ptrs),
            row_indices: Arc::from(row_indices),
            values: Arc::from(values),
        })
    }

    /// Builds a frozen `CscMatrix` from `(row, col, val)` triplets, summing duplicates.
    ///
    /// Entries outside bounds or in the forbidden triangle for symmetric storage are rejected.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        storage: MatrixStorage,
        triplets: &[(usize, usize, f64)],
    ) -> KernelResult<Self> {
        validate_square_for_symmetric(nrows, ncols, storage)?;

        let mut sorted: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
        for &(r, c, v) in triplets {
            if r >= nrows || c >= ncols {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::INVALID_SPARSE_MATRIX,
                    format!(
                        "Triplet ({}, {}) out of bounds for {}x{} matrix",
                        r, c, nrows, ncols
                    ),
                ));
            }
            match storage {
                MatrixStorage::General => {}
                MatrixStorage::SymmetricUpper => {
                    if r > c {
                        return Err(DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INVALID_SPARSE_MATRIX,
                            format!(
                                "Triplet ({}, {}) violates SymmetricUpper storage",
                                r, c
                            ),
                        ));
                    }
                }
                MatrixStorage::SymmetricLower => {
                    if r < c {
                        return Err(DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INVALID_SPARSE_MATRIX,
                            format!(
                                "Triplet ({}, {}) violates SymmetricLower storage",
                                r, c
                            ),
                        ));
                    }
                }
            }
            sorted.push((c, r, v));
        }
        sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut col_ptrs = vec![0usize; ncols + 1];
        let mut row_indices = Vec::with_capacity(sorted.len());
        let mut values = Vec::with_capacity(sorted.len());

        let mut idx = 0usize;
        while idx < sorted.len() {
            let (col, row, mut sum) = sorted[idx];
            idx += 1;
            while idx < sorted.len() && sorted[idx].0 == col && sorted[idx].1 == row {
                sum += sorted[idx].2;
                idx += 1;
            }
            row_indices.push(row);
            values.push(sum);
            col_ptrs[col + 1] += 1;
        }
        for j in 0..ncols {
            col_ptrs[j + 1] += col_ptrs[j];
        }

        Self::try_new(
            nrows,
            ncols,
            storage,
            DeviceKind::Cpu,
            col_ptrs,
            row_indices,
            values,
        )
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn device(&self) -> DeviceKind {
        self.device
    }

    pub fn storage(&self) -> MatrixStorage {
        self.storage
    }

    pub fn col_ptrs(&self) -> &[usize] {
        &self.col_ptrs
    }

    pub fn row_indices(&self) -> &[usize] {
        &self.row_indices
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Zero-copy sparsity pattern view sharing `col_ptrs` and `row_indices`.
    pub fn pattern(&self) -> SparsityPattern {
        SparsityPattern {
            nrows: self.nrows,
            ncols: self.ncols,
            device: self.device,
            storage: self.storage,
            col_ptrs: Arc::clone(&self.col_ptrs),
            row_indices: Arc::clone(&self.row_indices),
        }
    }

    /// Controlled numeric update preserving the exact sparsity pattern.
    pub fn with_updated_values(&self, new_values: Vec<f64>) -> KernelResult<Self> {
        if new_values.len() != self.values.len() {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_SPARSE_MATRIX,
                format!(
                    "Updated values length {} does not match existing nnz {}",
                    new_values.len(),
                    self.values.len()
                ),
            ));
        }
        Ok(Self {
            nrows: self.nrows,
            ncols: self.ncols,
            device: self.device,
            storage: self.storage,
            col_ptrs: Arc::clone(&self.col_ptrs),
            row_indices: Arc::clone(&self.row_indices),
            values: Arc::from(new_values),
        })
    }

    /// Explicitly expands half-triangle symmetric storage into `MatrixStorage::General`.
    pub fn expand_to_general(&self) -> KernelResult<Self> {
        if self.storage == MatrixStorage::General {
            return Ok(self.clone());
        }
        let mut triplets = Vec::with_capacity(self.nnz() * 2);
        for j in 0..self.ncols {
            for idx in self.col_ptrs[j]..self.col_ptrs[j + 1] {
                let i = self.row_indices[idx];
                let v = self.values[idx];
                triplets.push((i, j, v));
                if i != j {
                    triplets.push((j, i, v));
                }
            }
        }
        Self::from_triplets(self.nrows, self.ncols, MatrixStorage::General, &triplets)
    }

    /// Sparse matrix-vector product `y = A * x` honoring `MatrixStorage`.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) -> KernelResult<()> {
        if x.len() != self.ncols || y.len() != self.nrows {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "SpMV dimension mismatch: A is {}x{}, x len {}, y len {}",
                    self.nrows,
                    self.ncols,
                    x.len(),
                    y.len()
                ),
            ));
        }
        y.fill(0.0);
        for j in 0..self.ncols {
            let xj = x[j];
            for idx in self.col_ptrs[j]..self.col_ptrs[j + 1] {
                let i = self.row_indices[idx];
                let v = self.values[idx];
                y[i] += v * xj;
                if self.storage != MatrixStorage::General && i != j {
                    y[j] += v * x[i];
                }
            }
        }
        Ok(())
    }

    /// Transposed sparse matrix-vector product `y = A^T * x`.
    pub fn spmv_transpose(&self, x: &[f64], y: &mut [f64]) -> KernelResult<()> {
        if x.len() != self.nrows || y.len() != self.ncols {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "SpMV^T dimension mismatch: A is {}x{}, x len {}, y len {}",
                    self.nrows,
                    self.ncols,
                    x.len(),
                    y.len()
                ),
            ));
        }
        if self.storage != MatrixStorage::General {
            return self.spmv(x, y);
        }
        y.fill(0.0);
        for j in 0..self.ncols {
            let mut acc = 0.0;
            for idx in self.col_ptrs[j]..self.col_ptrs[j + 1] {
                let i = self.row_indices[idx];
                acc += self.values[idx] * x[i];
            }
            y[j] = acc;
        }
        Ok(())
    }

    /// Converts this CSC matrix to CSR preserving `storage`.
    pub fn to_csr(&self) -> KernelResult<CsrMatrix> {
        let mut triplets = Vec::with_capacity(self.nnz());
        for j in 0..self.ncols {
            for idx in self.col_ptrs[j]..self.col_ptrs[j + 1] {
                triplets.push((self.row_indices[idx], j, self.values[idx]));
            }
        }
        CsrMatrix::from_triplets(self.nrows, self.ncols, self.storage, &triplets)
    }

    /// Infinity norm `||A||_inf = max_i sum_j |A_ij|`. Propagates `NaN` if any entry is `NaN`.
    pub fn norm_inf(&self) -> f64 {
        let mut row_sums = vec![0.0; self.nrows];
        for j in 0..self.ncols {
            for idx in self.col_ptrs[j]..self.col_ptrs[j + 1] {
                let i = self.row_indices[idx];
                let a = self.values[idx].abs();
                row_sums[i] += a;
                if self.storage != MatrixStorage::General && i != j {
                    row_sums[j] += a;
                }
            }
        }
        row_sums
            .into_iter()
            .fold(0.0_f64, |acc, v| if acc.is_nan() || v.is_nan() { f64::NAN } else { acc.max(v) })
    }

    /// Explicit device transfer boundary. v0.1 supports CPU only.
    pub fn to_device(&self, target: DeviceKind) -> KernelResult<Self> {
        if target == self.device {
            return Ok(self.clone());
        }
        Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!(
                "Matrix device transfer from {:?} to {:?} is not supported in v0.1 (CPU only)",
                self.device, target
            ),
        ))
    }
}

/// Validated Compressed Sparse Row (`CSR`) matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    nrows: usize,
    ncols: usize,
    device: DeviceKind,
    storage: MatrixStorage,
    row_ptrs: Arc<[usize]>,
    col_indices: Arc<[usize]>,
    values: Arc<[f64]>,
}

impl CsrMatrix {
    /// Strict constructor validating all CSR structural and storage invariants.
    pub fn try_new(
        nrows: usize,
        ncols: usize,
        storage: MatrixStorage,
        device: DeviceKind,
        row_ptrs: Vec<usize>,
        col_indices: Vec<usize>,
        values: Vec<f64>,
    ) -> KernelResult<Self> {
        validate_csr_structure(nrows, ncols, storage, device, &row_ptrs, &col_indices)?;
        if values.len() != col_indices.len() {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_SPARSE_MATRIX,
                format!(
                    "CSR values length {} does not match nnz {}",
                    values.len(),
                    col_indices.len()
                ),
            ));
        }
        Ok(Self {
            nrows,
            ncols,
            device,
            storage,
            row_ptrs: Arc::from(row_ptrs),
            col_indices: Arc::from(col_indices),
            values: Arc::from(values),
        })
    }

    /// Builds a frozen `CsrMatrix` from `(row, col, val)` triplets, summing duplicates.
    pub fn from_triplets(
        nrows: usize,
        ncols: usize,
        storage: MatrixStorage,
        triplets: &[(usize, usize, f64)],
    ) -> KernelResult<Self> {
        validate_square_for_symmetric(nrows, ncols, storage)?;

        let mut sorted: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
        for &(r, c, v) in triplets {
            if r >= nrows || c >= ncols {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::INVALID_SPARSE_MATRIX,
                    format!(
                        "Triplet ({}, {}) out of bounds for {}x{} matrix",
                        r, c, nrows, ncols
                    ),
                ));
            }
            match storage {
                MatrixStorage::General => {}
                MatrixStorage::SymmetricUpper => {
                    if r > c {
                        return Err(DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INVALID_SPARSE_MATRIX,
                            format!("Triplet ({}, {}) violates SymmetricUpper storage", r, c),
                        ));
                    }
                }
                MatrixStorage::SymmetricLower => {
                    if r < c {
                        return Err(DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INVALID_SPARSE_MATRIX,
                            format!("Triplet ({}, {}) violates SymmetricLower storage", r, c),
                        ));
                    }
                }
            }
            sorted.push((r, c, v));
        }
        sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut row_ptrs = vec![0usize; nrows + 1];
        let mut col_indices = Vec::with_capacity(sorted.len());
        let mut values = Vec::with_capacity(sorted.len());

        let mut idx = 0usize;
        while idx < sorted.len() {
            let (row, col, mut sum) = sorted[idx];
            idx += 1;
            while idx < sorted.len() && sorted[idx].0 == row && sorted[idx].1 == col {
                sum += sorted[idx].2;
                idx += 1;
            }
            col_indices.push(col);
            values.push(sum);
            row_ptrs[row + 1] += 1;
        }
        for i in 0..nrows {
            row_ptrs[i + 1] += row_ptrs[i];
        }

        Self::try_new(
            nrows,
            ncols,
            storage,
            DeviceKind::Cpu,
            row_ptrs,
            col_indices,
            values,
        )
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn device(&self) -> DeviceKind {
        self.device
    }

    pub fn storage(&self) -> MatrixStorage {
        self.storage
    }

    pub fn row_ptrs(&self) -> &[usize] {
        &self.row_ptrs
    }

    pub fn col_indices(&self) -> &[usize] {
        &self.col_indices
    }

    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Explicitly expands half-triangle symmetric storage into `MatrixStorage::General`.
    pub fn expand_to_general(&self) -> KernelResult<Self> {
        if self.storage == MatrixStorage::General {
            return Ok(self.clone());
        }
        let mut triplets = Vec::with_capacity(self.nnz() * 2);
        for i in 0..self.nrows {
            for idx in self.row_ptrs[i]..self.row_ptrs[i + 1] {
                let j = self.col_indices[idx];
                let v = self.values[idx];
                triplets.push((i, j, v));
                if i != j {
                    triplets.push((j, i, v));
                }
            }
        }
        Self::from_triplets(self.nrows, self.ncols, MatrixStorage::General, &triplets)
    }

    /// Sparse matrix-vector product `y = A * x` honoring `MatrixStorage`.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) -> KernelResult<()> {
        if x.len() != self.ncols || y.len() != self.nrows {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "SpMV dimension mismatch: A is {}x{}, x len {}, y len {}",
                    self.nrows,
                    self.ncols,
                    x.len(),
                    y.len()
                ),
            ));
        }
        y.fill(0.0);
        for i in 0..self.nrows {
            for idx in self.row_ptrs[i]..self.row_ptrs[i + 1] {
                let j = self.col_indices[idx];
                let v = self.values[idx];
                y[i] += v * x[j];
                if self.storage != MatrixStorage::General && i != j {
                    y[j] += v * x[i];
                }
            }
        }
        Ok(())
    }

    /// Converts this CSR matrix to CSC preserving `storage`.
    pub fn to_csc(&self) -> KernelResult<CscMatrix> {
        let mut triplets = Vec::with_capacity(self.nnz());
        for i in 0..self.nrows {
            for idx in self.row_ptrs[i]..self.row_ptrs[i + 1] {
                triplets.push((i, self.col_indices[idx], self.values[idx]));
            }
        }
        CscMatrix::from_triplets(self.nrows, self.ncols, self.storage, &triplets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn types_are_send_sync() {
        assert_send_sync::<FieldBuffer>();
        assert_send_sync::<CscMatrix>();
        assert_send_sync::<CsrMatrix>();
        assert_send_sync::<SparsityPattern>();
    }

    #[test]
    fn field_buffer_zero_copy_view_and_cow_version_bump() {
        let buf = FieldBuffer::new_f64(
            "u",
            vec![3],
            LocationTag::new("custom_loc"),
            Some("m".to_string()),
            vec![1.0, 2.0, 3.0],
        )
        .unwrap();
        let old_view = buf.as_f64_arc().unwrap();
        assert!(Arc::ptr_eq(&old_view, &buf.as_f64_arc().unwrap()));
        assert_eq!(buf.version(), BufferVersion(1));

        let updated = buf.cow_update_f64(|s| s[1] = 42.0).unwrap();
        assert_eq!(updated.version(), BufferVersion(2));
        assert_eq!(updated.as_f64_slice().unwrap(), &[1.0, 42.0, 3.0]);
        // Existing view remains unchanged and points to original memory.
        assert_eq!(&*old_view, &[1.0, 2.0, 3.0]);
        assert_eq!(buf.version(), BufferVersion(1));

        assert!(buf.to_device(DeviceKind::Cuda(0)).is_err());
    }

    #[test]
    fn csc_rejects_invalid_inputs() {
        // Non-zero start
        assert!(CscMatrix::try_new(
            2,
            2,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![1, 1, 1],
            vec![0],
            vec![1.0],
        )
        .is_err());

        // Non-monotonic col_ptrs
        assert!(CscMatrix::try_new(
            2,
            2,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![0, 2, 1],
            vec![0],
            vec![1.0],
        )
        .is_err());

        // Wrong col_ptrs length
        assert!(CscMatrix::try_new(
            2,
            2,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![0, 0],
            vec![],
            vec![],
        )
        .is_err());

        // Unsorted / duplicate indices in column
        assert!(CscMatrix::try_new(
            3,
            1,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![0, 2],
            vec![2, 1],
            vec![1.0, 2.0],
        )
        .is_err());
        assert!(CscMatrix::try_new(
            3,
            1,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![0, 2],
            vec![1, 1],
            vec![1.0, 2.0],
        )
        .is_err());

        // Out-of-bounds row index
        assert!(CscMatrix::try_new(
            2,
            2,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![0, 1, 1],
            vec![2],
            vec![1.0],
        )
        .is_err());

        // Non-square symmetric
        assert!(CscMatrix::try_new(
            2,
            3,
            MatrixStorage::SymmetricUpper,
            DeviceKind::Cpu,
            vec![0, 0, 0, 0],
            vec![],
            vec![],
        )
        .is_err());

        // SymmetricUpper with lower triangle entry (row > col)
        assert!(CscMatrix::try_new(
            2,
            2,
            MatrixStorage::SymmetricUpper,
            DeviceKind::Cpu,
            vec![0, 1, 1],
            vec![1],
            vec![5.0],
        )
        .is_err());

        // SymmetricLower with upper triangle entry (row < col)
        assert!(CscMatrix::try_new(
            2,
            2,
            MatrixStorage::SymmetricLower,
            DeviceKind::Cpu,
            vec![0, 0, 1],
            vec![0],
            vec![5.0],
        )
        .is_err());

        // Length mismatch between values and nnz
        assert!(CscMatrix::try_new(
            2,
            2,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![0, 1, 1],
            vec![0],
            vec![1.0, 2.0],
        )
        .is_err());
    }

    #[test]
    fn csr_rejects_invalid_inputs() {
        // Non-zero start
        assert!(CsrMatrix::try_new(
            2,
            2,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![1, 1, 1],
            vec![0],
            vec![1.0],
        )
        .is_err());

        // SymmetricUpper with lower entry (col < row)
        assert!(CsrMatrix::try_new(
            2,
            2,
            MatrixStorage::SymmetricUpper,
            DeviceKind::Cpu,
            vec![0, 0, 1],
            vec![0],
            vec![1.0],
        )
        .is_err());

        // SymmetricLower with upper entry (col > row)
        assert!(CsrMatrix::try_new(
            2,
            2,
            MatrixStorage::SymmetricLower,
            DeviceKind::Cpu,
            vec![0, 1, 1],
            vec![1],
            vec![1.0],
        )
        .is_err());

        // Unsorted col_indices
        assert!(CsrMatrix::try_new(
            1,
            3,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![0, 2],
            vec![2, 0],
            vec![1.0, 2.0],
        )
        .is_err());
    }

    #[test]
    fn triplet_duplicate_summation_and_symmetry_expansion() {
        let upper = CscMatrix::from_triplets(
            2,
            2,
            MatrixStorage::SymmetricUpper,
            &[(0, 0, 2.0), (0, 0, 3.0), (0, 1, -1.0), (1, 1, 4.0)],
        )
        .unwrap();
        assert_eq!(upper.values(), &[5.0, -1.0, 4.0]);

        let mut y_sym = [0.0; 2];
        upper.spmv(&[1.0, 2.0], &mut y_sym).unwrap();
        assert_eq!(y_sym, [3.0, 7.0]);

        let gen = upper.expand_to_general().unwrap();
        assert_eq!(gen.storage(), MatrixStorage::General);
        assert_eq!(gen.nnz(), 4);
        let mut y_gen = [0.0; 2];
        gen.spmv(&[1.0, 2.0], &mut y_gen).unwrap();
        assert_eq!(y_gen, y_sym);

        let csr = upper.to_csr().unwrap();
        let mut y_csr = [0.0; 2];
        csr.spmv(&[1.0, 2.0], &mut y_csr).unwrap();
        assert_eq!(y_csr, y_sym);
    }

    #[test]
    fn checked_index_overflow_guard() {
        assert_eq!(checked_usize_to_i32(42).unwrap(), 42);
        assert_eq!(checked_indices_to_i32(&[0, 1, 2]).unwrap(), vec![0, 1, 2]);
        assert_eq!(checked_indices_to_i64(&[0, 1, 2]).unwrap(), vec![0, 1, 2]);
        let err = checked_usize_to_i32((i32::MAX as usize) + 1).unwrap_err();
        assert_eq!(err.code.as_str(), ErrorCode::INDEX_OVERFLOW);
    }

    #[test]
    fn usize_buffer_cow_and_symmetric_lower_csr_csc_roundtrip() {
        let idx_buf = FieldBuffer::new_usize(
            "conn",
            vec![2, 2],
            LocationTag::new("block"),
            None,
            vec![0, 1, 1, 2],
        )
        .unwrap();
        let view = idx_buf.as_usize_arc().unwrap();
        let next = idx_buf.cow_update_usize(|s| s[0] = 9).unwrap();
        assert_eq!(next.version(), BufferVersion(2));
        assert_eq!(next.as_usize_slice().unwrap(), &[9, 1, 1, 2]);
        assert_eq!(&*view, &[0, 1, 1, 2]);

        let lower_csc = CscMatrix::from_triplets(
            3,
            3,
            MatrixStorage::SymmetricLower,
            &[(0, 0, 2.0), (1, 0, -1.0), (1, 1, 3.0), (2, 1, 4.0), (2, 2, 5.0)],
        )
        .unwrap();
        let lower_csr = lower_csc.to_csr().unwrap();
        let back_csc = lower_csr.to_csc().unwrap();
        assert_eq!(lower_csc, back_csc);

        let exp_csr = lower_csr.expand_to_general().unwrap();
        let mut y1 = [0.0; 3];
        let mut y2 = [0.0; 3];
        lower_csr.spmv(&[1.0, 2.0, 3.0], &mut y1).unwrap();
        exp_csr.spmv(&[1.0, 2.0, 3.0], &mut y2).unwrap();
        assert_eq!(y1, y2);

        // Empty 0x0 matrix is valid; unsupported CUDA device is rejected.
        let empty = CscMatrix::try_new(
            0,
            0,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![0],
            vec![],
            vec![],
        )
        .unwrap();
        assert_eq!(empty.nnz(), 0);
        assert!(empty.to_device(DeviceKind::Cuda(0)).is_err());

        // norm_inf must propagate NaN rather than silently swallowing it.
        let nan_mat = CscMatrix::try_new(
            2,
            2,
            MatrixStorage::General,
            DeviceKind::Cpu,
            vec![0, 1, 2],
            vec![0, 1],
            vec![f64::NAN, 1.0],
        )
        .unwrap();
        assert!(nan_mat.norm_inf().is_nan());
    }
}
