//! P1 White-Box Python SOL 101 Primitives, Zero-Copy `PyCscMatrix`,
//! 3-Stage Direct/Iterative Linear Solver Handles, and `PythonBatchConstitutive` (§8.2 Tier-2).

use std::collections::BTreeMap;
use std::sync::Arc;

use control::{build_default_plugin_registry, BoundingBox, PrecondChoice};
use kernel::data_plane::{CscMatrix, FieldBuffer, LocationTag, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::PluginRegistry;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, MaterialStateLayout, Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_VARIATIONAL};
use fem_ir::solver::{IdentityPreconditioner, Preconditioner};
use fem_ir::{
    compute_equilibrium_metrics, compute_support_reactions, linear_backward_error,
    AnalysisSequence, CaseIR, ConstraintRowKind, ConstraintSet, DofKind, DofLayout,
    EquilibriumMetrics, IndependentLoadCase, NodeId, PhysicalSystem, PropertyId, ReducedSystem,
    ResultKey, ResultSink, SystemPass, SystemSolution, UndoToken,
};
use numpy::ndarray::{ArrayView1, Ix2, Ix3};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use plugin_fem::{
    smooth_nodal_stresses, ExtraNeumannLoads, FemAssembler, FemAssemblyConfig,
    InternalForceRecovery, SmoothingConfig, SmoothingMethod,
};
use plugin_io::{smooth_element_field_per_property, VtuPvdConfig, VtuPvdSink, LOC_NODE_SMOOTHED};
use plugin_materials::constitutive_model_from_spec;
use plugin_solvers::{
    AutoSpcPass, EliminationConstraintPass, EquilibrationScalingPass, ExpandSymmetryPass,
    FaerLltSolver, FaerLuNumericFactor, FaerLuSolver,
    FaerLuSymbolicFactor, FaerNumericFactor, FaerSymbolicFactor, Ic0PrecondPlugin,
    Ilu0PrecondPlugin, JacobiPrecondPlugin, LagrangeConstraintPass,
    LocalFrameRotationPass, PenaltyConstraintPass, ReorderingPass, SpcEliminationPass,
    SOLVER_FAER_LLT_ID, SOLVER_FAER_LU_ID, SOLVER_GMRES_ID, SOLVER_MINRES_ID, SOLVER_PCG_ID,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

use crate::errors::{diag_to_pyerr, serialize_to_py};
use crate::field_buffer::{extract_f64_values_and_shape, PyFieldBuffer};

// ============================================================================
// Internal provenance metadata carried on recovered white-box `PyFieldBuffer`s
// ============================================================================

/// Internal multiplier and coordinate-frame recovery metadata attached to `u_phys`
/// returned by `RecoveryStack.recover(...)` so `PhysicalSystem.recover_fields(u_phys)`
/// recovers exact reactions (including rotated `CD` frames and internal MPC multipliers)
/// without requiring extra bookkeeping from Python callers.
pub(crate) struct WhiteboxSolutionMeta {
    pub lambda_mpc: Option<Vec<f64>>,
    pub elim_mpc_for_mult: Option<(Arc<EliminationConstraintPass>, UndoToken)>,
    pub rot_applied: bool,
}

// ============================================================================
// 1. Zero-Copy Read-Only `PyCscMatrix`
// ============================================================================

/// Opaque Python owner object keeping an `Arc<CscMatrix>` alive as the NumPy `base`
/// for zero-copy read-only views of `col_ptrs`, `row_indices`, and `values`.
#[pyclass]
struct ArcCscOwner {
    _arc: Arc<CscMatrix>,
}

fn matrix_storage_str(storage: MatrixStorage) -> &'static str {
    match storage {
        MatrixStorage::General => "General",
        MatrixStorage::SymmetricLower => "SymmetricLower",
        MatrixStorage::SymmetricUpper => "SymmetricUpper",
    }
}

fn parse_matrix_storage(s: &str) -> PyResult<MatrixStorage> {
    match s.trim().to_ascii_lowercase().as_str() {
        "general" => Ok(MatrixStorage::General),
        "symmetriclower" | "symmetric_lower" | "lower" => Ok(MatrixStorage::SymmetricLower),
        "symmetricupper" | "symmetric_upper" | "upper" => Ok(MatrixStorage::SymmetricUpper),
        other => Err(PyValueError::new_err(format!(
            "Unknown MatrixStorage '{other}' (expected 'General', 'SymmetricLower', or 'SymmetricUpper')"
        ))),
    }
}

fn extract_usize_vec(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, usize>>() {
        return Ok(arr.as_slice()?.to_vec());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i64>>() {
        let slice = arr.as_slice()?;
        let mut out = Vec::with_capacity(slice.len());
        for &v in slice {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "Negative sparse index {v} is not allowed"
                )));
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, i32>>() {
        let slice = arr.as_slice()?;
        let mut out = Vec::with_capacity(slice.len());
        for &v in slice {
            if v < 0 {
                return Err(PyValueError::new_err(format!(
                    "Negative sparse index {v} is not allowed"
                )));
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    if let Ok(v) = obj.extract::<Vec<usize>>() {
        return Ok(v);
    }
    let py = obj.py();
    let np = py.import("numpy")?;
    let as_i64 = np.call_method1("asarray", (obj, "int64"))?;
    let flat = as_i64.call_method0("ravel")?;
    let arr: PyReadonlyArray1<'_, i64> = flat.extract()?;
    let slice = arr.as_slice()?;
    let mut out = Vec::with_capacity(slice.len());
    for &v in slice {
        if v < 0 {
            return Err(PyValueError::new_err(format!(
                "Negative sparse index {v} is not allowed"
            )));
        }
        out.push(v as usize);
    }
    Ok(out)
}

pub(crate) fn extract_f64_1d(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(fb) = obj.extract::<PyRef<'_, PyFieldBuffer>>() {
        return Ok(fb.kernel_ref().as_f64_slice().map_err(diag_to_pyerr)?.to_vec());
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_slice()?.to_vec());
    }
    let (flat, _shape) = extract_f64_values_and_shape(obj)?;
    Ok(flat)
}

/// Zero-copy read-only Compressed Sparse Column (`CSC`) matrix wrapper (`Arc<CscMatrix>`).
#[pyclass(name = "CscMatrix")]
#[derive(Clone)]
pub struct PyCscMatrix {
    pub(crate) inner: Arc<CscMatrix>,
    pub(crate) pattern_version: Option<u64>,
    pub(crate) numeric_version: Option<u64>,
}

impl PyCscMatrix {
    pub fn from_arc(
        inner: Arc<CscMatrix>,
        pattern_version: Option<u64>,
        numeric_version: Option<u64>,
    ) -> Self {
        Self {
            inner,
            pattern_version,
            numeric_version,
        }
    }
}

#[pymethods]
impl PyCscMatrix {
    #[getter]
    fn nrows(&self) -> usize {
        self.inner.nrows()
    }

    #[getter]
    fn ncols(&self) -> usize {
        self.inner.ncols()
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.inner.nrows(), self.inner.ncols())
    }

    #[getter]
    fn nnz(&self) -> usize {
        self.inner.nnz()
    }

    #[getter]
    fn storage(&self) -> &'static str {
        matrix_storage_str(self.inner.storage())
    }

    #[getter]
    fn pattern_version(&self) -> Option<u64> {
        self.pattern_version
    }

    #[getter]
    fn numeric_version(&self) -> Option<u64> {
        self.numeric_version
    }

    /// Raw pointer address of `col_ptrs` backing slice (for zero-copy verification).
    fn col_ptrs_ptr(&self) -> usize {
        self.inner.col_ptrs().as_ptr() as usize
    }

    /// Raw pointer address of `row_indices` backing slice (for zero-copy verification).
    fn row_indices_ptr(&self) -> usize {
        self.inner.row_indices().as_ptr() as usize
    }

    /// Raw pointer address of `values` backing slice (for zero-copy verification).
    fn values_ptr(&self) -> usize {
        self.inner.values().as_ptr() as usize
    }

    /// Zero-copy read-only NumPy view of `col_ptrs` (`uintp`).
    fn col_ptrs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let owner = Py::new(
            py,
            ArcCscOwner {
                _arc: Arc::clone(&self.inner),
            },
        )?;
        let slice: &[usize] = self.inner.col_ptrs();
        // SAFETY: `slice` points into heap `Arc<[usize]>` inside `Arc<CscMatrix>` held alive
        // by `owner` attached as the NumPy array base. Immediately marked non-writeable below.
        let arr = unsafe {
            PyArray1::borrow_from_array(&ArrayView1::from(slice), owner.into_any().into_bound(py))
        };
        arr.readwrite().make_nonwriteable();
        Ok(arr.into_any().unbind())
    }

    /// Zero-copy read-only NumPy view of `row_indices` (`uintp`).
    fn row_indices(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let owner = Py::new(
            py,
            ArcCscOwner {
                _arc: Arc::clone(&self.inner),
            },
        )?;
        let slice: &[usize] = self.inner.row_indices();
        // SAFETY: `slice` points into heap `Arc<[usize]>` inside `Arc<CscMatrix>` held alive
        // by `owner` attached as the NumPy array base. Immediately marked non-writeable below.
        let arr = unsafe {
            PyArray1::borrow_from_array(&ArrayView1::from(slice), owner.into_any().into_bound(py))
        };
        arr.readwrite().make_nonwriteable();
        Ok(arr.into_any().unbind())
    }

    /// Zero-copy read-only NumPy view of `values` (`float64`).
    fn values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let owner = Py::new(
            py,
            ArcCscOwner {
                _arc: Arc::clone(&self.inner),
            },
        )?;
        let slice: &[f64] = self.inner.values();
        // SAFETY: `slice` points into heap `Arc<[f64]>` inside `Arc<CscMatrix>` held alive
        // by `owner` attached as the NumPy array base. Immediately marked non-writeable below.
        let arr = unsafe {
            PyArray1::borrow_from_array(&ArrayView1::from(slice), owner.into_any().into_bound(py))
        };
        arr.readwrite().make_nonwriteable();
        Ok(arr.into_any().unbind())
    }

    /// Returns a read-only `scipy.sparse.csc_matrix((values, row_indices, col_ptrs), shape=...)`
    /// sharing `values` with **zero value copy** (requires `scipy` to be installed).
    fn to_scipy_csc(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let sp = py.import("scipy.sparse")?;
        let vals = self.values(py)?;
        let rows = self.row_indices(py)?;
        let ptrs = self.col_ptrs(py)?;
        let shape = (self.inner.nrows(), self.inner.ncols());
        let kwargs = PyDict::new(py);
        kwargs.set_item("shape", shape)?;
        kwargs.set_item("copy", false)?;
        let mat = sp.call_method("csc_matrix", ((vals, rows, ptrs),), Some(&kwargs))?;
        // Ensure scipy's possibly downcast int32 index buffers are also non-writeable.
        if let Ok(indices) = mat.getattr("indices") {
            if let Ok(flags) = indices.getattr("flags") {
                let _ = flags.setattr("writeable", false);
            }
        }
        if let Ok(indptr) = mat.getattr("indptr") {
            if let Ok(flags) = indptr.getattr("flags") {
                let _ = flags.setattr("writeable", false);
            }
        }
        Ok(mat.unbind())
    }

    /// Sparse matrix-vector product `y = A * x` (honoring `MatrixStorage`), releasing the GIL.
    fn matvec(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let x_vec = extract_f64_1d(x)?;
        let inner = Arc::clone(&self.inner);
        let y = py
            .detach(move || -> KernelResult<Vec<f64>> {
                let mut y = vec![0.0_f64; inner.nrows()];
                inner.spmv(&x_vec, &mut y)?;
                Ok(y)
            })
            .map_err(diag_to_pyerr)?;
        Ok(PyArray1::from_vec(py, y).into_any().unbind())
    }

    /// PyTorch/NumPy `@` operator: `y = K @ u` for `FieldBuffer`, `ndarray`, or `list[float]`.
    fn __matmul__(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.matvec(py, x)
    }

    /// Unary negation `-K`.
    fn __neg__(&self) -> PyResult<Self> {
        scale_csc_matrix(&self.inner, -1.0)
    }

    /// Scalar multiplication `K * alpha`.
    fn __mul__(&self, alpha: f64) -> PyResult<Self> {
        scale_csc_matrix(&self.inner, alpha)
    }

    /// Reflected scalar multiplication `alpha * K`.
    fn __rmul__(&self, alpha: f64) -> PyResult<Self> {
        scale_csc_matrix(&self.inner, alpha)
    }

    /// Scalar division `K / alpha`.
    fn __truediv__(&self, alpha: f64) -> PyResult<Self> {
        if alpha == 0.0 || !alpha.is_finite() {
            return Err(PyValueError::new_err("Cannot divide CscMatrix by zero or non-finite scalar"));
        }
        scale_csc_matrix(&self.inner, 1.0 / alpha)
    }

    /// Sparse matrix addition `A + B` (supports mixing symmetric and general CSC storages).
    fn __add__(&self, other: &Self) -> PyResult<Self> {
        add_csc_matrices(&self.inner, &other.inner, 1.0)
    }

    /// Sparse matrix subtraction `A - B`.
    fn __sub__(&self, other: &Self) -> PyResult<Self> {
        add_csc_matrices(&self.inner, &other.inner, -1.0)
    }

    /// Extracts main diagonal vector as a 1D `numpy.ndarray`.
    fn diagonal(&self, py: Python<'_>) -> Py<PyAny> {
        let n = self.inner.nrows().min(self.inner.ncols());
        let mut d = vec![0.0_f64; n];
        for col in 0..n {
            for idx in self.inner.col_ptrs()[col]..self.inner.col_ptrs()[col + 1] {
                if self.inner.row_indices()[idx] == col {
                    d[col] += self.inner.values()[idx];
                }
            }
        }
        PyArray1::from_vec(py, d).into_any().unbind()
    }

    /// Converts a small sparse matrix to a dense 2D `numpy.ndarray` (guarded at `n <= 4096`).
    fn to_dense(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let m = self.inner.nrows();
        let n = self.inner.ncols();
        if m.saturating_mul(n) > 16_777_216 {
            return Err(PyValueError::new_err(format!(
                "Refusing to densify large {m}x{n} CscMatrix (>16M entries); use sparse ops"
            )));
        }
        let mut dense = vec![0.0_f64; m * n];
        let sym = self.inner.storage() != MatrixStorage::General;
        for col in 0..n {
            for idx in self.inner.col_ptrs()[col]..self.inner.col_ptrs()[col + 1] {
                let row = self.inner.row_indices()[idx];
                let val = self.inner.values()[idx];
                dense[row * n + col] += val;
                if sym && row != col {
                    dense[col * n + row] += val;
                }
            }
        }
        let np = py.import("numpy")?;
        let flat = PyArray1::from_vec(py, dense);
        Ok(np.call_method1("reshape", (flat, (m, n)))?.unbind())
    }

    /// One-line sparse solve `u = K.solve(b)` (defaults to adaptive `auto_solve`).
    #[pyo3(signature = (rhs, *, tol=1e-10, max_iters=1000))]
    fn solve(
        &self,
        py: Python<'_>,
        rhs: &Bound<'_, PyAny>,
        tol: f64,
        max_iters: usize,
    ) -> PyResult<Py<PyAny>> {
        let (buf, _info) = auto_solve(py, self, rhs, 1, tol, max_iters, 50, None, false, false, 1, false)?;
        buf.as_numpy(py)
    }

    /// Expands half-triangle symmetric storage into `MatrixStorage::General`, releasing the GIL.
    fn expand_to_general(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = Arc::clone(&self.inner);
        let expanded = py
            .detach(move || inner.expand_to_general())
            .map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: Arc::new(expanded),
            pattern_version: self.pattern_version,
            numeric_version: self.numeric_version,
        })
    }

    /// Controlled CoW numeric update preserving the exact sparsity pattern.
    fn with_updated_values(&self, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        let new_vals = extract_f64_1d(values)?;
        let updated = self
            .inner
            .with_updated_values(new_vals)
            .map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: Arc::new(updated),
            pattern_version: self.pattern_version,
            numeric_version: self.numeric_version.map(|v| v + 1),
        })
    }

    /// Constructs a validated frozen `CscMatrix` from vectorized `(rows, cols, vals)` arrays
    /// without Python scalar loops, summing duplicate triplets.
    #[staticmethod]
    #[pyo3(signature = (nrows, ncols, rows, cols, vals, storage="General"))]
    fn from_triplets(
        py: Python<'_>,
        nrows: usize,
        ncols: usize,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
        vals: &Bound<'_, PyAny>,
        storage: &str,
    ) -> PyResult<Self> {
        let st = parse_matrix_storage(storage)?;
        let r_vec = extract_usize_vec(rows)?;
        let c_vec = extract_usize_vec(cols)?;
        let v_vec = extract_f64_1d(vals)?;
        if r_vec.len() != c_vec.len() || r_vec.len() != v_vec.len() {
            return Err(PyValueError::new_err(format!(
                "from_triplets length mismatch: rows={}, cols={}, vals={}",
                r_vec.len(),
                c_vec.len(),
                v_vec.len()
            )));
        }
        let csc = py
            .detach(move || -> KernelResult<CscMatrix> {
                let mut triplets = Vec::with_capacity(r_vec.len());
                for i in 0..r_vec.len() {
                    if !v_vec[i].is_finite() {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::NonFiniteValue,
                            format!(
                                "Non-finite value {} at triplet index {}",
                                v_vec[i], i
                            ),
                        ));
                    }
                    triplets.push((r_vec[i], c_vec[i], v_vec[i]));
                }
                CscMatrix::from_triplets(nrows, ncols, st, &triplets)
            })
            .map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: Arc::new(csc),
            pattern_version: None,
            numeric_version: None,
        })
    }

    /// Returns a new `CscMatrix` obtained by summing additional `(rows, cols, vals)` triplets
    /// onto `self` while preserving `self.storage`.
    fn add_triplets(
        &self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
        vals: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let r_vec = extract_usize_vec(rows)?;
        let c_vec = extract_usize_vec(cols)?;
        let v_vec = extract_f64_1d(vals)?;
        if r_vec.len() != c_vec.len() || r_vec.len() != v_vec.len() {
            return Err(PyValueError::new_err(format!(
                "add_triplets length mismatch: rows={}, cols={}, vals={}",
                r_vec.len(),
                c_vec.len(),
                v_vec.len()
            )));
        }
        let inner = Arc::clone(&self.inner);
        let csc = py
            .detach(move || -> KernelResult<CscMatrix> {
                let mut triplets = Vec::with_capacity(inner.nnz() + r_vec.len());
                for col in 0..inner.ncols() {
                    for idx in inner.col_ptrs()[col]..inner.col_ptrs()[col + 1] {
                        triplets.push((inner.row_indices()[idx], col, inner.values()[idx]));
                    }
                }
                for i in 0..r_vec.len() {
                    if !v_vec[i].is_finite() {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::NonFiniteValue,
                            format!(
                                "Non-finite value {} at triplet index {}",
                                v_vec[i], i
                            ),
                        ));
                    }
                    triplets.push((r_vec[i], c_vec[i], v_vec[i]));
                }
                CscMatrix::from_triplets(inner.nrows(), inner.ncols(), inner.storage(), &triplets)
            })
            .map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: Arc::new(csc),
            pattern_version: None,
            numeric_version: None,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "CscMatrix(shape=({}, {}), nnz={}, storage={:?}, pattern_version={:?}, numeric_version={:?})",
            self.inner.nrows(),
            self.inner.ncols(),
            self.inner.nnz(),
            self.storage(),
            self.pattern_version,
            self.numeric_version
        )
    }
}

// ============================================================================
// 2. White-Box SOL 101 Primitives: PhysicalSystem, AlgebraicSystem, RecoveryStack
// ============================================================================

struct PhysicalContext {
    case: Arc<CaseIR>,
    physical: Arc<PhysicalSystem>,
    stiffness_arc: Arc<CscMatrix>,
    constraint_set: Option<ConstraintSet>,
    rot_pass: Option<Arc<LocalFrameRotationPass>>,
    is_pure_spc: bool,
    support_dof_mask: Vec<bool>,
    deterministic: bool,
}

fn resolve_single_subcase(
    case: &CaseIR,
    subcase_id: Option<u32>,
) -> KernelResult<IndependentLoadCase> {
    let all_cases: Vec<IndependentLoadCase> = match &case.analysis {
        AnalysisSequence::IndependentCases(cases) => cases.clone(),
        AnalysisSequence::SequentialSteps(steps) => steps
            .iter()
            .map(|s| IndependentLoadCase {
                id: s.id,
                name: s.name.clone(),
                load_set_id: s.load_set_id,
                constraint_set_id: s.constraint_set_id,
                temp_load_set_id: None,
                temp_init_set_id: None,
method_id: None,
statsub_id: None,
                frequency_set_id: None,
                dload_set_id: None,
                sdamping_set_id: None,
                loadset_id: None,
                tstep_set_id: None,
                nlparm_set_id: None,
            })
            .collect(),
    };
    if all_cases.is_empty() {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            "CaseIR contains no analysis subcases to assemble",
        ));
    }
    match subcase_id {
        None => Ok(all_cases[0].clone()),
        Some(id) => all_cases
            .into_iter()
            .find(|c| c.id == id)
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Subcase {id} not found in CaseIR"),
                )
            }),
    }
}

/// Assembles a self-contained white-box `PyPhysicalSystem` from a `CaseIR`, matching
/// `control::solver_runner::solve_single_subcase` exactly (including `LocalFrameRotationPass`
/// preparation and inactive zero-SPC pruning via `assemble_physical_system`).
pub(crate) fn assemble_linear_system_from_case(
    case: CaseIR,
    versions: VersionChain,
    subcase_id: Option<u32>,
    deterministic: bool,
    thread_budget: usize,
) -> KernelResult<PyPhysicalSystem> {
    let case = plugin_fem::expand_case_ties_if_present(&case)?.into_owned();
    case.validate()?;
    let lc = resolve_single_subcase(&case, subcase_id)?;
    let eff_det = deterministic || thread_budget <= 1;

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: eff_det,
        subcase_id: lc.id,
    });
    for (&mat_id, spec) in &case.materials {
        let model = constitutive_model_from_spec(spec)?;
        assembler.register_material(mat_id, model);
    }

    let cset = match lc.constraint_set_id {
        Some(cid) => Some(
            case.constraint_sets
                .get(&cid)
                .ok_or_else(|| {
                    domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("ConstraintSet {cid} not found"),
                    )
                })?
                .clone(),
        ),
        None => None,
    };

    let physical = assembler.assemble_physical_system_with_thermal(
        &case,
        lc.load_set_id,
        &ExtraNeumannLoads::default(),
        lc.constraint_set_id,
        lc.temp_load_set_id,
        lc.temp_init_set_id,
        versions,
    )?;

    let is_pure_spc = cset
        .as_ref()
        .map(|cs| {
            cs.rows
                .iter()
                .all(|r| r.kind == ConstraintRowKind::Support && r.terms.len() == 1)
        })
        .unwrap_or(true);

    let n_dofs = physical.dof_layout.num_dofs();
    let mut support_dof_mask = vec![false; n_dofs];
    if let Some(cs) = &cset {
        for row in cs.support_rows() {
            for term in &row.terms {
                if let Some(idx) = physical.dof_layout.node_dof(term.node, term.dof) {
                    support_dof_mask[idx] = true;
                }
            }
        }
    }

    let rot_pass = if !case.mesh.node_frames.is_empty() {
        let pass = LocalFrameRotationPass::try_new(
            fem_ir::extract_local_frame_blocks(&case.mesh, &physical.dof_layout)?,
        )?;
        if !pass.is_empty() {
            Some(Arc::new(pass))
        } else {
            None
        }
    } else {
        None
    };

    let stiffness_arc = Arc::new(physical.stiffness.clone());
    let ctx = Arc::new(PhysicalContext {
        case: Arc::new(case),
        physical: Arc::new(physical),
        stiffness_arc,
        constraint_set: cset,
        rot_pass,
        is_pure_spc,
        support_dof_mask,
        deterministic: eff_det,
    });
    Ok(PyPhysicalSystem { ctx })
}

/// Untransformed physical-space linear system produced by `Session.assemble_linear_system(...)`.
#[pyclass(name = "PhysicalSystem")]
#[derive(Clone)]
pub struct PyPhysicalSystem {
    ctx: Arc<PhysicalContext>,
}

#[pymethods]
impl PyPhysicalSystem {
    /// Returns a zero-copy `CscMatrix` view of the physical stiffness matrix `K`.
    fn stiffness(&self) -> PyCscMatrix {
        PyCscMatrix::from_arc(
            Arc::clone(&self.ctx.stiffness_arc),
            Some(self.ctx.physical.versions.pattern.id),
            Some(self.ctx.physical.versions.numeric.id),
        )
    }

    /// Returns a zero-copy `FieldBuffer` for the external nodal force vector `f_ext`.
    fn rhs(&self) -> PyResult<PyFieldBuffer> {
        let n = self.ctx.physical.f_ext.len();
        let buf = FieldBuffer::new_f64(
            "rhs",
            vec![n],
            LocationTag::new("Dof"),
            self.ctx.case.mesh.units_tag.clone(),
            self.ctx.physical.f_ext.clone(),
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(buf))
    }

    #[getter]
    fn num_dofs(&self) -> usize {
        self.ctx.physical.dof_layout.num_dofs()
    }

    #[getter]
    fn subcase_id(&self) -> u32 {
        self.ctx.physical.subcase_id
    }

    #[getter]
    fn has_local_frames(&self) -> bool {
        self.ctx.rot_pass.is_some()
    }

    #[getter]
    fn has_constraints(&self) -> bool {
        self.ctx.physical.constraints_support.is_some()
            || self.ctx.physical.constraints_mpc.is_some()
    }

    /// Assembles the physical-space symmetric mass matrix `M` (`CscMatrix`) on this system's
    /// DOF layout, respecting `case.wtmass` and `coupled` (`PARAM,COUPMASS` by default).
    #[pyo3(signature = (coupled=None, storage="SymmetricLower"))]
    fn mass_matrix(
        &self,
        py: Python<'_>,
        coupled: Option<bool>,
        storage: &str,
    ) -> PyResult<PyCscMatrix> {
        let stor = match storage.trim().to_ascii_lowercase().as_str() {
            "general" => MatrixStorage::General,
            "symmetriclower" | "symmetric_lower" | "lower" => MatrixStorage::SymmetricLower,
            "symmetricupper" | "symmetric_upper" | "upper" => MatrixStorage::SymmetricUpper,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown MatrixStorage '{other}' (expected 'General', 'SymmetricLower', or 'SymmetricUpper')"
                )));
            }
        };
        let case = Arc::clone(&self.ctx.case);
        let layout = self.ctx.physical.dof_layout.clone();
        let coupled_mass = coupled.unwrap_or(case.coupled_mass);
        let mass = py
            .detach(move || plugin_fem::assemble_mass_matrix(&case, &layout, stor, coupled_mass))
            .map_err(diag_to_pyerr)?;
        Ok(PyCscMatrix::from_arc(Arc::new(mass), None, None))
    }

    /// Creates an initial `(AlgebraicSystem, RecoveryStack)` pair ready for explicit pass application.
    fn to_algebraic(&self) -> (PyAlgebraicSystem, PyRecoveryStack) {
        let reduced = self.ctx.physical.into_initial_reduced();
        let alg = PyAlgebraicSystem::from_reduced(reduced);
        let stack = PyRecoveryStack {
            phys_ctx: Arc::clone(&self.ctx),
            frames: Vec::new(),
            companion_transforms: Vec::new(),
            rot_applied: false,
            elim_mpc_for_mult: None,
        };
        (alg, stack)
    }

    /// Recovers physical-space reactions (with exact rotated-`CD` and MPC multiplier handling),
    /// raw constraint residual `||Cu - g||_inf`, static force/moment equilibrium, Gauss-point
    /// stresses/strains, and element stresses from full physical displacements `u_phys`.
    #[pyo3(signature = (u_phys, backward_error=0.0))]
    fn recover_fields(
        &self,
        py: Python<'_>,
        u_phys: &Bound<'_, PyAny>,
        backward_error: f64,
    ) -> PyResult<PyWhiteboxSubcaseResult> {
        let (u_full_vec, meta) = if let Ok(fb) = u_phys.extract::<PyRef<'_, PyFieldBuffer>>() {
            (
                fb.kernel_ref()
                    .as_f64_slice()
                    .map_err(diag_to_pyerr)?
                    .to_vec(),
                fb.whitebox_meta.clone(),
            )
        } else {
            (extract_f64_1d(u_phys)?, None)
        };

        let expected_dofs = self.ctx.physical.dof_layout.num_dofs();
        if u_full_vec.len() != expected_dofs {
            return Err(PyValueError::new_err(format!(
                "u_phys length {} does not match physical num_dofs {}",
                u_full_vec.len(),
                expected_dofs
            )));
        }

        let ctx = Arc::clone(&self.ctx);
        let result = py
            .detach(move || recover_whitebox_fields(&ctx, u_full_vec, meta, backward_error))
            .map_err(diag_to_pyerr)?;
        Ok(result)
    }

    fn __repr__(&self) -> String {
        format!(
            "PhysicalSystem(subcase_id={}, num_dofs={}, nnz={}, has_local_frames={}, has_constraints={})",
            self.subcase_id(),
            self.num_dofs(),
            self.ctx.physical.stiffness.nnz(),
            self.has_local_frames(),
            self.has_constraints()
        )
    }
}

/// Transformed solve-space algebraic system produced by `PhysicalSystem.to_algebraic()` and passes.
#[pyclass(name = "AlgebraicSystem")]
#[derive(Clone)]
pub struct PyAlgebraicSystem {
    pub(crate) inner: ReducedSystem,
    matrix_arc: Arc<CscMatrix>,
}

impl PyAlgebraicSystem {
    pub(crate) fn from_reduced(inner: ReducedSystem) -> Self {
        let matrix_arc = Arc::new(inner.matrix.clone());
        Self { inner, matrix_arc }
    }
}

#[pymethods]
impl PyAlgebraicSystem {
    /// Returns a zero-copy `CscMatrix` view of the active solve-space matrix.
    fn stiffness(&self) -> PyCscMatrix {
        PyCscMatrix::from_arc(
            Arc::clone(&self.matrix_arc),
            Some(self.inner.versions.pattern.id),
            Some(self.inner.versions.numeric.id),
        )
    }

    /// Returns a `FieldBuffer` for the active solve-space right-hand side vector.
    fn rhs(&self) -> PyResult<PyFieldBuffer> {
        let n = self.inner.rhs.len();
        let buf = FieldBuffer::new_f64(
            "rhs",
            vec![n],
            LocationTag::new("Dof"),
            None,
            self.inner.rhs.clone(),
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(buf))
    }

    #[getter]
    fn num_dofs(&self) -> usize {
        self.inner.active_dof_count
    }

    #[getter]
    fn subcase_id(&self) -> u32 {
        self.inner.subcase_id
    }

    #[getter]
    fn storage(&self) -> &'static str {
        matrix_storage_str(self.inner.matrix.storage())
    }

    #[getter]
    fn is_saddle_point(&self) -> bool {
        self.inner.properties.is_saddle_point
    }

    #[getter]
    fn symmetry(&self) -> String {
        format!("{:?}", self.inner.properties.symmetry)
    }

    #[getter]
    fn expected_definiteness(&self) -> String {
        format!("{:?}", self.inner.properties.expected_definiteness)
    }

    #[getter]
    fn pattern_version(&self) -> u64 {
        self.inner.versions.pattern.id
    }

    #[getter]
    fn numeric_version(&self) -> u64 {
        self.inner.versions.numeric.id
    }

    /// Builds a transformed `AlgebraicSystem` with a replacement `CscMatrix` and RHS vector
    /// (for custom Python passes modifying matrix/RHS cleanly without touching physical state).
    #[pyo3(signature = (matrix, rhs, bump_pattern=false, is_saddle_point=None))]
    fn with_system(
        &self,
        matrix: &PyCscMatrix,
        rhs: &Bound<'_, PyAny>,
        bump_pattern: bool,
        is_saddle_point: Option<bool>,
    ) -> PyResult<Self> {
        let n = matrix.inner.nrows();
        if matrix.inner.ncols() != n {
            return Err(PyValueError::new_err(format!(
                "AlgebraicSystem matrix must be square, got {}x{}",
                n,
                matrix.inner.ncols()
            )));
        }
        let rhs_vec = extract_f64_1d(rhs)?;
        if rhs_vec.len() != n {
            return Err(PyValueError::new_err(format!(
                "AlgebraicSystem rhs length {} does not match matrix dim {}",
                rhs_vec.len(),
                n
            )));
        }
        let pattern_changed = bump_pattern
            || n != self.inner.active_dof_count
            || matrix.inner.storage() != self.inner.matrix.storage()
            || matrix.inner.nnz() != self.inner.matrix.nnz();
        let next_versions = if pattern_changed {
            self.inner.versions.bump_pattern().bump_rhs_only()
        } else {
            self.inner.versions.bump_numeric().bump_rhs_only()
        };
        let mut props = self.inner.properties.clone();
        props.storage = matrix.inner.storage();
        props.dim = Some((n, n));
        if let Some(sp) = is_saddle_point {
            props.is_saddle_point = sp;
        }
        let reduced = ReducedSystem {
            versions: next_versions,
            subcase_id: self.inner.subcase_id,
            matrix: (*matrix.inner).clone(),
            rhs: rhs_vec,
            properties: props,
            active_dof_count: n,
        };
        Ok(Self {
            inner: reduced,
            matrix_arc: Arc::clone(&matrix.inner),
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "AlgebraicSystem(subcase_id={}, num_dofs={}, nnz={}, storage={:?}, is_saddle_point={})",
            self.subcase_id(),
            self.num_dofs(),
            self.inner.matrix.nnz(),
            self.storage(),
            self.is_saddle_point()
        )
    }
}

enum RecoveryFrame {
    Rust {
        name: String,
        pass: Arc<dyn SystemPass>,
        token: UndoToken,
    },
    Python {
        name: String,
        recover_fn: Py<PyAny>,
        user_token: Option<Py<PyAny>>,
        has_token: bool,
        before_versions: VersionChain,
        after_versions: VersionChain,
        subcase_id: u32,
    },
}

impl RecoveryFrame {
    fn name(&self) -> &str {
        match self {
            Self::Rust { name, .. } | Self::Python { name, .. } => name,
        }
    }

    fn after_versions(&self) -> VersionChain {
        match self {
            Self::Rust { token, .. } => token.after_versions,
            Self::Python { after_versions, .. } => *after_versions,
        }
    }

    fn subcase_id(&self) -> u32 {
        match self {
            Self::Rust { token, .. } => token.subcase_id,
            Self::Python { subcase_id, .. } => *subcase_id,
        }
    }
}

fn check_allowed_kwargs(
    pass_name: &str,
    kwargs: Option<&Bound<'_, PyDict>>,
    allowed: &[&str],
) -> PyResult<()> {
    if let Some(kw) = kwargs {
        for (k, _) in kw.iter() {
            let key: String = k.extract()?;
            if !allowed.contains(&key.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "Pass '{pass_name}' received unexpected keyword argument '{key}' (allowed: {allowed:?})"
                )));
            }
        }
    }
    Ok(())
}

fn kw_f64(kwargs: Option<&Bound<'_, PyDict>>, key: &str, default: f64) -> PyResult<f64> {
    if let Some(kw) = kwargs {
        if let Some(val) = kw.get_item(key)? {
            return val.extract::<f64>();
        }
    }
    Ok(default)
}

enum CompanionMatrixTransform {
    LocalRotation(Arc<LocalFrameRotationPass>),
    Spc(Arc<SpcEliminationPass>, UndoToken),
    Elimination(Arc<EliminationConstraintPass>, UndoToken),
    AutoSpc(Arc<AutoSpcPass>, UndoToken),
}

/// Strictly LIFO bidirectional pass and recovery stack supporting both native Rust `SystemPass`es
/// and interleaved user Python `(forward_fn, recover_fn)` hooks.
#[pyclass(name = "RecoveryStack", unsendable)]
pub struct PyRecoveryStack {
    phys_ctx: Arc<PhysicalContext>,
    frames: Vec<RecoveryFrame>,
    companion_transforms: Vec<CompanionMatrixTransform>,
    rot_applied: bool,
    elim_mpc_for_mult: Option<(Arc<EliminationConstraintPass>, UndoToken)>,
}

#[pymethods]
impl PyRecoveryStack {
    /// Applies a named built-in algebraic `SystemPass` to `sys` and pushes its inverse token
    /// onto this `RecoveryStack` (releasing GIL during heavy Rust pass execution).
    ///
    /// Supported pass names:
    /// - `"local_rotation"`
    /// - `"elimination"`
    /// - `"penalty"` (`alpha=1e8`, `cond_warn_threshold=1e10`)
    /// - `"lagrange"` (`dependence_tol=1e-10`)
    /// - `"auto_spc"` (`tol=1e-12` — refuses Lagrange/Indefinite saddle-point systems with `CapabilityMismatchError`)
    /// - `"scaling"` (`tol=1e-30`)
    /// - `"reordering"`
    /// - `"expand_symmetry"`
    #[pyo3(signature = (sys, name, **kwargs))]
    fn apply_pass(
        &mut self,
        py: Python<'_>,
        sys: &PyAlgebraicSystem,
        name: &str,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyAlgebraicSystem> {
        let canonical = name.trim().to_ascii_lowercase();
        let reduced_in = sys.inner.clone();

        match canonical.as_str() {
            "local_rotation" | "local_frame_rotation" => {
                check_allowed_kwargs(name, kwargs, &[])?;
                let Some(rot) = self.phys_ctx.rot_pass.as_ref().map(Arc::clone) else {
                    return Ok(sys.clone());
                };
                let rot_dyn: Arc<dyn SystemPass> = Arc::clone(&rot) as Arc<dyn SystemPass>;
                let (next, tok) = py
                    .detach(move || rot_dyn.forward(reduced_in))
                    .map_err(diag_to_pyerr)?;
                self.rot_applied = true;
                self.companion_transforms
                    .push(CompanionMatrixTransform::LocalRotation(Arc::clone(&rot)));
                self.frames.push(RecoveryFrame::Rust {
                    name: "local_rotation".to_string(),
                    pass: rot as Arc<dyn SystemPass>,
                    token: tok,
                });
                Ok(PyAlgebraicSystem::from_reduced(next))
            }
            "elimination" => {
                check_allowed_kwargs(name, kwargs, &[])?;
                if self.phys_ctx.is_pure_spc {
                    let cset = self.phys_ctx.constraint_set.clone();
                    let layout = self.phys_ctx.physical.dof_layout.clone();
                    let (pass, next, tok) = py
                        .detach(move || -> KernelResult<(Arc<SpcEliminationPass>, ReducedSystem, UndoToken)> {
                            let p = match &cset {
                                Some(cs) => Arc::new(SpcEliminationPass::try_new(
                                    fem_ir::extract_spc_prescribed(cs, &layout)?,
                                )?),
                                None => Arc::new(SpcEliminationPass::try_new(Vec::new())?),
                            };
                            let (next, tok) = p.forward(reduced_in)?;
                            Ok((p, next, tok))
                        })
                        .map_err(diag_to_pyerr)?;
                    self.companion_transforms
                        .push(CompanionMatrixTransform::Spc(Arc::clone(&pass), tok.clone()));
                    self.frames.push(RecoveryFrame::Rust {
                        name: "elimination".to_string(),
                        pass: pass as Arc<dyn SystemPass>,
                        token: tok,
                    });
                    Ok(PyAlgebraicSystem::from_reduced(next))
                } else {
                    let c_s = self.phys_ctx.physical.constraints_support.clone();
                    let c_m = self.phys_ctx.physical.constraints_mpc.clone();
                    let (pass, next, tok) = py
                        .detach(move || -> KernelResult<(Arc<EliminationConstraintPass>, ReducedSystem, UndoToken)> {
                            let p = Arc::new(EliminationConstraintPass::try_new(c_s, c_m)?);
                            let (next, tok) = p.forward(reduced_in)?;
                            Ok((p, next, tok))
                        })
                        .map_err(diag_to_pyerr)?;
                    self.elim_mpc_for_mult = Some((Arc::clone(&pass), tok.clone()));
                    self.companion_transforms
                        .push(CompanionMatrixTransform::Elimination(Arc::clone(&pass), tok.clone()));
                    self.frames.push(RecoveryFrame::Rust {
                        name: "elimination".to_string(),
                        pass: pass as Arc<dyn SystemPass>,
                        token: tok,
                    });
                    Ok(PyAlgebraicSystem::from_reduced(next))
                }
            }
            "penalty" => {
                check_allowed_kwargs(name, kwargs, &["alpha", "cond_warn_threshold"])?;
                let alpha = kw_f64(kwargs, "alpha", 1e8)?;
                let cond_warn = kw_f64(kwargs, "cond_warn_threshold", 1e10)?;
                let c_s = self.phys_ctx.physical.constraints_support.clone();
                let c_m = self.phys_ctx.physical.constraints_mpc.clone();
                let (pass, next, tok) = py
                    .detach(move || -> KernelResult<(Arc<dyn SystemPass>, ReducedSystem, UndoToken)> {
                        let p = Arc::new(PenaltyConstraintPass::with_threshold(
                            alpha, cond_warn, c_s, c_m,
                        )?);
                        let (next, tok) = p.forward(reduced_in)?;
                        Ok((p as Arc<dyn SystemPass>, next, tok))
                    })
                    .map_err(diag_to_pyerr)?;
                self.frames.push(RecoveryFrame::Rust {
                    name: "penalty".to_string(),
                    pass,
                    token: tok,
                });
                Ok(PyAlgebraicSystem::from_reduced(next))
            }
            "lagrange" => {
                check_allowed_kwargs(name, kwargs, &["dependence_tol"])?;
                let dep_tol = kw_f64(kwargs, "dependence_tol", 1e-10)?;
                let c_s = self.phys_ctx.physical.constraints_support.clone();
                let c_m = self.phys_ctx.physical.constraints_mpc.clone();
                let (pass, next, tok) = py
                    .detach(move || -> KernelResult<(Arc<dyn SystemPass>, ReducedSystem, UndoToken)> {
                        let p = Arc::new(LagrangeConstraintPass::with_dependence_tol(
                            c_s, c_m, dep_tol,
                        )?);
                        let (next, tok) = p.forward(reduced_in)?;
                        Ok((p as Arc<dyn SystemPass>, next, tok))
                    })
                    .map_err(diag_to_pyerr)?;
                self.frames.push(RecoveryFrame::Rust {
                    name: "lagrange".to_string(),
                    pass,
                    token: tok,
                });
                Ok(PyAlgebraicSystem::from_reduced(next))
            }
            "auto_spc" => {
                check_allowed_kwargs(name, kwargs, &["tol", "diag_tol"])?;
                let tol = if kwargs.and_then(|k| k.get_item("diag_tol").ok().flatten()).is_some() {
                    kw_f64(kwargs, "diag_tol", 1e-12)?
                } else {
                    kw_f64(kwargs, "tol", 1e-12)?
                };
                let (pass, next, tok) = py
                    .detach(move || -> KernelResult<(Arc<AutoSpcPass>, ReducedSystem, UndoToken)> {
                        let p = Arc::new(AutoSpcPass::try_new(tol)?);
                        let (next, tok) = p.forward(reduced_in)?;
                        Ok((p, next, tok))
                    })
                    .map_err(diag_to_pyerr)?;
                self.companion_transforms
                    .push(CompanionMatrixTransform::AutoSpc(Arc::clone(&pass), tok.clone()));
                self.frames.push(RecoveryFrame::Rust {
                    name: "auto_spc".to_string(),
                    pass: pass as Arc<dyn SystemPass>,
                    token: tok,
                });
                Ok(PyAlgebraicSystem::from_reduced(next))
            }
            "scaling" | "equilibration_scaling" => {
                check_allowed_kwargs(name, kwargs, &["tol", "min_diag"])?;
                let tol = if kwargs.and_then(|k| k.get_item("min_diag").ok().flatten()).is_some() {
                    kw_f64(kwargs, "min_diag", 1e-30)?
                } else {
                    kw_f64(kwargs, "tol", 1e-30)?
                };
                let (pass, next, tok) = py
                    .detach(move || -> KernelResult<(Arc<dyn SystemPass>, ReducedSystem, UndoToken)> {
                        let p = Arc::new(EquilibrationScalingPass::try_new(tol)?);
                        let (next, tok) = p.forward(reduced_in)?;
                        Ok((p as Arc<dyn SystemPass>, next, tok))
                    })
                    .map_err(diag_to_pyerr)?;
                self.frames.push(RecoveryFrame::Rust {
                    name: "scaling".to_string(),
                    pass,
                    token: tok,
                });
                Ok(PyAlgebraicSystem::from_reduced(next))
            }
            "reordering" => {
                check_allowed_kwargs(name, kwargs, &[])?;
                let (pass, next, tok) = py
                    .detach(move || -> KernelResult<(Arc<dyn SystemPass>, ReducedSystem, UndoToken)> {
                        let p = Arc::new(ReorderingPass::new());
                        let (next, tok) = p.forward(reduced_in)?;
                        Ok((p as Arc<dyn SystemPass>, next, tok))
                    })
                    .map_err(diag_to_pyerr)?;
                self.frames.push(RecoveryFrame::Rust {
                    name: "reordering".to_string(),
                    pass,
                    token: tok,
                });
                Ok(PyAlgebraicSystem::from_reduced(next))
            }
            "expand_symmetry" => {
                check_allowed_kwargs(name, kwargs, &[])?;
                let (pass, next, tok) = py
                    .detach(move || -> KernelResult<(Arc<dyn SystemPass>, ReducedSystem, UndoToken)> {
                        let p = Arc::new(ExpandSymmetryPass::new());
                        let (next, tok) = p.forward(reduced_in)?;
                        Ok((p as Arc<dyn SystemPass>, next, tok))
                    })
                    .map_err(diag_to_pyerr)?;
                self.frames.push(RecoveryFrame::Rust {
                    name: "expand_symmetry".to_string(),
                    pass,
                    token: tok,
                });
                Ok(PyAlgebraicSystem::from_reduced(next))
            }
            other => Err(PyValueError::new_err(format!(
                "Unknown white-box pass '{other}' (expected one of: 'local_rotation', 'elimination', \
                 'penalty', 'lagrange', 'auto_spc', 'scaling', 'reordering', 'expand_symmetry')"
            ))),
        }
    }

    /// Applies a user-supplied Python custom pass `(forward_fn, recover_fn)` to `sys` and pushes
    /// it onto this `RecoveryStack` in exact LIFO order alongside native Rust passes.
    ///
    /// `forward_fn(sys)` may return either:
    /// - `new_sys: AlgebraicSystem` (in which case `recover_fn(u_np)` is called during `recover`), or
    /// - `(new_sys: AlgebraicSystem, token: Any)` (in which case `recover_fn(u_np, token)` is called).
    #[pyo3(signature = (sys, forward_fn, recover_fn, name="custom"))]
    fn apply_custom_pass(
        &mut self,
        py: Python<'_>,
        sys: &PyAlgebraicSystem,
        forward_fn: Py<PyAny>,
        recover_fn: Py<PyAny>,
        name: &str,
    ) -> PyResult<PyAlgebraicSystem> {
        let before_versions = sys.inner.versions;
        let subcase_id = sys.inner.subcase_id;

        let py_sys = Py::new(py, sys.clone())?;
        let ret = forward_fn.bind(py).call1((py_sys,))?;

        let (new_sys, user_token, has_token): (PyAlgebraicSystem, Option<Py<PyAny>>, bool) =
            if let Ok(alg) = ret.extract::<PyRef<'_, PyAlgebraicSystem>>() {
                (alg.clone(), None, false)
            } else if let Ok(tup) = ret.cast::<PyTuple>() {
                if tup.len() != 2 {
                    return Err(PyValueError::new_err(format!(
                        "Custom pass '{name}' forward_fn returned a {}-tuple; expected AlgebraicSystem or (AlgebraicSystem, token)",
                        tup.len()
                    )));
                }
                let item0 = tup.get_item(0)?;
                let alg: PyAlgebraicSystem = item0
                    .extract::<PyRef<'_, PyAlgebraicSystem>>()
                    .map_err(|_| {
                        PyValueError::new_err(format!(
                            "Custom pass '{name}' forward_fn tuple[0] must be an AlgebraicSystem"
                        ))
                    })?
                    .clone();
                let tok = tup.get_item(1)?.unbind();
                (alg, Some(tok), true)
            } else {
                return Err(PyValueError::new_err(format!(
                    "Custom pass '{name}' forward_fn must return AlgebraicSystem or (AlgebraicSystem, token)"
                )));
            };

        let after_versions = new_sys.inner.versions;
        self.frames.push(RecoveryFrame::Python {
            name: name.to_string(),
            recover_fn,
            user_token,
            has_token,
            before_versions,
            after_versions,
            subcase_id,
        });
        Ok(new_sys)
    }

    /// Unwinds all applied passes in strict LIFO order, returning full physical-space
    /// displacement `u_phys` as a zero-copy `FieldBuffer` (releasing the GIL for Rust passes).
    /// Transforms a companion physical-space matrix (e.g. mass matrix `M` or geometric stiffness
    /// `K_g`) through the exact same rotation / elimination / AutoSPC passes recorded on this stack,
    /// producing a reduced `CscMatrix` with the exact same dimensions as `K`.
    fn transform_matrix(&self, py: Python<'_>, matrix: &PyCscMatrix) -> PyResult<PyCscMatrix> {
        let mut cur = (*matrix.inner).clone();
        let transforms: Vec<CompanionMatrixTransform> = self
            .companion_transforms
            .iter()
            .map(|t| match t {
                CompanionMatrixTransform::LocalRotation(p) => {
                    CompanionMatrixTransform::LocalRotation(Arc::clone(p))
                }
                CompanionMatrixTransform::Spc(p, tok) => {
                    CompanionMatrixTransform::Spc(Arc::clone(p), tok.clone())
                }
                CompanionMatrixTransform::Elimination(p, tok) => {
                    CompanionMatrixTransform::Elimination(Arc::clone(p), tok.clone())
                }
                CompanionMatrixTransform::AutoSpc(p, tok) => {
                    CompanionMatrixTransform::AutoSpc(Arc::clone(p), tok.clone())
                }
            })
            .collect();
        let transformed = py
            .detach(move || -> KernelResult<CscMatrix> {
                for t in &transforms {
                    cur = match t {
                        CompanionMatrixTransform::LocalRotation(p) => p.transform_matrix(&cur)?,
                        CompanionMatrixTransform::Spc(p, tok) => p.transform_matrix(&cur, tok)?,
                        CompanionMatrixTransform::Elimination(p, tok) => {
                            p.transform_matrix(&cur, tok)?
                        }
                        CompanionMatrixTransform::AutoSpc(p, tok) => {
                            p.transform_matrix(&cur, tok)?
                        }
                    };
                }
                Ok(cur)
            })
            .map_err(diag_to_pyerr)?;
        Ok(PyCscMatrix::from_arc(Arc::new(transformed), None, None))
    }

    fn recover(&self, py: Python<'_>, u_red: &Bound<'_, PyAny>) -> PyResult<PyFieldBuffer> {
        let u_vec = extract_f64_1d(u_red)?;
        let (start_versions, start_subcase_id) = match self.frames.last() {
            Some(frame) => (frame.after_versions(), frame.subcase_id()),
            None => (
                self.phys_ctx.physical.versions,
                self.phys_ctx.physical.subcase_id,
            ),
        };

        let mut sol = SystemSolution {
            versions: start_versions,
            subcase_id: start_subcase_id,
            u: u_vec,
            lambda_support: None,
            lambda_mpc: None,
        };

        let all_rust = self
            .frames
            .iter()
            .all(|f| matches!(f, RecoveryFrame::Rust { .. }));

        if all_rust {
            let rust_frames: Vec<(Arc<dyn SystemPass>, UndoToken)> = self
                .frames
                .iter()
                .map(|f| match f {
                    RecoveryFrame::Rust { pass, token, .. } => (Arc::clone(pass), token.clone()),
                    RecoveryFrame::Python { .. } => unreachable!(),
                })
                .collect();
            sol = py
                .detach(move || -> KernelResult<SystemSolution> {
                    for (pass, token) in rust_frames.iter().rev() {
                        sol = pass.backward(sol, token)?;
                        sol.versions = token.before_versions;
                    }
                    Ok(sol)
                })
                .map_err(diag_to_pyerr)?;
        } else {
            for frame in self.frames.iter().rev() {
                match frame {
                    RecoveryFrame::Rust { pass, token, .. } => {
                        let p = Arc::clone(pass);
                        let tok = token.clone();
                        let cur_sol = sol;
                        sol = py
                            .detach(move || -> KernelResult<SystemSolution> {
                                let mut s = p.backward(cur_sol, &tok)?;
                                s.versions = tok.before_versions;
                                Ok(s)
                            })
                            .map_err(diag_to_pyerr)?;
                    }
                    RecoveryFrame::Python {
                        name,
                        recover_fn,
                        user_token,
                        has_token,
                        before_versions,
                        ..
                    } => {
                        let u_arr = PyArray1::from_slice(py, &sol.u);
                        u_arr.readwrite().make_nonwriteable();
                        let res = if *has_token {
                            let tok_ref = user_token
                                .as_ref()
                                .map(|t| t.bind(py).clone())
                                .unwrap_or_else(|| py.None().into_bound(py));
                            recover_fn.bind(py).call1((u_arr, tok_ref))?
                        } else {
                            recover_fn.bind(py).call1((u_arr,))?
                        };
                        let u_next = extract_f64_1d(&res).map_err(|e| {
                            PyValueError::new_err(format!(
                                "Custom pass '{name}' recover_fn must return a 1D float array/FieldBuffer: {e}"
                            ))
                        })?;
                        if let Some((idx, &val)) =
                            u_next.iter().enumerate().find(|(_, v)| !v.is_finite())
                        {
                            return Err(diag_to_pyerr(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::NonFiniteValue,
                                format!(
                                    "Custom pass '{name}' recover_fn returned non-finite value {val} at index {idx}"
                                ),
                            )));
                        }
                        sol.u = u_next;
                        sol.versions = *before_versions;
                    }
                }
            }
        }

        let n = sol.u.len();
        let buf = FieldBuffer::new_f64(
            "u_phys",
            vec![n],
            LocationTag::new("Dof"),
            self.phys_ctx.case.mesh.units_tag.clone(),
            sol.u,
        )
        .map_err(diag_to_pyerr)?;

        let meta = Arc::new(WhiteboxSolutionMeta {
            lambda_mpc: sol.lambda_mpc,
            elim_mpc_for_mult: self.elim_mpc_for_mult.clone(),
            rot_applied: self.rot_applied,
        });
        Ok(PyFieldBuffer::from_kernel_with_whitebox_meta(buf, meta))
    }

    #[getter]
    fn pass_names(&self) -> Vec<String> {
        self.frames.iter().map(|f| f.name().to_string()).collect()
    }

    fn __len__(&self) -> usize {
        self.frames.len()
    }

    fn __repr__(&self) -> String {
        format!("RecoveryStack(passes={:?})", self.pass_names())
    }
}

// ============================================================================
// 3. 3-Stage Linear Solver Handles: LinearSolver, SymbolicFactor, NumericFactor
// ============================================================================

#[derive(Clone)]
enum SymbolicBackend {
    Llt(Arc<FaerSymbolicFactor>),
    Lu(Arc<FaerLuSymbolicFactor>),
}

/// Reusable symbolic analysis handle returned by `LinearSolver.analyze(sys)`.
#[pyclass(name = "SymbolicFactor")]
#[derive(Clone)]
pub struct PySymbolicFactor {
    inner: SymbolicBackend,
    backend_name: String,
    pattern_version: u64,
}

#[pymethods]
impl PySymbolicFactor {
    #[getter]
    fn backend(&self) -> String {
        self.backend_name.clone()
    }

    #[getter]
    fn dim(&self) -> usize {
        match &self.inner {
            SymbolicBackend::Llt(s) => s.dim(),
            SymbolicBackend::Lu(s) => s.dim(),
        }
    }

    #[getter]
    fn pattern_version(&self) -> u64 {
        self.pattern_version
    }

    #[getter]
    fn factorize_use_count(&self) -> usize {
        match &self.inner {
            SymbolicBackend::Llt(s) => s.factorize_use_count(),
            SymbolicBackend::Lu(s) => s.factorize_use_count(),
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "SymbolicFactor(backend={:?}, dim={}, pattern_version={}, uses={})",
            self.backend_name,
            self.dim(),
            self.pattern_version,
            self.factorize_use_count()
        )
    }
}

#[derive(Clone)]
enum NumericBackend {
    Llt(Arc<FaerNumericFactor>),
    Lu(Arc<FaerLuNumericFactor>),
}

/// Reusable numeric factorization handle returned by `LinearSolver.factorize(sys, sym)`.
#[pyclass(name = "NumericFactor")]
#[derive(Clone)]
pub struct PyNumericFactor {
    inner: NumericBackend,
    backend_name: String,
    numeric_version: u64,
}

impl PyNumericFactor {
    fn solve_rhs_vec(&self, rhs: &[f64]) -> KernelResult<(Vec<f64>, f64)> {
        let n = self.dim();
        let mut u = vec![0.0_f64; n];
        let stats = match &self.inner {
            NumericBackend::Llt(f) => f.solve_with_stats(rhs, &mut u)?,
            NumericBackend::Lu(f) => f.solve_with_stats(rhs, &mut u)?,
        };
        Ok((u, stats.backward_error))
    }
}

#[pymethods]
impl PyNumericFactor {
    #[getter]
    fn backend(&self) -> String {
        self.backend_name.clone()
    }

    #[getter]
    fn dim(&self) -> usize {
        match &self.inner {
            NumericBackend::Llt(f) => f.dim(),
            NumericBackend::Lu(f) => f.dim(),
        }
    }

    #[getter]
    fn numeric_version(&self) -> u64 {
        self.numeric_version
    }

    #[getter]
    fn symbolic_reused(&self) -> bool {
        match &self.inner {
            NumericBackend::Llt(f) => f.symbolic_reused(),
            NumericBackend::Lu(f) => f.symbolic_reused(),
        }
    }

    /// Convenience back-substitution `u_red, berr = fac.solve(rhs_or_sys)` releasing GIL.
    fn solve(&self, py: Python<'_>, rhs_or_sys: &Bound<'_, PyAny>) -> PyResult<(PyFieldBuffer, f64)> {
        let rhs_vec = extract_rhs_or_sys(rhs_or_sys)?;
        let fac = self.clone();
        let (u_red, berr) = py
            .detach(move || fac.solve_rhs_vec(&rhs_vec))
            .map_err(diag_to_pyerr)?;
        let n = u_red.len();
        kits::algebra::verify_linear_backward_error(berr).map_err(diag_to_pyerr)?;
        let buf = FieldBuffer::new_f64("u_red", vec![n], LocationTag::new("Dof"), None, u_red)
            .map_err(diag_to_pyerr)?;
        Ok((PyFieldBuffer::from_kernel(buf), berr))
    }

    fn __repr__(&self) -> String {
        format!(
            "NumericFactor(backend={:?}, dim={}, numeric_version={}, symbolic_reused={})",
            self.backend_name,
            self.dim(),
            self.numeric_version,
            self.symbolic_reused()
        )
    }
}

fn extract_rhs_or_sys(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(alg) = obj.extract::<PyRef<'_, PyAlgebraicSystem>>() {
        return Ok(alg.inner.rhs.clone());
    }
    extract_f64_1d(obj)
}

enum SolverKind {
    FaerLlt(Arc<FaerLltSolver>),
    FaerLu(Arc<FaerLuSolver>),
    Pcg,
    Gmres,
    Minres,
}

fn build_precond_arc(
    choice: PrecondChoice,
    matrix: &CscMatrix,
) -> KernelResult<Option<Arc<dyn Preconditioner>>> {
    match choice {
        PrecondChoice::Identity => Ok(Some(Arc::new(IdentityPreconditioner))),
        PrecondChoice::Jacobi => Ok(Some(Arc::new(JacobiPrecondPlugin::try_from_csc(matrix)?))),
        PrecondChoice::Ic0 => Ok(Some(Arc::new(Ic0PrecondPlugin::try_from_csc(matrix)?))),
        PrecondChoice::Ilu0 => Ok(Some(Arc::new(Ilu0PrecondPlugin::try_from_csc(matrix)?))),
        PrecondChoice::Amg => Ok(Some(Arc::new(plugin_solvers::AmgPrecondPlugin::try_from_csc(
            matrix,
            plugin_solvers::AmgConfig::default(),
        )?))),
    }
}

/// Configurable direct (`faer_llt`, `faer_lu`) and iterative (`pcg`, `gmres`, `minres`)
/// white-box linear solver with explicit 3-stage `analyze -> factorize -> solve` and unified `solve_system`.
#[pyclass(name = "LinearSolver")]
pub struct PyLinearSolver {
    name: String,
    precond: PrecondChoice,
    precond_name: String,
    tol: f64,
    max_iters: usize,
    restart: usize,
    deterministic: bool,
    threads: usize,
    kind: SolverKind,
    registry: Arc<PluginRegistry>,
}

impl PyLinearSolver {
    fn plugin_id(&self) -> &'static str {
        match self.kind {
            SolverKind::FaerLlt(_) => SOLVER_FAER_LLT_ID,
            SolverKind::FaerLu(_) => SOLVER_FAER_LU_ID,
            SolverKind::Pcg => SOLVER_PCG_ID,
            SolverKind::Gmres => SOLVER_GMRES_ID,
            SolverKind::Minres => SOLVER_MINRES_ID,
        }
    }

    fn precond_plugin_id(&self) -> Option<&'static str> {
        match self.kind {
            SolverKind::FaerLlt(_) | SolverKind::FaerLu(_) => None,
            SolverKind::Pcg | SolverKind::Gmres | SolverKind::Minres => {
                Some(self.precond.plugin_id())
            }
        }
    }
}

#[pymethods]
impl PyLinearSolver {
    #[new]
    #[pyo3(signature = (
        name="faer_llt",
        precond="identity",
        tol=1e-10,
        max_iters=1000,
        restart=50,
        deterministic=false,
        threads=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: &str,
        precond: &str,
        tol: f64,
        max_iters: usize,
        restart: usize,
        deterministic: bool,
        threads: Option<usize>,
    ) -> PyResult<Self> {
        if !tol.is_finite() || tol <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "LinearSolver tol must be finite and > 0, got {tol}"
            )));
        }
        if max_iters == 0 {
            return Err(PyValueError::new_err("LinearSolver max_iters must be >= 1"));
        }
        if restart == 0 {
            return Err(PyValueError::new_err("LinearSolver restart must be >= 1"));
        }
        let thread_budget = if deterministic {
            1
        } else {
            threads.unwrap_or(2).max(1)
        };

        let pc = match precond.trim().to_ascii_lowercase().as_str() {
            "identity" | "none" | "precond.identity" => PrecondChoice::Identity,
            "jacobi" | "precond.jacobi" => PrecondChoice::Jacobi,
            "ic0" | "precond.ic0" => PrecondChoice::Ic0,
            "ilu0" | "precond.ilu0" => PrecondChoice::Ilu0,
            "amg" | "sa_amg" | "precond.amg" => PrecondChoice::Amg,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown preconditioner '{other}' (expected 'identity', 'jacobi', 'ic0', 'ilu0', or 'amg')"
                )));
            }
        };

        // The white-box factor API exposes backend-specific symbolic/numeric types.
        let direct = |id| -> PyResult<Box<dyn std::any::Any + Send + Sync>> {
            let options = plugin_solvers::SolverOptions::new(deterministic, thread_budget);
            Ok(plugin_solvers::solvers().direct(id, options).map_err(diag_to_pyerr)?)
        };
        let (canonical_name, kind) = match name.trim().to_ascii_lowercase().as_str() {
            "faer_llt" | "llt" | SOLVER_FAER_LLT_ID => {
                let solver = direct(SOLVER_FAER_LLT_ID)?.downcast::<FaerLltSolver>()
                    .map_err(|_| PyValueError::new_err("White-box factors require faer LLT"))?;
                ("faer_llt".to_string(), SolverKind::FaerLlt(Arc::from(solver)))
            }
            "faer_lu" | "lu" | SOLVER_FAER_LU_ID => {
                let solver = direct(SOLVER_FAER_LU_ID)?.downcast::<FaerLuSolver>()
                    .map_err(|_| PyValueError::new_err("White-box factors require faer LU"))?;
                ("faer_lu".to_string(), SolverKind::FaerLu(Arc::from(solver)))
            }
            "pcg" | SOLVER_PCG_ID => ("pcg".to_string(), SolverKind::Pcg),
            "gmres" | SOLVER_GMRES_ID => ("gmres".to_string(), SolverKind::Gmres),
            "minres" | SOLVER_MINRES_ID => ("minres".to_string(), SolverKind::Minres),
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown LinearSolver '{other}' (expected 'faer_llt', 'faer_lu', 'pcg', 'gmres', or 'minres')"
                )));
            }
        };

        let registry = Arc::new(build_default_plugin_registry().map_err(diag_to_pyerr)?);
        Ok(Self {
            name: canonical_name,
            precond: pc,
            precond_name: precond.trim().to_ascii_lowercase(),
            tol,
            max_iters,
            restart,
            deterministic,
            threads: thread_budget,
            kind,
            registry,
        })
    }

    #[getter]
    fn name(&self) -> String {
        self.name.clone()
    }

    #[getter]
    fn precond(&self) -> String {
        self.precond_name.clone()
    }

    #[getter]
    fn tol(&self) -> f64 {
        self.tol
    }

    #[getter]
    fn max_iters(&self) -> usize {
        self.max_iters
    }

    #[getter]
    fn restart(&self) -> usize {
        self.restart
    }

    #[getter]
    fn deterministic(&self) -> bool {
        self.deterministic
    }

    #[getter]
    fn threads(&self) -> usize {
        self.threads
    }

    #[getter]
    fn is_direct(&self) -> bool {
        matches!(self.kind, SolverKind::FaerLlt(_) | SolverKind::FaerLu(_))
    }

    #[getter]
    fn symbolic_analyze_count(&self) -> usize {
        match &self.kind {
            SolverKind::FaerLlt(s) => s.symbolic_analyze_count(),
            SolverKind::FaerLu(s) => s.symbolic_analyze_count(),
            _ => 0,
        }
    }

    #[getter]
    fn symbolic_reuse_count(&self) -> usize {
        match &self.kind {
            SolverKind::FaerLlt(s) => s.symbolic_reuse_count(),
            SolverKind::FaerLu(s) => s.symbolic_reuse_count(),
            _ => 0,
        }
    }

    #[getter]
    fn factorize_count(&self) -> usize {
        match &self.kind {
            SolverKind::FaerLlt(s) => s.factorize_count(),
            SolverKind::FaerLu(s) => s.factorize_count(),
            _ => 0,
        }
    }

    /// Stage 1 (Direct solvers only): symbolic analysis `sym = solver.analyze(sys)` releasing GIL.
    fn analyze(&self, py: Python<'_>, sys: &PyAlgebraicSystem) -> PyResult<PySymbolicFactor> {
        if sys.inner.active_dof_count > 0 {
            self.registry
                .validate_solver_compatibility(
                    &sys.inner.properties,
                    self.plugin_id(),
                    self.precond_plugin_id(),
                )
                .map_err(diag_to_pyerr)?;
        }

        let pat = sys.inner.matrix.pattern();
        let pat_ver = sys.inner.versions.pattern;
        match &self.kind {
            SolverKind::FaerLlt(solver) => {
                let s = Arc::clone(solver);
                let sym = py
                    .detach(move || s.analyze_typed(&pat, pat_ver))
                    .map_err(diag_to_pyerr)?;
                Ok(PySymbolicFactor {
                    inner: SymbolicBackend::Llt(Arc::new(sym)),
                    backend_name: self.name.clone(),
                    pattern_version: pat_ver.id,
                })
            }
            SolverKind::FaerLu(solver) => {
                let s = Arc::clone(solver);
                let sym = py
                    .detach(move || s.analyze_typed(&pat, pat_ver))
                    .map_err(diag_to_pyerr)?;
                Ok(PySymbolicFactor {
                    inner: SymbolicBackend::Lu(Arc::new(sym)),
                    backend_name: self.name.clone(),
                    pattern_version: pat_ver.id,
                })
            }
            _ => Err(diag_to_pyerr(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "LinearSolver '{}' is iterative and does not support 3-stage analyze(); call solve_system(sys) instead",
                    self.name
                ),
            ))),
        }
    }

    /// Stage 2 (Direct solvers only): numeric factorization `fac = solver.factorize(sys, sym)` releasing GIL.
    fn factorize(
        &self,
        py: Python<'_>,
        sys: &PyAlgebraicSystem,
        sym: &PySymbolicFactor,
    ) -> PyResult<PyNumericFactor> {
        let matrix = sys.inner.matrix.clone();
        let num_ver = sys.inner.versions.numeric;
        match (&self.kind, &sym.inner) {
            (SolverKind::FaerLlt(solver), SymbolicBackend::Llt(sym_arc)) => {
                let s = Arc::clone(solver);
                let sym_c = Arc::clone(sym_arc);
                let fac = py
                    .detach(move || s.factorize_typed(&sym_c, &matrix, num_ver))
                    .map_err(diag_to_pyerr)?;
                Ok(PyNumericFactor {
                    inner: NumericBackend::Llt(Arc::new(fac)),
                    backend_name: self.name.clone(),
                    numeric_version: num_ver.id,
                })
            }
            (SolverKind::FaerLu(solver), SymbolicBackend::Lu(sym_arc)) => {
                let s = Arc::clone(solver);
                let sym_c = Arc::clone(sym_arc);
                let fac = py
                    .detach(move || s.factorize_typed(&sym_c, &matrix, num_ver))
                    .map_err(diag_to_pyerr)?;
                Ok(PyNumericFactor {
                    inner: NumericBackend::Lu(Arc::new(fac)),
                    backend_name: self.name.clone(),
                    numeric_version: num_ver.id,
                })
            }
            _ => Err(diag_to_pyerr(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "LinearSolver '{}' cannot factorize SymbolicFactor from backend '{}'",
                    self.name, sym.backend_name
                ),
            ))),
        }
    }

    /// Stage 3 (Direct solvers): triangular solve `u_red, berr = solver.solve(fac, rhs_or_sys)` releasing GIL.
    fn solve(
        &self,
        py: Python<'_>,
        fac: &PyNumericFactor,
        rhs_or_sys: &Bound<'_, PyAny>,
    ) -> PyResult<(PyFieldBuffer, f64)> {
        if fac.backend_name != self.name {
            return Err(diag_to_pyerr(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "LinearSolver '{}' cannot solve with NumericFactor from backend '{}'",
                    self.name, fac.backend_name
                ),
            )));
        }
        fac.solve(py, rhs_or_sys)
    }

    /// Unified solve convenience `u_red, berr = solver.solve_system(sys)` supporting BOTH direct
    /// (`faer_llt`, `faer_lu`) and iterative (`pcg`, `gmres`, `minres`) solvers, releasing GIL.
    fn solve_system(
        &self,
        py: Python<'_>,
        sys: &PyAlgebraicSystem,
    ) -> PyResult<(PyFieldBuffer, f64)> {
        let n = sys.inner.active_dof_count;
        if n == 0 {
            let buf =
                FieldBuffer::new_f64("u_red", vec![0], LocationTag::new("Dof"), None, Vec::new())
                    .map_err(diag_to_pyerr)?;
            return Ok((PyFieldBuffer::from_kernel(buf), 0.0));
        }

        self.registry
            .validate_solver_compatibility(
                &sys.inner.properties,
                self.plugin_id(),
                self.precond_plugin_id(),
            )
            .map_err(diag_to_pyerr)?;

        let matrix = sys.inner.matrix.clone();
        let rhs = sys.inner.rhs.clone();
        let versions = sys.inner.versions;
        let precond = self.precond;
        let tol = self.tol;
        let max_iters = self.max_iters;
        let restart = self.restart;
        let deterministic = self.deterministic || self.threads <= 1;

        let (u_red, berr) = match &self.kind {
            SolverKind::FaerLlt(solver) => {
                let s = Arc::clone(solver);
                py.detach(move || -> KernelResult<(Vec<f64>, f64)> {
                    let sym = s.analyze_typed(&matrix.pattern(), versions.pattern)?;
                    let fac = s.factorize_typed(&sym, &matrix, versions.numeric)?;
                    let mut u = vec![0.0_f64; n];
                    let stats = fac.solve_with_stats(&rhs, &mut u)?;
                    Ok((u, stats.backward_error))
                })
                .map_err(diag_to_pyerr)?
            }
            SolverKind::FaerLu(solver) => {
                let s = Arc::clone(solver);
                py.detach(move || -> KernelResult<(Vec<f64>, f64)> {
                    let sym = s.analyze_typed(&matrix.pattern(), versions.pattern)?;
                    let fac = s.factorize_typed(&sym, &matrix, versions.numeric)?;
                    let mut u = vec![0.0_f64; n];
                    let stats = fac.solve_with_stats(&rhs, &mut u)?;
                    Ok((u, stats.backward_error))
                })
                .map_err(diag_to_pyerr)?
            }
            SolverKind::Pcg | SolverKind::Gmres | SolverKind::Minres => {
                let id = self.plugin_id();
                let mut options = plugin_solvers::SolverOptions::new(deterministic, self.threads);
                options.restart = restart;
                py.detach(move || -> KernelResult<(Vec<f64>, f64)> {
                    let solver = plugin_solvers::solvers().iterative(id, options)?;
                    let pc = build_precond_arc(precond, &matrix)?;
                    let mut u = vec![0.0_f64; n];
                    solver.solve_assembled(&matrix, pc, &rhs, &mut u, tol, max_iters)?
                        .require_convergence(tol)?;
                    let berr = linear_backward_error(&matrix, &u, &rhs)?;
                    Ok((u, berr))
                }).map_err(diag_to_pyerr)?
            }
        };

        kits::algebra::verify_linear_backward_error(berr).map_err(diag_to_pyerr)?;
        let buf = FieldBuffer::new_f64("u_red", vec![n], LocationTag::new("Dof"), None, u_red)
            .map_err(diag_to_pyerr)?;
        Ok((PyFieldBuffer::from_kernel(buf), berr))
    }

    fn __repr__(&self) -> String {
        format!(
            "LinearSolver(name={:?}, precond={:?}, tol={:.1e}, max_iters={}, deterministic={}, threads={})",
            self.name, self.precond_name, self.tol, self.max_iters, self.deterministic, self.threads
        )
    }
}

// ============================================================================
// 4. White-Box Field & Equilibrium Recovery Result (`PyWhiteboxSubcaseResult`)
// ============================================================================

/// Recovered physical-space fields, reactions, constraint residuals, and equilibrium metrics
/// returned by `PhysicalSystem.recover_fields(u_phys)`.
#[pyclass(name = "WhiteboxSubcaseResult")]
#[derive(Clone)]
pub struct PyWhiteboxSubcaseResult {
    case: Arc<CaseIR>,
    recovery: Arc<InternalForceRecovery>,
    subcase_id: u32,
    units_tag: Option<String>,
    coord_frame: String,
    u_full_field: FieldBuffer,
    reactions_full_field: FieldBuffer,
    displacement_field: FieldBuffer,
    reaction_field: FieldBuffer,
    stress_gp_field: FieldBuffer,
    strain_gp_field: FieldBuffer,
    stress_elem_field: FieldBuffer,
    von_mises_elem_field: FieldBuffer,
    equilibrium: EquilibriumMetrics,
    max_constraint_residual: f64,
    backward_error: f64,
    max_displacement: f64,
    max_displacement_ext_node: Option<i64>,
    max_von_mises: f64,
    max_von_mises_ext_elem: Option<i64>,
}

#[pymethods]
impl PyWhiteboxSubcaseResult {
    #[getter]
    fn subcase_id(&self) -> u32 {
        self.subcase_id
    }

    #[getter]
    fn units_tag(&self) -> Option<String> {
        self.units_tag.clone()
    }

    #[getter]
    fn coord_frame(&self) -> String {
        self.coord_frame.clone()
    }

    #[getter]
    fn max_constraint_residual(&self) -> f64 {
        self.max_constraint_residual
    }

    #[getter]
    fn max_displacement(&self) -> f64 {
        self.max_displacement
    }

    #[getter]
    fn max_displacement_ext_node(&self) -> Option<i64> {
        self.max_displacement_ext_node
    }

    #[getter]
    fn max_von_mises(&self) -> f64 {
        self.max_von_mises
    }

    #[getter]
    fn max_von_mises_ext_elem(&self) -> Option<i64> {
        self.max_von_mises_ext_elem
    }

    #[getter]
    fn backward_error(&self) -> f64 {
        self.backward_error
    }

    fn equilibrium(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let eq = serde_json::json!({
            "force_error": self.equilibrium.force_error,
            "moment_error": self.equilibrium.moment_error,
            "force_sum": self.equilibrium.force_sum,
            "moment_sum": self.equilibrium.moment_sum,
        });
        serialize_to_py(py, &eq)
    }

    fn u_full(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.u_full_field.clone())
    }

    fn reactions_full(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.reactions_full_field.clone())
    }

    fn displacement(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.displacement_field.clone())
    }

    fn reaction(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.reaction_field.clone())
    }

    fn stress_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.stress_gp_field.clone())
    }

    fn strain_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.strain_gp_field.clone())
    }

    fn stress_elem(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.stress_elem_field.clone())
    }

    fn von_mises_elem(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.von_mises_elem_field.clone())
    }

    /// Runs nodal stress smoothing (`"spr"` or `"average"`) directly on this white-box recovery
    /// result, releasing the GIL.
    #[pyo3(signature = (method="spr", per_property_group=true))]
    fn smooth_stresses(
        &self,
        py: Python<'_>,
        method: &str,
        per_property_group: bool,
    ) -> PyResult<BTreeMap<u32, PyFieldBuffer>> {
        let sm_method = match method.trim().to_ascii_lowercase().as_str() {
            "spr" | "superconvergent_patch_recovery" => SmoothingMethod::SuperconvergentPatchRecovery,
            "average" | "nodal_average" => SmoothingMethod::NodalAverage,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown smoothing method '{other}' (expected 'spr' or 'average')"
                )));
            }
        };
        let case = Arc::clone(&self.case);
        let recovery = Arc::clone(&self.recovery);
        let bufs = py
            .detach(move || -> KernelResult<Vec<(u32, FieldBuffer)>> {
                let smoothed = smooth_nodal_stresses(
                    &case,
                    &recovery,
                    &SmoothingConfig {
                        method: sm_method,
                        per_property_group,
                    },
                )?;
                let mut out = Vec::with_capacity(smoothed.groups.len());
                for grp in smoothed.groups {
                    let key = grp.property_id.map(|p| p.0).unwrap_or(0);
                    let name = match grp.property_id {
                        Some(p) => format!("smoothed_stress_prop_{}", p.0),
                        None => "smoothed_stress_global".to_string(),
                    };
                    let buf = grp.to_field_buffer(name, case.mesh.units_tag.clone())?;
                    out.push((key, buf));
                }
                Ok(out)
            })
            .map_err(diag_to_pyerr)?;
        let mut map = BTreeMap::new();
        for (k, b) in bufs {
            map.insert(k, PyFieldBuffer::from_kernel(b));
        }
        Ok(map)
    }

    /// Exports this white-box subcase result (plus optional per-property smoothed stresses &
    /// Python custom `FieldBuffer`s) to Binary Base64 VTU/PVD, releasing the GIL.
    #[pyo3(signature = (
        output_dir,
        branch_id="main",
        step_id=0,
        include_smoothed=true,
        extra_fields=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn export_vtu(
        &self,
        py: Python<'_>,
        output_dir: &str,
        branch_id: &str,
        step_id: u32,
        include_smoothed: bool,
        extra_fields: Option<Vec<Py<PyFieldBuffer>>>,
    ) -> PyResult<Py<PyAny>> {
        let mut extra_kernel_fields = Vec::new();
        let mut extra_names = Vec::new();
        if let Some(extras) = &extra_fields {
            for extra in extras {
                let kref = extra.borrow(py).kernel_ref().clone();
                extra_names.push(kref.meta().name.clone());
                extra_kernel_fields.push(kref);
            }
        }

        let mesh = self.case.mesh.clone();
        let out_dir_owned = output_dir.to_string();
        let branch_owned = branch_id.to_string();
        let sc_id = self.subcase_id;
        let disp = self.displacement_field.clone();
        let reac = self.reaction_field.clone();
        let s_elem = self.stress_elem_field.clone();
        let vm_elem = self.von_mises_elem_field.clone();
        let s_gp = self.stress_gp_field.clone();
        let e_gp = self.strain_gp_field.clone();

        let (pvd_path_str, vtu_files, entry_count) = py
            .detach(move || -> KernelResult<(String, Vec<String>, usize)> {
                let smoothed_kernel = if include_smoothed {
                    smooth_element_field_per_property(&mesh, &s_elem)?
                } else {
                    BTreeMap::new()
                };

                let mut cfg = VtuPvdConfig::new(&out_dir_owned);
                cfg.per_property_group_smoothing = include_smoothed;
                let mut sink = VtuPvdSink::new((*mesh).clone(), cfg)?;

                let node_key = ResultKey {
                    branch_id: branch_owned.clone(),
                    subcase_id: sc_id,
                    step_id,
                    location: LocationKind::Node.to_tag(),
                };
                sink.write_field(&node_key, &disp)?;
                sink.write_field(&node_key, &reac)?;

                let elem_key = ResultKey {
                    branch_id: branch_owned.clone(),
                    subcase_id: sc_id,
                    step_id,
                    location: LocationKind::ElementCenter.to_tag(),
                };
                sink.write_field(&elem_key, &s_elem)?;
                sink.write_field(&elem_key, &vm_elem)?;

                let gp_key = ResultKey {
                    branch_id: branch_owned.clone(),
                    subcase_id: sc_id,
                    step_id,
                    location: LocationKind::GaussPoint.to_tag(),
                };
                sink.write_field(&gp_key, &s_gp)?;
                sink.write_field(&gp_key, &e_gp)?;

                if include_smoothed {
                    for (&PropertyId(pid), sm) in &smoothed_kernel {
                        let sm_key = ResultKey {
                            branch_id: branch_owned.clone(),
                            subcase_id: sc_id,
                            step_id,
                            location: LocationTag::new(format!("{LOC_NODE_SMOOTHED}:prop_{pid}")),
                        };
                        sink.write_field(&sm_key, &sm.field)?;
                    }
                }

                for extra in &extra_kernel_fields {
                    let key = ResultKey {
                        branch_id: branch_owned.clone(),
                        subcase_id: sc_id,
                        step_id,
                        location: extra.meta().location.clone(),
                    };
                    sink.write_field(&key, extra)?;
                }

                sink.flush()?;
                let entries = sink.written_entries();
                let pvd_path = sink.pvd_path().display().to_string();
                let vtu_files: Vec<String> = entries
                    .iter()
                    .map(|e| e.full_path.display().to_string())
                    .collect();
                Ok((pvd_path, vtu_files, entries.len()))
            })
            .map_err(diag_to_pyerr)?;

        let payload = serde_json::json!({
            "output_dir": output_dir,
            "pvd_path": pvd_path_str,
            "vtu_files": vtu_files,
            "entry_count": entry_count,
            "include_smoothed": include_smoothed,
            "extra_field_names": extra_names,
        });
        serialize_to_py(py, &payload)
    }

    fn __repr__(&self) -> String {
        format!(
            "WhiteboxSubcaseResult(subcase_id={}, max_disp={:.4e}, max_vm={:.4e}, eq_F={:.2e}, max_c_res={:.2e}, berr={:.2e})",
            self.subcase_id,
            self.max_displacement,
            self.max_von_mises,
            self.equilibrium.force_error,
            self.max_constraint_residual,
            self.backward_error
        )
    }
}

fn compute_constraint_block_residual_inf(
    c: &CscMatrix,
    u_loc: &[f64],
    g: &[f64],
) -> KernelResult<f64> {
    let m = c.nrows();
    let n = c.ncols();
    if g.len() != m || u_loc.len() != n {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            format!(
                "Constraint residual dimension mismatch: C is {}x{}, u_loc len {}, g len {}",
                m,
                n,
                u_loc.len(),
                g.len()
            ),
        ));
    }
    let mut cu = vec![0.0_f64; m];
    for col in 0..n {
        let u_col = u_loc[col];
        if u_col == 0.0 {
            continue;
        }
        for idx in c.col_ptrs()[col]..c.col_ptrs()[col + 1] {
            let row = c.row_indices()[idx];
            cu[row] += c.values()[idx] * u_col;
        }
    }
    let mut max_res = 0.0_f64;
    for i in 0..m {
        let r = (cu[i] - g[i]).abs();
        if !r.is_finite() {
            return Ok(f64::INFINITY);
        }
        max_res = max_res.max(r);
    }
    Ok(max_res)
}

fn compute_case_equilibrium(
    case: &CaseIR,
    layout: &DofLayout,
    stiffness: &CscMatrix,
    u_full: &[f64],
    f_ext: &[f64],
    support_reactions_global: &[f64],
) -> KernelResult<EquilibriumMetrics> {
    let mut actions = Vec::with_capacity(case.mesh.num_nodes() * 2);
    let mut max_f = 0.0_f64;
    let mut max_f_ext = 0.0_f64;
    let mut max_m_ext = 0.0_f64;

    for nid in 0..case.mesh.num_nodes() {
        let pos = case.mesh.coords[nid];
        let mut fe = [0.0; 3];
        let mut me = [0.0; 3];
        let mut re = [0.0; 3];
        let mut mr = [0.0; 3];
        let mut has_fe = false;
        let mut has_re = false;

        for (k, dof_kind) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
            if let Some(idx) = layout.node_dof(NodeId(nid), *dof_kind) {
                if f_ext[idx] != 0.0 {
                    fe[k] = f_ext[idx];
                    has_fe = true;
                }
                if support_reactions_global[idx] != 0.0 {
                    re[k] = support_reactions_global[idx];
                    has_re = true;
                }
            }
        }
        for (k, dof_kind) in [DofKind::Rx, DofKind::Ry, DofKind::Rz].iter().enumerate() {
            if let Some(idx) = layout.node_dof(NodeId(nid), *dof_kind) {
                if f_ext[idx] != 0.0 {
                    me[k] = f_ext[idx];
                    has_fe = true;
                }
                if support_reactions_global[idx] != 0.0 {
                    mr[k] = support_reactions_global[idx];
                    has_re = true;
                }
            }
        }
        if has_fe {
            let fe_mag = (fe[0] * fe[0] + fe[1] * fe[1] + fe[2] * fe[2]).sqrt();
            let me_mag = (me[0] * me[0] + me[1] * me[1] + me[2] * me[2]).sqrt();
            max_f = max_f.max(fe_mag);
            max_f_ext = max_f_ext.max(fe_mag);
            max_m_ext = max_m_ext.max(me_mag);
            actions.push((pos, fe, me));
        }
        if has_re {
            max_f = max_f.max((re[0] * re[0] + re[1] * re[1] + re[2] * re[2]).sqrt());
            actions.push((pos, re, mr));
        }
    }

    let u_inf = u_full.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let k_u_scale = stiffness.norm_inf() * u_inf;
    let char_force = if max_f_ext == 0.0
        && max_m_ext == 0.0
        && k_u_scale > 0.0
        && max_f <= 1e-8 * k_u_scale
    {
        k_u_scale.max(1.0)
    } else {
        max_f.max(1.0)
    };
    let char_len = BoundingBox::from_mesh(&case.mesh)
        .map(|bb| {
            let dx = bb.max[0] - bb.min[0];
            let dy = bb.max[1] - bb.min[1];
            let dz = bb.max[2] - bb.min[2];
            (dx * dx + dy * dy + dz * dz).sqrt().max(1.0)
        })
        .unwrap_or(1.0);

    compute_equilibrium_metrics([0.0, 0.0, 0.0], &actions, char_force, char_len)
}

fn build_nodal_vector_field(
    name: &str,
    case: &CaseIR,
    layout: &DofLayout,
    vec: &[f64],
    dofs: &[DofKind; 3],
) -> KernelResult<(FieldBuffer, f64, Option<i64>)> {
    let n_nodes = case.mesh.num_nodes();
    let mut flat = vec![0.0_f64; n_nodes * 3];
    let mut max_mag = -1.0_f64;
    let mut max_ext_node = None;

    for nid in 0..n_nodes {
        let mut comp = [0.0_f64; 3];
        for (k, &dk) in dofs.iter().enumerate() {
            if let Some(idx) = layout.node_dof(NodeId(nid), dk) {
                comp[k] = vec[idx];
            }
        }
        flat[nid * 3] = comp[0];
        flat[nid * 3 + 1] = comp[1];
        flat[nid * 3 + 2] = comp[2];
        let mag = (comp[0] * comp[0] + comp[1] * comp[1] + comp[2] * comp[2]).sqrt();
        if mag > max_mag {
            max_mag = mag;
            max_ext_node = case.mesh.external_ids.external_node_id(NodeId(nid));
        }
    }

    let field = FieldBuffer::new_f64(
        name,
        vec![n_nodes, 3],
        LocationKind::Node.to_tag(),
        case.mesh.units_tag.clone(),
        flat,
    )?;
    Ok((field, max_mag.max(0.0), max_ext_node))
}

fn build_stress_and_strain_fields(
    case: &CaseIR,
    recovery: &InternalForceRecovery,
) -> KernelResult<(FieldBuffer, FieldBuffer, FieldBuffer, FieldBuffer, f64, Option<i64>)> {
    let total_gp: usize = recovery.blocks.iter().map(|b| b.stresses.len()).sum();
    let total_elems: usize = case.mesh.num_elements();

    let mut gp_stress_flat = Vec::with_capacity(total_gp * 6);
    let mut gp_strain_flat = Vec::with_capacity(total_gp * 6);
    let mut elem_stress_flat = Vec::with_capacity(total_elems * 6);
    let mut elem_vm_flat = Vec::with_capacity(total_elems);

    let mut max_vm = -1.0_f64;
    let mut max_vm_ext_elem = None;

    for blk in &recovery.blocks {
        for s in &blk.stresses {
            gp_stress_flat.extend_from_slice(&s.0);
        }
        for e in &blk.strains {
            gp_strain_flat.extend_from_slice(&e.0);
        }
        let gpe = blk.gauss_points_per_elem.max(1);
        for local_e in 0..blk.elem_ids.len() {
            let (_eps_slice, sig_slice) = blk.element_slice(local_e);
            let mut avg = [0.0_f64; 6];
            for s in sig_slice {
                for k in 0..6 {
                    avg[k] += s.0[k] / (gpe as f64);
                }
            }
            elem_stress_flat.extend_from_slice(&avg);
            let vm = Stress(avg).q();
            elem_vm_flat.push(vm);
            if vm > max_vm {
                max_vm = vm;
                max_vm_ext_elem = blk.external_elem_ids[local_e];
            }
        }
    }

    let stress_gp = FieldBuffer::new_f64(
        "stress",
        vec![total_gp, 6],
        LocationKind::GaussPoint.to_tag(),
        case.mesh.units_tag.clone(),
        gp_stress_flat,
    )?;
    let strain_gp = FieldBuffer::new_f64(
        "strain",
        vec![total_gp, 6],
        LocationKind::GaussPoint.to_tag(),
        case.mesh.units_tag.clone(),
        gp_strain_flat,
    )?;
    let stress_elem = FieldBuffer::new_f64(
        "stress_elem",
        vec![total_elems, 6],
        LocationKind::ElementCenter.to_tag(),
        case.mesh.units_tag.clone(),
        elem_stress_flat,
    )?;
    let vm_elem = FieldBuffer::new_f64(
        "von_mises",
        vec![total_elems],
        LocationKind::ElementCenter.to_tag(),
        case.mesh.units_tag.clone(),
        elem_vm_flat,
    )?;

    Ok((
        stress_gp,
        strain_gp,
        stress_elem,
        vm_elem,
        max_vm.max(0.0),
        max_vm_ext_elem,
    ))
}

fn recover_whitebox_fields(
    ctx: &PhysicalContext,
    u_full_vec: Vec<f64>,
    meta: Option<Arc<WhiteboxSolutionMeta>>,
    backward_error: f64,
) -> KernelResult<PyWhiteboxSubcaseResult> {
    if let Some((idx, &val)) = u_full_vec.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!("Non-finite displacement {val} at DOF {idx} in recover_fields"),
        ));
    }

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: ctx.physical.stiffness.storage(),
        deterministic: ctx.deterministic,
        subcase_id: ctx.physical.subcase_id,
    });
    for (&mat_id, spec) in &ctx.case.materials {
        let model = constitutive_model_from_spec(spec)?;
        assembler.register_material(mat_id, model);
    }

    let (temp_load_set_id, temp_init_set_id) = match &ctx.case.analysis {
        AnalysisSequence::IndependentCases(cases) => cases
            .iter()
            .find(|c| c.id == ctx.physical.subcase_id)
            .map(|c| (c.temp_load_set_id, c.temp_init_set_id))
            .unwrap_or((None, None)),
        AnalysisSequence::SequentialSteps(_) => (None, None),
    };

    let recovery = assembler.compute_internal_forces_with_thermal(
        &ctx.case,
        &ctx.physical,
        &u_full_vec,
        temp_load_set_id,
        temp_init_set_id,
    )?;
    let mut f_mech_glob: Vec<f64> = if temp_load_set_id.is_some() {
        let f_th = assembler.assemble_thermal_load_vector(
            &ctx.case,
            &ctx.physical.dof_layout,
            temp_load_set_id,
            temp_init_set_id,
        )?;
        ctx.physical
            .f_ext
            .iter()
            .zip(f_th.iter())
            .map(|(&fe, &ft)| fe - ft)
            .collect()
    } else {
        ctx.physical.f_ext.clone()
    };
    if ctx.case.has_initial_stresses() {
        let f_init = assembler
            .assemble_initial_stress_load_vector(&ctx.case, &ctx.physical.dof_layout)?;
        for (fm, &fi) in f_mech_glob.iter_mut().zip(f_init.iter()) {
            *fm -= fi;
        }
    }

    let use_rot = match &meta {
        Some(m) => m.rot_applied,
        None => ctx.rot_pass.is_some(),
    };
    let active_rot = if use_rot {
        ctx.rot_pass.as_ref()
    } else {
        None
    };

    let (f_int_loc, f_ext_loc) = match active_rot {
        Some(rot) => (
            rot.global_to_local(&recovery.f_int)?,
            rot.global_to_local(&f_mech_glob)?,
        ),
        None => (recovery.f_int.clone(), f_mech_glob.clone()),
    };

    let lambda_mpc: Option<Vec<f64>> = if let Some(m) = &meta {
        if let Some((elim_pass, tok)) = &m.elim_mpc_for_mult {
            let (_ls, lm) = elim_pass.recover_multipliers(&f_int_loc, &f_ext_loc, tok)?;
            lm
        } else {
            m.lambda_mpc.clone()
        }
    } else {
        None
    };

    let r_s_loc = match (ctx.physical.constraints_mpc.as_ref(), lambda_mpc.as_deref()) {
        (Some((cm, _)), Some(lm)) => {
            compute_support_reactions(&f_int_loc, &f_ext_loc, Some(cm), Some(lm))?
        }
        _ => compute_support_reactions(&f_int_loc, &f_ext_loc, None, None)?,
    };

    let reactions_vec = match active_rot {
        Some(rot) => rot.local_to_global(&r_s_loc)?,
        None => r_s_loc.clone(),
    };

    let r_s_support_loc: Vec<f64> = r_s_loc
        .iter()
        .zip(ctx.support_dof_mask.iter())
        .map(|(&val, &is_sup)| if is_sup { val } else { 0.0 })
        .collect();
    let r_s_support_glob = match active_rot {
        Some(rot) => rot.local_to_global(&r_s_support_loc)?,
        None => r_s_support_loc,
    };

    let equilibrium = compute_case_equilibrium(
        &ctx.case,
        &ctx.physical.dof_layout,
        &ctx.physical.stiffness,
        &u_full_vec,
        &f_mech_glob,
        &r_s_support_glob,
    )?;

    let u_loc_owned = match active_rot {
        Some(rot) => Some(rot.global_to_local(&u_full_vec)?),
        None => None,
    };
    let u_loc: &[f64] = u_loc_owned.as_deref().unwrap_or(&u_full_vec);

    let mut max_constraint_residual = 0.0_f64;
    if let Some((cs, gs)) = &ctx.physical.constraints_support {
        max_constraint_residual =
            max_constraint_residual.max(compute_constraint_block_residual_inf(cs, u_loc, gs)?);
    }
    if let Some((cm, gm)) = &ctx.physical.constraints_mpc {
        max_constraint_residual =
            max_constraint_residual.max(compute_constraint_block_residual_inf(cm, u_loc, gm)?);
    }

    let (displacement_field, max_displacement, max_displacement_ext_node) =
        build_nodal_vector_field(
            "displacement",
            &ctx.case,
            &ctx.physical.dof_layout,
            &u_full_vec,
            &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
        )?;
    let (reaction_field, _, _) = build_nodal_vector_field(
        "reaction",
        &ctx.case,
        &ctx.physical.dof_layout,
        &reactions_vec,
        &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
    )?;
    let (
        stress_gp_field,
        strain_gp_field,
        stress_elem_field,
        von_mises_elem_field,
        max_von_mises,
        max_von_mises_ext_elem,
    ) = build_stress_and_strain_fields(&ctx.case, &recovery)?;

    let n_dofs = u_full_vec.len();
    let u_full_field = FieldBuffer::new_f64(
        "u_full",
        vec![n_dofs],
        LocationTag::new("Dof"),
        ctx.case.mesh.units_tag.clone(),
        u_full_vec,
    )?;
    let reactions_full_field = FieldBuffer::new_f64(
        "reactions_full",
        vec![n_dofs],
        LocationTag::new("Dof"),
        ctx.case.mesh.units_tag.clone(),
        reactions_vec,
    )?;

    Ok(PyWhiteboxSubcaseResult {
        case: Arc::clone(&ctx.case),
        recovery: Arc::new(recovery),
        subcase_id: ctx.physical.subcase_id,
        units_tag: ctx.case.mesh.units_tag.clone(),
        coord_frame: "Global".to_string(),
        u_full_field,
        reactions_full_field,
        displacement_field,
        reaction_field,
        stress_gp_field,
        strain_gp_field,
        stress_elem_field,
        von_mises_elem_field,
        equilibrium,
        max_constraint_residual,
        backward_error,
        max_displacement,
        max_displacement_ext_node,
        max_von_mises,
        max_von_mises_ext_elem,
    })
}

// ============================================================================
// 5. `PythonBatchConstitutive` (§8.2 Tier-2 SoA Bucket Callback)
// ============================================================================

/// Rust `ConstitutiveModel` adapter invoking a vectorized Python callable ONCE per SoA bucket:
/// `fn(strains_2d_np, state_or_none) -> (stresses_2d_np, tangents_3d_or_none)`
/// (or a 3-tuple `(stresses_2d_np, tangents_3d_or_none, trial_state_or_none)`).
pub struct PythonBatchConstitutive {
    id: String,
    callable: Py<PyAny>,
    state_layout: MaterialStateLayout,
}

impl PythonBatchConstitutive {
    pub fn new(
        id: impl Into<String>,
        callable: Py<PyAny>,
        state_layout: MaterialStateLayout,
    ) -> Self {
        Self {
            id: id.into(),
            callable,
            state_layout,
        }
    }
}

fn extract_2d_f64_contiguous(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    expected_rows: usize,
    expected_cols: usize,
    label: &str,
) -> KernelResult<Vec<f64>> {
    let np = py
        .import("numpy")
        .map_err(|e| DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::INVALID_ARGUMENT, format!("{label}: failed to import numpy: {e}")))?;
    let contig = np
        .call_method1("ascontiguousarray", (obj, "float64"))
        .map_err(|e| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("{label}: failed to convert to float64 ndarray: {e}"),
            )
        })?;
    let arr: PyReadonlyArray2<'_, f64> = contig.extract().map_err(|e| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("{label}: expected 2D float64 array of shape ({expected_rows}, {expected_cols}): {e}"),
        )
    })?;
    let shape = arr.shape();
    if shape != [expected_rows, expected_cols] {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "{label}: shape mismatch, got {:?}, expected [{expected_rows}, {expected_cols}]",
                shape
            ),
        ));
    }
    let slice = arr.as_slice().map_err(|e| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("{label}: non-contiguous array: {e}"),
        )
    })?;
    if let Some((idx, &v)) = slice.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("{label}: non-finite value {v} at flat index {idx}"),
        ));
    }
    Ok(slice.to_vec())
}

fn extract_3d_f64_contiguous(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    d0: usize,
    d1: usize,
    d2: usize,
    label: &str,
) -> KernelResult<Vec<f64>> {
    let np = py
        .import("numpy")
        .map_err(|e| DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::INVALID_ARGUMENT, format!("{label}: failed to import numpy: {e}")))?;
    let contig = np
        .call_method1("ascontiguousarray", (obj, "float64"))
        .map_err(|e| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("{label}: failed to convert to float64 ndarray: {e}"),
            )
        })?;
    let arr: PyReadonlyArray3<'_, f64> = contig.extract().map_err(|e| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("{label}: expected 3D float64 array of shape ({d0}, {d1}, {d2}): {e}"),
        )
    })?;
    let shape = arr.shape();
    if shape != [d0, d1, d2] {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("{label}: shape mismatch, got {:?}, expected [{d0}, {d1}, {d2}]", shape),
        ));
    }
    let slice = arr.as_slice().map_err(|e| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("{label}: non-contiguous array: {e}"),
        )
    })?;
    if let Some((idx, &v)) = slice.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("{label}: non-finite value {v} at flat index {idx}"),
        ));
    }
    Ok(slice.to_vec())
}

impl ConstitutiveModel for PythonBatchConstitutive {
    fn id(&self) -> &str {
        &self.id
    }

    fn state_layout(&self) -> MaterialStateLayout {
        self.state_layout.clone()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        let n = input.strains.len();
        if output.stresses.len() != n {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "PythonBatchConstitutive '{}': stresses len {} != strains len {}",
                    self.id,
                    output.stresses.len(),
                    n
                ),
            ));
        }
        if let Some(t) = output.tangents.as_deref() {
            if t.len() != n {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "PythonBatchConstitutive '{}': tangents len {} != strains len {}",
                        self.id,
                        t.len(),
                        n
                    ),
                ));
            }
        }
        if n == 0 {
            return Ok(());
        }

        let num_vars = self.state_layout.num_vars();

        // Pack the entire SoA bucket ONCE and make EXACTLY ONE Python call!
        Python::attach(|py| -> KernelResult<()> {
            let mut flat_strains = Vec::with_capacity(n * 6);
            for eps in input.strains {
                flat_strains.extend_from_slice(&eps.0);
            }
            let strains_arr = PyArray1::from_vec(py, flat_strains)
                .reshape(Ix2(n, 6))
                .map_err(|e| {
                    DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Failed to reshape strains to ({n}, 6): {e}"),
                    )
                })?;
            strains_arr.readwrite().make_nonwriteable();

            let state_arg: Py<PyAny> = match (input.committed_state, num_vars > 0) {
                (Some(st), true) => {
                    if st.len() != num_vars * n {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::INVALID_ARGUMENT,
                            format!(
                                "committed_state length {} != num_vars ({}) * n ({})",
                                st.len(),
                                num_vars,
                                n
                            ),
                        ));
                    }
                    let st_arr = PyArray1::from_slice(py, st)
                        .reshape(Ix2(num_vars, n))
                        .map_err(|e| {
                            DiagnosticError::new(
                                ErrorDomain::PLUGIN,
                                ErrorCode::INVALID_ARGUMENT,
                                format!("Failed to reshape committed_state to ({num_vars}, {n}): {e}"),
                            )
                        })?;
                    st_arr.readwrite().make_nonwriteable();
                    st_arr.into_any().unbind()
                }
                _ => py.None(),
            };

            let ret = self
                .callable
                .bind(py)
                .call1((strains_arr, state_arg))
                .map_err(|e| {
                    DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::INVALID_ARGUMENT,
                        format!("PythonBatchConstitutive '{}' callback raised: {e}", self.id),
                    )
                })?;

            let tup = ret.cast::<PyTuple>().map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "PythonBatchConstitutive '{}' must return (stresses_2d, tangents_3d_or_none[, trial_state]) tuple",
                        self.id
                    ),
                )
            })?;
            if tup.len() != 2 && tup.len() != 3 {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "PythonBatchConstitutive '{}' returned {}-tuple; expected 2-tuple or 3-tuple",
                        self.id,
                        tup.len()
                    ),
                ));
            }

            let stresses_obj = tup.get_item(0).map_err(|e| {
                DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::INVALID_ARGUMENT, e.to_string())
            })?;
            let stresses_flat =
                extract_2d_f64_contiguous(py, &stresses_obj, n, 6, "constitutive stresses")?;
            for i in 0..n {
                let base = i * 6;
                output.stresses[i] = Stress([
                    stresses_flat[base],
                    stresses_flat[base + 1],
                    stresses_flat[base + 2],
                    stresses_flat[base + 3],
                    stresses_flat[base + 4],
                    stresses_flat[base + 5],
                ]);
            }

            if let Some(tangents_out) = output.tangents.as_deref_mut() {
                let tangents_obj = tup.get_item(1).map_err(|e| {
                    DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::INVALID_ARGUMENT,
                        e.to_string(),
                    )
                })?;
                if tangents_obj.is_none() {
                    return Err(DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::INVALID_ARGUMENT,
                        format!(
                            "PythonBatchConstitutive '{}' returned None for tangents when tangents were requested",
                            self.id
                        ),
                    ));
                }
                let tangents_flat = extract_3d_f64_contiguous(
                    py,
                    &tangents_obj,
                    n,
                    6,
                    6,
                    "constitutive tangents",
                )?;
                for i in 0..n {
                    let base = i * 36;
                    tangents_out[i].copy_from_slice(&tangents_flat[base..base + 36]);
                }
            }

            if tup.len() == 3 {
                if let Some(trial_out) = output.trial_state.as_deref_mut() {
                    let ts_obj = tup.get_item(2).map_err(|e| {
                        DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::INVALID_ARGUMENT,
                            e.to_string(),
                        )
                    })?;
                    if !ts_obj.is_none() {
                        let ts_flat = extract_2d_f64_contiguous(
                            py,
                            &ts_obj,
                            num_vars,
                            n,
                            "constitutive trial_state",
                        )?;
                        if trial_out.len() != ts_flat.len() {
                            return Err(DiagnosticError::new(
                                ErrorDomain::PLUGIN,
                                ErrorCode::INVALID_ARGUMENT,
                                format!(
                                    "trial_state length {} != expected {}",
                                    ts_flat.len(),
                                    trial_out.len()
                                ),
                            ));
                        }
                        trial_out.copy_from_slice(&ts_flat);
                    }
                }
            }

            Ok(())
        })
    }
}

/// Python-visible wrapper around `PythonBatchConstitutive` for reusable Tier-2 batch material hooks.
#[pyclass(name = "PythonBatchConstitutive")]
pub struct PyPythonBatchConstitutive {
    inner: Arc<PythonBatchConstitutive>,
}

impl PyPythonBatchConstitutive {
    pub(crate) fn model_arc(&self) -> Arc<dyn ConstitutiveModel> {
        self.inner.clone()
    }
}

#[pymethods]
impl PyPythonBatchConstitutive {
    #[new]
    #[pyo3(signature = (callable, id="python.batch_constitutive", state_vars=None))]
    fn new(callable: Py<PyAny>, id: &str, state_vars: Option<Vec<String>>) -> Self {
        let layout = MaterialStateLayout {
            var_names: state_vars.unwrap_or_default(),
        };
        Self {
            inner: Arc::new(PythonBatchConstitutive::new(id, callable, layout)),
        }
    }

    #[getter]
    fn id(&self) -> String {
        self.inner.id().to_string()
    }

    #[getter]
    fn state_vars(&self) -> Vec<String> {
        self.inner.state_layout().var_names
    }

    /// Evaluates a batch of `(N, 6)` engineering strains through Rust's `dyn ConstitutiveModel`
    /// interface (releasing the GIL before Rust dispatches back into Python once for the bucket).
    #[pyo3(signature = (strains, mode="solid_3d", compute_tangents=true, state=None))]
    fn evaluate_batch(
        &self,
        py: Python<'_>,
        strains: &Bound<'_, PyAny>,
        mode: &str,
        compute_tangents: bool,
        state: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        run_constitutive_batch_via_trait(
            py,
            Arc::clone(&self.inner) as Arc<dyn ConstitutiveModel>,
            strains,
            mode,
            compute_tangents,
            state,
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "PythonBatchConstitutive(id={:?}, state_vars={:?})",
            self.id(),
            self.state_vars()
        )
    }
}

fn parse_analysis_mode(mode: &str) -> PyResult<AnalysisMode> {
    let lower = mode.trim().to_ascii_lowercase();
    if lower == "solid_3d" || lower == "3d" {
        Ok(AnalysisMode::Solid3D)
    } else if lower == "plane_strain" {
        Ok(AnalysisMode::PlaneStrain)
    } else if lower == "plane_stress" {
        Ok(AnalysisMode::PlaneStress { thickness: 1.0 })
    } else if let Some(rest) = lower.strip_prefix("plane_stress:") {
        let t: f64 = rest.trim().parse().map_err(|_| {
            PyValueError::new_err(format!("Invalid plane_stress thickness in '{mode}'"))
        })?;
        Ok(AnalysisMode::PlaneStress { thickness: t })
    } else {
        Err(PyValueError::new_err(format!(
            "Unknown analysis mode '{mode}' (expected 'solid_3d', 'plane_strain', or 'plane_stress')"
        )))
    }
}

fn run_constitutive_batch_via_trait(
    py: Python<'_>,
    model: Arc<dyn ConstitutiveModel>,
    strains_obj: &Bound<'_, PyAny>,
    mode: &str,
    compute_tangents: bool,
    state_obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let analysis_mode = parse_analysis_mode(mode)?;

    let np = py.import("numpy")?;
    let contig = np.call_method1("ascontiguousarray", (strains_obj, "float64"))?;
    let arr: PyReadonlyArray2<'_, f64> = contig.extract().map_err(|e| {
        PyValueError::new_err(format!("strains must be a 2D float64 array of shape (N, 6): {e}"))
    })?;
    let shape = arr.shape();
    if shape.len() != 2 || shape[1] != 6 {
        return Err(PyValueError::new_err(format!(
            "strains must have shape (N, 6), got {:?}",
            shape
        )));
    }
    let n = shape[0];
    let slice = arr.as_slice()?;
    let mut strain_vec = Vec::with_capacity(n);
    for i in 0..n {
        let b = i * 6;
        strain_vec.push(EngineeringStrain([
            slice[b],
            slice[b + 1],
            slice[b + 2],
            slice[b + 3],
            slice[b + 4],
            slice[b + 5],
        ]));
    }

    let num_vars = model.state_layout().num_vars();
    let committed_state_vec: Option<Vec<f64>> = match state_obj {
        Some(obj) if !obj.is_none() => {
            let (flat, _) = extract_f64_values_and_shape(obj)?;
            Some(flat)
        }
        _ => None,
    };

    // Release the GIL first to exercise the true Rust-calls-Python Tier-2 contract:
    // Rust holds no GIL, invokes `dyn ConstitutiveModel::evaluate_batch`, and
    // `PythonBatchConstitutive` acquires the GIL ONCE for the entire SoA bucket!
    let (stresses, tangents_opt, trial_opt) = py
        .detach(move || -> KernelResult<(Vec<Stress>, Option<Vec<[f64; 36]>>, Option<Vec<f64>>)> {
            let mut stresses = vec![Stress::ZERO; n];
            let mut tangents = if compute_tangents {
                Some(vec![[0.0_f64; 36]; n])
            } else {
                None
            };
            let mut trial_state = if num_vars > 0 && committed_state_vec.is_some() {
                Some(vec![0.0_f64; num_vars * n])
            } else {
                None
            };
            let input = ConstitutiveBatchInput {
                mode: analysis_mode,
                strains: &strain_vec,
                committed_state: committed_state_vec.as_deref(),
            };
            let mut output = ConstitutiveBatchOutput {
                stresses: &mut stresses,
                tangents: tangents.as_deref_mut(),
                trial_state: trial_state.as_deref_mut(),
            };
            model.evaluate_batch(&input, &mut output)?;
            Ok((stresses, tangents, trial_state))
        })
        .map_err(diag_to_pyerr)?;

    let mut stress_flat = Vec::with_capacity(n * 6);
    for s in &stresses {
        stress_flat.extend_from_slice(&s.0);
    }
    let stress_arr: Bound<'_, PyArray2<f64>> =
        PyArray1::from_vec(py, stress_flat).reshape(Ix2(n, 6))?;

    let tangent_py: Py<PyAny> = match tangents_opt {
        Some(t_vec) => {
            let mut t_flat = Vec::with_capacity(n * 36);
            for t in &t_vec {
                t_flat.extend_from_slice(t);
            }
            let t_arr: Bound<'_, PyArray3<f64>> =
                PyArray1::from_vec(py, t_flat).reshape(Ix3(n, 6, 6))?;
            t_arr.into_any().unbind()
        }
        None => py.None(),
    };

    if let Some(ts_flat) = trial_opt {
        let ts_arr: Bound<'_, PyArray2<f64>> =
            PyArray1::from_vec(py, ts_flat).reshape(Ix2(num_vars, n))?;
        Ok((stress_arr, tangent_py, ts_arr).into_pyobject(py)?.into_any().unbind())
    } else {
        Ok((stress_arr, tangent_py).into_pyobject(py)?.into_any().unbind())
    }
}

/// Direct Rust-calls-Python Tier-2 batch constitutive entrypoint (§8.2):
/// constructs a `PythonBatchConstitutive` implementing `continuum::ConstitutiveModel`,
/// releases the GIL, and invokes `dyn ConstitutiveModel::evaluate_batch` over the full
/// `(N, 6)` SoA strain bucket in a **single** Python callback invocation.
#[pyfunction]
#[pyo3(signature = (
    callable,
    strains,
    mode="solid_3d",
    compute_tangents=true,
    state=None,
    state_vars=None,
    model_id="python.batch_constitutive"
))]
#[allow(clippy::too_many_arguments)]
pub fn eval_constitutive_batch_with_python(
    py: Python<'_>,
    callable: Py<PyAny>,
    strains: &Bound<'_, PyAny>,
    mode: &str,
    compute_tangents: bool,
    state: Option<&Bound<'_, PyAny>>,
    state_vars: Option<Vec<String>>,
    model_id: &str,
) -> PyResult<Py<PyAny>> {
    let layout = MaterialStateLayout {
        var_names: state_vars.unwrap_or_default(),
    };
    let model = Arc::new(PythonBatchConstitutive::new(model_id, callable, layout))
        as Arc<dyn ConstitutiveModel>;
    run_constitutive_batch_via_trait(py, model, strains, mode, compute_tangents, state)
}

/// Profiles a bare `CscMatrix` in $O(\text{nnz})$ and returns a catalog-aware ranked `SolverPlan`
/// dict (`profile`, `primary`, `fallbacks`, `rationale`, `warnings`) releasing the GIL.
#[pyfunction]
#[pyo3(signature = (
    matrix,
    expected_rhs_count=1,
    tol=1e-10,
    max_iters=2000,
    restart=50,
    memory_budget_bytes=None,
    allow_ooc=false,
    deterministic=false,
    threads=1,
    prefer_iterative=false
))]
#[allow(clippy::too_many_arguments)]
pub fn select_solver(
    py: Python<'_>,
    matrix: &PyCscMatrix,
    expected_rhs_count: usize,
    tol: f64,
    max_iters: usize,
    restart: usize,
    memory_budget_bytes: Option<usize>,
    allow_ooc: bool,
    deterministic: bool,
    threads: usize,
    prefer_iterative: bool,
) -> PyResult<Py<PyAny>> {
    let hints = plugin_solvers::SelectionHints {
        expected_rhs_count: expected_rhs_count.max(1),
        tol,
        max_iters: max_iters.max(1),
        restart: restart.max(1),
        memory_budget_bytes,
        allow_ooc,
        deterministic,
        thread_budget: threads.max(1),
        prefer_iterative,
        ooc_scratch_dir: None,
        ..plugin_solvers::SelectionHints::default()
    };
    let mat = Arc::clone(&matrix.inner);
    let plan = py
        .detach(|| plugin_solvers::select_solver_for_matrix(&mat, &hints))
        .map_err(diag_to_pyerr)?;
    serialize_to_py(py, &plan)
}

/// Solves a bare `(CscMatrix, rhs)` linear system via `solver.auto` (matrix profiling + ranked
/// routing + verified automatic fallback), releasing the GIL. Returns `(solution_field_buffer, report_dict)`.
#[pyfunction]
#[pyo3(signature = (
    matrix,
    rhs,
    expected_rhs_count=1,
    tol=1e-10,
    max_iters=2000,
    restart=50,
    memory_budget_bytes=None,
    allow_ooc=false,
    deterministic=false,
    threads=1,
    prefer_iterative=false
))]
#[allow(clippy::too_many_arguments)]
pub fn auto_solve(
    py: Python<'_>,
    matrix: &PyCscMatrix,
    rhs: &Bound<'_, PyAny>,
    expected_rhs_count: usize,
    tol: f64,
    max_iters: usize,
    restart: usize,
    memory_budget_bytes: Option<usize>,
    allow_ooc: bool,
    deterministic: bool,
    threads: usize,
    prefer_iterative: bool,
) -> PyResult<(PyFieldBuffer, Py<PyAny>)> {
    let (rhs_vec, _) = extract_f64_values_and_shape(rhs)?;
    let n = matrix.inner.nrows();
    if rhs_vec.len() != n {
        return Err(PyValueError::new_err(format!(
            "RHS length {} != matrix dimension {n}",
            rhs_vec.len()
        )));
    }
    let hints = plugin_solvers::SelectionHints {
        expected_rhs_count: expected_rhs_count.max(1),
        tol,
        max_iters: max_iters.max(1),
        restart: restart.max(1),
        memory_budget_bytes,
        allow_ooc,
        deterministic,
        thread_budget: threads.max(1),
        prefer_iterative,
        ooc_scratch_dir: None,
        ..plugin_solvers::SelectionHints::default()
    };
    let mat = Arc::clone(&matrix.inner);
    let mut u = vec![0.0_f64; n];
    let report = py
        .detach(|| plugin_solvers::auto_solve_csc(&mat, &rhs_vec, &mut u, &hints))
        .map_err(diag_to_pyerr)?;
    let sol_buf = FieldBuffer::new_f64(
        "auto_solution",
        vec![n],
        LocationTag::new("Dof"),
        None,
        u,
    )
    .map_err(diag_to_pyerr)?;
    let rep_py = serialize_to_py(py, &report)?;
    Ok((PyFieldBuffer::from_kernel(sol_buf), rep_py))
}

fn scale_csc_matrix(mat: &CscMatrix, alpha: f64) -> PyResult<PyCscMatrix> {
    if !alpha.is_finite() {
        return Err(PyValueError::new_err("CscMatrix scalar multiplier must be finite"));
    }
    let vals: Vec<f64> = mat.values().iter().map(|&v| v * alpha).collect();
    let scaled = CscMatrix::try_new(
        mat.nrows(),
        mat.ncols(),
        mat.storage(),
        kernel::data_plane::DeviceKind::Cpu,
        mat.col_ptrs().to_vec(),
        mat.row_indices().to_vec(),
        vals,
    )
    .map_err(diag_to_pyerr)?;
    Ok(PyCscMatrix::from_arc(Arc::new(scaled), None, None))
}

fn add_csc_matrices(a: &CscMatrix, b: &CscMatrix, beta: f64) -> PyResult<PyCscMatrix> {
    if a.nrows() != b.nrows() || a.ncols() != b.ncols() {
        return Err(PyValueError::new_err(format!(
            "CscMatrix shape mismatch: ({}, {}) vs ({}, {})",
            a.nrows(),
            a.ncols(),
            b.nrows(),
            b.ncols()
        )));
    }
    let (nrows, ncols) = (a.nrows(), a.ncols());
    let target_storage = if a.storage() == b.storage() {
        a.storage()
    } else {
        MatrixStorage::General
    };
    let a_gen;
    let a_ref = if target_storage == MatrixStorage::General && a.storage() != MatrixStorage::General {
        a_gen = a.expand_to_general().map_err(diag_to_pyerr)?;
        &a_gen
    } else {
        a
    };
    let b_gen;
    let b_ref = if target_storage == MatrixStorage::General && b.storage() != MatrixStorage::General {
        b_gen = b.expand_to_general().map_err(diag_to_pyerr)?;
        &b_gen
    } else {
        b
    };

    let mut col_ptrs = Vec::with_capacity(ncols + 1);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs.push(0usize);
    let mut col_map: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
    for col in 0..ncols {
        col_map.clear();
        for idx in a_ref.col_ptrs()[col]..a_ref.col_ptrs()[col + 1] {
            *col_map.entry(a_ref.row_indices()[idx]).or_insert(0.0) += a_ref.values()[idx];
        }
        for idx in b_ref.col_ptrs()[col]..b_ref.col_ptrs()[col + 1] {
            *col_map.entry(b_ref.row_indices()[idx]).or_insert(0.0) += beta * b_ref.values()[idx];
        }
        for (r, v) in &col_map {
            row_indices.push(*r);
            values.push(*v);
        }
        col_ptrs.push(row_indices.len());
    }
    let summed = CscMatrix::try_new(
        nrows,
        ncols,
        target_storage,
        kernel::data_plane::DeviceKind::Cpu,
        col_ptrs,
        row_indices,
        values,
    )
    .map_err(diag_to_pyerr)?;
    Ok(PyCscMatrix::from_arc(Arc::new(summed), None, None))
}
