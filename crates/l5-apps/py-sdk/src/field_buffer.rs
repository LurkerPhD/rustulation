//! Zero-copy read-only NumPy view and controlled Copy-on-Write (CoW) `PyFieldBuffer` (§3.2, §6.1).
//!
//! Per verified `pyo3 0.30.1` + `numpy 0.30.0` behavior:
//! `PyArray1::borrow_from_array(&ArrayView1::from(slice), owner.into_any())` creates a writeable
//! NumPy array by default; we IMMEDIATELY call `arr.readwrite().make_nonwriteable()` so Python
//! sees `WRITEABLE=False` and `OWNDATA=False` (preventing both `arr[0] = ...` and
//! `arr.flags.writeable = True`), while sharing the exact `Arc<[f64]>` backing address with zero
//! copy and keeping the `Arc` alive for the full lifetime of any NumPy view.

use std::sync::Arc;

use control::SubcaseSolveConfig;
use kernel::data_plane::{FieldBuffer, LocationTag};
use numpy::ndarray::{ArrayView1, ArrayViewD, IxDyn};
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::{diag_to_pyerr, serialize_to_py};

/// Opaque Python owner object keeping an `Arc<[f64]>` alive as the `base` of zero-copy NumPy views.
#[pyclass]
struct ArcF64Owner {
    _arc: Arc<[f64]>,
}

/// Zero-copy read-only self-describing numeric field buffer with controlled CoW updates.
#[pyclass(name = "FieldBuffer")]
#[derive(Clone)]
pub struct PyFieldBuffer {
    pub(crate) inner: FieldBuffer,
    pub(crate) attempt_id: Option<u64>,
    pub(crate) effective_config: Option<SubcaseSolveConfig>,
    pub(crate) whitebox_meta: Option<Arc<crate::whitebox::WhiteboxSolutionMeta>>,
}

impl PyFieldBuffer {
    pub fn from_kernel(inner: FieldBuffer) -> Self {
        Self {
            inner,
            attempt_id: None,
            effective_config: None,
            whitebox_meta: None,
        }
    }

    pub fn from_kernel_with_provenance(
        inner: FieldBuffer,
        attempt_id: u64,
        effective_config: SubcaseSolveConfig,
    ) -> Self {
        Self {
            inner,
            attempt_id: Some(attempt_id),
            effective_config: Some(effective_config),
            whitebox_meta: None,
        }
    }

    pub(crate) fn from_kernel_with_whitebox_meta(
        inner: FieldBuffer,
        meta: Arc<crate::whitebox::WhiteboxSolutionMeta>,
    ) -> Self {
        Self {
            inner,
            attempt_id: None,
            effective_config: None,
            whitebox_meta: Some(meta),
        }
    }

    pub fn into_kernel(self) -> FieldBuffer {
        self.inner
    }

    pub fn kernel_ref(&self) -> &FieldBuffer {
        &self.inner
    }
}

#[pymethods]
impl PyFieldBuffer {
    /// Creates a new CPU `f64` `FieldBuffer` from a Python list or NumPy array.
    #[new]
    #[pyo3(signature = (name, values, shape=None, location="Node", units=None))]
    fn new(
        name: String,
        values: &Bound<'_, PyAny>,
        shape: Option<Vec<usize>>,
        location: &str,
        units: Option<String>,
    ) -> PyResult<Self> {
        let (flat, inferred_shape) = extract_f64_values_and_shape(values)?;
        let final_shape = shape.unwrap_or(inferred_shape);
        let buf = FieldBuffer::new_f64(
            name,
            final_shape,
            LocationTag::new(location),
            units,
            flat,
        )
        .map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: buf,
            attempt_id: None,
            effective_config: None,
            whitebox_meta: None,
        })
    }

    /// Returns a **read-only zero-copy** `numpy.ndarray` view sharing the underlying Rust `Arc<[f64]>`.
    ///
    /// - Pointer matches `self.data_ptr()` (`arr.ctypes.data == buf.data_ptr()`).
    /// - `arr[0] = ...` raises `ValueError: assignment destination is read-only`.
    /// - `arr.flags.writeable = True` raises `ValueError` (`OWNDATA=False`).
    /// - The underlying `Arc<[f64]>` stays alive as long as the NumPy view exists, even after
    ///   `self` is dropped or CoW-updated.
    pub(crate) fn as_numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let arc = self.inner.as_f64_arc().map_err(diag_to_pyerr)?;
        let shape = self.inner.meta().shape.clone();
        let owner = Py::new(
            py,
            ArcF64Owner {
                _arc: Arc::clone(&arc),
            },
        )?;

        if shape.len() <= 1 {
            // SAFETY: `slice` points into `Arc<[f64]>` whose refcount is held alive by `owner`
            // attached as the NumPy array's base object. Immediately marked non-writeable below.
            let slice: &[f64] = &arc;
            let arr = unsafe {
                PyArray1::borrow_from_array(&ArrayView1::from(slice), owner.into_any().into_bound(py))
            };
            arr.readwrite().make_nonwriteable();
            Ok(arr.into_any().unbind())
        } else {
            let slice: &[f64] = &arc;
            let view = ArrayViewD::from_shape(IxDyn(&shape), slice).map_err(|e| {
                PyValueError::new_err(format!("Failed to form N-D array view for shape {shape:?}: {e}"))
            })?;
            // SAFETY: `view` borrows from `arc`, which is owned for the array's full lifetime by `owner`.
            // Immediately marked non-writeable below.
            let arr = unsafe {
                PyArrayDyn::borrow_from_array(&view, owner.into_any().into_bound(py))
            };
            arr.readwrite().make_nonwriteable();
            Ok(arr.into_any().unbind())
        }
    }

    /// Returns the raw memory address of the underlying `Arc<[f64]>` data buffer.
    fn data_ptr(&self) -> PyResult<usize> {
        let arc = self.inner.as_f64_arc().map_err(diag_to_pyerr)?;
        Ok(arc.as_ptr() as usize)
    }

    /// Returns the monotonic CoW buffer version counter.
    fn version(&self) -> u64 {
        self.inner.version().0
    }

    /// Returns the tensor shape of this buffer.
    fn shape(&self) -> Vec<usize> {
        self.inner.meta().shape.clone()
    }

    /// Returns the field name.
    #[getter]
    fn name(&self) -> String {
        self.inner.meta().name.clone()
    }

    /// Returns the location tag (e.g., `"Node"`, `"ElementCenter"`, `"GaussPoint"`).
    #[getter]
    fn location(&self) -> String {
        self.inner.meta().location.as_str().to_string()
    }

    /// Returns the optional units metadata string.
    #[getter]
    fn units(&self) -> Option<String> {
        self.inner.meta().units.clone()
    }

    /// Returns the monotonic SOL 101 solve `attempt_id` that produced this buffer, if known.
    #[getter]
    fn attempt_id(&self) -> Option<u64> {
        self.attempt_id
    }

    /// Returns the effective `SubcaseSolveConfig` dict that produced this buffer, if known.
    #[getter]
    fn effective_config(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.effective_config {
            Some(cfg) => serialize_to_py(py, cfg),
            None => Ok(py.None()),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Standard NumPy array protocol (`np.asarray(buf)`, `np.linalg.norm(buf)`, `plt.plot(buf)`).
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let arr = self.as_numpy(py)?;
        if dtype.is_none() && copy != Some(true) {
            return Ok(arr);
        }
        let np = py.import("numpy")?;
        let kwargs = pyo3::types::PyDict::new(py);
        if let Some(dt) = dtype {
            kwargs.set_item("dtype", dt)?;
        }
        if let Some(c) = copy {
            kwargs.set_item("copy", c)?;
        }
        Ok(np.call_method("array", (arr,), Some(&kwargs))?.unbind())
    }

    /// Concise PyTorch-style alias for `as_numpy()`.
    fn numpy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.as_numpy(py)
    }

    /// Euclidean L2 norm `||self||_2`.
    fn norm(&self) -> PyResult<f64> {
        let s = self.inner.as_f64_slice().map_err(diag_to_pyerr)?;
        Ok(s.iter().map(|&v| v * v).sum::<f64>().sqrt())
    }

    /// Maximum element value.
    fn max(&self) -> PyResult<f64> {
        let s = self.inner.as_f64_slice().map_err(diag_to_pyerr)?;
        Ok(s.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    }

    /// Minimum element value.
    fn min(&self) -> PyResult<f64> {
        let s = self.inner.as_f64_slice().map_err(diag_to_pyerr)?;
        Ok(s.iter().copied().fold(f64::INFINITY, f64::min))
    }

    /// Infinity norm `max_i |self[i]|`.
    fn abs_max(&self) -> PyResult<f64> {
        let s = self.inner.as_f64_slice().map_err(diag_to_pyerr)?;
        Ok(s.iter().map(|v| v.abs()).fold(0.0_f64, f64::max))
    }

    fn __getitem__(&self, py: Python<'_>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let arr = self.as_numpy(py)?;
        Ok(arr.bind(py).get_item(key)?.unbind())
    }

    fn __neg__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let arr = self.as_numpy(py)?;
        Ok(arr.bind(py).neg()?.unbind())
    }

    fn __add__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let arr = self.as_numpy(py)?;
        Ok(arr.bind(py).add(other)?.unbind())
    }

    fn __radd__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let arr = self.as_numpy(py)?;
        Ok(other.add(arr.bind(py))?.unbind())
    }

    fn __sub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let arr = self.as_numpy(py)?;
        Ok(arr.bind(py).sub(other)?.unbind())
    }

    fn __rsub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let arr = self.as_numpy(py)?;
        Ok(other.sub(arr.bind(py))?.unbind())
    }

    fn __mul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let arr = self.as_numpy(py)?;
        Ok(arr.bind(py).mul(other)?.unbind())
    }

    fn __rmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let arr = self.as_numpy(py)?;
        Ok(other.mul(arr.bind(py))?.unbind())
    }

    fn __truediv__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let arr = self.as_numpy(py)?;
        Ok(arr.bind(py).div(other)?.unbind())
    }

    fn __repr__(&self) -> String {
        format!(
            "FieldBuffer(name={:?}, shape={:?}, location={:?}, version={})",
            self.inner.meta().name,
            self.inner.meta().shape,
            self.inner.meta().location.as_str(),
            self.inner.version().0
        )
    }

    /// Controlled Copy-on-Write (CoW) update: returns a **new** `FieldBuffer` with bumped
    /// `version() == self.version() + 1` backed by a fresh `Arc<[f64]>`, leaving all existing
    /// NumPy views on `self` completely intact on the original `Arc`.
    fn with_updated_values(&self, values: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (flat, _) = extract_f64_values_and_shape(values)?;
        let expected = self.inner.len();
        if flat.len() != expected {
            return Err(PyValueError::new_err(format!(
                "with_updated_values length mismatch: got {} elements, expected {} for shape {:?}",
                flat.len(),
                expected,
                self.inner.meta().shape
            )));
        }
        let updated = self
            .inner
            .cow_update_f64(|dst| {
                dst.copy_from_slice(&flat);
            })
            .map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: updated,
            attempt_id: None,
            effective_config: None,
            whitebox_meta: None,
        })
    }
}

/// Extracts a flat `Vec<f64>` and inferred shape from either a NumPy array or a Python sequence.
pub fn extract_f64_values_and_shape(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<f64>, Vec<usize>)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArrayDyn<'_, f64>>() {
        let view = arr.as_array();
        let shape = view.shape().to_vec();
        let flat: Vec<f64> = view.iter().copied().collect();
        return Ok((flat, shape));
    }
    if let Ok(flat) = obj.extract::<Vec<f64>>() {
        let len = flat.len();
        return Ok((flat, vec![len]));
    }
    // Fallback for nested Python lists or integer-typed NumPy arrays via `numpy.asarray(..., dtype=float64)`.
    let py = obj.py();
    let np = py.import("numpy")?;
    let as_f64 = np.call_method1("asarray", (obj, "float64"))?;
    let arr: PyReadonlyArrayDyn<'_, f64> = as_f64.extract()?;
    let view = arr.as_array();
    let shape = view.shape().to_vec();
    let flat: Vec<f64> = view.iter().copied().collect();
    Ok((flat, shape))
}
