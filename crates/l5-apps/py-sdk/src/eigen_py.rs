//! PyO3 result wrappers for `SOL 103` (Normal Modes) and `SOL 105` (Linear Buckling).

use std::collections::BTreeMap;
use std::sync::Arc;

use control::{
    RecoveredEigenMode, Sol103RunResult, Sol103SubcaseResult, Sol105RunResult,
    Sol105SubcaseResult,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::serialize_to_py;
use crate::field_buffer::PyFieldBuffer;
use crate::session::PySubcaseResult;

/// Single recovered eigenmode from `SOL 103` or `SOL 105`.
#[pyclass(name = "EigenMode")]
#[derive(Clone)]
pub struct PyEigenMode {
    pub(crate) inner: RecoveredEigenMode,
}

#[pymethods]
impl PyEigenMode {
    #[getter]
    fn mode_number(&self) -> usize {
        self.inner.mode_number
    }

    #[getter]
    fn eigenvalue(&self) -> f64 {
        self.inner.eigenvalue
    }

    #[getter]
    fn frequency_hz(&self) -> f64 {
        self.inner.frequency_hz
    }

    #[getter]
    fn generalized_mass(&self) -> f64 {
        self.inner.generalized_mass
    }

    #[getter]
    fn residual(&self) -> f64 {
        self.inner.residual
    }

    #[getter]
    fn backward_error(&self) -> f64 {
        self.inner.backward_error
    }

    /// Full physical-space eigenvector matching `DofLayout`.
    fn phi_full(&self) -> Vec<f64> {
        self.inner.phi_full.to_vec()
    }

    /// Zero-copy read-only nodal translational mode shape `FieldBuffer` of shape `[num_nodes, 3]`.
    fn mode_shape(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.inner.mode_shape_field.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "EigenMode(mode={}, eigenvalue={:.6e}, frequency_hz={:.6e}, residual={:.2e})",
            self.inner.mode_number,
            self.inner.eigenvalue,
            self.inner.frequency_hz,
            self.inner.residual
        )
    }
}

/// Solved `SOL 103` normal modes result for a single subcase.
#[pyclass(name = "Sol103SubcaseResult")]
#[derive(Clone)]
pub struct PySol103SubcaseResult {
    pub(crate) inner: Arc<Sol103SubcaseResult>,
}

#[pymethods]
impl PySol103SubcaseResult {
    #[getter]
    fn subcase_id(&self) -> u32 {
        self.inner.subcase_id
    }

    #[getter]
    fn coupled_mass(&self) -> bool {
        self.inner.coupled_mass
    }

    #[getter]
    fn num_modes(&self) -> usize {
        self.inner.modes.len()
    }

    #[getter]
    fn max_eigen_residual(&self) -> f64 {
        self.inner.max_eigen_residual
    }

    #[getter]
    fn max_orthogonality_error(&self) -> f64 {
        self.inner.eigen_stats.max_orthogonality_error
    }

    fn frequencies_hz(&self) -> Vec<f64> {
        self.inner.frequencies_hz()
    }

    fn eigenvalues(&self) -> Vec<f64> {
        self.inner.eigenvalues()
    }

    fn modes(&self) -> Vec<PyEigenMode> {
        self.inner
            .modes
            .iter()
            .cloned()
            .map(|inner| PyEigenMode { inner })
            .collect()
    }

    fn mode(&self, index_1based: usize) -> PyResult<PyEigenMode> {
        if index_1based == 0 || index_1based > self.inner.modes.len() {
            return Err(PyValueError::new_err(format!(
                "Mode index {index_1based} out of range 1..={}",
                self.inner.modes.len()
            )));
        }
        Ok(PyEigenMode {
            inner: self.inner.modes[index_1based - 1].clone(),
        })
    }

    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serialize_to_py(py, &self.inner.eigen_stats)
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol103SubcaseResult(subcase_id={}, num_modes={}, max_res={:.2e})",
            self.inner.subcase_id,
            self.inner.modes.len(),
            self.inner.max_eigen_residual
        )
    }
}

/// Aggregated result returned by `Session.solve_sol103(...)`.
#[pyclass(name = "Sol103Result")]
#[derive(Clone)]
pub struct PySol103Result {
    pub(crate) inner: Arc<Sol103RunResult>,
}

#[pymethods]
impl PySol103Result {
    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    #[getter]
    fn subcase_ids(&self) -> Vec<u32> {
        self.inner.subcases.keys().copied().collect()
    }

    fn subcase(&self, subcase_id: u32) -> PyResult<PySol103SubcaseResult> {
        let sc = self.inner.subcases.get(&subcase_id).ok_or_else(|| {
            PyValueError::new_err(format!("Subcase {subcase_id} not found in Sol103Result"))
        })?;
        Ok(PySol103SubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn first_subcase(&self) -> PyResult<PySol103SubcaseResult> {
        let sc = self
            .inner
            .first_subcase()
            .ok_or_else(|| PyValueError::new_err("Sol103Result contains no subcases"))?;
        Ok(PySol103SubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn subcases(&self) -> BTreeMap<u32, PySol103SubcaseResult> {
        self.inner
            .subcases
            .iter()
            .map(|(&id, sc)| {
                (
                    id,
                    PySol103SubcaseResult {
                        inner: Arc::new(sc.clone()),
                    },
                )
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol103Result(subcases={:?}, elapsed_ms={:.2})",
            self.subcase_ids(),
            self.inner.elapsed_ms
        )
    }
}

/// Solved `SOL 105` linear buckling result for a single subcase.
#[pyclass(name = "Sol105SubcaseResult")]
#[derive(Clone)]
pub struct PySol105SubcaseResult {
    pub(crate) inner: Arc<Sol105SubcaseResult>,
}

#[pymethods]
impl PySol105SubcaseResult {
    #[getter]
    fn subcase_id(&self) -> u32 {
        self.inner.subcase_id
    }

    #[getter]
    fn preload_subcase_id(&self) -> u32 {
        self.inner.preload_subcase_id
    }

    #[getter]
    fn num_modes(&self) -> usize {
        self.inner.modes.len()
    }

    #[getter]
    fn max_eigen_residual(&self) -> f64 {
        self.inner.max_eigen_residual
    }

    #[getter]
    fn max_orthogonality_error(&self) -> f64 {
        self.inner.eigen_stats.max_orthogonality_error
    }

    fn preload_result(&self) -> PySubcaseResult {
        PySubcaseResult {
            inner: Arc::new(self.inner.preload_result.clone()),
            include_smoothed: true,
        }
    }

    fn buckling_factors(&self) -> Vec<f64> {
        self.inner.buckling_factors()
    }

    fn modes(&self) -> Vec<PyEigenMode> {
        self.inner
            .modes
            .iter()
            .cloned()
            .map(|inner| PyEigenMode { inner })
            .collect()
    }

    fn mode(&self, index_1based: usize) -> PyResult<PyEigenMode> {
        if index_1based == 0 || index_1based > self.inner.modes.len() {
            return Err(PyValueError::new_err(format!(
                "Buckling mode index {index_1based} out of range 1..={}",
                self.inner.modes.len()
            )));
        }
        Ok(PyEigenMode {
            inner: self.inner.modes[index_1based - 1].clone(),
        })
    }

    fn stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serialize_to_py(py, &self.inner.eigen_stats)
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol105SubcaseResult(subcase_id={}, preload_subcase_id={}, num_modes={}, max_res={:.2e})",
            self.inner.subcase_id,
            self.inner.preload_subcase_id,
            self.inner.modes.len(),
            self.inner.max_eigen_residual
        )
    }
}

/// Aggregated result returned by `Session.solve_sol105(...)`.
#[pyclass(name = "Sol105Result")]
#[derive(Clone)]
pub struct PySol105Result {
    pub(crate) inner: Arc<Sol105RunResult>,
}

#[pymethods]
impl PySol105Result {
    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    #[getter]
    fn subcase_ids(&self) -> Vec<u32> {
        self.inner.subcases.keys().copied().collect()
    }

    fn subcase(&self, subcase_id: u32) -> PyResult<PySol105SubcaseResult> {
        let sc = self.inner.subcases.get(&subcase_id).ok_or_else(|| {
            PyValueError::new_err(format!("Subcase {subcase_id} not found in Sol105Result"))
        })?;
        Ok(PySol105SubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn first_subcase(&self) -> PyResult<PySol105SubcaseResult> {
        let sc = self
            .inner
            .first_subcase()
            .ok_or_else(|| PyValueError::new_err("Sol105Result contains no subcases"))?;
        Ok(PySol105SubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn subcases(&self) -> BTreeMap<u32, PySol105SubcaseResult> {
        self.inner
            .subcases
            .iter()
            .map(|(&id, sc)| {
                (
                    id,
                    PySol105SubcaseResult {
                        inner: Arc::new(sc.clone()),
                    },
                )
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol105Result(subcases={:?}, elapsed_ms={:.2})",
            self.subcase_ids(),
            self.inner.elapsed_ms
        )
    }
}
