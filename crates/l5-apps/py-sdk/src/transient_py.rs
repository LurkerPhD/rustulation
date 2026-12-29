//! PyO3 result wrappers for `SOL 109` (Direct Transient Response) and `SOL 112`
//! (Modal Transient Response).

use std::collections::BTreeMap;
use std::sync::Arc;

use control::{
    Sol109RunResult, Sol112RunResult, TransientStepPoint, TransientSubcaseResult,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::field_buffer::PyFieldBuffer;

/// Full-space transient physical response at a single recorded time step.
#[pyclass(name = "TransientStepPoint")]
#[derive(Clone)]
pub struct PyTransientStepPoint {
    pub(crate) inner: TransientStepPoint,
}

#[pymethods]
impl PyTransientStepPoint {
    #[getter]
    fn step(&self) -> usize {
        self.inner.step
    }

    #[getter]
    fn time(&self) -> f64 {
        self.inner.time
    }

    #[getter]
    fn max_displacement(&self) -> f64 {
        self.inner.max_displacement
    }

    #[getter]
    fn max_displacement_ext_node(&self) -> Option<i64> {
        self.inner.max_displacement_ext_node
    }

    #[getter]
    fn kinetic_energy(&self) -> f64 {
        self.inner.kinetic_energy
    }

    #[getter]
    fn potential_energy(&self) -> f64 {
        self.inner.potential_energy
    }

    fn u_full(&self) -> Vec<f64> {
        self.inner.u_full.to_vec()
    }

    fn v_full(&self) -> Vec<f64> {
        self.inner.v_full.to_vec()
    }

    fn a_full(&self) -> Vec<f64> {
        self.inner.a_full.to_vec()
    }

    /// Zero-copy read-only nodal translational displacement `FieldBuffer` `[num_nodes, 3]`.
    fn displacement(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.inner.displacement_field.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "TransientStepPoint(step={}, t={:.6e}, max|u|={:.6e})",
            self.inner.step, self.inner.time, self.inner.max_displacement
        )
    }
}

/// Solved transient time-history result for a single `SOL 109` or `SOL 112` subcase.
#[pyclass(name = "TransientSubcaseResult")]
#[derive(Clone)]
pub struct PyTransientSubcaseResult {
    pub(crate) inner: Arc<TransientSubcaseResult>,
}

#[pymethods]
impl PyTransientSubcaseResult {
    #[getter]
    fn subcase_id(&self) -> u32 {
        self.inner.subcase_id
    }

    #[getter]
    fn method(&self) -> String {
        self.inner.method.clone()
    }

    #[getter]
    fn coupled_mass(&self) -> bool {
        self.inner.coupled_mass
    }

    #[getter]
    fn num_modes_used(&self) -> Option<usize> {
        self.inner.num_modes_used
    }

    #[getter]
    fn num_steps(&self) -> usize {
        self.inner.steps.len()
    }

    #[getter]
    fn total_steps_executed(&self) -> usize {
        self.inner.total_steps_executed
    }

    #[getter]
    fn factorizations(&self) -> usize {
        self.inner.factorizations
    }

    #[getter]
    fn peak_displacement(&self) -> f64 {
        self.inner.peak_displacement
    }

    #[getter]
    fn peak_time(&self) -> f64 {
        self.inner.peak_time
    }

    #[getter]
    fn peak_displacement_ext_node(&self) -> Option<i64> {
        self.inner.peak_displacement_ext_node
    }

    fn times(&self) -> Vec<f64> {
        self.inner.times()
    }

    fn modal_frequencies_hz(&self) -> Vec<f64> {
        self.inner.modal_frequencies_hz.clone()
    }

    fn steps(&self) -> Vec<PyTransientStepPoint> {
        self.inner
            .steps
            .iter()
            .cloned()
            .map(|inner| PyTransientStepPoint { inner })
            .collect()
    }

    fn step(&self, index: usize) -> PyResult<PyTransientStepPoint> {
        let pt = self.inner.steps.get(index).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Step index {index} out of range 0..{}",
                self.inner.steps.len()
            ))
        })?;
        Ok(PyTransientStepPoint { inner: pt.clone() })
    }

    fn __repr__(&self) -> String {
        format!(
            "TransientSubcaseResult(subcase_id={}, method='{}', steps={}, peak|u|={:.6e} @ t={:.4e})",
            self.inner.subcase_id,
            self.inner.method,
            self.inner.total_steps_executed,
            self.inner.peak_displacement,
            self.inner.peak_time
        )
    }
}

/// Aggregated result returned by `Session.solve_sol109(...)` or `run_sol_109(...)`.
#[pyclass(name = "Sol109Result")]
#[derive(Clone)]
pub struct PySol109Result {
    pub(crate) inner: Arc<Sol109RunResult>,
}

#[pymethods]
impl PySol109Result {
    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    #[getter]
    fn subcase_ids(&self) -> Vec<u32> {
        self.inner.subcases.keys().copied().collect()
    }

    fn subcase(&self, subcase_id: u32) -> PyResult<PyTransientSubcaseResult> {
        let sc = self.inner.subcases.get(&subcase_id).ok_or_else(|| {
            PyValueError::new_err(format!("Subcase {subcase_id} not found in Sol109Result"))
        })?;
        Ok(PyTransientSubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn first_subcase(&self) -> PyResult<PyTransientSubcaseResult> {
        let sc = self
            .inner
            .first_subcase()
            .ok_or_else(|| PyValueError::new_err("Sol109Result contains no subcases"))?;
        Ok(PyTransientSubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn subcases(&self) -> BTreeMap<u32, PyTransientSubcaseResult> {
        self.inner
            .subcases
            .iter()
            .map(|(&k, v)| {
                (
                    k,
                    PyTransientSubcaseResult {
                        inner: Arc::new(v.clone()),
                    },
                )
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol109Result(subcases={}, elapsed_ms={:.2})",
            self.inner.subcases.len(),
            self.inner.elapsed_ms
        )
    }
}

/// Aggregated result returned by `Session.solve_sol112(...)` or `run_sol_112(...)`.
#[pyclass(name = "Sol112Result")]
#[derive(Clone)]
pub struct PySol112Result {
    pub(crate) inner: Arc<Sol112RunResult>,
}

#[pymethods]
impl PySol112Result {
    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    #[getter]
    fn subcase_ids(&self) -> Vec<u32> {
        self.inner.subcases.keys().copied().collect()
    }

    fn subcase(&self, subcase_id: u32) -> PyResult<PyTransientSubcaseResult> {
        let sc = self.inner.subcases.get(&subcase_id).ok_or_else(|| {
            PyValueError::new_err(format!("Subcase {subcase_id} not found in Sol112Result"))
        })?;
        Ok(PyTransientSubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn first_subcase(&self) -> PyResult<PyTransientSubcaseResult> {
        let sc = self
            .inner
            .first_subcase()
            .ok_or_else(|| PyValueError::new_err("Sol112Result contains no subcases"))?;
        Ok(PyTransientSubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn subcases(&self) -> BTreeMap<u32, PyTransientSubcaseResult> {
        self.inner
            .subcases
            .iter()
            .map(|(&k, v)| {
                (
                    k,
                    PyTransientSubcaseResult {
                        inner: Arc::new(v.clone()),
                    },
                )
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol112Result(subcases={}, elapsed_ms={:.2})",
            self.inner.subcases.len(),
            self.inner.elapsed_ms
        )
    }
}
