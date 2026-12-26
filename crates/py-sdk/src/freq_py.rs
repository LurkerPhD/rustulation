//! PyO3 result wrappers for `SOL 108` (Direct Frequency Response) and `SOL 111`
//! (Modal Frequency Response).

use std::collections::BTreeMap;
use std::sync::Arc;

use control::{
    FreqResponsePoint, FreqResponseSubcaseResult, Sol108RunResult, Sol111RunResult,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::field_buffer::PyFieldBuffer;

/// Complex harmonic displacement response at a single excitation frequency `f` (Hz).
#[pyclass(name = "FreqResponsePoint")]
#[derive(Clone)]
pub struct PyFreqResponsePoint {
    pub(crate) inner: FreqResponsePoint,
}

#[pymethods]
impl PyFreqResponsePoint {
    #[getter]
    fn frequency_hz(&self) -> f64 {
        self.inner.frequency_hz
    }

    #[getter]
    fn omega_rad_s(&self) -> f64 {
        self.inner.omega_rad_s
    }

    #[getter]
    fn max_displacement_mag(&self) -> f64 {
        self.inner.max_displacement_mag
    }

    #[getter]
    fn max_displacement_ext_node(&self) -> Option<i64> {
        self.inner.max_displacement_ext_node
    }

    #[getter]
    fn backward_error(&self) -> f64 {
        self.inner.backward_error
    }

    /// Full physical-space real displacement vector matching `DofLayout`.
    fn u_re_full(&self) -> Vec<f64> {
        self.inner.u_re_full.to_vec()
    }

    /// Full physical-space imaginary displacement vector matching `DofLayout`.
    fn u_im_full(&self) -> Vec<f64> {
        self.inner.u_im_full.to_vec()
    }

    /// Zero-copy read-only real nodal translational displacement `FieldBuffer` `[num_nodes, 3]`.
    fn displacement_re(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.inner.displacement_re_field.clone())
    }

    /// Zero-copy read-only imaginary nodal translational displacement `FieldBuffer` `[num_nodes, 3]`.
    fn displacement_im(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.inner.displacement_im_field.clone())
    }

    /// Zero-copy read-only complex magnitude nodal displacement `FieldBuffer` `[num_nodes, 3]`.
    fn displacement_mag(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.inner.displacement_mag_field.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "FreqResponsePoint(f={:.6e} Hz, max|u|={:.6e}, berr={:.2e})",
            self.inner.frequency_hz, self.inner.max_displacement_mag, self.inner.backward_error
        )
    }
}

/// Solved frequency-response result for a single `SOL 108` or `SOL 111` subcase.
#[pyclass(name = "FreqResponseSubcaseResult")]
#[derive(Clone)]
pub struct PyFreqResponseSubcaseResult {
    pub(crate) inner: Arc<FreqResponseSubcaseResult>,
}

#[pymethods]
impl PyFreqResponseSubcaseResult {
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
    fn num_frequencies(&self) -> usize {
        self.inner.responses.len()
    }

    #[getter]
    fn max_backward_error(&self) -> f64 {
        self.inner.max_backward_error
    }

    #[getter]
    fn peak_displacement_mag(&self) -> f64 {
        self.inner.peak_displacement_mag
    }

    #[getter]
    fn peak_frequency_hz(&self) -> f64 {
        self.inner.peak_frequency_hz
    }

    fn frequencies_hz(&self) -> Vec<f64> {
        self.inner.frequencies_hz()
    }

    fn modal_frequencies_hz(&self) -> Vec<f64> {
        self.inner.modal_frequencies_hz.clone()
    }

    fn responses(&self) -> Vec<PyFreqResponsePoint> {
        self.inner
            .responses
            .iter()
            .cloned()
            .map(|inner| PyFreqResponsePoint { inner })
            .collect()
    }

    fn response(&self, index: usize) -> PyResult<PyFreqResponsePoint> {
        let pt = self.inner.responses.get(index).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Frequency index {index} out of range 0..{}",
                self.inner.responses.len()
            ))
        })?;
        Ok(PyFreqResponsePoint { inner: pt.clone() })
    }

    fn __repr__(&self) -> String {
        format!(
            "FreqResponseSubcaseResult(subcase_id={}, method='{}', num_freqs={}, peak|u|={:.6e} @ {:.4} Hz)",
            self.inner.subcase_id,
            self.inner.method,
            self.inner.responses.len(),
            self.inner.peak_displacement_mag,
            self.inner.peak_frequency_hz
        )
    }
}

/// Aggregated result returned by `Session.solve_sol108(...)` or `run_sol_108(...)`.
#[pyclass(name = "Sol108Result")]
#[derive(Clone)]
pub struct PySol108Result {
    pub(crate) inner: Arc<Sol108RunResult>,
}

#[pymethods]
impl PySol108Result {
    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    #[getter]
    fn subcase_ids(&self) -> Vec<u32> {
        self.inner.subcases.keys().copied().collect()
    }

    fn subcase(&self, subcase_id: u32) -> PyResult<PyFreqResponseSubcaseResult> {
        let sc = self.inner.subcases.get(&subcase_id).ok_or_else(|| {
            PyValueError::new_err(format!("Subcase {subcase_id} not found in Sol108Result"))
        })?;
        Ok(PyFreqResponseSubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn first_subcase(&self) -> PyResult<PyFreqResponseSubcaseResult> {
        let sc = self
            .inner
            .first_subcase()
            .ok_or_else(|| PyValueError::new_err("Sol108Result contains no subcases"))?;
        Ok(PyFreqResponseSubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn subcases(&self) -> BTreeMap<u32, PyFreqResponseSubcaseResult> {
        self.inner
            .subcases
            .iter()
            .map(|(&k, v)| {
                (
                    k,
                    PyFreqResponseSubcaseResult {
                        inner: Arc::new(v.clone()),
                    },
                )
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol108Result(subcases={}, elapsed_ms={:.2})",
            self.inner.subcases.len(),
            self.inner.elapsed_ms
        )
    }
}

/// Aggregated result returned by `Session.solve_sol111(...)` or `run_sol_111(...)`.
#[pyclass(name = "Sol111Result")]
#[derive(Clone)]
pub struct PySol111Result {
    pub(crate) inner: Arc<Sol111RunResult>,
}

#[pymethods]
impl PySol111Result {
    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    #[getter]
    fn subcase_ids(&self) -> Vec<u32> {
        self.inner.subcases.keys().copied().collect()
    }

    fn subcase(&self, subcase_id: u32) -> PyResult<PyFreqResponseSubcaseResult> {
        let sc = self.inner.subcases.get(&subcase_id).ok_or_else(|| {
            PyValueError::new_err(format!("Subcase {subcase_id} not found in Sol111Result"))
        })?;
        Ok(PyFreqResponseSubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn first_subcase(&self) -> PyResult<PyFreqResponseSubcaseResult> {
        let sc = self
            .inner
            .first_subcase()
            .ok_or_else(|| PyValueError::new_err("Sol111Result contains no subcases"))?;
        Ok(PyFreqResponseSubcaseResult {
            inner: Arc::new(sc.clone()),
        })
    }

    fn subcases(&self) -> BTreeMap<u32, PyFreqResponseSubcaseResult> {
        self.inner
            .subcases
            .iter()
            .map(|(&k, v)| {
                (
                    k,
                    PyFreqResponseSubcaseResult {
                        inner: Arc::new(v.clone()),
                    },
                )
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol111Result(subcases={}, elapsed_ms={:.2})",
            self.inner.subcases.len(),
            self.inner.elapsed_ms
        )
    }
}
