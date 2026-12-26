//! PyO3 `StateBag` wrapper bridging Python Eager white-box SOL execution directly to
//! `control::OperatorRegistry` and `control::StateBag` (§8.5).

use std::collections::BTreeMap;
use std::sync::Arc;

use control::{
    AlgebraicSystemArtifact, LinearSolutionArtifact, MatrixArtifact, SmoothedStressArtifact,
    Sol101ResultArtifact, Sol103ResultArtifact, Sol105ResultArtifact, Sol106ResultArtifact,
    Sol108ResultArtifact, Sol109ResultArtifact, Sol111ResultArtifact, Sol112ResultArtifact,
    StateBag,
};
use kernel::data_plane::{FieldBuffer, LocationTag};
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;

use crate::eigen_py::{PySol103Result, PySol105Result};
use crate::errors::diag_to_pyerr;
use crate::field_buffer::{extract_f64_values_and_shape, PyFieldBuffer};
use crate::freq_py::{PySol108Result, PySol111Result};
use crate::session::PySol101Result;
use crate::sol106::PySol106Result;
use crate::transient_py::{PySol109Result, PySol112Result};
use crate::whitebox::{PyAlgebraicSystem, PyCscMatrix};

/// Mutable `StateBag` carrying strongly typed Rust artifacts between fine-grained
/// `OperatorRegistry` operators in Python Eager mode (§8.1 #1, §8.5).
#[pyclass(name = "StateBag", unsendable)]
pub struct PyStateBag {
    pub(crate) inner: StateBag,
}

#[pymethods]
impl PyStateBag {
    #[new]
    fn new() -> Self {
        Self {
            inner: StateBag::new(),
        }
    }

    fn keys(&self) -> Vec<String> {
        self.inner.keys().map(String::from).collect()
    }

    fn contains(&self, slot: &str) -> bool {
        self.inner.contains(slot)
    }

    fn remove(&mut self, slot: &str) -> bool {
        self.inner.remove(slot).is_some()
    }

    fn clear(&mut self) {
        self.inner.clear();
    }

    /// Zero-copy read-only `CscMatrix` view of a `MatrixArtifact` (`M` or `K_g`) in `slot`.
    fn get_matrix(&self, slot: &str) -> PyResult<PyCscMatrix> {
        let art = self
            .inner
            .get::<MatrixArtifact>(slot)
            .ok_or_else(|| PyKeyError::new_err(format!("No MatrixArtifact in StateBag slot '{slot}'")))?;
        Ok(PyCscMatrix::from_arc(Arc::clone(&art.matrix), None, None))
    }

    /// Returns the `AlgebraicSystem` stored in `slot` (for custom Python algebraic passes).
    fn get_algebraic_system(&self, slot: &str) -> PyResult<PyAlgebraicSystem> {
        let art = self
            .inner
            .get::<AlgebraicSystemArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No AlgebraicSystemArtifact in StateBag slot '{slot}'"))
            })?;
        Ok(PyAlgebraicSystem::from_reduced(art.reduced.clone()))
    }

    /// Replaces the reduced matrix/RHS inside `AlgebraicSystemArtifact` at `slot` after a
    /// Python `custom_pass` forward transform, preserving all prior Rust `RecoveryStack` frames
    /// and disabling `SolverCache` reuse for the custom-modified matrix.
    fn set_algebraic_system(&mut self, slot: &str, alg: &PyAlgebraicSystem) -> PyResult<()> {
        let mut updated = self
            .inner
            .get::<AlgebraicSystemArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No AlgebraicSystemArtifact in StateBag slot '{slot}'"))
            })?
            .clone();
        if updated.pre_custom_versions.is_none() {
            updated.pre_custom_versions = Some(updated.reduced.versions);
        }
        updated.reduced = alg.inner.clone();
        updated.custom_pass_modified = true;
        updated.fast_path_num_key = None;
        self.inner.insert(slot.to_string(), Arc::new(updated));
        Ok(())
    }

    /// Returns reduced-space displacement `u_red` from `LinearSolutionArtifact` in `slot`
    /// as a read-only zero-copy `FieldBuffer` (for Python `custom_pass` recovery hooks).
    fn get_linear_solution(&self, slot: &str) -> PyResult<PyFieldBuffer> {
        let art = self
            .inner
            .get::<LinearSolutionArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No LinearSolutionArtifact in StateBag slot '{slot}'"))
            })?;
        let n = art.u_red.len();
        let buf = FieldBuffer::new_f64(
            "u_red",
            vec![n],
            LocationTag::new("Dof"),
            None,
            art.u_red.clone(),
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(buf))
    }

    /// Updates `u_red` inside `LinearSolutionArtifact` at `slot` after unwinding Python
    /// `custom_pass` recovery hooks prior to Rust `pass.recover`.
    fn set_linear_solution(&mut self, slot: &str, u_red: &Bound<'_, PyAny>) -> PyResult<()> {
        let mut updated = self
            .inner
            .get::<LinearSolutionArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No LinearSolutionArtifact in StateBag slot '{slot}'"))
            })?
            .clone();
        let vals = if let Ok(fb) = u_red.extract::<PyRef<'_, PyFieldBuffer>>() {
            fb.kernel_ref()
                .as_f64_slice()
                .map_err(diag_to_pyerr)?
                .to_vec()
        } else {
            let (flat, _) = extract_f64_values_and_shape(u_red)?;
            flat
        };
        updated.u_red = vals;
        self.inner.insert(slot.to_string(), Arc::new(updated));
        Ok(())
    }

    /// Extracts committed `Sol101Result` from `slot`.
    #[pyo3(signature = (slot="sol101.result", include_smoothed=true))]
    fn get_sol101_result(&self, slot: &str, include_smoothed: bool) -> PyResult<PySol101Result> {
        let art = self
            .inner
            .get::<Sol101ResultArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No Sol101ResultArtifact in StateBag slot '{slot}'"))
            })?;
        Ok(PySol101Result {
            inner: Arc::clone(&art.0),
            include_smoothed,
        })
    }

    /// Extracts committed `Sol103Result` from `slot`.
    #[pyo3(signature = (slot="sol103.result"))]
    fn get_sol103_result(&self, slot: &str) -> PyResult<PySol103Result> {
        let art = self
            .inner
            .get::<Sol103ResultArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No Sol103ResultArtifact in StateBag slot '{slot}'"))
            })?;
        Ok(PySol103Result {
            inner: Arc::clone(&art.0),
        })
    }

    /// Extracts committed `Sol105Result` from `slot`.
    #[pyo3(signature = (slot="sol105.result"))]
    fn get_sol105_result(&self, slot: &str) -> PyResult<PySol105Result> {
        let art = self
            .inner
            .get::<Sol105ResultArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No Sol105ResultArtifact in StateBag slot '{slot}'"))
            })?;
        Ok(PySol105Result {
            inner: Arc::clone(&art.0),
        })
    }

    /// Extracts committed `Sol106Result` from `slot`.
    #[pyo3(signature = (slot="sol106.result"))]
    fn get_sol106_result(&self, slot: &str) -> PyResult<PySol106Result> {
        let art = self
            .inner
            .get::<Sol106ResultArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No Sol106ResultArtifact in StateBag slot '{slot}'"))
            })?;
        Ok(PySol106Result::from_kernel((*art.0).clone()))
    }

    /// Extracts committed `Sol108Result` from `slot`.
    #[pyo3(signature = (slot="sol108.result"))]
    fn get_sol108_result(&self, slot: &str) -> PyResult<PySol108Result> {
        let art = self
            .inner
            .get::<Sol108ResultArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No Sol108ResultArtifact in StateBag slot '{slot}'"))
            })?;
        Ok(PySol108Result {
            inner: Arc::clone(&art.0),
        })
    }

    /// Extracts committed `Sol111Result` from `slot`.
    #[pyo3(signature = (slot="sol111.result"))]
    fn get_sol111_result(&self, slot: &str) -> PyResult<PySol111Result> {
        let art = self
            .inner
            .get::<Sol111ResultArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No Sol111ResultArtifact in StateBag slot '{slot}'"))
            })?;
        Ok(PySol111Result {
            inner: Arc::clone(&art.0),
        })
    }

    /// Extracts committed `Sol109Result` from `slot`.
    #[pyo3(signature = (slot="sol109.result"))]
    fn get_sol109_result(&self, slot: &str) -> PyResult<PySol109Result> {
        let art = self
            .inner
            .get::<Sol109ResultArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No Sol109ResultArtifact in StateBag slot '{slot}'"))
            })?;
        Ok(PySol109Result {
            inner: Arc::clone(&art.0),
        })
    }

    /// Extracts committed `Sol112Result` from `slot`.
    #[pyo3(signature = (slot="sol112.result"))]
    fn get_sol112_result(&self, slot: &str) -> PyResult<PySol112Result> {
        let art = self
            .inner
            .get::<Sol112ResultArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No Sol112ResultArtifact in StateBag slot '{slot}'"))
            })?;
        Ok(PySol112Result {
            inner: Arc::clone(&art.0),
        })
    }

    /// Extracts smoothed nodal stress `{subcase_id: {property_id: FieldBuffer}}` from `slot`,
    /// attaching `attempt_id` and `effective_config` provenance from `sol101.result` if present.
    #[pyo3(signature = (slot="sol101.smoothed", result_slot="sol101.result"))]
    fn get_smoothed_stresses(
        &self,
        slot: &str,
        result_slot: &str,
    ) -> PyResult<BTreeMap<u32, BTreeMap<u32, PyFieldBuffer>>> {
        let art = self
            .inner
            .get::<SmoothedStressArtifact>(slot)
            .ok_or_else(|| {
                PyKeyError::new_err(format!("No SmoothedStressArtifact in StateBag slot '{slot}'"))
            })?;
        let sol_opt = self
            .inner
            .get::<Sol101ResultArtifact>(result_slot)
            .map(|a| Arc::clone(&a.0));

        let mut out = BTreeMap::new();
        for (&sc_id, props) in &art.by_subcase {
            let mut inner_map = BTreeMap::new();
            let prov = sol_opt
                .as_ref()
                .and_then(|r| r.subcases.get(&sc_id))
                .map(|sc| (sc.attempt_id, sc.effective_config.clone()));
            for (&pid, buf) in props {
                let py_buf = match &prov {
                    Some((aid, cfg)) => {
                        PyFieldBuffer::from_kernel_with_provenance(buf.clone(), *aid, cfg.clone())
                    }
                    None => PyFieldBuffer::from_kernel(buf.clone()),
                };
                inner_map.insert(pid, py_buf);
            }
            out.insert(sc_id, inner_map);
        }
        Ok(out)
    }

    fn __repr__(&self) -> String {
        format!("StateBag(slots={:?})", self.keys())
    }
}
