//! PyO3 `StateBag` wrapper bridging Python Eager white-box SOL execution directly to
//! `control::OperatorRegistry` and `control::StateBag` (§8.5).

use std::collections::BTreeMap;
use std::sync::Arc;

use control::{
    register_builtin_sol_operators, AlgebraicSystemArtifact, FieldBufferArtifact,
    LinearSolutionArtifact, MatrixArtifact, OperatorContext, OperatorRegistry,
    ReducedSystemArtifact, SmoothedStressArtifact, Sol101ResultArtifact, Sol103ResultArtifact,
    Sol105ResultArtifact, Sol106ResultArtifact, Sol108ResultArtifact, Sol109ResultArtifact,
    Sol111ResultArtifact, Sol112ResultArtifact, SolverPlanArtifact, StateBag,
};
use kernel::data_plane::{DeviceKind, FieldBuffer, LocationTag, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PrecondRequirement, Symmetry, SystemProperties,
};
use kernel::session::CancellationToken;
use kits::variational::ReducedSystem;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;

use crate::eigen_py::{PySol103Result, PySol105Result};
use crate::errors::{diag_to_pyerr, py_to_deserialize, serialize_to_py};
use crate::field_buffer::{extract_f64_values_and_shape, PyFieldBuffer};
use crate::freq_py::{PySol108Result, PySol111Result};
use crate::session::PySol101Result;
use crate::fem_nonlinear_py::PySol106Result;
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
        Ok(PySol106Result::from_kernel(art.0.clone()))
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

    /// Inserts a physics-agnostic reduced algebraic system `(matrix, rhs)` into `slot` so non-FEM
    /// domains (FVM, custom Python PDEs, bare matrices) can directly run `solver.analyze`,
    /// `solver.factorize`, `solver.solve`, `precond.setup`, `solver.iterative`, `solver.select`,
    /// and `solver.auto` via `bag.invoke_op(...)` without any FEM `Session`.
    #[pyo3(signature = (slot, matrix, rhs, subcase_id=1, bump_rhs_only=false, bump_numeric=false))]
    fn put_reduced_system(
        &mut self,
        slot: &str,
        matrix: &PyCscMatrix,
        rhs: &Bound<'_, PyAny>,
        subcase_id: u32,
        bump_rhs_only: bool,
        bump_numeric: bool,
    ) -> PyResult<()> {
        let (rhs_vec, _) = extract_f64_values_and_shape(rhs)?;
        let n = matrix.inner.nrows();
        if rhs_vec.len() != n {
            return Err(PyValueError::new_err(format!(
                "RHS length {} != matrix dimension {n}",
                rhs_vec.len()
            )));
        }
        let prev_ver = self
            .inner
            .get::<ReducedSystemArtifact>(slot)
            .map(|r| r.0.versions)
            .unwrap_or_else(VersionChain::new);
        let versions = if bump_numeric {
            prev_ver.bump_numeric()
        } else if bump_rhs_only {
            prev_ver.bump_rhs_only()
        } else {
            prev_ver
        };
        let storage = matrix.inner.storage();
        let sym = if matches!(
            storage,
            MatrixStorage::SymmetricLower | MatrixStorage::SymmetricUpper
        ) {
            Symmetry::Symmetric
        } else {
            Symmetry::Unsymmetric
        };
        let properties = SystemProperties {
            dim: Some((n, n)),
            storage,
            symmetry: sym,
            expected_definiteness: if sym == Symmetry::Symmetric {
                ExpectedDefiniteness::PositiveDefinite
            } else {
                ExpectedDefiniteness::Unknown
            },
            is_saddle_point: false,
            needs_pivoting: if sym == Symmetry::Symmetric {
                NeedsPivoting::No
            } else {
                NeedsPivoting::Partial
            },
            precond_requirement: PrecondRequirement::Any,
            device: DeviceKind::Cpu,
        };
        self.inner.insert(
            slot.to_string(),
            Arc::new(ReducedSystemArtifact(ReducedSystem {
                subcase_id,
                matrix: (*matrix.inner).clone(),
                rhs: rhs_vec,
                active_dof_count: n,
                properties,
                versions,
            })),
        );
        Ok(())
    }

    /// Stores a generic `FieldBuffer` in `slot` for custom Python/Rust operator pipelines.
    fn put_field(&mut self, slot: &str, field: &PyFieldBuffer) {
        self.inner.insert(
            slot.to_string(),
            Arc::new(FieldBufferArtifact {
                field: field.kernel_ref().clone(),
                transfer_report: None,
            }),
        );
    }

    /// Reads a generic `FieldBuffer` stored in `slot` (zero-copy read-only NumPy view).
    fn get_field(&self, slot: &str) -> PyResult<PyFieldBuffer> {
        let art = self
            .inner
            .get::<FieldBufferArtifact>(slot)
            .ok_or_else(|| PyKeyError::new_err(format!("No FieldBufferArtifact in StateBag slot '{slot}'")))?;
        Ok(PyFieldBuffer::from_kernel(art.field.clone()))
    }

    /// Extracts the `SolverPlan` dict stored in `slot` by `solver.select` or `solver.auto`.
    #[pyo3(signature = (slot="solver.plan"))]
    fn get_solver_plan(&self, py: Python<'_>, slot: &str) -> PyResult<Py<PyAny>> {
        let art = self
            .inner
            .get::<SolverPlanArtifact>(slot)
            .ok_or_else(|| PyKeyError::new_err(format!("No SolverPlanArtifact in StateBag slot '{slot}'")))?;
        serialize_to_py(py, &art.0)
    }

    /// Invokes any physics-agnostic (`requires_session == false`) registered operator directly on
    /// this `StateBag` (`solver.analyze`, `solver.factorize`, `solver.solve`, `precond.setup`,
    /// `solver.iterative`, `solver.select`, `solver.auto`, `transfer.map_field`), releasing the GIL.
    #[pyo3(signature = (op_id, inputs=None, outputs=None, params=None))]
    fn invoke_op(
        &mut self,
        py: Python<'_>,
        op_id: &str,
        inputs: Option<BTreeMap<String, String>>,
        outputs: Option<BTreeMap<String, String>>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let in_map = inputs.unwrap_or_default();
        let out_map = outputs.unwrap_or_default();
        let param_val: serde_json::Value = match params {
            Some(p) if !p.is_none() => py_to_deserialize(py, p)?,
            _ => serde_json::json!({}),
        };

        let mut registry = OperatorRegistry::new();
        register_builtin_sol_operators(&mut registry);
        let op = registry.get(op_id).ok_or_else(|| {
            PyKeyError::new_err(format!("Operator '{op_id}' is not registered"))
        })?;
        if op.requires_session() {
            return Err(PyValueError::new_err(format!(
                "Operator '{op_id}' requires an active Session; call session.invoke_operator(...) instead"
            )));
        }

        let op_id_owned = op_id.to_string();
        let result_val = py
            .detach(|| {
                let _prof = kernel::profiler::ProfileScope::enter("operator", &op_id_owned);
                let cancel = CancellationToken::new();
                let mut ctx = OperatorContext {
                    session: None,
                    state_bag: &mut self.inner,
                    inputs: &in_map,
                    params: &param_val,
                    outputs: &out_map,
                    cancel: &cancel,
                };
                op.execute(&mut ctx)
            })
            .map_err(diag_to_pyerr)?;

        serialize_to_py(py, &result_val)
    }

    fn __repr__(&self) -> String {
        format!("StateBag(slots={:?})", self.keys())
    }
}
