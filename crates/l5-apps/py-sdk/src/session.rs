//! PyO3 `Session` wrapping `control::ControlSession`, `Sol101Result`/`SubcaseResult`,
//! VTU export with optional smoothing toggle & Python custom `FieldBuffer`s, and M6 workflow
//! validation, freezing, and pure-Rust Python-free replay.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use control::{
    build_builtin_case, resolve_subcase_iterations, validate_subcase_solve_config,
    ActiveSubcaseArtifact, AttemptIdArtifact, BatchCandidate, BuiltinModelSpec, ConstraintMethod,
    ControlSession, EntityKind, EntitySelector, ExecutionTier, GoldenTarget, LinearSolverChoice,
    builtin_operator_registry, ModelMutation, OperatorContext, PortableExecutor, PrecondChoice,
    Sol101RunResult, Sol103Config, Sol105Config, Sol108Config, Sol109Config, Sol111Config,
    Sol112Config, SubcaseResult, SubcaseSolveConfig, WorkflowSpec, WorkflowValidator,
    SLOT_ACTIVE_SUBCASE, SLOT_SOL101_ATTEMPT_ID,
};
use deck::{import_deck_path, DeckFormat, ImportOptions};
use kernel::data_plane::{LocationTag, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::session::{Budget, CancellationToken, SnapshotId};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain};
use kits::diagnostics::LocationKind;
use fem_ir::{AnalysisSequence, PropertyId, ResultKey, ResultSink};
use plugin_fem::{smooth_nodal_stresses, FemAssembler, FemAssemblyConfig, SmoothingConfig, SmoothingMethod};
use plugin_io::{InteractionRecord, VtuPvdConfig, VtuPvdSink, LOC_NODE_SMOOTHED};
use plugin_materials::constitutive_model_from_spec;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::deck_io::PyCaseModel;
use crate::eigen_py::{PySol103Result, PySol105Result};
use crate::errors::{deck_to_pyerr, diag_to_pyerr, py_to_deserialize, serialize_to_py};
use crate::field_buffer::PyFieldBuffer;
use crate::freq_py::{PySol108Result, PySol111Result};
use crate::fem_nonlinear_py::{
    build_builtin_drucker_prager_case, PySol106Result,
    PySol106Stepper,
};
use crate::state_bag_py::PyStateBag;
use crate::transient_py::{PySol109Result, PySol112Result};
use crate::whitebox::{assemble_linear_system_from_case, PyCscMatrix, PyPhysicalSystem};

/// Zero-copy result wrapper for a single solved SOL 101 subcase.
#[pyclass(name = "SubcaseResult")]
#[derive(Clone)]
pub struct PySubcaseResult {
    pub(crate) inner: Arc<SubcaseResult>,
    pub(crate) include_smoothed: bool,
}

#[pymethods]
impl PySubcaseResult {
    #[getter]
    fn subcase_id(&self) -> u32 {
        self.inner.subcase_id
    }

    #[getter]
    fn attempt_id(&self) -> u64 {
        self.inner.attempt_id
    }

    #[getter]
    fn effective_config(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serialize_to_py(py, &self.inner.effective_config)
    }

    #[getter]
    fn max_constraint_residual(&self) -> f64 {
        self.inner.max_constraint_residual
    }

    #[getter]
    fn units_tag(&self) -> Option<String> {
        self.inner.units_tag.clone()
    }

    #[getter]
    fn coord_frame(&self) -> String {
        self.inner.coord_frame.clone()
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
    fn max_von_mises(&self) -> f64 {
        self.inner.max_von_mises
    }

    #[getter]
    fn max_von_mises_ext_elem(&self) -> Option<i64> {
        self.inner.max_von_mises_ext_elem
    }

    #[getter]
    fn backward_error(&self) -> f64 {
        self.inner.backward_error
    }

    #[getter]
    fn symbolic_reused(&self) -> bool {
        self.inner.symbolic_reused
    }

    #[getter]
    fn factorization_reused(&self) -> bool {
        self.inner.factorization_reused
    }

    fn equilibrium(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let eq = serde_json::json!({
            "force_error": self.inner.equilibrium.force_error,
            "moment_error": self.inner.equilibrium.moment_error,
            "force_sum": self.inner.equilibrium.force_sum,
            "moment_sum": self.inner.equilibrium.moment_sum,
        });
        serialize_to_py(py, &eq)
    }

    fn displacement(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel_with_provenance(
            self.inner.displacement_field.clone(),
            self.inner.attempt_id,
            self.inner.effective_config.clone(),
        )
    }

    /// Full physical-space nodal displacement vector matching `DofLayout`.
    fn u_full(&self) -> Vec<f64> {
        self.inner.u_full.to_vec()
    }

    fn reaction(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel_with_provenance(
            self.inner.reaction_field.clone(),
            self.inner.attempt_id,
            self.inner.effective_config.clone(),
        )
    }

    fn stress_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel_with_provenance(
            self.inner.stress_gp_field.clone(),
            self.inner.attempt_id,
            self.inner.effective_config.clone(),
        )
    }

    fn strain_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel_with_provenance(
            self.inner.strain_gp_field.clone(),
            self.inner.attempt_id,
            self.inner.effective_config.clone(),
        )
    }

    fn stress_elem(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel_with_provenance(
            self.inner.stress_elem_field.clone(),
            self.inner.attempt_id,
            self.inner.effective_config.clone(),
        )
    }

    fn von_mises_elem(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel_with_provenance(
            self.inner.von_mises_elem_field.clone(),
            self.inner.attempt_id,
            self.inner.effective_config.clone(),
        )
    }

    /// Returns per-property smoothed nodal stresses (`{property_id: FieldBuffer}`) when
    /// smoothing is enabled, or an empty dict when nodal smoothing was skipped.
    fn smoothed_stress_by_property(&self) -> BTreeMap<u32, PyFieldBuffer> {
        if !self.include_smoothed {
            return BTreeMap::new();
        }
        self.inner
            .smoothed_stress_by_property
            .iter()
            .map(|(pid, buf)| {
                (
                    pid.0,
                    PyFieldBuffer::from_kernel_with_provenance(
                        buf.clone(),
                        self.inner.attempt_id,
                        self.inner.effective_config.clone(),
                    ),
                )
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "SubcaseResult(subcase_id={}, attempt_id={}, max_disp={:.4e}, max_vm={:.4e}, eq_F={:.2e}, max_c_res={:.2e}, berr={:.2e})",
            self.inner.subcase_id,
            self.inner.attempt_id,
            self.inner.max_displacement,
            self.inner.max_von_mises,
            self.inner.equilibrium.force_error,
            self.inner.max_constraint_residual,
            self.inner.backward_error
        )
    }
}

/// Aggregated result returned by `Session.solve_sol101(...)`.
#[pyclass(name = "Sol101Result")]
#[derive(Clone)]
pub struct PySol101Result {
    pub(crate) inner: Arc<Sol101RunResult>,
    pub(crate) include_smoothed: bool,
}

#[pymethods]
impl PySol101Result {
    #[getter]
    fn attempt_id(&self) -> u64 {
        self.inner.attempt_id
    }

    #[getter]
    fn effective_configs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        for (&sc_id, cfg) in &self.inner.effective_configs {
            let py_cfg = serialize_to_py(py, cfg)?;
            dict.set_item(sc_id, py_cfg)?;
        }
        Ok(dict.into_any().unbind())
    }

    #[getter]
    fn elapsed_ms(&self) -> f64 {
        self.inner.elapsed_ms
    }

    #[getter]
    fn subcase_ids(&self) -> Vec<u32> {
        self.inner.subcases.keys().copied().collect()
    }

    fn subcase(&self, subcase_id: u32) -> PyResult<PySubcaseResult> {
        let sc = self.inner.subcases.get(&subcase_id).ok_or_else(|| {
            PyValueError::new_err(format!("Subcase {subcase_id} not found in Sol101Result"))
        })?;
        Ok(PySubcaseResult {
            inner: Arc::new(sc.clone()),
            include_smoothed: self.include_smoothed,
        })
    }

    fn first_subcase(&self) -> PyResult<PySubcaseResult> {
        let sc = self
            .inner
            .first_subcase()
            .ok_or_else(|| PyValueError::new_err("Sol101Result contains no subcases"))?;
        Ok(PySubcaseResult {
            inner: Arc::new(sc.clone()),
            include_smoothed: self.include_smoothed,
        })
    }

    fn subcases(&self) -> BTreeMap<u32, PySubcaseResult> {
        self.inner
            .subcases
            .iter()
            .map(|(&id, sc)| {
                (
                    id,
                    PySubcaseResult {
                        inner: Arc::new(sc.clone()),
                        include_smoothed: self.include_smoothed,
                    },
                )
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol101Result(attempt_id={}, subcases={:?}, elapsed_ms={:.2})",
            self.inner.attempt_id,
            self.subcase_ids(),
            self.inner.elapsed_ms
        )
    }
}

/// Stateful Rustulation control-plane session wrapping `control::ControlSession`.
#[pyclass(name = "Session", unsendable)]
pub struct PySession {
    inner: ControlSession,
}

#[pymethods]
impl PySession {
    /// Creates a `Session` from a `CaseModel` returned by `import_bdf` / `import_inp`.
    #[staticmethod]
    #[pyo3(signature = (case_model, max_threads=2))]
    fn from_case(case_model: &PyCaseModel, max_threads: usize) -> PyResult<Self> {
        let session = ControlSession::new(case_model.inner.clone())
            .map_err(diag_to_pyerr)?
            .with_budget(Budget {
                max_threads: max_threads.max(1),
                ..Budget::default()
            });
        Ok(Self { inner: session })
    }

    /// Creates a `Session` directly from a NASTRAN `.bdf` file path.
    #[staticmethod]
    #[pyo3(signature = (path, units_tag=None, max_threads=2))]
    fn from_bdf(path: &str, units_tag: Option<String>, max_threads: usize) -> PyResult<Self> {
        let (mut case, _report) =
            import_deck_path(Path::new(path), Some(DeckFormat::NastranBdf), &ImportOptions::default())
                .map_err(deck_to_pyerr)?;
        if let Some(u) = units_tag {
            case.mesh_mut().units_tag = Some(u);
        }
        let session = ControlSession::new(case)
            .map_err(diag_to_pyerr)?
            .with_budget(Budget {
                max_threads: max_threads.max(1),
                ..Budget::default()
            });
        Ok(Self { inner: session })
    }

    /// Creates a `Session` directly from an Abaqus `.inp` file path.
    #[staticmethod]
    #[pyo3(signature = (path, units_tag=None, max_threads=2))]
    fn from_inp(path: &str, units_tag: Option<String>, max_threads: usize) -> PyResult<Self> {
        let (mut case, _report) =
            import_deck_path(Path::new(path), Some(DeckFormat::AbaqusInp), &ImportOptions::default())
                .map_err(deck_to_pyerr)?;
        if let Some(u) = units_tag {
            case.mesh_mut().units_tag = Some(u);
        }
        let session = ControlSession::new(case)
            .map_err(diag_to_pyerr)?
            .with_budget(Budget {
                max_threads: max_threads.max(1),
                ..Budget::default()
            });
        Ok(Self { inner: session })
    }

    /// Creates a `Session` with a built-in linear elastic uniaxial `Quad4` patch model.
    #[staticmethod]
    #[pyo3(signature = (length=1.0, nx=2, ny=2, e=1000.0, nu=0.3, traction=10.0, thickness=1.0, units_tag=Some("SI".to_string()), max_threads=2))]
    #[allow(clippy::too_many_arguments)]
    fn from_builtin_uniaxial(
        length: f64,
        nx: usize,
        ny: usize,
        e: f64,
        nu: f64,
        traction: f64,
        thickness: f64,
        units_tag: Option<String>,
        max_threads: usize,
    ) -> PyResult<Self> {
        let case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
            length,
            nx,
            ny,
            e,
            nu,
            traction,
            thickness,
            units_tag,
        })
        .map_err(diag_to_pyerr)?;
        let session = ControlSession::new(case)
            .map_err(diag_to_pyerr)?
            .with_budget(Budget {
                max_threads: max_threads.max(1),
                ..Budget::default()
            });
        Ok(Self { inner: session })
    }

    /// Creates a `Session` with a built-in `DruckerPrager` elastoplastic `Quad4` specimen for SOL 106.
    #[staticmethod]
    #[pyo3(signature = (length=1.0, nx=2, ny=2, e=10000.0, nu=0.3, cohesion=20.0, phi_deg=30.0, psi_deg=30.0, hardening=500.0, traction=-60.0, plane_strain=true, thickness=1.0, units_tag=Some("SI".to_string()), max_threads=2))]
    #[allow(clippy::too_many_arguments)]
    fn from_builtin_drucker_prager(
        length: f64,
        nx: usize,
        ny: usize,
        e: f64,
        nu: f64,
        cohesion: f64,
        phi_deg: f64,
        psi_deg: f64,
        hardening: f64,
        traction: f64,
        plane_strain: bool,
        thickness: f64,
        units_tag: Option<String>,
        max_threads: usize,
    ) -> PyResult<Self> {
        let case = build_builtin_drucker_prager_case(
            length,
            nx,
            ny,
            e,
            nu,
            cohesion,
            phi_deg,
            psi_deg,
            hardening,
            traction,
            plane_strain,
            thickness,
            units_tag,
        )
        .map_err(diag_to_pyerr)?;
        let session = ControlSession::new(case)
            .map_err(diag_to_pyerr)?
            .with_budget(Budget {
                max_threads: max_threads.max(1),
                ..Budget::default()
            });
        Ok(Self { inner: session })
    }

    /// Returns a clone of the current snapshot's `CaseModel`.
    fn current_case(&self) -> PyResult<PyCaseModel> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        Ok(PyCaseModel::from_case(case.clone()))
    }

    /// Returns the compact low-token `ModelCatalog` for the active snapshot as a Python `dict`.
    fn catalog(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let cat = self.inner.catalog().map_err(diag_to_pyerr)?;
        serialize_to_py(py, &cat)
    }

    /// Runs Auto-Solve preflight analysis on the active snapshot and returns `PreflightReport` as a `dict`.
    fn preflight(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let rep = self.inner.preflight().map_err(diag_to_pyerr)?;
        serialize_to_py(py, &rep)
    }

    /// Returns deduplicated `MemoryUsageReport` across `SnapshotTree` and `SolverCache` as a `dict`.
    fn memory_usage(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mem = self.inner.memory_usage();
        serialize_to_py(py, &mem)
    }

    /// Returns the raw pointer address of the active snapshot's shared `Arc<MeshIR>`.
    /// Useful for verifying zero-copy structural sharing across model mutations.
    fn mesh_ptr(&self) -> PyResult<usize> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        Ok(Arc::as_ptr(&case.mesh) as usize)
    }

    /// Returns the `ModelCatalog` serialized as a JSON string.
    #[pyo3(signature = (compact=false))]
    fn catalog_json(&self, compact: bool) -> PyResult<String> {
        let cat = self.inner.catalog().map_err(diag_to_pyerr)?;
        if compact {
            cat.to_compact_json().map_err(diag_to_pyerr)
        } else {
            cat.to_pretty_json().map_err(diag_to_pyerr)
        }
    }

    /// Registers a dynamic business alias (e.g., `"边界条件A"`) on an entity.
    fn register_alias(
        &mut self,
        py: Python<'_>,
        entity_kind: &str,
        selector: &Bound<'_, PyAny>,
        alias: &str,
    ) -> PyResult<()> {
        let kind = parse_entity_kind(entity_kind)?;
        let sel = parse_entity_selector(py, selector)?;
        self.inner
            .register_alias(kind, &sel, alias.to_string())
            .map_err(diag_to_pyerr)
    }

    /// Dry-run impact preview of a `ModelMutation` dict/JSON without modifying state.
    fn preview_mutation(
        &self,
        py: Python<'_>,
        mutation: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let m: ModelMutation = py_to_deserialize(py, mutation)?;
        let preview = self.inner.preview_mutation(&m).map_err(diag_to_pyerr)?;
        serialize_to_py(py, &preview)
    }

    /// Transactionally applies a `ModelMutation`, commits a new snapshot, and returns `(snapshot_id, preview_dict)`.
    #[pyo3(signature = (mutation, message="apply mutation"))]
    fn apply_mutation(
        &mut self,
        py: Python<'_>,
        mutation: &Bound<'_, PyAny>,
        message: &str,
    ) -> PyResult<(u64, Py<PyAny>)> {
        let m: ModelMutation = py_to_deserialize(py, mutation)?;
        let (sid, preview) = self
            .inner
            .apply_mutation(m, message.to_string())
            .map_err(diag_to_pyerr)?;
        let prev_py = serialize_to_py(py, &preview)?;
        Ok((sid.0, prev_py))
    }

    /// Configures constraint pass, linear solver, preconditioner, and pass options for a subcase
    /// on the active snapshot.
    #[pyo3(signature = (
        subcase_id=None,
        constraint="elimination",
        penalty_alpha=1e8,
        penalty_cond_warn=1e10,
        solver="faer_llt",
        precond="identity",
        tol=1e-10,
        max_iters=1000,
        restart=50,
        deterministic=false,
        enable_local_rotation=true,
        enable_auto_spc=false,
        auto_spc_tol=1e-12,
        enable_scaling=false,
        enable_reordering=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn configure_subcase(
        &mut self,
        subcase_id: Option<u32>,
        constraint: &str,
        penalty_alpha: f64,
        penalty_cond_warn: f64,
        solver: &str,
        precond: &str,
        tol: f64,
        max_iters: usize,
        restart: usize,
        deterministic: bool,
        enable_local_rotation: bool,
        enable_auto_spc: bool,
        auto_spc_tol: f64,
        enable_scaling: bool,
        enable_reordering: bool,
    ) -> PyResult<()> {
        let cfg = build_subcase_solve_config(
            constraint,
            penalty_alpha,
            penalty_cond_warn,
            solver,
            precond,
            tol,
            max_iters,
            restart,
            deterministic,
            enable_local_rotation,
            enable_auto_spc,
            auto_spc_tol,
            enable_scaling,
            enable_reordering,
        )?;
        validate_subcase_solve_config(&cfg).map_err(diag_to_pyerr)?;
        let target_ids = match subcase_id {
            Some(id) => vec![id],
            None => all_subcase_ids(self.inner.current_case().map_err(diag_to_pyerr)?),
        };
        let cur_id = self.inner.current_snapshot_id();
        if let Some(node) = self.inner.tree_mut().get_mut(cur_id) {
            for id in target_ids {
                node.solve_configs.insert(id, cfg.clone());
            }
        }
        Ok(())
    }

    /// Assembles the untransformed physical-space linear system (`K`, `f_ext`, `C_s`, `C_m`,
    /// local `CD` frames) for white-box Python SOL 101 orchestration, releasing the GIL.
    #[pyo3(signature = (subcase_id=None, deterministic=false))]
    fn assemble_linear_system(
        &self,
        py: Python<'_>,
        subcase_id: Option<u32>,
        deterministic: bool,
    ) -> PyResult<PyPhysicalSystem> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?.clone();
        let versions = self.inner.tree().current().versions;
        let thread_budget = self.inner.budget().max_threads.max(1);
        py.detach(move || {
            assemble_linear_system_from_case(case, versions, subcase_id, deterministic, thread_budget)
        })
        .map_err(diag_to_pyerr)
    }

    /// Solves SOL 101 on the active snapshot with configurable constraint pass, solver, preconditioner,
    /// pass toggles, and optional per-property nodal stress smoothing.
    ///
    /// Transactional: candidate configs are NEVER written into `node.solve_configs` before the
    /// solve and post-solve physical verification succeed; rejected/failed attempts leave the
    /// active snapshot's accepted `solve_configs` and `last_result` completely intact.
    #[pyo3(signature = (
        subcases=None,
        constraint=None,
        penalty_alpha=1e8,
        penalty_cond_warn=1e10,
        solver=None,
        precond="identity",
        tol=1e-10,
        max_iters=1000,
        restart=50,
        deterministic=false,
        enable_local_rotation=true,
        enable_auto_spc=false,
        auto_spc_tol=1e-12,
        enable_scaling=false,
        enable_reordering=false,
        smooth_stress=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_sol101(
        &mut self,
        py: Python<'_>,
        subcases: Option<Vec<u32>>,
        constraint: Option<&str>,
        penalty_alpha: f64,
        penalty_cond_warn: f64,
        solver: Option<&str>,
        precond: &str,
        tol: f64,
        max_iters: usize,
        restart: usize,
        deterministic: bool,
        enable_local_rotation: bool,
        enable_auto_spc: bool,
        auto_spc_tol: f64,
        enable_scaling: bool,
        enable_reordering: bool,
        smooth_stress: bool,
    ) -> PyResult<PySol101Result> {
        let current_case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let case_wants_auto_spc = current_case.auto_spc == Some(true);
        let is_lagrange = constraint
            .map(|c| c.trim().eq_ignore_ascii_case("lagrange"))
            .unwrap_or(false);
        let eff_auto_spc = enable_auto_spc || (case_wants_auto_spc && !is_lagrange);
        let eff_auto_spc_tol = if !enable_auto_spc && case_wants_auto_spc && !is_lagrange {
            current_case.auto_spc_eps.unwrap_or(1e-8)
        } else {
            auto_spc_tol
        };
        let override_configs = if constraint.is_some()
            || solver.is_some()
            || eff_auto_spc
            || enable_scaling
            || enable_reordering
            || !enable_local_rotation
            || deterministic
        {
            let cfg = build_subcase_solve_config(
                constraint.unwrap_or("elimination"),
                penalty_alpha,
                penalty_cond_warn,
                solver.unwrap_or("faer_llt"),
                precond,
                tol,
                max_iters,
                restart,
                deterministic,
                enable_local_rotation,
                eff_auto_spc,
                eff_auto_spc_tol,
                enable_scaling,
                enable_reordering,
            )?;
            let target_ids = match &subcases {
                Some(ids) => ids.clone(),
                None => all_subcase_ids(current_case),
            };
            let mut overrides = BTreeMap::new();
            for id in target_ids {
                overrides.insert(id, cfg.clone());
            }
            Some(overrides)
        } else {
            None
        };

        let res = py
            .detach(|| {
                self.inner.solve_sol101_with_configs(
                    subcases.as_deref(),
                    override_configs.as_ref(),
                    None,
                )
            })
            .map_err(diag_to_pyerr)?;
        Ok(PySol101Result {
            inner: res,
            include_smoothed: smooth_stress,
        })
    }

    /// Executes `SOL 103` (Real Normal Modes: `K φ = λ M φ`) on the active snapshot,
    /// releasing the Python GIL during assembly and Block Shift-Invert Lanczos extraction.
    #[pyo3(signature = (
        subcases=None,
        num_modes=None,
        v1_hz=None,
        v2_hz=None,
        shift=None,
        coupled_mass=None,
        tol=1e-9,
        enable_local_rotation=true,
        enable_auto_spc=None,
        auto_spc_tol=1e-12,
        deterministic=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_sol103(
        &mut self,
        py: Python<'_>,
        subcases: Option<Vec<u32>>,
        num_modes: Option<usize>,
        v1_hz: Option<f64>,
        v2_hz: Option<f64>,
        shift: Option<f64>,
        coupled_mass: Option<bool>,
        tol: f64,
        enable_local_rotation: bool,
        enable_auto_spc: Option<bool>,
        auto_spc_tol: f64,
        deterministic: bool,
    ) -> PyResult<PySol103Result> {
        let cfg = Sol103Config {
            num_modes,
            v1_hz,
            v2_hz,
            shift,
            coupled_mass,
            tol,
            enable_local_rotation,
            enable_auto_spc,
            auto_spc_tol,
            deterministic,
        };
        let res = py
            .detach(|| self.inner.solve_sol103(subcases.as_deref(), Some(&cfg), None))
            .map_err(diag_to_pyerr)?;
        Ok(PySol103Result { inner: res })
    }

    /// Executes `SOL 105` (Linear Buckling: `(K + λ K_g) φ = 0`) on the active snapshot,
    /// releasing the Python GIL during static preload, `K_g` assembly, and eigensolve.
    #[pyo3(signature = (
        subcases=None,
        num_modes=None,
        v1=None,
        v2=None,
        shift=None,
        tol=1e-9,
        enable_local_rotation=true,
        enable_auto_spc=None,
        auto_spc_tol=1e-12,
        deterministic=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_sol105(
        &mut self,
        py: Python<'_>,
        subcases: Option<Vec<u32>>,
        num_modes: Option<usize>,
        v1: Option<f64>,
        v2: Option<f64>,
        shift: Option<f64>,
        tol: f64,
        enable_local_rotation: bool,
        enable_auto_spc: Option<bool>,
        auto_spc_tol: f64,
        deterministic: bool,
    ) -> PyResult<PySol105Result> {
        let cfg = Sol105Config {
            num_modes,
            v1,
            v2,
            shift,
            tol,
            enable_local_rotation,
            enable_auto_spc,
            auto_spc_tol,
            deterministic,
        };
        let res = py
            .detach(|| self.inner.solve_sol105(subcases.as_deref(), Some(&cfg), None))
            .map_err(diag_to_pyerr)?;
        Ok(PySol105Result { inner: res })
    }

    /// Executes `SOL 108` (Direct Frequency Response) on the active snapshot via the embedded
    /// `sol_108.workflow.json`, releasing the Python GIL during assembly and complex linear solves.
    #[pyo3(signature = (
        subcases=None,
        coupled_mass=None,
        structural_damping_g=None,
        rayleigh_alpha=0.0,
        rayleigh_beta=0.0,
        enable_local_rotation=true,
        enable_auto_spc=None,
        auto_spc_tol=1e-15,
        deterministic=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_sol108(
        &mut self,
        py: Python<'_>,
        subcases: Option<Vec<u32>>,
        coupled_mass: Option<bool>,
        structural_damping_g: Option<f64>,
        rayleigh_alpha: f64,
        rayleigh_beta: f64,
        enable_local_rotation: bool,
        enable_auto_spc: Option<bool>,
        auto_spc_tol: f64,
        deterministic: bool,
    ) -> PyResult<PySol108Result> {
        let cfg = Sol108Config {
            coupled_mass,
            structural_damping_g,
            rayleigh_alpha,
            rayleigh_beta,
            enable_local_rotation,
            enable_auto_spc,
            auto_spc_tol,
            deterministic,
        };
        let res = py
            .detach(|| self.inner.solve_sol108(subcases.as_deref(), Some(&cfg), None))
            .map_err(diag_to_pyerr)?;
        Ok(PySol108Result { inner: res })
    }

    /// Executes `SOL 111` (Modal Frequency Response) on the active snapshot via the embedded
    /// `sol_111.workflow.json`, releasing the Python GIL during eigensolve and modal superposition.
    #[pyo3(signature = (
        subcases=None,
        num_modes=None,
        v1_hz=None,
        v2_hz=None,
        shift=None,
        coupled_mass=None,
        eigen_tol=1e-6,
        structural_damping_g=None,
        rayleigh_alpha=0.0,
        rayleigh_beta=0.0,
        enable_local_rotation=true,
        enable_auto_spc=None,
        auto_spc_tol=1e-15,
        deterministic=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_sol111(
        &mut self,
        py: Python<'_>,
        subcases: Option<Vec<u32>>,
        num_modes: Option<usize>,
        v1_hz: Option<f64>,
        v2_hz: Option<f64>,
        shift: Option<f64>,
        coupled_mass: Option<bool>,
        eigen_tol: f64,
        structural_damping_g: Option<f64>,
        rayleigh_alpha: f64,
        rayleigh_beta: f64,
        enable_local_rotation: bool,
        enable_auto_spc: Option<bool>,
        auto_spc_tol: f64,
        deterministic: bool,
    ) -> PyResult<PySol111Result> {
        let cfg = Sol111Config {
            num_modes,
            v1_hz,
            v2_hz,
            shift,
            coupled_mass,
            eigen_tol,
            structural_damping_g,
            rayleigh_alpha,
            rayleigh_beta,
            enable_local_rotation,
            enable_auto_spc,
            auto_spc_tol,
            deterministic,
        };
        let res = py
            .detach(|| self.inner.solve_sol111(subcases.as_deref(), Some(&cfg), None))
            .map_err(diag_to_pyerr)?;
        Ok(PySol111Result { inner: res })
    }

    /// Executes `SOL 109` (Direct Transient Response) on the active snapshot via the embedded
    /// `sol_109.workflow.json`, releasing the Python GIL during Newmark-β time stepping.
    #[pyo3(signature = (
        subcases=None,
        coupled_mass=None,
        structural_damping_g=None,
        rayleigh_alpha=0.0,
        rayleigh_beta=0.0,
        newmark_beta=0.25,
        newmark_gamma=0.5,
        enable_local_rotation=true,
        enable_auto_spc=None,
        auto_spc_tol=1e-15,
        deterministic=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_sol109(
        &mut self,
        py: Python<'_>,
        subcases: Option<Vec<u32>>,
        coupled_mass: Option<bool>,
        structural_damping_g: Option<f64>,
        rayleigh_alpha: f64,
        rayleigh_beta: f64,
        newmark_beta: f64,
        newmark_gamma: f64,
        enable_local_rotation: bool,
        enable_auto_spc: Option<bool>,
        auto_spc_tol: f64,
        deterministic: bool,
    ) -> PyResult<PySol109Result> {
        let cfg = Sol109Config {
            coupled_mass,
            structural_damping_g,
            rayleigh_alpha,
            rayleigh_beta,
            newmark_beta,
            newmark_gamma,
            enable_local_rotation,
            enable_auto_spc,
            auto_spc_tol,
            deterministic,
        };
        let res = py
            .detach(|| self.inner.solve_sol109(subcases.as_deref(), Some(&cfg), None))
            .map_err(diag_to_pyerr)?;
        Ok(PySol109Result { inner: res })
    }

    /// Executes `SOL 112` (Modal Transient Response) on the active snapshot via the embedded
    /// `sol_112.workflow.json`, releasing the Python GIL during eigensolve and modal stepping.
    #[pyo3(signature = (
        subcases=None,
        num_modes=None,
        v1_hz=None,
        v2_hz=None,
        shift=None,
        coupled_mass=None,
        eigen_tol=1e-6,
        structural_damping_g=None,
        rayleigh_alpha=0.0,
        rayleigh_beta=0.0,
        newmark_beta=0.25,
        newmark_gamma=0.5,
        enable_local_rotation=true,
        enable_auto_spc=None,
        auto_spc_tol=1e-15,
        deterministic=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_sol112(
        &mut self,
        py: Python<'_>,
        subcases: Option<Vec<u32>>,
        num_modes: Option<usize>,
        v1_hz: Option<f64>,
        v2_hz: Option<f64>,
        shift: Option<f64>,
        coupled_mass: Option<bool>,
        eigen_tol: f64,
        structural_damping_g: Option<f64>,
        rayleigh_alpha: f64,
        rayleigh_beta: f64,
        newmark_beta: f64,
        newmark_gamma: f64,
        enable_local_rotation: bool,
        enable_auto_spc: Option<bool>,
        auto_spc_tol: f64,
        deterministic: bool,
    ) -> PyResult<PySol112Result> {
        let cfg = Sol112Config {
            num_modes,
            v1_hz,
            v2_hz,
            shift,
            coupled_mass,
            eigen_tol,
            structural_damping_g,
            rayleigh_alpha,
            rayleigh_beta,
            newmark_beta,
            newmark_gamma,
            enable_local_rotation,
            enable_auto_spc,
            auto_spc_tol,
            deterministic,
        };
        let res = py
            .detach(|| self.inner.solve_sol112(subcases.as_deref(), Some(&cfg), None))
            .map_err(diag_to_pyerr)?;
        Ok(PySol112Result { inner: res })
    }

    /// Assembles the global physical-space mass matrix `M` (`CscMatrix`), releasing the Python GIL.
    #[pyo3(signature = (subcase_id=None, coupled=None, storage="SymmetricLower"))]
    fn assemble_mass(
        &self,
        py: Python<'_>,
        subcase_id: Option<u32>,
        coupled: Option<bool>,
        storage: &str,
    ) -> PyResult<PyCscMatrix> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?.clone();
        let versions = self.inner.tree().current().versions;
        let mat_storage = parse_storage_arg(storage)?;
        let eff_coupled = coupled.unwrap_or(case.coupled_mass);
        let mat = py
            .detach(move || -> kernel::telemetry::KernelResult<kernel::data_plane::CscMatrix> {
                let cset_id = resolve_subcase_cset_id(&case, subcase_id);
                let cset = cset_id.and_then(|cid| case.constraint_sets.get(&cid));
                let layout = FemAssembler::build_dof_layout_for_case(&case, cset)?;
                let assembler = FemAssembler::new(FemAssemblyConfig {
                    storage: mat_storage,
                    deterministic: true,
                    subcase_id: subcase_id.unwrap_or(1),
                });
                assembler.assemble_mass(&case, &layout, eff_coupled)
            })
            .map_err(diag_to_pyerr)?;
        Ok(PyCscMatrix::from_arc(
            Arc::new(mat),
            Some(versions.pattern.id),
            Some(versions.numeric.id),
        ))
    }

    /// Assembles the global physical-space geometric stiffness matrix `K_g(u_static)` (`CscMatrix`),
    /// releasing the Python GIL.
    #[pyo3(signature = (u_static, subcase_id=None, temp_load_set_id=None, temp_init_set_id=None, storage="SymmetricLower"))]
    fn assemble_geometric_stiffness(
        &self,
        py: Python<'_>,
        u_static: Vec<f64>,
        subcase_id: Option<u32>,
        temp_load_set_id: Option<u32>,
        temp_init_set_id: Option<u32>,
        storage: &str,
    ) -> PyResult<PyCscMatrix> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?.clone();
        let versions = self.inner.tree().current().versions;
        let mat_storage = parse_storage_arg(storage)?;
        let mat = py
            .detach(move || -> kernel::telemetry::KernelResult<kernel::data_plane::CscMatrix> {
                let cset_id = resolve_subcase_cset_id(&case, subcase_id);
                let cset = cset_id.and_then(|cid| case.constraint_sets.get(&cid));
                let layout = FemAssembler::build_dof_layout_for_case(&case, cset)?;
                let mut assembler = FemAssembler::new(FemAssemblyConfig {
                    storage: mat_storage,
                    deterministic: true,
                    subcase_id: subcase_id.unwrap_or(1),
                });
                for (&mat_id, spec) in &case.materials {
                    if let Ok(model) = constitutive_model_from_spec(spec) {
                        assembler.register_material(mat_id, model);
                    }
                }
                let (eff_tload, eff_tinit) = if temp_load_set_id.is_some() {
                    (temp_load_set_id, temp_init_set_id)
                } else {
                    resolve_subcase_thermal_ids(&case, subcase_id)
                };
                assembler.assemble_geometric_stiffness_with_thermal(
                    &case,
                    &layout,
                    &u_static,
                    eff_tload,
                    eff_tinit,
                )
            })
            .map_err(diag_to_pyerr)?;
        Ok(PyCscMatrix::from_arc(
            Arc::new(mat),
            Some(versions.pattern.id),
            Some(versions.numeric.id),
        ))
    }

    /// Returns the most recently accepted SOL 101 result on the active snapshot, if any.
    #[getter]
    fn last_result(&self) -> Option<PySol101Result> {
        self.inner.last_result().map(|res| PySol101Result {
            inner: Arc::clone(res),
            include_smoothed: true,
        })
    }

    #[getter]
    fn last_sol106_recovery_anchor(&self) -> Option<crate::fem_nonlinear_py::PySol106Anchor> {
        self.inner.last_sol106_recovery_anchor().cloned().map(crate::fem_nonlinear_py::PySol106Anchor::from_kernel)
    }

    /// Returns diagnostic provenance for the most recent failed/rejected solve attempt, if any.
    #[getter]
    fn last_failed_attempt(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.last_failed_attempt() {
            Some(summary) => serialize_to_py(py, summary),
            None => Ok(py.None()),
        }
    }

    /// Explicitly runs nodal stress smoothing (`"spr"` or `"average"`, default `per_property_group=True`)
    /// on the active snapshot's solved subcase, returning `{property_id_or_0: FieldBuffer}`.
    /// Releases the Python GIL during Rust assembly, internal force recovery, and patch smoothing.
    #[pyo3(signature = (subcase_id=None, method="spr", per_property_group=true))]
    fn smooth_stresses(
        &self,
        py: Python<'_>,
        subcase_id: Option<u32>,
        method: &str,
        per_property_group: bool,
    ) -> PyResult<BTreeMap<u32, PyFieldBuffer>> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?.clone();
        let last = self
            .inner
            .tree()
            .current()
            .last_result
            .as_ref()
            .ok_or_else(|| {
                PyValueError::new_err("Active snapshot has no SOL 101 result; call solve_sol101 first")
            })?;
        let sc = match subcase_id {
            Some(id) => last.subcases.get(&id).ok_or_else(|| {
                PyValueError::new_err(format!("Subcase {id} not found in active SOL 101 result"))
            })?,
            None => last
                .first_subcase()
                .ok_or_else(|| PyValueError::new_err("No solved subcases available"))?,
        };
        let sc_subcase_id = sc.subcase_id;
        let sc_attempt_id = sc.attempt_id;
        let sc_effective_config = sc.effective_config.clone();
        let sc_u_full = sc.u_full.clone();

        let sm_method = match method.trim().to_ascii_lowercase().as_str() {
            "spr" | "superconvergent_patch_recovery" => SmoothingMethod::SuperconvergentPatchRecovery,
            "average" | "nodal_average" => SmoothingMethod::NodalAverage,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown smoothing method '{other}' (expected 'spr' or 'average')"
                )));
            }
        };

        let smoothed_bufs = py
            .detach(|| -> kernel::telemetry::KernelResult<Vec<(u32, kernel::data_plane::FieldBuffer)>> {
                let mut assembler = FemAssembler::new(FemAssemblyConfig {
                    storage: MatrixStorage::SymmetricLower,
                    deterministic: true,
                    subcase_id: sc_subcase_id,
                });
                for (&mat_id, spec) in &case.materials {
                    let model = constitutive_model_from_spec(spec)?;
                    assembler.register_material(mat_id, model);
                }
                let physical =
                    assembler.assemble_linear_subcase(&case, sc_subcase_id, VersionChain::new())?;
                let recovery = assembler.compute_internal_forces(&case, &physical, &sc_u_full)?;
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

        let mut out = BTreeMap::new();
        for (key, buf) in smoothed_bufs {
            out.insert(
                key,
                PyFieldBuffer::from_kernel_with_provenance(
                    buf,
                    sc_attempt_id,
                    sc_effective_config.clone(),
                ),
            );
        }
        Ok(out)
    }

    /// Executes composite SOL 106 (`IncrementalNonlinearDriver` with Drucker-Prager elastoplasticity,
    /// Full/Modified Newton, Backtracking LineSearch, Adaptive Cutback, streaming commit summaries,
    /// and bounded path-aware anchors). Releases the Python GIL via `py.detach`.
    #[pyo3(signature = (
        load_targets,
        method="full_newton",
        solver="faer_lu",
        rel_tol=1e-8,
        abs_tol=1e-12,
        max_iters=25,
        line_search=true,
        initial_step_size=0.25,
        min_step_size=1e-4,
        max_step_size=1.0,
        cutback_factor=0.5,
        max_cutbacks=12,
        subcase_id=None,
        deterministic=false,
        use_bbar=false,
        max_anchors=3,
        nlgeom=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_sol106(
        &mut self,
        py: Python<'_>,
        load_targets: Vec<f64>,
        method: &str,
        solver: &str,
        rel_tol: f64,
        abs_tol: f64,
        max_iters: usize,
        line_search: bool,
        initial_step_size: f64,
        min_step_size: f64,
        max_step_size: f64,
        cutback_factor: f64,
        max_cutbacks: usize,
        subcase_id: Option<u32>,
        deterministic: bool,
        use_bbar: bool,
        max_anchors: usize,
        nlgeom: bool,
    ) -> PyResult<PySol106Result> {
        let cfg = control::Sol106Config {
            load_targets, method: method.into(), solver: solver.into(), rel_tol, abs_tol,
            max_iters, line_search, initial_step_size, min_step_size, max_step_size,
            cutback_factor, max_cutbacks, subcase_id, deterministic, use_bbar, max_anchors,
            nlgeom, ..Default::default()
        };
        let res = py.detach(|| self.inner.solve_sol106(Some(&cfg), None)).map_err(diag_to_pyerr)?;
        Ok(PySol106Result::from_kernel(res))
    }

    /// Creates an interactive `Sol106Stepper` for white-box single-increment and single-iteration
    /// nonlinear stepping from the active snapshot's model.
    #[pyo3(signature = (
        method="full_newton",
        solver="faer_lu",
        rel_tol=1e-8,
        abs_tol=1e-12,
        max_iters=25,
        line_search=true,
        subcase_id=None,
        deterministic=false,
        use_bbar=false,
        nlgeom=false,
        custom_materials=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn create_sol106_stepper(
        &self,
        method: &str,
        solver: &str,
        rel_tol: f64,
        abs_tol: f64,
        max_iters: usize,
        line_search: bool,
        subcase_id: Option<u32>,
        deterministic: bool,
        use_bbar: bool,
        nlgeom: bool,
        custom_materials: Option<std::collections::HashMap<u32, PyRef<'_, crate::whitebox::PyPythonBatchConstitutive>>>,
    ) -> PyResult<PySol106Stepper> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let thread_budget = self.inner.budget().max_threads.max(1);
        let mut custom_map = std::collections::BTreeMap::new();
        if let Some(map) = custom_materials {
            for (mat_id, mat_ref) in map {
                custom_map.insert(fem_ir::MaterialId(mat_id), mat_ref.model_arc());
            }
        }
        PySol106Stepper::create_with_custom_materials(
            case,
            method,
            solver,
            rel_tol,
            abs_tol,
            max_iters,
            line_search,
            subcase_id,
            deterministic,
            thread_budget,
            use_bbar,
            nlgeom,
            custom_map,
        )
    }

    /// Returns all mesh node coordinates as a zero-copy `FieldBuffer` of shape `[num_nodes, 3]`.
    fn node_coords(&self) -> PyResult<PyFieldBuffer> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let mut flat = Vec::with_capacity(case.mesh.coords.len() * 3);
        for c in &case.mesh.coords {
            flat.extend_from_slice(c);
        }
        let fb = kernel::data_plane::FieldBuffer::new_f64(
            "mesh.node_coords",
            vec![case.mesh.coords.len(), 3],
            kernel::data_plane::LocationTag::new("node"),
            None,
            flat,
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(fb))
    }

    /// Commits a child snapshot with updated nodal temperatures (`ThermalLoadSet`), keeping
    /// `Arc<MeshIR>` shared and bumping `rhs_version` ONLY so direct stiffness factors stay reusable.
    #[pyo3(signature = (temperatures, thermal_set_id=9001, default_temp=None, bind_subcases=true, message="apply nodal temperatures"))]
    fn apply_nodal_temperatures(
        &mut self,
        temperatures: Vec<f64>,
        thermal_set_id: u32,
        default_temp: Option<f64>,
        bind_subcases: bool,
        message: &str,
    ) -> PyResult<u64> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let n_nodes = case.mesh.coords.len();
        if temperatures.len() != n_nodes {
            return Err(PyValueError::new_err(format!(
                "temperatures length {} does not match mesh num_nodes {}",
                temperatures.len(),
                n_nodes
            )));
        }
        let mut map = std::collections::BTreeMap::new();
        for (idx, t) in temperatures.into_iter().enumerate() {
            map.insert(fem_ir::NodeId(idx), t);
        }
        let snap = self
            .inner
            .apply_nodal_temperatures(thermal_set_id, map, default_temp, bind_subcases, message)
            .map_err(diag_to_pyerr)?;
        Ok(snap.0)
    }

    /// Returns this session's unique identifier.
    #[getter]
    fn session_id(&self) -> String {
        self.inner.session_id().to_string()
    }

    /// Attaches a local SQLite persistence database at `path` to this session, returning `session_id`.
    fn attach_sqlite(&mut self, path: &str) -> PyResult<String> {
        self.inner
            .attach_sqlite_store(path)
            .map_err(diag_to_pyerr)?;
        Ok(self.inner.session_id().to_string())
    }

    /// Records a structured interaction in the attached SQLite database, returning its row `id`.
    #[pyo3(signature = (actor, kind, summary, payload=None))]
    fn record_interaction(
        &self,
        py: Python<'_>,
        actor: &str,
        kind: &str,
        summary: &str,
        payload: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<i64> {
        let payload_val: serde_json::Value = match payload {
            Some(obj) => py_to_deserialize(py, obj)?,
            None => serde_json::json!({}),
        };
        let Some(row_id) = self
            .inner
            .record_interaction(actor, kind, summary, payload_val)
            .map_err(diag_to_pyerr)?
        else {
            return Err(PyValueError::new_err(
                "No SQLite store is attached; call session.attach_sqlite(path) first",
            ));
        };
        Ok(row_id)
    }

    /// Queries recorded interactions from the attached SQLite store (defaults to the active
    /// `session_id`, optionally filtered by `kind`).
    #[pyo3(signature = (kind=None, session_id=None))]
    fn query_history(
        &self,
        py: Python<'_>,
        kind: Option<&str>,
        session_id: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let store = self.inner.sqlite_store().ok_or_else(|| {
            PyValueError::new_err(
                "No SQLite store is attached; call session.attach_sqlite(path) first",
            )
        })?;
        let sid = session_id.unwrap_or_else(|| self.inner.session_id());
        let rows = store
            .query_interactions(sid, kind)
            .map_err(diag_to_pyerr)?;
        let items: Vec<serde_json::Value> = rows.iter().map(interaction_record_to_json).collect();
        serialize_to_py(py, &items)
    }

    /// Full-text FTS5 keyword search over persisted interactions (searches across all sessions
    /// in the attached SQLite DB by default, or restricts to `session_id` if provided).
    #[pyo3(signature = (query, session_id=None))]
    fn search_history(
        &self,
        py: Python<'_>,
        query: &str,
        session_id: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let store = self.inner.sqlite_store().ok_or_else(|| {
            PyValueError::new_err(
                "No SQLite store is attached; call session.attach_sqlite(path) first",
            )
        })?;
        let rows = match session_id {
            Some(sid) => store.search_interactions_for_session(sid, query),
            None => store.search_interactions(query),
        }
        .map_err(diag_to_pyerr)?;
        let items: Vec<serde_json::Value> = rows.iter().map(interaction_record_to_json).collect();
        serialize_to_py(py, &items)
    }

    /// Lists all sessions recorded in the attached SQLite database.
    fn list_sessions(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let store = self.inner.sqlite_store().ok_or_else(|| {
            PyValueError::new_err(
                "No SQLite store is attached; call session.attach_sqlite(path) first",
            )
        })?;
        let sessions = store.list_sessions().map_err(diag_to_pyerr)?;
        serialize_to_py(py, &sessions)
    }

    /// Queries persisted telemetry events from the attached SQLite database.
    #[pyo3(signature = (kind=None, session_id=None))]
    fn query_events(
        &self,
        py: Python<'_>,
        kind: Option<&str>,
        session_id: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let store = self.inner.sqlite_store().ok_or_else(|| {
            PyValueError::new_err(
                "No SQLite store is attached; call session.attach_sqlite(path) first",
            )
        })?;
        let sid = session_id.unwrap_or_else(|| self.inner.session_id());
        let rows = store.query_events(sid, kind).map_err(diag_to_pyerr)?;
        serialize_to_py(py, &rows)
    }

    /// Queries persisted snapshots from the attached SQLite database.
    #[pyo3(signature = (session_id=None))]
    fn query_snapshots(&self, py: Python<'_>, session_id: Option<&str>) -> PyResult<Py<PyAny>> {
        let store = self.inner.sqlite_store().ok_or_else(|| {
            PyValueError::new_err(
                "No SQLite store is attached; call session.attach_sqlite(path) first",
            )
        })?;
        let sid = session_id.unwrap_or_else(|| self.inner.session_id());
        let rows = store.query_snapshots(sid).map_err(diag_to_pyerr)?;
        serialize_to_py(py, &rows)
    }

    /// Queries persisted mutations from the attached SQLite database.
    #[pyo3(signature = (session_id=None))]
    fn query_mutations(&self, py: Python<'_>, session_id: Option<&str>) -> PyResult<Py<PyAny>> {
        let store = self.inner.sqlite_store().ok_or_else(|| {
            PyValueError::new_err(
                "No SQLite store is attached; call session.attach_sqlite(path) first",
            )
        })?;
        let sid = session_id.unwrap_or_else(|| self.inner.session_id());
        let rows = store.query_mutations(sid).map_err(diag_to_pyerr)?;
        serialize_to_py(py, &rows)
    }

    /// Queries persisted target evaluations from the attached SQLite database.
    #[pyo3(signature = (session_id=None))]
    fn query_evaluations(&self, py: Python<'_>, session_id: Option<&str>) -> PyResult<Py<PyAny>> {
        let store = self.inner.sqlite_store().ok_or_else(|| {
            PyValueError::new_err(
                "No SQLite store is attached; call session.attach_sqlite(path) first",
            )
        })?;
        let sid = session_id.unwrap_or_else(|| self.inner.session_id());
        let rows = store.query_evaluations(sid).map_err(diag_to_pyerr)?;
        serialize_to_py(py, &rows)
    }

    /// Commits an explicit child snapshot of the active HEAD with `message`.
    #[pyo3(signature = (message="snapshot"))]
    fn snapshot(&mut self, message: &str) -> PyResult<u64> {
        let sid = self
            .inner
            .snapshot(message.to_string())
            .map_err(diag_to_pyerr)?;
        Ok(sid.0)
    }

    /// Returns the active snapshot ID.
    fn current_snapshot_id(&self) -> u64 {
        self.inner.current_snapshot_id().0
    }

    /// Lists all snapshots in `SnapshotTree` as a list of summary dicts.
    fn snapshot_list(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let tree = self.inner.tree();
        let cur = tree.current_id();
        let mut items = Vec::with_capacity(tree.len());
        for &sid in tree.snapshot_ids() {
            if let Some(node) = tree.get(sid) {
                items.push(serde_json::json!({
                    "id": node.id.0,
                    "parent_id": node.parent_id.map(|p| p.0),
                    "branch_id": node.branch_id,
                    "message": node.message,
                    "pinned": node.pinned,
                    "state": node.state,
                    "is_current": node.id == cur,
                    "has_result": node.last_result.is_some() || node.other_result.is_some(),
                    "result_slot": node.other_result.map(|v| v.1).or_else(|| node.last_result.as_ref().map(|_| "sol101.result")),
                    "last_attempt_id": node.last_result.as_ref().map(|r| r.attempt_id).or_else(|| node.other_result.map(|v| v.0)),
                    "effective_configs": node.last_result.as_ref().map(|r| &r.effective_configs),
                    "solve_configs": &node.solve_configs,
                }));
            }
        }
        serialize_to_py(py, &items)
    }

    /// Forks a child snapshot from `snapshot_id` onto `branch_id` and switches HEAD to it.
    #[pyo3(signature = (snapshot_id, branch_id, message="fork"))]
    fn fork(&mut self, snapshot_id: u64, branch_id: &str, message: &str) -> PyResult<u64> {
        let new_id = self
            .inner
            .fork(SnapshotId(snapshot_id), branch_id.to_string(), message.to_string())
            .map_err(diag_to_pyerr)?;
        Ok(new_id.0)
    }

    /// Rolls back HEAD to `snapshot_id`.
    fn rollback(&mut self, snapshot_id: u64) -> PyResult<u64> {
        let id = self
            .inner
            .rollback(SnapshotId(snapshot_id))
            .map_err(diag_to_pyerr)?;
        Ok(id.0)
    }

    /// Computes quantitative `SnapshotDiff` between two solved snapshots for `subcase_id`.
    #[pyo3(signature = (snap_a, snap_b, subcase_id=1))]
    fn diff_snapshots(
        &self,
        py: Python<'_>,
        snap_a: u64,
        snap_b: u64,
        subcase_id: u32,
    ) -> PyResult<Py<PyAny>> {
        let diff = self
            .inner
            .diff_snapshots(SnapshotId(snap_a), SnapshotId(snap_b), subcase_id)
            .map_err(diag_to_pyerr)?;
        serialize_to_py(py, &diff)
    }

    /// Evaluates active snapshot's solved subcase against a full-context `GoldenTarget` dict/JSON.
    ///
    /// Strictly raises `EvaluationContextMismatchError` if ANY context field mismatches (§6.2).
    #[pyo3(signature = (target, subcase_id=None, step_id=0))]
    fn evaluate_target(
        &self,
        py: Python<'_>,
        target: &Bound<'_, PyAny>,
        subcase_id: Option<u32>,
        step_id: u32,
    ) -> PyResult<Py<PyAny>> {
        let golden: GoldenTarget = py_to_deserialize(py, target)?;
        let report = self
            .inner
            .evaluate_target_for_step(&golden, subcase_id, step_id)
            .map_err(diag_to_pyerr)?;
        serialize_to_py(py, &report)
    }

    /// Runs K parameter-mutation candidates in parallel from `base_snapshot`, respecting thread
    /// budget (`A = min(B, N)`, `max(1, N/A)` per branch) and returning a structured `TrialTable` dict.
    #[pyo3(signature = (base_snapshot, candidates, target=None, max_threads=2))]
    fn batch_evaluate(
        &mut self,
        py: Python<'_>,
        base_snapshot: u64,
        candidates: &Bound<'_, PyAny>,
        target: Option<&Bound<'_, PyAny>>,
        max_threads: usize,
    ) -> PyResult<Py<PyAny>> {
        let cands: Vec<BatchCandidate> = py_to_deserialize(py, candidates)?;
        let gt: Option<GoldenTarget> = match target {
            Some(obj) => Some(py_to_deserialize(py, obj)?),
            None => None,
        };
        let budget = Budget {
            max_threads: max_threads.max(1),
            ..self.inner.budget().clone()
        };
        let cancel = CancellationToken::with_budget(&budget);
        let table = py
            .detach(|| {
                self.inner.batch_evaluate(
                    SnapshotId(base_snapshot),
                    cands,
                    gt.as_ref(),
                    &budget,
                    &cancel,
                )
            })
            .map_err(diag_to_pyerr)?;

        let payload = serde_json::json!({
            "base_snapshot": table.base_snapshot.0,
            "thread_plan": {
                "total_threads": table.thread_plan.total_threads,
                "requested_branches": table.thread_plan.requested_branches,
                "active_branches": table.thread_plan.active_branches,
                "threads_per_branch": table.thread_plan.threads_per_branch,
            },
            "max_observed_concurrent": table.max_observed_concurrent,
            "rows": table.rows,
        });
        serialize_to_py(py, &payload)
    }

    /// Exports solved SOL 101 fields (plus optional Python custom `FieldBuffer`s) to Binary Base64 VTU/PVD.
    /// Releases the Python GIL via `py.detach` during Base64 encoding and disk I/O.
    #[pyo3(signature = (
        output_dir,
        subcase_id=None,
        branch_id="main",
        step_id=0,
        include_smoothed=true,
        extra_fields=None
    ))]
    fn export_vtu(
        &self,
        py: Python<'_>,
        output_dir: &str,
        subcase_id: Option<u32>,
        branch_id: &str,
        step_id: u32,
        include_smoothed: bool,
        extra_fields: Option<Vec<Py<PyFieldBuffer>>>,
    ) -> PyResult<Py<PyAny>> {
        let mesh = (*self.inner.current_case().map_err(diag_to_pyerr)?.mesh).clone();
        let last = self
            .inner
            .tree()
            .current()
            .last_result
            .as_ref()
            .ok_or_else(|| {
                PyValueError::new_err("Active snapshot has no SOL 101 result; call solve_sol101 first")
            })?;

        let target_subcases: Vec<SubcaseResult> = match subcase_id {
            Some(id) => {
                let sc = last.subcases.get(&id).ok_or_else(|| {
                    PyValueError::new_err(format!("Subcase {id} not found in active SOL 101 result"))
                })?;
                vec![sc.clone()]
            }
            None => last.subcases.values().cloned().collect(),
        };

        let mut extra_kernel_fields = Vec::new();
        let mut extra_names = Vec::new();
        if let Some(extras) = &extra_fields {
            for extra in extras {
                let kref = extra.borrow(py).kernel_ref().clone();
                extra_names.push(kref.meta().name.clone());
                extra_kernel_fields.push(kref);
            }
        }

        let (pvd_path_str, vtu_files, entry_count) = py
            .detach(|| -> kernel::telemetry::KernelResult<(String, Vec<String>, usize)> {
                let mut cfg = VtuPvdConfig::new(output_dir);
                cfg.per_property_group_smoothing = include_smoothed;
                let mut sink = VtuPvdSink::new(mesh, cfg)?;

                for sc in &target_subcases {
                    write_subcase_to_vtu_sink(sc, branch_id, step_id, include_smoothed, &mut sink)?;
                    for extra in &extra_kernel_fields {
                        let key = ResultKey {
                            branch_id: branch_id.to_string(),
                            subcase_id: sc.subcase_id,
                            step_id,
                            location: extra.meta().location.clone(),
                        };
                        sink.write_field(&key, extra)?;
                    }
                }
                sink.flush()?;

                let entries = sink.written_entries();
                let pvd_path = sink.pvd_path().display().to_string();
                let vtu_files: Vec<String> = entries
                    .iter()
                    .map(|e| e.full_path.display().to_string())
                    .collect();
                let count = entries.len();
                Ok((pvd_path, vtu_files, count))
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

    /// Exports the active SOL 101 subcase displacement (`OUGV1`) and reaction (`OQG1`) tables
    /// to standard 32-bit little-endian binary MSC NASTRAN `.op2` format.
    #[pyo3(signature = (output_path, subcase_id=None))]
    fn export_op2(
        &self,
        py: Python<'_>,
        output_path: &str,
        subcase_id: Option<u32>,
    ) -> PyResult<Py<PyAny>> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let last = self
            .inner
            .tree()
            .current()
            .last_result
            .as_ref()
            .ok_or_else(|| {
                PyValueError::new_err("Active snapshot has no SOL 101 result; call solve_sol101 first")
            })?;
        let sc = match subcase_id {
            Some(id) => last.subcases.get(&id).ok_or_else(|| {
                PyValueError::new_err(format!("Subcase {id} not found in active SOL 101 result"))
            })?,
            None => last.first_subcase().ok_or_else(|| {
                PyValueError::new_err("Active SOL 101 result has no subcases")
            })?,
        };
        let mut writer = plugin_io::Op2Writer::new("RUSTULATION");
        writer
            .write_nodal_table("OUGV1", &case.mesh, &sc.dof_layout, &sc.u_full, sc.subcase_id as i32, 1)
            .map_err(diag_to_pyerr)?;
        writer
            .write_nodal_table("OQG1", &case.mesh, &sc.dof_layout, &sc.reactions, sc.subcase_id as i32, 1)
            .map_err(diag_to_pyerr)?;
        writer.write_file(output_path).map_err(diag_to_pyerr)?;
        let bytes = std::fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
        let payload = serde_json::json!({
            "path": output_path,
            "subcase_id": sc.subcase_id,
            "bytes": bytes,
            "tables": ["OUGV1", "OQG1"],
        });
        serialize_to_py(py, &payload)
    }

    /// Exports the active SOL 101 result as a domain-agnostic interactive 3D WebGL scene JSON
    /// (`plugin-viz` schema, directly viewable in `docs/viz/`).
    #[pyo3(signature = (output_path, subcase_id=None, title=None, disp_scale=1.0))]
    fn export_webgl(
        &self,
        py: Python<'_>,
        output_path: &str,
        subcase_id: Option<u32>,
        title: Option<&str>,
        disp_scale: f64,
    ) -> PyResult<Py<PyAny>> {
        use fem_ir::{CellType, DofKind, NodeId};
        use plugin_viz::{VizMesh, VizScalarField, VizScene, VizSummary};

        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let last = self
            .inner
            .tree()
            .current()
            .last_result
            .as_ref()
            .ok_or_else(|| {
                PyValueError::new_err("Active snapshot has no SOL 101 result; call solve_sol101 first")
            })?;
        let sc = match subcase_id {
            Some(id) => last.subcases.get(&id).ok_or_else(|| {
                PyValueError::new_err(format!("Subcase {id} not found in active SOL 101 result"))
            })?,
            None => last.first_subcase().ok_or_else(|| {
                PyValueError::new_err("Active SOL 101 result has no subcases")
            })?,
        };

        let mesh = &case.mesh;
        let verts: Vec<[f32; 3]> = mesh
            .coords
            .iter()
            .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
            .collect();
        let mut tris: Vec<[u32; 3]> = Vec::new();
        let mut hexes: Vec<[u32; 8]> = Vec::new();
        let mut tets: Vec<[u32; 4]> = Vec::new();
        let mut quads: Vec<[u32; 4]> = Vec::new();
        for blk in &mesh.blocks {
            for e in 0..blk.num_elems() {
                let ns = blk.nodes_of(e);
                match blk.cell_type {
                    CellType::Hex8 | CellType::Hex20 => {
                        hexes.push([
                            ns[0].0 as u32, ns[1].0 as u32, ns[2].0 as u32, ns[3].0 as u32,
                            ns[4].0 as u32, ns[5].0 as u32, ns[6].0 as u32, ns[7].0 as u32,
                        ]);
                    }
                    CellType::Tet4 | CellType::Tet10 => {
                        tets.push([ns[0].0 as u32, ns[1].0 as u32, ns[2].0 as u32, ns[3].0 as u32]);
                    }
                    CellType::Quad4 | CellType::Quad8 => {
                        quads.push([ns[0].0 as u32, ns[1].0 as u32, ns[2].0 as u32, ns[3].0 as u32]);
                    }
                    CellType::Tri3 | CellType::Tri6 => {
                        tris.push([ns[0].0 as u32, ns[1].0 as u32, ns[2].0 as u32]);
                    }
                    _ => {}
                }
            }
        }
        let mut viz_mesh = if !hexes.is_empty() {
            VizMesh::from_hex8_cells(verts, &hexes)
        } else if !tets.is_empty() {
            VizMesh::from_tet4_cells(verts, &tets)
        } else if !quads.is_empty() {
            VizMesh::from_quad4_cells(verts, &quads)
        } else {
            VizMesh::from_tri3_cells(verts, &tris)
        };

        let n_nodes = mesh.num_nodes();
        let mut disp_frame = Vec::with_capacity(n_nodes);
        let mut umag = Vec::with_capacity(n_nodes);
        let mut umin = f32::INFINITY;
        let mut umax = f32::NEG_INFINITY;
        for i in 0..n_nodes {
            let ux = sc.dof_layout.node_dof(NodeId(i), DofKind::Tx).map(|d| sc.u_full[d]).unwrap_or(0.0);
            let uy = sc.dof_layout.node_dof(NodeId(i), DofKind::Ty).map(|d| sc.u_full[d]).unwrap_or(0.0);
            let uz = sc.dof_layout.node_dof(NodeId(i), DofKind::Tz).map(|d| sc.u_full[d]).unwrap_or(0.0);
            disp_frame.push([(ux * disp_scale) as f32, (uy * disp_scale) as f32, (uz * disp_scale) as f32]);
            let m = (ux * ux + uy * uy + uz * uz).sqrt() as f32;
            umin = umin.min(m);
            umax = umax.max(m);
            umag.push(m);
        }
        if (umax - umin).abs() < 1e-12 {
            umax = umin + 1e-6;
        }
        viz_mesh.disp_frames = vec![disp_frame];
        viz_mesh.frame_times = vec![1.0];
        viz_mesh.scalar_fields.push(VizScalarField {
            name: "Displacement |u|".to_string(),
            unit: "m".to_string(),
            frames: vec![umag],
            min: umin,
            max: umax,
        });

        let scene_title = title.unwrap_or(&case.name);
        let mut scene = VizScene::new(
            &case.name,
            scene_title,
            "FEM · Python SDK",
            3,
            VizSummary {
                model: format!("{} ({} nodes, {} elements)", case.name, mesh.num_nodes(), mesh.num_elements()),
                computed: format!("max |u| = {:.4e}, subcase {}", sc.max_displacement, sc.subcase_id),
                reference: "Exported directly from Rustulation Python SDK".to_string(),
                badge: "SOLVED".to_string(),
                example_cmd: "python3".to_string(),
                vtu_file: None,
            },
        );
        scene.mesh = Some(viz_mesh);
        scene
            .write_json(output_path)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let payload = serde_json::json!({
            "path": output_path,
            "subcase_id": sc.subcase_id,
            "num_nodes": n_nodes,
            "max_displacement": sc.max_displacement,
        });
        serialize_to_py(py, &payload)
    }

    /// Runs a two-stage Explicit Central-Difference Forming -> Lossless Implicit Plastic Springback
    /// workflow directly on the active case (supporting J2 plasticity and lumped mass scaling).
    #[pyo3(signature = (*, num_explicit_steps=800, mass_scale=16.0, rayleigh_alpha=150.0, cfl_safety=0.5, springback_steps=10, ramp_fraction=0.6, subcase_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn run_explicit_springback(
        &self,
        py: Python<'_>,
        num_explicit_steps: usize,
        mass_scale: f64,
        rayleigh_alpha: f64,
        cfl_safety: f64,
        springback_steps: usize,
        ramp_fraction: f64,
        subcase_id: Option<u32>,
    ) -> PyResult<Py<PyAny>> {
        use fem_ir::AnalysisSequence;
        use kernel::data_plane::MatrixStorage;
        use kernel::pass::VersionChain;
        use plugin_fem::{
            assemble_mass_matrix, estimate_critical_time_step, extract_lumped_mass_diag,
            solve_implicit_springback_from_checkpoint, ExplicitDynamicsConfig,
            ExplicitDynamicsSolver, ExtraNeumannLoads, FemAssembler, FemAssemblyConfig,
            FemDynamicEvaluator, ImplicitSpringbackConfig,
        };
        use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};

        let case = (*self.inner.current_case().map_err(diag_to_pyerr)?).clone();
        let (load_set_id, constraint_set_id) = match &case.analysis {
            AnalysisSequence::IndependentCases(cases) => {
                let lc = match subcase_id {
                    Some(id) => cases.iter().find(|c| c.id == id).or_else(|| cases.first()),
                    None => cases.first(),
                }
                .ok_or_else(|| PyValueError::new_err("CaseIR has no load cases"))?;
                (lc.load_set_id, lc.constraint_set_id)
            }
            AnalysisSequence::SequentialSteps(steps) => {
                let st = match subcase_id {
                    Some(id) => steps.iter().find(|s| s.id == id).or_else(|| steps.last()),
                    None => steps.last(),
                }
                .ok_or_else(|| PyValueError::new_err("CaseIR has no sequential steps"))?;
                (st.load_set_id, st.constraint_set_id)
            }
        };

        let out_json = py
            .detach(move || -> kernel::telemetry::KernelResult<serde_json::Value> {
                let mut asm = FemAssembler::new(FemAssemblyConfig {
                    storage: MatrixStorage::General,
                    ..Default::default()
                });
                for (&mid, spec) in &case.materials {
                    let model = plugin_materials::constitutive_model_from_spec(spec)?;
                    asm.register_material(mid, model);
                }
                let phys = asm.assemble_physical_system_with_thermal(
                    &case,
                    load_set_id,
                    &ExtraNeumannLoads::default(),
                    constraint_set_id,
                    None,
                    None,
                    VersionChain::new(),
                )?;
                let mut fixed_dofs = Vec::new();
                if let Some(cid) = constraint_set_id {
                    if let Some(cset) = case.constraint_sets.get(&cid) {
                        for row in &cset.rows {
                            if row.terms.len() == 1 && row.rhs.abs() < 1e-15 {
                                if let Some(d) = phys.dof_layout.node_dof(row.terms[0].node, row.terms[0].dof) {
                                    fixed_dofs.push(d);
                                }
                            }
                        }
                    }
                }
                fixed_dofs.sort_unstable();
                fixed_dofs.dedup();

                let mass = assemble_mass_matrix(&case, &phys.dof_layout, MatrixStorage::General, false)?;
                let m_diag = extract_lumped_mass_diag(&mass, mass_scale)?;
                let dt_crit = estimate_critical_time_step(&case)? * mass_scale.sqrt();
                let dt = cfl_safety.clamp(0.1, 0.9) * dt_crit;
                let t_form = dt * (num_explicit_steps.max(1) as f64);
                let f_peak = phys.f_ext.clone();
                let n = phys.dof_layout.num_dofs();
                let f_ref_norm = f_peak.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
                let ramp_t = (ramp_fraction.clamp(0.1, 1.0) * t_form).max(dt);

                let eval = FemDynamicEvaluator {
                    assembler: &asm,
                    case: &case,
                    physical: &phys,
                };
                let state0 = asm.initial_material_state(&case)?;
                let exp_res = ExplicitDynamicsSolver::new(ExplicitDynamicsConfig {
                    dt,
                    num_steps: num_explicit_steps.max(1),
                    rayleigh_alpha,
                    mass_scale,
                    save_every: (num_explicit_steps / 20).max(1),
                })
                .solve(
                    &eval,
                    &m_diag,
                    &fixed_dofs,
                    &vec![0.0; n],
                    &vec![0.0; n],
                    state0,
                    |t| {
                        let s = (t / ramp_t).clamp(0.0, 1.0);
                        let smooth = s * s * (3.0 - 2.0 * s);
                        f_peak.iter().map(|&v| v * smooth).collect()
                    },
                )?;

                let mut lu = FaerLuSolver::new(FaerLuConfig::default())?;
                let sb_res = solve_implicit_springback_from_checkpoint(
                    &eval,
                    &mut lu,
                    &fixed_dofs,
                    &exp_res.final_checkpoint,
                    &vec![0.0; n],
                    &ImplicitSpringbackConfig {
                        num_steps: springback_steps.max(1),
                        max_iters: 25,
                        rel_tol: 1e-10,
                        abs_tol: 1e-11,
                    },
                )?;

                let max_abs = |v: &[f64]| v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
                let kappa_max = sb_res
                    .final_checkpoint
                    .material_state
                    .blocks
                    .iter()
                    .filter(|b| b.num_vars > 0 && b.num_gp > 0)
                    .map(|b| {
                        let off = (b.num_vars - 1) * b.num_gp;
                        b.data[off..off + b.num_gp]
                            .iter()
                            .copied()
                            .fold(0.0_f64, f64::max)
                    })
                    .fold(0.0_f64, f64::max);

                Ok(serde_json::json!({
                    "dt_explicit": dt,
                    "explicit_steps": num_explicit_steps,
                    "springback_steps": springback_steps,
                    "u_formed": exp_res.final_checkpoint.u,
                    "u_springback": sb_res.final_checkpoint.u,
                    "springback_delta_u": sb_res.springback_delta_u,
                    "max_disp_formed": max_abs(&exp_res.final_checkpoint.u),
                    "max_disp_permanent": max_abs(&sb_res.final_checkpoint.u),
                    "max_rebound": max_abs(&sb_res.springback_delta_u),
                    "max_kappa": kappa_max,
                    "rel_residual": sb_res.max_free_residual / f_ref_norm,
                }))
            })
            .map_err(diag_to_pyerr)?;

        serialize_to_py(py, &out_json)
    }

    /// Runs `SOL 400` true nonlinear implicit dynamics (`Generalized-alpha`, `HHT-alpha`, or
    /// `Newmark-beta`) with optional `NLGEOM` large deformations and lossless JSON restart
    /// checkpointing (`checkpoint_in` / `checkpoint_out`).
    #[pyo3(signature = (*, dt=0.01, num_steps=50, rho_inf=0.9, integrator="generalized_alpha", nlgeom=true, rayleigh_alpha=0.0, rayleigh_beta=0.0, load_ramp_time=0.0, coupled_mass=false, checkpoint_in=None, checkpoint_out=None, subcase_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve_nonlinear_dynamic(
        &self,
        py: Python<'_>,
        dt: f64,
        num_steps: usize,
        rho_inf: f64,
        integrator: &str,
        nlgeom: bool,
        rayleigh_alpha: f64,
        rayleigh_beta: f64,
        load_ramp_time: f64,
        coupled_mass: bool,
        checkpoint_in: Option<String>,
        checkpoint_out: Option<String>,
        subcase_id: Option<u32>,
    ) -> PyResult<Py<PyAny>> {
        use fem_ir::AnalysisSequence;
        use kernel::data_plane::MatrixStorage;
        use kernel::pass::VersionChain;
        use plugin_fem::{
            assemble_mass_matrix, ExtraNeumannLoads, FemAssembler, FemAssemblyConfig,
            FemDynamicEvaluator, GeneralizedAlphaParams, NonlinearDynamicCheckpoint,
            NonlinearDynamicsConfig, NonlinearDynamicsSolver,
        };
        use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};

        let mut case = (*self.inner.current_case().map_err(diag_to_pyerr)?).clone();
        case.nlgeom = nlgeom;

        let (load_set_id, constraint_set_id) = match &case.analysis {
            AnalysisSequence::IndependentCases(cases) => {
                let lc = match subcase_id {
                    Some(id) => cases.iter().find(|c| c.id == id).or_else(|| cases.first()),
                    None => cases.first(),
                }
                .ok_or_else(|| PyValueError::new_err("CaseIR has no load cases"))?;
                (lc.load_set_id, lc.constraint_set_id)
            }
            AnalysisSequence::SequentialSteps(steps) => {
                let st = match subcase_id {
                    Some(id) => steps.iter().find(|s| s.id == id).or_else(|| steps.last()),
                    None => steps.last(),
                }
                .ok_or_else(|| PyValueError::new_err("CaseIR has no sequential steps"))?;
                (st.load_set_id, st.constraint_set_id)
            }
        };

        let int_params = match integrator.trim().to_ascii_lowercase().as_str() {
            "generalized_alpha" | "gen_alpha" | "alpha" => {
                GeneralizedAlphaParams::from_spectral_radius(rho_inf).map_err(diag_to_pyerr)?
            }
            "hht" | "hht_alpha" => {
                let alpha_hht = -(1.0 - rho_inf).clamp(0.0, 1.0 / 3.0);
                GeneralizedAlphaParams::hht(alpha_hht).map_err(diag_to_pyerr)?
            }
            "newmark" | "newmark_beta" => {
                GeneralizedAlphaParams::newmark(0.25, 0.5).map_err(diag_to_pyerr)?
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown integrator {other:?} (expected 'generalized_alpha', 'hht', or 'newmark')"
                )));
            }
        };

        let out_json = py
            .detach(move || -> kernel::telemetry::KernelResult<serde_json::Value> {
                let mut asm = FemAssembler::new(FemAssemblyConfig {
                    storage: MatrixStorage::General,
                    ..Default::default()
                });
                for (&mid, spec) in &case.materials {
                    let model = plugin_materials::constitutive_model_from_spec(spec)?;
                    asm.register_material(mid, model);
                }
                let phys = asm.assemble_physical_system_with_thermal(
                    &case,
                    load_set_id,
                    &ExtraNeumannLoads::default(),
                    constraint_set_id,
                    None,
                    None,
                    VersionChain::new(),
                )?;
                let mut fixed_dofs = Vec::new();
                if let Some(cid) = constraint_set_id {
                    if let Some(cset) = case.constraint_sets.get(&cid) {
                        for row in &cset.rows {
                            if row.terms.len() == 1 && row.rhs.abs() < 1e-15 {
                                if let Some(d) =
                                    phys.dof_layout.node_dof(row.terms[0].node, row.terms[0].dof)
                                {
                                    fixed_dofs.push(d);
                                }
                            }
                        }
                    }
                }
                fixed_dofs.sort_unstable();
                fixed_dofs.dedup();

                let mass =
                    assemble_mass_matrix(&case, &phys.dof_layout, MatrixStorage::General, coupled_mass)?;
                let k0_opt = if rayleigh_beta > 0.0 {
                    Some(&phys.stiffness)
                } else {
                    None
                };
                let f_peak = phys.f_ext.clone();
                let n = phys.dof_layout.num_dofs();
                let eval = FemDynamicEvaluator {
                    assembler: &asm,
                    case: &case,
                    physical: &phys,
                };
                let solver = FaerLuSolver::new(FaerLuConfig::default())?;
                let dyn_solver = NonlinearDynamicsSolver::new(NonlinearDynamicsConfig {
                    integrator: int_params,
                    dt,
                    num_steps: num_steps.max(1),
                    rayleigh_alpha,
                    rayleigh_beta,
                    ..Default::default()
                });
                let load_fn = |t: f64| -> Vec<f64> {
                    if load_ramp_time <= 0.0 {
                        f_peak.clone()
                    } else {
                        let s = (t / load_ramp_time).clamp(0.0, 1.0);
                        f_peak.iter().map(|&v| v * s).collect()
                    }
                };
                let res = if let Some(in_path) = checkpoint_in.as_deref() {
                    let ckpt = NonlinearDynamicCheckpoint::load_json(in_path)?;
                    dyn_solver.resume_from_checkpoint(
                        &eval,
                        &mass,
                        k0_opt,
                        &fixed_dofs,
                        ckpt,
                        load_fn,
                        &solver,
                    )?
                } else {
                    let state0 = asm.initial_material_state(&case)?;
                    dyn_solver.solve(
                        &eval,
                        &mass,
                        k0_opt,
                        &fixed_dofs,
                        vec![0.0; n],
                        vec![0.0; n],
                        state0,
                        load_fn,
                        &solver,
                    )?
                };
                if let Some(out_path) = checkpoint_out.as_deref() {
                    res.final_checkpoint.save_json(out_path)?;
                }

                let max_disp = res
                    .final_checkpoint
                    .u
                    .iter()
                    .map(|x| x.abs())
                    .fold(0.0_f64, f64::max);
                let max_ke = res
                    .steps
                    .iter()
                    .map(|s| s.kinetic_energy)
                    .fold(0.0_f64, f64::max);
                let times: Vec<f64> = res.steps.iter().map(|s| s.time).collect();
                let ke_history: Vec<f64> = res.steps.iter().map(|s| s.kinetic_energy).collect();
                Ok(serde_json::json!({
                    "num_steps": res.steps.len(),
                    "final_step": res.final_checkpoint.step,
                    "final_time": res.final_checkpoint.time,
                    "u": res.final_checkpoint.u,
                    "v": res.final_checkpoint.v,
                    "a": res.final_checkpoint.a,
                    "times": times,
                    "kinetic_energy": ke_history,
                    "max_disp": max_disp,
                    "max_kinetic_energy": max_ke,
                    "total_iterations": res.total_iterations,
                    "total_cutbacks": res.total_cutbacks,
                    "max_rel_residual": res.max_rel_residual,
                    "checkpoint_out": checkpoint_out,
                }))
            })
            .map_err(diag_to_pyerr)?;

        serialize_to_py(py, &out_json)
    }

    /// Runs two-way coupled thermo-mechanical / thermo-plastic incremental analysis
    /// (Taylor–Quinney inelastic dissipation heating + thermal expansion feedback).
    #[pyo3(signature = (*, dt=0.1, num_steps=10, t_init=293.15, t_ref=None, taylor_quinney=0.9, fixed_temp_nodes=None, nlgeom=false, load_targets=None, subcase_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve_coupled_thermo_plastic(
        &self,
        py: Python<'_>,
        dt: f64,
        num_steps: usize,
        t_init: f64,
        t_ref: Option<f64>,
        taylor_quinney: f64,
        fixed_temp_nodes: Option<Vec<(usize, f64)>>,
        nlgeom: bool,
        load_targets: Option<Vec<f64>>,
        subcase_id: Option<u32>,
    ) -> PyResult<Py<PyAny>> {
        use fem_ir::{AnalysisSequence, NodeId, ThermalBoundarySet, ThermalDirichletBc};
        use kernel::data_plane::MatrixStorage;
        use plugin_fem::{
            solve_coupled_thermo_mechanical, CoupledThermoMechConfig, FemAssembler,
            FemAssemblyConfig,
        };
        use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};

        let mut case = (*self.inner.current_case().map_err(diag_to_pyerr)?).clone();
        case.nlgeom = nlgeom;
        let n_nodes = case.mesh.num_nodes();

        let constraint_set_id = match &case.analysis {
            AnalysisSequence::IndependentCases(cases) => match subcase_id {
                Some(id) => cases.iter().find(|c| c.id == id).or_else(|| cases.first()),
                None => cases.first(),
            }
            .and_then(|lc| lc.constraint_set_id),
            AnalysisSequence::SequentialSteps(steps) => match subcase_id {
                Some(id) => steps.iter().find(|s| s.id == id).or_else(|| steps.last()),
                None => steps.last(),
            }
            .and_then(|st| st.constraint_set_id),
        };

        let targets = load_targets.unwrap_or_else(|| {
            let ns = num_steps.max(1);
            (1..=ns).map(|i| i as f64 / ns as f64).collect()
        });
        let eff_t_ref = t_ref.unwrap_or(t_init);

        let out_json = py
            .detach(move || -> kernel::telemetry::KernelResult<serde_json::Value> {
                let mut asm = FemAssembler::new(FemAssemblyConfig {
                    storage: MatrixStorage::General,
                    ..Default::default()
                });
                for (&mid, spec) in &case.materials {
                    let model = plugin_materials::constitutive_model_from_spec(spec)?;
                    asm.register_material(mid, model);
                }
                let phys = asm.assemble_physical_system_with_thermal(
                    &case,
                    None,
                    &plugin_fem::ExtraNeumannLoads::default(),
                    constraint_set_id,
                    None,
                    None,
                    kernel::pass::VersionChain::new(),
                )?;
                let layout = &phys.dof_layout;
                let mut fixed_dofs = Vec::new();
                if let Some(cid) = constraint_set_id {
                    if let Some(cset) = case.constraint_sets.get(&cid) {
                        for row in &cset.rows {
                            if row.terms.len() == 1 {
                                if let Some(d) = layout.node_dof(row.terms[0].node, row.terms[0].dof)
                                {
                                    fixed_dofs.push((d, row.rhs));
                                }
                            }
                        }
                    }
                }
                let mut bc_set = ThermalBoundarySet::default();
                if let Some(fixed_t) = fixed_temp_nodes {
                    for (nid, temp) in fixed_t {
                        if nid < n_nodes {
                            bc_set.dirichlet.push(ThermalDirichletBc {
                                node: NodeId(nid),
                                temperature: temp,
                            });
                        }
                    }
                }
                let init_temps = vec![t_init; n_nodes];
                let solver = FaerLuSolver::new(FaerLuConfig::default())?;
                let res = solve_coupled_thermo_mechanical(
                    &case,
                    &asm,
                    &bc_set,
                    &init_temps,
                    &fixed_dofs,
                    &targets,
                    CoupledThermoMechConfig {
                        dt,
                        num_steps: targets.len(),
                        taylor_quinney_fraction: taylor_quinney,
                        t_ref: eff_t_ref,
                        ..Default::default()
                    },
                    &solver,
                )?;
                let max_disp = res
                    .final_u
                    .iter()
                    .map(|x| x.abs())
                    .fold(0.0_f64, f64::max);
                let max_temp = res
                    .final_temperatures
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let max_kappa = res.steps.last().map(|s| s.max_kappa).unwrap_or(0.0);
                let step_summaries: Vec<serde_json::Value> = res
                    .steps
                    .iter()
                    .map(|s| {
                        serde_json::json!({
                            "step": s.step,
                            "time": s.time,
                            "load_factor": s.load_factor,
                            "max_kappa": s.max_kappa,
                            "max_temp": s.temperatures.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                            "plastic_heat_power": s.total_plastic_heat_power,
                        })
                    })
                    .collect();
                Ok(serde_json::json!({
                    "num_steps": res.steps.len(),
                    "u": res.final_u,
                    "temperatures": res.final_temperatures,
                    "max_disp": max_disp,
                    "max_temp": max_temp,
                    "delta_temp": max_temp - t_init,
                    "max_kappa": max_kappa,
                    "steps": step_summaries,
                }))
            })
            .map_err(diag_to_pyerr)?;

        serialize_to_py(py, &out_json)
    }

    /// Validates a `WorkflowSpec` JSON string or dict against its declared or overridden `ExecutionTier`.
    #[pyo3(signature = (spec, target_tier=None))]
    fn validate_workflow(
        &self,
        py: Python<'_>,
        spec: &Bound<'_, PyAny>,
        target_tier: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        validate_workflow_fn(py, spec, target_tier)
    }

    /// Freezes a pure-Rust `WorkflowSpec` into `ExecutionTier::Portable` JSON (optionally saving to `output_path`).
    #[pyo3(signature = (spec, output_path=None))]
    fn freeze_portable_workflow(
        &self,
        py: Python<'_>,
        spec: &Bound<'_, PyAny>,
        output_path: Option<&str>,
    ) -> PyResult<String> {
        freeze_portable_workflow_fn(py, spec, output_path)
    }

    /// Replays a frozen `ExecutionTier::Portable` `WorkflowSpec` (JSON string, dict, or `.json` file path)
    /// completely in pure Rust via `control::PortableExecutor` without invoking Python!
    #[pyo3(signature = (spec_or_path, base_dir=None))]
    fn replay_portable_workflow(
        &self,
        py: Python<'_>,
        spec_or_path: &Bound<'_, PyAny>,
        base_dir: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        replay_portable_workflow_fn(py, spec_or_path, base_dir)
    }

    /// Returns solver cache hit/miss and eviction statistics.
    fn solver_cache_stats(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serialize_to_py(py, &self.inner.solver_cache().stats())
    }

    /// Executes a single registered fine-grained `OperatorRegistry` operator on this session
    /// and `state_bag`, releasing the Python GIL via `py.detach` (§8.5).
    #[pyo3(signature = (op_id, state_bag, inputs=None, params=None, outputs=None))]
    fn run_op(
        &mut self,
        py: Python<'_>,
        op_id: &str,
        state_bag: &mut PyStateBag,
        inputs: Option<&Bound<'_, PyAny>>,
        params: Option<&Bound<'_, PyAny>>,
        outputs: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let in_map: BTreeMap<String, String> = match inputs {
            Some(obj) => py_to_deserialize(py, obj)?,
            None => BTreeMap::new(),
        };
        let param_val: serde_json::Value = match params {
            Some(obj) => py_to_deserialize(py, obj)?,
            None => serde_json::json!({}),
        };
        let out_map: BTreeMap<String, String> = match outputs {
            Some(obj) => py_to_deserialize(py, obj)?,
            None => BTreeMap::new(),
        };
        let op_id_owned = op_id.to_string();
        let budget = self.inner.budget().clone();
        let cancel = CancellationToken::with_budget(&budget);

        let result_val = py
            .detach(|| -> kernel::telemetry::KernelResult<serde_json::Value> {
                let registry = builtin_operator_registry();
                let op = registry.get(&op_id_owned).ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::PLUGIN_NOT_FOUND,
                        format!("Operator '{op_id_owned}' is not registered in OperatorRegistry"),
                    )
                })?;
                let mut ctx = OperatorContext::with_host(
                    Some(&mut self.inner),
                    &mut state_bag.inner,
                    &in_map,
                    &param_val,
                    &out_map,
                    &cancel,
                );
                op.execute(&mut ctx)
            })
            .map_err(diag_to_pyerr)?;

        serialize_to_py(py, &result_val)
    }

    /// Resolves `(subcase_id, optional_preload_subcase_id)` iteration list for `ForEachSubcase`.
    #[pyo3(signature = (subcases=None, selection="all"))]
    fn resolve_subcase_iterations(
        &self,
        subcases: Option<Vec<u32>>,
        selection: &str,
    ) -> PyResult<Vec<(u32, Option<u32>)>> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let iters = resolve_subcase_iterations(case, subcases.as_deref(), selection)
            .map_err(diag_to_pyerr)?;
        Ok(iters
            .into_iter()
            .map(|(lc, pre)| (lc.id, pre.map(|p| p.id)))
            .collect())
    }

    /// Sets the active subcase (and optional preload subcase for SOL 105) inside `state_bag`.
    #[pyo3(signature = (state_bag, subcase_id, preload_subcase_id=None, attempt_id=0))]
    fn set_active_subcase(
        &self,
        state_bag: &mut PyStateBag,
        subcase_id: u32,
        preload_subcase_id: Option<u32>,
        attempt_id: u64,
    ) -> PyResult<()> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let all = resolve_subcase_iterations(case, None, "all").map_err(diag_to_pyerr)?;
        let lc = all
            .iter()
            .find(|(c, _)| c.id == subcase_id)
            .map(|(c, _)| c.clone())
            .ok_or_else(|| PyValueError::new_err(format!("Subcase {subcase_id} not found")))?;
        let preload_lc = match preload_subcase_id {
            Some(pid) => Some(
                all.iter()
                    .find(|(c, _)| c.id == pid)
                    .map(|(c, _)| c.clone())
                    .ok_or_else(|| {
                        PyValueError::new_err(format!("Preload subcase {pid} not found"))
                    })?,
            ),
            None => None,
        };
        state_bag.inner.insert(
            SLOT_ACTIVE_SUBCASE,
            Arc::new(ActiveSubcaseArtifact {
                subcase_id: lc.id,
                load_case: lc,
                preload_load_case: preload_lc,
                attempt_id,
                start_instant: std::time::Instant::now(),
            }),
        );
        Ok(())
    }

    /// Begins a transactional SOL 101 attempt in Python Eager mode: allocates a monotonic
    /// `attempt_id`, validates candidate `SubcaseSolveConfig` up front (recording
    /// `last_failed_attempt` on rejection without mutating snapshot state), and records
    /// `AttemptIdArtifact` in `state_bag`.
    #[pyo3(signature = (
        state_bag,
        subcases=None,
        constraint="elimination",
        penalty_alpha=1e8,
        penalty_cond_warn=1e10,
        solver="faer_llt",
        precond="identity",
        tol=1e-10,
        max_iters=1000,
        restart=50,
        deterministic=false,
        enable_local_rotation=true,
        enable_auto_spc=false,
        auto_spc_tol=1e-12,
        enable_scaling=false,
        enable_reordering=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn begin_sol101_attempt(
        &mut self,
        state_bag: &mut PyStateBag,
        subcases: Option<Vec<u32>>,
        constraint: &str,
        penalty_alpha: f64,
        penalty_cond_warn: f64,
        solver: &str,
        precond: &str,
        tol: f64,
        max_iters: usize,
        restart: usize,
        deterministic: bool,
        enable_local_rotation: bool,
        enable_auto_spc: bool,
        auto_spc_tol: f64,
        enable_scaling: bool,
        enable_reordering: bool,
    ) -> PyResult<u64> {
        let attempt_id = self.inner.allocate_attempt_id();
        let current_case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let target_ids = match subcases {
            Some(ids) => ids,
            None => all_subcase_ids(current_case),
        };
        let cfg = build_subcase_solve_config(
            constraint,
            penalty_alpha,
            penalty_cond_warn,
            solver,
            precond,
            tol,
            max_iters,
            restart,
            deterministic,
            enable_local_rotation,
            enable_auto_spc,
            auto_spc_tol,
            enable_scaling,
            enable_reordering,
        )?;
        let mut attempted_configs = BTreeMap::new();
        for &id in &target_ids {
            attempted_configs.insert(id, cfg.clone());
        }
        if let Err(err) = validate_subcase_solve_config(&cfg) {
            self.inner
                .record_failed_attempt(attempt_id, target_ids, attempted_configs, &err);
            return Err(diag_to_pyerr(err));
        }
        state_bag.inner.insert(
            SLOT_SOL101_ATTEMPT_ID,
            Arc::new(AttemptIdArtifact {
                attempt_id,
                start_instant: std::time::Instant::now(),
            }),
        );
        Ok(attempt_id)
    }

    /// Records a failed mid-pipeline SOL 101 attempt in Python Eager mode without touching
    /// the active snapshot's accepted `solve_configs` or `last_result`.
    #[pyo3(signature = (
        attempt_id,
        subcases,
        error_code,
        error_message,
        constraint="elimination",
        penalty_alpha=1e8,
        penalty_cond_warn=1e10,
        solver="faer_llt",
        precond="identity",
        tol=1e-10,
        max_iters=1000,
        restart=50,
        deterministic=false,
        enable_local_rotation=true,
        enable_auto_spc=false,
        auto_spc_tol=1e-12,
        enable_scaling=false,
        enable_reordering=false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn record_sol101_attempt_failure(
        &mut self,
        attempt_id: u64,
        subcases: Vec<u32>,
        error_code: &str,
        error_message: &str,
        constraint: &str,
        penalty_alpha: f64,
        penalty_cond_warn: f64,
        solver: &str,
        precond: &str,
        tol: f64,
        max_iters: usize,
        restart: usize,
        deterministic: bool,
        enable_local_rotation: bool,
        enable_auto_spc: bool,
        auto_spc_tol: f64,
        enable_scaling: bool,
        enable_reordering: bool,
    ) -> PyResult<()> {
        let cfg = build_subcase_solve_config(
            constraint,
            penalty_alpha,
            penalty_cond_warn,
            solver,
            precond,
            tol,
            max_iters,
            restart,
            deterministic,
            enable_local_rotation,
            enable_auto_spc,
            auto_spc_tol,
            enable_scaling,
            enable_reordering,
        )?;
        let mut attempted_configs = BTreeMap::new();
        for &id in &subcases {
            attempted_configs.insert(id, cfg.clone());
        }
        let diag = DiagnosticError::new(
            ErrorDomain::PLUGIN,
            error_code.to_string(),
            error_message.to_string(),
        );
        self.inner
            .record_failed_attempt(attempt_id, subcases, attempted_configs, &diag);
        Ok(())
    }

    /// Selects node indices satisfying a declarative L2 `GeometryPredicate` dict.
    fn select_nodes(&self, py: Python<'_>, predicate: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let pred: kits::spatial::GeometryPredicate = py_to_deserialize(py, predicate)?;
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let set = case.mesh.select_nodes(&pred).map_err(diag_to_pyerr)?;
        Ok(set.as_slice().to_vec())
    }

    /// Selects flat element indices satisfying a declarative L2 `GeometryPredicate` dict
    /// under `mode` (`"centroid"`, `"all_nodes"`, or `"any_node"`).
    #[pyo3(signature = (predicate, mode="centroid"))]
    fn select_elements(
        &self,
        py: Python<'_>,
        predicate: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<Vec<usize>> {
        let pred: kits::spatial::GeometryPredicate = py_to_deserialize(py, predicate)?;
        let sel_mode = match mode.trim().to_ascii_lowercase().as_str() {
            "centroid" => fem_ir::SelectionMode::Centroid,
            "all_nodes" | "all" => fem_ir::SelectionMode::AllNodes,
            "any_node" | "any" => fem_ir::SelectionMode::AnyNode,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown selection mode '{other}' (expected 'centroid', 'all_nodes', or 'any_node')"
                )))
            }
        };
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let set = case
            .mesh
            .select_elements(&pred, sel_mode)
            .map_err(diag_to_pyerr)?;
        Ok(set.as_slice().to_vec())
    }

    /// Returns `(N_elem, 3)` geometric centroids for all elements in flat block order.
    fn element_centroids(&self) -> PyResult<Vec<[f64; 3]>> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        Ok(case.mesh.element_centroids())
    }

    /// Returns geometric measures (length/area/volume) for all elements in flat block order.
    fn element_measures(&self) -> PyResult<Vec<f64>> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        Ok(case.mesh.element_measures())
    }

    /// Integrates a per-element scalar field over `elem_indices`: `\sum_{e \in \Omega} |K_e| * f_e`.
    fn integrate_elements(&self, elem_indices: Vec<usize>, values: Vec<f64>) -> PyResult<f64> {
        let case = self.inner.current_case().map_err(diag_to_pyerr)?;
        let set = kernel::selection::EntitySet::new(
            kernel::data_plane::LocationTag::new("Element"),
            elem_indices,
        );
        case.mesh
            .integrate_element_scalar(&set, &values)
            .map_err(diag_to_pyerr)
    }
}

/// Top-level PyO3 function validating a `WorkflowSpec` JSON/dict.
#[pyfunction(name = "validate_workflow")]
#[pyo3(signature = (spec, target_tier=None))]
pub fn validate_workflow_fn(
    py: Python<'_>,
    spec: &Bound<'_, PyAny>,
    target_tier: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let wf: WorkflowSpec = py_to_deserialize(py, spec)?;
    let validator = WorkflowValidator::new();
    let tier = match target_tier {
        Some(t) => parse_execution_tier(t)?,
        None => wf.tier,
    };
    let report = validator
        .validate_for_tier(&wf, tier)
        .map_err(diag_to_pyerr)?;
    serialize_to_py(py, &report)
}

/// Top-level PyO3 function freezing a `WorkflowSpec` to `ExecutionTier::Portable` JSON.
#[pyfunction(name = "freeze_portable_workflow")]
#[pyo3(signature = (spec, output_path=None))]
pub fn freeze_portable_workflow_fn(
    py: Python<'_>,
    spec: &Bound<'_, PyAny>,
    output_path: Option<&str>,
) -> PyResult<String> {
    let wf: WorkflowSpec = py_to_deserialize(py, spec)?;
    let validator = WorkflowValidator::new();
    let frozen = validator.freeze_to_portable(&wf).map_err(diag_to_pyerr)?;
    let json = frozen.to_json_pretty().map_err(diag_to_pyerr)?;
    if let Some(p) = output_path {
        frozen.save_path(Path::new(p)).map_err(diag_to_pyerr)?;
    }
    Ok(json)
}

/// Top-level PyO3 function replaying a frozen `ExecutionTier::Portable` workflow purely in Rust.
#[pyfunction(name = "replay_portable_workflow")]
#[pyo3(signature = (spec_or_path, base_dir=None))]
pub fn replay_portable_workflow_fn(
    py: Python<'_>,
    spec_or_path: &Bound<'_, PyAny>,
    base_dir: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let (wf, inferred_base) = if let Ok(s) = spec_or_path.extract::<String>() {
        let p = Path::new(&s);
        if !s.trim_start().starts_with('{') && p.exists() {
            let loaded = WorkflowSpec::load_path(p).map_err(diag_to_pyerr)?;
            (loaded, p.parent().map(|d| d.to_path_buf()))
        } else {
            let parsed = WorkflowSpec::from_json(&s).map_err(diag_to_pyerr)?;
            (parsed, None)
        }
    } else {
        let parsed: WorkflowSpec = py_to_deserialize(py, spec_or_path)?;
        (parsed, None)
    };

    let eff_base = base_dir
        .map(|d| Path::new(d).to_path_buf())
        .or(inferred_base);

    let executor = PortableExecutor::new();
    let report = py
        .detach(|| executor.execute(&wf, eff_base.as_deref(), None))
        .map_err(diag_to_pyerr)?;

    let mut subcase_summaries = Vec::new();
    if let Some(solve) = &report.last_solve {
        for sc in solve.subcases.values() {
            subcase_summaries.push(serde_json::json!({
                "subcase_id": sc.subcase_id,
                "attempt_id": sc.attempt_id,
                "max_displacement": sc.max_displacement,
                "max_displacement_ext_node": sc.max_displacement_ext_node,
                "max_von_mises": sc.max_von_mises,
                "max_von_mises_ext_elem": sc.max_von_mises_ext_elem,
                "equilibrium_force_error": sc.equilibrium.force_error,
                "equilibrium_moment_error": sc.equilibrium.moment_error,
                "max_constraint_residual": sc.max_constraint_residual,
                "backward_error": sc.backward_error,
            }));
        }
    }

    let mut sol103_summaries = Vec::new();
    if let Some(s103) = &report.last_sol103 {
        for sc in s103.subcases.values() {
            sol103_summaries.push(serde_json::json!({
                "subcase_id": sc.subcase_id,
                "coupled_mass": sc.coupled_mass,
                "num_modes": sc.modes.len(),
                "frequencies_hz": sc.frequencies_hz(),
                "eigenvalues": sc.eigenvalues(),
                "max_eigen_residual": sc.max_eigen_residual,
            }));
        }
    }
    let mut sol105_summaries = Vec::new();
    if let Some(s105) = &report.last_sol105 {
        for sc in s105.subcases.values() {
            sol105_summaries.push(serde_json::json!({
                "subcase_id": sc.subcase_id,
                "preload_subcase_id": sc.preload_subcase_id,
                "num_modes": sc.modes.len(),
                "buckling_factors": sc.buckling_factors(),
                "max_eigen_residual": sc.max_eigen_residual,
            }));
        }
    }
    let sol106_summary = report.last_sol106.as_ref().map(|s106| {
        serde_json::json!({
            "final_load_factor": s106.final_load_factor,
            "increments": s106.increments.len(),
            "total_iterations": s106.total_iterations,
            "total_cutbacks": s106.total_cutbacks,
            "max_displacement": s106.fields.max_displacement,
            "max_kappa": s106.fields.max_kappa,
            "equilibrium_force_error": s106.fields.equilibrium.force_error,
        })
    });
    let mut sol108_summaries = Vec::new();
    if let Some(s108) = &report.last_sol108 {
        for sc in s108.subcases.values() {
            sol108_summaries.push(serde_json::json!({
                "subcase_id": sc.subcase_id,
                "method": sc.method,
                "num_frequencies": sc.responses.len(),
                "frequencies_hz": sc.frequencies_hz(),
                "peak_displacement_mag": sc.peak_displacement_mag,
                "peak_frequency_hz": sc.peak_frequency_hz,
                "max_backward_error": sc.max_backward_error,
            }));
        }
    }
    let mut sol111_summaries = Vec::new();
    if let Some(s111) = &report.last_sol111 {
        for sc in s111.subcases.values() {
            sol111_summaries.push(serde_json::json!({
                "subcase_id": sc.subcase_id,
                "method": sc.method,
                "num_modes_used": sc.num_modes_used,
                "modal_frequencies_hz": sc.modal_frequencies_hz,
                "num_frequencies": sc.responses.len(),
                "frequencies_hz": sc.frequencies_hz(),
                "peak_displacement_mag": sc.peak_displacement_mag,
                "peak_frequency_hz": sc.peak_frequency_hz,
                "max_backward_error": sc.max_backward_error,
            }));
        }
    }

    let mut sol109_summaries = Vec::new();
    if let Some(s109) = &report.last_sol109 {
        for sc in s109.subcases.values() {
            sol109_summaries.push(serde_json::json!({
                "subcase_id": sc.subcase_id,
                "method": sc.method,
                "total_steps_executed": sc.total_steps_executed,
                "num_recorded_steps": sc.steps.len(),
                "factorizations": sc.factorizations,
                "peak_displacement": sc.peak_displacement,
                "peak_time": sc.peak_time,
            }));
        }
    }

    let mut sol112_summaries = Vec::new();
    if let Some(s112) = &report.last_sol112 {
        for sc in s112.subcases.values() {
            sol112_summaries.push(serde_json::json!({
                "subcase_id": sc.subcase_id,
                "method": sc.method,
                "num_modes_used": sc.num_modes_used,
                "modal_frequencies_hz": sc.modal_frequencies_hz,
                "total_steps_executed": sc.total_steps_executed,
                "num_recorded_steps": sc.steps.len(),
                "peak_displacement": sc.peak_displacement,
                "peak_time": sc.peak_time,
            }));
        }
    }

    let payload = serde_json::json!({
        "workflow_name": report.workflow_name,
        "executed_nodes": report.executed_nodes,
        "final_snapshot": report.final_snapshot.0,
        "subcases": subcase_summaries,
        "sol103": sol103_summaries,
        "sol105": sol105_summaries,
        "sol106": sol106_summary,
        "sol108": sol108_summaries,
        "sol109": sol109_summaries,
        "sol111": sol111_summaries,
        "sol112": sol112_summaries,
        "target_evaluations": report.target_evaluations,
        "catalog": report.catalog,
        "op_outputs": report.op_outputs,
    });
    serialize_to_py(py, &payload)
}

fn write_subcase_to_vtu_sink(
    sc: &SubcaseResult,
    branch_id: &str,
    step_id: u32,
    include_smoothed: bool,
    sink: &mut VtuPvdSink,
) -> kernel::telemetry::KernelResult<()> {
    let node_key = ResultKey {
        branch_id: branch_id.to_string(),
        subcase_id: sc.subcase_id,
        step_id,
        location: LocationKind::Node.to_tag(),
    };
    sink.write_field(&node_key, &sc.displacement_field)?;
    sink.write_field(&node_key, &sc.reaction_field)?;

    let elem_key = ResultKey {
        branch_id: branch_id.to_string(),
        subcase_id: sc.subcase_id,
        step_id,
        location: LocationKind::ElementCenter.to_tag(),
    };
    sink.write_field(&elem_key, &sc.stress_elem_field)?;
    sink.write_field(&elem_key, &sc.von_mises_elem_field)?;

    let gp_key = ResultKey {
        branch_id: branch_id.to_string(),
        subcase_id: sc.subcase_id,
        step_id,
        location: LocationKind::GaussPoint.to_tag(),
    };
    sink.write_field(&gp_key, &sc.stress_gp_field)?;
    sink.write_field(&gp_key, &sc.strain_gp_field)?;

    if include_smoothed {
        for (&PropertyId(pid), buf) in &sc.smoothed_stress_by_property {
            let sm_key = ResultKey {
                branch_id: branch_id.to_string(),
                subcase_id: sc.subcase_id,
                step_id,
                location: LocationTag::new(format!("{LOC_NODE_SMOOTHED}:prop_{pid}")),
            };
            sink.write_field(&sm_key, buf)?;
        }
    }
    Ok(())
}

fn interaction_record_to_json(rec: &InteractionRecord) -> serde_json::Value {
    let payload: serde_json::Value =
        serde_json::from_str(&rec.payload_json).unwrap_or_else(|_| serde_json::json!({}));
    serde_json::json!({
        "id": rec.id,
        "session_id": rec.session_id,
        "seq": rec.seq,
        "timestamp": rec.timestamp,
        "actor": rec.actor,
        "kind": rec.kind,
        "summary": rec.summary,
        "payload": payload,
        "payload_json": rec.payload_json,
        "snapshot_id": rec.snapshot_id,
    })
}

fn all_subcase_ids(case: &fem_ir::CaseIR) -> Vec<u32> {
    match &case.analysis {
        AnalysisSequence::IndependentCases(lcs) => lcs.iter().map(|c| c.id).collect(),
        AnalysisSequence::SequentialSteps(steps) => steps.iter().map(|s| s.id).collect(),
    }
}

fn parse_execution_tier(s: &str) -> PyResult<ExecutionTier> {
    match s.trim().to_ascii_lowercase().as_str() {
        "eager" => Ok(ExecutionTier::Eager),
        "traceable" => Ok(ExecutionTier::Traceable),
        "portable" => Ok(ExecutionTier::Portable),
        other => Err(PyValueError::new_err(format!(
            "Unknown ExecutionTier '{other}' (expected 'eager', 'traceable', or 'portable')"
        ))),
    }
}

fn parse_entity_kind(s: &str) -> PyResult<EntityKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "material" => Ok(EntityKind::Material),
        "property" => Ok(EntityKind::Property),
        "region" => Ok(EntityKind::Region),
        "constraint_set" | "bc" | "boundary" => Ok(EntityKind::ConstraintSet),
        "load_set" | "load" => Ok(EntityKind::LoadSet),
        "subcase" => Ok(EntityKind::Subcase),
        other => Err(PyValueError::new_err(format!(
            "Unknown EntityKind '{other}' (expected material|property|region|constraint_set|load_set|subcase)"
        ))),
    }
}

fn parse_entity_selector(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<EntitySelector> {
    if let Ok(s) = obj.extract::<String>() {
        return Ok(EntitySelector::Name(s));
    }
    if let Ok(id) = obj.extract::<i64>() {
        return Ok(EntitySelector::ExternalId(id));
    }
    py_to_deserialize(py, obj)
}

#[allow(clippy::too_many_arguments)]
fn build_subcase_solve_config(
    constraint: &str,
    penalty_alpha: f64,
    penalty_cond_warn: f64,
    solver: &str,
    precond: &str,
    tol: f64,
    max_iters: usize,
    restart: usize,
    deterministic: bool,
    enable_local_rotation: bool,
    enable_auto_spc: bool,
    auto_spc_tol: f64,
    enable_scaling: bool,
    enable_reordering: bool,
) -> PyResult<SubcaseSolveConfig> {
    let constraint_method = match constraint.trim().to_ascii_lowercase().as_str() {
        "elimination" => ConstraintMethod::Elimination,
        "penalty" => ConstraintMethod::Penalty {
            alpha: penalty_alpha,
            cond_warn_threshold: penalty_cond_warn,
        },
        "lagrange" => ConstraintMethod::Lagrange,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown constraint method '{other}' (expected 'elimination', 'penalty', or 'lagrange')"
            )));
        }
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

    let linear_solver = LinearSolverChoice::from_plugin_id(solver, tol, max_iters, restart, pc)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;

    Ok(SubcaseSolveConfig {
        constraint_method,
        solver: linear_solver,
        storage: MatrixStorage::SymmetricLower,
        deterministic,
        enable_local_rotation,
        enable_auto_spc,
        auto_spc_tol,
        enable_scaling,
        enable_reordering,
    })
}

fn parse_storage_arg(storage: &str) -> PyResult<MatrixStorage> {
    match storage.trim().to_ascii_lowercase().as_str() {
        "general" => Ok(MatrixStorage::General),
        "symmetriclower" | "symmetric_lower" | "lower" => Ok(MatrixStorage::SymmetricLower),
        "symmetricupper" | "symmetric_upper" | "upper" => Ok(MatrixStorage::SymmetricUpper),
        other => Err(PyValueError::new_err(format!(
            "Unknown MatrixStorage '{other}' (expected 'General', 'SymmetricLower', or 'SymmetricUpper')"
        ))),
    }
}

fn resolve_subcase_cset_id(case: &fem_ir::CaseIR, subcase_id: Option<u32>) -> Option<u32> {
    match &case.analysis {
        AnalysisSequence::IndependentCases(cases) => match subcase_id {
            Some(id) => cases.iter().find(|c| c.id == id).and_then(|c| c.constraint_set_id),
            None => cases.first().and_then(|c| c.constraint_set_id),
        },
        AnalysisSequence::SequentialSteps(steps) => match subcase_id {
            Some(id) => steps.iter().find(|s| s.id == id).and_then(|s| s.constraint_set_id),
            None => steps.first().and_then(|s| s.constraint_set_id),
        },
    }
}

fn resolve_subcase_thermal_ids(
    case: &fem_ir::CaseIR,
    subcase_id: Option<u32>,
) -> (Option<u32>, Option<u32>) {
    match &case.analysis {
        AnalysisSequence::IndependentCases(cases) => {
            let lc = match subcase_id {
                Some(id) => cases.iter().find(|c| c.id == id),
                None => cases.first(),
            };
            lc.map(|c| (c.temp_load_set_id, c.temp_init_set_id))
                .unwrap_or((None, None))
        }
        AnalysisSequence::SequentialSteps(_) => (None, None),
    }
}
