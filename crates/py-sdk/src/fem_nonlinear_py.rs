//! M5 Material Nonlinear Static (`SOL 106`) PyO3 wrapper around `control::sol106` (§8.5).
//!
//! Zero duplicated nonlinear kernel code: BOTH `PySol106Result` (from `solver.nonlinear_loop` /
//! `Session.solve_sol106`) and `PySol106Stepper` share `control::FemNonlinearEvaluator` and
//! `control::run_sol106_incremental`.

use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, FieldBuffer, LocationTag};
use kernel::session::CancellationToken;
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::continuum::ConstitutiveModel;
use kits::variational::{CaseIR, MaterialId};
use plugin_fem::FemMaterialState;
use plugin_solvers::nonlinear::NonlinearAnchor;
use plugin_solvers::{
    step_increment, step_iteration, IterationOutcome, IterationState, NewtonConfig,
    NonlinearEvaluator, StepOutcome,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub use control::{
    build_builtin_drucker_prager_case, FemNonlinearEvaluator,
    FemTrialHandle, RecoveredSol106Fields, Sol106RunResult,
};
use control::{
    build_newton_config_kernel, build_sol106_linear_solver_kernel, effective_sol106_thread_budget,
};

use crate::errors::{diag_to_pyerr, serialize_to_py};
use crate::field_buffer::PyFieldBuffer;
use crate::whitebox::PyCscMatrix;

/// Immutable trial-state evaluation returned by `Sol106Stepper.evaluate_trial(...)`.
///
/// Holds the assembled tangent matrix `K_t` (optional), internal/external/residual vectors,
/// and the trial constitutive history (`FemTrialHandle`) WITHOUT mutating committed state.
/// Pass to `stepper.commit_trial(trial)` once your custom nonlinear algorithm (Newton,
/// Modified Newton, BFGS, Riks arc-length, etc.) has converged.
#[pyclass(name = "NonlinearTrial")]
#[derive(Clone)]
pub struct PyNonlinearTrial {
    u_trial: Vec<f64>,
    load_factor: f64,
    tangent: Option<CscMatrix>,
    f_int: Vec<f64>,
    f_ext: Vec<f64>,
    residual: Vec<f64>,
    trial_handle: FemTrialHandle,
}

#[pymethods]
impl PyNonlinearTrial {
    #[getter]
    fn load_factor(&self) -> f64 {
        self.load_factor
    }

    #[getter]
    fn residual_norm(&self) -> f64 {
        self.residual.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    #[getter]
    fn f_ext_norm(&self) -> f64 {
        self.f_ext.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    #[getter]
    fn rel_residual(&self) -> f64 {
        self.residual_norm() / self.f_ext_norm().max(1.0)
    }

    fn tangent(&self) -> Option<PyCscMatrix> {
        self.tangent
            .clone()
            .map(|k| PyCscMatrix::from_arc(Arc::new(k), None, None))
    }

    fn u_trial(&self) -> PyResult<PyFieldBuffer> {
        let fb = FieldBuffer::new_f64(
            "sol106.u_trial",
            vec![self.u_trial.len()],
            LocationTag::new("dof"),
            None,
            self.u_trial.clone(),
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(fb))
    }

    fn f_int(&self) -> PyResult<PyFieldBuffer> {
        let fb = FieldBuffer::new_f64(
            "sol106.f_int",
            vec![self.f_int.len()],
            LocationTag::new("dof"),
            None,
            self.f_int.clone(),
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(fb))
    }

    fn f_ext(&self) -> PyResult<PyFieldBuffer> {
        let fb = FieldBuffer::new_f64(
            "sol106.f_ext",
            vec![self.f_ext.len()],
            LocationTag::new("dof"),
            None,
            self.f_ext.clone(),
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(fb))
    }

    fn residual(&self) -> PyResult<PyFieldBuffer> {
        let fb = FieldBuffer::new_f64(
            "sol106.residual",
            vec![self.residual.len()],
            LocationTag::new("dof"),
            None,
            self.residual.clone(),
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(fb))
    }

    fn __repr__(&self) -> String {
        format!(
            "NonlinearTrial(load_factor={:.4}, residual_norm={:.3e}, rel_residual={:.3e}, has_tangent={})",
            self.load_factor,
            self.residual_norm(),
            self.rel_residual(),
            self.tangent.is_some()
        )
    }
}

/// Path-aware converged nonlinear anchor exposed to Python (`Sol106Anchor`).
#[pyclass(name = "Sol106Anchor")]
#[derive(Clone)]
pub struct PySol106Anchor {
    pub(crate) inner: NonlinearAnchor<FemMaterialState>,
}

impl PySol106Anchor {
    pub fn from_kernel(inner: NonlinearAnchor<FemMaterialState>) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySol106Anchor {
    #[getter]
    fn anchor_id(&self) -> u64 {
        self.inner.anchor_id
    }

    #[getter]
    fn model_version_hash(&self) -> String {
        self.inner.model_version_hash.clone()
    }

    #[getter]
    fn material_version(&self) -> String {
        self.inner.material_version.clone()
    }

    #[getter]
    fn step_index(&self) -> usize {
        self.inner.step_index
    }

    #[getter]
    fn load_factor(&self) -> f64 {
        self.inner.load_factor
    }

    #[getter]
    fn path_cursor(&self) -> Vec<f64> {
        self.inner.path_cursor.clone()
    }

    #[getter]
    fn estimated_bytes(&self) -> usize {
        self.inner.estimated_bytes
    }

    #[pyo3(signature = (model_version_hash, material_version, expected_path_prefix, path_tol=1e-12))]
    fn is_compatible_with(
        &self,
        model_version_hash: &str,
        material_version: &str,
        expected_path_prefix: Vec<f64>,
        path_tol: f64,
    ) -> bool {
        self.inner.is_compatible_with_tol(
            model_version_hash,
            material_version,
            &expected_path_prefix,
            path_tol,
        )
    }

    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let payload = serde_json::json!({
            "anchor_id": self.inner.anchor_id,
            "model_version_hash": self.inner.model_version_hash,
            "material_version": self.inner.material_version,
            "step_index": self.inner.step_index,
            "load_factor": self.inner.load_factor,
            "path_cursor": self.inner.path_cursor,
            "estimated_bytes": self.inner.estimated_bytes,
            "num_dofs": self.inner.displacement.len(),
        });
        serialize_to_py(py, &payload)
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol106Anchor(id={}, step_index={}, load_factor={:.4}, path_len={}, bytes={})",
            self.inner.anchor_id,
            self.inner.step_index,
            self.inner.load_factor,
            self.inner.path_cursor.len(),
            self.inner.estimated_bytes
        )
    }
}

/// Composite SOL 106 result returned by `Session.solve_sol106(...)` and `solver.nonlinear_loop`.
#[pyclass(name = "Sol106Result")]
#[derive(Clone)]
pub struct PySol106Result {
    pub(crate) inner: std::sync::Arc<Sol106RunResult>,
}

impl PySol106Result {
    pub fn from_kernel(inner: std::sync::Arc<Sol106RunResult>) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PySol106Result {
    #[getter]
    fn final_load_factor(&self) -> f64 {
        self.inner.final_load_factor
    }

    #[getter]
    fn total_iterations(&self) -> usize {
        self.inner.total_iterations
    }

    #[getter]
    fn total_cutbacks(&self) -> usize {
        self.inner.total_cutbacks
    }

    #[getter]
    fn total_factorizations(&self) -> usize {
        self.inner.total_factorizations
    }

    #[getter]
    fn total_duration_ms(&self) -> f64 {
        self.inner.total_duration_ms
    }

    #[getter]
    fn thread_budget(&self) -> usize {
        self.inner.thread_budget
    }

    #[getter]
    fn retained_anchor_count(&self) -> usize {
        self.inner.anchors.len()
    }

    #[getter]
    fn path_cursor(&self) -> Vec<f64> {
        self.inner.path_cursor.clone()
    }

    fn anchors(&self) -> Vec<PySol106Anchor> {
        self.inner
            .anchors
            .iter()
            .cloned()
            .map(PySol106Anchor::from_kernel)
            .collect()
    }

    fn last_anchor(&self) -> Option<PySol106Anchor> {
        self.inner
            .anchors
            .last()
            .cloned()
            .map(PySol106Anchor::from_kernel)
    }

    #[getter]
    fn max_displacement(&self) -> f64 {
        self.inner.fields.max_displacement
    }

    #[getter]
    fn max_kappa(&self) -> f64 {
        self.inner.fields.max_kappa
    }

    #[getter]
    fn contact_active_count(&self) -> usize {
        self.inner.fields.contact_active_count
    }

    #[getter]
    fn contact_max_penetration(&self) -> f64 {
        self.inner.fields.contact_max_penetration
    }

    #[getter]
    fn contact_total_normal_force(&self) -> f64 {
        self.inner.fields.contact_total_normal_force
    }

    #[getter]
    fn contact_total_tangential_force(&self) -> f64 {
        self.inner.fields.contact_total_tangential_force
    }

    fn mean_stress(&self) -> Vec<f64> {
        self.inner.fields.mean_stress.to_vec()
    }

    fn displacement(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.inner.fields.displacement.clone())
    }

    fn reaction(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.inner.fields.reaction.clone())
    }

    fn stress_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.inner.fields.stress_gp.clone())
    }

    fn strain_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.inner.fields.strain_gp.clone())
    }

    fn kappa_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.inner.fields.kappa_gp.clone())
    }

    fn increments(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serialize_to_py(py, &self.inner.increments)
    }

    fn equilibrium(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let eq = serde_json::json!({
            "force_error": self.inner.fields.equilibrium.force_error,
            "moment_error": self.inner.fields.equilibrium.moment_error,
            "force_sum": self.inner.fields.equilibrium.force_sum,
            "moment_sum": self.inner.fields.equilibrium.moment_sum,
        });
        serialize_to_py(py, &eq)
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol106Result(final_load_factor={:.4}, increments={}, retained_anchors={}, total_iterations={}, total_cutbacks={}, max_kappa={:.4e})",
            self.inner.final_load_factor,
            self.inner.increments.len(),
            self.inner.anchors.len(),
            self.inner.total_iterations,
            self.inner.total_cutbacks,
            self.inner.fields.max_kappa
        )
    }
}

/// Interactive single-step & single-iteration SOL 106 stepper for white-box Python orchestration (§6.1).
#[pyclass(name = "Sol106Stepper")]
pub struct PySol106Stepper {
    evaluator: FemNonlinearEvaluator,
    model_version_hash: String,
    material_version: String,
    newton_config: NewtonConfig,
    solver_name: String,
    deterministic: bool,
    thread_budget: usize,
    committed_state: FemMaterialState,
    u_committed: Vec<f64>,
    current_load_factor: f64,
    step_id: usize,
    path_cursor: Vec<f64>,
    active_iter_state: Option<IterationState<FemTrialHandle>>,
    cached_fields: RecoveredSol106Fields,
}

impl PySol106Stepper {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        case: &CaseIR,
        method: &str,
        solver: &str,
        rel_tol: f64,
        abs_tol: f64,
        max_iters: usize,
        line_search: bool,
        subcase_id: Option<u32>,
        deterministic: bool,
        thread_budget: usize,
        use_bbar: bool,
        nlgeom: bool,
    ) -> PyResult<Self> {
        Self::create_with_custom_materials(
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
            BTreeMap::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_with_custom_materials(
        case: &CaseIR,
        method: &str,
        solver: &str,
        rel_tol: f64,
        abs_tol: f64,
        max_iters: usize,
        line_search: bool,
        subcase_id: Option<u32>,
        deterministic: bool,
        thread_budget: usize,
        use_bbar: bool,
        nlgeom: bool,
        custom_materials: BTreeMap<MaterialId, Arc<dyn ConstitutiveModel>>,
    ) -> PyResult<Self> {
        let eff_threads = effective_sol106_thread_budget(thread_budget, deterministic);
        let (storage, _solver_check) =
            build_sol106_linear_solver(solver, deterministic, eff_threads)?;
        let newton_config = build_newton_config(method, rel_tol, abs_tol, max_iters, line_search)?;
        if case.contact_pairs.iter().any(|pair| pair.formulation == kits::variational::ContactFormulation::AugmentedLagrange) {
            return Err(PyValueError::new_err("Augmented contact requires solve_sol106 with the outer multiplier loop"));
        }
        let evaluator = FemNonlinearEvaluator::build_with_custom_materials(
            case,
            subcase_id,
            storage,
            deterministic,
            use_bbar,
            nlgeom,
            &custom_materials,
        )
        .map_err(diag_to_pyerr)?;
        let (model_version_hash, material_version) = evaluator.anchor_versions();
        let committed_state = evaluator.initial_committed_state().map_err(diag_to_pyerr)?;
        let u_committed = vec![0.0; evaluator.num_dofs()];
        let cached_fields = evaluator
            .recover_fields(&committed_state, &u_committed, 0.0)
            .map_err(diag_to_pyerr)?;

        Ok(Self {
            evaluator,
            model_version_hash,
            material_version,
            newton_config,
            solver_name: solver.to_string(),
            deterministic,
            thread_budget: eff_threads,
            committed_state,
            u_committed,
            current_load_factor: 0.0,
            step_id: 0,
            path_cursor: Vec::new(),
            active_iter_state: None,
            cached_fields,
        })
    }
}

#[pymethods]
impl PySol106Stepper {
    #[getter]
    fn current_load_factor(&self) -> f64 {
        self.current_load_factor
    }

    #[getter]
    fn num_free_dofs(&self) -> usize {
        self.evaluator.num_dofs()
    }

    /// Returns the committed reduced free-DOF displacement vector as a zero-copy `FieldBuffer`.
    fn committed_u(&self) -> PyResult<PyFieldBuffer> {
        let fb = FieldBuffer::new_f64(
            "sol106.u_committed",
            vec![self.u_committed.len()],
            LocationTag::new("dof"),
            None,
            self.u_committed.clone(),
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(fb))
    }

    /// Returns the unit-increment reference external force vector `q_ref = f_ext(1) - f_ext(0)`
    /// on free DOFs (used by custom Python algorithms such as Riks arc-length or BFGS).
    fn reference_external_force(&self) -> PyResult<PyFieldBuffer> {
        let q_ref = self
            .evaluator
            .reference_external_force_free()
            .map_err(diag_to_pyerr)?;
        let fb = FieldBuffer::new_f64(
            "sol106.q_ref",
            vec![q_ref.len()],
            LocationTag::new("dof"),
            None,
            q_ref,
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(fb))
    }

    /// Strictly read-only nonlinear trial evaluation primitive (`eval_tangent_residual`):
    /// assembles internal force, residual, optional tangent `K_t`, and trial constitutive state
    /// across all elements/Gauss points inside Rust without mutating committed history.
    #[pyo3(signature = (u_trial, load_factor, need_tangent=true))]
    fn evaluate_trial(
        &self,
        py: Python<'_>,
        u_trial: Vec<f64>,
        load_factor: f64,
        need_tangent: bool,
    ) -> PyResult<PyNonlinearTrial> {
        let expected = self.evaluator.num_dofs();
        if u_trial.len() != expected {
            return Err(PyValueError::new_err(format!(
                "u_trial length {} does not match num_free_dofs {}",
                u_trial.len(),
                expected
            )));
        }
        let eval = py
            .detach(|| {
                self.evaluator
                    .evaluate_trial(&self.committed_state, &u_trial, load_factor, need_tangent)
            })
            .map_err(diag_to_pyerr)?;
        Ok(PyNonlinearTrial {
            u_trial,
            load_factor,
            tangent: eval.tangent,
            f_int: eval.f_int,
            f_ext: eval.f_ext,
            residual: eval.residual,
            trial_handle: eval.trial,
        })
    }

    /// Transactionally commits a converged [`NonlinearTrial`] into committed plastic/contact
    /// state, updates recovered physical fields, and advances `step_id` / `path_cursor`.
    fn commit_trial(&mut self, py: Python<'_>, trial: &PyNonlinearTrial) -> PyResult<Py<PyAny>> {
        let u_conv = trial.u_trial.clone();
        let target_lambda = trial.load_factor;
        let handle = trial.trial_handle.clone();
        py.detach(|| -> KernelResult<()> {
            self.committed_state = self.evaluator.commit_trial(
                &self.committed_state,
                &u_conv,
                target_lambda,
                handle,
            )?;
            self.u_committed = u_conv;
            self.current_load_factor = target_lambda;
            self.step_id += 1;
            self.path_cursor.push(target_lambda);
            self.active_iter_state = None;
            self.cached_fields = self.evaluator.recover_fields(
                &self.committed_state,
                &self.u_committed,
                self.current_load_factor,
            )?;
            Ok(())
        })
        .map_err(diag_to_pyerr)?;

        let payload = serde_json::json!({
            "step_id": self.step_id,
            "load_factor": self.current_load_factor,
            "max_displacement": self.cached_fields.max_displacement,
            "max_kappa": self.cached_fields.max_kappa,
            "mean_stress": self.cached_fields.mean_stress,
            "equilibrium_force_error": self.cached_fields.equilibrium.force_error,
        });
        serialize_to_py(py, &payload)
    }

    #[getter]
    fn step_id(&self) -> usize {
        self.step_id
    }

    #[getter]
    fn model_version_hash(&self) -> String {
        self.model_version_hash.clone()
    }

    #[getter]
    fn material_version(&self) -> String {
        self.material_version.clone()
    }

    #[getter]
    fn path_cursor(&self) -> Vec<f64> {
        self.path_cursor.clone()
    }

    #[getter]
    fn thread_budget(&self) -> usize {
        self.thread_budget
    }

    #[getter]
    fn max_displacement(&self) -> f64 {
        self.cached_fields.max_displacement
    }

    #[getter]
    fn max_kappa(&self) -> f64 {
        self.cached_fields.max_kappa
    }

    fn mean_stress(&self) -> Vec<f64> {
        self.cached_fields.mean_stress.to_vec()
    }

    fn displacement(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.cached_fields.displacement.clone())
    }

    fn reaction(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.cached_fields.reaction.clone())
    }

    fn stress_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.cached_fields.stress_gp.clone())
    }

    fn strain_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.cached_fields.strain_gp.clone())
    }

    fn kappa_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.cached_fields.kappa_gp.clone())
    }

    #[pyo3(signature = (target_load_factor, commit=true))]
    fn step_increment(
        &mut self,
        py: Python<'_>,
        target_load_factor: f64,
        commit: bool,
    ) -> PyResult<Py<PyAny>> {
        let payload: serde_json::Value = py
            .detach(|| -> KernelResult<serde_json::Value> {
                let (_, linear_solver) = build_sol106_linear_solver_kernel(
                    &self.solver_name,
                    self.deterministic,
                    self.thread_budget,
                )?;
                let cancel = CancellationToken::new();
                let attempt_id = self.step_id + 1;
                let outcome = step_increment(
                    &self.newton_config,
                    attempt_id,
                    &self.committed_state,
                    &self.u_committed,
                    target_load_factor,
                    &self.evaluator,
                    linear_solver.as_ref(),
                    Some(&cancel),
                    None,
                )?;

                match outcome {
                    StepOutcome::Converged {
                        u_converged,
                        trial,
                        stats,
                        ..
                    } => {
                        if commit {
                            self.committed_state = self.evaluator.commit_trial(
                                &self.committed_state,
                                &u_converged,
                                target_load_factor,
                                trial,
                            )?;
                            self.u_committed = u_converged;
                            self.current_load_factor = target_load_factor;
                            self.step_id = attempt_id;
                            self.path_cursor.push(target_load_factor);
                            self.cached_fields = self.evaluator.recover_fields(
                                &self.committed_state,
                                &self.u_committed,
                                self.current_load_factor,
                            )?;
                        }
                        Ok(serde_json::json!({
                            "converged": true,
                            "committed": commit,
                            "step_id": self.step_id,
                            "load_factor": target_load_factor,
                            "iterations": stats.iterations,
                            "factorizations": stats.factorizations,
                            "line_search_backtracks": stats.line_search_backtracks,
                            "final_residual": stats.final_residual,
                            "final_rel_residual": stats.final_rel_residual,
                            "max_displacement": self.cached_fields.max_displacement,
                            "max_kappa": self.cached_fields.max_kappa,
                            "mean_stress": self.cached_fields.mean_stress,
                            "equilibrium_force_error": self.cached_fields.equilibrium.force_error,
                        }))
                    }
                    StepOutcome::NotConverged { reason, stats } => Ok(serde_json::json!({
                        "converged": false,
                        "committed": false,
                        "step_id": self.step_id,
                        "load_factor": target_load_factor,
                        "iterations": stats.iterations,
                        "final_residual": stats.final_residual,
                        "final_rel_residual": stats.final_rel_residual,
                        "reason": reason.message,
                    })),
                }
            })
            .map_err(diag_to_pyerr)?;

        serialize_to_py(py, &payload)
    }

    fn begin_increment(&mut self, target_load_factor: f64) -> PyResult<()> {
        let state = IterationState::new(
            self.newton_config.clone(),
            self.step_id + 1,
            target_load_factor,
            self.u_committed.clone(),
        )
        .map_err(diag_to_pyerr)?;
        self.active_iter_state = Some(state);
        Ok(())
    }

    fn step_iteration(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.active_iter_state.is_none() {
            return Err(PyValueError::new_err(
                "No active increment; call begin_increment(target_load_factor) first",
            ));
        }
        let outcome = py
            .detach(|| -> KernelResult<IterationOutcome> {
                let state = self.active_iter_state.as_mut().expect("checked is_some");
                let (_, linear_solver) = build_sol106_linear_solver_kernel(
                    &self.solver_name,
                    self.deterministic,
                    self.thread_budget,
                )?;
                let cancel = CancellationToken::new();
                step_iteration(
                    state,
                    &self.evaluator,
                    &self.committed_state,
                    linear_solver.as_ref(),
                    Some(&cancel),
                    None,
                )
            })
            .map_err(diag_to_pyerr)?;

        let payload = match outcome {
            IterationOutcome::Converged {
                iteration,
                residual_norm,
                rel_residual,
                alpha,
            } => serde_json::json!({
                "status": "converged",
                "iteration": iteration,
                "residual_norm": residual_norm,
                "rel_residual": rel_residual,
                "alpha": alpha,
            }),
            IterationOutcome::Continue {
                iteration,
                residual_norm,
                rel_residual,
                alpha,
            } => serde_json::json!({
                "status": "continue",
                "iteration": iteration,
                "residual_norm": residual_norm,
                "rel_residual": rel_residual,
                "alpha": alpha,
            }),
            IterationOutcome::Failed { iteration, reason } => serde_json::json!({
                "status": "failed",
                "iteration": iteration,
                "reason": reason.message,
            }),
        };
        serialize_to_py(py, &payload)
    }

    fn commit_current_increment(&mut self, py: Python<'_>) -> PyResult<usize> {
        let mut state = self.active_iter_state.take().ok_or_else(|| {
            PyValueError::new_err("No active increment to commit")
        })?;
        let target_lambda = state.load_factor;
        let (u_conv, trial, _) = state.take_converged_trial().ok_or_else(|| {
            PyValueError::new_err("Active increment has not converged; cannot commit trial state")
        })?;
        py.detach(|| -> KernelResult<()> {
            self.committed_state = self.evaluator.commit_trial(
                &self.committed_state,
                &u_conv,
                target_lambda,
                trial,
            )?;
            self.u_committed = u_conv;
            self.current_load_factor = target_lambda;
            self.step_id += 1;
            self.path_cursor.push(target_lambda);
            self.cached_fields = self.evaluator.recover_fields(
                &self.committed_state,
                &self.u_committed,
                self.current_load_factor,
            )?;
            Ok(())
        })
        .map_err(diag_to_pyerr)?;
        Ok(self.step_id)
    }

    fn abort_current_increment(&mut self) {
        self.active_iter_state = None;
    }

    fn capture_anchor(&self) -> PySol106Anchor {
        let state_bytes = self.evaluator.estimate_state_bytes(&self.committed_state);
        PySol106Anchor::from_kernel(NonlinearAnchor::new(
            &self.model_version_hash,
            &self.material_version,
            self.step_id,
            self.path_cursor.clone(),
            self.current_load_factor,
            self.u_committed.clone(),
            self.committed_state.clone(),
            state_bytes,
        ))
    }

    #[pyo3(signature = (anchor, expected_path_prefix=None, path_tol=1e-12))]
    fn is_anchor_compatible(
        &self,
        anchor: &PySol106Anchor,
        expected_path_prefix: Option<Vec<f64>>,
        path_tol: f64,
    ) -> bool {
        let expected_path = match &expected_path_prefix {
            Some(p) => p.as_slice(),
            None => self.path_cursor.as_slice(),
        };
        anchor.inner.is_compatible_with_tol(
            &self.model_version_hash,
            &self.material_version,
            expected_path,
            path_tol,
        )
    }

    #[pyo3(signature = (anchor, expected_path_prefix=None))]
    fn restore_anchor(
        &mut self,
        py: Python<'_>,
        anchor: &PySol106Anchor,
        expected_path_prefix: Option<Vec<f64>>,
    ) -> PyResult<()> {
        let expected_path = match &expected_path_prefix {
            Some(p) => p.as_slice(),
            None => self.path_cursor.as_slice(),
        };
        anchor
            .inner
            .verify_compatible(
                &self.model_version_hash,
                &self.material_version,
                expected_path,
            )
            .map_err(diag_to_pyerr)?;

        let anc = anchor.inner.clone();
        py.detach(|| -> KernelResult<()> {
            let fields = self.evaluator.recover_fields(
                &anc.committed_state,
                &anc.displacement,
                anc.load_factor,
            )?;
            self.committed_state = anc.committed_state;
            self.u_committed = anc.displacement;
            self.current_load_factor = anc.load_factor;
            self.step_id = anc.step_index;
            self.path_cursor = anc.path_cursor;
            self.active_iter_state = None;
            self.cached_fields = fields;
            Ok(())
        })
        .map_err(diag_to_pyerr)
    }

    fn clone_state(&self) -> Self {
        Self {
            evaluator: self.evaluator.clone(),
            model_version_hash: self.model_version_hash.clone(),
            material_version: self.material_version.clone(),
            newton_config: self.newton_config.clone(),
            solver_name: self.solver_name.clone(),
            deterministic: self.deterministic,
            thread_budget: self.thread_budget,
            committed_state: self.committed_state.clone(),
            u_committed: self.u_committed.clone(),
            current_load_factor: self.current_load_factor,
            step_id: self.step_id,
            path_cursor: self.path_cursor.clone(),
            active_iter_state: None,
            cached_fields: self.cached_fields.clone(),
        }
    }

    fn state_summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let payload = serde_json::json!({
            "step_id": self.step_id,
            "load_factor": self.current_load_factor,
            "path_cursor": self.path_cursor,
            "model_version_hash": self.model_version_hash,
            "material_version": self.material_version,
            "max_displacement": self.cached_fields.max_displacement,
            "max_kappa": self.cached_fields.max_kappa,
            "mean_stress": self.cached_fields.mean_stress,
            "equilibrium_force_error": self.cached_fields.equilibrium.force_error,
            "equilibrium_moment_error": self.cached_fields.equilibrium.moment_error,
        });
        serialize_to_py(py, &payload)
    }
}

fn build_newton_config(
    method: &str,
    rel_tol: f64,
    abs_tol: f64,
    max_iters: usize,
    line_search: bool,
) -> PyResult<NewtonConfig> {
    build_newton_config_kernel(method, rel_tol, abs_tol, max_iters, line_search).map_err(|e| {
        if e.code.as_str() == ErrorCode::INVALID_ARGUMENT && e.message.starts_with("Unknown") {
            PyValueError::new_err(e.message)
        } else {
            diag_to_pyerr(e)
        }
    })
}

fn build_sol106_linear_solver(
    solver: &str,
    deterministic: bool,
    thread_budget: usize,
) -> PyResult<(kernel::data_plane::MatrixStorage, Box<dyn kits::algebra::LinearSolver>)> {
    build_sol106_linear_solver_kernel(solver, deterministic, thread_budget).map_err(|e| {
        if e.code.as_str() == ErrorCode::INVALID_ARGUMENT && e.message.starts_with("Unsupported") {
            PyValueError::new_err(e.message)
        } else {
            diag_to_pyerr(e)
        }
    })
}
