//! M5 Material Nonlinear Static (`SOL 106`) PyO3 engine supporting BOTH:
//! 1. Composite `IncrementalNonlinearDriver` (Newton / Modified Newton + Backtracking LineSearch
//!    + Adaptive Cutback) with Drucker-Prager elastoplasticity and M5 atomic state transactions;
//! 2. Interactive white-box single-increment & single-iteration stepping (`PySol106Stepper`).

use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, FieldBuffer, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::session::CancellationToken;
use kernel::telemetry::KernelResult;
use kits::continuum::ConstitutiveModel;
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_VARIATIONAL};
use kits::variational::builtin::generate_quad4_grid;
use kits::variational::solver::LinearSolver;
use kits::variational::{
    compute_equilibrium_metrics, AnalysisSequence, CaseIR, ConstraintId, ConstraintRowKind,
    ConstraintSet, DofKind, DofLayout, ElemId, EquilibriumMetrics, IndependentLoadCase, LoadSet,
    MaterialId, MaterialSpec, NodeId, PhysicalSystem, PropertyId, PropertySpec, SectionSpec,
    SurfaceTraction,
};
use plugin_fem::{FemAssembler, FemAssemblyConfig, FemMaterialState};
use plugin_materials::{
    DruckerPrager, Elastic, DRUCKER_PRAGER_NUM_STATE_VARS, DRUCKER_PRAGER_PLUGIN_ID,
    ELASTIC_PLUGIN_ID,
};
use plugin_solvers::{
    step_increment, step_iteration, CutbackConfig, FaerLltConfig, FaerLltSolver, FaerLuConfig,
    FaerLuSolver, IncrementalNonlinearDriver, IterationOutcome, IterationState, LineSearchConfig,
    NewtonConfig, NewtonMethod, NonlinearEvaluator, StepOutcome, TrialEvaluation,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

use crate::errors::{diag_to_pyerr, serialize_to_py};
use crate::field_buffer::PyFieldBuffer;

/// Builds a built-in 2D `Quad4` Drucker-Prager elastoplastic specimen (plane strain or plane stress)
/// ready for SOL 106 loading-unloading analysis.
#[allow(clippy::too_many_arguments)]
pub fn build_builtin_drucker_prager_case(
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
) -> KernelResult<CaseIR> {
    // Validate Drucker-Prager parameters eagerly.
    let _ = DruckerPrager::try_new(e, nu, cohesion, phi_deg, psi_deg, hardening)?;

    let mut mesh = generate_quad4_grid(length, length, nx, ny, PropertyId(1))?;
    mesh.units_tag = units_tag;

    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "drucker_prager_mat".to_string(),
        model_plugin_id: DRUCKER_PRAGER_PLUGIN_ID.to_string(),
        params: BTreeMap::from([
            ("E".to_string(), e),
            ("nu".to_string(), nu),
            ("c".to_string(), cohesion),
            ("phi_deg".to_string(), phi_deg),
            ("psi_deg".to_string(), psi_deg),
            ("H".to_string(), hardening),
        ]),
        aliases: vec!["dp_soil".to_string()],
    };

    let section = if plane_strain {
        SectionSpec::Solid2DPlaneStrain
    } else {
        SectionSpec::Solid2DPlaneStress { thickness }
    };

    let prop = PropertySpec {
        id: PropertyId(1),
        name: "specimen_prop".to_string(),
        material_id: MaterialId(1),
        section,
        aliases: vec![],
    };

    // Left edge: u_x = 0; bottom-left corner: u_y = 0 (free lateral Poisson/plastic expansion!).
    let mut cset = ConstraintSet::new(1, "uniaxial_support");
    let mut cid = 1u32;
    let left_nodes = mesh
        .groups
        .iter()
        .find(|g| g.name == "left")
        .map(|g| g.nodes.clone())
        .unwrap_or_default();
    for nid in left_nodes {
        cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
        cid += 1;
    }
    cset.add_spc(ConstraintId(cid), NodeId(0), DofKind::Ty, 0.0);

    // Right edge uniform surface traction along X (negative = compression, positive = tension).
    let mut tractions = Vec::new();
    for j in 0..ny {
        let elem_idx = j * nx + (nx - 1);
        tractions.push(SurfaceTraction {
            elem: ElemId(elem_idx),
            face_idx: 1,
            traction: [traction, 0.0, 0.0],
        });
    }
    let lset = LoadSet {
        id: 1,
        name: "right_traction".to_string(),
        nodal_loads: vec![],
        tractions,
        varying_tractions: vec![],
        body_forces: vec![],
    };

    let case = CaseIR {
        name: "builtin_drucker_prager_quad4".to_string(),
        mesh,
        materials: BTreeMap::from([(MaterialId(1), mat)]),
        properties: BTreeMap::from([(PropertyId(1), prop)]),
        load_sets: BTreeMap::from([(1, lset)]),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "SOL106_STEP".to_string(),
            load_set_id: Some(1),
            constraint_set_id: Some(1),
        }]),
        metadata: BTreeMap::new(),
    };
    case.validate()?;
    Ok(case)
}

/// Trial payload returned by `FemNonlinearEvaluator::evaluate_trial` and committed atomically
/// only when a Newton increment converges (§4.1 M5).
#[derive(Clone)]
pub struct FemTrialHandle {
    pub trial_state: FemMaterialState,
}

/// Firewall-compliant `NonlinearEvaluator` wrapping `FemAssembler` with Dirichlet SPC elimination.
#[derive(Clone)]
pub struct FemNonlinearEvaluator {
    case: CaseIR,
    assembler: Arc<FemAssembler>,
    base_physical: PhysicalSystem,
    free_dofs: Vec<usize>,
    full_to_free: Vec<Option<usize>>,
    prescribed: Vec<(usize, f64)>,
    support_dof_mask: Vec<bool>,
    storage: MatrixStorage,
}

impl FemNonlinearEvaluator {
    pub fn build(
        case: &CaseIR,
        subcase_id: Option<u32>,
        storage: MatrixStorage,
        deterministic: bool,
        use_bbar: bool,
    ) -> KernelResult<Self> {
        case.validate()?;
        let (sc_id, load_set_id, constraint_set_id) = resolve_nonlinear_load_case(case, subcase_id)?;

        let mut assembler = FemAssembler::new(FemAssemblyConfig {
            storage,
            deterministic,
            subcase_id: sc_id,
        })
        .with_bbar(use_bbar);

        for (&mat_id, spec) in &case.materials {
            let model: Arc<dyn ConstitutiveModel> = match spec.model_plugin_id.as_str() {
                ELASTIC_PLUGIN_ID => Arc::new(Elastic::from_spec(spec)?),
                DRUCKER_PRAGER_PLUGIN_ID => Arc::new(DruckerPrager::from_spec(spec)?),
                other => {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Unsupported material plugin '{other}' for SOL 106"),
                    ));
                }
            };
            assembler.register_material(mat_id, model);
        }

        let base_physical = assembler.assemble_physical_system(
            case,
            load_set_id,
            constraint_set_id,
            VersionChain::new(),
        )?;
        let n_full = base_physical.dof_layout.num_dofs();
        let mut support_dof_mask = vec![false; n_full];
        let mut prescribed_map: BTreeMap<usize, f64> = BTreeMap::new();

        if let Some(cid) = constraint_set_id {
            if let Some(cset) = case.constraint_sets.get(&cid) {
                for row in &cset.rows {
                    if row.kind != ConstraintRowKind::Support || row.terms.len() != 1 {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidTopology,
                            "SOL 106 evaluator currently supports single-term SPC constraints",
                        ));
                    }
                    let term = row.terms[0];
                    if let Some(dof_idx) = base_physical.dof_layout.node_dof(term.node, term.dof) {
                        support_dof_mask[dof_idx] = true;
                        prescribed_map.insert(dof_idx, row.rhs / term.coeff);
                    }
                }
            }
        }

        let mut free_dofs = Vec::with_capacity(n_full);
        let mut full_to_free = vec![None; n_full];
        for d in 0..n_full {
            if !prescribed_map.contains_key(&d) {
                full_to_free[d] = Some(free_dofs.len());
                free_dofs.push(d);
            }
        }
        let prescribed: Vec<(usize, f64)> = prescribed_map.into_iter().collect();

        Ok(Self {
            case: case.clone(),
            assembler: Arc::new(assembler),
            base_physical,
            free_dofs,
            full_to_free,
            prescribed,
            support_dof_mask,
            storage,
        })
    }

    pub fn initial_committed_state(&self) -> KernelResult<FemMaterialState> {
        self.assembler.initial_material_state(&self.case)
    }

    pub fn expand_full_u(&self, u_free: &[f64], load_factor: f64) -> Vec<f64> {
        let mut u_full = vec![0.0; self.base_physical.dof_layout.num_dofs()];
        for (i, &dof) in self.free_dofs.iter().enumerate() {
            u_full[dof] = u_free[i];
        }
        for &(dof, g) in &self.prescribed {
            u_full[dof] = load_factor * g;
        }
        u_full
    }

    fn extract_free_tangent(&self, full_k: &CscMatrix) -> KernelResult<CscMatrix> {
        let n_free = self.free_dofs.len();
        let col_ptrs = full_k.col_ptrs();
        let row_indices = full_k.row_indices();
        let values = full_k.values();
        let mut triplets = Vec::new();

        for (new_c, &old_c) in self.free_dofs.iter().enumerate() {
            for pos in col_ptrs[old_c]..col_ptrs[old_c + 1] {
                let old_r = row_indices[pos];
                if let Some(new_r) = self.full_to_free[old_r] {
                    triplets.push((new_r, new_c, values[pos]));
                }
            }
        }
        CscMatrix::from_triplets(n_free, n_free, self.storage, &triplets)
    }

    /// Re-evaluates equilibrium, displacement, reaction, Gauss stress/strain, and plastic `kappa`
    /// fields at a committed state `(u_free, committed_state, load_factor)` without advancing history.
    pub fn recover_fields(
        &self,
        committed_state: &FemMaterialState,
        u_free: &[f64],
        load_factor: f64,
    ) -> KernelResult<RecoveredSol106Fields> {
        let u_full = self.expand_full_u(u_free, load_factor);
        let nl = self.assembler.assemble_tangent_and_internal_forces(
            &self.case,
            &self.base_physical,
            &u_full,
            committed_state,
        )?;
        let f_ext_scaled: Vec<f64> = self
            .base_physical
            .f_ext
            .iter()
            .map(|&v| load_factor * v)
            .collect();
        let reactions_full: Vec<f64> = nl
            .f_int
            .iter()
            .zip(f_ext_scaled.iter())
            .enumerate()
            .map(|(d, (&fi, &fe))| if self.support_dof_mask[d] { fi - fe } else { 0.0 })
            .collect();

        let equilibrium = compute_equilibrium(
            &self.case,
            &self.base_physical.dof_layout,
            &f_ext_scaled,
            &reactions_full,
            &self.support_dof_mask,
        )?;

        let (disp_buf, max_disp) =
            build_nodal_field("displacement", &self.case, &self.base_physical.dof_layout, &u_full)?;
        let (reac_buf, _) =
            build_nodal_field("reaction", &self.case, &self.base_physical.dof_layout, &reactions_full)?;

        let mut stress_flat = Vec::new();
        let mut strain_flat = Vec::new();
        let mut total_gp = 0usize;
        let mut mean_stress = [0.0_f64; 6];

        for blk in &nl.blocks {
            total_gp += blk.stresses.len();
            for s in &blk.stresses {
                stress_flat.extend_from_slice(&s.0);
                for k in 0..6 {
                    mean_stress[k] += s.0[k];
                }
            }
            for e in &blk.strains {
                strain_flat.extend_from_slice(&e.0);
            }
        }
        if total_gp > 0 {
            for v in &mut mean_stress {
                *v /= total_gp as f64;
            }
        }

        // Extract equivalent plastic strain kappa from committed_state SoA blocks.
        let mut kappa_flat = Vec::with_capacity(total_gp);
        let mut max_kappa = 0.0_f64;
        for blk_state in &committed_state.blocks {
            if blk_state.num_vars == DRUCKER_PRAGER_NUM_STATE_VARS {
                let offset = 18 * blk_state.num_gp;
                for gp in 0..blk_state.num_gp {
                    let k = blk_state.data[offset + gp];
                    max_kappa = max_kappa.max(k);
                    kappa_flat.push(k);
                }
            } else {
                kappa_flat.extend(std::iter::repeat_n(0.0, blk_state.num_gp));
            }
        }

        let units = self.case.mesh.units_tag.clone();
        let stress_gp = FieldBuffer::new_f64(
            "stress_gp",
            vec![total_gp, 6],
            LocationKind::GaussPoint.to_tag(),
            units.clone(),
            stress_flat,
        )?;
        let strain_gp = FieldBuffer::new_f64(
            "strain_gp",
            vec![total_gp, 6],
            LocationKind::GaussPoint.to_tag(),
            None,
            strain_flat,
        )?;
        let kappa_gp = FieldBuffer::new_f64(
            "kappa_gp",
            vec![total_gp],
            LocationKind::GaussPoint.to_tag(),
            None,
            kappa_flat,
        )?;

        Ok(RecoveredSol106Fields {
            displacement: disp_buf,
            reaction: reac_buf,
            stress_gp,
            strain_gp,
            kappa_gp,
            equilibrium,
            max_displacement: max_disp,
            max_kappa,
            mean_stress,
        })
    }
}

impl NonlinearEvaluator for FemNonlinearEvaluator {
    type CommittedState = FemMaterialState;
    type TrialHandle = FemTrialHandle;

    fn num_dofs(&self) -> usize {
        self.free_dofs.len()
    }

    fn evaluate_trial(
        &self,
        committed: &Self::CommittedState,
        u_trial: &[f64],
        load_factor: f64,
        need_tangent: bool,
    ) -> KernelResult<TrialEvaluation<Self::TrialHandle>> {
        let u_full = self.expand_full_u(u_trial, load_factor);
        let nl = self.assembler.assemble_tangent_and_internal_forces(
            &self.case,
            &self.base_physical,
            &u_full,
            committed,
        )?;

        let n_free = self.free_dofs.len();
        let mut f_int_free = Vec::with_capacity(n_free);
        let mut f_ext_free = Vec::with_capacity(n_free);
        let mut residual = Vec::with_capacity(n_free);

        for &dof in &self.free_dofs {
            let fi = nl.f_int[dof];
            let fe = load_factor * self.base_physical.f_ext[dof];
            f_int_free.push(fi);
            f_ext_free.push(fe);
            residual.push(fe - fi);
        }

        let tangent = if need_tangent {
            Some(self.extract_free_tangent(&nl.tangent)?)
        } else {
            None
        };

        Ok(TrialEvaluation {
            tangent,
            f_int: f_int_free,
            f_ext: f_ext_free,
            residual,
            physical_system: None,
            trial: FemTrialHandle {
                trial_state: nl.trial_state,
            },
        })
    }

    fn commit_trial(
        &self,
        _committed: &Self::CommittedState,
        _u_converged: &[f64],
        _load_factor: f64,
        trial: Self::TrialHandle,
    ) -> KernelResult<Self::CommittedState> {
        Ok(trial.trial_state)
    }
}

/// Recovered physical fields at a converged SOL 106 state.
#[derive(Clone)]
pub struct RecoveredSol106Fields {
    pub displacement: FieldBuffer,
    pub reaction: FieldBuffer,
    pub stress_gp: FieldBuffer,
    pub strain_gp: FieldBuffer,
    pub kappa_gp: FieldBuffer,
    pub equilibrium: EquilibriumMetrics,
    pub max_displacement: f64,
    pub max_kappa: f64,
    pub mean_stress: [f64; 6],
}

/// Per-increment summary emitted in `Sol106Result.increments()`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sol106IncrementSummary {
    pub step_id: usize,
    pub load_factor: f64,
    pub step_size: f64,
    pub iterations: usize,
    pub factorizations: usize,
    pub line_search_backtracks: usize,
    pub final_residual: f64,
    pub final_rel_residual: f64,
    pub max_displacement: f64,
    pub max_kappa: f64,
    pub mean_stress: [f64; 6],
}

/// Composite SOL 106 result returned by `Session.solve_sol106(...)`.
#[pyclass(name = "Sol106Result")]
#[derive(Clone)]
pub struct PySol106Result {
    pub final_load_factor: f64,
    pub total_iterations: usize,
    pub total_cutbacks: usize,
    pub total_factorizations: usize,
    pub total_duration_ms: f64,
    pub thread_budget: usize,
    pub fields: RecoveredSol106Fields,
    pub increments: Vec<Sol106IncrementSummary>,
}

#[pymethods]
impl PySol106Result {
    #[getter]
    fn final_load_factor(&self) -> f64 {
        self.final_load_factor
    }

    #[getter]
    fn total_iterations(&self) -> usize {
        self.total_iterations
    }

    #[getter]
    fn total_cutbacks(&self) -> usize {
        self.total_cutbacks
    }

    #[getter]
    fn total_factorizations(&self) -> usize {
        self.total_factorizations
    }

    #[getter]
    fn total_duration_ms(&self) -> f64 {
        self.total_duration_ms
    }

    #[getter]
    fn thread_budget(&self) -> usize {
        self.thread_budget
    }

    #[getter]
    fn max_displacement(&self) -> f64 {
        self.fields.max_displacement
    }

    #[getter]
    fn max_kappa(&self) -> f64 {
        self.fields.max_kappa
    }

    fn mean_stress(&self) -> Vec<f64> {
        self.fields.mean_stress.to_vec()
    }

    fn displacement(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.fields.displacement.clone())
    }

    fn reaction(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.fields.reaction.clone())
    }

    fn stress_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.fields.stress_gp.clone())
    }

    fn strain_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.fields.strain_gp.clone())
    }

    fn kappa_gp(&self) -> PyFieldBuffer {
        PyFieldBuffer::from_kernel(self.fields.kappa_gp.clone())
    }

    fn increments(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serialize_to_py(py, &self.increments)
    }

    fn equilibrium(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let eq = serde_json::json!({
            "force_error": self.fields.equilibrium.force_error,
            "moment_error": self.fields.equilibrium.moment_error,
            "force_sum": self.fields.equilibrium.force_sum,
            "moment_sum": self.fields.equilibrium.moment_sum,
        });
        serialize_to_py(py, &eq)
    }

    fn __repr__(&self) -> String {
        format!(
            "Sol106Result(final_load_factor={:.4}, increments={}, total_iterations={}, total_cutbacks={}, max_kappa={:.4e})",
            self.final_load_factor,
            self.increments.len(),
            self.total_iterations,
            self.total_cutbacks,
            self.fields.max_kappa
        )
    }
}

/// Executes the composite Rust SOL 106 driver (`IncrementalNonlinearDriver::run_incremental`).
#[allow(clippy::too_many_arguments)]
pub fn run_sol106_composite(
    case: &CaseIR,
    load_targets: &[f64],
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
    thread_budget: usize,
    use_bbar: bool,
) -> PyResult<PySol106Result> {
    let eff_threads = effective_sol106_thread_budget(thread_budget, deterministic);
    let (storage, linear_solver) = build_sol106_linear_solver(solver, deterministic, eff_threads)?;
    let newton = build_newton_config(method, rel_tol, abs_tol, max_iters, line_search)?;
    let cutback = CutbackConfig {
        initial_step_size,
        min_step_size,
        max_step_size,
        cutback_factor,
        max_cutbacks,
        ..CutbackConfig::default()
    };
    let driver = IncrementalNonlinearDriver::new(newton, cutback).map_err(diag_to_pyerr)?;
    let evaluator = FemNonlinearEvaluator::build(case, subcase_id, storage, deterministic, use_bbar)
        .map_err(diag_to_pyerr)?;
    let initial_committed = evaluator.initial_committed_state().map_err(diag_to_pyerr)?;
    let initial_u = vec![0.0; evaluator.num_dofs()];
    let cancel = CancellationToken::new();

    let inc_res = driver
        .run_incremental(
            initial_committed.clone(),
            &initial_u,
            0.0,
            load_targets,
            &evaluator,
            linear_solver.as_ref(),
            Some(&cancel),
            None,
        )
        .map_err(diag_to_pyerr)?;

    // Replay committed increment summaries so each recorded increment reports exact displacement/kappa/stress.
    let mut running_committed = initial_committed;
    let mut summaries = Vec::with_capacity(inc_res.increments.len());
    for rec in &inc_res.increments {
        let eval = evaluator
            .evaluate_trial(&running_committed, &rec.converged_u, rec.load_factor, false)
            .map_err(diag_to_pyerr)?;
        running_committed = evaluator
            .commit_trial(&running_committed, &rec.converged_u, rec.load_factor, eval.trial)
            .map_err(diag_to_pyerr)?;
        let flds = evaluator
            .recover_fields(&running_committed, &rec.converged_u, rec.load_factor)
            .map_err(diag_to_pyerr)?;
        summaries.push(Sol106IncrementSummary {
            step_id: rec.step_id,
            load_factor: rec.load_factor,
            step_size: rec.step_size,
            iterations: rec.stats.iterations,
            factorizations: rec.stats.factorizations,
            line_search_backtracks: rec.stats.line_search_backtracks,
            final_residual: rec.stats.final_residual,
            final_rel_residual: rec.stats.final_rel_residual,
            max_displacement: flds.max_displacement,
            max_kappa: flds.max_kappa,
            mean_stress: flds.mean_stress,
        });
    }

    let final_fields = evaluator
        .recover_fields(
            &inc_res.committed_state,
            &inc_res.final_u,
            inc_res.final_load_factor,
        )
        .map_err(diag_to_pyerr)?;

    Ok(PySol106Result {
        final_load_factor: inc_res.final_load_factor,
        total_iterations: inc_res.total_iterations,
        total_cutbacks: inc_res.total_cutbacks,
        total_factorizations: inc_res.total_factorizations,
        total_duration_ms: inc_res.total_duration_ms,
        thread_budget: eff_threads,
        fields: final_fields,
        increments: summaries,
    })
}

/// Interactive single-step & single-iteration SOL 106 stepper for white-box Python orchestration (§6.1).
#[pyclass(name = "Sol106Stepper")]
pub struct PySol106Stepper {
    evaluator: FemNonlinearEvaluator,
    newton_config: NewtonConfig,
    solver_name: String,
    deterministic: bool,
    thread_budget: usize,
    committed_state: FemMaterialState,
    u_committed: Vec<f64>,
    current_load_factor: f64,
    step_id: usize,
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
    ) -> PyResult<Self> {
        let eff_threads = effective_sol106_thread_budget(thread_budget, deterministic);
        let (storage, _solver_check) =
            build_sol106_linear_solver(solver, deterministic, eff_threads)?;
        let newton_config = build_newton_config(method, rel_tol, abs_tol, max_iters, line_search)?;
        let evaluator =
            FemNonlinearEvaluator::build(case, subcase_id, storage, deterministic, use_bbar)
                .map_err(diag_to_pyerr)?;
        let committed_state = evaluator.initial_committed_state().map_err(diag_to_pyerr)?;
        let u_committed = vec![0.0; evaluator.num_dofs()];
        let cached_fields = evaluator
            .recover_fields(&committed_state, &u_committed, 0.0)
            .map_err(diag_to_pyerr)?;

        Ok(Self {
            evaluator,
            newton_config,
            solver_name: solver.to_string(),
            deterministic,
            thread_budget: eff_threads,
            committed_state,
            u_committed,
            current_load_factor: 0.0,
            step_id: 0,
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
    fn step_id(&self) -> usize {
        self.step_id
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

    /// Executes a single load increment to `target_load_factor` from the current committed state.
    ///
    /// If converged and `commit=True`, atomically commits the trial material state & displacement.
    /// If not converged, leaves committed state completely untouched so the caller can cut back!
    #[pyo3(signature = (target_load_factor, commit=true))]
    fn step_increment(
        &mut self,
        py: Python<'_>,
        target_load_factor: f64,
        commit: bool,
    ) -> PyResult<Py<PyAny>> {
        let (_, linear_solver) =
            build_sol106_linear_solver(&self.solver_name, self.deterministic, self.thread_budget)?;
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
        )
        .map_err(diag_to_pyerr)?;

        match outcome {
            StepOutcome::Converged {
                u_converged,
                trial,
                stats,
                ..
            } => {
                if commit {
                    self.committed_state = self
                        .evaluator
                        .commit_trial(&self.committed_state, &u_converged, target_load_factor, trial)
                        .map_err(diag_to_pyerr)?;
                    self.u_committed = u_converged;
                    self.current_load_factor = target_load_factor;
                    self.step_id = attempt_id;
                    self.cached_fields = self
                        .evaluator
                        .recover_fields(
                            &self.committed_state,
                            &self.u_committed,
                            self.current_load_factor,
                        )
                        .map_err(diag_to_pyerr)?;
                }
                let payload = serde_json::json!({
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
                });
                serialize_to_py(py, &payload)
            }
            StepOutcome::NotConverged { reason, stats } => {
                let payload = serde_json::json!({
                    "converged": false,
                    "committed": false,
                    "step_id": self.step_id,
                    "load_factor": target_load_factor,
                    "iterations": stats.iterations,
                    "final_residual": stats.final_residual,
                    "final_rel_residual": stats.final_rel_residual,
                    "reason": reason.message,
                });
                serialize_to_py(py, &payload)
            }
        }
    }

    /// Initializes a single-iteration Newton session targeting `target_load_factor`.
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

    /// Advances the active increment by exactly ONE Newton iteration (`plugin_solvers::step_iteration`).
    fn step_iteration(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let state = self.active_iter_state.as_mut().ok_or_else(|| {
            PyValueError::new_err("No active increment; call begin_increment(target_load_factor) first")
        })?;
        let (_, linear_solver) =
            build_sol106_linear_solver(&self.solver_name, self.deterministic, self.thread_budget)?;
        let cancel = CancellationToken::new();
        let outcome = step_iteration(
            state,
            &self.evaluator,
            &self.committed_state,
            linear_solver.as_ref(),
            Some(&cancel),
            None,
        )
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

    /// Atomically commits the converged active increment into `committed_state`.
    fn commit_current_increment(&mut self) -> PyResult<usize> {
        let mut state = self.active_iter_state.take().ok_or_else(|| {
            PyValueError::new_err("No active increment to commit")
        })?;
        let target_lambda = state.load_factor;
        let (u_conv, trial, _) = state.take_converged_trial().ok_or_else(|| {
            PyValueError::new_err("Active increment has not converged; cannot commit trial state")
        })?;
        self.committed_state = self
            .evaluator
            .commit_trial(&self.committed_state, &u_conv, target_lambda, trial)
            .map_err(diag_to_pyerr)?;
        self.u_committed = u_conv;
        self.current_load_factor = target_lambda;
        self.step_id += 1;
        self.cached_fields = self
            .evaluator
            .recover_fields(
                &self.committed_state,
                &self.u_committed,
                self.current_load_factor,
            )
            .map_err(diag_to_pyerr)?;
        Ok(self.step_id)
    }

    /// Discards the active unconverged increment without touching `committed_state`.
    fn abort_current_increment(&mut self) {
        self.active_iter_state = None;
    }

    /// Clones the committed stepper state for M5 branching/retry experiments.
    fn clone_state(&self) -> Self {
        Self {
            evaluator: self.evaluator.clone(),
            newton_config: self.newton_config.clone(),
            solver_name: self.solver_name.clone(),
            deterministic: self.deterministic,
            thread_budget: self.thread_budget,
            committed_state: self.committed_state.clone(),
            u_committed: self.u_committed.clone(),
            current_load_factor: self.current_load_factor,
            step_id: self.step_id,
            active_iter_state: None,
            cached_fields: self.cached_fields.clone(),
        }
    }

    fn state_summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let payload = serde_json::json!({
            "step_id": self.step_id,
            "load_factor": self.current_load_factor,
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
    let m = match method.trim().to_ascii_lowercase().as_str() {
        "full_newton" | "newton" | "full" => NewtonMethod::FullNewton,
        "modified_newton" | "modified" => NewtonMethod::ModifiedNewton,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown nonlinear method '{other}' (expected 'full_newton' or 'modified_newton')"
            )));
        }
    };
    let mut cfg = NewtonConfig {
        method: m,
        rel_tol,
        abs_tol,
        max_iters,
        line_search: if line_search {
            Some(LineSearchConfig::default())
        } else {
            None
        },
        ..NewtonConfig::default()
    };
    if m == NewtonMethod::ModifiedNewton && max_iters == 25 {
        cfg.max_iters = 60;
    }
    cfg.validate().map_err(diag_to_pyerr)?;
    Ok(cfg)
}

fn effective_sol106_thread_budget(thread_budget: usize, deterministic: bool) -> usize {
    if deterministic {
        1
    } else {
        thread_budget.max(1)
    }
}

fn build_sol106_linear_solver(
    solver: &str,
    deterministic: bool,
    thread_budget: usize,
) -> PyResult<(MatrixStorage, Box<dyn LinearSolver>)> {
    let eff_threads = effective_sol106_thread_budget(thread_budget, deterministic);
    match solver.trim().to_ascii_lowercase().as_str() {
        "faer_lu" | "lu" => {
            let s = FaerLuSolver::new(FaerLuConfig {
                deterministic,
                thread_budget: eff_threads,
                ..FaerLuConfig::default()
            })
            .map_err(diag_to_pyerr)?;
            Ok((MatrixStorage::General, Box::new(s)))
        }
        "faer_llt" | "llt" => {
            let s = FaerLltSolver::new(FaerLltConfig {
                deterministic,
                thread_budget: eff_threads,
                ..FaerLltConfig::default()
            })
            .map_err(diag_to_pyerr)?;
            Ok((MatrixStorage::SymmetricLower, Box::new(s)))
        }
        other => Err(PyValueError::new_err(format!(
            "Unsupported SOL 106 linear solver '{other}' (expected 'faer_lu' or 'faer_llt')"
        ))),
    }
}

fn resolve_nonlinear_load_case(
    case: &CaseIR,
    subcase_id: Option<u32>,
) -> KernelResult<(u32, Option<u32>, Option<u32>)> {
    match &case.analysis {
        AnalysisSequence::IndependentCases(cases) => {
            let lc = match subcase_id {
                Some(id) => cases.iter().find(|c| c.id == id).ok_or_else(|| {
                    domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("Subcase {id} not found in CaseIR"),
                    )
                })?,
                None => cases.first().ok_or_else(|| {
                    domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        "CaseIR has no analysis subcases",
                    )
                })?,
            };
            Ok((lc.id, lc.load_set_id, lc.constraint_set_id))
        }
        AnalysisSequence::SequentialSteps(steps) => {
            let st = match subcase_id {
                Some(id) => steps.iter().find(|s| s.id == id).ok_or_else(|| {
                    domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("Step {id} not found in CaseIR"),
                    )
                })?,
                None => steps.first().ok_or_else(|| {
                    domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        "CaseIR has no analysis steps",
                    )
                })?,
            };
            Ok((st.id, st.load_set_id, st.constraint_set_id))
        }
    }
}

fn build_nodal_field(
    name: &str,
    case: &CaseIR,
    layout: &DofLayout,
    vec_full: &[f64],
) -> KernelResult<(FieldBuffer, f64)> {
    let n_nodes = case.mesh.num_nodes();
    let mut flat = vec![0.0_f64; n_nodes * 3];
    let mut max_mag = 0.0_f64;
    for nid in 0..n_nodes {
        let node = NodeId(nid);
        let ux = layout.node_dof(node, DofKind::Tx).map(|d| vec_full[d]).unwrap_or(0.0);
        let uy = layout.node_dof(node, DofKind::Ty).map(|d| vec_full[d]).unwrap_or(0.0);
        let uz = layout.node_dof(node, DofKind::Tz).map(|d| vec_full[d]).unwrap_or(0.0);
        flat[3 * nid] = ux;
        flat[3 * nid + 1] = uy;
        flat[3 * nid + 2] = uz;
        let mag = (ux * ux + uy * uy + uz * uz).sqrt();
        if mag > max_mag {
            max_mag = mag;
        }
    }
    let buf = FieldBuffer::new_f64(
        name,
        vec![n_nodes, 3],
        LocationKind::Node.to_tag(),
        case.mesh.units_tag.clone(),
        flat,
    )?;
    Ok((buf, max_mag))
}

fn compute_equilibrium(
    case: &CaseIR,
    layout: &DofLayout,
    f_ext: &[f64],
    reactions: &[f64],
    support_mask: &[bool],
) -> KernelResult<EquilibriumMetrics> {
    let n_nodes = case.mesh.num_nodes();
    let mut nodal_loads = Vec::with_capacity(n_nodes);
    let mut force_scale = 0.0_f64;

    for nid in 0..n_nodes {
        let node = NodeId(nid);
        let mut f_total = [0.0; 3];
        for (k, dof) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
            if let Some(d) = layout.node_dof(node, *dof) {
                f_total[k] += f_ext[d];
                force_scale += f_ext[d].abs();
                if support_mask[d] {
                    f_total[k] += reactions[d];
                }
            }
        }
        nodal_loads.push((case.mesh.coords[nid], f_total, [0.0; 3]));
    }

    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [f64::NEG_INFINITY; 3];
    for c in &case.mesh.coords {
        for k in 0..3 {
            min_c[k] = min_c[k].min(c[k]);
            max_c[k] = max_c[k].max(c[k]);
        }
    }
    let l0 = ((max_c[0] - min_c[0]).powi(2)
        + (max_c[1] - min_c[1]).powi(2)
        + (max_c[2] - min_c[2]).powi(2))
    .sqrt()
    .max(1.0);
    let f0 = force_scale.max(1.0);

    compute_equilibrium_metrics([0.0, 0.0, 0.0], &nodal_loads, f0, l0)
}
