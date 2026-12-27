//! Pure-Rust Material Nonlinear Static (`SOL 106`) kernel shared by `PortableExecutor`
//! (`solver.nonlinear_loop`), `ControlSession::solve_sol106`, and `crates/py-sdk`
//! (`Sol106Stepper` / `sol_106.py`) (§8.5).

use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, FieldBuffer, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::session::CancellationToken;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::algebra::LinearSolver;
use kits::continuum::ConstitutiveModel;
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_VARIATIONAL};
use kits::variational::builtin::generate_quad4_grid;
use kits::variational::{
    compute_equilibrium_metrics, AnalysisSequence, CaseIR, ConstraintId, ConstraintRowKind,
    ConstraintSet, ContactFormulation, DofKind, DofLayout, ElemId, EquilibriumMetrics,
    IndependentLoadCase, LoadSet, MaterialId, MaterialSpec, NodeId, PhysicalSystem, PropertyId,
    PropertySpec, SectionSpec, SurfaceTraction,
};
use plugin_fem::{
    deformed_node_coords, validate_nlgeom_supported_case, FemAssembler, FemAssemblyConfig,
    FemMaterialState,
};
use plugin_materials::{
    finite_strain_model_from_spec, DruckerPrager, J2Plastic, DRUCKER_PRAGER_NUM_STATE_VARS,
    DRUCKER_PRAGER_PLUGIN_ID, J2_PLASTIC_NUM_STATE_VARS, J2_PLASTIC_PLUGIN_ALIAS,
    J2_PLASTIC_PLUGIN_ID,
};
use plugin_solvers::nonlinear::{AnchorRetentionPolicy, IncrementSummary, NonlinearAnchor};
use plugin_solvers::{
    step_increment, CutbackConfig, FaerLltConfig, FaerLltSolver, FaerLuConfig, FaerLuSolver,
    IncrementalNonlinearDriver, LineSearchConfig, NewtonConfig, NewtonMethod, NonlinearEvaluator,
    StepOutcome, TrialEvaluation,
};
use serde::{Deserialize, Serialize};

/// Computes deterministic 128-bit FNV-1a hex fingerprint for canonical byte slices.
fn fnv1a_128_hex(bytes: &[u8]) -> String {
    const OFFSET_BASIS: u128 = 0x6c62272e07bb014262b821756295c58d;
    const PRIME: u128 = 0x0000000001000000000000000000013b;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u128::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    format!("{hash:032x}")
}

/// Computes deterministic `(model_version_hash, material_version)` fingerprints for a `CaseIR`.
pub fn compute_case_anchor_versions(case: &CaseIR) -> (String, String) {
    let model_bytes = serde_json::to_vec(case).unwrap_or_default();
    let mat_bytes = serde_json::to_vec(&case.materials).unwrap_or_default();
    (
        format!("model_{}", fnv1a_128_hex(&model_bytes)),
        format!("mat_{}", fnv1a_128_hex(&mat_bytes)),
    )
}

/// Configuration for `SOL 106` incremental nonlinear static execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sol106Config {
    pub load_targets: Vec<f64>,
    pub method: String,
    pub solver: String,
    pub rel_tol: f64,
    pub abs_tol: f64,
    pub max_iters: usize,
    pub line_search: bool,
    pub initial_step_size: f64,
    pub min_step_size: f64,
    pub max_step_size: f64,
    pub cutback_factor: f64,
    pub growth_factor: f64,
    pub growth_iter_threshold: usize,
    pub max_cutbacks: usize,
    pub subcase_id: Option<u32>,
    pub deterministic: bool,
    pub use_bbar: bool,
    pub max_anchors: usize,
    #[serde(default)]
    pub nlgeom: bool,
}

impl Default for Sol106Config {
    fn default() -> Self {
        Self {
            load_targets: vec![1.0],
            method: "full_newton".to_string(),
            solver: "faer_lu".to_string(),
            rel_tol: 1e-8,
            abs_tol: 1e-12,
            max_iters: 25,
            line_search: true,
            initial_step_size: 0.25,
            min_step_size: 1e-4,
            max_step_size: 1.0,
            cutback_factor: 0.5,
            growth_factor: 1.5,
            growth_iter_threshold: 5,
            max_cutbacks: 12,
            subcase_id: None,
            deterministic: false,
            use_bbar: false,
            max_anchors: 3,
            nlgeom: false,
        }
    }
}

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
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    let case = CaseIR {
        name: "builtin_drucker_prager_quad4".to_string(),
        mesh: Arc::new(mesh),
        materials: BTreeMap::from([(MaterialId(1), mat)]),
        properties: BTreeMap::from([(PropertyId(1), prop)]),
        load_sets: BTreeMap::from([(1, lset)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "SOL106_STEP".to_string(),
            load_set_id: Some(1),
            constraint_set_id: Some(1),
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
        }]),
        metadata: BTreeMap::new(),
        auto_spc: None,
        auto_spc_eps: None,
        springs: Vec::new(),
        bushings: Vec::new(),
        point_masses: Vec::new(),
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        sol_type: kits::variational::SolutionType::NonlinearStatic106,
        eigen_methods: BTreeMap::new(),
        coupled_mass: false,
        frequency_tables: BTreeMap::new(),
        table_d1s: BTreeMap::new(),
        darea_loads: Vec::new(),
        rload1s: Vec::new(),
        rload2s: Vec::new(),
        dload_combos: BTreeMap::new(),
        lseqs: Vec::new(),
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps: BTreeMap::new(),
        tload1s: Vec::new(),
        tload2s: Vec::new(),
        nlparms: BTreeMap::new(),
        nlgeom: false,
        contact_pairs: Vec::new(),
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
    nlgeom: bool,
}

impl FemNonlinearEvaluator {
    pub fn build(
        case: &CaseIR,
        subcase_id: Option<u32>,
        storage: MatrixStorage,
        deterministic: bool,
        use_bbar: bool,
    ) -> KernelResult<Self> {
        Self::build_with_nlgeom(case, subcase_id, storage, deterministic, use_bbar, false)
    }

    pub fn build_with_nlgeom(
        case: &CaseIR,
        subcase_id: Option<u32>,
        storage: MatrixStorage,
        deterministic: bool,
        use_bbar: bool,
        nlgeom: bool,
    ) -> KernelResult<Self> {
        case.validate()?;
        let effective_nlgeom = case.nlgeom || nlgeom;
        if effective_nlgeom {
            validate_nlgeom_supported_case(case)?;
        }
        let (sc_id, load_set_id, constraint_set_id) = resolve_nonlinear_load_case(case, subcase_id)?;

        let mut assembler = FemAssembler::new(FemAssemblyConfig {
            storage,
            deterministic,
            subcase_id: sc_id,
        })
        .with_bbar(use_bbar)
        .with_nlgeom(effective_nlgeom);

        for (&mat_id, spec) in &case.materials {
            let model: Arc<dyn ConstitutiveModel> = match spec.model_plugin_id.as_str() {
                DRUCKER_PRAGER_PLUGIN_ID => Arc::new(DruckerPrager::from_spec(spec)?),
                J2_PLASTIC_PLUGIN_ID | J2_PLASTIC_PLUGIN_ALIAS => {
                    Arc::new(J2Plastic::from_spec(spec)?)
                }
                _ => plugin_materials::constitutive_model_from_spec(spec)?,
            };
            assembler.register_material(mat_id, model);
            if effective_nlgeom {
                let finite_model = finite_strain_model_from_spec(spec)?;
                assembler.register_finite_material(mat_id, finite_model);
            }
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
            nlgeom: effective_nlgeom,
        })
    }

    pub fn initial_committed_state(&self) -> KernelResult<FemMaterialState> {
        self.assembler
            .initial_material_state_for_dofs(&self.case, self.base_physical.dof_layout.num_dofs())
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
            .map(|(d, (&fi, &fe))| {
                let r_spc = if self.support_dof_mask[d] { fi - fe } else { 0.0 };
                r_spc + nl.contact.rigid_contact_reactions[d]
            })
            .collect();

        let equilibrium = compute_sol106_equilibrium(
            &self.case,
            &self.base_physical.dof_layout,
            &u_full,
            &f_ext_scaled,
            &reactions_full,
            self.nlgeom,
        )?;

        let (disp_buf, max_disp) =
            build_sol106_nodal_field("displacement", &self.case, &self.base_physical.dof_layout, &u_full)?;
        let (reac_buf, _) =
            build_sol106_nodal_field("reaction", &self.case, &self.base_physical.dof_layout, &reactions_full)?;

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

        let mut kappa_flat = Vec::with_capacity(total_gp);
        let mut max_kappa = 0.0_f64;
        for blk_state in &committed_state.blocks {
            if blk_state.num_vars == DRUCKER_PRAGER_NUM_STATE_VARS
                || blk_state.num_vars == J2_PLASTIC_NUM_STATE_VARS
            {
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
            contact_active_count: nl.contact.active_count,
            contact_stick_count: nl.contact.stick_count,
            contact_slip_count: nl.contact.slip_count,
            contact_max_penetration: nl.contact.max_penetration,
            contact_total_normal_force: nl.contact.total_normal_force,
            contact_total_tangential_force: nl.contact.total_tangential_force,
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

    fn estimate_state_bytes(&self, committed: &Self::CommittedState) -> usize {
        committed
            .blocks
            .iter()
            .map(|b| b.data.len() * std::mem::size_of::<f64>() + std::mem::size_of_val(b))
            .sum::<usize>()
            + std::mem::size_of::<FemMaterialState>()
    }
}

/// Recovered physical fields at a converged SOL 106 state.
#[derive(Debug, Clone)]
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
    pub contact_active_count: usize,
    pub contact_stick_count: usize,
    pub contact_slip_count: usize,
    pub contact_max_penetration: f64,
    pub contact_total_normal_force: f64,
    pub contact_total_tangential_force: f64,
}

/// Per-increment summary emitted in `Sol106RunResult.increments`.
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

/// Pure-Rust result returned by `run_sol106_incremental` and `solver.nonlinear_loop`.
#[derive(Clone)]
pub struct Sol106RunResult {
    pub final_load_factor: f64,
    pub total_iterations: usize,
    pub total_cutbacks: usize,
    pub total_factorizations: usize,
    pub total_duration_ms: f64,
    pub thread_budget: usize,
    pub fields: RecoveredSol106Fields,
    pub increments: Vec<Sol106IncrementSummary>,
    pub anchors: Vec<NonlinearAnchor<FemMaterialState>>,
    pub path_cursor: Vec<f64>,
}

impl std::fmt::Debug for Sol106RunResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sol106RunResult")
            .field("final_load_factor", &self.final_load_factor)
            .field("total_iterations", &self.total_iterations)
            .field("total_cutbacks", &self.total_cutbacks)
            .field("total_factorizations", &self.total_factorizations)
            .field("total_duration_ms", &self.total_duration_ms)
            .field("thread_budget", &self.thread_budget)
            .field("increments_len", &self.increments.len())
            .field("anchors_len", &self.anchors.len())
            .finish()
    }
}

/// Builds a validated `NewtonConfig` from method name and tolerances.
pub fn build_newton_config_kernel(
    method: &str,
    rel_tol: f64,
    abs_tol: f64,
    max_iters: usize,
    line_search: bool,
) -> KernelResult<NewtonConfig> {
    let m = match method.trim().to_ascii_lowercase().as_str() {
        "full_newton" | "newton" | "full" => NewtonMethod::FullNewton,
        "modified_newton" | "modified" => NewtonMethod::ModifiedNewton,
        other => {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Unknown nonlinear method '{other}' (expected 'full_newton' or 'modified_newton')"
                ),
            ));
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
    cfg.validate()?;
    Ok(cfg)
}

pub fn effective_sol106_thread_budget(thread_budget: usize, deterministic: bool) -> usize {
    if deterministic {
        1
    } else {
        thread_budget.max(1)
    }
}

pub fn build_sol106_linear_solver_kernel(
    solver: &str,
    deterministic: bool,
    thread_budget: usize,
) -> KernelResult<(MatrixStorage, Box<dyn LinearSolver>)> {
    let eff_threads = effective_sol106_thread_budget(thread_budget, deterministic);
    match solver.trim().to_ascii_lowercase().as_str() {
        "faer_lu" | "lu" => {
            let s = FaerLuSolver::new(FaerLuConfig {
                deterministic,
                thread_budget: eff_threads,
                ..FaerLuConfig::default()
            })?;
            Ok((MatrixStorage::General, Box::new(s)))
        }
        "faer_llt" | "llt" => {
            let s = FaerLltSolver::new(FaerLltConfig {
                deterministic,
                thread_budget: eff_threads,
                ..FaerLltConfig::default()
            })?;
            Ok((MatrixStorage::SymmetricLower, Box::new(s)))
        }
        other => Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "Unsupported SOL 106 linear solver '{other}' (expected 'faer_lu' or 'faer_llt')"
            ),
        )),
    }
}

/// Pure-Rust incremental `SOL 106` driver executing Full/Modified Newton + Backtracking
/// LineSearch + Adaptive Cutback + streaming commit summaries + memory-bounded path-aware anchors.
pub fn run_sol106_incremental(
    case: &CaseIR,
    cfg: &Sol106Config,
    thread_budget: usize,
    cancel: &CancellationToken,
) -> KernelResult<Sol106RunResult> {
    // Inherit NASTRAN `NLPARM` controls when present on the active subcase / CaseIR and
    // the caller left `Sol106Config` at its default increment/iteration settings.
    let mut eff_cfg = cfg.clone();
    let default_cfg = Sol106Config::default();
    let active_nlparm = resolve_active_nlparm(case, cfg.subcase_id);
    if let Some(nlp) = active_nlparm {
        if (eff_cfg.initial_step_size - default_cfg.initial_step_size).abs() <= 1e-15 {
            let step = (1.0 / (nlp.ninc.max(1) as f64)).clamp(eff_cfg.min_step_size, 1.0);
            eff_cfg.initial_step_size = step;
            eff_cfg.max_step_size = eff_cfg.max_step_size.min(step.max(eff_cfg.min_step_size));
        }
        if eff_cfg.max_iters == default_cfg.max_iters {
            eff_cfg.max_iters = nlp.max_iter.max(1);
        }
        if (eff_cfg.rel_tol - default_cfg.rel_tol).abs() <= 1e-18 {
            let tol = nlp.eps_p.min(nlp.eps_u).clamp(1e-12, 1e-2);
            eff_cfg.rel_tol = eff_cfg.rel_tol.min(tol);
        }
    }
    let cfg = &eff_cfg;

    let eff_threads = effective_sol106_thread_budget(thread_budget, cfg.deterministic);
    let (storage, linear_solver) =
        build_sol106_linear_solver_kernel(&cfg.solver, cfg.deterministic, eff_threads)?;
    let newton = build_newton_config_kernel(
        &cfg.method,
        cfg.rel_tol,
        cfg.abs_tol,
        cfg.max_iters,
        cfg.line_search,
    )?;
    let cutback = CutbackConfig {
        initial_step_size: cfg.initial_step_size,
        min_step_size: cfg.min_step_size,
        max_step_size: cfg.max_step_size,
        cutback_factor: cfg.cutback_factor,
        growth_factor: cfg.growth_factor,
        growth_iter_threshold: cfg.growth_iter_threshold,
        max_cutbacks: cfg.max_cutbacks,
    };
    let (model_version_hash, material_version) = compute_case_anchor_versions(case);
    let driver = IncrementalNonlinearDriver::new(newton, cutback)?
        .with_retention(AnchorRetentionPolicy {
            max_anchors: cfg.max_anchors,
            max_anchor_bytes: None,
            retain_all_step_displacements: false,
        })
        .with_compatibility(model_version_hash, material_version);

    let evaluator = FemNonlinearEvaluator::build_with_nlgeom(
        case,
        cfg.subcase_id,
        storage,
        cfg.deterministic,
        cfg.use_bbar,
        cfg.nlgeom,
    )?;
    let initial_committed = evaluator.initial_committed_state()?;
    let initial_u = vec![0.0; evaluator.num_dofs()];

    let has_augmented_lagrange = case
        .contact_pairs
        .iter()
        .any(|cp| cp.formulation == ContactFormulation::AugmentedLagrange);

    if !has_augmented_lagrange {
        let mut summaries = Vec::new();
        let mut on_commit = |summary: &IncrementSummary,
                             u_conv: &[f64],
                             committed: &FemMaterialState|
         -> KernelResult<()> {
            let flds = evaluator.recover_fields(committed, u_conv, summary.load_factor)?;
            summaries.push(Sol106IncrementSummary {
                step_id: summary.step_index,
                load_factor: summary.load_factor,
                step_size: summary.step_size,
                iterations: summary.iterations,
                factorizations: summary.factorizations,
                line_search_backtracks: summary.line_search_backtracks,
                final_residual: summary.residual_norm,
                final_rel_residual: summary.rel_residual,
                max_displacement: flds.max_displacement,
                max_kappa: flds.max_kappa,
                mean_stress: flds.mean_stress,
            });
            Ok(())
        };

        let inc_res = driver
            .run_incremental_with_anchors(
                initial_committed,
                &initial_u,
                0.0,
                &cfg.load_targets,
                &evaluator,
                linear_solver.as_ref(),
                Some(cancel),
                None,
                Some(&mut on_commit),
            )
            .map_err(|failure| failure.error)?;

        let final_fields = evaluator.recover_fields(
            &inc_res.committed_state,
            &inc_res.final_u,
            inc_res.final_load_factor,
        )?;

        return Ok(Sol106RunResult {
            final_load_factor: inc_res.final_load_factor,
            total_iterations: inc_res.total_iterations,
            total_cutbacks: inc_res.total_cutbacks,
            total_factorizations: inc_res.total_factorizations,
            total_duration_ms: inc_res.total_duration_ms,
            thread_budget: eff_threads,
            fields: final_fields,
            increments: summaries,
            anchors: inc_res.anchors,
            path_cursor: inc_res.path_cursor,
        });
    }

    // Augmented-Lagrange Uzawa outer loop preserving strict M5 committed/trial semantics:
    // material & frictional slip state is held at `step_start_committed` while normal multipliers
    // `λ_n <- max(0, λ_n - ε_n g_n)` are updated until `max(-g_n) <= al_penetration_tol`, then
    // committed atomically once both equilibrium and penetration tolerance converge!
    let t_start = std::time::Instant::now();
    let al_tol = case
        .contact_pairs
        .iter()
        .filter(|cp| cp.formulation == ContactFormulation::AugmentedLagrange)
        .map(|cp| cp.al_penetration_tol)
        .fold(f64::INFINITY, f64::min);
    let al_max_augments = case
        .contact_pairs
        .iter()
        .filter(|cp| cp.formulation == ContactFormulation::AugmentedLagrange)
        .map(|cp| cp.al_max_augments)
        .max()
        .unwrap_or(25);

    let max_k_scale = case
        .contact_pairs
        .iter()
        .map(|cp| cp.normal_penalty)
        .fold(1.0_f64, f64::max);
    let al_abs_tol = cfg.abs_tol.max(1e-14 * max_k_scale);
    let newton_for_al = build_newton_config_kernel(
        &cfg.method,
        cfg.rel_tol,
        al_abs_tol,
        cfg.max_iters,
        cfg.line_search,
    )?;

    let mut current_committed = initial_committed;
    let mut current_u = initial_u;
    let mut current_lambda = 0.0_f64;
    let mut total_iterations = 0usize;
    let mut total_cutbacks = 0usize;
    let mut total_factorizations = 0usize;
    let mut summaries = Vec::new();
    let mut anchors = Vec::new();
    let mut path_cursor = Vec::new();
    let (model_hash_al, mat_ver_al) = compute_case_anchor_versions(case);

    for (t_idx, &target_lambda) in cfg.load_targets.iter().enumerate() {
        let step_start_committed = current_committed.clone();
        let mut inc_res = driver
            .run_incremental_with_anchors(
                step_start_committed.clone(),
                &current_u,
                current_lambda,
                &[target_lambda],
                &evaluator,
                linear_solver.as_ref(),
                Some(cancel),
                None,
                None,
            )
            .map_err(|failure| failure.error)?;

        total_iterations += inc_res.total_iterations;
        total_cutbacks += inc_res.total_cutbacks;
        total_factorizations += inc_res.total_factorizations;

        let mut u_conv = inc_res.final_u.clone();
        let mut conv_state = inc_res.committed_state.clone();
        let mut working_base = step_start_committed;
        let mut last_res_norm = 0.0_f64;
        let mut last_rel_res = 0.0_f64;

        for aug_iter in 0..al_max_augments {
            let max_pen = conv_state.contact.max_penetration(case, true);
            if max_pen <= al_tol {
                break;
            }
            // Uzawa update of λ_n on working_base (without prematurely committing plastic/slip history)
            working_base
                .contact
                .update_augmented_lagrange_multipliers(case, &conv_state.contact);

            let outcome = step_increment(
                &newton_for_al,
                t_idx * 100 + aug_iter + 1,
                &working_base,
                &u_conv,
                target_lambda,
                &evaluator,
                linear_solver.as_ref(),
                Some(cancel),
                None,
            )?;
            match outcome {
                StepOutcome::Converged {
                    u_converged,
                    trial,
                    stats,
                    ..
                } => {
                    total_iterations += stats.iterations;
                    total_factorizations += stats.factorizations;
                    last_res_norm = stats.final_residual;
                    last_rel_res = stats.final_rel_residual;
                    conv_state = evaluator.commit_trial(
                        &working_base,
                        &u_converged,
                        target_lambda,
                        trial,
                    )?;
                    u_conv = u_converged;
                }
                StepOutcome::NotConverged { reason, .. } => {
                    return Err(reason);
                }
            }
        }

        current_committed = conv_state;
        current_u = u_conv;
        current_lambda = target_lambda;
        path_cursor.push(target_lambda);

        let flds = evaluator.recover_fields(&current_committed, &current_u, current_lambda)?;
        summaries.push(Sol106IncrementSummary {
            step_id: t_idx + 1,
            load_factor: current_lambda,
            step_size: (target_lambda - if t_idx == 0 { 0.0 } else { cfg.load_targets[t_idx - 1] }).abs(),
            iterations: total_iterations,
            factorizations: total_factorizations,
            line_search_backtracks: 0,
            final_residual: last_res_norm,
            final_rel_residual: last_rel_res,
            max_displacement: flds.max_displacement,
            max_kappa: flds.max_kappa,
            mean_stress: flds.mean_stress,
        });
        if cfg.max_anchors > 0 {
            let bytes = evaluator.estimate_state_bytes(&current_committed);
            anchors.push(NonlinearAnchor::new(
                &model_hash_al,
                &mat_ver_al,
                t_idx + 1,
                path_cursor.clone(),
                current_lambda,
                current_u.clone(),
                current_committed.clone(),
                bytes,
            ));
            while anchors.len() > cfg.max_anchors {
                anchors.remove(0);
            }
        }
        inc_res.anchors.clear();
    }

    let final_fields = evaluator.recover_fields(&current_committed, &current_u, current_lambda)?;

    Ok(Sol106RunResult {
        final_load_factor: current_lambda,
        total_iterations,
        total_cutbacks,
        total_factorizations,
        total_duration_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        thread_budget: eff_threads,
        fields: final_fields,
        increments: summaries,
        anchors,
        path_cursor,
    })
}

fn resolve_active_nlparm(
    case: &CaseIR,
    subcase_id: Option<u32>,
) -> Option<&kits::variational::NlparmSpec> {
    if let AnalysisSequence::IndependentCases(cases) = &case.analysis {
        let lc = match subcase_id {
            Some(id) => cases.iter().find(|c| c.id == id),
            None => cases.first(),
        };
        if let Some(nlid) = lc.and_then(|c| c.nlparm_set_id) {
            if let Some(spec) = case.nlparms.get(&nlid) {
                return Some(spec);
            }
        }
    }
    case.nlparms.values().next()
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

fn build_sol106_nodal_field(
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

fn compute_sol106_equilibrium(
    case: &CaseIR,
    layout: &DofLayout,
    u_full: &[f64],
    f_ext: &[f64],
    reactions: &[f64],
    nlgeom: bool,
) -> KernelResult<EquilibriumMetrics> {
    let n_nodes = case.mesh.num_nodes();
    let mut nodal_loads = Vec::with_capacity(n_nodes);
    let mut force_scale = 0.0_f64;

    for nid in 0..n_nodes {
        let node = NodeId(nid);
        let mut f_total = [0.0; 3];
        for (k, dof) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
            if let Some(d) = layout.node_dof(node, *dof) {
                f_total[k] += f_ext[d] + reactions[d];
                force_scale += f_ext[d].abs().max(reactions[d].abs());
            }
        }
        let pos = if nlgeom {
            deformed_node_coords(case, layout, u_full, node)
        } else {
            case.mesh.coords[nid]
        };
        nodal_loads.push((pos, f_total, [0.0; 3]));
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
