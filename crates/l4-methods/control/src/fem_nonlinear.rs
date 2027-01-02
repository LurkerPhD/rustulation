//! Pure-Rust Material Nonlinear Static (`SOL 106`) kernel shared by `PortableExecutor`
//! (`solver.nonlinear_loop`), `ControlSession::solve_sol106`, and `crates/py-sdk`
//! (`Sol106Stepper` / `sol_106.py`) (§8.5).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, FieldBuffer, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::session::CancellationToken;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::algebra::{LinearSolver, SystemPass, SystemSolution, UndoToken};
use continuum::ConstitutiveModel;
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_VARIATIONAL};
use fem_ir::builtin::generate_quad4_grid;
use fem_ir::{
    compute_equilibrium_metrics, compute_support_reactions, AnalysisSequence, CaseIR,
    ConstraintId, ConstraintRowKind, ConstraintSet, ContactFormulation, DofKind, DofLayout,
    ElemId, EquilibriumMetrics, IndependentLoadCase, LoadSet, MaterialId, MaterialSpec,
    ModelChangeKind, NodeId, PhysicalSystem, PropertyId, PropertySpec, SectionSpec,
    SurfaceTraction,
};
use plugin_fem::{
    activity_mask_from_case, deformed_node_coords, expand_case_ties_if_present,
    validate_nlgeom_supported_case, ElementActivityMask, FemAssembler, FemAssemblyConfig,
    FemMaterialState, PreTensionBuilder, DEFAULT_DEACTIVATED_ELEMENT_SCALE,
};
use plugin_materials::{
    finite_strain_model_from_spec, DruckerPrager, J2Plastic, DRUCKER_PRAGER_NUM_STATE_VARS,
    DRUCKER_PRAGER_PLUGIN_ID, FINITE_J2_NUM_STATE_VARS, J2_PLASTIC_NUM_STATE_VARS,
    J2_PLASTIC_PLUGIN_ALIAS, J2_PLASTIC_PLUGIN_ID,
};
use plugin_solvers::nonlinear::{AnchorRetentionPolicy, IncrementSummary, NonlinearAnchor};
use plugin_solvers::{
    step_increment, CutbackConfig, EliminationConstraintPass, LineSearchConfig,
    LocalFrameRotationPass, NewtonConfig, NewtonMethod, NonlinearEvaluator, SolverOptions,
    StepOutcome, TrialEvaluation, solvers,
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
        sol_type: fem_ir::SolutionType::NonlinearStatic106,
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

/// Prepares a `CaseIR` for `SOL 106` nonlinear static analysis:
/// 1. Validates Mortar contact declarations (fails closed when mortar pairs exist without NTS
///    fallback; emits a non-silent warning when evaluating the NTS fallback alongside mortar).
/// 2. Expands `*TIE` / `BCTABLE IGLUE=1` / Simcenter `BGSET` declarations via
///    `expand_case_ties_if_present`.
/// 3. Expands `*PRE-TENSION SECTION` declarations via `PreTensionBuilder` into `InternalMpc`
///    rows (and missing ref-node preload SPC/force entries without duplicating `.inp` cards).
fn prepare_sol106_case(case: &CaseIR) -> KernelResult<(Cow<'_, CaseIR>, Vec<String>)> {
    let mut warnings = Vec::new();
    let mortar_pairs = case.mortar_contact_pairs();
    if !mortar_pairs.is_empty() {
        let names: Vec<&str> = mortar_pairs.iter().map(|p| p.name.as_str()).collect();
        if case.contact_pairs.is_empty() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "SOL 106 received {} surface-to-surface Mortar contact pair(s) [{}] with no NTS contact_pairs fallback; SOL 106 currently evaluates NTS contact_pairs (use plugin_fem::solve_mortar_contact for dual-mortar contact)",
                    mortar_pairs.len(),
                    names.join(", ")
                ),
            ));
        }
        warnings.push(format!(
            "SOL 106: Case defines {} surface-to-surface Mortar contact pair(s) [{}] alongside {} NTS contact pair(s); evaluating NTS contact_pairs fallback",
            mortar_pairs.len(),
            names.join(", "),
            case.contact_pairs.len()
        ));
    }

    let tie_expanded = expand_case_ties_if_present(case)?;
    let pt_specs = tie_expanded.pretension_sections();
    if pt_specs.is_empty() && warnings.is_empty() {
        return Ok((tie_expanded, warnings));
    }

    let mut expanded = tie_expanded.into_owned();
    if !warnings.is_empty() {
        expanded.metadata.insert(
            "sol106.mortar_contact_fallback_warning".to_string(),
            warnings.join(" | "),
        );
    }

    if !pt_specs.is_empty() {
        let mut next_cid = expanded
            .constraint_sets
            .values()
            .flat_map(|cs| cs.rows.iter().map(|r| r.id.0))
            .max()
            .unwrap_or(0)
            + 1;
        let pt_builder = PreTensionBuilder::default();
        let mut built = Vec::with_capacity(pt_specs.len());
        for spec in &pt_specs {
            let out = pt_builder.build(&expanded.mesh, spec, &mut next_cid)?;
            built.push((spec.clone(), out));
        }

        // Ensure every subcase/step references a ConstraintSet so pretension MPCs are active.
        let needs_default_cs = match &expanded.analysis {
            AnalysisSequence::IndependentCases(cases) => {
                cases.iter().any(|lc| lc.constraint_set_id.is_none())
            }
            AnalysisSequence::SequentialSteps(steps) => {
                steps.iter().any(|st| st.constraint_set_id.is_none())
            }
        };
        if needs_default_cs {
            let new_cs_id = expanded.constraint_sets.keys().max().copied().unwrap_or(0) + 1;
            expanded
                .constraint_sets
                .insert(new_cs_id, ConstraintSet::new(new_cs_id, "PRETENSION_AUTO"));
            match &mut expanded.analysis {
                AnalysisSequence::IndependentCases(cases) => {
                    for lc in cases {
                        if lc.constraint_set_id.is_none() {
                            lc.constraint_set_id = Some(new_cs_id);
                        }
                    }
                }
                AnalysisSequence::SequentialSteps(steps) => {
                    for st in steps {
                        if st.constraint_set_id.is_none() {
                            st.constraint_set_id = Some(new_cs_id);
                        }
                    }
                }
            }
        }

        for cs in expanded.constraint_sets.values_mut() {
            for (spec, out) in &built {
                let prefix = format!("pretension:{}:", spec.name);
                let already_has_mpc = cs
                    .rows
                    .iter()
                    .any(|r| r.label.as_deref().unwrap_or("").starts_with(&prefix));
                if !already_has_mpc {
                    cs.rows.extend(out.mpc_rows.iter().cloned());
                }
                if let Some(ref spc) = out.displacement_spc {
                    let has_ref_spc = cs.rows.iter().any(|r| {
                        r.kind == ConstraintRowKind::Support
                            && r.terms.len() == 1
                            && r.terms[0].node == spec.ref_node
                            && r.terms[0].dof == DofKind::Tx
                    });
                    if !has_ref_spc {
                        cs.rows.push(spc.clone());
                    }
                }
            }
        }

        // Apply `preload_force` only when a subcase/step does not already define a nodal load
        // or displacement lock SPC on `(spec.ref_node, DofKind::Tx)`.
        let has_any_force = built.iter().any(|(_, out)| out.force_load.is_some());
        if has_any_force {
            let needs_default_ls = match &expanded.analysis {
                AnalysisSequence::IndependentCases(cases) => {
                    cases.iter().any(|lc| lc.load_set_id.is_none())
                }
                AnalysisSequence::SequentialSteps(steps) => {
                    steps.iter().any(|st| st.load_set_id.is_none())
                }
            };
            if needs_default_ls {
                let new_ls_id = expanded.load_sets.keys().max().copied().unwrap_or(0) + 1;
                expanded.load_sets.insert(
                    new_ls_id,
                    LoadSet {
                        id: new_ls_id,
                        name: "PRETENSION_LOAD_AUTO".to_string(),
                        nodal_loads: Vec::new(),
                        tractions: Vec::new(),
                        varying_tractions: Vec::new(),
                        body_forces: Vec::new(),
                        line_loads: Vec::new(),
                        mass_gravity_accelerations: Vec::new(),
                        rotational_loads: Vec::new(),
                    },
                );
                match &mut expanded.analysis {
                    AnalysisSequence::IndependentCases(cases) => {
                        for lc in cases {
                            if lc.load_set_id.is_none() {
                                lc.load_set_id = Some(new_ls_id);
                            }
                        }
                    }
                    AnalysisSequence::SequentialSteps(steps) => {
                        for st in steps {
                            if st.load_set_id.is_none() {
                                st.load_set_id = Some(new_ls_id);
                            }
                        }
                    }
                }
            }

            let step_pairs: Vec<(Option<u32>, Option<u32>)> = match &expanded.analysis {
                AnalysisSequence::IndependentCases(cases) => cases
                    .iter()
                    .map(|lc| (lc.load_set_id, lc.constraint_set_id))
                    .collect(),
                AnalysisSequence::SequentialSteps(steps) => steps
                    .iter()
                    .map(|st| (st.load_set_id, st.constraint_set_id))
                    .collect(),
            };
            for (ls_opt, cs_opt) in step_pairs {
                let Some(ls_id) = ls_opt else {
                    continue;
                };
                for (spec, out) in &built {
                    let Some(force) = out.force_load else {
                        continue;
                    };
                    let ref_is_locked = cs_opt
                        .and_then(|cid| expanded.constraint_sets.get(&cid))
                        .is_some_and(|cs| {
                            cs.rows.iter().any(|r| {
                                r.kind == ConstraintRowKind::Support
                                    && r.terms.len() == 1
                                    && r.terms[0].node == spec.ref_node
                                    && r.terms[0].dof == DofKind::Tx
                            })
                        });
                    if ref_is_locked {
                        continue;
                    }
                    if let Some(ls) = expanded.load_sets.get_mut(&ls_id) {
                        let already_loaded = ls
                            .nodal_loads
                            .iter()
                            .any(|nl| nl.node == spec.ref_node && nl.dof == DofKind::Tx);
                        if !already_loaded {
                            ls.nodal_loads.push(force);
                        }
                    }
                }
            }
        }

        expanded.set_pretension_sections(&[]);
    }

    Ok((Cow::Owned(expanded), warnings))
}

#[derive(Clone)]
struct MpcEliminationState {
    pass: EliminationConstraintPass,
    token: UndoToken,
    u0_end: Vec<f64>,
    u0_start: Vec<f64>,
}

/// Firewall-compliant `NonlinearEvaluator` wrapping `FemAssembler` with Dirichlet SPC and
/// general linear MPC (`*TIE`, `*PRE-TENSION SECTION`, `RBE2`/`RBE3`, `*EQUATION`) elimination.
#[derive(Clone)]
pub struct FemNonlinearEvaluator {
    case: CaseIR,
    assembler: Arc<FemAssembler>,
    base_physical: PhysicalSystem,
    // Only populated for path-independent, small-strain elastic contact; grows monotonically
    // when new active contact pairs appear so subsequent Newton iterations reuse both stencil
    // and symbolic factor.
    elastic_free: Arc<std::sync::Mutex<Option<CscMatrix>>>,
    free_dofs: Vec<usize>,
    full_to_free: Vec<Option<usize>>,
    prescribed: Vec<(usize, f64)>,
    mpc_elim: Option<MpcEliminationState>,
    support_dof_mask: Vec<bool>,
    rotation: LocalFrameRotationPass,
    // A sequential step interpolates from its parent's effective boundary data.
    start_force: Option<Vec<f64>>,
    start_prescribed: BTreeMap<usize, f64>,
    use_bbar: bool,
    storage: MatrixStorage,
    nlgeom: bool,
    has_custom_materials: bool,
    warnings: Vec<String>,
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
        Self::build_with_custom_materials(
            case,
            subcase_id,
            storage,
            deterministic,
            use_bbar,
            nlgeom,
            &BTreeMap::new(),
        )
    }

    /// Builds a standalone nonlinear evaluator with optional caller-supplied constitutive
    /// plugin overrides (e.g., `PythonBatchConstitutive` or C-ABI `.so` models) keyed by `MaterialId`.
    pub fn build_with_custom_materials(
        case: &CaseIR,
        subcase_id: Option<u32>,
        storage: MatrixStorage,
        deterministic: bool,
        use_bbar: bool,
        nlgeom: bool,
        custom_materials: &BTreeMap<MaterialId, Arc<dyn ConstitutiveModel>>,
    ) -> KernelResult<Self> {
        let (prepared, warnings) = prepare_sol106_case(case)?;
        let path = analysis_path(prepared.as_ref(), subcase_id)?;
        if path.len() != 1 {
            return Err(invalid_path("A standalone stepper cannot skip parent steps. Use solve_sol106 to execute the history"));
        }
        Self::build_step_with_custom_and_mask(
            prepared.as_ref(),
            path[0],
            storage,
            deterministic,
            use_bbar,
            nlgeom,
            custom_materials,
            None,
            warnings,
        )
    }

    /// Returns any non-fatal diagnostic warnings recorded when building this evaluator
    /// (for example, NTS fallback alongside declared Mortar contact pairs).
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    #[allow(clippy::too_many_arguments)]
    fn build_step_with_mask(
        case: &CaseIR,
        step: u32,
        storage: MatrixStorage,
        deterministic: bool,
        use_bbar: bool,
        nlgeom: bool,
        activity_mask: Option<ElementActivityMask>,
        warnings: Vec<String>,
    ) -> KernelResult<Self> {
        Self::build_step_with_custom_and_mask(
            case,
            step,
            storage,
            deterministic,
            use_bbar,
            nlgeom,
            &BTreeMap::new(),
            activity_mask,
            warnings,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_step_with_custom_and_mask(
        case: &CaseIR,
        step: u32,
        storage: MatrixStorage,
        deterministic: bool,
        use_bbar: bool,
        nlgeom: bool,
        custom_materials: &BTreeMap<MaterialId, Arc<dyn ConstitutiveModel>>,
        activity_mask: Option<ElementActivityMask>,
        warnings: Vec<String>,
    ) -> KernelResult<Self> {
        case.validate()?;
        let subcase_id = Some(step);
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

        let full_activity_mask = if let Some(mask) = activity_mask {
            Some(mask)
        } else if !case.model_changes().is_empty() {
            Some(activity_mask_from_case(case, step, DEFAULT_DEACTIVATED_ELEMENT_SCALE)?)
        } else {
            None
        };

        // For `base_physical` (external load vector `f_ext`), strip birth-displacement offsets so
        // linear `+K_e u_birth` is not double-counted alongside nonlinear `f_int(u - u_birth)`,
        // while still zeroing body/thermal loads on deactivated elements.
        if let Some(ref mask) = full_activity_mask {
            let load_mask = ElementActivityMask::from_entity_set(
                mask.entity_set().clone(),
                mask.deactivated_scale(),
            )?;
            assembler.set_activity_mask(Some(load_mask));
        }

        // Track which materials are referenced by solid blocks requiring a FiniteStrainConstitutiveModel.
        let mut solid_mat_ids = std::collections::BTreeSet::new();
        for blk in &case.mesh.blocks {
            if let Some(prop) = case.properties.get(&blk.property_id) {
                if prop.section.analysis_mode().is_some() {
                    solid_mat_ids.insert(prop.material_id);
                }
            }
        }

        for (&mat_id, spec) in &case.materials {
            let model: Arc<dyn ConstitutiveModel> = if let Some(custom) = custom_materials.get(&mat_id) {
                Arc::clone(custom)
            } else {
                match spec.model_plugin_id.as_str() {
                    DRUCKER_PRAGER_PLUGIN_ID => Arc::new(DruckerPrager::from_spec(spec)?),
                    J2_PLASTIC_PLUGIN_ID | J2_PLASTIC_PLUGIN_ALIAS => {
                        Arc::new(J2Plastic::from_spec(spec)?)
                    }
                    _ => plugin_materials::constitutive_model_from_spec(spec)?,
                }
            };
            assembler.register_material(mat_id, model);
            if effective_nlgeom {
                if solid_mat_ids.contains(&mat_id) {
                    let finite_model = finite_strain_model_from_spec(spec)?;
                    assembler.register_finite_material(mat_id, finite_model);
                } else if let Ok(finite_model) = finite_strain_model_from_spec(spec) {
                    assembler.register_finite_material(mat_id, finite_model);
                }
            }
        }

        let base_physical = assembler.assemble_physical_system(
            case,
            load_set_id,
            constraint_set_id,
            VersionChain::new(),
        )?;
        // Restore full activity mask (including stress-free birth reference displacements) for
        // nonlinear tangent, internal-force, and stress recovery evaluation.
        if let Some(mask) = full_activity_mask {
            assembler.set_activity_mask(Some(mask));
        }
        let rotation = LocalFrameRotationPass::try_new(
            fem_ir::extract_local_frame_blocks(&case.mesh, &base_physical.dof_layout)?,
        )?;
        let n_full = base_physical.dof_layout.num_dofs();
        let mut support_dof_mask = vec![false; n_full];
        let mut has_general_mpc = false;

        if let Some(cid) = constraint_set_id {
            if let Some(cset) = case.constraint_sets.get(&cid) {
                for row in &cset.rows {
                    if row.kind == ConstraintRowKind::Support {
                        for term in &row.terms {
                            if let Some(dof_idx) = base_physical.dof_layout.node_dof(term.node, term.dof) {
                                support_dof_mask[dof_idx] = true;
                            }
                        }
                    }
                    if row.kind != ConstraintRowKind::Support || row.terms.len() != 1 {
                        has_general_mpc = true;
                    }
                }
            }
        }

        let (free_dofs, full_to_free, prescribed, mpc_elim) = if has_general_mpc {
            let pass = EliminationConstraintPass::try_new(
                base_physical.constraints_support.clone(),
                base_physical.constraints_mpc.clone(),
            )?;
            let mut reduced = base_physical.into_initial_reduced();
            if !rotation.is_empty() {
                reduced = rotation.forward(reduced)?.0;
            }
            let (after_mpc, token) = pass.forward(reduced)?;
            let master_dofs = EliminationConstraintPass::master_to_full_dofs(&token).ok_or_else(|| {
                domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    "EliminationConstraintPass did not expose master DOF map",
                )
            })?;
            let zero_sol = SystemSolution {
                versions: token.after_versions,
                subcase_id: token.subcase_id,
                u: vec![0.0; after_mpc.active_dof_count],
                lambda_support: None,
                lambda_mpc: None,
            };
            let u0_end = pass.backward(zero_sol, &token)?.u;
            let mut f2f = vec![None; n_full];
            for (i, &d) in master_dofs.iter().enumerate() {
                f2f[d] = Some(i);
            }
            let mpc_state = MpcEliminationState {
                pass,
                token,
                u0_end,
                u0_start: vec![0.0; n_full],
            };
            (master_dofs, f2f, Vec::new(), Some(mpc_state))
        } else {
            let mut prescribed_map: BTreeMap<usize, f64> = BTreeMap::new();
            if let Some(cid) = constraint_set_id {
                if let Some(cset) = case.constraint_sets.get(&cid) {
                    for row in &cset.rows {
                        let term = row.terms[0];
                        if let Some(dof_idx) = base_physical.dof_layout.node_dof(term.node, term.dof) {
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
            (free_dofs, full_to_free, prescribed, None)
        };

        Ok(Self {
            case: case.clone(),
            assembler: Arc::new(assembler),
            base_physical,
            elastic_free: Default::default(),
            free_dofs,
            full_to_free,
            prescribed,
            mpc_elim,
            support_dof_mask,
            rotation,
            start_force: None,
            start_prescribed: BTreeMap::new(),
            use_bbar,
            storage,
            nlgeom: effective_nlgeom,
            has_custom_materials: !custom_materials.is_empty(),
            warnings,
        })
    }

    /// Solver and step-size changes are allowed. Physical path and state layout are not.
    pub fn anchor_versions(&self) -> (String, String) {
        let (model, material) = compute_case_anchor_versions(&self.case);
        (format!("{model}:sol106:v2:case={}:nlgeom={}:bbar={}",
            self.base_physical.subcase_id, self.nlgeom, self.use_bbar), material)
    }

    /// Start from the parent's converged physical state, even if a support is
    /// released or a previously free component becomes prescribed (OP=NEW).
    /// Material and contact histories are indexed in the unchanged full layout.
    fn follow(
        &mut self,
        previous: Self,
        previous_u: Vec<f64>,
        committed: &FemMaterialState,
    ) -> KernelResult<Vec<f64>> {
        if self.base_physical.dof_layout != previous.base_physical.dof_layout {
            return Err(invalid_path("SOL 106 step changes the full DOF layout"));
        }
        if self.free_dofs == previous.free_dofs
            && self.mpc_elim.is_none()
            && previous.mpc_elim.is_none()
        {
            self.start_force = Some(previous.base_physical.f_ext);
            self.start_prescribed = previous.prescribed.into_iter().collect();
            return Ok(previous_u);
        }

        let full = previous.expand_full_u(&previous_u, 1.0);
        let local = self.rotation.global_to_local(&full)?;
        let next_u_free: Vec<f64> = self.free_dofs.iter().map(|&d| local[d]).collect();
        if let Some(ref mut mpc) = self.mpc_elim {
            let sol = SystemSolution {
                versions: mpc.token.after_versions,
                subcase_id: mpc.token.subcase_id,
                u: next_u_free.clone(),
                lambda_support: None,
                lambda_mpc: None,
            };
            let u_at_1 = mpc.pass.backward(sol, &mpc.token)?.u;
            mpc.u0_start = local
                .iter()
                .zip(u_at_1.iter().zip(mpc.u0_end.iter()))
                .map(|(&loc, (&u1, &u0e))| loc - (u1 - u0e))
                .collect();
        } else {
            self.start_prescribed = self.prescribed.iter().map(|&(d, _)| (d, local[d])).collect();
        }

        // Replace each removed SPC by its last reaction, ramped to zero over
        // the new step. Use the local CD components to select released DOFs.
        let mut force = previous.base_physical.f_ext.clone();
        if self.free_dofs.iter().any(|&d| previous.support_dof_mask[d]) {
            let old = previous.assembler.assemble_tangent_and_internal_forces(
                &previous.case, &previous.base_physical, &full, committed,
            )?;
            let f_int_loc = self.rotation.global_to_local(&old.f_int)?;
            let f_ext_loc = self.rotation.global_to_local(&force)?;
            let r_s_loc = if let Some(ref prev_mpc) = previous.mpc_elim {
                let (_ls, lm) = prev_mpc.pass.recover_multipliers(&f_int_loc, &f_ext_loc, &prev_mpc.token)?;
                compute_support_reactions(
                    &f_int_loc,
                    &f_ext_loc,
                    previous.base_physical.constraints_mpc.as_ref().map(|(c, _)| c),
                    lm.as_deref(),
                )?
            } else {
                f_int_loc
                    .iter()
                    .zip(&f_ext_loc)
                    .map(|(fi, fe)| fi - fe)
                    .collect()
            };
            let mut start = f_ext_loc;
            for &d in &self.free_dofs {
                if previous.support_dof_mask[d] {
                    start[d] += r_s_loc[d];
                }
            }
            force = self.rotation.local_to_global(&start)?;
        }
        self.start_force = Some(force);
        Ok(next_u_free)
    }

    fn external_force(&self, lambda: f64) -> Vec<f64> {
        self.base_physical.f_ext.iter().enumerate().map(|(i, &end)| {
            let start = self.start_force.as_ref().map_or(0.0, |v| v[i]);
            (1.0 - lambda) * start + lambda * end
        }).collect()
    }

    /// Returns the unit-increment reference external force vector `f_ext(1.0) - f_ext(0.0)`
    /// projected onto free DOFs (the reference load vector `q_ref` for Riks arc-length / Newton).
    pub fn reference_external_force_free(&self) -> KernelResult<Vec<f64>> {
        let f1 = self.rotation.global_to_local(&self.external_force(1.0))?;
        let f0 = self.rotation.global_to_local(&self.external_force(0.0))?;
        if let Some(ref mpc) = self.mpc_elim {
            let diff: Vec<f64> = f1.iter().zip(&f0).map(|(&a, &b)| a - b).collect();
            mpc.pass.transform_vector(&diff, &mpc.token)
        } else {
            Ok(self.free_dofs.iter().map(|&d| f1[d] - f0[d]).collect())
        }
    }

    pub fn initial_committed_state(&self) -> KernelResult<FemMaterialState> {
        self.assembler
            .initial_material_state_for_dofs(&self.case, self.base_physical.dof_layout.num_dofs())
    }

    pub fn expand_full_u(&self, u_free: &[f64], load_factor: f64) -> Vec<f64> {
        let u_full = if let Some(ref mpc) = self.mpc_elim {
            let sol = SystemSolution {
                versions: mpc.token.after_versions,
                subcase_id: mpc.token.subcase_id,
                u: u_free.to_vec(),
                lambda_support: None,
                lambda_mpc: None,
            };
            let mut u_loc = mpc
                .pass
                .backward(sol, &mpc.token)
                .expect("validated MPC backward")
                .u;
            let one_minus_l = 1.0 - load_factor;
            if one_minus_l != 0.0 {
                for i in 0..u_loc.len() {
                    u_loc[i] += one_minus_l * (mpc.u0_start[i] - mpc.u0_end[i]);
                }
            }
            u_loc
        } else {
            let mut u_loc = vec![0.0; self.base_physical.dof_layout.num_dofs()];
            for (i, &dof) in self.free_dofs.iter().enumerate() {
                u_loc[dof] = u_free[i];
            }
            for &(dof, g) in &self.prescribed {
                let start = self.start_prescribed.get(&dof).copied().unwrap_or(0.0);
                u_loc[dof] = (1.0 - load_factor) * start + load_factor * g;
            }
            u_loc
        };
        if self.rotation.is_empty() {
            u_full
        } else {
            // The pass and the full vector share the immutable, validated DOF layout.
            self.rotation.local_to_global(&u_full).expect("validated CD blocks")
        }
    }

    fn extract_free_tangent(&self, full_k: &CscMatrix) -> KernelResult<CscMatrix> {
        // Free DOFs are in increasing full-layout order. Filtering a canonical
        // CSC by this monotone map preserves column and row order exactly.
        let n = self.free_dofs.len();
        let mut ptr = Vec::with_capacity(n + 1);
        let mut rows = Vec::with_capacity(full_k.nnz());
        let mut vals = Vec::with_capacity(full_k.nnz());
        ptr.push(0);
        for &c in &self.free_dofs {
            for i in full_k.col_ptrs()[c]..full_k.col_ptrs()[c + 1] {
                if let Some(r) = self.full_to_free[full_k.row_indices()[i]] {
                    rows.push(r);
                    vals.push(full_k.values()[i]);
                }
            }
            ptr.push(rows.len());
        }
        CscMatrix::try_new(n, n, full_k.storage(), full_k.device(), ptr, rows, vals)
    }

    fn reduced_tangent(&self, full: &CscMatrix) -> KernelResult<CscMatrix> {
        let loc: Cow<'_, CscMatrix> = if self.rotation.is_empty() {
            Cow::Borrowed(full)
        } else {
            Cow::Owned(self.rotation.transform_matrix(full)?)
        };
        if let Some(ref mpc) = self.mpc_elim {
            mpc.pass.transform_matrix(loc.as_ref(), &mpc.token)
        } else {
            self.extract_free_tangent(loc.as_ref())
        }
    }

    fn can_reuse_elastic(&self, committed: &FemMaterialState) -> bool {
        !self.has_custom_materials
            && !self.nlgeom
            && self.assembler.activity_mask().is_none()
            && !self.case.contact_pairs.is_empty()
            && self.case.thermal_load_sets.is_empty()
            && self.case.materials.values().all(|m| m.model_plugin_id == plugin_materials::ELASTIC_PLUGIN_ID)
            && committed.blocks.iter().all(|b| b.num_vars == 0)
    }

    /// Keep one monotonically-growing immutable CSC stencil per evaluator. Contact
    /// entries start as structural zeros, so separation never retains a trial force
    /// or stiffness; when a new contact coupling activates, the cached stencil expands
    /// once so all subsequent Newton iterations reuse both the stencil and symbolic factor.
    fn elastic_contact_tangent(&self, delta: &CscMatrix) -> KernelResult<CscMatrix> {
        let mut guard = self.elastic_free.lock().map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "SOL 106 elastic_free stencil cache mutex poisoned",
            )
        })?;
        let base = match guard.as_ref() {
            Some(k) => k,
            None => {
                let elastic = self.reduced_tangent(&self.base_physical.stiffness)?;
                if delta.nnz() == 0 {
                    return Ok(elastic);
                }
                let pattern = delta.with_updated_values(vec![0.0; delta.nnz()])?;
                let stencil = crate::sol_ops::combine_sparse_matrices(
                    &elastic, 1.0, &pattern, 1.0, self.storage,
                )?;
                guard.insert(stencil)
            }
        };
        if delta.nnz() == 0 {
            return Ok(base.clone());
        }
        let mut values = base.values().to_vec();
        let mut missed = false;
        for col in 0..delta.ncols() {
            let start = base.col_ptrs()[col];
            let rows = &base.row_indices()[start..base.col_ptrs()[col + 1]];
            for i in delta.col_ptrs()[col]..delta.col_ptrs()[col + 1] {
                match rows.binary_search(&delta.row_indices()[i]) {
                    Ok(offset) => values[start + offset] += delta.values()[i],
                    Err(_) => {
                        missed = true;
                        break;
                    }
                }
            }
            if missed {
                break;
            }
        }
        if !missed {
            return base.with_updated_values(values);
        }
        // Sliding or a newly closed contact pair introduced a coupling outside the current
        // stencil. Expand and cache the zero-pattern union once so later iterations hit the
        // fast path and reuse the new symbolic factor.
        let pattern = delta.with_updated_values(vec![0.0; delta.nnz()])?;
        let expanded_zero = crate::sol_ops::combine_sparse_matrices(
            base, 1.0, &pattern, 1.0, self.storage,
        )?;
        let out = crate::sol_ops::combine_sparse_matrices(
            &expanded_zero, 1.0, delta, 1.0, self.storage,
        )?;
        *guard = Some(expanded_zero);
        Ok(out)
    }

    fn elastic_contact_trial(
        &self,
        committed: &FemMaterialState,
        u_full: &[f64],
        need_tangent: bool,
    ) -> KernelResult<(Vec<f64>, FemMaterialState, Option<CscMatrix>)> {
        let k = &self.base_physical.stiffness;
        let n = k.nrows();
        let mut internal = vec![0.0; n];
        // Include prescribed displacements in K u before local-frame restriction.
        k.spmv(u_full, &mut internal)?;
        let mut builder = need_tangent.then(|| plugin_fem::SparseMatrixBuilder::new(n, n, self.storage));
        let contact = plugin_fem::assemble_contact_contributions(
            &self.case, &self.base_physical.dof_layout, u_full, &committed.contact,
            builder.as_mut(), &mut internal,
        )?;
        let trial = FemMaterialState {
            blocks: committed.blocks.clone(),
            contact: contact.trial_state,
        };
        let tangent = if let Some(builder) = builder {
            let delta = self.reduced_tangent(&builder.freeze()?)?;
            Some(self.elastic_contact_tangent(&delta)?)
        } else {
            None
        };
        Ok((internal, trial, tangent))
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
        // Recovery still evaluates stresses and internal forces at Gauss points
        // independently of K u, but never needs a fresh elastic tangent.
        let (f_int, blocks, contact) = if self.can_reuse_elastic(committed_state) {
            let mut fields = self.assembler.compute_internal_forces(
                &self.case, &self.base_physical, &u_full,
            )?;
            let contact = plugin_fem::assemble_contact_contributions(
                &self.case, &self.base_physical.dof_layout, &u_full, &committed_state.contact,
                None, &mut fields.f_int,
            )?;
            (fields.f_int, fields.blocks, contact)
        } else {
            let nl = self.assembler.assemble_tangent_and_internal_forces(
                &self.case, &self.base_physical, &u_full, committed_state,
            )?;
            (nl.f_int, nl.blocks, nl.contact)
        };
        let f_ext_scaled = self.external_force(load_factor);
        let f_int_loc = self.rotation.global_to_local(&f_int)?;
        let f_ext_loc = self.rotation.global_to_local(&f_ext_scaled)?;
        let mut support = if let Some(ref mpc) = self.mpc_elim {
            let (_ls, lm) = mpc.pass.recover_multipliers(&f_int_loc, &f_ext_loc, &mpc.token)?;
            compute_support_reactions(
                &f_int_loc,
                &f_ext_loc,
                self.base_physical.constraints_mpc.as_ref().map(|(c, _)| c),
                lm.as_deref(),
            )?
        } else {
            f_int_loc
                .iter()
                .zip(&f_ext_loc)
                .map(|(fi, fe)| fi - fe)
                .collect()
        };
        for (force, &fixed) in support.iter_mut().zip(&self.support_dof_mask) {
            if !fixed {
                *force = 0.0;
            }
        }
        let mut reactions_full = self.rotation.local_to_global(&support)?;
        for (force, contact) in reactions_full.iter_mut().zip(&contact.rigid_contact_reactions) {
            *force += contact;
        }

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

        for blk in &blocks {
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
            } else if blk_state.num_vars == FINITE_J2_NUM_STATE_VARS {
                let offset = 6 * blk_state.num_gp;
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
            contact_active_count: contact.active_count,
            contact_stick_count: contact.stick_count,
            contact_slip_count: contact.slip_count,
            contact_max_penetration: contact.max_penetration,
            contact_total_normal_force: contact.total_normal_force,
            contact_total_tangential_force: contact.total_tangential_force,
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
        let (f_int, trial_state, tangent) = if self.can_reuse_elastic(committed) {
            self.elastic_contact_trial(committed, &u_full, need_tangent)?
        } else {
            let nl = self.assembler.assemble_tangent_and_internal_forces(
                &self.case, &self.base_physical, &u_full, committed,
            )?;
            let tangent = need_tangent.then(|| self.reduced_tangent(&nl.tangent)).transpose()?;
            (nl.f_int, nl.trial_state, tangent)
        };

        let internal = self.rotation.global_to_local(&f_int)?;
        let external = self.rotation.global_to_local(&self.external_force(load_factor))?;
        let (f_int_free, f_ext_free, residual) = if let Some(ref mpc) = self.mpc_elim {
            let fi_red = mpc.pass.transform_vector(&internal, &mpc.token)?;
            let fe_red = mpc.pass.transform_vector(&external, &mpc.token)?;
            let res: Vec<f64> = fe_red
                .iter()
                .zip(&fi_red)
                .map(|(&fe, &fi)| fe - fi)
                .collect();
            (fi_red, fe_red, res)
        } else {
            let n_free = self.free_dofs.len();
            let mut fi_free = Vec::with_capacity(n_free);
            let mut fe_free = Vec::with_capacity(n_free);
            let mut res = Vec::with_capacity(n_free);
            for &dof in &self.free_dofs {
                let fi = internal[dof];
                let fe = external[dof];
                fi_free.push(fi);
                fe_free.push(fe);
                res.push(fe - fi);
            }
            (fi_free, fe_free, res)
        };

        Ok(TrialEvaluation {
            tangent,
            f_int: f_int_free,
            f_ext: f_ext_free,
            residual,
            trial: FemTrialHandle {
                trial_state,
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
            + std::mem::size_of_val(committed.contact.u_committed.as_slice())
            + std::mem::size_of_val(committed.contact.pairs.as_slice())
            + committed.contact.pairs.iter()
                .map(|p| std::mem::size_of_val(p.points.as_slice()))
                .sum::<usize>()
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
    /// Executed in dependency order, including the selected terminal step.
    pub executed_steps: Vec<u32>,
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
    pub warnings: Vec<String>,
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
            .field("warnings", &self.warnings)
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
    let choice = crate::LinearSolverChoice::from_plugin_id(
        solver, 1e-10, 1000, 50, crate::PrecondChoice::Identity,
    )?;
    if !choice.is_direct() {
        return Err(invalid_path("SOL 106 requires a direct linear solver"));
    }
    let storage = if choice.requires_general_storage() {
        MatrixStorage::General
    } else {
        MatrixStorage::SymmetricLower
    };
    Ok((storage, solvers().direct(choice.plugin_id(), SolverOptions::new(deterministic, eff_threads))?))
}

/// Pure-Rust incremental `SOL 106` driver executing Full/Modified Newton + Backtracking
/// LineSearch + Adaptive Cutback + streaming commit summaries + memory-bounded path-aware anchors.
pub fn run_sol106_incremental(
    case: &CaseIR,
    cfg: &Sol106Config,
    thread_budget: usize,
    cancel: &CancellationToken,
) -> KernelResult<Sol106RunResult> {
    run_sol106_bounded(case, cfg, thread_budget, cancel, DEFAULT_ANCHOR_BYTES, &mut None)
}

pub(crate) const DEFAULT_ANCHOR_BYTES: usize = 64 * 1024 * 1024;
pub type RecoveryAnchor = NonlinearAnchor<FemMaterialState>;

pub(crate) fn run_sol106_bounded(
    case: &CaseIR,
    cfg: &Sol106Config,
    thread_budget: usize,
    cancel: &CancellationToken,
    anchor_bytes: usize,
    recovery: &mut Option<RecoveryAnchor>,
) -> KernelResult<Sol106RunResult> {
    *recovery = None;
    let (prepared_case, warnings) = prepare_sol106_case(case)?;
    let case = prepared_case.as_ref();
    // Inherit NASTRAN `NLPARM` controls when present on the active subcase / CaseIR and
    // the caller left `Sol106Config` at its default increment/iteration settings.
    let path = analysis_path(case, cfg.subcase_id)?;
    let mut eff_cfg = cfg.clone();
    eff_cfg.subcase_id = path.last().copied();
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
    // Small-strain, pure linear-elastic, frictionless contact has a mathematically symmetric
    // tangent `K_elastic + sum(eps_n * n ⊗ n)`. When the caller left SOL 106 at its default
    // `"faer_lu"` alias (rather than forcing an explicit plugin ID like `"solver.faer_lu"`),
    // dispatch to symmetric sparse Cholesky (`faer_llt`) for ~3x faster factorization.
    let effective_solver = if cfg.solver == "faer_lu"
        && !cfg.nlgeom
        && !case.nlgeom
        && !case.contact_pairs.is_empty()
        && case.thermal_load_sets.is_empty()
        && case
            .contact_pairs
            .iter()
            .all(|cp| cp.friction_coeff == 0.0)
        && case
            .materials
            .values()
            .all(|m| m.model_plugin_id == plugin_materials::ELASTIC_PLUGIN_ID)
    {
        "faer_llt"
    } else {
        cfg.solver.as_str()
    };
    let (storage, linear_solver) =
        build_sol106_linear_solver_kernel(effective_solver, cfg.deterministic, eff_threads)?;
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
    let mut evaluator = FemNonlinearEvaluator::build_step_with_mask(
        case, path[0], storage, cfg.deterministic, cfg.use_bbar, cfg.nlgeom, None, warnings.clone(),
    )?;
    let mut initial_committed = evaluator.initial_committed_state()?;
    let mut initial_u = vec![0.0; evaluator.num_dofs()];
    let has_augmented_lagrange = case.contact_pairs.iter()
        .any(|cp| cp.formulation == ContactFormulation::AugmentedLagrange);
    if has_augmented_lagrange && path.len() > 1 {
        return Err(invalid_path("Multi-step SOL 106 with augmented contact is unsupported"));
    }

    let mut prefix_iterations = 0;
    let mut prefix_cutbacks = 0;
    let mut prefix_factors = 0;
    let mut prefix_ms = 0.0;
    let model_changes = case.model_changes();
    for &next in &path[1..] {
        let previous = solvers().nonlinear(newton.clone(), cutback.clone())?
            .with_retention(AnchorRetentionPolicy {
                max_anchors: 0, max_anchor_bytes: Some(0), retain_all_step_displacements: false,
            })
            .run_incremental_with_anchors(
                initial_committed, &initial_u, 0.0, &[1.0], &evaluator,
                linear_solver.as_ref(), Some(cancel), None, None,
            ).map_err(|failure| failure.error)?;
        prefix_iterations += previous.total_iterations;
        prefix_cutbacks += previous.total_cutbacks;
        prefix_factors += previous.total_factorizations;
        prefix_ms += previous.total_duration_ms;
        let next_mask = if !model_changes.is_empty() {
            let prev_u_full = evaluator.expand_full_u(&previous.final_u, 1.0);
            let mut mask = evaluator
                .assembler
                .activity_mask()
                .cloned()
                .unwrap_or_else(|| ElementActivityMask::all_active(case.mesh.num_elements()));
            for ch in model_changes.iter().filter(|c| c.step_id == next) {
                mask = match ch.kind {
                    ModelChangeKind::Remove => mask.deactivate(&ch.elem_ids)?,
                    ModelChangeKind::Add => {
                        mask.reactivate(&ch.elem_ids, ch.stress_free.then_some(prev_u_full.as_slice()))?
                    }
                };
            }
            Some(mask)
        } else {
            None
        };
        let mut child = FemNonlinearEvaluator::build_step_with_mask(
            case, next, storage, cfg.deterministic, cfg.use_bbar, cfg.nlgeom, next_mask, warnings.clone(),
        )?;
        initial_committed = previous.committed_state;
        initial_u = child.follow(evaluator, previous.final_u, &initial_committed)?;
        evaluator = child;
    }
    let (model_version_hash, material_version) = evaluator.anchor_versions();
    let retention = AnchorRetentionPolicy {
        max_anchors: cfg.max_anchors,
        max_anchor_bytes: Some(anchor_bytes),
        retain_all_step_displacements: false,
    };
    // Only fully augmented targets may enter the contact anchor ring.
    let driver = solvers().nonlinear(newton, cutback)?
        .with_retention(if has_augmented_lagrange {
            AnchorRetentionPolicy { max_anchors: 0, ..retention }
        } else {
            retention
        })
        .with_compatibility(model_version_hash, material_version);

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
            .map_err(|failure| {
                *recovery = failure.last_valid_anchor;
                failure.error.with_context_bool("recovery_anchor_available", recovery.is_some())
            })?;

        let final_fields = evaluator.recover_fields(
            &inc_res.committed_state,
            &inc_res.final_u,
            inc_res.final_load_factor,
        )?;

        return Ok(Sol106RunResult {
            executed_steps: path,
            final_load_factor: inc_res.final_load_factor,
            total_iterations: prefix_iterations + inc_res.total_iterations,
            total_cutbacks: prefix_cutbacks + inc_res.total_cutbacks,
            total_factorizations: prefix_factors + inc_res.total_factorizations,
            total_duration_ms: prefix_ms + inc_res.total_duration_ms,
            thread_budget: eff_threads,
            fields: final_fields,
            increments: summaries,
            anchors: inc_res.anchors,
            path_cursor: inc_res.path_cursor,
            warnings,
        });
    }

    // Augmented-Lagrange Uzawa outer loop preserving strict M5 committed/trial semantics:
    // material & frictional slip state is held at `step_start_committed` while normal multipliers
    // `λ_n <- max(0, λ_n - ε_n g_n)` are updated until `max(-g_n) <= al_penetration_tol`, then
    // committed atomically once both equilibrium and penetration tolerance converge!
    let t_start = std::time::Instant::now();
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
    let mut anchors = plugin_solvers::nonlinear::AnchorRing::new(retention);
    let mut path_cursor = Vec::new();
    let (model_hash_al, mat_ver_al) = evaluator.anchor_versions();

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

        // Check the initial candidate AND the last allowed update before publication.
        for aug_iter in 0.. {
            let mut converged = true;
            for (index, spec) in case.contact_pairs.iter().enumerate() {
                if spec.formulation != ContactFormulation::AugmentedLagrange {
                    continue;
                }
                let pair = &conv_state.contact.pairs[index];
                let mut penetration = 0.0_f64;
                for point in &pair.points {
                    if !point.gap_n.is_finite() || !point.lambda_n.is_finite() || point.lambda_n < 0.0 {
                        return Err(DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::NUMERICAL_FAILURE,
                            format!("Invalid contact state for pair {index}")));
                    }
                    penetration = penetration.max(-point.gap_n);
                }
                if penetration > spec.al_penetration_tol {
                    if aug_iter >= spec.al_max_augments {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN, ErrorCode::NUMERICAL_FAILURE,
                            format!("Augmented contact pair {index} did not converge after {aug_iter} updates: penetration {penetration:e} exceeds {:e}", spec.al_penetration_tol),
                        ).with_context_usize("contact_pair", index)
                         .with_context_usize("augments", aug_iter)
                         .with_context_f64("penetration", penetration)
                         .with_context_f64("tolerance", spec.al_penetration_tol));
                    }
                    converged = false;
                }
            }
            if converged {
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
        }
        inc_res.anchors.clear();
    }

    let final_fields = evaluator.recover_fields(&current_committed, &current_u, current_lambda)?;

    Ok(Sol106RunResult {
        executed_steps: path,
        final_load_factor: current_lambda,
        total_iterations,
        total_cutbacks,
        total_factorizations,
        total_duration_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        thread_budget: eff_threads,
        fields: final_fields,
        increments: summaries,
        anchors: anchors.into_vec(),
        path_cursor,
        warnings,
    })
}

fn invalid_path(message: &str) -> DiagnosticError {
    DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::INVALID_ARGUMENT, message)
}

/// SOL 106 does not integrate thermal strain. Accept a temperature declaration
/// only when explicit initial and final fields prove zero change at every node.
fn validate_isothermal_step(
    case: &CaseIR,
    load_id: Option<u32>,
    initial_id: Option<u32>,
) -> KernelResult<()> {
    if load_id.is_none() && initial_id.is_none() {
        return Ok(());
    }
    let load = load_id.and_then(|id| case.thermal_load_sets.get(&id));
    let initial = initial_id.and_then(|id| case.thermal_load_sets.get(&id));
    if let (Some(end), Some(start)) = (load, initial) {
        if start.shell_temp_gradients.is_empty()
            && end.shell_temp_gradients.is_empty()
            && (0..case.mesh.num_nodes()).all(|i| {
                matches!((start.node_temp(NodeId(i)), end.node_temp(NodeId(i))),
                    (Some(a), Some(b)) if a.is_finite() && a == b)
            })
        {
            return Ok(());
        }
    }
    Err(invalid_path("SOL 106 requires complete, identical initial and applied temperature fields"))
}

fn analysis_path(case: &CaseIR, selected: Option<u32>) -> KernelResult<Vec<u32>> {
    let AnalysisSequence::SequentialSteps(steps) = &case.analysis else {
        return Ok(vec![resolve_nonlinear_load_case(case, selected)?.0]);
    };
    let mut cursor = selected.or_else(|| steps.last().map(|s| s.id));
    let mut path = Vec::new();
    while let Some(id) = cursor {
        let step = steps.iter().find(|s| s.id == id)
            .ok_or_else(|| invalid_path(&format!("Missing SOL 106 step {id}")))?;
        if path.len() >= steps.len() {
            return Err(invalid_path("Cycle in SOL 106 parent steps"));
        }
        validate_isothermal_step(case, step.temp_load_set_id, step.temp_init_set_id)?;
        path.push(id);
        cursor = step.parent_step_id;
    }
    if path.is_empty() || (selected.is_none() && path.len() != steps.len()) {
        return Err(invalid_path("No unique SOL 106 step chain. Select a terminal step explicitly"));
    }
    path.reverse();
    Ok(path)
}

fn resolve_active_nlparm(
    case: &CaseIR,
    subcase_id: Option<u32>,
) -> Option<&fem_ir::NlparmSpec> {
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
    None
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
            validate_isothermal_step(case, lc.temp_load_set_id, lc.temp_init_set_id)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use deck::{import_deck_str, DeckFormat, ImportOptions};
    use fem_ir::{
        CellType, ContactPairSpec, ContactSurfaceSpec, ElementBlock, ExternalIdMap, MeshIR,
        MortarContactPairSpec, NodalLoad, SolutionType, TieConstraintSpec, TieMasterSurface,
    };

    fn make_two_tied_quad4_case() -> CaseIR {
        // Two disconnected unit squares: [0,1]x[0,1] (nodes 0..4, elem 0) and [1,2]x[0,1] (nodes 4..8, elem 1).
        let coords = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let mut blk = ElementBlock::new(CellType::Quad4, PropertyId(1));
        blk.elem_ids = vec![ElemId(0), ElemId(1)];
        blk.connectivity = vec![
            NodeId(0),
            NodeId(1),
            NodeId(2),
            NodeId(3),
            NodeId(4),
            NodeId(5),
            NodeId(6),
            NodeId(7),
        ];
        let mesh = MeshIR {
            coords,
            blocks: vec![blk],
            groups: Vec::new(),
            frames: BTreeMap::new(),
            node_frames: BTreeMap::new(),
            external_ids: ExternalIdMap::default(),
            units_tag: None,
        };
        let mat = MaterialSpec {
            id: MaterialId(1),
            name: "steel".to_string(),
            model_plugin_id: plugin_materials::ELASTIC_PLUGIN_ID.to_string(),
            params: BTreeMap::from([("E".to_string(), 1000.0), ("nu".to_string(), 0.0)]),
            aliases: vec![],
        };
        let prop = PropertySpec {
            id: PropertyId(1),
            name: "ps".to_string(),
            material_id: MaterialId(1),
            section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
            aliases: vec![],
        };
        let mut cset = ConstraintSet::new(1, "left_fix");
        cset.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
        cset.add_spc(ConstraintId(2), NodeId(0), DofKind::Ty, 0.0);
        cset.add_spc(ConstraintId(3), NodeId(3), DofKind::Tx, 0.0);
        cset.add_spc(ConstraintId(4), NodeId(3), DofKind::Ty, 0.0);
        let lset = LoadSet {
            id: 1,
            name: "right_pull".to_string(),
            nodal_loads: vec![
                NodalLoad {
                    node: NodeId(5),
                    dof: DofKind::Tx,
                    value: 5.0,
                },
                NodalLoad {
                    node: NodeId(6),
                    dof: DofKind::Tx,
                    value: 5.0,
                },
            ],
            tractions: vec![],
            varying_tractions: vec![],
            body_forces: vec![],
            line_loads: vec![],
            mass_gravity_accelerations: vec![],
            rotational_loads: vec![],
        };
        let mut case = CaseIR {
            name: "sol106_tie_test".to_string(),
            mesh: Arc::new(mesh),
            materials: BTreeMap::from([(MaterialId(1), mat)]),
            properties: BTreeMap::from([(PropertyId(1), prop)]),
            load_sets: BTreeMap::from([(1, lset)]),
            thermal_load_sets: BTreeMap::new(),
            constraint_sets: BTreeMap::from([(1, cset)]),
            analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                id: 1,
                name: "STEP1".to_string(),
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
            sol_type: SolutionType::NonlinearStatic106,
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
        case.set_tie_specs(&[TieConstraintSpec {
            name: "INTERFACE_TIE".to_string(),
            slave_nodes: vec![NodeId(4), NodeId(7)],
            slave_faces: Vec::new(),
            master: TieMasterSurface::ElementFaces {
                faces: vec![(ElemId(0), 1)],
            },
            position_tolerance: Some(1e-6),
            coupled_dofs: Vec::new(),
        }]);
        case
    }

    #[test]
    fn sol106_expands_tie_constraints_and_transfers_load_exactly() {
        let case = make_two_tied_quad4_case();
        let cfg = Sol106Config {
            initial_step_size: 1.0,
            ..Sol106Config::default()
        };
        let res = run_sol106_incremental(&case, &cfg, 1, &CancellationToken::new())
            .expect("SOL 106 with *TIE must converge");
        // Total load F = 10, A = 1, E = 1000, L = 2 => u_tip = F*L/(E*A) = 0.02
        let disp = res.fields.displacement.as_f64_slice().unwrap();
        let ux_tip = disp[5 * 3];
        let ux_exact = 10.0 * 2.0 / 1000.0;
        assert!(
            ((ux_tip - ux_exact) / ux_exact).abs() < 1e-10,
            "SOL 106 *TIE tip displacement {ux_tip:.12e} != exact {ux_exact:.12e}"
        );
        assert!(
            res.fields.equilibrium.force_error < 1e-10,
            "SOL 106 *TIE equilibrium force error {:.3e}",
            res.fields.equilibrium.force_error
        );
    }

    #[test]
    fn sol106_expands_pretension_section_from_abaqus_inp() {
        let f_pre = 5000.0_f64;
        let e_mod = 200_000.0_f64;
        let area = 1.0_f64;
        let length = 2.0_f64;
        let bolt_inp = format!(
            "\
*HEADING
SOL 106 Bolt Pre-Tension
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 0.0, 0.0, 1.0
6, 1.0, 0.0, 1.0
7, 1.0, 1.0, 1.0
8, 0.0, 1.0, 1.0
9, 0.0, 0.0, 1.0
10, 1.0, 0.0, 1.0
11, 1.0, 1.0, 1.0
12, 0.0, 1.0, 1.0
13, 0.0, 0.0, 2.0
14, 1.0, 0.0, 2.0
15, 1.0, 1.0, 2.0
16, 0.0, 1.0, 2.0
999, 0.5, 0.5, 1.0
*ELEMENT, TYPE=C3D8, ELSET=BOLT
1, 1, 2, 3, 4, 5, 6, 7, 8
2, 9, 10, 11, 12, 13, 14, 15, 16
*NSET, NSET=CLAMPED
1, 2, 3, 4, 13, 14, 15, 16
*ELSET, ELSET=BOLT_TOP
2
*SURFACE, TYPE=ELEMENT, NAME=CUT_SURF
BOLT_TOP, S1
*PRE-TENSION SECTION, SURFACE=CUT_SURF, NODE=999
0.0, 0.0, 1.0
*MATERIAL, NAME=STEEL
*ELASTIC
{e_mod:.6}, 0.0
*SOLID SECTION, ELSET=BOLT, MATERIAL=STEEL
*STEP, NAME=PRELOAD
*STATIC
*BOUNDARY
CLAMPED, 1, 3, 0.0
*CLOAD
999, 1, {f_pre:.6}
*END STEP
"
        );
        let (case, _) = import_deck_str(
            DeckFormat::AbaqusInp,
            &bolt_inp,
            &ImportOptions {
                fail_on_unsupported_physics: true,
                ..ImportOptions::default()
            },
        )
        .expect("import bolt pretension inp");
        let cfg = Sol106Config {
            initial_step_size: 1.0,
            ..Sol106Config::default()
        };
        let res = run_sol106_incremental(&case, &cfg, 1, &CancellationToken::new())
            .expect("SOL 106 with *PRE-TENSION SECTION must converge");
        let sigma_exact = f_pre / area;
        assert!(
            ((res.fields.mean_stress[2] - sigma_exact) / sigma_exact).abs() < 1e-10,
            "Bolt mean sigma_zz {:.12e} != exact {:.12e}",
            res.fields.mean_stress[2],
            sigma_exact
        );
        let ref_node = case.mesh.external_ids.internal_node_id(999).unwrap();
        let disp = res.fields.displacement.as_f64_slice().unwrap();
        let u_pre_num = disp[ref_node.0 * 3];
        let u_pre_exact = f_pre * length / (e_mod * area);
        assert!(
            ((u_pre_num - u_pre_exact) / u_pre_exact).abs() < 1e-10,
            "Bolt u_pre {u_pre_num:.12e} != exact {u_pre_exact:.12e}"
        );
    }

    #[test]
    fn sol106_honors_model_change_element_removal_and_stress_free_birth() {
        let f_stage1 = 1000.0_f64;
        let df_stage3 = 600.0_f64;
        let e_bar = 100_000.0_f64;
        let bd_inp = format!(
            "\
*HEADING
SOL 106 Model Change
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 1.0, 2.0, 0.0
6, 0.0, 2.0, 0.0
*ELEMENT, TYPE=CPS4, ELSET=BAR_A
1, 1, 2, 3, 4
*ELEMENT, TYPE=CPS4, ELSET=BAR_B
2, 4, 3, 5, 6
*ELSET, ELSET=ALL_BARS
1, 2
*MATERIAL, NAME=MAT_BAR
*ELASTIC
{e_bar:.6}, 0.0
*SOLID SECTION, ELSET=ALL_BARS, MATERIAL=MAT_BAR
1.0
*EQUATION
2
2, 1, 1.0, 3, 1, -1.0
2
5, 1, 1.0, 3, 1, -1.0
*STEP, NAME=STAGE1_EXCAVATE
*STATIC
*MODEL CHANGE, TYPE=ELEMENT, REMOVE
BAR_B
*BOUNDARY
1, 1, 2, 0.0
4, 1, 2, 0.0
6, 1, 2, 0.0
*CLOAD
3, 1, {f_stage1:.6}
*END STEP
*STEP, NAME=STAGE2_REACTIVATE
*STATIC
*MODEL CHANGE, TYPE=ELEMENT, ADD
BAR_B
*END STEP
*STEP, NAME=STAGE3_EXTRA_LOAD
*STATIC
*CLOAD
3, 1, {:.6}
*END STEP
",
            f_stage1 + df_stage3
        );
        let (case, _) = import_deck_str(
            DeckFormat::AbaqusInp,
            &bd_inp,
            &ImportOptions {
                fail_on_unsupported_physics: true,
                ..ImportOptions::default()
            },
        )
        .expect("import model change inp");

        // Stage 1 only: BAR_B removed -> ux = f_stage1 / e_bar
        let cfg1 = Sol106Config {
            subcase_id: Some(1),
            initial_step_size: 1.0,
            ..Sol106Config::default()
        };
        let res1 = run_sol106_incremental(&case, &cfg1, 1, &CancellationToken::new())
            .expect("Stage 1 SOL 106");
        let n3 = case.mesh.external_ids.internal_node_id(3).unwrap();
        let ux1 = res1.fields.displacement.as_f64_slice().unwrap()[n3.0 * 3];
        let ux1_exact = f_stage1 / e_bar;
        assert!(
            ((ux1 - ux1_exact) / ux1_exact).abs() < 1e-8,
            "Stage 1 ux={ux1:.12e} != exact {ux1_exact:.12e}"
        );

        // Full 3-stage sequential SOL 106: BAR_B reactivated stress-free in Stage 2,
        // shares incremental load df_stage3 50/50 in Stage 3!
        let cfg3 = Sol106Config {
            subcase_id: Some(3),
            initial_step_size: 1.0,
            ..Sol106Config::default()
        };
        let res3 = run_sol106_incremental(&case, &cfg3, 1, &CancellationToken::new())
            .expect("Stage 3 sequential SOL 106");
        let stress_gp = res3.fields.stress_gp.as_f64_slice().unwrap();
        let sigma_a = stress_gp[0]; // Elem 1 GP 0 sxx
        let sigma_b = stress_gp[4 * 6]; // Elem 2 GP 0 sxx
        let sigma_a_exact = f_stage1 + 0.5 * df_stage3;
        let sigma_b_exact = 0.5 * df_stage3;
        assert!(
            ((sigma_a - sigma_a_exact) / sigma_a_exact).abs() < 1e-8,
            "Stage 3 BAR_A sigma_xx={sigma_a:.6e} != exact {sigma_a_exact:.6e}"
        );
        assert!(
            ((sigma_b - sigma_b_exact) / sigma_b_exact).abs() < 1e-8,
            "Stage 3 BAR_B sigma_xx={sigma_b:.6e} != exact {sigma_b_exact:.6e}"
        );
    }

    #[test]
    fn sol106_mortar_contact_fails_closed_without_nts_and_warns_with_fallback() {
        let mut case = make_two_tied_quad4_case();
        case.set_tie_specs(&[]);
        case.add_mortar_contact_pair(&MortarContactPairSpec {
            name: "MORTAR_ONLY".to_string(),
            slave_faces: vec![(ElemId(1), 3)],
            master_faces: vec![(ElemId(0), 1)],
            formulation: ContactFormulation::Penalty,
            normal_penalty: 1e6,
            friction_coeff: 0.0,
            tangential_penalty: None,
            al_penetration_tol: 1e-9,
            al_max_augments: 10,
            position_tolerance: None,
        });
        let err = run_sol106_incremental(&case, &Sol106Config::default(), 1, &CancellationToken::new())
            .expect_err("Mortar-only case without NTS contact_pairs must fail closed");
        assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);

        // When NTS fallback is also present (as populated by importers), solve succeeds and warns!
        case.contact_pairs.push(ContactPairSpec {
            name: "NTS_FALLBACK".to_string(),
            slave_nodes: vec![NodeId(4), NodeId(7)],
            slave_areas: Vec::new(),
            master: ContactSurfaceSpec::ElementFaces {
                faces: vec![(ElemId(0), 1)],
            },
            formulation: ContactFormulation::Penalty,
            normal_penalty: 1e6,
            friction_coeff: 0.0,
            tangential_penalty: None,
            al_penetration_tol: 1e-9,
            al_max_augments: 10,
        });
        // Re-add tie so the second block isn't free-floating under tension
        case.set_tie_specs(&[TieConstraintSpec {
            name: "INTERFACE_TIE".to_string(),
            slave_nodes: vec![NodeId(4), NodeId(7)],
            slave_faces: Vec::new(),
            master: TieMasterSurface::ElementFaces {
                faces: vec![(ElemId(0), 1)],
            },
            position_tolerance: Some(1e-6),
            coupled_dofs: Vec::new(),
        }]);
        let res = run_sol106_incremental(
            &case,
            &Sol106Config {
                initial_step_size: 1.0,
                ..Sol106Config::default()
            },
            1,
            &CancellationToken::new(),
        )
        .expect("SOL 106 with NTS fallback alongside mortar must succeed");
        assert!(
            !res.warnings.is_empty() && res.warnings[0].contains("Mortar"),
            "Expected non-silent mortar fallback warning, got {:?}",
            res.warnings
        );
    }
}
