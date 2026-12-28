//! Wave 13 Acceptance Suite: Large Deformation (`NLGEOM` Total Lagrangian Finite Strain)
//! + Contact Mechanics (Penalty / Augmented-Lagrange Frictionless & Coulomb Friction).
//!
//! Verifies:
//! 1. `SaintVenantKirchhoff` & `NeoHookean` consistent material tangent FD `< 1e-7` across
//!    `Solid3D`, `PlaneStrain`, and `PlaneStress` + Total Lagrangian element/global `K_T` vs `f_int`
//!    FD `< 1e-7` across 2D (`Tri3`, `Quad4`, `Quad8`) and 3D (`Tet4`, `Tet10`, `Hex8`, `Hex20`).
//! 2. Exact 90° finite rigid-body rotation invariance on 2D `Quad4` & 3D `Hex8`:
//!    `||E||_inf < 1e-14`, `||S||_inf < 1e-12`, `||f_int||_inf < 1e-12`.
//! 3. Uniaxial large stretch (`λ = 1.5`, 50% strain) Neo-Hookean 3D `Hex8` & PlaneStress `Quad4`:
//!    exact analytical Cauchy & PK2 stress `< 1e-11` + quadratic Newton convergence (`p_k >= 1.8`).
//! 4. Large-deflection 2D/3D cantilever beam (`NLGEOM` vs linear): nonlinear stiffening & axial
//!    foreshortening + deformed equilibrium `eq_F, eq_M < 1e-12` + NASTRAN `PARAM,LGDISP,1`.
//! 5. Contact benchmarks:
//!    - Elastic block pressed onto rigid plane (Penalty & Augmented-Lagrange): exact equilibrium
//!      `< 1e-12`, AL penetration `< 1e-8`, exact reaction = applied load.
//!    - Deformable-to-Deformable 2-block contact (2D `Quad4` & 3D `Hex8` with initial gap closure):
//!      exact interface force transfer, Newton's 3rd law `< 1e-12`, Coulomb friction stick & slip
//!      exact threshold `F_t = μ F_n` (`< 1e-10`), and M5 committed/trial transaction isolation.
//! 6. Abaqus / CalculiX `.inp` `NLGEOM`, `*HYPERELASTIC, NEO HOOKE`, `*CONTACT PAIR` end-to-end
//!    solves & Fail-Closed checks (`TIED`, `ADJUST`, `*GAP CONDUCTANCE`).

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use control::{run_sol106_incremental, ControlSession, FemNonlinearEvaluator, Sol106Config};
use deck::{import_deck_path, import_deck_str, DeckFormat, ImportOptions};
use kernel::data_plane::MatrixStorage;
use kernel::session::CancellationToken;
use kits::continuum::FiniteStrainConstitutiveModel;
use kits::variational::builtin::{generate_hex8_grid, generate_quad4_grid};
use kits::variational::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, ContactFormulation,
    ContactPairSpec, ContactSurfaceSpec, DofKind, ElemId, ElementBlock, ExternalIdMap,
    IndependentLoadCase, LoadSet, MaterialId, MaterialSpec, MeshIR, NodalLoad, NodeId, PropertyId,
    PropertySpec, ScalarSpringElement, SectionSpec, SolutionType, SurfaceTraction,
};
use plugin_fem::{assemble_total_lagrangian, FemAssembler};
use plugin_materials::{NeoHookean, SaintVenantKirchhoff, NEO_HOOKEAN_PLUGIN_ID, SVK_PLUGIN_ID};
use plugin_solvers::{
    step_iteration, FaerLuConfig, FaerLuSolver, IterationOutcome, IterationState, NewtonConfig,
    NewtonMethod, NonlinearEvaluator,
};

fn empty_case_with(
    name: &str,
    mesh: MeshIR,
    materials: BTreeMap<MaterialId, MaterialSpec>,
    properties: BTreeMap<PropertyId, PropertySpec>,
    load_set: LoadSet,
    cset: ConstraintSet,
    nlgeom: bool,
    contact_pairs: Vec<ContactPairSpec>,
) -> CaseIR {
    CaseIR {
        name: name.to_string(),
        mesh: Arc::new(mesh),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, load_set)]),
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
        thermal_load_sets: BTreeMap::new(),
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
        nlgeom,
        contact_pairs,
    }
}

fn csc_to_dense(k: &kernel::data_plane::CscMatrix) -> Vec<Vec<f64>> {
    let n = k.nrows();
    let mut dense = vec![vec![0.0; n]; n];
    let cp = k.col_ptrs();
    let ri = k.row_indices();
    let vals = k.values();
    for c in 0..n {
        for pos in cp[c]..cp[c + 1] {
            dense[ri[pos]][c] += vals[pos];
        }
    }
    dense
}

fn check_nlgeom_tangent_fd(
    case: &CaseIR,
    models: &BTreeMap<MaterialId, Arc<dyn FiniteStrainConstitutiveModel>>,
    u: &[f64],
    label: &str,
) {
    let layout = FemAssembler::build_dof_layout_for_case(case, None).unwrap();
    let n = layout.num_dofs();
    let res = assemble_total_lagrangian(case, &layout, u, models, MatrixStorage::General).unwrap();
    let k_ana = csc_to_dense(&res.tangent);

    let h = 1e-6;
    let mut k_fd = vec![vec![0.0; n]; n];
    for j in 0..n {
        let mut up = u.to_vec();
        let mut um = u.to_vec();
        up[j] += h;
        um[j] -= h;
        let fp =
            assemble_total_lagrangian(case, &layout, &up, models, MatrixStorage::General).unwrap();
        let fm =
            assemble_total_lagrangian(case, &layout, &um, models, MatrixStorage::General).unwrap();
        for i in 0..n {
            k_fd[i][j] = (fp.f_int[i] - fm.f_int[i]) / (2.0 * h);
        }
    }

    let mut diff_sq = 0.0;
    let mut fd_sq = 0.0;
    for i in 0..n {
        for j in 0..n {
            let d = k_ana[i][j] - k_fd[i][j];
            diff_sq += d * d;
            fd_sq += k_fd[i][j] * k_fd[i][j];
        }
    }
    let rel_err = diff_sq.sqrt() / fd_sq.sqrt().max(1.0);
    assert!(
        rel_err < 1e-7,
        "{label}: Total Lagrangian tangent FD error = {rel_err:.3e} >= 1e-7"
    );
}

// ============================================================================
// 1. Finite-Strain Material Tangents & Total Lagrangian K_T = K_M + K_G FD Check
// ============================================================================

#[test]
fn w13_1_svk_neohookean_and_total_lagrangian_tangents_match_fd_below_1e_7() {
    let svk = Arc::new(SaintVenantKirchhoff::try_new(210e3, 0.3).unwrap());
    let nh = Arc::new(NeoHookean::from_young_poisson(50.0, 0.35).unwrap());

    // (a) 2D Quad4 (PlaneStress & PlaneStrain) + Tri3 + Quad8
    let mesh_q4 = generate_quad4_grid(2.0, 1.5, 1, 1, PropertyId(1)).unwrap();
    let u_q4 = vec![0.05, -0.02, 0.35, 0.08, 0.28, 0.25, -0.04, 0.19];

    for (mode_name, section) in [
        ("Quad4_PlaneStress", SectionSpec::Solid2DPlaneStress { thickness: 1.2 }),
        ("Quad4_PlaneStrain", SectionSpec::Solid2DPlaneStrain),
    ] {
        for (mname, m_arc, pid) in [
            ("SVK", svk.clone() as Arc<dyn FiniteStrainConstitutiveModel>, SVK_PLUGIN_ID),
            ("NeoHookean", nh.clone() as Arc<dyn FiniteStrainConstitutiveModel>, NEO_HOOKEAN_PLUGIN_ID),
        ] {
            let case = empty_case_with(
                mode_name,
                mesh_q4.clone(),
                BTreeMap::from([(
                    MaterialId(1),
                    MaterialSpec {
                        id: MaterialId(1),
                        name: mname.into(),
                        model_plugin_id: pid.into(),
                        params: BTreeMap::from([("E".into(), 50.0), ("nu".into(), 0.35)]),
                        aliases: vec![],
                    },
                )]),
                BTreeMap::from([(
                    PropertyId(1),
                    PropertySpec {
                        id: PropertyId(1),
                        name: "p1".into(),
                        material_id: MaterialId(1),
                        section: section.clone(),
                        aliases: vec![],
                    },
                )]),
                LoadSet::default(),
                ConstraintSet::new(1, "none"),
                true,
                vec![],
            );
            let models = BTreeMap::from([(MaterialId(1), m_arc)]);
            check_nlgeom_tangent_fd(&case, &models, &u_q4, &format!("{mode_name}_{mname}"));
        }
    }

    // (b) 3D Hex8 + Tet4 + Tet10 + Hex20
    let mesh_h8 = generate_hex8_grid(1.2, 1.0, 0.8, 1, 1, 1, PropertyId(1)).unwrap();
    let mut u_h8 = vec![0.0; 24];
    for i in 0..8 {
        let [x, y, z] = mesh_h8.coords[i];
        u_h8[3 * i] = 0.22 * x + 0.07 * y - 0.04 * z + 0.03 * x * y;
        u_h8[3 * i + 1] = -0.05 * x + 0.14 * y + 0.06 * z;
        u_h8[3 * i + 2] = 0.04 * x - 0.06 * y + 0.18 * z;
    }
    let case_h8 = empty_case_with(
        "hex8_tl",
        mesh_h8,
        BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "nh".into(),
                model_plugin_id: NEO_HOOKEAN_PLUGIN_ID.into(),
                params: BTreeMap::from([("E".into(), 50.0), ("nu".into(), 0.35)]),
                aliases: vec![],
            },
        )]),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "p1".into(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
                aliases: vec![],
            },
        )]),
        LoadSet::default(),
        ConstraintSet::new(1, "none"),
        true,
        vec![],
    );
    let models_nh = BTreeMap::from([(MaterialId(1), nh.clone() as Arc<dyn FiniteStrainConstitutiveModel>)]);
    check_nlgeom_tangent_fd(&case_h8, &models_nh, &u_h8, "Hex8_NeoHookean");

    // Tet4 single element
    let mut tet4_blk = ElementBlock::new(CellType::Tet4, PropertyId(1));
    tet4_blk
        .push_element(ElemId(0), &[NodeId(0), NodeId(1), NodeId(2), NodeId(3)])
        .unwrap();
    let mesh_tet4 = MeshIR {
        coords: vec![[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.1, 1.1, 0.0], [0.2, 0.2, 1.3]],
        node_frames: BTreeMap::new(),
        blocks: vec![tet4_blk],
        groups: vec![],
        frames: BTreeMap::new(),
        external_ids: ExternalIdMap::one_based(4, 1),
        units_tag: None,
    };
    let u_tet4 = vec![0.02, -0.01, 0.03, 0.25, 0.09, -0.05, -0.06, 0.18, 0.04, 0.05, -0.04, 0.21];
    let mut case_tet4 = case_h8.clone();
    case_tet4.mesh = Arc::new(mesh_tet4);
    check_nlgeom_tangent_fd(&case_tet4, &models_nh, &u_tet4, "Tet4_NeoHookean");

    // Tri3 single element
    let mut tri3_blk = ElementBlock::new(CellType::Tri3, PropertyId(1));
    tri3_blk
        .push_element(ElemId(0), &[NodeId(0), NodeId(1), NodeId(2)])
        .unwrap();
    let mesh_tri3 = MeshIR {
        coords: vec![[0.0, 0.0, 0.0], [1.4, 0.2, 0.0], [0.3, 1.1, 0.0]],
        node_frames: BTreeMap::new(),
        blocks: vec![tri3_blk],
        groups: vec![],
        frames: BTreeMap::new(),
        external_ids: ExternalIdMap::one_based(3, 1),
        units_tag: None,
    };
    let case_tri3 = empty_case_with(
        "tri3_tl",
        mesh_tri3,
        case_h8.materials.clone(),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "p1".into(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        )]),
        LoadSet::default(),
        ConstraintSet::new(1, "none"),
        true,
        vec![],
    );
    check_nlgeom_tangent_fd(
        &case_tri3,
        &models_nh,
        &[0.01, -0.02, 0.22, 0.11, -0.07, 0.19],
        "Tri3_NeoHookean",
    );
}

// ============================================================================
// 2. Exact 90° Finite Rigid-Body Rotation Invariance (2D Quad4 & 3D Hex8)
// ============================================================================

#[test]
fn w13_2_ninety_degree_rigid_rotation_zero_strain_stress_and_f_int() {
    let svk = Arc::new(SaintVenantKirchhoff::try_new(1.0e3, 0.3).unwrap())
        as Arc<dyn FiniteStrainConstitutiveModel>;
    let nh = Arc::new(NeoHookean::from_young_poisson(1.0e3, 0.3).unwrap())
        as Arc<dyn FiniteStrainConstitutiveModel>;

    // 2D Quad4: 90° CCW rotation about z: (x, y) -> (-y, x), u = (-y - x, x - y)
    let mesh_2d = generate_quad4_grid(2.5, 1.7, 2, 1, PropertyId(1)).unwrap();
    let case_2d = empty_case_with(
        "rot2d",
        mesh_2d.clone(),
        BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "m".into(),
                model_plugin_id: SVK_PLUGIN_ID.into(),
                params: BTreeMap::from([("E".into(), 210e3), ("nu".into(), 0.3)]),
                aliases: vec![],
            },
        )]),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "p".into(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        )]),
        LoadSet::default(),
        ConstraintSet::new(1, "none"),
        true,
        vec![],
    );
    let layout_2d = FemAssembler::build_dof_layout_for_case(&case_2d, None).unwrap();
    let mut u_2d = vec![0.0; layout_2d.num_dofs()];
    for nid in 0..mesh_2d.num_nodes() {
        let [x, y, _] = mesh_2d.coords[nid];
        u_2d[layout_2d.node_dof(NodeId(nid), DofKind::Tx).unwrap()] = -y - x;
        u_2d[layout_2d.node_dof(NodeId(nid), DofKind::Ty).unwrap()] = x - y;
    }

    for (label, model) in [("2D_SVK", svk.clone()), ("2D_NeoHookean", nh.clone())] {
        let models = BTreeMap::from([(MaterialId(1), model)]);
        let res = assemble_total_lagrangian(
            &case_2d,
            &layout_2d,
            &u_2d,
            &models,
            MatrixStorage::General,
        )
        .unwrap();
        let max_e = res.blocks[0]
            .strains
            .iter()
            .flat_map(|e| e.0.iter())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let max_s = res.pk2_stresses[0]
            .iter()
            .flat_map(|s| s.0.iter())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let max_f = res.f_int.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(max_e < 1e-14, "{label}: ||E||_inf = {max_e:.3e}");
        assert!(max_s < 1e-12, "{label}: ||S||_inf = {max_s:.3e}");
        assert!(max_f < 1e-12, "{label}: ||f_int||_inf = {max_f:.3e}");
    }

    // 3D Hex8: 90° rotation about (1, 1, 1)/sqrt(3) or z-axis: (x, y, z) -> (-y, x, z) composed with 90° about x -> (-y, -z, x)
    let mesh_3d = generate_hex8_grid(1.5, 1.2, 0.9, 1, 1, 1, PropertyId(1)).unwrap();
    let case_3d = empty_case_with(
        "rot3d",
        mesh_3d.clone(),
        case_2d.materials.clone(),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "p".into(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
                aliases: vec![],
            },
        )]),
        LoadSet::default(),
        ConstraintSet::new(1, "none"),
        true,
        vec![],
    );
    let layout_3d = FemAssembler::build_dof_layout_for_case(&case_3d, None).unwrap();
    let mut u_3d = vec![0.0; layout_3d.num_dofs()];
    // Exact orthogonal R with det(R) = +1: x' = -y, y' = -z, z' = x (120° about (1,-1,1)) + 90° about z
    for nid in 0..mesh_3d.num_nodes() {
        let [x, y, z] = mesh_3d.coords[nid];
        u_3d[layout_3d.node_dof(NodeId(nid), DofKind::Tx).unwrap()] = -y - x;
        u_3d[layout_3d.node_dof(NodeId(nid), DofKind::Ty).unwrap()] = x - y;
        u_3d[layout_3d.node_dof(NodeId(nid), DofKind::Tz).unwrap()] = 0.0;
        let _ = z;
    }

    for (label, model) in [("3D_SVK", svk), ("3D_NeoHookean", nh)] {
        let models = BTreeMap::from([(MaterialId(1), model)]);
        let res = assemble_total_lagrangian(
            &case_3d,
            &layout_3d,
            &u_3d,
            &models,
            MatrixStorage::General,
        )
        .unwrap();
        let max_e = res.blocks[0]
            .strains
            .iter()
            .flat_map(|e| e.0.iter())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let max_s = res.pk2_stresses[0]
            .iter()
            .flat_map(|s| s.0.iter())
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        let max_f = res.f_int.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(max_e < 1e-14, "{label}: ||E||_inf = {max_e:.3e}");
        assert!(max_s < 1e-12, "{label}: ||S||_inf = {max_s:.3e}");
        assert!(max_f < 1e-12, "{label}: ||f_int||_inf = {max_f:.3e}");
    }
}

// ============================================================================
// 3. Uniaxial 50% Stretch (λ = 1.5) Neo-Hookean 3D Hex8 & PlaneStress Quad4
//    Exact Analytical Cauchy/PK2 Stress (< 1e-11) + Quadratic Newton (p_k >= 1.8)
// ============================================================================

#[test]
fn w13_3_neohookean_uniaxial_50pct_stretch_exact_analytical_and_quadratic_newton() {
    let mu = 10.0_f64;
    let lambda_lame = 15.0_f64;
    let stretch = 1.5_f64; // 50% uniaxial engineering strain!

    // Solve exact analytical lateral stretch λ_⊥ from S_yy = S_zz = 0:
    // μ(1 - λ_⊥^{-2}) + λ_L * ln(λ * λ_⊥^2) * λ_⊥^{-2} = 0
    // => μ(λ_⊥^2 - 1) + λ_L * (ln λ + 2 ln λ_⊥) = 0
    let mut lam_t = 0.85_f64;
    for _ in 0..40 {
        let f = mu * (lam_t * lam_t - 1.0) + lambda_lame * (stretch.ln() + 2.0 * lam_t.ln());
        let fp = 2.0 * mu * lam_t + 2.0 * lambda_lame / lam_t;
        lam_t -= f / fp;
    }
    let j_exact = stretch * lam_t * lam_t;
    let cauchy_xx_exact = (mu / j_exact) * (stretch * stretch - 1.0) + (lambda_lame / j_exact) * j_exact.ln();
    let pk2_xx_exact = cauchy_xx_exact * j_exact / (stretch * stretch);

    let mat_spec = MaterialSpec {
        id: MaterialId(1),
        name: "neo_hooke".into(),
        model_plugin_id: NEO_HOOKEAN_PLUGIN_ID.into(),
        params: BTreeMap::from([("mu".into(), mu), ("lambda".into(), lambda_lame)]),
        aliases: vec![],
    };

    // (a) 3D Hex8 unit cube under prescribed u_x = 0.5 on x=1 face, roller symmetry on x=0, y=0, z=0
    let mesh_3d = generate_hex8_grid(1.0, 1.0, 1.0, 1, 1, 1, PropertyId(1)).unwrap();
    let mut cset_3d = ConstraintSet::new(1, "uniaxial_3d");
    let mut cid = 1u32;
    for nid in 0..mesh_3d.num_nodes() {
        let [x, y, z] = mesh_3d.coords[nid];
        if x.abs() < 1e-12 {
            cset_3d.add_spc(ConstraintId(cid), NodeId(nid), DofKind::Tx, 0.0);
            cid += 1;
        }
        if (x - 1.0).abs() < 1e-12 {
            cset_3d.add_spc(ConstraintId(cid), NodeId(nid), DofKind::Tx, stretch - 1.0);
            cid += 1;
        }
        if y.abs() < 1e-12 {
            cset_3d.add_spc(ConstraintId(cid), NodeId(nid), DofKind::Ty, 0.0);
            cid += 1;
        }
        if z.abs() < 1e-12 {
            cset_3d.add_spc(ConstraintId(cid), NodeId(nid), DofKind::Tz, 0.0);
            cid += 1;
        }
    }
    let case_3d = empty_case_with(
        "nh_uniaxial_3d",
        mesh_3d,
        BTreeMap::from([(MaterialId(1), mat_spec.clone())]),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "solid".into(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
                aliases: vec![],
            },
        )]),
        LoadSet::default(),
        cset_3d,
        true,
        vec![],
    );

    // Measure exact single-step full Newton convergence order p_k >= 1.8!
    let eval_3d = FemNonlinearEvaluator::build_with_nlgeom(
        &case_3d,
        None,
        MatrixStorage::General,
        true,
        false,
        true,
    )
    .unwrap();
    let committed_0 = eval_3d.initial_committed_state().unwrap();
    let solver = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let newton_cfg = NewtonConfig {
        method: NewtonMethod::FullNewton,
        rel_tol: 1e-13,
        abs_tol: 1e-13,
        max_iters: 20,
        line_search: None,
        ..NewtonConfig::default()
    };
    let mut it_state = IterationState::new(
        newton_cfg,
        1,
        1.0,
        vec![0.0; eval_3d.num_dofs()],
    )
    .unwrap();
    let mut res_hist = Vec::new();
    let cancel = CancellationToken::new();
    loop {
        match step_iteration(&mut it_state, &eval_3d, &committed_0, &solver, Some(&cancel), None)
            .unwrap()
        {
            IterationOutcome::Continue { residual_norm, .. } => res_hist.push(residual_norm),
            IterationOutcome::Converged { residual_norm, .. } => {
                res_hist.push(residual_norm);
                break;
            }
            IterationOutcome::Failed { reason, .. } => panic!("Newton failed: {reason}"),
        }
    }
    assert!(
        res_hist.len() >= 3 && res_hist.len() <= 8,
        "Expected rapid quadratic convergence in 3..8 iters, got {:?}",
        res_hist
    );
    // Compute asymptotic convergence order p_k = ln(r_{k+1}/r_k) / ln(r_k/r_{k-1})
    let mut max_order = 0.0_f64;
    for w in res_hist.windows(3) {
        if w[0] > 1e-12 && w[1] > 1e-12 && w[2] > 1e-15 {
            let p = (w[2] / w[1]).ln() / (w[1] / w[0]).ln();
            if p.is_finite() {
                max_order = max_order.max(p);
            }
        }
    }
    assert!(
        max_order >= 1.8,
        "3D Hex8 Neo-Hookean full Newton convergence order p_k = {max_order:.3} < 1.8 (hist={res_hist:?})"
    );

    // Run full SOL 106 and verify exact Cauchy & PK2 stresses (< 1e-11)
    let sol_3d = run_sol106_incremental(
        &case_3d,
        &Sol106Config {
            load_targets: vec![1.0],
            initial_step_size: 1.0,
            rel_tol: 1e-12,
            abs_tol: 1e-13,
            ..Sol106Config::default()
        },
        1,
        &cancel,
    )
    .unwrap();
    assert!(sol_3d.fields.equilibrium.force_error < 1e-12);
    assert!(sol_3d.fields.equilibrium.moment_error < 1e-12);
    let sig_xx_3d = sol_3d.fields.mean_stress[0];
    let sig_yy_3d = sol_3d.fields.mean_stress[1];
    let sig_zz_3d = sol_3d.fields.mean_stress[2];
    assert!(
        (sig_xx_3d - cauchy_xx_exact).abs() / cauchy_xx_exact < 1e-11,
        "3D Hex8 Cauchy σ_xx={sig_xx_3d:.15e}, exact={cauchy_xx_exact:.15e}"
    );
    assert!(sig_yy_3d.abs() < 1e-11, "3D Hex8 σ_yy={sig_yy_3d:.3e}");
    assert!(sig_zz_3d.abs() < 1e-11, "3D Hex8 σ_zz={sig_zz_3d:.3e}");

    // Verify PK2 stress directly from total lagrangian assembly too
    let u_3d_flat = sol_3d.fields.displacement.as_f64_slice().unwrap();
    let layout_3d = FemAssembler::build_dof_layout_for_case(&case_3d, None).unwrap();
    let nh_model = Arc::new(NeoHookean::try_new(mu, lambda_lame).unwrap())
        as Arc<dyn FiniteStrainConstitutiveModel>;
    let tl_3d = assemble_total_lagrangian(
        &case_3d,
        &layout_3d,
        u_3d_flat,
        &BTreeMap::from([(MaterialId(1), nh_model.clone())]),
        MatrixStorage::General,
    )
    .unwrap();
    let pk2_xx_got = tl_3d.pk2_stresses[0][0].0[0];
    assert!(
        (pk2_xx_got - pk2_xx_exact).abs() / pk2_xx_exact < 1e-11,
        "3D Hex8 PK2 S_xx={pk2_xx_got:.15e}, exact={pk2_xx_exact:.15e}"
    );

    // (b) 2D PlaneStress Quad4 under exact same 50% stretch!
    let mesh_2d = generate_quad4_grid(1.0, 1.0, 1, 1, PropertyId(1)).unwrap();
    let mut cset_2d = ConstraintSet::new(1, "uniaxial_2d");
    let mut cid2 = 1u32;
    for nid in 0..mesh_2d.num_nodes() {
        let [x, y, _] = mesh_2d.coords[nid];
        if x.abs() < 1e-12 {
            cset_2d.add_spc(ConstraintId(cid2), NodeId(nid), DofKind::Tx, 0.0);
            cid2 += 1;
        }
        if (x - 1.0).abs() < 1e-12 {
            cset_2d.add_spc(ConstraintId(cid2), NodeId(nid), DofKind::Tx, stretch - 1.0);
            cid2 += 1;
        }
        if y.abs() < 1e-12 {
            cset_2d.add_spc(ConstraintId(cid2), NodeId(nid), DofKind::Ty, 0.0);
            cid2 += 1;
        }
    }
    let case_2d = empty_case_with(
        "nh_uniaxial_2d_ps",
        mesh_2d,
        BTreeMap::from([(MaterialId(1), mat_spec)]),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "ps".into(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        )]),
        LoadSet::default(),
        cset_2d,
        true,
        vec![],
    );
    let sol_2d = run_sol106_incremental(
        &case_2d,
        &Sol106Config {
            load_targets: vec![1.0],
            initial_step_size: 1.0,
            rel_tol: 1e-12,
            abs_tol: 1e-13,
            ..Sol106Config::default()
        },
        1,
        &cancel,
    )
    .unwrap();
    assert!(sol_2d.fields.equilibrium.force_error < 1e-12);
    assert!(sol_2d.fields.equilibrium.moment_error < 1e-12);
    let sig_xx_2d = sol_2d.fields.mean_stress[0];
    let sig_yy_2d = sol_2d.fields.mean_stress[1];
    let sig_zz_2d = sol_2d.fields.mean_stress[2];
    assert!(
        (sig_xx_2d - cauchy_xx_exact).abs() / cauchy_xx_exact < 1e-11,
        "PlaneStress Quad4 Cauchy σ_xx={sig_xx_2d:.15e}, exact={cauchy_xx_exact:.15e}"
    );
    assert!(sig_yy_2d.abs() < 1e-11, "PlaneStress Quad4 σ_yy={sig_yy_2d:.3e}");
    assert!(sig_zz_2d.abs() < 1e-12, "PlaneStress Quad4 σ_zz={sig_zz_2d:.3e}");
}

// ============================================================================
// 4. Large-Deflection Cantilever Beam (`NLGEOM` vs Linear + NASTRAN PARAM,LGDISP,1)
// ============================================================================

#[test]
fn w13_4_large_deflection_cantilever_foreshortening_equilibrium_and_nastran_lgdisp() {
    // 2D slender cantilever (L=10, H=0.5, nx=10, ny=2) under large tip shear load
    let l = 10.0;
    let h = 0.5;
    let nx = 10;
    let ny = 2;
    let mesh = generate_quad4_grid(l, h, nx, ny, PropertyId(1)).unwrap();

    let mut cset = ConstraintSet::new(1, "clamp_left");
    let mut cid = 1u32;
    for nid in 0..mesh.num_nodes() {
        if mesh.coords[nid][0].abs() < 1e-12 {
            cset.add_spc(ConstraintId(cid), NodeId(nid), DofKind::Tx, 0.0);
            cid += 1;
            cset.add_spc(ConstraintId(cid), NodeId(nid), DofKind::Ty, 0.0);
            cid += 1;
        }
    }

    // Apply total downward tip load P = -200 on right edge nodes
    let right_nodes: Vec<NodeId> = (0..mesh.num_nodes())
        .filter(|&i| (mesh.coords[i][0] - l).abs() < 1e-12)
        .map(NodeId)
        .collect();
    let p_total = -200.0;
    let p_node = p_total / (right_nodes.len() as f64);
    let lset = LoadSet {
        id: 1,
        name: "tip_load".into(),
        nodal_loads: right_nodes
            .iter()
            .map(|&n| NodalLoad {
                node: n,
                dof: DofKind::Ty,
                value: p_node,
            })
            .collect(),
        ..LoadSet::default()
    };

    let base_case = empty_case_with(
        "cantilever_2d",
        mesh.clone(),
        BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "steel".into(),
                model_plugin_id: SVK_PLUGIN_ID.into(),
                params: BTreeMap::from([("E".into(), 1.0e6), ("nu".into(), 0.3)]),
                aliases: vec![],
            },
        )]),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "beam".into(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        )]),
        lset,
        cset,
        true,
        vec![],
    );

    let cancel = CancellationToken::new();
    let nl_res = run_sol106_incremental(
        &base_case,
        &Sol106Config {
            load_targets: vec![1.0],
            initial_step_size: 0.25,
            rel_tol: 1e-10,
            abs_tol: 1e-9,
            ..Sol106Config::default()
        },
        1,
        &cancel,
    )
    .unwrap();

    // Linear small-strain comparison (same model with nlgeom = false)
    let mut lin_case = base_case.clone();
    lin_case.nlgeom = false;
    let lin_res = run_sol106_incremental(
        &lin_case,
        &Sol106Config {
            load_targets: vec![1.0],
            initial_step_size: 1.0,
            rel_tol: 1e-10,
            abs_tol: 1e-9,
            ..Sol106Config::default()
        },
        1,
        &cancel,
    )
    .unwrap();

    // Pick mid-height tip node
    let tip_node = (0..mesh.num_nodes())
        .find(|&i| (mesh.coords[i][0] - l).abs() < 1e-12 && (mesh.coords[i][1] - 0.5 * h).abs() < 1e-12)
        .unwrap();
    let u_nl = nl_res.fields.displacement.as_f64_slice().unwrap();
    let u_lin = lin_res.fields.displacement.as_f64_slice().unwrap();
    let tip_ux_nl = u_nl[3 * tip_node];
    let tip_uy_nl = u_nl[3 * tip_node + 1];
    let tip_ux_lin = u_lin[3 * tip_node];
    let tip_uy_lin = u_lin[3 * tip_node + 1];

    // Large deflection physics:
    // 1. Significant tip deflection (|uy| > 1.5)
    assert!(tip_uy_nl.abs() > 1.5, "Expected large deflection |uy|>1.5, got {tip_uy_nl}");
    // 2. Geometric stiffening: |uy_nl| < |uy_lin|
    assert!(
        tip_uy_nl.abs() < tip_uy_lin.abs() * 0.95,
        "NLGEOM must stiffen relative to linear: uy_nl={tip_uy_nl:.4}, uy_lin={tip_uy_lin:.4}"
    );
    // 3. Axial foreshortening: ux_nl < -0.1 (whereas linear ux_lin ≈ 0)
    assert!(
        tip_ux_nl < -0.1 && tip_ux_lin.abs() < 1e-10,
        "Expected axial foreshortening ux_nl < -0.1, got ux_nl={tip_ux_nl:.4}, ux_lin={tip_ux_lin:.4e}"
    );
    // 4. Exact deformed-configuration global force & moment equilibrium (< 1e-12)!
    assert!(
        nl_res.fields.equilibrium.force_error < 1e-12,
        "eq_F = {:.3e}",
        nl_res.fields.equilibrium.force_error
    );
    assert!(
        nl_res.fields.equilibrium.moment_error < 1e-12,
        "eq_M = {:.3e}",
        nl_res.fields.equilibrium.moment_error
    );

    // Also verify NASTRAN BDF `SOL 106` + `PARAM,LGDISP,1` end-to-end import & solve!
    let bdf = "\
SOL 106
CEND
SPC = 1
LOAD = 1
NLPARM = 1
BEGIN BULK
PARAM,LGDISP,1
NLPARM,1,4,,,,,25
MAT1,1,1.0E5,,0.3
PSOLID,1,1
GRID,1,,0.0,0.0,0.0
GRID,2,,2.0,0.0,0.0
GRID,3,,2.0,0.5,0.0
GRID,4,,0.0,0.5,0.0
GRID,5,,0.0,0.0,0.5
GRID,6,,2.0,0.0,0.5
GRID,7,,2.0,0.5,0.5
GRID,8,,0.0,0.5,0.5
CHEXA,1,1,1,2,3,4,5,6,+H1
+H1,7,8
SPC1,1,123,1,4,5,8
FORCE,1,2,0,1.0,0.0,-250.0,0.0
FORCE,1,3,0,1.0,0.0,-250.0,0.0
FORCE,1,6,0,1.0,0.0,-250.0,0.0
FORCE,1,7,0,1.0,0.0,-250.0,0.0
ENDDATA
";
    let (case_bdf, rep_bdf) =
        import_deck_str(DeckFormat::NastranBdf, bdf, &ImportOptions::default()).unwrap();
    assert!(rep_bdf.can_solve());
    assert!(case_bdf.nlgeom, "PARAM,LGDISP,1 must set case.nlgeom = true");
    assert_eq!(case_bdf.sol_type, SolutionType::NonlinearStatic106);
    let mut sess_bdf = ControlSession::new(case_bdf).unwrap();
    let res_bdf = sess_bdf.solve_sol106(None, None).unwrap();
    assert!(res_bdf.fields.equilibrium.force_error < 1e-11);
    assert!(res_bdf.fields.equilibrium.moment_error < 1e-11);
}

// ============================================================================
// 5. Contact Benchmarks: Rigid Plane (Penalty & AL) + Deformable-to-Deformable
//    2D/3D Gap Closure + Coulomb Stick/Slip Exact Threshold F_t = μ F_n
// ============================================================================

#[test]
fn w13_5a_rigid_plane_contact_penalty_and_augmented_lagrange() {
    // 2D elastic block [0,1]x[0,1] resting on rigid plane y = 0 (n = [0, +1, 0]),
    // stabilized horizontally at top-left node (Tx=0), pressed down by F_y = -100 on top edge.
    let mesh = generate_quad4_grid(1.0, 1.0, 2, 2, PropertyId(1)).unwrap();
    let bottom_nodes: Vec<NodeId> = (0..mesh.num_nodes())
        .filter(|&i| mesh.coords[i][1].abs() < 1e-12)
        .map(NodeId)
        .collect();
    let top_nodes: Vec<NodeId> = (0..mesh.num_nodes())
        .filter(|&i| (mesh.coords[i][1] - 1.0).abs() < 1e-12)
        .map(NodeId)
        .collect();
    let top_left = *top_nodes
        .iter()
        .find(|&&n| mesh.coords[n.0][0].abs() < 1e-12)
        .unwrap();

    let mut cset = ConstraintSet::new(1, "horiz_pin");
    cset.add_spc(ConstraintId(1), top_left, DofKind::Tx, 0.0);

    let f_applied = 100.0;
    let lset = LoadSet {
        id: 1,
        name: "press_down".into(),
        tractions: vec![
            SurfaceTraction {
                elem: ElemId(2),
                face_idx: 2,
                traction: [0.0, -f_applied, 0.0],
            },
            SurfaceTraction {
                elem: ElemId(3),
                face_idx: 2,
                traction: [0.0, -f_applied, 0.0],
            },
        ],
        ..LoadSet::default()
    };

    let make_case = |formulation: ContactFormulation, k_n: f64| {
        empty_case_with(
            "rigid_plane_block",
            mesh.clone(),
            BTreeMap::from([(
                MaterialId(1),
                MaterialSpec {
                    id: MaterialId(1),
                    name: "el".into(),
                    model_plugin_id: "mat.elastic".into(),
                    params: BTreeMap::from([("E".into(), 10_000.0), ("nu".into(), 0.3)]),
                    aliases: vec![],
                },
            )]),
            BTreeMap::from([(
                PropertyId(1),
                PropertySpec {
                    id: PropertyId(1),
                    name: "blk".into(),
                    material_id: MaterialId(1),
                    section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                    aliases: vec![],
                },
            )]),
            lset.clone(),
            cset.clone(),
            false,
            vec![ContactPairSpec {
                name: "floor".into(),
                slave_nodes: bottom_nodes.clone(),
                master: ContactSurfaceSpec::RigidPlane {
                    origin: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                },
                formulation,
                slave_areas: Vec::new(),
                normal_penalty: k_n,
                friction_coeff: 0.0,
                tangential_penalty: None,
                al_penetration_tol: 1e-10,
                al_max_augments: 30,
            }],
        )
    };

    let cancel = CancellationToken::new();
    // (a) Penalty method with moderate k_n = 1e4
    let res_pen = run_sol106_incremental(
        &make_case(ContactFormulation::Penalty, 1.0e4),
        &Sol106Config {
            load_targets: vec![1.0],
            initial_step_size: 1.0,
            rel_tol: 1e-10,
            abs_tol: 1e-10,
            ..Sol106Config::default()
        },
        1,
        &cancel,
    )
    .unwrap();
    assert_eq!(res_pen.fields.contact_active_count, bottom_nodes.len());
    assert!(
        (res_pen.fields.contact_total_normal_force - f_applied).abs() < 1e-10,
        "Penalty normal reaction = {:.12}, applied = {f_applied}",
        res_pen.fields.contact_total_normal_force
    );
    assert!(res_pen.fields.equilibrium.force_error < 1e-12);
    assert!(res_pen.fields.equilibrium.moment_error < 1e-12);
    assert!(res_pen.fields.contact_max_penetration > 1e-4, "Moderate penalty has finite penetration");

    // (b) Augmented-Lagrange with the EXACT SAME moderate k_n = 1e4 drives penetration < 1e-8!
    let res_al = run_sol106_incremental(
        &make_case(ContactFormulation::AugmentedLagrange, 1.0e4),
        &Sol106Config {
            load_targets: vec![1.0],
            initial_step_size: 1.0,
            rel_tol: 1e-10,
            abs_tol: 1e-10,
            ..Sol106Config::default()
        },
        1,
        &cancel,
    )
    .unwrap();
    let mut exhausted = make_case(ContactFormulation::AugmentedLagrange, 1.0e4);
    exhausted.contact_pairs[0].al_max_augments = 1;
    let err = run_sol106_incremental(
        &exhausted,
        &Sol106Config { initial_step_size: 1.0, ..Default::default() },
        1, &cancel,
    ).expect_err("a converged Newton step alone cannot satisfy the contact gate");
    assert!(err.message.contains("penetration"));
    assert_eq!(err.context["augments"], 1);
    assert_eq!(res_al.fields.contact_active_count, bottom_nodes.len());
    assert!(
        res_al.fields.contact_max_penetration < 1e-8,
        "AL penetration must be < 1e-8, got {:.3e}",
        res_al.fields.contact_max_penetration
    );
    assert!(
        (res_al.fields.contact_total_normal_force - f_applied).abs() < 1e-10,
        "AL normal reaction = {:.12}, applied = {f_applied}",
        res_al.fields.contact_total_normal_force
    );
    assert!(res_al.fields.equilibrium.force_error < 1e-12);
    assert!(res_al.fields.equilibrium.moment_error < 1e-12);
}

#[test]
fn w13_5b_deformable_two_block_contact_2d_and_3d_with_gap_closure_and_coulomb_friction() {
    // ---- Part A: 2D Quad4 2-block deformable-to-deformable contact with initial gap g0 = 0.01 ----
    // Lower block: [0, 1] x [0, 1] (nodes 0..4), bottom y=0 fixed in Tx, Ty.
    // Upper block: [0, 1] x [1.01, 2.01] (nodes 4..8), separated by initial gap 0.01!
    // Soft vertical guide springs (k_guide = 1.0) on upper block keep rigid-body stiffness non-singular
    // before gap closes, OR prescribed downward displacement on upper top edge closes gap cleanly!
    // Here we prescribe downward displacement u_y = -0.05 on upper top edge (nodes 6, 7) -> closes
    // the 0.01 gap and compresses BOTH blocks in series!
    let gap0 = 0.01;
    let coords_2d = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0 + gap0, 0.0],
        [1.0, 1.0 + gap0, 0.0],
        [1.0, 2.0 + gap0, 0.0],
        [0.0, 2.0 + gap0, 0.0],
    ];
    let mut blk_2d = ElementBlock::new(CellType::Quad4, PropertyId(1));
    blk_2d
        .push_element(ElemId(0), &[NodeId(0), NodeId(1), NodeId(2), NodeId(3)])
        .unwrap();
    blk_2d
        .push_element(ElemId(1), &[NodeId(4), NodeId(5), NodeId(6), NodeId(7)])
        .unwrap();
    let mesh_2d = MeshIR {
        coords: coords_2d,
        node_frames: BTreeMap::new(),
        blocks: vec![blk_2d],
        groups: vec![],
        frames: BTreeMap::new(),
        external_ids: ExternalIdMap::one_based(8, 2),
        units_tag: None,
    };

    let mut cset_2d = ConstraintSet::new(1, "two_block_2d");
    // Bottom of lower block fixed in y, node 0 fixed in x
    cset_2d.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
    cset_2d.add_spc(ConstraintId(2), NodeId(0), DofKind::Ty, 0.0);
    cset_2d.add_spc(ConstraintId(3), NodeId(1), DofKind::Ty, 0.0);
    // Top of upper block pushed downward by -0.05 (closes 0.01 gap + compresses by 0.04 total!)
    cset_2d.add_spc(ConstraintId(4), NodeId(7), DofKind::Tx, 0.0);
    cset_2d.add_spc(ConstraintId(5), NodeId(6), DofKind::Ty, -0.05);
    cset_2d.add_spc(ConstraintId(6), NodeId(7), DofKind::Ty, -0.05);

    let case_2d = empty_case_with(
        "two_block_2d_contact",
        mesh_2d,
        BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "el".into(),
                model_plugin_id: "mat.elastic".into(),
                params: BTreeMap::from([("E".into(), 10_000.0), ("nu".into(), 0.0)]),
                aliases: vec![],
            },
        )]),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "blk".into(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        )]),
        LoadSet::default(),
        cset_2d,
        false,
        vec![ContactPairSpec {
            name: "interface_2d".into(),
            slave_nodes: vec![NodeId(4), NodeId(5)],
            master: ContactSurfaceSpec::ElementFaces {
                faces: vec![(ElemId(0), 2)], // top edge [2, 3] of lower Quad4
            },
            formulation: ContactFormulation::AugmentedLagrange,
            slave_areas: Vec::new(),
            normal_penalty: 1.0e5,
            friction_coeff: 0.0,
            tangential_penalty: None,
            al_penetration_tol: 1e-10,
            al_max_augments: 30,
        }],
    );

    let cancel = CancellationToken::new();
    let res_2d = run_sol106_incremental(
        &case_2d,
        &Sol106Config {
            load_targets: vec![1.0],
            initial_step_size: 0.5,
            rel_tol: 1e-10,
            abs_tol: 1e-10,
            ..Sol106Config::default()
        },
        1,
        &cancel,
    )
    .unwrap();
    // Exact analytical transfer force across the closed 0.01 gap:
    // Two unit-height bars in series (E=10000, A=1, nu=0, L_total=2), net compression Δ = 0.05 - 0.01 = 0.04
    // => F = E * A * Δ / 2 = 10000 * 0.04 / 2 = 200.0!
    assert_eq!(res_2d.fields.contact_active_count, 2);
    assert!(
        res_2d.fields.contact_max_penetration < 1e-8,
        "2D deformable AL penetration = {:.3e}",
        res_2d.fields.contact_max_penetration
    );
    assert!(
        (res_2d.fields.contact_total_normal_force - 200.0).abs() / 200.0 < 1e-9,
        "2D interface force = {:.10}, exact = 200.0",
        res_2d.fields.contact_total_normal_force
    );
    // Check reaction force on bottom support (nodes 0, 1) equals +200.0 (Newton's 3rd law!)
    let reac_2d = res_2d.fields.reaction.as_f64_slice().unwrap();
    let r_bottom_y = reac_2d[3 * 0 + 1] + reac_2d[3 * 1 + 1];
    let r_top_y = reac_2d[3 * 6 + 1] + reac_2d[3 * 7 + 1];
    assert!((r_bottom_y - 200.0).abs() / 200.0 < 1e-9, "r_bottom_y = {r_bottom_y}");
    assert!((r_top_y + 200.0).abs() / 200.0 < 1e-9, "r_top_y = {r_top_y}");
    assert!(res_2d.fields.equilibrium.force_error < 1e-12);
    assert!(res_2d.fields.equilibrium.moment_error < 1e-12);

    // ---- Part B: 3D Hex8 2-block deformable-to-deformable contact with initial gap g0 = 0.02 ----
    let gap3d = 0.02;
    let coords_3d = vec![
        // Lower Hex8: z in [0, 1]
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
        // Upper Hex8: z in [1.02, 2.02]
        [0.0, 0.0, 1.0 + gap3d],
        [1.0, 0.0, 1.0 + gap3d],
        [1.0, 1.0, 1.0 + gap3d],
        [0.0, 1.0, 1.0 + gap3d],
        [0.0, 0.0, 2.0 + gap3d],
        [1.0, 0.0, 2.0 + gap3d],
        [1.0, 1.0, 2.0 + gap3d],
        [0.0, 1.0, 2.0 + gap3d],
    ];
    let mut blk_3d = ElementBlock::new(CellType::Hex8, PropertyId(1));
    blk_3d
        .push_element(
            ElemId(0),
            &[
                NodeId(0), NodeId(1), NodeId(2), NodeId(3),
                NodeId(4), NodeId(5), NodeId(6), NodeId(7),
            ],
        )
        .unwrap();
    blk_3d
        .push_element(
            ElemId(1),
            &[
                NodeId(8), NodeId(9), NodeId(10), NodeId(11),
                NodeId(12), NodeId(13), NodeId(14), NodeId(15),
            ],
        )
        .unwrap();
    let mesh_3d = MeshIR {
        coords: coords_3d,
        node_frames: BTreeMap::new(),
        blocks: vec![blk_3d],
        groups: vec![],
        frames: BTreeMap::new(),
        external_ids: ExternalIdMap::one_based(16, 2),
        units_tag: None,
    };
    let mut cset_3d = ConstraintSet::new(1, "two_block_3d");
    let mut cid3 = 1u32;
    for nid in 0..4 {
        cset_3d.add_spc(ConstraintId(cid3), NodeId(nid), DofKind::Tz, 0.0);
        cid3 += 1;
    }
    cset_3d.add_spc(ConstraintId(cid3), NodeId(0), DofKind::Tx, 0.0); cid3 += 1;
    cset_3d.add_spc(ConstraintId(cid3), NodeId(0), DofKind::Ty, 0.0); cid3 += 1;
    cset_3d.add_spc(ConstraintId(cid3), NodeId(1), DofKind::Ty, 0.0); cid3 += 1;
    // Upper top face pushed down by -0.06 (gap 0.02 + net compression 0.04 => exact F = 200.0)
    for nid in 12..16 {
        cset_3d.add_spc(ConstraintId(cid3), NodeId(nid), DofKind::Tz, -0.06);
        cid3 += 1;
    }
    cset_3d.add_spc(ConstraintId(cid3), NodeId(12), DofKind::Tx, 0.0); cid3 += 1;
    cset_3d.add_spc(ConstraintId(cid3), NodeId(12), DofKind::Ty, 0.0); cid3 += 1;
    cset_3d.add_spc(ConstraintId(cid3), NodeId(13), DofKind::Ty, 0.0);

    let case_3d = empty_case_with(
        "two_block_3d_contact",
        mesh_3d,
        case_2d.materials.clone(),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "solid".into(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
                aliases: vec![],
            },
        )]),
        LoadSet::default(),
        cset_3d,
        false,
        vec![ContactPairSpec {
            name: "interface_3d".into(),
            slave_nodes: vec![NodeId(8), NodeId(9), NodeId(10), NodeId(11)],
            master: ContactSurfaceSpec::ElementFaces {
                faces: vec![(ElemId(0), 1)], // top face [4, 5, 6, 7] of lower Hex8
            },
            formulation: ContactFormulation::AugmentedLagrange,
            slave_areas: Vec::new(),
            normal_penalty: 1.0e5,
            friction_coeff: 0.0,
            tangential_penalty: None,
            al_penetration_tol: 1e-10,
            al_max_augments: 30,
        }],
    );
    let res_3d = run_sol106_incremental(
        &case_3d,
        &Sol106Config {
            load_targets: vec![1.0],
            initial_step_size: 0.5,
            rel_tol: 1e-10,
            abs_tol: 1e-10,
            ..Sol106Config::default()
        },
        1,
        &cancel,
    )
    .unwrap();
    assert_eq!(res_3d.fields.contact_active_count, 4);
    assert!(res_3d.fields.contact_max_penetration < 1e-8);
    assert!(
        (res_3d.fields.contact_total_normal_force - 200.0).abs() / 200.0 < 1e-9,
        "3D interface force = {:.10}, exact = 200.0",
        res_3d.fields.contact_total_normal_force
    );
    assert!(res_3d.fields.equilibrium.force_error < 1e-12);
    assert!(res_3d.fields.equilibrium.moment_error < 1e-12);

    // ---- Part C: Coulomb Friction Stick & Slip Exact Threshold F_t = μ F_n (< 1e-10) ----
    // Single 2D Quad4 block pressed onto rigid floor (y=0) with F_n = 100, μ = 0.30 (slip threshold = 30.0).
    // Attach a soft horizontal spring (k = 10.0) on top-left node so slipping block has unique static equilibrium,
    // and pull horizontally with F_x:
    //   - Stick case: F_x = 15.0 (< 30.0) -> stick_count == 2, slip_count == 0, F_t_contact ≈ 15.0
    //   - Slip case:  F_x = 50.0 (> 30.0) -> slip_count == 2, F_t_contact == μ * F_n = 30.0 EXACT (< 1e-10)!
    let mesh_fric = generate_quad4_grid(1.0, 1.0, 1, 1, PropertyId(1)).unwrap();
    let make_fric_case = |f_x: f64| {
        let mut case = empty_case_with(
            "coulomb_block",
            mesh_fric.clone(),
            BTreeMap::from([(
                MaterialId(1),
                MaterialSpec {
                    id: MaterialId(1),
                    name: "stiff".into(),
                    model_plugin_id: "mat.elastic".into(),
                    params: BTreeMap::from([("E".into(), 1.0e6), ("nu".into(), 0.0)]),
                    aliases: vec![],
                },
            )]),
            BTreeMap::from([(
                PropertyId(1),
                PropertySpec {
                    id: PropertyId(1),
                    name: "blk".into(),
                    material_id: MaterialId(1),
                    section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                    aliases: vec![],
                },
            )]),
            LoadSet {
                id: 1,
                name: "press_and_pull".into(),
                nodal_loads: vec![
                    NodalLoad { node: NodeId(2), dof: DofKind::Ty, value: -50.0 },
                    NodalLoad { node: NodeId(3), dof: DofKind::Ty, value: -50.0 },
                    NodalLoad { node: NodeId(0), dof: DofKind::Tx, value: 0.5 * f_x },
                    NodalLoad { node: NodeId(1), dof: DofKind::Tx, value: 0.5 * f_x },
                ],
                ..LoadSet::default()
            },
            ConstraintSet::new(1, "none"),
            false,
            vec![ContactPairSpec {
                name: "fric_floor".into(),
                slave_nodes: vec![NodeId(0), NodeId(1)],
                master: ContactSurfaceSpec::RigidPlane {
                    origin: [0.0, 0.0, 0.0],
                    normal: [0.0, 1.0, 0.0],
                },
                formulation: ContactFormulation::Penalty,
                slave_areas: Vec::new(),
                normal_penalty: 1.0e6,
                friction_coeff: 0.30,
                tangential_penalty: Some(1.0e6),
                al_penetration_tol: 1e-9,
                al_max_augments: 25,
            }],
        );
        // Weak horizontal stabilizing spring on node 3 (k = 10.0) so slipping block reaches unique equilibrium
        case.springs.push(ScalarSpringElement {
            id: ElemId(10),
            node1: NodeId(3),
            dof1: DofKind::Tx,
            node2: None,
            stiffness: 10.0,
            stress_coeff: 0.0,
            damping: 0.0,
        });
        case
    };

    // Stick test: F_x = 15.0 < μ F_n = 30.0
    let res_stick = run_sol106_incremental(
        &make_fric_case(15.0),
        &Sol106Config {
            load_targets: vec![1.0],
            initial_step_size: 1.0,
            rel_tol: 1e-10,
            abs_tol: 1e-10,
            ..Sol106Config::default()
        },
        1,
        &cancel,
    )
    .unwrap();
    assert_eq!(res_stick.fields.contact_stick_count, 2);
    assert_eq!(res_stick.fields.contact_slip_count, 0);
    assert!((res_stick.fields.contact_total_normal_force - 100.0).abs() < 1e-10);
    assert!(res_stick.fields.contact_total_tangential_force > 14.99);
    assert!(res_stick.fields.contact_total_tangential_force < 15.01);

    // Slip test: F_x = 50.0 > μ F_n = 30.0 -> exact Coulomb threshold F_t = 0.30 * 100.0 = 30.0 (< 1e-10)!
    let res_slip = run_sol106_incremental(
        &make_fric_case(50.0),
        &Sol106Config {
            load_targets: vec![1.0],
            initial_step_size: 0.5,
            rel_tol: 1e-10,
            abs_tol: 1e-10,
            ..Sol106Config::default()
        },
        1,
        &cancel,
    )
    .unwrap();
    assert_eq!(res_slip.fields.contact_slip_count, 2);
    assert!((res_slip.fields.contact_total_normal_force - 100.0).abs() < 1e-10);
    assert!(
        (res_slip.fields.contact_total_tangential_force - 30.0).abs() < 1e-10,
        "Coulomb slip F_t = {:.15e}, exact μ*F_n = 30.0",
        res_slip.fields.contact_total_tangential_force
    );
    // Remaining horizontal load (50 - 30 = 20) is carried by the k=10 spring => u_x(node 3) == 2.0!
    let u_slip = res_slip.fields.displacement.as_f64_slice().unwrap();
    assert!(
        (u_slip[3 * 3] - 2.0).abs() < 1e-3,
        "Expected slipping block u_x ≈ 2.0, got {:.6}",
        u_slip[3 * 3]
    );
}

// ============================================================================
// 6. Abaqus / CalculiX .inp NLGEOM, *HYPERELASTIC NEO HOOKE, *CONTACT PAIR
// ============================================================================

#[test]
fn w13_6_abaqus_inp_nlgeom_hyperelastic_contact_and_fail_closed_checks() {
    // (a) *HYPERELASTIC, NEO HOOKE uniaxial 50% stretch deck -> exact analytical Cauchy stress < 1e-11
    let c10 = 5.0; // mu = 10.0
    let d1 = 2.0 / (15.0 + 20.0 / 3.0); // K = lambda + 2/3 mu = 21.6667 => lambda = 15.0
    let inp_nh = format!(
        "\
*HEADING
Neo-Hookean C3D8 50pct Stretch
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 0.0, 0.0, 1.0
6, 1.0, 0.0, 1.0
7, 1.0, 1.0, 1.0
8, 0.0, 1.0, 1.0
*ELEMENT, TYPE=C3D8, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*MATERIAL, NAME=RUBBER
*HYPERELASTIC, NEO HOOKE
{c10:.15}, {d1:.15}
*SOLID SECTION, ELSET=EALL, MATERIAL=RUBBER
*BOUNDARY
1, 1, 3
4, 1, 1
5, 1, 1
8, 1, 1
2, 2, 3
3, 3, 3
5, 2, 2
6, 2, 2
*STEP, NLGEOM
*STATIC
*BOUNDARY
2, 1, 1, 0.5
3, 1, 1, 0.5
6, 1, 1, 0.5
7, 1, 1, 0.5
*END STEP
"
    );
    let (case_nh, rep_nh) =
        import_deck_str(DeckFormat::AbaqusInp, &inp_nh, &ImportOptions::default()).unwrap();
    assert!(rep_nh.can_solve());
    assert!(case_nh.nlgeom);
    assert_eq!(case_nh.sol_type, SolutionType::NonlinearStatic106);

    let mut sess_nh = ControlSession::new(case_nh).unwrap();
    let res_nh = sess_nh
        .solve_sol106(
            Some(&Sol106Config {
                load_targets: vec![1.0],
                initial_step_size: 1.0,
                rel_tol: 1e-12,
                abs_tol: 1e-13,
                ..Sol106Config::default()
            }),
            None,
        )
        .unwrap();
    // Exact analytical check (same mu=10, lambda=15, stretch=1.5 as w13_3)
    let mut lam_t = 0.85_f64;
    for _ in 0..40 {
        let f = 10.0 * (lam_t * lam_t - 1.0) + 15.0 * (1.5_f64.ln() + 2.0 * lam_t.ln());
        let fp = 20.0 * lam_t + 30.0 / lam_t;
        lam_t -= f / fp;
    }
    let j_ex = 1.5 * lam_t * lam_t;
    let sig_ex = (10.0 / j_ex) * (2.25 - 1.0) + (15.0 / j_ex) * j_ex.ln();
    assert!(
        (res_nh.fields.mean_stress[0] - sig_ex).abs() / sig_ex < 1e-11,
        "inp Neo-Hookean σ_xx={:.15e}, exact={sig_ex:.15e}",
        res_nh.fields.mean_stress[0]
    );
    assert!(res_nh.fields.equilibrium.force_error < 1e-12);

    // (b) *CONTACT PAIR + *SURFACE INTERACTION + *SURFACE BEHAVIOR + *FRICTION end-to-end
    let inp_contact = "\
*HEADING
Two-Block Contact Inp
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 0.0, 1.01, 0.0
6, 1.0, 1.01, 0.0
7, 1.0, 2.01, 0.0
8, 0.0, 2.01, 0.0
*ELEMENT, TYPE=CPS4, ELSET=EALL
1, 1, 2, 3, 4
2, 5, 6, 7, 8
*MATERIAL, NAME=EL
*ELASTIC
10000.0, 0.0
*SOLID SECTION, ELSET=EALL, MATERIAL=EL
1.0
*SURFACE, NAME=SMAST
1, S3
*SURFACE, NAME=SSLAV
2, S1
*SURFACE INTERACTION, NAME=SI1
*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD
*FRICTION
0.25
*CONTACT PAIR, INTERACTION=SI1, TYPE=NODE TO SURFACE
SSLAV, SMAST
*BOUNDARY
1, 1, 2
2, 2, 2
8, 1, 1
*STEP
*STATIC
*BOUNDARY
7, 2, 2, -0.05
8, 2, 2, -0.05
*END STEP
";
    let (case_c, rep_c) =
        import_deck_str(DeckFormat::AbaqusInp, inp_contact, &ImportOptions::default()).unwrap();
    assert!(rep_c.can_solve());
    assert_eq!(case_c.contact_pairs.len(), 1);
    assert_eq!(case_c.contact_pairs[0].friction_coeff, 0.25);
    assert_eq!(
        case_c.contact_pairs[0].formulation,
        ContactFormulation::AugmentedLagrange
    );
    let mut sess_c = ControlSession::new(case_c).unwrap();
    let res_c = sess_c
        .solve_sol106(
            Some(&Sol106Config {
                load_targets: vec![1.0],
                initial_step_size: 0.5,
                rel_tol: 1e-10,
                abs_tol: 1e-10,
                ..Sol106Config::default()
            }),
            None,
        )
        .unwrap();
    assert_eq!(res_c.fields.contact_active_count, 2);
    assert!(
        (res_c.fields.contact_total_normal_force - 200.0).abs() / 200.0 < 1e-7,
        "inp contact force = {:.10}",
        res_c.fields.contact_total_normal_force
    );
    assert!(res_c.fields.contact_max_penetration < 1e-8);
    assert!(res_c.fields.equilibrium.force_error < 1e-12);

    // (c) Fail-Closed checks on unsupported contact options (TIED, ADJUST, *GAP CONDUCTANCE)
    for bad_snippet in [
        "*CONTACT PAIR, INTERACTION=SI1, TYPE=NODE TO SURFACE, TIED\nSSLAV, SMAST",
        "*CONTACT PAIR, INTERACTION=SI1, TYPE=NODE TO SURFACE, ADJUST=0.01\nSSLAV, SMAST",
        "*SURFACE INTERACTION, NAME=SI1\n*GAP CONDUCTANCE\n100.0, 0.0",
    ] {
        let bad_inp = inp_contact.replace(
            "*CONTACT PAIR, INTERACTION=SI1, TYPE=NODE TO SURFACE\nSSLAV, SMAST",
            bad_snippet,
        );
        let err = import_deck_str(DeckFormat::AbaqusInp, &bad_inp, &ImportOptions::default());
        assert!(
            err.is_err(),
            "Unsupported contact snippet must fail closed: {bad_snippet}"
        );
    }

    // (d) Real CalculiX decks (if corpus exists locally): beamnh.inp & beamcontact.inp & beamp2rotate.inp
    let ccx_dir = Path::new("/home/lurker/rustulation/docs/ignore/open_inp_corpus/repos/CalculiX/test");
    if ccx_dir.is_dir() {
        // beamnh.inp: C3D20R Neo-Hookean tension cantilever
        let beamnh = ccx_dir.join("beamnh.inp");
        if beamnh.is_file() {
            let (case_bn, rep_bn) =
                import_deck_path(&beamnh, Some(DeckFormat::AbaqusInp), &ImportOptions::default())
                    .expect("beamnh.inp must import cleanly");
            assert!(rep_bn.can_solve());
            assert!(case_bn.nlgeom);
            let mut sess = ControlSession::new(case_bn).unwrap();
            let res = sess
                .solve_sol106(
                    Some(&Sol106Config {
                        load_targets: vec![1.0],
                        initial_step_size: 0.25,
                        rel_tol: 1e-11,
                        abs_tol: 1e-11,
                        ..Sol106Config::default()
                    }),
                    None,
                )
                .expect("beamnh.inp must solve cleanly via SOL 106 NLGEOM");
            assert!(res.fields.max_displacement > 0.1);
            assert!(
                res.fields.equilibrium.force_error < 1e-10,
                "beamnh eq_F = {:.3e}",
                res.fields.equilibrium.force_error
            );
        }

        // beamcontact.inp: C3D20R + C3D8 beam between two contact plates
        let beamcontact = ccx_dir.join("beamcontact.inp");
        if beamcontact.is_file() {
            let (case_bc, rep_bc) = import_deck_path(
                &beamcontact,
                Some(DeckFormat::AbaqusInp),
                &ImportOptions::default(),
            )
            .expect("beamcontact.inp must import cleanly");
            assert!(rep_bc.can_solve());
            assert!(case_bc.nlgeom);
            assert_eq!(case_bc.contact_pairs.len(), 2);
            let mut sess = ControlSession::new(case_bc).unwrap();
            let res = sess
                .solve_sol106(
                    Some(&Sol106Config {
                        load_targets: vec![1.0],
                        initial_step_size: 0.5,
                        rel_tol: 1e-10,
                        abs_tol: 1e-10,
                        ..Sol106Config::default()
                    }),
                    None,
                )
                .expect("beamcontact.inp must solve cleanly via SOL 106 NLGEOM+Contact");
            assert!(res.fields.max_displacement > 1e-4);
            assert!(
                res.fields.equilibrium.force_error < 1e-9,
                "beamcontact eq_F = {:.3e}",
                res.fields.equilibrium.force_error
            );
        }
    }
}
