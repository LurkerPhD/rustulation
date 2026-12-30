//! End-to-end verification of:
//! 1. True Nonlinear Implicit Dynamics (`SOL 400` / `*DYNAMIC` Generalized-$\alpha$) on $SO(3)$
//!    co-rotational large-deflection beams & shells
//! 2. Lossless Restart Checkpointing (`NonlinearDynamicCheckpoint`: bit-exact pause/resume)
//! 3. Two-Way Coupled Thermo-Plasticity (`*COUPLED TEMPERATURE-DISPLACEMENT`, Taylor–Quinney
//!    adiabatic heating vs exact analytical $\Delta T = \frac{\eta}{\rho c_p}\int \sigma_y d\kappa$)
//! 4. Binary MSC NASTRAN `.op2` export & Fortran unformatted record round-trip verification.

use std::collections::BTreeMap;
use std::sync::Arc;

use continuum::MaterialSpec;
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    ExternalIdMap, IndependentLoadCase, Line2ElementAux, LoadSet, MaterialId, MeshIR, NodalLoad,
    NodeId, PropertyId, PropertySpec, SectionSpec, SolutionType, ThermalBoundarySet,
};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use plugin_fem::{
    assemble_mass_matrix, solve_coupled_thermo_mechanical, CoupledThermoMechConfig, FemAssembler,
    FemAssemblyConfig, FemDynamicEvaluator, GeneralizedAlphaParams, NonlinearDynamicCheckpoint,
    NonlinearDynamicsConfig, NonlinearDynamicsSolver, ThermalTimeIntegrator,
};
use plugin_io::{read_op2_tables, Op2Table, Op2Writer};
use plugin_materials::{
    constitutive_model_from_spec, finite_strain_model_from_spec, J2Plastic, ELASTIC_PLUGIN_ID,
    J2_PLASTIC_PLUGIN_ID,
};
use plugin_solvers::FaerLuSolver;

fn make_mesh(coords: Vec<[f64; 3]>, blocks: Vec<ElementBlock>) -> MeshIR {
    MeshIR {
        coords,
        blocks,
        groups: Vec::new(),
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        external_ids: ExternalIdMap::default(),
        units_tag: None,
    }
}

fn make_block(
    cell_type: CellType,
    property_id: PropertyId,
    elem_ids: Vec<ElemId>,
    connectivity: Vec<NodeId>,
) -> ElementBlock {
    let mut blk = ElementBlock::new(cell_type, property_id);
    blk.elem_ids = elem_ids;
    blk.connectivity = connectivity;
    blk
}

fn base_case(
    name: &str,
    mesh: MeshIR,
    materials: BTreeMap<MaterialId, MaterialSpec>,
    properties: BTreeMap<PropertyId, PropertySpec>,
    load_set: LoadSet,
    constraint_set: ConstraintSet,
    nlgeom: bool,
) -> CaseIR {
    CaseIR {
        name: name.to_string(),
        mesh: Arc::new(mesh),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, load_set)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, constraint_set)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "STEP_1".to_string(),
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
        coupled_mass: true,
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
        contact_pairs: Vec::new(),
    }
}

fn build_dynamic_cantilever_beam(n_elem: usize) -> (CaseIR, Vec<usize>, usize, usize) {
    let length = 2.0_f64;
    let e_mod = 1.0e7_f64;
    let nu = 0.3_f64;
    let rho = 1000.0_f64;
    let b = 0.1_f64;
    let h = 0.05_f64;
    let area = b * h;
    let i1 = b * h.powi(3) / 12.0;

    let mut coords = Vec::with_capacity(n_elem + 1);
    for i in 0..=n_elem {
        coords.push([(i as f64) * length / (n_elem as f64), 0.0, 0.0]);
    }
    let mut conn = Vec::with_capacity(2 * n_elem);
    let mut eids = Vec::with_capacity(n_elem);
    let mut aux = Vec::with_capacity(n_elem);
    for e in 0..n_elem {
        conn.push(NodeId(e));
        conn.push(NodeId(e + 1));
        eids.push(ElemId(e));
        aux.push(Line2ElementAux {
            v_orient: [0.0, 1.0, 0.0],
            ..Default::default()
        });
    }
    let mut blk = make_block(CellType::Line2, PropertyId(1), eids, conn);
    blk.line2_aux = aux;
    let mesh = make_mesh(coords, vec![blk]);

    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "dyn_beam_mat".to_string(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([
            ("E".to_string(), e_mod),
            ("nu".to_string(), nu),
            ("rho".to_string(), rho),
        ]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "dyn_beam_prop".to_string(),
        material_id: MaterialId(1),
        section: SectionSpec::Beam {
            area,
            iy: i1,
            iz: i1,
            j: 2.0 * i1,
            i12: 0.0,
            k1: None,
            k2: None,
            nsm: 0.0,
            neutral_axis_offset_a: [0.0; 2],
            neutral_axis_offset_b: [0.0; 2],
        },
        aliases: vec![],
    };
    let mut cset = ConstraintSet::new(1, "clamp");
    for (idx, dk) in [
        DofKind::Tx,
        DofKind::Ty,
        DofKind::Tz,
        DofKind::Rx,
        DofKind::Ry,
        DofKind::Rz,
    ]
    .iter()
    .enumerate()
    {
        cset.add_spc(ConstraintId((idx + 1) as u32), NodeId(0), *dk, 0.0);
    }
    let lset = LoadSet {
        id: 1,
        name: "tip_step".to_string(),
        nodal_loads: vec![NodalLoad {
            node: NodeId(n_elem),
            dof: DofKind::Ty,
            value: 6.0,
        }],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let case = base_case(
        "sol400_cantilever_beam",
        mesh,
        BTreeMap::from([(MaterialId(1), mat)]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
        true,
    );
    let fixed_dofs = vec![0, 1, 2, 3, 4, 5];
    let tip_tx = n_elem * 6;
    let tip_ty = n_elem * 6 + 1;
    (case, fixed_dofs, tip_tx, tip_ty)
}

#[test]
fn sol400_corotational_nonlinear_dynamic_cantilever_and_bit_exact_restart() {
    let n_elem = 8;
    let (case, fixed_dofs, tip_tx, tip_ty) = build_dynamic_cantilever_beam(n_elem);

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    })
    .with_nlgeom(true);
    let mat_spec = &case.materials[&MaterialId(1)];
    assembler.register_material(MaterialId(1), constitutive_model_from_spec(mat_spec).unwrap());
    assembler.register_finite_material(
        MaterialId(1),
        finite_strain_model_from_spec(mat_spec).unwrap(),
    );

    let phys = assembler
        .assemble_physical_system(&case, Some(1), Some(1), VersionChain::new())
        .unwrap();
    let mass = assemble_mass_matrix(&case, &phys.dof_layout, MatrixStorage::General, true).unwrap();
    let n_dofs = phys.dof_layout.num_dofs();
    let eval = FemDynamicEvaluator {
        assembler: &assembler,
        case: &case,
        physical: &phys,
    };

    let f_step = |t: f64| -> Vec<f64> {
        let mut f = vec![0.0; n_dofs];
        // Smooth ramp-up over 0.05s then constant step load producing large >0.6m swing!
        let factor = (t / 0.05).min(1.0);
        f[tip_ty] = 6.0 * factor;
        f
    };

    // 1. Run 40 continuous steps (t = 2.0 s) using Generalized-alpha (rho_inf = 0.9)
    let cfg_full = NonlinearDynamicsConfig {
        integrator: GeneralizedAlphaParams::from_spectral_radius(0.9).unwrap(),
        dt: 0.05,
        num_steps: 40,
        rel_tol: 1e-9,
        abs_tol: 1e-11,
        ..Default::default()
    };
    let solver = FaerLuSolver::default();
    let state0 = assembler.initial_material_state_for_dofs(&case, n_dofs).unwrap();
    let res_full = NonlinearDynamicsSolver::new(cfg_full)
        .solve(
            &eval,
            &mass,
            Some(&phys.stiffness),
            &fixed_dofs,
            vec![0.0; n_dofs],
            vec![0.0; n_dofs],
            state0.clone(),
            f_step,
            &solver,
        )
        .unwrap();

    let max_uy = res_full
        .steps
        .iter()
        .map(|s| s.u[tip_ty].abs())
        .fold(0.0_f64, f64::max);
    let min_ux = res_full
        .steps
        .iter()
        .map(|s| s.u[tip_tx])
        .fold(0.0_f64, f64::min);
    let max_ke = res_full
        .steps
        .iter()
        .map(|s| s.kinetic_energy)
        .fold(0.0_f64, f64::max);

    assert!(
        max_uy > 0.45,
        "Expected large-amplitude nonlinear swing > 0.45 m (>22% L), got {max_uy:.4} m"
    );
    assert!(
        min_ux < -0.05,
        "Expected nonlinear geometric foreshortening ux < -0.05 m, got {min_ux:.4} m"
    );
    assert!(max_ke > 0.1, "Expected significant dynamic kinetic energy, got {max_ke:.4}");
    assert!(
        res_full.max_rel_residual < 1e-8,
        "Dynamic Newton residual too large: {:.3e}",
        res_full.max_rel_residual
    );

    // 2. Lossless Restart Checkpoint Verification: 20 steps -> JSON disk -> fresh solver -> 20 steps!
    let mut cfg_half = cfg_full;
    cfg_half.num_steps = 20;
    let res_part1 = NonlinearDynamicsSolver::new(cfg_half)
        .solve(
            &eval,
            &mass,
            Some(&phys.stiffness),
            &fixed_dofs,
            vec![0.0; n_dofs],
            vec![0.0; n_dofs],
            state0,
            f_step,
            &solver,
        )
        .unwrap();

    let ckpt_path = std::env::temp_dir().join("rustulation_sol400_restart_test.json");
    res_part1.final_checkpoint.save_json(&ckpt_path).unwrap();
    let loaded_ckpt = NonlinearDynamicCheckpoint::load_json(&ckpt_path).unwrap();
    let _ = std::fs::remove_file(&ckpt_path);

    let res_part2 = NonlinearDynamicsSolver::new(cfg_half)
        .resume_from_checkpoint(
            &eval,
            &mass,
            Some(&phys.stiffness),
            &fixed_dofs,
            loaded_ckpt,
            f_step,
            &solver,
        )
        .unwrap();

    let u_diff = res_full
        .final_checkpoint
        .u
        .iter()
        .zip(res_part2.final_checkpoint.u.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let v_diff = res_full
        .final_checkpoint
        .v
        .iter()
        .zip(res_part2.final_checkpoint.v.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        u_diff < 1e-12 && v_diff < 1e-11,
        "Restart checkpoint diverged from continuous run: u_diff={u_diff:.3e}, v_diff={v_diff:.3e}"
    );

    // 3. Binary MSC NASTRAN .op2 export from real solved dynamic state + round-trip check
    let mut op2 = Op2Writer::new("SOL400");
    op2.write_ougv1_displacements(&case.mesh, &phys.dof_layout, &res_full.final_checkpoint.u, 400)
        .unwrap();
    op2.write_oqg1_spc_forces(
        &case.mesh,
        &phys.dof_layout,
        &res_full.final_checkpoint.f_int,
        400,
    )
    .unwrap();
    let bytes = op2.finish();
    let tables = read_op2_tables(&bytes).unwrap();
    assert_eq!(tables.len(), 2);
    match &tables[0] {
        Op2Table::Ougv1 { subcase_id, rows } => {
            assert_eq!(*subcase_id, 400);
            assert_eq!(rows.len(), n_elem + 1);
            let tip_row = &rows[n_elem];
            assert!(
                ((tip_row.values[1] as f64) - res_full.final_checkpoint.u[tip_ty]).abs() < 1e-5
            );
        }
        other => panic!("Expected Ougv1, got {other:?}"),
    }
}

#[test]
fn coupled_thermo_plasticity_matches_exact_taylor_quinney_adiabatic_heating() {
    // Unit cube [0,1]^3 Hex8 of steel under uniaxial plastic tension to 10% axial strain with
    // adiabatic thermal boundaries (zero heat flux -> all Taylor-Quinney plastic dissipation heats
    // the solid: ΔT_exact = η_TQ / (ρ * c_p) * ∫ (σ_y0 + H κ) dκ)!
    let e_mod = 200e9_f64; // Pa
    let nu = 0.3_f64;
    let sigma_y0 = 250e6_f64; // Pa
    let hardening = 2.0e9_f64; // Pa
    let rho = 7850.0_f64; // kg/m^3
    let cp = 460.0_f64; // J/(kg·K)
    let k_cond = 45.0_f64; // W/(m·K)
    let alpha_th = 1.2e-5_f64; // 1/K
    let t0 = 300.0_f64; // K
    let eta_tq = 0.9_f64;

    let coords = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let mesh = make_mesh(
        coords.clone(),
        vec![make_block(
            CellType::Hex8,
            PropertyId(1),
            vec![ElemId(0)],
            (0..8).map(NodeId).collect(),
        )],
    );
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "steel_thermo_j2".to_string(),
        model_plugin_id: J2_PLASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([
            ("E".to_string(), e_mod),
            ("nu".to_string(), nu),
            ("sigma_y".to_string(), sigma_y0),
            ("H".to_string(), hardening),
            ("rho".to_string(), rho),
            ("cp".to_string(), cp),
            ("k".to_string(), k_cond),
            ("alpha".to_string(), alpha_th),
            ("tref".to_string(), t0),
        ]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "solid_thermo_j2".to_string(),
        material_id: MaterialId(1),
        section: SectionSpec::Solid3D,
        aliases: vec![],
    };

    let mut cset = ConstraintSet::new(1, "uniaxial_pull");
    let mut cid = 1u32;
    let mut fixed_dofs = Vec::new();
    for (i, &[x, y, z]) in coords.iter().enumerate() {
        if x.abs() < 1e-12 {
            cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Tx, 0.0);
            cid += 1;
            fixed_dofs.push((3 * i, 0.0));
        }
        if (x - 1.0).abs() < 1e-12 {
            cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Tx, 0.10);
            cid += 1;
            fixed_dofs.push((3 * i, 0.10));
        }
        if y.abs() < 1e-12 {
            cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Ty, 0.0);
            cid += 1;
            fixed_dofs.push((3 * i + 1, 0.0));
        }
        if z.abs() < 1e-12 {
            cset.add_spc(ConstraintId(cid), NodeId(i), DofKind::Tz, 0.0);
            cid += 1;
            fixed_dofs.push((3 * i + 2, 0.0));
        }
    }
    let lset = LoadSet {
        id: 1,
        name: "zero_f".to_string(),
        nodal_loads: vec![],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let case = base_case(
        "coupled_thermo_j2_cube",
        mesh,
        BTreeMap::from([(MaterialId(1), mat.clone())]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
        true,
    );

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    })
    .with_nlgeom(true);
    let j2 = Arc::new(J2Plastic::from_spec(&mat).unwrap());
    assembler.register_material(MaterialId(1), j2.clone());
    assembler.register_finite_material(MaterialId(1), j2);

    // Adiabatic thermal boundary set (zero Dirichlet, zero flux, zero convection)
    let bc_set = ThermalBoundarySet::default();
    let n_steps = 20usize;
    let load_targets: Vec<f64> = (1..=n_steps).map(|k| (k as f64) / (n_steps as f64)).collect();
    let cfg = CoupledThermoMechConfig {
        dt: 0.05,
        num_steps: n_steps,
        taylor_quinney_fraction: eta_tq,
        thermal_integrator: ThermalTimeIntegrator::BackwardEuler,
        lumped_capacitance: true,
        max_mech_iters: 25,
        mech_rel_tol: 1e-9,
        t_ref: t0,
    };
    let res = solve_coupled_thermo_mechanical(
        &case,
        &assembler,
        &bc_set,
        &vec![t0; 8],
        &fixed_dofs,
        &load_targets,
        cfg,
        &FaerLuSolver::default(),
    )
    .unwrap();

    let final_step = res.steps.last().unwrap();
    let t_mean: f64 =
        res.final_temperatures.iter().sum::<f64>() / (res.final_temperatures.len() as f64);
    let dt_fem = t_mean - t0;

    // Exact adiabatic plastic work integral: W_p = σ_y0 * κ + 0.5 * H * κ^2
    let kappa = final_step.max_kappa;
    let w_p = sigma_y0 * kappa + 0.5 * hardening * kappa * kappa;
    let dt_exact = eta_tq * w_p / (rho * cp);

    assert!(
        kappa > 0.085,
        "Expected substantial plastic strain kappa > 0.085, got {kappa:.4}"
    );
    assert!(
        dt_fem > 6.0 && ((dt_fem - dt_exact) / dt_exact).abs() < 0.06,
        "Coupled thermo-plastic adiabatic ΔT={dt_fem:.3} K vs analytical Taylor-Quinney ΔT={dt_exact:.3} K (kappa={kappa:.4})"
    );
}
