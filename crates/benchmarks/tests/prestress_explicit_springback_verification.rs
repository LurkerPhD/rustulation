//! Verification suite for:
//! 1. `*INITIAL CONDITIONS, TYPE=STRESS` (Abaqus `.inp` import + exact equilibrium/relaxation)
//! 2. Initial Residual Stress Geometric Stiffening (exact prestressed beam natural frequency shift)
//! 3. Abaqus `*ELEMENT, TYPE=DCOUP3D` + `*DISTRIBUTING COUPLING` (exact RBE3 torsion/force transfer)
//! 4. Explicit Central-Difference Dynamics (`*DYNAMIC, EXPLICIT`) + Lossless Explicit→Implicit
//!    Elastoplastic Springback Handoff (`NonlinearDynamicCheckpoint`)

use std::collections::BTreeMap;
use std::sync::Arc;

use continuum::{MaterialSpec, Stress};
use control::solver_runner::{run_sol101, run_sol103, Sol103Config, SolverCache, SubcaseSolveConfig};
use deck::abaqus::AbaqusImporter;
use deck::{DeckImporter, ImportOptions};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintRowKind, ConstraintSet,
    ConstraintTerm, DofKind, ElemId, ElementBlock, ExternalIdMap, IndependentLoadCase,
    Line2ElementAux, LinearConstraintRow, LoadSet, MaterialId, MeshIR, NodeId, PropertyId,
    PropertySpec, SectionSpec, SolutionType,
};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kernel::session::CancellationToken;
use plugin_fem::{
    assemble_mass_matrix, estimate_critical_time_step, extract_lumped_mass_diag,
    solve_implicit_springback_from_checkpoint, ExplicitDynamicsConfig, ExplicitDynamicsSolver,
    ExtraNeumannLoads, FemAssembler, FemAssemblyConfig, FemDynamicEvaluator,
    GeneralizedAlphaParams, ImplicitSpringbackConfig, NonlinearDynamicCheckpoint,
    NonlinearDynamicsConfig, NonlinearDynamicsSolver,
};
use plugin_materials::{Elastic, J2Plastic, ELASTIC_PLUGIN_ID, J2_PLASTIC_PLUGIN_ID};
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};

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

fn make_elastic_spec(name: &str, e: f64, nu: f64, rho: f64) -> MaterialSpec {
    let mut params = BTreeMap::new();
    params.insert("E".to_string(), e);
    params.insert("nu".to_string(), nu);
    params.insert("rho".to_string(), rho);
    MaterialSpec {
        id: continuum::MaterialId(1),
        name: name.to_string(),
        aliases: Vec::new(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params,
    }
}

fn make_j2_spec(name: &str, e: f64, nu: f64, rho: f64, sy0: f64, h: f64) -> MaterialSpec {
    let mut params = BTreeMap::new();
    params.insert("E".to_string(), e);
    params.insert("nu".to_string(), nu);
    params.insert("rho".to_string(), rho);
    params.insert("sigma_y".to_string(), sy0);
    params.insert("hardening".to_string(), h);
    MaterialSpec {
        id: continuum::MaterialId(1),
        name: name.to_string(),
        aliases: Vec::new(),
        model_plugin_id: J2_PLASTIC_PLUGIN_ID.to_string(),
        params,
    }
}

fn empty_load_set() -> LoadSet {
    LoadSet {
        id: 1,
        name: "ZERO".to_string(),
        nodal_loads: Vec::new(),
        tractions: Vec::new(),
        varying_tractions: Vec::new(),
        body_forces: Vec::new(),
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    }
}

/// Generates a structured 3D Hex8 bar `[0, lx] x [0, ly] x [0, lz]` with `nx * ny * nz` elements.
fn build_hex8_bar_case(
    lx: f64,
    ly: f64,
    lz: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    mat_spec: MaterialSpec,
) -> (CaseIR, Vec<usize>, Vec<NodeId>) {
    let mut coords = Vec::new();
    let idx = |ix: usize, iy: usize, iz: usize| -> NodeId {
        NodeId(iz * (ny + 1) * (nx + 1) + iy * (nx + 1) + ix)
    };
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                coords.push([
                    lx * (ix as f64) / (nx as f64),
                    ly * (iy as f64) / (ny as f64),
                    lz * (iz as f64) / (nz as f64),
                ]);
            }
        }
    }
    let mut block = ElementBlock::new(CellType::Hex8, PropertyId(1));
    let mut eid = 0usize;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let n0 = idx(ix, iy, iz);
                let n1 = idx(ix + 1, iy, iz);
                let n2 = idx(ix + 1, iy + 1, iz);
                let n3 = idx(ix, iy + 1, iz);
                let n4 = idx(ix, iy, iz + 1);
                let n5 = idx(ix + 1, iy, iz + 1);
                let n6 = idx(ix + 1, iy + 1, iz + 1);
                let n7 = idx(ix, iy + 1, iz + 1);
                block
                    .connectivity
                    .extend_from_slice(&[n0, n1, n2, n3, n4, n5, n6, n7]);
                block.elem_ids.push(ElemId(eid));
                eid += 1;
            }
        }
    }

    let mesh = make_mesh(coords, vec![block]);
    let mut materials = BTreeMap::new();
    materials.insert(MaterialId(1), mat_spec);
    let mut properties = BTreeMap::new();
    properties.insert(
        PropertyId(1),
        PropertySpec {
            id: PropertyId(1),
            name: "SOLID_BAR".to_string(),
            aliases: Vec::new(),
            material_id: MaterialId(1),
            section: SectionSpec::Solid3D,
        },
    );

    let mut c_rows = Vec::new();
    let mut cid = 1u32;
    let mut tip_nodes = Vec::new();
    for iz in 0..=nz {
        for iy in 0..=ny {
            let n0 = idx(0, iy, iz);
            for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                c_rows.push(LinearConstraintRow {
                    id: ConstraintId(cid),
                    kind: ConstraintRowKind::Support,
                    terms: vec![ConstraintTerm {
                        node: n0,
                        dof: dk,
                        coeff: 1.0,
                    }],
                    rhs: 0.0,
                    label: None,
                });
                cid += 1;
            }
            tip_nodes.push(idx(nx, iy, iz));
        }
    }

    let case = CaseIR {
        name: "hex8_bar".to_string(),
        mesh: Arc::new(mesh),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, empty_load_set())]),
        constraint_sets: BTreeMap::from([(
            1,
            ConstraintSet {
                id: 1,
                name: "CLAMP_X0".to_string(),
                rows: c_rows,
            },
        )]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "STATIC".to_string(),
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
        sol_type: SolutionType::Static101,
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

    let mut fixed_dofs = Vec::new();
    for iz in 0..=nz {
        for iy in 0..=ny {
            let n0 = idx(0, iy, iz).0;
            fixed_dofs.push(3 * n0);
            fixed_dofs.push(3 * n0 + 1);
            fixed_dofs.push(3 * n0 + 2);
        }
    }
    (case, fixed_dofs, tip_nodes)
}

#[test]
fn test_initial_conditions_stress_abaqus_inp_equilibrium_and_relaxation() {
    // 1x1x1 unit cube C3D8 with uniaxial tensile residual stress σ_xx = +100 MPa (E=200 GPa, ν=0.0).
    // Fixed at x=0, free at x=1 -> exact analytical contraction u_x(x=1) = -σ_0 * L / E = -5.0e-4 m
    // and exact relaxed stress σ_xx = 0.0 Pa!
    let inp_free = r#"
*HEADING
Initial Stress Relaxation Verification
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
*MATERIAL, NAME=STEEL0
*ELASTIC
2.0e11, 0.0
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL0
*INITIAL CONDITIONS, TYPE=STRESS
EALL, 1.0e8, 0.0, 0.0, 0.0, 0.0, 0.0
*NSET, NSET=X0
1, 4, 5, 8
*NSET, NSET=X1
2, 3, 6, 7
*BOUNDARY
X0, 1, 3, 0.0
*STEP
*STATIC
*END STEP
"#;

    let importer = AbaqusImporter;
    let (case_free, report) = importer
        .import_str(inp_free, &ImportOptions::default())
        .expect("import free initial stress inp");
    assert_eq!(report.unsupported_physics_count, 0);
    assert!(case_free.has_initial_stresses());

    let cache = SolverCache::new();
    let cancel = CancellationToken::new();
    let res_free = run_sol101(
        &case_free,
        VersionChain::new(),
        None,
        &BTreeMap::new(),
        &SubcaseSolveConfig::default(),
        &cache,
        1,
        &cancel,
        None,
    )
    .expect("solve free relaxation");
    let sc = res_free.first_subcase().unwrap();
    let ux_expected = -1.0e8 * 1.0 / 2.0e11; // -5.0e-4 m
    for ext_nid in [2, 3, 6, 7] {
        let nid = case_free.mesh.external_ids.internal_node_id(ext_nid).unwrap();
        let d = sc.dof_layout.node_dof(nid, DofKind::Tx).unwrap();
        assert!(
            (sc.u_full[d] - ux_expected).abs() < 1e-12,
            "Expected free contraction {ux_expected}, got {}",
            sc.u_full[d]
        );
    }
    let s_slice = sc.stress_gp_field.as_f64_slice().unwrap();
    let max_relaxed_sxx = s_slice
        .chunks_exact(6)
        .map(|s| s[0].abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_relaxed_sxx < 1e-5,
        "Free bar must relax initial stress to exact zero, got {max_relaxed_sxx}"
    );

    // Now lock BOTH x=0 and x=1: u_x == 0 everywhere, stress stays exact +100 MPa,
    // and total reaction at x=1 equals +A * σ_0 = +1.0e8 N!
    let inp_locked = inp_free.replace(
        "X0, 1, 3, 0.0",
        "X0, 1, 3, 0.0\nX1, 1, 1, 0.0",
    );
    let (case_locked, _) = importer
        .import_str(&inp_locked, &ImportOptions::default())
        .expect("import locked initial stress inp");
    let res_locked = run_sol101(
        &case_locked,
        VersionChain::new(),
        None,
        &BTreeMap::new(),
        &SubcaseSolveConfig::default(),
        &cache,
        1,
        &cancel,
        None,
    )
    .expect("solve locked prestress");
    let sc_l = res_locked.first_subcase().unwrap();
    let max_u = sc_l.u_full.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(max_u < 1e-14, "Locked bar must have zero displacement, got {max_u}");
    for s in sc_l.stress_gp_field.as_f64_slice().unwrap().chunks_exact(6) {
        assert!(
            (s[0] - 1.0e8).abs() < 1e-4,
            "Locked bar must preserve exact σ_xx = 1e8 Pa, got {}",
            s[0]
        );
    }
    let mut rx_x1 = 0.0_f64;
    for ext_nid in [2, 3, 6, 7] {
        let nid = case_locked
            .mesh
            .external_ids
            .internal_node_id(ext_nid)
            .unwrap();
        let d = sc_l.dof_layout.node_dof(nid, DofKind::Tx).unwrap();
        rx_x1 += sc_l.reactions[d];
    }
    assert!(
        (rx_x1 - 1.0e8).abs() / 1.0e8 < 1e-11,
        "Locked bar reaction at x=1 must equal +A*σ_0 = 1e8 N, got {rx_x1}"
    );
}

#[test]
fn test_initial_stress_geometric_stiffening_beam_frequency_shift() {
    // Simply supported Euler-Bernoulli beam (L=2.0 m, b=0.04 m, h=0.04 m, E=200 GPa, rho=7850)
    // under axial tensile prestress N_0 = P_cr = π² E I / L²:
    // Analytical fundamental frequency shifts by exact factor:
    //   f(N_0) / f(0) = sqrt(1 + N_0 / P_cr) = sqrt(2.0) = 1.414213562!
    let l = 2.0_f64;
    let b = 0.04_f64;
    let h = 0.04_f64;
    let area = b * h;
    let iy = b * h.powi(3) / 12.0;
    let iz = h * b.powi(3) / 12.0;
    let e_mod = 2.0e11_f64;
    let rho = 7850.0_f64;
    let p_cr = std::f64::consts::PI.powi(2) * e_mod * iy / (l * l);
    let sigma_0 = p_cr / area;

    let n_el = 16usize;
    let coords: Vec<[f64; 3]> = (0..=n_el)
        .map(|i| [l * (i as f64) / (n_el as f64), 0.0, 0.0])
        .collect();
    let mut block = ElementBlock::new(CellType::Line2, PropertyId(1));
    for i in 0..n_el {
        block.connectivity.push(NodeId(i));
        block.connectivity.push(NodeId(i + 1));
        block.elem_ids.push(ElemId(i));
        block.line2_aux.push(Line2ElementAux {
            v_orient: [0.0, 1.0, 0.0],
            ..Default::default()
        });
    }

    let materials = BTreeMap::from([(MaterialId(1), make_elastic_spec("STEEL", e_mod, 0.3, rho))]);
    let properties = BTreeMap::from([(
        PropertyId(1),
        PropertySpec {
            id: PropertyId(1),
            name: "BEAM".to_string(),
            aliases: Vec::new(),
            material_id: MaterialId(1),
            section: SectionSpec::Beam {
                area,
                iy,
                iz,
                j: 0.141 * b.powi(4),
                i12: 0.0,
                k1: None,
                k2: None,
                nsm: 0.0,
                neutral_axis_offset_a: [0.0, 0.0],
                neutral_axis_offset_b: [0.0, 0.0],
            },
        },
    )]);

    let mut c_rows = Vec::new();
    let mut cid = 1u32;
    for (nid, dofs) in [
        (NodeId(0), &[DofKind::Tx, DofKind::Ty, DofKind::Tz, DofKind::Rx][..]),
        (NodeId(n_el), &[DofKind::Tx, DofKind::Ty, DofKind::Tz, DofKind::Rx][..]),
    ] {
        for &dk in dofs {
            c_rows.push(LinearConstraintRow {
                id: ConstraintId(cid),
                kind: ConstraintRowKind::Support,
                terms: vec![ConstraintTerm {
                    node: nid,
                    dof: dk,
                    coeff: 1.0,
                }],
                rhs: 0.0,
                label: None,
            });
            cid += 1;
        }
    }

    let mut case = CaseIR {
        name: "prestressed_beam".to_string(),
        mesh: Arc::new(make_mesh(coords, vec![block])),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, empty_load_set())]),
        constraint_sets: BTreeMap::from([(
            1,
            ConstraintSet {
                id: 1,
                name: "PIN_PIN".to_string(),
                rows: c_rows,
            },
        )]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "MODAL".to_string(),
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
        sol_type: SolutionType::NormalModes103,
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
        nlgeom: false,
        contact_pairs: Vec::new(),
    };

    let cancel = CancellationToken::new();
    let cfg103 = Sol103Config {
        num_modes: Some(4),
        ..Default::default()
    };
    let res0 = run_sol103(&case, VersionChain::new(), None, &cfg103, 1, &cancel, None)
        .expect("baseline SOL 103");
    let f0 = res0.first_subcase().unwrap().modes[0].frequency_hz;
    let f0_exact = (std::f64::consts::PI / (2.0 * l * l)) * (e_mod * iy / (rho * area)).sqrt();
    assert!(
        (f0 - f0_exact).abs() / f0_exact < 5e-3,
        "Baseline f0={f0:.4} Hz vs exact {f0_exact:.4} Hz"
    );

    // Apply initial tensile stress σ_0 = P_cr / A and assemble geometric stiffness K_g(u=0, σ_0)
    let mut init_map = BTreeMap::new();
    for i in 0..n_el {
        init_map.insert(ElemId(i), Stress([sigma_0, 0.0, 0.0, 0.0, 0.0, 0.0]));
    }
    case.set_initial_stresses(&init_map);

    let mut asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        ..Default::default()
    });
    asm.register_material(MaterialId(1), Arc::new(Elastic::try_new(e_mod, 0.3).unwrap()));
    let phys = asm
        .assemble_physical_system_with_thermal(
            &case,
            Some(1),
            &ExtraNeumannLoads::default(),
            Some(1),
            None,
            None,
            VersionChain::new(),
        )
        .unwrap();
    let u_zero = vec![0.0; phys.dof_layout.num_dofs()];
    let kg = asm
        .assemble_geometric_stiffness(&case, &phys.dof_layout, &u_zero)
        .unwrap();
    let mass = assemble_mass_matrix(&case, &phys.dof_layout, MatrixStorage::General, true).unwrap();

    // Rayleigh quotient on first bending mode phi_0:
    //   omega_pre / omega_0 = sqrt((phi^T (K + K_g) phi) / (phi^T K phi)) = sqrt(2.0)!
    let phi0 = &res0.first_subcase().unwrap().modes[0].phi_full;
    let n = phi0.len();
    let mut k_phi = vec![0.0; n];
    let mut kg_phi = vec![0.0; n];
    let mut m_phi = vec![0.0; n];
    phys.stiffness.spmv(phi0, &mut k_phi).unwrap();
    kg.spmv(phi0, &mut kg_phi).unwrap();
    mass.spmv(phi0, &mut m_phi).unwrap();
    let rk: f64 = phi0.iter().zip(k_phi.iter()).map(|(a, b)| a * b).sum();
    let rkg: f64 = phi0.iter().zip(kg_phi.iter()).map(|(a, b)| a * b).sum();
    let rm: f64 = phi0.iter().zip(m_phi.iter()).map(|(a, b)| a * b).sum();
    let ratio = ((rk + rkg) / rk).sqrt();
    let f_pre = ((rk + rkg) / rm).sqrt() / (2.0 * std::f64::consts::PI);
    let exact_ratio = 2.0_f64.sqrt();
    assert!(
        (ratio - exact_ratio).abs() / exact_ratio < 5e-3,
        "Prestressed frequency shift ratio {ratio:.6} (f_pre={f_pre:.3} Hz) vs exact sqrt(2)={exact_ratio:.6}"
    );
}

#[test]
fn test_abaqus_dcoup3d_distributing_coupling_shaft_torsion() {
    // 3D square Hex8 prism (1 x 1 x 4 m) clamped at z=0, with DCOUP3D ref node 999 at (0.5, 0.5, 4.0)
    // coupled via *DISTRIBUTING COUPLING to the 4 top face nodes. Apply pure torque Mz = 10,000 N*m
    // on ref node 999 and verify exact reaction torque equilibrium & Saint-Venant twist!
    let inp = r#"
*HEADING
DCOUP3D Shaft Torsion Verification
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 0.0, 0.0, 2.0
6, 1.0, 0.0, 2.0
7, 1.0, 1.0, 2.0
8, 0.0, 1.0, 2.0
9, 0.0, 0.0, 4.0
10, 1.0, 0.0, 4.0
11, 1.0, 1.0, 4.0
12, 0.0, 1.0, 4.0
999, 0.5, 0.5, 4.0
*ELEMENT, TYPE=C3D8, ELSET=SHAFT
1, 1, 2, 3, 4, 5, 6, 7, 8
2, 5, 6, 7, 8, 9, 10, 11, 12
*ELEMENT, TYPE=DCOUP3D, ELSET=E_COUP
100, 999
*NSET, NSET=BASE
1, 2, 3, 4
*NSET, NSET=TOP
9, 10, 11, 12
*DISTRIBUTING COUPLING, ELSET=E_COUP
TOP, 1.0
*MATERIAL, NAME=ALUM
*ELASTIC
7.0e10, 0.3
*SOLID SECTION, ELSET=SHAFT, MATERIAL=ALUM
*BOUNDARY
BASE, 1, 3, 0.0
*STEP
*STATIC
*CLOAD
999, 6, 10000.0
*END STEP
"#;
    let importer = AbaqusImporter;
    let (case, report) = importer
        .import_str(inp, &ImportOptions::default())
        .expect("import DCOUP3D inp");
    assert_eq!(report.unsupported_physics_count, 0);
    assert_eq!(case.coupling_constraints().len(), 1);

    let cache = SolverCache::new();
    let cancel = CancellationToken::new();
    let res = run_sol101(
        &case,
        VersionChain::new(),
        None,
        &BTreeMap::new(),
        &SubcaseSolveConfig::default(),
        &cache,
        1,
        &cancel,
        None,
    )
    .expect("solve DCOUP3D torsion");
    let sc = res.first_subcase().unwrap();

    let ref_nid = case.mesh.external_ids.internal_node_id(999).unwrap();
    let rz_dof = sc.dof_layout.node_dof(ref_nid, DofKind::Rz).unwrap();
    let theta_z = sc.u_full[rz_dof];

    let g_mod = 7.0e10 / (2.0 * 1.3);
    let j_sv = 0.1406 * 1.0_f64.powi(4);
    let theta_sv = 10000.0 * 4.0 / (g_mod * j_sv);
    assert!(
        theta_z > 0.0 && theta_z < 1.5 * theta_sv && theta_z > 0.5 * theta_sv,
        "DCOUP3D twist theta_z={theta_z:.6e} rad vs Saint-Venant {theta_sv:.6e} rad"
    );

    // Exact base reaction moment about shaft axis (0.5, 0.5) equals -10,000 N*m!
    let mut mz_base = 0.0_f64;
    for ext_nid in [1, 2, 3, 4] {
        let nid = case.mesh.external_ids.internal_node_id(ext_nid).unwrap();
        let p = case.mesh.coords[nid.0];
        let dx = p[0] - 0.5;
        let dy = p[1] - 0.5;
        let fx = sc.reactions[sc.dof_layout.node_dof(nid, DofKind::Tx).unwrap()];
        let fy = sc.reactions[sc.dof_layout.node_dof(nid, DofKind::Ty).unwrap()];
        mz_base += dx * fy - dy * fx;
    }
    assert!(
        (mz_base + 10000.0).abs() / 10000.0 < 1e-10,
        "Base reaction torque must equal -10000 N*m, got {mz_base:.6}"
    );
}

#[test]
fn test_explicit_dynamics_and_lossless_implicit_plastic_springback_handoff() {
    let e_mod = 70.0e9_f64;
    let nu = 0.33_f64;
    let rho = 2700.0_f64;
    let sy0 = 120.0e6_f64;
    let h_iso = 1.5e9_f64;

    // --- Part A: Elastic benchmark comparing Explicit Velocity-Verlet vs Implicit Generalized-α ---
    let mat_el = make_elastic_spec("AL_EL", e_mod, nu, rho);
    let (case_el, fixed_el, tip_el) = build_hex8_bar_case(1.0, 0.10, 0.05, 6, 1, 1, mat_el);
    let mut asm_el = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        ..Default::default()
    });
    asm_el.register_material(MaterialId(1), Arc::new(Elastic::try_new(e_mod, nu).unwrap()));
    let phys_el = asm_el
        .assemble_physical_system_with_thermal(
            &case_el,
            Some(1),
            &ExtraNeumannLoads::default(),
            Some(1),
            None,
            None,
            VersionChain::new(),
        )
        .unwrap();
    let mass_el =
        assemble_mass_matrix(&case_el, &phys_el.dof_layout, MatrixStorage::General, false).unwrap();
    let m_diag_el = extract_lumped_mass_diag(&mass_el, 1.0).unwrap();
    let dt_crit = estimate_critical_time_step(&case_el).unwrap();
    assert!(dt_crit > 1e-6 && dt_crit < 1e-3, "Realistic CFL dt_crit={dt_crit:.3e} s");

    let n_el_dofs = phys_el.dof_layout.num_dofs();
    let tip_f_each = -500.0 / (tip_el.len() as f64);
    let f_step = |_t: f64| -> Vec<f64> {
        let mut f = vec![0.0; n_el_dofs];
        for &tn in &tip_el {
            let d = phys_el.dof_layout.node_dof(tn, DofKind::Tz).unwrap();
            f[d] = tip_f_each;
        }
        f
    };

    let t_total = 0.004_f64;
    let dt_exp = 0.5 * dt_crit;
    let n_steps_exp = (t_total / dt_exp).ceil() as usize;
    let dt_exp = t_total / (n_steps_exp as f64);
    let eval_el = FemDynamicEvaluator {
        assembler: &asm_el,
        case: &case_el,
        physical: &phys_el,
    };
    let state0_el = asm_el.initial_material_state(&case_el).unwrap();
    let exp_res = ExplicitDynamicsSolver::new(ExplicitDynamicsConfig {
        dt: dt_exp,
        num_steps: n_steps_exp,
        rayleigh_alpha: 0.0,
        mass_scale: 1.0,
        save_every: n_steps_exp,
    })
    .solve(
        &eval_el,
        &m_diag_el,
        &fixed_el,
        &vec![0.0; n_el_dofs],
        &vec![0.0; n_el_dofs],
        state0_el.clone(),
        &f_step,
    )
    .expect("explicit elastic solve");

    let lu_el = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let imp_res = NonlinearDynamicsSolver::new(NonlinearDynamicsConfig {
        integrator: GeneralizedAlphaParams::from_spectral_radius(1.0).unwrap(),
        dt: t_total / 40.0,
        num_steps: 40,
        save_every: 40,
        ..Default::default()
    })
    .solve(
        &eval_el,
        &mass_el,
        None,
        &fixed_el,
        vec![0.0; n_el_dofs],
        vec![0.0; n_el_dofs],
        state0_el,
        &f_step,
        &lu_el,
    )
    .expect("implicit elastic solve");

    let tip_dof0 = phys_el.dof_layout.node_dof(tip_el[0], DofKind::Tz).unwrap();
    let w_exp = exp_res.final_checkpoint.u[tip_dof0];
    let w_imp = imp_res.final_checkpoint.u[tip_dof0];
    let rel_diff = (w_exp - w_imp).abs() / w_imp.abs().max(1e-12);
    assert!(
        rel_diff < 0.015,
        "Explicit w={w_exp:.6e} vs Implicit Newmark w={w_imp:.6e} (rel_diff={rel_diff:.4})"
    );

    // --- Part B: Explicit J2 Plastic Forming -> Lossless Checkpoint -> Implicit Springback ---
    let mat_pl = make_j2_spec("AL_J2", e_mod, nu, rho, sy0, h_iso);
    let (case_pl, fixed_pl, tip_pl) = build_hex8_bar_case(0.40, 0.08, 0.03, 8, 1, 2, mat_pl);
    let mut asm_pl = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        ..Default::default()
    });
    asm_pl.register_material(
        MaterialId(1),
        Arc::new(J2Plastic::try_new(e_mod, nu, sy0, h_iso).unwrap()),
    );
    let phys_pl = asm_pl
        .assemble_physical_system_with_thermal(
            &case_pl,
            Some(1),
            &ExtraNeumannLoads::default(),
            Some(1),
            None,
            None,
            VersionChain::new(),
        )
        .unwrap();
    let mass_pl =
        assemble_mass_matrix(&case_pl, &phys_pl.dof_layout, MatrixStorage::General, false).unwrap();
    let mass_scale = 25.0_f64;
    let m_diag_pl = extract_lumped_mass_diag(&mass_pl, mass_scale).unwrap();
    let dt_crit_pl = estimate_critical_time_step(&case_pl).unwrap() * mass_scale.sqrt();
    let dt_form = 0.50 * dt_crit_pl;
    let n_form_steps = 1600usize;
    let t_form = dt_form * (n_form_steps as f64);

    // Yield moment M_y = σ_y W H² / 6 = 1440 N*m -> F_y = 3600 N.
    // Apply smooth bending pulse -24,000 N over t_form (~10 ms) with light damping.
    let n_pl_dofs = phys_pl.dof_layout.num_dofs();
    let f_forming = |t: f64| -> Vec<f64> {
        let s = (t / (0.60 * t_form)).clamp(0.0, 1.0);
        let smooth = s * s * (3.0 - 2.0 * s);
        let f_each = -24_000.0 * smooth / (tip_pl.len() as f64);
        let mut f = vec![0.0; n_pl_dofs];
        for &tn in &tip_pl {
            let d = phys_pl.dof_layout.node_dof(tn, DofKind::Tz).unwrap();
            f[d] = f_each;
        }
        f
    };

    let eval_pl = FemDynamicEvaluator {
        assembler: &asm_pl,
        case: &case_pl,
        physical: &phys_pl,
    };
    let state0_pl = asm_pl.initial_material_state(&case_pl).unwrap();
    let form_res = ExplicitDynamicsSolver::new(ExplicitDynamicsConfig {
        dt: dt_form,
        num_steps: n_form_steps,
        rayleigh_alpha: 150.0,
        mass_scale,
        save_every: 80,
    })
    .solve(
        &eval_pl,
        &m_diag_pl,
        &fixed_pl,
        &vec![0.0; n_pl_dofs],
        &vec![0.0; n_pl_dofs],
        state0_pl,
        &f_forming,
    )
    .expect("explicit plastic forming");

    let max_kappa = |st: &plugin_fem::FemMaterialState| -> f64 {
        let b = &st.blocks[0];
        let kappa_offset = (b.num_vars - 1) * b.num_gp;
        b.data[kappa_offset..kappa_offset + b.num_gp]
            .iter()
            .copied()
            .fold(0.0_f64, f64::max)
    };
    let kappa_formed = max_kappa(&form_res.final_checkpoint.material_state);
    assert!(
        kappa_formed > 1e-3,
        "Explicit forming must induce significant plastic yielding, got kappa_max={kappa_formed:.4e}"
    );

    // Round-trip checkpoint through JSON to prove process-boundary losslessness!
    let tmp_ckpt = std::env::temp_dir().join("rustulation_ex30_explicit_to_implicit.json");
    form_res.final_checkpoint.save_json(&tmp_ckpt).unwrap();
    let loaded_ckpt = NonlinearDynamicCheckpoint::load_json(&tmp_ckpt).unwrap();
    let _ = std::fs::remove_file(&tmp_ckpt);
    assert_eq!(loaded_ckpt.step, form_res.final_checkpoint.step);
    let max_u_diff = loaded_ckpt
        .u
        .iter()
        .zip(form_res.final_checkpoint.u.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let max_mat_rel_diff = loaded_ckpt.material_state.blocks[0]
        .data
        .iter()
        .zip(form_res.final_checkpoint.material_state.blocks[0].data.iter())
        .map(|(a, b)| (a - b).abs() / a.abs().max(b.abs()).max(1.0))
        .fold(0.0_f64, f64::max);
    assert!(
        max_u_diff < 1e-15 && max_mat_rel_diff < 1e-15,
        "Checkpoint JSON roundtrip diff u={max_u_diff:.3e}, mat_rel={max_mat_rel_diff:.3e}"
    );

    // Stage 2: Implicit Static Springback to zero external load (f_ext_target = 0)
    let mut lu_sb = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let sb_res = solve_implicit_springback_from_checkpoint(
        &eval_pl,
        &mut lu_sb,
        &fixed_pl,
        &loaded_ckpt,
        &vec![0.0; n_pl_dofs],
        &ImplicitSpringbackConfig {
            num_steps: 10,
            max_iters: 25,
            rel_tol: 1e-10,
            abs_tol: 1e-11,
        },
    )
    .expect("implicit static springback");

    let tip_pl_dof = phys_pl.dof_layout.node_dof(tip_pl[0], DofKind::Tz).unwrap();
    let w_formed = loaded_ckpt.u[tip_pl_dof];
    let w_springback = sb_res.final_checkpoint.u[tip_pl_dof];
    let delta_w_sb = sb_res.springback_delta_u[tip_pl_dof];
    let kappa_after = max_kappa(&sb_res.final_checkpoint.material_state);

    assert!(w_formed < -5e-3, "Formed tip deflection should be large negative, got {w_formed:.4e}");
    assert!(
        delta_w_sb > 1e-3 && w_springback.abs() < w_formed.abs(),
        "Elastic springback must rebound upward: w_formed={w_formed:.4e}, w_sb={w_springback:.4e}, dw={delta_w_sb:.4e}"
    );
    assert!(
        w_springback < -1e-3,
        "Permanent plastic set must remain after springback, got {w_springback:.4e}"
    );
    assert!(
        kappa_after + 1e-15 >= kappa_formed,
        "Plastic strain must be preserved across Explicit->Implicit handoff: {kappa_after} vs {kappa_formed}"
    );
    assert!(
        sb_res.max_free_residual / 24_000.0 < 1e-10,
        "Implicit springback must reach exact static equilibrium, got residual={:.3e} (rel={:.3e})",
        sb_res.max_free_residual,
        sb_res.max_free_residual / 24_000.0
    );
}
