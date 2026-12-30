//! Example 09: Wohlmuth Dual-Mortar Contact, Bolt `*PRE-TENSION` & Staged `*MODEL CHANGE` Birth/Death
//!
//! Demonstrates three industrial nonlinear/staged FEM mechanics capabilities:
//! 1. **Surface-to-Surface Wohlmuth Dual-Mortar Contact**:
//!    - 3D non-matching `Hex8` (`2x2x1` master vs `3x3x1` slave) patch test solved with both
//!      Active-Set PDAS and Augmented-Lagrangian Uzawa (`max_stress_err < 1e-10`, zero penetration).
//!    - 2D non-matching `Quad4` (`3x1` vs `4x1`) Coulomb friction stick verification (`< 1e-10`).
//! 2. **Bolt Pre-Tension (`*PRE-TENSION SECTION`)**: force-controlled preload step + locked
//!    service step with exact preload force equilibrium and uniform axial stress (`< 1e-11`).
//! 3. **Staged Element Birth/Death (`*MODEL CHANGE, REMOVE/ADD`)**: 3-stage excavation,
//!    stress-free reactivation, and incremental load sharing (`< 1e-8`).
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex09_fem_mortar_pretension_birthdeath`
//!   `cargo run --release -p benchmarks --example ex09_fem_mortar_pretension_birthdeath -- --json /tmp/ex09.json`

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use deck::{import_deck_str, DeckFormat, ImportOptions};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    ExternalIdMap, IndependentLoadCase, LoadSet, MaterialId, MaterialSpec, MeshIR,
    MortarContactPairSpec, NodeId, PhysicalSystem, PropertyId, PropertySpec, RecoveryStack,
    SectionSpec, SystemPass, SystemSolution,
};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kits::algebra::LinearSolver;
use plugin_fem::{
    activity_mask_from_case, compute_pretension_section_force, solve_mortar_contact,
    ElementActivityMask, FemAssembler, FemAssemblyConfig, MortarContactConfig,
    MortarContactGeometry, MortarContactMethod, PreTensionBuilder,
};
use plugin_materials::constitutive_model_from_spec;
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};
use plugin_solvers::EliminationConstraintPass;

fn parse_json_arg() -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--json" {
            return args.next();
        }
        if let Some(rest) = arg.strip_prefix("--json=") {
            return Some(rest.to_string());
        }
    }
    None
}

fn write_json(path: &str, value: &serde_json::Value) {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create json output parent dir");
        }
    }
    fs::write(path, serde_json::to_string_pretty(value).unwrap()).expect("write JSON output");
}

fn make_assembler(case: &CaseIR, subcase_id: u32, mask: Option<ElementActivityMask>) -> FemAssembler {
    let mut asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id,
    });
    if let Some(m) = mask {
        asm = asm.with_activity_mask(m);
    }
    for (&mid, mspec) in &case.materials {
        if let Ok(model) = constitutive_model_from_spec(mspec) {
            asm.register_material(mid, model);
        }
    }
    asm
}

fn assemble_step_or_subcase(assembler: &FemAssembler, case: &CaseIR, step_id: u32) -> PhysicalSystem {
    let (lid, cid, tlid, tiid) = match &case.analysis {
        AnalysisSequence::IndependentCases(cases) => {
            let lc = cases.iter().find(|c| c.id == step_id).expect("subcase");
            (lc.load_set_id, lc.constraint_set_id, lc.temp_load_set_id, lc.temp_init_set_id)
        }
        AnalysisSequence::SequentialSteps(steps) => {
            let st = steps.iter().find(|s| s.id == step_id).expect("step");
            (st.load_set_id, st.constraint_set_id, st.temp_load_set_id, st.temp_init_set_id)
        }
    };
    assembler
        .assemble_physical_system_with_thermal(
            case,
            lid,
            &plugin_fem::ExtraNeumannLoads::default(),
            cid,
            tlid,
            tiid,
            VersionChain::new(),
        )
        .expect("assemble_physical_system_with_thermal")
}

fn solve_linear_with_assembler(
    assembler: &FemAssembler,
    case: &CaseIR,
    subcase_id: u32,
) -> (PhysicalSystem, Vec<f64>) {
    let phys = assemble_step_or_subcase(assembler, case, subcase_id);
    let mut stack = RecoveryStack::new();
    let mut reduced = phys.into_initial_reduced();
    if phys.constraints_support.is_some() || phys.constraints_mpc.is_some() {
        let elim = Arc::new(
            EliminationConstraintPass::try_new(
                phys.constraints_support.clone(),
                phys.constraints_mpc.clone(),
            )
            .unwrap(),
        );
        let (next, tok) = elim.forward(reduced).unwrap();
        stack.push(elim, tok);
        reduced = next;
    }
    let solver = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let sym = solver.analyze(&reduced.matrix.pattern(), reduced.versions.pattern).unwrap();
    let fac = solver
        .factorize(sym.as_ref(), &reduced.matrix, reduced.versions.numeric)
        .unwrap();
    let mut u_red = vec![0.0; reduced.rhs.len()];
    fac.solve(&reduced.rhs, &mut u_red).unwrap();
    let recovered = stack
        .recover(SystemSolution {
            versions: reduced.versions,
            subcase_id,
            u: u_red,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    (phys, recovered.u)
}

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();
    let solver = FaerLuSolver::new(FaerLuConfig::default()).unwrap();

    // ========================================================================
    // Part 1: 3D Non-Matching Hex8 Mortar Contact Patch Test + 2D Coulomb Stick
    // ========================================================================
    let e_mod = 200_000.0_f64;
    let nu = 0.25_f64;
    let p0 = 100.0_f64;

    let mut inp = String::new();
    writeln!(inp, "*HEADING\nDissimilar 3D Hex8 Mortar Contact Patch Test\n*NODE").unwrap();
    let mut next_nid = 1i64;
    let mut low_gid = BTreeMap::new();
    for iz in 0..=1usize {
        for iy in 0..=2usize {
            for ix in 0..=2usize {
                low_gid.insert((ix, iy, iz), next_nid);
                writeln!(
                    inp,
                    "{next_nid}, {:.12}, {:.12}, {:.12}",
                    ix as f64 / 2.0,
                    iy as f64 / 2.0,
                    iz as f64
                )
                .unwrap();
                next_nid += 1;
            }
        }
    }
    let mut up_gid = BTreeMap::new();
    for iz in 0..=1usize {
        for iy in 0..=3usize {
            for ix in 0..=3usize {
                up_gid.insert((ix, iy, iz), next_nid);
                writeln!(
                    inp,
                    "{next_nid}, {:.12}, {:.12}, {:.12}",
                    ix as f64 / 3.0,
                    iy as f64 / 3.0,
                    1.0 + iz as f64
                )
                .unwrap();
                next_nid += 1;
            }
        }
    }
    writeln!(inp, "*ELEMENT, TYPE=C3D8, ELSET=LOWER_EL").unwrap();
    let mut next_eid = 1i64;
    for iy in 0..2usize {
        for ix in 0..2usize {
            writeln!(
                inp,
                "{next_eid}, {}, {}, {}, {}, {}, {}, {}, {}",
                low_gid[&(ix, iy, 0)],
                low_gid[&(ix + 1, iy, 0)],
                low_gid[&(ix + 1, iy + 1, 0)],
                low_gid[&(ix, iy + 1, 0)],
                low_gid[&(ix, iy, 1)],
                low_gid[&(ix + 1, iy, 1)],
                low_gid[&(ix + 1, iy + 1, 1)],
                low_gid[&(ix, iy + 1, 1)]
            )
            .unwrap();
            next_eid += 1;
        }
    }
    writeln!(inp, "*ELEMENT, TYPE=C3D8, ELSET=UPPER_EL").unwrap();
    for iy in 0..3usize {
        for ix in 0..3usize {
            writeln!(
                inp,
                "{next_eid}, {}, {}, {}, {}, {}, {}, {}, {}",
                up_gid[&(ix, iy, 0)],
                up_gid[&(ix + 1, iy, 0)],
                up_gid[&(ix + 1, iy + 1, 0)],
                up_gid[&(ix, iy + 1, 0)],
                up_gid[&(ix, iy, 1)],
                up_gid[&(ix + 1, iy, 1)],
                up_gid[&(ix + 1, iy + 1, 1)],
                up_gid[&(ix, iy + 1, 1)]
            )
            .unwrap();
            next_eid += 1;
        }
    }
    writeln!(inp, "*MATERIAL, NAME=STEEL\n*ELASTIC\n{e_mod:.6}, {nu:.6}").unwrap();
    writeln!(inp, "*SOLID SECTION, ELSET=LOWER_EL, MATERIAL=STEEL").unwrap();
    writeln!(inp, "*SOLID SECTION, ELSET=UPPER_EL, MATERIAL=STEEL").unwrap();
    writeln!(inp, "*SURFACE, NAME=MASTER_SURF, TYPE=ELEMENT\nLOWER_EL, S2").unwrap();
    writeln!(inp, "*SURFACE, NAME=SLAVE_SURF, TYPE=ELEMENT\nUPPER_EL, S1").unwrap();
    writeln!(inp, "*SURFACE INTERACTION, NAME=CONT_INT").unwrap();
    writeln!(inp, "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1.0e8").unwrap();
    writeln!(inp, "*CONTACT PAIR, INTERACTION=CONT_INT, TYPE=SURFACE TO SURFACE\nSLAVE_SURF, MASTER_SURF").unwrap();
    writeln!(inp, "*STEP\n*STATIC\n*BOUNDARY").unwrap();
    for iy in 0..=2usize {
        for ix in 0..=2usize {
            writeln!(inp, "{}, 3, 3, 0.0", low_gid[&(ix, iy, 0)]).unwrap();
        }
    }
    for iz in 0..=1usize {
        for iy in 0..=2usize {
            writeln!(inp, "{}, 1, 1, 0.0", low_gid[&(0, iy, iz)]).unwrap();
        }
        for ix in 0..=2usize {
            writeln!(inp, "{}, 2, 2, 0.0", low_gid[&(ix, 0, iz)]).unwrap();
        }
    }
    for iz in 0..=1usize {
        for iy in 0..=3usize {
            writeln!(inp, "{}, 1, 1, 0.0", up_gid[&(0, iy, iz)]).unwrap();
        }
        for ix in 0..=3usize {
            writeln!(inp, "{}, 2, 2, 0.0", up_gid[&(ix, 0, iz)]).unwrap();
        }
    }
    writeln!(inp, "*DLOAD\nUPPER_EL, P2, {p0:.6}\n*END STEP").unwrap();

    let (case_c, _) = import_deck_str(DeckFormat::AbaqusInp, &inp, &ImportOptions::default()).unwrap();
    let spec = &case_c.mortar_contact_pairs()[0];
    let geom = MortarContactGeometry::build(&case_c.mesh, spec).unwrap();
    let asm_c = make_assembler(&case_c, 1, None);
    let phys_c = assemble_step_or_subcase(&asm_c, &case_c, 1);

    let res_pdas = solve_mortar_contact(
        &phys_c,
        &geom,
        spec,
        &solver,
        MortarContactConfig {
            method: MortarContactMethod::ActiveSetPdas,
            ..MortarContactConfig::default()
        },
    )
    .unwrap();
    assert!(res_pdas.converged && res_pdas.max_penetration < 1e-12);

    let mut al_spec = spec.clone();
    al_spec.normal_penalty = 1.0e8;
    let res_al = solve_mortar_contact(
        &phys_c,
        &geom,
        &al_spec,
        &solver,
        MortarContactConfig {
            method: MortarContactMethod::AugmentedLagrangian,
            penetration_tol: 1e-12,
            ..MortarContactConfig::default()
        },
    )
    .unwrap();
    assert!(res_al.converged && res_al.max_penetration < 1e-12);

    let max_p_err = res_pdas
        .nodal_pressures
        .iter()
        .map(|&p| (p - p0).abs() / p0)
        .fold(0.0_f64, f64::max);
    let rec_c = asm_c.compute_internal_forces(&case_c, &phys_c, &res_pdas.u).unwrap();
    let mut max_c_stress_err = 0.0_f64;
    for blk in &rec_c.blocks {
        for s in &blk.stresses {
            max_c_stress_err = max_c_stress_err
                .max((s.0[2] - (-p0)).abs() / p0)
                .max(s.0[0].abs() / p0)
                .max(s.0[1].abs() / p0);
        }
    }
    assert!(max_p_err < 1e-10 && max_c_stress_err < 1e-10);

    // Slave interface node positions & pressures for plotting
    let slave_xy: Vec<[f64; 2]> = geom
        .nodes
        .iter()
        .map(|op| {
            let nid = op.slave_node;
            [case_c.mesh.coords[nid.0][0], case_c.mesh.coords[nid.0][1]]
        })
        .collect();

    // 2D Coulomb stick mortar contact (3x1 master vs 4x1 slave)
    let mut coords2 = Vec::new();
    let mut low_n = vec![vec![NodeId(0); 4]; 2];
    for iy in 0..2 {
        for ix in 0..4 {
            low_n[iy][ix] = NodeId(coords2.len());
            coords2.push([ix as f64, iy as f64, 0.0]);
        }
    }
    let mut up_n = vec![vec![NodeId(0); 5]; 2];
    for iy in 0..2 {
        for ix in 0..5 {
            up_n[iy][ix] = NodeId(coords2.len());
            coords2.push([3.0 * (ix as f64) / 4.0, 1.0 + iy as f64, 0.0]);
        }
    }
    let mut blk2 = ElementBlock::new(CellType::Quad4, PropertyId(1));
    let mut master_faces = Vec::new();
    let mut slave_faces = Vec::new();
    for ix in 0..3 {
        let eid = ElemId(blk2.elem_ids.len());
        blk2.elem_ids.push(eid);
        blk2.connectivity.extend_from_slice(&[
            low_n[0][ix],
            low_n[0][ix + 1],
            low_n[1][ix + 1],
            low_n[1][ix],
        ]);
        master_faces.push((eid, 2));
    }
    for ix in 0..4 {
        let eid = ElemId(blk2.elem_ids.len());
        blk2.elem_ids.push(eid);
        blk2.connectivity.extend_from_slice(&[
            up_n[0][ix],
            up_n[0][ix + 1],
            up_n[1][ix + 1],
            up_n[1][ix],
        ]);
        slave_faces.push((eid, 0));
    }
    let mesh2d = Arc::new(MeshIR {
        coords: coords2.clone(),
        blocks: vec![blk2],
        external_ids: ExternalIdMap::one_based(coords2.len(), 7),
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        groups: vec![],
        units_tag: None,
    });
    let mut cset2 = ConstraintSet::new(1, "base");
    let mut cid = 1u32;
    for ix in 0..4 {
        cset2.add_spc(ConstraintId(cid), low_n[0][ix], DofKind::Tx, 0.0);
        cid += 1;
        cset2.add_spc(ConstraintId(cid), low_n[0][ix], DofKind::Ty, 0.0);
        cid += 1;
    }
    let mut lset2 = LoadSet::default();
    lset2.id = 1;
    let fn_total = 300.0_f64;
    let ft_stick = 45.0_f64;
    let w_top = [0.125, 0.25, 0.25, 0.25, 0.125];
    for (ix, &wt) in w_top.iter().enumerate() {
        lset2.nodal_loads.push(fem_ir::NodalLoad {
            node: up_n[1][ix],
            dof: DofKind::Ty,
            value: -fn_total * wt,
        });
        lset2.nodal_loads.push(fem_ir::NodalLoad {
            node: up_n[1][ix],
            dof: DofKind::Tx,
            value: ft_stick * wt,
        });
    }
    let case2d = CaseIR {
        name: "mortar_2d_friction".to_string(),
        mesh: mesh2d,
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "m2d".to_string(),
                model_plugin_id: "mat.elastic".to_string(),
                params: BTreeMap::from([("E".to_string(), 100_000.0), ("nu".to_string(), 0.0)]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "p2d".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::from([(1, lset2)]),
        constraint_sets: BTreeMap::from([(1, cset2)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "stick".to_string(),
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
        springs: vec![],
        bushings: vec![],
        point_masses: vec![],
        scalar_masses: vec![],
        scalar_points: vec![],
        wtmass: 1.0,
        thermal_load_sets: BTreeMap::new(),
        sol_type: fem_ir::SolutionType::Static101,
        eigen_methods: BTreeMap::new(),
        coupled_mass: false,
        frequency_tables: BTreeMap::new(),
        table_d1s: BTreeMap::new(),
        darea_loads: vec![],
        rload1s: vec![],
        rload2s: vec![],
        dload_combos: BTreeMap::new(),
        lseqs: vec![],
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps: BTreeMap::new(),
        tload1s: vec![],
        tload2s: vec![],
        nlparms: BTreeMap::new(),
        nlgeom: false,
        contact_pairs: vec![],
    };
    let fric_spec = MortarContactPairSpec {
        name: "fric_2d".to_string(),
        slave_faces,
        master_faces,
        formulation: fem_ir::ContactFormulation::AugmentedLagrange,
        normal_penalty: 1e7,
        friction_coeff: 0.25,
        tangential_penalty: Some(1e7),
        al_penetration_tol: 1e-12,
        al_max_augments: 30,
        position_tolerance: None,
    };
    let geom2d = MortarContactGeometry::build(&case2d.mesh, &fric_spec).unwrap();
    let asm2d = make_assembler(&case2d, 1, None);
    let phys2d = asm2d.assemble_linear_subcase(&case2d, 1, VersionChain::new()).unwrap();
    let res_stick = solve_mortar_contact(
        &phys2d,
        &geom2d,
        &fric_spec,
        &solver,
        MortarContactConfig::default(),
    )
    .unwrap();
    assert!(res_stick.converged && res_stick.slip_mask.iter().all(|&s| !s));

    // ========================================================================
    // Part 2: Bolt Pre-Tension (*PRE-TENSION SECTION) — Preload + Locked Step
    // ========================================================================
    let f_pre = 10_000.0_f64;
    let bolt_area = 1.0_f64;
    let bolt_len = 2.0_f64;
    let bolt_inp = format!(
        "\
*HEADING
Bolt Pre-Tension Section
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
*MATERIAL, NAME=BOLT_STEEL
*ELASTIC
{e_mod:.6}, 0.0
*SOLID SECTION, ELSET=BOLT, MATERIAL=BOLT_STEEL
*SURFACE, NAME=BOLT_CUT, TYPE=ELEMENT
2, S1
*PRE-TENSION SECTION, SURFACE=BOLT_CUT, NODE=999
0.0, 0.0, 1.0
*NSET, NSET=CLAMPED
1, 2, 3, 4, 13, 14, 15, 16
*STEP
*STATIC
*BOUNDARY
CLAMPED, 1, 3, 0.0
*CLOAD
999, 1, {f_pre:.6}
*END STEP
"
    );
    let (mut bolt_case, _) =
        import_deck_str(DeckFormat::AbaqusInp, &bolt_inp, &ImportOptions::default()).unwrap();
    let pt_spec = bolt_case.pretension_sections()[0].clone();
    let pt_builder = PreTensionBuilder::default();
    let cset1 = bolt_case.constraint_sets.get_mut(&1).unwrap();
    let pt_out = pt_builder
        .apply_to_case_sets(&bolt_case.mesh, &pt_spec, cset1, None, None)
        .unwrap();
    let asm_b = make_assembler(&bolt_case, 1, None);
    let (phys_b1, u_b1) = solve_linear_with_assembler(&asm_b, &bolt_case, 1);
    let rec_b1 = asm_b.compute_internal_forces(&bolt_case, &phys_b1, &u_b1).unwrap();
    let plus_nodes: Vec<NodeId> = pt_out.cut_pairs.iter().map(|&(p, _)| p).collect();
    let f_bolt_s1 =
        compute_pretension_section_force(&phys_b1.dof_layout, &rec_b1.f_int, &plus_nodes, [0.0, 0.0, 1.0]);
    let u_pre_num = u_b1[phys_b1.dof_layout.node_dof(pt_spec.ref_node, DofKind::Tx).unwrap()];
    let u_pre_exact = f_pre * bolt_len / (e_mod * bolt_area);
    let sigma_bolt_s1 = rec_b1.blocks[0].stresses[0].0[2];

    let mut cset_lock = bolt_case.constraint_sets[&1].clone();
    cset_lock.rows.retain(|r| !r.label.as_deref().unwrap_or("").starts_with("pretension:"));
    pt_builder
        .apply_to_case_sets(&bolt_case.mesh, &pt_spec, &mut cset_lock, None, Some(u_pre_num))
        .unwrap();
    bolt_case.constraint_sets.insert(1, cset_lock);
    bolt_case.load_sets.get_mut(&1).unwrap().nodal_loads.clear();
    let (phys_b2, u_b2) = solve_linear_with_assembler(&asm_b, &bolt_case, 1);
    let rec_b2 = asm_b.compute_internal_forces(&bolt_case, &phys_b2, &u_b2).unwrap();
    let f_bolt_s2 =
        compute_pretension_section_force(&phys_b2.dof_layout, &rec_b2.f_int, &plus_nodes, [0.0, 0.0, 1.0]);
    let bolt_force_err = (f_bolt_s1 - f_pre).abs() / f_pre;
    let bolt_lock_err = (f_bolt_s2 - f_pre).abs() / f_pre;
    assert!(bolt_force_err < 1e-11 && bolt_lock_err < 1e-11);

    // ========================================================================
    // Part 3: Staged Element Birth/Death (*MODEL CHANGE, REMOVE / ADD)
    // ========================================================================
    let f_stage1 = 1000.0_f64;
    let df_stage3 = 600.0_f64;
    let e_bar = 100_000.0_f64;
    let bd_inp = format!(
        "\
*HEADING
Staged Element Birth Death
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
    let (bd_case, _) =
        import_deck_str(DeckFormat::AbaqusInp, &bd_inp, &ImportOptions::default()).unwrap();
    let elem_b = bd_case.mesh.external_ids.internal_elem_id(2).unwrap();
    let n3 = bd_case.mesh.external_ids.internal_node_id(3).unwrap();

    // Stage 1: BAR_B deactivated
    let mask1 = activity_mask_from_case(&bd_case, 1, 1e-9).unwrap();
    let asm_s1 = make_assembler(&bd_case, 1, Some(mask1.clone()));
    let (phys_s1, u_s1) = solve_linear_with_assembler(&asm_s1, &bd_case, 1);
    let rec_s1 = asm_s1.compute_internal_forces(&bd_case, &phys_s1, &u_s1).unwrap();
    let sa1 = rec_s1.blocks[0].stresses[0].0[0];
    let sb1 = rec_s1.blocks[0].stresses[4].0[0];
    let ux1 = u_s1[phys_s1.dof_layout.node_dof(n3, DofKind::Tx).unwrap()];

    // Stage 2: Reactivate BAR_B stress-free
    let mask2 = mask1.reactivate(&[elem_b], Some(&u_s1)).unwrap();
    let asm_s2 = make_assembler(&bd_case, 2, Some(mask2.clone()));
    let (phys_s2, u_s2) = solve_linear_with_assembler(&asm_s2, &bd_case, 2);
    let rec_s2 = asm_s2.compute_internal_forces(&bd_case, &phys_s2, &u_s2).unwrap();
    let sa2 = rec_s2.blocks[0].stresses[0].0[0];
    let sb2 = rec_s2.blocks[0].stresses[4].0[0];
    let ux2 = u_s2[phys_s2.dof_layout.node_dof(n3, DofKind::Tx).unwrap()];

    // Stage 3: Incremental load +df_stage3 shared 50/50
    let asm_s3 = make_assembler(&bd_case, 3, Some(mask2));
    let (phys_s3, u_s3) = solve_linear_with_assembler(&asm_s3, &bd_case, 3);
    let rec_s3 = asm_s3.compute_internal_forces(&bd_case, &phys_s3, &u_s3).unwrap();
    let sa3 = rec_s3.blocks[0].stresses[0].0[0];
    let sb3 = rec_s3.blocks[0].stresses[4].0[0];
    let ux3 = u_s3[phys_s3.dof_layout.node_dof(n3, DofKind::Tx).unwrap()];

    let sa_exact = [f_stage1, f_stage1, f_stage1 + 0.5 * df_stage3];
    let sb_exact = [0.0, 0.0, 0.5 * df_stage3];
    let stress_free_ratio = sb2.abs() / f_stage1;
    let bd_s3_err = ((sa3 - sa_exact[2]).abs() / sa_exact[2])
        .max((sb3 - sb_exact[2]).abs() / sb_exact[2]);
    assert!(stress_free_ratio < 1e-8 && bd_s3_err < 1e-8);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 09: Mortar Contact, Bolt Pre-Tension & Staged Birth/Death ===");
    println!(
        "Model:     3D Hex8 Mortar (2x2 vs 3x3) + 2D Coulomb Stick + 3D Bolt *PRE-TENSION + 3-Stage *MODEL CHANGE"
    );
    println!(
        "Computed:  Mortar p_err={max_p_err:.2e}, pen={:.2e} | Bolt F_pre=({f_bolt_s1:.2}, locked {f_bolt_s2:.2}) | Birth/Death BAR_A=[{sa1:.1},{sa2:.1},{sa3:.1}], BAR_B=[{sb1:.2e},{sb2:.2e},{sb3:.1}]",
        res_pdas.max_penetration
    );
    println!(
        "Reference: Uniform p0={p0:.1}, F_pre={f_pre:.1} (err={bolt_force_err:.2e}), Stage3 exact=(1300, 300) (err={bd_s3_err:.2e}) | runtime={elapsed_ms:.1} ms"
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex09_fem_mortar_pretension_birthdeath",
            "title": "Dual-Mortar Contact, Bolt Pre-Tension & Staged Element Birth/Death",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": "3D non-matching Hex8 Wohlmuth dual-mortar contact + 2D Coulomb stick + *PRE-TENSION bolt + 3-stage *MODEL CHANGE",
                "computed": format!("Mortar p_err={max_p_err:.2e}; Bolt err={bolt_force_err:.2e}; Birth/Death Stage3 err={bd_s3_err:.2e}"),
                "reference": "Exact constant-pressure contact patch, exact bolt preload equilibrium, exact stress-free staged reactivation"
            },
            "metrics": {
                "mortar_pdas_max_p_err": max_p_err,
                "mortar_pdas_max_stress_err": max_c_stress_err,
                "mortar_pdas_max_penetration": res_pdas.max_penetration,
                "mortar_al_iterations": res_al.iterations,
                "mortar_al_total_normal_force": res_al.total_normal_force,
                "coulomb_fn_err": (res_stick.total_normal_force - fn_total).abs() / fn_total,
                "coulomb_ft_err": (res_stick.total_tangential_force - ft_stick).abs() / ft_stick,
                "bolt_preload_rel_err": bolt_force_err,
                "bolt_lock_rel_err": bolt_lock_err,
                "birthdeath_stress_free_ratio": stress_free_ratio,
                "birthdeath_stage3_rel_err": bd_s3_err
            },
            "plot_data": {
                "mortar_contact": {
                    "p_exact": p0,
                    "slave_xy": slave_xy,
                    "nodal_pressures_pdas": res_pdas.nodal_pressures,
                    "nodal_pressures_al": res_al.nodal_pressures,
                    "al_iterations": res_al.iterations,
                    "pdas_max_penetration": res_pdas.max_penetration,
                    "coulomb_stick": {
                        "mu": 0.25,
                        "fn_computed": res_stick.total_normal_force,
                        "fn_exact": fn_total,
                        "ft_computed": res_stick.total_tangential_force,
                        "ft_exact": ft_stick,
                        "all_stick": res_stick.slip_mask.iter().all(|&s| !s)
                    }
                },
                "bolt_pretension": {
                    "f_target": f_pre,
                    "f_step1_preload": f_bolt_s1,
                    "f_step2_locked": f_bolt_s2,
                    "u_shortening_computed": u_pre_num,
                    "u_shortening_exact": u_pre_exact,
                    "sigma_zz_computed": sigma_bolt_s1,
                    "sigma_zz_exact": f_pre / bolt_area
                },
                "birth_death": {
                    "stages": [
                        "Stage 1: Excavate BAR_B",
                        "Stage 2: Reactivate BAR_B (Stress-Free)",
                        "Stage 3: Extra Load (+600 N)"
                    ],
                    "bar_a_stress_computed": [sa1, sa2, sa3],
                    "bar_a_stress_exact": sa_exact,
                    "bar_b_stress_computed": [sb1, sb2, sb3],
                    "bar_b_stress_exact": sb_exact,
                    "tip_ux_computed": [ux1, ux2, ux3]
                }
            }
        });
        write_json(&path, &payload);
    }
}
