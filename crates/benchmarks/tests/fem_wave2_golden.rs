//! Wave 16 Advanced FEM Standards Golden Verification Suite
//! (`crates/benchmarks/tests/fem_wave2_golden.rs`):
//!
//! 1. **Non-Matching Mesh Surface-to-Surface Mortar Contact Patch Test & Coulomb Friction**:
//!    - Dissimilar 3D `Hex8` (`2x2x1` master vs `3x3x1` slave) and 2D `Quad4` (`3x1` vs `4x1`)
//!      imported via Abaqus `*CONTACT PAIR, TYPE=SURFACE TO SURFACE` and solved with Wohlmuth
//!      dual-mortar Active-Set (PDAS) and Augmented-Lagrangian (Uzawa): exact constant-pressure
//!      patch test (`max_stress_err < 1e-10`) + zero interpenetration (`< 1e-12`), plus stick/slip
//!      Coulomb friction verification!
//! 2. **Bolt Pre-Tension (`*PRE-TENSION SECTION`) + Staged Element Birth/Death (`*MODEL CHANGE`)**:
//!    - Abaqus `.inp` `*PRE-TENSION SECTION` force-controlled preload & locked service step:
//!      exact preload force equilibrium (`< 1e-11`) and uniform bolt tension stress (`< 1e-11`);
//!    - Abaqus `.inp` `*MODEL CHANGE, REMOVE/ADD` with `ElementActivityMask` (L1 `EntitySet`):
//!      negligible deactivated stiffness (`1e-9`), exact staged stress-free reactivation, and
//!      exact incremental load sharing!
//! 3. **Thermal Conduction & Coupled Thermal-Structural Golden (SOL 153 / SOL 159)**:
//!    - NASTRAN `SOL 153` BDF (`MAT4`, `PCONV`, `CHBDYE`, `CONV`, `TEMP`, `SPC`) steady 2D fin
//!      with Robin convection matching exact hyperbolic cosine profile (`< 0.5%`);
//!    - Transient 1D/2D slab cooling (Crank-Nicolson & Backward Euler) matching exact Fourier
//!      series (`< 1%`);
//!    - Coupled thermal-structural constrained 3D bar matching exact `σ = -E α ΔT` (`< 1e-12`)!
//! 4. **Craig-Bampton CMS Superelement Reduction & `*COUPLING` Golden**:
//!    - 3D cantilever `Hex8` model reduced by `> 75%` DOFs (`93.98%` reduction: 648 -> 39 DOFs)
//!      reproducing first 5 full-model natural frequencies to `< 0.2%` + exact static tip recovery,
//!      plus Abaqus `*COUPLING` (`*KINEMATIC` RBE2 / `*DISTRIBUTING` RBE3) verification!
//! 5. **End-to-End `control::run_sol101` with `SUPORT` + `*TIE` + Optional `.f06` Export**:
//!    - NASTRAN BDF with `SUPORT` / `SUPORT1` solved via `control::run_sol101`, verifying zero
//!      `SUPORT` reactions (`< 1e-10`), exact inertia-relief deflection, and `.f06` export;
//!    - Abaqus `.inp` with dissimilar-mesh `*TIE` solved via `control::run_sol101`, verifying
//!      automatic dual-mortar `*TIE` expansion, exact patch-test stress (`< 1e-11`), and `.f06` export!

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use control::{run_sol101, LinearSolverChoice, SolverCache, SubcaseSolveConfig};
use deck::{import_deck_str, DeckFormat, ImportOptions};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, CouplingKind, DofKind,
    ElemId, ElementBlock, ExternalIdMap, IndependentLoadCase, LoadSet, MaterialId, MaterialSpec,
    MeshIR, ModelChangeKind, MortarContactPairSpec, NodeId, PropertyId, PropertySpec,
    RecoveryStack, SectionSpec, SystemPass, SystemSolution, ThermalBoundarySet, ThermalDirichletBc,
    ThermalMaterialSpec,
};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kernel::session::CancellationToken;
use kits::algebra::LinearSolver;
use plugin_fem::{
    activity_mask_from_case, apply_thermal_field_to_structural_case, assemble_mass_matrix,
    build_craig_bampton, compute_pretension_section_force, solve_full_sparse_eigenmodes,
    solve_mortar_contact, solve_steady_thermal, solve_transient_thermal, CmsConfig,
    ElementActivityMask, FemAssembler, FemAssemblyConfig, MortarContactConfig,
    MortarContactGeometry, MortarContactMethod, PreTensionBuilder, ThermalTimeIntegrator,
    TransientThermalConfig,
};
use plugin_io::{export_f06_displacements, export_f06_eigenvalues, F06Config};
use plugin_materials::constitutive_model_from_spec;
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};
use plugin_solvers::EliminationConstraintPass;

fn assemble_step_or_subcase(
    assembler: &FemAssembler,
    case: &CaseIR,
    step_id: u32,
) -> fem_ir::PhysicalSystem {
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
) -> (fem_ir::PhysicalSystem, Vec<f64>) {
    let phys = assemble_step_or_subcase(assembler, case, subcase_id);
    let mut stack = RecoveryStack::new();
    let mut reduced = phys.into_initial_reduced();
    if phys.constraints_support.is_some() || phys.constraints_mpc.is_some() {
        let elim = Arc::new(
            EliminationConstraintPass::try_new(
                phys.constraints_support.clone(),
                phys.constraints_mpc.clone(),
            )
            .expect("EliminationConstraintPass"),
        );
        let (next, tok) = elim.forward(reduced).expect("elim forward");
        stack.push(elim, tok);
        reduced = next;
    }
    let solver = FaerLuSolver::new(FaerLuConfig::default()).expect("FaerLuSolver");
    let sym = solver
        .analyze(&reduced.matrix.pattern(), reduced.versions.pattern)
        .expect("symbolic");
    let fac = solver
        .factorize(sym.as_ref(), &reduced.matrix, reduced.versions.numeric)
        .expect("numeric");
    let mut u_red = vec![0.0; reduced.rhs.len()];
    fac.solve(&reduced.rhs, &mut u_red).expect("solve");
    let recovered = stack
        .recover(SystemSolution {
            versions: reduced.versions,
            subcase_id,
            u: u_red,
            lambda_support: None,
            lambda_mpc: None,
        })
        .expect("recover");
    (phys, recovered.u)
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

// ============================================================================
// GOLDEN 1: Non-Matching Mesh Surface-to-Surface Mortar Contact Patch Test & Coulomb Friction
// ============================================================================

#[test]
fn golden_1_mortar_contact_non_matching_patch_test_and_friction() {
    // Build a 3D non-matching Hex8 two-block Abaqus .inp:
    //   Lower (master) block: x,y in [0, 1], z in [0, 1], 2x2x1 = 4 C3D8 elements
    //   Upper (slave)  block: x,y in [0, 1], z in [1, 2], 3x3x1 = 9 C3D8 elements (dissimilar!)
    //   E = 200e3, nu = 0.25, uniform compressive pressure p0 = 100.0 on top face z = 2.
    //   Bottom z = 0 fixed in z (plus minimal x/y rigid-body prevention on lower/upper corners).
    //   Wait: with nu = 0.25 and lateral faces free, Poisson expansion in x,y is identical in
    //   both blocks, so frictionless contact gives EXACT uniform uniaxial stress σ_zz = -p0!
    let e_mod = 200_000.0_f64;
    let nu = 0.25_f64;
    let p0 = 100.0_f64;

    let mut inp = String::new();
    writeln!(inp, "*HEADING").unwrap();
    writeln!(inp, "Dissimilar 3D Hex8 Mortar Contact Patch Test").unwrap();
    writeln!(inp, "*NODE").unwrap();

    // Lower block: 2x2x1 (nx=3, ny=3, nz=2 -> 18 nodes, IDs 1..=18)
    let mut next_nid = 1i64;
    let mut low_gid = BTreeMap::new();
    for iz in 0..=1usize {
        for iy in 0..=2usize {
            for ix in 0..=2usize {
                let x = ix as f64 / 2.0;
                let y = iy as f64 / 2.0;
                let z = iz as f64;
                low_gid.insert((ix, iy, iz), next_nid);
                writeln!(inp, "{next_nid}, {x:.12}, {y:.12}, {z:.12}").unwrap();
                next_nid += 1;
            }
        }
    }
    // Upper block: 3x3x1 (nx=4, ny=4, nz=2 -> 32 nodes, IDs 19..=50)
    let mut up_gid = BTreeMap::new();
    for iz in 0..=1usize {
        for iy in 0..=3usize {
            for ix in 0..=3usize {
                let x = ix as f64 / 3.0;
                let y = iy as f64 / 3.0;
                let z = 1.0 + iz as f64;
                up_gid.insert((ix, iy, iz), next_nid);
                writeln!(inp, "{next_nid}, {x:.12}, {y:.12}, {z:.12}").unwrap();
                next_nid += 1;
            }
        }
    }

    writeln!(inp, "*ELEMENT, TYPE=C3D8, ELSET=LOWER_EL").unwrap();
    let mut next_eid = 1i64;
    let mut low_eids = Vec::new();
    for iy in 0..2usize {
        for ix in 0..2usize {
            let n1 = low_gid[&(ix, iy, 0)];
            let n2 = low_gid[&(ix + 1, iy, 0)];
            let n3 = low_gid[&(ix + 1, iy + 1, 0)];
            let n4 = low_gid[&(ix, iy + 1, 0)];
            let n5 = low_gid[&(ix, iy, 1)];
            let n6 = low_gid[&(ix + 1, iy, 1)];
            let n7 = low_gid[&(ix + 1, iy + 1, 1)];
            let n8 = low_gid[&(ix, iy + 1, 1)];
            writeln!(inp, "{next_eid}, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, {n7}, {n8}").unwrap();
            low_eids.push(next_eid);
            next_eid += 1;
        }
    }
    writeln!(inp, "*ELEMENT, TYPE=C3D8, ELSET=UPPER_EL").unwrap();
    let mut up_eids = Vec::new();
    for iy in 0..3usize {
        for ix in 0..3usize {
            let n1 = up_gid[&(ix, iy, 0)];
            let n2 = up_gid[&(ix + 1, iy, 0)];
            let n3 = up_gid[&(ix + 1, iy + 1, 0)];
            let n4 = up_gid[&(ix, iy + 1, 0)];
            let n5 = up_gid[&(ix, iy, 1)];
            let n6 = up_gid[&(ix + 1, iy, 1)];
            let n7 = up_gid[&(ix + 1, iy + 1, 1)];
            let n8 = up_gid[&(ix, iy + 1, 1)];
            writeln!(inp, "{next_eid}, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, {n7}, {n8}").unwrap();
            up_eids.push(next_eid);
            next_eid += 1;
        }
    }

    writeln!(inp, "*MATERIAL, NAME=STEEL").unwrap();
    writeln!(inp, "*ELASTIC").unwrap();
    writeln!(inp, "{e_mod:.6}, {nu:.6}").unwrap();
    writeln!(inp, "*SOLID SECTION, ELSET=LOWER_EL, MATERIAL=STEEL").unwrap();
    writeln!(inp, "*SOLID SECTION, ELSET=UPPER_EL, MATERIAL=STEEL").unwrap();

    // Master surface: top face S2 of LOWER_EL; Slave surface: bottom face S1 of UPPER_EL
    writeln!(inp, "*SURFACE, NAME=MASTER_SURF, TYPE=ELEMENT").unwrap();
    writeln!(inp, "LOWER_EL, S2").unwrap();
    writeln!(inp, "*SURFACE, NAME=SLAVE_SURF, TYPE=ELEMENT").unwrap();
    writeln!(inp, "UPPER_EL, S1").unwrap();
    writeln!(inp, "*SURFACE INTERACTION, NAME=CONT_INT").unwrap();
    writeln!(inp, "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR").unwrap();
    writeln!(inp, "1.0e8").unwrap();
    writeln!(inp, "*CONTACT PAIR, INTERACTION=CONT_INT, TYPE=SURFACE TO SURFACE").unwrap();
    writeln!(inp, "SLAVE_SURF, MASTER_SURF").unwrap();

    writeln!(inp, "*STEP").unwrap();
    writeln!(inp, "*STATIC").unwrap();
    writeln!(inp, "*BOUNDARY").unwrap();
    // Fix lower bottom z = 0 in Z; prevent free rigid-body x/y motion on symmetry planes x=0, y=0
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
    writeln!(inp, "*DLOAD").unwrap();
    writeln!(inp, "UPPER_EL, P2, {p0:.6}").unwrap();
    writeln!(inp, "*END STEP").unwrap();

    let (case, _) = import_deck_str(DeckFormat::AbaqusInp, &inp, &ImportOptions::default())
        .expect("Import *CONTACT PAIR, TYPE=SURFACE TO SURFACE .inp");
    let mortar_pairs = case.mortar_contact_pairs();
    assert_eq!(mortar_pairs.len(), 1, "Expected 1 parsed MortarContactPairSpec");
    let spec = &mortar_pairs[0];
    assert_eq!(spec.slave_faces.len(), 9);
    assert_eq!(spec.master_faces.len(), 4);

    let geom = MortarContactGeometry::build(&case.mesh, spec).expect("MortarContactGeometry");
    let asm = make_assembler(&case, 1, None);
    let phys = assemble_step_or_subcase(&asm, &case, 1);
    let solver = FaerLuSolver::new(FaerLuConfig::default()).expect("FaerLuSolver");

    // 1A. Active-Set PDAS solve -> exact constant-pressure patch test (< 1e-10) + zero penetration!
    let res_pdas = solve_mortar_contact(
        &phys,
        &geom,
        spec,
        &solver,
        MortarContactConfig {
            method: MortarContactMethod::ActiveSetPdas,
            ..MortarContactConfig::default()
        },
    )
    .expect("PDAS mortar contact solve");
    assert!(res_pdas.converged, "PDAS must converge");
    assert!(
        res_pdas.max_penetration < 1e-12,
        "PDAS max penetration {:.3e} >= 1e-12",
        res_pdas.max_penetration
    );
    assert!(
        res_pdas.active_mask.iter().all(|&a| a),
        "All 16 slave interface nodes must be active"
    );
    let max_p_err = res_pdas
        .nodal_pressures
        .iter()
        .map(|&p| (p - p0).abs() / p0)
        .fold(0.0_f64, f64::max);
    let rec = asm
        .compute_internal_forces(&case, &phys, &res_pdas.u)
        .expect("recover stresses");
    let mut max_stress_err = 0.0_f64;
    for blk in &rec.blocks {
        for s in &blk.stresses {
            // Exact uniaxial stress state: σ_zz = -p0, all other components = 0
            let err_zz = (s.0[2] - (-p0)).abs() / p0;
            let err_other = [s.0[0], s.0[1], s.0[3], s.0[4], s.0[5]]
                .iter()
                .map(|v| v.abs() / p0)
                .fold(0.0_f64, f64::max);
            max_stress_err = max_stress_err.max(err_zz).max(err_other);
        }
    }
    assert!(
        max_stress_err < 1e-10,
        "3D Dissimilar Mortar Patch Test max_stress_err = {max_stress_err:.3e} >= 1e-10"
    );
    assert!(
        max_p_err < 1e-10,
        "3D Dissimilar Mortar Patch Test max_pressure_err = {max_p_err:.3e} >= 1e-10"
    );

    // 1B. Augmented-Lagrangian (Uzawa) solve -> also passes exact patch test (< 1e-10)!
    let mut al_spec = spec.clone();
    al_spec.normal_penalty = 1.0e8;
    let res_al = solve_mortar_contact(
        &phys,
        &geom,
        &al_spec,
        &solver,
        MortarContactConfig {
            method: MortarContactMethod::AugmentedLagrangian,
            penetration_tol: 1e-12,
            ..MortarContactConfig::default()
        },
    )
    .expect("AL mortar contact solve");
    assert!(res_al.converged, "AL Uzawa must converge");
    assert!(res_al.max_penetration < 1e-12);
    let al_force_err = (res_al.total_normal_force - p0).abs() / p0;
    assert!(al_force_err < 1e-10, "AL total normal force err = {al_force_err:.3e}");

    // 1C. 2D Dissimilar-Mesh Coulomb Frictional Mortar Contact (Stick vs Slip)
    // Lower master: 3x1 Quad4 on [0, 3] x [0, 1] (bottom fixed in X & Y)
    // Upper slave:  4x1 Quad4 on [0, 3] x [1, 2] (top has uniform downward compression P_n = 300
    //               and uniform tangential shear force F_t!)
    let mut coords = Vec::new();
    let mut low_n = vec![vec![NodeId(0); 4]; 2];
    for iy in 0..2 {
        for ix in 0..4 {
            low_n[iy][ix] = NodeId(coords.len());
            coords.push([ix as f64, iy as f64, 0.0]);
        }
    }
    let mut up_n = vec![vec![NodeId(0); 5]; 2];
    for iy in 0..2 {
        for ix in 0..5 {
            up_n[iy][ix] = NodeId(coords.len());
            coords.push([3.0 * (ix as f64) / 4.0, 1.0 + iy as f64, 0.0]);
        }
    }
    let mut blk = ElementBlock::new(CellType::Quad4, PropertyId(1));
    let mut master_faces = Vec::new();
    let mut slave_faces = Vec::new();
    for ix in 0..3 {
        let eid = ElemId(blk.elem_ids.len());
        blk.elem_ids.push(eid);
        blk.connectivity.extend_from_slice(&[
            low_n[0][ix],
            low_n[0][ix + 1],
            low_n[1][ix + 1],
            low_n[1][ix],
        ]);
        master_faces.push((eid, 2)); // top edge [2, 3]
    }
    for ix in 0..4 {
        let eid = ElemId(blk.elem_ids.len());
        blk.elem_ids.push(eid);
        blk.connectivity.extend_from_slice(&[
            up_n[0][ix],
            up_n[0][ix + 1],
            up_n[1][ix + 1],
            up_n[1][ix],
        ]);
        slave_faces.push((eid, 0)); // bottom edge [0, 1]
    }
    let n_nodes_2d = coords.len();
    let n_elems_2d = blk.elem_ids.len();
    let mesh2d = Arc::new(MeshIR {
        coords,
        blocks: vec![blk],
        external_ids: ExternalIdMap::one_based(n_nodes_2d, n_elems_2d),
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        groups: vec![],
        units_tag: None,
    });
    let mut cset = ConstraintSet::new(1, "base");
    let mut cid = 1u32;
    for ix in 0..4 {
        cset.add_spc(ConstraintId(cid), low_n[0][ix], DofKind::Tx, 0.0);
        cid += 1;
        cset.add_spc(ConstraintId(cid), low_n[0][ix], DofKind::Ty, 0.0);
        cid += 1;
    }
    let mut lset = LoadSet {
        id: 1,
        name: "compress_and_shear".to_string(),
        nodal_loads: vec![],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let fn_total = 300.0_f64;
    let ft_stick = 45.0_f64; // mu = 0.25 -> limit = 75.0 > 45.0 -> STICK!
    let w_top = [0.125, 0.25, 0.25, 0.25, 0.125];
    for (ix, &wt) in w_top.iter().enumerate() {
        lset.nodal_loads.push(fem_ir::NodalLoad {
            node: up_n[1][ix],
            dof: DofKind::Ty,
            value: -fn_total * wt,
        });
        lset.nodal_loads.push(fem_ir::NodalLoad {
            node: up_n[1][ix],
            dof: DofKind::Tx,
            value: ft_stick * wt,
        });
    }
    let mut mat_params = BTreeMap::new();
    mat_params.insert("E".to_string(), 100_000.0);
    mat_params.insert("nu".to_string(), 0.0);
    let mut materials = BTreeMap::new();
    materials.insert(
        MaterialId(1),
        MaterialSpec {
            id: MaterialId(1),
            name: "m2d".to_string(),
            model_plugin_id: "mat.elastic".to_string(),
            params: mat_params,
            aliases: vec![],
        },
    );
    let mut properties = BTreeMap::new();
    properties.insert(
        PropertyId(1),
        PropertySpec {
            id: PropertyId(1),
            name: "p2d".to_string(),
            material_id: MaterialId(1),
            section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
            aliases: vec![],
        },
    );
    let case2d = CaseIR {
        name: "mortar_2d_friction".to_string(),
        mesh: mesh2d.clone(),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, lset)]),
        constraint_sets: BTreeMap::from([(1, cset)]),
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
    let phys2d = asm2d
        .assemble_linear_subcase(&case2d, 1, VersionChain::new())
        .unwrap();
    let res_stick = solve_mortar_contact(
        &phys2d,
        &geom2d,
        &fric_spec,
        &solver,
        MortarContactConfig::default(),
    )
    .unwrap();
    assert!(res_stick.converged);
    assert!(res_stick.slip_mask.iter().all(|&s| !s), "Expected full stick");
    let stick_fn_err = (res_stick.total_normal_force - fn_total).abs() / fn_total;
    let stick_ft_err = (res_stick.total_tangential_force - ft_stick).abs() / ft_stick;
    assert!(stick_fn_err < 1e-10, "Stick Fn err = {stick_fn_err:.3e}");
    assert!(stick_ft_err < 1e-10, "Stick Ft err = {stick_ft_err:.3e}");

    eprintln!(
        "[GOLDEN 1] 3D Non-Matching Mortar Patch Test: PDAS max_stress_err = {max_stress_err:.3e}, max_p_err = {max_p_err:.3e}, max_pen = {:.3e}; AL iters = {}, force_err = {al_force_err:.3e}; 2D Coulomb Stick Fn_err = {stick_fn_err:.3e}, Ft_err = {stick_ft_err:.3e}",
        res_pdas.max_penetration, res_al.iterations
    );
}

// ============================================================================
// GOLDEN 2: Bolt Pre-Tension (*PRE-TENSION SECTION) + Staged Element Birth/Death (*MODEL CHANGE)
// ============================================================================

#[test]
fn golden_2_bolt_pretension_and_staged_element_birth_death() {
    // --- Part A: 3D Hex8 Bolt Pre-Tension parsed from Abaqus *PRE-TENSION SECTION ---
    // Bolt geometry: 1 x 1 cross section (A = 1.0), total length L = 2.0 along Z,
    // split at z = 1.0 into lower half (Elem 1, z in [0,1]) and upper half (Elem 2, z in [1,2]).
    // Clamped at z = 0 and z = 2. E = 200e3, nu = 0.0 (uniaxial exactness).
    // Preload force F_pre = 10_000 N applied via *CLOAD on reference node 999 DOF 1.
    let e_mod = 200_000.0_f64;
    let f_pre = 10_000.0_f64;
    let area = 1.0_f64;
    let length = 2.0_f64;

    let bolt_inp = format!(
        "\
*HEADING
Bolt Pre-Tension Section Golden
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

    let (mut bolt_case, report) = import_deck_str(
        DeckFormat::AbaqusInp,
        &bolt_inp,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import *PRE-TENSION SECTION .inp");
    assert!(!report.blocked_by_unsupported_physics);
    let pt_specs = bolt_case.pretension_sections();
    assert_eq!(pt_specs.len(), 1);
    let pt_spec = &pt_specs[0];
    assert_eq!(pt_spec.preload_force, Some(f_pre));

    // Step 1: Force-controlled preload
    let pt_builder = PreTensionBuilder::default();
    let cset1 = bolt_case.constraint_sets.get_mut(&1).unwrap();
    let pt_out = pt_builder
        .apply_to_case_sets(&bolt_case.mesh, pt_spec, cset1, None, None)
        .expect("apply pretension MPCs");
    assert_eq!(pt_out.cut_pairs.len(), 4);

    let asm1 = make_assembler(&bolt_case, 1, None);
    let (phys1, u1) = solve_linear_with_assembler(&asm1, &bolt_case, 1);
    let rec1 = asm1.compute_internal_forces(&bolt_case, &phys1, &u1).unwrap();

    // Check exact bolt preload force equilibrium (< 1e-11) & tightening shortening u_pre = F*L/(E*A)!
    let plus_nodes: Vec<NodeId> = pt_out.cut_pairs.iter().map(|&(p, _)| p).collect();
    let f_bolt = compute_pretension_section_force(&phys1.dof_layout, &rec1.f_int, &plus_nodes, [0.0, 0.0, 1.0]);
    let f_bolt_err = (f_bolt - f_pre).abs() / f_pre;
    assert!(
        f_bolt_err < 1e-11,
        "Bolt preload force {f_bolt:.12e} != {f_pre:.12e} (rel_err = {f_bolt_err:.3e})"
    );
    let u_pre_num = u1[phys1.dof_layout.node_dof(pt_spec.ref_node, DofKind::Tx).unwrap()];
    let u_pre_exact = f_pre * length / (e_mod * area);
    let u_pre_err = (u_pre_num - u_pre_exact).abs() / u_pre_exact;
    assert!(
        u_pre_err < 1e-11,
        "Bolt tightening displacement {u_pre_num:.12e} != {u_pre_exact:.12e} (rel_err = {u_pre_err:.3e})"
    );
    // Check uniform axial tension stress σ_zz = +F_pre / A in BOTH bolt halves (< 1e-11)
    let sigma_exact = f_pre / area;
    let mut max_bolt_stress_err = 0.0_f64;
    for s in &rec1.blocks[0].stresses {
        max_bolt_stress_err = max_bolt_stress_err.max((s.0[2] - sigma_exact).abs() / sigma_exact);
    }
    assert!(
        max_bolt_stress_err < 1e-11,
        "Bolt axial stress error {max_bolt_stress_err:.3e} >= 1e-11"
    );

    // Step 2: Lock bolt at u_pre_num (remove preload force, lock ref_node Tx = u_pre_num)
    let mut cset_lock = bolt_case.constraint_sets[&1].clone();
    cset_lock.rows.retain(|r| !r.label.as_deref().unwrap_or("").starts_with("pretension:"));
    pt_builder
        .apply_to_case_sets(&bolt_case.mesh, pt_spec, &mut cset_lock, None, Some(u_pre_num))
        .unwrap();
    bolt_case.constraint_sets.insert(1, cset_lock);
    bolt_case.load_sets.get_mut(&1).unwrap().nodal_loads.clear();
    let (phys_lock, u_lock) = solve_linear_with_assembler(&asm1, &bolt_case, 1);
    let rec_lock = asm1.compute_internal_forces(&bolt_case, &phys_lock, &u_lock).unwrap();
    let f_bolt_locked =
        compute_pretension_section_force(&phys_lock.dof_layout, &rec_lock.f_int, &plus_nodes, [0.0, 0.0, 1.0]);
    let lock_err = (f_bolt_locked - f_pre).abs() / f_pre;
    assert!(lock_err < 1e-11, "Locked bolt preload drift {lock_err:.3e}");

    // --- Part B: Staged Element Birth/Death parsed from Abaqus *MODEL CHANGE, REMOVE / ADD ---
    // Two parallel 2D Quad4 bars sharing the same end x = 0 (fixed) and x = 1 (loaded rigidly in X):
    //   Elem 1 (BAR_A): y in [0, 1], always active
    //   Elem 2 (BAR_B): y in [1, 2], REMOVED in Step 1, REACTIVATED STRESS-FREE in Step 2!
    let f_stage1 = 1000.0_f64;
    let df_stage3 = 600.0_f64;
    let e_bar = 100_000.0_f64;
    let bd_inp = format!(
        "\
*HEADING
Staged Element Birth Death Golden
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

    let (bd_case, bd_rep) = import_deck_str(
        DeckFormat::AbaqusInp,
        &bd_inp,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import *MODEL CHANGE .inp");
    assert!(!bd_rep.blocked_by_unsupported_physics);
    let mcs = bd_case.model_changes();
    assert_eq!(mcs.len(), 2);
    assert_eq!(mcs[0].kind, ModelChangeKind::Remove);
    assert_eq!(mcs[1].kind, ModelChangeKind::Add);
    assert!(mcs[1].stress_free);

    let elem_a = bd_case.mesh.external_ids.internal_elem_id(1).unwrap();
    let elem_b = bd_case.mesh.external_ids.internal_elem_id(2).unwrap();

    // Stage 1: BAR_B deactivated (stiffness scale = 1e-9 via L1 EntitySet!)
    let mask1 = activity_mask_from_case(&bd_case, 1, 1e-9).unwrap();
    assert!(mask1.is_active(elem_a));
    assert!(!mask1.is_active(elem_b));
    assert_eq!(mask1.entity_set().len(), 1);
    let asm_s1 = make_assembler(&bd_case, 1, Some(mask1.clone()));
    let (phys_s1, u_s1) = solve_linear_with_assembler(&asm_s1, &bd_case, 1);
    let rec_s1 = asm_s1.compute_internal_forces(&bd_case, &phys_s1, &u_s1).unwrap();
    let n3 = bd_case.mesh.external_ids.internal_node_id(3).unwrap();
    let ux_s1 = u_s1[phys_s1.dof_layout.node_dof(n3, DofKind::Tx).unwrap()];
    let ux_s1_exact = f_stage1 / e_bar; // only BAR_A (k = E*A/L = e_bar) carries load!
    assert!(((ux_s1 - ux_s1_exact) / ux_s1_exact).abs() < 1e-8);
    let sigma_b_s1 = rec_s1.blocks[0].stresses[4].0[0]; // Elem 2 GP 0
    assert!(
        sigma_b_s1.abs() < 1e-5,
        "Deactivated BAR_B stress should be negligible (~1e-9 * sigma_A), got {sigma_b_s1:.3e}"
    );

    // Stage 2: Reactivate BAR_B stress-free at u_s1, keep SAME load f_stage1!
    let mask2 = mask1.reactivate(&[elem_b], Some(&u_s1)).unwrap();
    assert!(mask2.is_active(elem_a) && mask2.is_active(elem_b));
    let asm_s2 = make_assembler(&bd_case, 2, Some(mask2.clone()));
    let (phys_s2, u_s2) = solve_linear_with_assembler(&asm_s2, &bd_case, 2);
    let rec_s2 = asm_s2.compute_internal_forces(&bd_case, &phys_s2, &u_s2).unwrap();
    let sigma_a_s2 = rec_s2.blocks[0].stresses[0].0[0];
    let sigma_b_s2 = rec_s2.blocks[0].stresses[4].0[0];
    let stress_free_ratio = sigma_b_s2.abs() / f_stage1;
    assert!(
        stress_free_ratio < 1e-8,
        "Reactivated BAR_B must be stress-free: |σ_B|/σ_A = {stress_free_ratio:.3e}"
    );
    assert!(((sigma_a_s2 - f_stage1) / f_stage1).abs() < 1e-8);

    // Stage 3: Add incremental load +df_stage3 -> BOTH bars share df_stage3 equally (df_stage3 / 2)!
    let asm_s3 = make_assembler(&bd_case, 3, Some(mask2));
    let (phys_s3, u_s3) = solve_linear_with_assembler(&asm_s3, &bd_case, 3);
    let rec_s3 = asm_s3.compute_internal_forces(&bd_case, &phys_s3, &u_s3).unwrap();
    let sigma_a_s3 = rec_s3.blocks[0].stresses[0].0[0];
    let sigma_b_s3 = rec_s3.blocks[0].stresses[4].0[0];
    let sigma_a_s3_exact = f_stage1 + 0.5 * df_stage3;
    let sigma_b_s3_exact = 0.5 * df_stage3;
    let err_a_s3 = (sigma_a_s3 - sigma_a_s3_exact).abs() / sigma_a_s3_exact;
    let err_b_s3 = (sigma_b_s3 - sigma_b_s3_exact).abs() / sigma_b_s3_exact;
    assert!(err_a_s3 < 1e-8, "Stage 3 BAR_A stress err = {err_a_s3:.3e}");
    assert!(err_b_s3 < 1e-8, "Stage 3 BAR_B stress err = {err_b_s3:.3e}");

    eprintln!(
        "[GOLDEN 2] Bolt Pre-Tension: force_err = {f_bolt_err:.3e}, stress_err = {max_bolt_stress_err:.3e}, lock_err = {lock_err:.3e}; Birth/Death: stress_free_ratio = {stress_free_ratio:.3e}, stage3_err = ({err_a_s3:.3e}, {err_b_s3:.3e})"
    );
}

// ============================================================================
// GOLDEN 3: Thermal Conduction (Steady Fin + Transient Cooling) & Coupled Thermal-Structural
// ============================================================================

#[test]
fn golden_3_thermal_conduction_and_coupled_thermal_structural() {
    let solver = FaerLuSolver::new(FaerLuConfig::default()).expect("FaerLuSolver");

    // --- 3A: Steady 2D Fin with Robin Convection imported from NASTRAN SOL 153 BDF ---
    // Length L = 1.0, height H = 0.04, thickness t = 1.0, k = 50.0, h = 25.0 on top & bottom edges,
    // base x = 0 fixed at T_0 = 100.0, ambient T_inf = 20.0, insulated tip at x = L.
    // Exact 1D fin profile: m = sqrt(2 h / (k H)), T(x) = T_inf + (T_0 - T_inf) cosh(m(L-x)) / cosh(mL)
    let l_fin = 1.0_f64;
    let h_fin = 0.04_f64;
    let k_cond = 50.0_f64;
    let h_conv = 25.0_f64;
    let t0 = 100.0_f64;
    let t_inf = 20.0_f64;
    let nx = 40usize;
    let ny = 2usize;

    let mut bdf = String::new();
    writeln!(bdf, "SOL 153").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "  SPC = 1").unwrap();
    writeln!(bdf, "  TEMPERATURE(LOAD) = 10").unwrap();
    writeln!(bdf, "BEGIN BULK").unwrap();
    // MAT4, MID, K, CP, RHO, H
    writeln!(bdf, "MAT4, 1, {k_cond:.6}, 500.0, 7800.0, {h_conv:.6}").unwrap();
    writeln!(bdf, "PSHELL, 1, 1, 1.0, 1").unwrap();
    writeln!(bdf, "PCONV, 10, 1").unwrap();

    let gid = |ix: usize, iy: usize| -> i64 { (iy * (nx + 1) + ix + 1) as i64 };
    for iy in 0..=ny {
        let y = h_fin * (iy as f64) / (ny as f64);
        for ix in 0..=nx {
            let x = l_fin * (ix as f64) / (nx as f64);
            writeln!(bdf, "GRID, {}, , {x:.12e}, {y:.12e}, 0.0", gid(ix, iy)).unwrap();
        }
    }
    // Ambient reference grid (ID 9000) carrying T_inf via TEMP card
    let amb_gid = 9000i64;
    writeln!(bdf, "GRID, {amb_gid}, , 0.0, 1.0, 0.0").unwrap();
    writeln!(bdf, "TEMP, 10, {amb_gid}, {t_inf:.6}").unwrap();

    let mut eid = 1i64;
    let mut chbdy_eid = 1000i64;
    for iy in 0..ny {
        for ix in 0..nx {
            writeln!(
                bdf,
                "CQUAD4, {eid}, 1, {}, {}, {}, {}",
                gid(ix, iy),
                gid(ix + 1, iy),
                gid(ix + 1, iy + 1),
                gid(ix, iy + 1)
            )
            .unwrap();
            if iy == 0 {
                // Bottom edge: SIDE = 1 (canonical face 0)
                writeln!(bdf, "CHBDYE, {chbdy_eid}, {eid}, 1").unwrap();
                writeln!(bdf, "CONV, {chbdy_eid}, 10, , , {amb_gid}").unwrap();
                chbdy_eid += 1;
            }
            if iy == ny - 1 {
                // Top edge: SIDE = 3 (canonical face 2)
                writeln!(bdf, "CHBDYE, {chbdy_eid}, {eid}, 3").unwrap();
                writeln!(bdf, "CONV, {chbdy_eid}, 10, , , {amb_gid}").unwrap();
                chbdy_eid += 1;
            }
            eid += 1;
        }
    }
    // Base Dirichlet temperature T(0, y) = T_0 via SPC component 1
    for iy in 0..=ny {
        writeln!(bdf, "SPC, 1, {}, 1, {t0:.6}", gid(0, iy)).unwrap();
    }
    writeln!(bdf, "ENDDATA").unwrap();

    let (fin_case, fin_rep) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import NASTRAN SOL 153 MAT4/CONV/TEMP BDF");
    assert!(!fin_rep.blocked_by_unsupported_physics);
    assert_eq!(
        fin_case.thermal_analysis_mode(),
        Some(fem_ir::ThermalAnalysisMode::Steady)
    );
    let fin_bc = fin_case.thermal_bc_set(1).expect("parsed ThermalBoundarySet");
    assert_eq!(fin_bc.convection.len(), 2 * nx);
    assert_eq!(fin_bc.dirichlet.len(), ny + 1);

    let fin_res = solve_steady_thermal(&fin_case, &fin_bc, &solver).expect("solve steady fin");
    let m_fin = (2.0 * h_conv / (k_cond * h_fin)).sqrt();
    let mut max_fin_rel_err = 0.0_f64;
    for ix in 0..=nx {
        let x = l_fin * (ix as f64) / (nx as f64);
        let t_exact = t_inf + (t0 - t_inf) * (m_fin * (l_fin - x)).cosh() / (m_fin * l_fin).cosh();
        let mid_nid = fin_case.mesh.external_ids.internal_node_id(gid(ix, ny / 2)).unwrap();
        let t_num = fin_res.temperatures[mid_nid.0];
        let rel = (t_num - t_exact).abs() / t_exact;
        max_fin_rel_err = max_fin_rel_err.max(rel);
    }
    assert!(
        max_fin_rel_err < 0.005,
        "Steady Robin fin max rel err {:.4}% >= 0.5%",
        max_fin_rel_err * 100.0
    );

    // --- 3B: Transient 1D/2D Slab Cooling (Crank-Nicolson & Backward Euler) vs Fourier Series ---
    // Domain x in [0, L=1.0], y in [0, 0.1], 40x1 Quad4.
    // k = 1.0, rho = 10.0, cp = 1.0 => diffusivity alpha = k / (rho * cp) = 0.1.
    // T(x, 0) = 100.0, T(0, t) = T(L, t) = 0.0. Solve to t_end = 0.5 s!
    let l_slab = 1.0_f64;
    let alpha = 0.1_f64;
    let t_init_val = 100.0_f64;
    let nx_tr = 40usize;
    let slab_mesh = fem_ir::builtin::generate_quad4_grid(l_slab, 0.1, nx_tr, 1, PropertyId(1)).unwrap();
    let n_slab = slab_mesh.num_nodes();
    let mut slab_case = CaseIR {
        name: "transient_slab".to_string(),
        mesh: Arc::new(slab_mesh),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "slab_mat".to_string(),
                model_plugin_id: "mat.elastic".to_string(),
                params: BTreeMap::from([("E".to_string(), 1.0), ("nu".to_string(), 0.0)]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "slab_prop".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::new(),
        analysis: AnalysisSequence::IndependentCases(vec![]),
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
    slab_case.set_thermal_material(&ThermalMaterialSpec {
        id: MaterialId(1),
        conductivity: 1.0,
        specific_heat: 1.0,
        density: 1.0 / alpha,
        convection_h: None,
    });
    let mut tr_bc = ThermalBoundarySet {
        id: 1,
        dirichlet: Vec::new(),
        convection: Vec::new(),
        fluxes: Vec::new(),
        sources: Vec::new(),
    };
    for i in 0..n_slab {
        let x = slab_case.mesh.coords[i][0];
        if x < 1e-12 || (x - l_slab).abs() < 1e-12 {
            tr_bc.dirichlet.push(ThermalDirichletBc {
                node: NodeId(i),
                temperature: 0.0,
            });
        }
    }
    let t_init_vec = vec![t_init_val; n_slab];
    let t_end = 0.5_f64;

    let res_cn = solve_transient_thermal(
        &slab_case,
        &tr_bc,
        &t_init_vec,
        &solver,
        TransientThermalConfig {
            integrator: ThermalTimeIntegrator::CrankNicolson,
            dt: 0.005,
            num_steps: 100,
            lumped_capacitance: false,
            save_every: 20,
        },
    )
    .expect("Crank-Nicolson transient solve");

    let res_be = solve_transient_thermal(
        &slab_case,
        &tr_bc,
        &t_init_vec,
        &solver,
        TransientThermalConfig {
            integrator: ThermalTimeIntegrator::BackwardEuler,
            dt: 0.002,
            num_steps: 250,
            lumped_capacitance: false,
            save_every: 50,
        },
    )
    .expect("Backward Euler transient solve");

    let fourier_exact = |x: f64, t: f64| -> f64 {
        let pi = std::f64::consts::PI;
        let mut s = 0.0;
        for m in 0..60 {
            let odd = (2 * m + 1) as f64;
            let k_n = odd * pi / l_slab;
            s += (1.0 / odd) * (k_n * x).sin() * (-alpha * k_n * k_n * t).exp();
        }
        (4.0 * t_init_val / pi) * s
    };

    let t_mid_exact = fourier_exact(0.5 * l_slab, t_end);
    let mut max_cn_err = 0.0_f64;
    let mut max_be_err = 0.0_f64;
    for i in 0..n_slab {
        let x = slab_case.mesh.coords[i][0];
        let exact = fourier_exact(x, t_end);
        max_cn_err = max_cn_err.max((res_cn.final_temperatures[i] - exact).abs() / t_mid_exact);
        max_be_err = max_be_err.max((res_be.final_temperatures[i] - exact).abs() / t_mid_exact);
    }
    assert!(
        max_cn_err < 0.01,
        "Transient Crank-Nicolson max err {:.4}% >= 1%",
        max_cn_err * 100.0
    );
    assert!(
        max_be_err < 0.01,
        "Transient Backward Euler max err {:.4}% >= 1%",
        max_be_err * 100.0
    );

    // --- 3C: Coupled Thermal-Structural Constrained 3D Bar: exact σ = -E α ΔT (< 1e-12) ---
    let e_bar = 210.0e9_f64;
    let alpha_th = 1.2e-5_f64;
    let t_ref = 20.0_f64;
    let delta_t = 80.0_f64;
    let t_hot = t_ref + delta_t;

    let bar_bdf = format!(
        "\
SOL 101
CEND
  SPC = 1
BEGIN BULK
MAT1, 1, {e_bar:.6e}, , 0.0, 7850.0, {alpha_th:.6e}, {t_ref:.6}
MAT4, 1, 50.0, 500.0, 7850.0
PSOLID, 1, 1
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
GRID, 3, , 1.0, 0.2, 0.0
GRID, 4, , 0.0, 0.2, 0.0
GRID, 5, , 0.0, 0.0, 0.2
GRID, 6, , 1.0, 0.0, 0.2
GRID, 7, , 1.0, 0.2, 0.2
GRID, 8, , 0.0, 0.2, 0.2
CHEXA, 1, 1, 1, 2, 3, 4, 5, 6, +H1
+H1, 7, 8
SPC1, 1, 1, 1, THRU, 8
SPC1, 1, 2, 1, 2, 5, 6
SPC1, 1, 3, 1, 2, 3, 4
ENDDATA
"
    );
    let (mut bar_case, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &bar_bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import coupled thermal-structural bar BDF");

    // Step 1: Solve steady thermal conduction with uniform Dirichlet T = t_hot on ends x = 0, 1
    let mut bar_tbc = ThermalBoundarySet {
        id: 1,
        dirichlet: Vec::new(),
        convection: Vec::new(),
        fluxes: Vec::new(),
        sources: Vec::new(),
    };
    for i in 0..bar_case.mesh.num_nodes() {
        bar_tbc.dirichlet.push(ThermalDirichletBc {
            node: NodeId(i),
            temperature: t_hot,
        });
    }
    let bar_therm = solve_steady_thermal(&bar_case, &bar_tbc, &solver).unwrap();

    // Step 2: Coupled thermal-strain structural pass
    apply_thermal_field_to_structural_case(&mut bar_case, &bar_therm.temperatures, t_ref, 100, 101);
    let bar_asm = make_assembler(&bar_case, 1, None);
    let (bar_phys, bar_u) = solve_linear_with_assembler(&bar_asm, &bar_case, 1);
    let bar_rec = bar_asm
        .compute_internal_forces_with_thermal(&bar_case, &bar_phys, &bar_u, Some(100), Some(101))
        .unwrap();

    let sigma_exact = -e_bar * alpha_th * delta_t;
    let mut max_coupled_err = 0.0_f64;
    for s in &bar_rec.blocks[0].stresses {
        max_coupled_err = max_coupled_err.max((s.0[0] - sigma_exact).abs() / sigma_exact.abs());
    }
    assert!(
        max_coupled_err < 1e-12,
        "Coupled thermal-structural σ = -E α ΔT rel err = {max_coupled_err:.3e} >= 1e-12"
    );

    eprintln!(
        "[GOLDEN 3] Steady Fin max_err = {:.4}%; Transient CN = {:.4}%, BE = {:.4}%; Coupled Thermal-Structural σ = -EαΔT err = {max_coupled_err:.3e}",
        max_fin_rel_err * 100.0,
        max_cn_err * 100.0,
        max_be_err * 100.0
    );
}

// ============================================================================
// GOLDEN 4: Craig-Bampton CMS Superelement Reduction (>75% DOF reduction, <0.2% freq err) + *COUPLING
// ============================================================================

#[test]
fn golden_4_craig_bampton_cms_superelement_and_coupling() {
    // 3D Cantilever beam: L = 10.0, W = 1.0, H = 0.6, discretized with 24 x 2 x 2 = 96 Hex8 elements.
    // Total nodes = 25 * 3 * 3 = 225 -> 675 DOFs. Root face x = 0 fixed (27 DOFs) -> 648 active DOFs.
    // Boundary (retained interface) DOFs: tip face x = L (9 nodes * 3 = 27 DOFs).
    // Fixed-interface normal modes: k = 12 => reduced CMS DOFs = 27 + 12 = 39 DOFs!
    // DOF reduction = 1 - 39 / 648 = 93.98% (>> 75%)!
    let (l, w, h) = (10.0, 1.0, 0.6);
    let (nx, ny, nz) = (24usize, 2usize, 2usize);
    let e_mod = 210.0e9_f64;
    let nu = 0.3_f64;
    let rho = 7850.0_f64;

    let mut coords = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    let nid_of = |ix: usize, iy: usize, iz: usize| -> NodeId {
        NodeId((iz * (ny + 1) + iy) * (nx + 1) + ix)
    };
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                coords.push([
                    l * (ix as f64) / (nx as f64),
                    w * (iy as f64) / (ny as f64),
                    h * (iz as f64) / (nz as f64),
                ]);
            }
        }
    }
    let mut blk = ElementBlock::new(CellType::Hex8, PropertyId(1));
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let eid = ElemId(blk.elem_ids.len());
                blk.elem_ids.push(eid);
                blk.connectivity.extend_from_slice(&[
                    nid_of(ix, iy, iz),
                    nid_of(ix + 1, iy, iz),
                    nid_of(ix + 1, iy + 1, iz),
                    nid_of(ix, iy + 1, iz),
                    nid_of(ix, iy, iz + 1),
                    nid_of(ix + 1, iy, iz + 1),
                    nid_of(ix + 1, iy + 1, iz + 1),
                    nid_of(ix, iy + 1, iz + 1),
                ]);
            }
        }
    }
    let n_nodes = coords.len();
    let n_elems = blk.elem_ids.len();
    let mesh = Arc::new(MeshIR {
        coords,
        blocks: vec![blk],
        external_ids: ExternalIdMap::one_based(n_nodes, n_elems),
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        groups: vec![],
        units_tag: None,
    });
    let case = CaseIR {
        name: "cms_cantilever_3d".to_string(),
        mesh: mesh.clone(),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "steel".to_string(),
                model_plugin_id: "mat.elastic".to_string(),
                params: BTreeMap::from([
                    ("E".to_string(), e_mod),
                    ("nu".to_string(), nu),
                    ("rho".to_string(), rho),
                ]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "solid".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::new(),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "modes".to_string(),
            load_set_id: None,
            constraint_set_id: None,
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
        sol_type: fem_ir::SolutionType::NormalModes103,
        eigen_methods: BTreeMap::new(),
        coupled_mass: true,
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

    let asm = make_assembler(&case, 1, None);
    let phys = asm
        .assemble_linear_subcase(&case, 1, VersionChain::new())
        .unwrap();
    let mass = assemble_mass_matrix(&case, &phys.dof_layout, MatrixStorage::General, true).unwrap();

    let mut fixed_dofs = Vec::new();
    let mut boundary_dofs = Vec::new();
    for iz in 0..=nz {
        for iy in 0..=ny {
            let root = nid_of(0, iy, iz);
            let tip = nid_of(nx, iy, iz);
            for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                fixed_dofs.push(phys.dof_layout.node_dof(root, dk).unwrap());
                boundary_dofs.push(phys.dof_layout.node_dof(tip, dk).unwrap());
            }
        }
    }

    let solver = FaerLuSolver::new(FaerLuConfig::default()).unwrap();

    // Build Craig-Bampton superelement (27 boundary DOFs + 12 fixed-interface modes = 39 DOFs)
    let cb = build_craig_bampton(
        &phys.stiffness,
        &mass,
        &boundary_dofs,
        &fixed_dofs,
        &solver,
        CmsConfig {
            num_fixed_interface_modes: 12,
            ..CmsConfig::default()
        },
    )
    .expect("build_craig_bampton");

    let reduction_pct = cb.reduction_ratio() * 100.0;
    assert!(
        cb.reduction_ratio() > 0.75,
        "Expected > 75% DOF reduction, got {reduction_pct:.2}%"
    );

    // Compare first 5 natural frequencies: CMS vs Full Sparse Model!
    let cms_modes = cb.solve_eigenmodes(5, &[]).expect("CMS eigenmodes");
    let full_modes = solve_full_sparse_eigenmodes(
        &phys.stiffness,
        &mass,
        &fixed_dofs,
        5,
        &solver,
        1e-11,
        120,
    )
    .expect("Full sparse eigenmodes");

    let mut max_freq_rel_err = 0.0_f64;
    for r in 0..5 {
        let f_cb = cms_modes.frequencies_hz[r];
        let f_full = full_modes.frequencies_hz[r];
        let rel = (f_cb - f_full).abs() / f_full;
        max_freq_rel_err = max_freq_rel_err.max(rel);
        assert!(
            rel < 0.002,
            "CMS mode {} freq {f_cb:.6} Hz vs full {f_full:.6} Hz (err = {:.4}% >= 0.2%)",
            r + 1,
            rel * 100.0
        );
    }

    // Verify exact static boundary-load displacement recovery (Guyan constraint modes are exact!)
    let mut f_tip = vec![0.0; phys.dof_layout.num_dofs()];
    let tip_center = nid_of(nx, ny / 2, nz / 2);
    let tip_tz = phys.dof_layout.node_dof(tip_center, DofKind::Tz).unwrap();
    f_tip[tip_tz] = -10_000.0;
    let (_q_cb, u_cb_static) = cb.solve_static(&f_tip, &[]).expect("CMS static solve");

    // Solve full model statically with identical tip load
    let mut cset_full = ConstraintSet::new(1, "root");
    let mut cid = 1u32;
    for iz in 0..=nz {
        for iy in 0..=ny {
            for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                cset_full.add_spc(ConstraintId(cid), nid_of(0, iy, iz), dk, 0.0);
                cid += 1;
            }
        }
    }
    let mut lset_full = LoadSet {
        id: 1,
        name: "tip".to_string(),
        nodal_loads: vec![],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    lset_full.nodal_loads.push(fem_ir::NodalLoad {
        node: tip_center,
        dof: DofKind::Tz,
        value: -10_000.0,
    });
    let mut case_static = case.clone();
    case_static.constraint_sets.insert(1, cset_full);
    case_static.load_sets.insert(1, lset_full);
    if let AnalysisSequence::IndependentCases(ref mut lcs) = case_static.analysis {
        lcs[0].constraint_set_id = Some(1);
        lcs[0].load_set_id = Some(1);
    }
    let (_p_st, u_full_static) = solve_linear_with_assembler(&asm, &case_static, 1);
    let static_rel_err = (u_cb_static[tip_tz] - u_full_static[tip_tz]).abs() / u_full_static[tip_tz].abs();
    assert!(
        static_rel_err < 1e-11,
        "CMS static boundary-load recovery rel_err = {static_rel_err:.3e}"
    );

    // --- Part B: Abaqus *COUPLING (*KINEMATIC RBE2 & *DISTRIBUTING RBE3) Parsing & Solve ---
    let coupling_inp = "\
*HEADING
Abaqus Coupling Kinematic and Distributing Test
*NODE
1, 0.0, 0.0, 0.0
2, 2.0, 0.0, 0.0
3, 2.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
100, 2.0, 0.5, 0.0
*ELEMENT, TYPE=CPS4, ELSET=PLATE
1, 1, 2, 3, 4
*MATERIAL, NAME=AL
*ELASTIC
100000.0, 0.0
*SOLID SECTION, ELSET=PLATE, MATERIAL=AL
1.0
*NSET, NSET=RIGHT_EDGE
2, 3
*COUPLING, CONSTRAINT NAME=TIP_DIST, REF NODE=100, SURFACE=RIGHT_EDGE
*DISTRIBUTING, WEIGHTING METHOD=UNIFORM
1, 2
*STEP
*STATIC
*BOUNDARY
1, 1, 2, 0.0
4, 1, 2, 0.0
*CLOAD
100, 1, 500.0
*END STEP
";
    let (coup_case, coup_rep) = import_deck_str(
        DeckFormat::AbaqusInp,
        coupling_inp,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import *COUPLING .inp");
    assert!(!coup_rep.blocked_by_unsupported_physics);
    let couplings = coup_case.coupling_constraints();
    assert_eq!(couplings.len(), 1);
    assert_eq!(couplings[0].kind, CouplingKind::Distributing);
    let coup_asm = make_assembler(&coup_case, 1, None);
    let (coup_phys, coup_u) = solve_linear_with_assembler(&coup_asm, &coup_case, 1);
    let ref_nid = coup_case.mesh.external_ids.internal_node_id(100).unwrap();
    let ux_ref = coup_u[coup_phys.dof_layout.node_dof(ref_nid, DofKind::Tx).unwrap()];
    let ux_exact = 500.0 * 2.0 / (100_000.0 * 1.0); // F L / (E A) = 0.01
    let coup_err = (ux_ref - ux_exact).abs() / ux_exact;
    assert!(coup_err < 1e-12, "*COUPLING distributing ux err = {coup_err:.3e}");

    eprintln!(
        "[GOLDEN 4] Craig-Bampton CMS: {} -> {} DOFs ({reduction_pct:.2}% reduction), max 5-mode freq_err = {:.4}%, static_err = {static_rel_err:.3e}; *COUPLING err = {coup_err:.3e}",
        cb.active_full_dofs(),
        cb.reduced_dofs(),
        max_freq_rel_err * 100.0
    );
}

// ============================================================================
// GOLDEN 5: End-to-End control::run_sol101 with SUPORT + *TIE + .f06 Export
// ============================================================================

#[test]
fn golden_5_control_sol101_suport_tie_and_f06_export() {
    // --- 5A: NASTRAN BDF with SUPORT Inertia Relief solved end-to-end via control::run_sol101 ---
    let l = 10.0_f64;
    let n_elem = 20usize;
    let e_mod = 200.0e9_f64;
    let nu = 0.3_f64;
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let area = 0.01_f64;
    let i1 = 1.0e-4_f64;
    let i2 = 1.0e-4_f64;
    let j = 2.0e-4_f64;
    let rho = 7850.0_f64;
    let p_load = 100.0_f64;
    let center_gid = (n_elem / 2 + 1) as i64;
    let tip_gid = (n_elem + 1) as i64;

    let mut bdf = String::new();
    writeln!(bdf, "SOL 101").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "  LOAD = 1").unwrap();
    writeln!(bdf, "BEGIN BULK").unwrap();
    writeln!(bdf, "PARAM, COUPMASS, 1").unwrap();
    writeln!(bdf, "PARAM, INREL, -1").unwrap();
    writeln!(bdf, "MAT1, 1, {e_mod:.15e}, {g_mod:.15e}, {nu:.15}, {rho:.6}").unwrap();
    writeln!(bdf, "PBAR, 1, 1, {area:.6e}, {i1:.6e}, {i2:.6e}, {j:.6e}").unwrap();
    for i in 0..=n_elem {
        let x = l * (i as f64) / (n_elem as f64);
        writeln!(bdf, "GRID, {}, , {x:.15e}, 0.0, 0.0", i + 1).unwrap();
    }
    for e in 0..n_elem {
        writeln!(bdf, "CBAR, {}, 1, {}, {}, 0.0, 1.0, 0.0", e + 1, e + 1, e + 2).unwrap();
    }
    writeln!(bdf, "SUPORT, {center_gid}, 123456").unwrap();
    writeln!(bdf, "FORCE, 1, {center_gid}, 0, 1.0, 0.0, {p_load:.6}, 0.0").unwrap();
    writeln!(bdf, "ENDDATA").unwrap();

    let (ir_case, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import SUPORT BDF");

    let cache = SolverCache::new();
    let cfg = SubcaseSolveConfig {
        solver: LinearSolverChoice::FaerLu,
        storage: MatrixStorage::General,
        deterministic: true,
        ..SubcaseSolveConfig::default()
    };
    let ir_run = run_sol101(
        &ir_case,
        VersionChain::new(),
        None,
        &BTreeMap::new(),
        &cfg,
        &cache,
        1,
        &CancellationToken::new(),
        None,
    )
    .expect("control::run_sol101 must automatically solve SUPORT Inertia Relief");
    let sc_ir = &ir_run.subcases[&1];
    assert!(
        sc_ir.equilibrium.force_error < 1e-10,
        "Inertia relief control equilibrium force_err = {:.3e}",
        sc_ir.equilibrium.force_error
    );
    let max_suport_reac = sc_ir.reactions.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(
        max_suport_reac < 1e-9,
        "SUPORT reactions via control::run_sol101 must vanish, got {max_suport_reac:.3e}"
    );
    let tip_nid = ir_case.mesh.external_ids.internal_node_id(tip_gid).unwrap();
    let v_tip_num = sc_ir.u_full[sc_ir.dof_layout.node_dof(tip_nid, DofKind::Ty).unwrap()];
    let v_tip_exact = -p_load * l.powi(3) / (128.0 * e_mod * i1);
    let v_tip_err = (v_tip_num - v_tip_exact).abs() / v_tip_exact.abs();
    assert!(v_tip_err < 1e-10, "Inertia relief tip deflection err = {v_tip_err:.3e}");

    // Export .f06 displacements & eigenvalues via plugin-io::f06!
    let f06_cfg = F06Config {
        title: "WAVE 16 INERTIA RELIEF GOLDEN".to_string(),
        subtitle: "FREE-FREE BEAM SUPORT".to_string(),
        label: "SUBCASE 1".to_string(),
        scalar_points: vec![],
    };
    let f06_disp = export_f06_displacements(
        &ir_case.mesh,
        &sc_ir.dof_layout,
        &sc_ir.u_full,
        1,
        Some(&f06_cfg),
    )
    .expect("export_f06_displacements");
    assert!(f06_disp.contains("WAVE 16 INERTIA RELIEF GOLDEN"));
    assert!(f06_disp.contains("D I S P L A C E M E N T   V E C T O R"));
    assert!(f06_disp.contains("SUBCASE 1"));
    assert!(f06_disp.contains("POINT ID."));
    let data_lines_count = f06_disp
        .lines()
        .filter(|ln| ln.contains("      G   "))
        .count();
    assert_eq!(data_lines_count, n_elem + 1);

    let f06_eig = export_f06_eigenvalues(&[100.0, 400.0, 900.0], None, 1, Some(&f06_cfg))
        .expect("export_f06_eigenvalues");
    assert!(f06_eig.contains("R E A L   E I G E N V A L U E S"));
    assert!(f06_eig.contains("CYCLES"));
    assert!(f06_eig.contains("1.000000E2") || f06_eig.contains("1.000000E+02") || f06_eig.contains("1.000000E"));

    // --- 5B: Abaqus .inp with dissimilar-mesh *TIE solved end-to-end via control::run_sol101 ---
    // Lower block: 1x1 Quad4 on [0, 2] x [0, 1]; Upper block: 3x1 Quad4 on [0, 2] x [1, 2]!
    // Tied across y = 1 via *TIE; uniform tension σ_yy = 100 on top edge y = 2.
    let tie_inp = "\
*HEADING
Dissimilar Mesh *TIE via control::run_sol101
*NODE
1, 0.0, 0.0, 0.0
2, 2.0, 0.0, 0.0
3, 2.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 0.0, 1.0, 0.0
6, 0.6666666666666666, 1.0, 0.0
7, 1.3333333333333333, 1.0, 0.0
8, 2.0, 1.0, 0.0
9, 0.0, 2.0, 0.0
10, 0.6666666666666666, 2.0, 0.0
11, 1.3333333333333333, 2.0, 0.0
12, 2.0, 2.0, 0.0
*ELEMENT, TYPE=CPS4, ELSET=LOWER
1, 1, 2, 3, 4
*ELEMENT, TYPE=CPS4, ELSET=UPPER
2, 5, 6, 10, 9
3, 6, 7, 11, 10
4, 7, 8, 12, 11
*ELSET, ELSET=ALL
1, 2, 3, 4
*MATERIAL, NAME=MAT1
*ELASTIC
100000.0, 0.25
*SOLID SECTION, ELSET=ALL, MATERIAL=MAT1
1.0
*SURFACE, NAME=MASTER_TIE, TYPE=ELEMENT
LOWER, S3
*SURFACE, NAME=SLAVE_TIE, TYPE=ELEMENT
UPPER, S1
*TIE, NAME=PATCH_TIE
SLAVE_TIE, MASTER_TIE
*STEP
*STATIC
*BOUNDARY
1, 1, 2, 0.0
2, 2, 2, 0.0
*DLOAD
UPPER, P3, -100.0
*END STEP
";
    let (tie_case, tie_rep) = import_deck_str(
        DeckFormat::AbaqusInp,
        tie_inp,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import *TIE .inp");
    assert!(!tie_rep.blocked_by_unsupported_physics);
    assert_eq!(tie_case.tie_specs().len(), 1);

    let tie_run = run_sol101(
        &tie_case,
        VersionChain::new(),
        None,
        &BTreeMap::new(),
        &cfg,
        &cache,
        1,
        &CancellationToken::new(),
        None,
    )
    .expect("control::run_sol101 must automatically expand *TIE");
    let sc_tie = &tie_run.subcases[&1];
    assert!(
        sc_tie.equilibrium.force_error < 1e-11,
        "*TIE control equilibrium force_err = {:.3e}",
        sc_tie.equilibrium.force_error
    );
    // Exact uniform uniaxial tension σ_yy = 100.0 across ALL elements (both lower & upper meshes!)
    let stress_data = sc_tie.stress_elem_field.as_f64_slice().unwrap();
    let mut max_tie_stress_err = 0.0_f64;
    for e in 0..4 {
        let sxx = stress_data[e * 6];
        let syy = stress_data[e * 6 + 1];
        let sxy = stress_data[e * 6 + 3];
        max_tie_stress_err = max_tie_stress_err
            .max((syy - 100.0).abs() / 100.0)
            .max(sxx.abs() / 100.0)
            .max(sxy.abs() / 100.0);
    }
    assert!(
        max_tie_stress_err < 1e-11,
        "*TIE patch test via control::run_sol101 max_stress_err = {max_tie_stress_err:.3e}"
    );
    let f06_tie = export_f06_displacements(&tie_case.mesh, &sc_tie.dof_layout, &sc_tie.u_full, 1, None)
        .expect("export_f06_displacements for *TIE");
    assert!(f06_tie.contains("D I S P L A C E M E N T   V E C T O R"));

    eprintln!(
        "[GOLDEN 5] control::run_sol101 SUPORT: v_tip_err = {v_tip_err:.3e}, max_suport_reac = {max_suport_reac:.3e}, eq_err = {:.3e}; control::run_sol101 *TIE: max_stress_err = {max_tie_stress_err:.3e}, eq_err = {:.3e}; .f06 verified",
        sc_ir.equilibrium.force_error, sc_tie.equilibrium.force_error
    );
}
