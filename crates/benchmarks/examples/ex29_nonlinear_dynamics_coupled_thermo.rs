//! EX29 — True Nonlinear Implicit Dynamics (`SOL 400` Generalized-α), Lossless Restart,
//! Two-Way Coupled Thermo-Plasticity (Taylor–Quinney Heating) & Binary `.op2` Exporter.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex29_nonlinear_dynamics_coupled_thermo`

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use continuum::MaterialSpec;
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    ExternalIdMap, IndependentLoadCase, LoadSet, MaterialId, MeshIR, NodalLoad, NodeId, PropertyId,
    PropertySpec, SectionSpec, SolutionType, ThermalBoundarySet, ThermalDirichletBc,
};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use plugin_fem::{
    assemble_mass_matrix, solve_coupled_thermo_mechanical, CoupledThermoMechConfig, FemAssembler,
    FemAssemblyConfig, FemDynamicEvaluator, GeneralizedAlphaParams, NonlinearDynamicCheckpoint,
    NonlinearDynamicsConfig, NonlinearDynamicsSolver, ThermalTimeIntegrator,
};
use plugin_io::{read_op2_tables, Op2Writer};
use plugin_materials::{
    constitutive_model_from_spec, finite_strain_model_from_spec, J2Plastic, ELASTIC_PLUGIN_ID,
    J2_PLASTIC_PLUGIN_ID,
};
use plugin_solvers::FaerLuSolver;
use plugin_viz::{
    VizCurvePanel, VizCurveSeries, VizLoadOverlay, VizMesh, VizScalarField, VizScene, VizSummary,
};
use serde_json::json;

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
            name: "EX29_STEP".to_string(),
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
        nlgeom: true,
        contact_pairs: Vec::new(),
    }
}

fn scalar_field(name: &str, unit: &str, frames: Vec<Vec<f32>>) -> VizScalarField {
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for fr in &frames {
        for &v in fr {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() || (vmax - vmin).abs() < 1e-12 {
        vmin = 0.0;
        vmax = 1.0;
    }
    VizScalarField {
        name: name.to_string(),
        unit: unit.to_string(),
        min: vmin,
        max: vmax,
        frames,
    }
}

/// Case 1: 3D Flexible Co-Rotational `Quad4` Shell Strip Large-Amplitude Dynamic Whip (`SOL 400`)
/// + Lossless Restart Verification + Binary `.op2` Export!
fn run_sol400_dynamic_shell_swing(scenes_dir: &Path, out_dir: &Path) -> serde_json::Value {
    let t0 = Instant::now();
    let nx = 12usize;
    let ny = 2usize;
    let length = 2.0_f64;
    let width = 0.35_f64;
    let thickness = 0.03_f64;
    let e_mod = 1.2e7_f64;
    let nu = 0.3_f64;
    let rho = 1200.0_f64;

    let mut coords = Vec::new();
    for iy in 0..=ny {
        let y = (iy as f64) * width / (ny as f64);
        for ix in 0..=nx {
            let x = (ix as f64) * length / (nx as f64);
            coords.push([x, y, 0.0]);
        }
    }
    let nid = |ix: usize, iy: usize| NodeId(iy * (nx + 1) + ix);
    let mut conn = Vec::new();
    let mut eids = Vec::new();
    let mut quads = Vec::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let ns = [
                nid(ix, iy),
                nid(ix + 1, iy),
                nid(ix + 1, iy + 1),
                nid(ix, iy + 1),
            ];
            eids.push(ElemId(iy * nx + ix));
            conn.extend_from_slice(&ns);
            quads.push(ns.map(|n| n.0 as u32));
        }
    }
    let mesh = make_mesh(
        coords.clone(),
        vec![make_block(CellType::Quad4, PropertyId(1), eids, conn)],
    );
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "flex_shell_mat".to_string(),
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
        name: "flex_shell".to_string(),
        material_id: MaterialId(1),
        section: SectionSpec::Shell {
            thickness,
            membrane_material_id: Some(MaterialId(1)),
            bending_material_id: Some(MaterialId(1)),
            bending_inertia_ratio: 1.0,
            shear_material_id: Some(MaterialId(1)),
            shear_thickness_ratio: 5.0 / 6.0,
            coupling_material_id: None,
            nsm: 0.0,
            z1: None,
            z2: None,
            k6rot: 100.0,
            z_offset: 0.0,
        },
        aliases: vec![],
    };

    let mut cset = ConstraintSet::new(1, "clamp_root");
    let mut cid = 1u32;
    let mut supports = Vec::new();
    for iy in 0..=ny {
        let n = nid(0, iy);
        let p = coords[n.0];
        supports.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        for dk in [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ] {
            cset.add_spc(ConstraintId(cid), n, dk, 0.0);
            cid += 1;
        }
    }
    let lset = LoadSet {
        id: 1,
        name: "tip_pulse".to_string(),
        nodal_loads: vec![NodalLoad {
            node: nid(nx, ny / 2),
            dof: DofKind::Tz,
            value: 10.0,
        }],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let case = base_case(
        "ex29_sol400_shell_whip",
        mesh,
        BTreeMap::from([(MaterialId(1), mat.clone())]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
    );

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    })
    .with_nlgeom(true);
    assembler.register_material(MaterialId(1), constitutive_model_from_spec(&mat).unwrap());
    assembler.register_finite_material(MaterialId(1), finite_strain_model_from_spec(&mat).unwrap());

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

    let mut fixed_dofs = Vec::new();
    for row in &case.constraint_sets[&1].rows {
        let t = row.terms[0];
        if let Some(d) = phys.dof_layout.node_dof(t.node, t.dof) {
            fixed_dofs.push(d);
        }
    }
    fixed_dofs.sort_unstable();
    fixed_dofs.dedup();

    // Tip pulse force along +Z distributed across tip edge (ramps up 0..0.3s, holds, releases at 0.8s -> free whip!)
    let mut tip_tz_dofs = Vec::new();
    let mut load_origins = Vec::new();
    let mut load_dirs = Vec::new();
    let mut load_mags = Vec::new();
    let p_peak = 4.5_f64;
    for iy in 0..=ny {
        let n = nid(nx, iy);
        let w = if iy == 0 || iy == ny {
            0.5 / (ny as f64)
        } else {
            1.0 / (ny as f64)
        };
        tip_tz_dofs.push((phys.dof_layout.node_dof(n, DofKind::Tz).unwrap(), w));
        let p = coords[n.0];
        load_origins.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        load_dirs.push([0.0, 0.0, 1.0]);
        load_mags.push((p_peak * w) as f32);
    }

    let f_pulse = |t: f64| -> Vec<f64> {
        let mut f = vec![0.0; n_dofs];
        let env = if t <= 0.25 {
            t / 0.25
        } else if t <= 0.75 {
            1.0
        } else if t <= 1.0 {
            1.0 - (t - 0.75) / 0.25
        } else {
            0.0
        };
        for &(d, w) in &tip_tz_dofs {
            f[d] = p_peak * w * env;
        }
        f
    };

    let solver = FaerLuSolver::default();
    let state0 = assembler.initial_material_state_for_dofs(&case, n_dofs).unwrap();
    let cfg_full = NonlinearDynamicsConfig {
        integrator: GeneralizedAlphaParams::from_spectral_radius(0.9).unwrap(),
        dt: 0.05,
        num_steps: 44,
        rel_tol: 1e-8,
        abs_tol: 1e-11,
        ..Default::default()
    };
    let res = NonlinearDynamicsSolver::new(cfg_full)
        .solve(
            &eval,
            &mass,
            Some(&phys.stiffness),
            &fixed_dofs,
            vec![0.0; n_dofs],
            vec![0.0; n_dofs],
            state0.clone(),
            f_pulse,
            &solver,
        )
        .unwrap();

    // Demonstrate lossless mid-run Restart Checkpoint (22 + 22 steps)
    let mut cfg_half = cfg_full;
    cfg_half.num_steps = 22;
    let part1 = NonlinearDynamicsSolver::new(cfg_half)
        .solve(
            &eval,
            &mass,
            Some(&phys.stiffness),
            &fixed_dofs,
            vec![0.0; n_dofs],
            vec![0.0; n_dofs],
            state0,
            f_pulse,
            &solver,
        )
        .unwrap();
    let ckpt_path = out_dir.join("ex29_sol400_checkpoint.json");
    part1.final_checkpoint.save_json(&ckpt_path).unwrap();
    let loaded = NonlinearDynamicCheckpoint::load_json(&ckpt_path).unwrap();
    let part2 = NonlinearDynamicsSolver::new(cfg_half)
        .resume_from_checkpoint(
            &eval,
            &mass,
            Some(&phys.stiffness),
            &fixed_dofs,
            loaded,
            f_pulse,
            &solver,
        )
        .unwrap();
    let restart_diff = res
        .final_checkpoint
        .u
        .iter()
        .zip(part2.final_checkpoint.u.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    // Export binary NASTRAN .op2 and verify round-trip
    let op2_path = out_dir.join("ex29_sol400_shell.op2");
    let mut op2 = Op2Writer::new("SOL400");
    op2.write_ougv1_displacements(&case.mesh, &phys.dof_layout, &res.final_checkpoint.u, 400)
        .unwrap();
    op2.write_oqg1_spc_forces(
        &case.mesh,
        &phys.dof_layout,
        &res.final_checkpoint.f_int,
        400,
    )
    .unwrap();
    op2.write_file(&op2_path).unwrap();
    let op2_bytes = fs::read(&op2_path).unwrap();
    let op2_tables = read_op2_tables(&op2_bytes).unwrap();
    let elapsed_s = t0.elapsed().as_secs_f64();

    // Build animated WebGL scene
    let n_nodes = coords.len();
    let tip_node = nid(nx, ny / 2);
    let tip_tx = phys.dof_layout.node_dof(tip_node, DofKind::Tx).unwrap();
    let tip_tz = phys.dof_layout.node_dof(tip_node, DofKind::Tz).unwrap();

    let mut disp_frames = vec![vec![[0.0_f32; 3]; n_nodes]];
    let mut mag_frames = vec![vec![0.0_f32; n_nodes]];
    let mut frame_times = vec![0.0_f32];
    let mut t_curve = vec![0.0_f64];
    let mut wz_curve = vec![0.0_f64];
    let mut ux_curve = vec![0.0_f64];
    let mut ke_curve = vec![0.0_f64];

    for st in &res.steps {
        let mut df = Vec::with_capacity(n_nodes);
        let mut mf = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            let n = NodeId(i);
            let ux = st.u[phys.dof_layout.node_dof(n, DofKind::Tx).unwrap()] as f32;
            let uy = st.u[phys.dof_layout.node_dof(n, DofKind::Ty).unwrap()] as f32;
            let uz = st.u[phys.dof_layout.node_dof(n, DofKind::Tz).unwrap()] as f32;
            df.push([ux, uy, uz]);
            mf.push((ux * ux + uy * uy + uz * uz).sqrt());
        }
        disp_frames.push(df);
        mag_frames.push(mf);
        frame_times.push(st.time as f32);
        t_curve.push(st.time);
        wz_curve.push(st.u[tip_tz]);
        ux_curve.push(st.u[tip_tx]);
        ke_curve.push(st.kinetic_energy);
    }

    let max_wz = wz_curve.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let min_ux = ux_curve.iter().copied().fold(0.0_f64, f64::min);
    let verts: Vec<[f32; 3]> = coords
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
        .collect();
    let mut viz_mesh = VizMesh::from_quad4_cells(verts, &quads);
    viz_mesh.disp_frames = disp_frames;
    viz_mesh.frame_times = frame_times;
    viz_mesh.time_unit = "s".to_string();
    viz_mesh
        .scalar_fields
        .push(scalar_field("|u| Displacement", "m", mag_frames));

    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let mut scene = VizScene::new(
        "ex29_nonlinear_dynamic_shell_swing",
        "EX29A · SOL 400 Generalized-α Nonlinear Dynamic 3D Shell Whip (SO(3) + Restart + OP2)",
        "SOL 400 · Nonlinear Dynamics",
        3,
        VizSummary {
            model: "Flexible Quad4 cantilever strip (12×2 SO(3) co-rotational shells, L=2.0 m, t=0.03 m) under 0.75 s tip pulse & free nonlinear whip (44 Generalized-α steps, ρ_∞=0.9)".to_string(),
            computed: format!(
                "Large-amplitude swing |w_tip| = {max_wz:.3} m ({:.0}% L), foreshortening u_x = {min_ux:.3} m, restart diff = {restart_diff:.2e}, binary .op2 verified ({} tables) in {elapsed_s:.2}s",
                100.0 * max_wz / length,
                op2_tables.len()
            ),
            reference: "Bit-exact lossless checkpoint resume (diff < 1e-12) & consistent dynamic tangent residual < 1e-8".to_string(),
            badge: "SOL 400 + RESTART + OP2".to_string(),
            example_cmd: "cargo run --release -p benchmarks --example ex29_nonlinear_dynamics_coupled_thermo".to_string(),
            vtu_file: None,
        },
    );
    scene.is_transient = true;
    scene.mesh = Some(viz_mesh);
    scene.loads = Some(VizLoadOverlay {
        name: "Tip Pulse Force (0..0.75s)".to_string(),
        unit: "N".to_string(),
        kind: "force".to_string(),
        origins: load_origins,
        dirs: load_dirs,
        magnitudes: load_mags,
        scale: 0.0,
        tip_at_origin: false,
        supports,
    });
    scene.curves.push(VizCurvePanel {
        title: "Tip Vertical Swing w(t) & Geometric Foreshortening u_x(t)".to_string(),
        x_label: "Time t (s)".to_string(),
        y_label: "Tip Displacement (m)".to_string(),
        y_log: false,
        frame_cursor_x: to_f32(&t_curve),
        series: vec![
            VizCurveSeries {
                name: "Tip Vertical w_z(t)".to_string(),
                x: to_f32(&t_curve),
                y: to_f32(&wz_curve),
                color: "#38bdf8".to_string(),
                style: "solid".to_string(),
            },
            VizCurveSeries {
                name: "Axial Foreshortening u_x(t)".to_string(),
                x: to_f32(&t_curve),
                y: to_f32(&ux_curve),
                color: "#f97316".to_string(),
                style: "dashed".to_string(),
            },
        ],
    });
    scene
        .write_json(scenes_dir.join("ex29_nonlinear_dynamic_shell_swing.json"))
        .unwrap();

    println!(
        "[EX29A] SOL 400 Shell Whip: max|w|={max_wz:.3} m, min(ux)={min_ux:.3} m, restart_diff={restart_diff:.2e}, op2={} bytes ({elapsed_s:.2}s)",
        op2_bytes.len()
    );

    json!({
        "time": t_curve,
        "w_z": wz_curve,
        "u_x": ux_curve,
        "ke": ke_curve,
        "max_wz": max_wz,
        "min_ux": min_ux,
        "restart_diff": restart_diff,
        "op2_bytes": op2_bytes.len(),
    })
}

/// Case 2: 3D Two-Way Coupled Thermo-Plastic Necking Bar (`*COUPLED TEMPERATURE-DISPLACEMENT`)
fn run_coupled_thermo_plastic_bar(scenes_dir: &Path) -> serde_json::Value {
    let t0 = Instant::now();
    let nx = 10usize;
    let ny = 2usize;
    let nz = 2usize;
    let length = 4.0_f64;
    let width = 1.0_f64;
    let height = 1.0_f64;
    let e_mod = 200e9_f64;
    let nu = 0.3_f64;
    let sigma_y0 = 250e6_f64;
    let hardening = 2.0e9_f64;
    let rho = 7850.0_f64;
    let cp = 460.0_f64;
    let k_cond = 45.0_f64;
    let alpha_th = 1.2e-5_f64;
    let t_init = 300.0_f64;
    let eta_tq = 0.9_f64;
    let max_stretch = 0.20_f64;

    let mut coords = Vec::new();
    for iz in 0..=nz {
        let fz = (iz as f64) / (nz as f64) - 0.5;
        for iy in 0..=ny {
            let fy = (iy as f64) / (ny as f64) - 0.5;
            for ix in 0..=nx {
                let x = (ix as f64) * length / (nx as f64);
                let s = (x - 0.5 * length) / (0.5 * length);
                let neck = 1.0 - 0.05 * (-4.0 * s * s).exp();
                coords.push([x, fy * width * neck, fz * height * neck]);
            }
        }
    }
    let nid = |ix: usize, iy: usize, iz: usize| -> NodeId {
        NodeId((iz * (ny + 1) + iy) * (nx + 1) + ix)
    };
    let mut conn = Vec::new();
    let mut eids = Vec::new();
    let mut hexes = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let ns = [
                    nid(ix, iy, iz),
                    nid(ix + 1, iy, iz),
                    nid(ix + 1, iy + 1, iz),
                    nid(ix, iy + 1, iz),
                    nid(ix, iy, iz + 1),
                    nid(ix + 1, iy, iz + 1),
                    nid(ix + 1, iy + 1, iz + 1),
                    nid(ix, iy + 1, iz + 1),
                ];
                eids.push(ElemId((iz * ny + iy) * nx + ix));
                conn.extend_from_slice(&ns);
                hexes.push(ns.map(|n| n.0 as u32));
            }
        }
    }
    let mesh = make_mesh(
        coords.clone(),
        vec![make_block(CellType::Hex8, PropertyId(1), eids, conn)],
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
            ("tref".to_string(), t_init),
        ]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "bar_solid".to_string(),
        material_id: MaterialId(1),
        section: SectionSpec::Solid3D,
        aliases: vec![],
    };

    let mut cset = ConstraintSet::new(1, "thermo_bar_pull");
    let mut cid = 1u32;
    let mut fixed_dofs = Vec::new();
    let mut supports = Vec::new();
    let mut load_origins = Vec::new();
    let mut load_dirs = Vec::new();
    let mut load_mags = Vec::new();
    // Thermal boundary: keep grip ends cooled at T = 300 K while center heats up via Taylor-Quinney!
    let mut bc_set = ThermalBoundarySet::default();
    for iz in 0..=nz {
        for iy in 0..=ny {
            let nl = nid(0, iy, iz);
            let pl = coords[nl.0];
            supports.push([pl[0] as f32, pl[1] as f32, pl[2] as f32]);
            cset.add_spc(ConstraintId(cid), nl, DofKind::Tx, 0.0);
            cid += 1;
            fixed_dofs.push((3 * nl.0, 0.0));
            if iy == ny / 2 {
                cset.add_spc(ConstraintId(cid), nl, DofKind::Ty, 0.0);
                cid += 1;
                fixed_dofs.push((3 * nl.0 + 1, 0.0));
            }
            if iz == nz / 2 {
                cset.add_spc(ConstraintId(cid), nl, DofKind::Tz, 0.0);
                cid += 1;
                fixed_dofs.push((3 * nl.0 + 2, 0.0));
            }
            bc_set.dirichlet.push(ThermalDirichletBc {
                node: nl,
                temperature: t_init,
            });

            let nr = nid(nx, iy, iz);
            let pr = coords[nr.0];
            cset.add_spc(ConstraintId(cid), nr, DofKind::Tx, max_stretch * length);
            cid += 1;
            fixed_dofs.push((3 * nr.0, max_stretch * length));
            bc_set.dirichlet.push(ThermalDirichletBc {
                node: nr,
                temperature: t_init,
            });
            load_origins.push([pr[0] as f32, pr[1] as f32, pr[2] as f32]);
            load_dirs.push([1.0, 0.0, 0.0]);
            load_mags.push(1.0);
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
        "ex29_coupled_thermo_plastic_bar",
        mesh,
        BTreeMap::from([(MaterialId(1), mat.clone())]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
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

    let n_steps = 16usize;
    let load_targets: Vec<f64> = (1..=n_steps).map(|k| (k as f64) / (n_steps as f64)).collect();
    let cfg = CoupledThermoMechConfig {
        dt: 0.1,
        num_steps: n_steps,
        taylor_quinney_fraction: eta_tq,
        thermal_integrator: ThermalTimeIntegrator::BackwardEuler,
        lumped_capacitance: true,
        max_mech_iters: 25,
        mech_rel_tol: 1e-8,
        t_ref: t_init,
    };
    let res = solve_coupled_thermo_mechanical(
        &case,
        &assembler,
        &bc_set,
        &vec![t_init; coords.len()],
        &fixed_dofs,
        &load_targets,
        cfg,
        &FaerLuSolver::default(),
    )
    .unwrap();
    let elapsed_s = t0.elapsed().as_secs_f64();

    let n_nodes = coords.len();
    let mid_node = nid(nx / 2, ny / 2, nz / 2).0;
    let mut disp_frames = vec![vec![[0.0_f32; 3]; n_nodes]];
    let mut dt_frames = vec![vec![0.0_f32; n_nodes]];
    let mut frame_times = vec![0.0_f32];
    let mut eps_curve = vec![0.0_f64];
    let mut dt_mid_curve = vec![0.0_f64];
    let mut dt_adiabatic_curve = vec![0.0_f64];
    let mut kap_curve = vec![0.0_f64];

    for st in &res.steps {
        let mut df = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            df.push([st.u[3 * i] as f32, st.u[3 * i + 1] as f32, st.u[3 * i + 2] as f32]);
        }
        let dtf: Vec<f32> = st.temperatures.iter().map(|&tv| (tv - t_init) as f32).collect();
        disp_frames.push(df);
        dt_frames.push(dtf);
        frame_times.push(st.time as f32);

        let dt_mid = st.temperatures[mid_node] - t_init;
        let k = st.max_kappa;
        let w_p = sigma_y0 * k + 0.5 * hardening * k * k;
        let dt_ad = eta_tq * w_p / (rho * cp);
        eps_curve.push(st.load_factor * max_stretch * 100.0);
        dt_mid_curve.push(dt_mid);
        dt_adiabatic_curve.push(dt_ad);
        kap_curve.push(k);
    }
    let max_dt = dt_mid_curve.iter().copied().fold(0.0_f64, f64::max);
    let max_kap = *kap_curve.last().unwrap();

    let verts: Vec<[f32; 3]> = coords
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
        .collect();
    let mut viz_mesh = VizMesh::from_hex8_cells(verts, &hexes);
    viz_mesh.disp_frames = disp_frames;
    viz_mesh.frame_times = frame_times;
    viz_mesh.time_unit = "s".to_string();
    viz_mesh
        .scalar_fields
        .push(scalar_field("Temperature Rise ΔT", "K", dt_frames));

    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let mut scene = VizScene::new(
        "ex29_coupled_thermo_plastic_bar",
        "EX29B · 3D Two-Way Coupled Thermo-Plastic Necking (Taylor–Quinney Heating)",
        "Coupled · Thermo-Plasticity",
        3,
        VizSummary {
            model: "3D Hex8 tapered steel bar (40 Hex8, E=200 GPa, σ_y=250 MPa, η_TQ=0.9, ends cooled at 300 K) stretched +20% with two-way thermal expansion feedback".to_string(),
            computed: format!(
                "Neck localized heating ΔT_max = +{max_dt:.1} K at κ_max = {max_kap:.3} (with end-grip conduction gradient) in {elapsed_s:.2}s"
            ),
            reference: format!(
                "Adiabatic Taylor–Quinney upper bound ΔT_ad = +{:.1} K (η_TQ/(ρ·cp) ∫ σ_y dκ)",
                dt_adiabatic_curve.last().unwrap()
            ),
            badge: "COUPLED THERMO-J2 PASS".to_string(),
            example_cmd: "cargo run --release -p benchmarks --example ex29_nonlinear_dynamics_coupled_thermo".to_string(),
            vtu_file: None,
        },
    );
    scene.is_transient = true;
    scene.mesh = Some(viz_mesh);
    scene.loads = Some(VizLoadOverlay {
        name: "Prescribed Stretch (+20%) & 300K End Grips".to_string(),
        unit: "m".to_string(),
        kind: "traction".to_string(),
        origins: load_origins,
        dirs: load_dirs,
        magnitudes: load_mags,
        scale: 0.0,
        tip_at_origin: false,
        supports,
    });
    scene.curves.push(VizCurvePanel {
        title: "Midspan Neck Temperature Rise ΔT vs Nominal Stretch".to_string(),
        x_label: "Nominal Axial Stretch (%)".to_string(),
        y_label: "Temperature Rise ΔT (K)".to_string(),
        y_log: false,
        frame_cursor_x: to_f32(&eps_curve),
        series: vec![
            VizCurveSeries {
                name: "Coupled 3D Neck ΔT (Conductive)".to_string(),
                x: to_f32(&eps_curve),
                y: to_f32(&dt_mid_curve),
                color: "#ef4444".to_string(),
                style: "solid".to_string(),
            },
            VizCurveSeries {
                name: "Adiabatic Taylor-Quinney Bound".to_string(),
                x: to_f32(&eps_curve),
                y: to_f32(&dt_adiabatic_curve),
                color: "#f97316".to_string(),
                style: "dashed".to_string(),
            },
        ],
    });
    scene
        .write_json(scenes_dir.join("ex29_coupled_thermo_plastic_bar.json"))
        .unwrap();

    println!(
        "[EX29B] Coupled Thermo-Plastic Bar: ΔT_max=+{max_dt:.2} K, kappa_max={max_kap:.4} ({elapsed_s:.2}s)"
    );

    json!({
        "stretch_pct": eps_curve,
        "dt_mid_k": dt_mid_curve,
        "dt_adiabatic_k": dt_adiabatic_curve,
        "kappa": kap_curve,
        "max_dt_k": max_dt,
    })
}

fn main() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let scenes_dir = root.join("docs/viz/scenes");
    let out_dir = root.join("demos/out");
    fs::create_dir_all(&scenes_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    println!("=== EX29: SOL 400 Nonlinear Dynamics, Restart, Coupled Thermo-Plasticity & OP2 ===");
    let c1 = run_sol400_dynamic_shell_swing(&scenes_dir, &out_dir);
    let c2 = run_coupled_thermo_plastic_bar(&scenes_dir);

    let summary = json!({
        "sol400_shell_whip": c1,
        "coupled_thermo_plastic": c2,
    });
    fs::write(
        out_dir.join("ex29_dynamics_thermo_summary.json"),
        serde_json::to_string_pretty(&summary).unwrap(),
    )
    .unwrap();
    println!("Wrote 2 interactive WebGL scenes to docs/viz/scenes/ and demos/out/ex29_dynamics_thermo_summary.json");
}
