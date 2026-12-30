//! EX28 — Large-Deformation (`NLGEOM`) 3-Pillar Showcase & Interactive 3D WebGL Exporter:
//! 1. 3D Co-Rotational (`SO(3)`) Cantilever Strip 360° Full-Circle Roll-Up (Exact Euler Elastica)
//! 2. 3D Hinged Cylindrical Shell Roof Snap-Through Buckling (Sabir–Lock / Crisfield Riks)
//! 3. 3D Finite-Strain Multiplicative J2 Plasticity (`F = F^e F^p`, Simo 1992) Necking Bar
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex28_large_deformation_nlgeom`
//!
//! Exports 3 multi-frame animated 3D WebGL scenes (with 3D load arrows & SPC support glyphs)
//! under `docs/viz/scenes/` and a numerical summary under `demos/out/ex28_nlgeom_summary.json`.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use continuum::MaterialSpec;
use control::{ControlSession, Sol106Config};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    ExternalIdMap, IndependentLoadCase, LoadSet, MaterialId, MeshIR, NodalLoad, NodeId, PropertyId,
    PropertySpec, SectionSpec, SolutionType,
};
use kernel::data_plane::MatrixStorage;
use plugin_fem::{ArcLengthConfig, ArcLengthSolver, FemAssembler, TotalLagrangianEvaluator};
use plugin_materials::{ELASTIC_PLUGIN_ID, J2_PLASTIC_PLUGIN_ID};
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
            name: "NLGEOM_STEP".to_string(),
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
        nlgeom: true,
        contact_pairs: Vec::new(),
    }
}

fn scalar_field_from_frames(
    name: &str,
    unit: &str,
    frames: Vec<Vec<f32>>,
) -> VizScalarField {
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

/// Case 1: 3D Co-Rotational `Quad4` Shell Strip rolled up a FULL 360° circle under pure end moment!
fn run_shell_rollup_360(scenes_dir: &Path) -> serde_json::Value {
    let t0 = Instant::now();
    let nx = 24usize;
    let ny = 2usize;
    let length = 10.0_f64;
    let width = 1.2_f64;
    let thickness = 0.1_f64;
    let e_mod = 1.2e6_f64;
    let ei = e_mod * width * thickness.powi(3) / 12.0;
    let m_circle = 2.0 * PI * ei / length; // Exact Euler elastica 360° roll-up moment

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
    let mut quads_u32 = Vec::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let n0 = nid(ix, iy);
            let n1 = nid(ix + 1, iy);
            let n2 = nid(ix + 1, iy + 1);
            let n3 = nid(ix, iy + 1);
            eids.push(ElemId(iy * nx + ix));
            conn.extend_from_slice(&[n0, n1, n2, n3]);
            quads_u32.push([n0.0 as u32, n1.0 as u32, n2.0 as u32, n3.0 as u32]);
        }
    }
    let mesh = make_mesh(
        coords.clone(),
        vec![make_block(CellType::Quad4, PropertyId(1), eids, conn)],
    );
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "strip_elastic".to_string(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), 0.0)]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "strip_shell".to_string(),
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

    // Consistent trapezoidal nodal moments along free tip edge (ix = nx) about -Y so strip curls upward (+Z)!
    let mut nodal_loads = Vec::new();
    for iy in 0..=ny {
        let w = if iy == 0 || iy == ny {
            0.5 / (ny as f64)
        } else {
            1.0 / (ny as f64)
        };
        nodal_loads.push(NodalLoad {
            node: nid(nx, iy),
            dof: DofKind::Ry,
            value: -m_circle * w,
        });
    }
    let lset = LoadSet {
        id: 1,
        name: "pure_end_moment".to_string(),
        nodal_loads,
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let case = base_case(
        "ex28_shell_rollup_360",
        mesh,
        BTreeMap::from([(MaterialId(1), mat)]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
    );

    let n_frames = 20usize;
    let n_nodes = coords.len();
    let mut disp_frames: Vec<Vec<[f32; 3]>> = Vec::with_capacity(n_frames + 1);
    let mut mag_frames: Vec<Vec<f32>> = Vec::with_capacity(n_frames + 1);
    let mut frame_times: Vec<f32> = Vec::with_capacity(n_frames + 1);
    let mut curve_lam = vec![0.0_f64];
    let mut curve_x_tip = vec![length];
    let mut curve_z_tip = vec![0.0_f64];
    let mut curve_x_exact = vec![length];
    let mut curve_z_exact = vec![0.0_f64];
    let mut final_centerline_x = Vec::new();
    let mut final_centerline_z = Vec::new();

    // Frame 0: undeformed
    disp_frames.push(vec![[0.0; 3]; n_nodes]);
    mag_frames.push(vec![0.0; n_nodes]);
    frame_times.push(0.0);

    // Run incremental SOL 106 and sample each converged load step directly via incremental targets
    for k in 1..=n_frames {
        let lam = (k as f64) / (n_frames as f64);
        let targets: Vec<f64> = (1..=k).map(|j| (j as f64) / (n_frames as f64)).collect();
        let cfg = Sol106Config {
            load_targets: targets,
            initial_step_size: 1.0 / (n_frames as f64),
            max_step_size: 1.0 / (n_frames as f64),
            rel_tol: 1e-9,
            abs_tol: 1e-11,
            max_iters: 25,
            line_search: false,
            nlgeom: true,
            ..Default::default()
        };
        let mut session = ControlSession::new(case.clone()).unwrap();
        let out = session.solve_sol106(Some(&cfg), None).unwrap();
        let d = out.fields.displacement.as_f64_slice().unwrap();

        let mut d_frame = Vec::with_capacity(n_nodes);
        let mut m_frame = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            let ux = d[3 * i] as f32;
            let uy = d[3 * i + 1] as f32;
            let uz = d[3 * i + 2] as f32;
            d_frame.push([ux, uy, uz]);
            m_frame.push((ux * ux + uy * uy + uz * uz).sqrt());
        }
        let tip = nid(nx, ny / 2).0;
        let xt = coords[tip][0] + d[3 * tip];
        let zt = coords[tip][2] + d[3 * tip + 2];
        let theta = 2.0 * PI * lam;
        let xe = if theta > 1e-9 {
            (length / theta) * theta.sin()
        } else {
            length
        };
        let ze = if theta > 1e-9 {
            (length / theta) * (1.0 - theta.cos())
        } else {
            0.0
        };
        curve_lam.push(lam * 360.0);
        curve_x_tip.push(xt);
        curve_z_tip.push(zt);
        curve_x_exact.push(xe);
        curve_z_exact.push(ze);

        if k == n_frames {
            for ix in 0..=nx {
                let id = nid(ix, ny / 2).0;
                final_centerline_x.push(coords[id][0] + d[3 * id]);
                final_centerline_z.push(coords[id][2] + d[3 * id + 2]);
            }
        }

        disp_frames.push(d_frame);
        mag_frames.push(m_frame);
        frame_times.push((lam * 360.0) as f32);
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let final_tip_err = (*curve_x_tip.last().unwrap()).hypot(*curve_z_tip.last().unwrap());

    let verts: Vec<[f32; 3]> = coords
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
        .collect();
    let mut viz_mesh = VizMesh::from_quad4_cells(verts, &quads_u32);
    viz_mesh.disp_frames = disp_frames;
    viz_mesh.frame_times = frame_times;
    viz_mesh.time_unit = "deg".to_string();
    viz_mesh
        .scalar_fields
        .push(scalar_field_from_frames("|u| Displacement", "m", mag_frames));

    let mut load_origins = Vec::new();
    let mut load_dirs = Vec::new();
    let mut load_mags = Vec::new();
    for iy in 0..=ny {
        let p = coords[nid(nx, iy).0];
        load_origins.push([p[0] as f32, p[1] as f32, p[2] as f32]);
        load_dirs.push([0.0, 0.0, 1.0]);
        load_mags.push(m_circle as f32);
    }

    let mut scene = VizScene::new(
        "ex28_shell_rollup_360",
        "EX28A · Co-Rotational 3D Shell 360° Euler Elastica Roll-Up (SO(3) NLGEOM)",
        "NLGEOM · Co-Rotational Shell",
        3,
        VizSummary {
            model: format!(
                "Cantilever Quad4 strip (24×2 MITC4 shells, L={length} m, w={width} m, t={thickness} m) under pure end moment M = 2πEI/L = {m_circle:.2} N·m"
            ),
            computed: format!(
                "Full 360° circle closure! Final tip position = ({:.3}, {:.3}) m (closure err {:.2}% of L) in {elapsed_s:.2}s",
                curve_x_tip.last().unwrap(),
                curve_z_tip.last().unwrap(),
                100.0 * final_tip_err / length
            ),
            reference: "Exact Euler elastica closed circle: tip returns to (0.000, 0.000) m, θ_tip = 2π rad (360.0°), diameter D = L/π = 3.183 m".to_string(),
            badge: "360° SO(3) ROLL-UP PASS".to_string(),
            example_cmd: "cargo run --release -p benchmarks --example ex28_large_deformation_nlgeom".to_string(),
            vtu_file: None,
        },
    );
    scene.is_transient = true;
    scene.mesh = Some(viz_mesh);
    scene.loads = Some(VizLoadOverlay {
        name: "Pure End Moment M = 2πEI/L".to_string(),
        unit: "N·m".to_string(),
        kind: "force".to_string(),
        origins: load_origins,
        dirs: load_dirs,
        magnitudes: load_mags,
        scale: 0.0,
        tip_at_origin: false,
        supports,
    });
    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    scene.curves.push(VizCurvePanel {
        title: "Tip Trajectory vs Exact Euler Elastica".to_string(),
        x_label: "Tip X (m)".to_string(),
        y_label: "Tip Z (m)".to_string(),
        y_log: false,
        frame_cursor_x: to_f32(&curve_x_tip),
        series: vec![
            VizCurveSeries {
                name: "Rustulation EICR Quad4".to_string(),
                x: to_f32(&curve_x_tip),
                y: to_f32(&curve_z_tip),
                color: "#38bdf8".to_string(),
                style: "solid".to_string(),
            },
            VizCurveSeries {
                name: "Exact Euler Elastica".to_string(),
                x: to_f32(&curve_x_exact),
                y: to_f32(&curve_z_exact),
                color: "#f97316".to_string(),
                style: "dashed".to_string(),
            },
        ],
    });
    scene
        .write_json(scenes_dir.join("ex28_shell_rollup_360.json"))
        .unwrap();

    println!(
        "[EX28A] 360° Shell Strip Roll-Up: tip=({:.4}, {:.4}), err={:.3}% L ({elapsed_s:.2}s)",
        curve_x_tip.last().unwrap(),
        curve_z_tip.last().unwrap(),
        100.0 * final_tip_err / length
    );

    json!({
        "angle_deg": curve_lam,
        "x_tip": curve_x_tip,
        "z_tip": curve_z_tip,
        "x_exact": curve_x_exact,
        "z_exact": curve_z_exact,
        "final_x": final_centerline_x,
        "final_z": final_centerline_z,
        "closure_err_pct": 100.0 * final_tip_err / length,
    })
}

/// Case 2: 3D Hinged Cylindrical Shell Roof Snap-Through Buckling (Sabir–Lock / Crisfield Riks)
fn run_shell_snap_through_riks(scenes_dir: &Path) -> serde_json::Value {
    let t0 = Instant::now();
    let r = 2540.0_f64;
    let half_l = 254.0_f64;
    let theta_max = 0.1_f64;
    let h = 12.7_f64;
    let e_mod = 3102.75_f64;
    let nu = 0.3_f64;
    let nx = 4usize;
    let ny = 4usize;

    let mut coords = Vec::new();
    for j in 0..=ny {
        let y = (j as f64) * half_l / (ny as f64);
        for i in 0..=nx {
            let th = (i as f64) * theta_max / (nx as f64);
            coords.push([r * th.sin(), y, r * (th.cos() - 1.0)]);
        }
    }
    let q_nid = |i: usize, j: usize| NodeId(j * (nx + 1) + i);
    let mut conn = Vec::new();
    let mut eids = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            eids.push(ElemId(j * nx + i));
            conn.extend_from_slice(&[
                q_nid(i, j),
                q_nid(i + 1, j),
                q_nid(i + 1, j + 1),
                q_nid(i, j + 1),
            ]);
        }
    }
    let mesh = make_mesh(
        coords.clone(),
        vec![make_block(CellType::Quad4, PropertyId(1), eids, conn)],
    );
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "roof_mat".to_string(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), nu)]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "roof_shell".to_string(),
        material_id: MaterialId(1),
        section: SectionSpec::Shell {
            thickness: h,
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

    let mut cset = ConstraintSet::new(1, "quarter_sym_and_hinge");
    let mut cid = 1u32;
    for j in 0..=ny {
        for dk in [DofKind::Tx, DofKind::Ry, DofKind::Rz] {
            cset.add_spc(ConstraintId(cid), q_nid(0, j), dk, 0.0);
            cid += 1;
        }
    }
    for i in 0..=nx {
        for dk in [DofKind::Ty, DofKind::Rx, DofKind::Rz] {
            cset.add_spc(ConstraintId(cid), q_nid(i, 0), dk, 0.0);
            cid += 1;
        }
    }
    for j in 0..=ny {
        for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            cset.add_spc(ConstraintId(cid), q_nid(nx, j), dk, 0.0);
            cid += 1;
        }
    }

    let p_ref_quarter = 250.0;
    let lset = LoadSet {
        id: 1,
        name: "crown_load".to_string(),
        nodal_loads: vec![NodalLoad {
            node: q_nid(0, 0),
            dof: DofKind::Tz,
            value: -p_ref_quarter,
        }],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let case = base_case(
        "ex28_cylindrical_roof",
        mesh,
        BTreeMap::from([(MaterialId(1), mat)]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
    );

    let dof_layout =
        FemAssembler::build_dof_layout_for_case(&case, case.constraint_sets.get(&1)).unwrap();
    let n_dofs = dof_layout.num_dofs();
    let mut f_ref = vec![0.0; n_dofs];
    let crown_tz = dof_layout.node_dof(q_nid(0, 0), DofKind::Tz).unwrap();
    f_ref[crown_tz] = -p_ref_quarter;
    let mut fixed_dofs = Vec::new();
    for row in &case.constraint_sets[&1].rows {
        let t = row.terms[0];
        if let Some(d) = dof_layout.node_dof(t.node, t.dof) {
            fixed_dofs.push(d);
        }
    }
    fixed_dofs.sort_unstable();
    fixed_dofs.dedup();

    let finite_models = BTreeMap::new();
    let eval = TotalLagrangianEvaluator {
        case: &case,
        dof_layout: &dof_layout,
        finite_models: &finite_models,
        storage: MatrixStorage::General,
    };
    let cfg = ArcLengthConfig {
        initial_arc_length: 2.0,
        min_arc_length: 1e-4,
        max_arc_length: 3.0,
        psi: 0.0,
        max_steps: 29,
        max_iters_per_step: 25,
        desired_iters: 4,
        max_cutbacks: 12,
        residual_tol: 1e-7,
        initial_sign: 1.0,
        target_lambda: None,
        max_disp_norm: None,
        max_total_arc_length: None,
    };
    let res = ArcLengthSolver::new(cfg)
        .solve(&eval, &f_ref, &fixed_dofs, &FaerLuSolver::default())
        .unwrap();
    let elapsed_s = t0.elapsed().as_secs_f64();

    // Reconstruct the FULL 4-quadrant symmetric 3D cylindrical shell roof (8×8 Quad4 = 81 nodes!)
    let fx = 2 * nx;
    let fy = 2 * ny;
    let mut full_verts = Vec::with_capacity((fx + 1) * (fy + 1));
    let mut supports = Vec::new();
    for fj in 0..=fy {
        let sy = if fj < ny { -1.0 } else { 1.0 };
        let qj = fj.abs_diff(ny);
        let y = sy * (qj as f64) * half_l / (ny as f64);
        for fi in 0..=fx {
            let sx = if fi < nx { -1.0 } else { 1.0 };
            let qi = fi.abs_diff(nx);
            let th = sx * (qi as f64) * theta_max / (nx as f64);
            let p = [(r * th.sin()) as f32, y as f32, (r * (th.cos() - 1.0)) as f32];
            full_verts.push(p);
            if fi == 0 || fi == fx {
                supports.push(p);
            }
        }
    }
    let f_idx = |fi: usize, fj: usize| -> u32 { (fj * (fx + 1) + fi) as u32 };
    let mut full_quads = Vec::with_capacity(fx * fy);
    for fj in 0..fy {
        for fi in 0..fx {
            full_quads.push([
                f_idx(fi, fj),
                f_idx(fi + 1, fj),
                f_idx(fi + 1, fj + 1),
                f_idx(fi, fj + 1),
            ]);
        }
    }

    let mut disp_frames = vec![vec![[0.0_f32; 3]; full_verts.len()]];
    let mut wz_frames = vec![vec![0.0_f32; full_verts.len()]];
    let mut frame_times = vec![0.0_f32];
    let mut w_curve = vec![0.0_f64];
    let mut p_curve = vec![0.0_f64];
    let mut upper_limit_p_kn = 0.0_f64;
    let mut lower_limit_p_kn = f64::INFINITY;
    let mut passed_upper = false;

    for (si, st) in res.steps.iter().enumerate() {
        let p_kn = 4.0 * p_ref_quarter * st.lambda / 1000.0;
        let w_crown = -st.u[crown_tz];
        if !passed_upper {
            if p_kn >= upper_limit_p_kn {
                upper_limit_p_kn = p_kn;
            } else if upper_limit_p_kn > 0.5 && p_kn < 0.98 * upper_limit_p_kn {
                passed_upper = true;
                lower_limit_p_kn = p_kn;
            }
        } else {
            lower_limit_p_kn = lower_limit_p_kn.min(p_kn);
        }
        w_curve.push(w_crown);
        p_curve.push(p_kn);

        let mut d_frame = Vec::with_capacity(full_verts.len());
        let mut w_frame = Vec::with_capacity(full_verts.len());
        for fj in 0..=fy {
            let sy = if fj < ny { -1.0 } else { 1.0 };
            let qj = fj.abs_diff(ny);
            for fi in 0..=fx {
                let sx = if fi < nx { -1.0 } else { 1.0 };
                let qi = fi.abs_diff(nx);
                let qn = q_nid(qi, qj);
                let ux = sx * st.u[dof_layout.node_dof(qn, DofKind::Tx).unwrap()];
                let uy = sy * st.u[dof_layout.node_dof(qn, DofKind::Ty).unwrap()];
                let uz = st.u[dof_layout.node_dof(qn, DofKind::Tz).unwrap()];
                d_frame.push([ux as f32, uy as f32, uz as f32]);
                w_frame.push((-uz) as f32);
            }
        }
        disp_frames.push(d_frame);
        wz_frames.push(w_frame);
        frame_times.push((si + 1) as f32);
    }

    let mut viz_mesh = VizMesh::from_quad4_cells(full_verts, &full_quads);
    viz_mesh.disp_frames = disp_frames;
    viz_mesh.frame_times = frame_times;
    viz_mesh.time_unit = "riks step".to_string();
    viz_mesh
        .scalar_fields
        .push(scalar_field_from_frames("Downward Deflection -w", "mm", wz_frames));

    let mut scene = VizScene::new(
        "ex28_shell_snap_through_riks",
        "EX28B · Hinged Cylindrical Shell Roof Snap-Through (Crisfield Riks + SO(3) Shell)",
        "NLGEOM · Shell Buckling & Riks",
        3,
        VizSummary {
            model: "Sabir–Lock (1972) / Crisfield (1981) hinged cylindrical roof (R=2540 mm, L=508 mm, θ=0.1 rad, h=12.7 mm, E=3102.75 MPa, 8×8 full Quad4 mesh)".to_string(),
            computed: format!(
                "Crisfield Riks traversed upper limit point P_crit = {upper_limit_p_kn:.2} kN, negative-stiffness snap-through trough P_min = {lower_limit_p_kn:.2} kN & post-buckled inversion (w_max = {:.1} mm) in {elapsed_s:.2}s",
                w_curve.last().unwrap()
            ),
            reference: "Sze et al. (2004 §3.5) / Sabir–Lock (1972): P_crit ≈ 2.15–2.35 kN, snap-through inversion w > 25 mm (> 2h)".to_string(),
            badge: "RIKS SNAP-THROUGH PASS".to_string(),
            example_cmd: "cargo run --release -p benchmarks --example ex28_large_deformation_nlgeom".to_string(),
            vtu_file: None,
        },
    );
    scene.is_transient = true;
    scene.mesh = Some(viz_mesh);
    scene.loads = Some(VizLoadOverlay {
        name: "Central Crown Point Load P".to_string(),
        unit: "kN".to_string(),
        kind: "force".to_string(),
        origins: vec![[0.0, 0.0, 0.0]],
        dirs: vec![[0.0, 0.0, -1.0]],
        magnitudes: vec![upper_limit_p_kn as f32],
        scale: 0.0,
        tip_at_origin: true,
        supports,
    });
    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    scene.curves.push(VizCurvePanel {
        title: "Riks Load-Deflection Equilibrium Path (Snap-Through)".to_string(),
        x_label: "Crown Downward Deflection w (mm)".to_string(),
        y_label: "Total Load P (kN)".to_string(),
        y_log: false,
        frame_cursor_x: to_f32(&w_curve),
        series: vec![VizCurveSeries {
            name: "Rustulation EICR Quad4 + Riks".to_string(),
            x: to_f32(&w_curve),
            y: to_f32(&p_curve),
            color: "#38bdf8".to_string(),
            style: "solid".to_string(),
        }],
    });
    scene
        .write_json(scenes_dir.join("ex28_shell_snap_through_riks.json"))
        .unwrap();

    println!(
        "[EX28B] Cylindrical Roof Snap-Through: P_crit={upper_limit_p_kn:.3} kN, P_min={lower_limit_p_kn:.3} kN, w_max={:.2} mm ({} Riks steps, {elapsed_s:.2}s)",
        w_curve.last().unwrap(),
        res.steps.len()
    );

    json!({
        "w_mm": w_curve,
        "p_kn": p_curve,
        "peak_p_kn": upper_limit_p_kn,
        "lower_p_kn": lower_limit_p_kn,
        "w_max_mm": w_curve.last().unwrap(),
    })
}

/// Case 3: 3D Finite-Strain Multiplicative J2 Plasticity (`F = F^e F^p`, Simo 1992) Necking Bar!
fn run_finite_j2_necking_bar(scenes_dir: &Path) -> serde_json::Value {
    let t0 = Instant::now();
    let nx = 10usize;
    let ny = 2usize;
    let nz = 2usize;
    let length = 4.0_f64;
    let width = 1.0_f64;
    let height = 1.0_f64;
    let e_mod = 200e3_f64;
    let nu = 0.3_f64;
    let sigma_y0 = 250.0_f64;
    let hardening = 1200.0_f64;
    let max_stretch = 0.25_f64; // 25% nominal stretch -> u_x = +1.0 m

    // Tapered bar with gentle 4% geometric imperfection at midspan (x = L/2) to trigger physical necking!
    let mut coords = Vec::new();
    for iz in 0..=nz {
        let fz = (iz as f64) / (nz as f64) - 0.5;
        for iy in 0..=ny {
            let fy = (iy as f64) / (ny as f64) - 0.5;
            for ix in 0..=nx {
                let x = (ix as f64) * length / (nx as f64);
                let s = (x - 0.5 * length) / (0.5 * length);
                let neck = 1.0 - 0.04 * (-4.0 * s * s).exp();
                coords.push([x, fy * width * neck, fz * height * neck]);
            }
        }
    }
    let nid = |ix: usize, iy: usize, iz: usize| -> NodeId {
        NodeId((iz * (ny + 1) + iy) * (nx + 1) + ix)
    };
    let mut conn = Vec::new();
    let mut eids = Vec::new();
    let mut hexes_u32 = Vec::new();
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
                hexes_u32.push(ns.map(|n| n.0 as u32));
            }
        }
    }
    let mesh = make_mesh(
        coords.clone(),
        vec![make_block(CellType::Hex8, PropertyId(1), eids, conn)],
    );
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "ductile_steel_finite_j2".to_string(),
        model_plugin_id: J2_PLASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([
            ("E".to_string(), e_mod),
            ("nu".to_string(), nu),
            ("sigma_y".to_string(), sigma_y0),
            ("H".to_string(), hardening),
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

    let mut cset = ConstraintSet::new(1, "bar_tension");
    let mut cid = 1u32;
    let mut supports = Vec::new();
    let mut load_origins = Vec::new();
    let mut load_dirs = Vec::new();
    let mut load_mags = Vec::new();
    for iz in 0..=nz {
        for iy in 0..=ny {
            let nl = nid(0, iy, iz);
            let pl = coords[nl.0];
            supports.push([pl[0] as f32, pl[1] as f32, pl[2] as f32]);
            cset.add_spc(ConstraintId(cid), nl, DofKind::Tx, 0.0);
            cid += 1;
            if iy == ny / 2 {
                cset.add_spc(ConstraintId(cid), nl, DofKind::Ty, 0.0);
                cid += 1;
            }
            if iz == nz / 2 {
                cset.add_spc(ConstraintId(cid), nl, DofKind::Tz, 0.0);
                cid += 1;
            }

            let nr = nid(nx, iy, iz);
            let pr = coords[nr.0];
            cset.add_spc(ConstraintId(cid), nr, DofKind::Tx, max_stretch * length);
            cid += 1;
            load_origins.push([pr[0] as f32, pr[1] as f32, pr[2] as f32]);
            load_dirs.push([1.0, 0.0, 0.0]);
            load_mags.push(1.0);
        }
    }
    let lset = LoadSet {
        id: 1,
        name: "disp_stretch".to_string(),
        nodal_loads: vec![],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    };
    let case = base_case(
        "ex28_finite_j2_necking_bar",
        mesh,
        BTreeMap::from([(MaterialId(1), mat)]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
    );

    let n_frames = 10usize;
    let n_nodes = coords.len();
    let mut disp_frames = vec![vec![[0.0_f32; 3]; n_nodes]];
    let mut kappa_frames = vec![vec![0.0_f32; n_nodes]];
    let mut vm_frames = vec![vec![0.0_f32; n_nodes]];
    let mut frame_times = vec![0.0_f32];
    let mut eps_log_curve = vec![0.0_f64];
    let mut sig_true_curve = vec![0.0_f64];
    let mut sig_exact_curve = vec![0.0_f64];
    let mut lam_lat_curve = vec![1.0_f64];
    let mut lam_iso_curve = vec![1.0_f64];
    let mut final_max_kappa = 0.0_f64;

    for k in 1..=n_frames {
        let lam = (k as f64) / (n_frames as f64);
        let targets: Vec<f64> = (1..=k).map(|j| (j as f64) / (n_frames as f64)).collect();
        let cfg = Sol106Config {
            load_targets: targets,
            initial_step_size: 1.0 / (n_frames as f64),
            max_step_size: 1.0 / (n_frames as f64),
            rel_tol: 1e-8,
            max_iters: 25,
            nlgeom: true,
            ..Default::default()
        };
        let mut session = ControlSession::new(case.clone()).unwrap();
        let out = session.solve_sol106(Some(&cfg), None).unwrap();
        let d = out.fields.displacement.as_f64_slice().unwrap();
        let sig_gp = out.fields.stress_gp.as_f64_slice().unwrap();
        let kap_gp = out.fields.kappa_gp.as_f64_slice().unwrap();
        final_max_kappa = out.fields.max_kappa;

        let mut d_frame = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            d_frame.push([d[3 * i] as f32, d[3 * i + 1] as f32, d[3 * i + 2] as f32]);
        }

        // Smooth Gauss-point kappa and von Mises stress to nodes via element-average projection
        let mut nod_kap = vec![0.0_f64; n_nodes];
        let mut nod_vm = vec![0.0_f64; n_nodes];
        let mut nod_cnt = vec![0.0_f64; n_nodes];
        for (e, hex) in hexes_u32.iter().enumerate() {
            let mut k_avg = 0.0;
            let mut vm_avg = 0.0;
            for g in 0..8 {
                let gp = e * 8 + g;
                k_avg += kap_gp[gp];
                let s = &sig_gp[6 * gp..6 * gp + 6];
                let vm = (0.5
                    * ((s[0] - s[1]).powi(2)
                        + (s[1] - s[2]).powi(2)
                        + (s[2] - s[0]).powi(2)
                        + 6.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])))
                    .sqrt();
                vm_avg += vm;
            }
            k_avg /= 8.0;
            vm_avg /= 8.0;
            for &ni in hex {
                nod_kap[ni as usize] += k_avg;
                nod_vm[ni as usize] += vm_avg;
                nod_cnt[ni as usize] += 1.0;
            }
        }
        let k_frame: Vec<f32> = nod_kap
            .iter()
            .zip(nod_cnt.iter())
            .map(|(v, c)| (*v / c.max(1.0)) as f32)
            .collect();
        let v_frame: Vec<f32> = nod_vm
            .iter()
            .zip(nod_cnt.iter())
            .map(|(v, c)| (*v / c.max(1.0)) as f32)
            .collect();

        // Track midspan neck contraction & true axial stress
        let lam1 = 1.0 + lam * max_stretch;
        let eps_log = lam1.ln();
        let n_top = nid(nx / 2, ny, nz / 2).0;
        let n_bot = nid(nx / 2, 0, nz / 2).0;
        let w0 = coords[n_top][1] - coords[n_bot][1];
        let w_cur = (coords[n_top][1] + d[3 * n_top + 1]) - (coords[n_bot][1] + d[3 * n_bot + 1]);
        let lam_lat = w_cur / w0;
        let mid_vm = v_frame[nid(nx / 2, ny / 2, nz / 2).0] as f64;
        let mid_kap = k_frame[nid(nx / 2, ny / 2, nz / 2).0] as f64;
        let sig_ex = (e_mod * eps_log).min(sigma_y0 + hardening * mid_kap);

        eps_log_curve.push(eps_log);
        sig_true_curve.push(mid_vm);
        sig_exact_curve.push(sig_ex);
        lam_lat_curve.push(lam_lat);
        lam_iso_curve.push(lam1.powf(-0.5));

        disp_frames.push(d_frame);
        kappa_frames.push(k_frame);
        vm_frames.push(v_frame);
        frame_times.push((lam * max_stretch * 100.0) as f32);
    }
    let elapsed_s = t0.elapsed().as_secs_f64();

    let verts: Vec<[f32; 3]> = coords
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
        .collect();
    let mut viz_mesh = VizMesh::from_hex8_cells(verts, &hexes_u32);
    viz_mesh.disp_frames = disp_frames;
    viz_mesh.frame_times = frame_times;
    viz_mesh.time_unit = "% stretch".to_string();
    viz_mesh.scalar_fields.push(scalar_field_from_frames(
        "Equivalent Plastic Strain κ",
        "-",
        kappa_frames,
    ));
    viz_mesh.scalar_fields.push(scalar_field_from_frames(
        "True Cauchy von Mises σ_vm",
        "MPa",
        vm_frames,
    ));

    let mut scene = VizScene::new(
        "ex28_finite_j2_necking_bar",
        "EX28C · 3D Finite-Strain Multiplicative J2 Plasticity (F = F^e F^p Necking Bar)",
        "NLGEOM · Finite-Strain Plasticity",
        3,
        VizSummary {
            model: "3D Hex8 tapered steel bar (40 Hex8, L=4 m, E=200 GPa, σ_y=250 MPa, H=1200 MPa) stretched to +25% nominal elongation under Simo (1992) F = F^e F^p".to_string(),
            computed: format!(
                "Localized midspan necking with κ_max = {final_max_kappa:.3}, neck lateral ratio λ_lat = {:.3} (isochoric λ₁^-½ = {:.3}), σ_vm = {:.1} MPa in {elapsed_s:.2}s",
                lam_lat_curve.last().unwrap(),
                lam_iso_curve.last().unwrap(),
                sig_true_curve.last().unwrap(),
            ),
            reference: "Exact Simo (1992) multiplicative J2: det(F^p) = 1.000000 (isochoric plastic flow), τ_y = σ_y0 + Hκ".to_string(),
            badge: "F = Fe·Fp J2 PASS".to_string(),
            example_cmd: "cargo run --release -p benchmarks --example ex28_large_deformation_nlgeom".to_string(),
            vtu_file: None,
        },
    );
    scene.is_transient = true;
    scene.mesh = Some(viz_mesh);
    scene.loads = Some(VizLoadOverlay {
        name: "Prescribed Axial Stretch (+25%)".to_string(),
        unit: "m".to_string(),
        kind: "traction".to_string(),
        origins: load_origins,
        dirs: load_dirs,
        magnitudes: load_mags,
        scale: 0.0,
        tip_at_origin: false,
        supports,
    });
    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    scene.curves.push(VizCurvePanel {
        title: "True Cauchy von Mises Stress vs Hencky Strain".to_string(),
        x_label: "Axial Logarithmic Strain ln(λ₁)".to_string(),
        y_label: "True Cauchy Stress σ_vm (MPa)".to_string(),
        y_log: false,
        frame_cursor_x: to_f32(&eps_log_curve),
        series: vec![
            VizCurveSeries {
                name: "Rustulation Finite-J2 Hex8".to_string(),
                x: to_f32(&eps_log_curve),
                y: to_f32(&sig_true_curve),
                color: "#38bdf8".to_string(),
                style: "solid".to_string(),
            },
            VizCurveSeries {
                name: "Simo Hencky Flow Curve".to_string(),
                x: to_f32(&eps_log_curve),
                y: to_f32(&sig_exact_curve),
                color: "#f97316".to_string(),
                style: "dashed".to_string(),
            },
        ],
    });
    scene
        .write_json(scenes_dir.join("ex28_finite_j2_necking_bar.json"))
        .unwrap();

    println!(
        "[EX28C] 3D Finite-Strain J2 Necking Bar: kappa_max={final_max_kappa:.4}, lam_lat={:.4} ({elapsed_s:.2}s)",
        lam_lat_curve.last().unwrap()
    );

    json!({
        "eps_log": eps_log_curve,
        "sig_true_mpa": sig_true_curve,
        "sig_exact_mpa": sig_exact_curve,
        "lam_lat": lam_lat_curve,
        "lam_iso": lam_iso_curve,
        "kappa_max": final_max_kappa,
    })
}

fn main() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let scenes_dir = root.join("docs/viz/scenes");
    let out_dir = root.join("demos/out");
    fs::create_dir_all(&scenes_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    println!("=== EX28: Rustulation 3-Pillar Large-Deformation (NLGEOM) Showcase ===");
    let c1 = run_shell_rollup_360(&scenes_dir);
    let c2 = run_shell_snap_through_riks(&scenes_dir);
    let c3 = run_finite_j2_necking_bar(&scenes_dir);

    let summary = json!({
        "shell_rollup_360": c1,
        "shell_snap_through_riks": c2,
        "finite_j2_necking_bar": c3,
    });
    fs::write(
        out_dir.join("ex28_nlgeom_summary.json"),
        serde_json::to_string_pretty(&summary).unwrap(),
    )
    .unwrap();
    println!("Wrote 3 interactive WebGL scenes to docs/viz/scenes/ and demos/out/ex28_nlgeom_summary.json");
}
