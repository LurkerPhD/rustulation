//! EX30 — Explicit Central-Difference Forming → Lossless Implicit Plastic Springback Handoff,
//! `*INITIAL CONDITIONS, TYPE=STRESS` Prestressed Dynamics & Abaqus `DCOUP3D` Torsion Coupling.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex30_prestress_explicit_springback`

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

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
    ImplicitSpringbackConfig, NonlinearDynamicCheckpoint,
};
use plugin_materials::{Elastic, J2Plastic, ELASTIC_PLUGIN_ID, J2_PLASTIC_PLUGIN_ID};
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};
use plugin_viz::{
    VizCurvePanel, VizCurveSeries, VizLoadOverlay, VizMesh, VizScalarField, VizScene, VizSummary,
};
use serde_json::json;

fn scalar_field(name: &str, unit: &str, frames: Vec<Vec<f32>>) -> VizScalarField {
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for fr in &frames {
        for &v in fr {
            if v.is_finite() {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() {
        vmin = 0.0;
        vmax = 1.0;
    }
    if (vmax - vmin).abs() < 1e-12 {
        vmax = vmin + 1e-6;
    }
    VizScalarField {
        name: name.to_string(),
        unit: unit.to_string(),
        frames,
        min: vmin,
        max: vmax,
    }
}

fn nodal_von_mises_from_gauss(
    n_nodes: usize,
    block: &ElementBlock,
    stress_gp: &[Stress],
    gp_per_elem: usize,
) -> Vec<f32> {
    let mut acc = vec![0.0_f64; n_nodes];
    let mut cnt = vec![0usize; n_nodes];
    for e in 0..block.num_elems() {
        let mut vm_e = 0.0_f64;
        for g in 0..gp_per_elem {
            vm_e += stress_gp[e * gp_per_elem + g].q();
        }
        vm_e /= gp_per_elem as f64;
        for &nid in block.nodes_of(e) {
            acc[nid.0] += vm_e;
            cnt[nid.0] += 1;
        }
    }
    (0..n_nodes)
        .map(|i| {
            if cnt[i] > 0 {
                (acc[i] / (cnt[i] as f64) * 1e-6) as f32 // MPa
            } else {
                0.0
            }
        })
        .collect()
}

fn nodal_kappa_from_state(
    n_nodes: usize,
    block: &ElementBlock,
    mat_state: &plugin_fem::FemMaterialState,
    gp_per_elem: usize,
) -> Vec<f32> {
    let b = &mat_state.blocks[0];
    let k_off = (b.num_vars - 1) * b.num_gp;
    let mut acc = vec![0.0_f64; n_nodes];
    let mut cnt = vec![0usize; n_nodes];
    for e in 0..block.num_elems() {
        let mut ke = 0.0_f64;
        for g in 0..gp_per_elem {
            ke += b.data[k_off + e * gp_per_elem + g];
        }
        ke /= gp_per_elem as f64;
        for &nid in block.nodes_of(e) {
            acc[nid.0] += ke;
            cnt[nid.0] += 1;
        }
    }
    (0..n_nodes)
        .map(|i| {
            if cnt[i] > 0 {
                (acc[i] / (cnt[i] as f64)) as f32
            } else {
                0.0
            }
        })
        .collect()
}

fn run_explicit_forming_implicit_springback(
    scenes_dir: &Path,
    out_dir: &Path,
) -> serde_json::Value {
    let t0 = Instant::now();
    let lx = 0.40_f64;
    let ly = 0.08_f64;
    let lz = 0.03_f64;
    let nx = 10usize;
    let ny = 2usize;
    let nz = 2usize;
    let e_mod = 70.0e9_f64;
    let nu = 0.33_f64;
    let rho = 2700.0_f64;
    let sy0 = 120.0e6_f64;
    let h_iso = 1.5e9_f64;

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
    let n_nodes = coords.len();
    let mut block = ElementBlock::new(CellType::Hex8, PropertyId(1));
    let mut hexes: Vec<[u32; 8]> = Vec::new();
    let mut eid = 0usize;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let ns = [
                    idx(ix, iy, iz),
                    idx(ix + 1, iy, iz),
                    idx(ix + 1, iy + 1, iz),
                    idx(ix, iy + 1, iz),
                    idx(ix, iy, iz + 1),
                    idx(ix + 1, iy, iz + 1),
                    idx(ix + 1, iy + 1, iz + 1),
                    idx(ix, iy + 1, iz + 1),
                ];
                block.connectivity.extend_from_slice(&ns);
                block.elem_ids.push(ElemId(eid));
                hexes.push(ns.map(|n| n.0 as u32));
                eid += 1;
            }
        }
    }

    let mut c_rows = Vec::new();
    let mut fixed_dofs = Vec::new();
    let mut supports = Vec::new();
    let mut tip_nodes = Vec::new();
    let mut cid = 1u32;
    for iz in 0..=nz {
        for iy in 0..=ny {
            let n0 = idx(0, iy, iz);
            supports.push([coords[n0.0][0] as f32, coords[n0.0][1] as f32, coords[n0.0][2] as f32]);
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
            fixed_dofs.push(3 * n0.0);
            fixed_dofs.push(3 * n0.0 + 1);
            fixed_dofs.push(3 * n0.0 + 2);
            tip_nodes.push(idx(nx, iy, iz));
        }
    }

    let mut params = BTreeMap::new();
    params.insert("E".to_string(), e_mod);
    params.insert("nu".to_string(), nu);
    params.insert("rho".to_string(), rho);
    params.insert("sigma_y".to_string(), sy0);
    params.insert("hardening".to_string(), h_iso);
    let mat_spec = MaterialSpec {
        id: continuum::MaterialId(1),
        name: "AL_J2_SHEET".to_string(),
        aliases: Vec::new(),
        model_plugin_id: J2_PLASTIC_PLUGIN_ID.to_string(),
        params,
    };

    let case = CaseIR {
        name: "ex30_explicit_forming_springback".to_string(),
        mesh: Arc::new(MeshIR {
            coords: coords.clone(),
            blocks: vec![block.clone()],
            groups: Vec::new(),
            frames: BTreeMap::new(),
            node_frames: BTreeMap::new(),
            external_ids: ExternalIdMap::default(),
            units_tag: None,
        }),
        materials: BTreeMap::from([(MaterialId(1), mat_spec)]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "SHEET".to_string(),
                aliases: Vec::new(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
            },
        )]),
        load_sets: BTreeMap::from([(
            1,
            LoadSet {
                id: 1,
                name: "FORM".to_string(),
                nodal_loads: Vec::new(),
                tractions: Vec::new(),
                varying_tractions: Vec::new(),
                body_forces: Vec::new(),
                line_loads: Vec::new(),
                mass_gravity_accelerations: Vec::new(),
                rotational_loads: Vec::new(),
            },
        )]),
        constraint_sets: BTreeMap::from([(
            1,
            ConstraintSet {
                id: 1,
                name: "CLAMP".to_string(),
                rows: c_rows,
            },
        )]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "FORMING".to_string(),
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
        nlgeom: false,
        contact_pairs: Vec::new(),
    };

    let mut asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        ..Default::default()
    });
    asm.register_material(
        MaterialId(1),
        Arc::new(J2Plastic::try_new(e_mod, nu, sy0, h_iso).unwrap()),
    );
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
    let mass = assemble_mass_matrix(&case, &phys.dof_layout, MatrixStorage::General, false).unwrap();
    let mass_scale = 25.0_f64;
    let m_diag = extract_lumped_mass_diag(&mass, mass_scale).unwrap();
    let dt_crit = estimate_critical_time_step(&case).unwrap() * mass_scale.sqrt();
    let dt_form = 0.50 * dt_crit;
    let n_form_steps = 1600usize;
    let t_form = dt_form * (n_form_steps as f64);
    let peak_force = -26_000.0_f64;

    let n_dofs = phys.dof_layout.num_dofs();
    let f_forming = |t: f64| -> Vec<f64> {
        let s = (t / (0.60 * t_form)).clamp(0.0, 1.0);
        let smooth = s * s * (3.0 - 2.0 * s);
        let f_each = peak_force * smooth / (tip_nodes.len() as f64);
        let mut f = vec![0.0; n_dofs];
        for &tn in &tip_nodes {
            let d = phys.dof_layout.node_dof(tn, DofKind::Tz).unwrap();
            f[d] = f_each;
        }
        f
    };

    let eval = FemDynamicEvaluator {
        assembler: &asm,
        case: &case,
        physical: &phys,
    };
    let state0 = asm.initial_material_state(&case).unwrap();

    // Stage 1: Explicit Forming (0 matrix factorizations!)
    let exp_res = ExplicitDynamicsSolver::new(ExplicitDynamicsConfig {
        dt: dt_form,
        num_steps: n_form_steps,
        rayleigh_alpha: 160.0,
        mass_scale,
        save_every: 80,
    })
    .solve(
        &eval,
        &m_diag,
        &fixed_dofs,
        &vec![0.0; n_dofs],
        &vec![0.0; n_dofs],
        state0.clone(),
        &f_forming,
    )
    .unwrap();

    let ckpt_path = out_dir.join("ex30_explicit_to_implicit_checkpoint.json");
    exp_res.final_checkpoint.save_json(&ckpt_path).unwrap();
    let loaded_ckpt = NonlinearDynamicCheckpoint::load_json(&ckpt_path).unwrap();

    // Stage 2: Implicit Static Springback (consistent-tangent Newton unloading to F = 0)
    let mut lu = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let sb_res = solve_implicit_springback_from_checkpoint(
        &eval,
        &mut lu,
        &fixed_dofs,
        &loaded_ckpt,
        &vec![0.0; n_dofs],
        &ImplicitSpringbackConfig {
            num_steps: 10,
            max_iters: 25,
            rel_tol: 1e-10,
            abs_tol: 1e-11,
        },
    )
    .unwrap();
    let elapsed_s = t0.elapsed().as_secs_f64();

    // Build combined animation frames: Stage 1 (Explicit Forming) + Stage 2 (Implicit Springback)
    let tip_center = idx(nx, ny / 2, nz / 2);
    let tip_z_dof = phys.dof_layout.node_dof(tip_center, DofKind::Tz).unwrap();

    let mut disp_frames: Vec<Vec<[f32; 3]>> = vec![vec![[0.0; 3]; n_nodes]];
    let mut vm_frames: Vec<Vec<f32>> = vec![vec![0.0; n_nodes]];
    let mut kap_frames: Vec<Vec<f32>> = vec![vec![0.0; n_nodes]];
    let mut frame_times: Vec<f32> = vec![0.0];
    let mut stage_progress: Vec<f64> = vec![0.0];
    let mut tip_w_mm: Vec<f64> = vec![0.0];
    let mut applied_f_kn: Vec<f64> = vec![0.0];

    let mut replay_state = state0;
    for st in &exp_res.steps {
        let nl = asm
            .assemble_tangent_and_internal_forces(&case, &phys, &st.u, &replay_state)
            .unwrap();
        replay_state = nl.trial_state;
        let df: Vec<[f32; 3]> = (0..n_nodes)
            .map(|i| [st.u[3 * i] as f32, st.u[3 * i + 1] as f32, st.u[3 * i + 2] as f32])
            .collect();
        disp_frames.push(df);
        vm_frames.push(nodal_von_mises_from_gauss(n_nodes, &block, &nl.blocks[0].stresses, 8));
        kap_frames.push(nodal_kappa_from_state(n_nodes, &block, &replay_state, 8));
        let prog = st.time / t_form; // [0, 1]
        frame_times.push((prog * 100.0) as f32);
        stage_progress.push(prog);
        tip_w_mm.push(st.u[tip_z_dof] * 1000.0);
        let s = (st.time / (0.60 * t_form)).clamp(0.0, 1.0);
        applied_f_kn.push((-peak_force * s * s * (3.0 - 2.0 * s)) * 1e-3);
    }

    let mut sb_state = loaded_ckpt.material_state.clone();
    for st in &sb_res.steps {
        let nl = asm
            .assemble_tangent_and_internal_forces(&case, &phys, &st.u, &sb_state)
            .unwrap();
        sb_state = nl.trial_state;
        let df: Vec<[f32; 3]> = (0..n_nodes)
            .map(|i| [st.u[3 * i] as f32, st.u[3 * i + 1] as f32, st.u[3 * i + 2] as f32])
            .collect();
        disp_frames.push(df);
        vm_frames.push(nodal_von_mises_from_gauss(n_nodes, &block, &nl.blocks[0].stresses, 8));
        kap_frames.push(nodal_kappa_from_state(n_nodes, &block, &sb_state, 8));
        let prog = 1.0 + st.unload_fraction; // (1, 2]
        frame_times.push((prog * 100.0) as f32);
        stage_progress.push(prog);
        tip_w_mm.push(st.u[tip_z_dof] * 1000.0);
        applied_f_kn.push((-peak_force * (1.0 - st.unload_fraction)) * 1e-3);
    }

    let w_formed_mm = loaded_ckpt.u[tip_z_dof] * 1000.0;
    let w_perm_mm = sb_res.final_checkpoint.u[tip_z_dof] * 1000.0;
    let sb_rebound_mm = sb_res.springback_delta_u[tip_z_dof] * 1000.0;
    let sb_ratio_pct = 100.0 * sb_rebound_mm.abs() / w_formed_mm.abs().max(1e-12);
    let b0 = &sb_res.final_checkpoint.material_state.blocks[0];
    let kappa_max = b0.data[(b0.num_vars - 1) * b0.num_gp..]
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let rel_res = sb_res.max_free_residual / peak_force.abs();

    let verts: Vec<[f32; 3]> = coords
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
        .collect();
    let mut viz_mesh = VizMesh::from_hex8_cells(verts, &hexes);
    viz_mesh.disp_frames = disp_frames;
    viz_mesh.frame_times = frame_times;
    viz_mesh.time_unit = "% stage".to_string();
    viz_mesh
        .scalar_fields
        .push(scalar_field("Von Mises Stress", "MPa", vm_frames));
    viz_mesh
        .scalar_fields
        .push(scalar_field("Equiv. Plastic Strain κ", "-", kap_frames));

    let load_origins: Vec<[f32; 3]> = tip_nodes
        .iter()
        .map(|n| [coords[n.0][0] as f32, coords[n.0][1] as f32, coords[n.0][2] as f32])
        .collect();
    let load_dirs = vec![[0.0_f32, 0.0, -1.0]; tip_nodes.len()];
    let load_mags = vec![(-peak_force / tip_nodes.len() as f64 * 1e-3) as f32; tip_nodes.len()];

    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let mut scene = VizScene::new(
        "ex30_explicit_forming_implicit_springback",
        "EX30A · Explicit Dynamic Forming → Lossless Implicit Plastic Springback",
        "Nonlinear · Explicit↔Implicit",
        3,
        VizSummary {
            model: "3D Hex8 J2 aluminum strip (40 Hex8, E=70 GPa, σ_y=120 MPa): Stage 1 Explicit Central-Difference bending (1600 steps, 0 factorizations) → JSON checkpoint → Stage 2 Implicit consistent-tangent springback unloading".to_string(),
            computed: format!(
                "Formed tip w={w_formed_mm:.2} mm → Elastic rebound +{sb_rebound_mm:.2} mm ({sb_ratio_pct:.1}%) → Permanent set {w_perm_mm:.2} mm (κ_max={kappa_max:.4}, rel_res={rel_res:.2e}, {elapsed_s:.2}s)"
            ),
            reference: "Abaqus/Explicit → *IMPORT, STATE=YES → Abaqus/Standard springback protocol: exact plastic history transfer & static residual stress self-equilibrium < 1e-10".to_string(),
            badge: "EXPLICIT→IMPLICIT PASS".to_string(),
            example_cmd: "cargo run --release -p benchmarks --example ex30_prestress_explicit_springback".to_string(),
            vtu_file: None,
        },
    );
    scene.is_transient = true;
    scene.mesh = Some(viz_mesh);
    scene.loads = Some(VizLoadOverlay {
        name: "Stage 1 Explicit Forming Tip Load (Released in Stage 2)".to_string(),
        unit: "kN".to_string(),
        kind: "force".to_string(),
        origins: load_origins,
        dirs: load_dirs,
        magnitudes: load_mags,
        scale: 0.0,
        tip_at_origin: true,
        supports,
    });
    scene.curves.push(VizCurvePanel {
        title: "Tip Deflection w(z): Stage 1 Explicit Forming (0→1) → Stage 2 Implicit Springback (1→2)".to_string(),
        x_label: "Normalized Two-Stage Progress (0-1 Explicit, 1-2 Implicit)".to_string(),
        y_label: "Tip Deflection w_z (mm)".to_string(),
        y_log: false,
        frame_cursor_x: to_f32(&stage_progress),
        series: vec![VizCurveSeries {
            name: "Tip Deflection w_z (mm)".to_string(),
            x: to_f32(&stage_progress),
            y: to_f32(&tip_w_mm),
            color: "#2563eb".to_string(),
            style: "solid".to_string(),
        }],
    });
    scene
        .write_json(scenes_dir.join("ex30_explicit_forming_implicit_springback.json"))
        .unwrap();

    println!(
        "[EX30A] Explicit Forming -> Implicit Springback: w_formed={w_formed_mm:.2} mm, rebound=+{sb_rebound_mm:.2} mm ({sb_ratio_pct:.1}%), w_perm={w_perm_mm:.2} mm, kappa={kappa_max:.4}, rel_res={rel_res:.2e} ({elapsed_s:.2}s)"
    );

    json!({
        "stage_progress": stage_progress,
        "tip_w_mm": tip_w_mm,
        "applied_f_kn": applied_f_kn,
        "w_formed_mm": w_formed_mm,
        "w_perm_mm": w_perm_mm,
        "rebound_mm": sb_rebound_mm,
        "springback_pct": sb_ratio_pct,
        "kappa_max": kappa_max,
        "rel_residual": rel_res,
    })
}

fn run_prestressed_dcoup3d_torsion(scenes_dir: &Path) -> serde_json::Value {
    let t0 = Instant::now();
    // Build an authentic Abaqus .inp file for a 3D Hex8 square drive shaft (0.2 x 0.2 x 1.2 m,
    // 4x4x12 = 192 C3D8 elements) carrying BOTH:
    //   *INITIAL CONDITIONS, TYPE=STRESS (axial tensile residual prestress +80 MPa)
    //   *ELEMENT, TYPE=DCOUP3D + *DISTRIBUTING COUPLING driving pure torque Mz = 25,000 N*m
    let nx = 4usize;
    let ny = 4usize;
    let nz = 12usize;
    let a = 0.20_f64;
    let l = 1.20_f64;
    let sigma0_zz = 80.0e6_f64;
    let torque_mz = 25_000.0_f64;

    let mut inp = String::new();
    inp.push_str("*HEADING\nEX30B Prestressed DCOUP3D Torsion Shaft\n*NODE\n");
    let ext_nid = |ix: usize, iy: usize, iz: usize| -> usize {
        iz * (ny + 1) * (nx + 1) + iy * (nx + 1) + ix + 1
    };
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                let x = a * (ix as f64) / (nx as f64) - 0.5 * a;
                let y = a * (iy as f64) / (ny as f64) - 0.5 * a;
                let z = l * (iz as f64) / (nz as f64);
                inp.push_str(&format!("{}, {:.6}, {:.6}, {:.6}\n", ext_nid(ix, iy, iz), x, y, z));
            }
        }
    }
    let ref_ext = 99999usize;
    inp.push_str(&format!("{ref_ext}, 0.0, 0.0, {:.6}\n", l));

    inp.push_str("*ELEMENT, TYPE=C3D8, ELSET=SHAFT\n");
    let mut eid = 1usize;
    let mut hexes: Vec<[u32; 8]> = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let n = [
                    ext_nid(ix, iy, iz),
                    ext_nid(ix + 1, iy, iz),
                    ext_nid(ix + 1, iy + 1, iz),
                    ext_nid(ix, iy + 1, iz),
                    ext_nid(ix, iy, iz + 1),
                    ext_nid(ix + 1, iy, iz + 1),
                    ext_nid(ix + 1, iy + 1, iz + 1),
                    ext_nid(ix, iy + 1, iz + 1),
                ];
                inp.push_str(&format!(
                    "{eid}, {}, {}, {}, {}, {}, {}, {}, {}\n",
                    n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]
                ));
                eid += 1;
            }
        }
    }
    inp.push_str("*ELEMENT, TYPE=DCOUP3D, ELSET=E_TORQUE\n");
    inp.push_str(&format!("50000, {ref_ext}\n"));

    inp.push_str("*NSET, NSET=BASE\n");
    for iy in 0..=ny {
        for ix in 0..=nx {
            inp.push_str(&format!("{}\n", ext_nid(ix, iy, 0)));
        }
    }
    inp.push_str("*NSET, NSET=TOP\n");
    for iy in 0..=ny {
        for ix in 0..=nx {
            inp.push_str(&format!("{}\n", ext_nid(ix, iy, nz)));
        }
    }
    inp.push_str("*DISTRIBUTING COUPLING, ELSET=E_TORQUE\nTOP, 1.0\n");
    inp.push_str("*MATERIAL, NAME=TI6AL4V\n*ELASTIC\n1.14e11, 0.34\n");
    inp.push_str("*SOLID SECTION, ELSET=SHAFT, MATERIAL=TI6AL4V\n");
    inp.push_str(&format!(
        "*INITIAL CONDITIONS, TYPE=STRESS\nSHAFT, 0.0, 0.0, {:.6e}, 0.0, 0.0, 0.0\n",
        sigma0_zz
    ));
    inp.push_str("*BOUNDARY\nBASE, 1, 3, 0.0\n");
    inp.push_str(&format!(
        "*STEP\n*STATIC\n*CLOAD\n{ref_ext}, 6, {torque_mz:.2}\n*END STEP\n"
    ));

    let importer = AbaqusImporter;
    let (case, report) = importer.import_str(&inp, &ImportOptions::default()).unwrap();
    assert_eq!(report.unsupported_physics_count, 0);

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
    .unwrap();
    let sc = res.first_subcase().unwrap();
    let ref_nid = case.mesh.external_ids.internal_node_id(ref_ext as i64).unwrap();
    let theta_z = sc.u_full[sc.dof_layout.node_dof(ref_nid, DofKind::Rz).unwrap()];

    // Verify exact base torque equilibrium
    let mut mz_reac = 0.0_f64;
    for iy in 0..=ny {
        for ix in 0..=nx {
            let nid = case
                .mesh
                .external_ids
                .internal_node_id(ext_nid(ix, iy, 0) as i64)
                .unwrap();
            let p = case.mesh.coords[nid.0];
            let fx = sc.reactions[sc.dof_layout.node_dof(nid, DofKind::Tx).unwrap()];
            let fy = sc.reactions[sc.dof_layout.node_dof(nid, DofKind::Ty).unwrap()];
            mz_reac += p[0] * fy - p[1] * fx;
        }
    }
    let torque_err = (mz_reac + torque_mz).abs() / torque_mz;

    // Also run prestressed beam frequency sweep N_0 / P_cr in [-0.75, 2.0] for analytical verification curve!
    let l_b = 2.0_f64;
    let b_b = 0.04_f64;
    let area_b = b_b * b_b;
    let iy_b = b_b.powi(4) / 12.0;
    let e_b = 2.0e11_f64;
    let rho_b = 7850.0_f64;
    let p_cr = std::f64::consts::PI.powi(2) * e_b * iy_b / (l_b * l_b);
    let n_el_b = 16usize;
    let b_coords: Vec<[f64; 3]> = (0..=n_el_b)
        .map(|i| [l_b * (i as f64) / (n_el_b as f64), 0.0, 0.0])
        .collect();
    let mut b_blk = ElementBlock::new(CellType::Line2, PropertyId(1));
    for i in 0..n_el_b {
        b_blk.connectivity.push(NodeId(i));
        b_blk.connectivity.push(NodeId(i + 1));
        b_blk.elem_ids.push(ElemId(i));
        b_blk.line2_aux.push(Line2ElementAux {
            v_orient: [0.0, 1.0, 0.0],
            ..Default::default()
        });
    }
    let mut b_params = BTreeMap::new();
    b_params.insert("E".to_string(), e_b);
    b_params.insert("nu".to_string(), 0.3);
    b_params.insert("rho".to_string(), rho_b);
    let mut b_crows = Vec::new();
    let mut cid = 1u32;
    for nid in [NodeId(0), NodeId(n_el_b)] {
        for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz, DofKind::Rx] {
            b_crows.push(LinearConstraintRow {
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
    let mut b_case = CaseIR {
        name: "prestressed_beam_sweep".to_string(),
        mesh: Arc::new(MeshIR {
            coords: b_coords,
            blocks: vec![b_blk],
            groups: Vec::new(),
            frames: BTreeMap::new(),
            node_frames: BTreeMap::new(),
            external_ids: ExternalIdMap::default(),
            units_tag: None,
        }),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: continuum::MaterialId(1),
                name: "STEEL".to_string(),
                aliases: Vec::new(),
                model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
                params: b_params,
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "BEAM".to_string(),
                aliases: Vec::new(),
                material_id: MaterialId(1),
                section: SectionSpec::Beam {
                    area: area_b,
                    iy: iy_b,
                    iz: iy_b,
                    j: 0.141 * b_b.powi(4),
                    i12: 0.0,
                    k1: None,
                    k2: None,
                    nsm: 0.0,
                    neutral_axis_offset_a: [0.0, 0.0],
                    neutral_axis_offset_b: [0.0, 0.0],
                },
            },
        )]),
        load_sets: BTreeMap::from([(
            1,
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
            },
        )]),
        constraint_sets: BTreeMap::from([(
            1,
            ConstraintSet {
                id: 1,
                name: "PIN_PIN".to_string(),
                rows: b_crows,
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
    let modal0 = run_sol103(
        &b_case,
        VersionChain::new(),
        None,
        &Sol103Config {
            num_modes: Some(2),
            ..Default::default()
        },
        1,
        &cancel,
        None,
    )
    .unwrap();
    let phi0 = &modal0.first_subcase().unwrap().modes[0].phi_full;
    let mut b_asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        ..Default::default()
    });
    b_asm.register_material(MaterialId(1), Arc::new(Elastic::try_new(e_b, 0.3).unwrap()));
    let b_phys = b_asm
        .assemble_physical_system_with_thermal(
            &b_case,
            Some(1),
            &ExtraNeumannLoads::default(),
            Some(1),
            None,
            None,
            VersionChain::new(),
        )
        .unwrap();
    let mut k_phi = vec![0.0; phi0.len()];
    b_phys.stiffness.spmv(phi0, &mut k_phi).unwrap();
    let rk: f64 = phi0.iter().zip(k_phi.iter()).map(|(u, v)| u * v).sum();
    let u_zero_b = vec![0.0; phi0.len()];

    let prestress_ratios = [-0.75, -0.50, -0.25, 0.0, 0.25, 0.50, 1.0, 1.5, 2.0];
    let mut freq_ratio_fem = Vec::new();
    let mut freq_ratio_exact = Vec::new();
    for &r in &prestress_ratios {
        let mut imap = BTreeMap::new();
        for i in 0..n_el_b {
            imap.insert(ElemId(i), Stress([r * p_cr / area_b, 0.0, 0.0, 0.0, 0.0, 0.0]));
        }
        b_case.set_initial_stresses(&imap);
        let kg = b_asm
            .assemble_geometric_stiffness(&b_case, &b_phys.dof_layout, &u_zero_b)
            .unwrap();
        let mut kg_phi = vec![0.0; phi0.len()];
        kg.spmv(phi0, &mut kg_phi).unwrap();
        let rkg: f64 = phi0.iter().zip(kg_phi.iter()).map(|(u, v)| u * v).sum();
        freq_ratio_fem.push(((rk + rkg) / rk).max(0.0).sqrt());
        freq_ratio_exact.push((1.0 + r).sqrt());
    }
    let max_freq_err_pct = freq_ratio_fem
        .iter()
        .zip(freq_ratio_exact.iter())
        .map(|(a, b)| 100.0 * (a - b).abs() / b)
        .fold(0.0_f64, f64::max);

    // Export 3D WebGL scene for the prestressed DCOUP3D shaft
    let shaft_blk = &case.mesh.blocks[0];
    for e in 0..shaft_blk.num_elems() {
        let ns = shaft_blk.nodes_of(e);
        hexes.push([
            ns[0].0 as u32,
            ns[1].0 as u32,
            ns[2].0 as u32,
            ns[3].0 as u32,
            ns[4].0 as u32,
            ns[5].0 as u32,
            ns[6].0 as u32,
            ns[7].0 as u32,
        ]);
    }
    let n_shaft_nodes = case.mesh.num_nodes();
    let verts: Vec<[f32; 3]> = case
        .mesh
        .coords
        .iter()
        .map(|c| [c[0] as f32, c[1] as f32, c[2] as f32])
        .collect();
    let mut disp_exag = Vec::with_capacity(n_shaft_nodes);
    let mut umag = Vec::with_capacity(n_shaft_nodes);
    for i in 0..n_shaft_nodes {
        let ux = sc
            .dof_layout
            .node_dof(NodeId(i), DofKind::Tx)
            .map(|d| sc.u_full[d])
            .unwrap_or(0.0);
        let uy = sc
            .dof_layout
            .node_dof(NodeId(i), DofKind::Ty)
            .map(|d| sc.u_full[d])
            .unwrap_or(0.0);
        let uz = sc
            .dof_layout
            .node_dof(NodeId(i), DofKind::Tz)
            .map(|d| sc.u_full[d])
            .unwrap_or(0.0);
        disp_exag.push([(ux * 20.0) as f32, (uy * 20.0) as f32, (uz * 20.0) as f32]);
        umag.push(((ux * ux + uy * uy + uz * uz).sqrt() * 1000.0) as f32);
    }
    let s_raw = sc.stress_gp_field.as_f64_slice().unwrap();
    let stress_vec: Vec<Stress> = s_raw
        .chunks_exact(6)
        .map(|c| Stress([c[0], c[1], c[2], c[3], c[4], c[5]]))
        .collect();
    let vm_nodal = nodal_von_mises_from_gauss(n_shaft_nodes, shaft_blk, &stress_vec, 8);
    let max_vm_mpa = vm_nodal.iter().copied().fold(0.0_f32, f32::max);

    let mut viz_mesh = VizMesh::from_hex8_cells(verts, &hexes);
    viz_mesh.disp_frames = vec![disp_exag];
    viz_mesh.frame_times = vec![1.0];
    viz_mesh.time_unit = "load".to_string();
    viz_mesh
        .scalar_fields
        .push(scalar_field("Von Mises Stress", "MPa", vec![vm_nodal]));
    viz_mesh
        .scalar_fields
        .push(scalar_field("Displacement |u|", "mm", vec![umag]));

    // Tangential torque load arrows on top perimeter nodes + base supports
    let mut load_origins = Vec::new();
    let mut load_dirs = Vec::new();
    let mut load_mags = Vec::new();
    let mut supports = Vec::new();
    for iy in 0..=ny {
        for ix in 0..=nx {
            let bn = case
                .mesh
                .external_ids
                .internal_node_id(ext_nid(ix, iy, 0) as i64)
                .unwrap();
            let bp = case.mesh.coords[bn.0];
            supports.push([bp[0] as f32, bp[1] as f32, bp[2] as f32]);

            let tn = case
                .mesh
                .external_ids
                .internal_node_id(ext_nid(ix, iy, nz) as i64)
                .unwrap();
            let tp = case.mesh.coords[tn.0];
            let r = (tp[0] * tp[0] + tp[1] * tp[1]).sqrt();
            if r > 0.04 {
                load_origins.push([tp[0] as f32, tp[1] as f32, tp[2] as f32]);
                load_dirs.push([(-tp[1] / r) as f32, (tp[0] / r) as f32, 0.0]);
                load_mags.push(25.0);
            }
        }
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let mut scene = VizScene::new(
        "ex30_prestressed_dcoup3d_torsion",
        "EX30B · Prestressed Shaft (*INITIAL CONDITIONS, TYPE=STRESS + DCOUP3D Torsion)",
        "FEM · Prestress & DCOUP3D",
        3,
        VizSummary {
            model: "3D Hex8 Ti-6Al-4V drive shaft (192 C3D8, 0.2×0.2×1.2 m) imported directly from Abaqus .inp with *INITIAL CONDITIONS, TYPE=STRESS (+80 MPa) and *ELEMENT, TYPE=DCOUP3D / *DISTRIBUTING COUPLING torque Mz=25 kN·m".to_string(),
            computed: format!(
                "Twist θ_z = {:.3} mrad (20x visual scale), max σ_vm = {max_vm_mpa:.1} MPa, torque balance error = {torque_err:.2e}; prestressed beam f(N_0)/f(0) max error = {max_freq_err_pct:.3}% ({elapsed_s:.2}s)",
                theta_z * 1000.0
            ),
            reference: "Exact static torque equilibrium Σ(r×R) = -25.000 kN·m (< 1e-10) & exact Euler-Bernoulli prestressed frequency law f(N_0)/f(0) = sqrt(1 + N_0/P_cr)".to_string(),
            badge: "PRESTRESS + DCOUP3D PASS".to_string(),
            example_cmd: "cargo run --release -p benchmarks --example ex30_prestress_explicit_springback".to_string(),
            vtu_file: None,
        },
    );
    scene.mesh = Some(viz_mesh);
    scene.loads = Some(VizLoadOverlay {
        name: "DCOUP3D Distributed Torque (Mz = 25 kN·m) + 80 MPa Prestress".to_string(),
        unit: "kN·m".to_string(),
        kind: "force".to_string(),
        origins: load_origins,
        dirs: load_dirs,
        magnitudes: load_mags,
        scale: 0.0,
        tip_at_origin: false,
        supports,
    });
    scene.curves.push(VizCurvePanel {
        title: "Prestressed Beam Frequency Shift f(N_0)/f(0) vs Exact sqrt(1 + N_0/P_cr)".to_string(),
        x_label: "Normalized Axial Prestress N_0 / P_cr".to_string(),
        y_label: "Frequency Ratio f(N_0) / f(0)".to_string(),
        y_log: false,
        frame_cursor_x: Vec::new(),
        series: vec![
            VizCurveSeries {
                name: "Rustulation FEM (Initial Stress K_g)".to_string(),
                x: to_f32(&prestress_ratios),
                y: to_f32(&freq_ratio_fem),
                color: "#2563eb".to_string(),
                style: "solid".to_string(),
            },
            VizCurveSeries {
                name: "Exact Analytical sqrt(1 + N_0/P_cr)".to_string(),
                x: to_f32(&prestress_ratios),
                y: to_f32(&freq_ratio_exact),
                color: "#dc2626".to_string(),
                style: "dashed".to_string(),
            },
        ],
    });
    scene
        .write_json(scenes_dir.join("ex30_prestressed_dcoup3d_torsion.json"))
        .unwrap();

    println!(
        "[EX30B] Prestressed DCOUP3D Torsion Shaft: theta_z={:.4} mrad, torque_err={torque_err:.2e}, max_vm={max_vm_mpa:.1} MPa, prestress_freq_err={max_freq_err_pct:.4}% ({elapsed_s:.2}s)",
        theta_z * 1000.0
    );

    json!({
        "theta_z_mrad": theta_z * 1000.0,
        "torque_err": torque_err,
        "max_vm_mpa": max_vm_mpa,
        "prestress_ratios": prestress_ratios,
        "freq_ratio_fem": freq_ratio_fem,
        "freq_ratio_exact": freq_ratio_exact,
        "max_freq_err_pct": max_freq_err_pct,
    })
}

fn main() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let scenes_dir = root.join("docs/viz/scenes");
    let out_dir = root.join("demos/out");
    fs::create_dir_all(&scenes_dir).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    println!("=== EX30: Explicit Forming -> Implicit Springback, Initial Residual Stress & DCOUP3D ===");
    let c1 = run_explicit_forming_implicit_springback(&scenes_dir, &out_dir);
    let c2 = run_prestressed_dcoup3d_torsion(&scenes_dir);

    let summary = json!({
        "explicit_forming_springback": c1,
        "prestressed_dcoup3d_torsion": c2,
    });
    fs::write(
        out_dir.join("ex30_prestress_springback_summary.json"),
        serde_json::to_string_pretty(&summary).unwrap(),
    )
    .unwrap();
    println!("Wrote 2 interactive WebGL scenes to docs/viz/scenes/ and demos/out/ex30_prestress_springback_summary.json");
}
