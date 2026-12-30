//! Ex23 · Extended Finite Element Method (XFEM):
//! 1. Mode-I SENT Plate (`a/W` sweep vs Tada-Paris-Irwin exact `F(a/W)`) + crack-split deformed mesh
//! 2. Mixed-Mode 45 deg Inclined Center Crack (`K_I`, `K_II`, Erdogan-Sih `theta_c` vs analytical)
//! 3. Multi-Step Zero-Remeshing Crack Propagation (9 steps on fixed Quad4 background mesh, per-step WebGL frames)
//! 4. 3D `Hex8` Single-Edge Cracked Solid Block (3D COD thickness profile, 3D `K_I`, 3D crack-split surface mesh)
//!
//! Run:
//!   `cargo run --release --locked -p benchmarks --example ex23_xfem_fracture_propagation`
//!   `cargo run --release --locked -p benchmarks --example ex23_xfem_fracture_propagation -- --json /tmp/test_ex23.json`

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use plugin_xfem::{
    compute_sif_2d, griffith_inclined_exact, propagate_crack_2d, solve_xfem_2d,
    solve_xfem_3d_block, tada_sent_geometry_factor, tada_sent_ki, BoundaryConditions2D, Crack2D,
    ElasticMaterial2D, ElasticMaterial3D, Mesh2D, Mesh3D, PlaneMode, PropagationConfig,
    SplitSurfaceMesh, Xfem3DConfig, XfemConfig2D,
};
use serde_json::json;

fn r5(v: f64) -> f64 {
    (v * 100_000.0).round() / 100_000.0
}

fn r3(v: f64) -> f64 {
    (v * 1_000.0).round() / 1_000.0
}

fn mesh2d_json(m: &Mesh2D) -> serde_json::Value {
    json!({
        "x_min": m.x_min,
        "x_max": m.x_max,
        "y_min": m.y_min,
        "y_max": m.y_max,
        "nx": m.nx,
        "ny": m.ny,
    })
}

fn split_mesh_fields(s: &SplitSurfaceMesh) -> (serde_json::Value, serde_json::Value, serde_json::Value, serde_json::Value, serde_json::Value, serde_json::Value) {
    let verts: Vec<[f64; 3]> = s
        .vertices
        .iter()
        .map(|v| [r5(v[0]), r5(v[1]), r5(v[2])])
        .collect();
    let disps: Vec<[f64; 3]> = s
        .displacements
        .iter()
        .map(|u| [u[0], u[1], u[2]])
        .collect();
    let vm: Vec<f64> = s.von_mises.iter().map(|&v| r3(v)).collect();
    (
        json!(verts),
        json!(s.triangles),
        json!(s.edges),
        json!(s.aux_edges),
        json!(disps),
        json!(vm),
    )
}

fn run_sent_mode1() -> (serde_json::Value, f64, f64, f64) {
    let w = 1.0_f64;
    let h = 2.0_f64;
    let sigma = 1.0e6_f64;
    let mesh = Mesh2D::try_new(0.0, w, 0.0, h, 26, 52).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);
    let y_crack = 0.5 * h + 0.37 * mesh.hy();

    // Primary benchmark at a/W = 0.4 for dramatic crack-mouth opening in WebGL
    let a_main = 0.4 * w;
    let crack_main = Crack2D::edge_crack([0.0, y_crack], [a_main, y_crack]).unwrap();
    let sol_main = solve_xfem_2d(&mesh, &crack_main, mat, &bc, XfemConfig2D::default()).unwrap();
    let sif_main = compute_sif_2d(&sol_main, 0, 2.6 * mesh.h_char());
    let ki_tada_main = tada_sent_ki(sigma, a_main, w);
    let rel_err_main = (sif_main.ki - ki_tada_main).abs() / ki_tada_main * 100.0;

    let heaviside_nodes: Vec<[f64; 2]> = sol_main
        .enrichment
        .heaviside_nodes
        .iter()
        .map(|&n| {
            let p = mesh.node_coords(n);
            [r5(p[0]), r5(p[1])]
        })
        .collect();
    let tip_nodes: Vec<[f64; 2]> = sol_main
        .enrichment
        .tip_nodes
        .iter()
        .map(|&(n, _)| {
            let p = mesh.node_coords(n);
            [r5(p[0]), r5(p[1])]
        })
        .collect();

    let split = sol_main.extract_split_mesh();
    let (verts, tris, edges, aux_edges, disps, vm) = split_mesh_fields(&split);
    let cod = sol_main.crack_opening_profile(20);

    // a/W sweep against Tada-Paris-Irwin handbook curve
    let mut sweep = Vec::new();
    for a_over_w in [0.20_f64, 0.30, 0.40, 0.50] {
        let a = a_over_w * w;
        let (ki_c, kii_c) = if (a_over_w - 0.40).abs() < 1e-12 {
            (sif_main.ki, sif_main.kii)
        } else {
            let cr = Crack2D::edge_crack([0.0, y_crack], [a, y_crack]).unwrap();
            let s = solve_xfem_2d(&mesh, &cr, mat, &bc, XfemConfig2D::default()).unwrap();
            let sf = compute_sif_2d(&s, 0, 2.6 * mesh.h_char());
            (sf.ki, sf.kii)
        };
        let ki_ex = tada_sent_ki(sigma, a, w);
        let k0 = sigma * (std::f64::consts::PI * a).sqrt();
        sweep.push(json!({
            "a_over_w": a_over_w,
            "ki_computed": ki_c,
            "kii_computed": kii_c,
            "ki_tada_exact": ki_ex,
            "f_computed": ki_c / k0,
            "f_tada_exact": tada_sent_geometry_factor(a_over_w),
            "rel_err_pct": (ki_c - ki_ex).abs() / ki_ex * 100.0,
        }));
    }

    let payload = json!({
        "mesh": mesh2d_json(&mesh),
        "a_over_w": 0.4,
        "y_crack": r5(y_crack),
        "sigma": sigma,
        "crack_polyline": crack_main.points,
        "heaviside_nodes": heaviside_nodes,
        "tip_nodes": tip_nodes,
        "ki_computed": sif_main.ki,
        "ki_tada_exact": ki_tada_main,
        "kii_computed": sif_main.kii,
        "rel_err_pct": rel_err_main,
        "backward_error": sol_main.backward_error,
        "cod_profile": cod,
        "a_over_w_sweep": sweep,
        "vertices": verts,
        "triangles": tris,
        "edges": edges,
        "aux_edges": aux_edges,
        "displacements": disps,
        "von_mises": vm,
    });
    (payload, sif_main.ki, ki_tada_main, rel_err_main)
}

fn run_mixed_mode_45() -> (serde_json::Value, f64, f64, f64) {
    let w = 2.0_f64;
    let h = 4.0_f64;
    let a = 0.22_f64;
    let beta_deg = 45.0_f64;
    let beta_rad = beta_deg.to_radians();
    let sigma = 1.0e6_f64;

    let mesh = Mesh2D::try_new(0.0, w, 0.0, h, 32, 64).unwrap();
    let center = [0.5 * w + 0.19 * mesh.hx(), 0.5 * h + 0.23 * mesh.hy()];
    let crack = Crack2D::center_crack(center, a, beta_rad).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);

    let sol = solve_xfem_2d(&mesh, &crack, mat, &bc, XfemConfig2D::default()).unwrap();
    let sif = compute_sif_2d(&sol, 1, 2.5 * mesh.h_char());
    let (ki_ex, kii_ex, theta_ex) = griffith_inclined_exact(sigma, a, beta_rad);

    let ki_err = (sif.ki - ki_ex).abs() / ki_ex * 100.0;
    let kii_err = (sif.kii - kii_ex).abs() / kii_ex * 100.0;
    let theta_err = (sif.theta_c_deg - theta_ex).abs();

    let heaviside_nodes: Vec<[f64; 2]> = sol
        .enrichment
        .heaviside_nodes
        .iter()
        .map(|&n| {
            let p = mesh.node_coords(n);
            [r5(p[0]), r5(p[1])]
        })
        .collect();
    let tip_nodes: Vec<[f64; 2]> = sol
        .enrichment
        .tip_nodes
        .iter()
        .map(|&(n, _)| {
            let p = mesh.node_coords(n);
            [r5(p[0]), r5(p[1])]
        })
        .collect();

    let split = sol.extract_split_mesh();
    let (verts, tris, edges, aux_edges, disps, vm) = split_mesh_fields(&split);

    let payload = json!({
        "mesh": mesh2d_json(&mesh),
        "beta_deg": beta_deg,
        "half_length": a,
        "crack_polyline": crack.points,
        "heaviside_nodes": heaviside_nodes,
        "tip_nodes": tip_nodes,
        "ki_computed": sif.ki,
        "kii_computed": sif.kii,
        "theta_c_deg_computed": sif.theta_c_deg,
        "ki_exact": ki_ex,
        "kii_exact": kii_ex,
        "theta_c_deg_exact": theta_ex,
        "ki_rel_err_pct": ki_err,
        "kii_rel_err_pct": kii_err,
        "theta_c_abs_err_deg": theta_err,
        "vertices": verts,
        "triangles": tris,
        "edges": edges,
        "aux_edges": aux_edges,
        "displacements": disps,
        "von_mises": vm,
    });
    (payload, ki_err, kii_err, sif.theta_c_deg)
}

fn run_propagation() -> (serde_json::Value, usize, f64, f64) {
    let w = 1.0_f64;
    let h = 2.0_f64;
    let sigma = 1.0e6_f64;
    let mesh = Mesh2D::try_new(0.0, w, 0.0, h, 24, 48).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);

    let init_angle_deg = 35.0_f64;
    let a0 = 0.22_f64;
    let mouth = [0.0, 0.91];
    let tip0 = [
        mouth[0] + a0 * init_angle_deg.to_radians().cos(),
        mouth[1] + a0 * init_angle_deg.to_radians().sin(),
    ];
    let initial_crack = Crack2D::edge_crack(mouth, tip0).unwrap();

    let cfg = PropagationConfig {
        num_steps: 9,
        step_length: 0.055,
        q_radius_factor: 2.5,
        xfem_cfg: XfemConfig2D::default(),
        max_kink_deg: 75.0,
        capture_split_meshes: true,
    };

    let res = propagate_crack_2d(&mesh, &initial_crack, mat, &bc, cfg).unwrap();

    let mut history = Vec::with_capacity(res.steps.len());
    let mut frames = Vec::with_capacity(res.steps.len());

    for rec in &res.steps {
        history.push(json!({
            "step": rec.step,
            "a_len": r5(rec.crack_length),
            "tip_pos": [r5(rec.tip_pos[0]), r5(rec.tip_pos[1])],
            "tip_angle_deg": r3(rec.tip_angle_deg),
            "K_I": rec.ki,
            "K_II": rec.kii,
            "theta_c_deg": r3(rec.theta_c_deg),
            "kii_over_ki": rec.kii / rec.ki,
            "min_cod": rec.min_cod,
            "max_cod": rec.max_cod,
            "num_heaviside_nodes": rec.num_heaviside_nodes,
            "num_tip_nodes": rec.num_tip_nodes,
        }));
        let split = rec.split_mesh.as_ref().unwrap();
        let (verts, tris, edges, aux_edges, disps, vm) = split_mesh_fields(split);
        frames.push(json!({
            "step": rec.step,
            "a_len": r5(rec.crack_length),
            "K_I": rec.ki,
            "K_II": rec.kii,
            "theta_c_deg": r3(rec.theta_c_deg),
            "crack_polyline": rec.crack_polyline,
            "vertices": verts,
            "triangles": tris,
            "edges": edges,
            "aux_edges": aux_edges,
            "displacements": disps,
            "von_mises": vm,
        }));
    }

    let s0 = &res.steps[0];
    let sf = res.steps.last().unwrap();
    let payload = json!({
        "mesh": mesh2d_json(&mesh),
        "initial_angle_deg": init_angle_deg,
        "step_length": cfg.step_length,
        "num_steps": res.steps.len().saturating_sub(1),
        "final_crack_polyline": res.final_crack.points,
        "history": history,
        "frames": frames,
    });
    (
        payload,
        res.steps.len().saturating_sub(1),
        (s0.kii / s0.ki).abs(),
        (sf.kii / sf.ki).abs(),
    )
}

fn run_crack_3d() -> (serde_json::Value, f64, f64, f64) {
    let lx = 1.0_f64;
    let ly = 2.0_f64;
    let lz = 0.4_f64;
    let a = 0.3_f64;
    let sigma = 1.0e6_f64;

    let mesh = Mesh3D::try_new(lx, ly, lz, 14, 28, 4).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let y_crack = 0.5 * ly + 0.37 * mesh.hy();

    let cfg = Xfem3DConfig {
        crack_length: a,
        y_crack,
        sigma_tension: sigma,
        z_plane_strain_rollers: false,
        q_radius_factor: 2.5,
    };

    let sol = solve_xfem_3d_block(&mesh, mat, cfg).unwrap();
    let ki_ref = tada_sent_ki(sigma, a, lx);
    let rel_err = (sol.ki_avg - ki_ref).abs() / ki_ref * 100.0;
    let cod = sol.cod_across_thickness(0.05, 9);
    let cod_mid = cod[4].cod_y;
    let sym_err = (0..4)
        .map(|k| (cod[k].cod_y - cod[8 - k].cod_y).abs() / cod_mid.max(1e-30))
        .fold(0.0_f64, f64::max);

    let split = sol.extract_split_surface_mesh();
    let (verts, tris, edges, aux_edges, disps, vm) = split_mesh_fields(&split);

    let payload = json!({
        "mesh": {
            "lx": mesh.lx,
            "ly": mesh.ly,
            "lz": mesh.lz,
            "nx": mesh.nx,
            "ny": mesh.ny,
            "nz": mesh.nz,
        },
        "crack_length": a,
        "y_crack": r5(y_crack),
        "sigma": sigma,
        "total_dofs": sol.total_dofs,
        "num_heaviside_nodes": sol.heaviside_nodes.len(),
        "num_front_nodes": sol.front_nodes.len(),
        "ki_computed": sol.ki_avg,
        "ki_tada_ref": ki_ref,
        "ki_rel_err_pct": rel_err,
        "ki_per_z_layer": sol.ki_per_z_layer,
        "cod_profile": cod,
        "cod_z_symmetry_err": sym_err,
        "vertices": verts,
        "triangles": tris,
        "edges": edges,
        "aux_edges": aux_edges,
        "displacements": disps,
        "von_mises": vm,
    });
    (payload, sol.ki_avg, ki_ref, rel_err)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut json_out: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--json" && i + 1 < args.len() {
            json_out = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else if let Some(rest) = args[i].strip_prefix("--json=") {
            json_out = Some(PathBuf::from(rest));
            i += 1;
        } else {
            i += 1;
        }
    }

    let t0 = Instant::now();
    let (sent, sent_ki, sent_ref, sent_err) = run_sent_mode1();
    let (mixed45, m45_err_i, m45_err_ii, m45_theta) = run_mixed_mode_45();
    let (prop, prop_steps, prop_mix0, prop_mixf) = run_propagation();
    let (crack3d, k3_val, k3_ref, k3_err) = run_crack_3d();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Ex23 XFEM Fracture Mechanics ({elapsed_ms:.1} ms):\n  \
         SENT Mode-I (a/W=0.4): K_I={sent_ki:.4e} vs Tada={sent_ref:.4e} (err={sent_err:.2}%)\n  \
         Mixed-Mode 45deg: K_I err={m45_err_i:.2}%, K_II err={m45_err_ii:.2}%, theta_c={m45_theta:.2} deg (exact -53.13 deg)\n  \
         Zero-Remesh Propagation: {prop_steps} steps, |K_II/K_I| dropped {prop_mix0:.3} -> {prop_mixf:.3}\n  \
         3D Hex8 Cracked Block: K_I={k3_val:.4e} vs Tada={k3_ref:.4e} (err={k3_err:.2}%)"
    );

    if let Some(path) = json_out {
        let payload = json!({
            "id": "ex23",
            "title": "XFEM Fracture Mechanics: SENT Mode-I, Mixed-Mode 45deg, Zero-Remesh Crack Propagation & 3D Hex8 Cracked Solid",
            "elapsed_ms": elapsed_ms,
            "plot_data": {
                "sent_mode1": sent,
                "mixed_mode_45": mixed45,
                "propagation": prop,
                "crack_3d": crack3d,
            }
        });
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).unwrap();
            }
        }
        fs::write(&path, serde_json::to_string(&payload).unwrap()).unwrap();
    }
}
