//! Ex25 · 2D & 3D Compressive Frictional-Contact XFEM & Wing Crack Propagation Showcase:
//! 1. Coulomb Friction Sweep (`mu = 0.0..1.2`) on 45-deg compressive crack vs exact analytical
//!    `K_II = max(0, |tau| - mu * |sigma_n|) * sqrt(pi * a)` (sliding -> frictional lock!)
//! 2. 2D Uniaxial-Compression S-Shaped Wing Crack Propagation (`mu = 0.3`, 7 steps):
//!    main 45-deg flaw stays tightly closed in non-penetrating frictional sliding while BOTH tips
//!    kink at +-70.5 deg and open in tension, curving smoothly toward the vertical compression axis!
//! 3. 3D Uniaxial-Compression Wing Crack Propagation on fixed Hex8 block (`mu = 0.3`, 5 steps)
//!    with 3D internal crack surface overlay + X-ray WebGL visualization!
//!
//! Run:
//!   cargo run --release -p benchmarks --example ex25_xfem_wing_crack_contact -- --json /tmp/gallery_data/ex25_xfem_wing_crack_contact.json

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use plugin_xfem::{
    compute_sif_2d_contact, frictional_inclined_crack_exact_kii, propagate_wing_crack_2d,
    propagate_wing_crack_3d, solve_xfem_2d_contact, uniaxial_compression_3d_y,
    uniaxial_compression_y, ContactConfig2D, ContactConfig3D, Crack2D, CrackSurface3D,
    CrackSurfaceOverlay3D, ElasticMaterial2D, ElasticMaterial3D, Mesh2D, Mesh3D, PlaneMode,
    SplitSurfaceMesh, WingCrackConfig2D, WingCrackConfig3D,
};
use serde_json::json;

fn r5(v: f64) -> f64 {
    (v * 1e5).round() / 1e5
}

fn r3(v: f64) -> f64 {
    (v * 1e3).round() / 1e3
}

fn split_to_json(s: &SplitSurfaceMesh) -> serde_json::Value {
    let verts: Vec<[f64; 3]> = s
        .vertices
        .iter()
        .map(|v| [r5(v[0]), r5(v[1]), r5(v[2])])
        .collect();
    let vm: Vec<f64> = s.von_mises.iter().map(|&v| r3(v)).collect();
    json!({
        "vertices": verts,
        "triangles": s.triangles,
        "edges": s.edges,
        "aux_edges": s.aux_edges,
        "displacements": s.displacements,
        "von_mises": vm,
    })
}

fn overlay_to_json(o: &CrackSurfaceOverlay3D) -> serde_json::Value {
    let verts: Vec<[f64; 3]> = o
        .vertices
        .iter()
        .map(|v| [r5(v[0]), r5(v[1]), r5(v[2])])
        .collect();
    let front: Vec<[f64; 3]> = o
        .front_polyline
        .iter()
        .map(|v| [r5(v[0]), r5(v[1]), r5(v[2])])
        .collect();
    json!({
        "vertices": verts,
        "triangles": o.triangles,
        "displacements": o.displacements,
        "front_polyline": front,
        "front_displacements": o.front_displacements,
    })
}

fn run_friction_sweep() -> (serde_json::Value, f64, f64) {
    let mesh = Mesh2D::try_new(0.0, 2.0, 0.0, 4.0, 28, 56).unwrap();
    let center = [1.0 + 0.19 * mesh.hx(), 2.0 + 0.23 * mesh.hy()];
    let a = 0.22;
    let beta = 45.0_f64.to_radians();
    let crack = Crack2D::center_crack(center, a, beta).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let sigma_c = 1.0e6;
    let bc = uniaxial_compression_y(&mesh, sigma_c);

    let mut rows = Vec::new();
    let mut err_mu03 = 0.0;
    let mut ki_max_abs = 0.0_f64;
    for mu in [0.0_f64, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2] {
        let sol = solve_xfem_2d_contact(
            &mesh,
            &crack,
            mat,
            &bc,
            ContactConfig2D {
                friction_mu: mu,
                ..Default::default()
            },
        )
        .unwrap();
        let sif = compute_sif_2d_contact(&sol, 1, 2.5 * mesh.h_char());
        let kii_ex = frictional_inclined_crack_exact_kii(sigma_c, a, beta, mu);
        let rel_err = if kii_ex > 1e3 {
            (sif.kii.abs() - kii_ex).abs() / kii_ex * 100.0
        } else {
            0.0
        };
        if (mu - 0.3).abs() < 1e-6 {
            err_mu03 = rel_err;
        }
        ki_max_abs = ki_max_abs.max(sif.ki.abs());
        rows.push(json!({
            "mu": mu,
            "ki_mpa": r5(sif.ki / 1e6),
            "kii_computed_mpa": r5(sif.kii.abs() / 1e6),
            "kii_exact_mpa": r5(kii_ex / 1e6),
            "rel_err_pct": r3(rel_err),
            "theta_c_deg": r3(sif.theta_c_deg),
            "max_penetration": sol.max_penetration,
            "num_stick": sol.num_stick_pts,
            "num_slip": sol.num_slip_pts,
        }));
    }
    (json!(rows), err_mu03, ki_max_abs)
}

fn run_2d_wing_crack() -> (serde_json::Value, f64, f64, f64) {
    let mesh = Mesh2D::try_new(0.0, 2.0, 0.0, 4.0, 36, 72).unwrap();
    let center = [1.0 + 0.19 * mesh.hx(), 2.0 + 0.23 * mesh.hy()];
    let a = 0.30;
    let beta = 45.0_f64.to_radians();
    let crack = Crack2D::center_crack(center, a, beta).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let bc = uniaxial_compression_y(&mesh, 1.0e6);

    let cfg = WingCrackConfig2D {
        num_steps: 7,
        step_length: 0.11,
        q_radius_factor: 2.3,
        max_kink_deg: 75.0,
        contact_cfg: ContactConfig2D {
            friction_mu: 0.3,
            ..Default::default()
        },
        capture_split_meshes: true,
    };
    let res = propagate_wing_crack_2d(&mesh, &crack, mat, &bc, cfg).unwrap();

    let mut history = Vec::new();
    let mut frames = Vec::new();
    for rec in &res.steps {
        history.push(json!({
            "step": rec.step,
            "total_length": r5(rec.total_length),
            "tip0_ki": rec.tip0_ki,
            "tip0_kii": rec.tip0_kii,
            "tip0_theta_c_deg": r3(rec.tip0_theta_c_deg),
            "tip1_ki": rec.tip1_ki,
            "tip1_kii": rec.tip1_kii,
            "tip1_theta_c_deg": r3(rec.tip1_theta_c_deg),
            "max_penetration": rec.max_penetration,
            "max_wing_opening": rec.max_wing_opening,
            "num_open_pts": rec.num_open_pts,
            "num_stick_pts": rec.num_stick_pts,
            "num_slip_pts": rec.num_slip_pts,
            "crack_polyline": rec.crack_polyline,
        }));
        frames.push(json!({
            "step": rec.step,
            "total_length": r5(rec.total_length),
            "crack_polyline": rec.crack_polyline,
            "solid": split_to_json(rec.split_mesh.as_ref().unwrap()),
        }));
    }

    let init_kink = res.steps[0].tip1_theta_c_deg.abs();
    let max_pen = res
        .steps
        .iter()
        .map(|s| s.max_penetration)
        .fold(0.0_f64, f64::max);
    let final_open = res.steps.last().unwrap().max_wing_opening;
    let payload = json!({
        "friction_mu": 0.3,
        "init_angle_deg": 45.0,
        "init_kink_deg": r3(init_kink),
        "max_penetration": max_pen,
        "final_wing_opening": final_open,
        "final_crack_polyline": res.final_crack.points,
        "history": history,
        "frames": frames,
    });
    (payload, init_kink, max_pen, final_open)
}

fn run_3d_wing_crack() -> (serde_json::Value, f64, f64) {
    let mesh = Mesh3D::try_new(1.2, 2.4, 0.4, 10, 20, 3).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let surf =
        CrackSurface3D::through_edge_crack([0.0, 1.02], 0.32, 45.0_f64.to_radians(), 0.0, 0.4, 3)
            .unwrap();
    let bc = uniaxial_compression_3d_y(&mesh, 1.0e6);

    let cfg = WingCrackConfig3D {
        num_steps: 5,
        step_length: 0.095,
        q_radius_factor: 2.2,
        q_half_len_factor: 1.6,
        max_kink_deg: 75.0,
        smooth_alpha: 0.1,
        contact_cfg: ContactConfig3D {
            friction_mu: 0.3,
            ..Default::default()
        },
        capture_visuals: true,
    };
    let res = propagate_wing_crack_3d(&mesh, &surf, mat, &bc, cfg).unwrap();

    let mut history = Vec::new();
    let mut frames = Vec::new();
    for rec in &res.steps {
        history.push(json!({
            "step": rec.step,
            "crack_area": r5(rec.crack_area),
            "ki_avg": rec.ki_avg,
            "kii_avg": rec.kii_avg,
            "theta_c_avg_deg": r3(rec.theta_c_avg_deg),
            "max_penetration": rec.max_penetration,
            "max_wing_opening": rec.max_wing_opening,
            "num_open_pts": rec.num_open_pts,
            "num_stick_pts": rec.num_stick_pts,
            "num_slip_pts": rec.num_slip_pts,
            "front_polyline": rec.front_polyline,
        }));
        frames.push(json!({
            "step": rec.step,
            "crack_area": r5(rec.crack_area),
            "solid": split_to_json(rec.split_mesh.as_ref().unwrap()),
            "crack_overlay": overlay_to_json(rec.crack_overlay.as_ref().unwrap()),
        }));
    }
    let init_kink = res.steps[0].theta_c_avg_deg.abs();
    let max_pen = res
        .steps
        .iter()
        .map(|s| s.max_penetration)
        .fold(0.0_f64, f64::max);
    let payload = json!({
        "friction_mu": 0.3,
        "init_angle_deg": 45.0,
        "init_kink_deg": r3(init_kink),
        "max_penetration": max_pen,
        "area_growth_ratio": res.steps.last().unwrap().crack_area / res.steps[0].crack_area,
        "history": history,
        "frames": frames,
    });
    (payload, init_kink, max_pen)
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
    let (sweep_json, err_mu03, ki_max) = run_friction_sweep();
    let (wing2d_json, kink2d, pen2d, open2d) = run_2d_wing_crack();
    let (wing3d_json, kink3d, pen3d) = run_3d_wing_crack();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("Ex25 Compressive Frictional-Contact XFEM & Wing Crack ({elapsed_ms:.1} ms):");
    println!(
        "  Coulomb Sweep (45 deg): mu=0.3 K_II err={err_mu03:.2}%, max |K_I|={:.2e} (exact 0)",
        ki_max
    );
    println!(
        "  2D Wing Crack (7 steps, mu=0.3): init kink={kink2d:.2} deg (exact 70.53), max pen={pen2d:.2e}, wing COD={open2d:.2e}",
    );
    println!(
        "  3D Wing Crack (5 steps, mu=0.3): init kink={kink3d:.2} deg, max pen={pen3d:.2e}",
    );

    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let doc = json!({
            "id": "ex25_xfem_wing_crack_contact",
            "title": "Ex25 · 2D/3D 压剪摩擦接触 XFEM 与翼裂纹 (Wing Crack) 动态扩展",
            "elapsed_ms": elapsed_ms,
            "plot_data": {
                "friction_sweep": sweep_json,
                "wing_crack_2d": wing2d_json,
                "wing_crack_3d": wing3d_json,
            }
        });
        fs::write(&path, serde_json::to_string(&doc).unwrap()).unwrap();
        println!("  Wrote JSON -> {}", path.display());
    }
}
