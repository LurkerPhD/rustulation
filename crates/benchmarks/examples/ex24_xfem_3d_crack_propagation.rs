//! Ex24 · 3D Explicit-Surface XFEM Crack Propagation Showcase (`plugin-xfem`):
//! 1. 3D Incremental Displacement-Controlled Slanted Through-Crack (`K_Ic` initiation + `P-delta` softening)
//! 2. 3D Non-Planar Mixed-Mode I + II + III Helical/Twisting Crack Propagation (Tension + Anti-Plane Shear)
//! 3. 3D Semi-Elliptical Surface Flaw Non-Uniform Curved-Front Growth (Newman-Raju) & Sneddon Penny Crack
//!
//! Run:
//!   cargo run --release -p benchmarks --example ex24_xfem_3d_crack_propagation -- --json /tmp/gallery_data/ex24_xfem_3d_crack_propagation.json

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use plugin_xfem::{
    compute_front_sifs_3d, newman_raju_semi_elliptical_ki, propagate_crack_3d,
    sneddon_penny_crack_ki, solve_xfem_3d_general, BoundaryConditions3D, CrackSurface3D,
    CrackSurfaceOverlay3D, ElasticMaterial3D, LoadingProtocol3D, Mesh3D, PropagationConfig3D,
    PropagationStepRecord3D, SplitSurfaceMesh,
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

fn step_records_to_frames(steps: &[PropagationStepRecord3D]) -> (Vec<serde_json::Value>, Vec<serde_json::Value>) {
    let mut history = Vec::with_capacity(steps.len());
    let mut frames = Vec::with_capacity(steps.len());
    for rec in steps {
        history.push(json!({
            "frame": rec.frame_index,
            "load_step": rec.load_step,
            "applied_disp_y": rec.applied_disp_y,
            "reaction_y": rec.reaction_force[1],
            "reaction_z": rec.reaction_force[2],
            "crack_area": r5(rec.crack_area),
            "propagated": rec.propagated_this_step,
            "ki_avg": rec.ki_avg,
            "kii_avg": rec.kii_avg,
            "kiii_avg": rec.kiii_avg,
            "k_eq_max": rec.k_eq_max,
            "total_dofs": rec.total_dofs,
            "front_polyline": rec.front_polyline.iter().map(|v| [r5(v[0]), r5(v[1]), r5(v[2])]).collect::<Vec<_>>(),
        }));
        frames.push(json!({
            "frame": rec.frame_index,
            "load_step": rec.load_step,
            "applied_disp_y": rec.applied_disp_y,
            "reaction_y": rec.reaction_force[1],
            "crack_area": r5(rec.crack_area),
            "ki_avg": rec.ki_avg,
            "kii_avg": rec.kii_avg,
            "kiii_avg": rec.kiii_avg,
            "k_eq_max": rec.k_eq_max,
            "solid": split_to_json(rec.split_mesh.as_ref().unwrap()),
            "crack_overlay": overlay_to_json(rec.crack_overlay.as_ref().unwrap()),
        }));
    }
    (history, frames)
}

fn run_incremental_3d_kic() -> (serde_json::Value, f64, f64, f64) {
    let mesh = Mesh3D::try_new(1.0, 2.0, 0.4, 12, 22, 4).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let y0 = 0.90_f64;
    let init_angle_deg = 30.0_f64;
    let surf = CrackSurface3D::through_edge_crack(
        [0.0, y0],
        0.22,
        init_angle_deg.to_radians(),
        0.0,
        0.4,
        4,
    )
    .unwrap();

    let k_ic = 1.5e6_f64; // Material fracture toughness K_Ic = 1.50 MPa*sqrt(m)

    let cfg = PropagationConfig3D {
        protocol: LoadingProtocol3D::GriffithEquilibrium {
            k_ic,
            num_elastic_steps: 4,
            num_growth_steps: 7,
            ux_ratio: 0.0,
            uz_ratio: 0.0,
        },
        step_length: 0.068,
        q_radius_factor: 2.2,
        q_half_len_factor: 1.8,
        growth_exponent: 0.0,
        max_kink_deg: 55.0,
        max_twist_deg: 0.0,
        enable_twist: false,
        smooth_alpha: 0.1,
        capture_visuals: true,
    };

    let res = propagate_crack_3d(&mesh, &surf, mat, None, cfg).unwrap();
    let (history, frames) = step_records_to_frames(&res.steps);
    let p_peak = res
        .steps
        .iter()
        .map(|s| s.reaction_force[1])
        .fold(0.0_f64, f64::max);
    let p_final = res.steps.last().unwrap().reaction_force[1];
    let area_ratio = res.steps.last().unwrap().crack_area / res.steps[0].crack_area;

    let payload = json!({
        "k_ic": k_ic,
        "initial_angle_deg": init_angle_deg,
        "p_peak_N": p_peak,
        "p_final_N": p_final,
        "area_growth_ratio": area_ratio,
        "history": history,
        "frames": frames,
    });
    (payload, k_ic, p_peak, p_final)
}

fn run_3d_twisting_mixed_mode() -> (serde_json::Value, f64, f64) {
    let mesh = Mesh3D::try_new(1.0, 2.0, 0.6, 12, 20, 6).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let y_c = 1.0 + 0.31 * mesh.hy();
    let surf = CrackSurface3D::through_edge_crack([0.0, y_c], 0.26, 0.0, 0.0, 0.6, 6).unwrap();

    // Combined Mode-I tension + strong Mode-III anti-plane shear -> genuine 3D helical twisting!
    let bc = BoundaryConditions3D::mixed_mode_displacement_y(&mesh, 0.0, 2.0e-5, 3.8e-5);
    let cfg = PropagationConfig3D {
        protocol: LoadingProtocol3D::ConstantLoadSteps {
            num_growth_steps: 6,
        },
        step_length: 0.080,
        q_radius_factor: 2.2,
        q_half_len_factor: 1.5,
        growth_exponent: 0.0,
        max_kink_deg: 40.0,
        max_twist_deg: 35.0,
        enable_twist: true,
        smooth_alpha: 0.12,
        capture_visuals: true,
    };

    let res = propagate_crack_3d(&mesh, &surf, mat, Some(&bc), cfg).unwrap();
    let (history, frames) = step_records_to_frames(&res.steps);
    let y_min = res
        .final_surface
        .front
        .iter()
        .map(|f| f.pos[1])
        .fold(f64::INFINITY, f64::min);
    let y_max = res
        .final_surface
        .front
        .iter()
        .map(|f| f.pos[1])
        .fold(f64::NEG_INFINITY, f64::max);
    let twist_span_y = y_max - y_min;
    let kiii_over_ki_0 = (res.steps[0].kiii_avg / res.steps[0].ki_avg).abs();

    let payload = json!({
        "twist_span_y": r5(twist_span_y),
        "kiii_over_ki_initial": r5(kiii_over_ki_0),
        "history": history,
        "frames": frames,
    });
    (payload, kiii_over_ki_0, twist_span_y)
}

fn run_3d_semi_elliptical_and_sneddon() -> (serde_json::Value, f64, f64) {
    // Part 1: Sneddon penny-shaped internal crack benchmark
    let l = 2.0_f64;
    let r_penny = 0.36_f64;
    let sigma = 1.0e6_f64;
    let mesh_p = Mesh3D::try_new(l, l, l, 14, 14, 14).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let center_p = [0.5 * l, 0.5 * l + 0.33 * mesh_p.hy(), 0.5 * l];
    let surf_p = CrackSurface3D::penny_shaped(center_p, r_penny, [0.0, 1.0, 0.0], 24).unwrap();
    let bc_p = BoundaryConditions3D::uniaxial_tension_y(&mesh_p, sigma);
    let sol_p = solve_xfem_3d_general(&mesh_p, &surf_p, mat, &bc_p).unwrap();
    let sifs_p = compute_front_sifs_3d(&sol_p, 2.2 * mesh_p.hx(), 1.15 * mesh_p.hx());
    let ki_penny_avg: f64 = sifs_p.iter().map(|s| s.ki).sum::<f64>() / (sifs_p.len() as f64);
    let ki_sneddon_ex = sneddon_penny_crack_ki(sigma, r_penny);
    let penny_err_pct = (ki_penny_avg - ki_sneddon_ex).abs() / ki_sneddon_ex * 100.0;

    // Part 2: 3D semi-elliptical surface flaw non-uniform curved-front propagation (6 steps)
    let mesh_se = Mesh3D::try_new(1.0, 2.0, 1.4, 10, 16, 12).unwrap();
    let y_c = 1.0 + 0.29 * mesh_se.hy();
    let a0 = 0.24_f64;
    let c0 = 0.40_f64;
    let surf_se = CrackSurface3D::semi_elliptical_surface(0.0, y_c, 0.7, a0, c0, 14).unwrap();
    let bc_se = BoundaryConditions3D::uniaxial_tension_y(&mesh_se, sigma);
    let cfg_se = PropagationConfig3D {
        protocol: LoadingProtocol3D::ConstantLoadSteps {
            num_growth_steps: 6,
        },
        step_length: 0.078,
        q_radius_factor: 2.2,
        q_half_len_factor: 1.6,
        growth_exponent: 2.0,
        max_kink_deg: 18.0,
        max_twist_deg: 0.0,
        enable_twist: false,
        smooth_alpha: 0.15,
        capture_visuals: true,
    };
    let res_se = propagate_crack_3d(&mesh_se, &surf_se, mat, Some(&bc_se), cfg_se).unwrap();
    let (history_se, frames_se) = step_records_to_frames(&res_se.steps);

    let s0 = &res_se.steps[0];
    let n_f = s0.front_sifs.len();
    let nr_angles: Vec<f64> = (0..n_f)
        .map(|k| std::f64::consts::PI * (k as f64) / ((n_f - 1) as f64))
        .collect();
    let nr_curve_mpa: Vec<f64> = nr_angles
        .iter()
        .map(|&a| {
            let phi_nr = if a <= std::f64::consts::FRAC_PI_2 {
                a
            } else {
                std::f64::consts::PI - a
            };
            r5(newman_raju_semi_elliptical_ki(sigma, a0, c0, 1.0, 0.7, phi_nr) / 1e6)
        })
        .collect();
    let xfem_front_ki_mpa: Vec<f64> = s0.front_sifs.iter().map(|s| r5(s.ki / 1e6)).collect();
    let front_angle_deg: Vec<f64> = nr_angles.iter().map(|&a| r3(a.to_degrees())).collect();

    let payload = json!({
        "sneddon_penny": {
            "radius": r_penny,
            "ki_computed": ki_penny_avg,
            "ki_exact": ki_sneddon_ex,
            "rel_err_pct": penny_err_pct,
        },
        "semi_elliptical": {
            "a0": a0,
            "c0": c0,
            "front_angle_deg": front_angle_deg,
            "ki_xfem_step0_mpa": xfem_front_ki_mpa,
            "ki_newman_raju_mpa": nr_curve_mpa,
            "history": history_se,
            "frames": frames_se,
        }
    });
    (payload, penny_err_pct, res_se.steps.last().unwrap().crack_area / res_se.steps[0].crack_area)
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
    let (inc_json, k_ic, p_peak, p_final) = run_incremental_3d_kic();
    let (twist_json, kiii_ratio, twist_span) = run_3d_twisting_mixed_mode();
    let (curved_json, penny_err, se_ratio) = run_3d_semi_elliptical_and_sneddon();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("Ex24 3D Explicit-Surface XFEM Crack Propagation ({elapsed_ms:.1} ms):");
    println!(
        "  3D-A Incremental K_Ic={:.3} MPa*sqrt(m): P_peak={:.1} kN -> P_final={:.1} kN",
        k_ic / 1e6,
        p_peak / 1e3,
        p_final / 1e3
    );
    println!(
        "  3D-B Non-Planar Mixed-Mode I+II+III Twist: |K_III/K_I|0={:.3}, final front y-twist span={:.4} m",
        kiii_ratio, twist_span
    );
    println!(
        "  3D-C Sneddon Penny K_I err={:.2}% | Semi-Elliptical curved-front area growth={:.2}x",
        penny_err, se_ratio
    );

    if let Some(path) = json_out {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let doc = json!({
            "id": "ex24_xfem_3d_crack_propagation",
            "title": "Ex24 · 3D XFEM 增量加载起裂软化、非平面 I+II+III 扭转扩展与半椭圆弯曲前缘",
            "elapsed_ms": elapsed_ms,
            "plot_data": {
                "incremental_3d_kic": inc_json,
                "twisting_3d_mixed_mode": twist_json,
                "curved_front_3d": curved_json,
            }
        });
        fs::write(&path, serde_json::to_string(&doc).unwrap()).unwrap();
        println!("  Wrote JSON -> {}", path.display());
    }
}
