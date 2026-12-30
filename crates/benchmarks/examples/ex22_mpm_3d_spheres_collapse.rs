//! Ex22 · Native 3D MLS-MPM: 3D Cylindrical Granular Column Collapse, 3D Colliding Spheres & 3D J2 Taylor Anvil.
//!
//! Runs all three 3D Hu-2018 MLS-MPM benchmarks and exports multi-frame 3D particle clouds
//! + analytical/golden time histories for Matplotlib 3-panel visualization and the interactive
//! `plugin-viz` 3D WebGL viewer.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use kits::time::{run_step_chunk, ChunkConfig, StopCondition, TimeStepper};
use plugin_materials::{DruckerPrager, J2Plastic, NeoHookean};
use plugin_mpm::{
    BackgroundGrid3D, MpmMaterial3D, MpmStepper3D, ParticleCloud3D, WallBoundary, WallConditions3D,
};
use serde_json::json;

fn sample_indices(n: usize, max_keep: usize) -> Vec<usize> {
    if n <= max_keep {
        return (0..n).collect();
    }
    let stride = (n as f64) / (max_keep as f64);
    (0..max_keep)
        .map(|i| ((i as f64 * stride).floor() as usize).min(n - 1))
        .collect()
}

fn r4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn run_granular_3d() -> serde_json::Value {
    let r0 = 0.10_f64;
    let h0 = 0.10_f64;
    let dx = 0.016_f64;
    let rho = 2650.0_f64;

    let walls = WallConditions3D {
        x_min: WallBoundary::FreeSlip,
        x_max: WallBoundary::FreeSlip,
        y_min: WallBoundary::Sticky,
        y_max: WallBoundary::Free,
        z_min: WallBoundary::FreeSlip,
        z_max: WallBoundary::FreeSlip,
        pad: 2,
    };
    let grid = BackgroundGrid3D::for_physical_box(
        [-0.288, 0.0, -0.288],
        [0.288, 0.128, 0.288],
        dx,
        walls,
        [0.0, -9.81, 0.0],
    )
    .unwrap();

    let mut particles = ParticleCloud3D::new();
    let np = particles
        .add_cylinder_y(0.0, 0.0, 0.0, r0, h0, dx, 2, rho, [0.0, 0.0, 0.0], 1)
        .unwrap();
    let dp = DruckerPrager::try_new(0.84e6, 0.3, 0.0, 19.8, 0.0, 0.0).unwrap();
    let mut stepper =
        MpmStepper3D::try_new(grid, particles, MpmMaterial3D::drucker_prager_3d(dp), rho).unwrap();

    let m0 = stepper.particles.total_mass();
    let dt = stepper.suggest_dt(0.30).unwrap();
    let t_end = 0.55_f64;
    let total_steps = (t_end / dt).ceil() as usize;
    let n_frames = 24usize;
    let step_per_frame = (total_steps / n_frames).max(1);
    let keep = sample_indices(np, 2400);

    let mut frame_times = Vec::new();
    let mut frames = Vec::new();
    let mut history_r_norm = Vec::new();
    let mut history_ke = Vec::new();
    let mut peak_ke = 0.0_f64;

    let capture = |st: &MpmStepper3D,
                   keep: &[usize],
                   frame_times: &mut Vec<f64>,
                   frames: &mut Vec<serde_json::Value>,
                   history_r_norm: &mut Vec<f64>,
                   history_ke: &mut Vec<f64>,
                   peak_ke: &mut f64| {
        let ke = st.kinetic_energy();
        if ke > *peak_ke {
            *peak_ke = ke;
        }
        let bbox = st.particles.bounding_box().unwrap();
        let r_avg = 0.25 * ((bbox[1] - bbox[0]) + (bbox[5] - bbox[4]));
        frame_times.push(r4(st.current_time()));
        history_r_norm.push(r4(r_avg / r0));
        history_ke.push(ke);
        let pos: Vec<[f64; 3]> = keep
            .iter()
            .map(|&i| [r4(st.particles.x[i]), r4(st.particles.y[i]), r4(st.particles.z[i])])
            .collect();
        let kap: Vec<f64> = keep.iter().map(|&i| r4(st.particles.kappa[i])).collect();
        frames.push(json!({ "positions": pos, "scalars": kap }));
    };

    capture(
        &stepper,
        &keep,
        &mut frame_times,
        &mut frames,
        &mut history_r_norm,
        &mut history_ke,
        &mut peak_ke,
    );

    let mut steps_done = 0usize;
    while steps_done < total_steps {
        let n_run = step_per_frame.min(total_steps - steps_done);
        run_step_chunk(
            &mut stepper,
            &ChunkConfig {
                max_steps: n_run,
                until_time: None,
                dt,
                max_wall_ms: None,
            },
            &[],
            None,
        )
        .unwrap();
        steps_done += n_run;
        capture(
            &stepper,
            &keep,
            &mut frame_times,
            &mut frames,
            &mut history_r_norm,
            &mut history_ke,
            &mut peak_ke,
        );
    }

    let bbox = stepper.particles.bounding_box().unwrap();
    let r_x = 0.5 * (bbox[1] - bbox[0]);
    let r_z = 0.5 * (bbox[5] - bbox[4]);
    let r_avg = 0.5 * (r_x + r_z);
    let sym_err = (r_x - r_z).abs() / r_avg;
    let mass_err = (stepper.particles.total_mass() - m0).abs();

    json!({
        "num_particles": np,
        "rendered_particles": keep.len(),
        "steps": steps_done,
        "r0": r0,
        "h0": h0,
        "r_avg_over_r0": r_avg / r0,
        "h_inf_over_h0": bbox[3] / h0,
        "sym_err": sym_err,
        "mass_err": mass_err,
        "ke_final_over_peak_pct": stepper.kinetic_energy() / peak_ke.max(1e-30) * 100.0,
        "max_kappa": stepper.particles.max_kappa(),
        "frame_times": frame_times,
        "history_r_norm": history_r_norm,
        "history_ke": history_ke,
        "bounds": [[-0.25, 0.0, -0.25], [0.25, 0.12, 0.25]],
        "frames": frames,
    })
}

fn run_taylor_3d() -> serde_json::Value {
    let r0 = 0.0032_f64;
    let l0 = 0.0324_f64;
    let dx = 0.0012_f64;
    let rho = 8930.0_f64;
    let v_impact = -227.0_f64;

    let walls = WallConditions3D {
        x_min: WallBoundary::Free,
        x_max: WallBoundary::Free,
        y_min: WallBoundary::Friction { mu: 0.0 },
        y_max: WallBoundary::Free,
        z_min: WallBoundary::Free,
        z_max: WallBoundary::Free,
        pad: 2,
    };
    let grid = BackgroundGrid3D::for_physical_box(
        [-0.012, 0.0, -0.012],
        [0.012, 0.0384, 0.012],
        dx,
        walls,
        [0.0, 0.0, 0.0],
    )
    .unwrap();

    let mut particles = ParticleCloud3D::new();
    let np = particles
        .add_cylinder_y(0.0, 0.0012, 0.0, r0, l0, dx, 2, rho, [0.0, v_impact, 0.0], 1)
        .unwrap();
    let bbox0 = particles.bounding_box().unwrap();
    let init_r = 0.25 * ((bbox0[1] - bbox0[0]) + (bbox0[5] - bbox0[4]));
    let init_len = bbox0[3] - bbox0[2];

    let j2 = J2Plastic::try_new(117.0e9, 0.35, 400.0e6, 100.0e6).unwrap();
    let mut stepper =
        MpmStepper3D::try_new(grid, particles, MpmMaterial3D::J2Plastic(j2), rho).unwrap();

    let e0 = stepper.total_energy();
    let dt = stepper.suggest_dt(0.22).unwrap();
    let total_steps = (80.0e-6_f64 / dt).ceil() as usize;
    let n_frames = 24usize;
    let step_per_frame = (total_steps / n_frames).max(1);
    let keep = sample_indices(np, 2400);

    let mut frame_times_us = Vec::new();
    let mut frames = Vec::new();
    let mut hist_e = Vec::new();
    let mut hist_diss = Vec::new();

    let capture = |st: &MpmStepper3D,
                   keep: &[usize],
                   frame_times_us: &mut Vec<f64>,
                   frames: &mut Vec<serde_json::Value>,
                   hist_e: &mut Vec<f64>,
                   hist_diss: &mut Vec<f64>| {
        frame_times_us.push(r4(st.current_time() * 1e6));
        hist_e.push(r4(st.total_energy() / e0));
        hist_diss.push(r4(st.plastic_dissipation() / e0));
        let pos: Vec<[f64; 3]> = keep
            .iter()
            .map(|&i| [r4(st.particles.x[i] * 1e3), r4(st.particles.y[i] * 1e3), r4(st.particles.z[i] * 1e3)])
            .collect();
        let kap: Vec<f64> = keep.iter().map(|&i| r4(st.particles.kappa[i])).collect();
        frames.push(json!({ "positions": pos, "scalars": kap }));
    };

    capture(&stepper, &keep, &mut frame_times_us, &mut frames, &mut hist_e, &mut hist_diss);
    let mut steps_done = 0usize;
    while steps_done < total_steps {
        let n_run = step_per_frame.min(total_steps - steps_done);
        run_step_chunk(
            &mut stepper,
            &ChunkConfig {
                max_steps: n_run,
                until_time: None,
                dt,
                max_wall_ms: None,
            },
            &[StopCondition::EnergyBlowup { ratio_limit: 1.5 }],
            None,
        )
        .unwrap();
        steps_done += n_run;
        capture(&stepper, &keep, &mut frame_times_us, &mut frames, &mut hist_e, &mut hist_diss);
    }

    let bbox_f = stepper.particles.bounding_box().unwrap();
    let final_rx = 0.5 * (bbox_f[1] - bbox_f[0]);
    let final_rz = 0.5 * (bbox_f[5] - bbox_f[4]);
    let final_r = 0.5 * (final_rx + final_rz);
    let final_len = bbox_f[3] - bbox_f[2];

    json!({
        "num_particles": np,
        "rendered_particles": keep.len(),
        "steps": steps_done,
        "l_f_over_l0": final_len / init_len,
        "r_f_over_r0": final_r / init_r,
        "sym_err": (final_rx - final_rz).abs() / final_r,
        "max_kappa": stepper.particles.max_kappa(),
        "diss_over_e0": stepper.plastic_dissipation() / e0,
        "e_final_over_e0": stepper.total_energy() / e0,
        "frame_times_us": frame_times_us,
        "history_e_norm": hist_e,
        "history_diss_norm": hist_diss,
        "bounds": [[-10.0, 0.0, -10.0], [10.0, 35.0, 10.0]],
        "frames": frames,
    })
}

fn run_spheres_3d() -> serde_json::Value {
    let dx = 0.032_f64;
    let radius = 0.18_f64;
    let rho = 1000.0_f64;
    let v0 = 0.10_f64;
    let grid = BackgroundGrid3D::for_physical_domain(
        1.0,
        0.50,
        0.50,
        dx,
        WallConditions3D::all_free(),
        [0.0, 0.0, 0.0],
    )
    .unwrap();
    let mut particles = ParticleCloud3D::new();
    particles
        .add_sphere([0.27, 0.25, 0.25], radius, dx, 2, rho, [v0, 0.0, 0.0], 1)
        .unwrap();
    particles
        .add_sphere([0.73, 0.25, 0.25], radius, dx, 2, rho, [-v0, 0.0, 0.0], 2)
        .unwrap();
    let np = particles.len();
    let nh = NeoHookean::from_young_poisson(1000.0, 0.3).unwrap();
    let mut stepper =
        MpmStepper3D::try_new(grid, particles, MpmMaterial3D::NeoHookean(nh), rho).unwrap();

    let e0 = stepper.total_energy();
    let dt = stepper.suggest_dt(0.18).unwrap();
    let total_steps = (1.55 / dt).ceil() as usize;
    let mut max_mom_err = 0.0_f64;
    let mut steps_done = 0usize;
    let mut t_hist = Vec::new();
    let mut ke_hist = Vec::new();
    let mut se_hist = Vec::new();
    let mut te_hist = Vec::new();
    let n_samples = 30usize;
    let step_per = (total_steps / n_samples).max(1);

    t_hist.push(0.0);
    ke_hist.push(r4(stepper.kinetic_energy() / e0));
    se_hist.push(r4(stepper.elastic_strain_energy() / e0));
    te_hist.push(r4(stepper.total_energy() / e0));

    while steps_done < total_steps {
        let n_run = step_per.min(total_steps - steps_done);
        run_step_chunk(
            &mut stepper,
            &ChunkConfig {
                max_steps: n_run,
                until_time: None,
                dt,
                max_wall_ms: None,
            },
            &[StopCondition::EnergyBlowup { ratio_limit: 2.0 }],
            None,
        )
        .unwrap();
        steps_done += n_run;
        let p = stepper.particles.linear_momentum();
        max_mom_err = max_mom_err.max(p[0].abs()).max(p[1].abs()).max(p[2].abs());
        t_hist.push(r4(stepper.current_time()));
        ke_hist.push(r4(stepper.kinetic_energy() / e0));
        se_hist.push(r4(stepper.elastic_strain_energy() / e0));
        te_hist.push(r4(stepper.total_energy() / e0));
    }

    json!({
        "num_particles": np,
        "steps": steps_done,
        "max_mom_err": max_mom_err,
        "history_t": t_hist,
        "history_ke_norm": ke_hist,
        "history_se_norm": se_hist,
        "history_te_norm": te_hist,
    })
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut json_out: Option<PathBuf> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--json" && i + 1 < args.len() {
            json_out = Some(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }

    let t0 = Instant::now();
    let granular = run_granular_3d();
    let taylor = run_taylor_3d();
    let spheres = run_spheres_3d();
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Ex22 3D MLS-MPM ({elapsed_ms:.1} ms): Granular R_avg/R0={:.3} (sym={:.2e}) | Taylor Lf/L0={:.3}, Rf/R0={:.3} (sym={:.2e}) | Spheres max|p|={:.2e}",
        granular["r_avg_over_r0"].as_f64().unwrap(),
        granular["sym_err"].as_f64().unwrap(),
        taylor["l_f_over_l0"].as_f64().unwrap(),
        taylor["r_f_over_r0"].as_f64().unwrap(),
        taylor["sym_err"].as_f64().unwrap(),
        spheres["max_mom_err"].as_f64().unwrap(),
    );

    if let Some(path) = json_out {
        let payload = json!({
            "id": "ex22",
            "title": "3D MLS-MPM: 3D Granular Column Collapse, 3D Taylor Anvil & 3D Elastic Spheres",
            "elapsed_ms": elapsed_ms,
            "plot_data": {
                "granular_3d": granular,
                "taylor_3d": taylor,
                "spheres_3d": spheres,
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
