//! Example 14: MLS-MPM Large Deformation — Bui (2008) 2D Granular Column Collapse,
//! 2D Colliding Neo-Hookean Disks & 2D J2 Elastoplastic Taylor Bar Impact.
//!
//! Run:
//!   cargo run --release --locked -p benchmarks --example ex14_mpm_bui_disks_taylor
//!   cargo run --release --locked -p benchmarks --example ex14_mpm_bui_disks_taylor -- --json /tmp/ex14.json

use std::fs;
use std::path::Path;
use std::time::Instant;

use continuum::AnalysisMode;
use kits::time::{run_step_chunk, ChunkConfig, StopCondition, StopReason, TimeStepper};
use plugin_materials::{DruckerPrager, J2Plastic, NeoHookean};
use plugin_mpm::{
    BackgroundGrid, FiniteDruckerPragerParams, MpmMaterial, MpmStepper, ParticleCloud,
    TransferScheme, WallBoundary, WallConditions,
};
use serde_json::json;

fn parse_json_arg() -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--json" && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

fn group_cm_and_vel(p: &ParticleCloud, range: std::ops::Range<usize>) -> ([f64; 2], [f64; 2]) {
    let mut m = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for i in range {
        let mi = p.mass[i];
        m += mi;
        sx += mi * p.x[i];
        sy += mi * p.y[i];
        vx += mi * p.vx[i];
        vy += mi * p.vy[i];
    }
    ([sx / m, sy / m], [vx / m, vy / m])
}

fn run_bui_granular_collapse() -> serde_json::Value {
    let l0 = 0.20_f64;
    let h0 = 0.10_f64;
    let dx = 0.00625_f64; // 32 cells across L0, 16 cells across H0, 2x2 ppc = 2048 particles
    let dom_x = 0.70_f64;
    let dom_y = 0.14_f64;
    let rho = 2650.0_f64;

    let walls = WallConditions {
        left: WallBoundary::Slip,
        right: WallBoundary::Slip,
        bottom: WallBoundary::Sticky,
        top: WallBoundary::Free,
        pad: 2,
    };
    let grid =
        BackgroundGrid::for_physical_domain(dom_x, dom_y, dx, walls, [0.0, -9.81]).unwrap();

    let mut particles = ParticleCloud::new();
    particles
        .add_rectangle(0.0, 0.0, l0, h0, dx, 2, rho, [0.0, 0.0])
        .unwrap();
    let init_x = particles.x.clone();
    let init_y = particles.y.clone();

    let dp = DruckerPrager::try_new(0.84e6, 0.3, 0.0, 19.8, 0.0, 0.0).unwrap();
    let mat = MpmMaterial::FiniteDruckerPrager(FiniteDruckerPragerParams::plane_strain(dp));
    let mut stepper = MpmStepper::try_new(grid, particles, mat, rho, AnalysisMode::PlaneStrain)
        .unwrap()
        .with_transfer_scheme(TransferScheme::MlsMpm);

    let m0 = stepper.particles.total_mass();
    let dt = stepper.suggest_dt(0.35).unwrap();
    let t_end = 0.65_f64;
    let total_steps = (t_end / dt).ceil() as usize;

    let mut peak_ke = 0.0_f64;
    let mut history_t = vec![0.0_f64];
    let mut history_ke = vec![stepper.kinetic_energy()];
    let mut history_runout = vec![1.0_f64];

    let chunk_size = (total_steps / 40).max(20);
    let mut steps_done = 0usize;
    while steps_done < total_steps {
        let n_run = chunk_size.min(total_steps - steps_done);
        let out = run_step_chunk(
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
        assert_eq!(out.stop_reason, StopReason::MaxStepsReached);
        steps_done += out.steps_executed;
        for m in &out.summaries {
            if let Some(ke) = m.kinetic_energy {
                peak_ke = peak_ke.max(ke);
            }
        }
        let bb = stepper.particles.bounding_box().unwrap();
        history_t.push(stepper.current_time());
        history_ke.push(stepper.kinetic_energy());
        history_runout.push(bb[1] / l0);
    }

    let final_ke = stepper.kinetic_energy();
    let ke_ratio_pct = (final_ke / peak_ke.max(1e-30)) * 100.0;
    let mass_rel_err = (stepper.particles.total_mass() - m0).abs() / m0;
    let bbox = stepper.particles.bounding_box().unwrap();
    let l_inf = bbox[1];
    let h_inf = bbox[3];
    let l_inf_over_l0 = l_inf / l0;
    let h_inf_over_h0 = h_inf / h0;
    let final_kappa = stepper.particles.plastic_kappa().unwrap().to_vec();
    let max_kappa = final_kappa.iter().copied().fold(0.0_f64, f64::max);

    assert!((2.0..=2.9).contains(&l_inf_over_l0));
    assert!((0.75..=1.05).contains(&h_inf_over_h0));
    assert!(ke_ratio_pct < 1.0);

    json!({
        "l0": l0,
        "h0": h0,
        "phi_deg": 19.8,
        "num_particles": stepper.particles.len(),
        "steps": steps_done,
        "t_end": stepper.current_time(),
        "init_x": init_x,
        "init_y": init_y,
        "final_x": stepper.particles.x,
        "final_y": stepper.particles.y,
        "final_kappa": final_kappa,
        "max_kappa": max_kappa,
        "l_inf": l_inf,
        "h_inf": h_inf,
        "l_inf_over_l0": l_inf_over_l0,
        "h_inf_over_h0": h_inf_over_h0,
        "bui_envelope_runout": [2.0, 2.9],
        "bui_envelope_height": [0.75, 1.05],
        "ke_final_over_peak_pct": ke_ratio_pct,
        "plastic_dissipation": stepper.plastic_dissipation(),
        "mass_rel_err": mass_rel_err,
        "history_t": history_t,
        "history_ke": history_ke,
        "history_runout": history_runout
    })
}

fn run_colliding_disks() -> serde_json::Value {
    let dx = 0.0125_f64;
    let radius = 0.20_f64;
    let e_mod = 1000.0_f64;
    let nu = 0.3_f64;
    let rho = 1000.0_f64;
    let v0 = 0.10_f64;
    let x_mid = 0.50_f64;
    let y_mid = 0.30_f64;

    let grid = BackgroundGrid::for_physical_domain(
        1.0,
        0.6,
        dx,
        WallConditions::all_free(),
        [0.0, 0.0],
    )
    .unwrap();

    let mut particles = ParticleCloud::new();
    let n1 = particles
        .add_disk(x_mid - 0.22, y_mid, radius, dx, 2, rho, [v0, 0.0])
        .unwrap();
    let n2 = particles
        .add_disk(x_mid + 0.22, y_mid, radius, dx, 2, rho, [-v0, 0.0])
        .unwrap();
    let mut disk_id = vec![0usize; n1 + n2];
    for id in &mut disk_id[n1..] {
        *id = 1;
    }

    let snap_init_x = particles.x.clone();
    let snap_init_y = particles.y.clone();

    let nh = NeoHookean::from_young_poisson(e_mod, nu).unwrap();
    let mut stepper = MpmStepper::try_new(
        grid,
        particles,
        MpmMaterial::NeoHookean(nh),
        rho,
        AnalysisMode::PlaneStrain,
    )
    .unwrap()
    .with_transfer_scheme(TransferScheme::MlsMpm);

    let dt = stepper.suggest_dt(0.15).unwrap();
    let e0 = stepper.total_energy();
    let total_steps = (1.5 / dt).ceil() as usize;
    let chunk_size = (total_steps / 50).max(20);

    let mut max_mom_err = 0.0_f64;
    let mut max_energy_drift = 0.0_f64;
    let mut peak_se = 0.0_f64;
    let mut max_interpen = 0.0_f64;

    let mut impact_t = 0.0_f64;
    let mut impact_x = snap_init_x.clone();
    let mut impact_y = snap_init_y.clone();

    let mut history_t = vec![0.0_f64];
    let mut history_ke = vec![stepper.kinetic_energy()];
    let mut history_se = vec![stepper.elastic_strain_energy()];
    let mut history_total_e = vec![e0];
    let mut history_px = vec![stepper.particles.linear_momentum()[0]];
    let mut history_py = vec![stepper.particles.linear_momentum()[1]];
    let (cm1_0, _) = group_cm_and_vel(&stepper.particles, 0..n1);
    let (cm2_0, _) = group_cm_and_vel(&stepper.particles, n1..(n1 + n2));
    let mut history_cm_dist = vec![((cm2_0[0] - cm1_0[0]).powi(2) + (cm2_0[1] - cm1_0[1]).powi(2)).sqrt()];

    let mut steps_done = 0usize;
    while steps_done < total_steps {
        let n_run = chunk_size.min(total_steps - steps_done);
        let out = run_step_chunk(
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
        assert_eq!(out.stop_reason, StopReason::MaxStepsReached);
        steps_done += out.steps_executed;

        let p = stepper.particles.linear_momentum();
        max_mom_err = max_mom_err.max(p[0].abs()).max(p[1].abs());
        let ke = stepper.kinetic_energy();
        let se = stepper.elastic_strain_energy();
        let te = stepper.total_energy();
        max_energy_drift = max_energy_drift.max((te - e0).abs() / e0);

        if se > peak_se {
            peak_se = se;
            impact_t = stepper.current_time();
            impact_x = stepper.particles.x.clone();
            impact_y = stepper.particles.y.clone();
        }
        for i in 0..n1 {
            max_interpen = max_interpen.max(stepper.particles.x[i] - x_mid);
        }
        for i in n1..(n1 + n2) {
            max_interpen = max_interpen.max(x_mid - stepper.particles.x[i]);
        }

        let (cm1, _) = group_cm_and_vel(&stepper.particles, 0..n1);
        let (cm2, _) = group_cm_and_vel(&stepper.particles, n1..(n1 + n2));
        let dist = ((cm2[0] - cm1[0]).powi(2) + (cm2[1] - cm1[1]).powi(2)).sqrt();

        history_t.push(stepper.current_time());
        history_ke.push(ke);
        history_se.push(se);
        history_total_e.push(te);
        history_px.push(p[0]);
        history_py.push(p[1]);
        history_cm_dist.push(dist);
    }

    assert!(max_mom_err < 1e-11 && max_energy_drift < 0.05 && max_interpen < 1e-10);

    json!({
        "radius": radius,
        "v0": v0,
        "num_particles_per_disk": n1,
        "steps": steps_done,
        "t_end": stepper.current_time(),
        "disk_id": disk_id,
        "snapshot_init": { "t": 0.0, "x": snap_init_x, "y": snap_init_y },
        "snapshot_impact": { "t": impact_t, "x": impact_x, "y": impact_y },
        "snapshot_final": { "t": stepper.current_time(), "x": stepper.particles.x, "y": stepper.particles.y },
        "history_t": history_t,
        "history_ke": history_ke,
        "history_se": history_se,
        "history_total_e": history_total_e,
        "history_px": history_px,
        "history_py": history_py,
        "history_cm_dist": history_cm_dist,
        "max_mom_err": max_mom_err,
        "max_energy_drift_pct": max_energy_drift * 100.0,
        "peak_se_over_e0": peak_se / e0,
        "max_interpenetration": max_interpen
    })
}

fn run_taylor_bar() -> serde_json::Value {
    let l0 = 0.0324_f64;
    let w0 = 0.0080_f64;
    let dx = 0.001_f64;
    let dom_x = 0.036_f64;
    let dom_y = 0.040_f64;
    let x_center = 0.5 * dom_x;

    let rho = 8930.0_f64;
    let e_mod = 117.0e9_f64;
    let nu = 0.35_f64;
    let sigma_y = 400.0e6_f64;
    let hardening = 100.0e6_f64;
    let v_impact = -227.0_f64;

    let walls = WallConditions {
        left: WallBoundary::Free,
        right: WallBoundary::Free,
        bottom: WallBoundary::Friction { mu: 0.0 },
        top: WallBoundary::Free,
        pad: 2,
    };
    let grid =
        BackgroundGrid::for_physical_domain(dom_x, dom_y, dx, walls, [0.0, 0.0]).unwrap();

    let mut particles = ParticleCloud::new();
    particles
        .add_rectangle(
            x_center - 0.5 * w0,
            0.001,
            x_center + 0.5 * w0,
            0.001 + l0,
            dx,
            2,
            rho,
            [0.0, v_impact],
        )
        .unwrap();

    let init_x = particles.x.clone();
    let init_y = particles.y.clone();
    let bbox0 = particles.bounding_box().unwrap();
    let init_width = bbox0[1] - bbox0[0];
    let init_length = bbox0[3] - bbox0[2];

    let j2 = J2Plastic::try_new(e_mod, nu, sigma_y, hardening).unwrap();
    let mut stepper = MpmStepper::try_new(
        grid,
        particles,
        MpmMaterial::FiniteJ2Plastic(j2),
        rho,
        AnalysisMode::PlaneStrain,
    )
    .unwrap()
    .with_transfer_scheme(TransferScheme::MlsMpm);

    let e0 = stepper.total_energy();
    let dt = stepper.suggest_dt(0.22).unwrap();
    let t_end = 85.0e-6_f64;
    let total_steps = (t_end / dt).ceil() as usize;
    let chunk_size = (total_steps / 40).max(20);

    let mut history_t_us = vec![0.0_f64];
    let mut history_total_e = vec![e0];
    let mut history_ke = vec![stepper.kinetic_energy()];
    let mut history_se = vec![stepper.elastic_strain_energy()];
    let mut history_diss = vec![0.0_f64];

    let mut steps_done = 0usize;
    while steps_done < total_steps {
        let n_run = chunk_size.min(total_steps - steps_done);
        let out = run_step_chunk(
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
        assert_eq!(out.stop_reason, StopReason::MaxStepsReached);
        steps_done += out.steps_executed;

        history_t_us.push(stepper.current_time() * 1e6);
        history_total_e.push(stepper.total_energy());
        history_ke.push(stepper.kinetic_energy());
        history_se.push(stepper.elastic_strain_energy());
        history_diss.push(stepper.plastic_dissipation());
    }

    let bbox_f = stepper.particles.bounding_box().unwrap();
    let final_width = bbox_f[1] - bbox_f[0];
    let final_length = bbox_f[3] - bbox_f[2];
    let l_f_over_l0 = final_length / init_length;
    let w_f_over_w0 = final_width / init_width;
    let diss = stepper.plastic_dissipation();
    let e_final = stepper.total_energy();
    let final_kappa = stepper.particles.plastic_kappa().unwrap().to_vec();
    let max_kappa = final_kappa.iter().copied().fold(0.0_f64, f64::max);

    let mut max_upward_jump = 0.0_f64;
    for w in history_total_e.windows(2) {
        let jump = (w[1] - w[0]) / e0;
        if jump > max_upward_jump {
            max_upward_jump = jump;
        }
    }

    assert!(l_f_over_l0 < 0.90 && w_f_over_w0 > 1.20 && max_upward_jump < 0.005);

    json!({
        "l0": l0,
        "w0": w0,
        "v_impact": v_impact,
        "num_particles": stepper.particles.len(),
        "steps": steps_done,
        "t_end_us": stepper.current_time() * 1e6,
        "init_x": init_x,
        "init_y": init_y,
        "final_x": stepper.particles.x,
        "final_y": stepper.particles.y,
        "final_kappa": final_kappa,
        "max_kappa": max_kappa,
        "l_f_over_l0": l_f_over_l0,
        "w_f_over_w0": w_f_over_w0,
        "diss_over_e0": diss / e0,
        "e_final_over_e0": e_final / e0,
        "max_upward_jump_pct": max_upward_jump * 100.0,
        "history_t_us": history_t_us,
        "history_total_e": history_total_e,
        "history_ke": history_ke,
        "history_se": history_se,
        "history_diss": history_diss
    })
}

fn main() {
    let t0 = Instant::now();
    let json_path = parse_json_arg();

    let (bui, disks, taylor) = std::thread::scope(|s| {
        let h_bui = s.spawn(run_bui_granular_collapse);
        let h_disks = s.spawn(run_colliding_disks);
        let h_taylor = s.spawn(run_taylor_bar);
        (
            h_bui.join().unwrap(),
            h_disks.join().unwrap(),
            h_taylor.join().unwrap(),
        )
    });
    let runtime_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 14: MLS-MPM (Bui 2008 Granular Collapse, Colliding Disks, J2 Taylor Bar) ===");
    println!(
        "  [1] Bui (2008) Granular Collapse ({} pts) : L_inf/L0={:.3} (env [2.0,2.9]), H_inf/H0={:.3}, KE/KE_pk={:.3}%",
        bui["num_particles"],
        bui["l_inf_over_l0"].as_f64().unwrap(),
        bui["h_inf_over_h0"].as_f64().unwrap(),
        bui["ke_final_over_peak_pct"].as_f64().unwrap()
    );
    println!(
        "  [2] Colliding Neo-Hookean Disks           : max|p|={:.2e}, E_drift={:.3}%, peak_SE/E0={:.3}, interpen={:.2e}",
        disks["max_mom_err"].as_f64().unwrap(),
        disks["max_energy_drift_pct"].as_f64().unwrap(),
        disks["peak_se_over_e0"].as_f64().unwrap(),
        disks["max_interpenetration"].as_f64().unwrap()
    );
    println!(
        "  [3] 2D J2 Taylor Bar Impact (85 us)       : L_f/L0={:.3}, W_f/W0={:.3}, max_kappa={:.3}, E_f/E0={:.3}, jump={:.4}%",
        taylor["l_f_over_l0"].as_f64().unwrap(),
        taylor["w_f_over_w0"].as_f64().unwrap(),
        taylor["max_kappa"].as_f64().unwrap(),
        taylor["e_final_over_e0"].as_f64().unwrap(),
        taylor["max_upward_jump_pct"].as_f64().unwrap()
    );
    println!("  Total runtime: {:.1} ms", runtime_ms);

    if let Some(out_path) = json_path {
        let payload = json!({
            "example": "ex14_mpm_bui_disks_taylor",
            "title": "MLS-MPM: Bui (2008) Granular Collapse, Colliding Disks & J2 Taylor Bar",
            "category": "MPM",
            "runtime_ms": runtime_ms,
            "summary": {
                "bui_runout_ratio": bui["l_inf_over_l0"],
                "bui_height_ratio": bui["h_inf_over_h0"],
                "disks_max_mom_err": disks["max_mom_err"],
                "disks_energy_drift_pct": disks["max_energy_drift_pct"],
                "taylor_lf_over_l0": taylor["l_f_over_l0"],
                "taylor_wf_over_w0": taylor["w_f_over_w0"]
            },
            "plot_data": {
                "bui_collapse": bui,
                "colliding_disks": disks,
                "taylor_bar": taylor
            }
        });
        let p = Path::new(&out_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).unwrap();
            }
        }
        fs::write(p, serde_json::to_string_pretty(&payload).unwrap()).unwrap();
        println!("  JSON written to: {out_path}");
    }
}
