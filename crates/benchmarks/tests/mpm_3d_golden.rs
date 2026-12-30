//! Native 3D MLS-MPM Golden Verification Suite (`mpm_3d_golden`).
//!
//! Benchmarks `plugin-mpm` 3D Hu et al. (2018) MLS-MPM with 27-node (`3×3×3`) quadratic B-spline
//! fused transfers (`D_p^{-1} = 4/dx^2 I`), 6-face frictional boundaries, and 3D finite-strain
//! constitutive updates reusing L3 `continuum::symmetric_eigen_3x3`:
//!
//! 1. **3D Colliding Compressible Neo-Hookean Elastic Spheres**:
//!    head-on rebound, zero interpenetration, exact 3D linear momentum conservation (`< 1e-11`),
//!    and bounded total energy drift (`< 8%`).
//! 2. **3D Cylindrical Granular Column Collapse (Drucker-Prager `phi = 19.8 deg`, `R0 = 0.1 m`, `H0 = 0.1 m`)**:
//!    axisymmetric 3D radial spreading under gravity on a sticky floor (`1.35 <= R_inf/R0 <= 2.3`),
//!    3D radial symmetry (`|R_x - R_z| / R_avg < 0.08`), exact mass conservation, and final KE `< 2%` peak KE.
//! 3. **3D J2 Finite-Strain Taylor Anvil Impact (`v0 = -227 m/s`)**:
//!    3D cylindrical copper bar impacting frictionless rigid anvil — permanent axial shortening
//!    (`L_f/L_0 < 0.85`), symmetric 3D radial mushrooming in both `x` and `z` (`R_f/R_0 > 1.35`),
//!    substantial positive plastic dissipation, and monotonic mechanical energy decay.

use kits::time::{run_step_chunk, ChunkConfig, StopCondition, StopReason, TimeStepper};
use plugin_materials::{DruckerPrager, J2Plastic, NeoHookean};
use plugin_mpm::{
    BackgroundGrid3D, MpmMaterial3D, MpmStepper3D, ParticleCloud3D, WallBoundary, WallConditions3D,
};

/// Golden 1: 3D Colliding Compressible Neo-Hookean Elastic Spheres.
#[test]
fn golden_colliding_neo_hookean_spheres_3d() {
    let dx = 0.025_f64;
    let radius = 0.20_f64; // R / dx = 8.0
    let e_mod = 1000.0_f64;
    let nu = 0.3_f64;
    let rho = 1000.0_f64;
    let v0 = 0.10_f64;
    let x_mid = 0.50_f64;
    let y_mid = 0.25_f64;
    let z_mid = 0.25_f64;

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
    // Initial surface gap = 2 * (0.23 - 0.20) = 0.06 m = 2.4 dx (zero initial stencil overlap)
    let n1 = particles
        .add_sphere(
            [x_mid - 0.23, y_mid, z_mid],
            radius,
            dx,
            2,
            rho,
            [v0, 0.0, 0.0],
            1,
        )
        .unwrap();
    let n2 = particles
        .add_sphere(
            [x_mid + 0.23, y_mid, z_mid],
            radius,
            dx,
            2,
            rho,
            [-v0, 0.0, 0.0],
            2,
        )
        .unwrap();
    assert_eq!(n1, n2);
    assert!(n1 > 500);

    let nh = NeoHookean::from_young_poisson(e_mod, nu).unwrap();
    let mut stepper =
        MpmStepper3D::try_new(grid, particles, MpmMaterial3D::NeoHookean(nh), rho).unwrap();

    let dt = stepper.suggest_dt(0.18).unwrap();
    let e0 = stepper.total_energy();
    let m0 = stepper.particles.total_mass();
    assert!(e0 > 0.0);

    let mut max_mom_err = 0.0_f64;
    let mut max_energy_drift = 0.0_f64;
    let mut min_e_ratio = 1.0_f64;
    let mut max_e_ratio = 1.0_f64;
    let mut peak_strain_energy = 0.0_f64;
    let mut min_center_dist = f64::INFINITY;
    let mut max_interpenetration = 0.0_f64;

    // Simulate t = 0 -> 1.55 s (approach, 3D compression, rebound, clean separation)
    let total_steps = (1.55 / dt).ceil() as usize;
    let chunk_size = 50usize;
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
        max_mom_err = max_mom_err.max(p[0].abs()).max(p[1].abs()).max(p[2].abs());

        let te = stepper.total_energy();
        let er = te / e0;
        min_e_ratio = min_e_ratio.min(er);
        max_e_ratio = max_e_ratio.max(er);
        max_energy_drift = max_energy_drift.max((te - e0).abs() / e0);
        peak_strain_energy = peak_strain_energy.max(stepper.elastic_strain_energy());

        for i in 0..stepper.particles.len() {
            let signed_cross = if stepper.particles.body_id[i] == 1 {
                stepper.particles.x[i] - x_mid
            } else {
                x_mid - stepper.particles.x[i]
            };
            if signed_cross > max_interpenetration {
                max_interpenetration = signed_cross;
            }
        }

        let (cm1, _) = stepper.particles.body_cm_and_vel(1).unwrap();
        let (cm2, _) = stepper.particles.body_cm_and_vel(2).unwrap();
        let dist = ((cm2[0] - cm1[0]).powi(2)
            + (cm2[1] - cm1[1]).powi(2)
            + (cm2[2] - cm1[2]).powi(2))
        .sqrt();
        min_center_dist = min_center_dist.min(dist);
    }

    let (cm1_end, v1_end) = stepper.particles.body_cm_and_vel(1).unwrap();
    let (cm2_end, v2_end) = stepper.particles.body_cm_and_vel(2).unwrap();
    let final_dist = ((cm2_end[0] - cm1_end[0]).powi(2)
        + (cm2_end[1] - cm1_end[1]).powi(2)
        + (cm2_end[2] - cm1_end[2]).powi(2))
    .sqrt();

    let mut max_x1 = f64::NEG_INFINITY;
    let mut min_x2 = f64::INFINITY;
    for i in 0..stepper.particles.len() {
        if stepper.particles.body_id[i] == 1 {
            max_x1 = max_x1.max(stepper.particles.x[i]);
        } else {
            min_x2 = min_x2.min(stepper.particles.x[i]);
        }
    }
    let final_gap = min_x2 - max_x1;
    let m_end = stepper.particles.total_mass();

    println!(
        "[3D Golden 1: Colliding Neo-Hookean Spheres] np={}, steps={steps_done}, dt={dt:.4e}, \
         max|p|={max_mom_err:.3e}, max_E_drift={:.3}% (min={min_e_ratio:.4}, max={max_e_ratio:.4}), \
         peak_SE/E0={:.3}, min_cm_dist={min_center_dist:.4}, final_cm_dist={final_dist:.4}, \
         max_interpen={max_interpenetration:.3e}, final_gap={final_gap:.4}, \
         v1=({:.4},{:.2e},{:.2e}), v2=({:.4},{:.2e},{:.2e})",
        stepper.particles.len(),
        max_energy_drift * 100.0,
        peak_strain_energy / e0,
        v1_end[0],
        v1_end[1],
        v1_end[2],
        v2_end[0],
        v2_end[1],
        v2_end[2],
    );

    assert!(
        (m_end - m0).abs() <= 1e-14 * m0,
        "Mass must be strictly conserved"
    );
    assert!(
        max_mom_err < 1e-11,
        "3D linear momentum conservation failed: max |p| = {max_mom_err:.3e} >= 1e-11"
    );
    assert!(
        max_energy_drift < 0.08,
        "3D total energy drift {:.3}% exceeded 8% bound",
        max_energy_drift * 100.0
    );
    assert!(
        peak_strain_energy > 0.25 * e0,
        "Spheres must store substantial elastic strain energy during impact (peak_SE/E0 = {:.3})",
        peak_strain_energy / e0
    );
    assert!(
        max_interpenetration < 1e-10,
        "Spheres must not interpenetrate across impact plane: max_interpen = {max_interpenetration:.3e}"
    );
    assert!(
        v1_end[0] < -0.04
            && v2_end[0] > 0.04
            && v1_end[1].abs() < 1e-11
            && v1_end[2].abs() < 1e-11
            && v2_end[1].abs() < 1e-11
            && v2_end[2].abs() < 1e-11,
        "3D spheres must rebound cleanly and symmetrically: v1={v1_end:?}, v2={v2_end:?}"
    );
    assert!(
        final_dist > 2.0 * radius + 0.02 && final_gap > 0.02,
        "3D spheres must separate cleanly after collision: final_dist={final_dist:.4}, final_gap={final_gap:.4}"
    );
}

/// Golden 2: 3D Cylindrical Granular Column Collapse (Drucker-Prager `phi = 19.8 deg`,
/// `R0 = 0.10 m`, `H0 = 0.10 m`) on a sticky floor under gravity.
#[test]
fn golden_granular_column_collapse_3d() {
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
    assert!(np > 1000);

    // Dry cohesionless sand matching Bui (2008): E = 0.84 MPa, nu = 0.3, c = 0, phi = 19.8 deg, psi = 0
    let dp = DruckerPrager::try_new(0.84e6, 0.3, 0.0, 19.8, 0.0, 0.0).unwrap();
    let mat = MpmMaterial3D::drucker_prager_3d(dp);

    let mut stepper = MpmStepper3D::try_new(grid, particles, mat, rho).unwrap();

    let m0 = stepper.particles.total_mass();
    let dt = stepper.suggest_dt(0.30).unwrap();
    let t_end = 0.55_f64;
    let total_steps = (t_end / dt).ceil() as usize;

    let mut peak_ke = 0.0_f64;
    let mut steps_done = 0usize;
    let chunk_size = 100usize;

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
                if ke > peak_ke {
                    peak_ke = ke;
                }
            }
        }
    }

    let final_ke = stepper.kinetic_energy();
    let ke_ratio = final_ke / peak_ke.max(1e-30);
    let m_end = stepper.particles.total_mass();
    let mass_err = (m_end - m0).abs();

    let bbox = stepper.particles.bounding_box().unwrap();
    let r_x = 0.5 * (bbox[1] - bbox[0]);
    let r_z = 0.5 * (bbox[5] - bbox[4]);
    let r_avg = 0.5 * (r_x + r_z);
    let r_inf_max = stepper
        .particles
        .x
        .iter()
        .zip(&stepper.particles.z)
        .map(|(&x, &z)| (x * x + z * z).sqrt())
        .fold(0.0_f64, f64::max);
    let sym_err = (r_x - r_z).abs() / r_avg;
    let norm_r = r_avg / r0;
    let h_inf = bbox[3];
    let max_kappa = stepper.particles.max_kappa();

    println!(
        "[3D Golden 2: Granular Column Collapse] np={np}, t={:.3}s, steps={steps_done}, dt={dt:.3e}, \
         R_avg/R0={norm_r:.3} (R_x={r_x:.4}m, R_z={r_z:.4}m, R_max={r_inf_max:.4}m), \
         |Rx-Rz|/Ravg={sym_err:.4e}, H_inf/H0={:.3}, KE_final/KE_peak={:.4}%, \
         mass_err={mass_err:.2e}, max_kappa={max_kappa:.3}, diss={:.4}J",
        stepper.current_time(),
        h_inf / h0,
        ke_ratio * 100.0,
        stepper.plastic_dissipation(),
    );

    assert!(
        mass_err <= 1e-14 * m0,
        "Mass conservation violated: mass_err = {mass_err:.3e}"
    );
    assert!(
        (1.35..=2.3).contains(&norm_r),
        "3D granular collapse final radius ratio R_inf/R0 = {norm_r:.3} outside [1.35, 2.3]"
    );
    assert!(
        sym_err < 0.08,
        "3D radial symmetry violated: |R_x - R_z| / R_avg = {sym_err:.4} >= 0.08"
    );
    assert!(
        peak_ke > 0.0 && ke_ratio < 0.02,
        "Final KE must decay below 2% of peak KE: KE_final/KE_peak = {:.4}%",
        ke_ratio * 100.0
    );
    assert!(max_kappa > 0.1, "Substantial 3D plastic shear flow expected");
}

/// Golden 3: 3D J2 Finite-Strain Taylor Anvil Impact (3D Cylindrical Copper Bar impacting
/// frictionless rigid floor at `v0 = -227 m/s`).
#[test]
fn golden_j2_taylor_anvil_impact_3d() {
    let r0 = 0.0032_f64;
    let l0 = 0.0324_f64;
    let dx = 0.0012_f64;

    let rho = 8930.0_f64;
    let e_mod = 117.0e9_f64;
    let nu = 0.35_f64;
    let sigma_y = 400.0e6_f64;
    let hardening = 100.0e6_f64;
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
        .add_cylinder_y(
            0.0,
            0.0012,
            0.0,
            r0,
            l0,
            dx,
            2,
            rho,
            [0.0, v_impact, 0.0],
            1,
        )
        .unwrap();
    assert!(np > 1000);

    let bbox0 = particles.bounding_box().unwrap();
    let init_rx = 0.5 * (bbox0[1] - bbox0[0]);
    let init_rz = 0.5 * (bbox0[5] - bbox0[4]);
    let init_r = 0.5 * (init_rx + init_rz);
    let init_len = bbox0[3] - bbox0[2];

    let j2 = J2Plastic::try_new(e_mod, nu, sigma_y, hardening).unwrap();
    let mut stepper =
        MpmStepper3D::try_new(grid, particles, MpmMaterial3D::J2Plastic(j2), rho).unwrap();

    let e0 = stepper.total_energy();
    let dt = stepper.suggest_dt(0.22).unwrap();
    let t_end = 80.0e-6_f64; // 80 microseconds: complete Taylor impact + plastic arrest
    let total_steps = (t_end / dt).ceil() as usize;

    let mut energy_samples = Vec::new();
    energy_samples.push(e0);
    let mut max_total_energy = e0;

    let chunk_size = 100usize;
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

        for m in &out.summaries {
            if let Some(te) = m.total_energy {
                max_total_energy = max_total_energy.max(te);
            }
        }
        energy_samples.push(stepper.total_energy());
    }

    let bbox_f = stepper.particles.bounding_box().unwrap();
    let final_rx = 0.5 * (bbox_f[1] - bbox_f[0]);
    let final_rz = 0.5 * (bbox_f[5] - bbox_f[4]);
    let final_r = 0.5 * (final_rx + final_rz);
    let final_len = bbox_f[3] - bbox_f[2];
    let sym_err = (final_rx - final_rz).abs() / final_r;

    let diss = stepper.plastic_dissipation();
    let e_final = stepper.total_energy();
    let max_kappa = stepper.particles.max_kappa();

    let mut max_upward_jump = 0.0_f64;
    for w in energy_samples.windows(2) {
        let jump = (w[1] - w[0]) / e0;
        if jump > max_upward_jump {
            max_upward_jump = jump;
        }
    }

    println!(
        "[3D Golden 3: J2 Taylor Anvil Impact] np={np}, t={:.2}us, steps={steps_done}, dt={dt:.3e}, \
         L_f/L_0={:.3} ({init_len:.4}->{final_len:.4}m), \
         R_x/R_0={:.3}, R_z/R_0={:.3}, R_f/R_0={:.3}, |Rx-Rz|/Rf={sym_err:.3e}, \
         max_kappa={max_kappa:.3}, diss/E0={:.3}, E_final/E0={:.3}, \
         (E_final+diss)/E0={:.3}, max_upward_jump={:.4}%",
        stepper.current_time() * 1e6,
        final_len / init_len,
        final_rx / init_rx,
        final_rz / init_rz,
        final_r / init_r,
        diss / e0,
        e_final / e0,
        (e_final + diss) / e0,
        max_upward_jump * 100.0,
    );

    assert!(
        final_len / init_len < 0.85,
        "3D Taylor anvil must exhibit permanent axial shortening: L_f/L_0 = {:.3} >= 0.85",
        final_len / init_len
    );
    assert!(
        final_rx / init_rx > 1.35 && final_rz / init_rz > 1.35 && final_r / init_r > 1.35,
        "3D Taylor anvil must mushroom radially in both x and z: Rx/R0={:.3}, Rz/R0={:.3}",
        final_rx / init_rx,
        final_rz / init_rz
    );
    assert!(
        sym_err < 0.02,
        "3D Taylor anvil radial mushrooming must stay axisymmetric: |Rx-Rz|/Rf = {sym_err:.4}"
    );
    assert!(
        diss > 0.50 * e0 && max_kappa > 0.3,
        "Substantial 3D plastic dissipation expected: diss/E0={:.3}, max_kappa={max_kappa:.3}",
        diss / e0
    );
    assert!(
        max_total_energy <= e0 * 1.005,
        "Total mechanical energy must never exceed initial energy: max/E0 = {:.5}",
        max_total_energy / e0
    );
    assert!(
        max_upward_jump < 0.005 && e_final < 0.20 * e0,
        "Total mechanical energy must decay monotonically: max_upward_jump={:.4}%, E_final/E0={:.3}",
        max_upward_jump * 100.0,
        e_final / e0
    );
}
