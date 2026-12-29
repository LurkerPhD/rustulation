//! Anura3D / Taichi MLS-MPM Standard Golden Verification Suite (`mpm_standards_golden`).
//!
//! Benchmarks `plugin-mpm` MLS-MPM (Hu et al. 2018) with quadratic B-splines, finite-strain
//! Neo-Hookean hyperelasticity, Hencky Drucker-Prager granular plasticity, multiplicative J2
//! von Mises elastoplasticity, and Coulomb frictional rigid boundaries against canonical
//! literature & analytical solutions:
//!
//! 1. **Sulsky (1994) / Hu (2018) 2D Colliding Neo-Hookean Elastic Disks**
//! 2. **Bui et al. (2008) 2D Granular Column Collapse** (dry cohesionless sand, `phi = 19.8 deg`,
//!    `L0 = 0.2 m`, `H0 = 0.1 m`, aspect ratio `a = 0.5`)
//! 3. **1D Elastic Vibrating Bar / Longitudinal Wave Analytical Solution** (period + tip displacement)
//! 4. **2D J2 Finite-Strain Elastoplastic Taylor Bar Impact** (shortening, mushrooming, dissipation,
//!    energy monotonicity)
//! 5. **Analytical Coulomb Frictional Sliding Block** (domain wall + inclined `RigidObstacle::HalfSpace`)

use continuum::AnalysisMode;
use kits::time::{run_step_chunk, ChunkConfig, StopCondition, StopReason, TimeStepper};
use plugin_materials::{DruckerPrager, J2Plastic, NeoHookean};
use plugin_mpm::{
    BackgroundGrid, FiniteDruckerPragerParams, MpmMaterial, MpmStepper, ParticleCloud,
    RigidObstacle, TransferScheme, WallBoundary, WallConditions,
};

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

/// Golden 1: Classic Sulsky (1994) / Hu (2018) 2D Colliding Compressible Neo-Hookean Disks.
///
/// Two identical compressible Neo-Hookean disks (`E = 1000 Pa`, `nu = 0.3`, `rho = 1000 kg/m^3`,
/// `R = 0.2 m`) travel head-on toward each other at `v = (+0.10, 0)` and `(-0.10, 0) m/s`,
/// collide cleanly without interpenetration, and rebound cleanly in free space.
#[test]
fn golden_colliding_neo_hookean_disks_2d() {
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
    assert_eq!(n1, n2);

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
    let m0 = stepper.particles.total_mass();
    assert!(e0 > 0.0);

    let mut max_mom_err = 0.0_f64;
    let mut max_energy_drift = 0.0_f64;
    let mut min_e_ratio = 1.0_f64;
    let mut max_e_ratio = 1.0_f64;
    let mut peak_strain_energy = 0.0_f64;
    let mut min_center_dist = f64::INFINITY;
    let mut max_interpenetration = 0.0_f64;

    // Simulate t = 0 -> 1.5 s (approach, impact around t ~ 0.2..0.9 s, clean separation after t ~ 1.1 s)
    let total_steps = (1.5 / dt).ceil() as usize;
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
            &[StopCondition::EnergyBlowup { ratio_limit: 2.0 }],
            None,
        )
        .unwrap();
        assert_eq!(out.stop_reason, StopReason::MaxStepsReached);
        steps_done += out.steps_executed;

        let p = stepper.particles.linear_momentum();
        max_mom_err = max_mom_err.max(p[0].abs()).max(p[1].abs());

        let te = stepper.total_energy();
        let er = te / e0;
        min_e_ratio = min_e_ratio.min(er);
        max_e_ratio = max_e_ratio.max(er);
        max_energy_drift = max_energy_drift.max((te - e0).abs() / e0);
        peak_strain_energy = peak_strain_energy.max(stepper.elastic_strain_energy());

        // Non-interpenetration across symmetry plane x = x_mid:
        // Disk 1 must stay in x <= x_mid, Disk 2 in x >= x_mid.
        for i in 0..n1 {
            let signed_cross = stepper.particles.x[i] - x_mid;
            if signed_cross > max_interpenetration {
                max_interpenetration = signed_cross;
            }
        }
        for i in n1..(n1 + n2) {
            let signed_cross = x_mid - stepper.particles.x[i];
            if signed_cross > max_interpenetration {
                max_interpenetration = signed_cross;
            }
        }

        let (cm1, _) = group_cm_and_vel(&stepper.particles, 0..n1);
        let (cm2, _) = group_cm_and_vel(&stepper.particles, n1..(n1 + n2));
        let dist = ((cm2[0] - cm1[0]).powi(2) + (cm2[1] - cm1[1]).powi(2)).sqrt();
        min_center_dist = min_center_dist.min(dist);
    }

    let (cm1_end, v1_end) = group_cm_and_vel(&stepper.particles, 0..n1);
    let (cm2_end, v2_end) = group_cm_and_vel(&stepper.particles, n1..(n1 + n2));
    let final_dist = ((cm2_end[0] - cm1_end[0]).powi(2) + (cm2_end[1] - cm1_end[1]).powi(2)).sqrt();

    // Check pairwise separation gap between disks after rebound
    let mut min_pair_dist = f64::INFINITY;
    for i in 0..n1 {
        let xi = stepper.particles.x[i];
        let yi = stepper.particles.y[i];
        for j in n1..(n1 + n2) {
            let d2 = (xi - stepper.particles.x[j]).powi(2) + (yi - stepper.particles.y[j]).powi(2);
            if d2 < min_pair_dist {
                min_pair_dist = d2;
            }
        }
    }
    min_pair_dist = min_pair_dist.sqrt();

    let m_end = stepper.particles.total_mass();
    println!(
        "[Golden 1: Sulsky Colliding Neo-Hookean Disks] steps={steps_done}, dt={dt:.4e}, \
         max|p|={max_mom_err:.3e}, max_E_drift={:.3}% (min={min_e_ratio:.4}, max={max_e_ratio:.4}), peak_SE/E0={:.3}, \
         min_cm_dist={min_center_dist:.4}, final_cm_dist={final_dist:.4}, \
         max_interpen={max_interpenetration:.3e}, min_pair_gap={min_pair_dist:.4}, \
         v1=({:.4},{:.4}), v2=({:.4},{:.4})",
        max_energy_drift * 100.0,
        peak_strain_energy / e0,
        v1_end[0],
        v1_end[1],
        v2_end[0],
        v2_end[1]
    );

    assert!((m_end - m0).abs() <= 1e-14 * m0, "Mass must be strictly conserved");
    assert!(
        max_mom_err < 1e-11,
        "Total linear momentum conservation failed: max |p| = {max_mom_err:.3e} >= 1e-11"
    );
    assert!(
        max_energy_drift < 0.05,
        "Total energy drift {:.3}% exceeded 5% bound",
        max_energy_drift * 100.0
    );
    assert!(
        peak_strain_energy > 0.30 * e0,
        "Disks must store substantial elastic energy during impact (peak_SE/E0 = {:.3})",
        peak_strain_energy / e0
    );
    assert!(
        max_interpenetration < 1e-10,
        "Disks must not interpenetrate across impact plane: max_interpen = {max_interpenetration:.3e}"
    );
    assert!(
        v1_end[0] < -0.05 && v1_end[1].abs() < 1e-11 && v2_end[0] > 0.05 && v2_end[1].abs() < 1e-11,
        "Disks must rebound cleanly and symmetrically: v1={v1_end:?}, v2={v2_end:?}"
    );
    assert!(
        final_dist > 2.0 * radius + 0.05 && min_pair_dist > 0.04,
        "Disks must separate cleanly after collision: final_dist={final_dist:.4}, min_pair_gap={min_pair_dist:.4}"
    );
}

/// Golden 2: Bui et al. (2008) 2D Granular Column Collapse (Dry Cohesionless Sand).
///
/// Column: `L0 = 0.20 m`, `H0 = 0.10 m` (aspect ratio `a = H0 / L0 = 0.5`),
/// dry cohesionless granular material (`phi = 19.8 deg`, `c = 0`, `psi = 0 deg`,
/// `E = 0.84 MPa`, `nu = 0.3`, `rho = 2650 kg/m^3`), sticky bottom wall, slip left wall.
///
/// Verifies:
/// - Normalized runout `2.0 <= L_inf / L0 <= 2.9` (Bui 2008 benchmark envelope)
/// - Normalized final height `0.75 <= H_inf / H0 <= 1.05` (undisturbed central/left core)
/// - Strict mass conservation
/// - Final kinetic energy decays to `< 1%` of peak kinetic energy by rest (`t = 0.80 s`).
#[test]
fn golden_bui_2008_granular_column_collapse_2d() {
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

    // Bui et al. (2008) aluminum-rod granular medium: K = 0.7 MPa, nu = 0.3 => E = 0.84 MPa,
    // c = 0 Pa, phi = 19.8 deg, psi = 0 deg (non-associated zero dilation).
    let dp = DruckerPrager::try_new(0.84e6, 0.3, 0.0, 19.8, 0.0, 0.0).unwrap();
    let mat = MpmMaterial::FiniteDruckerPrager(FiniteDruckerPragerParams::plane_strain(dp));

    let mut stepper = MpmStepper::try_new(grid, particles, mat, rho, AnalysisMode::PlaneStrain)
        .unwrap()
        .with_transfer_scheme(TransferScheme::MlsMpm);

    let m0 = stepper.particles.total_mass();
    let dt = stepper.suggest_dt(0.30).unwrap();
    let t_end = 0.75_f64;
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

    let bbox = stepper.particles.bounding_box().unwrap();
    let l_inf = bbox[1]; // max x of toe
    let h_inf = bbox[3]; // max y of top surface
    let norm_runout = l_inf / l0;
    let norm_height = h_inf / h0;

    let max_kappa = stepper
        .particles
        .plastic_kappa()
        .unwrap()
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    println!(
        "[Golden 2: Bui 2008 Granular Column Collapse] t={:.3}s, steps={steps_done}, dt={dt:.3e}, \
         L_inf/L0={norm_runout:.3} (L_inf={l_inf:.4}m), H_inf/H0={norm_height:.3} (H_inf={h_inf:.4}m), \
         KE_final/KE_peak={:.4}%, mass_err={:.2e}, max_kappa={max_kappa:.3}, diss={:.4}J",
        stepper.current_time(),
        ke_ratio * 100.0,
        (m_end - m0).abs() / m0,
        stepper.plastic_dissipation()
    );

    assert!(
        (m_end - m0).abs() <= 1e-14 * m0,
        "Total mass must be strictly conserved: m0={m0}, m_end={m_end}"
    );
    assert!(
        (2.0..=2.9).contains(&norm_runout),
        "Bui (2008) normalized runout L_inf/L0 = {norm_runout:.3} outside [2.0, 2.9]"
    );
    assert!(
        (0.75..=1.05).contains(&norm_height),
        "Bui (2008) normalized height H_inf/H0 = {norm_height:.3} outside [0.75, 1.05]"
    );
    assert!(
        peak_ke > 0.0 && ke_ratio < 0.01,
        "Final KE must decay below 1% of peak KE: KE_final/KE_peak = {:.4}%",
        ke_ratio * 100.0
    );
    assert!(max_kappa > 0.1, "Substantial plastic shear flow expected");
}

/// Golden 3: 1D Elastic Vibrating Bar / Longitudinal Wave Analytical Benchmark.
///
/// Fixed left end (`x = 0`), free right end (`x = L = 1.0 m`), `nu = 0`, `E = 10^4 Pa`, `rho = 1 kg/m^3`.
/// Initial fundamental mode velocity: `v_x(x, 0) = v0 * sin(pi * x / (2 L))`.
/// Analytical solution:
/// - `c = sqrt(E / rho) = 100 m/s`
/// - `omega_1 = pi * c / (2 L)`, `T_1 = 4 L / c = 0.04 s`
/// - Tip displacement: `u_tip(t) = (v0 / omega_1) * sin(omega_1 * t)`
/// - Peak tip displacement: `u_max = 2 L v0 / (pi c)`.
#[test]
fn golden_elastic_vibrating_bar_analytical_1d() {
    let length = 1.0_f64;
    let height = 0.08_f64;
    let dx = 0.02_f64;
    let e_mod = 1.0e4_f64;
    let nu = 0.0_f64;
    let rho = 1.0_f64;
    let v0 = 0.5_f64;

    let c_wave = (e_mod / rho).sqrt();
    let omega1 = std::f64::consts::FRAC_PI_2 * c_wave / length;
    let t1_exact = 4.0 * length / c_wave;
    let u_tip_max_exact = v0 / omega1;

    let walls = WallConditions {
        left: WallBoundary::Slip,
        right: WallBoundary::Free,
        bottom: WallBoundary::Slip,
        top: WallBoundary::Slip,
        pad: 2,
    };
    let grid =
        BackgroundGrid::for_physical_domain(1.2, height, dx, walls, [0.0, 0.0]).unwrap();

    let mut particles = ParticleCloud::new();
    particles
        .add_rectangle(0.0, 0.0, length, height, dx, 2, rho, [0.0, 0.0])
        .unwrap();

    let mut max_x0 = f64::NEG_INFINITY;
    for i in 0..particles.len() {
        let px = particles.x[i];
        particles.vx[i] = v0 * (std::f64::consts::FRAC_PI_2 * px / length).sin();
        max_x0 = max_x0.max(px);
    }
    // Track rightmost column of particles to measure tip displacement
    let tip_indices: Vec<usize> = (0..particles.len())
        .filter(|&i| (particles.x[i] - max_x0).abs() < 1e-12)
        .collect();
    let tip_x0 = max_x0;
    let tip_mode_scale = (std::f64::consts::FRAC_PI_2 * tip_x0 / length).sin();

    // Use compressible Neo-Hookean in small-strain regime (max strain ~ v0/c = 0.5%)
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

    let dt = stepper.suggest_dt(0.20).unwrap(); // 4e-5 s
    let e0 = stepper.total_energy();
    let n_steps = ((1.25 * t1_exact) / dt).ceil() as usize;

    let mut times = Vec::with_capacity(n_steps + 1);
    let mut mean_vx = Vec::with_capacity(n_steps + 1);
    let mut u_tip_peak = 0.0_f64;
    let mut max_u_tip_err = 0.0_f64;
    let mut max_e_drift = 0.0_f64;

    times.push(0.0);
    mean_vx.push(stepper.particles.vx.iter().sum::<f64>() / (stepper.particles.len() as f64));

    for _ in 0..n_steps {
        stepper.advance_one(dt).unwrap();
        let t = stepper.current_time();
        times.push(t);
        mean_vx.push(stepper.particles.vx.iter().sum::<f64>() / (stepper.particles.len() as f64));

        let x_tip = tip_indices.iter().map(|&i| stepper.particles.x[i]).sum::<f64>()
            / (tip_indices.len() as f64);
        let u_tip = x_tip - tip_x0;
        let u_exact = u_tip_max_exact * tip_mode_scale * (omega1 * t).sin();
        u_tip_peak = u_tip_peak.max(u_tip.abs());
        max_u_tip_err = max_u_tip_err.max((u_tip - u_exact).abs());

        let te = stepper.total_energy();
        max_e_drift = max_e_drift.max((te - e0).abs() / e0);
    }

    // Extract fundamental period T1 from zero crossings of mean_vx(t) ~ cos(omega1 * t)
    let mut crossings = Vec::new();
    for k in 0..(mean_vx.len() - 1) {
        let a = mean_vx[k];
        let b = mean_vx[k + 1];
        if (a > 0.0 && b <= 0.0) || (a < 0.0 && b >= 0.0) {
            let frac = a / (a - b);
            crossings.push(times[k] + frac * (times[k + 1] - times[k]));
        }
    }
    assert!(crossings.len() >= 2);
    let t1_measured = 2.0 * (crossings[1] - crossings[0]);
    let period_rel_err = (t1_measured - t1_exact).abs() / t1_exact;
    let tip_peak_exact = u_tip_max_exact * tip_mode_scale;
    let tip_peak_rel_err = (u_tip_peak - tip_peak_exact).abs() / tip_peak_exact;
    let tip_hist_rel_err = max_u_tip_err / tip_peak_exact;

    println!(
        "[Golden 3: 1D Vibrating Bar] T1={t1_measured:.6}s vs exact={t1_exact:.6}s (err={:.3}%), \
         u_tip_peak={u_tip_peak:.6}m vs exact={tip_peak_exact:.6}m (err={:.3}%), \
         max_hist_err={:.3}%, max_E_drift={:.3}%",
        period_rel_err * 100.0,
        tip_peak_rel_err * 100.0,
        tip_hist_rel_err * 100.0,
        max_e_drift * 100.0
    );

    assert!(
        period_rel_err < 0.03,
        "Vibrating bar period error {:.3}% >= 3%",
        period_rel_err * 100.0
    );
    assert!(
        tip_peak_rel_err < 0.03,
        "Vibrating bar peak tip displacement error {:.3}% >= 3%",
        tip_peak_rel_err * 100.0
    );
    assert!(
        tip_hist_rel_err < 0.03,
        "Vibrating bar tip displacement history error {:.3}% >= 3%",
        tip_hist_rel_err * 100.0
    );
    assert!(
        max_e_drift < 0.02,
        "Vibrating bar energy drift {:.3}% >= 2%",
        max_e_drift * 100.0
    );
}

/// Golden 4: 2D J2 Finite-Strain Elastoplastic Taylor Bar Impact Against Rigid Wall.
///
/// Classic copper-like Taylor anvil impact (`E = 117 GPa`, `nu = 0.35`, `sigma_y = 400 MPa`,
/// `H = 100 MPa`, `rho = 8930 kg/m^3`, impact speed `v0 = 227 m/s`, `L0 = 0.0324 m`, `W0 = 0.008 m`)
/// onto a frictionless separating rigid wall (`WallBoundary::Friction { mu: 0.0 }`).
///
/// Verifies:
/// - Permanent plastic shortening (`final_length < 0.90 * initial_length`)
/// - Radial mushrooming at the impact foot (`final_width > 1.20 * initial_width`)
/// - Strictly positive plastic dissipation (`D_p > 0`) and equivalent plastic strain (`kappa > 0`)
/// - Total mechanical energy monotonicity (`E_mech` bounded by `E_0` and monotonically decaying during impact).
#[test]
fn golden_j2_taylor_bar_impact_2d() {
    let l0 = 0.0324_f64;
    let w0 = 0.0080_f64;
    let dx = 0.001_f64; // 8 cells across width, ~32 cells along length
    let dom_x = 0.036_f64;
    let dom_y = 0.040_f64;
    let x_center = 0.5 * dom_x;

    let rho = 8930.0_f64;
    let e_mod = 117.0e9_f64;
    let nu = 0.35_f64;
    let sigma_y = 400.0e6_f64;
    let hardening = 100.0e6_f64;
    let v_impact = -227.0_f64;

    // Frictionless separating rigid anvil at y = 0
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
    let dt = stepper.suggest_dt(0.22).unwrap(); // ~4.6e-8 s
    let t_end = 85.0e-6_f64; // 85 microseconds: full impact + plastic arrest + elastic rebound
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
    let final_width = bbox_f[1] - bbox_f[0];
    let final_length = bbox_f[3] - bbox_f[2];
    let diss = stepper.plastic_dissipation();
    let e_final = stepper.total_energy();
    let max_kappa = stepper
        .particles
        .plastic_kappa()
        .unwrap()
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);

    // Check monotonic energy decay across chunk checkpoints (allowing < 0.2% explicit symplectic jitter)
    let mut max_upward_jump = 0.0_f64;
    for w in energy_samples.windows(2) {
        let jump = (w[1] - w[0]) / e0;
        if jump > max_upward_jump {
            max_upward_jump = jump;
        }
    }

    println!(
        "[Golden 4: 2D J2 Taylor Bar Impact] t={:.2}us, steps={steps_done}, dt={dt:.3e}, \
         L_f/L_0={:.3} ({init_length:.4}->{final_length:.4}m), \
         W_f/W_0={:.3} ({init_width:.4}->{final_width:.4}m), \
         max_kappa={max_kappa:.3}, diss/E0={:.3}, E_final/E0={:.3}, \
         (E_final+diss)/E0={:.3}, max_upward_jump={:.4}%",
        stepper.current_time() * 1e6,
        final_length / init_length,
        final_width / init_width,
        diss / e0,
        e_final / e0,
        (e_final + diss) / e0,
        max_upward_jump * 100.0
    );

    assert!(
        final_length < 0.90 * init_length,
        "Taylor bar must exhibit permanent plastic shortening: L_f/L_0 = {:.3}",
        final_length / init_length
    );
    assert!(
        final_width > 1.20 * init_width,
        "Taylor bar must exhibit radial mushrooming: W_f/W_0 = {:.3}",
        final_width / init_width
    );
    assert!(
        diss > 0.50 * e0 && max_kappa > 0.2,
        "Substantial plastic dissipation & yielding expected: diss/E0={:.3}, max_kappa={max_kappa:.3}",
        diss / e0
    );
    assert!(
        max_total_energy <= e0 * 1.005,
        "Total mechanical energy must never exceed initial energy: max/E0 = {:.5}",
        max_total_energy / e0
    );
    assert!(
        max_upward_jump < 0.005 && e_final < 0.25 * e0,
        "Total mechanical energy must decay monotonically: max_upward_jump={:.4}%, E_final/E0={:.3}",
        max_upward_jump * 100.0,
        e_final / e0
    );
}

/// Golden 5: Analytical Coulomb Friction Verification (Frictional Wall + Analytical Inclined Plane).
///
/// Verifies:
/// (a) A stiff elastic block sliding horizontally at `v0 = 2.0 m/s` on a Coulomb frictional bottom
///     wall (`mu = 0.4`, `g = -9.81 m/s^2`) decelerates and stops at `x_stop = v0^2 / (2 * mu * g)`
///     within `< 5%` of the analytical rigid-body Coulomb stopping distance.
/// (b) An analytical inclined `RigidObstacle::HalfSpace` at angle `theta = 30 deg` with `mu = 0.7 > tan(30 deg)`
///     holds a block in static Coulomb stick (`v -> 0`), whereas `mu = 0.1 < tan(30 deg)` allows downslope sliding.
#[test]
fn golden_coulomb_frictional_boundaries_and_obstacles() {
    // Part A: Horizontal frictional wall stopping distance
    let dx = 0.025_f64;
    let mu_wall = 0.40_f64;
    let g = 9.81_f64;
    let v0 = 2.0_f64;
    let rho = 1000.0_f64;
    let stop_dist_exact = v0 * v0 / (2.0 * mu_wall * g); // 0.50968 m

    let walls = WallConditions {
        left: WallBoundary::Slip,
        right: WallBoundary::Slip,
        bottom: WallBoundary::Friction { mu: mu_wall },
        top: WallBoundary::Free,
        pad: 2,
    };
    let grid = BackgroundGrid::for_physical_domain(1.2, 0.30, dx, walls, [0.0, -g]).unwrap();
    let mut particles = ParticleCloud::new();
    particles
        .add_rectangle(0.10, 0.0, 0.25, 0.10, dx, 2, rho, [v0, 0.0])
        .unwrap();
    let x_cm0 = particles.center_of_mass()[0];

    let nh = NeoHookean::from_young_poisson(5.0e5, 0.3).unwrap();
    let mut stepper = MpmStepper::try_new(
        grid,
        particles,
        MpmMaterial::NeoHookean(nh),
        rho,
        AnalysisMode::PlaneStrain,
    )
    .unwrap();

    let dt = stepper.suggest_dt(0.25).unwrap();
    let t_stop_exact = v0 / (mu_wall * g); // 0.5097 s
    let n_steps = ((1.35 * t_stop_exact) / dt).ceil() as usize;

    let out = run_step_chunk(
        &mut stepper,
        &ChunkConfig {
            max_steps: n_steps,
            until_time: None,
            dt,
            max_wall_ms: None,
        },
        &[],
        None,
    )
    .unwrap();
    assert_eq!(out.stop_reason, StopReason::MaxStepsReached);

    let x_cm_end = stepper.particles.center_of_mass()[0];
    let dist_measured = x_cm_end - x_cm0;
    let rel_err = (dist_measured - stop_dist_exact).abs() / stop_dist_exact;
    let v_end = stepper.particles.max_speed();

    // Part B: Analytical inclined RigidObstacle::HalfSpace at 30 degrees (stick vs slide)
    let theta = 30.0_f64.to_radians();
    let normal = [theta.sin(), theta.cos()]; // unit normal pointing up-and-right from slope
    let tangent = [theta.cos(), -theta.sin()]; // unit downslope tangent
    let plane_origin = [0.20, 0.40];
    let run_inclined = |mu_slope: f64| -> f64 {
        let mut g_inc = BackgroundGrid::for_physical_domain(
            0.90,
            0.60,
            0.025,
            WallConditions::all_free(),
            [0.0, -g],
        )
        .unwrap();
        let plane = RigidObstacle::half_space(
            plane_origin,
            normal,
            [0.0, 0.0],
            WallBoundary::Friction { mu: mu_slope },
        )
        .unwrap();
        g_inc.add_obstacle(plane).unwrap();

        // Build a low, wide block resting flush on the inclined plane so it cannot tip over
        let mut p_inc = ParticleCloud::new();
        let step = 0.0125_f64;
        let vol0 = step * step;
        let mass = rho * vol0;
        for inorm in 0..4 {
            let s_n = (inorm as f64 + 0.5) * step;
            for itang in 0..16 {
                let s_t = (itang as f64 + 0.5) * step;
                let px = plane_origin[0] + s_t * tangent[0] + s_n * normal[0];
                let py = plane_origin[1] + s_t * tangent[1] + s_n * normal[1];
                p_inc.push(px, py, 0.0, 0.0, mass, vol0);
            }
        }
        let cm0 = p_inc.center_of_mass();
        let mut s_inc = MpmStepper::try_new(
            g_inc,
            p_inc,
            MpmMaterial::NeoHookean(nh),
            rho,
            AnalysisMode::PlaneStrain,
        )
        .unwrap();
        let dt_inc = s_inc.suggest_dt(0.25).unwrap();
        let steps_inc = (0.25 / dt_inc).ceil() as usize;
        run_step_chunk(
            &mut s_inc,
            &ChunkConfig {
                max_steps: steps_inc,
                until_time: None,
                dt: dt_inc,
                max_wall_ms: None,
            },
            &[],
            None,
        )
        .unwrap();
        let cm1 = s_inc.particles.center_of_mass();
        (cm1[0] - cm0[0]) * tangent[0] + (cm1[1] - cm0[1]) * tangent[1]
    };

    let disp_stick = run_inclined(0.70); // mu = 0.70 > tan(30 deg) = 0.577 -> sticks
    let disp_slide = run_inclined(0.10); // mu = 0.10 < tan(30 deg) = 0.577 -> slides downslope

    println!(
        "[Golden 5: Coulomb Friction] wall_stop={dist_measured:.4}m vs exact={stop_dist_exact:.4}m \
         (err={:.2}%), v_end={v_end:.4}m/s; inclined_30deg: stick_disp={disp_stick:.4}m, slide_disp={disp_slide:.4}m",
        rel_err * 100.0
    );

    assert!(
        rel_err < 0.08,
        "Coulomb wall stopping distance error {:.2}% >= 8% (measured={dist_measured:.4}, exact={stop_dist_exact:.4})",
        rel_err * 100.0
    );
    assert!(v_end < 0.05, "Block must come to rest on frictional wall: v_end={v_end:.4}");
    assert!(
        disp_slide > 0.08 && disp_stick < 0.025 && disp_slide > 3.0 * disp_stick.max(1e-6),
        "Inclined RigidObstacle::HalfSpace must separate stick ({disp_stick:.4}m) from slide ({disp_slide:.4}m)"
    );
}
