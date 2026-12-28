use std::collections::BTreeMap;
use std::sync::Arc;

use control::{
    DomainAdapterRegistry, DomainTransactionSession, ExecutionTier, GenericMutation,
    PortableExecutor, WorkflowNode, WorkflowNodeKind, WorkflowSpec,
};
use kernel::data_plane::LocationTag;
use kits::continuum::AnalysisMode;
use kits::time::{run_step_chunk, ChunkConfig, StopCondition, StopReason, TimeStepper};
use plugin_materials::{DruckerPrager, Elastic};
use plugin_mpm::{
    BackgroundGrid, MpmChunkResultArtifact, MpmDomainAdapter, MpmMaterial, MpmStateArtifact,
    MpmStepChunkOperator, MpmStepper, ParticleCloud, WallBoundary, WallConditions,
    OP_MPM_STEP_CHUNK, SLOT_MPM_RESULT, SLOT_MPM_STATE,
};
use serde_json::json;

/// Test 1: 1D Elastic Bar Vibration in 2D MPM with roller walls and initial sinusoidal velocity.
///
/// Fixed left end (`x = 0`), free right end (`x = L`), roller top/bottom walls, `nu = 0`.
/// Analytical fundamental period: `T_1 = 4 * L / sqrt(E / rho)`.
/// Verifies period accuracy (< 3%) and total mechanical energy conservation (< 2% drift over >= 500 steps)
/// via `kits::time::run_step_chunk`, plus CFL stability check & `StopCondition` guard.
#[test]
fn elastic_bar_1d_vibration_period_and_energy_conservation() {
    let length = 1.0_f64;
    let height = 0.08_f64;
    let dx = 0.02_f64;
    let e_mod = 1.0e4_f64;
    let nu = 0.0_f64;
    let rho = 1.0_f64;
    let v0 = 0.5_f64;

    let c_wave = (e_mod / rho).sqrt();
    let t1_exact = 4.0 * length / c_wave; // 0.04 s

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

    // Initial fundamental mode velocity profile: v_x(x, 0) = v0 * sin(pi * x / (2 * L))
    for i in 0..particles.len() {
        let px = particles.x[i];
        particles.vx[i] = v0 * (std::f64::consts::FRAC_PI_2 * px / length).sin();
        particles.vy[i] = 0.0;
    }

    let elastic = Elastic::try_new(e_mod, nu).unwrap();
    let mut stepper = MpmStepper::try_new(
        grid,
        particles,
        MpmMaterial::Elastic(elastic),
        rho,
        AnalysisMode::PlaneStrain,
    )
    .unwrap();

    let mut bad = stepper.clone();
    bad.grid.gravity[0] = f64::NAN;
    assert!(bad.advance_one(0.1 * stepper.critical_dt()).is_err());
    assert_eq!(bad.step_count(), 0);
    assert_eq!(bad.current_time(), 0.0);
    assert_eq!(bad.particles.x, stepper.particles.x);
    assert_eq!(bad.grid.mass, stepper.grid.mass);

    // CFL violation check: dt > cfl_limit * dt_crit must fail cleanly
    let bad_cfg = ChunkConfig {
        max_steps: 5,
        until_time: None,
        dt: stepper.critical_dt() * 1.5,
        max_wall_ms: None,
    };
    assert!(run_step_chunk(&mut stepper, &bad_cfg, &[], None).is_err());

    let e0 = stepper.total_energy();
    assert!(e0 > 0.0);

    // Run 1,200 explicit steps (t = 0.048 s > T_1 = 0.040 s) via run_step_chunk
    let dt = 4.0e-5_f64; // CFL ~ 0.2
    let cfg = ChunkConfig {
        max_steps: 1_200,
        until_time: None,
        dt,
        max_wall_ms: None,
    };
    let guards = [StopCondition::EnergyBlowup { ratio_limit: 5.0 }];

    // Track mean x-velocity per step to measure exact zero-crossings for T_1
    let mut mean_vx_hist = Vec::with_capacity(1_201);
    let mut time_hist = Vec::with_capacity(1_201);
    let mean_vx = |p: &ParticleCloud| -> f64 { p.vx.iter().sum::<f64>() / (p.len() as f64) };
    mean_vx_hist.push(mean_vx(&stepper.particles));
    time_hist.push(0.0);

    // Run first 500 steps in a single chunk and check energy conservation over 500 steps
    let out1 = run_step_chunk(
        &mut stepper,
        &ChunkConfig {
            max_steps: 500,
            ..cfg.clone()
        },
        &guards,
        None,
    )
    .unwrap();
    assert_eq!(out1.steps_executed, 500);
    assert_eq!(out1.stop_reason, StopReason::MaxStepsReached);

    let max_drift_500 = out1
        .summaries
        .iter()
        .map(|s| (s.total_energy.unwrap() - e0).abs() / e0)
        .fold(0.0_f64, f64::max);
    println!(
        "MPM 1D bar: energy drift over 500 steps = {:.4}%",
        max_drift_500 * 100.0
    );
    assert!(
        max_drift_500 < 0.02,
        "1D bar total energy drift over 500 steps = {:.4}% (must be < 2%)",
        max_drift_500 * 100.0
    );

    // Re-run a clean stepper recording mean_vx at every step across 1,200 steps for period extraction
    let mut grid2 =
        BackgroundGrid::for_physical_domain(1.2, height, dx, walls, [0.0, 0.0]).unwrap();
    grid2.clear();
    let mut particles2 = ParticleCloud::new();
    particles2
        .add_rectangle(0.0, 0.0, length, height, dx, 2, rho, [0.0, 0.0])
        .unwrap();
    for i in 0..particles2.len() {
        particles2.vx[i] = v0 * (std::f64::consts::FRAC_PI_2 * particles2.x[i] / length).sin();
    }
    let mut stepper2 = MpmStepper::try_new(
        grid2,
        particles2,
        MpmMaterial::Elastic(elastic),
        rho,
        AnalysisMode::PlaneStrain,
    )
    .unwrap();

    for _ in 0..1_200 {
        let out = run_step_chunk(
            &mut stepper2,
            &ChunkConfig {
                max_steps: 1,
                until_time: None,
                dt,
                max_wall_ms: None,
            },
            &guards,
            None,
        )
        .unwrap();
        assert_eq!(out.stop_reason, StopReason::MaxStepsReached);
        mean_vx_hist.push(mean_vx(&stepper2.particles));
        time_hist.push(stepper2.current_time());
    }

    // Linearly interpolate zero crossings of mean_vx(t) ~ cos(2*pi*t / T_1):
    // Crossing 0 at T_1 / 4 (positive -> negative), crossing 1 at 3 * T_1 / 4 (negative -> positive).
    let mut crossings = Vec::new();
    for k in 0..(mean_vx_hist.len() - 1) {
        let v_a = mean_vx_hist[k];
        let v_b = mean_vx_hist[k + 1];
        if (v_a > 0.0 && v_b <= 0.0) || (v_a < 0.0 && v_b >= 0.0) {
            let frac = v_a / (v_a - v_b);
            crossings.push(time_hist[k] + frac * (time_hist[k + 1] - time_hist[k]));
        }
    }
    assert!(
        crossings.len() >= 2,
        "Expected at least 2 zero-crossings in 1.2 periods, found {}",
        crossings.len()
    );
    let t1_measured = 2.0 * (crossings[1] - crossings[0]);
    let rel_err = (t1_measured - t1_exact).abs() / t1_exact;
    println!(
        "MPM 1D bar: T1_measured={t1_measured:.6}s vs T1_exact={t1_exact:.6}s (err={:.3}%)",
        rel_err * 100.0
    );
    assert!(
        rel_err < 0.03,
        "1D bar period mismatch: measured={t1_measured:.6}s vs exact={t1_exact:.6}s (err={:.2}%)",
        rel_err * 100.0
    );
}

/// Test 2: 2D Symmetric Elastic Disk Impact.
///
/// Two identical disks collide head-on and rebound symmetrically in free space.
/// Verifies linear momentum conservation (< 1e-12), mirror symmetry (< 1e-11),
/// physical elastic rebound, and zero NaN/blowup.
#[test]
fn elastic_disk_impact_2d_momentum_symmetry_and_rebound() {
    let dx = 0.02_f64;
    let radius = 0.14_f64;
    let e_mod = 1.0e4_f64;
    let nu = 0.25_f64;
    let rho = 1.0_f64;
    let v_init = 2.5_f64;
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
        .add_disk(x_mid - 0.16, y_mid, radius, dx, 2, rho, [v_init, 0.0])
        .unwrap();
    let n2 = particles
        .add_disk(x_mid + 0.16, y_mid, radius, dx, 2, rho, [-v_init, 0.0])
        .unwrap();
    assert_eq!(n1, n2);

    let elastic = Elastic::try_new(e_mod, nu).unwrap();
    let mut stepper = MpmStepper::try_new(
        grid,
        particles,
        MpmMaterial::Elastic(elastic),
        rho,
        AnalysisMode::PlaneStrain,
    )
    .unwrap();

    let p0 = stepper.particles.linear_momentum();
    assert!(p0[0].abs() < 1e-14);
    assert!(p0[1].abs() < 1e-14);

    let dt = 3.0e-5_f64;
    let mut peak_strain_energy = 0.0_f64;

    for _chunk in 0..8 {
        let out = run_step_chunk(
            &mut stepper,
            &ChunkConfig {
                max_steps: 100,
                until_time: None,
                dt,
                max_wall_ms: None,
            },
            &[StopCondition::EnergyBlowup { ratio_limit: 5.0 }],
            None,
        )
        .unwrap();
        assert_eq!(out.stop_reason, StopReason::MaxStepsReached);

        let p = stepper.particles.linear_momentum();
        assert!(
            p[0].abs() < 1e-12 && p[1].abs() < 1e-12,
            "Momentum drift exceeded 1e-12: px={:.3e}, py={:.3e}",
            p[0],
            p[1]
        );
        peak_strain_energy = peak_strain_energy.max(stepper.particles.elastic_strain_energy());
    }

    // Verify mirror symmetry and physical rebound of disk centers of mass
    let disk_cm = |p: &ParticleCloud, range: std::ops::Range<usize>| -> ([f64; 2], [f64; 2]) {
        let mut m = 0.0;
        let mut x = 0.0;
        let mut y = 0.0;
        let mut vx = 0.0;
        let mut vy = 0.0;
        for i in range {
            m += p.mass[i];
            x += p.mass[i] * p.x[i];
            y += p.mass[i] * p.y[i];
            vx += p.mass[i] * p.vx[i];
            vy += p.mass[i] * p.vy[i];
        }
        ([x / m, y / m], [vx / m, vy / m])
    };

    let (cm1, v1) = disk_cm(&stepper.particles, 0..n1);
    let (cm2, v2) = disk_cm(&stepper.particles, n1..(n1 + n2));
    let p_final = stepper.particles.linear_momentum();
    println!(
        "MPM 2D disk impact: |px|={:.2e}, |py|={:.2e}, sym_x={:.2e}, v1_x={:.3}, v2_x={:.3}",
        p_final[0].abs(),
        p_final[1].abs(),
        ((cm1[0] + cm2[0]) - 2.0 * x_mid).abs(),
        v1[0],
        v2[0]
    );

    assert!(
        ((cm1[0] + cm2[0]) - 2.0 * x_mid).abs() < 1e-11,
        "Horizontal symmetry violated: cm1_x={}, cm2_x={}",
        cm1[0],
        cm2[0]
    );
    assert!(
        (cm1[1] - y_mid).abs() < 1e-11 && (cm2[1] - y_mid).abs() < 1e-11,
        "Vertical symmetry violated: cm1_y={}, cm2_y={}",
        cm1[1],
        cm2[1]
    );
    assert!(
        (v1[0] + v2[0]).abs() < 1e-11 && v1[1].abs() < 1e-11 && v2[1].abs() < 1e-11,
        "Velocity symmetry violated: v1={v1:?}, v2={v2:?}"
    );
    assert!(
        peak_strain_energy > 1e-2,
        "Disks should compress and store elastic energy during impact (peak={peak_strain_energy})"
    );
    assert!(
        v1[0] < -0.5 && v2[0] > 0.5,
        "Disks should rebound cleanly after impact: v1_x={}, v2_x={}",
        v1[0],
        v2[0]
    );
}

/// Test 3: 2D Drucker-Prager Granular Column Collapse reusing `plugin_materials::DruckerPrager`
/// via SoA `ConstitutiveModel::evaluate_batch`.
///
/// Verifies gravity-driven plastic slumping, bounded runout, monotonic plastic strain `kappa > 0`,
/// and `LocationTag("Particle")` `FieldBuffer` export.
#[test]
fn drucker_prager_granular_column_collapse_plastic_slumping() {
    let dx = 0.02_f64;
    let col_w = 0.20_f64;
    let col_h = 0.20_f64;
    let dom_x = 0.80_f64;
    let dom_y = 0.30_f64;
    let rho = 2000.0_f64;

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
        .add_rectangle(0.0, 0.0, col_w, col_h, dx, 2, rho, [0.0, 0.0])
        .unwrap();

    // Cohesionless-like granular soil: E = 1 MPa, nu = 0.3, c = 20 Pa, phi = 25 deg, psi = 0 deg
    let dp = DruckerPrager::try_new(1.0e6, 0.3, 20.0, 25.0, 0.0, 0.0).unwrap();
    let mut stepper = MpmStepper::try_new(
        grid,
        particles,
        MpmMaterial::DruckerPrager(dp),
        rho,
        AnalysisMode::PlaneStrain,
    )
    .unwrap();

    let cm0 = stepper.particles.center_of_mass();
    let x_max0 = stepper
        .particles
        .x
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    let dt = 2.0e-4_f64;
    let mut mean_kappas = Vec::new();
    let mut max_kappas = Vec::new();

    for _stage in 0..4 {
        let out = run_step_chunk(
            &mut stepper,
            &ChunkConfig {
                max_steps: 300,
                until_time: None,
                dt,
                max_wall_ms: None,
            },
            &[],
            None,
        )
        .unwrap();
        assert_eq!(out.steps_executed, 300);
        assert_eq!(out.stop_reason, StopReason::MaxStepsReached);

        let kappa = stepper
            .particles
            .drucker_prager_kappa()
            .expect("DruckerPrager SoA kappa state must exist");
        let mean_k = kappa.iter().sum::<f64>() / (kappa.len() as f64);
        let max_k = kappa.iter().copied().fold(0.0_f64, f64::max);
        assert!(mean_k.is_finite() && max_k.is_finite());
        mean_kappas.push(mean_k);
        max_kappas.push(max_k);
    }

    // 1. Monotonic plastic strain growth with strictly positive yielding
    for w in mean_kappas.windows(2) {
        assert!(
            w[1] >= w[0],
            "Mean plastic strain kappa should increase monotonically: {mean_kappas:?}"
        );
    }
    assert!(
        *mean_kappas.last().unwrap() > 1e-3 && *max_kappas.last().unwrap() > 1e-2,
        "Expected substantial Drucker-Prager plastic yielding: mean={mean_kappas:?}, max={max_kappas:?}"
    );

    // 2. Gravity-driven slumping & bounded runout
    let cm_final = stepper.particles.center_of_mass();
    let x_max_final = stepper
        .particles
        .x
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let y_min_final = stepper
        .particles
        .y
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    println!(
        "MPM 2D Drucker-Prager collapse: cm_y {:.4}->{:.4}, x_max {:.4}->{:.4}, mean_kappa={:.4}, max_kappa={:.4}",
        cm0[1],
        cm_final[1],
        x_max0,
        x_max_final,
        mean_kappas.last().unwrap(),
        max_kappas.last().unwrap()
    );

    assert!(
        cm_final[1] < cm0[1] - 0.01,
        "Column center of mass should drop under gravity: y0={}, y_final={}",
        cm0[1],
        cm_final[1]
    );
    assert!(
        x_max_final > x_max0 + 0.04,
        "Granular column should slump laterally: x_max0={x_max0}, x_max_final={x_max_final}"
    );
    assert!(
        x_max_final < dom_x && y_min_final >= -dx,
        "Runout must stay bounded inside domain: x_max={x_max_final}, y_min={y_min_final}"
    );

    // 3. Particle FieldBuffer zero-copy export with LocationTag("Particle")
    let buffers = stepper.particles.to_field_buffers().unwrap();
    assert_eq!(buffers["position"].meta().location, LocationTag::new("Particle"));
    assert_eq!(buffers["stress"].meta().shape, vec![stepper.particles.len(), 6]);
    assert_eq!(buffers["kappa"].meta().shape, vec![stepper.particles.len()]);
}

/// Test 4: Microkernel control-plane integration (`MpmDomainAdapter` mutating gravity & material
/// in `StateBag`, plus `mpm.step_chunk` running through `PortableExecutor`).
#[test]
fn mpm_domain_adapter_and_portable_executor_integration() {
    let dx = 0.05_f64;
    let walls = WallConditions {
        left: WallBoundary::Slip,
        right: WallBoundary::Slip,
        bottom: WallBoundary::Sticky,
        top: WallBoundary::Free,
        pad: 2,
    };
    let grid = BackgroundGrid::for_physical_domain(0.4, 0.4, dx, walls, [0.0, 0.0]).unwrap();
    let mut particles = ParticleCloud::new();
    particles
        .add_rectangle(0.10, 0.15, 0.30, 0.30, dx, 2, 1000.0, [0.0, 0.0])
        .unwrap();

    let elastic = Elastic::try_new(1.0e5, 0.25).unwrap();
    let stepper = MpmStepper::try_new(
        grid,
        particles,
        MpmMaterial::Elastic(elastic),
        1000.0,
        AnalysisMode::PlaneStrain,
    )
    .unwrap();
    let initial_bag = MpmStateArtifact::from_stepper(&stepper).into_state_bag();
    let orig_particles_ptr = Arc::as_ptr(
        &initial_bag
            .get::<MpmStateArtifact>(SLOT_MPM_STATE)
            .unwrap()
            .particles,
    );

    // Register MpmDomainAdapter in DomainAdapterRegistry and run transactional mutations
    let mut adapter_reg = DomainAdapterRegistry::with_defaults();
    adapter_reg.register(Arc::new(MpmDomainAdapter::new())).unwrap();
    let adapter = Arc::clone(adapter_reg.get("mpm").unwrap());

    let mut tx = DomainTransactionSession::new(adapter, initial_bag);
    let root_id = tx.current_snapshot_id();
    let cat = tx.catalog().unwrap();
    assert_eq!(cat.domain_id, "mpm");
    assert_eq!(cat.summary["gravity"], json!([0.0, 0.0]));

    // Mutate gravity and Young's modulus transactionally
    let grav_mut = GenericMutation::new("set_gravity", None, json!({ "gravity": [0.0, -9.81] }));
    let preview = tx.preview_mutation(&grav_mut).unwrap();
    assert!(preview.valid);
    let (snap1, diff1) = tx.apply_mutation(&grav_mut, "enable_gravity").unwrap();
    assert_eq!(diff1.domain_id, "mpm");

    let mat_mut = GenericMutation::new(
        "update_material_param",
        None,
        json!({ "param": "E", "value": 2.0e5 }),
    );
    let (snap2, _) = tx.apply_mutation(&mat_mut, "stiffen_material").unwrap();

    // Structural zero-copy sharing of ParticleCloud across parameter-only mutations!
    let mutated_art = tx
        .current_state()
        .get::<MpmStateArtifact>(SLOT_MPM_STATE)
        .unwrap();
    assert_eq!(Arc::as_ptr(&mutated_art.particles), orig_particles_ptr);
    assert_eq!(mutated_art.grid.gravity, [0.0, -9.81]);

    // Diff root vs snap2
    let state_diff = tx.diff_snapshots(root_id, snap2).unwrap();
    assert_eq!(state_diff.domain_id, "mpm");
    assert_eq!(state_diff.entries.len(), 2);
    assert!((state_diff.metrics["delta.gravity_y"] - (-9.81)).abs() < 1e-12);

    // Execute mutated state through PortableExecutor using `mpm.step_chunk` OpInvocation!
    let seed_state = Arc::new(mutated_art.clone());
    let mut executor = PortableExecutor::new();
    executor
        .register_operator(Arc::new(MpmStepChunkOperator::with_initial_state(
            seed_state,
        )))
        .unwrap();

    let mut spec = WorkflowSpec::new("mpm_gravity_drop", ExecutionTier::Portable);
    spec.push_node(WorkflowNode::new(
        "step_chunk_1",
        WorkflowNodeKind::OpInvocation {
            op_id: OP_MPM_STEP_CHUNK.to_string(),
            inputs: BTreeMap::new(),
            params: json!({
                "max_steps": 150,
                "dt": 5.0e-4,
                "guards": [
                    { "type": "max_value_exceeds", "field": "velocity", "threshold": 50.0 }
                ]
            }),
            outputs: BTreeMap::new(),
        },
    ));

    let report = executor.execute(&spec, None, None).unwrap();
    assert_eq!(report.executed_nodes, vec!["step_chunk_1".to_string()]);
    assert_eq!(report.op_outputs["step_chunk_1"]["steps_executed"], json!(150));

    let res_art = report
        .state_bag
        .get::<MpmChunkResultArtifact>(SLOT_MPM_RESULT)
        .expect("SLOT_MPM_RESULT must be populated in workflow StateBag");
    assert_eq!(res_art.outcome.steps_executed, 150);
    assert_eq!(
        res_art.fields["position"].meta().location,
        LocationTag::new("Particle")
    );

    let after_art = report
        .state_bag
        .get::<MpmStateArtifact>(SLOT_MPM_STATE)
        .unwrap();
    let cm_before = mutated_art.particles.center_of_mass();
    let cm_after = after_art.particles.center_of_mass();
    assert!(
        cm_after[1] < cm_before[1] - 0.01,
        "Particles must fall under mutated gravity via PortableExecutor: before={}, after={}",
        cm_before[1],
        cm_after[1]
    );

    // Rollback to snap1 verifies immutable snapshot history
    tx.rollback(snap1).unwrap();
    assert_eq!(tx.current_snapshot_id(), snap1);
}
