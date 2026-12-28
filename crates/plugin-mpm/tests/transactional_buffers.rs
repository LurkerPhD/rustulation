//! Check both numerical equivalence and storage reuse across accepted and rejected APIC trials.
use kits::continuum::AnalysisMode;
use kits::time::TimeStepper;
use plugin_materials::{DruckerPrager, Elastic};
use plugin_mpm::{
    apic_step, ApicStepScratch, BackgroundGrid, MpmMaterial, MpmStepper, ParticleCloud,
    WallConditions,
};

fn stepper(material: MpmMaterial) -> MpmStepper {
    let grid =
        BackgroundGrid::for_physical_domain(1.0, 1.0, 0.1, WallConditions::all_free(), [0., -1.])
            .unwrap();
    let mut cloud = ParticleCloud::new();
    cloud
        .add_rectangle(0.2, 0.3, 0.8, 0.7, 0.1, 2, 1.0, [1., 0.])
        .unwrap();
    for i in 0..cloud.len() {
        cloud.vy[i] = 0.05 * cloud.x[i];
    }
    MpmStepper::try_new(grid, cloud, material, 1.0, AnalysisMode::PlaneStrain).unwrap()
}

fn addresses(s: &MpmStepper) -> [usize; 5] {
    [
        s.grid.mass.as_ptr() as usize,
        s.particles.x.as_ptr() as usize,
        s.particles.f_def.as_ptr() as usize,
        s.particles.mat_state.as_ptr() as usize,
        s.particles.stress.as_ptr() as usize,
    ]
}

#[test]
fn two_buffers_match_in_place_constitutive_history() {
    let mut s = stepper(MpmMaterial::DruckerPrager(
        DruckerPrager::try_new(1.0e6, 0.3, 20., 25., 0., 0.).unwrap(),
    ));
    let mut grid = s.grid.clone();
    let mut cloud = s.particles.clone();
    let mut scratch = ApicStepScratch::default();
    let mut slots = [addresses(&s), [0; 5]];
    let dt = 0.2 * s.critical_dt();
    for i in 1..=12 {
        if i == 5 {
            s.grid.gravity = [0.3, 0.1];
            grid.gravity = s.grid.gravity;
        }
        apic_step(
            &mut grid,
            &mut cloud,
            s.material.as_constitutive(),
            s.mode,
            dt,
            &mut scratch,
        )
        .unwrap();
        s.advance_one(dt).unwrap();
        assert_eq!(s.grid, grid);
        assert_eq!(s.particles, cloud);
        if i == 1 {
            slots[1] = addresses(&s);
            assert!(slots[0].iter().zip(&slots[1]).all(|(a, b)| a != b));
        }
        assert_eq!(addresses(&s), slots[i % 2]);
    }
}

#[test]
fn escaped_particle_aborts_before_commit_and_retry_matches_clean_run() {
    let mut s =
        stepper(MpmMaterial::Elastic(Elastic::try_new(1000., 0.2).unwrap())).with_cfl_check(false);
    let dt = 0.2 * s.critical_dt();
    s.advance_one(dt).unwrap();
    let mut clean = s.clone();
    let old = addresses(&s);
    assert!(s
        .advance_one(0.45)
        .unwrap_err()
        .message
        .contains("advection"));
    assert_eq!(s.current_time(), clean.current_time());
    assert_eq!(s.step_count(), clean.step_count());
    assert_eq!(addresses(&s), old);
    assert_eq!(s.grid, clean.grid);
    assert_eq!(s.particles, clean.particles);
    clean.advance_one(dt).unwrap();
    s.advance_one(dt).unwrap();
    assert_eq!(s.grid, clean.grid);
    assert_eq!(s.particles, clean.particles);
}

#[test]
fn invalid_public_buffers_and_limits_return_errors_without_panicking() {
    let mut s = stepper(MpmMaterial::Elastic(Elastic::try_new(1000., 0.2).unwrap()));
    let dt = 0.2 * s.critical_dt();
    s.cfl_limit = f64::NAN;
    assert!(s.advance_one(dt).is_err());
    s.cfl_limit = 0.9;
    s.grid.vx.pop();
    assert!(s.advance_one(dt).is_err());
    s.grid.vx.push(0.);
    s.particles.vy.pop();
    assert!(s.advance_one(dt).is_err());
    assert_eq!(s.step_count(), 0);
    assert!(BackgroundGrid::try_new(
        usize::MAX,
        5,
        1.,
        [0.; 2],
        WallConditions::all_free(),
        [0.; 2]
    )
    .is_err());
}
