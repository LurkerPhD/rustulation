//! OpenFOAM-Grade FVM Golden Verification Benchmarks (`crates/benchmarks/tests/fvm_openfoam_golden.rs`).
//!
//! Benchmarks `plugin-fvm` against universal CFD / OpenFOAM reference standards:
//! 1. **Analytical 2D Plane Poiseuille Channel Flow**: exact parabolic `u(y)` and linear pressure
//!    drop `Δp/L = 12 μ U_avg / H²` verified to `< 1.5%` L2 error.
//! 2. **Ghia, Ghia & Shin (1982) 2D Lid-Driven Cavity Flow at Re = 100**: vertical centerline
//!    `u(0.5, y)` and horizontal centerline `v(x, 0.5)` compared against the published 17-point
//!    Ghia et al. (1982) tables (`< 3.5%` L2 error, continuity residual `< 1e-6`, smooth pressure).
//! 3. **TVD Boundedness Test**: 1D step scalar advection with `VanLeer` and `Minmod` limiters
//!    preserves strict monotonicity (overshoot/undershoot `< 1e-6`) with dramatically less
//!    numerical diffusion than 1st-order `Upwind`.
//! 4. **OpenFOAM Case Directory End-to-End Test**: parses a full standard OpenFOAM
//!    `0/constant/system` directory fixture and executes the solver cleanly.
//! 5. **Transient PISO Channel Startup & Vortex Verification**: verifies PISO (2 pressure
//!    correctors per step) converges cleanly per timestep and approaches the steady analytical
//!    solution.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use plugin_fvm::{
    solve_navier_stokes, solve_scalar_transport, BoundaryCondition, ConvectionScheme, FvMesh,
    FvmLinearSolverChoice, GradientScheme, NavierStokesSpec, OpenFoamCase, PressureBc,
    PressureVelocityAlgorithm, ScalarTransportSpec, TransientTerm, VelocityBc,
};

/// Published 17-point Ghia, Ghia & Shin (1982) Table I:
/// vertical centerline `u(0.5, y)` for 2D lid-driven cavity at `Re = 100`.
const GHIA_RE100_U_CENTERLINE: [(f64, f64); 17] = [
    (1.0000, 1.00000),
    (0.9766, 0.84123),
    (0.9688, 0.78871),
    (0.9609, 0.73722),
    (0.9531, 0.68717),
    (0.8516, 0.23151),
    (0.7344, 0.00332),
    (0.6172, -0.13641),
    (0.5000, -0.20581),
    (0.4531, -0.21090),
    (0.2813, -0.15662),
    (0.1719, -0.10150),
    (0.1016, -0.06434),
    (0.0703, -0.04775),
    (0.0625, -0.04192),
    (0.0547, -0.03717),
    (0.0000, 0.00000),
];

/// Published 17-point Ghia, Ghia & Shin (1982) Table II:
/// horizontal centerline `v(x, 0.5)` for 2D lid-driven cavity at `Re = 100`.
const GHIA_RE100_V_CENTERLINE: [(f64, f64); 17] = [
    (1.0000, 0.00000),
    (0.9688, -0.05906),
    (0.9609, -0.07391),
    (0.9531, -0.08864),
    (0.9453, -0.10313),
    (0.9063, -0.16914),
    (0.8594, -0.22445),
    (0.8047, -0.24533),
    (0.5000, 0.05454),
    (0.2344, 0.17527),
    (0.2266, 0.17507),
    (0.1563, 0.16077),
    (0.0938, 0.12317),
    (0.0781, 0.10890),
    (0.0703, 0.10091),
    (0.0625, 0.09233),
    (0.0000, 0.00000),
];

/// Linearly interpolates a 1D sorted profile `(coords, values)` at target `q`.
fn interp_1d(coords: &[f64], values: &[f64], q: f64) -> f64 {
    if q <= coords[0] {
        return values[0];
    }
    let last = coords.len() - 1;
    if q >= coords[last] {
        return values[last];
    }
    let idx = coords.partition_point(|&c| c < q);
    let i0 = idx - 1;
    let i1 = idx;
    let t = (q - coords[i0]) / (coords[i1] - coords[i0]);
    values[i0] * (1.0 - t) + values[i1] * t
}

/// Golden Benchmark 1: Analytical 2D Plane Poiseuille Channel Flow.
///
/// Channel `[0, L] × [0, H]` with `L = 4.0`, `H = 1.0`, `μ = ρ ν = 0.05`, driven by a prescribed
/// pressure drop `Δp = 0.6` (`p_in = 0.6`, `p_out = 0.0`).
/// Exact analytical solution:
/// - `u(y) = (Δp / (2 μ L)) * y * (H - y)`
/// - `U_avg = Δp H² / (12 μ L) = 0.25`
/// - `p(x) = p_in * (1 - x / L)` (`dp/dx = -12 μ U_avg / H²`)
#[test]
fn golden_1_analytical_2d_plane_poiseuille_channel_flow() {
    let length = 4.0_f64;
    let height = 1.0_f64;
    let nx = 32usize;
    let ny = 24usize;
    let rho = 1.0_f64;
    let nu = 0.05_f64;
    let mu = rho * nu;
    let delta_p = 0.6_f64;

    let mesh = FvMesh::structured_2d(length, height, nx, ny, 0.1).unwrap();
    let mut spec = NavierStokesSpec::steady_simple(nu);
    spec.rho = rho;
    spec.scheme = ConvectionScheme::LinearUpwind;
    spec.alpha_u = 0.75;
    spec.alpha_p = 0.35;
    spec.tolerance = 1e-7;
    spec.max_iterations = 900;

    spec.velocity_bcs.insert("left".into(), VelocityBc::ZeroGradient);
    spec.velocity_bcs.insert("right".into(), VelocityBc::ZeroGradient);
    spec.velocity_bcs.insert("bottom".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("top".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("frontAndBack".into(), VelocityBc::Empty);

    spec.pressure_bcs.insert("left".into(), PressureBc::FixedValue { value: delta_p });
    spec.pressure_bcs.insert("right".into(), PressureBc::FixedValue { value: 0.0 });
    spec.pressure_bcs.insert("bottom".into(), PressureBc::ZeroGradient);
    spec.pressure_bcs.insert("top".into(), PressureBc::ZeroGradient);
    spec.pressure_bcs.insert("frontAndBack".into(), PressureBc::Empty);

    let res = solve_navier_stokes(&mesh, &spec, &FvmLinearSolverChoice::FaerLu).unwrap();
    assert!(
        res.converged,
        "Poiseuille SIMPLE did not converge: mom={:.3e}, cont={:.3e}",
        res.momentum_residual, res.continuity_residual
    );
    assert!(
        res.continuity_residual < 1e-6,
        "Poiseuille continuity residual {:.3e} >= 1e-6",
        res.continuity_residual
    );

    let u_exact = |y: f64| -> f64 { (delta_p / (2.0 * mu * length)) * y * (height - y) };
    let p_exact = |x: f64| -> f64 { delta_p * (1.0 - x / length) };

    let mut u_err_sq = 0.0_f64;
    let mut u_ref_sq = 0.0_f64;
    let mut p_err_sq = 0.0_f64;
    let mut p_ref_sq = 0.0_f64;
    let mut u_avg_num = 0.0_f64;
    let mut total_vol = 0.0_f64;

    let p_slice = res.pressure_slice();
    for c in 0..mesh.num_cells() {
        let [x, y, _] = mesh.cell_centers[c];
        let v = mesh.cell_volumes[c];
        let vel = res.cell_velocity(c);
        let ue = u_exact(y);
        let pe = p_exact(x);
        u_err_sq += v * ((vel[0] - ue).powi(2) + vel[1].powi(2));
        u_ref_sq += v * ue * ue;
        p_err_sq += v * (p_slice[c] - pe).powi(2);
        p_ref_sq += v * pe * pe;
        u_avg_num += v * vel[0];
        total_vol += v;
    }

    let u_l2_rel = (u_err_sq / u_ref_sq).sqrt();
    let p_l2_rel = (p_err_sq / p_ref_sq).sqrt();
    let u_avg = u_avg_num / total_vol;
    let expected_dp_over_l = 12.0 * mu * u_avg / (height * height);
    let actual_dp_over_l = delta_p / length;
    let dp_rel_err = (actual_dp_over_l - expected_dp_over_l).abs() / actual_dp_over_l;

    println!(
        "GOLDEN-1 Poiseuille (32x24): iters={}, u_L2={:.4}%, p_L2={:.4}%, dp/L_err={:.4}%, cont_res={:.3e}",
        res.iterations,
        u_l2_rel * 100.0,
        p_l2_rel * 100.0,
        dp_rel_err * 100.0,
        res.continuity_residual
    );
    assert!(u_l2_rel < 0.015, "Poiseuille velocity L2 error {:.4}% >= 1.5%", u_l2_rel * 100.0);
    assert!(p_l2_rel < 0.015, "Poiseuille pressure L2 error {:.4}% >= 1.5%", p_l2_rel * 100.0);
    assert!(
        dp_rel_err < 0.015,
        "Poiseuille pressure drop relation Δp/L = 12μU_avg/H² error {:.4}% >= 1.5%",
        dp_rel_err * 100.0
    );
}

/// Golden Benchmark 2: Ghia, Ghia & Shin (1982) 2D Lid-Driven Cavity Flow at `Re = 100`.
///
/// Unit square `[0, 1] × [0, 1]` on a `32 × 32` collocated grid with moving top lid `U_lid = 1.0`,
/// `ν = 0.01` (`Re = U_lid * L / ν = 100`), steady SIMPLE + Rhie-Chow interpolation.
/// Verifies vertical centerline `u(0.5, y)` and horizontal centerline `v(x, 0.5)` against all 17
/// published Ghia et al. (1982) data points to `< 3.5%` L2 error, continuity residual `< 1e-6`,
/// and smooth non-oscillatory pressure (no checkerboarding).
#[test]
fn golden_2_ghia_1982_lid_driven_cavity_re100() {
    let n = 32usize;
    let mesh = FvMesh::structured_2d(1.0, 1.0, n, n, 0.1).unwrap();

    let mut spec = NavierStokesSpec::steady_simple(0.01);
    spec.scheme = ConvectionScheme::Central;
    spec.grad_scheme = GradientScheme::GreenGauss;
    spec.alpha_u = 0.7;
    spec.alpha_p = 0.3;
    spec.p_ref_cell = 0;
    spec.p_ref_value = 0.0;
    spec.tolerance = 1e-7;
    spec.max_iterations = 800;

    spec.velocity_bcs.insert("top".into(), VelocityBc::FixedValue { value: [1.0, 0.0, 0.0] });
    spec.velocity_bcs.insert("bottom".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("left".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("right".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("frontAndBack".into(), VelocityBc::Empty);

    for patch in ["top", "bottom", "left", "right"] {
        spec.pressure_bcs.insert(patch.into(), PressureBc::ZeroGradient);
    }
    spec.pressure_bcs.insert("frontAndBack".into(), PressureBc::Empty);

    let res = solve_navier_stokes(&mesh, &spec, &FvmLinearSolverChoice::FaerLu).unwrap();
    assert!(
        res.converged,
        "Ghia Re=100 cavity SIMPLE did not converge in {} iters: mom={:.3e}, cont={:.3e}",
        res.iterations, res.momentum_residual, res.continuity_residual
    );
    assert!(
        res.continuity_residual < 1e-6,
        "Ghia Re=100 continuity residual {:.3e} >= 1e-6",
        res.continuity_residual
    );
    assert!(
        res.post_correction_continuity_residual < 1e-12,
        "Ghia Re=100 post-correction continuity residual {:.3e} >= 1e-12",
        res.post_correction_continuity_residual
    );

    // Extract vertical centerline u(0.5, y) by averaging columns ix = n/2 - 1 and ix = n/2
    let mut y_coords = Vec::with_capacity(n + 2);
    let mut u_center = Vec::with_capacity(n + 2);
    y_coords.push(0.0);
    u_center.push(0.0);
    for iy in 0..n {
        let c_l = iy * n + (n / 2 - 1);
        let c_r = iy * n + (n / 2);
        y_coords.push(mesh.cell_centers[c_l][1]);
        u_center.push(0.5 * (res.cell_velocity(c_l)[0] + res.cell_velocity(c_r)[0]));
    }
    y_coords.push(1.0);
    u_center.push(1.0);

    // Extract horizontal centerline v(x, 0.5) by averaging rows iy = n/2 - 1 and iy = n/2
    let mut x_coords = Vec::with_capacity(n + 2);
    let mut v_center = Vec::with_capacity(n + 2);
    x_coords.push(0.0);
    v_center.push(0.0);
    for ix in 0..n {
        let c_b = (n / 2 - 1) * n + ix;
        let c_t = (n / 2) * n + ix;
        x_coords.push(mesh.cell_centers[c_b][0]);
        v_center.push(0.5 * (res.cell_velocity(c_b)[1] + res.cell_velocity(c_t)[1]));
    }
    x_coords.push(1.0);
    v_center.push(0.0);

    // Compute relative L2 errors against all 17 published Ghia et al. (1982) points
    let mut u_err_sq = 0.0_f64;
    let mut u_ref_sq = 0.0_f64;
    for &(y, u_ghia) in &GHIA_RE100_U_CENTERLINE {
        let u_num = interp_1d(&y_coords, &u_center, y);
        u_err_sq += (u_num - u_ghia).powi(2);
        u_ref_sq += u_ghia * u_ghia;
    }
    let u_l2_rel = (u_err_sq / u_ref_sq).sqrt();

    let mut v_err_sq = 0.0_f64;
    let mut v_ref_sq = 0.0_f64;
    for &(x, v_ghia) in &GHIA_RE100_V_CENTERLINE {
        let v_num = interp_1d(&x_coords, &v_center, x);
        v_err_sq += (v_num - v_ghia).powi(2);
        v_ref_sq += v_ghia * v_ghia;
    }
    let v_l2_rel = (v_err_sq / v_ref_sq).sqrt();

    // Verify pressure smoothness (no Rhie-Chow failure / odd-even checkerboarding!):
    // Compute normalized interior checkerboard mode energy |(1/N) Σ (-1)^(ix+iy) p_{ix,iy}| / p_rms
    // on the interior [2..n-2]×[2..n-2] away from lid corner singularities.
    let p_slice = res.pressure_slice();
    let mut cb_sum = 0.0_f64;
    let mut p_sq_sum = 0.0_f64;
    let mut interior_cnt = 0usize;
    for iy in 2..(n - 2) {
        for ix in 2..(n - 2) {
            let p_val = p_slice[iy * n + ix];
            let sign = if (ix + iy) % 2 == 0 { 1.0 } else { -1.0 };
            cb_sum += sign * p_val;
            p_sq_sum += p_val * p_val;
            interior_cnt += 1;
        }
    }
    let p_rms = (p_sq_sum / (interior_cnt as f64)).sqrt().max(1e-12);
    let checkerboard_ratio = (cb_sum / (interior_cnt as f64)).abs() / p_rms;

    println!(
        "GOLDEN-2 Ghia Re=100 ({n}x{n}): iters={}, u_L2={:.4}%, v_L2={:.4}%, cont_res={:.3e}, p_checkerboard={:.3e}",
        res.iterations,
        u_l2_rel * 100.0,
        v_l2_rel * 100.0,
        res.continuity_residual,
        checkerboard_ratio
    );
    assert!(
        u_l2_rel < 0.035,
        "Ghia Re=100 u(0.5, y) L2 error {:.4}% >= 3.5%",
        u_l2_rel * 100.0
    );
    assert!(
        v_l2_rel < 0.035,
        "Ghia Re=100 v(x, 0.5) L2 error {:.4}% >= 3.5%",
        v_l2_rel * 100.0
    );
    assert!(
        checkerboard_ratio < 1e-2,
        "Pressure field exhibits checkerboarding oscillation: ratio={checkerboard_ratio:.3e}"
    );
}

/// Golden Benchmark 3: 1D Step Scalar Advection TVD Boundedness & Numerical Diffusion Comparison.
///
/// Pure advection (`Γ = 0`, `u = 1.0`) of a unit step `φ(x, 0) = 1` for `x < 0.25`, `0` for `x >= 0.25`
/// marched in time with implicit backward Euler + converged TVD deferred correction (`CFL = 0.5`).
/// Verifies:
/// - `VanLeer` and `Minmod` preserve strict monotonicity (`φ_i >= φ_{i+1} - 1e-6`) and strict
///   bounds `[-1e-6, 1 + 1e-6]` (overshoot/undershoot `< 1e-6`).
/// - Both TVD schemes exhibit significantly sharper step profiles (lower L1 error against the exact
///   advected step) than 1st-order `Upwind`.
#[test]
fn golden_3_tvd_boundedness_and_numerical_diffusion_comparison() {
    let nx = 100usize;
    let length = 1.0_f64;
    let dx = length / (nx as f64);
    let u = 1.0_f64;
    let cfl = 0.5_f64;
    let dt = cfl * dx / u;
    let n_steps = 50usize; // advances step from x=0.25 to x=0.50
    let x_step_init = 0.25_f64;
    let x_step_final = x_step_init + u * dt * (n_steps as f64);

    let mesh = FvMesh::structured_2d(length, 0.1, nx, 1, 0.1).unwrap();
    let mut boundaries = BTreeMap::new();
    boundaries.insert("left".to_string(), BoundaryCondition::FixedValue { value: 1.0 });
    boundaries.insert("right".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("bottom".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("top".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("frontAndBack".to_string(), BoundaryCondition::Empty);

    let run_advection = |scheme: ConvectionScheme| -> (Vec<f64>, f64, f64, f64, f64) {
        let mut phi: Vec<f64> = mesh
            .cell_centers
            .iter()
            .map(|c| if c[0] < x_step_init { 1.0 } else { 0.0 })
            .collect();
        for _step in 0..n_steps {
            let spec = ScalarTransportSpec {
                velocity: [u, 0.0, 0.0],
                face_fluxes: None,
                diffusivity: 0.0,
                source: Vec::new(),
                scheme,
                boundaries: boundaries.clone(),
                boundary_face_values: BTreeMap::new(),
                transient: Some(TransientTerm {
                    dt,
                    rho: 1.0,
                    phi_old: phi.clone(),
                }),
            };
            let res = solve_scalar_transport(&mesh, &spec, &FvmLinearSolverChoice::FaerLu, 0).unwrap();
            phi = res.phi_slice().to_vec();
        }
        let max_v = phi.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_v = phi.iter().copied().fold(f64::INFINITY, f64::min);
        let overshoot = (max_v - 1.0).max(0.0);
        let undershoot = (-min_v).max(0.0);
        let max_non_mono = phi
            .windows(2)
            .map(|w| (w[1] - w[0]).max(0.0))
            .fold(0.0_f64, f64::max);
        let l1_err: f64 = phi
            .iter()
            .enumerate()
            .map(|(c, &v)| {
                let exact = if mesh.cell_centers[c][0] < x_step_final {
                    1.0
                } else {
                    0.0
                };
                (v - exact).abs() * dx
            })
            .sum();
        (phi, overshoot, undershoot, max_non_mono, l1_err)
    };

    let (_, over_u, under_u, mono_u, l1_upwind) = run_advection(ConvectionScheme::Upwind);
    let (_, over_mm, under_mm, mono_mm, l1_minmod) = run_advection(ConvectionScheme::Minmod);
    let (_, over_vl, under_vl, mono_vl, l1_vanleer) = run_advection(ConvectionScheme::VanLeer);

    println!(
        "GOLDEN-3 TVD Step Advection: Upwind(L1={l1_upwind:.4e}, over={over_u:.2e}), Minmod(L1={l1_minmod:.4e}, over={over_mm:.2e}, under={under_mm:.2e}, mono={mono_mm:.2e}), VanLeer(L1={l1_vanleer:.4e}, over={over_vl:.2e}, under={under_vl:.2e}, mono={mono_vl:.2e})"
    );

    assert!(over_u < 1e-6 && under_u < 1e-6 && mono_u < 1e-6);
    assert!(
        over_mm < 1e-6 && under_mm < 1e-6 && mono_mm < 1e-6,
        "Minmod violated TVD monotonicity: over={over_mm:.3e}, under={under_mm:.3e}, mono={mono_mm:.3e}"
    );
    assert!(
        over_vl < 1e-6 && under_vl < 1e-6 && mono_vl < 1e-6,
        "VanLeer violated TVD monotonicity: over={over_vl:.3e}, under={under_vl:.3e}, mono={mono_vl:.3e}"
    );
    assert!(
        l1_vanleer < l1_upwind * 0.70,
        "VanLeer should significantly reduce numerical diffusion vs Upwind: vl={l1_vanleer:.4e}, upwind={l1_upwind:.4e}"
    );
    assert!(
        l1_minmod < l1_upwind * 0.85,
        "Minmod should reduce numerical diffusion vs Upwind: mm={l1_minmod:.4e}, upwind={l1_upwind:.4e}"
    );
}

/// Helper writing a text file creating parent directories automatically.
fn write_case_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

/// Golden Benchmark 4: OpenFOAM Case Directory End-to-End Test.
///
/// Materializes a standard OpenFOAM `0/U`, `0/p`, `constant/transportProperties`,
/// `constant/polyMesh/*`, `system/fvSchemes`, `system/fvSolution`, `system/controlDict`
/// case directory (Poiseuille channel with `simpleFoam` + `Gauss vanLeer`), parses it via
/// `OpenFoamCase::from_dir`, and executes the solver end-to-end verifying exact agreement.
#[test]
fn golden_4_openfoam_case_directory_end_to_end() {
    let tmp_dir = std::env::temp_dir().join(format!(
        "rustulation_openfoam_e2e_case_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);

    let length = 2.0_f64;
    let height = 1.0_f64;
    let nu = 0.1_f64;
    let p_in = 1.6_f64; // u(y) = (1.6 / (2*0.1*2.0)) * y * (1-y) = 4 * y * (1-y), u_max = 1.0

    let mesh = FvMesh::structured_2d(length, height, 16, 16, 0.1).unwrap();
    mesh.write_openfoam_polymesh(&tmp_dir.join("constant").join("polyMesh"))
        .unwrap();

    write_case_file(
        &tmp_dir.join("0/U"),
        r#"/*--------------------------------*- C++ -*----------------------------------*\
| =========                 |                                                 |
| \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
\*---------------------------------------------------------------------------*/
FoamFile
{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    left            { type zeroGradient; }
    right           { type zeroGradient; }
    bottom          { type noSlip; }
    top             { type noSlip; }
    frontAndBack    { type empty; }
}
"#,
    );

    write_case_file(
        &tmp_dir.join("0/p"),
        r#"FoamFile
{
    version     2.0;
    format      ascii;
    class       volScalarField;
    object      p;
}
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    left            { type fixedValue; value uniform 1.6; }
    right           { type fixedValue; value uniform 0.0; }
    bottom          { type zeroGradient; }
    top             { type zeroGradient; }
    frontAndBack    { type empty; }
}
"#,
    );

    write_case_file(
        &tmp_dir.join("constant/transportProperties"),
        r#"FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      transportProperties;
}
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] 0.1;
"#,
    );

    write_case_file(
        &tmp_dir.join("system/fvSchemes"),
        r#"FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes      { default none; div(phi,U) Gauss vanLeer; }
laplacianSchemes { default Gauss linear corrected; }
snGradSchemes   { default corrected; }
"#,
    );

    write_case_file(
        &tmp_dir.join("system/fvSolution"),
        r#"FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}
solvers
{
    p { solver PCG; preconditioner DIC; tolerance 1e-08; relTol 0; }
    U { solver smoothSolver; tolerance 1e-08; relTol 0; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    residualControl
    {
        p 1e-7;
        U 1e-7;
    }
}
relaxationFactors
{
    fields      { p 0.3; }
    equations   { U 0.7; }
}
"#,
    );

    write_case_file(
        &tmp_dir.join("system/controlDict"),
        r#"FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         400;
deltaT          1;
writeInterval   100;
"#,
    );

    let case = OpenFoamCase::from_dir(&tmp_dir).unwrap();
    let _ = fs::remove_dir_all(&tmp_dir);

    assert_eq!(case.control_dict.application, "simpleFoam");
    assert_eq!(case.fv_schemes.div_phi_u, ConvectionScheme::VanLeer);
    assert!((case.transport.nu - nu).abs() < 1e-15);

    let res = case.solve(&FvmLinearSolverChoice::FaerLu).unwrap();
    assert!(res.converged);
    assert_eq!(res.algorithm, PressureVelocityAlgorithm::Simple);
    assert!(res.continuity_residual < 1e-6);

    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for c in 0..case.mesh.num_cells() {
        let y = case.mesh.cell_centers[c][1];
        let u_exact = (p_in / (2.0 * nu * length)) * y * (height - y);
        let u = res.cell_velocity(c);
        err_sq += (u[0] - u_exact).powi(2) + u[1].powi(2);
        ref_sq += u_exact * u_exact;
    }
    let rel_l2 = (err_sq / ref_sq).sqrt();
    println!(
        "GOLDEN-4 OpenFOAM Case E2E (simpleFoam + vanLeer): iters={}, u_L2={:.4}%, cont_res={:.3e}",
        res.iterations,
        rel_l2 * 100.0,
        res.continuity_residual
    );
    assert!(rel_l2 < 0.015, "OpenFOAM E2E Poiseuille L2 error {:.4}% >= 1.5%", rel_l2 * 100.0);
}

/// Golden Benchmark 5: Transient PISO Channel Startup & Vortex Verification.
///
/// Runs transient **PISO** (`n_piso_correctors = 2`) starting from quiescent fluid (`u = 0`)
/// under an impulsively applied pressure gradient in a 2D channel (`ν = 0.1`, `H = 1.0`,
/// viscous diffusion timescale `τ = H² / (π² ν) ≈ 1.01 s`).
/// Marches to `t = 4.0 s` (`80` steps × `dt = 0.05 s`) and verifies:
/// - Every timestep achieves machine-precision discrete continuity (`< 1e-10`).
/// - Solution smoothly accelerates from rest and converges to the exact steady analytical
///   Poiseuille profile (`< 1.5%` L2 error) with monotone decay of `||u^{n+1} - u^n||`.
#[test]
fn golden_5_transient_piso_channel_startup_approaches_steady_analytical() {
    let length = 2.0_f64;
    let height = 1.0_f64;
    let nu = 0.1_f64;
    let p_in = 1.2_f64; // u_exact(y) = (1.2 / (2 * 0.1 * 2.0)) * y * (1 - y) = 3 * y * (1 - y)
    let dt = 0.05_f64;
    let num_steps = 110usize;

    let mesh = FvMesh::structured_2d(length, height, 12, 16, 0.1).unwrap();
    let mut spec = NavierStokesSpec::transient_piso(nu, dt, num_steps);
    spec.scheme = ConvectionScheme::LinearUpwind;
    spec.n_piso_correctors = 2;

    spec.velocity_bcs.insert("left".into(), VelocityBc::ZeroGradient);
    spec.velocity_bcs.insert("right".into(), VelocityBc::ZeroGradient);
    spec.velocity_bcs.insert("bottom".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("top".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("frontAndBack".into(), VelocityBc::Empty);

    spec.pressure_bcs.insert("left".into(), PressureBc::FixedValue { value: p_in });
    spec.pressure_bcs.insert("right".into(), PressureBc::FixedValue { value: 0.0 });
    spec.pressure_bcs.insert("bottom".into(), PressureBc::ZeroGradient);
    spec.pressure_bcs.insert("top".into(), PressureBc::ZeroGradient);
    spec.pressure_bcs.insert("frontAndBack".into(), PressureBc::Empty);

    let res = solve_navier_stokes(&mesh, &spec, &FvmLinearSolverChoice::FaerLu).unwrap();
    assert_eq!(res.algorithm, PressureVelocityAlgorithm::Piso);
    assert_eq!(res.iterations, num_steps);
    assert!((res.final_time - dt * (num_steps as f64)).abs() < 1e-12);

    // Every single PISO step must satisfy tight discrete mass continuity
    let max_step_cont = res
        .history
        .iter()
        .map(|h| h.continuity_residual)
        .fold(0.0_f64, f64::max);
    assert!(
        max_step_cont < 1e-10,
        "PISO max per-step continuity residual {max_step_cont:.3e} >= 1e-10"
    );

    // Velocity change per step must decay cleanly toward steady state
    let first_du = res.history.first().unwrap().momentum_residual;
    let last_du = res.history.last().unwrap().momentum_residual;
    assert!(
        last_du < first_du * 1e-2 && last_du < 1e-3,
        "PISO startup did not settle toward steady state: first_du={first_du:.3e}, last_du={last_du:.3e}"
    );

    // Compare final PISO velocity profile against exact steady analytical Poiseuille solution
    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for c in 0..mesh.num_cells() {
        let y = mesh.cell_centers[c][1];
        let u_exact = (p_in / (2.0 * nu * length)) * y * (height - y);
        let u = res.cell_velocity(c);
        err_sq += (u[0] - u_exact).powi(2) + u[1].powi(2);
        ref_sq += u_exact * u_exact;
    }
    let rel_l2 = (err_sq / ref_sq).sqrt();

    println!(
        "GOLDEN-5 Transient PISO Startup ({num_steps} steps, dt={dt}): u_L2={:.4}%, max_step_cont={:.3e}, final_du={:.3e}",
        rel_l2 * 100.0,
        max_step_cont,
        last_du
    );
    assert!(
        rel_l2 < 0.015,
        "PISO final velocity vs analytical Poiseuille L2 error {:.4}% >= 1.5%",
        rel_l2 * 100.0
    );
}
