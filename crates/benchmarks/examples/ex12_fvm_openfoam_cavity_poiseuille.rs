//! Example 12: OpenFOAM-Grade FVM — Ghia (1982) Lid-Driven Cavity, Poiseuille Channel,
//! TVD Boundedness & OpenFOAM Case Directory End-to-End Execution.
//!
//! Run:
//!   cargo run --release --locked -p benchmarks --example ex12_fvm_openfoam_cavity_poiseuille
//!   cargo run --release --locked -p benchmarks --example ex12_fvm_openfoam_cavity_poiseuille -- --json /tmp/ex12.json

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use plugin_fvm::{
    solve_navier_stokes, solve_scalar_transport, BoundaryCondition, ConvectionScheme, FvMesh,
    FvmLinearSolverChoice, GradientScheme, NavierStokesSpec, OpenFoamCase, PressureBc,
    PressureVelocityAlgorithm, ScalarTransportSpec, TransientTerm, VelocityBc,
};
use serde_json::json;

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

fn write_case_file(path: &Path, content: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, content).unwrap();
}

fn run_ghia_cavity() -> serde_json::Value {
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

    spec.velocity_bcs
        .insert("top".into(), VelocityBc::FixedValue { value: [1.0, 0.0, 0.0] });
    spec.velocity_bcs.insert("bottom".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("left".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("right".into(), VelocityBc::NoSlip);
    spec.velocity_bcs
        .insert("frontAndBack".into(), VelocityBc::Empty);

    for patch in ["top", "bottom", "left", "right"] {
        spec.pressure_bcs
            .insert(patch.into(), PressureBc::ZeroGradient);
    }
    spec.pressure_bcs
        .insert("frontAndBack".into(), PressureBc::Empty);

    let res = solve_navier_stokes(&mesh, &spec, &FvmLinearSolverChoice::FaerLu).unwrap();
    assert!(res.converged, "Ghia Re=100 SIMPLE failed to converge");

    // 2D structured cell-center arrays (ny rows x nx cols)
    let x_grid: Vec<f64> = (0..n).map(|ix| mesh.cell_centers[ix][0]).collect();
    let y_grid: Vec<f64> = (0..n).map(|iy| mesh.cell_centers[iy * n][1]).collect();
    let p_slice = res.pressure_slice();
    let mut u_grid = vec![vec![0.0_f64; n]; n];
    let mut v_grid = vec![vec![0.0_f64; n]; n];
    let mut p_grid = vec![vec![0.0_f64; n]; n];
    for iy in 0..n {
        for ix in 0..n {
            let c = iy * n + ix;
            let vel = res.cell_velocity(c);
            u_grid[iy][ix] = vel[0];
            v_grid[iy][ix] = vel[1];
            p_grid[iy][ix] = p_slice[c];
        }
    }

    // Centerline profiles including exact boundary values
    let mut y_centerline = Vec::with_capacity(n + 2);
    let mut u_centerline = Vec::with_capacity(n + 2);
    y_centerline.push(0.0);
    u_centerline.push(0.0);
    for iy in 0..n {
        let c_l = iy * n + (n / 2 - 1);
        let c_r = iy * n + (n / 2);
        y_centerline.push(mesh.cell_centers[c_l][1]);
        u_centerline.push(0.5 * (res.cell_velocity(c_l)[0] + res.cell_velocity(c_r)[0]));
    }
    y_centerline.push(1.0);
    u_centerline.push(1.0);

    let mut x_centerline = Vec::with_capacity(n + 2);
    let mut v_centerline = Vec::with_capacity(n + 2);
    x_centerline.push(0.0);
    v_centerline.push(0.0);
    for ix in 0..n {
        let c_b = (n / 2 - 1) * n + ix;
        let c_t = (n / 2) * n + ix;
        x_centerline.push(mesh.cell_centers[c_b][0]);
        v_centerline.push(0.5 * (res.cell_velocity(c_b)[1] + res.cell_velocity(c_t)[1]));
    }
    x_centerline.push(1.0);
    v_centerline.push(0.0);

    // 17-point Ghia (1982) comparison
    let mut y_ghia = Vec::with_capacity(17);
    let mut u_ghia = Vec::with_capacity(17);
    let mut u_at_ghia = Vec::with_capacity(17);
    let mut u_err_sq = 0.0_f64;
    let mut u_ref_sq = 0.0_f64;
    for &(y, ug) in &GHIA_RE100_U_CENTERLINE {
        let un = interp_1d(&y_centerline, &u_centerline, y);
        y_ghia.push(y);
        u_ghia.push(ug);
        u_at_ghia.push(un);
        u_err_sq += (un - ug).powi(2);
        u_ref_sq += ug * ug;
    }
    let u_l2_rel_pct = (u_err_sq / u_ref_sq).sqrt() * 100.0;

    let mut x_ghia = Vec::with_capacity(17);
    let mut v_ghia = Vec::with_capacity(17);
    let mut v_at_ghia = Vec::with_capacity(17);
    let mut v_err_sq = 0.0_f64;
    let mut v_ref_sq = 0.0_f64;
    for &(x, vg) in &GHIA_RE100_V_CENTERLINE {
        let vn = interp_1d(&x_centerline, &v_centerline, x);
        x_ghia.push(x);
        v_ghia.push(vg);
        v_at_ghia.push(vn);
        v_err_sq += (vn - vg).powi(2);
        v_ref_sq += vg * vg;
    }
    let v_l2_rel_pct = (v_err_sq / v_ref_sq).sqrt() * 100.0;

    // Pressure smoothness check (Rhie-Chow anti-checkerboarding)
    let mut cb_sum = 0.0_f64;
    let mut p_sq_sum = 0.0_f64;
    let mut interior_cnt = 0usize;
    for iy in 2..(n - 2) {
        for ix in 2..(n - 2) {
            let pv = p_grid[iy][ix];
            let sign = if (ix + iy) % 2 == 0 { 1.0 } else { -1.0 };
            cb_sum += sign * pv;
            p_sq_sum += pv * pv;
            interior_cnt += 1;
        }
    }
    let p_rms = (p_sq_sum / (interior_cnt as f64)).sqrt().max(1e-12);
    let checkerboard_ratio = (cb_sum / (interior_cnt as f64)).abs() / p_rms;

    let hist_iters: Vec<usize> = res.history.iter().map(|h| h.step).collect();
    let hist_mom: Vec<f64> = res.history.iter().map(|h| h.momentum_residual).collect();
    let hist_cont: Vec<f64> = res.history.iter().map(|h| h.continuity_residual).collect();

    assert!(u_l2_rel_pct < 3.5 && v_l2_rel_pct < 3.5 && checkerboard_ratio < 1e-2);

    json!({
        "reynolds": 100.0,
        "nx": n,
        "ny": n,
        "iterations": res.iterations,
        "converged": res.converged,
        "momentum_residual": res.momentum_residual,
        "continuity_residual": res.continuity_residual,
        "post_correction_continuity_residual": res.post_correction_continuity_residual,
        "checkerboard_ratio": checkerboard_ratio,
        "u_l2_rel_pct": u_l2_rel_pct,
        "v_l2_rel_pct": v_l2_rel_pct,
        "x_grid": x_grid,
        "y_grid": y_grid,
        "u_grid": u_grid,
        "v_grid": v_grid,
        "p_grid": p_grid,
        "y_centerline": y_centerline,
        "u_centerline": u_centerline,
        "x_centerline": x_centerline,
        "v_centerline": v_centerline,
        "y_ghia": y_ghia,
        "u_ghia": u_ghia,
        "u_at_ghia": u_at_ghia,
        "x_ghia": x_ghia,
        "v_ghia": v_ghia,
        "v_at_ghia": v_at_ghia,
        "residual_history": {
            "iters": hist_iters,
            "momentum": hist_mom,
            "continuity": hist_cont
        }
    })
}

fn run_poiseuille() -> serde_json::Value {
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

    spec.velocity_bcs
        .insert("left".into(), VelocityBc::ZeroGradient);
    spec.velocity_bcs
        .insert("right".into(), VelocityBc::ZeroGradient);
    spec.velocity_bcs.insert("bottom".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("top".into(), VelocityBc::NoSlip);
    spec.velocity_bcs
        .insert("frontAndBack".into(), VelocityBc::Empty);

    spec.pressure_bcs
        .insert("left".into(), PressureBc::FixedValue { value: delta_p });
    spec.pressure_bcs
        .insert("right".into(), PressureBc::FixedValue { value: 0.0 });
    spec.pressure_bcs
        .insert("bottom".into(), PressureBc::ZeroGradient);
    spec.pressure_bcs
        .insert("top".into(), PressureBc::ZeroGradient);
    spec.pressure_bcs
        .insert("frontAndBack".into(), PressureBc::Empty);

    let res = solve_navier_stokes(&mesh, &spec, &FvmLinearSolverChoice::FaerLu).unwrap();
    assert!(res.converged);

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

    let u_l2_rel_pct = (u_err_sq / u_ref_sq).sqrt() * 100.0;
    let p_l2_rel_pct = (p_err_sq / p_ref_sq).sqrt() * 100.0;
    let u_avg = u_avg_num / total_vol;
    let dp_over_l_err_pct =
        ((delta_p / length) - 12.0 * mu * u_avg / (height * height)).abs() / (delta_p / length)
            * 100.0;

    // Mid-channel velocity profile u(L/2, y) and mid-height pressure profile p(x, H/2)
    let ix_mid = nx / 2;
    let iy_mid = ny / 2;
    let mut y_profile = Vec::with_capacity(ny + 2);
    let mut u_computed = Vec::with_capacity(ny + 2);
    let mut u_exact_prof = Vec::with_capacity(ny + 2);
    y_profile.push(0.0);
    u_computed.push(0.0);
    u_exact_prof.push(0.0);
    for iy in 0..ny {
        let c = iy * nx + ix_mid;
        let y = mesh.cell_centers[c][1];
        y_profile.push(y);
        u_computed.push(res.cell_velocity(c)[0]);
        u_exact_prof.push(u_exact(y));
    }
    y_profile.push(height);
    u_computed.push(0.0);
    u_exact_prof.push(0.0);

    let mut x_profile = Vec::with_capacity(nx);
    let mut p_computed = Vec::with_capacity(nx);
    let mut p_exact_prof = Vec::with_capacity(nx);
    for ix in 0..nx {
        let c = iy_mid * nx + ix;
        let x = mesh.cell_centers[c][0];
        x_profile.push(x);
        p_computed.push(p_slice[c]);
        p_exact_prof.push(p_exact(x));
    }

    assert!(u_l2_rel_pct < 1.5 && p_l2_rel_pct < 1.5);

    json!({
        "nx": nx,
        "ny": ny,
        "length": length,
        "height": height,
        "delta_p": delta_p,
        "nu": nu,
        "iterations": res.iterations,
        "continuity_residual": res.continuity_residual,
        "u_l2_rel_pct": u_l2_rel_pct,
        "p_l2_rel_pct": p_l2_rel_pct,
        "dp_over_l_err_pct": dp_over_l_err_pct,
        "y_profile": y_profile,
        "u_computed": u_computed,
        "u_exact": u_exact_prof,
        "x_profile": x_profile,
        "p_computed": p_computed,
        "p_exact": p_exact_prof
    })
}

fn run_tvd_advection() -> serde_json::Value {
    let nx = 100usize;
    let length = 1.0_f64;
    let dx = length / (nx as f64);
    let u = 1.0_f64;
    let cfl = 0.5_f64;
    let dt = cfl * dx / u;
    let n_steps = 50usize;
    let x_step_init = 0.25_f64;
    let x_step_final = x_step_init + u * dt * (n_steps as f64);

    let mesh = FvMesh::structured_2d(length, 0.1, nx, 1, 0.1).unwrap();
    let mut boundaries = BTreeMap::new();
    boundaries.insert(
        "left".to_string(),
        BoundaryCondition::FixedValue { value: 1.0 },
    );
    boundaries.insert("right".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("bottom".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("top".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("frontAndBack".to_string(), BoundaryCondition::Empty);

    let x_coords: Vec<f64> = mesh.cell_centers.iter().map(|c| c[0]).collect();
    let exact: Vec<f64> = x_coords
        .iter()
        .map(|&x| if x < x_step_final { 1.0 } else { 0.0 })
        .collect();

    let run_scheme = |scheme: ConvectionScheme| -> (Vec<f64>, f64, f64, f64) {
        let mut phi: Vec<f64> = x_coords
            .iter()
            .map(|&x| if x < x_step_init { 1.0 } else { 0.0 })
            .collect();
        for _ in 0..n_steps {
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
            let res =
                solve_scalar_transport(&mesh, &spec, &FvmLinearSolverChoice::FaerLu, 0).unwrap();
            phi = res.phi_slice().to_vec();
        }
        let max_v = phi.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_v = phi.iter().copied().fold(f64::INFINITY, f64::min);
        let overshoot = (max_v - 1.0).max(0.0);
        let undershoot = (-min_v).max(0.0);
        let l1_err: f64 = phi
            .iter()
            .zip(&exact)
            .map(|(&v, &ex)| (v - ex).abs() * dx)
            .sum();
        (phi, overshoot, undershoot, l1_err)
    };

    let (upwind, over_u, under_u, l1_upwind) = run_scheme(ConvectionScheme::Upwind);
    let (minmod, over_mm, under_mm, l1_minmod) = run_scheme(ConvectionScheme::Minmod);
    let (vanleer, over_vl, under_vl, l1_vanleer) = run_scheme(ConvectionScheme::VanLeer);

    assert!(over_vl < 1e-6 && under_vl < 1e-6 && l1_vanleer < l1_upwind * 0.70);

    json!({
        "nx": nx,
        "cfl": cfl,
        "steps": n_steps,
        "x_step_init": x_step_init,
        "x_step_final": x_step_final,
        "x": x_coords,
        "exact": exact,
        "upwind": upwind,
        "minmod": minmod,
        "vanleer": vanleer,
        "l1_upwind": l1_upwind,
        "l1_minmod": l1_minmod,
        "l1_vanleer": l1_vanleer,
        "overshoot_upwind": over_u,
        "undershoot_upwind": under_u,
        "overshoot_minmod": over_mm,
        "undershoot_minmod": under_mm,
        "overshoot_vanleer": over_vl,
        "undershoot_vanleer": under_vl
    })
}

fn run_openfoam_case() -> serde_json::Value {
    let tmp_dir = std::env::temp_dir().join(format!(
        "rustulation_ex12_openfoam_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);

    let length = 2.0_f64;
    let height = 1.0_f64;
    let nu = 0.1_f64;
    let p_in = 1.6_f64;
    let nx = 16usize;
    let ny = 16usize;

    let mesh = FvMesh::structured_2d(length, height, nx, ny, 0.1).unwrap();
    mesh.write_openfoam_polymesh(&tmp_dir.join("constant").join("polyMesh"))
        .unwrap();

    write_case_file(
        &tmp_dir.join("0/U"),
        r#"FoamFile { version 2.0; format ascii; class volVectorField; object U; }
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
        r#"FoamFile { version 2.0; format ascii; class volScalarField; object p; }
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
        r#"FoamFile { version 2.0; format ascii; class dictionary; object transportProperties; }
transportModel  Newtonian;
nu              [0 2 -1 0 0 0 0] 0.1;
"#,
    );
    write_case_file(
        &tmp_dir.join("system/fvSchemes"),
        r#"FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; }
divSchemes      { default none; div(phi,U) Gauss vanLeer; }
laplacianSchemes { default Gauss linear corrected; }
snGradSchemes   { default corrected; }
"#,
    );
    write_case_file(
        &tmp_dir.join("system/fvSolution"),
        r#"FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p { solver PCG; preconditioner DIC; tolerance 1e-08; relTol 0; }
    U { solver smoothSolver; tolerance 1e-08; relTol 0; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    residualControl { p 1e-7; U 1e-7; }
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
        r#"FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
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

    let res = case.solve(&FvmLinearSolverChoice::FaerLu).unwrap();
    assert!(res.converged && res.algorithm == PressureVelocityAlgorithm::Simple);

    let mut err_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for c in 0..case.mesh.num_cells() {
        let y = case.mesh.cell_centers[c][1];
        let u_exact = (p_in / (2.0 * nu * length)) * y * (height - y);
        let u = res.cell_velocity(c);
        err_sq += (u[0] - u_exact).powi(2) + u[1].powi(2);
        ref_sq += u_exact * u_exact;
    }
    let u_l2_rel_pct = (err_sq / ref_sq).sqrt() * 100.0;
    assert!(u_l2_rel_pct < 1.5);

    let ix_mid = nx / 2;
    let mut y_profile = Vec::with_capacity(ny);
    let mut u_computed = Vec::with_capacity(ny);
    let mut u_exact = Vec::with_capacity(ny);
    for iy in 0..ny {
        let c = iy * nx + ix_mid;
        let y = case.mesh.cell_centers[c][1];
        y_profile.push(y);
        u_computed.push(res.cell_velocity(c)[0]);
        u_exact.push((p_in / (2.0 * nu * length)) * y * (height - y));
    }

    json!({
        "application": case.control_dict.application,
        "algorithm": "simple",
        "scheme": "vanLeer",
        "nu": case.transport.nu,
        "cells": case.mesh.num_cells(),
        "iterations": res.iterations,
        "continuity_residual": res.continuity_residual,
        "u_l2_rel_pct": u_l2_rel_pct,
        "y_profile": y_profile,
        "u_computed": u_computed,
        "u_exact": u_exact
    })
}

fn main() {
    let t0 = Instant::now();
    let json_path = parse_json_arg();

    let cavity = run_ghia_cavity();
    let poiseuille = run_poiseuille();
    let tvd = run_tvd_advection();
    let openfoam = run_openfoam_case();

    let runtime_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 12: OpenFOAM-Grade FVM (Ghia Re=100, Poiseuille, TVD, OpenFOAM Case) ===");
    println!(
        "  [1] Ghia (1982) Cavity Re=100 (32x32 SIMPLE) : iters={}, u_L2={:.3}%, v_L2={:.3}%, cont_res={:.2e}, p_cb={:.2e}",
        cavity["iterations"],
        cavity["u_l2_rel_pct"].as_f64().unwrap(),
        cavity["v_l2_rel_pct"].as_f64().unwrap(),
        cavity["continuity_residual"].as_f64().unwrap(),
        cavity["checkerboard_ratio"].as_f64().unwrap()
    );
    println!(
        "  [2] 2D Poiseuille Channel (32x24 SIMPLE)     : iters={}, u_L2={:.3}%, p_L2={:.3}%, dp/L_err={:.3}%",
        poiseuille["iterations"],
        poiseuille["u_l2_rel_pct"].as_f64().unwrap(),
        poiseuille["p_l2_rel_pct"].as_f64().unwrap(),
        poiseuille["dp_over_l_err_pct"].as_f64().unwrap()
    );
    println!(
        "  [3] 1D TVD Step Advection (nx=100, 50 steps) : L1 Upwind={:.4e}, Minmod={:.4e}, VanLeer={:.4e} (overshoot={:.2e})",
        tvd["l1_upwind"].as_f64().unwrap(),
        tvd["l1_minmod"].as_f64().unwrap(),
        tvd["l1_vanleer"].as_f64().unwrap(),
        tvd["overshoot_vanleer"].as_f64().unwrap()
    );
    println!(
        "  [4] OpenFOAM Case Dict E2E (simpleFoam)      : iters={}, u_L2={:.3}%, cont_res={:.2e}",
        openfoam["iterations"],
        openfoam["u_l2_rel_pct"].as_f64().unwrap(),
        openfoam["continuity_residual"].as_f64().unwrap()
    );
    println!("  Total runtime: {:.1} ms", runtime_ms);

    if let Some(out_path) = json_path {
        let payload = json!({
            "example": "ex12_fvm_openfoam_cavity_poiseuille",
            "title": "FVM: Ghia Re=100 Cavity, Poiseuille, TVD Limiters & OpenFOAM Case",
            "category": "FVM",
            "runtime_ms": runtime_ms,
            "summary": {
                "cavity_u_l2_pct": cavity["u_l2_rel_pct"],
                "cavity_v_l2_pct": cavity["v_l2_rel_pct"],
                "poiseuille_u_l2_pct": poiseuille["u_l2_rel_pct"],
                "tvd_vanleer_l1": tvd["l1_vanleer"],
                "tvd_upwind_l1": tvd["l1_upwind"],
                "openfoam_u_l2_pct": openfoam["u_l2_rel_pct"]
            },
            "plot_data": {
                "cavity": cavity,
                "poiseuille": poiseuille,
                "tvd": tvd,
                "openfoam": openfoam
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
