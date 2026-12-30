//! Example 15: Pure-L2 Mathematical Optimization — 2D MBB SIMP Topology Optimization,
//! Svanberg (1987) 5-Bar Cantilever MMA, 100D Rosenbrock L-BFGS-B & Derivative-Free Calibration.
//!
//! Run:
//!   cargo run --release --locked -p benchmarks --example ex15_l2_optim_simp_mma
//!   cargo run --release --locked -p benchmarks --example ex15_l2_optim_simp_mma -- --json /tmp/ex15.json

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, Stress,
};
use fem_ir::builtin::generate_quad4_grid;
use fem_ir::{PropertyId, RecoveryStack, ReducedSystem, SystemPass, SystemSolution};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PrecondRequirement, Symmetry, SystemProperties,
};
use plugin_fem::{quad4_element_stiffness, quad4_gauss_points, SparseMatrixBuilder};
use plugin_materials::Elastic;
use plugin_solvers::{
    FaerLltConfig, FaerLltSolver, LbfgsbConfig, LbfgsbOptimizer, MmaConfig, MmaOptimizer,
    MmaStepInput, NelderMeadConfig, NelderMeadOptimizer, PowellConfig, PowellOptimizer,
    SpcEliminationPass,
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

fn lame_exact_plane_strain(r: f64, a: f64, b: f64, p_i: f64, e: f64, nu: f64) -> (f64, f64, f64) {
    let c = p_i * a * a / (b * b - a * a);
    let b2_r2 = (b * b) / (r * r);
    let u_r = ((1.0 + nu) * c / e) * r * ((1.0 - 2.0 * nu) + b2_r2);
    let sigma_r = c * (1.0 - b2_r2);
    let sigma_t = c * (1.0 + b2_r2);
    (u_r, sigma_r, sigma_t)
}

fn run_mbb_simp() -> serde_json::Value {
    let nx = 30usize;
    let ny = 10usize;
    let lx = 30.0_f64;
    let ly = 10.0_f64;
    let volfrac = 0.5_f64;
    let penal = 3.0_f64;
    let e0 = 1.0_f64;
    let e_min = 1e-9_f64;
    let nu = 0.3_f64;
    let thickness = 1.0_f64;
    let r_min = 1.5_f64;

    let mesh = generate_quad4_grid(lx, ly, nx, ny, PropertyId(1)).unwrap();
    let block = &mesh.blocks[0];
    let n_elems = block.num_elems();
    let n_nodes = mesh.coords.len();
    let n_dofs = 2 * n_nodes;

    let elastic = Elastic::try_new(e0, nu).unwrap();
    let mut stresses = [Stress::ZERO];
    let mut tangents = [[0.0_f64; 36]];
    let zero_strain = [EngineeringStrain::ZERO];
    elastic
        .evaluate_batch(
            &ConstitutiveBatchInput {
                mode: AnalysisMode::PlaneStress { thickness },
                strains: &zero_strain,
                committed_state: None,
            },
            &mut ConstitutiveBatchOutput {
                stresses: &mut stresses,
                tangents: Some(&mut tangents),
                trial_state: None,
            },
        )
        .unwrap();
    let d_gp = [tangents[0]; 4];

    let mut elem_ke0 = Vec::with_capacity(n_elems);
    let mut elem_dofs = Vec::with_capacity(n_elems);
    let mut centroids = Vec::with_capacity(n_elems);
    for e in 0..n_elems {
        let conn = block.nodes_of(e);
        let mut xy = [[0.0_f64; 2]; 4];
        let mut dofs = [0usize; 8];
        let mut cx = 0.0;
        let mut cy = 0.0;
        for a in 0..4 {
            let nid = conn[a].0;
            let p = mesh.coords[nid];
            xy[a] = [p[0], p[1]];
            cx += p[0];
            cy += p[1];
            dofs[2 * a] = 2 * nid;
            dofs[2 * a + 1] = 2 * nid + 1;
        }
        let gps = quad4_gauss_points(&xy, None, None).unwrap();
        let ke = quad4_element_stiffness(&gps, &d_gp, thickness, true).unwrap();
        elem_ke0.push(ke);
        elem_dofs.push(dofs);
        centroids.push([0.25 * cx, 0.25 * cy]);
    }

    let mut filter_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(n_elems);
    for e in 0..n_elems {
        let mut row = Vec::new();
        let mut w_sum = 0.0;
        for k in 0..n_elems {
            let dx = centroids[e][0] - centroids[k][0];
            let dy = centroids[e][1] - centroids[k][1];
            let dist = (dx * dx + dy * dy).sqrt();
            if dist < r_min {
                let w = r_min - dist;
                row.push((k, w));
                w_sum += w;
            }
        }
        for (_, w) in &mut row {
            *w /= w_sum;
        }
        filter_rows.push(row);
    }

    let n_nodes_x = nx + 1;
    let mut prescribed = Vec::new();
    for j in 0..=ny {
        let left_nid = j * n_nodes_x;
        prescribed.push((2 * left_nid, 0.0));
    }
    prescribed.push((2 * nx + 1, 0.0));
    let spc_pass = Arc::new(SpcEliminationPass::try_new(prescribed).unwrap());

    let mut f_ext = vec![0.0; n_dofs];
    let top_left_nid = ny * n_nodes_x;
    f_ext[2 * top_left_nid + 1] = -1.0;

    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();

    let mut mma = MmaOptimizer::new(
        n_elems,
        1,
        MmaConfig {
            asy_init: 0.5,
            asy_incr: 1.2,
            asy_decr: 0.7,
            move_limit: 0.2,
            dual_tol: 1e-10,
            ..Default::default()
        },
    )
    .unwrap();

    let mut rho = vec![volfrac; n_elems];
    let x_min = vec![0.0_f64; n_elems];
    let x_max = vec![1.0_f64; n_elems];
    let mut cached_sym = None;
    let mut cached_sym_version = VersionChain::new();
    let mut version = VersionChain::new();

    let mut initial_compliance = 0.0_f64;
    let mut final_compliance = 0.0_f64;
    let mut final_volfrac = 0.0_f64;
    let mut final_rho_phys = vec![0.0; n_elems];

    let mut iter_indices = Vec::new();
    let mut compliance_history = Vec::new();
    let mut volfrac_history = Vec::new();

    for iter in 0..70 {
        let mut rho_phys = vec![0.0; n_elems];
        for e in 0..n_elems {
            let mut s = 0.0;
            for &(k, w) in &filter_rows[e] {
                s += w * rho[k];
            }
            rho_phys[e] = s;
        }

        let mut builder = SparseMatrixBuilder::with_capacity(
            n_dofs,
            n_dofs,
            MatrixStorage::SymmetricLower,
            n_elems * 36,
        );
        for e in 0..n_elems {
            let scale = e_min + rho_phys[e].powf(penal) * (e0 - e_min);
            let mut ke_s = [[0.0_f64; 8]; 8];
            for r in 0..8 {
                for c in 0..8 {
                    ke_s[r][c] = scale * elem_ke0[e][r][c];
                }
            }
            builder.add_element_matrix_8x8(&elem_dofs[e], &ke_s);
        }
        let k_glob = builder.freeze().unwrap();

        let sys = ReducedSystem {
            versions: version,
            subcase_id: 1,
            matrix: k_glob,
            rhs: f_ext.clone(),
            properties: SystemProperties {
                symmetry: Symmetry::Symmetric,
                expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
                needs_pivoting: NeedsPivoting::No,
                precond_requirement: PrecondRequirement::None,
                storage: MatrixStorage::SymmetricLower,
                dim: Some((n_dofs, n_dofs)),
                ..Default::default()
            },
            active_dof_count: n_dofs,
        };
        let (reduced, undo_token) = spc_pass.forward(sys).unwrap();
        if cached_sym.is_none() {
            cached_sym = Some(
                llt.analyze_typed(&reduced.matrix.pattern(), reduced.versions.pattern)
                    .unwrap(),
            );
            cached_sym_version = reduced.versions;
        } else {
            cached_sym_version = cached_sym_version.bump_numeric();
        }
        let sym = cached_sym.as_ref().unwrap();
        let fac = llt
            .factorize_typed(sym, &reduced.matrix, cached_sym_version.numeric)
            .unwrap();
        let mut u_red = vec![0.0; reduced.active_dof_count];
        fac.solve_with_stats(&reduced.rhs, &mut u_red).unwrap();

        let mut stack = RecoveryStack::new();
        let spc_dyn: Arc<dyn SystemPass> = spc_pass.clone();
        stack.push(spc_dyn, undo_token);
        let recovered = stack
            .recover(SystemSolution {
                versions: reduced.versions,
                subcase_id: 1,
                u: u_red,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();
        let u = &recovered.u;

        let mut compliance = 0.0_f64;
        let mut dc_drho_phys = vec![0.0_f64; n_elems];
        for e in 0..n_elems {
            let dofs = &elem_dofs[e];
            let mut ue = [0.0_f64; 8];
            for a in 0..8 {
                ue[a] = u[dofs[a]];
            }
            let mut ce = 0.0;
            for r in 0..8 {
                let mut row_dot = 0.0;
                for c in 0..8 {
                    row_dot += elem_ke0[e][r][c] * ue[c];
                }
                ce += ue[r] * row_dot;
            }
            let e_eff = e_min + rho_phys[e].powf(penal) * (e0 - e_min);
            compliance += e_eff * ce;
            dc_drho_phys[e] = -penal * rho_phys[e].powf(penal - 1.0) * (e0 - e_min) * ce;
        }

        let cur_volfrac = rho_phys.iter().sum::<f64>() / (n_elems as f64);
        let g_vol = cur_volfrac / volfrac - 1.0;
        let dg_drho_phys = vec![1.0 / (n_elems as f64 * volfrac); n_elems];

        let mut dc_drho = vec![0.0_f64; n_elems];
        let mut dg_drho = vec![0.0_f64; n_elems];
        for e in 0..n_elems {
            let dce = dc_drho_phys[e];
            let dge = dg_drho_phys[e];
            for &(k, w) in &filter_rows[e] {
                dc_drho[k] += w * dce;
                dg_drho[k] += w * dge;
            }
        }

        if iter == 0 {
            initial_compliance = compliance;
        }
        final_compliance = compliance;
        final_volfrac = cur_volfrac;
        final_rho_phys = rho_phys;

        iter_indices.push(iter);
        compliance_history.push(compliance);
        volfrac_history.push(cur_volfrac);

        let inv_c0 = 1.0 / initial_compliance;
        let df0_scaled: Vec<f64> = dc_drho.iter().map(|&v| v * inv_c0).collect();
        let step_res = mma
            .step(&MmaStepInput {
                x: rho.clone(),
                x_min: x_min.clone(),
                x_max: x_max.clone(),
                f0: compliance * inv_c0,
                df0_dx: df0_scaled,
                g: vec![g_vol],
                dg_dx: vec![dg_drho],
            })
            .unwrap();
        rho = step_res.x_next;
        version = version.bump_numeric();

        if iter >= 20 && step_res.step_norm < 1e-3 {
            break;
        }
    }

    let reduction_pct = 100.0 * (initial_compliance - final_compliance) / initial_compliance;
    let crisp_ratio_pct = 100.0
        * (final_rho_phys
            .iter()
            .filter(|&&r| r >= 0.8 || r <= 0.2)
            .count() as f64)
        / (n_elems as f64);
    let gray_mnd = final_rho_phys
        .iter()
        .map(|&r| 4.0 * r * (1.0 - r))
        .sum::<f64>()
        / (n_elems as f64);

    // Reshape final density into 2D grid rho[ny][nx]
    let mut rho_grid = vec![vec![0.0_f64; nx]; ny];
    for iy in 0..ny {
        for ix in 0..nx {
            rho_grid[iy][ix] = final_rho_phys[iy * nx + ix];
        }
    }

    assert!(final_compliance < 0.70 * initial_compliance && (final_volfrac - volfrac).abs() < 1e-3);

    json!({
        "nx": nx,
        "ny": ny,
        "volfrac_target": volfrac,
        "penal": penal,
        "r_min": r_min,
        "iterations": iter_indices.len(),
        "rho_grid": rho_grid,
        "iter_indices": iter_indices,
        "compliance_history": compliance_history,
        "volfrac_history": volfrac_history,
        "initial_compliance": initial_compliance,
        "final_compliance": final_compliance,
        "reduction_pct": reduction_pct,
        "final_volfrac": final_volfrac,
        "crisp_ratio_pct": crisp_ratio_pct,
        "gray_measure_mnd": gray_mnd
    })
}

fn run_svanberg_5bar() -> serde_json::Value {
    let a = [61.0_f64, 37.0, 19.0, 7.0, 1.0];
    let c_w = 0.0624_f64;

    let sum_a14: f64 = a.iter().map(|&ai| ai.powf(0.25)).sum();
    let kappa = sum_a14.powf(1.0 / 3.0);
    let x_exact: Vec<f64> = a.iter().map(|&ai| kappa * ai.powf(0.25)).collect();
    let f_exact: f64 = c_w * x_exact.iter().sum::<f64>();

    let mut mma = MmaOptimizer::new(
        5,
        1,
        MmaConfig {
            asy_init: 0.5,
            asy_incr: 1.2,
            asy_decr: 0.7,
            move_limit: 0.5,
            dual_tol: 1e-11,
            ..Default::default()
        },
    )
    .unwrap();

    let mut x = vec![5.0; 5];
    let x_min = vec![0.01; 5];
    let x_max = vec![10.0; 5];
    let mut history_iter = Vec::new();
    let mut history_f0 = Vec::new();
    let mut history_g = Vec::new();

    for iter in 0..120 {
        let f0 = c_w * x.iter().sum::<f64>();
        let df0 = vec![c_w; 5];
        let mut g_val = -1.0;
        let mut dg = vec![0.0; 5];
        for j in 0..5 {
            let xj3 = x[j] * x[j] * x[j];
            g_val += a[j] / xj3;
            dg[j] = -3.0 * a[j] / (xj3 * x[j]);
        }
        history_iter.push(iter);
        history_f0.push(f0);
        history_g.push(g_val);

        let step = mma
            .step(&MmaStepInput {
                x: x.clone(),
                x_min: x_min.clone(),
                x_max: x_max.clone(),
                f0,
                df0_dx: df0,
                g: vec![g_val],
                dg_dx: vec![dg],
            })
            .unwrap();
        x = step.x_next;
        if step.step_norm < 1e-7 && g_val <= 1e-6 {
            break;
        }
    }

    let f0_final = c_w * x.iter().sum::<f64>();
    let g_final: f64 = -1.0 + (0..5).map(|j| a[j] / x[j].powi(3)).sum::<f64>();
    let max_x_err = (0..5)
        .map(|j| (x[j] - x_exact[j]).abs())
        .fold(0.0_f64, f64::max);
    let f_err = (f0_final - f_exact).abs();
    assert!(max_x_err < 1e-3 && f_err < 1e-4 && g_final <= 1e-6);

    json!({
        "x_computed": x,
        "x_exact": x_exact,
        "f0_computed": f0_final,
        "f0_exact": f_exact,
        "f_err": f_err,
        "max_x_err": max_x_err,
        "g_final": g_final,
        "iterations": history_iter.len(),
        "history_iter": history_iter,
        "history_f0": history_f0,
        "history_g": history_g
    })
}

fn run_rosenbrock_100d() -> serde_json::Value {
    let n = 100usize;
    let mut x0 = vec![1.0; n];
    for i in (0..n).step_by(2) {
        x0[i] = -1.2;
    }

    let opt = LbfgsbOptimizer::new(LbfgsbConfig {
        memory: 15,
        max_iters: 2000,
        grad_tol: 1e-10,
        f_tol: 0.0,
        record_history: true,
        ..Default::default()
    })
    .unwrap();

    let res = opt
        .minimize_unconstrained(&x0, |x| {
            let mut f = 0.0;
            let mut g = vec![0.0; n];
            for i in 0..(n - 1) {
                let a = 1.0 - x[i];
                let b = x[i + 1] - x[i] * x[i];
                f += a * a + 100.0 * b * b;
                g[i] += -2.0 * a - 400.0 * x[i] * b;
                g[i + 1] += 200.0 * b;
            }
            Ok((f, g))
        })
        .unwrap();

    let err_inf = res
        .x
        .iter()
        .map(|&xi| (xi - 1.0).abs())
        .fold(0.0_f64, f64::max);
    assert!(res.converged && res.f_val < 1e-10 && err_inf < 1e-5);

    let history_iter: Vec<usize> = res.history.iter().map(|r| r.iter).collect();
    let history_f_val: Vec<f64> = res.history.iter().map(|r| r.f_val).collect();
    let history_grad_norm: Vec<f64> = res.history.iter().map(|r| r.grad_norm).collect();

    json!({
        "dim": n,
        "converged": res.converged,
        "iterations": res.iterations,
        "func_evals": res.func_evals,
        "f_val": res.f_val,
        "grad_norm": res.grad_norm,
        "err_inf": err_inf,
        "history_iter": history_iter,
        "history_f_val": history_f_val,
        "history_grad_norm": history_grad_norm
    })
}

fn run_dfo_calibration() -> serde_json::Value {
    let a = 1.0_f64;
    let b = 2.0_f64;
    let radii = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0];
    let true_e_gpa = 210.0_f64;
    let true_nu = 0.28_f64;
    let true_p = 125.0_f64;
    let true_reg_bound = 0.2_f64;

    let obs_ur: Vec<f64> = radii
        .iter()
        .map(|&r| lame_exact_plane_strain(r, a, b, true_p, true_e_gpa * 1e3, true_nu).0)
        .collect();
    let obs_st: Vec<f64> = radii
        .iter()
        .map(|&r| lame_exact_plane_strain(r, a, b, true_p, true_e_gpa * 1e3, true_nu).2)
        .collect();

    let lower = [1.0, 0.15, 0.5, 0.2];
    let upper = [3.5, 0.45, 2.0, 1.0];
    let x0_cal = [1.5, 0.35, 0.9, 0.7];

    let calib_obj = |theta: &[f64]| -> kernel::telemetry::KernelResult<f64> {
        let e_mpa = theta[0] * 1e5;
        let nu_val = theta[1];
        let p_val = theta[2] * 100.0;
        let reg = theta[3];
        let mut loss = 0.0;
        for (k, &r) in radii.iter().enumerate() {
            let (ur, _, st) = lame_exact_plane_strain(r, a, b, p_val, e_mpa, nu_val);
            let du = (ur - obs_ur[k]) / obs_ur[0];
            let ds = (st - obs_st[k]) / obs_st[0];
            loss += du * du + ds * ds;
        }
        loss += 0.1 * reg * reg;
        Ok(loss)
    };

    let nm = NelderMeadOptimizer::new(NelderMeadConfig {
        max_iters: 6000,
        max_evals: 25_000,
        x_tol: 1e-9,
        f_tol: 1e-12,
        adaptive: true,
        record_history: true,
        ..Default::default()
    })
    .unwrap();
    let powell = PowellOptimizer::new(PowellConfig {
        max_iters: 500,
        max_evals: 25_000,
        x_tol: 1e-8,
        f_tol: 1e-12,
        line_tol: 1e-10,
        record_history: true,
        ..Default::default()
    })
    .unwrap();

    let nm_cal = nm.minimize(&x0_cal, &lower, &upper, calib_obj).unwrap();
    let pw_cal = powell.minimize(&x0_cal, &lower, &upper, calib_obj).unwrap();
    assert!(nm_cal.converged && pw_cal.converged);

    let to_phys = |x: &[f64]| vec![x[0] * 100.0, x[1], x[2] * 100.0, x[3]];
    let nm_phys = to_phys(&nm_cal.x);
    let pw_phys = to_phys(&pw_cal.x);

    json!({
        "param_names": ["E_GPa", "nu", "p_i_MPa", "reg_active_bound"],
        "true_params": [true_e_gpa, true_nu, true_p, true_reg_bound],
        "lower_bounds": [100.0, 0.15, 50.0, 0.2],
        "upper_bounds": [350.0, 0.45, 200.0, 1.0],
        "nm_recovered": nm_phys,
        "nm_evals": nm_cal.func_evals,
        "nm_f_val": nm_cal.f_val,
        "nm_history_iter": nm_cal.history.iter().map(|r| r.iter).collect::<Vec<_>>(),
        "nm_history_f_best": nm_cal.history.iter().map(|r| r.f_best).collect::<Vec<_>>(),
        "powell_recovered": pw_phys,
        "powell_evals": pw_cal.func_evals,
        "powell_f_val": pw_cal.f_val,
        "powell_history_iter": pw_cal.history.iter().map(|r| r.iter).collect::<Vec<_>>(),
        "powell_history_f_best": pw_cal.history.iter().map(|r| r.f_best).collect::<Vec<_>>()
    })
}

fn main() {
    let t0 = Instant::now();
    let json_path = parse_json_arg();

    let mbb = run_mbb_simp();
    let svanberg = run_svanberg_5bar();
    let rosen = run_rosenbrock_100d();
    let dfo = run_dfo_calibration();
    let runtime_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 15: Pure-L2 Optimization (MBB SIMP, Svanberg MMA, 100D L-BFGS-B, DFO) ===");
    println!(
        "  [1] 2D MBB SIMP (30x10 Quad4 + MMA)   : iters={}, c={:.2}->{:.2} (-{:.1}%), V={:.4}, crisp={:.1}%",
        mbb["iterations"],
        mbb["initial_compliance"].as_f64().unwrap(),
        mbb["final_compliance"].as_f64().unwrap(),
        mbb["reduction_pct"].as_f64().unwrap(),
        mbb["final_volfrac"].as_f64().unwrap(),
        mbb["crisp_ratio_pct"].as_f64().unwrap()
    );
    println!(
        "  [2] Svanberg (1987) 5-Bar Cantilever  : iters={}, f0={:.6} (exact {:.6}), max_x_err={:.2e}",
        svanberg["iterations"],
        svanberg["f0_computed"].as_f64().unwrap(),
        svanberg["f0_exact"].as_f64().unwrap(),
        svanberg["max_x_err"].as_f64().unwrap()
    );
    println!(
        "  [3] 100D Rosenbrock L-BFGS-B          : iters={}, f={:.2e}, ||g||_inf={:.2e}, ||x-1||_inf={:.2e}",
        rosen["iterations"],
        rosen["f_val"].as_f64().unwrap(),
        rosen["grad_norm"].as_f64().unwrap(),
        rosen["err_inf"].as_f64().unwrap()
    );
    println!(
        "  [4] DFO Box-Constrained Lamé Calib    : NM({} evals, E={:.2} GPa) | Powell({} evals, E={:.2} GPa)",
        dfo["nm_evals"],
        dfo["nm_recovered"][0].as_f64().unwrap(),
        dfo["powell_evals"],
        dfo["powell_recovered"][0].as_f64().unwrap()
    );
    println!("  Total runtime: {:.1} ms", runtime_ms);

    if let Some(out_path) = json_path {
        let payload = json!({
            "example": "ex15_l2_optim_simp_mma",
            "title": "L2 Optimization: MBB SIMP Topology, Svanberg MMA, 100D L-BFGS-B & DFO",
            "category": "L2-Optim",
            "runtime_ms": runtime_ms,
            "summary": {
                "mbb_compliance_reduction_pct": mbb["reduction_pct"],
                "mbb_final_volfrac": mbb["final_volfrac"],
                "svanberg_max_x_err": svanberg["max_x_err"],
                "rosenbrock_100d_f_val": rosen["f_val"],
                "dfo_nm_evals": dfo["nm_evals"],
                "dfo_powell_evals": dfo["powell_evals"]
            },
            "plot_data": {
                "mbb_simp": mbb,
                "svanberg_5bar": svanberg,
                "rosenbrock_100d": rosen,
                "dfo_calibration": dfo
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
