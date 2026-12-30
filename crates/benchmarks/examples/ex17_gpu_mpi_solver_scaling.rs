//! Example 17: High-Performance Sparse Solvers — 103,823-DOF (47^3) 3D SPD Scaling
//! (CPU PCG+SA-AMG vs Vulkan GPU FP64 Jacobi / Chebyshev Poly / MixedFp32Fp64),
//! 3-Stage `faer_llt` Multi-RHS Reuse & `solver.auto` Deceptive Indefinite Fallback.
//!
//! Run:
//!   cargo run --release --locked -p benchmarks --example ex17_gpu_mpi_solver_scaling
//!   cargo run --release --locked -p benchmarks --example ex17_gpu_mpi_solver_scaling -- --json /tmp/ex17.json

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use control::{
    builtin_operator_registry, LinearSolutionArtifact, OperatorContext, OperatorRegistry,
    ReducedSystemArtifact, StateBag,
};
use fem_ir::ReducedSystem;
use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PrecondRequirement, Symmetry, SystemProperties,
};
use kernel::session::CancellationToken;
use kits::algebra::{IterativeLinearSolver, Preconditioner};
use plugin_solvers::{
    probe_vulkan_gpus, AmgConfig, AmgPrecondPlugin, GpuPrecisionMode, GpuPrecondKind,
    KrystPcgConfig, KrystPcgSolver, VulkanPcgConfig, VulkanPcgSolver,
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

fn build_3d_poisson_csc_fast(m: usize) -> CscMatrix {
    let n = m * m * m;
    let m2 = m * m;
    let mut col_ptrs = Vec::with_capacity(n + 1);
    let mut row_indices = Vec::with_capacity(n * 4);
    let mut values = Vec::with_capacity(n * 4);
    col_ptrs.push(0);

    for z in 0..m {
        for y in 0..m {
            for x in 0..m {
                let col = (z * m + y) * m + x;
                row_indices.push(col);
                values.push(6.0);
                if x + 1 < m {
                    row_indices.push(col + 1);
                    values.push(-1.0);
                }
                if y + 1 < m {
                    row_indices.push(col + m);
                    values.push(-1.0);
                }
                if z + 1 < m {
                    row_indices.push(col + m2);
                    values.push(-1.0);
                }
                col_ptrs.push(row_indices.len());
            }
        }
    }
    CscMatrix::try_new(
        n,
        n,
        MatrixStorage::SymmetricLower,
        DeviceKind::Cpu,
        col_ptrs,
        row_indices,
        values,
    )
    .unwrap()
}

fn build_2d_poisson_csc(nx: usize, ny: usize) -> CscMatrix {
    let n = nx * ny;
    let mut triplets = Vec::with_capacity(n * 3);
    for j in 0..ny {
        for i in 0..nx {
            let k = j * nx + i;
            triplets.push((k, k, 4.0));
            if i + 1 < nx {
                triplets.push((k + 1, k, -1.0));
            }
            if j + 1 < ny {
                triplets.push((k + nx, k, -1.0));
            }
        }
    }
    CscMatrix::from_triplets(n, n, MatrixStorage::SymmetricLower, &triplets).unwrap()
}

fn rel_residual_l2(a: &CscMatrix, u: &[f64], b: &[f64], b_norm: f64) -> f64 {
    let mut ax = vec![0.0_f64; b.len()];
    a.spmv(u, &mut ax).unwrap();
    let r_norm = b
        .iter()
        .zip(&ax)
        .map(|(bi, yi)| (bi - yi).powi(2))
        .sum::<f64>()
        .sqrt();
    r_norm / b_norm
}

/// Real PCG residual trace using the exact constructed `AmgPrecondPlugin`.
fn trace_pcg_amg_residual_history(
    a: &CscMatrix,
    amg: &AmgPrecondPlugin,
    b: &[f64],
    b_norm: f64,
    tol: f64,
    max_iters: usize,
) -> (Vec<usize>, Vec<f64>) {
    let n = b.len();
    let mut x = vec![0.0_f64; n];
    let mut r = b.to_vec();
    let mut z = vec![0.0_f64; n];
    amg.apply(&r, &mut z).unwrap();
    let mut p = z.clone();
    let mut ap = vec![0.0_f64; n];
    let mut rz: f64 = r.iter().zip(&z).map(|(ri, zi)| ri * zi).sum();

    let mut iters = vec![0usize];
    let mut rel_res = vec![1.0_f64];

    for k in 1..=max_iters {
        a.spmv(&p, &mut ap).unwrap();
        let pap: f64 = p.iter().zip(&ap).map(|(pi, api)| pi * api).sum();
        if pap <= 0.0 {
            break;
        }
        let alpha = rz / pap;
        let mut r_sq = 0.0_f64;
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            r_sq += r[i] * r[i];
        }
        let rr = r_sq.sqrt() / b_norm;
        iters.push(k);
        rel_res.push(rr);
        if rr < tol {
            break;
        }
        amg.apply(&r, &mut z).unwrap();
        let rz_new: f64 = r.iter().zip(&z).map(|(ri, zi)| ri * zi).sum();
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }
    (iters, rel_res)
}

fn call_op(
    registry: &OperatorRegistry,
    op_id: &str,
    bag: &mut StateBag,
    inputs: &[(&str, &str)],
    outputs: &[(&str, &str)],
    params: serde_json::Value,
) -> serde_json::Value {
    let op = registry.get(op_id).expect("operator registered");
    let in_map: BTreeMap<String, String> = inputs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let out_map: BTreeMap<String, String> = outputs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let cancel = CancellationToken::new();
    let mut ctx = OperatorContext::standalone(bag, &in_map, &params, &out_map, &cancel);
    op.execute(&mut ctx).unwrap()
}

fn run_103k_3d_spd_scaling() -> serde_json::Value {
    let m = 47usize; // 47^3 = 103,823 DOFs
    let t_build = Instant::now();
    let a = build_3d_poisson_csc_fast(m);
    let n = a.nrows();
    let nnz_sym = a.nnz();

    let denom = (m + 1) as f64;
    let mut u_exact = vec![0.0_f64; n];
    let mut u_exact_inf = 0.0_f64;
    for z in 0..m {
        let zc = (z + 1) as f64 / denom;
        let sz1 = (PI * zc).sin();
        let sz2 = (2.0 * PI * zc).sin();
        let bz = zc * (1.0 - zc);
        for y in 0..m {
            let yc = (y + 1) as f64 / denom;
            let sy1 = (PI * yc).sin();
            let by = yc * (1.0 - yc);
            for x in 0..m {
                let xc = (x + 1) as f64 / denom;
                let sx1 = (PI * xc).sin();
                let sx2 = (2.0 * PI * xc).sin();
                let bx = xc * (1.0 - xc);
                let val = sx1 * sy1 * sz1 + 0.25 * sx2 * sy1 * sz2 + 32.0 * bx * by * bz;
                u_exact[(z * m + y) * m + x] = val;
                u_exact_inf = u_exact_inf.max(val.abs());
            }
        }
    }
    let mut b = vec![0.0_f64; n];
    a.spmv(&u_exact, &mut b).unwrap();
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

    // 1. CPU PCG + SA-AMG
    let t_amg_setup = Instant::now();
    let amg = Arc::new(
        AmgPrecondPlugin::try_from_csc(
            &a,
            AmgConfig {
                strength_threshold: 0.08,
                max_coarse_size: 128,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let amg_setup_ms = t_amg_setup.elapsed().as_secs_f64() * 1e3;

    let t_amg_solve = Instant::now();
    let pcg = KrystPcgSolver::new(KrystPcgConfig {
        deterministic: false,
    });
    let mut u_amg = vec![0.0_f64; n];
    let st_amg = pcg
        .solve_assembled(&a, Some(amg.clone()), &b, &mut u_amg, 1e-11, 200)
        .unwrap();
    let amg_solve_ms = t_amg_solve.elapsed().as_secs_f64() * 1e3;
    let amg_total_ms = amg_setup_ms + amg_solve_ms;
    let rel_res_amg = rel_residual_l2(&a, &u_amg, &b, b_norm);
    let err_amg = u_amg
        .iter()
        .zip(&u_exact)
        .map(|(u, ue)| (u - ue).abs())
        .fold(0.0_f64, f64::max)
        / u_exact_inf;
    assert!(st_amg.converged && rel_res_amg < 1e-10);

    let (amg_hist_iters, amg_hist_res) =
        trace_pcg_amg_residual_history(&a, &amg, &b, b_norm, 1e-11, 200);

    let mut solvers = vec![json!({
        "name": "CPU PCG + SA-AMG",
        "key": "cpu_pcg_amg",
        "available": true,
        "iterations": st_amg.iterations,
        "setup_or_upload_ms": amg_setup_ms,
        "solve_ms": amg_solve_ms,
        "total_ms": amg_total_ms,
        "rel_residual": rel_res_amg,
        "backward_error": rel_res_amg,
        "sol_err": err_amg,
        "speedup_vs_cpu_total": 1.0,
        "speedup_vs_cpu_solve": 1.0,
        "residual_history": {
            "iters": amg_hist_iters,
            "rel_res": amg_hist_res
        }
    })];

    let mut gpu_device_name = "Unavailable (CPU-only fallback)".to_string();
    let mut gpu_available = false;

    if let Ok(gpus) = probe_vulkan_gpus() {
        if !gpus.is_empty() {
            if let Ok(gpu) = VulkanPcgSolver::try_new(None) {
                gpu_available = true;
                gpu_device_name = gpu.device_info().name.clone();

                let sample_gpu_curve = |cfg: VulkanPcgConfig| -> (Vec<usize>, Vec<f64>) {
                    let mut its = vec![0usize];
                    let mut ress = vec![1.0_f64];
                    let mut u_tmp = vec![0.0_f64; n];
                    for &tol_t in &[1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-11] {
                        u_tmp.fill(0.0);
                        if let Ok(rep) =
                            gpu.solve_csc_with_config(&a, &b, &mut u_tmp, tol_t, 1500, cfg)
                        {
                            let rr = rel_residual_l2(&a, &u_tmp, &b, b_norm);
                            its.push(rep.stats.iterations);
                            ress.push(rr);
                        }
                    }
                    (its, ress)
                };

                if gpu.device_info().shader_float64 {
                    // 2. Vulkan FP64 Jacobi
                    let cfg_jac = VulkanPcgConfig {
                        precond: GpuPrecondKind::Jacobi,
                        precision: GpuPrecisionMode::Fp64,
                        ..Default::default()
                    };
                    let mut u_jac = vec![0.0_f64; n];
                    let rep_jac = gpu
                        .solve_csc_with_config(&a, &b, &mut u_jac, 1e-11, 1500, cfg_jac)
                        .unwrap();
                    let rel_res_jac = rel_residual_l2(&a, &u_jac, &b, b_norm);
                    let err_jac = u_jac
                        .iter()
                        .zip(&u_exact)
                        .map(|(u, ue)| (u - ue).abs())
                        .fold(0.0_f64, f64::max)
                        / u_exact_inf;
                    let (jac_its, jac_res) = sample_gpu_curve(cfg_jac);
                    solvers.push(json!({
                        "name": "Vulkan FP64 Jacobi",
                        "key": "vulkan_fp64_jacobi",
                        "available": true,
                        "iterations": rep_jac.stats.iterations,
                        "setup_or_upload_ms": rep_jac.upload_ms,
                        "solve_ms": rep_jac.solve_ms,
                        "total_ms": rep_jac.upload_ms + rep_jac.solve_ms,
                        "rel_residual": rel_res_jac,
                        "backward_error": rep_jac.backward_error,
                        "sol_err": err_jac,
                        "speedup_vs_cpu_total": amg_total_ms / rep_jac.solve_ms.max(1e-6),
                        "speedup_vs_cpu_solve": amg_solve_ms / rep_jac.solve_ms.max(1e-6),
                        "residual_history": { "iters": jac_its, "rel_res": jac_res }
                    }));

                    // 3. Vulkan FP64 Chebyshev Poly(d=3)
                    let cfg_poly = VulkanPcgConfig {
                        precond: GpuPrecondKind::Polynomial { degree: 3 },
                        precision: GpuPrecisionMode::Fp64,
                        ..Default::default()
                    };
                    let mut u_poly = vec![0.0_f64; n];
                    let rep_poly = gpu
                        .solve_csc_with_config(&a, &b, &mut u_poly, 1e-11, 1500, cfg_poly)
                        .unwrap();
                    let rel_res_poly = rel_residual_l2(&a, &u_poly, &b, b_norm);
                    let err_poly = u_poly
                        .iter()
                        .zip(&u_exact)
                        .map(|(u, ue)| (u - ue).abs())
                        .fold(0.0_f64, f64::max)
                        / u_exact_inf;
                    let (poly_its, poly_res) = sample_gpu_curve(cfg_poly);
                    solvers.push(json!({
                        "name": "Vulkan FP64 Poly(d=3)",
                        "key": "vulkan_fp64_poly3",
                        "available": true,
                        "iterations": rep_poly.stats.iterations,
                        "setup_or_upload_ms": rep_poly.upload_ms,
                        "solve_ms": rep_poly.solve_ms,
                        "total_ms": rep_poly.upload_ms + rep_poly.solve_ms,
                        "rel_residual": rel_res_poly,
                        "backward_error": rep_poly.backward_error,
                        "sol_err": err_poly,
                        "speedup_vs_cpu_total": amg_total_ms / rep_poly.solve_ms.max(1e-6),
                        "speedup_vs_cpu_solve": amg_solve_ms / rep_poly.solve_ms.max(1e-6),
                        "residual_history": { "iters": poly_its, "rel_res": poly_res }
                    }));
                }

                // 4. Vulkan MixedFp32Fp64 Poly(d=3)
                let cfg_mix = VulkanPcgConfig {
                    precond: GpuPrecondKind::Polynomial { degree: 3 },
                    precision: GpuPrecisionMode::MixedFp32Fp64,
                    mixed_inner_tol: 1e-5,
                    max_refinement_iters: 12,
                    ..Default::default()
                };
                let mut u_mix = vec![0.0_f64; n];
                let rep_mix = gpu
                    .solve_csc_with_config(&a, &b, &mut u_mix, 1e-12, 2000, cfg_mix)
                    .unwrap();
                let rel_res_mix = rel_residual_l2(&a, &u_mix, &b, b_norm);
                let err_mix = u_mix
                    .iter()
                    .zip(&u_exact)
                    .map(|(u, ue)| (u - ue).abs())
                    .fold(0.0_f64, f64::max)
                    / u_exact_inf;
                let mut mix_its = vec![0usize];
                let mut mix_res = vec![1.0_f64];
                for max_ref in [1usize, 2, 3, 4] {
                    let mut u_tmp = vec![0.0_f64; n];
                    let c_step = VulkanPcgConfig {
                        max_refinement_iters: max_ref,
                        ..cfg_mix
                    };
                    if let Ok(r_step) =
                        gpu.solve_csc_with_config(&a, &b, &mut u_tmp, 1e-12, 2000, c_step)
                    {
                        mix_its.push(r_step.stats.iterations);
                        mix_res.push(rel_residual_l2(&a, &u_tmp, &b, b_norm));
                    }
                }
                solvers.push(json!({
                    "name": "Vulkan MixedFp32Fp64 Poly(d=3)",
                    "key": "vulkan_mixed_poly3",
                    "available": true,
                    "iterations": rep_mix.stats.iterations,
                    "refinement_iters": rep_mix.refinement_iters,
                    "setup_or_upload_ms": rep_mix.upload_ms,
                    "solve_ms": rep_mix.solve_ms,
                    "total_ms": rep_mix.upload_ms + rep_mix.solve_ms,
                    "rel_residual": rel_res_mix,
                    "backward_error": rep_mix.backward_error,
                    "sol_err": err_mix,
                    "speedup_vs_cpu_total": amg_total_ms / rep_mix.solve_ms.max(1e-6),
                    "speedup_vs_cpu_solve": amg_solve_ms / rep_mix.solve_ms.max(1e-6),
                    "residual_history": { "iters": mix_its, "rel_res": mix_res }
                }));
            }
        }
    }

    json!({
        "grid_m": m,
        "dofs": n,
        "nnz_sym": nnz_sym,
        "build_ms": build_ms,
        "gpu_available": gpu_available,
        "gpu_device": gpu_device_name,
        "solvers": solvers
    })
}

fn run_three_stage_reuse_bench() -> serde_json::Value {
    let registry = builtin_operator_registry();
    let nx = 80usize;
    let ny = 80usize;
    let n = nx * ny;
    let n_cases = 20usize;
    let mat = build_2d_poisson_csc(nx, ny);

    let rhs_cases: Vec<Vec<f64>> = (0..n_cases)
        .map(|k| {
            (0..n)
                .map(|i| 1.0 + 0.5 * ((i as f64 * 0.013 + k as f64 * 0.7).sin()))
                .collect()
        })
        .collect();

    let props = SystemProperties {
        dim: Some((n, n)),
        storage: MatrixStorage::SymmetricLower,
        symmetry: Symmetry::Symmetric,
        expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
        is_saddle_point: false,
        needs_pivoting: NeedsPivoting::No,
        precond_requirement: PrecondRequirement::Any,
        device: DeviceKind::Cpu,
    };

    // Baseline: re-analyze + re-factorize for each RHS
    let t_base = Instant::now();
    let mut base_sols = Vec::with_capacity(n_cases);
    for b in &rhs_cases {
        let mut bag = StateBag::new();
        bag.insert(
            "alg.sys",
            Arc::new(ReducedSystemArtifact(ReducedSystem {
                subcase_id: 1,
                matrix: mat.clone(),
                rhs: b.clone(),
                active_dof_count: n,
                properties: props.clone(),
                versions: VersionChain::new(),
            })),
        );
        call_op(
            &registry,
            "solver.analyze",
            &mut bag,
            &[("algebraic", "alg.sys")],
            &[("symbolic", "alg.sym")],
            json!({ "solver": "faer_llt" }),
        );
        call_op(
            &registry,
            "solver.factorize",
            &mut bag,
            &[("algebraic", "alg.sys"), ("symbolic", "alg.sym")],
            &[("numeric", "alg.num")],
            json!({}),
        );
        call_op(
            &registry,
            "solver.solve",
            &mut bag,
            &[("algebraic", "alg.sys"), ("numeric", "alg.num")],
            &[("solution", "alg.sol")],
            json!({}),
        );
        base_sols.push(
            bag.get::<LinearSolutionArtifact>("alg.sol")
                .unwrap()
                .u_red
                .clone(),
        );
    }
    let baseline_ms = t_base.elapsed().as_secs_f64() * 1e3;

    // 3-Stage Zero-Copy Arc Reuse: 1x analyze + 1x factorize + 20x solve
    let t_reuse = Instant::now();
    let mut bag = StateBag::new();
    let mut ver = VersionChain::new();
    let mut reuse_hits = 0usize;
    let mut max_berr = 0.0_f64;
    let mut reuse_sols = Vec::with_capacity(n_cases);

    for (idx, b) in rhs_cases.iter().enumerate() {
        if idx > 0 {
            ver = ver.bump_rhs_only();
        }
        bag.insert(
            "alg.sys",
            Arc::new(ReducedSystemArtifact(ReducedSystem {
                subcase_id: 1,
                matrix: mat.clone(),
                rhs: b.clone(),
                active_dof_count: n,
                properties: props.clone(),
                versions: ver,
            })),
        );
        if idx == 0 {
            call_op(
                &registry,
                "solver.analyze",
                &mut bag,
                &[("algebraic", "alg.sys")],
                &[("symbolic", "alg.sym")],
                json!({ "solver": "faer_llt" }),
            );
        }
        let rf = call_op(
            &registry,
            "solver.factorize",
            &mut bag,
            &[("algebraic", "alg.sys"), ("symbolic", "alg.sym")],
            &[("numeric", "alg.num")],
            json!({}),
        );
        if rf["reused"] == json!(true) {
            reuse_hits += 1;
        }
        let rs = call_op(
            &registry,
            "solver.solve",
            &mut bag,
            &[("algebraic", "alg.sys"), ("numeric", "alg.num")],
            &[("solution", "alg.sol")],
            json!({}),
        );
        max_berr = max_berr.max(rs["backward_error"].as_f64().unwrap());
        reuse_sols.push(
            bag.get::<LinearSolutionArtifact>("alg.sol")
                .unwrap()
                .u_red
                .clone(),
        );
    }
    let reuse_ms = t_reuse.elapsed().as_secs_f64() * 1e3;

    let mut max_diff = 0.0_f64;
    for (u1, u2) in base_sols.iter().zip(&reuse_sols) {
        for (a, b) in u1.iter().zip(u2) {
            max_diff = max_diff.max((a - b).abs());
        }
    }
    let speedup = baseline_ms / reuse_ms.max(1e-6);
    assert_eq!(reuse_hits, n_cases - 1);
    assert!(max_diff < 1e-12 && max_berr < 1e-12);

    json!({
        "grid": format!("{nx}x{ny}"),
        "dofs": n,
        "nnz_sym": mat.nnz(),
        "load_cases": n_cases,
        "baseline_refactor_ms": baseline_ms,
        "three_stage_reuse_ms": reuse_ms,
        "speedup": speedup,
        "reuse_hits": reuse_hits,
        "max_diff": max_diff,
        "max_backward_error": max_berr
    })
}

fn run_solver_auto_fallback() -> serde_json::Value {
    let registry = builtin_operator_registry();
    let mut cases = Vec::new();

    // Helper to build a ReducedSystem and run solver.select + solver.auto
    let eval_auto = |name: &str,
                     mat: CscMatrix,
                     rhs: Vec<f64>,
                     sym: Symmetry,
                     def: ExpectedDefiniteness,
                     params: serde_json::Value|
     -> (serde_json::Value, Vec<f64>) {
        let n = mat.nrows();
        let storage = mat.storage();
        let mut bag = StateBag::new();
        bag.insert(
            "alg.in",
            Arc::new(ReducedSystemArtifact(ReducedSystem {
                subcase_id: 1,
                matrix: mat,
                rhs,
                active_dof_count: n,
                properties: SystemProperties {
                    dim: Some((n, n)),
                    storage,
                    symmetry: sym,
                    expected_definiteness: def,
                    is_saddle_point: false,
                    needs_pivoting: NeedsPivoting::No,
                    precond_requirement: PrecondRequirement::Any,
                    device: DeviceKind::Cpu,
                },
                versions: VersionChain::new(),
            })),
        );
        let plan = call_op(
            &registry,
            "solver.select",
            &mut bag,
            &[("algebraic", "alg.in")],
            &[("plan", "alg.plan")],
            params.clone(),
        );
        let rep = call_op(
            &registry,
            "solver.auto",
            &mut bag,
            &[("algebraic", "alg.in")],
            &[("plan", "alg.plan"), ("solution", "alg.sol")],
            params,
        );
        let u = bag
            .get::<LinearSolutionArtifact>("alg.sol")
            .unwrap()
            .u_red
            .clone();
        (
            json!({
                "name": name,
                "dofs": n,
                "graph_dim": plan["profile"]["estimated_graph_dim"],
                "planned_primary": plan["primary"]["solver_id"],
                "selected_solver": rep["selected_solver_id"],
                "precond": rep["selected_precond_id"],
                "used_fallback": rep["used_fallback"],
                "backward_error": rep["backward_error"]
            }),
            u,
        )
    };

    // Case 1: 1D Tridiagonal SPD -> faer_llt
    let mut t1 = Vec::new();
    for i in 0..1200 {
        t1.push((i, i, 4.0));
        if i > 0 {
            t1.push((i, i - 1, -1.0));
        }
    }
    let m1 = CscMatrix::from_triplets(1200, 1200, MatrixStorage::SymmetricLower, &t1).unwrap();
    let (c1, _) = eval_auto(
        "1D Beam SPD (1200 DOF)",
        m1,
        vec![1.0; 1200],
        Symmetry::Symmetric,
        ExpectedDefiniteness::PositiveDefinite,
        json!({}),
    );
    cases.push(c1);

    // Case 2: 2D Plate SPD with tight RAM budget -> PCG + SA-AMG
    let m2 = build_2d_poisson_csc(40, 40);
    let rhs2: Vec<f64> = (0..1600).map(|i| 1.0 + 2.0 * (i as f64 / 1600.0)).collect();
    let (c2, _) = eval_auto(
        "2D Plate SPD (1600 DOF, tight RAM)",
        m2,
        rhs2,
        Symmetry::Symmetric,
        ExpectedDefiniteness::PositiveDefinite,
        json!({ "memory_budget_bytes": 4096, "tol": 1e-10 }),
    );
    cases.push(c2);

    // Case 3: Non-symmetric convection-diffusion -> faer_lu
    let mut t3 = Vec::new();
    for i in 0..600 {
        t3.push((i, i, 5.0));
        if i > 0 {
            t3.push((i, i - 1, -2.2));
        }
        if i + 1 < 600 {
            t3.push((i, i + 1, -0.8));
        }
    }
    let m3 = CscMatrix::from_triplets(600, 600, MatrixStorage::General, &t3).unwrap();
    let (c3, _) = eval_auto(
        "Non-Symmetric Conv-Diff (600 DOF)",
        m3,
        vec![1.0; 600],
        Symmetry::Unsymmetric,
        ExpectedDefiniteness::Indefinite,
        json!({}),
    );
    cases.push(c3);

    // Case 4: Deceptive positive-diagonal symmetric INDEFINITE [[1, 3], [3, 1]] (eig = 4, -2)
    // Primary plans Cholesky (faer_llt), factorization fails -> auto-fallback to faer_lu!
    let blocks = 200usize;
    let mut t4 = Vec::with_capacity(blocks * 3);
    for blk in 0..blocks {
        let i0 = 2 * blk;
        let i1 = 2 * blk + 1;
        t4.push((i0, i0, 1.0));
        t4.push((i1, i0, 3.0));
        t4.push((i1, i1, 1.0));
    }
    let m4 =
        CscMatrix::from_triplets(2 * blocks, 2 * blocks, MatrixStorage::SymmetricLower, &t4)
            .unwrap();
    let (mut c4, u4) = eval_auto(
        "Deceptive Indefinite (+diag, 400 DOF)",
        m4,
        vec![4.0; 2 * blocks],
        Symmetry::Symmetric,
        ExpectedDefiniteness::PositiveDefinite,
        json!({}),
    );
    let exact_err = u4.iter().map(|&v| (v - 1.0).abs()).fold(0.0_f64, f64::max);
    assert_eq!(c4["used_fallback"], json!(true));
    assert!(exact_err < 1e-12);
    c4["exact_solution_error"] = json!(exact_err);
    cases.push(c4);

    json!({ "cases": cases })
}

fn main() {
    let t0 = Instant::now();
    let json_path = parse_json_arg();

    let scaling = run_103k_3d_spd_scaling();
    let reuse = run_three_stage_reuse_bench();
    let auto_fb = run_solver_auto_fallback();
    let runtime_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 17: 103k-DOF 3D SPD GPU/CPU Scaling, 3-Stage Reuse & solver.auto Fallback ===");
    println!(
        "  [1] 103,823-DOF (47^3) 3D SPD (GPU: {}):",
        scaling["gpu_device"].as_str().unwrap()
    );
    for s in scaling["solvers"].as_array().unwrap() {
        println!(
            "      {:<30} iters={:<4} solve={:7.2} ms (setup/up={:6.2} ms) rel_res={:.2e} speedup={:.2}x",
            s["name"].as_str().unwrap(),
            s["iterations"],
            s["solve_ms"].as_f64().unwrap(),
            s["setup_or_upload_ms"].as_f64().unwrap(),
            s["rel_residual"].as_f64().unwrap(),
            s["speedup_vs_cpu_total"].as_f64().unwrap()
        );
    }
    println!(
        "  [2] 3-Stage faer_llt Multi-RHS Reuse ({}x{} x {} RHS): {:.1}ms -> {:.1}ms ({:.2}x speedup, {} hits)",
        80,
        80,
        reuse["load_cases"],
        reuse["baseline_refactor_ms"].as_f64().unwrap(),
        reuse["three_stage_reuse_ms"].as_f64().unwrap(),
        reuse["speedup"].as_f64().unwrap(),
        reuse["reuse_hits"]
    );
    println!("  [3] solver.auto Adaptive Routing & Fallback:");
    for c in auto_fb["cases"].as_array().unwrap() {
        println!(
            "      {:<38} primary={:<16} -> selected={:<16} fallback={}",
            c["name"].as_str().unwrap(),
            c["planned_primary"].as_str().unwrap(),
            c["selected_solver"].as_str().unwrap(),
            c["used_fallback"]
        );
    }
    println!("  Total runtime: {:.1} ms", runtime_ms);

    if let Some(out_path) = json_path {
        let payload = json!({
            "example": "ex17_gpu_mpi_solver_scaling",
            "title": "HPC Solvers: 103k-DOF CPU AMG vs Vulkan GPU, 3-Stage Reuse & solver.auto",
            "category": "L2-Solvers-GPU",
            "runtime_ms": runtime_ms,
            "summary": {
                "dofs_3d": scaling["dofs"],
                "gpu_available": scaling["gpu_available"],
                "gpu_device": scaling["gpu_device"],
                "reuse_speedup": reuse["speedup"],
                "deceptive_fallback_triggered": auto_fb["cases"][3]["used_fallback"]
            },
            "plot_data": {
                "scaling_103k": scaling,
                "three_stage_reuse": reuse,
                "solver_auto": auto_fb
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
