//! Golden Verification Benchmarks for Pure-L2 Mathematical Optimization (`plugin_solvers::optim`).
//!
//! 1. 100D Chained Extended Rosenbrock via L-BFGS-B (`f(x*) < 1e-10`, `||x* - 1||_inf < 1e-5`).
//! 2. Box-constrained convex quadratic with simultaneous active lower & upper bounds (`||pg||_inf < 1e-8`).
//! 3. Svanberg (1987) Canonical 5-Bar Cantilever Beam MMA analytical benchmark (`|x_i - x_i*| < 1e-3`, `g(x*) <= 1e-6`).
//! 4. End-to-End 2D MBB Beam SIMP Topology Optimization coupling L4 FEM 2D Quad4 assembly
//!    (`fem_ir::builtin::generate_quad4_grid`, `plugin_materials::Elastic`, `plugin_fem::quad4_element_stiffness`,
//!    `plugin_fem::SparseMatrixBuilder`) + L2 `SpcEliminationPass` + L2 `FaerLltSolver` (reused symbolic factor)
//!    + L2 `MmaOptimizer` + conic density sensitivity filter.

use std::sync::Arc;

use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, Stress,
};
use fem_ir::builtin::generate_quad4_grid;
use fem_ir::{PropertyId, RecoveryStack, ReducedSystem, SystemPass, SystemSolution};
use kernel::data_plane::MatrixStorage;
use kernel::operator::{MicroPipeline, OperatorRegistry, PipelineStep};
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PrecondRequirement, Symmetry, SystemProperties,
};
use kernel::session::CancellationToken;
use kernel::state_bag::StateBag;
use plugin_fem::{quad4_element_stiffness, quad4_gauss_points, SparseMatrixBuilder};
use plugin_materials::Elastic;
use plugin_solvers::{
    projected_gradient_norm, register_math_operators, FaerLltConfig, FaerLltSolver, LbfgsbConfig,
    LbfgsbOptimizer, MmaConfig, MmaOptimizer, MmaResultArtifact, MmaStepInput,
    MmaStepInputArtifact, OptimObjective, OptimProblemArtifact, OptimResultArtifact,
    SpcEliminationPass, OPTIM_LBFGSB_ID, OPTIM_MMA_ID,
};
use serde_json::json;

/// 1. 100D Chained Extended Rosenbrock via L-BFGS-B.
///
/// Objective: `f(x) = sum_{i=0}^{n-2} [ 100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2 ]`, `n = 100`.
/// Unique global minimum at `x* = (1, ..., 1)` with `f(x*) = 0`.
#[test]
fn golden_lbfgsb_100d_extended_rosenbrock() {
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
        ..Default::default()
    })
    .expect("valid L-BFGS-B config");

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
        .expect("L-BFGS-B minimize succeeded");

    let err_inf = res
        .x
        .iter()
        .map(|&xi| (xi - 1.0).abs())
        .fold(0.0_f64, f64::max);

    eprintln!(
        "[golden_lbfgsb_100d_rosenbrock] converged={} iters={} evals={} f={:.3e} ||g||_inf={:.3e} ||x-1||_inf={:.3e}",
        res.converged, res.iterations, res.func_evals, res.f_val, res.grad_norm, err_inf
    );

    assert!(res.converged, "100D Rosenbrock must converge");
    assert!(
        res.f_val < 1e-10,
        "100D Rosenbrock f(x*) = {:.3e} >= 1e-10",
        res.f_val
    );
    assert!(
        err_inf < 1e-5,
        "100D Rosenbrock ||x* - 1||_inf = {:.3e} >= 1e-5",
        err_inf
    );
    assert!(!res.history.is_empty());
}

/// 2. Box-constrained strictly convex quadratic with active lower bounds, active upper bounds,
///    and free interior coordinates simultaneously.
#[test]
fn golden_lbfgsb_box_constrained_convex_quadratic_kkt() {
    let n = 20usize;
    // SPD tridiagonal Hessian Q: diag = 4, off-diag = -1
    let eval_quad = |x: &[f64]| -> (f64, Vec<f64>) {
        // Linear term b chosen so unconstrained optimum crosses both lower and upper bounds
        let mut qx = vec![0.0; n];
        for i in 0..n {
            qx[i] = 4.0 * x[i];
            if i > 0 {
                qx[i] -= x[i - 1];
            }
            if i + 1 < n {
                qx[i] -= x[i + 1];
            }
        }
        let mut f = 0.0;
        let mut g = vec![0.0; n];
        for i in 0..n {
            let bi = match i % 3 {
                0 => -10.0, // pushes toward lower bound
                1 => 10.0,  // pushes toward upper bound
                _ => 0.4 * ((i as f64) - 9.5) / 10.0, // stays strictly interior
            };
            f += 0.5 * x[i] * qx[i] - bi * x[i];
            g[i] = qx[i] - bi;
        }
        (f, g)
    };

    let lower = vec![-1.0; n];
    let upper = vec![1.0; n];
    let x0 = vec![0.0; n];

    let opt = LbfgsbOptimizer::new(LbfgsbConfig {
        memory: 10,
        max_iters: 500,
        grad_tol: 1e-11,
        ..Default::default()
    })
    .unwrap();

    let res = opt
        .minimize(&x0, &lower, &upper, |x| Ok(eval_quad(x)))
        .unwrap();

    // Independent KKT verification:
    let (_, g_final) = eval_quad(&res.x);
    let kkt_pg = projected_gradient_norm(&res.x, &g_final, &lower, &upper);
    let mut n_active_lo = 0usize;
    let mut n_active_hi = 0usize;
    let mut n_free = 0usize;
    for i in 0..n {
        assert!(res.x[i] >= lower[i] - 1e-15 && res.x[i] <= upper[i] + 1e-15);
        if (res.x[i] - lower[i]).abs() <= 1e-10 {
            n_active_lo += 1;
            assert!(
                g_final[i] >= -1e-8,
                "Active lower bound KKT sign violated at i={i}: g={}",
                g_final[i]
            );
        } else if (res.x[i] - upper[i]).abs() <= 1e-10 {
            n_active_hi += 1;
            assert!(
                g_final[i] <= 1e-8,
                "Active upper bound KKT sign violated at i={i}: g={}",
                g_final[i]
            );
        } else {
            n_free += 1;
            assert!(
                g_final[i].abs() < 1e-8,
                "Interior coordinate KKT stationarity violated at i={i}: g={}",
                g_final[i]
            );
        }
    }

    eprintln!(
        "[golden_lbfgsb_box_quad] converged={} iters={} f={:.6} kkt_pg={:.3e} active_lo={} active_hi={} free={}",
        res.converged, res.iterations, res.f_val, kkt_pg, n_active_lo, n_active_hi, n_free
    );

    assert!(res.converged);
    assert!(kkt_pg < 1e-8, "KKT projected gradient {:.3e} >= 1e-8", kkt_pg);
    assert!(n_active_lo >= 5, "Expected active lower bounds, got {n_active_lo}");
    assert!(n_active_hi >= 5, "Expected active upper bounds, got {n_active_hi}");
    assert!(n_free >= 4, "Expected strictly interior coordinates, got {n_free}");
}

/// 3. Svanberg (1987) Canonical 5-Bar Cantilever Beam MMA analytical benchmark.
///
/// Minimize `f0(x) = 0.0624 * sum_{j=1..5} x_j`
/// Subject to `g(x) = 61/x_1^3 + 37/x_2^3 + 19/x_3^3 + 7/x_4^3 + 1/x_5^3 - 1 <= 0`,
/// `0.01 <= x_j <= 10.0`, initial guess `x^(0) = [5, 5, 5, 5, 5]`.
///
/// Exact closed-form KKT solution:
/// `x_j* = kappa * a_j^(1/4)` with `kappa = (sum a_j^(1/4))^(1/3)`,
/// `x* = [6.0160, 5.3092, 4.4943, 3.5015, 2.1527]`, `f0(x*) = 1.339956`.
#[test]
fn golden_mma_svanberg_1987_5bar_cantilever_beam() {
    let a = [61.0_f64, 37.0, 19.0, 7.0, 1.0];
    let c_w = 0.0624_f64;

    // Exact analytical KKT solution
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
    .expect("valid MMA config");

    let x0 = vec![5.0; 5];
    let x_min = vec![0.01; 5];
    let x_max = vec![10.0; 5];

    let run = mma
        .optimize(&x0, &x_min, &x_max, 120, 1e-7, 1e-6, |x| {
            let f0 = c_w * x.iter().sum::<f64>();
            let df0 = vec![c_w; 5];
            let mut g_val = -1.0;
            let mut dg = vec![0.0; 5];
            for j in 0..5 {
                let xj3 = x[j] * x[j] * x[j];
                let xj4 = xj3 * x[j];
                g_val += a[j] / xj3;
                dg[j] = -3.0 * a[j] / xj4;
            }
            Ok((f0, df0, vec![g_val], vec![dg]))
        })
        .expect("MMA Svanberg 5-bar succeeded");

    let max_x_err = (0..5)
        .map(|j| (run.x[j] - x_exact[j]).abs())
        .fold(0.0_f64, f64::max);
    let f_err = (run.f0 - f_exact).abs();

    eprintln!(
        "[golden_mma_svanberg_5bar] converged={} iters={} f0={:.6} (exact={:.6}, err={:.3e}) g={:.3e} max_x_err={:.3e} x={:.4?}",
        run.converged, run.iterations, run.f0, f_exact, f_err, run.g[0], max_x_err, run.x
    );

    assert!(
        max_x_err < 1e-3,
        "5-bar x error {:.3e} >= 1e-3 (got {:?}, exact {:?})",
        max_x_err,
        run.x,
        x_exact
    );
    assert!(
        f_err < 1e-4,
        "5-bar objective error {:.3e} >= 1e-4 (got {}, exact {})",
        f_err,
        run.f0,
        f_exact
    );
    assert!(
        run.g[0] <= 1e-6,
        "5-bar constraint violation g(x*) = {:.3e} > 1e-6",
        run.g[0]
    );
}

/// 4. End-to-End 2D MBB Beam SIMP Topology Optimization coupling:
///    - L4 FEM 2D Quad4 mesh (`generate_quad4_grid`) & element stiffness (`quad4_element_stiffness`, `SparseMatrixBuilder`)
///    - L3 Material constitutive tangent (`plugin_materials::Elastic`, PlaneStress E=1, nu=0.3)
///    - L2 Algebraic elimination (`SpcEliminationPass`) + sparse Cholesky (`FaerLltSolver` with symbolic factor reuse)
///    - L2 Optimization (`MmaOptimizer`) + conic density sensitivity filter (`r_min = 1.5`).
#[test]
fn golden_mbb_beam_2d_simp_topology_optimization() {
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

    // 1. Build structured 2D Quad4 mesh via L4 fem-ir
    let mesh = generate_quad4_grid(lx, ly, nx, ny, PropertyId(1)).expect("generate quad4 grid");
    let block = &mesh.blocks[0];
    let n_elems = block.num_elems();
    let n_nodes = mesh.coords.len();
    let n_dofs = 2 * n_nodes;
    assert_eq!(n_elems, nx * ny);

    // 2. Obtain PlaneStress 6x6 constitutive tangent from L3 Elastic model
    let elastic = Elastic::try_new(e0, nu).expect("valid Elastic");
    let mut stresses = [Stress::ZERO];
    let mut tangents = [[0.0_f64; 36]];
    let zero_strain = [EngineeringStrain::ZERO];
    let batch_in = ConstitutiveBatchInput {
        mode: AnalysisMode::PlaneStress { thickness },
        strains: &zero_strain,
        committed_state: None,
    };
    let mut batch_out = ConstitutiveBatchOutput {
        stresses: &mut stresses,
        tangents: Some(&mut tangents),
        trial_state: None,
    };
    elastic
        .evaluate_batch(&batch_in, &mut batch_out)
        .expect("Elastic tangent evaluation");
    let d_gp = [tangents[0]; 4];

    // 3. Precompute L4 Quad4 solid element stiffness K_e^0, element DOF maps, and centroids
    let mut elem_ke0: Vec<[[f64; 8]; 8]> = Vec::with_capacity(n_elems);
    let mut elem_dofs: Vec<[usize; 8]> = Vec::with_capacity(n_elems);
    let mut centroids: Vec<[f64; 2]> = Vec::with_capacity(n_elems);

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
        let gps = quad4_gauss_points(&xy, None, None).expect("quad4 gauss points");
        let ke = quad4_element_stiffness(&gps, &d_gp, thickness, true)
            .expect("quad4 element stiffness");
        elem_ke0.push(ke);
        elem_dofs.push(dofs);
        centroids.push([0.25 * cx, 0.25 * cy]);
    }

    // 4. Conic density filter weights: rho_phys[e] = sum_k w[e][k] * rho[k]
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

    // 5. Half-MBB boundary conditions & load:
    //    - Left edge (x = 0): symmetry roller ux = 0
    //    - Bottom-right corner (x = lx, y = 0): uy = 0
    //    - Top-left corner (x = 0, y = ly): Fy = -1.0
    let n_nodes_x = nx + 1;
    let mut prescribed = Vec::new();
    for j in 0..=ny {
        let left_nid = j * n_nodes_x;
        prescribed.push((2 * left_nid, 0.0));
    }
    let bottom_right_nid = nx;
    prescribed.push((2 * bottom_right_nid + 1, 0.0));
    let spc_pass = Arc::new(SpcEliminationPass::try_new(prescribed).expect("SPC pass"));

    let mut f_ext = vec![0.0; n_dofs];
    let top_left_nid = ny * n_nodes_x;
    f_ext[2 * top_left_nid + 1] = -1.0;

    // 6. Initialize L2 FaerLltSolver + L2 MmaOptimizer
    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .expect("FaerLltSolver");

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
    .expect("MmaOptimizer");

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

    let max_iters = 70usize;
    for iter in 0..max_iters {
        // Apply density filter: rho_phys = W * rho
        let mut rho_phys = vec![0.0; n_elems];
        for e in 0..n_elems {
            let mut sum = 0.0;
            for &(k, w) in &filter_rows[e] {
                sum += w * rho[k];
            }
            rho_phys[e] = sum;
        }

        // Assemble global stiffness via L4 SparseMatrixBuilder with SIMP E(rho_phys)
        let mut builder = SparseMatrixBuilder::with_capacity(
            n_dofs,
            n_dofs,
            MatrixStorage::SymmetricLower,
            n_elems * 36,
        );
        for e in 0..n_elems {
            let stiffness_scale = e_min + rho_phys[e].powf(penal) * (e0 - e_min);
            let mut ke_scaled = [[0.0_f64; 8]; 8];
            for r in 0..8 {
                for c in 0..8 {
                    ke_scaled[r][c] = stiffness_scale * elem_ke0[e][r][c];
                }
            }
            builder.add_element_matrix_8x8(&elem_dofs[e], &ke_scaled);
        }
        let k_glob = builder.freeze().expect("freeze global stiffness");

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

        let (reduced, undo_token) = spc_pass.forward(sys).expect("SPC forward");

        // Reuse L2 symbolic factorization across all SIMP iterations (pattern is invariant)!
        if cached_sym.is_none() {
            cached_sym = Some(
                llt.analyze_typed(&reduced.matrix.pattern(), reduced.versions.pattern)
                    .expect("LLT symbolic analyze"),
            );
            cached_sym_version = reduced.versions;
        } else {
            cached_sym_version = cached_sym_version.bump_numeric();
        }
        let sym = cached_sym.as_ref().unwrap();
        let fac = llt
            .factorize_typed(sym, &reduced.matrix, cached_sym_version.numeric)
            .expect("LLT numeric factorize");
        let mut u_red = vec![0.0; reduced.active_dof_count];
        fac.solve_with_stats(&reduced.rhs, &mut u_red)
            .expect("LLT triangular solve");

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
            .expect("SPC recovery");
        let u = &recovered.u;

        // Compute compliance c = f^T u and exact adjoint sensitivities dc/d(rho_phys)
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

        // Volume constraint g(rho) = mean(rho_phys) / volfrac - 1 <= 0
        let cur_volfrac = rho_phys.iter().sum::<f64>() / (n_elems as f64);
        let g_vol = cur_volfrac / volfrac - 1.0;
        let dg_drho_phys = vec![1.0 / (n_elems as f64 * volfrac); n_elems];

        // Consistent adjoint filter chain rule: df/drho = W^T * (df/drho_phys)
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

        // Scale objective by 1/initial_compliance for well-conditioned O(1) MMA step
        let inv_c0 = 1.0 / initial_compliance;
        let df0_scaled: Vec<f64> = dc_drho.iter().map(|&v| v * inv_c0).collect();

        let step_in = MmaStepInput {
            x: rho.clone(),
            x_min: x_min.clone(),
            x_max: x_max.clone(),
            f0: compliance * inv_c0,
            df0_dx: df0_scaled,
            g: vec![g_vol],
            dg_dx: vec![dg_drho],
        };
        let step_res = mma.step(&step_in).expect("MMA step");
        rho = step_res.x_next;
        version = version.bump_numeric();

        if iter >= 20 && step_res.step_norm < 1e-3 {
            break;
        }
    }

    let reduction_pct = 100.0 * (initial_compliance - final_compliance) / initial_compliance;
    let solid_or_void_count = final_rho_phys
        .iter()
        .filter(|&&r| r >= 0.8 || r <= 0.2)
        .count();
    let crisp_ratio = (solid_or_void_count as f64) / (n_elems as f64);
    let m_nd = final_rho_phys
        .iter()
        .map(|&r| 4.0 * r * (1.0 - r))
        .sum::<f64>()
        / (n_elems as f64);

    eprintln!(
        "[golden_mbb_simp_2d] mesh={}x{} c0={:.4} c_final={:.4} reduction={:.2}% volfrac={:.6} (target={:.2}) crisp_ratio={:.2}% M_nd={:.4}",
        nx, ny, initial_compliance, final_compliance, reduction_pct, final_volfrac, volfrac, 100.0 * crisp_ratio, m_nd
    );

    assert!(
        final_compliance < 0.70 * initial_compliance,
        "Compliance must decrease by >30%: c0={initial_compliance:.4}, c_final={final_compliance:.4} ({reduction_pct:.2}%)"
    );
    assert!(
        (final_volfrac - volfrac).abs() < 1e-3,
        "Final volume fraction {final_volfrac:.6} must be within 1e-3 of {volfrac}"
    );
    assert!(
        crisp_ratio > 0.60,
        "Expected clean solid/void topology (>60% elements in [0,0.2] U [0.8,1]), got {:.2}% (M_nd={:.4})",
        100.0 * crisp_ratio,
        m_nd
    );
}

/// 5. Pure-L2 MicroPipeline integration test for `optim.lbfgsb` and `optim.mma` operators.
#[test]
fn golden_l2_optim_micro_operators_pipeline() {
    struct SphereObj;
    impl OptimObjective for SphereObj {
        fn eval(&self, x: &[f64]) -> kernel::telemetry::KernelResult<(f64, Vec<f64>)> {
            let f = x
                .iter()
                .enumerate()
                .map(|(i, &xi)| 0.5 * (xi - (i as f64 - 2.0)).powi(2))
                .sum();
            let g = x
                .iter()
                .enumerate()
                .map(|(i, &xi)| xi - (i as f64 - 2.0))
                .collect();
            Ok((f, g))
        }
    }

    let mut reg = OperatorRegistry::with_core_builtins();
    register_math_operators(&mut reg);

    let mut bag = StateBag::new();
    bag.insert(
        "optim.problem",
        Arc::new(OptimProblemArtifact {
            x0: vec![0.0; 5],
            lower: vec![-1.0; 5],
            upper: vec![1.0; 5],
            objective: Arc::new(SphereObj),
        }),
    );

    let mut pipe = MicroPipeline::new("optim_lbfgsb_golden");
    pipe.push(
        PipelineStep::new("run", OPTIM_LBFGSB_ID).with_params(json!({ "grad_tol": 1e-11 })),
    );
    let cancel = CancellationToken::new();
    let out = pipe.execute(&reg, &mut bag, &cancel).unwrap();
    assert_eq!(out["run"]["converged"], json!(true));
    let res = bag.get::<OptimResultArtifact>("optim.result").unwrap();
    let expected = [-1.0, -1.0, 0.0, 1.0, 1.0];
    for i in 0..5 {
        assert!((res.0.x[i] - expected[i]).abs() < 1e-10);
    }

    // Stateful `optim.mma` micro-operator running 30 outer iterations
    let mut mma_pipe = MicroPipeline::new("optim_mma_golden");
    mma_pipe.push(
        PipelineStep::new("step", OPTIM_MMA_ID).with_params(json!({ "move_limit": 0.5 })),
    );
    let mut x = vec![5.0_f64; 5];
    let a = [61.0_f64, 37.0, 19.0, 7.0, 1.0];
    for _ in 0..60 {
        let mut g_val = -1.0;
        let mut dg = vec![0.0; 5];
        for j in 0..5 {
            g_val += a[j] / x[j].powi(3);
            dg[j] = -3.0 * a[j] / x[j].powi(4);
        }
        bag.insert(
            "optim.mma_input",
            Arc::new(MmaStepInputArtifact(MmaStepInput {
                x: x.clone(),
                x_min: vec![0.01; 5],
                x_max: vec![10.0; 5],
                f0: 0.0624 * x.iter().sum::<f64>(),
                df0_dx: vec![0.0624; 5],
                g: vec![g_val],
                dg_dx: vec![dg],
            })),
        );
        mma_pipe.execute(&reg, &mut bag, &cancel).unwrap();
        x = bag
            .get::<MmaResultArtifact>("optim.mma_result")
            .unwrap()
            .0
            .x_next
            .clone();
    }
    let f_final = 0.0624 * x.iter().sum::<f64>();
    assert!(
        (f_final - 1.339956).abs() < 1e-3,
        "optim.mma micro-operator 5-bar f_final = {f_final}"
    );
}
