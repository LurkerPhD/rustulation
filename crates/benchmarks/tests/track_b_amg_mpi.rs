//! Track B integration & scaling verification suite:
//! 1. Pure-Rust Smoothed Aggregation Algebraic Multigrid (`precond.amg`) mesh-independent
//!    convergence on 2D Poisson (`16x16`, `32x32`, `64x64`), 3D Poisson, and 3D linear
//!    elasticity FEM stiffness matrices, matching direct `FaerLlt` to `< 1e-10`.
//! 2. Out-of-Core (`SolverResourceConfig`) passthrough & `validate_ooc_scratch_dir` on
//!    `FaerLltConfig` / `FaerLuConfig` with 100% serde & literal backward compatibility.
//! 3. Domain Decomposition RCB + Greedy BFS Partitioner (`partition_graph_rcb`), exact halo
//!    conservation (`HaloSchedule`), 4-rank `distributed_spmv`, and 4-rank `distributed_pcg`
//!    (Jacobi & local block SA-AMG) over `MockMultiRankComm` matching single-rank `FaerLlt`
//!    to `< 1e-10` on both 2D Poisson and 3D elasticity FEM stiffness matrices.

use std::fs;
use std::sync::Arc;
use std::thread;

use kernel::comm::CommBackend;
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PluginRegistry, PrecondRequirement, Symmetry,
    SystemProperties,
};
use kits::algebra::Preconditioner;
use plugin_solvers::{
    adjacency_from_csc, distributed_pcg, distributed_spmv, expand_nodal_partition_to_dofs,
    partition_graph_rcb, register_plugins, validate_ooc_scratch_dir, AmgConfig, AmgPrecondPlugin,
    AmgSmoother, DistributedCscMatrix, DistributedPreconditioner, FaerLltConfig, FaerLltSolver,
    FaerLuConfig, FaerLuSolver, JacobiPrecondPlugin, KrystPcgConfig, KrystPcgSolver,
    MockMultiRankComm, SolverResourceConfig, PRECOND_AMG_ID, SOLVER_MINRES_ID, SOLVER_PCG_ID,
};

// ============================================================================
// Matrix & FEM mesh generators (2D/3D Poisson + 3D Q1 Hex Linear Elasticity)
// ============================================================================

/// 2D 5-point Dirichlet Poisson matrix on an `nx x ny` interior grid (`n = nx * ny`).
fn build_2d_poisson(nx: usize, ny: usize, storage: MatrixStorage) -> (Vec<[f64; 3]>, CscMatrix) {
    let n = nx * ny;
    let h = 1.0 / ((nx + 1) as f64);
    let scale = 1.0 / (h * h);
    let mut coords = Vec::with_capacity(n);
    let mut triplets = Vec::with_capacity(n * 5);

    for iy in 0..ny {
        for ix in 0..nx {
            let id = iy * nx + ix;
            coords.push([(ix + 1) as f64 * h, (iy + 1) as f64 * h, 0.0]);
            triplets.push((id, id, 4.0 * scale));
            if ix + 1 < nx {
                let nb = iy * nx + (ix + 1);
                push_sym(&mut triplets, id, nb, -scale, storage);
            }
            if iy + 1 < ny {
                let nb = (iy + 1) * nx + ix;
                push_sym(&mut triplets, id, nb, -scale, storage);
            }
        }
    }
    let mat = CscMatrix::from_triplets(n, n, storage, &triplets).unwrap();
    (coords, mat)
}

/// 3D 7-point Dirichlet Poisson matrix on an `nx x ny x nz` interior grid.
fn build_3d_poisson(
    nx: usize,
    ny: usize,
    nz: usize,
    storage: MatrixStorage,
) -> (Vec<[f64; 3]>, CscMatrix) {
    let n = nx * ny * nz;
    let h = 1.0 / ((nx + 1) as f64);
    let scale = 1.0 / (h * h);
    let mut coords = Vec::with_capacity(n);
    let mut triplets = Vec::with_capacity(n * 7);

    let idx = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let id = idx(ix, iy, iz);
                coords.push([
                    (ix + 1) as f64 * h,
                    (iy + 1) as f64 * h,
                    (iz + 1) as f64 * h,
                ]);
                triplets.push((id, id, 6.0 * scale));
                if ix + 1 < nx {
                    push_sym(&mut triplets, id, idx(ix + 1, iy, iz), -scale, storage);
                }
                if iy + 1 < ny {
                    push_sym(&mut triplets, id, idx(ix, iy + 1, iz), -scale, storage);
                }
                if iz + 1 < nz {
                    push_sym(&mut triplets, id, idx(ix, iy, iz + 1), -scale, storage);
                }
            }
        }
    }
    let mat = CscMatrix::from_triplets(n, n, storage, &triplets).unwrap();
    (coords, mat)
}

fn push_sym(
    triplets: &mut Vec<(usize, usize, f64)>,
    i: usize,
    j: usize,
    val: f64,
    storage: MatrixStorage,
) {
    let (lo, hi) = if i < j { (i, j) } else { (j, i) };
    match storage {
        MatrixStorage::General => {
            triplets.push((lo, hi, val));
            triplets.push((hi, lo, val));
        }
        MatrixStorage::SymmetricLower => triplets.push((hi, lo, val)),
        MatrixStorage::SymmetricUpper => triplets.push((lo, hi, val)),
    }
}

/// 24x24 element stiffness matrix for an 8-node isoparametric linear brick (Q1 hex)
/// of size `hx x hy x hz` with isotropic linear elasticity `(young, nu)` via 2x2x2 Gauss rule.
fn hex8_element_stiffness(hx: f64, hy: f64, hz: f64, young: f64, nu: f64) -> [[f64; 24]; 24] {
    let lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = young / (2.0 * (1.0 + nu));
    let c11 = lam + 2.0 * mu;
    let d = [
        [c11, lam, lam, 0.0, 0.0, 0.0],
        [lam, c11, lam, 0.0, 0.0, 0.0],
        [lam, lam, c11, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, mu, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, mu, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, mu],
    ];
    let sign: [[f64; 3]; 8] = [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ];
    let gp = [-1.0 / 3.0_f64.sqrt(), 1.0 / 3.0_f64.sqrt()];
    let det_j = (hx * hy * hz) / 8.0;
    let inv_j = [2.0 / hx, 2.0 / hy, 2.0 / hz];

    let mut ke = [[0.0_f64; 24]; 24];
    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let mut b = [[0.0_f64; 24]; 6];
                for a in 0..8 {
                    let sx = sign[a][0];
                    let sy = sign[a][1];
                    let sz = sign[a][2];
                    let dndx = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta) * inv_j[0];
                    let dndy = 0.125 * (1.0 + sx * xi) * sy * (1.0 + sz * zeta) * inv_j[1];
                    let dndz = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * sz * inv_j[2];

                    let c = 3 * a;
                    b[0][c] = dndx;
                    b[1][c + 1] = dndy;
                    b[2][c + 2] = dndz;
                    b[3][c] = dndy;
                    b[3][c + 1] = dndx;
                    b[4][c + 1] = dndz;
                    b[4][c + 2] = dndy;
                    b[5][c] = dndz;
                    b[5][c + 2] = dndx;
                }
                // ke += det_j * B^T D B
                let mut db = [[0.0_f64; 24]; 6];
                for r in 0..6 {
                    for c in 0..24 {
                        let mut sum = 0.0;
                        for k in 0..6 {
                            sum += d[r][k] * b[k][c];
                        }
                        db[r][c] = sum;
                    }
                }
                for i in 0..24 {
                    for j in 0..24 {
                        let mut sum = 0.0;
                        for k in 0..6 {
                            sum += b[k][i] * db[k][j];
                        }
                        ke[i][j] += det_j * sum;
                    }
                }
            }
        }
    }
    ke
}

/// Builds a clamped 3D Q1-hex linear elasticity cantilever FEM stiffness matrix (eliminating
/// fixed `ix == 0` nodes), returning `(free_node_coords, stiffness_lower, rhs_load)`.
fn build_3d_elasticity_cantilever(
    ex: usize,
    ey: usize,
    ez: usize,
) -> (Vec<[f64; 3]>, CscMatrix, Vec<f64>) {
    let hx = 1.0;
    let hy = 1.0;
    let hz = 1.0;
    let ke = hex8_element_stiffness(hx, hy, hz, 210_000.0, 0.3);

    let nx = ex + 1;
    let ny = ey + 1;
    let nz = ez + 1;
    let node_id = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;

    // Eliminate clamped face ix == 0.
    let mut free_node_of = vec![None::<usize>; nx * ny * nz];
    let mut free_coords = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 1..nx {
                let fidx = free_coords.len();
                free_node_of[node_id(ix, iy, iz)] = Some(fidx);
                free_coords.push([ix as f64 * hx, iy as f64 * hy, iz as f64 * hz]);
            }
        }
    }

    let ndof = free_coords.len() * 3;
    let mut triplets = Vec::new();
    for iz in 0..ez {
        for iy in 0..ey {
            for ix in 0..ex {
                let elem_nodes = [
                    node_id(ix, iy, iz),
                    node_id(ix + 1, iy, iz),
                    node_id(ix + 1, iy + 1, iz),
                    node_id(ix, iy + 1, iz),
                    node_id(ix, iy, iz + 1),
                    node_id(ix + 1, iy, iz + 1),
                    node_id(ix + 1, iy + 1, iz + 1),
                    node_id(ix, iy + 1, iz + 1),
                ];
                for a in 0..8 {
                    let Some(fa) = free_node_of[elem_nodes[a]] else {
                        continue;
                    };
                    for b in 0..8 {
                        let Some(fb) = free_node_of[elem_nodes[b]] else {
                            continue;
                        };
                        for da in 0..3 {
                            let gi = 3 * fa + da;
                            for db in 0..3 {
                                let gj = 3 * fb + db;
                                if gi >= gj {
                                    let val = ke[3 * a + da][3 * b + db];
                                    if val != 0.0 {
                                        triplets.push((gi, gj, val));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mat = CscMatrix::from_triplets(ndof, ndof, MatrixStorage::SymmetricLower, &triplets)
        .expect("assemble 3D elasticity CSC");

    // Apply downward tip shear load on face ix == ex (y-direction DOF = 1).
    let mut rhs = vec![0.0_f64; ndof];
    for iz in 0..nz {
        for iy in 0..ny {
            if let Some(fidx) = free_node_of[node_id(ex, iy, iz)] {
                rhs[3 * fidx + 1] = -1000.0;
            }
        }
    }
    (free_coords, mat, rhs)
}

fn solve_direct_llt(mat: &CscMatrix, rhs: &[f64]) -> Vec<f64> {
    let solver = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();
    let vc = VersionChain::new();
    let sym = solver.analyze_typed(&mat.pattern(), vc.pattern).unwrap();
    let fac = solver.factorize_typed(&sym, mat, vc.numeric).unwrap();
    let mut x = vec![0.0_f64; rhs.len()];
    fac.solve_with_stats(rhs, &mut x).unwrap();
    x
}

fn rel_l2_error(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum();
    let den: f64 = b.iter().map(|y| y * y).sum();
    num.sqrt() / den.sqrt().max(1e-30)
}

// ============================================================================
// Task 1 Tests: Pure-Rust SA-AMG Preconditioner
// ============================================================================

#[test]
fn amg_descriptor_registered_and_spd_compatible() {
    let mut reg = PluginRegistry::new();
    register_plugins(&mut reg).unwrap();
    let desc = reg.get(PRECOND_AMG_ID).expect("precond.amg must be registered");
    assert_eq!(desc.slot, "preconditioner");
    assert!(desc
        .precond_capability
        .as_ref()
        .expect("precond capability")
        .guaranteed_spd);

    let spd_props = SystemProperties {
        symmetry: Symmetry::Symmetric,
        expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
        needs_pivoting: NeedsPivoting::No,
        precond_requirement: PrecondRequirement::SymmetricPositiveDefinite,
        storage: MatrixStorage::SymmetricLower,
        dim: Some((256, 256)),
        ..Default::default()
    };
    reg.validate_solver_compatibility(&spd_props, SOLVER_PCG_ID, Some(PRECOND_AMG_ID))
        .expect("precond.amg must be compatible with solver.pcg");
    reg.validate_solver_compatibility(&spd_props, SOLVER_MINRES_ID, Some(PRECOND_AMG_ID))
        .expect("precond.amg must be compatible with solver.minres");
}

#[test]
fn amg_2d_poisson_mesh_independent_scaling_16_32_64() {
    let pcg = KrystPcgSolver::new(KrystPcgConfig {
        deterministic: true,
    });
    let mut amg_iters_list = Vec::new();
    let mut jac_iters_list = Vec::new();

    for &grid in &[16usize, 32, 64] {
        let (_coords, mat) = build_2d_poisson(grid, grid, MatrixStorage::SymmetricLower);
        let n = mat.nrows();
        let rhs: Vec<f64> = (0..n)
            .map(|i| 1.0 + 0.5 * ((i as f64) * 0.13).sin())
            .collect();

        let x_direct = solve_direct_llt(&mat, &rhs);

        let amg = Arc::new(AmgPrecondPlugin::try_from_csc(&mat, AmgConfig::default()).unwrap());
        let mut x_amg = vec![0.0_f64; n];
        let stats_amg = pcg
            .solve_csc(&mat, Some(amg.clone()), &rhs, &mut x_amg, 1e-12, 200)
            .unwrap();
        assert!(
            stats_amg.converged,
            "{}x{} AMG PCG failed to converge: {:?}",
            grid, grid, stats_amg
        );
        let err_amg = rel_l2_error(&x_amg, &x_direct);
        assert!(
            err_amg < 1e-10,
            "{}x{} AMG PCG rel L2 error vs FaerLlt = {:.3e} (>= 1e-10)",
            grid,
            grid,
            err_amg
        );
        assert!(
            stats_amg.iterations <= 18,
            "{}x{} AMG PCG expected <= 18 iters, got {} (levels={:?})",
            grid,
            grid,
            stats_amg.iterations,
            amg.level_dims()
        );

        let jac = Arc::new(JacobiPrecondPlugin::try_from_csc(&mat).unwrap());
        let mut x_jac = vec![0.0_f64; n];
        let stats_jac = pcg
            .solve_csc(&mat, Some(jac), &rhs, &mut x_jac, 1e-12, 2000)
            .unwrap();
        assert!(stats_jac.converged);

        eprintln!(
            "[AMG scaling] {}x{} ({} DOFs): AMG={} iters (levels={:?}, op_cx={:.2}, err={:.2e}) | Jacobi={} iters",
            grid,
            grid,
            n,
            stats_amg.iterations,
            amg.level_dims(),
            amg.operator_complexity(),
            err_amg,
            stats_jac.iterations
        );

        amg_iters_list.push(stats_amg.iterations);
        jac_iters_list.push(stats_jac.iterations);
    }

    // Jacobi grows linearly with 1/h (> 100 iters on 64x64), while AMG stays nearly constant!
    assert!(
        jac_iters_list[2] > 100,
        "Expected Jacobi 64x64 > 100 iters, got {}",
        jac_iters_list[2]
    );
    assert!(
        amg_iters_list[2] <= amg_iters_list[0] + 6,
        "AMG iterations should stay nearly mesh-independent: {:?}",
        amg_iters_list
    );
    assert!(
        jac_iters_list[2] > amg_iters_list[2] * 8,
        "Expected AMG to beat Jacobi by >8x on 64x64: AMG={} vs Jacobi={}",
        amg_iters_list[2],
        jac_iters_list[2]
    );
}

#[test]
fn amg_3d_poisson_and_3d_elasticity_fem_match_faer_llt() {
    let pcg = KrystPcgSolver::new(KrystPcgConfig {
        deterministic: true,
    });

    // 1. 3D Poisson (8x8x8 = 512 DOFs)
    let (_coords3d, mat3d) = build_3d_poisson(8, 8, 8, MatrixStorage::SymmetricLower);
    let rhs3d = vec![1.0_f64; mat3d.nrows()];
    let x_dir_3d = solve_direct_llt(&mat3d, &rhs3d);

    let amg3d = Arc::new(AmgPrecondPlugin::try_from_csc(&mat3d, AmgConfig::default()).unwrap());
    let mut x_amg_3d = vec![0.0_f64; mat3d.nrows()];
    let st3d = pcg
        .solve_csc(&mat3d, Some(amg3d.clone()), &rhs3d, &mut x_amg_3d, 1e-12, 200)
        .unwrap();
    assert!(st3d.converged);
    let err3d = rel_l2_error(&x_amg_3d, &x_dir_3d);
    assert!(err3d < 1e-10, "3D Poisson AMG error={:.3e}", err3d);
    assert!(
        st3d.iterations <= 16,
        "3D Poisson AMG expected <= 16 iters, got {}",
        st3d.iterations
    );

    // 2. 3D Linear Elasticity Q1-Hex Cantilever (10x4x4 elements -> 250 free nodes -> 750 DOFs)
    let (_node_coords, k_elast, f_elast) = build_3d_elasticity_cantilever(10, 4, 4);
    let x_dir_el = solve_direct_llt(&k_elast, &f_elast);

    let amg_el = Arc::new(
        AmgPrecondPlugin::try_from_csc(
            &k_elast,
            AmgConfig {
                block_size: 3,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let mut x_amg_el = vec![0.0_f64; k_elast.nrows()];
    let st_amg_el = pcg
        .solve_csc(
            &k_elast,
            Some(amg_el.clone()),
            &f_elast,
            &mut x_amg_el,
            1e-12,
            300,
        )
        .unwrap();
    assert!(st_amg_el.converged);
    let err_el = rel_l2_error(&x_amg_el, &x_dir_el);
    assert!(err_el < 1e-10, "3D elasticity AMG error={:.3e}", err_el);

    let jac_el = Arc::new(JacobiPrecondPlugin::try_from_csc(&k_elast).unwrap());
    let mut x_jac_el = vec![0.0_f64; k_elast.nrows()];
    let st_jac_el = pcg
        .solve_csc(&k_elast, Some(jac_el), &f_elast, &mut x_jac_el, 1e-12, 2000)
        .unwrap();
    assert!(st_jac_el.converged);
    eprintln!(
        "[3D Poisson 512 DOFs] AMG={} iters (err={:.2e}) | [3D Elasticity {} DOFs] AMG={} iters (levels={:?}, err={:.2e}) | Jacobi={} iters",
        st3d.iterations,
        err3d,
        k_elast.nrows(),
        st_amg_el.iterations,
        amg_el.level_dims(),
        err_el,
        st_jac_el.iterations
    );
    assert!(
        st_amg_el.iterations * 2 < st_jac_el.iterations,
        "AMG ({}) should significantly outperform Jacobi ({}) on 3D elasticity",
        st_amg_el.iterations,
        st_jac_el.iterations
    );
}

#[test]
fn amg_smoother_variants_all_symmetric_spd() {
    let (_coords, mat) = build_2d_poisson(16, 16, MatrixStorage::SymmetricLower);
    let n = mat.nrows();
    let rhs = vec![1.0_f64; n];
    let x_dir = solve_direct_llt(&mat, &rhs);
    let pcg = KrystPcgSolver::new(KrystPcgConfig {
        deterministic: true,
    });

    for smoother in [
        AmgSmoother::SymmetricGaussSeidel,
        AmgSmoother::Ssor { omega: 1.2 },
        AmgSmoother::DampedJacobi,
    ] {
        let cfg = AmgConfig {
            smoother,
            ..Default::default()
        };
        let amg = Arc::new(AmgPrecondPlugin::try_from_csc(&mat, cfg).unwrap());
        // Check symmetry <B u, v> == <u, B v>.
        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.41).sin()).collect();
        let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.67).cos()).collect();
        let mut bu = vec![0.0; n];
        let mut bv = vec![0.0; n];
        amg.apply(&u, &mut bu).unwrap();
        amg.apply(&v, &mut bv).unwrap();
        let lhs: f64 = bu.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        let rhs_ip: f64 = u.iter().zip(bv.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (lhs - rhs_ip).abs() / lhs.abs().max(1.0) < 1e-12,
            "Smoother {:?} broke V-cycle symmetry",
            smoother
        );

        let mut x = vec![0.0_f64; n];
        let stats = pcg
            .solve_csc(&mat, Some(amg), &rhs, &mut x, 1e-11, 200)
            .unwrap();
        assert!(stats.converged);
        assert!(rel_l2_error(&x, &x_dir) < 1e-10);
    }
}

// ============================================================================
// Task 2 Tests: OOC Resource Config Passthrough
// ============================================================================

#[test]
fn ooc_resource_config_passthrough_and_validation() {
    // 1. Legacy JSON without `resources` deserializes cleanly into pure in-core default.
    let legacy_llt_json = r#"{"deterministic":true,"thread_budget":2,"supernodal_mode":"Auto","symmetry_tol":1e-12}"#;
    let parsed_llt: FaerLltConfig = serde_json::from_str(legacy_llt_json).unwrap();
    assert_eq!(parsed_llt.resources, SolverResourceConfig::default());
    assert!(!parsed_llt.resources.allow_ooc);
    assert!(parsed_llt.resources.scratch_dir.is_none());

    let legacy_lu_json = r#"{"deterministic":true,"thread_budget":1,"supernodal_mode":"Auto","singularity_residual_tol":1e-6}"#;
    let parsed_lu: FaerLuConfig = serde_json::from_str(legacy_lu_json).unwrap();
    assert_eq!(parsed_lu.resources, SolverResourceConfig::default());

    // 2. Valid writable scratch_dir passes validation and leaves zero files behind.
    let scratch = std::env::temp_dir().join(format!(
        "rustulation_track_b_ooc_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&scratch);
    fs::create_dir_all(&scratch).unwrap();

    let ooc_res = SolverResourceConfig {
        scratch_dir: Some(scratch.clone()),
        ooc_memory_mb: Some(2048),
        allow_ooc: true,
    };
    assert_eq!(
        validate_ooc_scratch_dir(&ooc_res).unwrap(),
        Some(scratch.clone())
    );
    assert_eq!(fs::read_dir(&scratch).unwrap().count(), 0);

    let llt_ooc = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        resources: ooc_res.clone(),
        ..Default::default()
    })
    .expect("FaerLltSolver accepts valid OOC scratch_dir");
    assert_eq!(llt_ooc.config().resources, ooc_res);

    let lu_ooc = FaerLuSolver::new(FaerLuConfig {
        deterministic: true,
        resources: ooc_res.clone(),
        ..Default::default()
    })
    .expect("FaerLuSolver accepts valid OOC scratch_dir");
    assert_eq!(lu_ooc.config().resources, ooc_res);

    // 3. Invalid scratch_dir with allow_ooc=true rejected eagerly by solver constructors.
    let bad_ooc = SolverResourceConfig {
        scratch_dir: Some(scratch.join("nonexistent_subdir")),
        ooc_memory_mb: Some(1024),
        allow_ooc: true,
    };
    assert!(FaerLltSolver::new(FaerLltConfig {
        resources: bad_ooc.clone(),
        ..Default::default()
    })
    .is_err());
    assert!(FaerLuSolver::new(FaerLuConfig {
        resources: bad_ooc,
        ..Default::default()
    })
    .is_err());

    let _ = fs::remove_dir_all(&scratch);
}

// ============================================================================
// Task 3 Tests: RCB Partitioner + 4-Rank Distributed Halo SpMV & PCG
// ============================================================================

#[test]
fn distributed_4_rank_pcg_2d_poisson_matches_faer_llt() {
    let (coords, mat) = build_2d_poisson(24, 24, MatrixStorage::SymmetricLower);
    let n = mat.nrows();
    let rhs: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.3 * ((i as f64) * 0.21).cos())
        .collect();
    let x_direct = solve_direct_llt(&mat, &rhs);

    let adj = adjacency_from_csc(&mat).unwrap();
    let part = partition_graph_rcb(&coords, &adj, 4).unwrap();
    part.verify_halo_conservation().unwrap();
    assert!(
        part.load_imbalance() <= 1.01,
        "Expected balanced 4-rank partition on 24x24, imbalance={}",
        part.load_imbalance()
    );
    assert_eq!(part.rank_owned.iter().map(Vec::len).sum::<usize>(), n);

    for (label, pc_kind) in [
        ("Jacobi", DistributedPreconditioner::Jacobi),
        (
            "LocalAmg",
            DistributedPreconditioner::LocalAmg(AmgConfig::default()),
        ),
    ] {
        let world = MockMultiRankComm::new_world(4).unwrap();
        let handles: Vec<_> = world
            .into_iter()
            .map(|comm| {
                let r = comm.rank();
                let dmat = DistributedCscMatrix::from_global_csc(&mat, &part, r).unwrap();
                let b_loc = dmat.scatter_vector(&rhs).unwrap();
                let mut x_check = dmat.scatter_vector(&x_direct).unwrap();
                let pc_clone = pc_kind.clone();
                thread::spawn(move || {
                    // Verify distributed_spmv matches serial A * x_direct == rhs.
                    let mut y_loc = vec![0.0_f64; dmat.total_len()];
                    distributed_spmv(&comm, &dmat, &mut x_check, &mut y_loc).unwrap();
                    for i in 0..dmat.owned_len() {
                        let rel = (y_loc[i] - b_loc[i]).abs() / b_loc[i].abs().max(1.0);
                        assert!(rel < 1e-10, "rank {} spmv rel err {}", r, rel);
                    }

                    let mut x_loc = vec![0.0_f64; dmat.total_len()];
                    let stats =
                        distributed_pcg(&comm, &dmat, &pc_clone, &b_loc, &mut x_loc, 1e-12, 1000)
                            .unwrap();
                    assert!(stats.converged, "rank {} {} did not converge", r, label);
                    (r, x_loc, stats.iterations)
                })
            })
            .collect();

        let mut gathered_parts = Vec::new();
        let mut iters = 0usize;
        for h in handles {
            let (r, x_loc, it) = h.join().unwrap();
            gathered_parts.push((r, x_loc));
            iters = it;
        }
        let x_dist = DistributedCscMatrix::gather_global_vector(&part, &gathered_parts).unwrap();
        let err = rel_l2_error(&x_dist, &x_direct);
        eprintln!(
            "[4-rank 2D Poisson 576 DOFs] {}: {} iters, rel_L2_err vs FaerLlt = {:.2e}",
            label, iters, err
        );
        assert!(
            err < 1e-10,
            "4-rank distributed_pcg ({}) rel L2 error {:.3e} >= 1e-10",
            label,
            err
        );
    }
}

#[test]
fn distributed_4_rank_pcg_3d_elasticity_fem_matches_faer_llt() {
    let (free_node_coords, k_elast, f_elast) = build_3d_elasticity_cantilever(10, 4, 4);
    let x_direct = solve_direct_llt(&k_elast, &f_elast);

    // Partition mesh nodes via RCB, then expand cleanly to 3 DOFs/node.
    let dof_adj = adjacency_from_csc(&k_elast).unwrap();
    let num_nodes = free_node_coords.len();
    let mut node_adj = vec![Vec::<usize>::new(); num_nodes];
    for (u_dof, nbrs) in dof_adj.iter().enumerate() {
        let u_node = u_dof / 3;
        for &v_dof in nbrs {
            let v_node = v_dof / 3;
            if v_node != u_node {
                node_adj[u_node].push(v_node);
            }
        }
    }
    for nbrs in &mut node_adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let node_part = partition_graph_rcb(&free_node_coords, &node_adj, 4).unwrap();
    let dof_part = expand_nodal_partition_to_dofs(&node_part, 3, &dof_adj).unwrap();
    dof_part.verify_halo_conservation().unwrap();
    assert!(dof_part.load_imbalance() <= 1.05);

    // Solve across 4 ranks with local block SA-AMG preconditioning and compare to Jacobi.
    let run_4rank = |pc_kind: DistributedPreconditioner| -> (Vec<f64>, usize) {
        let world = MockMultiRankComm::new_world(4).unwrap();
        let handles: Vec<_> = world
            .into_iter()
            .map(|comm| {
                let r = comm.rank();
                let dmat = DistributedCscMatrix::from_global_csc(&k_elast, &dof_part, r).unwrap();
                let b_loc = dmat.scatter_vector(&f_elast).unwrap();
                let pc_clone = pc_kind.clone();
                thread::spawn(move || {
                    let mut x_loc = vec![0.0_f64; dmat.total_len()];
                    let stats =
                        distributed_pcg(&comm, &dmat, &pc_clone, &b_loc, &mut x_loc, 1e-12, 2000)
                            .unwrap();
                    assert!(stats.converged, "rank {} did not converge: {:?}", r, stats);
                    (r, x_loc, stats.iterations)
                })
            })
            .collect();

        let mut gathered = Vec::new();
        let mut iters = 0;
        for h in handles {
            let (r, x_loc, it) = h.join().unwrap();
            gathered.push((r, x_loc));
            iters = it;
        }
        (
            DistributedCscMatrix::gather_global_vector(&dof_part, &gathered).unwrap(),
            iters,
        )
    };

    let (x_amg, iters_amg) = run_4rank(DistributedPreconditioner::LocalAmg(AmgConfig {
        block_size: 3,
        ..Default::default()
    }));
    let (x_jac, iters_jac) = run_4rank(DistributedPreconditioner::Jacobi);

    let err_amg = rel_l2_error(&x_amg, &x_direct);
    let err_jac = rel_l2_error(&x_jac, &x_direct);

    eprintln!(
        "[4-rank 3D Elasticity {} DOFs] LocalAmg={} iters (err={:.2e}) | Jacobi={} iters (err={:.2e}) | imbalance={:.3}",
        k_elast.nrows(),
        iters_amg,
        err_amg,
        iters_jac,
        err_jac,
        dof_part.load_imbalance()
    );

    assert!(err_amg < 1e-10, "3D elasticity 4-rank AMG err={:.3e}", err_amg);
    assert!(err_jac < 1e-10, "3D elasticity 4-rank Jacobi err={:.3e}", err_jac);
    assert!(
        iters_amg < iters_jac,
        "4-rank LocalAmg ({}) should beat Jacobi ({}) on 3D elasticity",
        iters_amg,
        iters_jac
    );
}
