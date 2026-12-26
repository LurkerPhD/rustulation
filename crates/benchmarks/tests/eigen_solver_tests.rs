//! Comprehensive numerical verification tests for `ShiftInvertLanczosSolver`
//! (`solver.eigen.lanczos`) and `SubspaceIterationSolver` (`solver.eigen.subspace`).
//!
//! Covers:
//! 1. 1D fixed-fixed spring-mass chain (analytical eigenvalues `< 1e-11`, mass orthogonality `< 1e-12`).
//! 2. Free-free unconstrained 1D chain & 3D elastic solid with 6 rigid-body zero modes + elastic modes.
//! 3. Degenerate / repeated eigenvalues (2D square mult-2 & 3D symmetric cube mult-3 and mult-6).
//! 4. Semi-definite lumped mass (Euler-Bernoulli cantilever & free-free beams with zero rotational mass).
//! 5. Indefinite linear buckling `K φ = -λ K_g φ` (Euler column analytical `P_cr = π²EI/(4L²)` + mixed-sign indefinite `K_g` + nonzero indefinite shift `σ != 0`).
//! 6. Windowed frequency/eigenvalue search, forced thick restarts, cross-solver agreement, and error diagnostics.

use std::f64::consts::PI;

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::plugin::PluginRegistry;
use kernel::telemetry::ErrorCode;
use plugin_solvers::{
    register_plugins, EigenConfig, EigenNormalization, EigenProblemKind, EigenSolver, EigenTarget,
    EigenWindow, ShiftInvertLanczosSolver, SubspaceIterationSolver, EIGEN_SOLVER_SLOT,
    SOLVER_EIGEN_LANCZOS_ID, SOLVER_EIGEN_SUBSPACE_ID,
};

fn build_csc_symmetric(n: usize, storage: MatrixStorage, entries: &[(usize, usize, f64)]) -> CscMatrix {
    let mut triplets = Vec::new();
    for &(r, c, v) in entries {
        if v == 0.0 {
            continue;
        }
        match storage {
            MatrixStorage::General => {
                triplets.push((r, c, v));
                if r != c {
                    triplets.push((c, r, v));
                }
            }
            MatrixStorage::SymmetricLower => {
                let (lo, hi) = if r >= c { (r, c) } else { (c, r) };
                triplets.push((lo, hi, v));
            }
            MatrixStorage::SymmetricUpper => {
                let (lo, hi) = if r <= c { (r, c) } else { (c, r) };
                triplets.push((lo, hi, v));
            }
        }
    }
    CscMatrix::from_triplets(n, n, storage, &triplets).unwrap()
}

/// Assembles a symmetric dense `n x n` array into a `CscMatrix` in the requested storage.
fn dense_sym_to_csc(n: usize, mat: &[f64], storage: MatrixStorage) -> CscMatrix {
    let mut triplets = Vec::new();
    for c in 0..n {
        for r in 0..n {
            let v = mat[r + c * n];
            if v.abs() <= 1e-30 {
                continue;
            }
            match storage {
                MatrixStorage::General => triplets.push((r, c, v)),
                MatrixStorage::SymmetricLower if r >= c => triplets.push((r, c, v)),
                MatrixStorage::SymmetricUpper if r <= c => triplets.push((r, c, v)),
                _ => {}
            }
        }
    }
    CscMatrix::from_triplets(n, n, storage, &triplets).unwrap()
}

/// Computes `max_{i,j} |φ_i^T W φ_j - δ_ij|`.
fn orthogonality_error(w: &CscMatrix, vecs: &[Vec<f64>]) -> f64 {
    let n = w.nrows();
    let k = vecs.len();
    let mut w_vecs = Vec::with_capacity(k);
    for v in vecs {
        let mut y = vec![0.0; n];
        w.spmv(v, &mut y).unwrap();
        w_vecs.push(y);
    }
    let mut max_err = 0.0_f64;
    for i in 0..k {
        for j in 0..k {
            let ip: f64 = vecs[i].iter().zip(w_vecs[j].iter()).map(|(a, b)| a * b).sum();
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((ip - target).abs());
        }
    }
    max_err
}

/// 1D fixed-fixed spring-mass chain (`K` tridiagonal [−1, 2, −1], `M = I`).
fn spring_mass_chain_fixed(n: usize, storage: MatrixStorage) -> (CscMatrix, CscMatrix) {
    let mut k_entries = Vec::new();
    let mut m_entries = Vec::new();
    for i in 0..n {
        k_entries.push((i, i, 2.0));
        if i + 1 < n {
            k_entries.push((i + 1, i, -1.0));
        }
        m_entries.push((i, i, 1.0));
    }
    (
        build_csc_symmetric(n, storage, &k_entries),
        build_csc_symmetric(n, storage, &m_entries),
    )
}

/// 1D free-free spring-mass chain (`K` has 1 exact zero rigid-body mode).
fn spring_mass_chain_free(n: usize, storage: MatrixStorage) -> (CscMatrix, CscMatrix) {
    let mut k_entries = Vec::new();
    let mut m_entries = Vec::new();
    for i in 0..n {
        let diag = if i == 0 || i + 1 == n { 1.0 } else { 2.0 };
        k_entries.push((i, i, diag));
        if i + 1 < n {
            k_entries.push((i + 1, i, -1.0));
        }
        m_entries.push((i, i, 1.0));
    }
    (
        build_csc_symmetric(n, storage, &k_entries),
        build_csc_symmetric(n, storage, &m_entries),
    )
}

/// 2D Dirichlet Laplacian grid (`nx x ny` interior nodes, exact mult-2 eigenvalues when `nx == ny`).
fn grid_2d_laplacian(nx: usize, ny: usize, storage: MatrixStorage) -> (CscMatrix, CscMatrix) {
    let n = nx * ny;
    let mut k_entries = Vec::new();
    let mut m_entries = Vec::new();
    for iy in 0..ny {
        for ix in 0..nx {
            let idx = ix + iy * nx;
            k_entries.push((idx, idx, 4.0));
            if ix + 1 < nx {
                k_entries.push((idx + 1, idx, -1.0));
            }
            if iy + 1 < ny {
                k_entries.push((idx + nx, idx, -1.0));
            }
            m_entries.push((idx, idx, 1.0));
        }
    }
    (
        build_csc_symmetric(n, storage, &k_entries),
        build_csc_symmetric(n, storage, &m_entries),
    )
}

/// 3D Dirichlet Laplacian cube (`nx x ny x nz` interior nodes, exact mult-3 & mult-6 eigenvalues when `nx == ny == nz`).
fn grid_3d_laplacian(
    nx: usize,
    ny: usize,
    nz: usize,
    storage: MatrixStorage,
) -> (CscMatrix, CscMatrix) {
    let n = nx * ny * nz;
    let mut k_entries = Vec::new();
    let mut m_entries = Vec::new();
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = ix + iy * nx + iz * nx * ny;
                k_entries.push((idx, idx, 6.0));
                if ix + 1 < nx {
                    k_entries.push((idx + 1, idx, -1.0));
                }
                if iy + 1 < ny {
                    k_entries.push((idx + nx, idx, -1.0));
                }
                if iz + 1 < nz {
                    k_entries.push((idx + nx * ny, idx, -1.0));
                }
                m_entries.push((idx, idx, 1.0));
            }
        }
    }
    (
        build_csc_symmetric(n, storage, &k_entries),
        build_csc_symmetric(n, storage, &m_entries),
    )
}

/// Assembles an unconstrained 3D `nx x ny x nz` cube of 8-node linear Hex8 elasticity elements
/// using exact 2x2x2 Gauss quadrature.
///
/// The resulting stiffness matrix `K` has **EXACTLY 6 rigid-body zero modes**
/// (3 translations + 3 infinitesimal rotations) and strictly positive elastic modes!
fn assemble_free_free_hex8_mesh(
    nx: usize,
    ny: usize,
    nz: usize,
    lx: f64,
    ly: f64,
    lz: f64,
    young: f64,
    nu: f64,
    rho: f64,
) -> (CscMatrix, CscMatrix) {
    let npx = nx + 1;
    let npy = ny + 1;
    let npz = nz + 1;
    let num_nodes = npx * npy * npz;
    let ndof = num_nodes * 3;

    let hx = lx / (nx as f64);
    let hy = ly / (ny as f64);
    let hz = lz / (nz as f64);

    // 3D isotropic elasticity constitutive matrix D (6x6 Voigt: xx, yy, zz, xy, yz, zx)
    let lam = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = young / (2.0 * (1.0 + nu));
    let mut d_mat = [[0.0_f64; 6]; 6];
    for i in 0..3 {
        for j in 0..3 {
            d_mat[i][j] = lam;
        }
        d_mat[i][i] += 2.0 * mu;
    }
    d_mat[3][3] = mu;
    d_mat[4][4] = mu;
    d_mat[5][5] = mu;

    // Reference Hex8 local node signs in [-1, 1]^3
    let signs: [(f64, f64, f64); 8] = [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ];

    // Precompute identical brick element Ke (24x24) and consistent Me (24x24) via 2x2x2 Gauss.
    let gp = 1.0 / 3.0_f64.sqrt();
    let gps = [-gp, gp];
    let det_j = (hx * hy * hz) / 8.0;
    let inv_jx = 2.0 / hx;
    let inv_jy = 2.0 / hy;
    let inv_jz = 2.0 / hz;

    let mut ke = vec![0.0_f64; 24 * 24];
    let mut me = vec![0.0_f64; 24 * 24];

    for &xi in &gps {
        for &eta in &gps {
            for &zeta in &gps {
                let mut n_shape = [0.0_f64; 8];
                let mut b_mat = [[0.0_f64; 24]; 6];
                for a in 0..8 {
                    let (sx, sy, sz) = signs[a];
                    n_shape[a] = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * (1.0 + sz * zeta);
                    let dndx = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta) * inv_jx;
                    let dndy = 0.125 * (1.0 + sx * xi) * sy * (1.0 + sz * zeta) * inv_jy;
                    let dndz = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * sz * inv_jz;

                    let c = 3 * a;
                    b_mat[0][c] = dndx;
                    b_mat[1][c + 1] = dndy;
                    b_mat[2][c + 2] = dndz;
                    b_mat[3][c] = dndy;
                    b_mat[3][c + 1] = dndx;
                    b_mat[4][c + 1] = dndz;
                    b_mat[4][c + 2] = dndy;
                    b_mat[5][c] = dndz;
                    b_mat[5][c + 2] = dndx;
                }

                // Ke += B^T D B det_j
                let mut db = [[0.0_f64; 24]; 6];
                for r in 0..6 {
                    for c in 0..24 {
                        let mut s = 0.0;
                        for k in 0..6 {
                            s += d_mat[r][k] * b_mat[k][c];
                        }
                        db[r][c] = s;
                    }
                }
                for i in 0..24 {
                    for j in 0..24 {
                        let mut s = 0.0;
                        for r in 0..6 {
                            s += b_mat[r][i] * db[r][j];
                        }
                        ke[i + j * 24] += s * det_j;
                    }
                }

                // Consistent Me += rho * N^T N det_j
                for a in 0..8 {
                    for b in 0..8 {
                        let val = rho * n_shape[a] * n_shape[b] * det_j;
                        for d in 0..3 {
                            let i = 3 * a + d;
                            let j = 3 * b + d;
                            me[i + j * 24] += val;
                        }
                    }
                }
            }
        }
    }

    let node_id = |ix: usize, iy: usize, iz: usize| ix + iy * npx + iz * npx * npy;
    let mut k_triplets = Vec::new();
    let mut m_triplets = Vec::new();

    for ez in 0..nz {
        for ey in 0..ny {
            for ex in 0..nx {
                let nodes = [
                    node_id(ex, ey, ez),
                    node_id(ex + 1, ey, ez),
                    node_id(ex + 1, ey + 1, ez),
                    node_id(ex, ey + 1, ez),
                    node_id(ex, ey, ez + 1),
                    node_id(ex + 1, ey, ez + 1),
                    node_id(ex + 1, ey + 1, ez + 1),
                    node_id(ex, ey + 1, ez + 1),
                ];
                let mut dofs = [0usize; 24];
                for a in 0..8 {
                    dofs[3 * a] = 3 * nodes[a];
                    dofs[3 * a + 1] = 3 * nodes[a] + 1;
                    dofs[3 * a + 2] = 3 * nodes[a] + 2;
                }
                for i in 0..24 {
                    for j in 0..=i {
                        let gi = dofs[i];
                        let gj = dofs[j];
                        let (r, c) = if gi >= gj { (gi, gj) } else { (gj, gi) };
                        let kv = ke[i + j * 24];
                        if kv.abs() > 1e-30 {
                            k_triplets.push((r, c, kv));
                        }
                        let mv = me[i + j * 24];
                        if mv.abs() > 1e-30 {
                            m_triplets.push((r, c, mv));
                        }
                    }
                }
            }
        }
    }

    let k = CscMatrix::from_triplets(ndof, ndof, MatrixStorage::SymmetricLower, &k_triplets).unwrap();
    let m = CscMatrix::from_triplets(ndof, ndof, MatrixStorage::SymmetricLower, &m_triplets).unwrap();
    (k, m)
}

/// Assembles a 1D Euler-Bernoulli beam with `ne` equal elements (`2*(ne+1)` DOFs: `[w_0, θ_0, w_1, θ_1, ...]`).
/// Returns `(K_full, M_lumped_trans_only_full, Kg_unit_compression_full)`.
/// Note: `M_lumped_trans_only_full` has **EXACT ZERO mass on all rotational DOFs**!
fn assemble_euler_bernoulli_beam_raw(
    ne: usize,
    length: f64,
    ei: f64,
    rho_a: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, usize) {
    let ndof = 2 * (ne + 1);
    let le = length / (ne as f64);
    let le2 = le * le;
    let le3 = le2 * le;

    let ke_scale = ei / le3;
    let ke = [
        [12.0, 6.0 * le, -12.0, 6.0 * le],
        [6.0 * le, 4.0 * le2, -6.0 * le, 2.0 * le2],
        [-12.0, -6.0 * le, 12.0, -6.0 * le],
        [6.0 * le, 2.0 * le2, -6.0 * le, 4.0 * le2],
    ];

    // Unit compressive axial load P = 1 => N = -1 => K_g = -(1/(30*le)) * [...]
    let kg_scale = -1.0 / (30.0 * le);
    let kg_e = [
        [36.0, 3.0 * le, -36.0, 3.0 * le],
        [3.0 * le, 4.0 * le2, -3.0 * le, -le2],
        [-36.0, -3.0 * le, 36.0, -3.0 * le],
        [3.0 * le, -le2, -3.0 * le, 4.0 * le2],
    ];

    let mut k_full = vec![0.0_f64; ndof * ndof];
    let mut m_full = vec![0.0_f64; ndof * ndof];
    let mut kg_full = vec![0.0_f64; ndof * ndof];

    for e in 0..ne {
        let base = 2 * e;
        for i in 0..4 {
            for j in 0..4 {
                k_full[(base + i) + (base + j) * ndof] += ke_scale * ke[i][j];
                kg_full[(base + i) + (base + j) * ndof] += kg_scale * kg_e[i][j];
            }
        }
        // Lumped translational mass ONLY (0.5 * rho_a * le at each end node's w DOF; 0 on θ DOFs!)
        m_full[base + base * ndof] += 0.5 * rho_a * le;
        m_full[(base + 2) + (base + 2) * ndof] += 0.5 * rho_a * le;
    }

    (k_full, m_full, kg_full, ndof)
}

/// Extracts submatrix removing fixed DOFs `0..drop_first`.
fn slice_active_submatrix(full: &[f64], ndof: usize, drop_first: usize) -> (Vec<f64>, usize) {
    let na = ndof - drop_first;
    let mut sub = vec![0.0_f64; na * na];
    for c in 0..na {
        for r in 0..na {
            sub[r + c * na] = full[(r + drop_first) + (c + drop_first) * ndof];
        }
    }
    (sub, na)
}

// ============================================================================
// TEST 1: 1D Spring-Mass Chain (Analytical Eigenvalues & Mass Orthogonality)
// ============================================================================

#[test]
fn test_1_1d_spring_mass_chain_analytical_all_storages_and_normalizations() {
    let n = 80usize;
    let num_modes = 10usize;
    let analytical: Vec<f64> = (1..=num_modes)
        .map(|k| {
            let s = ((k as f64) * PI / (2.0 * (n as f64 + 1.0))).sin();
            4.0 * s * s
        })
        .collect();

    let lanczos = ShiftInvertLanczosSolver::new();
    let subspace = SubspaceIterationSolver::new();

    for storage in [
        MatrixStorage::SymmetricLower,
        MatrixStorage::SymmetricUpper,
        MatrixStorage::General,
    ] {
        let (k, m) = spring_mass_chain_fixed(n, storage);
        let cfg = EigenConfig::normal_modes(num_modes)
            .with_normalization(EigenNormalization::MassNormalized)
            .with_tol(1e-12);
        let sol = lanczos.solve(&k, &m, &cfg).unwrap();

        assert!(sol.stats.converged);
        assert_eq!(sol.modes.len(), num_modes);
        assert!(
            sol.stats.max_residual < 1e-11,
            "storage {:?} max_residual = {:.3e}",
            storage,
            sol.stats.max_residual
        );

        for (i, mode) in sol.modes.iter().enumerate() {
            let err = (mode.eigenvalue - analytical[i]).abs();
            assert!(
                err < 1e-11,
                "storage {:?} mode {}: got {:.15}, expected {:.15}, err = {:.3e}",
                storage,
                i,
                mode.eigenvalue,
                analytical[i],
                err
            );
            let f_exact = analytical[i].sqrt() / (2.0 * PI);
            assert!((mode.frequency_hz - f_exact).abs() < 1e-11);
            assert!((mode.generalized_norm - 1.0).abs() < 1e-12);
        }

        let vecs: Vec<Vec<f64>> = sol.modes.iter().map(|m| m.eigenvector.clone()).collect();
        let orth_err = orthogonality_error(&m, &vecs);
        assert!(
            orth_err < 1e-12,
            "storage {:?} |Phi^T M Phi - I|_inf = {:.3e}",
            storage,
            orth_err
        );
        assert!(sol.stats.max_orthogonality_error < 1e-12);
    }

    // Verify MaxNormalized, UnitEuclidean, and SubspaceIterationSolver cross-check.
    let (k, m) = spring_mass_chain_fixed(n, MatrixStorage::SymmetricLower);
    let sol_max = lanczos
        .solve(
            &k,
            &m,
            &EigenConfig::normal_modes(5).with_normalization(EigenNormalization::MaxNormalized),
        )
        .unwrap();
    for mode in &sol_max.modes {
        let max_abs = mode.eigenvector.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!((max_abs - 1.0).abs() < 1e-14);
    }

    let sol_euclid = lanczos
        .solve(
            &k,
            &m,
            &EigenConfig::normal_modes(5).with_normalization(EigenNormalization::UnitEuclidean),
        )
        .unwrap();
    for mode in &sol_euclid.modes {
        let n2: f64 = mode.eigenvector.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((n2 - 1.0).abs() < 1e-14);
    }

    let sol_sub = subspace
        .solve(&k, &m, &EigenConfig::normal_modes(num_modes).with_tol(1e-11))
        .unwrap();
    assert!(sol_sub.stats.converged);
    for i in 0..num_modes {
        assert!((sol_sub.modes[i].eigenvalue - analytical[i]).abs() < 1e-11);
    }
}

// ============================================================================
// TEST 2: Free-Free Unconstrained Systems with Rigid-Body Zero Modes
// ============================================================================

#[test]
fn test_2_free_free_1d_and_3d_six_rigid_body_zero_modes() {
    let lanczos = ShiftInvertLanczosSolver::new();

    // Part A: 1D free-free chain (1 rigid-body zero mode + analytical elastic modes).
    let n1d = 60usize;
    let (k1d, m1d) = spring_mass_chain_free(n1d, MatrixStorage::SymmetricLower);
    let sol1d = lanczos
        .solve(&k1d, &m1d, &EigenConfig::normal_modes(8).with_tol(1e-11))
        .unwrap();
    assert!(sol1d.stats.converged);
    assert!(sol1d.stats.shift_used < 0.0);
    assert!(
        sol1d.modes[0].eigenvalue.abs() < 1e-12,
        "1D rigid-body mode = {:.3e}",
        sol1d.modes[0].eigenvalue
    );
    for k in 1..8 {
        let s = ((k as f64) * PI / (2.0 * (n1d as f64))).sin();
        let exact = 4.0 * s * s;
        assert!(
            (sol1d.modes[k].eigenvalue - exact).abs() < 1e-11,
            "1D free-free mode {k}: got {:.15}, exact {:.15}",
            sol1d.modes[k].eigenvalue,
            exact
        );
    }

    // Part B: 3D free-free 2x2x2 Hex8 elastic cube (81 DOFs, EXACTLY 6 rigid-body zero modes!).
    let (k3d, m3d) = assemble_free_free_hex8_mesh(
        2, 2, 2,   // 2x2x2 cube -> 27 nodes -> 81 DOFs
        1.0, 1.0, 1.0,
        1000.0, 0.3, 1.0,
    );

    // Solve with automatic negative shift AND cross-check with explicit shift sigma = -0.5.
    let sol_auto = lanczos
        .solve(&k3d, &m3d, &EigenConfig::normal_modes(14).with_tol(1e-11))
        .unwrap();
    let sol_explicit = lanczos
        .solve(
            &k3d,
            &m3d,
            &EigenConfig::normal_modes(14).with_shift(-0.5).with_tol(1e-11),
        )
        .unwrap();

    assert!(sol_auto.stats.converged);
    assert!(sol_explicit.stats.converged);
    assert_eq!(sol_auto.modes.len(), 14);
    assert!(sol_auto.stats.max_orthogonality_error < 1e-12);
    assert!(sol_auto.stats.max_residual < 1e-10);

    // First 6 modes MUST be rigid-body zero modes (|lambda| < 1e-10)!
    for i in 0..6 {
        assert!(
            sol_auto.modes[i].eigenvalue.abs() < 1e-10,
            "3D rigid-body mode {i} eigenvalue = {:.3e}",
            sol_auto.modes[i].eigenvalue
        );
        assert!(
            sol_explicit.modes[i].eigenvalue.abs() < 1e-10,
            "3D explicit-shift rigid-body mode {i} eigenvalue = {:.3e}",
            sol_explicit.modes[i].eigenvalue
        );
    }

    // Modes 6..14 MUST be strictly positive elastic modes and agree across independent shifts to < 1e-10!
    assert!(
        sol_auto.modes[6].eigenvalue > 100.0,
        "first elastic mode unexpectedly small: {}",
        sol_auto.modes[6].eigenvalue
    );
    for i in 6..14 {
        let rel_diff = (sol_auto.modes[i].eigenvalue - sol_explicit.modes[i].eigenvalue).abs()
            / sol_auto.modes[i].eigenvalue.abs();
        assert!(
            rel_diff < 1e-11,
            "3D elastic mode {i} shift mismatch: auto={:.12} vs explicit={:.12} (rel={:.3e})",
            sol_auto.modes[i].eigenvalue,
            sol_explicit.modes[i].eigenvalue,
            rel_diff
        );
    }

    let vecs: Vec<Vec<f64>> = sol_auto.modes.iter().map(|m| m.eigenvector.clone()).collect();
    assert!(orthogonality_error(&m3d, &vecs) < 1e-12);
}

// ============================================================================
// TEST 3: Degenerate / Repeated Eigenvalues (Multiplicity 2, 3, and 6!)
// ============================================================================

#[test]
fn test_3_degenerate_repeated_eigenvalues_2d_mult2_and_3d_mult3_mult6() {
    let lanczos = ShiftInvertLanczosSolver::new();

    // Part A: 2D symmetric 10x10 square grid (100 DOFs) with exact multiplicity-2 modes!
    let n2 = 10usize;
    let (k2, m2) = grid_2d_laplacian(n2, n2, MatrixStorage::SymmetricLower);
    let mut exact_2d = Vec::new();
    for p in 1..=n2 {
        let sp = ((p as f64) * PI / (2.0 * (n2 as f64 + 1.0))).sin();
        for q in 1..=n2 {
            let sq = ((q as f64) * PI / (2.0 * (n2 as f64 + 1.0))).sin();
            exact_2d.push(4.0 * sp * sp + 4.0 * sq * sq);
        }
    }
    exact_2d.sort_by(|a, b| a.total_cmp(b));

    let k_req_2d = 12usize;
    // Test with default block size (7) AND smaller block size (3) to stress thick-restart multiplicity capture.
    for bsize in [7usize, 3usize] {
        let sol = lanczos
            .solve(
                &k2,
                &m2,
                &EigenConfig::normal_modes(k_req_2d)
                    .with_block_size(bsize)
                    .with_tol(1e-11),
            )
            .unwrap();
        assert!(sol.stats.converged);
        assert_eq!(sol.modes.len(), k_req_2d);
        for i in 0..k_req_2d {
            let err = (sol.modes[i].eigenvalue - exact_2d[i]).abs();
            assert!(
                err < 1e-11,
                "2D square (block={bsize}) mode {i}: got {:.15}, exact {:.15}, err={:.3e}",
                sol.modes[i].eigenvalue,
                exact_2d[i],
                err
            );
        }
        assert!(sol.stats.max_orthogonality_error < 1e-12);
    }

    // Part B: 3D symmetric 6x6x6 cube (216 DOFs) with multiplicity-3 AND multiplicity-6 modes!
    // Modes: (1,1,1) [m=1], (1,1,2) perms [m=3], (1,2,2) perms [m=3],
    //        (1,1,3) perms [m=3], (2,2,2) [m=1], (1,2,3) perms [m=6] => 17 modes total!
    let n3 = 6usize;
    let (k3, m3) = grid_3d_laplacian(n3, n3, n3, MatrixStorage::SymmetricLower);
    let mut exact_3d = Vec::new();
    for p in 1..=n3 {
        let lp = 4.0 * ((p as f64) * PI / (2.0 * (n3 as f64 + 1.0))).sin().powi(2);
        for q in 1..=n3 {
            let lq = 4.0 * ((q as f64) * PI / (2.0 * (n3 as f64 + 1.0))).sin().powi(2);
            for r in 1..=n3 {
                let lr = 4.0 * ((r as f64) * PI / (2.0 * (n3 as f64 + 1.0))).sin().powi(2);
                exact_3d.push(lp + lq + lr);
            }
        }
    }
    exact_3d.sort_by(|a, b| a.total_cmp(b));

    let k_req_3d = 17usize;
    let sol3 = lanczos
        .solve(&k3, &m3, &EigenConfig::normal_modes(k_req_3d).with_tol(1e-11))
        .unwrap();
    assert!(sol3.stats.converged);
    assert_eq!(sol3.modes.len(), k_req_3d);
    for i in 0..k_req_3d {
        let err = (sol3.modes[i].eigenvalue - exact_3d[i]).abs();
        assert!(
            err < 1e-11,
            "3D cube mode {i}: got {:.15}, exact {:.15}, err={:.3e}",
            sol3.modes[i].eigenvalue,
            exact_3d[i],
            err
        );
    }
    assert!(sol3.stats.max_orthogonality_error < 1e-12);
    assert!(sol3.stats.max_residual < 1e-11);
}

// ============================================================================
// TEST 4: Semi-Definite Lumped Mass (Zero Mass on Rotational DOFs)
// ============================================================================

#[test]
fn test_4_semidefinite_lumped_mass_zero_rotational_mass_cantilever_and_free_free() {
    let lanczos = ShiftInvertLanczosSolver::new();
    let subspace = SubspaceIterationSolver::new();

    let ne = 20usize;
    let length = 2.0_f64;
    let ei = 1.0e4_f64;
    let rho_a = 10.0_f64;

    let (k_full, m_full, _, ndof_full) = assemble_euler_bernoulli_beam_raw(ne, length, ei, rho_a);

    // Part A: Cantilever beam (node 0 clamped: w_0 = θ_0 = 0 => 40 active DOFs, ONLY 20 have mass!).
    let (k_cant_dense, na) = slice_active_submatrix(&k_full, ndof_full, 2);
    let (m_cant_dense, _) = slice_active_submatrix(&m_full, ndof_full, 2);
    let k_cant = dense_sym_to_csc(na, &k_cant_dense, MatrixStorage::SymmetricLower);
    let m_cant = dense_sym_to_csc(na, &m_cant_dense, MatrixStorage::SymmetricLower);

    // Extract first 6 modes (using default 1e-10 residual tol, matching the ~3e-11 f64 conditioning
    // floor of a 20-element 4th-order Euler-Bernoulli beam where ||K||_inf / ||K φ_1|| ~ 3e5)
    // and verify against continuous Euler-Bernoulli cantilever theory + SubspaceIteration cross-check (< 1e-11)!
    let sol_cant = lanczos
        .solve(&k_cant, &m_cant, &EigenConfig::normal_modes(6))
        .unwrap();
    assert!(sol_cant.stats.converged);
    assert_eq!(sol_cant.modes.len(), 6);
    assert!(sol_cant.stats.max_residual < 1e-10);
    assert!(sol_cant.modes.iter().all(|m| m.backward_error < 1e-14));
    assert!(sol_cant.stats.max_orthogonality_error < 1e-12);

    let beta_l = [1.875104068711961_f64, 4.694091132974174, 7.854757438237613];
    let factor = (ei / (rho_a * length.powi(4))).sqrt();
    for (idx, &bl) in beta_l.iter().enumerate() {
        let omega_exact = bl * bl * factor;
        let omega_fem = sol_cant.modes[idx].eigenvalue.sqrt();
        let rel_err = (omega_fem - omega_exact).abs() / omega_exact;
        // 20-element lumped mass agrees with continuous beam within ~1% on modes 1..3.
        assert!(
            rel_err < 0.015,
            "Cantilever lumped-mass mode {}: omega_fem={:.6}, exact={:.6}, rel_err={:.3e}",
            idx + 1,
            omega_fem,
            omega_exact,
            rel_err
        );
    }

    // Cross-check Lanczos vs Subspace Iteration on the singular-M system to < 1e-11!
    let sol_cant_sub = subspace
        .solve(&k_cant, &m_cant, &EigenConfig::normal_modes(6))
        .unwrap();
    for i in 0..6 {
        let rel = (sol_cant.modes[i].eigenvalue - sol_cant_sub.modes[i].eigenvalue).abs()
            / sol_cant.modes[i].eigenvalue.abs();
        assert!(rel < 1e-11, "mode {i} Lanczos vs Subspace rel_diff = {rel:.3e}");
    }

    // Verify exact Guyan static condensation: on every extracted mode φ = (w, θ),
    // the rotational DOFs MUST satisfy exact static equilibrium K_rt w + K_rr θ = 0 to machine precision!
    for (mode_idx, mode) in sol_cant.modes.iter().enumerate() {
        let mut k_phi = vec![0.0; na];
        k_cant.spmv(&mode.eigenvector, &mut k_phi).unwrap();
        let max_trans_force = (0..ne)
            .map(|j| k_phi[2 * j].abs())
            .fold(0.0_f64, f64::max);
        let max_rot_moment = (0..ne)
            .map(|j| k_phi[2 * j + 1].abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_rot_moment / max_trans_force < 1e-10,
            "mode {mode_idx} rotational static condensation violation: {max_rot_moment:.3e} / {max_trans_force:.3e}"
        );
    }

    // Request MORE modes (25) than rank(M) = 20: MUST cleanly extract ALL 20 finite physical modes
    // with zero NaN/Inf and zero spurious infinite modes!
    let sol_all = lanczos
        .solve(&k_cant, &m_cant, &EigenConfig::normal_modes(25).with_tol(1e-10))
        .unwrap();
    assert!(sol_all.stats.converged);
    assert_eq!(
        sol_all.modes.len(),
        ne,
        "Expected exactly rank(M) = {ne} finite modes, got {}",
        sol_all.modes.len()
    );
    for m in &sol_all.modes {
        assert!(m.eigenvalue.is_finite() && m.eigenvalue > 0.0);
        assert!(m.residual < 1e-10);
        assert!(m.eigenvector.iter().all(|v| v.is_finite()));
    }

    // Part B: Free-free Euler-Bernoulli beam with lumped translational-only mass!
    // Simultaneously has 2 rigid-body zero modes (heave + pitch) AND 21 zero-mass rotational DOFs!
    let k_ff = dense_sym_to_csc(ndof_full, &k_full, MatrixStorage::SymmetricLower);
    let m_ff = dense_sym_to_csc(ndof_full, &m_full, MatrixStorage::SymmetricLower);
    let sol_ff = lanczos
        .solve(&k_ff, &m_ff, &EigenConfig::normal_modes(6).with_tol(1e-10))
        .unwrap();
    assert!(sol_ff.stats.converged);
    assert_eq!(sol_ff.modes.len(), 6);
    // Modes 0 & 1 are rigid-body heave & pitch (zero to ~1e-16 * ||K||_inf / ||M||_inf; note ||K||_inf = 2.4e8!).
    let scale_ff = k_ff.norm_inf() / m_ff.norm_inf();
    assert!(
        sol_ff.modes[0].eigenvalue.abs() < 1e-15 * scale_ff,
        "rb0 = {:.3e} (scale={:.3e})",
        sol_ff.modes[0].eigenvalue,
        scale_ff
    );
    assert!(
        sol_ff.modes[1].eigenvalue.abs() < 1e-15 * scale_ff,
        "rb1 = {:.3e} (scale={:.3e})",
        sol_ff.modes[1].eigenvalue,
        scale_ff
    );
    // Mode 2 is first flexible free-free bending mode (β_1 L = 4.730040744862704).
    let omega_ff_1_exact = 4.730040744862704_f64.powi(2) * factor;
    let omega_ff_1_fem = sol_ff.modes[2].eigenvalue.sqrt();
    let rel_ff = (omega_ff_1_fem - omega_ff_1_exact).abs() / omega_ff_1_exact;
    assert!(
        rel_ff < 0.01,
        "Free-free beam 1st bending mode: fem={omega_ff_1_fem:.6}, exact={omega_ff_1_exact:.6}"
    );
}

// ============================================================================
// TEST 5: Indefinite Linear Buckling K φ = -λ K_g φ (Euler Column + Mixed Sign + Shifted)
// ============================================================================

#[test]
fn test_5_indefinite_linear_buckling_euler_column_and_mixed_sign_kg() {
    let lanczos = ShiftInvertLanczosSolver::new();
    let subspace = SubspaceIterationSolver::new();

    // Part A: Euler cantilever column buckling (exact P_cr,k = (2k-1)^2 * π^2 E I / (4 L^2)).
    let ne = 20usize;
    let length = 3.0_f64;
    let ei = 5.0e4_f64;
    let (k_full, _, kg_full, ndof_full) = assemble_euler_bernoulli_beam_raw(ne, length, ei, 1.0);
    let (k_sub, na) = slice_active_submatrix(&k_full, ndof_full, 2);
    let (kg_sub, _) = slice_active_submatrix(&kg_full, ndof_full, 2);
    let k_col = dense_sym_to_csc(na, &k_sub, MatrixStorage::SymmetricLower);
    let kg_col = dense_sym_to_csc(na, &kg_sub, MatrixStorage::SymmetricLower);

    let sol_euler = lanczos
        .solve(&k_col, &kg_col, &EigenConfig::linear_buckling(4))
        .unwrap();
    assert!(sol_euler.stats.converged);
    assert_eq!(sol_euler.modes.len(), 4);
    assert!(sol_euler.stats.max_residual < 1e-10);
    assert!(
        sol_euler.modes.iter().all(|m| m.backward_error < 1e-13),
        "euler backward_errors = {:?}",
        sol_euler.modes.iter().map(|m| m.backward_error).collect::<Vec<_>>()
    );
    assert!(
        sol_euler.stats.max_orthogonality_error < 1e-12,
        "euler stats = {:?}",
        sol_euler.stats
    );

    let p_cr_1 = PI * PI * ei / (4.0 * length * length);
    for k_mode in 0..4 {
        let mult = (2 * k_mode + 1) as f64;
        let p_exact = mult * mult * p_cr_1;
        let p_fem = sol_euler.modes[k_mode].eigenvalue;
        let rel_err = (p_fem - p_exact).abs() / p_exact;
        assert!(
            rel_err < 1e-3,
            "Euler buckling mode {}: fem={:.6}, exact={:.6}, rel_err={:.3e}",
            k_mode + 1,
            p_fem,
            p_exact,
            rel_err
        );
    }

    // Reversing load direction (tension: +K_g -> -K_g) MUST negate every buckling load factor!
    let kg_tens_vals: Vec<f64> = kg_sub.iter().map(|&v| -v).collect();
    let kg_tens = dense_sym_to_csc(na, &kg_tens_vals, MatrixStorage::SymmetricLower);
    let sol_tens = lanczos
        .solve(&k_col, &kg_tens, &EigenConfig::linear_buckling(4))
        .unwrap();
    assert!(sol_tens.stats.converged);
    for i in 0..4 {
        assert!(
            (sol_tens.modes[i].eigenvalue + sol_euler.modes[i].eigenvalue).abs()
                / sol_euler.modes[i].eigenvalue
                < 1e-12
        );
    }

    // Part B: Mixed-sign symmetric indefinite K_g with exact analytical eigenvalues (both + and -!)
    // plus zero-Kg unloaded DOFs!
    // Construct block-coupled SPD K and indefinite K_g by orthogonal similarity on blocks:
    //   20-DOF chain A (in compression: K_g = -I -> positive λ_k = 4 sin^2(kπ/42))
    //   20-DOF chain B (in tension:     K_g = +2*I -> negative λ_k = -2 sin^2(kπ/42))
    //   6 unloaded DOFs (K = diag(10..15), K_g = 0 -> infinite λ, must be ignored cleanly!)
    let n_a = 20usize;
    let n_b = 20usize;
    let n_u = 6usize;
    let n_tot = n_a + n_b + n_u;
    let mut k_triplets = Vec::new();
    let mut kg_triplets = Vec::new();

    for i in 0..n_a {
        k_triplets.push((i, i, 2.0));
        if i + 1 < n_a {
            k_triplets.push((i + 1, i, -1.0));
        }
        kg_triplets.push((i, i, -1.0));
    }
    for i in 0..n_b {
        let g = n_a + i;
        k_triplets.push((g, g, 2.0));
        if i + 1 < n_b {
            k_triplets.push((g + 1, g, -1.0));
        }
        kg_triplets.push((g, g, 2.0));
    }
    for i in 0..n_u {
        let g = n_a + n_b + i;
        k_triplets.push((g, g, 10.0 + i as f64));
        // Zero K_g on unloaded DOFs!
    }

    let k_mix = build_csc_symmetric(n_tot, MatrixStorage::SymmetricLower, &k_triplets);
    let kg_mix = build_csc_symmetric(n_tot, MatrixStorage::SymmetricLower, &kg_triplets);

    let mut exact_mix: Vec<f64> = Vec::new();
    for k in 1..=n_a {
        let s = ((k as f64) * PI / (2.0 * (n_a as f64 + 1.0))).sin();
        exact_mix.push(4.0 * s * s);
    }
    for k in 1..=n_b {
        let s = ((k as f64) * PI / (2.0 * (n_b as f64 + 1.0))).sin();
        exact_mix.push(-2.0 * s * s);
    }
    exact_mix.sort_by(|a, b| a.abs().total_cmp(&b.abs()).then_with(|| a.total_cmp(b)));

    let sol_mix = lanczos
        .solve(&k_mix, &kg_mix, &EigenConfig::linear_buckling(10).with_tol(1e-11))
        .unwrap();
    assert!(sol_mix.stats.converged);
    assert_eq!(sol_mix.modes.len(), 10);
    assert!(sol_mix.stats.max_residual < 1e-11);
    assert!(sol_mix.stats.max_orthogonality_error < 1e-12);

    // Must capture BOTH positive and negative buckling loads!
    assert!(sol_mix.modes.iter().any(|m| m.eigenvalue > 0.0));
    assert!(sol_mix.modes.iter().any(|m| m.eigenvalue < 0.0));
    for i in 0..10 {
        let err = (sol_mix.modes[i].eigenvalue - exact_mix[i]).abs();
        assert!(
            err < 1e-11,
            "Mixed buckling mode {i}: got {:.15}, exact {:.15}, err={:.3e}",
            sol_mix.modes[i].eigenvalue,
            exact_mix[i],
            err
        );
    }

    // Cross-check with SubspaceIterationSolver!
    let sol_mix_sub = subspace
        .solve(&k_mix, &kg_mix, &EigenConfig::linear_buckling(10).with_tol(1e-11))
        .unwrap();
    assert!(sol_mix_sub.stats.converged);
    for i in 0..10 {
        assert!((sol_mix_sub.modes[i].eigenvalue - exact_mix[i]).abs() < 1e-11);
    }

    // Test NONZERO SHIFT sigma = 0.15 where A_sigma = K + 0.15 * K_g is INDEFINITE
    // (past several positive eigenvalues!), proving K-inner-product symmetry holds for ANY sigma!
    let sigma_indef = 0.15_f64;
    let mut exact_near_sigma = exact_mix.clone();
    exact_near_sigma.sort_by(|a, b| {
        (a - sigma_indef)
            .abs()
            .total_cmp(&(b - sigma_indef).abs())
            .then_with(|| a.total_cmp(b))
    });
    let sol_shifted = lanczos
        .solve(
            &k_mix,
            &kg_mix,
            &EigenConfig::linear_buckling(6)
                .with_shift(sigma_indef)
                .with_target(EigenTarget::ClosestToShift)
                .with_tol(1e-11),
        )
        .unwrap();
    assert!(sol_shifted.stats.converged);
    assert_eq!(sol_shifted.stats.factorization_backend, "solver.faer_lu");
    for i in 0..6 {
        let err = (sol_shifted.modes[i].eigenvalue - exact_near_sigma[i]).abs();
        assert!(
            err < 1e-11,
            "Shifted indefinite buckling mode {i}: got {:.15}, exact {:.15}, err={:.3e}",
            sol_shifted.modes[i].eigenvalue,
            exact_near_sigma[i],
            err
        );
    }

    // Test EigenTarget::SmallestPositive (compressive buckling loads only!).
    let mut exact_pos: Vec<f64> = exact_mix.iter().copied().filter(|&v| v > 0.0).collect();
    exact_pos.sort_by(|a, b| a.total_cmp(b));
    let sol_pos = lanczos
        .solve(
            &k_mix,
            &kg_mix,
            &EigenConfig::linear_buckling(5)
                .with_target(EigenTarget::SmallestPositive)
                .with_tol(1e-11),
        )
        .unwrap();
    assert!(sol_pos.stats.converged);
    for i in 0..5 {
        assert!((sol_pos.modes[i].eigenvalue - exact_pos[i]).abs() < 1e-11);
    }

    // Part C: Irreducibly coupled mixed-sign indefinite K_g (single 40-DOF chain whose left half
    // is compressed and right half is tensioned, coupled across the center node).
    let nc = 40usize;
    let mut kc_t = Vec::new();
    let mut kgc_t = Vec::new();
    for i in 0..nc {
        kc_t.push((i, i, 2.0));
        if i + 1 < nc {
            kc_t.push((i + 1, i, -1.0));
            let s = if i < nc / 2 { -1.0 } else { 1.5 };
            kgc_t.push((i, i, s));
            kgc_t.push((i + 1, i + 1, s));
            kgc_t.push((i + 1, i, -0.25 * s));
        }
    }
    let kc = build_csc_symmetric(nc, MatrixStorage::SymmetricLower, &kc_t);
    let kgc = build_csc_symmetric(nc, MatrixStorage::SymmetricLower, &kgc_t);
    let sol_c_lan = lanczos
        .solve(&kc, &kgc, &EigenConfig::linear_buckling(8).with_tol(1e-11))
        .unwrap();
    let sol_c_sub = subspace
        .solve(&kc, &kgc, &EigenConfig::linear_buckling(8).with_tol(1e-11))
        .unwrap();
    assert!(sol_c_lan.stats.converged && sol_c_sub.stats.converged);
    assert!(sol_c_lan.modes.iter().any(|m| m.eigenvalue > 0.0));
    assert!(sol_c_lan.modes.iter().any(|m| m.eigenvalue < 0.0));
    assert!(sol_c_lan.stats.max_orthogonality_error < 1e-12);
    for i in 0..8 {
        let rel = (sol_c_lan.modes[i].eigenvalue - sol_c_sub.modes[i].eigenvalue).abs()
            / sol_c_lan.modes[i].eigenvalue.abs();
        assert!(rel < 1e-11, "coupled mixed buckling mode {i} mismatch: {rel:.3e}");
    }
}

// ============================================================================
// TEST 6: Window Filtering, Forced Thick Restarts, Plugin Registry & Diagnostics
// ============================================================================

#[test]
fn test_6_windowed_search_thick_restart_plugin_registry_and_error_guards() {
    let lanczos = ShiftInvertLanczosSolver::new();

    // 1. Plugin registration under EIGEN_SOLVER_SLOT + trait-object (`&dyn EigenSolver`) dispatch.
    let mut reg = PluginRegistry::new();
    register_plugins(&mut reg).unwrap();
    let d_lanczos = reg.get(SOLVER_EIGEN_LANCZOS_ID).expect("lanczos registered");
    assert_eq!(d_lanczos.slot, EIGEN_SOLVER_SLOT);
    let d_subspace = reg.get(SOLVER_EIGEN_SUBSPACE_ID).expect("subspace registered");
    assert_eq!(d_subspace.slot, EIGEN_SOLVER_SLOT);
    let dyn_solver: &dyn EigenSolver = &lanczos;
    assert_eq!(dyn_solver.descriptor().id, SOLVER_EIGEN_LANCZOS_ID);
    let eye_small = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::SymmetricLower,
        &[(0, 0, 1.0), (1, 1, 2.0)],
    )
    .unwrap();
    let m_small = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::SymmetricLower,
        &[(0, 0, 1.0), (1, 1, 1.0)],
    )
    .unwrap();
    let sol_dyn = dyn_solver
        .solve(&eye_small, &m_small, &EigenConfig::normal_modes(2))
        .unwrap();
    assert_eq!(sol_dyn.stats.problem, EigenProblemKind::NormalModes);
    assert!((sol_dyn.modes[0].eigenvalue - 1.0).abs() < 1e-13);
    assert!((sol_dyn.modes[1].eigenvalue - 2.0).abs() < 1e-13);

    // 2. Interior frequency window [f_min, f_max] with num_modes = None (EIGRL band search).
    let n = 100usize;
    let (k, m) = spring_mass_chain_fixed(n, MatrixStorage::SymmetricLower);
    let all_exact: Vec<f64> = (1..=n)
        .map(|i| 4.0 * ((i as f64) * PI / (2.0 * (n as f64 + 1.0))).sin().powi(2))
        .collect();
    // Pick frequency band strictly covering modes 5..=9 (1-based indices 4..=8).
    let f_lo = 0.5 * (all_exact[3].sqrt() + all_exact[4].sqrt()) / (2.0 * PI);
    let f_hi = 0.5 * (all_exact[8].sqrt() + all_exact[9].sqrt()) / (2.0 * PI);
    let sol_band = lanczos
        .solve(
            &k,
            &m,
            &EigenConfig::normal_modes(0)
                .with_num_modes(None)
                .with_window(EigenWindow::FrequencyHz {
                    min_hz: Some(f_lo),
                    max_hz: Some(f_hi),
                })
                .with_tol(1e-11),
        )
        .unwrap();
    assert!(sol_band.stats.converged);
    assert_eq!(sol_band.modes.len(), 5, "Expected exactly modes 5..=9 in band");
    for (idx, mode) in sol_band.modes.iter().enumerate() {
        assert!((mode.eigenvalue - all_exact[4 + idx]).abs() < 1e-11);
    }

    // 3. Forced Thick Restart on n = 150 with tight subspace_dim = 22 and block_size = 3.
    let (k150, m150) = spring_mass_chain_fixed(150, MatrixStorage::SymmetricLower);
    let sol_restart = lanczos
        .solve(
            &k150,
            &m150,
            &EigenConfig::normal_modes(10)
                .with_block_size(3)
                .with_subspace_dim(22)
                .with_max_restarts(40)
                .with_tol(1e-11),
        )
        .unwrap();
    assert!(sol_restart.stats.converged);
    assert!(sol_restart.stats.restarts >= 1, "Expected at least 1 thick restart");
    assert!(sol_restart.stats.max_residual < 1e-11);
    assert!(sol_restart.stats.max_orthogonality_error < 1e-12);
    for i in 0..10 {
        let exact = 4.0 * (((i + 1) as f64) * PI / (2.0 * 151.0)).sin().powi(2);
        assert!((sol_restart.modes[i].eigenvalue - exact).abs() < 1e-11);
    }

    // 4. Error & capability guards:
    //    - Unsymmetric matrix rejected with CAPABILITY_MISMATCH
    let unsym = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::General,
        &[(0, 0, 2.0), (0, 1, 1.0), (1, 0, 3.0), (1, 1, 2.0)],
    )
    .unwrap();
    let eye2 = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::SymmetricLower,
        &[(0, 0, 1.0), (1, 1, 1.0)],
    )
    .unwrap();
    assert_eq!(
        lanczos
            .solve(&unsym, &eye2, &EigenConfig::normal_modes(1))
            .unwrap_err()
            .code
            .as_str(),
        ErrorCode::CAPABILITY_MISMATCH
    );

    //    - Indefinite M rejected in NormalModes with NUMERICAL_FAILURE
    let indef_m = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::SymmetricLower,
        &[(0, 0, 1.0), (1, 1, -1.0)],
    )
    .unwrap();
    assert_eq!(
        lanczos
            .solve(&eye2, &indef_m, &EigenConfig::normal_modes(1))
            .unwrap_err()
            .code
            .as_str(),
        ErrorCode::NUMERICAL_FAILURE
    );

    //    - Singular K rejected in LinearBuckling (sigma = 0 requires SPD K)
    let sing_k = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::SymmetricLower,
        &[(0, 0, 1.0), (1, 0, -1.0), (1, 1, 1.0)],
    )
    .unwrap();
    assert_eq!(
        lanczos
            .solve(&sing_k, &eye2, &EigenConfig::linear_buckling(1))
            .unwrap_err()
            .code
            .as_str(),
        ErrorCode::NUMERICAL_FAILURE
    );

    //    - Zero mass matrix rejected cleanly
    let zero_m = CscMatrix::from_triplets(2, 2, MatrixStorage::SymmetricLower, &[]).unwrap();
    assert_eq!(
        lanczos
            .solve(&eye2, &zero_m, &EigenConfig::normal_modes(1))
            .unwrap_err()
            .code
            .as_str(),
        ErrorCode::NUMERICAL_FAILURE
    );

    //    - Unbounded window with num_modes = None rejected with INVALID_ARGUMENT
    assert_eq!(
        lanczos
            .solve(
                &eye2,
                &eye2,
                &EigenConfig::normal_modes(0).with_num_modes(None)
            )
            .unwrap_err()
            .code
            .as_str(),
        ErrorCode::INVALID_ARGUMENT
    );

    // 5. Degenerate small edge cases (n = 0, num_modes = 0, n = 1) + larger 625-DOF 2D grid scalability.
    let empty = CscMatrix::from_triplets(0, 0, MatrixStorage::SymmetricLower, &[]).unwrap();
    let sol_empty = lanczos
        .solve(&empty, &empty, &EigenConfig::normal_modes(4))
        .unwrap();
    assert!(sol_empty.stats.converged && sol_empty.modes.is_empty());

    let sol_zero_k = lanczos
        .solve(&eye2, &eye2, &EigenConfig::normal_modes(0))
        .unwrap();
    assert!(sol_zero_k.stats.converged && sol_zero_k.modes.is_empty());

    let k1 = CscMatrix::from_triplets(1, 1, MatrixStorage::SymmetricLower, &[(0, 0, 9.0)]).unwrap();
    let m1 = CscMatrix::from_triplets(1, 1, MatrixStorage::SymmetricLower, &[(0, 0, 3.0)]).unwrap();
    let sol1 = lanczos
        .solve(&k1, &m1, &EigenConfig::normal_modes(1).with_tol(1e-12))
        .unwrap();
    assert!(sol1.stats.converged);
    assert!((sol1.modes[0].eigenvalue - 3.0).abs() < 1e-13);

    // 25x25 = 625-DOF 2D symmetric square grid: 15 lowest modes (including repeated mult-2 pairs).
    let n25 = 25usize;
    let (k625, m625) = grid_2d_laplacian(n25, n25, MatrixStorage::SymmetricLower);
    let mut exact_625 = Vec::with_capacity(n25 * n25);
    for p in 1..=n25 {
        let lp = 4.0 * ((p as f64) * PI / (2.0 * (n25 as f64 + 1.0))).sin().powi(2);
        for q in 1..=n25 {
            let lq = 4.0 * ((q as f64) * PI / (2.0 * (n25 as f64 + 1.0))).sin().powi(2);
            exact_625.push(lp + lq);
        }
    }
    exact_625.sort_by(|a, b| a.total_cmp(b));
    let sol_625 = lanczos
        .solve(&k625, &m625, &EigenConfig::normal_modes(15).with_tol(1e-11))
        .unwrap();
    assert!(sol_625.stats.converged);
    assert_eq!(sol_625.modes.len(), 15);
    assert!(sol_625.stats.max_residual < 1e-11);
    assert!(sol_625.stats.max_orthogonality_error < 1e-12);
    for i in 0..15 {
        assert!(
            (sol_625.modes[i].eigenvalue - exact_625[i]).abs() < 1e-11,
            "625-DOF mode {i}: got {:.15}, exact {:.15}",
            sol_625.modes[i].eigenvalue,
            exact_625[i]
        );
    }
}
