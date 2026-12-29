//! Craig-Bampton Component Mode Synthesis (CMS) Superelement Reduction (`cms.rs`).
//!
//! ## Exact Craig-Bampton (1968) Formulation
//! Given global symmetric stiffness $K$ and mass $M$ partitioned into:
//! - Boundary (interface / retained) DOFs $b$ ($|b| = n_b$),
//! - Interior (eliminated) DOFs $i$ ($|i| = n_i$),
//! - Optional fixed (SPC) DOFs $s$ (eliminated before reduction, recovered as zero):
//!
//! 1. **Factorize $K_{ii}$ ONCE** via L2 [`kits::algebra::LinearSolver`] (`analyze -> factorize`).
//! 2. **Static Constraint Modes** $\Phi_c \in \mathbb{R}^{n_i \times n_b}$:
//!    $$K_{ii} \Phi_c = -K_{ib}$$
//! 3. **Fixed-Interface Normal Modes** $\Phi_n \in \mathbb{R}^{n_i \times k}$:
//!    $$K_{ii} \phi_r = \omega_r^2 M_{ii} \phi_r, \qquad \Phi_n^T M_{ii} \Phi_n = I_k, \qquad \Phi_n^T K_{ii} \Phi_n = \Lambda_k$$
//!    computed via shift-invert Bathe Subspace Iteration reusing the single `NumericFactor` of $K_{ii}$!
//! 4. **Craig-Bampton Transformation**:
//!    $$T_{CB} = \begin{bmatrix} I_{bb} & 0 \\ \Phi_c & \Phi_n \end{bmatrix}, \qquad \begin{bmatrix} u_b \\ u_i \end{bmatrix} = T_{CB} \begin{bmatrix} u_b \\ q_n \end{bmatrix}$$
//! 5. **Exact Reduced Superelement Matrices** $(K_{CB}, M_{CB}) \in \mathbb{R}^{(n_b+k)\times(n_b+k)}$:
//!    $$K_{CB} = \begin{bmatrix} K_{bb} + K_{bi} \Phi_c & 0 \\ 0 & \Lambda_k \end{bmatrix}, \qquad M_{CB} = \begin{bmatrix} M_{bb}^* & M_{bn}^* \\ (M_{bn}^*)^T & I_k \end{bmatrix}$$
//! 6. **Full Displacement & Mode Recovery**:
//!    $u_{\text{full}} = \text{scatter}(T_{CB} q_{CB})$.

use std::collections::BTreeSet;

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::KernelResult;
use kits::algebra::{LinearSolver, NumericFactor};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};

use crate::assembly::SparseMatrixBuilder;

/// Configuration for Craig-Bampton CMS superelement reduction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CmsConfig {
    /// Number of fixed-interface normal modes `k` retained in the reduced basis.
    pub num_fixed_interface_modes: usize,
    /// Relative eigenvalue convergence tolerance for subspace iteration on `(K_ii, M_ii)`.
    pub eigen_tol: f64,
    /// Maximum subspace iteration sweeps for fixed-interface eigenmodes.
    pub max_subspace_iters: usize,
    /// Optional explicit subspace dimension (`None` = `min(n_i, max(2*k, k + 8))`).
    pub subspace_dim: Option<usize>,
}

impl Default for CmsConfig {
    fn default() -> Self {
        Self {
            num_fixed_interface_modes: 10,
            eigen_tol: 1e-11,
            max_subspace_iters: 120,
            subspace_dim: None,
        }
    }
}

/// Reduced Craig-Bampton superelement holding `(K_CB, M_CB)`, basis matrices `(Φ_c, Φ_n)`,
/// DOF partitions, and exact recovery methods.
#[derive(Debug, Clone)]
pub struct CraigBamptonModel {
    /// Total DOFs in the full physical system.
    pub full_num_dofs: usize,
    /// Global DOF indices of retained boundary DOFs `b` (`len = n_b`).
    pub boundary_dofs: Vec<usize>,
    /// Global DOF indices of eliminated interior DOFs `i` (`len = n_i`).
    pub interior_dofs: Vec<usize>,
    /// Global DOF indices fixed to zero by SPCs prior to reduction (`len = n_s`).
    pub fixed_dofs: Vec<usize>,
    /// Static constraint modes `Φ_c` (column-major: `n_b` columns, each of length `n_i`).
    pub phi_c: Vec<Vec<f64>>,
    /// Fixed-interface normal modes `Φ_n` (column-major: `k` columns, each of length `n_i`, `M_ii`-orthonormal).
    pub phi_n: Vec<Vec<f64>>,
    /// Fixed-interface eigenvalues `ω_r^2` (rad²/s², length `k`, sorted ascending).
    pub fixed_interface_eigenvalues: Vec<f64>,
    /// Reduced stiffness matrix `K_CB` (`(n_b + k) × (n_b + k)`, dense symmetric).
    pub k_cb: Vec<Vec<f64>>,
    /// Reduced mass matrix `M_CB` (`(n_b + k) × (n_b + k)`, dense symmetric).
    pub m_cb: Vec<Vec<f64>>,
    /// Reduced stiffness matrix `K_CB` as sparse `CscMatrix` (`General`).
    pub k_cb_csc: CscMatrix,
    /// Reduced mass matrix `M_CB` as sparse `CscMatrix` (`General`).
    pub m_cb_csc: CscMatrix,
    /// Subspace iteration sweeps used to compute fixed-interface modes.
    pub subspace_iterations: usize,
}

impl CraigBamptonModel {
    /// Number of boundary DOFs `n_b`.
    pub fn num_boundary(&self) -> usize {
        self.boundary_dofs.len()
    }

    /// Number of retained fixed-interface normal modes `k`.
    pub fn num_modes(&self) -> usize {
        self.phi_n.len()
    }

    /// Reduced superelement DOF count `n_cb = n_b + k`.
    pub fn reduced_dofs(&self) -> usize {
        self.boundary_dofs.len() + self.phi_n.len()
    }

    /// Active full DOF count before reduction (`n_b + n_i`).
    pub fn active_full_dofs(&self) -> usize {
        self.boundary_dofs.len() + self.interior_dofs.len()
    }

    /// Fractional DOF reduction ratio `1.0 - reduced_dofs / active_full_dofs`.
    pub fn reduction_ratio(&self) -> f64 {
        let active = self.active_full_dofs();
        if active == 0 {
            0.0
        } else {
            1.0 - (self.reduced_dofs() as f64) / (active as f64)
        }
    }

    /// Projects a full-space force vector `f_full` (`len = full_num_dofs`) into reduced
    /// Craig-Bampton coordinates: `f_cb = T_CB^T f = [f_b + Φ_c^T f_i; Φ_n^T f_i]`.
    pub fn reduce_force(&self, f_full: &[f64]) -> KernelResult<Vec<f64>> {
        if f_full.len() != self.full_num_dofs {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "f_full len {} != full_num_dofs {}",
                    f_full.len(),
                    self.full_num_dofs
                ),
            ));
        }
        let n_b = self.num_boundary();
        let k = self.num_modes();
        let mut f_cb = vec![0.0; n_b + k];
        for (bi, &gd) in self.boundary_dofs.iter().enumerate() {
            let mut val = f_full[gd];
            for (ii, &id) in self.interior_dofs.iter().enumerate() {
                val += self.phi_c[bi][ii] * f_full[id];
            }
            f_cb[bi] = val;
        }
        for r in 0..k {
            let mut val = 0.0;
            for (ii, &id) in self.interior_dofs.iter().enumerate() {
                val += self.phi_n[r][ii] * f_full[id];
            }
            f_cb[n_b + r] = val;
        }
        Ok(f_cb)
    }

    /// Recovers full physical-space displacement vector `u_full` (`len = full_num_dofs`)
    /// from reduced Craig-Bampton coordinates `q_cb = [u_b; q_n]`.
    pub fn recover_displacement(&self, q_cb: &[f64]) -> KernelResult<Vec<f64>> {
        let n_cb = self.reduced_dofs();
        if q_cb.len() != n_cb {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("q_cb len {} != reduced_dofs {n_cb}", q_cb.len()),
            ));
        }
        let n_b = self.num_boundary();
        let k = self.num_modes();
        let mut u_full = vec![0.0; self.full_num_dofs];
        for (bi, &gd) in self.boundary_dofs.iter().enumerate() {
            u_full[gd] = q_cb[bi];
        }
        for (ii, &id) in self.interior_dofs.iter().enumerate() {
            let mut val = 0.0;
            for bi in 0..n_b {
                val += self.phi_c[bi][ii] * q_cb[bi];
            }
            for r in 0..k {
                val += self.phi_n[r][ii] * q_cb[n_b + r];
            }
            u_full[id] = val;
        }
        Ok(u_full)
    }

    /// Solves a static equilibrium problem `K_CB q_CB = f_CB` (with optional fixed boundary
    /// indices `fixed_boundary_local` in `0..n_b`) and recovers full displacements `u_full`.
    pub fn solve_static(
        &self,
        f_full: &[f64],
        fixed_boundary_local: &[usize],
    ) -> KernelResult<(Vec<f64>, Vec<f64>)> {
        let f_cb = self.reduce_force(f_full)?;
        let n_cb = self.reduced_dofs();
        let fixed_set: BTreeSet<usize> = fixed_boundary_local.iter().copied().collect();
        let free: Vec<usize> = (0..n_cb).filter(|i| !fixed_set.contains(i)).collect();
        let m = free.len();
        let mut a = vec![vec![0.0; m]; m];
        let mut b = vec![0.0; m];
        for (r, &ir) in free.iter().enumerate() {
            b[r] = f_cb[ir];
            for (c, &ic) in free.iter().enumerate() {
                a[r][c] = self.k_cb[ir][ic];
            }
        }
        let x = solve_dense_gaussian(&mut a, &mut b)?;
        let mut q_cb = vec![0.0; n_cb];
        for (r, &ir) in free.iter().enumerate() {
            q_cb[ir] = x[r];
        }
        let u_full = self.recover_displacement(&q_cb)?;
        Ok((q_cb, u_full))
    }

    /// Solves the reduced generalized eigenproblem `K_CB ψ = ω² M_CB ψ` (with optional fixed
    /// boundary indices `fixed_boundary_local` in `0..n_b`), returning the lowest `num_modes`
    /// `(eigenvalues_rad_sq, frequencies_hz, full_mode_shapes)`!
    pub fn solve_eigenmodes(
        &self,
        num_modes: usize,
        fixed_boundary_local: &[usize],
    ) -> KernelResult<CmsModalResult> {
        let n_cb = self.reduced_dofs();
        let fixed_set: BTreeSet<usize> = fixed_boundary_local.iter().copied().collect();
        let free: Vec<usize> = (0..n_cb).filter(|i| !fixed_set.contains(i)).collect();
        let m = free.len();
        if m == 0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                "CMS modal solve has 0 free reduced DOFs",
            ));
        }
        let mut k_sub = vec![vec![0.0; m]; m];
        let mut m_sub = vec![vec![0.0; m]; m];
        for (r, &ir) in free.iter().enumerate() {
            for (c, &ic) in free.iter().enumerate() {
                k_sub[r][c] = self.k_cb[ir][ic];
                m_sub[r][c] = self.m_cb[ir][ic];
            }
        }
        let (eigs, vecs) = solve_dense_generalized_eigen(&k_sub, &m_sub)?;
        let take = num_modes.min(eigs.len());
        let mut eigenvalues = Vec::with_capacity(take);
        let mut frequencies_hz = Vec::with_capacity(take);
        let mut reduced_modes = Vec::with_capacity(take);
        let mut full_modes = Vec::with_capacity(take);
        let two_pi = 2.0 * std::f64::consts::PI;

        for r in 0..take {
            let lam = eigs[r];
            eigenvalues.push(lam);
            frequencies_hz.push(lam.max(0.0).sqrt() / two_pi);
            let mut q_cb = vec![0.0; n_cb];
            for (idx, &ir) in free.iter().enumerate() {
                q_cb[ir] = vecs[r][idx];
            }
            let u_full = self.recover_displacement(&q_cb)?;
            reduced_modes.push(q_cb);
            full_modes.push(u_full);
        }

        Ok(CmsModalResult {
            eigenvalues,
            frequencies_hz,
            reduced_modes,
            full_modes,
        })
    }
}

/// Modal analysis result from a reduced [`CraigBamptonModel`] (or full-model reference solve).
#[derive(Debug, Clone)]
pub struct CmsModalResult {
    /// Generalized eigenvalues `ω_r^2` (rad²/s², ascending).
    pub eigenvalues: Vec<f64>,
    /// Natural frequencies `f_r = ω_r / (2π)` in Hz.
    pub frequencies_hz: Vec<f64>,
    /// Reduced-space mode shapes `ψ_r` (length `n_cb`).
    pub reduced_modes: Vec<Vec<f64>>,
    /// Full physical-space recovered mode shapes `φ_r = T_CB ψ_r` (length `full_num_dofs`).
    pub full_modes: Vec<Vec<f64>>,
}

/// Performs exact Craig-Bampton Component Mode Synthesis reduction on `(K, M)`.
///
/// - `boundary_dofs`: retained interface DOFs (`b`-set).
/// - `fixed_dofs`: homogeneous SPC DOFs (`s`-set, eliminated as zero prior to reduction).
/// - All remaining DOFs form the interior `i`-set condensed via `Φ_c` + `k` fixed-interface modes `Φ_n`.
pub fn build_craig_bampton(
    k_full: &CscMatrix,
    m_full: &CscMatrix,
    boundary_dofs: &[usize],
    fixed_dofs: &[usize],
    solver: &dyn LinearSolver,
    cfg: CmsConfig,
) -> KernelResult<CraigBamptonModel> {
    let n = k_full.nrows();
    if k_full.ncols() != n || m_full.nrows() != n || m_full.ncols() != n {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!(
                "CMS requires square matching K ({}x{}) and M ({}x{})",
                k_full.nrows(),
                k_full.ncols(),
                m_full.nrows(),
                m_full.ncols()
            ),
        ));
    }

    let fixed_set: BTreeSet<usize> = fixed_dofs.iter().copied().collect();
    let mut boundary_set: BTreeSet<usize> = BTreeSet::new();
    let mut b_dofs = Vec::with_capacity(boundary_dofs.len());
    for &d in boundary_dofs {
        if d >= n {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("CMS boundary DOF {d} out of bounds (n = {n})"),
            ));
        }
        if fixed_set.contains(&d) {
            continue;
        }
        if boundary_set.insert(d) {
            b_dofs.push(d);
        }
    }
    let mut i_dofs = Vec::new();
    for d in 0..n {
        if !fixed_set.contains(&d) && !boundary_set.contains(&d) {
            i_dofs.push(d);
        }
    }

    let n_b = b_dofs.len();
    let n_i = i_dofs.len();
    if n_i == 0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "CMS interior DOF set is empty; nothing to condense",
        ));
    }

    let k_gen = expand_general(k_full)?;
    let m_gen = expand_general(m_full)?;

    let mut b_idx_map = vec![None; n];
    for (bi, &d) in b_dofs.iter().enumerate() {
        b_idx_map[d] = Some(bi);
    }
    let mut i_idx_map = vec![None; n];
    for (ii, &d) in i_dofs.iter().enumerate() {
        i_idx_map[d] = Some(ii);
    }

    // Extract partitioned blocks: K_ii, M_ii (sparse General), K_ib, K_bb, M_ib, M_bb
    let (k_ii, k_ib_cols, k_bb) = extract_partition_blocks(&k_gen, n_b, n_i, &b_idx_map, &i_idx_map)?;
    let (m_ii, m_ib_cols, m_bb) = extract_partition_blocks(&m_gen, n_b, n_i, &b_idx_map, &i_idx_map)?;

    // 1. Factorize K_ii ONCE via L2 LinearSolver!
    let v0 = VersionChain::new();
    let sym = solver.analyze(&k_ii.pattern(), v0.pattern)?;
    let k_ii_factor = solver.factorize(sym.as_ref(), &k_ii, v0.numeric)?;

    // 2. Static constraint modes: K_ii Φ_c = -K_ib
    let mut phi_c: Vec<Vec<f64>> = Vec::with_capacity(n_b);
    for bi in 0..n_b {
        let neg_kib: Vec<f64> = k_ib_cols[bi].iter().map(|&v| -v).collect();
        let mut col = vec![0.0; n_i];
        k_ii_factor.solve(&neg_kib, &mut col)?;
        phi_c.push(col);
    }

    // 3. Fixed-interface normal modes via shift-invert Bathe Subspace Iteration reusing k_ii_factor!
    let k_req = cfg.num_fixed_interface_modes.min(n_i);
    let (fixed_eigs, phi_n, subspace_iters) = if k_req > 0 {
        solve_sparse_lowest_modes_subspace(
            &k_ii,
            &m_ii,
            k_ii_factor.as_ref(),
            k_req,
            cfg.subspace_dim,
            cfg.eigen_tol,
            cfg.max_subspace_iters,
        )?
    } else {
        (Vec::new(), Vec::new(), 0)
    };
    let k = phi_n.len();
    let n_cb = n_b + k;

    // 4. Assemble exact reduced K_CB and M_CB!
    // K_CB = [[K_bb + K_bi Φ_c, 0], [0, Λ_k]]
    // (Note K_bi = K_ib^T so (K_bi Φ_c)[a][b] = dot(k_ib_cols[a], phi_c[b]))
    let mut k_cb = vec![vec![0.0; n_cb]; n_cb];
    for a in 0..n_b {
        for b in a..n_b {
            let val = k_bb[a][b] + dot_slice(&k_ib_cols[a], &phi_c[b]);
            k_cb[a][b] = val;
            k_cb[b][a] = val;
        }
    }
    for r in 0..k {
        k_cb[n_b + r][n_b + r] = fixed_eigs[r];
    }

    // M_CB = [[M_bb*, M_bn*], [M_bn*^T, I_k]]
    // Precompute M_ii * Φ_c and M_ii * Φ_n
    let mut mii_phic: Vec<Vec<f64>> = Vec::with_capacity(n_b);
    for bi in 0..n_b {
        let mut v = vec![0.0; n_i];
        m_ii.spmv(&phi_c[bi], &mut v)?;
        mii_phic.push(v);
    }
    let mut mii_phin: Vec<Vec<f64>> = Vec::with_capacity(k);
    for r in 0..k {
        let mut v = vec![0.0; n_i];
        m_ii.spmv(&phi_n[r], &mut v)?;
        mii_phin.push(v);
    }

    let mut m_cb = vec![vec![0.0; n_cb]; n_cb];
    for a in 0..n_b {
        for b in a..n_b {
            let val = m_bb[a][b]
                + dot_slice(&m_ib_cols[a], &phi_c[b])
                + dot_slice(&phi_c[a], &m_ib_cols[b])
                + dot_slice(&phi_c[a], &mii_phic[b]);
            m_cb[a][b] = val;
            m_cb[b][a] = val;
        }
    }
    for a in 0..n_b {
        for r in 0..k {
            let val = dot_slice(&m_ib_cols[a], &phi_n[r]) + dot_slice(&phi_c[a], &mii_phin[r]);
            m_cb[a][n_b + r] = val;
            m_cb[n_b + r][a] = val;
        }
    }
    for r in 0..k {
        for s in r..k {
            let val = dot_slice(&phi_n[r], &mii_phin[s]);
            m_cb[n_b + r][n_b + s] = val;
            m_cb[n_b + s][n_b + r] = val;
        }
    }

    let k_cb_csc = dense_to_csc(&k_cb)?;
    let m_cb_csc = dense_to_csc(&m_cb)?;

    Ok(CraigBamptonModel {
        full_num_dofs: n,
        boundary_dofs: b_dofs,
        interior_dofs: i_dofs,
        fixed_dofs: fixed_set.into_iter().collect(),
        phi_c,
        phi_n,
        fixed_interface_eigenvalues: fixed_eigs,
        k_cb,
        m_cb,
        k_cb_csc,
        m_cb_csc,
        subspace_iterations: subspace_iters,
    })
}

/// Computes the lowest `num_modes` eigenvalues & frequencies of a full sparse `(K, M)` system
/// (with `fixed_dofs` eliminated) via the exact same shift-invert Bathe Subspace Iteration,
/// useful for direct full-model vs CMS accuracy verification!
pub fn solve_full_sparse_eigenmodes(
    k_full: &CscMatrix,
    m_full: &CscMatrix,
    fixed_dofs: &[usize],
    num_modes: usize,
    solver: &dyn LinearSolver,
    eigen_tol: f64,
    max_iters: usize,
) -> KernelResult<CmsModalResult> {
    let n = k_full.nrows();
    let fixed_set: BTreeSet<usize> = fixed_dofs.iter().copied().collect();
    let free: Vec<usize> = (0..n).filter(|d| !fixed_set.contains(d)).collect();
    let n_f = free.len();
    let mut full_to_free = vec![None; n];
    for (fi, &d) in free.iter().enumerate() {
        full_to_free[d] = Some(fi);
    }

    let k_gen = expand_general(k_full)?;
    let m_gen = expand_general(m_full)?;
    let k_ff = extract_submatrix(&k_gen, n_f, &full_to_free)?;
    let m_ff = extract_submatrix(&m_gen, n_f, &full_to_free)?;

    let v0 = VersionChain::new();
    let sym = solver.analyze(&k_ff.pattern(), v0.pattern)?;
    let fac = solver.factorize(sym.as_ref(), &k_ff, v0.numeric)?;

    let (eigs, vecs, _) = solve_sparse_lowest_modes_subspace(
        &k_ff,
        &m_ff,
        fac.as_ref(),
        num_modes.min(n_f),
        None,
        eigen_tol,
        max_iters,
    )?;

    let two_pi = 2.0 * std::f64::consts::PI;
    let frequencies_hz = eigs.iter().map(|&l| l.max(0.0).sqrt() / two_pi).collect();
    let mut full_modes = Vec::with_capacity(vecs.len());
    for v in &vecs {
        let mut full = vec![0.0; n];
        for (fi, &gd) in free.iter().enumerate() {
            full[gd] = v[fi];
        }
        full_modes.push(full);
    }
    Ok(CmsModalResult {
        eigenvalues: eigs,
        frequencies_hz,
        reduced_modes: vecs,
        full_modes,
    })
}

/// Shift-invert Bathe Subspace Iteration for the `k_req` smallest generalized eigenvalues of
/// `K x = λ M x` using an already-factorized `NumericFactor` of SPD `K`.
fn solve_sparse_lowest_modes_subspace(
    k_mat: &CscMatrix,
    m_mat: &CscMatrix,
    k_factor: &dyn NumericFactor,
    k_req: usize,
    subspace_dim_opt: Option<usize>,
    tol: f64,
    max_iters: usize,
) -> KernelResult<(Vec<f64>, Vec<Vec<f64>>, usize)> {
    let n = k_mat.nrows();
    if k_req == 0 || n == 0 {
        return Ok((Vec::new(), Vec::new(), 0));
    }

    // Count non-zero mass diagonal DOFs so subspace dimension never exceeds mass rank
    let mut m_diag = vec![0.0; n];
    for col in 0..n {
        let s = m_mat.col_ptrs()[col];
        let e = m_mat.col_ptrs()[col + 1];
        for idx in s..e {
            if m_mat.row_indices()[idx] == col {
                m_diag[col] += m_mat.values()[idx];
            }
        }
    }
    let m_rank_est = m_diag.iter().filter(|&&v| v > 1e-18).count().max(1);
    let q = subspace_dim_opt
        .unwrap_or_else(|| (2 * k_req).max(k_req + 8))
        .min(n)
        .min(m_rank_est);
    let k_out = k_req.min(q);

    // Deterministic well-conditioned starting subspace X (q vectors of length n)
    let mut x_vecs: Vec<Vec<f64>> = Vec::with_capacity(q);
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_rand = || -> f64 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = (state >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * bits - 1.0
    };
    for col in 0..q {
        let mut v = vec![0.0; n];
        for i in 0..n {
            if m_diag[i] > 1e-18 {
                let harmonic = ((col + 1) as f64 * std::f64::consts::PI * (i as f64 + 0.5) / (n as f64)).sin();
                v[i] = harmonic + 0.35 * next_rand();
            }
        }
        let norm = dot_slice(&v, &v).sqrt().max(1e-15);
        for vi in &mut v {
            *vi /= norm;
        }
        x_vecs.push(v);
    }

    let mut prev_eigs = vec![f64::INFINITY; k_out];
    let mut cur_eigs = vec![0.0; q];
    let mut iters_done = 0usize;

    for iter in 0..max_iters {
        iters_done = iter + 1;

        // 1. Y_j = M * X_j, then solve K * Xbar_j = Y_j
        let mut y_vecs: Vec<Vec<f64>> = Vec::with_capacity(q);
        let mut xbar_vecs: Vec<Vec<f64>> = Vec::with_capacity(q);
        for j in 0..q {
            let mut y = vec![0.0; n];
            m_mat.spmv(&x_vecs[j], &mut y)?;
            let mut xb = vec![0.0; n];
            k_factor.solve(&y, &mut xb)?;
            y_vecs.push(y);
            xbar_vecs.push(xb);
        }

        // 2. Projected subspace matrices:
        //    K_r[a][b] = Xbar_a^T K Xbar_b = Xbar_a^T Y_b
        //    M_r[a][b] = Xbar_a^T M Xbar_b
        let mut m_xbar: Vec<Vec<f64>> = Vec::with_capacity(q);
        for j in 0..q {
            let mut mx = vec![0.0; n];
            m_mat.spmv(&xbar_vecs[j], &mut mx)?;
            m_xbar.push(mx);
        }
        let mut k_r = vec![vec![0.0; q]; q];
        let mut m_r = vec![vec![0.0; q]; q];
        for a in 0..q {
            for b in a..q {
                let kv = 0.5 * (dot_slice(&xbar_vecs[a], &y_vecs[b]) + dot_slice(&xbar_vecs[b], &y_vecs[a]));
                let mv = dot_slice(&xbar_vecs[a], &m_xbar[b]);
                k_r[a][b] = kv;
                k_r[b][a] = kv;
                m_r[a][b] = mv;
                m_r[b][a] = mv;
            }
        }

        // 3. Solve small q x q generalized eigenproblem K_r Z = M_r Z Λ
        let (eigs_q, z_cols) = solve_dense_generalized_eigen(&k_r, &m_r)?;
        let actual_q = eigs_q.len();

        // 4. Update X <- Xbar * Z (M-orthonormal eigenvectors)
        let mut next_x: Vec<Vec<f64>> = Vec::with_capacity(q);
        for r in 0..actual_q {
            let mut v = vec![0.0; n];
            for a in 0..q {
                let z_ar = z_cols[r][a];
                if z_ar != 0.0 {
                    for i in 0..n {
                        v[i] += z_ar * xbar_vecs[a][i];
                    }
                }
            }
            // Re-normalize to exact M-unit norm
            let mut mv = vec![0.0; n];
            m_mat.spmv(&v, &mut mv)?;
            let mnorm = dot_slice(&v, &mv).max(1e-30).sqrt();
            for vi in &mut v {
                *vi /= mnorm;
            }
            next_x.push(v);
        }
        // Refill any deflated vectors with deterministic vectors if actual_q < q
        while next_x.len() < q {
            let mut v: Vec<f64> = (0..n)
                .map(|i| if m_diag[i] > 1e-18 { next_rand() } else { 0.0 })
                .collect();
            let norm = dot_slice(&v, &v).sqrt().max(1e-15);
            for vi in &mut v {
                *vi /= norm;
            }
            next_x.push(v);
        }
        x_vecs = next_x;
        cur_eigs = eigs_q;

        // 5. Convergence check on the first k_out eigenvalues
        if cur_eigs.len() >= k_out {
            let mut max_rel = 0.0_f64;
            for r in 0..k_out {
                let denom = cur_eigs[r].abs().max(1e-12);
                max_rel = max_rel.max((cur_eigs[r] - prev_eigs[r]).abs() / denom);
                prev_eigs[r] = cur_eigs[r];
            }
            if max_rel < tol {
                break;
            }
        }
    }

    let k_final = k_out.min(cur_eigs.len());
    // Final exact M-orthonormalization via modified Gram-Schmidt + Rayleigh quotient polish
    let mut final_vecs: Vec<Vec<f64>> = Vec::with_capacity(k_final);
    let mut final_eigs = Vec::with_capacity(k_final);
    for r in 0..k_final {
        let mut v = x_vecs[r].clone();
        for prev in &final_vecs {
            let mut mp = vec![0.0; n];
            m_mat.spmv(prev, &mut mp)?;
            let proj = dot_slice(&v, &mp);
            for i in 0..n {
                v[i] -= proj * prev[i];
            }
        }
        let mut mv = vec![0.0; n];
        m_mat.spmv(&v, &mut mv)?;
        let mnorm = dot_slice(&v, &mv).max(1e-30).sqrt();
        for vi in &mut v {
            *vi /= mnorm;
        }
        let mut kv = vec![0.0; n];
        k_mat.spmv(&v, &mut kv)?;
        let lam = dot_slice(&v, &kv);
        final_eigs.push(lam);
        final_vecs.push(v);
    }

    Ok((final_eigs, final_vecs, iters_done))
}

/// Solves dense symmetric generalized eigenproblem `A x = λ B x` (where `B` is symmetric positive
/// semi-definite) by eigendecomposing `B = V Σ V^T`, discarding near-null mass modes (`σ <= 1e-14 σ_max`),
/// transforming `C = Σ^{-1/2} V^T A V Σ^{-1/2}`, and running cyclic Jacobi eigensolver on `C`!
///
/// Returns `(eigenvalues_ascending, B-orthonormal eigenvectors)`!
pub(crate) fn solve_dense_generalized_eigen(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
) -> KernelResult<(Vec<f64>, Vec<Vec<f64>>)> {
    let n = a.len();
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    // 1. Symmetric Jacobi eigendecomposition of B = V diag(s) V^T
    let (b_eigs, b_vecs) = symmetric_jacobi_eigen(b);
    let b_max = b_eigs.iter().copied().fold(0.0_f64, f64::max);
    if b_max <= 1e-30 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            "Generalized eigenproblem mass matrix B is numerically zero",
        ));
    }
    let thresh = 1e-13 * b_max;
    let mut keep_cols: Vec<usize> = Vec::new();
    for (idx, &ev) in b_eigs.iter().enumerate() {
        if ev > thresh {
            keep_cols.push(idx);
        }
    }
    let r = keep_cols.len();
    if r == 0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            "Generalized eigenproblem mass matrix B has no positive eigenvalues",
        ));
    }

    // Build W = V_keep * Σ_keep^{-1/2} (n × r, stored as r columns of length n)
    let mut w_cols: Vec<Vec<f64>> = Vec::with_capacity(r);
    for &idx in &keep_cols {
        let inv_sqrt = 1.0 / b_eigs[idx].sqrt();
        let col: Vec<f64> = b_vecs[idx].iter().map(|&v| v * inv_sqrt).collect();
        w_cols.push(col);
    }

    // Form C = W^T A W (r × r symmetric)
    let mut aw_cols: Vec<Vec<f64>> = Vec::with_capacity(r);
    for c in 0..r {
        let mut aw = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += a[i][j] * w_cols[c][j];
            }
            aw[i] = s;
        }
        aw_cols.push(aw);
    }
    let mut c_mat = vec![vec![0.0; r]; r];
    for p in 0..r {
        for q in p..r {
            let val = 0.5 * (dot_slice(&w_cols[p], &aw_cols[q]) + dot_slice(&w_cols[q], &aw_cols[p]));
            c_mat[p][q] = val;
            c_mat[q][p] = val;
        }
    }

    // 2. Symmetric Jacobi eigendecomposition of C = U Λ U^T (sorted ascending)
    let (eigs, u_vecs) = symmetric_jacobi_eigen(&c_mat);

    // 3. Back-transform X = W U (B-orthonormal eigenvectors)
    let mut x_vecs = Vec::with_capacity(r);
    for m in 0..r {
        let mut x = vec![0.0; n];
        for p in 0..r {
            let u_pm = u_vecs[m][p];
            if u_pm != 0.0 {
                for i in 0..n {
                    x[i] += w_cols[p][i] * u_pm;
                }
            }
        }
        x_vecs.push(x);
    }

    Ok((eigs, x_vecs))
}

/// Cyclic Jacobi eigensolver for dense real symmetric matrix `a` (`n × n`).
/// Returns `(eigenvalues_ascending, orthonormal_eigenvectors_as_columns)`.
fn symmetric_jacobi_eigen(a_in: &[Vec<f64>]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let n = a_in.len();
    let mut a = a_in.to_vec();
    // Symmetrize input defensively
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a[i][j] + a[j][i]);
            a[i][j] = avg;
            a[j][i] = avg;
        }
    }
    // v[col][row] stores eigenvectors as columns
    let mut v = vec![vec![0.0; n]; n];
    for i in 0..n {
        v[i][i] = 1.0;
    }

    let diag_scale = (0..n).map(|i| a[i][i].abs()).fold(0.0_f64, f64::max).max(1.0);
    let tol = 1e-14 * diag_scale;

    for _sweep in 0..120 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p][q].abs());
            }
        }
        if max_off <= tol {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() <= 1e-30 * diag_scale {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..n {
                    let vrp = v[p][r];
                    let vrq = v[q][r];
                    v[p][r] = c * vrp - s * vrq;
                    v[q][r] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i][i].total_cmp(&a[j][j]));
    let eigs = order.iter().map(|&i| a[i][i]).collect();
    let vecs = order.iter().map(|&i| v[i].clone()).collect();
    (eigs, vecs)
}

fn solve_dense_gaussian(a: &mut [Vec<f64>], b: &mut [f64]) -> KernelResult<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let mut piv = k;
        let mut max_v = a[k][k].abs();
        for i in (k + 1)..n {
            if a[i][k].abs() > max_v {
                max_v = a[i][k].abs();
                piv = i;
            }
        }
        if max_v <= 1e-30 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                "Reduced CMS matrix is singular",
            ));
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let diag = a[k][k];
        for i in (k + 1)..n {
            let f = a[i][k] / diag;
            a[i][k] = 0.0;
            for j in (k + 1)..n {
                a[i][j] -= f * a[k][j];
            }
            b[i] -= f * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i][j] * x[j];
        }
        x[i] = s / a[i][i];
    }
    Ok(x)
}

fn extract_partition_blocks(
    mat: &CscMatrix,
    n_b: usize,
    n_i: usize,
    b_map: &[Option<usize>],
    i_map: &[Option<usize>],
) -> KernelResult<(CscMatrix, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let mut ii_b = SparseMatrixBuilder::new(n_i, n_i, MatrixStorage::General);
    let mut ib_cols = vec![vec![0.0; n_i]; n_b];
    let mut bb = vec![vec![0.0; n_b]; n_b];
    for col in 0..mat.ncols() {
        let s = mat.col_ptrs()[col];
        let e = mat.col_ptrs()[col + 1];
        if let Some(ic) = i_map[col] {
            for idx in s..e {
                let row = mat.row_indices()[idx];
                if let Some(ir) = i_map[row] {
                    ii_b.add(ir, ic, mat.values()[idx]);
                }
            }
        } else if let Some(bc) = b_map[col] {
            for idx in s..e {
                let row = mat.row_indices()[idx];
                let val = mat.values()[idx];
                if let Some(ir) = i_map[row] {
                    ib_cols[bc][ir] += val;
                } else if let Some(br) = b_map[row] {
                    bb[br][bc] += val;
                }
            }
        }
    }
    Ok((ii_b.freeze()?, ib_cols, bb))
}

fn extract_submatrix(
    mat: &CscMatrix,
    n_sub: usize,
    map: &[Option<usize>],
) -> KernelResult<CscMatrix> {
    let mut b = SparseMatrixBuilder::new(n_sub, n_sub, MatrixStorage::General);
    for col in 0..mat.ncols() {
        let Some(sc) = map[col] else {
            continue;
        };
        let s = mat.col_ptrs()[col];
        let e = mat.col_ptrs()[col + 1];
        for idx in s..e {
            if let Some(sr) = map[mat.row_indices()[idx]] {
                b.add(sr, sc, mat.values()[idx]);
            }
        }
    }
    b.freeze()
}

fn expand_general(mat: &CscMatrix) -> KernelResult<CscMatrix> {
    if mat.storage() == MatrixStorage::General {
        return Ok(mat.clone());
    }
    let mut b = SparseMatrixBuilder::with_capacity(
        mat.nrows(),
        mat.ncols(),
        MatrixStorage::General,
        mat.nnz() * 2,
    );
    for col in 0..mat.ncols() {
        let s = mat.col_ptrs()[col];
        let e = mat.col_ptrs()[col + 1];
        for idx in s..e {
            let row = mat.row_indices()[idx];
            let val = mat.values()[idx];
            b.add(row, col, val);
            if row != col {
                b.add(col, row, val);
            }
        }
    }
    b.freeze()
}

fn dense_to_csc(m: &[Vec<f64>]) -> KernelResult<CscMatrix> {
    let n = m.len();
    let mut b = SparseMatrixBuilder::with_capacity(n, n, MatrixStorage::General, n * n);
    for (r, row) in m.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            if v.abs() > 1e-30 {
                b.add(r, c, v);
            }
        }
    }
    b.freeze()
}

fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}
