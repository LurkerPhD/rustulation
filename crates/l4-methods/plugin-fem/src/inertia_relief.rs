//! Exact mathematical **Inertia Relief** solver (`SUPORT` / `SUPORT1` — Free-Body
//! Self-Equilibrating Statics).
//!
//! ## Formulation (Craig-Bampton / MSC NASTRAN Exact Inertia Relief)
//! Partition unconstrained DOFs into:
//! - `r`-set: statically-determinate reference `SUPORT` DOFs (`n_r <= 6`),
//! - `l`-set: remaining free DOFs (`n_l = n_free - n_r`).
//!
//! 1. Factorize `K_ll` ONCE via L2 [`LinearSolver`] (`analyze` -> `factorize`).
//! 2. Compute exact static rigid-body modes (constraint modes):
//!    `K_ll D_lr = -K_lr`, `R = [D_lr; I_r]` (verifying `||K_rr - K_rl K_ll^{-1} K_lr|| ≈ 0`).
//! 3. Form generalized rigid-body mass matrix `M_r = R^T M R` (`n_r × n_r` SPD).
//! 4. Compute generalized rigid-body accelerations `a_r = M_r^{-1} (R^T f)` and global
//!    acceleration field `a = R a_r`.
//! 5. Form self-equilibrating load vector `f_eq = f - M R a_r` (satisfying `R^T f_eq = 0`).
//! 6. Solve `K_ll u_l = f_{eq,l}` with `u_r = 0` using the SAME `NumericFactor`!
//! 7. Verify zero reaction forces at `SUPORT` DOFs: `R_suport = (K u - f_eq)_r = -R^T f_eq = 0`
//!    (`max |R_suport| / ||f|| < 1e-10`) and full residual verification!

use std::collections::HashSet;

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::KernelResult;
use kits::algebra::{linear_backward_error, LinearSolver};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use fem_ir::{DofKind, DofLayout, MeshIR, NodeId, PhysicalSystem, SuportDof};

/// Configuration for the Inertia Relief solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InertiaReliefConfig {
    /// Maximum allowed relative reaction at `SUPORT` DOFs (`||R_suport||_inf / f_scale`).
    pub suport_reaction_tol: f64,
    /// Maximum allowed relative Schur complement norm `||K_rr - K_rl K_ll^{-1} K_lr|| / ||K||`
    /// confirming that the `SUPORT` set is statically determinate (not over-constrained).
    pub determinacy_tol: f64,
    /// Maximum allowed full-space equilibrium backward error `||K u - f_eq||_inf / scale`.
    pub residual_tol: f64,
}

impl Default for InertiaReliefConfig {
    fn default() -> Self {
        Self {
            suport_reaction_tol: 1e-10,
            determinacy_tol: 1e-6,
            residual_tol: 1e-9,
        }
    }
}

/// Complete verified result of an Inertia Relief static solve.
#[derive(Debug, Clone, PartialEq)]
pub struct InertiaReliefResult {
    /// Elastic displacement vector `u` (length `num_dofs`) with `u = 0` at `SUPORT` DOFs.
    pub u: Vec<f64>,
    /// Mean-axis (mass-orthogonalized) elastic displacement `u_mean = u - R (R^T M R)^{-1} R^T M u`
    /// satisfying `R^T M u_mean = 0` (zero net rigid-body momentum).
    pub u_mean_axis: Vec<f64>,
    /// Rigid-body acceleration vector `a = R a_r` across all DOFs.
    pub rigid_body_acceleration: Vec<f64>,
    /// Generalized rigid-body accelerations `a_r` at the `SUPORT` DOFs (order matching `suport_dof_indices`).
    pub suport_accelerations: Vec<f64>,
    /// Self-equilibrating load vector `f_eq = f_ext - M R a_r`.
    pub f_equilibrated: Vec<f64>,
    /// Rigid-body mode columns `R` (each column of length `num_dofs`, one per `SUPORT` DOF).
    pub rigid_body_modes: Vec<Vec<f64>>,
    /// Global DOF indices of the `SUPORT` DOFs.
    pub suport_dof_indices: Vec<usize>,
    /// Recovered reaction forces at the `SUPORT` DOFs (`(K u - f_eq)[r]`, verified `< 1e-10`).
    pub suport_reactions: Vec<f64>,
    /// Maximum absolute reaction at `SUPORT` DOFs.
    pub max_suport_reaction: f64,
    /// Relative Schur-complement determinacy metric (`~0` for statically determinate `SUPORT`).
    pub determinacy_ratio: f64,
    /// Linear equilibrium backward error `||K u - f_eq||_inf / (||K|| ||u|| + ||f_eq||)` on free+suport DOFs.
    pub residual_error: f64,
}

/// Builds canonical geometric 3D rigid-body modes (up to 6 modes: Tx, Ty, Tz, Rx, Ry, Rz about
/// mesh centroid) in `DofLayout`, projected into each node's local `CD` frame if present.
pub fn build_geometric_rigid_body_modes(
    mesh: &MeshIR,
    layout: &DofLayout,
) -> KernelResult<Vec<Vec<f64>>> {
    let n_nodes = mesh.num_nodes();
    if n_nodes == 0 {
        return Ok(Vec::new());
    }
    let mut centroid = [0.0; 3];
    for p in &mesh.coords {
        centroid[0] += p[0];
        centroid[1] += p[1];
        centroid[2] += p[2];
    }
    for c in &mut centroid {
        *c /= n_nodes as f64;
    }

    let n_dofs = layout.num_dofs();
    let mut modes = Vec::with_capacity(6);
    for m in 0..6 {
        let mut v = vec![0.0; n_dofs];
        let mut norm_sq = 0.0;
        for nid in 0..n_nodes {
            let node = NodeId(nid);
            let basis = mesh.node_basis(node)?;
            let p = mesh.coords[nid];
            let r = [p[0] - centroid[0], p[1] - centroid[1], p[2] - centroid[2]];
            let (u_g, th_g) = match m {
                0 => ([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
                1 => ([0.0, 1.0, 0.0], [0.0, 0.0, 0.0]),
                2 => ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]),
                3 => ([0.0, -r[2], r[1]], [1.0, 0.0, 0.0]),
                4 => ([r[2], 0.0, -r[0]], [0.0, 1.0, 0.0]),
                5 => ([-r[1], r[0], 0.0], [0.0, 0.0, 1.0]),
                _ => unreachable!(),
            };
            let u_loc = [
                dot3(basis[0], u_g),
                dot3(basis[1], u_g),
                dot3(basis[2], u_g),
            ];
            let th_loc = [
                dot3(basis[0], th_g),
                dot3(basis[1], th_g),
                dot3(basis[2], th_g),
            ];
            for (k, dk) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
                if let Some(idx) = layout.node_dof(node, *dk) {
                    v[idx] = u_loc[k];
                    norm_sq += u_loc[k] * u_loc[k];
                }
            }
            for (k, dk) in [DofKind::Rx, DofKind::Ry, DofKind::Rz].iter().enumerate() {
                if let Some(idx) = layout.node_dof(node, *dk) {
                    v[idx] = th_loc[k];
                    norm_sq += th_loc[k] * th_loc[k];
                }
            }
        }
        if norm_sq > 1e-24 {
            modes.push(v);
        }
    }
    Ok(modes)
}

/// Solves a free-body (or partially supported) static problem via exact Inertia Relief.
///
/// - `physical`: assembled [`PhysicalSystem`] containing global stiffness `K`, external load `f_ext`,
///   and optional hard single-point support constraints `constraints_support` (e.g. symmetry planes
///   that restrain some rigid-body modes while leaving others free for `SUPORT`).
/// - `mass`: assembled global mass matrix `M` on the same [`DofLayout`] (consistent or lumped).
/// - `suport_dofs`: statically-determinate `SUPORT` / `SUPORT1` reference DOFs (1..=6 DOFs).
/// - `solver`: any L2 [`LinearSolver`] backend (e.g. `FaerLdltSolver` / `FaerLuSolver`).
pub fn solve_inertia_relief(
    physical: &PhysicalSystem,
    mass: &CscMatrix,
    suport_dofs: &[SuportDof],
    solver: &dyn LinearSolver,
    config: InertiaReliefConfig,
) -> KernelResult<InertiaReliefResult> {
    let n = physical.dof_layout.num_dofs();
    if physical.stiffness.nrows() != n || physical.stiffness.ncols() != n {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "PhysicalSystem stiffness dimension mismatch with DofLayout",
        ));
    }
    if mass.nrows() != n || mass.ncols() != n {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Mass matrix dimension {}x{} != num_dofs {n}", mass.nrows(), mass.ncols()),
        ));
    }
    if physical.f_ext.len() != n {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("f_ext length {} != num_dofs {n}", physical.f_ext.len()),
        ));
    }
    if suport_dofs.is_empty() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            "Inertia relief requires at least one SUPORT DOF",
        ));
    }
    if physical.constraints_mpc.is_some() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            "solve_inertia_relief expects MPC-free or pre-eliminated PhysicalSystem",
        ));
    }

    // Identify optional hard SPC DOFs (zero-valued symmetry/plane restraints).
    let mut hard_spc: HashSet<usize> = HashSet::new();
    if let Some((c_s, g_s)) = &physical.constraints_support {
        // Extract single-term support DOFs.
        let mut row_terms: Vec<Vec<(usize, f64)>> = vec![Vec::new(); c_s.nrows()];
        for col in 0..c_s.ncols() {
            let start = c_s.col_ptrs()[col];
            let end = c_s.col_ptrs()[col + 1];
            for idx in start..end {
                let r = c_s.row_indices()[idx];
                let v = c_s.values()[idx];
                if v != 0.0 {
                    row_terms[r].push((col, v));
                }
            }
        }
        for (r, terms) in row_terms.iter().enumerate() {
            if terms.len() != 1 || g_s[r].abs() > 1e-14 {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::SingularConstraint,
                    "Inertia relief only supports homogeneous single-DOF hard SPCs alongside SUPORT",
                ));
            }
            hard_spc.insert(terms[0].0);
        }
    }

    // Map SUPORT DOFs to global indices (deduplicated, preserving order).
    let mut r_indices = Vec::with_capacity(suport_dofs.len());
    let mut r_set = HashSet::with_capacity(suport_dofs.len());
    for sd in suport_dofs {
        let Some(dof_idx) = physical.dof_layout.node_dof(sd.node, sd.dof) else {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("SUPORT references inactive DOF ({:?}, {:?})", sd.node, sd.dof),
            ));
        };
        if hard_spc.contains(&dof_idx) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                format!(
                    "SUPORT DOF ({:?}, {:?}) conflicts with a hard SPC constraint",
                    sd.node, sd.dof
                ),
            ));
        }
        if r_set.insert(dof_idx) {
            r_indices.push(dof_idx);
        }
    }
    let nr = r_indices.len();
    if nr > 6 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            format!("SUPORT specifies {nr} DOFs; a single free body has at most 6 rigid-body modes"),
        ));
    }

    // Build l-set (remaining unconstrained DOFs) and lookup tables.
    let mut l_indices = Vec::with_capacity(n.saturating_sub(nr + hard_spc.len()));
    let mut full_to_l = vec![usize::MAX; n];
    let mut full_to_r = vec![usize::MAX; n];
    for (pos, &g) in r_indices.iter().enumerate() {
        full_to_r[g] = pos;
    }
    for g in 0..n {
        if !hard_spc.contains(&g) && full_to_r[g] == usize::MAX {
            full_to_l[g] = l_indices.len();
            l_indices.push(g);
        }
    }
    let nl = l_indices.len();

    // Extract K_ll (sparse), K_lr (dense nl x nr), and K_rr (dense nr x nr) from full K.
    let k_full = to_general_csc(&physical.stiffness)?;
    let mut k_ll_triplets = Vec::new();
    let mut k_lr = vec![vec![0.0; nl]; nr]; // stored column-major by r-column: k_lr[j][i] = K[l_i, r_j]
    let mut k_rr = vec![vec![0.0; nr]; nr];

    for col in 0..n {
        let start = k_full.col_ptrs()[col];
        let end = k_full.col_ptrs()[col + 1];
        let col_l = full_to_l[col];
        let col_r = full_to_r[col];
        for idx in start..end {
            let row = k_full.row_indices()[idx];
            let val = k_full.values()[idx];
            if val == 0.0 {
                continue;
            }
            let row_l = full_to_l[row];
            let row_r = full_to_r[row];
            if row_l != usize::MAX && col_l != usize::MAX {
                let keep = match physical.stiffness.storage() {
                    MatrixStorage::General => true,
                    MatrixStorage::SymmetricLower => row_l >= col_l,
                    MatrixStorage::SymmetricUpper => row_l <= col_l,
                };
                if keep {
                    k_ll_triplets.push((row_l, col_l, val));
                }
            } else if row_l != usize::MAX && col_r != usize::MAX {
                k_lr[col_r][row_l] += val;
            } else if row_r != usize::MAX && col_r != usize::MAX {
                k_rr[row_r][col_r] += val;
            }
        }
    }

    // Factorize K_ll ONCE.
    let k_ll = CscMatrix::from_triplets(nl, nl, physical.stiffness.storage(), &k_ll_triplets)?;
    let num_factor = if nl > 0 {
        let ver = VersionChain::new();
        let sym = solver.analyze(&k_ll.pattern(), ver.pattern)?;
        Some(solver.factorize(sym.as_ref(), &k_ll, ver.numeric)?)
    } else {
        None
    };

    // Step 1: Compute exact static rigid-body modes R = [D_lr; I_r] by solving K_ll D_lr = -K_lr.
    let mut r_modes: Vec<Vec<f64>> = Vec::with_capacity(nr);
    let mut d_lr_cols: Vec<Vec<f64>> = Vec::with_capacity(nr);
    for j in 0..nr {
        let mut d_col = vec![0.0; nl];
        if let Some(ref nf) = num_factor {
            let neg_klr: Vec<f64> = k_lr[j].iter().map(|v| -v).collect();
            nf.solve(&neg_klr, &mut d_col)?;
        }
        let mut mode = vec![0.0; n];
        for (i, &g) in l_indices.iter().enumerate() {
            mode[g] = d_col[i];
        }
        mode[r_indices[j]] = 1.0;
        r_modes.push(mode);
        d_lr_cols.push(d_col);
    }

    // Verify static determinacy via Schur complement S_r = K_rr + K_rl D_lr (since K_rl = K_lr^T).
    let k_norm = k_full.norm_inf().max(1.0);
    let mut max_schur = 0.0_f64;
    for a in 0..nr {
        for b in 0..nr {
            let mut s_ab = k_rr[a][b];
            for i in 0..nl {
                s_ab += k_lr[a][i] * d_lr_cols[b][i];
            }
            max_schur = max_schur.max(s_ab.abs());
        }
    }
    let determinacy_ratio = max_schur / k_norm;
    if determinacy_ratio > config.determinacy_tol {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            format!(
                "SUPORT set is not statically determinate (Schur complement ratio {:.3e} > {:.3e})",
                determinacy_ratio, config.determinacy_tol
            ),
        ));
    }

    // Step 2: Form M * R, generalized rigid-body mass M_r = R^T M R, and R^T f.
    let mut mr_cols: Vec<Vec<f64>> = Vec::with_capacity(nr);
    for j in 0..nr {
        let mut mr_j = vec![0.0; n];
        mass.spmv(&r_modes[j], &mut mr_j)?;
        mr_cols.push(mr_j);
    }

    let mut m_r = vec![vec![0.0; nr]; nr];
    let mut rt_f = vec![0.0; nr];
    for a in 0..nr {
        rt_f[a] = dot_slice(&r_modes[a], &physical.f_ext);
        for b in a..nr {
            let v = dot_slice(&r_modes[a], &mr_cols[b]);
            m_r[a][b] = v;
            m_r[b][a] = v;
        }
    }

    // Step 3: Solve M_r * a_r = R^T f for generalized rigid-body accelerations a_r.
    let mut a_r = rt_f.clone();
    if !solve_small_dense(&m_r, &mut a_r) {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            "Inertia relief generalized rigid-body mass matrix R^T M R is singular (ensure non-zero structural mass)",
        ));
    }

    // Step 4: Form global rigid-body acceleration a = R a_r and self-equilibrating load f_eq = f - M R a_r.
    let mut accel = vec![0.0; n];
    let mut f_eq = physical.f_ext.clone();
    for j in 0..nr {
        let aj = a_r[j];
        for i in 0..n {
            accel[i] += r_modes[j][i] * aj;
            f_eq[i] -= mr_cols[j][i] * aj;
        }
    }
    // Zero out hard-SPC entries of f_eq for clean equilibrium reporting.
    for &g in &hard_spc {
        f_eq[g] = 0.0;
    }

    // Step 5: Solve K_ll * u_l = f_{eq,l} with u_r = 0 (reusing existing NumericFactor!).
    let mut u = vec![0.0; n];
    if let Some(ref nf) = num_factor {
        let f_eq_l: Vec<f64> = l_indices.iter().map(|&g| f_eq[g]).collect();
        let mut u_l = vec![0.0; nl];
        nf.solve(&f_eq_l, &mut u_l)?;
        for (i, &g) in l_indices.iter().enumerate() {
            u[g] = u_l[i];
        }
    }

    // Step 6: Compute full residual r = K u - f_eq and verify zero reaction forces at SUPORT DOFs!
    let mut ku = vec![0.0; n];
    k_full.spmv(&u, &mut ku)?;

    let mut suport_reactions = Vec::with_capacity(nr);
    let mut max_suport_reaction = 0.0_f64;
    for &g in &r_indices {
        let reac = ku[g] - f_eq[g];
        max_suport_reaction = max_suport_reaction.max(reac.abs());
        suport_reactions.push(reac);
    }

    let f_scale = physical
        .f_ext
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(
            f_eq.iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max),
        )
        .max(1.0);
    if max_suport_reaction > config.suport_reaction_tol * f_scale {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            format!(
                "Inertia relief SUPORT reaction {:.3e} exceeds tolerance {:.3e} * f_scale ({:.3e})",
                max_suport_reaction, config.suport_reaction_tol, f_scale
            ),
        ));
    }

    // Compute residual backward error on unconstrained (l + r) DOFs.
    let residual_error = if hard_spc.is_empty() {
        linear_backward_error(&k_full, &u, &f_eq)?
    } else {
        let mut res_inf = 0.0_f64;
        for g in 0..n {
            if !hard_spc.contains(&g) {
                res_inf = res_inf.max((ku[g] - f_eq[g]).abs());
            }
        }
        let u_inf = u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let b_inf = f_eq.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let denom = (k_norm * u_inf + b_inf).max(1e-30);
        res_inf / denom
    };
    if residual_error > config.residual_tol {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            format!(
                "Inertia relief equilibrium backward error {:.3e} exceeds tolerance {:.3e}",
                residual_error, config.residual_tol
            ),
        ));
    }

    // Step 7: Compute mean-axis (mass-orthogonalized) displacement u_mean = u - R M_r^{-1} R^T M u.
    let mut mu = vec![0.0; n];
    mass.spmv(&u, &mut mu)?;
    let mut rt_mu: Vec<f64> = (0..nr).map(|a| dot_slice(&r_modes[a], &mu)).collect();
    let mut u_mean_axis = u.clone();
    if solve_small_dense(&m_r, &mut rt_mu) {
        for j in 0..nr {
            let cj = rt_mu[j];
            for i in 0..n {
                u_mean_axis[i] -= r_modes[j][i] * cj;
            }
        }
    }

    Ok(InertiaReliefResult {
        u,
        u_mean_axis,
        rigid_body_acceleration: accel,
        suport_accelerations: a_r,
        f_equilibrated: f_eq,
        rigid_body_modes: r_modes,
        suport_dof_indices: r_indices,
        suport_reactions,
        max_suport_reaction,
        determinacy_ratio,
        residual_error,
    })
}

/// Converts a symmetric or general `CscMatrix` into an explicit full `MatrixStorage::General` matrix.
fn to_general_csc(mat: &CscMatrix) -> KernelResult<CscMatrix> {
    if mat.storage() == MatrixStorage::General {
        return Ok(mat.clone());
    }
    let n = mat.nrows();
    let mut triplets = Vec::with_capacity(mat.nnz() * 2);
    for col in 0..mat.ncols() {
        let start = mat.col_ptrs()[col];
        let end = mat.col_ptrs()[col + 1];
        for idx in start..end {
            let row = mat.row_indices()[idx];
            let val = mat.values()[idx];
            triplets.push((row, col, val));
            if row != col {
                triplets.push((col, row, val));
            }
        }
    }
    CscMatrix::from_triplets(n, n, MatrixStorage::General, &triplets)
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Solves a small dense linear system `A x = b` (`dim <= 6`) in-place via Gaussian elimination
/// with partial pivoting. Returns `false` if singular or non-finite.
fn solve_small_dense(a_in: &[Vec<f64>], b: &mut [f64]) -> bool {
    let n = b.len();
    if n == 0 {
        return true;
    }
    let mut a = a_in.to_vec();
    for col in 0..n {
        let mut piv_row = col;
        let mut max_v = a[col][col].abs();
        for r in (col + 1)..n {
            let v = a[r][col].abs();
            if v > max_v {
                max_v = v;
                piv_row = r;
            }
        }
        if !max_v.is_finite() || max_v <= 1e-30 {
            return false;
        }
        if piv_row != col {
            a.swap(col, piv_row);
            b.swap(col, piv_row);
        }
        let piv = a[col][col];
        for r in (col + 1)..n {
            let factor = a[r][col] / piv;
            if factor == 0.0 {
                continue;
            }
            for c in col..n {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i][j] * b[j];
        }
        let v = sum / a[i][i];
        if !v.is_finite() {
            return false;
        }
        b[i] = v;
    }
    true
}
