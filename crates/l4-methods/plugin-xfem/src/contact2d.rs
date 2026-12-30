//! 2D Frictional Contact XFEM for Compressive / Closed-Crack Fracture & Wing Crack Propagation:
//! - Augmented Lagrangian (Uzawa + Active-Set) Signorini normal contact (`g_n >= 0`, `p_n <= 0`)
//!   + Coulomb tangential friction (`|t_t| <= mu * |p_n|`) integrated directly along crack segments
//! - Exact crack-face traction correction in the Domain Interaction Integral (`M_contact`),
//!   recovering `K_I = 0` on closed cracks and exact frictional `K_II = (tau - mu*|sigma_n|)*sqrt(pi*a)`
//! - Multi-step 2D Wing Crack propagation (both tips of an inclined compressive flaw kink at
//!   `+-70.5 deg` and curve smoothly toward the principal compression axis while the main flaw
//!   stays in non-penetrating frictional contact and the tensile wings open cleanly!).

use std::collections::BTreeMap;

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::enrichment::{
    branch_functions, eval_branch_at_point, heaviside, heaviside_side, shifted_heaviside,
};
use crate::level_set::{
    classify_mesh_2d, clip_crack_to_box, Crack2D, CrackTip2D, ElementCategory, Mesh2D,
};
use crate::quadrature::{
    append_duffy_triangle_points, dunavant_tri_13, element_quadrature_2d, gauss_legendre_1d,
    subdivide_element_2d, tri_area, GaussPoint2D,
};
use crate::sif::{
    auxiliary_mode1, auxiliary_mode2, erdogan_sih_kink_angle, interaction_integrand_local,
    SifResult2D,
};
use crate::solver::{
    quad4_shape_and_grad, solve_sparse_spd_with_fallback, BoundaryConditions2D, DofTable2D,
    ElasticMaterial2D, SplitSurfaceMesh, XfemConfig2D, XfemSolution2D,
};
use crate::xfem_error;

/// Configuration for 2D frictional contact XFEM (Augmented Lagrangian + Coulomb friction).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactConfig2D {
    /// Coulomb friction coefficient `mu >= 0.0` along closed crack faces.
    pub friction_mu: f64,
    /// Dimensionless normal penalty factor (`eps_n = penalty_factor * E / h`).
    pub penalty_factor: f64,
    /// Maximum outer Augmented Lagrangian (Uzawa) iterations.
    pub max_al_iters: usize,
    /// Maximum inner active-set Newton iterations per AL pass.
    pub max_inner_iters: usize,
    /// Relative force residual tolerance.
    pub force_tol: f64,
    /// Relative penetration tolerance (`|min g_n| / (|u|_max + 1e-12)`).
    pub gap_tol: f64,
    /// Base XFEM enrichment config.
    pub xfem_cfg: XfemConfig2D,
}

impl Default for ContactConfig2D {
    fn default() -> Self {
        Self {
            friction_mu: 0.3,
            penalty_factor: 25.0,
            max_al_iters: 25,
            max_inner_iters: 12,
            force_tol: 1e-7,
            gap_tol: 1e-5,
            xfem_cfg: XfemConfig2D::default(),
        }
    }
}

/// Crack-face Gauss point carrying geometry, jump operator weights, and converged contact tractions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrackContactPoint2D {
    pub elem: usize,
    pub pos: [f64; 2],
    /// Crack unit tangent (from crack start toward crack end).
    pub tangent: [f64; 2],
    /// Crack unit normal pointing from `-1` side to `+1` side.
    pub normal: [f64; 2],
    /// Line integration weight (`ds * thickness`).
    pub weight: f64,
    /// Converged normal gap `g_n = (u+ - u-) . n` (`>= 0` open/closed, `< 0` penetration).
    pub gap_n: f64,
    /// Converged tangential slip `g_t = (u+ - u-) . t`.
    pub slip_t: f64,
    /// Converged normal contact stress `p_n <= 0` (`< 0` in compression contact, `0` when open).
    pub p_n: f64,
    /// Converged tangential friction stress `t_t` (`|t_t| <= mu * |p_n|`).
    pub t_t: f64,
    /// Contact state: `0 = open`, `1 = stick`, `2 = slip`.
    pub state: u8,
}

/// Converged 2D frictional contact XFEM solution wrapping `XfemSolution2D` + crack-face contact state.
#[derive(Debug, Clone)]
pub struct ContactXfemSolution2D {
    pub base: XfemSolution2D,
    pub contact_points: Vec<CrackContactPoint2D>,
    pub friction_mu: f64,
    pub al_iters: usize,
    pub max_penetration: f64,
    pub max_opening: f64,
    pub num_open_pts: usize,
    pub num_stick_pts: usize,
    pub num_slip_pts: usize,
    pub force_residual: f64,
}

/// Internal sparse jump-operator entry for a single crack-face Gauss point.
#[derive(Debug, Clone)]
struct ContactGpKernel {
    elem: usize,
    pos: [f64; 2],
    tangent: [f64; 2],
    normal: [f64; 2],
    weight: f64,
    /// `(global_dof_x, global_dof_y, scalar_jump_weight)` for active enriched nodes on this element.
    jump_terms: Vec<(usize, usize, f64)>,
}

/// Exact analytical frictional Mode-II SIF for an inclined center crack of half-length `a` at
/// angle `beta_rad` (measured from the horizontal X-axis) under uniaxial compression `sigma_c > 0`
/// along Y (`sigma_yy = -sigma_c`) with Coulomb friction coefficient `mu >= 0`:
/// - Normal compressive stress on crack: `sigma_n = -sigma_c * cos^2(beta)`
/// - Shear stress on crack: `tau = sigma_c * sin(beta) * cos(beta)`
/// - Effective shear driving stress: `tau_eff = max(0, |tau| - mu * |sigma_n|)`
/// - `K_I = 0`, `|K_II| = tau_eff * sqrt(pi * a)`
pub fn frictional_inclined_crack_exact_kii(
    sigma_compression: f64,
    half_length_a: f64,
    beta_rad: f64,
    friction_mu: f64,
) -> f64 {
    let cb = beta_rad.cos();
    let sb = beta_rad.sin();
    let sigma_n_mag = sigma_compression * cb * cb;
    let tau_mag = (sigma_compression * sb * cb).abs();
    let tau_eff = (tau_mag - friction_mu * sigma_n_mag).max(0.0);
    tau_eff * (std::f64::consts::PI * half_length_a).sqrt()
}

/// Builds uniaxial compression boundary conditions along Y (`sigma_c > 0` presses `Top` downward
/// and `Bottom` upward) with minimal 3-DOF rigid-body-mode elimination on the uncracked right corners.
pub fn uniaxial_compression_y(mesh: &Mesh2D, sigma_c: f64) -> BoundaryConditions2D {
    BoundaryConditions2D::uniaxial_tension_y(mesh, -sigma_c)
}

/// Collects all crack-face Gauss points inside `Split` and `Tip` elements along `crack`.
fn build_crack_face_gauss_points(
    mesh: &Mesh2D,
    crack: &Crack2D,
    dof_table: &DofTable2D,
    elem_category: &[ElementCategory],
    tips: &[CrackTip2D],
    thickness: f64,
) -> Vec<ContactGpKernel> {
    let gl2 = gauss_legendre_1d(2);
    let mut kernels = Vec::new();

    for e in 0..mesh.num_elems() {
        if !matches!(
            elem_category[e],
            ElementCategory::Split | ElementCategory::Tip(_)
        ) {
            continue;
        }
        let bounds = mesh.elem_bounds(e);
        let chain = clip_crack_to_box(crack, bounds);
        if chain.len() < 2 {
            continue;
        }
        let nodes = mesh.elem_nodes(e);

        for seg in 0..(chain.len() - 1) {
            let p0 = chain[seg];
            let p1 = chain[seg + 1];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let seg_len = dx.hypot(dy);
            if seg_len <= 1e-12 * mesh.h_char() {
                continue;
            }
            let tangent = [dx / seg_len, dy / seg_len];
            // Normal pointing from -1 side to +1 side matches Crack2D left-hand normal (-ty, tx)
            let normal = [-tangent[1], tangent[0]];

            for &(xi_s, w_s) in gl2 {
                let frac = 0.5 * (xi_s + 1.0);
                let pos = [p0[0] + frac * dx, p0[1] + frac * dy];
                let [xi, eta] = mesh.physical_to_ref(e, pos);
                let (n_val, _) = quad4_shape_and_grad(xi, eta, mesh.hx(), mesh.hy());

                let mut jump_terms = Vec::with_capacity(12);
                let eps_side = 1e-6 * mesh.h_char();
                let pos_p = [pos[0] + eps_side * normal[0], pos[1] + eps_side * normal[1]];
                let pos_m = [pos[0] - eps_side * normal[0], pos[1] - eps_side * normal[1]];
                for a in 0..4 {
                    let nid = nodes[a];
                    let na = n_val[a];
                    if let Some(hdof) = dof_table.heaviside_dof[nid] {
                        // [[H]] = (+1) - (-1) = 2
                        jump_terms.push((hdof, hdof + 1, 2.0 * na));
                    }
                    if let Some((tip_idx, tdof)) = dof_table.tip_dof[nid] {
                        // Evaluate EXACT branch jump `F_alpha(pos + eps*n) - F_alpha(pos - eps*n)`!
                        // On the straight tip segment this equals `+-2*sqrt(r)` for F_1;
                        // on a bent wake segment behind a sharp 70-deg wing kink, `F_alpha` is
                        // continuous across the old segment so `df == 0` automatically!
                        let tip = &tips[tip_idx];
                        let (rp, tp, _, _) = tip.local_polar(pos_p);
                        let (rm, tm, _, _) = tip.local_polar(pos_m);
                        let fp = branch_functions(rp, tp);
                        let fm = branch_functions(rm, tm);
                        for alpha in 0..4 {
                            let df = fp[alpha] - fm[alpha];
                            if df.abs() > 1e-10 {
                                jump_terms.push((
                                    tdof + 2 * alpha,
                                    tdof + 2 * alpha + 1,
                                    na * df,
                                ));
                            }
                        }
                    }
                }
                if !jump_terms.is_empty() {
                    kernels.push(ContactGpKernel {
                        elem: e,
                        pos,
                        tangent,
                        normal,
                        weight: 0.5 * seg_len * w_s * thickness,
                        jump_terms,
                    });
                }
            }
        }
    }
    kernels
}

/// Solves a 2D XFEM fracture problem with Signorini non-penetration contact and Coulomb friction
/// along the crack faces using Augmented Lagrangian (Uzawa + Active-Set Newton).
pub fn solve_xfem_2d_contact(
    mesh: &Mesh2D,
    crack: &Crack2D,
    material: ElasticMaterial2D,
    bc: &BoundaryConditions2D,
    cfg: ContactConfig2D,
) -> KernelResult<ContactXfemSolution2D> {
    if cfg.friction_mu < 0.0 || !cfg.friction_mu.is_finite() {
        return Err(xfem_error(
            ErrorCode::INVALID_ARGUMENT,
            "friction_mu must be finite and >= 0",
        ));
    }

    let enrichment = classify_mesh_2d(
        mesh,
        crack,
        cfg.xfem_cfg.tip_enrich_radius_factor,
        cfg.xfem_cfg.area_ratio_tol,
    );
    let nn = mesh.num_nodes();

    let mut heaviside_dof = vec![None; nn];
    let mut tip_dof = vec![None; nn];
    let mut node_h = vec![0.0_f64; nn];
    let mut node_branch = vec![[0.0_f64; 4]; nn];

    let mut next_dof = 2 * nn;
    for &nid in &enrichment.heaviside_nodes {
        heaviside_dof[nid] = Some(next_dof);
        next_dof += 2;
        node_h[nid] = heaviside(enrichment.node_phi[nid]);
    }
    for &(nid, tip_idx) in &enrichment.tip_nodes {
        tip_dof[nid] = Some((tip_idx, next_dof));
        next_dof += 8;
        let (r, theta, _, _) = enrichment.tips[tip_idx].local_polar(mesh.node_coords(nid));
        node_branch[nid] = branch_functions(r, theta);
    }
    let total_dofs = next_dof;
    let dof_table = DofTable2D {
        num_std_dofs: 2 * nn,
        total_dofs,
        heaviside_dof,
        tip_dof,
        node_h,
        node_branch,
    };

    // 1. Assemble bulk elastic stiffness triplets (constant across all contact iterations!)
    let d_mat = material.d_matrix();
    let thickness = material.thickness;
    let mut bulk_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(mesh.num_elems() * 100);
    let mut edofs = Vec::with_capacity(48);
    let mut b_cols: Vec<[f64; 3]> = Vec::with_capacity(48);

    for e in 0..mesh.num_elems() {
        let nodes = mesh.elem_nodes(e);
        let cat = enrichment.elem_category[e];
        edofs.clear();
        let mut has_tip_nodes = false;
        for &nid in &nodes {
            edofs.push(2 * nid);
            edofs.push(2 * nid + 1);
            if let Some(hdof) = dof_table.heaviside_dof[nid] {
                edofs.push(hdof);
                edofs.push(hdof + 1);
            }
            if let Some((_, tdof)) = dof_table.tip_dof[nid] {
                has_tip_nodes = true;
                for k in 0..8 {
                    edofs.push(tdof + k);
                }
            }
        }
        let nd = edofs.len();
        let mut ke = vec![0.0_f64; nd * nd];
        let qpts = element_quadrature_2d(mesh, e, crack, cat, has_tip_nodes);

        for gp in qpts {
            let pos = [gp.x, gp.y];
            let [xi, eta] = mesh.physical_to_ref(e, pos);
            let (n_val, dn) = quad4_shape_and_grad(xi, eta, mesh.hx(), mesh.hy());
            let h_pt = if gp.side != 0 {
                heaviside_side(gp.side)
            } else {
                heaviside(crack.signed_distance(pos).0)
            };
            let mut cached_branch: [Option<([f64; 4], [[f64; 2]; 4])>; 2] = [None, None];
            b_cols.clear();

            for a in 0..4 {
                let nid = nodes[a];
                let na = n_val[a];
                let dnx = dn[a][0];
                let dny = dn[a][1];
                b_cols.push([dnx, 0.0, dny]);
                b_cols.push([0.0, dny, dnx]);

                if dof_table.heaviside_dof[nid].is_some() {
                    let sh = shifted_heaviside(h_pt, dof_table.node_h[nid]);
                    b_cols.push([dnx * sh, 0.0, dny * sh]);
                    b_cols.push([0.0, dny * sh, dnx * sh]);
                }
                if let Some((tip_idx, _)) = dof_table.tip_dof[nid] {
                    let (f_pt, df_pt) = *cached_branch[tip_idx].get_or_insert_with(|| {
                        let s_opt = if gp.side != 0 { Some(gp.side) } else { None };
                        eval_branch_at_point(pos, &enrichment.tips[tip_idx], s_opt)
                    });
                    let f_node = dof_table.node_branch[nid];
                    for alpha in 0..4 {
                        let sf = f_pt[alpha] - f_node[alpha];
                        let gx = dnx * sf + na * df_pt[alpha][0];
                        let gy = dny * sf + na * df_pt[alpha][1];
                        b_cols.push([gx, 0.0, gy]);
                        b_cols.push([0.0, gy, gx]);
                    }
                }
            }

            let wt = gp.weight * thickness;
            for j in 0..nd {
                let bj = b_cols[j];
                let db0 = d_mat[0][0] * bj[0] + d_mat[0][1] * bj[1];
                let db1 = d_mat[1][0] * bj[0] + d_mat[1][1] * bj[1];
                let db2 = d_mat[2][2] * bj[2];
                for i in j..nd {
                    let bi = b_cols[i];
                    ke[i * nd + j] += wt * (bi[0] * db0 + bi[1] * db1 + bi[2] * db2);
                }
            }
        }

        for j in 0..nd {
            let gj = edofs[j];
            for i in j..nd {
                let gi = edofs[i];
                let val = ke[i * nd + j];
                if val.abs() > 1e-30 {
                    let (r, c) = if gi >= gj { (gi, gj) } else { (gj, gi) };
                    bulk_triplets.push((r, c, val));
                }
            }
        }
    }

    // Gentle diagonal stabilization on enriched DOFs (1e-10 * E) to prevent ill-conditioning
    // when a sharp 70-deg wing kink creates a sliver near a node
    let reg = 1e-10 * material.e * thickness;
    for d in (2 * nn)..total_dofs {
        bulk_triplets.push((d, d, reg));
    }

    // 2. Assemble external traction load vector `f_ext`
    let mut f_ext = vec![0.0_f64; total_dofs];
    let gl2 = gauss_legendre_1d(2);
    for trac in &bc.tractions {
        if trac.tx == 0.0 && trac.ty == 0.0 {
            continue;
        }
        use crate::solver::EdgeSide;
        let segs: Vec<(usize, usize, f64)> = match trac.edge {
            EdgeSide::Bottom => (0..mesh.nx)
                .map(|ix| (mesh.node_id(ix, 0), mesh.node_id(ix + 1, 0), mesh.hx()))
                .collect(),
            EdgeSide::Top => (0..mesh.nx)
                .map(|ix| {
                    (
                        mesh.node_id(ix, mesh.ny),
                        mesh.node_id(ix + 1, mesh.ny),
                        mesh.hx(),
                    )
                })
                .collect(),
            EdgeSide::Left => (0..mesh.ny)
                .map(|iy| (mesh.node_id(0, iy), mesh.node_id(0, iy + 1), mesh.hy()))
                .collect(),
            EdgeSide::Right => (0..mesh.ny)
                .map(|iy| {
                    (
                        mesh.node_id(mesh.nx, iy),
                        mesh.node_id(mesh.nx, iy + 1),
                        mesh.hy(),
                    )
                })
                .collect(),
        };
        for (n0, n1, len) in segs {
            let p0 = mesh.node_coords(n0);
            let p1 = mesh.node_coords(n1);
            for &(xi_s, w_s) in gl2 {
                let n_s0 = 0.5 * (1.0 - xi_s);
                let n_s1 = 0.5 * (1.0 + xi_s);
                let pos = [n_s0 * p0[0] + n_s1 * p1[0], n_s0 * p0[1] + n_s1 * p1[1]];
                let wt = 0.5 * len * w_s * thickness;
                let h_pt = heaviside(crack.signed_distance(pos).0);
                for (nid, na) in [(n0, n_s0), (n1, n_s1)] {
                    f_ext[2 * nid] += wt * na * trac.tx;
                    f_ext[2 * nid + 1] += wt * na * trac.ty;
                    if let Some(hdof) = dof_table.heaviside_dof[nid] {
                        let sh = shifted_heaviside(h_pt, dof_table.node_h[nid]);
                        f_ext[hdof] += wt * na * sh * trac.tx;
                        f_ext[hdof + 1] += wt * na * sh * trac.ty;
                    }
                    if let Some((tip_idx, tdof)) = dof_table.tip_dof[nid] {
                        let (r, theta, _, _) = enrichment.tips[tip_idx].local_polar(pos);
                        let f_pt = branch_functions(r, theta);
                        let f_node = dof_table.node_branch[nid];
                        for alpha in 0..4 {
                            let sf = f_pt[alpha] - f_node[alpha];
                            f_ext[tdof + 2 * alpha] += wt * na * sf * trac.tx;
                            f_ext[tdof + 2 * alpha + 1] += wt * na * sf * trac.ty;
                        }
                    }
                }
            }
        }
    }

    // 3. Build free-DOF condensation maps
    let mut prescribed: BTreeMap<usize, f64> = BTreeMap::new();
    for c in &bc.constraints {
        if c.node < nn && c.comp < 2 {
            prescribed.insert(2 * c.node + c.comp, c.value);
        }
    }
    let mut global_to_free = vec![usize::MAX; total_dofs];
    let mut free_to_global = Vec::with_capacity(total_dofs);
    for dof in 0..total_dofs {
        if !prescribed.contains_key(&dof) {
            global_to_free[dof] = free_to_global.len();
            free_to_global.push(dof);
        }
    }
    let n_free = free_to_global.len();

    let mut bulk_free_triplets = Vec::with_capacity(bulk_triplets.len());
    let mut f_ext_free = vec![0.0_f64; n_free];
    for (fi, &gdof) in free_to_global.iter().enumerate() {
        f_ext_free[fi] = f_ext[gdof];
    }
    for &(r, c, v) in &bulk_triplets {
        let fr = global_to_free[r];
        let fc = global_to_free[c];
        if fr != usize::MAX && fc != usize::MAX {
            let (rr, cc) = if fr >= fc { (fr, fc) } else { (fc, fr) };
            bulk_free_triplets.push((rr, cc, v));
        } else if fr != usize::MAX && fc == usize::MAX {
            f_ext_free[fr] -= v * prescribed[&c];
        } else if fr == usize::MAX && fc != usize::MAX && r != c {
            f_ext_free[fc] -= v * prescribed[&r];
        }
    }

    // 4. Build crack-face contact Gauss kernels
    let kernels = build_crack_face_gauss_points(
        mesh,
        crack,
        &dof_table,
        &enrichment.elem_category,
        &enrichment.tips,
        thickness,
    );
    let n_gp = kernels.len();
    let eps_n = cfg.penalty_factor * material.e / mesh.h_char();
    let eps_t = 0.5 * eps_n;

    let mut lam_n = vec![0.0_f64; n_gp];
    let mut lam_t = vec![0.0_f64; n_gp];
    let mut u = vec![0.0_f64; total_dofs];
    for (&gdof, &val) in &prescribed {
        u[gdof] = val;
    }

    let eval_gp_jump = |k: &ContactGpKernel, u_vec: &[f64]| -> (f64, f64) {
        let mut jx = 0.0;
        let mut jy = 0.0;
        for &(dx, dy, w) in &k.jump_terms {
            jx += w * u_vec[dx];
            jy += w * u_vec[dy];
        }
        let gn = jx * k.normal[0] + jy * k.normal[1];
        let gt = jx * k.tangent[0] + jy * k.tangent[1];
        (gn, gt)
    };

    let f_ext_norm = f_ext_free.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    let mut last_res = f64::INFINITY;
    let mut last_bwd = 0.0_f64;
    let mut solver_id = String::from("faer_llt");
    let mut al_iters_used = 0usize;

    // 5. Simo-Laursen (1992) Augmented Lagrangian:
    //    - Inner loop solves an EXACTLY CONVEX SPD Tresca subproblem with frozen slip limit
    //      `tau_lim[gi] = -mu * lam_n[gi]` (exact symmetric Hessian + damped Newton -> zero blow-up!)
    //    - Outer Uzawa loop updates `(lam_n, lam_t)` to enforce exact Signorini & Coulomb friction!
    let mut tau_lim_frozen = vec![0.0_f64; n_gp];

    for al in 0..cfg.max_al_iters {
        al_iters_used = al + 1;
        for gi in 0..n_gp {
            tau_lim_frozen[gi] = -cfg.friction_mu * lam_n[gi].min(0.0);
        }

        for _inner in 0..cfg.max_inner_iters {
            // Helper: evaluate residual norm at any trial displacement vector
            let eval_residual = |u_try: &[f64]| -> (Vec<f64>, f64) {
                let mut r_f = f_ext_free.clone();
                for &(r, c, v) in &bulk_triplets {
                    let fr = global_to_free[r];
                    let fc = global_to_free[c];
                    if fr != usize::MAX {
                        r_f[fr] -= v * u_try[c];
                    }
                    if r != c && fc != usize::MAX {
                        r_f[fc] -= v * u_try[r];
                    }
                }
                for (gi, kern) in kernels.iter().enumerate() {
                    let (gn, gt) = eval_gp_jump(kern, u_try);
                    let pn_trial = lam_n[gi] + eps_n * gn;
                    if pn_trial >= 0.0 {
                        continue;
                    }
                    let pn = pn_trial;
                    let lim = tau_lim_frozen[gi];
                    let tt_trial = lam_t[gi] + eps_t * gt;
                    let tt = if tt_trial.abs() <= lim {
                        tt_trial
                    } else if lim > 0.0 {
                        tt_trial.signum() * lim
                    } else {
                        0.0
                    };
                    let fx = kern.weight * (pn * kern.normal[0] + tt * kern.tangent[0]);
                    let fy = kern.weight * (pn * kern.normal[1] + tt * kern.tangent[1]);
                    for &(dx, dy, jw) in &kern.jump_terms {
                        let fdx = global_to_free[dx];
                        let fdy = global_to_free[dy];
                        if fdx != usize::MAX {
                            r_f[fdx] -= jw * fx;
                        }
                        if fdy != usize::MAX {
                            r_f[fdy] -= jw * fy;
                        }
                    }
                }
                let rn = r_f.iter().map(|v| v * v).sum::<f64>().sqrt() / f_ext_norm;
                (r_f, rn)
            };

            let (r_free, res_norm) = eval_residual(&u);
            last_res = res_norm;
            if res_norm < cfg.force_tol && al > 0 {
                break;
            }

            let mut contact_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(n_gp * 32);
            for (gi, kern) in kernels.iter().enumerate() {
                let (gn, gt) = eval_gp_jump(kern, &u);
                if lam_n[gi] + eps_n * gn >= 0.0 {
                    continue;
                }
                let lim = tau_lim_frozen[gi];
                let tt_trial = lam_t[gi] + eps_t * gt;
                let is_stick = lim > 0.0 && tt_trial.abs() <= lim;

                let nx = kern.normal[0];
                let ny = kern.normal[1];
                let tx = kern.tangent[0];
                let ty = kern.tangent[1];
                let kxx = kern.weight * (eps_n * nx * nx + if is_stick { eps_t * tx * tx } else { 0.0 });
                let kxy = kern.weight * (eps_n * nx * ny + if is_stick { eps_t * tx * ty } else { 0.0 });
                let kyy = kern.weight * (eps_n * ny * ny + if is_stick { eps_t * ty * ty } else { 0.0 });

                let m = kern.jump_terms.len();
                for a in 0..m {
                    let (ax, ay, wa) = kern.jump_terms[a];
                    let fax = global_to_free[ax];
                    let fay = global_to_free[ay];
                    for b in a..m {
                        let (bx, by, wb) = kern.jump_terms[b];
                        let fbx = global_to_free[bx];
                        let fby = global_to_free[by];
                        let wab = wa * wb;
                        let mut push_sym = |r: usize, c: usize, val: f64| {
                            if r != usize::MAX && c != usize::MAX && val.abs() > 1e-30 {
                                let (rr, cc) = if r >= c { (r, c) } else { (c, r) };
                                contact_triplets.push((rr, cc, val));
                            }
                        };
                        if a == b {
                            push_sym(fax, fbx, wab * kxx);
                            push_sym(fay, fbx, wab * kxy);
                            push_sym(fay, fby, wab * kyy);
                        } else {
                            push_sym(fax, fbx, wab * kxx);
                            push_sym(fax, fby, wab * kxy);
                            push_sym(fay, fbx, wab * kxy);
                            push_sym(fay, fby, wab * kyy);
                        }
                    }
                }
            }

            let mut all_triplets =
                Vec::with_capacity(bulk_free_triplets.len() + contact_triplets.len());
            all_triplets.extend_from_slice(&bulk_free_triplets);
            all_triplets.extend_from_slice(&contact_triplets);
            let k_sys = CscMatrix::from_triplets(
                n_free,
                n_free,
                MatrixStorage::SymmetricLower,
                &all_triplets,
            )?;
            let (du_free, bwd, sid) = solve_sparse_spd_with_fallback(&k_sys, &r_free)?;
            last_bwd = bwd;
            solver_id = sid;

            // Backtracking line search to guarantee monotonic residual reduction
            let mut alpha = 1.0_f64;
            let mut u_best = u.clone();
            let mut best_rn = f64::INFINITY;
            for _ls in 0..5 {
                let mut u_cand = u.clone();
                for (fi, &gdof) in free_to_global.iter().enumerate() {
                    u_cand[gdof] += alpha * du_free[fi];
                }
                let (_, cand_rn) = eval_residual(&u_cand);
                if cand_rn < best_rn {
                    best_rn = cand_rn;
                    u_best = u_cand;
                }
                if cand_rn <= res_norm * (1.0 - 1e-4 * alpha) || cand_rn < cfg.force_tol {
                    break;
                }
                alpha *= 0.5;
            }
            u = u_best;
            last_res = best_rn;

            let du_norm = du_free.iter().map(|v| v * v).sum::<f64>().sqrt();
            let u_norm = u.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-18);
            if du_norm / u_norm < 1e-9 || best_rn < cfg.force_tol {
                break;
            }
        }

        // Outer Uzawa multiplier update for exact Signorini + Coulomb friction
        let mut max_pen = 0.0_f64;
        let mut max_lam_change = 0.0_f64;
        let mut lam_scale = 1.0_f64;
        for (gi, kern) in kernels.iter().enumerate() {
            let (gn, gt) = eval_gp_jump(kern, &u);
            if gn < 0.0 {
                max_pen = max_pen.max(-gn);
            }
            let pn_old = lam_n[gi];
            let tt_old = lam_t[gi];
            let pn_new = (pn_old + eps_n * gn).min(0.0);
            lam_n[gi] = pn_new;
            if pn_new < 0.0 {
                let lim = -cfg.friction_mu * pn_new;
                lam_t[gi] = (tt_old + eps_t * gt).clamp(-lim, lim);
            } else {
                lam_t[gi] = 0.0;
            }
            max_lam_change = max_lam_change
                .max((lam_n[gi] - pn_old).abs())
                .max((lam_t[gi] - tt_old).abs());
            lam_scale = lam_scale.max(lam_n[gi].abs()).max(lam_t[gi].abs());
        }
        let u_scale = u
            .iter()
            .take(2 * nn)
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-15);
        if max_pen / u_scale < cfg.gap_tol
            && max_lam_change / lam_scale < 1e-3
            && last_res < cfg.force_tol * 10.0
            && al >= 2
        {
            break;
        }
    }

    // 6. Package converged crack-face contact diagnostics
    let mut contact_points = Vec::with_capacity(n_gp);
    let mut max_penetration = 0.0_f64;
    let mut max_opening = 0.0_f64;
    let mut num_open_pts = 0usize;
    let mut num_stick_pts = 0usize;
    let mut num_slip_pts = 0usize;

    for (gi, kern) in kernels.iter().enumerate() {
        let (gn, gt) = eval_gp_jump(kern, &u);
        if gn < 0.0 {
            max_penetration = max_penetration.max(-gn);
        } else {
            max_opening = max_opening.max(gn);
        }
        let pn = (lam_n[gi] + eps_n * gn).min(0.0);
        let (tt, state) = if pn < 0.0 {
            let lim = -cfg.friction_mu * pn;
            let t_try = lam_t[gi] + eps_t * gt;
            if t_try.abs() <= lim * (1.0 + 1e-6) {
                num_stick_pts += 1;
                (t_try.clamp(-lim, lim), 1_u8)
            } else {
                num_slip_pts += 1;
                (t_try.signum() * lim, 2_u8)
            }
        } else {
            num_open_pts += 1;
            (0.0, 0_u8)
        };
        contact_points.push(CrackContactPoint2D {
            elem: kern.elem,
            pos: kern.pos,
            tangent: kern.tangent,
            normal: kern.normal,
            weight: kern.weight,
            gap_n: gn,
            slip_t: gt,
            p_n: pn,
            t_t: tt,
            state,
        });
    }

    let base = XfemSolution2D {
        mesh: mesh.clone(),
        crack: crack.clone(),
        material,
        enrichment,
        dof_table,
        u,
        backward_error: last_bwd,
        solver_id,
    };

    Ok(ContactXfemSolution2D {
        base,
        contact_points,
        friction_mu: cfg.friction_mu,
        al_iters: al_iters_used,
        max_penetration,
        max_opening,
        num_open_pts,
        num_stick_pts,
        num_slip_pts,
        force_residual: last_res,
    })
}

/// Computes exact Mode-I (`K_I`) and Mode-II (`K_II`) SIFs for a frictional-contact 2D crack tip
/// including the mandatory **crack-face contact traction line integral correction**:
/// `M_exact = M_domain + integral_{Gamma_c} (sigma_12^(1) * [[u_1,1^(2)]] + sigma_22^(1) * [[u_2,1^(2)]]) q ds`.
pub fn compute_sif_2d_contact(
    sol: &ContactXfemSolution2D,
    tip_idx: usize,
    q_radius: f64,
) -> SifResult2D {
    let base = &sol.base;
    let mesh = &base.mesh;
    let tip = base.enrichment.tips[tip_idx];
    let r_q = q_radius.max(1.5 * mesh.h_char());
    let r_q2 = r_q * r_q;

    let mut q_nodal = vec![0.0_f64; mesh.num_nodes()];
    for i in 0..mesh.num_nodes() {
        let p = mesh.node_coords(i);
        let d2 = (p[0] - tip.pos[0]).powi(2) + (p[1] - tip.pos[1]).powi(2);
        if d2 <= r_q2 {
            q_nodal[i] = 1.0;
        }
    }

    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;

    // 1. Standard domain interaction integral over the q-transition ring
    for e in 0..mesh.num_elems() {
        let nodes = mesh.elem_nodes(e);
        let q_elem = [
            q_nodal[nodes[0]],
            q_nodal[nodes[1]],
            q_nodal[nodes[2]],
            q_nodal[nodes[3]],
        ];
        let q_sum = q_elem[0] + q_elem[1] + q_elem[2] + q_elem[3];
        if q_sum <= 0.0 || q_sum >= 4.0 {
            continue;
        }

        let cat = base.enrichment.elem_category[e];
        let qpts: Vec<GaussPoint2D> = match cat {
            ElementCategory::Standard | ElementCategory::Blending => {
                let [x0, x1, y0, y1] = mesh.elem_bounds(e);
                let jac = 0.25 * (x1 - x0) * (y1 - y0);
                let gl = gauss_legendre_1d(5);
                let mut pts = Vec::with_capacity(25);
                for &(eta, wy) in gl {
                    let y = 0.5 * ((1.0 - eta) * y0 + (1.0 + eta) * y1);
                    for &(xi, wx) in gl {
                        let x = 0.5 * ((1.0 - xi) * x0 + (1.0 + xi) * x1);
                        pts.push(GaussPoint2D {
                            x,
                            y,
                            weight: wx * wy * jac,
                            side: 0,
                        });
                    }
                }
                pts
            }
            ElementCategory::Split => {
                let sub = subdivide_element_2d(mesh, e, &base.crack, cat);
                let rule = dunavant_tri_13();
                let mut pts = Vec::with_capacity(sub.tris.len() * rule.len());
                for tri in sub.tris {
                    let area = tri_area(tri.verts);
                    if area <= 1e-18 {
                        continue;
                    }
                    let [a, b, c] = tri.verts;
                    for &(l1, l2, l3, w) in rule {
                        pts.push(GaussPoint2D {
                            x: l1 * a[0] + l2 * b[0] + l3 * c[0],
                            y: l1 * a[1] + l2 * b[1] + l3 * c[1],
                            weight: w * area,
                            side: tri.side,
                        });
                    }
                }
                pts
            }
            ElementCategory::Tip(_) => {
                let sub = subdivide_element_2d(mesh, e, &base.crack, cat);
                let mut pts = Vec::new();
                for tri in sub.tris {
                    append_duffy_triangle_points(tri, 6, &mut pts);
                }
                pts
            }
        };

        for gp in qpts {
            let pos = [gp.x, gp.y];
            let [xi, eta] = mesh.physical_to_ref(e, pos);
            let (_, dn) = quad4_shape_and_grad(xi, eta, mesh.hx(), mesh.hy());
            let mut dq_dx = 0.0;
            let mut dq_dy = 0.0;
            for a in 0..4 {
                dq_dx += dn[a][0] * q_elem[a];
                dq_dy += dn[a][1] * q_elem[a];
            }
            let grad_q_loc = [
                dq_dx * tip.tangent[0] + dq_dy * tip.tangent[1],
                dq_dx * tip.normal[0] + dq_dy * tip.normal[1],
            ];
            let (grad_g, stress_g) = base.eval_grad_u_and_stress_in_elem(e, pos, gp.side);
            let t = tip.tangent;
            let n = tip.normal;
            let [sxx, syy, txy] = stress_g;
            let s11 = t[0] * (sxx * t[0] + txy * t[1]) + t[1] * (txy * t[0] + syy * t[1]);
            let s22 = n[0] * (sxx * n[0] + txy * n[1]) + n[1] * (txy * n[0] + syy * n[1]);
            let s12 = t[0] * (sxx * n[0] + txy * n[1]) + t[1] * (txy * n[0] + syy * n[1]);
            let g_t0 = grad_g[0][0] * t[0] + grad_g[0][1] * t[1];
            let g_t1 = grad_g[1][0] * t[0] + grad_g[1][1] * t[1];
            let du_dx1_loc = [t[0] * g_t0 + t[1] * g_t1, n[0] * g_t0 + n[1] * g_t1];

            let (r, theta, _, _) = if gp.side != 0 {
                let tip_side = if tip.is_start { -gp.side } else { gp.side };
                tip.local_polar_sided(pos, tip_side)
            } else {
                tip.local_polar(pos)
            };
            let aux1 = auxiliary_mode1(r, theta, base.material);
            let aux2 = auxiliary_mode2(r, theta, base.material);
            m1 += gp.weight
                * interaction_integrand_local([s11, s22, s12], du_dx1_loc, &aux1, grad_q_loc);
            m2 += gp.weight
                * interaction_integrand_local([s11, s22, s12], du_dx1_loc, &aux2, grad_q_loc);
        }
    }

    // 2. Mandatory crack-face contact traction line integral correction with exact Duffy `u = sqrt(r)`
    //    singular quadrature on tip-touching segments so the `1/sqrt(r)` auxiliary jump integrates
    //    to machine precision (eliminating the ~10% GL2 singular-cusp error!):
    //    M_exact = M_domain + integral_{Gamma_c} (s12_loc * [[u1,1^(2)]] + s22_loc * [[u2,1^(2)]]) * q ds
    let gl6 = gauss_legendre_1d(6);
    // Group contact points by element to recover accurate local segment tractions (p_n, t_t)
    let mut elem_cps: BTreeMap<usize, Vec<&CrackContactPoint2D>> = BTreeMap::new();
    for cp in &sol.contact_points {
        elem_cps.entry(cp.elem).or_default().push(cp);
    }

    for (&e, cps) in &elem_cps {
        if cps.iter().all(|c| c.state == 0) {
            continue;
        }
        let nodes = mesh.elem_nodes(e);
        let q_elem = [
            q_nodal[nodes[0]],
            q_nodal[nodes[1]],
            q_nodal[nodes[2]],
            q_nodal[nodes[3]],
        ];
        if q_elem.iter().copied().fold(0.0_f64, f64::max) <= 1e-12 {
            continue;
        }
        let bounds = mesh.elem_bounds(e);
        let chain = clip_crack_to_box(&base.crack, bounds);
        if chain.len() < 2 {
            continue;
        }

        for seg in 0..(chain.len() - 1) {
            let p0 = chain[seg];
            let p1 = chain[seg + 1];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let seg_len = dx.hypot(dy);
            if seg_len <= 1e-12 * mesh.h_char() {
                continue;
            }
            let seg_t = [dx / seg_len, dy / seg_len];
            let seg_n = [-seg_t[1], seg_t[0]];
            let t_align = (seg_t[0] * tip.tangent[0] + seg_t[1] * tip.tangent[1]).abs();
            // Only apply the straight-wake `theta = +-pi` crack-face traction term to segments
            // collinear with this tip's crack branch (skip 70-deg-bent main flaw behind a wing kink!).
            if t_align < 0.85 {
                continue;
            }
            let n_dot = seg_n[0] * tip.normal[0] + seg_n[1] * tip.normal[1];
            let flip = if n_dot >= 0.0 { 1.0 } else { -1.0 };

            // Check if either endpoint touches this crack tip (for exact Duffy s^2 mapping!)
            let d0 = ((p0[0] - tip.pos[0]).powi(2) + (p0[1] - tip.pos[1]).powi(2)).sqrt();
            let d1 = ((p1[0] - tip.pos[0]).powi(2) + (p1[1] - tip.pos[1]).powi(2)).sqrt();
            let tip_at_p0 = d0 <= 1e-6 * mesh.h_char();
            let tip_at_p1 = d1 <= 1e-6 * mesh.h_char();

            // Segment-average contact stress from active contact GPs closest to this segment
            let seg_mid = [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])];
            let mut pn_sum = 0.0;
            let mut tt_sum = 0.0;
            let mut w_sum = 0.0;
            for cp in cps {
                let d_mid = ((cp.pos[0] - seg_mid[0]).powi(2) + (cp.pos[1] - seg_mid[1]).powi(2)).sqrt();
                if d_mid <= 0.6 * seg_len + 1e-9 {
                    pn_sum += cp.p_n * cp.weight;
                    tt_sum += cp.t_t * cp.weight;
                    w_sum += cp.weight;
                }
            }
            if w_sum <= 1e-30 {
                continue;
            }
            let pn_seg = pn_sum / w_sum;
            let tt_seg = tt_sum / w_sum;
            if pn_seg.abs() <= 1e-30 && tt_seg.abs() <= 1e-30 {
                continue;
            }

            let vx = flip * (tt_seg * seg_t[0] + pn_seg * seg_n[0]);
            let vy = flip * (tt_seg * seg_t[1] + pn_seg * seg_n[1]);
            let s12_loc = vx * tip.tangent[0] + vy * tip.tangent[1];
            let s22_loc = vx * tip.normal[0] + vy * tip.normal[1];

            for &(xi_u, w_u) in gl6 {
                let u = 0.5 * (xi_u + 1.0); // [0, 1]
                let (frac, ds) = if tip_at_p0 {
                    // frac = u^2 -> d(frac) = 2u du cancels 1/sqrt(r) exactly!
                    (u * u, seg_len * u * w_u)
                } else if tip_at_p1 {
                    (1.0 - u * u, seg_len * u * w_u)
                } else {
                    (u, 0.5 * seg_len * w_u)
                };
                let pos = [p0[0] + frac * dx, p0[1] + frac * dy];
                let [xi, eta] = mesh.physical_to_ref(e, pos);
                let (n_val, _) = quad4_shape_and_grad(xi, eta, mesh.hx(), mesh.hy());
                let q_val: f64 = (0..4).map(|a| n_val[a] * q_elem[a]).sum();
                if q_val <= 1e-12 {
                    continue;
                }
                let (r, _, _, _) = tip.local_polar(pos);
                if r <= 1e-14 {
                    continue;
                }

                let aux1_p = auxiliary_mode1(r, std::f64::consts::PI, base.material);
                let aux1_m = auxiliary_mode1(r, -std::f64::consts::PI, base.material);
                let aux2_p = auxiliary_mode2(r, std::f64::consts::PI, base.material);
                let aux2_m = auxiliary_mode2(r, -std::f64::consts::PI, base.material);

                let jump1_du1 = aux1_p.du_dx1[0] - aux1_m.du_dx1[0];
                let jump1_du2 = aux1_p.du_dx1[1] - aux1_m.du_dx1[1];
                let jump2_du1 = aux2_p.du_dx1[0] - aux2_m.du_dx1[0];
                let jump2_du2 = aux2_p.du_dx1[1] - aux2_m.du_dx1[1];

                m1 += (s12_loc * jump1_du1 + s22_loc * jump1_du2) * q_val * ds;
                m2 += (s12_loc * jump2_du1 + s22_loc * jump2_du2) * q_val * ds;
            }
        }
    }

    let e_star = base.material.e_star();
    let ki = 0.5 * e_star * m1;
    let kii = 0.5 * e_star * m2;
    let j_integral = (ki.max(0.0).powi(2) + kii * kii) / e_star;
    let theta_c_rad = erdogan_sih_kink_angle(ki.max(0.0), kii);

    SifResult2D {
        ki,
        kii,
        j_integral,
        theta_c_rad,
        theta_c_deg: theta_c_rad.to_degrees(),
        q_radius: r_q,
    }
}

/// Configuration for 2D compressive Wing Crack propagation with frictional crack-face contact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WingCrackConfig2D {
    pub num_steps: usize,
    pub step_length: f64,
    pub q_radius_factor: f64,
    pub max_kink_deg: f64,
    pub contact_cfg: ContactConfig2D,
    pub capture_split_meshes: bool,
}

impl Default for WingCrackConfig2D {
    fn default() -> Self {
        Self {
            num_steps: 7,
            step_length: 0.08,
            q_radius_factor: 2.5,
            max_kink_deg: 75.0,
            contact_cfg: ContactConfig2D::default(),
            capture_split_meshes: false,
        }
    }
}

/// Recorded state at one step of 2D compressive Wing Crack propagation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WingCrackStepRecord2D {
    pub step: usize,
    pub total_length: f64,
    pub tip0_ki: f64,
    pub tip0_kii: f64,
    pub tip0_theta_c_deg: f64,
    pub tip1_ki: f64,
    pub tip1_kii: f64,
    pub tip1_theta_c_deg: f64,
    pub max_penetration: f64,
    pub max_wing_opening: f64,
    pub num_open_pts: usize,
    pub num_stick_pts: usize,
    pub num_slip_pts: usize,
    pub crack_polyline: Vec<[f64; 2]>,
    pub split_mesh: Option<SplitSurfaceMesh>,
}

/// Complete 2D compressive Wing Crack propagation result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WingCrackResult2D {
    pub mesh: Mesh2D,
    pub final_crack: Crack2D,
    pub steps: Vec<WingCrackStepRecord2D>,
}

/// Runs multi-step 2D compressive Wing Crack propagation on an inclined center crack (both tips
/// active) with full Signorini normal contact + Coulomb friction on the fixed background `Quad4` mesh!
pub fn propagate_wing_crack_2d(
    mesh: &Mesh2D,
    initial_crack: &Crack2D,
    material: ElasticMaterial2D,
    bc: &BoundaryConditions2D,
    cfg: WingCrackConfig2D,
) -> KernelResult<WingCrackResult2D> {
    if !(initial_crack.start_is_tip && initial_crack.end_is_tip) {
        return Err(xfem_error(
            ErrorCode::INVALID_ARGUMENT,
            "propagate_wing_crack_2d requires an interior center crack (both tips active)",
        ));
    }

    let mut crack = initial_crack.clone();
    let mut steps = Vec::with_capacity(cfg.num_steps + 1);
    let q_radius = cfg.q_radius_factor * mesh.h_char();
    let margin = 1.6 * mesh.h_char();

    for step in 0..=cfg.num_steps {
        let sol = solve_xfem_2d_contact(mesh, &crack, material, bc, cfg.contact_cfg)?;
        let sif0 = compute_sif_2d_contact(&sol, 0, q_radius);
        let sif1 = compute_sif_2d_contact(&sol, 1, q_radius);

        let split_mesh = if cfg.capture_split_meshes {
            Some(sol.base.extract_split_mesh())
        } else {
            None
        };

        steps.push(WingCrackStepRecord2D {
            step,
            total_length: crack.total_length(),
            tip0_ki: sif0.ki,
            tip0_kii: sif0.kii,
            tip0_theta_c_deg: sif0.theta_c_deg,
            tip1_ki: sif1.ki,
            tip1_kii: sif1.kii,
            tip1_theta_c_deg: sif1.theta_c_deg,
            max_penetration: sol.max_penetration,
            max_wing_opening: sol.max_opening,
            num_open_pts: sol.num_open_pts,
            num_stick_pts: sol.num_stick_pts,
            num_slip_pts: sol.num_slip_pts,
            crack_polyline: crack.points.clone(),
            split_mesh,
        });

        if step == cfg.num_steps {
            break;
        }

        // Step 0 uses full `max_kink_deg` (exact +-70.5 deg pure Mode-II wing initiation);
        // subsequent curving steps cap per-step turning angle to 22 deg to prevent explicit-Euler
        // overshoot across the stabilizing 90-deg principal-compression valley!
        let step_kink_cap = if step == 0 {
            cfg.max_kink_deg
        } else {
            cfg.max_kink_deg.min(22.0)
        };
        let t0 = sol.base.enrichment.tips[0];
        let t1 = sol.base.enrichment.tips[1];
        let ang0 = t0.angle_rad
            + sif0
                .theta_c_deg
                .clamp(-step_kink_cap, step_kink_cap)
                .to_radians();
        let ang1 = t1.angle_rad
            + sif1
                .theta_c_deg
                .clamp(-step_kink_cap, step_kink_cap)
                .to_radians();
        let next0 = [
            t0.pos[0] + cfg.step_length * ang0.cos(),
            t0.pos[1] + cfg.step_length * ang0.sin(),
        ];
        let next1 = [
            t1.pos[0] + cfg.step_length * ang1.cos(),
            t1.pos[1] + cfg.step_length * ang1.sin(),
        ];

        let in_bounds = |p: [f64; 2]| {
            p[0] > mesh.x_min + margin
                && p[0] < mesh.x_max - margin
                && p[1] > mesh.y_min + margin
                && p[1] < mesh.y_max - margin
        };
        if !in_bounds(next0) || !in_bounds(next1) {
            break;
        }

        // Prepend `next0` at start and append `next1` at end
        let mut pts = Vec::with_capacity(crack.points.len() + 2);
        pts.push(next0);
        pts.extend_from_slice(&crack.points);
        pts.push(next1);
        crack = Crack2D::try_new(pts, true, true)?;
    }

    Ok(WingCrackResult2D {
        mesh: mesh.clone(),
        final_crack: crack,
        steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::PlaneMode;

    #[test]
    fn closed_horizontal_crack_under_compression_has_zero_penetration_and_zero_ki() {
        let mesh = Mesh2D::try_new(0.0, 2.0, 0.0, 4.0, 20, 40).unwrap();
        let center = [1.0 + 0.17 * mesh.hx(), 2.0 + 0.29 * mesh.hy()];
        let crack = Crack2D::center_crack(center, 0.25, 0.0).unwrap();
        let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
        let sigma_c = 1.0e6;
        let bc = uniaxial_compression_y(&mesh, sigma_c);

        let sol = solve_xfem_2d_contact(&mesh, &crack, mat, &bc, ContactConfig2D::default()).unwrap();
        assert!(
            sol.max_penetration < 1e-9,
            "Closed crack penetrated: max_pen={:.3e}",
            sol.max_penetration
        );
        let sif = compute_sif_2d_contact(&sol, 1, 2.5 * mesh.h_char());
        let k_ref = sigma_c * (std::f64::consts::PI * 0.25).sqrt();
        assert!(
            sif.ki.abs() < 0.02 * k_ref,
            "Closed horizontal crack must have K_I ~ 0: K_I={:.3e} vs scale {:.3e}",
            sif.ki,
            k_ref
        );
        assert!(
            sif.kii.abs() < 0.02 * k_ref,
            "Closed horizontal crack must have K_II ~ 0: K_II={:.3e}",
            sif.kii
        );
    }

    #[test]
    fn inclined_45deg_compressive_crack_matches_exact_coulomb_friction_kii_and_lock() {
        let mesh = Mesh2D::try_new(0.0, 2.0, 0.0, 4.0, 28, 56).unwrap();
        let center = [1.0 + 0.19 * mesh.hx(), 2.0 + 0.23 * mesh.hy()];
        let a = 0.22;
        let beta = 45.0_f64.to_radians();
        let crack = Crack2D::center_crack(center, a, beta).unwrap();
        let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
        let sigma_c = 1.0e6;
        let bc = uniaxial_compression_y(&mesh, sigma_c);
        let k_scale = sigma_c * (std::f64::consts::PI * a).sqrt();

        // Case 1: Frictionless (mu = 0.0) -> K_II = 0.5 * sigma_c * sqrt(pi*a)
        let sol0 = solve_xfem_2d_contact(
            &mesh,
            &crack,
            mat,
            &bc,
            ContactConfig2D {
                friction_mu: 0.0,
                ..Default::default()
            },
        )
        .unwrap();
        let sif0 = compute_sif_2d_contact(&sol0, 1, 2.5 * mesh.h_char());
        let kii_ex0 = frictional_inclined_crack_exact_kii(sigma_c, a, beta, 0.0);
        let err0 = (sif0.kii.abs() - kii_ex0).abs() / kii_ex0;
        assert!(sif0.ki.abs() < 0.03 * k_scale, "mu=0 K_I={:.3e}", sif0.ki);
        assert!(
            err0 < 0.08,
            "mu=0 K_II={:.4e} vs exact={:.4e} (err={:.2}%)",
            sif0.kii.abs(),
            kii_ex0,
            err0 * 100.0
        );

        // Case 2: Frictional sliding (mu = 0.3) -> K_II = 0.35 * sigma_c * sqrt(pi*a)
        let sol3 = solve_xfem_2d_contact(
            &mesh,
            &crack,
            mat,
            &bc,
            ContactConfig2D {
                friction_mu: 0.3,
                ..Default::default()
            },
        )
        .unwrap();
        let sif3 = compute_sif_2d_contact(&sol3, 1, 2.5 * mesh.h_char());
        let kii_ex3 = frictional_inclined_crack_exact_kii(sigma_c, a, beta, 0.3);
        let err3 = (sif3.kii.abs() - kii_ex3).abs() / kii_ex3;
        assert!(sif3.ki.abs() < 0.03 * k_scale, "mu=0.3 K_I={:.3e}", sif3.ki);
        assert!(
            err3 < 0.08,
            "mu=0.3 K_II={:.4e} vs exact={:.4e} (err={:.2}%)",
            sif3.kii.abs(),
            kii_ex3,
            err3 * 100.0
        );
        // Pure Mode-II kink angle must be ~ +-70.5 deg!
        assert!(
            (sif3.theta_c_deg.abs() - 70.53).abs() < 3.0,
            "Expected pure Mode-II wing kink ~70.5 deg, got {:.2} deg",
            sif3.theta_c_deg
        );

        // Case 3: Frictional lock (mu = 1.2 > tan(45 deg) = 1.0) -> K_II ~ 0, all stick!
        let sol_lock = solve_xfem_2d_contact(
            &mesh,
            &crack,
            mat,
            &bc,
            ContactConfig2D {
                friction_mu: 1.2,
                ..Default::default()
            },
        )
        .unwrap();
        let sif_lock = compute_sif_2d_contact(&sol_lock, 1, 2.5 * mesh.h_char());
        assert_eq!(sol_lock.num_slip_pts, 0, "mu=1.2 must be completely locked (stick)");
        assert!(
            sif_lock.kii.abs() < 0.02 * k_scale,
            "mu=1.2 locked crack must have K_II ~ 0: {:.3e}",
            sif_lock.kii
        );
    }
}
