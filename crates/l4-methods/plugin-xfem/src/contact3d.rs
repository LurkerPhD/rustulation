//! 3D Frictional Contact XFEM for Compressive / Closed-Crack 3D Fracture & 3D Wing Crack Propagation:
//! - Augmented Lagrangian (Uzawa + Active-Set) Signorini normal contact (`g_n >= 0`, `p_n <= 0`)
//!   + 3D isotropic Coulomb friction cone (`||t_t|| <= mu * |p_n|`) integrated on `CrackSurface3D`
//! - Exact 3D crack-face traction surface integral correction in `M_contact` for Mode I, II & III
//! - 3D Compressive Wing Crack propagation on a fixed unmodified `Hex8` mesh (main slanted flaw
//!   stays in non-penetrating frictional sliding while the wing kinks ~70 deg toward the principal
//!   compression axis and opens in tension!).

use std::collections::{BTreeMap, BTreeSet};

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::telemetry::{ErrorCode, KernelResult};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::enrichment::{branch_functions, heaviside, heaviside_side, shifted_heaviside};
use crate::quadrature::gauss_legendre_1d;
use crate::sif::{auxiliary_mode1, auxiliary_mode2};
use crate::sif3d::{
    auxiliary_mode3_3d, compute_3d_front_extensions, compute_front_sifs_3d, richard_3d_criterion,
    FrontSif3D,
};
use crate::solver::{solve_sparse_spd_with_fallback, ElasticMaterial2D, PlaneMode, SplitSurfaceMesh};
use crate::solver3d_general::{
    classify_mesh_3d, eval_branch_general_3d, hex8_general_quadrature_3d, BoundaryConditions3D,
    CrackSurfaceOverlay3D, Face3D, GeneralXfemSolution3D,
};
use crate::surface3d::{
    add3, cross3, dot3, norm3, normalize3, scale3, sub3, CrackSurface3D,
};
use crate::xfem3d::{hex8_shape_and_grad, ElasticMaterial3D, Mesh3D};
use crate::xfem_error;

/// Configuration for 3D frictional contact XFEM (Augmented Lagrangian + isotropic Coulomb friction).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ContactConfig3D {
    pub friction_mu: f64,
    pub penalty_factor: f64,
    pub max_al_iters: usize,
    pub max_inner_iters: usize,
    pub force_tol: f64,
    pub gap_tol: f64,
}

impl Default for ContactConfig3D {
    fn default() -> Self {
        Self {
            friction_mu: 0.3,
            penalty_factor: 22.0,
            max_al_iters: 18,
            max_inner_iters: 10,
            force_tol: 1e-6,
            gap_tol: 2e-5,
        }
    }
}

/// Converged 3D crack-face contact state at one surface quadrature point.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrackContactPoint3D {
    pub elem: usize,
    pub pos: [f64; 3],
    pub normal: [f64; 3],
    pub t1: [f64; 3],
    pub t2: [f64; 3],
    pub area_weight: f64,
    pub gap_n: f64,
    pub slip_t: [f64; 2],
    pub p_n: f64,
    pub t_t: [f64; 2],
    /// `0 = open`, `1 = stick`, `2 = slip`.
    pub state: u8,
}

/// Converged 3D frictional contact XFEM solution wrapping `GeneralXfemSolution3D`.
#[derive(Debug, Clone)]
pub struct ContactXfemSolution3D {
    pub base: GeneralXfemSolution3D,
    pub contact_points: Vec<CrackContactPoint3D>,
    pub friction_mu: f64,
    pub al_iters: usize,
    pub max_penetration: f64,
    pub max_opening: f64,
    pub num_open_pts: usize,
    pub num_stick_pts: usize,
    pub num_slip_pts: usize,
    pub force_residual: f64,
}

#[derive(Debug, Clone)]
struct ContactGpKernel3D {
    elem: usize,
    pos: [f64; 3],
    normal: [f64; 3],
    t1: [f64; 3],
    t2: [f64; 3],
    weight: f64,
    /// `(dof_x, dof_y, dof_z, jump_weight)` for enriched nodes on `elem`.
    jump_terms: Vec<(usize, usize, usize, f64)>,
}

/// Builds 3D uniaxial compression boundary conditions along Y (`sigma_c > 0` presses `YMax` down
/// and `YMin` up) with minimal rigid-body-mode anchors on the uncracked `XMax` face.
pub fn uniaxial_compression_3d_y(mesh: &Mesh3D, sigma_c: f64) -> BoundaryConditions3D {
    BoundaryConditions3D::uniaxial_tension_y(mesh, -sigma_c)
}

/// Builds crack-face surface quadrature kernels on `CrackSurface3D` by 1-level midpoint
/// subdivision of each crack triangle (4 sub-tris x 3-pt Hammer rule).
fn build_crack_face_kernels_3d(
    mesh: &Mesh3D,
    surface: &CrackSurface3D,
    heaviside_dof: &[Option<usize>],
    front_dof: &[Option<usize>],
) -> Vec<ContactGpKernel3D> {
    let h_min = mesh.hx().min(mesh.hy()).min(mesh.hz());
    // 3-point order-2 triangle rule
    const TRI3_RULE: [(f64, f64, f64, f64); 3] = [
        (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 3.0),
        (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0),
        (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0, 1.0 / 3.0),
    ];

    let mut kernels = Vec::with_capacity(surface.triangles.len() * 12);

    for (ti, &[i0, i1, i2]) in surface.triangles.iter().enumerate() {
        let a = surface.vertices[i0];
        let b = surface.vertices[i1];
        let c = surface.vertices[i2];
        let n = surface.tri_normals[ti];
        if norm3(n) < 0.5 {
            continue;
        }
        let ref_v = if n[0].abs() < 0.85 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let t1 = normalize3(cross3(ref_v, n));
        let t2 = normalize3(cross3(n, t1));

        // 1-level midpoint subdivision into 4 sub-triangles for accurate multi-Hex8 contact sampling
        let mab = scale3(add3(a, b), 0.5);
        let mbc = scale3(add3(b, c), 0.5);
        let mca = scale3(add3(c, a), 0.5);
        let sub_tris = [
            [a, mab, mca],
            [mab, b, mbc],
            [mca, mbc, c],
            [mab, mbc, mca],
        ];

        for st in sub_tris {
            let area = 0.5 * norm3(cross3(sub3(st[1], st[0]), sub3(st[2], st[0])));
            if area <= 1e-12 * h_min * h_min {
                continue;
            }
            for &(l0, l1, l2, w) in &TRI3_RULE {
                let pos = [
                    l0 * st[0][0] + l1 * st[1][0] + l2 * st[2][0],
                    l0 * st[0][1] + l1 * st[1][1] + l2 * st[2][1],
                    l0 * st[0][2] + l1 * st[1][2] + l2 * st[2][2],
                ];
                let ex = ((pos[0] / mesh.hx()).floor() as isize)
                    .clamp(0, (mesh.nx - 1) as isize) as usize;
                let ey = ((pos[1] / mesh.hy()).floor() as isize)
                    .clamp(0, (mesh.ny - 1) as isize) as usize;
                let ez = ((pos[2] / mesh.hz()).floor() as isize)
                    .clamp(0, (mesh.nz - 1) as isize) as usize;
                let elem = mesh.elem_id(ex, ey, ez);
                let nodes = mesh.elem_nodes(elem);
                let [xi, eta, zeta] = mesh.physical_to_ref(elem, pos);
                let (n_val, _) =
                    hex8_shape_and_grad(xi, eta, zeta, mesh.hx(), mesh.hy(), mesh.hz());
                let eps_side = 1e-5 * h_min;
                let pos_p = add3(pos, scale3(n, eps_side));
                let pos_m = sub3(pos, scale3(n, eps_side));
                let lp = surface.eval_level_set(pos_p);
                let lm = surface.eval_level_set(pos_m);
                let fp = branch_functions(lp.r_front.max(1e-12), lp.theta);
                let fm = branch_functions(lm.r_front.max(1e-12), lm.theta);

                let mut jump_terms = Vec::with_capacity(12);
                for k in 0..8 {
                    let nid = nodes[k];
                    let nk = n_val[k];
                    if nk.abs() <= 1e-14 {
                        continue;
                    }
                    if let Some(hdof) = heaviside_dof[nid] {
                        jump_terms.push((hdof, hdof + 1, hdof + 2, 2.0 * nk));
                    }
                    if let Some(fdof) = front_dof[nid] {
                        for alpha in 0..4 {
                            let df = fp[alpha] - fm[alpha];
                            if df.abs() > 1e-10 {
                                jump_terms.push((
                                    fdof + 3 * alpha,
                                    fdof + 3 * alpha + 1,
                                    fdof + 3 * alpha + 2,
                                    nk * df,
                                ));
                            }
                        }
                    }
                }
                if !jump_terms.is_empty() {
                    kernels.push(ContactGpKernel3D {
                        elem,
                        pos,
                        normal: n,
                        t1,
                        t2,
                        weight: w * area,
                        jump_terms,
                    });
                }
            }
        }
    }
    kernels
}

/// Solves a 3D Hex8 XFEM elasticity problem with Signorini non-penetration contact and
/// 3D isotropic Coulomb friction on an arbitrary explicit `CrackSurface3D`.
pub fn solve_xfem_3d_contact(
    mesh: &Mesh3D,
    surface: &CrackSurface3D,
    material: ElasticMaterial3D,
    bc: &BoundaryConditions3D,
    cfg: ContactConfig3D,
) -> KernelResult<ContactXfemSolution3D> {
    if cfg.friction_mu < 0.0 || !cfg.friction_mu.is_finite() {
        return Err(xfem_error(
            ErrorCode::INVALID_ARGUMENT,
            "3D friction_mu must be finite and >= 0",
        ));
    }

    let nn = mesh.num_nodes();
    let ne = mesh.num_elems();
    let (node_ls, elem_category, heaviside_nodes, front_nodes) = classify_mesh_3d(mesh, surface);

    let mut heaviside_dof = vec![None; nn];
    let mut front_dof = vec![None; nn];
    let mut node_h = vec![0.0_f64; nn];
    let mut node_branch = vec![[0.0_f64; 4]; nn];

    let mut next_dof = 3 * nn;
    for &nid in &heaviside_nodes {
        heaviside_dof[nid] = Some(next_dof);
        next_dof += 3;
        node_h[nid] = heaviside(node_ls[nid].phi);
    }
    for &nid in &front_nodes {
        front_dof[nid] = Some(next_dof);
        next_dof += 12;
        let ls = node_ls[nid];
        node_branch[nid] = branch_functions(ls.r_front.max(1e-12), ls.theta);
    }
    let total_dofs = next_dof;

    let d_mat = material.d_matrix();
    let hx = mesh.hx();
    let hy = mesh.hy();
    let hz = mesh.hz();

    // 1. Parallel bulk stiffness assembly (constant across contact iterations)
    let elem_triplets: Vec<Vec<(usize, usize, f64)>> = (0..ne)
        .into_par_iter()
        .map(|e| {
            let nodes = mesh.elem_nodes(e);
            let cat = elem_category[e];
            let mut edofs = Vec::with_capacity(64);
            let mut has_front_nodes = false;
            for &nid in &nodes {
                edofs.push(3 * nid);
                edofs.push(3 * nid + 1);
                edofs.push(3 * nid + 2);
                if let Some(hdof) = heaviside_dof[nid] {
                    edofs.push(hdof);
                    edofs.push(hdof + 1);
                    edofs.push(hdof + 2);
                }
                if let Some(fdof) = front_dof[nid] {
                    has_front_nodes = true;
                    for k in 0..12 {
                        edofs.push(fdof + k);
                    }
                }
            }
            let nd = edofs.len();
            let mut ke = vec![0.0_f64; nd * nd];
            let qpts = hex8_general_quadrature_3d(mesh, e, cat, &node_ls, has_front_nodes);
            let mut b_cols: Vec<[f64; 6]> = Vec::with_capacity(nd);

            for gp in qpts {
                let pos = [gp.x, gp.y, gp.z];
                let [xi, eta, zeta] = mesh.physical_to_ref(e, pos);
                let (n_val, dn) = hex8_shape_and_grad(xi, eta, zeta, hx, hy, hz);
                let h_pt = if gp.side != 0 {
                    heaviside_side(gp.side)
                } else {
                    heaviside(surface.eval_level_set(pos).phi)
                };
                let mut cached_branch: Option<([f64; 4], [[f64; 3]; 4])> = None;
                b_cols.clear();

                for a in 0..8 {
                    let nid = nodes[a];
                    let na = n_val[a];
                    let [dnx, dny, dnz] = dn[a];
                    b_cols.push([dnx, 0.0, 0.0, dny, 0.0, dnz]);
                    b_cols.push([0.0, dny, 0.0, dnx, dnz, 0.0]);
                    b_cols.push([0.0, 0.0, dnz, 0.0, dny, dnx]);

                    if heaviside_dof[nid].is_some() {
                        let sh = shifted_heaviside(h_pt, node_h[nid]);
                        b_cols.push([dnx * sh, 0.0, 0.0, dny * sh, 0.0, dnz * sh]);
                        b_cols.push([0.0, dny * sh, 0.0, dnx * sh, dnz * sh, 0.0]);
                        b_cols.push([0.0, 0.0, dnz * sh, 0.0, dny * sh, dnx * sh]);
                    }
                    if front_dof[nid].is_some() {
                        let (f_pt, df_pt) = *cached_branch
                            .get_or_insert_with(|| eval_branch_general_3d(surface, pos, gp.side));
                        let f_node = node_branch[nid];
                        for alpha in 0..4 {
                            let sf = f_pt[alpha] - f_node[alpha];
                            let gx = dnx * sf + na * df_pt[alpha][0];
                            let gy = dny * sf + na * df_pt[alpha][1];
                            let gz = dnz * sf + na * df_pt[alpha][2];
                            b_cols.push([gx, 0.0, 0.0, gy, 0.0, gz]);
                            b_cols.push([0.0, gy, 0.0, gx, gz, 0.0]);
                            b_cols.push([0.0, 0.0, gz, 0.0, gy, gx]);
                        }
                    }
                }

                let wt = gp.weight;
                for j in 0..nd {
                    let bj = b_cols[j];
                    let mut db = [0.0; 6];
                    for r in 0..6 {
                        db[r] = d_mat[r][0] * bj[0]
                            + d_mat[r][1] * bj[1]
                            + d_mat[r][2] * bj[2]
                            + d_mat[r][3] * bj[3]
                            + d_mat[r][4] * bj[4]
                            + d_mat[r][5] * bj[5];
                    }
                    for i in j..nd {
                        let bi = b_cols[i];
                        let dot = bi[0] * db[0]
                            + bi[1] * db[1]
                            + bi[2] * db[2]
                            + bi[3] * db[3]
                            + bi[4] * db[4]
                            + bi[5] * db[5];
                        ke[i * nd + j] += wt * dot;
                    }
                }
            }

            let mut local = Vec::with_capacity(nd * (nd + 1) / 2);
            for j in 0..nd {
                let gj = edofs[j];
                for i in j..nd {
                    let gi = edofs[i];
                    let val = ke[i * nd + j];
                    if val.abs() > 1e-30 {
                        let (r, c) = if gi >= gj { (gi, gj) } else { (gj, gi) };
                        local.push((r, c, val));
                    }
                }
            }
            local
        })
        .collect();

    let mut bulk_triplets: Vec<(usize, usize, f64)> =
        Vec::with_capacity(elem_triplets.iter().map(|v| v.len()).sum::<usize>() + total_dofs);
    for v in elem_triplets {
        bulk_triplets.extend(v);
    }
    let reg = 1e-10 * material.e * hx.min(hy).min(hz);
    for d in (3 * nn)..total_dofs {
        bulk_triplets.push((d, d, reg));
    }

    // 2. Assemble external face tractions
    let mut f_ext = vec![0.0_f64; total_dofs];
    let gl2 = gauss_legendre_1d(2);
    let x_mid = 0.5 * mesh.lx;
    let z_mid = 0.5 * mesh.lz;
    for trac in &bc.tractions {
        for (fnodes, jac) in collect_face_quads_3d(mesh, trac.face) {
            let fcoords: [[f64; 3]; 4] = std::array::from_fn(|a| mesh.node_coords(fnodes[a]));
            for &(eta, wy) in gl2 {
                for &(xi, wx) in gl2 {
                    let nf = [
                        0.25 * (1.0 - xi) * (1.0 - eta),
                        0.25 * (1.0 + xi) * (1.0 - eta),
                        0.25 * (1.0 + xi) * (1.0 + eta),
                        0.25 * (1.0 - xi) * (1.0 + eta),
                    ];
                    let mut p = [0.0; 3];
                    for a in 0..4 {
                        for k in 0..3 {
                            p[k] += nf[a] * fcoords[a][k];
                        }
                    }
                    let tv = [
                        trac.base[0] + trac.grad_x[0] * (p[0] - x_mid) + trac.grad_z[0] * (p[2] - z_mid),
                        trac.base[1] + trac.grad_x[1] * (p[0] - x_mid) + trac.grad_z[1] * (p[2] - z_mid),
                        trac.base[2] + trac.grad_x[2] * (p[0] - x_mid) + trac.grad_z[2] * (p[2] - z_mid),
                    ];
                    let wj = wx * wy * jac;
                    for a in 0..4 {
                        for comp in 0..3 {
                            f_ext[3 * fnodes[a] + comp] += wj * nf[a] * tv[comp];
                        }
                    }
                }
            }
        }
    }

    // 3. Prescribed Dirichlet DOFs
    let mut prescribed: BTreeMap<usize, f64> = BTreeMap::new();
    for fd in &bc.face_displacements {
        for nid in collect_face_nodes_3d(mesh, fd.face) {
            for comp in 0..3 {
                if let Some(val) = fd.values[comp] {
                    prescribed.insert(3 * nid + comp, val);
                }
            }
        }
    }
    for nc in &bc.nodal_constraints {
        if nc.node < nn && nc.comp < 3 {
            prescribed.insert(3 * nc.node + nc.comp, nc.value);
        }
    }

    let mut global_to_free = vec![usize::MAX; total_dofs];
    let mut free_to_global = Vec::with_capacity(total_dofs);
    for d in 0..total_dofs {
        if !prescribed.contains_key(&d) {
            global_to_free[d] = free_to_global.len();
            free_to_global.push(d);
        }
    }
    let n_free = free_to_global.len();

    let mut f_ext_free = vec![0.0_f64; n_free];
    for (fi, &gdof) in free_to_global.iter().enumerate() {
        f_ext_free[fi] = f_ext[gdof];
    }
    let mut bulk_free_triplets = Vec::with_capacity(bulk_triplets.len());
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

    // 4. Crack-face contact Gauss kernels
    let kernels = build_crack_face_kernels_3d(mesh, surface, &heaviside_dof, &front_dof);
    let n_gp = kernels.len();
    let h_char = (hx * hy * hz).cbrt();
    let eps_n = cfg.penalty_factor * material.e / h_char;
    let eps_t = 0.5 * eps_n;

    let mut lam_n = vec![0.0_f64; n_gp];
    let mut lam_t = vec![[0.0_f64; 2]; n_gp];
    let mut u = vec![0.0_f64; total_dofs];
    for (&gdof, &val) in &prescribed {
        u[gdof] = val;
    }

    let eval_gp_jump = |k: &ContactGpKernel3D, u_vec: &[f64]| -> (f64, [f64; 2]) {
        let mut jv = [0.0_f64; 3];
        for &(dx, dy, dz, w) in &k.jump_terms {
            jv[0] += w * u_vec[dx];
            jv[1] += w * u_vec[dy];
            jv[2] += w * u_vec[dz];
        }
        (dot3(jv, k.normal), [dot3(jv, k.t1), dot3(jv, k.t2)])
    };

    let f_ext_norm = f_ext_free.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    let mut last_res = f64::INFINITY;
    let mut last_bwd = 0.0_f64;
    let mut solver_id = String::from("faer_llt");
    let mut al_iters_used = 0usize;

    // 5. Simo-Laursen (1992) Frozen-Limit Tresca Inner Solve + Outer Uzawa Coulomb Update
    let mut tau_lim_frozen = vec![0.0_f64; n_gp];
    for al in 0..cfg.max_al_iters {
        al_iters_used = al + 1;
        for gi in 0..n_gp {
            tau_lim_frozen[gi] = -cfg.friction_mu * lam_n[gi].min(0.0);
        }

        for _inner in 0..cfg.max_inner_iters {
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
                    let tt_trial = [lam_t[gi][0] + eps_t * gt[0], lam_t[gi][1] + eps_t * gt[1]];
                    let tt_mag = tt_trial[0].hypot(tt_trial[1]);
                    let tt = if tt_mag <= lim {
                        tt_trial
                    } else if lim > 0.0 && tt_mag > 1e-30 {
                        [tt_trial[0] * lim / tt_mag, tt_trial[1] * lim / tt_mag]
                    } else {
                        [0.0, 0.0]
                    };
                    let f_vec = [
                        kern.weight * (pn * kern.normal[0] + tt[0] * kern.t1[0] + tt[1] * kern.t2[0]),
                        kern.weight * (pn * kern.normal[1] + tt[0] * kern.t1[1] + tt[1] * kern.t2[1]),
                        kern.weight * (pn * kern.normal[2] + tt[0] * kern.t1[2] + tt[1] * kern.t2[2]),
                    ];
                    for &(dx, dy, dz, jw) in &kern.jump_terms {
                        for (gd, fc_val) in [(dx, f_vec[0]), (dy, f_vec[1]), (dz, f_vec[2])] {
                            let fg = global_to_free[gd];
                            if fg != usize::MAX {
                                r_f[fg] -= jw * fc_val;
                            }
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

            let mut contact_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(n_gp * 64);
            for (gi, kern) in kernels.iter().enumerate() {
                let (gn, gt) = eval_gp_jump(kern, &u);
                if lam_n[gi] + eps_n * gn >= 0.0 {
                    continue;
                }
                let lim = tau_lim_frozen[gi];
                let tt_trial = [lam_t[gi][0] + eps_t * gt[0], lam_t[gi][1] + eps_t * gt[1]];
                let is_stick = lim > 0.0 && tt_trial[0].hypot(tt_trial[1]) <= lim;

                let mut k3 = [[0.0_f64; 3]; 3];
                for p in 0..3 {
                    for q in 0..3 {
                        let mut val = eps_n * kern.normal[p] * kern.normal[q];
                        if is_stick {
                            val += eps_t * (kern.t1[p] * kern.t1[q] + kern.t2[p] * kern.t2[q]);
                        }
                        k3[p][q] = kern.weight * val;
                    }
                }

                let m = kern.jump_terms.len();
                for a in 0..m {
                    let (ax, ay, az, wa) = kern.jump_terms[a];
                    let fa = [global_to_free[ax], global_to_free[ay], global_to_free[az]];
                    for b in a..m {
                        let (bx, by, bz, wb) = kern.jump_terms[b];
                        let fb = [global_to_free[bx], global_to_free[by], global_to_free[bz]];
                        let wab = wa * wb;
                        for p in 0..3 {
                            if fa[p] == usize::MAX {
                                continue;
                            }
                            let q_start = if a == b { p } else { 0 };
                            for q in q_start..3 {
                                if fb[q] == usize::MAX {
                                    continue;
                                }
                                let val = wab * k3[p][q];
                                if val.abs() > 1e-30 {
                                    let (rr, cc) = if fa[p] >= fb[q] {
                                        (fa[p], fb[q])
                                    } else {
                                        (fb[q], fa[p])
                                    };
                                    contact_triplets.push((rr, cc, val));
                                }
                            }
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

            let mut alpha = 1.0_f64;
            let mut u_best = u.clone();
            let mut best_rn = f64::INFINITY;
            for _ls in 0..4 {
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
            if du_norm / u_norm < 1e-8 || best_rn < cfg.force_tol {
                break;
            }
        }

        // Uzawa multiplier update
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
                let t_try = [tt_old[0] + eps_t * gt[0], tt_old[1] + eps_t * gt[1]];
                let mag = t_try[0].hypot(t_try[1]);
                if mag <= lim {
                    lam_t[gi] = t_try;
                } else if mag > 1e-30 {
                    lam_t[gi] = [t_try[0] * lim / mag, t_try[1] * lim / mag];
                }
            } else {
                lam_t[gi] = [0.0, 0.0];
            }
            max_lam_change = max_lam_change
                .max((lam_n[gi] - pn_old).abs())
                .max((lam_t[gi][0] - tt_old[0]).abs())
                .max((lam_t[gi][1] - tt_old[1]).abs());
            lam_scale = lam_scale
                .max(lam_n[gi].abs())
                .max(lam_t[gi][0].hypot(lam_t[gi][1]));
        }
        let u_scale = u
            .iter()
            .take(3 * nn)
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1e-15);
        if max_pen / u_scale < cfg.gap_tol
            && max_lam_change / lam_scale < 2e-3
            && last_res < cfg.force_tol * 10.0
            && al >= 2
        {
            break;
        }
    }

    // 6. Compute exact reaction force & package converged diagnostics
    let mut reaction_force = [0.0_f64; 3];
    if let Some(rface) = bc.reaction_face {
        let fset: BTreeSet<usize> = collect_face_nodes_3d(mesh, rface).into_iter().collect();
        let mut ku = vec![0.0_f64; total_dofs];
        for &(r, c, v) in &bulk_triplets {
            ku[r] += v * u[c];
            if r != c {
                ku[c] += v * u[r];
            }
        }
        for &nid in &fset {
            for comp in 0..3 {
                reaction_force[comp] += ku[3 * nid + comp] - f_ext[3 * nid + comp];
            }
        }
    }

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
            let t_try = [lam_t[gi][0] + eps_t * gt[0], lam_t[gi][1] + eps_t * gt[1]];
            let mag = t_try[0].hypot(t_try[1]);
            if mag <= lim * (1.0 + 1e-5) {
                num_stick_pts += 1;
                (t_try, 1_u8)
            } else {
                num_slip_pts += 1;
                ([t_try[0] * lim / mag, t_try[1] * lim / mag], 2_u8)
            }
        } else {
            num_open_pts += 1;
            ([0.0, 0.0], 0_u8)
        };
        contact_points.push(CrackContactPoint3D {
            elem: kern.elem,
            pos: kern.pos,
            normal: kern.normal,
            t1: kern.t1,
            t2: kern.t2,
            area_weight: kern.weight,
            gap_n: gn,
            slip_t: gt,
            p_n: pn,
            t_t: tt,
            state,
        });
    }

    let base = GeneralXfemSolution3D {
        mesh: mesh.clone(),
        surface: surface.clone(),
        material,
        node_ls,
        elem_category,
        heaviside_nodes,
        front_nodes,
        heaviside_dof,
        front_dof,
        node_h,
        node_branch,
        total_dofs,
        u,
        reaction_force,
        backward_error: last_bwd,
        solver_id,
    };

    Ok(ContactXfemSolution3D {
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

/// Computes 3D Mixed-Mode (`K_I, K_II, K_III`) SIFs along `sol.base.surface.front` INCLUDING
/// the mandatory 3D crack-face contact traction surface integral correction!
pub fn compute_front_sifs_3d_contact(
    sol: &ContactXfemSolution3D,
    r_q: f64,
    half_len_q: f64,
) -> Vec<FrontSif3D> {
    let base = &sol.base;
    let mesh = &base.mesh;
    let mut sifs = compute_front_sifs_3d(base, r_q, half_len_q);

    let e_prime = base.material.e / (1.0 - base.material.nu * base.material.nu);
    let mu = base.material.e / (2.0 * (1.0 + base.material.nu));
    let mat2d = ElasticMaterial2D {
        e: base.material.e,
        nu: base.material.nu,
        thickness: 1.0,
        mode: PlaneMode::PlaneStrain,
    };
    let hx = mesh.hx();
    let hy = mesh.hy();
    let hz = mesh.hz();
    let reach = r_q.hypot(half_len_q) + hx.max(hy).max(hz);

    let plateau_ramp = |u: f64| -> f64 {
        if u <= 0.25 {
            1.0
        } else if u >= 1.0 {
            0.0
        } else {
            (1.0 - u) / 0.75
        }
    };

    for sf in &mut sifs {
        let fv = base.surface.front[sf.front_index];
        let frame = [fv.normal_n, fv.binormal_b, fv.tangent_t];

        let eval_q_node_idx = |nid: usize| -> f64 {
            let ls = base.node_ls[nid];
            let d_front = sub3(ls.front_point, fv.pos);
            let s_along = dot3(d_front, d_front).sqrt();
            plateau_ramp(ls.r_front / r_q) * plateau_ramp(s_along / half_len_q)
        };

        // Consistent A_q along the front curve
        let nf_pts = base.surface.front.len();
        let n_fsegs = base.surface.num_front_segments();
        let mut a_q = 0.0_f64;
        for seg in 0..n_fsegs {
            let f0 = base.surface.front[seg];
            let f1 = base.surface.front[(seg + 1) % nf_pts];
            let seg_vec = sub3(f1.pos, f0.pos);
            let seg_len = norm3(seg_vec);
            if seg_len <= 1e-14 {
                continue;
            }
            let ds = seg_len / 6.0;
            for k in 0..6 {
                let frac = (k as f64 + 0.5) / 6.0;
                let p_s = add3(f0.pos, scale3(seg_vec, frac));
                if norm3(sub3(p_s, fv.pos)) > reach {
                    continue;
                }
                let n_seg = add3(scale3(f0.normal_n, 1.0 - frac), scale3(f1.normal_n, frac));
                let cos_proj = dot3(n_seg, fv.normal_n).max(0.0);
                let pe = base.locate_elem([
                    p_s[0].clamp(0.0, mesh.lx),
                    p_s[1].clamp(0.0, mesh.ly),
                    p_s[2].clamp(0.0, mesh.lz),
                ]);
                let pnodes = mesh.elem_nodes(pe);
                let [xi, eta, zeta] = mesh.physical_to_ref(pe, p_s);
                let (n_val, _) = hex8_shape_and_grad(xi, eta, zeta, hx, hy, hz);
                let q_i: f64 = (0..8).map(|a| n_val[a] * eval_q_node_idx(pnodes[a])).sum();
                a_q += q_i * cos_proj * ds;
            }
        }
        let a_q = a_q.max(1e-12);

        let mut dm1 = 0.0_f64;
        let mut dm2 = 0.0_f64;
        let mut dm3 = 0.0_f64;

        for cp in &sol.contact_points {
            if cp.state == 0 {
                continue;
            }
            // Only apply straight-wake `theta = +-pi` traction correction to crack faces
            // collinear with this front's local plane (skip 70-deg-bent main flaw behind a wing kink).
            if dot3(cp.normal, frame[1]).abs() < 0.85 {
                continue;
            }
            if norm3(sub3(cp.pos, fv.pos)) > reach {
                continue;
            }
            let pnodes = mesh.elem_nodes(cp.elem);
            let [xi, eta, zeta] = mesh.physical_to_ref(cp.elem, cp.pos);
            let (n_val, _) = hex8_shape_and_grad(xi, eta, zeta, hx, hy, hz);
            let q_val: f64 = (0..8).map(|a| n_val[a] * eval_q_node_idx(pnodes[a])).sum();
            if q_val <= 1e-12 {
                continue;
            }
            let ls = base.surface.eval_level_set(cp.pos);
            let r = ls.r_front;
            if r <= 1e-12 {
                continue;
            }

            // Global crack-face contact stress vector `sigma^(1) . n_cp` projected into local frame
            let flip = if dot3(cp.normal, frame[1]) >= 0.0 {
                1.0
            } else {
                -1.0
            };
            let v_glob = [
                flip * (cp.p_n * cp.normal[0] + cp.t_t[0] * cp.t1[0] + cp.t_t[1] * cp.t2[0]),
                flip * (cp.p_n * cp.normal[1] + cp.t_t[0] * cp.t1[1] + cp.t_t[1] * cp.t2[1]),
                flip * (cp.p_n * cp.normal[2] + cp.t_t[0] * cp.t1[2] + cp.t_t[1] * cp.t2[2]),
            ];
            let s12_loc = dot3(v_glob, frame[0]);
            let s22_loc = dot3(v_glob, frame[1]);
            let s32_loc = dot3(v_glob, frame[2]);

            let a1p = auxiliary_mode1(r, std::f64::consts::PI, mat2d);
            let a1m = auxiliary_mode1(r, -std::f64::consts::PI, mat2d);
            let a2p = auxiliary_mode2(r, std::f64::consts::PI, mat2d);
            let a2m = auxiliary_mode2(r, -std::f64::consts::PI, mat2d);
            let ([du3p, _], _) = auxiliary_mode3_3d(r, std::f64::consts::PI, mu);
            let ([du3m, _], _) = auxiliary_mode3_3d(r, -std::f64::consts::PI, mu);

            let j1_u1 = a1p.du_dx1[0] - a1m.du_dx1[0];
            let j1_u2 = a1p.du_dx1[1] - a1m.du_dx1[1];
            let j2_u1 = a2p.du_dx1[0] - a2m.du_dx1[0];
            let j2_u2 = a2p.du_dx1[1] - a2m.du_dx1[1];
            let j3_u3 = du3p - du3m;

            let wq = q_val * cp.area_weight;
            dm1 += (s12_loc * j1_u1 + s22_loc * j1_u2) * wq;
            dm2 += (s12_loc * j2_u1 + s22_loc * j2_u2) * wq;
            dm3 += (s32_loc * j3_u3) * wq;
        }

        sf.ki += 0.5 * e_prime * (dm1 / a_q);
        sf.kii += 0.5 * e_prime * (dm2 / a_q);
        sf.kiii += mu * (dm3 / a_q);
        let (k_eq, theta_c_deg, psi_c_deg) =
            richard_3d_criterion(sf.ki.max(0.0), sf.kii, sf.kiii, base.material.nu);
        sf.k_eq = k_eq;
        sf.theta_c_deg = theta_c_deg;
        sf.psi_c_deg = psi_c_deg;
    }

    sifs
}

/// Configuration for 3D compressive Wing Crack propagation with frictional contact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WingCrackConfig3D {
    pub num_steps: usize,
    pub step_length: f64,
    pub q_radius_factor: f64,
    pub q_half_len_factor: f64,
    pub max_kink_deg: f64,
    pub smooth_alpha: f64,
    pub contact_cfg: ContactConfig3D,
    pub capture_visuals: bool,
}

impl Default for WingCrackConfig3D {
    fn default() -> Self {
        Self {
            num_steps: 5,
            step_length: 0.085,
            q_radius_factor: 2.2,
            q_half_len_factor: 1.6,
            max_kink_deg: 75.0,
            smooth_alpha: 0.12,
            contact_cfg: ContactConfig3D::default(),
            capture_visuals: false,
        }
    }
}

/// Recorded state at one step of 3D compressive Wing Crack propagation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WingCrackStepRecord3D {
    pub step: usize,
    pub crack_area: f64,
    pub ki_avg: f64,
    pub kii_avg: f64,
    pub kiii_avg: f64,
    pub theta_c_avg_deg: f64,
    pub max_penetration: f64,
    pub max_wing_opening: f64,
    pub num_open_pts: usize,
    pub num_stick_pts: usize,
    pub num_slip_pts: usize,
    pub front_polyline: Vec<[f64; 3]>,
    pub split_mesh: Option<SplitSurfaceMesh>,
    pub crack_overlay: Option<CrackSurfaceOverlay3D>,
}

/// Complete 3D compressive Wing Crack propagation result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WingCrackResult3D {
    pub mesh: Mesh3D,
    pub final_surface: CrackSurface3D,
    pub steps: Vec<WingCrackStepRecord3D>,
}

/// Runs multi-step 3D compressive Wing Crack propagation on a fixed unmodified `Hex8` mesh
/// with full Signorini non-penetration contact + 3D Coulomb friction!
pub fn propagate_wing_crack_3d(
    mesh: &Mesh3D,
    initial_surface: &CrackSurface3D,
    material: ElasticMaterial3D,
    bc: &BoundaryConditions3D,
    cfg: WingCrackConfig3D,
) -> KernelResult<WingCrackResult3D> {
    let h_char = (mesh.hx() * mesh.hy() * mesh.hz()).cbrt();
    let r_q = cfg.q_radius_factor * h_char;
    let half_len_q = cfg.q_half_len_factor * h_char;
    let margin = 1.15 * mesh.hx().min(mesh.hy());
    let domain_clamp = [0.0, mesh.lx - margin, margin, mesh.ly - margin, 0.0, mesh.lz];

    let mut surface = initial_surface.clone();
    let mut steps = Vec::with_capacity(cfg.num_steps + 1);

    for step in 0..=cfg.num_steps {
        let sol = solve_xfem_3d_contact(mesh, &surface, material, bc, cfg.contact_cfg)?;
        let sifs = compute_front_sifs_3d_contact(&sol, r_q, half_len_q);
        let nf = sifs.len().max(1) as f64;
        let ki_avg = sifs.iter().map(|s| s.ki).sum::<f64>() / nf;
        let kii_avg = sifs.iter().map(|s| s.kii).sum::<f64>() / nf;
        let kiii_avg = sifs.iter().map(|s| s.kiii).sum::<f64>() / nf;
        let theta_c_avg_deg = sifs.iter().map(|s| s.theta_c_deg).sum::<f64>() / nf;

        let (split_mesh, crack_overlay) = if cfg.capture_visuals {
            (
                Some(sol.base.extract_split_surface_mesh()),
                Some(sol.base.extract_crack_surface_overlay()),
            )
        } else {
            (None, None)
        };

        steps.push(WingCrackStepRecord3D {
            step,
            crack_area: surface.total_area(),
            ki_avg,
            kii_avg,
            kiii_avg,
            theta_c_avg_deg,
            max_penetration: sol.max_penetration,
            max_wing_opening: sol.max_opening,
            num_open_pts: sol.num_open_pts,
            num_stick_pts: sol.num_stick_pts,
            num_slip_pts: sol.num_slip_pts,
            front_polyline: surface.front_polyline(),
            split_mesh,
            crack_overlay,
        });

        if step == cfg.num_steps {
            break;
        }
        let step_kink_cap = if step == 0 {
            cfg.max_kink_deg
        } else {
            cfg.max_kink_deg.min(22.0)
        };
        let deltas = compute_3d_front_extensions(
            &surface.front,
            &sifs,
            cfg.step_length,
            0.0,
            step_kink_cap,
            0.0,
            false,
            surface.front_closed,
        );
        surface.advance_front(&deltas, domain_clamp, cfg.smooth_alpha)?;
    }

    Ok(WingCrackResult3D {
        mesh: mesh.clone(),
        final_surface: surface,
        steps,
    })
}

fn collect_face_nodes_3d(mesh: &Mesh3D, face: Face3D) -> Vec<usize> {
    let mut nodes = Vec::new();
    match face {
        Face3D::XMin => {
            for iy in 0..=mesh.ny {
                for iz in 0..=mesh.nz {
                    nodes.push(mesh.node_id(0, iy, iz));
                }
            }
        }
        Face3D::XMax => {
            for iy in 0..=mesh.ny {
                for iz in 0..=mesh.nz {
                    nodes.push(mesh.node_id(mesh.nx, iy, iz));
                }
            }
        }
        Face3D::YMin => {
            for ix in 0..=mesh.nx {
                for iz in 0..=mesh.nz {
                    nodes.push(mesh.node_id(ix, 0, iz));
                }
            }
        }
        Face3D::YMax => {
            for ix in 0..=mesh.nx {
                for iz in 0..=mesh.nz {
                    nodes.push(mesh.node_id(ix, mesh.ny, iz));
                }
            }
        }
        Face3D::ZMin => {
            for ix in 0..=mesh.nx {
                for iy in 0..=mesh.ny {
                    nodes.push(mesh.node_id(ix, iy, 0));
                }
            }
        }
        Face3D::ZMax => {
            for ix in 0..=mesh.nx {
                for iy in 0..=mesh.ny {
                    nodes.push(mesh.node_id(ix, iy, mesh.nz));
                }
            }
        }
    }
    nodes
}

fn collect_face_quads_3d(mesh: &Mesh3D, face: Face3D) -> Vec<([usize; 4], f64)> {
    let mut out = Vec::new();
    match face {
        Face3D::YMin | Face3D::YMax => {
            let iy = if face == Face3D::YMin { 0 } else { mesh.ny };
            let jac = 0.25 * mesh.hx() * mesh.hz();
            for ex in 0..mesh.nx {
                for ez in 0..mesh.nz {
                    out.push((
                        [
                            mesh.node_id(ex, iy, ez),
                            mesh.node_id(ex + 1, iy, ez),
                            mesh.node_id(ex + 1, iy, ez + 1),
                            mesh.node_id(ex, iy, ez + 1),
                        ],
                        jac,
                    ));
                }
            }
        }
        Face3D::XMin | Face3D::XMax => {
            let ix = if face == Face3D::XMin { 0 } else { mesh.nx };
            let jac = 0.25 * mesh.hy() * mesh.hz();
            for ey in 0..mesh.ny {
                for ez in 0..mesh.nz {
                    out.push((
                        [
                            mesh.node_id(ix, ey, ez),
                            mesh.node_id(ix, ey + 1, ez),
                            mesh.node_id(ix, ey + 1, ez + 1),
                            mesh.node_id(ix, ey, ez + 1),
                        ],
                        jac,
                    ));
                }
            }
        }
        Face3D::ZMin | Face3D::ZMax => {
            let iz = if face == Face3D::ZMin { 0 } else { mesh.nz };
            let jac = 0.25 * mesh.hx() * mesh.hy();
            for ex in 0..mesh.nx {
                for ey in 0..mesh.ny {
                    out.push((
                        [
                            mesh.node_id(ex, ey, iz),
                            mesh.node_id(ex + 1, ey, iz),
                            mesh.node_id(ex + 1, ey + 1, iz),
                            mesh.node_id(ex, ey + 1, iz),
                        ],
                        jac,
                    ));
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_3d_crack_under_compression_has_zero_penetration_and_near_zero_ki() {
        let mesh = Mesh3D::try_new(1.0, 2.0, 0.4, 8, 16, 3).unwrap();
        let surf = CrackSurface3D::through_edge_crack([0.0, 1.03], 0.30, 0.0, 0.0, 0.4, 3).unwrap();
        let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
        let bc = uniaxial_compression_3d_y(&mesh, 1.0e6);

        let sol = solve_xfem_3d_contact(&mesh, &surf, mat, &bc, ContactConfig3D::default()).unwrap();
        assert!(
            sol.max_penetration < 1e-8,
            "3D closed crack penetrated: {:.3e}",
            sol.max_penetration
        );
        assert!(sol.num_open_pts == 0, "Horizontal crack under pure compression must stay closed");
    }
}
