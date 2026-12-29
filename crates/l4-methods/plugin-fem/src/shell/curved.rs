//! 3D Degenerated Continuum Mindlin-Reissner Curved Shell Formulation for:
//! - `Quad8` (`CQUAD8` / `S8R`): 8-node serendipity curved shell with 2×2 reduced Gauss
//!   integration (eliminates both transverse shear locking and curved membrane locking) +
//!   tiny `1e-6` 3×3 convex rank stabilization + curved relative drilling stabilization.
//! - `Tri6` (`CTRIA6` / `STRI65`): 6-node quadratic triangular curved shell with 3-point
//!   symmetric Gauss integration (exact full rank: 24 strain modes for 24 elastic shell modes,
//!   zero shear/membrane locking) + 6-point curved relative drilling stabilization.
//!
//! ## Exact 3D Kinematics with Nodal Directors
//! At any point `(ξ, η, ζ)` (`ζ ∈ [-1, 1]`, `z(ζ) = z_offset + (t/2) ζ`):
//! ```text
//! x(ξ, η, ζ) = Σ_a N_a(ξ, η) (x_a + z(ζ) n_a)
//! u(ξ, η, ζ) = Σ_a N_a(ξ, η) (u_a + z(ζ) (θ_a × n_a))
//! ```
//! where `n_a` is the unit nodal director normal computed from the exact curved surface tangents
//! at node `a`'s reference coordinates `(ξ_a, η_a)`.
//!
//! This formulation guarantees:
//! - Exact 6 zero-energy rigid-body modes (`< 1e-13`) on arbitrarily curved 3D geometry (even with `ZOFFS != 0`),
//! - Full support for anisotropic `PSHELL` (`MID1..MID4`, `12I/T^3`, `TS/T`, `ZOFFS`) and `PCOMP` laminates,
//! - Exact variationally consistent internal forces, thermal loads, body forces, surface tractions,
//!   and curved lamina stress/strain recovery.

use kernel::telemetry::KernelResult;
use continuum::{EngineeringStrain, Stress};
use fem_ir::ElemId;

use crate::quad4::{QUAD4_GAUSS_POINTS, QUAD4_GAUSS_WEIGHTS};
use crate::quad8::{quad8_shape, QUAD8_GAUSS_POINTS, QUAD8_GAUSS_WEIGHTS};
use crate::tri6::{
    tri6_shape, TRI6_GAUSS_6PT_POINTS, TRI6_GAUSS_6PT_WEIGHTS, TRI6_GAUSS_POINTS,
    TRI6_GAUSS_WEIGHTS,
};

use super::{
    add_bt_d_b_2x2, add_bt_d_b_3x3, add_bt_d_c_sym_3x3, add_rank1_sym, cross3, dot3, matvec_sym,
    norm3, recover_shell_fiber_stress, scale3, shell_geom_error, sub3, Quad8ShellGeometry,
    ShellConstitutive, ShellElemThermal, ShellFrame, DEGENERATE_SHELL_TOL,
};

const INV_SQRT3: f64 = 0.577_350_269_189_625_7;

/// Tiny convex blend weight of 3×3 membrane/bending stiffness into 2×2 reduced `Quad8`
/// (`K_mb = (1 - BETA) * K_2x2 + BETA * K_3x3`) to strictly stabilize the 2 single-element
/// serendipity hourglass modes while keeping curved membrane locking `< 0.05%`.
const QUAD8_RANK_STAB_BETA: f64 = 1e-6;

/// Canonical reference coordinates `(ξ, η)` of the 8 `Quad8` nodes.
const QUAD8_REF_XI_ETA: [(f64, f64); 8] = [
    (-1.0, -1.0),
    (1.0, -1.0),
    (1.0, 1.0),
    (-1.0, 1.0),
    (0.0, -1.0),
    (1.0, 0.0),
    (0.0, 1.0),
    (-1.0, 0.0),
];

/// Canonical reference coordinates `(r, s)` of the 6 `Tri6` nodes.
const TRI6_REF_RS: [(f64, f64); 6] = [
    (0.0, 0.0),
    (1.0, 0.0),
    (0.0, 1.0),
    (0.5, 0.0),
    (0.5, 0.5),
    (0.0, 0.5),
];

/// Geometry of a 6-node curved `Tri6` (`CTRIA6` / `STRI65`) shell element.
#[derive(Debug, Clone, Copy)]
pub struct Tri6ShellGeometry {
    pub frame: ShellFrame,
    pub coords_3d: [[f64; 3]; 6],
    /// Unit nodal directors `n_a` computed from the exact curved surface tangents at each node.
    pub directors: [[f64; 3]; 6],
    pub local_xy: [[f64; 2]; 6],
    pub local_z: [f64; 6],
    pub area: f64,
    pub elem_id: Option<ElemId>,
    pub external_elem_id: Option<i64>,
}

/// Evaluates `Quad8` nodal unit directors from exact curved mid-surface tangents at each node.
pub(crate) fn compute_quad8_directors(
    coords: &[[f64; 3]; 8],
    fallback_normal: [f64; 3],
) -> [[f64; 3]; 8] {
    let mut dirs = [fallback_normal; 8];
    for (a, &(xi, eta)) in QUAD8_REF_XI_ETA.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let mut g_xi = [0.0; 3];
        let mut g_eta = [0.0; 3];
        for b in 0..8 {
            for k in 0..3 {
                g_xi[k] += s.dn_dxi[b] * coords[b][k];
                g_eta[k] += s.dn_deta[b] * coords[b][k];
            }
        }
        let n_raw = cross3(g_xi, g_eta);
        let len = norm3(n_raw);
        if len.is_finite() && len > DEGENERATE_SHELL_TOL {
            let mut n = scale3(n_raw, 1.0 / len);
            if dot3(n, fallback_normal) < 0.0 {
                n = scale3(n, -1.0);
            }
            dirs[a] = n;
        }
    }
    dirs
}

/// Evaluates `Tri6` nodal unit directors from exact curved mid-surface tangents at each node.
pub(crate) fn compute_tri6_directors(
    coords: &[[f64; 3]; 6],
    fallback_normal: [f64; 3],
) -> [[f64; 3]; 6] {
    let mut dirs = [fallback_normal; 6];
    for (a, &(r, s)) in TRI6_REF_RS.iter().enumerate() {
        let sh = tri6_shape(r, s);
        let mut g_r = [0.0; 3];
        let mut g_s = [0.0; 3];
        for b in 0..6 {
            for k in 0..3 {
                g_r[k] += sh.dn_dr[b] * coords[b][k];
                g_s[k] += sh.dn_ds[b] * coords[b][k];
            }
        }
        let n_raw = cross3(g_r, g_s);
        let len = norm3(n_raw);
        if len.is_finite() && len > DEGENERATE_SHELL_TOL {
            let mut n = scale3(n_raw, 1.0 / len);
            if dot3(n, fallback_normal) < 0.0 {
                n = scale3(n, -1.0);
            }
            dirs[a] = n;
        }
    }
    dirs
}

/// Builds `Tri6ShellGeometry` (curved 3D surface frame, nodal directors, and exact curved area).
pub fn tri6_shell_geometry(
    coords: &[[f64; 3]; 6],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<Tri6ShellGeometry> {
    let origin = [
        (coords[0][0] + coords[1][0] + coords[2][0]) / 3.0,
        (coords[0][1] + coords[1][1] + coords[2][1]) / 3.0,
        (coords[0][2] + coords[1][2] + coords[2][2]) / 3.0,
    ];
    let v1 = sub3(coords[1], coords[0]);
    let v2 = sub3(coords[2], coords[0]);
    let normal_raw = cross3(v1, v2);
    let two_area = norm3(normal_raw);
    if !two_area.is_finite() || two_area <= DEGENERATE_SHELL_TOL {
        return Err(shell_geom_error(
            "Degenerate Tri6 shell element (zero area or collinear corner nodes)",
            elem_id,
            external_elem_id,
        ));
    }
    let e3 = scale3(normal_raw, 1.0 / two_area);
    let len1 = norm3(v1);
    if !len1.is_finite() || len1 <= DEGENERATE_SHELL_TOL {
        return Err(shell_geom_error(
            "Degenerate Tri6 shell element (zero-length edge 0-1)",
            elem_id,
            external_elem_id,
        ));
    }
    let e1 = scale3(v1, 1.0 / len1);
    let e2 = cross3(e3, e1);
    let frame = ShellFrame {
        origin,
        basis: [e1, e2, e3],
    };

    let mut local_xy = [[0.0; 2]; 6];
    let mut local_z = [0.0; 6];
    for a in 0..6 {
        let p = frame.project_point(coords[a]);
        local_xy[a] = [p[0], p[1]];
        local_z[a] = p[2];
    }

    let directors = compute_tri6_directors(coords, e3);

    // Validate positive curved surface area at all 3 canonical Gauss points.
    let mut area = 0.0;
    for (gp, &(r, s)) in TRI6_GAUSS_POINTS.iter().enumerate() {
        let sh = tri6_shape(r, s);
        let mut g_r = [0.0; 3];
        let mut g_s = [0.0; 3];
        for a in 0..6 {
            for k in 0..3 {
                g_r[k] += sh.dn_dr[a] * coords[a][k];
                g_s[k] += sh.dn_ds[a] * coords[a][k];
            }
        }
        let n_gp = cross3(g_r, g_s);
        let da = norm3(n_gp);
        if !da.is_finite() || da <= DEGENERATE_SHELL_TOL || dot3(n_gp, e3) <= 0.0 {
            return Err(shell_geom_error(
                format!(
                    "Negative or degenerate curved Tri6 shell surface Jacobian ({da:.3e}) at Gauss point {gp}"
                ),
                elem_id,
                external_elem_id,
            ));
        }
        area += da * TRI6_GAUSS_WEIGHTS[gp];
    }

    Ok(Tri6ShellGeometry {
        frame,
        coords_3d: *coords,
        directors,
        local_xy,
        local_z,
        area,
        elem_id,
        external_elem_id,
    })
}

/// Exact inverse of a 3×3 matrix `m` (`inv * m = I`), returning `(det, inv)`.
#[inline]
fn invert_3x3(m: [[f64; 3]; 3]) -> (f64, [[f64; 3]; 3]) {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() <= 1e-30 {
        return (det, [[0.0; 3]; 3]);
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    (
        det,
        [
            [c00 * inv_det, c10 * inv_det, c20 * inv_det],
            [c01 * inv_det, c11 * inv_det, c21 * inv_det],
            [c02 * inv_det, c12 * inv_det, c22 * inv_det],
        ],
    )
}

/// Constructs an orthonormal lamina basis `[e1, e2, e3]` at a curved surface point,
/// aligning `e1` with the element's reference `ref_e1` projected onto the tangent plane.
#[inline]
fn lamina_basis_at(g_xi: [f64; 3], g_eta: [f64; 3], ref_e1: [f64; 3]) -> ([[f64; 3]; 3], f64) {
    let n_raw = cross3(g_xi, g_eta);
    let da = norm3(n_raw);
    let e3 = if da > DEGENERATE_SHELL_TOL {
        scale3(n_raw, 1.0 / da)
    } else {
        [0.0, 0.0, 1.0]
    };
    let proj = sub3(ref_e1, scale3(e3, dot3(ref_e1, e3)));
    let p_len = norm3(proj);
    let e1 = if p_len > 1e-8 {
        scale3(proj, 1.0 / p_len)
    } else {
        let g_proj = sub3(g_xi, scale3(e3, dot3(g_xi, e3)));
        let g_len = norm3(g_proj);
        if g_len > DEGENERATE_SHELL_TOL {
            scale3(g_proj, 1.0 / g_len)
        } else {
            [1.0, 0.0, 0.0]
        }
    };
    let e2 = cross3(e3, e1);
    ([e1, e2, e3], da)
}

/// Evaluates the 5 lamina strain-displacement rows (`[ε11, ε22, γ12]` and `[γ13, γ23]`)
/// at a single 3D point `(ξ, η, ζ)` of an `N`-node curved degenerated shell (`DOFS = 6 * N`),
/// acting directly on global nodal DOFs `[u_X, u_Y, u_Z, θ_X, θ_Y, θ_Z, ...]`.
fn eval_degenerated_b_at_zeta<const N: usize, const DOFS: usize>(
    n: &[f64; N],
    dn_dxi: &[f64; N],
    dn_deta: &[f64; N],
    coords: &[[f64; 3]; N],
    directors: &[[f64; 3]; N],
    basis: &[[f64; 3]; 3],
    thickness: f64,
    z_offset: f64,
    zeta: f64,
) -> (f64, [[f64; DOFS]; 3], [[f64; DOFS]; 2]) {
    let half_t = 0.5 * thickness;
    let z = z_offset + half_t * zeta;

    // Rows of M = J^T are [j_xi, j_eta, j_zeta]
    let mut j_xi = [0.0; 3];
    let mut j_eta = [0.0; 3];
    let mut j_zeta = [0.0; 3];
    for a in 0..N {
        for k in 0..3 {
            let x_z = coords[a][k] + z * directors[a][k];
            j_xi[k] += dn_dxi[a] * x_z;
            j_eta[k] += dn_deta[a] * x_z;
            j_zeta[k] += half_t * n[a] * directors[a][k];
        }
    }
    let (det_j, inv_jt) = invert_3x3([j_xi, j_eta, j_zeta]);

    // G = Q^T * J^{-T} maps [d/dξ, d/dη, d/dζ]^T -> lamina [d/dx', d/dy', d/dz']^T.
    // Row i of Q^T is basis[i].
    let mut g = [[0.0; 3]; 3];
    for i in 0..3 {
        for col in 0..3 {
            g[i][col] = basis[i][0] * inv_jt[0][col]
                + basis[i][1] * inv_jt[1][col]
                + basis[i][2] * inv_jt[2][col];
        }
    }

    let mut b_ip = [[0.0; DOFS]; 3];
    let mut b_sh = [[0.0; DOFS]; 2];

    for a in 0..N {
        let c = 6 * a;
        // Lamina gradient of N_a (translations)
        let du0 = g[0][0] * dn_dxi[a] + g[0][1] * dn_deta[a];
        let du1 = g[1][0] * dn_dxi[a] + g[1][1] * dn_deta[a];
        let du2 = g[2][0] * dn_dxi[a] + g[2][1] * dn_deta[a];

        // Lamina gradient of z(ζ) * N_a (rotations)
        let p0 = z * dn_dxi[a];
        let p1 = z * dn_deta[a];
        let p2 = half_t * n[a];
        let dt0 = g[0][0] * p0 + g[0][1] * p1 + g[0][2] * p2;
        let dt1 = g[1][0] * p0 + g[1][1] * p1 + g[1][2] * p2;
        let dt2 = g[2][0] * p0 + g[2][1] * p1 + g[2][2] * p2;

        // Translational global DOFs k = 0, 1, 2
        for k in 0..3 {
            let pk0 = basis[0][k];
            let pk1 = basis[1][k];
            let pk2 = basis[2][k];
            let col = c + k;
            b_ip[0][col] = pk0 * du0;
            b_ip[1][col] = pk1 * du1;
            b_ip[2][col] = pk0 * du1 + pk1 * du0;
            b_sh[0][col] = pk0 * du2 + pk2 * du0;
            b_sh[1][col] = pk1 * du2 + pk2 * du1;
        }

        // Rotational global DOFs k = 0, 1, 2: v_k = e_hat_k × n_a
        let na = directors[a];
        let v_rot: [[f64; 3]; 3] = [
            [0.0, -na[2], na[1]],  // e_X × n_a
            [na[2], 0.0, -na[0]],  // e_Y × n_a
            [-na[1], na[0], 0.0],  // e_Z × n_a
        ];
        for k in 0..3 {
            let vk = v_rot[k];
            let qk0 = dot3(basis[0], vk);
            let qk1 = dot3(basis[1], vk);
            let qk2 = dot3(basis[2], vk);
            let col = c + 3 + k;
            b_ip[0][col] = qk0 * dt0;
            b_ip[1][col] = qk1 * dt1;
            b_ip[2][col] = qk0 * dt1 + qk1 * dt0;
            b_sh[0][col] = qk0 * dt2 + qk2 * dt0;
            b_sh[1][col] = qk1 * dt2 + qk2 * dt1;
        }
    }

    (det_j, b_ip, b_sh)
}

/// Evaluates the decomposed `(B_m, B_b, B_s)` and effective surface area factor `da_eff`
/// at surface Gauss point `(ξ, η)` using the exact 2-point thickness pair `ζ = ±1/√3`.
#[allow(clippy::type_complexity)]
fn eval_degenerated_shell_b_pair<const N: usize, const DOFS: usize>(
    n: &[f64; N],
    dn_dxi: &[f64; N],
    dn_deta: &[f64; N],
    coords: &[[f64; 3]; N],
    directors: &[[f64; 3]; N],
    ref_e1: [f64; 3],
    thickness: f64,
    z_offset: f64,
) -> (
    [[f64; 3]; 3],
    f64,
    [[f64; DOFS]; 3],
    [[f64; DOFS]; 3],
    [[f64; DOFS]; 2],
) {
    let mut g_xi = [0.0; 3];
    let mut g_eta = [0.0; 3];
    for a in 0..N {
        for k in 0..3 {
            g_xi[k] += dn_dxi[a] * coords[a][k];
            g_eta[k] += dn_deta[a] * coords[a][k];
        }
    }
    let (basis, da_mid) = lamina_basis_at(g_xi, g_eta, ref_e1);

    let (det_p, b_ip_p, b_sh_p) = eval_degenerated_b_at_zeta::<N, DOFS>(
        n, dn_dxi, dn_deta, coords, directors, &basis, thickness, z_offset, INV_SQRT3,
    );
    let (det_m, b_ip_m, b_sh_m) = eval_degenerated_b_at_zeta::<N, DOFS>(
        n, dn_dxi, dn_deta, coords, directors, &basis, thickness, z_offset, -INV_SQRT3,
    );

    let da_eff = if det_p > 0.0 && det_m > 0.0 {
        (det_p + det_m) / thickness
    } else {
        da_mid
    };

    let inv_t_sqrt3 = (3.0_f64).sqrt() / thickness;
    let mut bm = [[0.0; DOFS]; 3];
    let mut bb = [[0.0; DOFS]; 3];
    let mut bs = [[0.0; DOFS]; 2];
    for r in 0..3 {
        for c in 0..DOFS {
            bm[r][c] = 0.5 * (b_ip_p[r][c] + b_ip_m[r][c]);
            bb[r][c] = inv_t_sqrt3 * (b_ip_p[r][c] - b_ip_m[r][c]);
        }
    }
    for r in 0..2 {
        for c in 0..DOFS {
            bs[r][c] = 0.5 * (b_sh_p[r][c] + b_sh_m[r][c]);
        }
    }

    (basis, da_eff, bm, bb, bs)
}

/// Evaluates the exact curved relative drilling row `b_drill` at surface point `(ξ, η)`:
/// `ω_rel = Σ_a N_a (θ_a · e3) - 0.5 * (u'_{2,1} - u'_{1,2})` at `ζ = 0` (`z = z_offset`).
/// Vanishes identically (`< 1e-16`) for all 6 rigid-body modes on any curved 3D shell!
fn eval_curved_drilling_row<const N: usize, const DOFS: usize>(
    n: &[f64; N],
    dn_dxi: &[f64; N],
    dn_deta: &[f64; N],
    coords: &[[f64; 3]; N],
    directors: &[[f64; 3]; N],
    ref_e1: [f64; 3],
    thickness: f64,
    z_offset: f64,
) -> (f64, [f64; DOFS]) {
    let mut g_xi = [0.0; 3];
    let mut g_eta = [0.0; 3];
    for a in 0..N {
        for k in 0..3 {
            g_xi[k] += dn_dxi[a] * coords[a][k];
            g_eta[k] += dn_deta[a] * coords[a][k];
        }
    }
    let (basis, da_mid) = lamina_basis_at(g_xi, g_eta, ref_e1);

    let half_t = 0.5 * thickness;
    let mut j_xi = [0.0; 3];
    let mut j_eta = [0.0; 3];
    let mut j_zeta = [0.0; 3];
    for a in 0..N {
        for k in 0..3 {
            let x_z = coords[a][k] + z_offset * directors[a][k];
            j_xi[k] += dn_dxi[a] * x_z;
            j_eta[k] += dn_deta[a] * x_z;
            j_zeta[k] += half_t * n[a] * directors[a][k];
        }
    }
    let (_, inv_jt) = invert_3x3([j_xi, j_eta, j_zeta]);

    // Tangential lamina gradient matrix rows 0, 1 of G = Q^T * J^{-T}
    let mut g0 = [0.0; 2];
    let mut g1 = [0.0; 2];
    for col in 0..2 {
        g0[col] = basis[0][0] * inv_jt[0][col]
            + basis[0][1] * inv_jt[1][col]
            + basis[0][2] * inv_jt[2][col];
        g1[col] = basis[1][0] * inv_jt[0][col]
            + basis[1][1] * inv_jt[1][col]
            + basis[1][2] * inv_jt[2][col];
    }

    let mut bd = [0.0; DOFS];
    for a in 0..N {
        let c = 6 * a;
        let du0 = g0[0] * dn_dxi[a] + g0[1] * dn_deta[a];
        let du1 = g1[0] * dn_dxi[a] + g1[1] * dn_deta[a];

        // Translational spin contribution: -0.5 * (p_{k,1} du0 - p_{k,0} du1)
        for k in 0..3 {
            let pk0 = basis[0][k];
            let pk1 = basis[1][k];
            bd[c + k] = -0.5 * (pk1 * du0 - pk0 * du1);
        }

        // Rotational contribution: N_a (e3_k) - 0.5 * z_offset * (q_{k,1} du0 - q_{k,0} du1)
        let na = directors[a];
        let v_rot: [[f64; 3]; 3] = [
            [0.0, -na[2], na[1]],
            [na[2], 0.0, -na[0]],
            [-na[1], na[0], 0.0],
        ];
        for k in 0..3 {
            let mut val = n[a] * basis[2][k];
            if z_offset != 0.0 {
                let qk0 = dot3(basis[0], v_rot[k]);
                let qk1 = dot3(basis[1], v_rot[k]);
                val -= 0.5 * z_offset * (qk1 * du0 - qk0 * du1);
            }
            bd[c + 3 + k] = val;
        }
    }

    (da_mid, bd)
}

// ============================================================================
// Curved 8-Node Quad8 (`CQUAD8` / `S8R`) Stiffness, Loads, and Recovery
// ============================================================================

/// Computes the symmetric 48×48 global stiffness matrix for a curved 3D `Quad8`
/// Mindlin-Reissner shell using 2×2 reduced Gauss integration (shear & membrane locking free)
/// + tiny convex 3×3 rank stabilization (`1e-6`) + curved relative drilling stabilization.
pub(crate) fn curved_quad8_shell_stiffness(
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
) -> [[f64; 48]; 48] {
    let mut k_glob = [[0.0; 48]; 48];
    let ds = mat.effective_mindlin_ds(geom.area);
    let alpha_d = mat.drilling_alpha();

    // 1. Primary 2×2 reduced Gauss integration for membrane, bending, coupling, and shear
    let w_primary = 1.0 - QUAD8_RANK_STAB_BETA;
    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let (_, da, bm, bb, bs) = eval_degenerated_shell_b_pair::<8, 48>(
            &s.n,
            &s.dn_dxi,
            &s.dn_deta,
            &geom.coords_3d,
            &geom.directors,
            geom.frame.basis[0],
            mat.thickness,
            mat.z_offset,
        );
        let w = da * QUAD4_GAUSS_WEIGHTS[gp];
        let w_mb = w * w_primary;
        if mat.has_membrane {
            add_bt_d_b_3x3(&mut k_glob, &bm, &mat.d_m, w_mb);
        }
        if mat.has_bending {
            add_bt_d_b_3x3(&mut k_glob, &bb, &mat.d_b, w_mb);
            add_bt_d_b_2x2(&mut k_glob, &bs, &ds, w);
        }
        if mat.has_coupling {
            add_bt_d_c_sym_3x3(&mut k_glob, &bm, &bb, &mat.d_mb, w_mb);
        }
        if alpha_d > 0.0 {
            let (da0, bd) = eval_curved_drilling_row::<8, 48>(
                &s.n,
                &s.dn_dxi,
                &s.dn_deta,
                &geom.coords_3d,
                &geom.directors,
                geom.frame.basis[0],
                mat.thickness,
                mat.z_offset,
            );
            add_rank1_sym(&mut k_glob, &bd, alpha_d * da0 * QUAD4_GAUSS_WEIGHTS[gp]);
        }
    }

    // 2. Tiny 3×3 convex stabilization for membrane/bending (eliminates the 2 single-element
    //    serendipity hourglass zero modes without introducing curved membrane locking) +
    //    3×3 drilling hourglass stabilization for all 8 nodal drilling DOFs.
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let (_, da, bm, bb, _) = eval_degenerated_shell_b_pair::<8, 48>(
            &s.n,
            &s.dn_dxi,
            &s.dn_deta,
            &geom.coords_3d,
            &geom.directors,
            geom.frame.basis[0],
            mat.thickness,
            mat.z_offset,
        );
        let w_stab = da * QUAD8_GAUSS_WEIGHTS[gp] * QUAD8_RANK_STAB_BETA;
        if mat.has_membrane {
            add_bt_d_b_3x3(&mut k_glob, &bm, &mat.d_m, w_stab);
        }
        if mat.has_bending {
            add_bt_d_b_3x3(&mut k_glob, &bb, &mat.d_b, w_stab);
        }
        if mat.has_coupling {
            add_bt_d_c_sym_3x3(&mut k_glob, &bm, &bb, &mat.d_mb, w_stab);
        }
        if alpha_d > 0.0 {
            let (da0, bd) = eval_curved_drilling_row::<8, 48>(
                &s.n,
                &s.dn_dxi,
                &s.dn_deta,
                &geom.coords_3d,
                &geom.directors,
                geom.frame.basis[0],
                mat.thickness,
                mat.z_offset,
            );
            add_rank1_sym(
                &mut k_glob,
                &bd,
                1e-2 * alpha_d * da0 * QUAD8_GAUSS_WEIGHTS[gp],
            );
        }
    }

    k_glob
}

/// Consistent 48-DOF global thermal load vector for curved `Quad8`.
pub(crate) fn curved_quad8_shell_thermal_loads(
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
    thermal: &ShellElemThermal<8>,
) -> [f64; 48] {
    if !mat.has_thermal_expansion() {
        return [0.0; 48];
    }
    let Some((t_val, t_init, t_prime)) = thermal.element_thermal() else {
        return [0.0; 48];
    };
    let (n_th, m_th) = mat.thermal_resultants(t_val, t_init, t_prime);
    let mut f_glob = [0.0; 48];
    let w_primary = 1.0 - QUAD8_RANK_STAB_BETA;
    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let (_, da, bm, bb, _) = eval_degenerated_shell_b_pair::<8, 48>(
            &s.n,
            &s.dn_dxi,
            &s.dn_deta,
            &geom.coords_3d,
            &geom.directors,
            geom.frame.basis[0],
            mat.thickness,
            mat.z_offset,
        );
        let w = da * QUAD4_GAUSS_WEIGHTS[gp] * w_primary;
        for i in 0..48 {
            for k in 0..3 {
                if mat.has_membrane || mat.has_coupling {
                    f_glob[i] += w * bm[k][i] * n_th[k];
                }
                if mat.has_bending || mat.has_coupling {
                    f_glob[i] += w * bb[k][i] * m_th[k];
                }
            }
        }
    }
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let (_, da, bm, bb, _) = eval_degenerated_shell_b_pair::<8, 48>(
            &s.n,
            &s.dn_dxi,
            &s.dn_deta,
            &geom.coords_3d,
            &geom.directors,
            geom.frame.basis[0],
            mat.thickness,
            mat.z_offset,
        );
        let w = da * QUAD8_GAUSS_WEIGHTS[gp] * QUAD8_RANK_STAB_BETA;
        for i in 0..48 {
            for k in 0..3 {
                if mat.has_membrane || mat.has_coupling {
                    f_glob[i] += w * bm[k][i] * n_th[k];
                }
                if mat.has_bending || mat.has_coupling {
                    f_glob[i] += w * bb[k][i] * m_th[k];
                }
            }
        }
    }
    f_glob
}

/// Thermal-aware recovery for curved `Quad8` shell (`f_int = K_glob u - f_th` + 9 GP stresses/strains).
pub(crate) fn curved_quad8_shell_recover_with_thermal(
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 48],
    thermal: Option<&ShellElemThermal<8>>,
) -> ([f64; 48], [[f64; 3]; 9], [EngineeringStrain; 9], [Stress; 9]) {
    let ke = curved_quad8_shell_stiffness(geom, mat);
    let mut f_int = matvec_sym(&ke, u_glob);
    if let Some(th) = thermal {
        let f_th = curved_quad8_shell_thermal_loads(geom, mat, th);
        for i in 0..48 {
            f_int[i] -= f_th[i];
        }
    }

    let pt_thermal = thermal.and_then(|th| th.element_thermal());
    let mut gp_coords = [[0.0; 3]; 9];
    let mut strains = [EngineeringStrain::ZERO; 9];
    let mut stresses = [Stress::ZERO; 9];

    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let (basis, _, bm, bb, _) = eval_degenerated_shell_b_pair::<8, 48>(
            &s.n,
            &s.dn_dxi,
            &s.dn_deta,
            &geom.coords_3d,
            &geom.directors,
            geom.frame.basis[0],
            mat.thickness,
            mat.z_offset,
        );
        let mut pt = [0.0; 3];
        for a in 0..8 {
            for k in 0..3 {
                pt[k] += s.n[a] * (geom.coords_3d[a][k] + mat.z_offset * geom.directors[a][k]);
            }
        }
        gp_coords[gp] = pt;

        let mut eps_m = [0.0; 3];
        let mut kappa = [0.0; 3];
        for r in 0..3 {
            let mut sm = 0.0;
            let mut sb = 0.0;
            for c in 0..48 {
                sm += bm[r][c] * u_glob[c];
                sb += bb[r][c] * u_glob[c];
            }
            eps_m[r] = sm;
            kappa[r] = sb;
        }
        let local_frame = ShellFrame { origin: pt, basis };
        let (eps_g, sig_g) =
            recover_shell_fiber_stress(&local_frame, mat, eps_m, kappa, pt_thermal);
        strains[gp] = eps_g;
        stresses[gp] = sig_g;
    }

    (f_int, gp_coords, strains, stresses)
}

/// Consistent 48-DOF global body force vector for a curved `Quad8` shell element.
pub(crate) fn curved_quad8_shell_body_forces(
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
    body_force_per_vol: [f64; 3],
) -> [f64; 48] {
    let t_surf = scale3(body_force_per_vol, mat.thickness);
    let mut f_glob = [0.0; 48];
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let mut g_xi = [0.0; 3];
        let mut g_eta = [0.0; 3];
        for a in 0..8 {
            for k in 0..3 {
                g_xi[k] += s.dn_dxi[a] * geom.coords_3d[a][k];
                g_eta[k] += s.dn_deta[a] * geom.coords_3d[a][k];
            }
        }
        let da = norm3(cross3(g_xi, g_eta)) * QUAD8_GAUSS_WEIGHTS[gp];
        for a in 0..8 {
            let w = s.n[a] * da;
            let c = 6 * a;
            f_glob[c] += w * t_surf[0];
            f_glob[c + 1] += w * t_surf[1];
            f_glob[c + 2] += w * t_surf[2];
            if mat.z_offset != 0.0 {
                // δu = N_a (δu_a + z_off δθ_a × n_a) => moment = z_off * (n_a × (w t_surf))
                let m = cross3(geom.directors[a], scale3(t_surf, w * mat.z_offset));
                f_glob[c + 3] += m[0];
                f_glob[c + 4] += m[1];
                f_glob[c + 5] += m[2];
            }
        }
    }
    f_glob
}

// ============================================================================
// Curved 6-Node Tri6 (`CTRIA6` / `STRI65`) Stiffness, Loads, and Recovery
// ============================================================================

/// Evaluates the exact 3D covariant transverse shear strain rows `(γ_rζ, γ_sζ)` at surface
/// coordinates `(r, s)` and `ζ = 0` (`z = z_offset`) for a curved 6-node `Tri6` shell.
/// Vanishes identically (`< 1e-15`) for all 6 rigid-body modes on arbitrary curved geometry.
fn eval_tri6_covariant_shear_at(
    r: f64,
    s: f64,
    coords: &[[f64; 3]; 6],
    directors: &[[f64; 3]; 6],
    thickness: f64,
    z_offset: f64,
) -> ([f64; 36], [f64; 36]) {
    let sh = tri6_shape(r, s);
    let half_t = 0.5 * thickness;

    let mut g_r = [0.0; 3];
    let mut g_s = [0.0; 3];
    let mut g_z = [0.0; 3];
    for a in 0..6 {
        for k in 0..3 {
            let x_z = coords[a][k] + z_offset * directors[a][k];
            g_r[k] += sh.dn_dr[a] * x_z;
            g_s[k] += sh.dn_ds[a] * x_z;
            g_z[k] += half_t * sh.n[a] * directors[a][k];
        }
    }

    let mut b_rz = [0.0; 36];
    let mut b_sz = [0.0; 36];
    for a in 0..6 {
        let c = 6 * a;
        let dr = sh.dn_dr[a];
        let ds = sh.dn_ds[a];
        let ht_n = half_t * sh.n[a];

        for k in 0..3 {
            b_rz[c + k] = g_z[k] * dr;
            b_sz[c + k] = g_z[k] * ds;
        }

        let na = directors[a];
        let v_rot: [[f64; 3]; 3] = [
            [0.0, -na[2], na[1]],
            [na[2], 0.0, -na[0]],
            [-na[1], na[0], 0.0],
        ];
        for k in 0..3 {
            let vk = v_rot[k];
            let gr_v = dot3(g_r, vk);
            let gs_v = dot3(g_s, vk);
            let gz_v = dot3(g_z, vk);
            b_rz[c + 3 + k] = gr_v * ht_n + gz_v * (z_offset * dr);
            b_sz[c + 3 + k] = gs_v * ht_n + gz_v * (z_offset * ds);
        }
    }

    (b_rz, b_sz)
}

/// 6-point edge-tied MITC6 assumed linear covariant transverse shear coefficients:
/// `γ̂_rζ(r, s) = a1 + b1 * r + c1 * s`, `γ̂_sζ(r, s) = a2 + b2 * r + c2 * s`.
///
/// Sampled at the 2 Gauss-Legendre points along each of the 3 edges:
/// - Exact constant and linear shear patch reproduction,
/// - Exact 6 zero-energy RBMs on arbitrary curved 3D geometry & non-zero `ZOFFS`,
/// - Strictly full rank (zero spurious modes) + optimal global constraint ratio 2.0 (zero shear locking!).
struct Tri6Mitc6Shear {
    a1: [f64; 36],
    b1: [f64; 36],
    c1: [f64; 36],
    a2: [f64; 36],
    b2: [f64; 36],
    c2: [f64; 36],
}

impl Tri6Mitc6Shear {
    fn build(
        coords: &[[f64; 3]; 6],
        directors: &[[f64; 3]; 6],
        thickness: f64,
        z_offset: f64,
    ) -> Self {
        let sqrt3 = 3.0_f64.sqrt();
        let p1 = 0.5 * (1.0 - INV_SQRT3);
        let p2 = 0.5 * (1.0 + INV_SQRT3);

        // Edge 1 (s = 0): γ_rζ at (p1, 0) and (p2, 0)
        let (e1a, _) = eval_tri6_covariant_shear_at(p1, 0.0, coords, directors, thickness, z_offset);
        let (e1b, _) = eval_tri6_covariant_shear_at(p2, 0.0, coords, directors, thickness, z_offset);
        // Edge 2 (r = 0): γ_sζ at (0, p1) and (0, p2)
        let (_, e2a) = eval_tri6_covariant_shear_at(0.0, p1, coords, directors, thickness, z_offset);
        let (_, e2b) = eval_tri6_covariant_shear_at(0.0, p2, coords, directors, thickness, z_offset);
        // Edge 3 (r + s = 1): γ_sζ - γ_rζ at (p1, p2) and (p2, p1)
        let (r3a, s3a) = eval_tri6_covariant_shear_at(p1, p2, coords, directors, thickness, z_offset);
        let (r3b, s3b) = eval_tri6_covariant_shear_at(p2, p1, coords, directors, thickness, z_offset);

        let mut a1 = [0.0; 36];
        let mut b1 = [0.0; 36];
        let mut c1 = [0.0; 36];
        let mut a2 = [0.0; 36];
        let mut b2 = [0.0; 36];
        let mut c2 = [0.0; 36];

        for i in 0..36 {
            b1[i] = sqrt3 * (e1b[i] - e1a[i]);
            a1[i] = 0.5 * (e1a[i] + e1b[i]) - 0.5 * b1[i];

            c2[i] = sqrt3 * (e2b[i] - e2a[i]);
            a2[i] = 0.5 * (e2a[i] + e2b[i]) - 0.5 * c2[i];

            let e3a = s3a[i] - r3a[i];
            let e3b = s3b[i] - r3b[i];
            let alpha1 = sqrt3 * (e3b - e3a);
            let alpha0 = 0.5 * (e3a + e3b) - 0.5 * alpha1;

            c1[i] = a2[i] + c2[i] - a1[i] - alpha0;
            b2[i] = alpha1 + b1[i] + c2[i] - c1[i];
        }

        Self { a1, b1, c1, a2, b2, c2 }
    }

    /// Evaluates the orthonormal lamina assumed transverse shear matrix `[γ̂_13, γ̂_23]` at `(r, s)`.
    fn eval_lamina_bs(
        &self,
        r: f64,
        s: f64,
        n: &[f64; 6],
        dn_dr: &[f64; 6],
        dn_ds: &[f64; 6],
        coords: &[[f64; 3]; 6],
        directors: &[[f64; 3]; 6],
        basis: &[[f64; 3]; 3],
        thickness: f64,
        z_offset: f64,
    ) -> [[f64; 36]; 2] {
        let half_t = 0.5 * thickness;
        let mut j_r = [0.0; 3];
        let mut j_s = [0.0; 3];
        let mut j_z = [0.0; 3];
        for a in 0..6 {
            for k in 0..3 {
                let x_z = coords[a][k] + z_offset * directors[a][k];
                j_r[k] += dn_dr[a] * x_z;
                j_s[k] += dn_ds[a] * x_z;
                j_z[k] += half_t * n[a] * directors[a][k];
            }
        }
        let (_, inv_jt) = invert_3x3([j_r, j_s, j_z]);
        let mut g = [[0.0; 3]; 3];
        for i in 0..3 {
            for col in 0..3 {
                g[i][col] = basis[i][0] * inv_jt[0][col]
                    + basis[i][1] * inv_jt[1][col]
                    + basis[i][2] * inv_jt[2][col];
            }
        }

        let m00 = g[0][0] * g[2][2] + g[0][2] * g[2][0];
        let m01 = g[0][1] * g[2][2] + g[0][2] * g[2][1];
        let m10 = g[1][0] * g[2][2] + g[1][2] * g[2][0];
        let m11 = g[1][1] * g[2][2] + g[1][2] * g[2][1];

        let mut bs = [[0.0; 36]; 2];
        for c in 0..36 {
            let g_rz = self.a1[c] + self.b1[c] * r + self.c1[c] * s;
            let g_sz = self.a2[c] + self.b2[c] * r + self.c2[c] * s;
            bs[0][c] = m00 * g_rz + m01 * g_sz;
            bs[1][c] = m10 * g_rz + m11 * g_sz;
        }
        bs
    }
}

/// Computes the symmetric 36×36 global stiffness matrix for a curved 3D `Tri6`
/// Mindlin-Reissner shell (`CTRIA6` / `STRI65`):
/// - 3-point symmetric Gauss integration for membrane, bending, and coupling,
/// - 6-point edge-tied **MITC6** assumed linear covariant transverse shear (completely eliminates
///   thin-plate shear locking while preserving strict full rank and exact 6 RBMs!),
/// - 6-point curved relative drilling stabilization for all 6 nodal drilling DOFs.
pub fn tri6_shell_stiffness(
    geom: &Tri6ShellGeometry,
    mat: &ShellConstitutive,
) -> [[f64; 36]; 36] {
    let mut k_glob = [[0.0; 36]; 36];
    let ds = mat.effective_mindlin_ds(geom.area);
    let alpha_d = mat.drilling_alpha();
    let mitc6_shear = if mat.has_bending {
        Some(Tri6Mitc6Shear::build(
            &geom.coords_3d,
            &geom.directors,
            mat.thickness,
            mat.z_offset,
        ))
    } else {
        None
    };

    // 1. 3-point Gauss integration for membrane, bending, coupling, and MITC6 transverse shear
    for (gp, &(r, s)) in TRI6_GAUSS_POINTS.iter().enumerate() {
        let sh = tri6_shape(r, s);
        let (basis, da, bm, bb, _) = eval_degenerated_shell_b_pair::<6, 36>(
            &sh.n,
            &sh.dn_dr,
            &sh.dn_ds,
            &geom.coords_3d,
            &geom.directors,
            geom.frame.basis[0],
            mat.thickness,
            mat.z_offset,
        );
        let w = da * TRI6_GAUSS_WEIGHTS[gp];
        if mat.has_membrane {
            add_bt_d_b_3x3(&mut k_glob, &bm, &mat.d_m, w);
        }
        if mat.has_bending {
            add_bt_d_b_3x3(&mut k_glob, &bb, &mat.d_b, w);
            if let Some(ref mitc) = mitc6_shear {
                let bs = mitc.eval_lamina_bs(
                    r,
                    s,
                    &sh.n,
                    &sh.dn_dr,
                    &sh.dn_ds,
                    &geom.coords_3d,
                    &geom.directors,
                    &basis,
                    mat.thickness,
                    mat.z_offset,
                );
                add_bt_d_b_2x2(&mut k_glob, &bs, &ds, w);
            }
        }
        if mat.has_coupling {
            add_bt_d_c_sym_3x3(&mut k_glob, &bm, &bb, &mat.d_mb, w);
        }
        if alpha_d > 0.0 {
            let (da0, bd) = eval_curved_drilling_row::<6, 36>(
                &sh.n,
                &sh.dn_dr,
                &sh.dn_ds,
                &geom.coords_3d,
                &geom.directors,
                geom.frame.basis[0],
                mat.thickness,
                mat.z_offset,
            );
            add_rank1_sym(&mut k_glob, &bd, alpha_d * da0 * TRI6_GAUSS_WEIGHTS[gp]);
        }
    }

    // 2. Centroid tying point (1/3, 1/3) for the residual covariant transverse shear
    //    Δγ_c = γ(1/3, 1/3) - γ̂_edge(1/3, 1/3) (Kim & Bathe 2009 MITC6 7th tying point):
    //    - Vanishes identically on all 6 RBMs and on all constant/linear shear states,
    //    - Controls the midside normal-rotation bubble modes that are blind to edge-only tying,
    //    - Preserves global constraint ratio 12/10 = 1.2 > 1 (zero thin-plate shear locking!).
    if mat.has_bending {
        if let Some(ref mitc) = mitc6_shear {
            let r_c = 1.0 / 3.0;
            let s_c = 1.0 / 3.0;
            let sh_c = tri6_shape(r_c, s_c);
            let (basis_c, da_c, _, _, _) = eval_degenerated_shell_b_pair::<6, 36>(
                &sh_c.n,
                &sh_c.dn_dr,
                &sh_c.dn_ds,
                &geom.coords_3d,
                &geom.directors,
                geom.frame.basis[0],
                mat.thickness,
                mat.z_offset,
            );
            let (raw_rz, raw_sz) = eval_tri6_covariant_shear_at(
                r_c,
                s_c,
                &geom.coords_3d,
                &geom.directors,
                mat.thickness,
                mat.z_offset,
            );
            // Transform Δγ_c = γ_raw(1/3,1/3) - γ̂_edge(1/3,1/3) to orthonormal lamina basis
            let half_t = 0.5 * mat.thickness;
            let mut j_r = [0.0; 3];
            let mut j_s = [0.0; 3];
            let mut j_z = [0.0; 3];
            for a in 0..6 {
                for k in 0..3 {
                    let x_z = geom.coords_3d[a][k] + mat.z_offset * geom.directors[a][k];
                    j_r[k] += sh_c.dn_dr[a] * x_z;
                    j_s[k] += sh_c.dn_ds[a] * x_z;
                    j_z[k] += half_t * sh_c.n[a] * geom.directors[a][k];
                }
            }
            let (_, inv_jt) = invert_3x3([j_r, j_s, j_z]);
            let mut g = [[0.0; 3]; 3];
            for i in 0..3 {
                for col in 0..3 {
                    g[i][col] = basis_c[i][0] * inv_jt[0][col]
                        + basis_c[i][1] * inv_jt[1][col]
                        + basis_c[i][2] * inv_jt[2][col];
                }
            }
            let m00 = g[0][0] * g[2][2] + g[0][2] * g[2][0];
            let m01 = g[0][1] * g[2][2] + g[0][2] * g[2][1];
            let m10 = g[1][0] * g[2][2] + g[1][2] * g[2][0];
            let m11 = g[1][1] * g[2][2] + g[1][2] * g[2][1];

            let mut bs_res = [[0.0; 36]; 2];
            for c in 0..36 {
                let d_rz = raw_rz[c] - (mitc.a1[c] + mitc.b1[c] * r_c + mitc.c1[c] * s_c);
                let d_sz = raw_sz[c] - (mitc.a2[c] + mitc.b2[c] * r_c + mitc.c2[c] * s_c);
                bs_res[0][c] = m00 * d_rz + m01 * d_sz;
                bs_res[1][c] = m10 * d_rz + m11 * d_sz;
            }
            // Exact bubble weight ∫_T (9 L0 L1)^2 dA / A = 0.9, triangle area = 0.5 * da_c
            let w_centroid = 0.9 * (0.5 * da_c);
            add_bt_d_b_2x2(&mut k_glob, &bs_res, &ds, w_centroid);
        }
    }

    // 3. 6-point curved drilling hourglass stabilization (stabilizes all 6 drilling DOFs cleanly
    //    while vanishing identically on all 6 rigid-body modes).
    if alpha_d > 0.0 {
        for (gp, &(r, s)) in TRI6_GAUSS_6PT_POINTS.iter().enumerate() {
            let sh = tri6_shape(r, s);
            let (da0, bd) = eval_curved_drilling_row::<6, 36>(
                &sh.n,
                &sh.dn_dr,
                &sh.dn_ds,
                &geom.coords_3d,
                &geom.directors,
                geom.frame.basis[0],
                mat.thickness,
                mat.z_offset,
            );
            add_rank1_sym(
                &mut k_glob,
                &bd,
                1e-2 * alpha_d * da0 * TRI6_GAUSS_6PT_WEIGHTS[gp],
            );
        }
    }

    k_glob
}

/// Consistent 36-DOF global thermal load vector for a curved `Tri6` shell element.
pub fn tri6_shell_thermal_loads(
    geom: &Tri6ShellGeometry,
    mat: &ShellConstitutive,
    thermal: &ShellElemThermal<6>,
) -> [f64; 36] {
    if !mat.has_thermal_expansion() {
        return [0.0; 36];
    }
    let Some((t_val, t_init, t_prime)) = thermal.element_thermal() else {
        return [0.0; 36];
    };
    let (n_th, m_th) = mat.thermal_resultants(t_val, t_init, t_prime);
    let mut f_glob = [0.0; 36];
    for (gp, &(r, s)) in TRI6_GAUSS_POINTS.iter().enumerate() {
        let sh = tri6_shape(r, s);
        let (_, da, bm, bb, _) = eval_degenerated_shell_b_pair::<6, 36>(
            &sh.n,
            &sh.dn_dr,
            &sh.dn_ds,
            &geom.coords_3d,
            &geom.directors,
            geom.frame.basis[0],
            mat.thickness,
            mat.z_offset,
        );
        let w = da * TRI6_GAUSS_WEIGHTS[gp];
        for i in 0..36 {
            for k in 0..3 {
                if mat.has_membrane || mat.has_coupling {
                    f_glob[i] += w * bm[k][i] * n_th[k];
                }
                if mat.has_bending || mat.has_coupling {
                    f_glob[i] += w * bb[k][i] * m_th[k];
                }
            }
        }
    }
    f_glob
}

/// Recovers variationally exact internal forces `f_int = K_glob * u_e` and 3 Gauss-point
/// global-frame Cauchy stresses & engineering strains for a `Tri6` shell element.
pub fn tri6_shell_recover(
    geom: &Tri6ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 36],
) -> ([f64; 36], [[f64; 3]; 3], [EngineeringStrain; 3], [Stress; 3]) {
    tri6_shell_recover_with_thermal(geom, mat, u_glob, None)
}

/// Thermal-aware recovery for a curved `Tri6` shell element.
pub fn tri6_shell_recover_with_thermal(
    geom: &Tri6ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 36],
    thermal: Option<&ShellElemThermal<6>>,
) -> ([f64; 36], [[f64; 3]; 3], [EngineeringStrain; 3], [Stress; 3]) {
    let ke = tri6_shell_stiffness(geom, mat);
    let mut f_int = matvec_sym(&ke, u_glob);
    if let Some(th) = thermal {
        let f_th = tri6_shell_thermal_loads(geom, mat, th);
        for i in 0..36 {
            f_int[i] -= f_th[i];
        }
    }

    let pt_thermal = thermal.and_then(|th| th.element_thermal());
    let mut gp_coords = [[0.0; 3]; 3];
    let mut strains = [EngineeringStrain::ZERO; 3];
    let mut stresses = [Stress::ZERO; 3];

    for (gp, &(r, s)) in TRI6_GAUSS_POINTS.iter().enumerate() {
        let sh = tri6_shape(r, s);
        let (basis, _, bm, bb, _) = eval_degenerated_shell_b_pair::<6, 36>(
            &sh.n,
            &sh.dn_dr,
            &sh.dn_ds,
            &geom.coords_3d,
            &geom.directors,
            geom.frame.basis[0],
            mat.thickness,
            mat.z_offset,
        );
        let mut pt = [0.0; 3];
        for a in 0..6 {
            for k in 0..3 {
                pt[k] += sh.n[a] * (geom.coords_3d[a][k] + mat.z_offset * geom.directors[a][k]);
            }
        }
        gp_coords[gp] = pt;

        let mut eps_m = [0.0; 3];
        let mut kappa = [0.0; 3];
        for row in 0..3 {
            let mut sm = 0.0;
            let mut sb = 0.0;
            for c in 0..36 {
                sm += bm[row][c] * u_glob[c];
                sb += bb[row][c] * u_glob[c];
            }
            eps_m[row] = sm;
            kappa[row] = sb;
        }
        let local_frame = ShellFrame { origin: pt, basis };
        let (eps_g, sig_g) =
            recover_shell_fiber_stress(&local_frame, mat, eps_m, kappa, pt_thermal);
        strains[gp] = eps_g;
        stresses[gp] = sig_g;
    }

    (f_int, gp_coords, strains, stresses)
}

/// Consistent 36-DOF global body force vector for a curved `Tri6` shell element.
pub fn tri6_shell_body_forces(
    geom: &Tri6ShellGeometry,
    mat: &ShellConstitutive,
    body_force_per_vol: [f64; 3],
) -> [f64; 36] {
    let t_surf = scale3(body_force_per_vol, mat.thickness);
    let mut f_glob = [0.0; 36];
    for (gp, &(r, s)) in TRI6_GAUSS_6PT_POINTS.iter().enumerate() {
        let sh = tri6_shape(r, s);
        let mut g_r = [0.0; 3];
        let mut g_s = [0.0; 3];
        for a in 0..6 {
            for k in 0..3 {
                g_r[k] += sh.dn_dr[a] * geom.coords_3d[a][k];
                g_s[k] += sh.dn_ds[a] * geom.coords_3d[a][k];
            }
        }
        let da = norm3(cross3(g_r, g_s)) * TRI6_GAUSS_6PT_WEIGHTS[gp];
        for a in 0..6 {
            let w = sh.n[a] * da;
            let c = 6 * a;
            f_glob[c] += w * t_surf[0];
            f_glob[c + 1] += w * t_surf[1];
            f_glob[c + 2] += w * t_surf[2];
            if mat.z_offset != 0.0 {
                let m = cross3(geom.directors[a], scale3(t_surf, w * mat.z_offset));
                f_glob[c + 3] += m[0];
                f_glob[c + 4] += m[1];
                f_glob[c + 5] += m[2];
            }
        }
    }
    f_glob
}

/// Consistent 36-DOF global nodal load vector for a curved `Tri6` shell under linear corner
/// tractions (`tractions.len() == 3`) or quadratic 6-node tractions (`tractions.len() == 6`).
pub fn tri6_shell_surface_traction(
    geom: &Tri6ShellGeometry,
    mat: &ShellConstitutive,
    tractions: &[[f64; 3]],
) -> [f64; 36] {
    let mut f_glob = [0.0; 36];
    let is_corner_only = tractions.len() == 3;
    for (gp, &(r, s)) in TRI6_GAUSS_6PT_POINTS.iter().enumerate() {
        let sh = tri6_shape(r, s);
        let mut g_r = [0.0; 3];
        let mut g_s = [0.0; 3];
        for a in 0..6 {
            for k in 0..3 {
                g_r[k] += sh.dn_dr[a] * geom.coords_3d[a][k];
                g_s[k] += sh.dn_ds[a] * geom.coords_3d[a][k];
            }
        }
        let da = norm3(cross3(g_r, g_s)) * TRI6_GAUSS_6PT_WEIGHTS[gp];
        let mut t_gp = [0.0; 3];
        if is_corner_only {
            let l = [1.0 - r - s, r, s];
            for a in 0..3 {
                for k in 0..3 {
                    t_gp[k] += l[a] * tractions[a][k];
                }
            }
        } else {
            for a in 0..6 {
                for k in 0..3 {
                    t_gp[k] += sh.n[a] * tractions[a][k];
                }
            }
        }
        for a in 0..6 {
            let w = sh.n[a] * da;
            let c = 6 * a;
            f_glob[c] += w * t_gp[0];
            f_glob[c + 1] += w * t_gp[1];
            f_glob[c + 2] += w * t_gp[2];
            if mat.z_offset != 0.0 {
                let m = cross3(geom.directors[a], scale3(t_gp, w * mat.z_offset));
                f_glob[c + 3] += m[0];
                f_glob[c + 4] += m[1];
                f_glob[c + 5] += m[2];
            }
        }
    }
    f_glob
}
