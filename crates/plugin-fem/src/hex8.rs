//! 3D 8-node trilinear hexahedron (`Hex8`) kinematics, 2x2x2 Gauss-Legendre quadrature,
//! stiffness, internal force, body force, and 3D quadrilateral face traction/pressure integration.
//!
//! Node and outward face ordering follows canonical VTK `Hex8` order matching
//! `kits::variational::mesh::CellType::Hex8`:
//! - Bottom (`zeta = -1`): `0:(-1,-1,-1), 1:(+1,-1,-1), 2:(+1,+1,-1), 3:(-1,+1,-1)`
//! - Top (`zeta = +1`):    `4:(-1,-1,+1), 5:(+1,-1,+1), 6:(+1,+1,+1), 7:(-1,+1,+1)`
//!
//! Element DOF ordering is `[u_x0, u_y0, u_z0, ..., u_x7, u_y7, u_z7]` (24 DOFs).
//! Strain ordering matches `kits::continuum::EngineeringStrain`:
//! `[ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_zx]`.

use kernel::telemetry::KernelResult;
use kits::continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, EntityLocation, DOMAIN_FEM};
use kits::variational::ElemId;

use crate::quad4::{quad4_shape, GAUSS_1D_2PT, QUAD4_GAUSS_POINTS, QUAD4_GAUSS_WEIGHTS};
use crate::tet4::{invert_3x3_jacobian, is_tangent_6x6_symmetric};

/// Canonical VTK `Hex8` reference node signs `(xi_a, eta_a, zeta_a)`.
const HEX8_NODE_SIGNS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Canonical 2x2x2 Gauss-Legendre quadrature points `(xi, eta, zeta)` in `[-1, 1]^3`.
pub const HEX8_GAUSS_POINTS: [[f64; 3]; 8] = [
    [-GAUSS_1D_2PT, -GAUSS_1D_2PT, -GAUSS_1D_2PT],
    [GAUSS_1D_2PT, -GAUSS_1D_2PT, -GAUSS_1D_2PT],
    [GAUSS_1D_2PT, GAUSS_1D_2PT, -GAUSS_1D_2PT],
    [-GAUSS_1D_2PT, GAUSS_1D_2PT, -GAUSS_1D_2PT],
    [-GAUSS_1D_2PT, -GAUSS_1D_2PT, GAUSS_1D_2PT],
    [GAUSS_1D_2PT, -GAUSS_1D_2PT, GAUSS_1D_2PT],
    [GAUSS_1D_2PT, GAUSS_1D_2PT, GAUSS_1D_2PT],
    [-GAUSS_1D_2PT, GAUSS_1D_2PT, GAUSS_1D_2PT],
];

/// Weights for 2x2x2 Gauss-Legendre quadrature (all `1.0`).
pub const HEX8_GAUSS_WEIGHTS: [f64; 8] = [1.0; 8];

/// Evaluated `Hex8` trilinear shape functions and reference-coordinate derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hex8Shape {
    pub n: [f64; 8],
    pub dn_dxi: [f64; 8],
    pub dn_deta: [f64; 8],
    pub dn_dzeta: [f64; 8],
}

/// Evaluates `Hex8` trilinear shape functions `N_a(xi, eta, zeta)` and reference derivatives.
pub fn hex8_shape(xi: f64, eta: f64, zeta: f64) -> Hex8Shape {
    let mut n = [0.0; 8];
    let mut dn_dxi = [0.0; 8];
    let mut dn_deta = [0.0; 8];
    let mut dn_dzeta = [0.0; 8];

    for a in 0..8 {
        let [sx, sy, sz] = HEX8_NODE_SIGNS[a];
        let fx = 1.0 + sx * xi;
        let fy = 1.0 + sy * eta;
        let fz = 1.0 + sz * zeta;
        n[a] = 0.125 * fx * fy * fz;
        dn_dxi[a] = 0.125 * sx * fy * fz;
        dn_deta[a] = 0.125 * fx * sy * fz;
        dn_dzeta[a] = 0.125 * fx * fy * sz;
    }

    Hex8Shape {
        n,
        dn_dxi,
        dn_deta,
        dn_dzeta,
    }
}

/// Evaluated physical geometry, Jacobian, and `6 x 24` `B` matrix at a `Hex8` point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hex8GeometryAtPoint {
    pub coords: [f64; 3],
    pub n: [f64; 8],
    pub jacobian: [[f64; 3]; 3],
    pub det_j: f64,
    pub dn_dx: [f64; 8],
    pub dn_dy: [f64; 8],
    pub dn_dz: [f64; 8],
    /// `6 x 24` strain-displacement matrix mapping nodal `[ux, uy, uz]` to Voigt engineering strain.
    pub b: [[f64; 24]; 6],
}

/// Evaluates `Hex8` geometry, Jacobian, and `6 x 24` `B` matrix at `(xi, eta, zeta)`.
///
/// Rejects non-finite coordinates/Jacobian with `NonFiniteValue` and any `det(J) <= 0`
/// with `DomainErrorCode::NegativeJacobian` attaching `external_elem_id`.
pub fn hex8_geometry_at(
    node_coords: &[[f64; 3]; 8],
    xi: f64,
    eta: f64,
    zeta: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    gauss_point: Option<usize>,
) -> KernelResult<Hex8GeometryAtPoint> {
    if !xi.is_finite()
        || !eta.is_finite()
        || !zeta.is_finite()
        || node_coords
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite coordinate or natural coordinate in Hex8 geometry evaluation",
        );
        if let Some(eid) = elem_id {
            err = err.with_context_usize("elem_id", eid.0);
        }
        return Err(EntityLocation {
            external_elem_id,
            ..Default::default()
        }
        .attach_to(err));
    }

    let shape = hex8_shape(xi, eta, zeta);
    let mut coords = [0.0; 3];
    let mut j = [[0.0; 3]; 3];

    for a in 0..8 {
        let p = node_coords[a];
        for k in 0..3 {
            coords[k] += shape.n[a] * p[k];
            j[0][k] += shape.dn_dxi[a] * p[k];
            j[1][k] += shape.dn_deta[a] * p[k];
            j[2][k] += shape.dn_dzeta[a] * p[k];
        }
    }

    let (det_j, inv_j) = invert_3x3_jacobian(&j);
    if !det_j.is_finite() {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite Jacobian determinant in Hex8 element",
        );
        if let Some(eid) = elem_id {
            err = err.with_context_usize("elem_id", eid.0);
        }
        return Err(EntityLocation {
            external_elem_id,
            ..Default::default()
        }
        .attach_to(err));
    }
    if det_j <= 0.0 {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NegativeJacobian,
            format!(
                "Non-positive Jacobian determinant ({det_j}) in Hex8 element (internal {:?}, external {:?})",
                elem_id, external_elem_id
            ),
        )
        .with_context_f64("det_j", det_j);
        if let Some(eid) = elem_id {
            err = err.with_context_usize("elem_id", eid.0);
        }
        if let Some(gp) = gauss_point {
            err = err.with_context_usize("gauss_point", gp);
        }
        return Err(EntityLocation {
            external_elem_id,
            ..Default::default()
        }
        .attach_to(err));
    }

    let mut dn_dx = [0.0; 8];
    let mut dn_dy = [0.0; 8];
    let mut dn_dz = [0.0; 8];
    let mut b = [[0.0; 24]; 6];

    for a in 0..8 {
        let dxi = shape.dn_dxi[a];
        let deta = shape.dn_deta[a];
        let dzeta = shape.dn_dzeta[a];
        let dx = inv_j[0][0] * dxi + inv_j[0][1] * deta + inv_j[0][2] * dzeta;
        let dy = inv_j[1][0] * dxi + inv_j[1][1] * deta + inv_j[1][2] * dzeta;
        let dz = inv_j[2][0] * dxi + inv_j[2][1] * deta + inv_j[2][2] * dzeta;
        dn_dx[a] = dx;
        dn_dy[a] = dy;
        dn_dz[a] = dz;

        let cx = 3 * a;
        let cy = 3 * a + 1;
        let cz = 3 * a + 2;
        b[0][cx] = dx;
        b[1][cy] = dy;
        b[2][cz] = dz;
        b[3][cx] = dy;
        b[3][cy] = dx;
        b[4][cy] = dz;
        b[4][cz] = dy;
        b[5][cx] = dz;
        b[5][cz] = dx;
    }

    Ok(Hex8GeometryAtPoint {
        coords,
        n: shape.n,
        jacobian: j,
        det_j,
        dn_dx,
        dn_dy,
        dn_dz,
        b,
    })
}

/// Evaluates `Hex8` geometry at all 8 canonical 2x2x2 Gauss-Legendre points.
pub fn hex8_gauss_points(
    node_coords: &[[f64; 3]; 8],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[Hex8GeometryAtPoint; 8]> {
    let mut out = Vec::with_capacity(8);
    for (gp, &[xi, eta, zeta]) in HEX8_GAUSS_POINTS.iter().enumerate() {
        out.push(hex8_geometry_at(
            node_coords,
            xi,
            eta,
            zeta,
            elem_id,
            external_elem_id,
            Some(gp),
        )?);
    }
    Ok(out.try_into().expect("exactly 8 Gauss points"))
}

/// Applies Hughes (1980) selective B-bar volumetric projection in-place on `Hex8` Gauss points,
/// replacing the 3D dilatational strain operator with its element volume average to prevent
/// volumetric locking as `ν -> 0.5` or under isochoric plastic flow.
pub fn hex8_apply_bbar(gauss: &mut [Hex8GeometryAtPoint; 8]) {
    let mut vol = 0.0;
    let mut avg_dx = [0.0; 8];
    let mut avg_dy = [0.0; 8];
    let mut avg_dz = [0.0; 8];
    for gp in 0..8 {
        let w = HEX8_GAUSS_WEIGHTS[gp] * gauss[gp].det_j;
        vol += w;
        for a in 0..8 {
            avg_dx[a] += w * gauss[gp].dn_dx[a];
            avg_dy[a] += w * gauss[gp].dn_dy[a];
            avg_dz[a] += w * gauss[gp].dn_dz[a];
        }
    }
    let inv_vol = 1.0 / vol;
    for a in 0..8 {
        avg_dx[a] *= inv_vol;
        avg_dy[a] *= inv_vol;
        avg_dz[a] *= inv_vol;
    }

    let third = 1.0 / 3.0;
    for g in gauss.iter_mut() {
        for a in 0..8 {
            let ddx = third * (avg_dx[a] - g.dn_dx[a]);
            let ddy = third * (avg_dy[a] - g.dn_dy[a]);
            let ddz = third * (avg_dz[a] - g.dn_dz[a]);
            let cx = 3 * a;
            let cy = 3 * a + 1;
            let cz = 3 * a + 2;
            // Replace 3D dilatational part in normal rows 0, 1, 2; leave shear rows 3, 4, 5 intact.
            for r in 0..3 {
                g.b[r][cx] += ddx;
                g.b[r][cy] += ddy;
                g.b[r][cz] += ddz;
            }
        }
    }
}

/// Number of internal DOFs for Wilson-Taylor / QM6-3D incompatible bubble modes.
pub const HEX8_BUBBLE_MODES: usize = 9;

/// Number of internal modes for Andelfinger-Ramm (1993) 21-mode Enhanced Assumed Strain (`EAS-21`).
pub const HEX8_EAS21_MODES: usize = 21;

/// Evaluates Wilson-Taylor / QM6-3D incompatible bubble strain-displacement matrices `B_a` (`6 x 9`)
/// at all 8 canonical 2x2x2 Gauss points using the Taylor et al. (1976) patch-test correction:
///
/// `∇_x M_k(xi) = (det(J_0) / det(J(xi))) * J_0^{-T} ∇_xi M_k(xi)`
///
/// for `M_1(xi) = 1 - xi^2`, `M_2(eta) = 1 - eta^2`, `M_3(zeta) = 1 - zeta^2`, where `J_0 = J(0, 0, 0)`.
/// This guarantees `∫_Ω B_a^T D ε_const dΩ = 0` identically on arbitrarily distorted hexahedra.
pub fn hex8_bubble_ba(
    node_coords: &[[f64; 3]; 8],
    gauss: &[Hex8GeometryAtPoint; 8],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[[[f64; HEX8_BUBBLE_MODES]; 6]; 8]> {
    let center = hex8_geometry_at(node_coords, 0.0, 0.0, 0.0, elem_id, external_elem_id, None)?;
    let (det_j0, inv_j0) = invert_3x3_jacobian(&center.jacobian);
    if !det_j0.is_finite() || det_j0 <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NegativeJacobian,
            format!("Non-positive center Jacobian determinant ({det_j0}) in Hex8 bubble evaluation"),
        ));
    }

    let mut out = [[[0.0; HEX8_BUBBLE_MODES]; 6]; 8];
    for gp in 0..8 {
        let [xi, eta, zeta] = HEX8_GAUSS_POINTS[gp];
        let scale = det_j0 / gauss[gp].det_j;
        let d_nat = [-2.0 * xi, -2.0 * eta, -2.0 * zeta];
        let ba = &mut out[gp];
        for k in 0..3 {
            let f = scale * d_nat[k];
            let dx = f * inv_j0[0][k];
            let dy = f * inv_j0[1][k];
            let dz = f * inv_j0[2][k];

            let cx = 3 * k;
            let cy = 3 * k + 1;
            let cz = 3 * k + 2;
            ba[0][cx] = dx;
            ba[1][cy] = dy;
            ba[2][cz] = dz;
            ba[3][cx] = dy;
            ba[3][cy] = dx;
            ba[4][cy] = dz;
            ba[4][cz] = dy;
            ba[5][cx] = dz;
            ba[5][cz] = dx;
        }
    }
    Ok(out)
}

/// Evaluates Andelfinger-Ramm (1993) 21-mode covariant Enhanced Assumed Strain matrices `B_a` (`6 x 21`)
/// at all 8 canonical 2x2x2 Gauss points:
///
/// `B_a(xi) = (det(J_0) / det(J(xi))) * T_0 * M(xi)`
///
/// where `T_0` is the 6x6 Voigt covariant strain push-forward from `J_0^{-1}` and `M(xi)` spans
/// 9 enhanced normal modes (`xi, xi*eta, xi*zeta` etc.) and 12 enhanced shear modes
/// (`xi, eta, xi*zeta, eta*zeta` etc.). Because every entry of `M(xi)` integrates to zero over
/// `[-1, 1]^3`, `∫_Ω B_a^T σ_const dΩ = 0` identically on arbitrarily distorted hexahedra.
pub fn hex8_eas21_ba(
    node_coords: &[[f64; 3]; 8],
    gauss: &[Hex8GeometryAtPoint; 8],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[[[f64; HEX8_EAS21_MODES]; 6]; 8]> {
    let center = hex8_geometry_at(node_coords, 0.0, 0.0, 0.0, elem_id, external_elem_id, None)?;
    let (det_j0, inv_j0) = invert_3x3_jacobian(&center.jacobian);
    if !det_j0.is_finite() || det_j0 <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NegativeJacobian,
            format!("Non-positive center Jacobian determinant ({det_j0}) in Hex8 EAS-21 evaluation"),
        ));
    }

    // Build 6x6 Voigt push-forward T_0 from natural covariant engineering strain to physical engineering strain.
    // inv_j0[i][a] = ∂ξ_a / ∂x_i.
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)];
    let mut t0 = [[0.0; 6]; 6];
    for (r, &(i, j)) in PAIRS.iter().enumerate() {
        let scale_r = if r < 3 { 1.0 } else { 2.0 };
        for (c, &(a, b)) in PAIRS.iter().enumerate() {
            t0[r][c] = if c < 3 {
                scale_r * inv_j0[i][a] * inv_j0[j][a]
            } else {
                scale_r * 0.5 * (inv_j0[i][a] * inv_j0[j][b] + inv_j0[i][b] * inv_j0[j][a])
            };
        }
    }

    let mut out = [[[0.0; HEX8_EAS21_MODES]; 6]; 8];
    for gp in 0..8 {
        let [xi, eta, zeta] = HEX8_GAUSS_POINTS[gp];
        let scale = det_j0 / gauss[gp].det_j;
        // Each column m of M(xi) has exactly one nonzero (natural_row, polynomial_value).
        let modes: [(usize, f64); HEX8_EAS21_MODES] = [
            // 9 normal modes
            (0, xi),
            (0, xi * eta),
            (0, xi * zeta),
            (1, eta),
            (1, eta * xi),
            (1, eta * zeta),
            (2, zeta),
            (2, zeta * xi),
            (2, zeta * eta),
            // 12 shear modes
            (3, xi),
            (3, eta),
            (3, xi * zeta),
            (3, eta * zeta),
            (4, eta),
            (4, zeta),
            (4, eta * xi),
            (4, zeta * xi),
            (5, zeta),
            (5, xi),
            (5, zeta * eta),
            (5, xi * eta),
        ];

        let ba = &mut out[gp];
        for (m, &(nat_row, val)) in modes.iter().enumerate() {
            let factor = scale * val;
            for r in 0..6 {
                ba[r][m] = factor * t0[r][nat_row];
            }
        }
    }
    Ok(out)
}

/// Computes enhanced 3D engineering strain `ε = B_u u_e + B_a α` at a Gauss point.
pub fn hex8_enhanced_strain_at<const M: usize>(
    b_u: &[[f64; 24]; 6],
    b_a: &[[f64; M]; 6],
    u_e: &[f64; 24],
    alpha: &[f64; M],
) -> EngineeringStrain {
    let mut eps = [0.0; 6];
    for r in 0..6 {
        let mut sum = 0.0;
        for c in 0..24 {
            sum += b_u[r][c] * u_e[c];
        }
        for m in 0..M {
            sum += b_a[r][m] * alpha[m];
        }
        eps[r] = sum;
    }
    EngineeringStrain(eps)
}

/// Solves a small dense `M x M` linear system `A * X = B` with `NRHS` right-hand-side columns
/// via Gaussian elimination with partial pivoting.
pub(crate) fn solve_dense_multi<const M: usize, const NRHS: usize>(
    a_in: &[[f64; M]; M],
    b_in: &[[f64; NRHS]; M],
) -> KernelResult<[[f64; NRHS]; M]> {
    let mut a = *a_in;
    let mut b = *b_in;

    let mut max_entry = 0.0_f64;
    for row in &a {
        for &v in row {
            if !v.is_finite() {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    "Non-finite entry in Hex8 internal-mode condensation matrix K_aa",
                ));
            }
            max_entry = max_entry.max(v.abs());
        }
    }
    let pivot_tol = 1e-14 * max_entry.max(1.0);

    for k in 0..M {
        let mut piv_row = k;
        let mut piv_abs = a[k][k].abs();
        for i in (k + 1)..M {
            let v = a[i][k].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = i;
            }
        }
        if !piv_abs.is_finite() || piv_abs <= pivot_tol {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "Singular or ill-conditioned Hex8 internal-mode matrix K_aa at pivot {k} (|pivot|={piv_abs:.3e})"
                ),
            ));
        }
        if piv_row != k {
            a.swap(k, piv_row);
            b.swap(k, piv_row);
        }
        let inv_piv = 1.0 / a[k][k];
        for i in (k + 1)..M {
            let factor = a[i][k] * inv_piv;
            if factor == 0.0 {
                continue;
            }
            a[i][k] = 0.0;
            for j in (k + 1)..M {
                a[i][j] -= factor * a[k][j];
            }
            for c in 0..NRHS {
                b[i][c] -= factor * b[k][c];
            }
        }
    }

    let mut x = [[0.0; NRHS]; M];
    for i in (0..M).rev() {
        let inv_diag = 1.0 / a[i][i];
        for c in 0..NRHS {
            let mut sum = b[i][c];
            for j in (i + 1)..M {
                sum -= a[i][j] * x[j][c];
            }
            let val = sum * inv_diag;
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    "Non-finite result in Hex8 internal-mode static condensation solve",
                ));
            }
            x[i][c] = val;
        }
    }
    Ok(x)
}

/// Solves a small dense `M x M` linear system `A * x = rhs` via Gaussian elimination with partial pivoting.
pub fn solve_dense_linear_system<const M: usize>(
    a: &[[f64; M]; M],
    rhs: &[f64; M],
) -> KernelResult<[f64; M]> {
    let mut rhs_col = [[0.0; 1]; M];
    for i in 0..M {
        rhs_col[i][0] = rhs[i];
    }
    let sol = solve_dense_multi::<M, 1>(a, &rhs_col)?;
    let mut out = [0.0; M];
    for i in 0..M {
        out[i] = sol[i][0];
    }
    Ok(out)
}

/// Computes the internal-mode equilibrium residual `g = Σ_gp B_a^T σ dV` and the internal
/// tangent block `K_aa = Σ_gp B_a^T D B_a dV` for `M` enhanced/bubble modes.
pub fn hex8_enhanced_residual_and_kaa<const M: usize>(
    gauss: &[Hex8GeometryAtPoint; 8],
    ba: &[[[f64; M]; 6]; 8],
    stresses: &[Stress; 8],
    tangents_6x6: &[[f64; 36]; 8],
) -> ([f64; M], [[f64; M]; M]) {
    let mut g = [0.0; M];
    let mut kaa = [[0.0; M]; M];
    for gp in 0..8 {
        let dv = HEX8_GAUSS_WEIGHTS[gp] * gauss[gp].det_j;
        let b = &ba[gp];
        let s = &stresses[gp].0;
        let d = &tangents_6x6[gp];

        for m in 0..M {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += b[r][m] * s[r];
            }
            g[m] += sum * dv;
        }

        let mut db = [[0.0; M]; 6];
        for r in 0..6 {
            for j in 0..M {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * r + k] * b[k][j];
                }
                db[r][j] = sum;
            }
        }
        for i in 0..M {
            for j in 0..M {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += b[r][i] * db[r][j];
                }
                kaa[i][j] += sum * dv;
            }
        }
    }
    (g, kaa)
}

/// Integrates and statically condenses the `24`-DOF consistent thermal load vector for an
/// enhanced `Hex8` element (`IncompatibleBubble` or `Eas21`):
///
/// `f_th_eff = f_th_u - K_ua * K_aa^{-1} * f_th_a`
/// where `f_th_u = Σ B_u^T σ_th dV`, `f_th_a = Σ B_a^T σ_th dV`, and `σ_th = D ε_th`.
pub fn hex8_condensed_thermal_loads<const M: usize>(
    gauss: &[Hex8GeometryAtPoint; 8],
    ba: &[[[f64; M]; 6]; 8],
    tangents_6x6: &[[f64; 36]; 8],
    sigma_th: &[Stress; 8],
) -> KernelResult<[f64; 24]> {
    let mut f_u = [0.0; 24];
    let mut f_a = [0.0; M];
    let mut kua = [[0.0; M]; 24];
    let mut kaa = [[0.0; M]; M];

    for gp in 0..8 {
        let dv = HEX8_GAUSS_WEIGHTS[gp] * gauss[gp].det_j;
        let bu = &gauss[gp].b;
        let b_a = &ba[gp];
        let d = &tangents_6x6[gp];
        let s = &sigma_th[gp].0;

        for i in 0..24 {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += bu[r][i] * s[r];
            }
            f_u[i] += sum * dv;
        }
        for m in 0..M {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += b_a[r][m] * s[r];
            }
            f_a[m] += sum * dv;
        }

        let mut d_ba = [[0.0; M]; 6];
        for r in 0..6 {
            for j in 0..M {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * r + k] * b_a[k][j];
                }
                d_ba[r][j] = sum;
            }
        }
        for i in 0..24 {
            for j in 0..M {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += bu[r][i] * d_ba[r][j];
                }
                kua[i][j] += sum * dv;
            }
        }
        for i in 0..M {
            for j in 0..M {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += b_a[r][i] * d_ba[r][j];
                }
                kaa[i][j] += sum * dv;
            }
        }
    }

    let alpha_th = solve_dense_linear_system::<M>(&kaa, &f_a)?;
    for i in 0..24 {
        let mut corr = 0.0;
        for m in 0..M {
            corr += kua[i][m] * alpha_th[m];
        }
        f_u[i] -= corr;
    }
    Ok(f_u)
}

/// Integrates and statically condenses the `24 x 24` enhanced `Hex8` stiffness matrix:
///
/// `K_eff = K_uu - K_ua * K_aa^{-1} * K_au`
///
/// Works for both symmetric and unsymmetric 6x6 constitutive tangents (`M = 9` for
/// Wilson-Taylor `IncompatibleBubble`, `M = 21` for Andelfinger-Ramm `Eas21`).
pub fn hex8_condensed_stiffness<const M: usize>(
    gauss: &[Hex8GeometryAtPoint; 8],
    ba: &[[[f64; M]; 6]; 8],
    tangents_6x6: &[[f64; 36]; 8],
    require_symmetric: bool,
) -> KernelResult<([[f64; 24]; 24], bool)> {
    let (mut kuu, all_sym) = hex8_element_stiffness(gauss, tangents_6x6, require_symmetric)?;

    let mut kua = [[0.0; M]; 24];
    let mut kau = [[0.0; 24]; M];
    let mut kaa = [[0.0; M]; M];

    for gp in 0..8 {
        let dv = HEX8_GAUSS_WEIGHTS[gp] * gauss[gp].det_j;
        let bu = &gauss[gp].b;
        let b = &ba[gp];
        let d = &tangents_6x6[gp];

        let mut d_ba = [[0.0; M]; 6];
        for r in 0..6 {
            for m in 0..M {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * r + k] * b[k][m];
                }
                d_ba[r][m] = sum;
            }
        }

        for i in 0..24 {
            for m in 0..M {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += bu[r][i] * d_ba[r][m];
                }
                kua[i][m] += sum * dv;
            }
        }

        if all_sym {
            for i in 0..M {
                for j in 0..=i {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][i] * d_ba[r][j];
                    }
                    kaa[i][j] += sum * dv;
                }
            }
        } else {
            let mut d_bu = [[0.0; 24]; 6];
            for r in 0..6 {
                for j in 0..24 {
                    let mut sum = 0.0;
                    for k in 0..6 {
                        sum += d[6 * r + k] * bu[k][j];
                    }
                    d_bu[r][j] = sum;
                }
            }
            for m in 0..M {
                for j in 0..24 {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][m] * d_bu[r][j];
                    }
                    kau[m][j] += sum * dv;
                }
            }
            for i in 0..M {
                for j in 0..M {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][i] * d_ba[r][j];
                    }
                    kaa[i][j] += sum * dv;
                }
            }
        }
    }

    if all_sym {
        for i in 0..M {
            for j in 0..i {
                kaa[j][i] = kaa[i][j];
            }
            for u_idx in 0..24 {
                kau[i][u_idx] = kua[u_idx][i];
            }
        }
    }

    // Solve K_aa * X = K_au -> K_eff = K_uu - K_ua * X
    let x = solve_dense_multi::<M, 24>(&kaa, &kau)?;
    for i in 0..24 {
        for j in 0..24 {
            let mut sum = 0.0;
            for m in 0..M {
                sum += kua[i][m] * x[m][j];
            }
            kuu[i][j] -= sum;
        }
    }

    if all_sym {
        for i in 0..24 {
            for j in 0..i {
                let avg = 0.5 * (kuu[i][j] + kuu[j][i]);
                kuu[i][j] = avg;
                kuu[j][i] = avg;
            }
        }
    }

    Ok((kuu, all_sym))
}

/// Recovers linear-elastic internal bubble/EAS amplitudes `α = -K_aa^{-1} K_au u_e`
/// so that `ε = B_u u_e + B_a α` is 100% variationally consistent with `K_eff`.
pub fn hex8_recover_linear_internal_modes<const M: usize>(
    gauss: &[Hex8GeometryAtPoint; 8],
    ba: &[[[f64; M]; 6]; 8],
    tangents_6x6: &[[f64; 36]; 8],
    u_e: &[f64; 24],
) -> KernelResult<[f64; M]> {
    let mut rhs = [0.0; M];
    let mut kaa = [[0.0; M]; M];

    for gp in 0..8 {
        let dv = HEX8_GAUSS_WEIGHTS[gp] * gauss[gp].det_j;
        let eps_u = hex8_strain_at(&gauss[gp].b, u_e).0;
        let d = &tangents_6x6[gp];
        let b = &ba[gp];

        let mut sig_u = [0.0; 6];
        for r in 0..6 {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += d[6 * r + k] * eps_u[k];
            }
            sig_u[r] = sum;
        }
        for m in 0..M {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += b[r][m] * sig_u[r];
            }
            rhs[m] -= sum * dv;
        }

        let mut d_ba = [[0.0; M]; 6];
        for r in 0..6 {
            for j in 0..M {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * r + k] * b[k][j];
                }
                d_ba[r][j] = sum;
            }
        }
        for i in 0..M {
            for j in 0..M {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += b[r][i] * d_ba[r][j];
                }
                kaa[i][j] += sum * dv;
            }
        }
    }

    solve_dense_linear_system(&kaa, &rhs)
}

/// Computes the 6-component 3D `EngineeringStrain` from `B * u_e`.
pub fn hex8_strain_at(b: &[[f64; 24]; 6], u_e: &[f64; 24]) -> EngineeringStrain {
    let mut eps = [0.0; 6];
    for r in 0..6 {
        let mut sum = 0.0;
        for c in 0..24 {
            sum += b[r][c] * u_e[c];
        }
        eps[r] = sum;
    }
    EngineeringStrain(eps)
}

/// Integrates the `24 x 24` `Hex8` element stiffness matrix `K_e = Σ_gp (B^T D B) * w_gp * det(J)`.
///
/// Returns `(ke, is_symmetric)` after validating finiteness and optional symmetry requirements.
pub fn hex8_element_stiffness(
    gauss: &[Hex8GeometryAtPoint; 8],
    tangents_6x6: &[[f64; 36]; 8],
    require_symmetric: bool,
) -> KernelResult<([[f64; 24]; 24], bool)> {
    let mut all_sym = true;
    for d in tangents_6x6 {
        if d.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                "Non-finite tangent entry in Hex8 stiffness integration",
            ));
        }
        let sym = is_tangent_6x6_symmetric(d);
        if require_symmetric && !sym {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                "Unsymmetric constitutive tangent cannot be assembled into symmetric storage",
            ));
        }
        all_sym &= sym;
    }

    let mut ke = [[0.0; 24]; 24];
    for gp in 0..8 {
        let g = &gauss[gp];
        let d = &tangents_6x6[gp];
        let dv = HEX8_GAUSS_WEIGHTS[gp] * g.det_j;
        let b = &g.b;

        let mut db = [[0.0; 24]; 6];
        for r in 0..6 {
            for j in 0..24 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * r + k] * b[k][j];
                }
                db[r][j] = sum;
            }
        }

        if all_sym {
            for i in 0..24 {
                for j in 0..=i {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][i] * db[r][j];
                    }
                    ke[i][j] += sum * dv;
                }
            }
        } else {
            for i in 0..24 {
                for j in 0..24 {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][i] * db[r][j];
                    }
                    ke[i][j] += sum * dv;
                }
            }
        }
    }

    if all_sym {
        for i in 0..24 {
            for j in 0..i {
                ke[j][i] = ke[i][j];
            }
        }
    }

    Ok((ke, all_sym))
}

/// Integrates the `24`-DOF `Hex8` element internal force vector `f_int_e = Σ_gp (B^T σ) * w_gp * det(J)`.
pub fn hex8_element_internal_forces(
    gauss: &[Hex8GeometryAtPoint; 8],
    stresses: &[Stress; 8],
) -> [f64; 24] {
    let mut f_int = [0.0; 24];
    for gp in 0..8 {
        let g = &gauss[gp];
        let dv = HEX8_GAUSS_WEIGHTS[gp] * g.det_j;
        let s = &stresses[gp].0;
        for i in 0..24 {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += g.b[r][i] * s[r];
            }
            f_int[i] += sum * dv;
        }
    }
    f_int
}

/// Integrates consistent 3D body forces `f_body_e = Σ_gp (N^T b) * w_gp * det(J)`.
pub fn hex8_element_body_forces(
    gauss: &[Hex8GeometryAtPoint; 8],
    body_force_per_vol: [f64; 3],
) -> [f64; 24] {
    let mut f_body = [0.0; 24];
    for gp in 0..8 {
        let g = &gauss[gp];
        let dv = HEX8_GAUSS_WEIGHTS[gp] * g.det_j;
        for a in 0..8 {
            let w = g.n[a] * dv;
            f_body[3 * a] += w * body_force_per_vol[0];
            f_body[3 * a + 1] += w * body_force_per_vol[1];
            f_body[3 * a + 2] += w * body_force_per_vol[2];
        }
    }
    f_body
}

/// Evaluates the outward surface area vector `(∂x/∂r) x (∂x/∂s)` on a 3D `Quad4` face at `(r, s)`.
fn quad4_face_3d_area_vec(
    face_coords: &[[f64; 3]; 4],
    r: f64,
    s: f64,
) -> KernelResult<([f64; 4], [f64; 3], f64)> {
    let shape = quad4_shape(r, s);
    let mut dx_dr = [0.0; 3];
    let mut dx_ds = [0.0; 3];
    for a in 0..4 {
        for k in 0..3 {
            dx_dr[k] += shape.dn_dxi[a] * face_coords[a][k];
            dx_ds[k] += shape.dn_deta[a] * face_coords[a][k];
        }
    }
    let da_vec = [
        dx_dr[1] * dx_ds[2] - dx_dr[2] * dx_ds[1],
        dx_dr[2] * dx_ds[0] - dx_dr[0] * dx_ds[2],
        dx_dr[0] * dx_ds[1] - dx_dr[1] * dx_ds[0],
    ];
    let da = (da_vec[0] * da_vec[0] + da_vec[1] * da_vec[1] + da_vec[2] * da_vec[2]).sqrt();
    if !da.is_finite() || da <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "Degenerate zero-area 3D Quad4 face in surface integration",
        ));
    }
    Ok((shape.n, da_vec, da))
}

/// Integrates consistent nodal forces `[f0, f1, f2, f3]` (flat `[f64; 12]`) for a bilinearly
/// varying traction `t(r, s) = Σ N_a(r, s) t_a` on a 3D `Quad4` face using 2x2 Gauss quadrature.
pub fn quad4_face_3d_traction_bilinear(
    face_coords: &[[f64; 3]; 4],
    nodal_tractions: &[[f64; 3]; 4],
) -> KernelResult<[f64; 12]> {
    if face_coords
        .iter()
        .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
        || nodal_tractions
            .iter()
            .any(|t| !t[0].is_finite() || !t[1].is_finite() || !t[2].is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite coordinate or traction in quad4_face_3d_traction_bilinear",
        ));
    }

    let mut f = [0.0; 12];
    for (gp, &(r, s)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let (n, _, da) = quad4_face_3d_area_vec(face_coords, r, s)?;
        let mut t_gp = [0.0; 3];
        for a in 0..4 {
            for k in 0..3 {
                t_gp[k] += n[a] * nodal_tractions[a][k];
            }
        }
        let w_da = QUAD4_GAUSS_WEIGHTS[gp] * da;
        for a in 0..4 {
            let factor = n[a] * w_da;
            f[3 * a] += factor * t_gp[0];
            f[3 * a + 1] += factor * t_gp[1];
            f[3 * a + 2] += factor * t_gp[2];
        }
    }
    Ok(f)
}

/// Integrates consistent nodal forces `[f0, f1, f2, f3]` (`[f64; 12]`) for a uniform traction `t`
/// on a 3D `Quad4` face.
pub fn quad4_face_3d_traction_uniform(
    face_coords: &[[f64; 3]; 4],
    traction: [f64; 3],
) -> KernelResult<[f64; 12]> {
    quad4_face_3d_traction_bilinear(face_coords, &[traction; 4])
}

/// Integrates consistent nodal forces `[f0, f1, f2, f3]` (`[f64; 12]`) for a uniform scalar
/// pressure `p` on a right-hand outward-oriented 3D `Quad4` face (exact even on warped faces).
///
/// Positive pressure acts INWARD (`t dA = -p * dA_outward`).
pub fn quad4_face_3d_pressure(
    face_coords: &[[f64; 3]; 4],
    pressure: f64,
) -> KernelResult<[f64; 12]> {
    if !pressure.is_finite()
        || face_coords
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite input in quad4_face_3d_pressure",
        ));
    }

    let mut f = [0.0; 12];
    for (gp, &(r, s)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let (n, da_vec, _) = quad4_face_3d_area_vec(face_coords, r, s)?;
        let w = QUAD4_GAUSS_WEIGHTS[gp];
        for a in 0..4 {
            let factor = -pressure * n[a] * w;
            f[3 * a] += factor * da_vec[0];
            f[3 * a + 1] += factor * da_vec[1];
            f[3 * a + 2] += factor * da_vec[2];
        }
    }
    Ok(f)
}
