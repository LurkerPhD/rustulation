//! 2D 4-node isoparametric `Quad4` element kinematics, quadrature, stiffness,
//! internal force integration, and consistent Neumann edge traction integration.
//!
//! Node ordering follows canonical VTK `Quad4` counter-clockwise order matching
//! `kits::variational::mesh::CellType::Quad4`:
//! - Node 0: `(-1, -1)`
//! - Node 1: `(+1, -1)`
//! - Node 2: `(+1, +1)`
//! - Node 3: `(-1, +1)`
//!
//! Element DOF ordering is `[u_x0, u_y0, u_x1, u_y1, u_x2, u_y2, u_x3, u_y3]`.
//! Strain ordering matches the in-plane slice `[ε_xx, ε_yy, γ_xy]` of
//! `kits::continuum::EngineeringStrain` (engineering shear `γ_xy = ∂u_x/∂y + ∂u_y/∂x`).

use kernel::telemetry::KernelResult;
use kits::continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, EntityLocation, DOMAIN_FEM};
use kits::variational::ElemId;

/// `1 / sqrt(3)` for 2-point Gauss-Legendre quadrature on `[-1, 1]`.
pub const GAUSS_1D_2PT: f64 = 0.577_350_269_189_625_7;

/// Canonical 2x2 Gauss-Legendre quadrature points `(xi, eta)` in `[-1, 1]^2`.
pub const QUAD4_GAUSS_POINTS: [(f64, f64); 4] = [
    (-GAUSS_1D_2PT, -GAUSS_1D_2PT),
    (GAUSS_1D_2PT, -GAUSS_1D_2PT),
    (GAUSS_1D_2PT, GAUSS_1D_2PT),
    (-GAUSS_1D_2PT, GAUSS_1D_2PT),
];

/// Weights for 2x2 Gauss-Legendre quadrature (all `1.0`).
pub const QUAD4_GAUSS_WEIGHTS: [f64; 4] = [1.0, 1.0, 1.0, 1.0];

/// Evaluated `Quad4` bilinear shape functions and reference-coordinate derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quad4Shape {
    pub n: [f64; 4],
    pub dn_dxi: [f64; 4],
    pub dn_deta: [f64; 4],
}

/// Evaluates `Quad4` shape functions `N_a(xi, eta)` and derivatives `∂N_a/∂xi`, `∂N_a/∂eta`.
pub fn quad4_shape(xi: f64, eta: f64) -> Quad4Shape {
    let om_xi = 1.0 - xi;
    let op_xi = 1.0 + xi;
    let om_eta = 1.0 - eta;
    let op_eta = 1.0 + eta;

    Quad4Shape {
        n: [
            0.25 * om_xi * om_eta,
            0.25 * op_xi * om_eta,
            0.25 * op_xi * op_eta,
            0.25 * om_xi * op_eta,
        ],
        dn_dxi: [
            -0.25 * om_eta,
            0.25 * om_eta,
            0.25 * op_eta,
            -0.25 * op_eta,
        ],
        dn_deta: [
            -0.25 * om_xi,
            -0.25 * op_xi,
            0.25 * op_xi,
            0.25 * om_xi,
        ],
    }
}

/// Evaluated physical geometry, Jacobian, and strain-displacement `B` matrix at a point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quad4GeometryAtPoint {
    /// Physical point coordinates `[x, y]`.
    pub coords: [f64; 2],
    /// Shape function values `N_a`.
    pub n: [f64; 4],
    /// Jacobian matrix `[[∂x/∂ξ, ∂y/∂ξ], [∂x/∂η, ∂y/∂η]]`.
    pub jacobian: [[f64; 2]; 2],
    /// Strictly positive Jacobian determinant `det(J) > 0`.
    pub det_j: f64,
    /// Physical derivatives `∂N_a/∂x`.
    pub dn_dx: [f64; 4],
    /// Physical derivatives `∂N_a/∂y`.
    pub dn_dy: [f64; 4],
    /// `3 x 8` strain-displacement matrix mapping `[u_x0, u_y0, ..., u_x3, u_y3]`
    /// to `[ε_xx, ε_yy, γ_xy]` (engineering shear `γ_xy = ∂u_x/∂y + ∂u_y/∂x`).
    pub b: [[f64; 8]; 3],
}

/// Evaluates `Quad4` Jacobian, physical shape derivatives, and `B` matrix at `(xi, eta)`.
///
/// Rejects non-finite coordinates/Jacobian with `NonFiniteValue` and any `det(J) <= 0`
/// with `DomainErrorCode::NegativeJacobian` carrying `external_elem_id` when supplied.
pub fn quad4_geometry_at(
    node_coords: &[[f64; 2]; 4],
    xi: f64,
    eta: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    gauss_point: Option<usize>,
) -> KernelResult<Quad4GeometryAtPoint> {
    if !xi.is_finite()
        || !eta.is_finite()
        || node_coords.iter().any(|p| !p[0].is_finite() || !p[1].is_finite())
    {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite coordinate or natural coordinate in Quad4 geometry evaluation",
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

    let shape = quad4_shape(xi, eta);

    let mut x = 0.0;
    let mut y = 0.0;
    let mut j00 = 0.0; // ∂x/∂ξ
    let mut j01 = 0.0; // ∂y/∂ξ
    let mut j10 = 0.0; // ∂x/∂η
    let mut j11 = 0.0; // ∂y/∂η

    for a in 0..4 {
        let xa = node_coords[a][0];
        let ya = node_coords[a][1];
        x += shape.n[a] * xa;
        y += shape.n[a] * ya;
        j00 += shape.dn_dxi[a] * xa;
        j01 += shape.dn_dxi[a] * ya;
        j10 += shape.dn_deta[a] * xa;
        j11 += shape.dn_deta[a] * ya;
    }

    let det_j = j00 * j11 - j01 * j10;
    if !det_j.is_finite() {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite Jacobian determinant in Quad4 element",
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
                "Non-positive Jacobian determinant ({det_j}) in Quad4 element (internal {:?}, external {:?})",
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

    let inv_det = 1.0 / det_j;
    let inv00 = j11 * inv_det;
    let inv01 = -j01 * inv_det;
    let inv10 = -j10 * inv_det;
    let inv11 = j00 * inv_det;

    let mut dn_dx = [0.0; 4];
    let mut dn_dy = [0.0; 4];
    let mut b = [[0.0; 8]; 3];

    for a in 0..4 {
        let dx = inv00 * shape.dn_dxi[a] + inv01 * shape.dn_deta[a];
        let dy = inv10 * shape.dn_dxi[a] + inv11 * shape.dn_deta[a];
        dn_dx[a] = dx;
        dn_dy[a] = dy;

        let col_x = 2 * a;
        let col_y = 2 * a + 1;
        // ε_xx = ∂u_x/∂x
        b[0][col_x] = dx;
        // ε_yy = ∂u_y/∂y
        b[1][col_y] = dy;
        // γ_xy = ∂u_x/∂y + ∂u_y/∂x (engineering shear)
        b[2][col_x] = dy;
        b[2][col_y] = dx;
    }

    Ok(Quad4GeometryAtPoint {
        coords: [x, y],
        n: shape.n,
        jacobian: [[j00, j01], [j10, j11]],
        det_j,
        dn_dx,
        dn_dy,
        b,
    })
}

/// Evaluates `Quad4` geometry at all 4 canonical 2x2 Gauss-Legendre points.
pub fn quad4_gauss_points(
    node_coords: &[[f64; 2]; 4],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[Quad4GeometryAtPoint; 4]> {
    let gp0 = quad4_geometry_at(
        node_coords,
        QUAD4_GAUSS_POINTS[0].0,
        QUAD4_GAUSS_POINTS[0].1,
        elem_id,
        external_elem_id,
        Some(0),
    )?;
    let gp1 = quad4_geometry_at(
        node_coords,
        QUAD4_GAUSS_POINTS[1].0,
        QUAD4_GAUSS_POINTS[1].1,
        elem_id,
        external_elem_id,
        Some(1),
    )?;
    let gp2 = quad4_geometry_at(
        node_coords,
        QUAD4_GAUSS_POINTS[2].0,
        QUAD4_GAUSS_POINTS[2].1,
        elem_id,
        external_elem_id,
        Some(2),
    )?;
    let gp3 = quad4_geometry_at(
        node_coords,
        QUAD4_GAUSS_POINTS[3].0,
        QUAD4_GAUSS_POINTS[3].1,
        elem_id,
        external_elem_id,
        Some(3),
    )?;
    Ok([gp0, gp1, gp2, gp3])
}

/// Applies Hughes (1980) selective B-bar volumetric projection in-place on `Quad4` Gauss points
/// for 2D plane strain (`ε_zz = 0`), replacing the in-plane dilatational strain operator with its
/// element area average to eliminate volumetric locking as `ν -> 0.5` or under isochoric plasticity.
pub fn quad4_apply_bbar(gauss: &mut [Quad4GeometryAtPoint; 4]) {
    let mut area = 0.0;
    let mut avg_dx = [0.0; 4];
    let mut avg_dy = [0.0; 4];
    for gp in 0..4 {
        let w = QUAD4_GAUSS_WEIGHTS[gp] * gauss[gp].det_j;
        area += w;
        for a in 0..4 {
            avg_dx[a] += w * gauss[gp].dn_dx[a];
            avg_dy[a] += w * gauss[gp].dn_dy[a];
        }
    }
    let inv_area = 1.0 / area;
    for a in 0..4 {
        avg_dx[a] *= inv_area;
        avg_dy[a] *= inv_area;
    }

    for g in gauss.iter_mut() {
        for a in 0..4 {
            let half_ddx = 0.5 * (avg_dx[a] - g.dn_dx[a]);
            let half_ddy = 0.5 * (avg_dy[a] - g.dn_dy[a]);
            let cx = 2 * a;
            let cy = 2 * a + 1;
            // Replace in-plane dilatational part in rows 0 (ε_xx) and 1 (ε_yy); leave row 2 (γ_xy) intact.
            g.b[0][cx] += half_ddx;
            g.b[0][cy] += half_ddy;
            g.b[1][cx] += half_ddx;
            g.b[1][cy] += half_ddy;
        }
    }
}

/// Computes the 6-component `EngineeringStrain` (`[ε_xx, ε_yy, 0, γ_xy, 0, 0]`) from `B * u_e`.
pub fn quad4_strain_at(b: &[[f64; 8]; 3], u_e: &[f64; 8]) -> EngineeringStrain {
    let mut exx = 0.0;
    let mut eyy = 0.0;
    let mut gxy = 0.0;
    for j in 0..8 {
        let uj = u_e[j];
        exx += b[0][j] * uj;
        eyy += b[1][j] * uj;
        gxy += b[2][j] * uj;
    }
    EngineeringStrain::from_components(exx, eyy, 0.0, gxy, 0.0, 0.0)
}

/// Extracts the 3x3 in-plane constitutive tangent block `[xx, yy, xy]` (Voigt indices `[0, 1, 3]`)
/// from a row-major 6x6 tangent `[f64; 36]`.
pub fn extract_in_plane_tangent_3x3(d6: &[f64; 36]) -> [[f64; 3]; 3] {
    const IDX: [usize; 3] = [0, 1, 3];
    let mut d3 = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            d3[i][j] = d6[6 * IDX[i] + IDX[j]];
        }
    }
    d3
}

/// Integrates the `8 x 8` `Quad4` element stiffness matrix `K_e = Σ_gp (B^T D_2d B) * w_gp * det(J) * t`.
///
/// When `require_symmetric` is true, validates that each Gauss point's in-plane `D_2d` is
/// symmetric before mirroring the lower triangle to guarantee exact bit-level symmetry of `K_e`.
pub fn quad4_element_stiffness(
    gauss: &[Quad4GeometryAtPoint; 4],
    tangents_6x6: &[[f64; 36]; 4],
    thickness: f64,
    require_symmetric: bool,
) -> KernelResult<[[f64; 8]; 8]> {
    if !thickness.is_finite() || thickness <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Quad4 element thickness must be finite and > 0, got {thickness}"),
        ));
    }

    let mut d_list = [[[0.0; 3]; 3]; 4];
    let mut all_sym = true;
    for gp in 0..4 {
        let d = extract_in_plane_tangent_3x3(&tangents_6x6[gp]);
        if d.iter().flatten().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                "Non-finite tangent entry in Quad4 stiffness integration",
            ));
        }
        let d_scale = d
            .iter()
            .flatten()
            .map(|v| v.abs())
            .fold(1.0_f64, f64::max);
        let d_is_sym = (d[0][1] - d[1][0]).abs() <= 1e-13 * d_scale
            && (d[0][2] - d[2][0]).abs() <= 1e-13 * d_scale
            && (d[1][2] - d[2][1]).abs() <= 1e-13 * d_scale;
        if require_symmetric && !d_is_sym {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                "Unsymmetric constitutive tangent cannot be assembled into symmetric storage",
            ));
        }
        all_sym &= d_is_sym;
        d_list[gp] = d;
    }

    let mut ke = [[0.0; 8]; 8];

    for gp in 0..4 {
        let g = &gauss[gp];
        let d = &d_list[gp];
        let dv = QUAD4_GAUSS_WEIGHTS[gp] * g.det_j * thickness;
        let b = &g.b;

        // DB = D_2d * B (3 x 8)
        let mut db = [[0.0; 8]; 3];
        for r in 0..3 {
            for j in 0..8 {
                db[r][j] = d[r][0] * b[0][j] + d[r][1] * b[1][j] + d[r][2] * b[2][j];
            }
        }

        if all_sym {
            for i in 0..8 {
                for j in 0..=i {
                    let contrib = (b[0][i] * db[0][j] + b[1][i] * db[1][j] + b[2][i] * db[2][j]) * dv;
                    ke[i][j] += contrib;
                }
            }
        } else {
            for i in 0..8 {
                for j in 0..8 {
                    let contrib = (b[0][i] * db[0][j] + b[1][i] * db[1][j] + b[2][i] * db[2][j]) * dv;
                    ke[i][j] += contrib;
                }
            }
        }
    }

    if all_sym {
        for i in 0..8 {
            for j in 0..i {
                ke[j][i] = ke[i][j];
            }
        }
    }

    Ok(ke)
}

/// Integrates the `Quad4` element internal force vector `f_int_e = Σ_gp (B^T σ_2d) * w_gp * det(J) * t`.
///
/// Uses the in-plane work-conjugate components `[σ_xx, σ_yy, τ_xy]` of the 6-component `Stress`.
pub fn quad4_element_internal_forces(
    gauss: &[Quad4GeometryAtPoint; 4],
    stresses: &[Stress; 4],
    thickness: f64,
) -> [f64; 8] {
    let mut f_int = [0.0; 8];
    for gp in 0..4 {
        let g = &gauss[gp];
        let s = stresses[gp].0;
        let dv = QUAD4_GAUSS_WEIGHTS[gp] * g.det_j * thickness;
        let sxx = s[0];
        let syy = s[1];
        let sxy = s[3];
        for i in 0..8 {
            f_int[i] += (g.b[0][i] * sxx + g.b[1][i] * syy + g.b[2][i] * sxy) * dv;
        }
    }
    f_int
}

/// Integrates consistent nodal body forces `f_body_e = Σ_gp (N^T b) * w_gp * det(J) * t`.
pub fn quad4_element_body_forces(
    gauss: &[Quad4GeometryAtPoint; 4],
    body_force_per_vol: [f64; 2],
    thickness: f64,
) -> [f64; 8] {
    let mut f_body = [0.0; 8];
    for gp in 0..4 {
        let g = &gauss[gp];
        let dv = QUAD4_GAUSS_WEIGHTS[gp] * g.det_j * thickness;
        for a in 0..4 {
            let w_na = g.n[a] * dv;
            f_body[2 * a] += w_na * body_force_per_vol[0];
            f_body[2 * a + 1] += w_na * body_force_per_vol[1];
        }
    }
    f_body
}

/// Integrates consistent nodal forces `[fx0, fy0, fx1, fy1]` for a linearly varying
/// traction `t(s) = N_0(s) t0 + N_1(s) t1` along a straight 2D edge from `p0` to `p1`.
///
/// Uses 2-point Gauss-Legendre quadrature on `[-1, 1]`, which is exact for uniform and
/// linearly varying tractions (polynomial degree <= 3).
pub fn quad4_edge_traction_linear(
    p0: [f64; 2],
    p1: [f64; 2],
    t0: [f64; 2],
    t1: [f64; 2],
    thickness: f64,
) -> KernelResult<[f64; 4]> {
    if !thickness.is_finite()
        || p0.iter().any(|v| !v.is_finite())
        || p1.iter().any(|v| !v.is_finite())
        || t0.iter().any(|v| !v.is_finite())
        || t1.iter().any(|v| !v.is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite input in quad4_edge_traction_linear",
        ));
    }
    if thickness <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Edge traction thickness must be > 0, got {thickness}"),
        ));
    }

    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let length = (dx * dx + dy * dy).sqrt();
    if length <= 0.0 || !length.is_finite() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "Degenerate zero-length boundary edge in traction integration",
        ));
    }

    let jac_1d = 0.5 * length;
    let gauss_s = [-GAUSS_1D_2PT, GAUSS_1D_2PT];
    let mut f = [0.0; 4];

    for &s in &gauss_s {
        let n0 = 0.5 * (1.0 - s);
        let n1 = 0.5 * (1.0 + s);
        let tx = n0 * t0[0] + n1 * t1[0];
        let ty = n0 * t0[1] + n1 * t1[1];
        let ds = jac_1d * thickness; // weight = 1.0 for 2-pt Gauss
        f[0] += n0 * tx * ds;
        f[1] += n0 * ty * ds;
        f[2] += n1 * tx * ds;
        f[3] += n1 * ty * ds;
    }

    Ok(f)
}

/// Integrates consistent nodal forces `[fx0, fy0, fx1, fy1]` for a uniform traction `t`
/// along a straight 2D edge from `p0` to `p1`.
pub fn quad4_edge_traction_uniform(
    p0: [f64; 2],
    p1: [f64; 2],
    traction: [f64; 2],
    thickness: f64,
) -> KernelResult<[f64; 4]> {
    quad4_edge_traction_linear(p0, p1, traction, traction, thickness)
}
