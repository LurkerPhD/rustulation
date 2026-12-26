//! 2D 8-node serendipity quadrilateral (`Quad8`) kinematics, 3x3 Gauss-Legendre quadrature,
//! stiffness, internal/body forces, and curved quadratic boundary edge traction/pressure integration.
//!
//! Node and outward edge ordering follows canonical VTK `Quad8` order matching
//! `kits::variational::mesh::CellType::Quad8`:
//! - Corners:   `0:(-1,-1), 1:(+1,-1), 2:(+1,+1), 3:(-1,+1)`
//! - Mid-sides: `4:(0,-1), 5:(+1,0), 6:(0,+1), 7:(-1,0)`
//! - Faces:     `[0,1,4], [1,2,5], [2,3,6], [3,0,7]` (`[corner0, corner1, midside]`)

use kernel::telemetry::KernelResult;
use kits::continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, EntityLocation, DOMAIN_FEM};
use kits::variational::ElemId;

use crate::quad4::extract_in_plane_tangent_3x3;

/// `sqrt(3/5)` for 3-point Gauss-Legendre quadrature on `[-1, 1]`.
pub const GAUSS_1D_3PT_POS: f64 = 0.774_596_669_241_483_4;

/// 3-point 1D Gauss-Legendre nodes on `[-1, 1]`.
pub const GAUSS_1D_3PT_NODES: [f64; 3] = [-GAUSS_1D_3PT_POS, 0.0, GAUSS_1D_3PT_POS];

/// 3-point 1D Gauss-Legendre weights (`[5/9, 8/9, 5/9]`).
pub const GAUSS_1D_3PT_WEIGHTS: [f64; 3] = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];

/// Canonical 3x3 Gauss-Legendre quadrature points `(xi, eta)` for `Quad8`.
pub const QUAD8_GAUSS_POINTS: [(f64, f64); 9] = [
    (-GAUSS_1D_3PT_POS, -GAUSS_1D_3PT_POS),
    (0.0, -GAUSS_1D_3PT_POS),
    (GAUSS_1D_3PT_POS, -GAUSS_1D_3PT_POS),
    (-GAUSS_1D_3PT_POS, 0.0),
    (0.0, 0.0),
    (GAUSS_1D_3PT_POS, 0.0),
    (-GAUSS_1D_3PT_POS, GAUSS_1D_3PT_POS),
    (0.0, GAUSS_1D_3PT_POS),
    (GAUSS_1D_3PT_POS, GAUSS_1D_3PT_POS),
];

/// Weights for 3x3 Gauss-Legendre quadrature (`w_i * w_j`).
pub const QUAD8_GAUSS_WEIGHTS: [f64; 9] = [
    25.0 / 81.0,
    40.0 / 81.0,
    25.0 / 81.0,
    40.0 / 81.0,
    64.0 / 81.0,
    40.0 / 81.0,
    25.0 / 81.0,
    40.0 / 81.0,
    25.0 / 81.0,
];

/// Evaluated `Quad8` serendipity shape functions and reference derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quad8Shape {
    pub n: [f64; 8],
    pub dn_dxi: [f64; 8],
    pub dn_deta: [f64; 8],
}

/// Evaluates `Quad8` serendipity shape functions `N_a(xi, eta)` and reference derivatives.
pub fn quad8_shape(xi: f64, eta: f64) -> Quad8Shape {
    const CORNERS: [(f64, f64); 4] = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let mut n = [0.0; 8];
    let mut dn_dxi = [0.0; 8];
    let mut dn_deta = [0.0; 8];

    // Corners 0..4
    for (a, &(cx, cy)) in CORNERS.iter().enumerate() {
        let fx = 1.0 + cx * xi;
        let fy = 1.0 + cy * eta;
        let lin = cx * xi + cy * eta - 1.0;
        n[a] = 0.25 * fx * fy * lin;
        dn_dxi[a] = 0.25 * cx * fy * (2.0 * cx * xi + cy * eta);
        dn_deta[a] = 0.25 * cy * fx * (cx * xi + 2.0 * cy * eta);
    }

    // Mid-sides 4..8: (0,-1), (+1,0), (0,+1), (-1,0)
    let om_xi2 = 1.0 - xi * xi;
    let om_eta2 = 1.0 - eta * eta;

    n[4] = 0.5 * om_xi2 * (1.0 - eta);
    dn_dxi[4] = -xi * (1.0 - eta);
    dn_deta[4] = -0.5 * om_xi2;

    n[5] = 0.5 * (1.0 + xi) * om_eta2;
    dn_dxi[5] = 0.5 * om_eta2;
    dn_deta[5] = -(1.0 + xi) * eta;

    n[6] = 0.5 * om_xi2 * (1.0 + eta);
    dn_dxi[6] = -xi * (1.0 + eta);
    dn_deta[6] = 0.5 * om_xi2;

    n[7] = 0.5 * (1.0 - xi) * om_eta2;
    dn_dxi[7] = -0.5 * om_eta2;
    dn_deta[7] = -(1.0 - xi) * eta;

    Quad8Shape { n, dn_dxi, dn_deta }
}

/// Evaluated physical geometry, Jacobian, and `3 x 16` `B` matrix at a `Quad8` point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quad8GeometryAtPoint {
    pub coords: [f64; 2],
    pub n: [f64; 8],
    pub jacobian: [[f64; 2]; 2],
    pub det_j: f64,
    pub dn_dx: [f64; 8],
    pub dn_dy: [f64; 8],
    pub b: [[f64; 16]; 3],
}

/// Evaluates `Quad8` geometry, Jacobian, and `3 x 16` `B` matrix at `(xi, eta)`.
///
/// Rejects `det(J) <= 0` with `DomainErrorCode::NegativeJacobian` attaching `external_elem_id`.
pub fn quad8_geometry_at(
    node_coords: &[[f64; 2]; 8],
    xi: f64,
    eta: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    gauss_point: Option<usize>,
) -> KernelResult<Quad8GeometryAtPoint> {
    if !xi.is_finite()
        || !eta.is_finite()
        || node_coords.iter().any(|p| !p[0].is_finite() || !p[1].is_finite())
    {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite coordinate or natural coordinate in Quad8 geometry evaluation",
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

    let shape = quad8_shape(xi, eta);
    let mut x = 0.0;
    let mut y = 0.0;
    let mut j00 = 0.0;
    let mut j01 = 0.0;
    let mut j10 = 0.0;
    let mut j11 = 0.0;

    for a in 0..8 {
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
            "Non-finite Jacobian determinant in Quad8 element",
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
                "Non-positive Jacobian determinant ({det_j}) in Quad8 element (internal {:?}, external {:?})",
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

    let mut dn_dx = [0.0; 8];
    let mut dn_dy = [0.0; 8];
    let mut b = [[0.0; 16]; 3];
    for a in 0..8 {
        let dx = inv00 * shape.dn_dxi[a] + inv01 * shape.dn_deta[a];
        let dy = inv10 * shape.dn_dxi[a] + inv11 * shape.dn_deta[a];
        dn_dx[a] = dx;
        dn_dy[a] = dy;
        b[0][2 * a] = dx;
        b[1][2 * a + 1] = dy;
        b[2][2 * a] = dy;
        b[2][2 * a + 1] = dx;
    }

    Ok(Quad8GeometryAtPoint {
        coords: [x, y],
        n: shape.n,
        jacobian: [[j00, j01], [j10, j11]],
        det_j,
        dn_dx,
        dn_dy,
        b,
    })
}

/// Evaluates `Quad8` geometry at all 9 canonical 3x3 Gauss-Legendre points.
pub fn quad8_gauss_points(
    node_coords: &[[f64; 2]; 8],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[Quad8GeometryAtPoint; 9]> {
    let mut out = Vec::with_capacity(9);
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        out.push(quad8_geometry_at(
            node_coords,
            xi,
            eta,
            elem_id,
            external_elem_id,
            Some(gp),
        )?);
    }
    Ok(out.try_into().expect("exactly 9 Gauss points"))
}

/// Computes the 6-component `EngineeringStrain` (`[ε_xx, ε_yy, 0, γ_xy, 0, 0]`) from `B * u_e`.
pub fn quad8_strain_at(b: &[[f64; 16]; 3], u_e: &[f64; 16]) -> EngineeringStrain {
    let mut exx = 0.0;
    let mut eyy = 0.0;
    let mut gxy = 0.0;
    for j in 0..16 {
        exx += b[0][j] * u_e[j];
        eyy += b[1][j] * u_e[j];
        gxy += b[2][j] * u_e[j];
    }
    EngineeringStrain::from_components(exx, eyy, 0.0, gxy, 0.0, 0.0)
}

/// Integrates the `16 x 16` `Quad8` element stiffness matrix `K_e = Σ_gp (B^T D_2d B) * w * det(J) * t`.
pub fn quad8_element_stiffness(
    gauss: &[Quad8GeometryAtPoint; 9],
    tangents_6x6: &[[f64; 36]; 9],
    thickness: f64,
    require_symmetric: bool,
) -> KernelResult<([[f64; 16]; 16], bool)> {
    if !thickness.is_finite() || thickness <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Quad8 thickness must be finite and > 0, got {thickness}"),
        ));
    }

    let mut d_list = [[[0.0; 3]; 3]; 9];
    let mut all_sym = true;
    for gp in 0..9 {
        let d = extract_in_plane_tangent_3x3(&tangents_6x6[gp]);
        if d.iter().flatten().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                "Non-finite tangent entry in Quad8 stiffness integration",
            ));
        }
        let s = d.iter().flatten().map(|v| v.abs()).fold(1.0_f64, f64::max);
        let sym = (d[0][1] - d[1][0]).abs() <= 1e-13 * s
            && (d[0][2] - d[2][0]).abs() <= 1e-13 * s
            && (d[1][2] - d[2][1]).abs() <= 1e-13 * s;
        if require_symmetric && !sym {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                "Unsymmetric constitutive tangent cannot be assembled into symmetric storage",
            ));
        }
        all_sym &= sym;
        d_list[gp] = d;
    }

    let mut ke = [[0.0; 16]; 16];
    for gp in 0..9 {
        let g = &gauss[gp];
        let d = &d_list[gp];
        let dv = QUAD8_GAUSS_WEIGHTS[gp] * g.det_j * thickness;
        let b = &g.b;

        let mut db = [[0.0; 16]; 3];
        for r in 0..3 {
            for j in 0..16 {
                db[r][j] = d[r][0] * b[0][j] + d[r][1] * b[1][j] + d[r][2] * b[2][j];
            }
        }

        if all_sym {
            for i in 0..16 {
                for j in 0..=i {
                    ke[i][j] += (b[0][i] * db[0][j] + b[1][i] * db[1][j] + b[2][i] * db[2][j]) * dv;
                }
            }
        } else {
            for i in 0..16 {
                for j in 0..16 {
                    ke[i][j] += (b[0][i] * db[0][j] + b[1][i] * db[1][j] + b[2][i] * db[2][j]) * dv;
                }
            }
        }
    }

    if all_sym {
        for i in 0..16 {
            for j in 0..i {
                ke[j][i] = ke[i][j];
            }
        }
    }

    Ok((ke, all_sym))
}

/// Integrates the `16`-DOF `Quad8` element internal force vector `f_int_e = Σ_gp (B^T σ_2d) * w * det(J) * t`.
pub fn quad8_element_internal_forces(
    gauss: &[Quad8GeometryAtPoint; 9],
    stresses: &[Stress; 9],
    thickness: f64,
) -> [f64; 16] {
    let mut f_int = [0.0; 16];
    for gp in 0..9 {
        let g = &gauss[gp];
        let s = stresses[gp].0;
        let dv = QUAD8_GAUSS_WEIGHTS[gp] * g.det_j * thickness;
        for i in 0..16 {
            f_int[i] += (g.b[0][i] * s[0] + g.b[1][i] * s[1] + g.b[2][i] * s[3]) * dv;
        }
    }
    f_int
}

/// Integrates consistent `Quad8` body forces `f_body_e = Σ_gp (N^T b) * w * det(J) * t`.
pub fn quad8_element_body_forces(
    gauss: &[Quad8GeometryAtPoint; 9],
    body_force_per_vol: [f64; 2],
    thickness: f64,
) -> [f64; 16] {
    let mut f = [0.0; 16];
    for gp in 0..9 {
        let g = &gauss[gp];
        let dv = QUAD8_GAUSS_WEIGHTS[gp] * g.det_j * thickness;
        for a in 0..8 {
            let w = g.n[a] * dv;
            f[2 * a] += w * body_force_per_vol[0];
            f[2 * a + 1] += w * body_force_per_vol[1];
        }
    }
    f
}

/// Integrates consistent nodal forces `[fx0, fy0, fx1, fy1, fx_mid, fy_mid]` along a curved
/// 3-node quadratic 2D edge `[p0, p1, p_mid]` (matching VTK `Quad8` face order `[corner0, corner1, mid]`)
/// for quadratically interpolated nodal tractions `[t0, t1, t_mid]`.
pub fn quad8_edge_traction_quadratic(
    edge_coords: &[[f64; 2]; 3],
    edge_tractions: &[[f64; 2]; 3],
    thickness: f64,
) -> KernelResult<[f64; 6]> {
    if !thickness.is_finite()
        || edge_coords.iter().any(|p| !p[0].is_finite() || !p[1].is_finite())
        || edge_tractions.iter().any(|t| !t[0].is_finite() || !t[1].is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite input in quad8_edge_traction_quadratic",
        ));
    }
    if thickness <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Quad8 edge thickness must be > 0, got {thickness}"),
        ));
    }

    let mut f = [0.0; 6];
    for (gp, &s) in GAUSS_1D_3PT_NODES.iter().enumerate() {
        // VTK order: node 0 at s = -1, node 1 at s = +1, node 2 (mid) at s = 0
        let m = [0.5 * s * (s - 1.0), 0.5 * s * (s + 1.0), 1.0 - s * s];
        let dm = [s - 0.5, s + 0.5, -2.0 * s];

        let mut dx_ds = 0.0;
        let mut dy_ds = 0.0;
        let mut tx = 0.0;
        let mut ty = 0.0;
        for a in 0..3 {
            dx_ds += dm[a] * edge_coords[a][0];
            dy_ds += dm[a] * edge_coords[a][1];
            tx += m[a] * edge_tractions[a][0];
            ty += m[a] * edge_tractions[a][1];
        }
        let jac_1d = (dx_ds * dx_ds + dy_ds * dy_ds).sqrt();
        if !jac_1d.is_finite() || jac_1d <= 0.0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                "Degenerate zero-length curved Quad8 edge in traction integration",
            ));
        }
        let w_ds = GAUSS_1D_3PT_WEIGHTS[gp] * jac_1d * thickness;
        for a in 0..3 {
            f[2 * a] += m[a] * tx * w_ds;
            f[2 * a + 1] += m[a] * ty * w_ds;
        }
    }
    Ok(f)
}

/// Integrates consistent nodal forces for uniform traction on a curved 3-node `Quad8` edge.
pub fn quad8_edge_traction_uniform(
    edge_coords: &[[f64; 2]; 3],
    traction: [f64; 2],
    thickness: f64,
) -> KernelResult<[f64; 6]> {
    quad8_edge_traction_quadratic(edge_coords, &[traction; 3], thickness)
}

/// Integrates consistent nodal forces `[fx0, fy0, fx1, fy1, fx_mid, fy_mid]` for uniform
/// inward pressure `p` along a counter-clockwise curved 3-node `Quad8` edge `[p0, p1, p_mid]`.
///
/// Uses the exact curved outward normal vector `n ds = (dy/ds, -dx/ds) ds`, so `t ds = -p * (dy/ds, -dx/ds) ds`.
pub fn quad8_edge_pressure(
    edge_coords: &[[f64; 2]; 3],
    pressure: f64,
    thickness: f64,
) -> KernelResult<[f64; 6]> {
    if !pressure.is_finite()
        || !thickness.is_finite()
        || edge_coords.iter().any(|p| !p[0].is_finite() || !p[1].is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite input in quad8_edge_pressure",
        ));
    }
    if thickness <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Quad8 edge thickness must be > 0, got {thickness}"),
        ));
    }

    let mut f = [0.0; 6];
    for (gp, &s) in GAUSS_1D_3PT_NODES.iter().enumerate() {
        let m = [0.5 * s * (s - 1.0), 0.5 * s * (s + 1.0), 1.0 - s * s];
        let dm = [s - 0.5, s + 0.5, -2.0 * s];

        let mut dx_ds = 0.0;
        let mut dy_ds = 0.0;
        for a in 0..3 {
            dx_ds += dm[a] * edge_coords[a][0];
            dy_ds += dm[a] * edge_coords[a][1];
        }
        let jac_1d = (dx_ds * dx_ds + dy_ds * dy_ds).sqrt();
        if !jac_1d.is_finite() || jac_1d <= 0.0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                "Degenerate zero-length curved Quad8 edge in pressure integration",
            ));
        }
        let w = GAUSS_1D_3PT_WEIGHTS[gp] * thickness;
        // Outward normal vector * ds = (dy_ds, -dx_ds); inward pressure = -p * (dy_ds, -dx_ds)
        let fx_ds = -pressure * dy_ds * w;
        let fy_ds = pressure * dx_ds * w;
        for a in 0..3 {
            f[2 * a] += m[a] * fx_ds;
            f[2 * a + 1] += m[a] * fy_ds;
        }
    }
    Ok(f)
}
