//! 6-node quadratic isoparametric triangular element (`Tri6`, VTK canonical ordering):
//! - Corners: `0=(0,0)`, `1=(1,0)`, `2=(0,1)`
//! - Midsides: `3=(0.5,0)` (edge 0-1), `4=(0.5,0.5)` (edge 1-2), `5=(0,0.5)` (edge 2-0)
//!
//! Uses 3-point symmetric degree-2 Gauss quadrature for 2D solid stiffness/internal forces/body
//! forces and 6-point degree-4 quadrature for higher-order integration (mass / drilling).

use kernel::telemetry::KernelResult;
use continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use fem_ir::ElemId;

use crate::quad4::extract_in_plane_tangent_3x3;
use crate::quad8::{GAUSS_1D_3PT_NODES, GAUSS_1D_3PT_WEIGHTS};

const DEGENERATE_JACOBIAN_TOL: f64 = 1e-15;

/// 3-point symmetric Gauss quadrature on the reference triangle `(r, s)` with `r >= 0, s >= 0, r+s <= 1`.
/// Weights sum to `0.5` (area of the reference triangle).
pub const TRI6_GAUSS_POINTS: [(f64, f64); 3] = [
    (1.0 / 6.0, 1.0 / 6.0),
    (2.0 / 3.0, 1.0 / 6.0),
    (1.0 / 6.0, 2.0 / 3.0),
];

/// Weights for 3-point triangle quadrature (sum = 0.5).
pub const TRI6_GAUSS_WEIGHTS: [f64; 3] = [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0];

/// 6-point symmetric degree-4 Dunavant quadrature on the reference triangle `(r, s)`.
/// Weights sum to `0.5` (area of the reference triangle).
pub const TRI6_GAUSS_6PT_POINTS: [(f64, f64); 6] = {
    const A1: f64 = 0.445_948_490_915_965;
    const B1: f64 = 1.0 - 2.0 * A1;
    const A2: f64 = 0.091_576_213_509_771;
    const B2: f64 = 1.0 - 2.0 * A2;
    [
        (A1, A1),
        (B1, A1),
        (A1, B1),
        (A2, A2),
        (B2, A2),
        (A2, B2),
    ]
};

/// Weights for 6-point degree-4 Dunavant triangle quadrature (sum = 0.5).
pub const TRI6_GAUSS_6PT_WEIGHTS: [f64; 6] = {
    const W1: f64 = 0.111_690_794_839_005_5; // 0.223381589678011 * 0.5
    const W2: f64 = 0.054_975_871_827_661;   // 0.109951743655322 * 0.5
    [W1, W1, W1, W2, W2, W2]
};

/// Reference shape functions and parametric derivatives of `Tri6` at `(r, s)`.
#[derive(Debug, Clone, Copy)]
pub struct Tri6Shape {
    pub n: [f64; 6],
    pub dn_dr: [f64; 6],
    pub dn_ds: [f64; 6],
}

/// Evaluates `Tri6` quadratic shape functions and parametric derivatives at `(r, s)`
/// where `L0 = 1 - r - s`, `L1 = r`, `L2 = s`.
#[inline]
pub fn tri6_shape(r: f64, s: f64) -> Tri6Shape {
    let l0 = 1.0 - r - s;
    let l1 = r;
    let l2 = s;

    let n = [
        l0 * (2.0 * l0 - 1.0),
        l1 * (2.0 * l1 - 1.0),
        l2 * (2.0 * l2 - 1.0),
        4.0 * l0 * l1,
        4.0 * l1 * l2,
        4.0 * l2 * l0,
    ];

    let dn_dr = [
        1.0 - 4.0 * l0,
        4.0 * l1 - 1.0,
        0.0,
        4.0 * (l0 - l1),
        4.0 * l2,
        -4.0 * l2,
    ];

    let dn_ds = [
        1.0 - 4.0 * l0,
        0.0,
        4.0 * l2 - 1.0,
        -4.0 * l1,
        4.0 * l1,
        4.0 * (l0 - l2),
    ];

    Tri6Shape { n, dn_dr, dn_ds }
}

/// Physical-space geometry and shape-function gradients at one point of a 2D `Tri6` element.
#[derive(Debug, Clone, Copy)]
pub struct Tri6GeometryAtPoint {
    pub shape: Tri6Shape,
    pub phys_xy: [f64; 2],
    pub det_j: f64,
    pub dn_dx: [f64; 6],
    pub dn_dy: [f64; 6],
}

/// Evaluates `Tri6` Jacobian, physical coordinates, and Cartesian gradients at `(r, s)`.
pub fn tri6_geometry_at(
    coords: &[[f64; 2]; 6],
    r: f64,
    s: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<Tri6GeometryAtPoint> {
    let shape = tri6_shape(r, s);
    let mut x = 0.0;
    let mut y = 0.0;
    let mut j00 = 0.0;
    let mut j01 = 0.0;
    let mut j10 = 0.0;
    let mut j11 = 0.0;
    for a in 0..6 {
        x += shape.n[a] * coords[a][0];
        y += shape.n[a] * coords[a][1];
        j00 += shape.dn_dr[a] * coords[a][0];
        j01 += shape.dn_dr[a] * coords[a][1];
        j10 += shape.dn_ds[a] * coords[a][0];
        j11 += shape.dn_ds[a] * coords[a][1];
    }
    let det_j = j00 * j11 - j01 * j10;
    if !det_j.is_finite() || det_j <= DEGENERATE_JACOBIAN_TOL {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NegativeJacobian,
            format!("Non-positive or degenerate Tri6 Jacobian ({det_j:.3e}) at ({r}, {s})"),
        );
        if let Some(eid) = elem_id {
            err = err.with_context_usize("elem_id", eid.0);
        }
        if let Some(ext) = external_elem_id {
            err = err.with_context_i64("external_elem_id", ext);
        }
        return Err(err);
    }
    let inv_det = 1.0 / det_j;
    let inv00 = j11 * inv_det;
    let inv01 = -j01 * inv_det;
    let inv10 = -j10 * inv_det;
    let inv11 = j00 * inv_det;

    let mut dn_dx = [0.0; 6];
    let mut dn_dy = [0.0; 6];
    for a in 0..6 {
        dn_dx[a] = inv00 * shape.dn_dr[a] + inv01 * shape.dn_ds[a];
        dn_dy[a] = inv10 * shape.dn_dr[a] + inv11 * shape.dn_ds[a];
    }

    Ok(Tri6GeometryAtPoint {
        shape,
        phys_xy: [x, y],
        det_j,
        dn_dx,
        dn_dy,
    })
}

/// Evaluates `Tri6` geometry at all 3 canonical Gauss points.
pub fn tri6_gauss_points(
    coords: &[[f64; 2]; 6],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[Tri6GeometryAtPoint; 3]> {
    Ok([
        tri6_geometry_at(
            coords,
            TRI6_GAUSS_POINTS[0].0,
            TRI6_GAUSS_POINTS[0].1,
            elem_id,
            external_elem_id,
        )?,
        tri6_geometry_at(
            coords,
            TRI6_GAUSS_POINTS[1].0,
            TRI6_GAUSS_POINTS[1].1,
            elem_id,
            external_elem_id,
        )?,
        tri6_geometry_at(
            coords,
            TRI6_GAUSS_POINTS[2].0,
            TRI6_GAUSS_POINTS[2].1,
            elem_id,
            external_elem_id,
        )?,
    ])
}

/// Computes engineering strain `[exx, eyy, 0, gxy, 0, 0]` at one point from 12 nodal DOFs.
#[inline]
pub fn tri6_strain_at(geom: &Tri6GeometryAtPoint, u_e: &[f64; 12]) -> EngineeringStrain {
    let mut exx = 0.0;
    let mut eyy = 0.0;
    let mut gxy = 0.0;
    for a in 0..6 {
        let ux = u_e[2 * a];
        let uy = u_e[2 * a + 1];
        exx += geom.dn_dx[a] * ux;
        eyy += geom.dn_dy[a] * uy;
        gxy += geom.dn_dy[a] * ux + geom.dn_dx[a] * uy;
    }
    EngineeringStrain([exx, eyy, 0.0, gxy, 0.0, 0.0])
}

/// Integrates the `12 x 12` 2D solid element stiffness matrix for `Tri6`.
pub fn tri6_element_stiffness(
    gps: &[Tri6GeometryAtPoint; 3],
    tangents_6x6: &[[f64; 36]; 3],
    thickness: f64,
    symmetrize: bool,
) -> KernelResult<[[f64; 12]; 12]> {
    if !thickness.is_finite() || thickness <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Tri6 thickness must be finite and positive, got {thickness}"),
        ));
    }
    let mut ke = [[0.0; 12]; 12];
    for gp in 0..3 {
        let d = extract_in_plane_tangent_3x3(&tangents_6x6[gp]);
        let w = gps[gp].det_j * TRI6_GAUSS_WEIGHTS[gp] * thickness;
        let g = &gps[gp];

        let mut b = [[0.0; 12]; 3];
        for a in 0..6 {
            b[0][2 * a] = g.dn_dx[a];
            b[1][2 * a + 1] = g.dn_dy[a];
            b[2][2 * a] = g.dn_dy[a];
            b[2][2 * a + 1] = g.dn_dx[a];
        }

        let mut db = [[0.0; 12]; 3];
        for r in 0..3 {
            for c in 0..12 {
                db[r][c] = d[r][0] * b[0][c] + d[r][1] * b[1][c] + d[r][2] * b[2][c];
            }
        }
        for i in 0..12 {
            for j in 0..12 {
                ke[i][j] += w * (b[0][i] * db[0][j] + b[1][i] * db[1][j] + b[2][i] * db[2][j]);
            }
        }
    }
    if symmetrize {
        for i in 0..12 {
            for j in (i + 1)..12 {
                let avg = 0.5 * (ke[i][j] + ke[j][i]);
                ke[i][j] = avg;
                ke[j][i] = avg;
            }
        }
    }
    Ok(ke)
}

/// Integrates consistent internal nodal forces `f_int = ∫ B^T σ t dA` for 2D `Tri6`.
pub fn tri6_element_internal_forces(
    gps: &[Tri6GeometryAtPoint; 3],
    stresses: &[Stress; 3],
    thickness: f64,
) -> [f64; 12] {
    let mut f = [0.0; 12];
    for gp in 0..3 {
        let g = &gps[gp];
        let w = g.det_j * TRI6_GAUSS_WEIGHTS[gp] * thickness;
        let sxx = stresses[gp].0[0];
        let syy = stresses[gp].0[1];
        let sxy = stresses[gp].0[3];
        for a in 0..6 {
            f[2 * a] += w * (g.dn_dx[a] * sxx + g.dn_dy[a] * sxy);
            f[2 * a + 1] += w * (g.dn_dy[a] * syy + g.dn_dx[a] * sxy);
        }
    }
    f
}

/// Integrates consistent body forces `f_b = ∫ N^T b t dA` for 2D `Tri6`.
pub fn tri6_element_body_forces(
    gps: &[Tri6GeometryAtPoint; 3],
    body_force: [f64; 2],
    thickness: f64,
) -> [f64; 12] {
    let mut f = [0.0; 12];
    for gp in 0..3 {
        let g = &gps[gp];
        let w = g.det_j * TRI6_GAUSS_WEIGHTS[gp] * thickness;
        for a in 0..6 {
            let nw = g.shape.n[a] * w;
            f[2 * a] += nw * body_force[0];
            f[2 * a + 1] += nw * body_force[1];
        }
    }
    f
}

/// Consistent 6-DOF nodal load vector on a 3-node quadratic 2D edge `[p0, p1, p_mid]`
/// under uniform traction `t = [tx, ty]`.
pub fn tri6_edge_traction_uniform(
    edge_coords: [[f64; 2]; 3],
    traction: [f64; 2],
    thickness: f64,
) -> KernelResult<[f64; 6]> {
    tri6_edge_traction_quadratic(edge_coords, [traction, traction, traction], thickness)
}

/// Consistent 6-DOF nodal load vector on a 3-node quadratic 2D edge `[p0, p1, p_mid]`
/// under quadratically varying traction `[t0, t1, t_mid]` using 3-point 1D Gauss quadrature.
pub fn tri6_edge_traction_quadratic(
    edge_coords: [[f64; 2]; 3],
    edge_tractions: [[f64; 2]; 3],
    thickness: f64,
) -> KernelResult<[f64; 6]> {
    if !thickness.is_finite() || thickness <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Edge thickness must be finite and positive, got {thickness}"),
        ));
    }
    let mut f = [0.0; 6];
    for gp in 0..3 {
        let s = GAUSS_1D_3PT_NODES[gp];
        let wg = GAUSS_1D_3PT_WEIGHTS[gp];
        let n = [0.5 * s * (s - 1.0), 0.5 * s * (s + 1.0), 1.0 - s * s];
        let dn = [s - 0.5, s + 0.5, -2.0 * s];
        let dx = dn[0] * edge_coords[0][0] + dn[1] * edge_coords[1][0] + dn[2] * edge_coords[2][0];
        let dy = dn[0] * edge_coords[0][1] + dn[1] * edge_coords[1][1] + dn[2] * edge_coords[2][1];
        let ds = dx.hypot(dy);
        let tx = n[0] * edge_tractions[0][0] + n[1] * edge_tractions[1][0] + n[2] * edge_tractions[2][0];
        let ty = n[0] * edge_tractions[0][1] + n[1] * edge_tractions[1][1] + n[2] * edge_tractions[2][1];
        let w = ds * wg * thickness;
        for a in 0..3 {
            f[2 * a] += n[a] * tx * w;
            f[2 * a + 1] += n[a] * ty * w;
        }
    }
    Ok(f)
}
