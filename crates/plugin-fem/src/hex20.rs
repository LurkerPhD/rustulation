//! 3D 20-node serendipity hexahedron (`Hex20`) kinematics, 3x3x3 Gauss-Legendre quadrature,
//! stiffness, internal/body forces, and curved 8-node `Quad8` 3D face traction/pressure integration.
//!
//! Node and outward face ordering strictly follows canonical VTK `Hex20` order matching
//! `kits::variational::mesh::CellType::Hex20`:
//! - Corners `0..8`:          same as `Hex8`
//! - Bottom mid-edges `8..12`:  `(0,-1,-1), (1,0,-1), (0,1,-1), (-1,0,-1)`
//! - Top mid-edges `12..16`:    `(0,-1,1), (1,0,1), (0,1,1), (-1,0,1)`
//! - Vertical mid-edges `16..20`: `(-1,-1,0), (1,-1,0), (1,1,0), (-1,1,0)`
//! - Faces (`Quad8` `[v0, v1, v2, v3, m01, m12, m23, m30]`):
//!   `[0,3,2,1,11,10,9,8]`, `[4,5,6,7,12,13,14,15]`, `[0,1,5,4,8,17,12,16]`,
//!   `[1,2,6,5,9,18,13,17]`, `[2,3,7,6,10,19,14,18]`, `[3,0,4,7,11,16,15,19]`

use kernel::telemetry::KernelResult;
use kits::continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, EntityLocation, DOMAIN_FEM};
use kits::variational::ElemId;

use crate::quad4::quad4_shape;
use crate::quad8::{
    quad8_shape, GAUSS_1D_3PT_NODES, GAUSS_1D_3PT_WEIGHTS, QUAD8_GAUSS_POINTS, QUAD8_GAUSS_WEIGHTS,
};
use crate::tet4::{invert_3x3_jacobian, is_tangent_6x6_symmetric};

const HEX20_CORNER_SIGNS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Mid-edge node coordinates matching VTK `Hex20` indices `8..20`.
const HEX20_MID_COORDS: [[f64; 3]; 12] = [
    [0.0, -1.0, -1.0], // 8
    [1.0, 0.0, -1.0],  // 9
    [0.0, 1.0, -1.0],  // 10
    [-1.0, 0.0, -1.0], // 11
    [0.0, -1.0, 1.0],  // 12
    [1.0, 0.0, 1.0],   // 13
    [0.0, 1.0, 1.0],   // 14
    [-1.0, 0.0, 1.0],  // 15
    [-1.0, -1.0, 0.0], // 16
    [1.0, -1.0, 0.0],  // 17
    [1.0, 1.0, 0.0],   // 18
    [-1.0, 1.0, 0.0],  // 19
];

/// Returns the 27 canonical 3x3x3 Gauss-Legendre points and weights for `Hex20`.
pub fn hex20_gauss_rule() -> ([[f64; 3]; 27], [f64; 27]) {
    let mut pts = [[0.0; 3]; 27];
    let mut wts = [0.0; 27];
    let mut idx = 0;
    for k in 0..3 {
        for j in 0..3 {
            for i in 0..3 {
                pts[idx] = [
                    GAUSS_1D_3PT_NODES[i],
                    GAUSS_1D_3PT_NODES[j],
                    GAUSS_1D_3PT_NODES[k],
                ];
                wts[idx] =
                    GAUSS_1D_3PT_WEIGHTS[i] * GAUSS_1D_3PT_WEIGHTS[j] * GAUSS_1D_3PT_WEIGHTS[k];
                idx += 1;
            }
        }
    }
    (pts, wts)
}

/// Evaluated `Hex20` serendipity shape functions and reference derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hex20Shape {
    pub n: [f64; 20],
    pub dn_dxi: [f64; 20],
    pub dn_deta: [f64; 20],
    pub dn_dzeta: [f64; 20],
}

/// Evaluates `Hex20` serendipity shape functions `N_a(xi, eta, zeta)` and reference derivatives.
pub fn hex20_shape(xi: f64, eta: f64, zeta: f64) -> Hex20Shape {
    let mut n = [0.0; 20];
    let mut dn_dxi = [0.0; 20];
    let mut dn_deta = [0.0; 20];
    let mut dn_dzeta = [0.0; 20];

    // Corners 0..8
    for (a, &[cx, cy, cz]) in HEX20_CORNER_SIGNS.iter().enumerate() {
        let fx = 1.0 + cx * xi;
        let fy = 1.0 + cy * eta;
        let fz = 1.0 + cz * zeta;
        let lin = cx * xi + cy * eta + cz * zeta - 2.0;
        n[a] = 0.125 * fx * fy * fz * lin;
        dn_dxi[a] = 0.125 * cx * fy * fz * (lin + fx);
        dn_deta[a] = 0.125 * cy * fx * fz * (lin + fy);
        dn_dzeta[a] = 0.125 * cz * fx * fy * (lin + fz);
    }

    // Mid-edges 8..20
    let om_xi2 = 1.0 - xi * xi;
    let om_eta2 = 1.0 - eta * eta;
    let om_zeta2 = 1.0 - zeta * zeta;

    for (k, &[cx, cy, cz]) in HEX20_MID_COORDS.iter().enumerate() {
        let a = 8 + k;
        if cx == 0.0 {
            let fy = 1.0 + cy * eta;
            let fz = 1.0 + cz * zeta;
            n[a] = 0.25 * om_xi2 * fy * fz;
            dn_dxi[a] = -0.5 * xi * fy * fz;
            dn_deta[a] = 0.25 * om_xi2 * cy * fz;
            dn_dzeta[a] = 0.25 * om_xi2 * fy * cz;
        } else if cy == 0.0 {
            let fx = 1.0 + cx * xi;
            let fz = 1.0 + cz * zeta;
            n[a] = 0.25 * fx * om_eta2 * fz;
            dn_dxi[a] = 0.25 * cx * om_eta2 * fz;
            dn_deta[a] = -0.5 * eta * fx * fz;
            dn_dzeta[a] = 0.25 * fx * om_eta2 * cz;
        } else {
            let fx = 1.0 + cx * xi;
            let fy = 1.0 + cy * eta;
            n[a] = 0.25 * fx * fy * om_zeta2;
            dn_dxi[a] = 0.25 * cx * fy * om_zeta2;
            dn_deta[a] = 0.25 * fx * cy * om_zeta2;
            dn_dzeta[a] = -0.5 * zeta * fx * fy;
        }
    }

    Hex20Shape {
        n,
        dn_dxi,
        dn_deta,
        dn_dzeta,
    }
}

/// Evaluated physical geometry, Jacobian, and `6 x 60` `B` matrix at a `Hex20` point.
#[derive(Debug, Clone, PartialEq)]
pub struct Hex20GeometryAtPoint {
    pub coords: [f64; 3],
    pub n: [f64; 20],
    pub jacobian: [[f64; 3]; 3],
    pub det_j: f64,
    pub dn_dx: [f64; 20],
    pub dn_dy: [f64; 20],
    pub dn_dz: [f64; 20],
    pub b: [[f64; 60]; 6],
}

/// Evaluates `Hex20` geometry, Jacobian, and `6 x 60` `B` matrix at `(xi, eta, zeta)`.
///
/// Rejects `det(J) <= 0` with `DomainErrorCode::NegativeJacobian` attaching `external_elem_id`.
pub fn hex20_geometry_at(
    node_coords: &[[f64; 3]; 20],
    xi: f64,
    eta: f64,
    zeta: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    gauss_point: Option<usize>,
) -> KernelResult<Hex20GeometryAtPoint> {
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
            "Non-finite coordinate or natural coordinate in Hex20 geometry evaluation",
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

    let shape = hex20_shape(xi, eta, zeta);
    let mut coords = [0.0; 3];
    let mut j = [[0.0; 3]; 3];
    for a in 0..20 {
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
            "Non-finite Jacobian determinant in Hex20 element",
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
                "Non-positive Jacobian determinant ({det_j}) in Hex20 element (internal {:?}, external {:?})",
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

    let mut dn_dx = [0.0; 20];
    let mut dn_dy = [0.0; 20];
    let mut dn_dz = [0.0; 20];
    let mut b = [[0.0; 60]; 6];

    for a in 0..20 {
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

    Ok(Hex20GeometryAtPoint {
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

/// Evaluates `Hex20` geometry at all 27 canonical 3x3x3 Gauss-Legendre points.
pub fn hex20_gauss_points(
    node_coords: &[[f64; 3]; 20],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<Vec<Hex20GeometryAtPoint>> {
    let (pts, _) = hex20_gauss_rule();
    let mut out = Vec::with_capacity(27);
    for (gp, &[xi, eta, zeta]) in pts.iter().enumerate() {
        out.push(hex20_geometry_at(
            node_coords,
            xi,
            eta,
            zeta,
            elem_id,
            external_elem_id,
            Some(gp),
        )?);
    }
    Ok(out)
}

/// Computes the 6-component 3D `EngineeringStrain` from `B * u_e`.
pub fn hex20_strain_at(b: &[[f64; 60]; 6], u_e: &[f64; 60]) -> EngineeringStrain {
    let mut eps = [0.0; 6];
    for r in 0..6 {
        let mut sum = 0.0;
        for c in 0..60 {
            sum += b[r][c] * u_e[c];
        }
        eps[r] = sum;
    }
    EngineeringStrain(eps)
}

/// Integrates the `60 x 60` `Hex20` element stiffness matrix `K_e = Σ_gp (B^T D B) * w * det(J)`.
pub fn hex20_element_stiffness(
    gauss: &[Hex20GeometryAtPoint],
    tangents_6x6: &[[f64; 36]],
    require_symmetric: bool,
) -> KernelResult<([[f64; 60]; 60], bool)> {
    debug_assert_eq!(gauss.len(), 27);
    debug_assert_eq!(tangents_6x6.len(), 27);

    let (_, weights) = hex20_gauss_rule();
    let mut all_sym = true;
    for d in tangents_6x6 {
        if d.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                "Non-finite tangent entry in Hex20 stiffness integration",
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

    let mut ke = [[0.0; 60]; 60];
    for gp in 0..27 {
        let g = &gauss[gp];
        let d = &tangents_6x6[gp];
        let dv = weights[gp] * g.det_j;
        let b = &g.b;

        let mut db = [[0.0; 60]; 6];
        for r in 0..6 {
            for j in 0..60 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * r + k] * b[k][j];
                }
                db[r][j] = sum;
            }
        }

        if all_sym {
            for i in 0..60 {
                for j in 0..=i {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][i] * db[r][j];
                    }
                    ke[i][j] += sum * dv;
                }
            }
        } else {
            for i in 0..60 {
                for j in 0..60 {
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
        for i in 0..60 {
            for j in 0..i {
                ke[j][i] = ke[i][j];
            }
        }
    }

    Ok((ke, all_sym))
}

/// Integrates the `60`-DOF `Hex20` element internal force vector `f_int_e = Σ_gp (B^T σ) * w * det(J)`.
pub fn hex20_element_internal_forces(
    gauss: &[Hex20GeometryAtPoint],
    stresses: &[Stress],
) -> [f64; 60] {
    debug_assert_eq!(gauss.len(), 27);
    debug_assert_eq!(stresses.len(), 27);
    let (_, weights) = hex20_gauss_rule();
    let mut f_int = [0.0; 60];
    for gp in 0..27 {
        let g = &gauss[gp];
        let dv = weights[gp] * g.det_j;
        let s = &stresses[gp].0;
        for i in 0..60 {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += g.b[r][i] * s[r];
            }
            f_int[i] += sum * dv;
        }
    }
    f_int
}

/// Integrates consistent 3D `Hex20` body forces `f_body_e = Σ_gp (N^T b) * w * det(J)`.
pub fn hex20_element_body_forces(
    gauss: &[Hex20GeometryAtPoint],
    body_force_per_vol: [f64; 3],
) -> [f64; 60] {
    debug_assert_eq!(gauss.len(), 27);
    let (_, weights) = hex20_gauss_rule();
    let mut f = [0.0; 60];
    for gp in 0..27 {
        let g = &gauss[gp];
        let dv = weights[gp] * g.det_j;
        for a in 0..20 {
            let w = g.n[a] * dv;
            f[3 * a] += w * body_force_per_vol[0];
            f[3 * a + 1] += w * body_force_per_vol[1];
            f[3 * a + 2] += w * body_force_per_vol[2];
        }
    }
    f
}

fn quad8_face_3d_area_vec(
    face_coords: &[[f64; 3]; 8],
    r: f64,
    s: f64,
) -> KernelResult<([f64; 8], [f64; 3], f64)> {
    let shape = quad8_shape(r, s);
    let mut dx_dr = [0.0; 3];
    let mut dx_ds = [0.0; 3];
    for a in 0..8 {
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
            "Degenerate zero-area 3D Quad8 face in surface integration",
        ));
    }
    Ok((shape.n, da_vec, da))
}

/// Integrates consistent nodal forces (`[f64; 24]`) for bilinearly varying corner tractions
/// `[t0, t1, t2, t3]` on a 3D `Quad8` face `[v0, v1, v2, v3, m01, m12, m23, m30]`.
pub fn quad8_face_3d_traction_bilinear(
    face_coords: &[[f64; 3]; 8],
    corner_tractions: &[[f64; 3]; 4],
) -> KernelResult<[f64; 24]> {
    if corner_tractions
        .iter()
        .any(|t| !t[0].is_finite() || !t[1].is_finite() || !t[2].is_finite())
        || face_coords
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite input in quad8_face_3d_traction_bilinear",
        ));
    }
    let mut f = [0.0; 24];
    for (gp, &(r, s)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let (n, _, da) = quad8_face_3d_area_vec(face_coords, r, s)?;
        let q4 = quad4_shape(r, s);
        let mut t_gp = [0.0; 3];
        for c in 0..4 {
            for k in 0..3 {
                t_gp[k] += q4.n[c] * corner_tractions[c][k];
            }
        }
        let w_da = QUAD8_GAUSS_WEIGHTS[gp] * da;
        for a in 0..8 {
            let factor = n[a] * w_da;
            f[3 * a] += factor * t_gp[0];
            f[3 * a + 1] += factor * t_gp[1];
            f[3 * a + 2] += factor * t_gp[2];
        }
    }
    Ok(f)
}

/// Integrates consistent nodal forces (`[f64; 24]`) for quadratically varying nodal tractions
/// `[t0..t7]` on a 3D `Quad8` face `[v0, v1, v2, v3, m01, m12, m23, m30]`.
pub fn quad8_face_3d_traction_quadratic(
    face_coords: &[[f64; 3]; 8],
    nodal_tractions: &[[f64; 3]; 8],
) -> KernelResult<[f64; 24]> {
    if nodal_tractions
        .iter()
        .any(|t| !t[0].is_finite() || !t[1].is_finite() || !t[2].is_finite())
        || face_coords
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite input in quad8_face_3d_traction_quadratic",
        ));
    }
    let mut f = [0.0; 24];
    for (gp, &(r, s)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let (n, _, da) = quad8_face_3d_area_vec(face_coords, r, s)?;
        let mut t_gp = [0.0; 3];
        for b in 0..8 {
            for k in 0..3 {
                t_gp[k] += n[b] * nodal_tractions[b][k];
            }
        }
        let w_da = QUAD8_GAUSS_WEIGHTS[gp] * da;
        for a in 0..8 {
            let factor = n[a] * w_da;
            f[3 * a] += factor * t_gp[0];
            f[3 * a + 1] += factor * t_gp[1];
            f[3 * a + 2] += factor * t_gp[2];
        }
    }
    Ok(f)
}

/// Integrates consistent nodal forces (`[f64; 24]`) for uniform traction on a 3D `Quad8` face
/// `[v0, v1, v2, v3, m01, m12, m23, m30]`.
pub fn quad8_face_3d_traction_uniform(
    face_coords: &[[f64; 3]; 8],
    traction: [f64; 3],
) -> KernelResult<[f64; 24]> {
    quad8_face_3d_traction_bilinear(face_coords, &[traction; 4])
}

/// Integrates consistent nodal forces (`[f64; 24]`) for uniform inward pressure `p` on a
/// right-hand outward-oriented 3D `Quad8` face (exact even on curved quadratic faces).
pub fn quad8_face_3d_pressure(
    face_coords: &[[f64; 3]; 8],
    pressure: f64,
) -> KernelResult<[f64; 24]> {
    if !pressure.is_finite()
        || face_coords
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite input in quad8_face_3d_pressure",
        ));
    }
    let mut f = [0.0; 24];
    for (gp, &(r, s)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let (n, da_vec, _) = quad8_face_3d_area_vec(face_coords, r, s)?;
        let w = QUAD8_GAUSS_WEIGHTS[gp];
        for a in 0..8 {
            let factor = -pressure * n[a] * w;
            f[3 * a] += factor * da_vec[0];
            f[3 * a + 1] += factor * da_vec[1];
            f[3 * a + 2] += factor * da_vec[2];
        }
    }
    Ok(f)
}
