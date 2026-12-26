//! 2D 3-node linear triangle (`Tri3`) kinematics, 1-point Gauss quadrature,
//! stiffness, internal force, and body force integration.
//!
//! Node and outward edge ordering follows canonical VTK `Tri3` order matching
//! `kits::variational::mesh::CellType::Tri3`:
//! - Node 0: `(0, 0)`
//! - Node 1: `(1, 0)`
//! - Node 2: `(0, 1)`
//!
//! Element DOF ordering is `[u_x0, u_y0, u_x1, u_y1, u_x2, u_y2]` (6 DOFs).

use kernel::telemetry::KernelResult;
use kits::continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, EntityLocation, DOMAIN_FEM};
use kits::variational::ElemId;

use crate::quad4::extract_in_plane_tangent_3x3;

/// 1-point Gauss centroid natural coordinates `(xi, eta)` for `Tri3`.
pub const TRI3_GAUSS_POINT: (f64, f64) = (1.0 / 3.0, 1.0 / 3.0);

/// Reference triangle area weight (`0.5`).
pub const TRI3_GAUSS_WEIGHT: f64 = 0.5;

/// Evaluated `Tri3` linear shape functions and constant reference derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tri3Shape {
    pub n: [f64; 3],
    pub dn_dxi: [f64; 3],
    pub dn_deta: [f64; 3],
}

/// Evaluates `Tri3` shape functions `N_a(xi, eta)` and reference derivatives.
pub fn tri3_shape(xi: f64, eta: f64) -> Tri3Shape {
    Tri3Shape {
        n: [1.0 - xi - eta, xi, eta],
        dn_dxi: [-1.0, 1.0, 0.0],
        dn_deta: [-1.0, 0.0, 1.0],
    }
}

/// Evaluated physical geometry, Jacobian, area, and `3 x 6` `B` matrix for `Tri3`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tri3GeometryAtPoint {
    pub coords: [f64; 2],
    pub n: [f64; 3],
    pub jacobian: [[f64; 2]; 2],
    pub det_j: f64,
    pub area: f64,
    pub dn_dx: [f64; 3],
    pub dn_dy: [f64; 3],
    pub b: [[f64; 6]; 3],
}

/// Evaluates `Tri3` geometry, Jacobian, and `3 x 6` `B` matrix at `(xi, eta)`.
///
/// Rejects `det(J) <= 0` with `DomainErrorCode::NegativeJacobian` attaching `external_elem_id`.
pub fn tri3_geometry_at(
    node_coords: &[[f64; 2]; 3],
    xi: f64,
    eta: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    gauss_point: Option<usize>,
) -> KernelResult<Tri3GeometryAtPoint> {
    if !xi.is_finite()
        || !eta.is_finite()
        || node_coords.iter().any(|p| !p[0].is_finite() || !p[1].is_finite())
    {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite coordinate or natural coordinate in Tri3 geometry evaluation",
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

    let shape = tri3_shape(xi, eta);
    let mut x = 0.0;
    let mut y = 0.0;
    let mut j00 = 0.0;
    let mut j01 = 0.0;
    let mut j10 = 0.0;
    let mut j11 = 0.0;
    for a in 0..3 {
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
            "Non-finite Jacobian determinant in Tri3 element",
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
                "Non-positive Jacobian determinant ({det_j}) in Tri3 element (internal {:?}, external {:?})",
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

    let mut dn_dx = [0.0; 3];
    let mut dn_dy = [0.0; 3];
    let mut b = [[0.0; 6]; 3];
    for a in 0..3 {
        let dx = inv00 * shape.dn_dxi[a] + inv01 * shape.dn_deta[a];
        let dy = inv10 * shape.dn_dxi[a] + inv11 * shape.dn_deta[a];
        dn_dx[a] = dx;
        dn_dy[a] = dy;
        b[0][2 * a] = dx;
        b[1][2 * a + 1] = dy;
        b[2][2 * a] = dy;
        b[2][2 * a + 1] = dx;
    }

    Ok(Tri3GeometryAtPoint {
        coords: [x, y],
        n: shape.n,
        jacobian: [[j00, j01], [j10, j11]],
        det_j,
        area: TRI3_GAUSS_WEIGHT * det_j,
        dn_dx,
        dn_dy,
        b,
    })
}

/// Evaluates `Tri3` geometry at the canonical 1-point centroid `(1/3, 1/3)`.
pub fn tri3_gauss_point(
    node_coords: &[[f64; 2]; 3],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<Tri3GeometryAtPoint> {
    tri3_geometry_at(
        node_coords,
        TRI3_GAUSS_POINT.0,
        TRI3_GAUSS_POINT.1,
        elem_id,
        external_elem_id,
        Some(0),
    )
}

/// Computes the 6-component `EngineeringStrain` (`[ε_xx, ε_yy, 0, γ_xy, 0, 0]`) from `B * u_e`.
pub fn tri3_strain_at(b: &[[f64; 6]; 3], u_e: &[f64; 6]) -> EngineeringStrain {
    let mut exx = 0.0;
    let mut eyy = 0.0;
    let mut gxy = 0.0;
    for j in 0..6 {
        exx += b[0][j] * u_e[j];
        eyy += b[1][j] * u_e[j];
        gxy += b[2][j] * u_e[j];
    }
    EngineeringStrain::from_components(exx, eyy, 0.0, gxy, 0.0, 0.0)
}

/// Integrates the `6 x 6` `Tri3` element stiffness matrix `K_e = (B^T D_2d B) * Area * thickness`.
pub fn tri3_element_stiffness(
    gauss: &Tri3GeometryAtPoint,
    tangent_6x6: &[f64; 36],
    thickness: f64,
    require_symmetric: bool,
) -> KernelResult<([[f64; 6]; 6], bool)> {
    if !thickness.is_finite() || thickness <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Tri3 thickness must be finite and > 0, got {thickness}"),
        ));
    }
    let d = extract_in_plane_tangent_3x3(tangent_6x6);
    if d.iter().flatten().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite tangent entry in Tri3 stiffness integration",
        ));
    }
    let scale = d.iter().flatten().map(|v| v.abs()).fold(1.0_f64, f64::max);
    let is_sym = (d[0][1] - d[1][0]).abs() <= 1e-13 * scale
        && (d[0][2] - d[2][0]).abs() <= 1e-13 * scale
        && (d[1][2] - d[2][1]).abs() <= 1e-13 * scale;
    if require_symmetric && !is_sym {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            "Unsymmetric constitutive tangent cannot be assembled into symmetric storage",
        ));
    }

    let dv = gauss.area * thickness;
    let b = &gauss.b;
    let mut db = [[0.0; 6]; 3];
    for r in 0..3 {
        for j in 0..6 {
            db[r][j] = d[r][0] * b[0][j] + d[r][1] * b[1][j] + d[r][2] * b[2][j];
        }
    }

    let mut ke = [[0.0; 6]; 6];
    if is_sym {
        for i in 0..6 {
            for j in 0..=i {
                ke[i][j] = (b[0][i] * db[0][j] + b[1][i] * db[1][j] + b[2][i] * db[2][j]) * dv;
            }
        }
        for i in 0..6 {
            for j in 0..i {
                ke[j][i] = ke[i][j];
            }
        }
    } else {
        for i in 0..6 {
            for j in 0..6 {
                ke[i][j] = (b[0][i] * db[0][j] + b[1][i] * db[1][j] + b[2][i] * db[2][j]) * dv;
            }
        }
    }
    Ok((ke, is_sym))
}

/// Integrates the `6`-DOF `Tri3` element internal force vector `f_int_e = (B^T σ_2d) * Area * t`.
pub fn tri3_element_internal_forces(
    gauss: &Tri3GeometryAtPoint,
    stress: &Stress,
    thickness: f64,
) -> [f64; 6] {
    let mut f_int = [0.0; 6];
    let dv = gauss.area * thickness;
    let sxx = stress.0[0];
    let syy = stress.0[1];
    let sxy = stress.0[3];
    for i in 0..6 {
        f_int[i] = (gauss.b[0][i] * sxx + gauss.b[1][i] * syy + gauss.b[2][i] * sxy) * dv;
    }
    f_int
}

/// Integrates consistent `Tri3` body forces `f_body_e = (Area * t / 3) * b` at each vertex.
pub fn tri3_element_body_forces(
    gauss: &Tri3GeometryAtPoint,
    body_force_per_vol: [f64; 2],
    thickness: f64,
) -> [f64; 6] {
    let mut f = [0.0; 6];
    let dv = gauss.area * thickness;
    for a in 0..3 {
        let w = gauss.n[a] * dv;
        f[2 * a] = w * body_force_per_vol[0];
        f[2 * a + 1] = w * body_force_per_vol[1];
    }
    f
}
