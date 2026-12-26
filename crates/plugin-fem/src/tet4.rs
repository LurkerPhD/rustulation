//! 3D 4-node linear tetrahedron (`Tet4`) kinematics, 1-point Gauss quadrature,
//! stiffness, internal force, body force, and triangular face traction/pressure integration.
//!
//! Node and outward face ordering follows canonical VTK `Tet4` order matching
//! `kits::variational::mesh::CellType::Tet4`:
//! - Node 0: `(0, 0, 0)`
//! - Node 1: `(1, 0, 0)`
//! - Node 2: `(0, 1, 0)`
//! - Node 3: `(0, 0, 1)`
//!
//! Element DOF ordering is `[u_x0, u_y0, u_z0, ..., u_x3, u_y3, u_z3]` (12 DOFs).
//! Strain ordering matches `kits::continuum::EngineeringStrain`:
//! `[ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_zx]`.

use kernel::telemetry::KernelResult;
use kits::continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, EntityLocation, DOMAIN_FEM};
use kits::variational::ElemId;

/// 1-point Gauss quadrature natural coordinates `(xi, eta, zeta)` for `Tet4`.
pub const TET4_GAUSS_POINT: [f64; 3] = [0.25, 0.25, 0.25];

/// Quadrature weight on the reference tetrahedron (`vol_ref = 1/6`).
pub const TET4_GAUSS_WEIGHT: f64 = 1.0 / 6.0;

/// Evaluated `Tet4` linear shape functions and constant reference derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tet4Shape {
    pub n: [f64; 4],
    pub dn_dxi: [f64; 4],
    pub dn_deta: [f64; 4],
    pub dn_dzeta: [f64; 4],
}

/// Evaluates `Tet4` linear shape functions `N_a(xi, eta, zeta)` and reference derivatives.
pub fn tet4_shape(xi: f64, eta: f64, zeta: f64) -> Tet4Shape {
    Tet4Shape {
        n: [1.0 - xi - eta - zeta, xi, eta, zeta],
        dn_dxi: [-1.0, 1.0, 0.0, 0.0],
        dn_deta: [-1.0, 0.0, 1.0, 0.0],
        dn_dzeta: [-1.0, 0.0, 0.0, 1.0],
    }
}

/// Evaluated physical geometry, Jacobian, volume, and `6 x 12` `B` matrix for `Tet4`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tet4GeometryAtPoint {
    /// Physical point coordinates `[x, y, z]`.
    pub coords: [f64; 3],
    /// Shape function values `N_a`.
    pub n: [f64; 4],
    /// Jacobian matrix `J[alpha][j] = ∂x_j / ∂ξ_alpha`.
    pub jacobian: [[f64; 3]; 3],
    /// Strictly positive Jacobian determinant `det(J) = 6 * Volume > 0`.
    pub det_j: f64,
    /// Element physical volume `det(J) / 6`.
    pub volume: f64,
    /// Physical derivatives `∂N_a/∂x`, `∂N_a/∂y`, `∂N_a/∂z`.
    pub dn_dx: [f64; 4],
    pub dn_dy: [f64; 4],
    pub dn_dz: [f64; 4],
    /// `6 x 12` strain-displacement matrix mapping nodal `[ux, uy, uz]` to Voigt engineering strain.
    pub b: [[f64; 12]; 6],
}

/// Computes `3 x 3` determinant and inverse `J^-1` if `det(J) > 0`.
#[inline]
pub(crate) fn invert_3x3_jacobian(j: &[[f64; 3]; 3]) -> (f64, [[f64; 3]; 3]) {
    let c00 = j[1][1] * j[2][2] - j[1][2] * j[2][1];
    let c01 = -(j[1][0] * j[2][2] - j[1][2] * j[2][0]);
    let c02 = j[1][0] * j[2][1] - j[1][1] * j[2][0];

    let c10 = -(j[0][1] * j[2][2] - j[0][2] * j[2][1]);
    let c11 = j[0][0] * j[2][2] - j[0][2] * j[2][0];
    let c12 = -(j[0][0] * j[2][1] - j[0][1] * j[2][0]);

    let c20 = j[0][1] * j[1][2] - j[0][2] * j[1][1];
    let c21 = -(j[0][0] * j[1][2] - j[0][2] * j[1][0]);
    let c22 = j[0][0] * j[1][1] - j[0][1] * j[1][0];

    let det = j[0][0] * c00 + j[0][1] * c01 + j[0][2] * c02;
    if !det.is_finite() || det <= 0.0 {
        return (det, [[0.0; 3]; 3]);
    }
    let inv_det = 1.0 / det;
    // J^-1 = adj(J) / det = cof(J)^T / det
    let inv = [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];
    (det, inv)
}

/// Checks if a row-major `6 x 6` tangent matrix is symmetric within relative tolerance `1e-13`.
#[inline]
pub(crate) fn is_tangent_6x6_symmetric(d: &[f64; 36]) -> bool {
    let scale = d.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
    for i in 0..6 {
        for j in (i + 1)..6 {
            if (d[6 * i + j] - d[6 * j + i]).abs() > 1e-13 * scale {
                return false;
            }
        }
    }
    true
}

/// Evaluates `Tet4` geometry, Jacobian, and `6 x 12` `B` matrix at `(xi, eta, zeta)`.
///
/// Rejects non-finite coordinates/Jacobian with `NonFiniteValue` and any `det(J) <= 0`
/// with `DomainErrorCode::NegativeJacobian` attaching `external_elem_id`.
pub fn tet4_geometry_at(
    node_coords: &[[f64; 3]; 4],
    xi: f64,
    eta: f64,
    zeta: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    gauss_point: Option<usize>,
) -> KernelResult<Tet4GeometryAtPoint> {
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
            "Non-finite coordinate or natural coordinate in Tet4 geometry evaluation",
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

    let shape = tet4_shape(xi, eta, zeta);
    let mut coords = [0.0; 3];
    let mut j = [[0.0; 3]; 3];

    for a in 0..4 {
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
            "Non-finite Jacobian determinant in Tet4 element",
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
                "Non-positive Jacobian determinant ({det_j}) in Tet4 element (internal {:?}, external {:?})",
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

    let mut dn_dx = [0.0; 4];
    let mut dn_dy = [0.0; 4];
    let mut dn_dz = [0.0; 4];
    let mut b = [[0.0; 12]; 6];

    for a in 0..4 {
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
        // Voigt order: [xx, yy, zz, γ_xy, γ_yz, γ_zx]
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

    Ok(Tet4GeometryAtPoint {
        coords,
        n: shape.n,
        jacobian: j,
        det_j,
        volume: TET4_GAUSS_WEIGHT * det_j,
        dn_dx,
        dn_dy,
        dn_dz,
        b,
    })
}

/// Evaluates `Tet4` geometry at the canonical 1-point Gauss centroid `(1/4, 1/4, 1/4)`.
pub fn tet4_gauss_point(
    node_coords: &[[f64; 3]; 4],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<Tet4GeometryAtPoint> {
    tet4_geometry_at(
        node_coords,
        TET4_GAUSS_POINT[0],
        TET4_GAUSS_POINT[1],
        TET4_GAUSS_POINT[2],
        elem_id,
        external_elem_id,
        Some(0),
    )
}

/// Computes the 6-component 3D `EngineeringStrain` from `B * u_e`.
pub fn tet4_strain_at(b: &[[f64; 12]; 6], u_e: &[f64; 12]) -> EngineeringStrain {
    let mut eps = [0.0; 6];
    for r in 0..6 {
        let mut sum = 0.0;
        for c in 0..12 {
            sum += b[r][c] * u_e[c];
        }
        eps[r] = sum;
    }
    EngineeringStrain(eps)
}

/// Integrates the `12 x 12` `Tet4` element stiffness matrix `K_e = (B^T D B) * Volume`.
///
/// Returns `(ke, is_symmetric)` after validating finiteness and optional symmetry requirements.
pub fn tet4_element_stiffness(
    gauss: &Tet4GeometryAtPoint,
    tangent_6x6: &[f64; 36],
    require_symmetric: bool,
) -> KernelResult<([[f64; 12]; 12], bool)> {
    if tangent_6x6.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite tangent entry in Tet4 stiffness integration",
        ));
    }

    let is_sym = is_tangent_6x6_symmetric(tangent_6x6);
    if require_symmetric && !is_sym {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            "Unsymmetric constitutive tangent cannot be assembled into symmetric storage",
        ));
    }

    let dv = gauss.volume;
    let b = &gauss.b;
    let mut db = [[0.0; 12]; 6];
    for r in 0..6 {
        for j in 0..12 {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += tangent_6x6[6 * r + k] * b[k][j];
            }
            db[r][j] = sum;
        }
    }

    let mut ke = [[0.0; 12]; 12];
    if is_sym {
        for i in 0..12 {
            for j in 0..=i {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += b[r][i] * db[r][j];
                }
                ke[i][j] = sum * dv;
            }
        }
        for i in 0..12 {
            for j in 0..i {
                ke[j][i] = ke[i][j];
            }
        }
    } else {
        for i in 0..12 {
            for j in 0..12 {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += b[r][i] * db[r][j];
                }
                ke[i][j] = sum * dv;
            }
        }
    }

    Ok((ke, is_sym))
}

/// Integrates the `12`-DOF `Tet4` element internal force vector `f_int_e = (B^T σ) * Volume`.
pub fn tet4_element_internal_forces(gauss: &Tet4GeometryAtPoint, stress: &Stress) -> [f64; 12] {
    let mut f_int = [0.0; 12];
    let dv = gauss.volume;
    let s = &stress.0;
    for i in 0..12 {
        let mut sum = 0.0;
        for r in 0..6 {
            sum += gauss.b[r][i] * s[r];
        }
        f_int[i] = sum * dv;
    }
    f_int
}

/// Integrates consistent 3D body forces `f_body_e = ∫ N^T b dV = (Volume / 4) * b` per node.
pub fn tet4_element_body_forces(
    gauss: &Tet4GeometryAtPoint,
    body_force_per_vol: [f64; 3],
) -> [f64; 12] {
    let mut f_body = [0.0; 12];
    let dv = gauss.volume;
    for a in 0..4 {
        let w = gauss.n[a] * dv;
        f_body[3 * a] = w * body_force_per_vol[0];
        f_body[3 * a + 1] = w * body_force_per_vol[1];
        f_body[3 * a + 2] = w * body_force_per_vol[2];
    }
    f_body
}

/// Computes the outward area vector `0.5 * (p1 - p0) x (p2 - p0)` and area of a `Tri3` face.
fn tri3_face_area_vec(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]) -> KernelResult<([f64; 3], f64)> {
    if p0.iter().any(|v| !v.is_finite())
        || p1.iter().any(|v| !v.is_finite())
        || p2.iter().any(|v| !v.is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite face node coordinate in Tri3 surface integration",
        ));
    }
    let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let cross = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    let norm = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "Degenerate zero-area Tri3 face in surface integration",
        ));
    }
    Ok(([0.5 * cross[0], 0.5 * cross[1], 0.5 * cross[2]], 0.5 * norm))
}

/// Integrates consistent nodal forces `[f0, f1, f2]` (flat `[f64; 9]`) for a linearly varying
/// traction `(t0, t1, t2)` on a 3D `Tri3` face `(p0, p1, p2)` using exact 3-point Gauss-Hammer quadrature.
pub fn tri3_face_traction_linear(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    t0: [f64; 3],
    t1: [f64; 3],
    t2: [f64; 3],
) -> KernelResult<[f64; 9]> {
    if t0.iter().any(|v| !v.is_finite())
        || t1.iter().any(|v| !v.is_finite())
        || t2.iter().any(|v| !v.is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite traction in tri3_face_traction_linear",
        ));
    }
    let (_, area) = tri3_face_area_vec(p0, p1, p2)?;
    // 3-point Gauss-Hammer quadrature on reference triangle (exact for degree <= 2):
    // points (1/6, 1/6), (2/3, 1/6), (1/6, 2/3), each weight = 1/3 of physical area.
    const TRI_GP: [[f64; 3]; 3] = [
        [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    ];
    let w_area = area / 3.0;
    let mut f = [0.0; 9];
    for n in &TRI_GP {
        let tx = n[0] * t0[0] + n[1] * t1[0] + n[2] * t2[0];
        let ty = n[0] * t0[1] + n[1] * t1[1] + n[2] * t2[1];
        let tz = n[0] * t0[2] + n[1] * t1[2] + n[2] * t2[2];
        for a in 0..3 {
            let factor = n[a] * w_area;
            f[3 * a] += factor * tx;
            f[3 * a + 1] += factor * ty;
            f[3 * a + 2] += factor * tz;
        }
    }
    Ok(f)
}

/// Integrates consistent nodal forces `[f0, f1, f2]` (`[f64; 9]`) for a uniform traction `t`
/// on a 3D `Tri3` face `(p0, p1, p2)`.
pub fn tri3_face_traction_uniform(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    traction: [f64; 3],
) -> KernelResult<[f64; 9]> {
    tri3_face_traction_linear(p0, p1, p2, traction, traction, traction)
}

/// Integrates consistent nodal forces `[f0, f1, f2]` (`[f64; 9]`) for a uniform scalar pressure `p`
/// on a right-hand outward-oriented `Tri3` face `(p0, p1, p2)`.
///
/// Positive pressure acts INWARD (`t = -p * n_outward`), matching standard continuum/CAE convention.
pub fn tri3_face_pressure(
    p0: [f64; 3],
    p1: [f64; 3],
    p2: [f64; 3],
    pressure: f64,
) -> KernelResult<[f64; 9]> {
    if !pressure.is_finite() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite pressure in tri3_face_pressure",
        ));
    }
    let (area_vec, _) = tri3_face_area_vec(p0, p1, p2)?;
    // Total force = -pressure * area_vec, distributed equally (1/3) to each vertex.
    let f_node = [
        -pressure * area_vec[0] / 3.0,
        -pressure * area_vec[1] / 3.0,
        -pressure * area_vec[2] / 3.0,
    ];
    Ok([
        f_node[0], f_node[1], f_node[2], f_node[0], f_node[1], f_node[2], f_node[0], f_node[1],
        f_node[2],
    ])
}
