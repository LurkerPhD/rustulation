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
