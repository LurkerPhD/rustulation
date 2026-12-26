//! 3D 6-node linear triangular prism (`Wedge6` / NASTRAN `CPENTA`) kinematics,
//! 6-point Gauss quadrature (3-pt triangle × 2-pt Gauss-Legendre), stiffness,
//! internal/body forces, and centrifugal/Euler `RFORCE` integration.
//!
//! Canonical VTK `Wedge6` node ordering (`kits::variational::mesh::CellType::Wedge6`):
//! - Bottom triangle (`zeta = -1`): `0:(0,0,-1), 1:(1,0,-1), 2:(0,1,-1)`
//! - Top triangle (`zeta = +1`):    `3:(0,0,+1), 4:(1,0,+1), 5:(0,1,+1)`
//! - Outward faces:
//!   - Bottom tri: `[0, 2, 1]`
//!   - Top tri:    `[3, 4, 5]`
//!   - Quads:      `[0, 1, 4, 3]`, `[1, 2, 5, 4]`, `[2, 0, 3, 5]`

use kernel::telemetry::KernelResult;
use kits::continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, EntityLocation, DOMAIN_FEM};
use kits::variational::ElemId;

use crate::tet4::{invert_3x3_jacobian, is_tangent_6x6_symmetric};

const GAUSS_Z_2PT: f64 = 0.577_350_269_189_625_7; // 1 / sqrt(3)

/// 6-point Gauss quadrature natural coordinates `(r, s, zeta)` for `Wedge6`
/// (3-pt edge-midpoint triangle rule × 2-pt Gauss-Legendre in `zeta`).
pub const WEDGE6_GAUSS_POINTS: [[f64; 3]; 6] = [
    [0.5, 0.0, -GAUSS_Z_2PT],
    [0.5, 0.5, -GAUSS_Z_2PT],
    [0.0, 0.5, -GAUSS_Z_2PT],
    [0.5, 0.0, GAUSS_Z_2PT],
    [0.5, 0.5, GAUSS_Z_2PT],
    [0.0, 0.5, GAUSS_Z_2PT],
];

/// Weights for 6-point `Wedge6` quadrature (sum = `6 * (1/6) = 1.0` = ref prism volume `0.5 * 2`).
pub const WEDGE6_GAUSS_WEIGHTS: [f64; 6] = [1.0 / 6.0; 6];

/// Evaluated `Wedge6` shape functions and reference derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wedge6Shape {
    pub n: [f64; 6],
    pub dn_dr: [f64; 6],
    pub dn_ds: [f64; 6],
    pub dn_dzeta: [f64; 6],
}

/// Evaluates `Wedge6` shape functions `N_a(r, s, zeta)` and reference derivatives.
pub fn wedge6_shape(r: f64, s: f64, zeta: f64) -> Wedge6Shape {
    let t = 1.0 - r - s;
    let zm = 0.5 * (1.0 - zeta);
    let zp = 0.5 * (1.0 + zeta);

    let n = [t * zm, r * zm, s * zm, t * zp, r * zp, s * zp];
    let dn_dr = [-zm, zm, 0.0, -zp, zp, 0.0];
    let dn_ds = [-zm, 0.0, zm, -zp, 0.0, zp];
    let dn_dzeta = [-0.5 * t, -0.5 * r, -0.5 * s, 0.5 * t, 0.5 * r, 0.5 * s];

    Wedge6Shape {
        n,
        dn_dr,
        dn_ds,
        dn_dzeta,
    }
}

/// Evaluated physical geometry, Jacobian, and `6 x 18` `B` matrix at a `Wedge6` point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wedge6GeometryAtPoint {
    pub coords: [f64; 3],
    pub n: [f64; 6],
    pub jacobian: [[f64; 3]; 3],
    pub det_j: f64,
    pub dn_dx: [f64; 6],
    pub dn_dy: [f64; 6],
    pub dn_dz: [f64; 6],
    pub b: [[f64; 18]; 6],
}

/// Evaluates `Wedge6` geometry, Jacobian, and `6 x 18` `B` matrix at `(r, s, zeta)`.
pub fn wedge6_geometry_at(
    node_coords: &[[f64; 3]; 6],
    r: f64,
    s: f64,
    zeta: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    gauss_point: Option<usize>,
) -> KernelResult<Wedge6GeometryAtPoint> {
    if !r.is_finite()
        || !s.is_finite()
        || !zeta.is_finite()
        || node_coords
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite coordinate or natural coordinate in Wedge6 geometry evaluation",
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

    let shape = wedge6_shape(r, s, zeta);
    let mut coords = [0.0; 3];
    let mut j = [[0.0; 3]; 3];
    for a in 0..6 {
        let p = node_coords[a];
        for k in 0..3 {
            coords[k] += shape.n[a] * p[k];
            j[0][k] += shape.dn_dr[a] * p[k];
            j[1][k] += shape.dn_ds[a] * p[k];
            j[2][k] += shape.dn_dzeta[a] * p[k];
        }
    }

    let (det_j, inv_j) = invert_3x3_jacobian(&j);
    if !det_j.is_finite() {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite Jacobian determinant in Wedge6 element",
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
            format!("Non-positive Jacobian determinant ({det_j:.6e}) in Wedge6 element"),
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

    let mut dn_dx = [0.0; 6];
    let mut dn_dy = [0.0; 6];
    let mut dn_dz = [0.0; 6];
    let mut b = [[0.0; 18]; 6];
    for a in 0..6 {
        let gx = inv_j[0][0] * shape.dn_dr[a]
            + inv_j[0][1] * shape.dn_ds[a]
            + inv_j[0][2] * shape.dn_dzeta[a];
        let gy = inv_j[1][0] * shape.dn_dr[a]
            + inv_j[1][1] * shape.dn_ds[a]
            + inv_j[1][2] * shape.dn_dzeta[a];
        let gz = inv_j[2][0] * shape.dn_dr[a]
            + inv_j[2][1] * shape.dn_ds[a]
            + inv_j[2][2] * shape.dn_dzeta[a];
        dn_dx[a] = gx;
        dn_dy[a] = gy;
        dn_dz[a] = gz;

        let c = 3 * a;
        b[0][c] = gx;
        b[1][c + 1] = gy;
        b[2][c + 2] = gz;
        b[3][c] = gy;
        b[3][c + 1] = gx;
        b[4][c + 1] = gz;
        b[4][c + 2] = gy;
        b[5][c] = gz;
        b[5][c + 2] = gx;
    }

    Ok(Wedge6GeometryAtPoint {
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

/// Evaluates `Wedge6` geometry at all 6 Gauss points.
pub fn wedge6_gauss_points(
    node_coords: &[[f64; 3]; 6],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[Wedge6GeometryAtPoint; 6]> {
    let mut out = [Wedge6GeometryAtPoint {
        coords: [0.0; 3],
        n: [0.0; 6],
        jacobian: [[0.0; 3]; 3],
        det_j: 0.0,
        dn_dx: [0.0; 6],
        dn_dy: [0.0; 6],
        dn_dz: [0.0; 6],
        b: [[0.0; 18]; 6],
    }; 6];
    for (gp, &[r, s, zeta]) in WEDGE6_GAUSS_POINTS.iter().enumerate() {
        out[gp] = wedge6_geometry_at(node_coords, r, s, zeta, elem_id, external_elem_id, Some(gp))?;
    }
    Ok(out)
}

/// Computes 3D engineering strain `eps = B u_e` at a `Wedge6` point.
pub fn wedge6_strain_at(b: &[[f64; 18]; 6], u_e: &[f64; 18]) -> EngineeringStrain {
    let mut eps = [0.0; 6];
    for i in 0..6 {
        let mut sum = 0.0;
        for j in 0..18 {
            sum += b[i][j] * u_e[j];
        }
        eps[i] = sum;
    }
    EngineeringStrain(eps)
}

/// Integrates the `18 x 18` `Wedge6` stiffness matrix over all 6 Gauss points.
pub fn wedge6_element_stiffness(
    gauss: &[Wedge6GeometryAtPoint; 6],
    tangents: &[[f64; 36]; 6],
    require_symmetric_tangent: bool,
) -> KernelResult<([[f64; 18]; 18], bool)> {
    let mut ke = [[0.0; 18]; 18];
    let mut all_sym = true;

    for gp in 0..6 {
        let d = &tangents[gp];
        let is_sym = is_tangent_6x6_symmetric(d);
        if require_symmetric_tangent && !is_sym {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                "Unsymmetric 3D constitutive tangent encountered during symmetric Wedge6 assembly",
            ));
        }
        all_sym &= is_sym;

        let b = &gauss[gp].b;
        let factor = gauss[gp].det_j * WEDGE6_GAUSS_WEIGHTS[gp];
        let mut db = [[0.0; 18]; 6];
        for i in 0..6 {
            for j in 0..18 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * i + k] * b[k][j];
                }
                db[i][j] = sum;
            }
        }
        for i in 0..18 {
            for j in 0..18 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += b[k][i] * db[k][j];
                }
                ke[i][j] += factor * sum;
            }
        }
    }

    if all_sym {
        for i in 0..18 {
            for j in (i + 1)..18 {
                let avg = 0.5 * (ke[i][j] + ke[j][i]);
                ke[i][j] = avg;
                ke[j][i] = avg;
            }
        }
    }

    Ok((ke, all_sym))
}

/// Integrates consistent `Wedge6` internal nodal forces `f_int = Σ w_gp det(J) B^T sigma`.
pub fn wedge6_element_internal_forces(
    gauss: &[Wedge6GeometryAtPoint; 6],
    stresses: &[Stress; 6],
) -> [f64; 18] {
    let mut f = [0.0; 18];
    for gp in 0..6 {
        let factor = gauss[gp].det_j * WEDGE6_GAUSS_WEIGHTS[gp];
        let b = &gauss[gp].b;
        let sig = &stresses[gp].0;
        for i in 0..18 {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += b[k][i] * sig[k];
            }
            f[i] += factor * sum;
        }
    }
    f
}

/// Integrates consistent `Wedge6` nodal body forces `f_b = Σ w_gp det(J) N^T b`.
pub fn wedge6_element_body_forces(
    gauss: &[Wedge6GeometryAtPoint; 6],
    body_force_per_vol: [f64; 3],
) -> [f64; 18] {
    let mut f = [0.0; 18];
    for gp in 0..6 {
        let factor = gauss[gp].det_j * WEDGE6_GAUSS_WEIGHTS[gp];
        for a in 0..6 {
            let w = factor * gauss[gp].n[a];
            f[3 * a] += w * body_force_per_vol[0];
            f[3 * a + 1] += w * body_force_per_vol[1];
            f[3 * a + 2] += w * body_force_per_vol[2];
        }
    }
    f
}
