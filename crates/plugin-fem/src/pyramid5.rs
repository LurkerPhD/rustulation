//! 3D 5-node pyramid (`Pyramid5` / NASTRAN `CPYRAM`, `CPYRA`) kinematics,
//! Bedrosian/Duffy C^0-conforming rational shape functions in `(u, v, zeta) ∈ [-1,1]^2 × [0,1]`,
//! 8-point Gauss-Legendre quadrature, stiffness, and internal/body force integration.
//!
//! Canonical VTK `Pyramid5` node ordering (`kits::variational::mesh::CellType::Pyramid5`):
//! - Quad base (`zeta = 0`): `0:(-1,-1,0), 1:(+1,-1,0), 2:(+1,+1,0), 3:(-1,+1,0)`
//! - Apex (`zeta = 1`):      `4:(0,0,1)`
//! - Outward faces:
//!   - Quad base: `[0, 3, 2, 1]`
//!   - Triangles: `[0, 1, 4]`, `[1, 2, 4]`, `[2, 3, 4]`, `[3, 0, 4]`

use kernel::telemetry::KernelResult;
use kits::continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, EntityLocation, DOMAIN_FEM};
use kits::variational::ElemId;

use crate::tet4::{invert_3x3_jacobian, is_tangent_6x6_symmetric};

const G2: f64 = 0.577_350_269_189_625_7; // 1 / sqrt(3)
const Z_LOW: f64 = 0.5 * (1.0 - G2);
const Z_HIGH: f64 = 0.5 * (1.0 + G2);

/// 8-point tensor-product Gauss-Legendre rule on `(u, v, zeta) ∈ [-1, 1]^2 × [0, 1]`.
pub const PYRAMID5_GAUSS_POINTS: [[f64; 3]; 8] = [
    [-G2, -G2, Z_LOW],
    [G2, -G2, Z_LOW],
    [G2, G2, Z_LOW],
    [-G2, G2, Z_LOW],
    [-G2, -G2, Z_HIGH],
    [G2, -G2, Z_HIGH],
    [G2, G2, Z_HIGH],
    [-G2, G2, Z_HIGH],
];

/// Weights for 8-point rule on `[-1, 1]^2 × [0, 1]` (each weight = `1 * 1 * 0.5 = 0.5`,
/// integrating `(1 - zeta)^2` to exact reference pyramid volume `4/3`).
pub const PYRAMID5_GAUSS_WEIGHTS: [f64; 8] = [0.5; 8];

/// Evaluated `Pyramid5` Bedrosian/Duffy shape functions and `(u, v, zeta)` derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pyramid5Shape {
    pub n: [f64; 5],
    pub dn_du: [f64; 5],
    pub dn_dv: [f64; 5],
    pub dn_dzeta: [f64; 5],
}

/// Evaluates `Pyramid5` shape functions `N_a(u, v, zeta)` on `[-1, 1]^2 × [0, 1]`.
///
/// Matches bilinear `Quad4` identically on the quad base `zeta = 0` and linear `Tri3`
/// identically on all 4 triangular lateral faces (`u = ±1` or `v = ±1`).
pub fn pyramid5_shape(u: f64, v: f64, zeta: f64) -> Pyramid5Shape {
    let omz = 1.0 - zeta;
    let um = 1.0 - u;
    let up = 1.0 + u;
    let vm = 1.0 - v;
    let vp = 1.0 + v;

    let n = [
        0.25 * um * vm * omz,
        0.25 * up * vm * omz,
        0.25 * up * vp * omz,
        0.25 * um * vp * omz,
        zeta,
    ];
    let dn_du = [
        -0.25 * vm * omz,
        0.25 * vm * omz,
        0.25 * vp * omz,
        -0.25 * vp * omz,
        0.0,
    ];
    let dn_dv = [
        -0.25 * um * omz,
        -0.25 * up * omz,
        0.25 * up * omz,
        0.25 * um * omz,
        0.0,
    ];
    let dn_dzeta = [
        -0.25 * um * vm,
        -0.25 * up * vm,
        -0.25 * up * vp,
        -0.25 * um * vp,
        1.0,
    ];

    Pyramid5Shape {
        n,
        dn_du,
        dn_dv,
        dn_dzeta,
    }
}

/// Evaluated physical geometry, Jacobian, and `6 x 15` `B` matrix at a `Pyramid5` point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pyramid5GeometryAtPoint {
    pub coords: [f64; 3],
    pub n: [f64; 5],
    pub jacobian: [[f64; 3]; 3],
    pub det_j: f64,
    pub dn_dx: [f64; 5],
    pub dn_dy: [f64; 5],
    pub dn_dz: [f64; 5],
    pub b: [[f64; 15]; 6],
}

/// Evaluates `Pyramid5` geometry, Jacobian, and `6 x 15` `B` matrix at `(u, v, zeta)`.
pub fn pyramid5_geometry_at(
    node_coords: &[[f64; 3]; 5],
    u: f64,
    v: f64,
    zeta: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    gauss_point: Option<usize>,
) -> KernelResult<Pyramid5GeometryAtPoint> {
    if !u.is_finite()
        || !v.is_finite()
        || !zeta.is_finite()
        || node_coords
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite coordinate or natural coordinate in Pyramid5 geometry evaluation",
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

    let shape = pyramid5_shape(u, v, zeta);
    let mut coords = [0.0; 3];
    let mut j = [[0.0; 3]; 3];
    for a in 0..5 {
        let p = node_coords[a];
        for k in 0..3 {
            coords[k] += shape.n[a] * p[k];
            j[0][k] += shape.dn_du[a] * p[k];
            j[1][k] += shape.dn_dv[a] * p[k];
            j[2][k] += shape.dn_dzeta[a] * p[k];
        }
    }

    let (det_j, inv_j) = invert_3x3_jacobian(&j);
    if !det_j.is_finite() {
        let mut err = domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite Jacobian determinant in Pyramid5 element",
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
            format!("Non-positive Jacobian determinant ({det_j:.6e}) in Pyramid5 element"),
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

    let mut dn_dx = [0.0; 5];
    let mut dn_dy = [0.0; 5];
    let mut dn_dz = [0.0; 5];
    let mut b = [[0.0; 15]; 6];
    for a in 0..5 {
        let gx = inv_j[0][0] * shape.dn_du[a]
            + inv_j[0][1] * shape.dn_dv[a]
            + inv_j[0][2] * shape.dn_dzeta[a];
        let gy = inv_j[1][0] * shape.dn_du[a]
            + inv_j[1][1] * shape.dn_dv[a]
            + inv_j[1][2] * shape.dn_dzeta[a];
        let gz = inv_j[2][0] * shape.dn_du[a]
            + inv_j[2][1] * shape.dn_dv[a]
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

    Ok(Pyramid5GeometryAtPoint {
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

/// Evaluates `Pyramid5` geometry at all 8 interior Gauss points.
pub fn pyramid5_gauss_points(
    node_coords: &[[f64; 3]; 5],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[Pyramid5GeometryAtPoint; 8]> {
    let mut out = [Pyramid5GeometryAtPoint {
        coords: [0.0; 3],
        n: [0.0; 5],
        jacobian: [[0.0; 3]; 3],
        det_j: 0.0,
        dn_dx: [0.0; 5],
        dn_dy: [0.0; 5],
        dn_dz: [0.0; 5],
        b: [[0.0; 15]; 6],
    }; 8];
    for (gp, &[u, v, zeta]) in PYRAMID5_GAUSS_POINTS.iter().enumerate() {
        out[gp] = pyramid5_geometry_at(node_coords, u, v, zeta, elem_id, external_elem_id, Some(gp))?;
    }
    Ok(out)
}

/// Computes 3D engineering strain `eps = B u_e` at a `Pyramid5` point.
pub fn pyramid5_strain_at(b: &[[f64; 15]; 6], u_e: &[f64; 15]) -> EngineeringStrain {
    let mut eps = [0.0; 6];
    for i in 0..6 {
        let mut sum = 0.0;
        for j in 0..15 {
            sum += b[i][j] * u_e[j];
        }
        eps[i] = sum;
    }
    EngineeringStrain(eps)
}

/// Integrates the `15 x 15` `Pyramid5` stiffness matrix over all 8 Gauss points.
pub fn pyramid5_element_stiffness(
    gauss: &[Pyramid5GeometryAtPoint; 8],
    tangents: &[[f64; 36]; 8],
    require_symmetric_tangent: bool,
) -> KernelResult<([[f64; 15]; 15], bool)> {
    let mut ke = [[0.0; 15]; 15];
    let mut all_sym = true;

    for gp in 0..8 {
        let d = &tangents[gp];
        let is_sym = is_tangent_6x6_symmetric(d);
        if require_symmetric_tangent && !is_sym {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                "Unsymmetric 3D constitutive tangent encountered during symmetric Pyramid5 assembly",
            ));
        }
        all_sym &= is_sym;

        let b = &gauss[gp].b;
        let factor = gauss[gp].det_j * PYRAMID5_GAUSS_WEIGHTS[gp];
        let mut db = [[0.0; 15]; 6];
        for i in 0..6 {
            for j in 0..15 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * i + k] * b[k][j];
                }
                db[i][j] = sum;
            }
        }
        for i in 0..15 {
            for j in 0..15 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += b[k][i] * db[k][j];
                }
                ke[i][j] += factor * sum;
            }
        }
    }

    if all_sym {
        for i in 0..15 {
            for j in (i + 1)..15 {
                let avg = 0.5 * (ke[i][j] + ke[j][i]);
                ke[i][j] = avg;
                ke[j][i] = avg;
            }
        }
    }

    Ok((ke, all_sym))
}

/// Integrates consistent `Pyramid5` internal nodal forces `f_int = Σ w_gp det(J) B^T sigma`.
pub fn pyramid5_element_internal_forces(
    gauss: &[Pyramid5GeometryAtPoint; 8],
    stresses: &[Stress; 8],
) -> [f64; 15] {
    let mut f = [0.0; 15];
    for gp in 0..8 {
        let factor = gauss[gp].det_j * PYRAMID5_GAUSS_WEIGHTS[gp];
        let b = &gauss[gp].b;
        let sig = &stresses[gp].0;
        for i in 0..15 {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += b[k][i] * sig[k];
            }
            f[i] += factor * sum;
        }
    }
    f
}

/// Integrates consistent `Pyramid5` nodal body forces `f_b = Σ w_gp det(J) N^T b`.
pub fn pyramid5_element_body_forces(
    gauss: &[Pyramid5GeometryAtPoint; 8],
    body_force_per_vol: [f64; 3],
) -> [f64; 15] {
    let mut f = [0.0; 15];
    for gp in 0..8 {
        let factor = gauss[gp].det_j * PYRAMID5_GAUSS_WEIGHTS[gp];
        for a in 0..5 {
            let w = factor * gauss[gp].n[a];
            f[3 * a] += w * body_force_per_vol[0];
            f[3 * a + 1] += w * body_force_per_vol[1];
            f[3 * a + 2] += w * body_force_per_vol[2];
        }
    }
    f
}
