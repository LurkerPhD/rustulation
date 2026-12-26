//! 3D 15-node quadratic serendipity triangular prism (`Wedge15` / NASTRAN 15-node `CPENTA`)
//! kinematics, 21-point Gauss quadrature (7-pt degree-5 Dunavant triangle × 3-pt Gauss-Legendre),
//! stiffness, and internal/body force integration.
//!
//! Canonical VTK `Wedge15` node ordering (`kits::variational::mesh::CellType::Wedge15`):
//! - Bottom corners (`zeta = -1`):    `0:(0,0,-1), 1:(1,0,-1), 2:(0,1,-1)`
//! - Top corners (`zeta = +1`):       `3:(0,0,+1), 4:(1,0,+1), 5:(0,1,+1)`
//! - Bottom midsides (`zeta = -1`):   `6:(0-1), 7:(1-2), 8:(2-0)`
//! - Top midsides (`zeta = +1`):      `9:(3-4), 10:(4-5), 11:(5-3)`
//! - Vertical midsides (`zeta = 0`):  `12:(0-3), 13:(1-4), 14:(2-5)`

use kernel::telemetry::KernelResult;
use kits::continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, EntityLocation, DOMAIN_FEM};
use kits::variational::ElemId;

use crate::tet4::{invert_3x3_jacobian, is_tangent_6x6_symmetric};

const TRI7_A1: f64 = 0.101_286_507_323_456_33;
const TRI7_B1: f64 = 0.797_426_985_353_087_20;
const TRI7_A2: f64 = 0.470_142_064_105_115_05;
const TRI7_B2: f64 = 0.059_715_871_789_769_81;
const TRI7_W0: f64 = 0.112_5;
const TRI7_W1: f64 = 0.062_969_590_272_413_58;
const TRI7_W2: f64 = 0.066_197_076_394_253_08;

const TRI7_POINTS: [[f64; 2]; 7] = [
    [1.0 / 3.0, 1.0 / 3.0],
    [TRI7_A1, TRI7_A1],
    [TRI7_B1, TRI7_A1],
    [TRI7_A1, TRI7_B1],
    [TRI7_A2, TRI7_A2],
    [TRI7_B2, TRI7_A2],
    [TRI7_A2, TRI7_B2],
];
const TRI7_WEIGHTS: [f64; 7] = [
    TRI7_W0, TRI7_W1, TRI7_W1, TRI7_W1, TRI7_W2, TRI7_W2, TRI7_W2,
];

const GAUSS_1D_3PT_Z: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
const GAUSS_1D_3PT_W: [f64; 3] = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];

/// Returns all 21 `(r, s, zeta, weight)` quadrature points for `Wedge15` (sum of weights = `1.0`).
pub fn wedge15_gauss_rule() -> [([f64; 3], f64); 21] {
    let mut rule = [([0.0; 3], 0.0); 21];
    let mut idx = 0;
    for iz in 0..3 {
        let z = GAUSS_1D_3PT_Z[iz];
        let wz = GAUSS_1D_3PT_W[iz];
        for it in 0..7 {
            rule[idx] = ([TRI7_POINTS[it][0], TRI7_POINTS[it][1], z], TRI7_WEIGHTS[it] * wz);
            idx += 1;
        }
    }
    rule
}

/// Evaluated `Wedge15` serendipity shape functions and reference derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wedge15Shape {
    pub n: [f64; 15],
    pub dn_dr: [f64; 15],
    pub dn_ds: [f64; 15],
    pub dn_dzeta: [f64; 15],
}

/// Evaluates `Wedge15` shape functions `N_a(r, s, zeta)` and reference derivatives.
pub fn wedge15_shape(r: f64, s: f64, zeta: f64) -> Wedge15Shape {
    let t = 1.0 - r - s;
    let l = [t, r, s];
    const DL_DR: [f64; 3] = [-1.0, 1.0, 0.0];
    const DL_DS: [f64; 3] = [-1.0, 0.0, 1.0];

    let mut n = [0.0; 15];
    let mut dn_dr = [0.0; 15];
    let mut dn_ds = [0.0; 15];
    let mut dn_dzeta = [0.0; 15];

    let zm = 1.0 - zeta;
    let zp = 1.0 + zeta;
    let z2 = 1.0 - zeta * zeta;

    // Bottom corners 0..3: N_i = 0.5 * L_i * (1 - zeta) * (2*L_i - 2 - zeta)
    for i in 0..3 {
        let li = l[i];
        n[i] = 0.5 * li * zm * (2.0 * li - 2.0 - zeta);
        let d_dl = 0.5 * zm * (4.0 * li - 2.0 - zeta);
        dn_dr[i] = d_dl * DL_DR[i];
        dn_ds[i] = d_dl * DL_DS[i];
        // d/dzeta [0.5 * L * (1 - z) * (2L - 2 - z)] = 0.5 * L * [-(2L - 2 - z) - (1 - z)] = 0.5 * L * (1 - 2L + 2z)
        dn_dzeta[i] = 0.5 * li * (1.0 - 2.0 * li + 2.0 * zeta);
    }

    // Top corners 3..6: N_{i+3} = 0.5 * L_i * (1 + zeta) * (2*L_i - 2 + zeta)
    for i in 0..3 {
        let li = l[i];
        let idx = 3 + i;
        n[idx] = 0.5 * li * zp * (2.0 * li - 2.0 + zeta);
        let d_dl = 0.5 * zp * (4.0 * li - 2.0 + zeta);
        dn_dr[idx] = d_dl * DL_DR[i];
        dn_ds[idx] = d_dl * DL_DS[i];
        // d/dzeta [0.5 * L * (1 + z) * (2L - 2 + z)] = 0.5 * L * [(2L - 2 + z) + (1 + z)] = 0.5 * L * (2L - 1 + 2z)
        dn_dzeta[idx] = 0.5 * li * (2.0 * li - 1.0 + 2.0 * zeta);
    }

    // Triangle edge midsides: (0-1 -> t,r), (1-2 -> r,s), (2-0 -> s,t)
    const TRI_EDGES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
    for (k, &(a, b)) in TRI_EDGES.iter().enumerate() {
        let la = l[a];
        let lb = l[b];
        let dprod_dr = DL_DR[a] * lb + la * DL_DR[b];
        let dprod_ds = DL_DS[a] * lb + la * DL_DS[b];

        // Bottom midside 6 + k: N = 2 * L_a * L_b * (1 - zeta)
        let ib = 6 + k;
        n[ib] = 2.0 * la * lb * zm;
        dn_dr[ib] = 2.0 * dprod_dr * zm;
        dn_ds[ib] = 2.0 * dprod_ds * zm;
        dn_dzeta[ib] = -2.0 * la * lb;

        // Top midside 9 + k: N = 2 * L_a * L_b * (1 + zeta)
        let it = 9 + k;
        n[it] = 2.0 * la * lb * zp;
        dn_dr[it] = 2.0 * dprod_dr * zp;
        dn_ds[it] = 2.0 * dprod_ds * zp;
        dn_dzeta[it] = 2.0 * la * lb;
    }

    // Vertical edge midsides 12..15: N_{12+i} = L_i * (1 - zeta^2)
    for i in 0..3 {
        let idx = 12 + i;
        n[idx] = l[i] * z2;
        dn_dr[idx] = DL_DR[i] * z2;
        dn_ds[idx] = DL_DS[i] * z2;
        dn_dzeta[idx] = -2.0 * zeta * l[i];
    }

    Wedge15Shape {
        n,
        dn_dr,
        dn_ds,
        dn_dzeta,
    }
}

/// Evaluated physical geometry, Jacobian, and `6 x 45` `B` matrix at a `Wedge15` point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Wedge15GeometryAtPoint {
    pub coords: [f64; 3],
    pub n: [f64; 15],
    pub jacobian: [[f64; 3]; 3],
    pub det_j: f64,
    pub dn_dx: [f64; 15],
    pub dn_dy: [f64; 15],
    pub dn_dz: [f64; 15],
    pub b: [[f64; 45]; 6],
}

/// Evaluates `Wedge15` geometry, Jacobian, and `6 x 45` `B` matrix at `(r, s, zeta)`.
pub fn wedge15_geometry_at(
    node_coords: &[[f64; 3]; 15],
    r: f64,
    s: f64,
    zeta: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    gauss_point: Option<usize>,
) -> KernelResult<Wedge15GeometryAtPoint> {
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
            "Non-finite coordinate or natural coordinate in Wedge15 geometry evaluation",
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

    let shape = wedge15_shape(r, s, zeta);
    let mut coords = [0.0; 3];
    let mut j = [[0.0; 3]; 3];
    for a in 0..15 {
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
            "Non-finite Jacobian determinant in Wedge15 element",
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
            format!("Non-positive Jacobian determinant ({det_j:.6e}) in Wedge15 element"),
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

    let mut dn_dx = [0.0; 15];
    let mut dn_dy = [0.0; 15];
    let mut dn_dz = [0.0; 15];
    let mut b = [[0.0; 45]; 6];
    for a in 0..15 {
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

    Ok(Wedge15GeometryAtPoint {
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

/// Evaluates `Wedge15` geometry at all 21 Gauss points.
pub fn wedge15_gauss_points(
    node_coords: &[[f64; 3]; 15],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[Wedge15GeometryAtPoint; 21]> {
    let rule = wedge15_gauss_rule();
    let mut out = [Wedge15GeometryAtPoint {
        coords: [0.0; 3],
        n: [0.0; 15],
        jacobian: [[0.0; 3]; 3],
        det_j: 0.0,
        dn_dx: [0.0; 15],
        dn_dy: [0.0; 15],
        dn_dz: [0.0; 15],
        b: [[0.0; 45]; 6],
    }; 21];
    for (gp, &([r, s, zeta], _w)) in rule.iter().enumerate() {
        out[gp] = wedge15_geometry_at(node_coords, r, s, zeta, elem_id, external_elem_id, Some(gp))?;
    }
    Ok(out)
}

/// Computes 3D engineering strain `eps = B u_e` at a `Wedge15` point.
pub fn wedge15_strain_at(b: &[[f64; 45]; 6], u_e: &[f64; 45]) -> EngineeringStrain {
    let mut eps = [0.0; 6];
    for i in 0..6 {
        let mut sum = 0.0;
        for j in 0..45 {
            sum += b[i][j] * u_e[j];
        }
        eps[i] = sum;
    }
    EngineeringStrain(eps)
}

/// Integrates the `45 x 45` `Wedge15` stiffness matrix over all 21 Gauss points.
pub fn wedge15_element_stiffness(
    gauss: &[Wedge15GeometryAtPoint; 21],
    tangents: &[[f64; 36]; 21],
    require_symmetric_tangent: bool,
) -> KernelResult<([[f64; 45]; 45], bool)> {
    let rule = wedge15_gauss_rule();
    let mut ke = [[0.0; 45]; 45];
    let mut all_sym = true;

    for gp in 0..21 {
        let d = &tangents[gp];
        let is_sym = is_tangent_6x6_symmetric(d);
        if require_symmetric_tangent && !is_sym {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                "Unsymmetric 3D constitutive tangent encountered during symmetric Wedge15 assembly",
            ));
        }
        all_sym &= is_sym;

        let b = &gauss[gp].b;
        let factor = gauss[gp].det_j * rule[gp].1;
        let mut db = [[0.0; 45]; 6];
        for i in 0..6 {
            for j in 0..45 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * i + k] * b[k][j];
                }
                db[i][j] = sum;
            }
        }
        for i in 0..45 {
            for j in 0..45 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += b[k][i] * db[k][j];
                }
                ke[i][j] += factor * sum;
            }
        }
    }

    if all_sym {
        for i in 0..45 {
            for j in (i + 1)..45 {
                let avg = 0.5 * (ke[i][j] + ke[j][i]);
                ke[i][j] = avg;
                ke[j][i] = avg;
            }
        }
    }

    Ok((ke, all_sym))
}

/// Integrates consistent `Wedge15` internal nodal forces `f_int = Σ w_gp det(J) B^T sigma`.
pub fn wedge15_element_internal_forces(
    gauss: &[Wedge15GeometryAtPoint; 21],
    stresses: &[Stress; 21],
) -> [f64; 45] {
    let rule = wedge15_gauss_rule();
    let mut f = [0.0; 45];
    for gp in 0..21 {
        let factor = gauss[gp].det_j * rule[gp].1;
        let b = &gauss[gp].b;
        let sig = &stresses[gp].0;
        for i in 0..45 {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += b[k][i] * sig[k];
            }
            f[i] += factor * sum;
        }
    }
    f
}

/// Integrates consistent `Wedge15` nodal body forces `f_b = Σ w_gp det(J) N^T b`.
pub fn wedge15_element_body_forces(
    gauss: &[Wedge15GeometryAtPoint; 21],
    body_force_per_vol: [f64; 3],
) -> [f64; 45] {
    let rule = wedge15_gauss_rule();
    let mut f = [0.0; 45];
    for gp in 0..21 {
        let factor = gauss[gp].det_j * rule[gp].1;
        for a in 0..15 {
            let w = factor * gauss[gp].n[a];
            f[3 * a] += w * body_force_per_vol[0];
            f[3 * a + 1] += w * body_force_per_vol[1];
            f[3 * a + 2] += w * body_force_per_vol[2];
        }
    }
    f
}
