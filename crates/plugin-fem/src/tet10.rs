//! 3D 10-node quadratic tetrahedron (`Tet10`) kinematics, 4-point Hammer-Stroud quadrature,
//! stiffness, internal/body forces, and curved 6-node `Tri6` face traction/pressure integration.
//!
//! Node and outward face ordering strictly follows canonical VTK `Tet10` order matching
//! `kits::variational::mesh::CellType::Tet10`:
//! - Corners:   `0:(0,0,0), 1:(1,0,0), 2:(0,1,0), 3:(0,0,1)`
//! - Mid-edges: `4:(0-1), 5:(1-2), 6:(2-0), 7:(0-3), 8:(1-3), 9:(2-3)`
//! - Faces (`Tri6` `[v0, v1, v2, m01, m12, m20]`):
//!   `[0,2,1,6,5,4], [0,1,3,4,8,7], [1,2,3,5,9,8], [2,0,3,6,7,9]`

use kernel::telemetry::KernelResult;
use kits::continuum::{EngineeringStrain, Stress};
use kits::diagnostics::{domain_error, DomainErrorCode, EntityLocation, DOMAIN_FEM};
use kits::variational::ElemId;

use crate::tet4::{invert_3x3_jacobian, is_tangent_6x6_symmetric};

/// 4-point Hammer-Stroud quadrature parameters for `Tet10` (exact for degree <= 2).
const TET10_ALPHA: f64 = 0.585_410_196_624_968_5; // (5 + 3*sqrt(5)) / 20
const TET10_BETA: f64 = 0.138_196_601_125_010_5; // (5 - sqrt(5)) / 20

/// 4-point Hammer-Stroud quadrature natural coordinates `(xi, eta, zeta)` for `Tet10`.
pub const TET10_GAUSS_POINTS: [[f64; 3]; 4] = [
    [TET10_BETA, TET10_BETA, TET10_BETA],
    [TET10_ALPHA, TET10_BETA, TET10_BETA],
    [TET10_BETA, TET10_ALPHA, TET10_BETA],
    [TET10_BETA, TET10_BETA, TET10_ALPHA],
];

/// Weights for 4-point Hammer-Stroud quadrature (sum = `4/24 = 1/6` = reference tet volume).
pub const TET10_GAUSS_WEIGHTS: [f64; 4] = [1.0 / 24.0; 4];

/// Evaluated `Tet10` quadratic shape functions and reference derivatives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tet10Shape {
    pub n: [f64; 10],
    pub dn_dxi: [f64; 10],
    pub dn_deta: [f64; 10],
    pub dn_dzeta: [f64; 10],
}

/// Evaluates `Tet10` shape functions `N_a(xi, eta, zeta)` and reference derivatives.
pub fn tet10_shape(xi: f64, eta: f64, zeta: f64) -> Tet10Shape {
    let l = [1.0 - xi - eta - zeta, xi, eta, zeta];
    const DL_DXI: [f64; 4] = [-1.0, 1.0, 0.0, 0.0];
    const DL_DETA: [f64; 4] = [-1.0, 0.0, 1.0, 0.0];
    const DL_DZETA: [f64; 4] = [-1.0, 0.0, 0.0, 1.0];

    let mut n = [0.0; 10];
    let mut dn_dxi = [0.0; 10];
    let mut dn_deta = [0.0; 10];
    let mut dn_dzeta = [0.0; 10];

    // Corners 0..4: N_a = L_a (2 L_a - 1)
    for a in 0..4 {
        n[a] = l[a] * (2.0 * l[a] - 1.0);
        let factor = 4.0 * l[a] - 1.0;
        dn_dxi[a] = factor * DL_DXI[a];
        dn_deta[a] = factor * DL_DETA[a];
        dn_dzeta[a] = factor * DL_DZETA[a];
    }

    // Mid-edges 4..10: N = 4 L_i L_j
    const EDGES: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];
    for (k, &(i, j)) in EDGES.iter().enumerate() {
        let idx = 4 + k;
        n[idx] = 4.0 * l[i] * l[j];
        dn_dxi[idx] = 4.0 * (l[j] * DL_DXI[i] + l[i] * DL_DXI[j]);
        dn_deta[idx] = 4.0 * (l[j] * DL_DETA[i] + l[i] * DL_DETA[j]);
        dn_dzeta[idx] = 4.0 * (l[j] * DL_DZETA[i] + l[i] * DL_DZETA[j]);
    }

    Tet10Shape {
        n,
        dn_dxi,
        dn_deta,
        dn_dzeta,
    }
}

/// Evaluated physical geometry, Jacobian, and `6 x 30` `B` matrix at a `Tet10` point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tet10GeometryAtPoint {
    pub coords: [f64; 3],
    pub n: [f64; 10],
    pub jacobian: [[f64; 3]; 3],
    pub det_j: f64,
    pub dn_dx: [f64; 10],
    pub dn_dy: [f64; 10],
    pub dn_dz: [f64; 10],
    pub b: [[f64; 30]; 6],
}

/// Evaluates `Tet10` geometry, Jacobian, and `6 x 30` `B` matrix at `(xi, eta, zeta)`.
///
/// Rejects `det(J) <= 0` with `DomainErrorCode::NegativeJacobian` attaching `external_elem_id`.
pub fn tet10_geometry_at(
    node_coords: &[[f64; 3]; 10],
    xi: f64,
    eta: f64,
    zeta: f64,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
    gauss_point: Option<usize>,
) -> KernelResult<Tet10GeometryAtPoint> {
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
            "Non-finite coordinate or natural coordinate in Tet10 geometry evaluation",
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

    let shape = tet10_shape(xi, eta, zeta);
    let mut coords = [0.0; 3];
    let mut j = [[0.0; 3]; 3];
    for a in 0..10 {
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
            "Non-finite Jacobian determinant in Tet10 element",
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
                "Non-positive Jacobian determinant ({det_j}) in Tet10 element (internal {:?}, external {:?})",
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

    let mut dn_dx = [0.0; 10];
    let mut dn_dy = [0.0; 10];
    let mut dn_dz = [0.0; 10];
    let mut b = [[0.0; 30]; 6];

    for a in 0..10 {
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

    Ok(Tet10GeometryAtPoint {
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

/// Evaluates `Tet10` geometry at all 4 canonical Hammer-Stroud Gauss points.
pub fn tet10_gauss_points(
    node_coords: &[[f64; 3]; 10],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[Tet10GeometryAtPoint; 4]> {
    let mut out = Vec::with_capacity(4);
    for (gp, &[xi, eta, zeta]) in TET10_GAUSS_POINTS.iter().enumerate() {
        out.push(tet10_geometry_at(
            node_coords,
            xi,
            eta,
            zeta,
            elem_id,
            external_elem_id,
            Some(gp),
        )?);
    }
    Ok(out.try_into().expect("exactly 4 Gauss points"))
}

/// Computes the 6-component 3D `EngineeringStrain` from `B * u_e`.
pub fn tet10_strain_at(b: &[[f64; 30]; 6], u_e: &[f64; 30]) -> EngineeringStrain {
    let mut eps = [0.0; 6];
    for r in 0..6 {
        let mut sum = 0.0;
        for c in 0..30 {
            sum += b[r][c] * u_e[c];
        }
        eps[r] = sum;
    }
    EngineeringStrain(eps)
}

/// Integrates the `30 x 30` `Tet10` element stiffness matrix `K_e = Σ_gp (B^T D B) * w * det(J)`.
pub fn tet10_element_stiffness(
    gauss: &[Tet10GeometryAtPoint; 4],
    tangents_6x6: &[[f64; 36]; 4],
    require_symmetric: bool,
) -> KernelResult<([[f64; 30]; 30], bool)> {
    let mut all_sym = true;
    for d in tangents_6x6 {
        if d.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                "Non-finite tangent entry in Tet10 stiffness integration",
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

    let mut ke = [[0.0; 30]; 30];
    for gp in 0..4 {
        let g = &gauss[gp];
        let d = &tangents_6x6[gp];
        let dv = TET10_GAUSS_WEIGHTS[gp] * g.det_j;
        let b = &g.b;

        let mut db = [[0.0; 30]; 6];
        for r in 0..6 {
            for j in 0..30 {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * r + k] * b[k][j];
                }
                db[r][j] = sum;
            }
        }

        if all_sym {
            for i in 0..30 {
                for j in 0..=i {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][i] * db[r][j];
                    }
                    ke[i][j] += sum * dv;
                }
            }
        } else {
            for i in 0..30 {
                for j in 0..30 {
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
        for i in 0..30 {
            for j in 0..i {
                ke[j][i] = ke[i][j];
            }
        }
    }

    Ok((ke, all_sym))
}

/// Integrates the `30`-DOF `Tet10` element internal force vector `f_int_e = Σ_gp (B^T σ) * w * det(J)`.
pub fn tet10_element_internal_forces(
    gauss: &[Tet10GeometryAtPoint; 4],
    stresses: &[Stress; 4],
) -> [f64; 30] {
    let mut f_int = [0.0; 30];
    for gp in 0..4 {
        let g = &gauss[gp];
        let dv = TET10_GAUSS_WEIGHTS[gp] * g.det_j;
        let s = &stresses[gp].0;
        for i in 0..30 {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += g.b[r][i] * s[r];
            }
            f_int[i] += sum * dv;
        }
    }
    f_int
}

/// Integrates consistent 3D `Tet10` body forces `f_body_e = Σ_gp (N^T b) * w * det(J)`.
pub fn tet10_element_body_forces(
    gauss: &[Tet10GeometryAtPoint; 4],
    body_force_per_vol: [f64; 3],
) -> [f64; 30] {
    let mut f = [0.0; 30];
    for gp in 0..4 {
        let g = &gauss[gp];
        let dv = TET10_GAUSS_WEIGHTS[gp] * g.det_j;
        for a in 0..10 {
            let w = g.n[a] * dv;
            f[3 * a] += w * body_force_per_vol[0];
            f[3 * a + 1] += w * body_force_per_vol[1];
            f[3 * a + 2] += w * body_force_per_vol[2];
        }
    }
    f
}

/// 6-point degree-4 Dunavant quadrature on the reference triangle (exact for quadratic `Tri6` faces).
const TRI6_FACE_GP: [(f64, f64, f64); 6] = {
    let a1 = 0.445_948_490_915_965;
    let b1 = 0.108_103_018_168_070;
    let w1 = 0.223_381_589_678_011 * 0.5;
    let a2 = 0.091_576_213_509_771;
    let b2 = 0.816_847_572_980_459;
    let w2 = 0.109_951_743_655_322 * 0.5;
    [
        (a1, a1, w1),
        (b1, a1, w1),
        (a1, b1, w1),
        (a2, a2, w2),
        (b2, a2, w2),
        (a2, b2, w2),
    ]
};

fn tri6_face_shape_and_area_vec(
    face_coords: &[[f64; 3]; 6],
    r: f64,
    s: f64,
) -> KernelResult<([f64; 6], [f64; 3], f64)> {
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
        -(4.0 * l0 - 1.0),
        4.0 * l1 - 1.0,
        0.0,
        4.0 * (l0 - l1),
        4.0 * l2,
        -4.0 * l2,
    ];
    let dn_ds = [
        -(4.0 * l0 - 1.0),
        0.0,
        4.0 * l2 - 1.0,
        -4.0 * l1,
        4.0 * l1,
        4.0 * (l0 - l2),
    ];

    let mut dx_dr = [0.0; 3];
    let mut dx_ds = [0.0; 3];
    for a in 0..6 {
        for k in 0..3 {
            dx_dr[k] += dn_dr[a] * face_coords[a][k];
            dx_ds[k] += dn_ds[a] * face_coords[a][k];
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
            "Degenerate zero-area Tri6 face in surface integration",
        ));
    }
    Ok((n, da_vec, da))
}

/// Integrates consistent nodal forces (`[f64; 18]`) for linearly varying corner tractions
/// `[t0, t1, t2]` on a 3D `Tri6` face `[v0, v1, v2, m01, m12, m20]`.
pub fn tri6_face_traction_linear(
    face_coords: &[[f64; 3]; 6],
    corner_tractions: &[[f64; 3]; 3],
) -> KernelResult<[f64; 18]> {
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
            "Non-finite input in tri6_face_traction_linear",
        ));
    }
    let mut f = [0.0; 18];
    for &(r, s, w) in &TRI6_FACE_GP {
        let (n, _, da) = tri6_face_shape_and_area_vec(face_coords, r, s)?;
        let l0 = 1.0 - r - s;
        let l1 = r;
        let l2 = s;
        let t_gp = [
            l0 * corner_tractions[0][0] + l1 * corner_tractions[1][0] + l2 * corner_tractions[2][0],
            l0 * corner_tractions[0][1] + l1 * corner_tractions[1][1] + l2 * corner_tractions[2][1],
            l0 * corner_tractions[0][2] + l1 * corner_tractions[1][2] + l2 * corner_tractions[2][2],
        ];
        let w_da = w * da;
        for a in 0..6 {
            let factor = n[a] * w_da;
            f[3 * a] += factor * t_gp[0];
            f[3 * a + 1] += factor * t_gp[1];
            f[3 * a + 2] += factor * t_gp[2];
        }
    }
    Ok(f)
}

/// Integrates consistent nodal forces (`[f64; 18]`) for quadratically varying nodal tractions
/// `[t0, t1, t2, t01, t12, t20]` on a 3D `Tri6` face `[v0, v1, v2, m01, m12, m20]`.
pub fn tri6_face_traction_quadratic(
    face_coords: &[[f64; 3]; 6],
    nodal_tractions: &[[f64; 3]; 6],
) -> KernelResult<[f64; 18]> {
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
            "Non-finite input in tri6_face_traction_quadratic",
        ));
    }
    let mut f = [0.0; 18];
    for &(r, s, w) in &TRI6_FACE_GP {
        let (n, _, da) = tri6_face_shape_and_area_vec(face_coords, r, s)?;
        let mut t_gp = [0.0; 3];
        for b in 0..6 {
            for k in 0..3 {
                t_gp[k] += n[b] * nodal_tractions[b][k];
            }
        }
        let w_da = w * da;
        for a in 0..6 {
            let factor = n[a] * w_da;
            f[3 * a] += factor * t_gp[0];
            f[3 * a + 1] += factor * t_gp[1];
            f[3 * a + 2] += factor * t_gp[2];
        }
    }
    Ok(f)
}

/// Integrates consistent nodal forces (`[f64; 18]`) for uniform traction on a 3D `Tri6` face
/// `[v0, v1, v2, m01, m12, m20]`.
pub fn tri6_face_traction_uniform(
    face_coords: &[[f64; 3]; 6],
    traction: [f64; 3],
) -> KernelResult<[f64; 18]> {
    tri6_face_traction_linear(face_coords, &[traction; 3])
}

/// Integrates consistent nodal forces (`[f64; 18]`) for uniform inward pressure `p` on a
/// right-hand outward-oriented 3D `Tri6` face `[v0, v1, v2, m01, m12, m20]`.
pub fn tri6_face_pressure(
    face_coords: &[[f64; 3]; 6],
    pressure: f64,
) -> KernelResult<[f64; 18]> {
    if !pressure.is_finite()
        || face_coords
            .iter()
            .any(|p| !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite())
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite input in tri6_face_pressure",
        ));
    }
    let mut f = [0.0; 18];
    for &(r, s, w) in &TRI6_FACE_GP {
        let (n, da_vec, _) = tri6_face_shape_and_area_vec(face_coords, r, s)?;
        for a in 0..6 {
            let factor = -pressure * n[a] * w;
            f[3 * a] += factor * da_vec[0];
            f[3 * a + 1] += factor * da_vec[1];
            f[3 * a + 2] += factor * da_vec[2];
        }
    }
    Ok(f)
}
