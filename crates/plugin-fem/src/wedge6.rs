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

use crate::hex8::{solve_dense_linear_system, solve_dense_multi};
use crate::tet4::{invert_3x3_jacobian, is_tangent_6x6_symmetric};

/// Number of axial incompatible bubble modes for `Wedge6` (`(1 - ζ²)` on `(u, v, w)` -> `ε_zz, γ_yz, γ_xz ~ ζ`).
pub const WEDGE6_BUBBLE_MODES: usize = 3;

/// Number of frame-invariant Enhanced Assumed Strain (EAS-9) modes for `Wedge6`:
/// 3 axial bending/bubble modes (`ε_zz, γ_yz, γ_xz ~ ζ`) plus 6 in-plane linear modes
/// (`ε_rr, ε_ss, γ_rs ~ (r - 1/3), (s - 1/3)`), eliminating axial bending & Poisson shear locking
/// while preserving exact distorted patch test (`< 1e-16`), exact 6 RBMs, and full permutation invariance.
pub const WEDGE6_EAS9_MODES: usize = 9;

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

/// Builds the 6×6 Voigt covariant strain push-forward `T_0` and center Jacobian determinant
/// `det(J_0)` at the prism centroid `(1/3, 1/3, 0)` for Taylor patch-test-consistent `Wedge6`
/// enhanced/incompatible modes.
fn wedge6_center_push_forward(
    node_coords: &[[f64; 3]; 6],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<(f64, [[f64; 6]; 6])> {
    let center = wedge6_geometry_at(
        node_coords,
        1.0 / 3.0,
        1.0 / 3.0,
        0.0,
        elem_id,
        external_elem_id,
        None,
    )?;
    let (det_j0, inv_j0) = invert_3x3_jacobian(&center.jacobian);
    if !det_j0.is_finite() || det_j0 <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NegativeJacobian,
            format!("Non-positive center Jacobian determinant ({det_j0}) in Wedge6 EAS evaluation"),
        ));
    }
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)];
    let mut t0 = [[0.0; 6]; 6];
    for (r, &(i, j)) in PAIRS.iter().enumerate() {
        let scale_r = if r < 3 { 1.0 } else { 2.0 };
        for (c, &(a, b)) in PAIRS.iter().enumerate() {
            t0[r][c] = if c < 3 {
                scale_r * inv_j0[i][a] * inv_j0[j][a]
            } else {
                scale_r * 0.5 * (inv_j0[i][a] * inv_j0[j][b] + inv_j0[i][b] * inv_j0[j][a])
            };
        }
    }
    Ok((det_j0, t0))
}

/// Evaluates the 3 Taylor-corrected axial incompatible bubble strain matrices `B_a` (`6 × 3`)
/// at all 6 `Wedge6` Gauss points (`ε_ζζ, γ_sζ, γ_rζ ~ ζ`), satisfying `∫ B_a^T σ_const dV = 0`
/// identically on arbitrarily distorted prisms.
pub fn wedge6_bubble_ba(
    node_coords: &[[f64; 3]; 6],
    gauss: &[Wedge6GeometryAtPoint; 6],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[[[f64; WEDGE6_BUBBLE_MODES]; 6]; 6]> {
    let (det_j0, t0) = wedge6_center_push_forward(node_coords, elem_id, external_elem_id)?;
    let mut out = [[[0.0; WEDGE6_BUBBLE_MODES]; 6]; 6];
    for gp in 0..6 {
        let zeta = WEDGE6_GAUSS_POINTS[gp][2];
        let scale = det_j0 / gauss[gp].det_j;
        let modes: [(usize, f64); WEDGE6_BUBBLE_MODES] = [(2, zeta), (4, zeta), (5, zeta)];
        let ba = &mut out[gp];
        for (m, &(nat_row, val)) in modes.iter().enumerate() {
            let factor = scale * val;
            for r in 0..6 {
                ba[r][m] = factor * t0[r][nat_row];
            }
        }
    }
    Ok(out)
}

/// Evaluates the 9 Taylor-corrected frame-invariant EAS-9 strain matrices `B_a` (`6 × 9`)
/// at all 6 `Wedge6` Gauss points:
/// - 3 axial bubble modes: `(ε_ζζ, γ_sζ, γ_rζ) ~ ζ`
/// - 6 in-plane linear modes: `(ε_rr, ε_ss, γ_rs) ~ (r - 1/3), (s - 1/3)`
///
/// Every polynomial integrates to zero across the 6 prism Gauss points, so
/// `∫_Ω B_a^T σ_const dV = 0` holds identically on arbitrarily distorted prisms.
pub fn wedge6_eas9_ba(
    node_coords: &[[f64; 3]; 6],
    gauss: &[Wedge6GeometryAtPoint; 6],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<[[[f64; WEDGE6_EAS9_MODES]; 6]; 6]> {
    let (det_j0, t0) = wedge6_center_push_forward(node_coords, elem_id, external_elem_id)?;
    let mut out = [[[0.0; WEDGE6_EAS9_MODES]; 6]; 6];
    for gp in 0..6 {
        let [r, s, zeta] = WEDGE6_GAUSS_POINTS[gp];
        let rc = r - 1.0 / 3.0;
        let sc = s - 1.0 / 3.0;
        let scale = det_j0 / gauss[gp].det_j;
        let modes: [(usize, f64); WEDGE6_EAS9_MODES] = [
            (2, zeta),
            (4, zeta),
            (5, zeta),
            (0, rc),
            (0, sc),
            (1, rc),
            (1, sc),
            (3, rc),
            (3, sc),
        ];
        let ba = &mut out[gp];
        for (m, &(nat_row, val)) in modes.iter().enumerate() {
            let factor = scale * val;
            for row in 0..6 {
                ba[row][m] = factor * t0[row][nat_row];
            }
        }
    }
    Ok(out)
}

/// Computes enhanced 3D engineering strain `ε = B_u u_e + B_a α` at a `Wedge6` Gauss point.
pub fn wedge6_enhanced_strain_at<const M: usize>(
    b_u: &[[f64; 18]; 6],
    b_a: &[[f64; M]; 6],
    u_e: &[f64; 18],
    alpha: &[f64; M],
) -> EngineeringStrain {
    let mut eps = [0.0; 6];
    for r in 0..6 {
        let mut sum = 0.0;
        for c in 0..18 {
            sum += b_u[r][c] * u_e[c];
        }
        for m in 0..M {
            sum += b_a[r][m] * alpha[m];
        }
        eps[r] = sum;
    }
    EngineeringStrain(eps)
}

/// Computes internal-mode equilibrium residual `g = Σ B_a^T σ dV` and internal tangent block
/// `K_aa = Σ B_a^T D B_a dV` for `M` enhanced modes on `Wedge6`.
pub fn wedge6_enhanced_residual_and_kaa<const M: usize>(
    gauss: &[Wedge6GeometryAtPoint; 6],
    ba: &[[[f64; M]; 6]; 6],
    stresses: &[Stress; 6],
    tangents_6x6: &[[f64; 36]; 6],
) -> ([f64; M], [[f64; M]; M]) {
    let mut g = [0.0; M];
    let mut kaa = [[0.0; M]; M];
    for gp in 0..6 {
        let dv = WEDGE6_GAUSS_WEIGHTS[gp] * gauss[gp].det_j;
        let b = &ba[gp];
        let s = &stresses[gp].0;
        let d = &tangents_6x6[gp];

        for m in 0..M {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += b[r][m] * s[r];
            }
            g[m] += sum * dv;
        }

        let mut db = [[0.0; M]; 6];
        for r in 0..6 {
            for j in 0..M {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * r + k] * b[k][j];
                }
                db[r][j] = sum;
            }
        }
        for i in 0..M {
            for j in 0..M {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += b[r][i] * db[r][j];
                }
                kaa[i][j] += sum * dv;
            }
        }
    }
    (g, kaa)
}

/// Integrates and statically condenses the 18-DOF consistent thermal load vector for an
/// enhanced `Wedge6` element (`f_th_eff = f_th_u - K_ua K_aa^{-1} f_th_a`).
pub fn wedge6_condensed_thermal_loads<const M: usize>(
    gauss: &[Wedge6GeometryAtPoint; 6],
    ba: &[[[f64; M]; 6]; 6],
    tangents_6x6: &[[f64; 36]; 6],
    sigma_th: &[Stress; 6],
) -> KernelResult<[f64; 18]> {
    let mut f_u = [0.0; 18];
    let mut f_a = [0.0; M];
    let mut kua = [[0.0; M]; 18];
    let mut kaa = [[0.0; M]; M];

    for gp in 0..6 {
        let dv = WEDGE6_GAUSS_WEIGHTS[gp] * gauss[gp].det_j;
        let bu = &gauss[gp].b;
        let b_a = &ba[gp];
        let d = &tangents_6x6[gp];
        let s = &sigma_th[gp].0;

        for i in 0..18 {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += bu[r][i] * s[r];
            }
            f_u[i] += sum * dv;
        }
        for m in 0..M {
            let mut sum = 0.0;
            for r in 0..6 {
                sum += b_a[r][m] * s[r];
            }
            f_a[m] += sum * dv;
        }

        let mut d_ba = [[0.0; M]; 6];
        for r in 0..6 {
            for j in 0..M {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * r + k] * b_a[k][j];
                }
                d_ba[r][j] = sum;
            }
        }
        for i in 0..18 {
            for j in 0..M {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += bu[r][i] * d_ba[r][j];
                }
                kua[i][j] += sum * dv;
            }
        }
        for i in 0..M {
            for j in 0..M {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += b_a[r][i] * d_ba[r][j];
                }
                kaa[i][j] += sum * dv;
            }
        }
    }

    let alpha_th = solve_dense_linear_system::<M>(&kaa, &f_a)?;
    for i in 0..18 {
        let mut corr = 0.0;
        for m in 0..M {
            corr += kua[i][m] * alpha_th[m];
        }
        f_u[i] -= corr;
    }
    Ok(f_u)
}

/// Integrates and statically condenses the `18 × 18` enhanced `Wedge6` stiffness matrix:
/// `K_eff = K_uu - K_ua K_aa^{-1} K_au`.
pub fn wedge6_condensed_stiffness<const M: usize>(
    gauss: &[Wedge6GeometryAtPoint; 6],
    ba: &[[[f64; M]; 6]; 6],
    tangents_6x6: &[[f64; 36]; 6],
    require_symmetric: bool,
) -> KernelResult<([[f64; 18]; 18], bool)> {
    let (mut kuu, all_sym) = wedge6_element_stiffness(gauss, tangents_6x6, require_symmetric)?;

    let mut kua = [[0.0; M]; 18];
    let mut kau = [[0.0; 18]; M];
    let mut kaa = [[0.0; M]; M];

    for gp in 0..6 {
        let dv = WEDGE6_GAUSS_WEIGHTS[gp] * gauss[gp].det_j;
        let bu = &gauss[gp].b;
        let b = &ba[gp];
        let d = &tangents_6x6[gp];

        let mut d_ba = [[0.0; M]; 6];
        for r in 0..6 {
            for m in 0..M {
                let mut sum = 0.0;
                for k in 0..6 {
                    sum += d[6 * r + k] * b[k][m];
                }
                d_ba[r][m] = sum;
            }
        }

        for i in 0..18 {
            for m in 0..M {
                let mut sum = 0.0;
                for r in 0..6 {
                    sum += bu[r][i] * d_ba[r][m];
                }
                kua[i][m] += sum * dv;
            }
        }

        if all_sym {
            for i in 0..M {
                for j in 0..=i {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][i] * d_ba[r][j];
                    }
                    kaa[i][j] += sum * dv;
                }
            }
        } else {
            let mut d_bu = [[0.0; 18]; 6];
            for r in 0..6 {
                for j in 0..18 {
                    let mut sum = 0.0;
                    for k in 0..6 {
                        sum += d[6 * r + k] * bu[k][j];
                    }
                    d_bu[r][j] = sum;
                }
            }
            for m in 0..M {
                for j in 0..18 {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][m] * d_bu[r][j];
                    }
                    kau[m][j] += sum * dv;
                }
            }
            for i in 0..M {
                for j in 0..M {
                    let mut sum = 0.0;
                    for r in 0..6 {
                        sum += b[r][i] * d_ba[r][j];
                    }
                    kaa[i][j] += sum * dv;
                }
            }
        }
    }

    if all_sym {
        for i in 0..M {
            for j in 0..i {
                kaa[j][i] = kaa[i][j];
            }
            for u_idx in 0..18 {
                kau[i][u_idx] = kua[u_idx][i];
            }
        }
    }

    let x = solve_dense_multi::<M, 18>(&kaa, &kau)?;
    for i in 0..18 {
        for j in 0..18 {
            let mut sum = 0.0;
            for m in 0..M {
                sum += kua[i][m] * x[m][j];
            }
            kuu[i][j] -= sum;
        }
    }

    if all_sym {
        for i in 0..18 {
            for j in 0..i {
                let avg = 0.5 * (kuu[i][j] + kuu[j][i]);
                kuu[i][j] = avg;
                kuu[j][i] = avg;
            }
        }
    }

    Ok((kuu, all_sym))
}
