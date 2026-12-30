//! Domain Interaction Integral (`M`-integral) for exact Mode-I (`K_I`) and Mode-II (`K_II`)
//! Stress Intensity Factor (SIF) extraction, Erdogan-Sih maximum hoop stress kink angle,
//! and classical LEFM analytical reference formulas (Tada-Paris-Irwin SENT, Griffith inclined crack).

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::enrichment::heaviside_side;
use crate::level_set::{CrackTip2D, ElementCategory};
use crate::quadrature::{
    append_duffy_triangle_points, dunavant_tri_13, element_quadrature_2d, gauss_legendre_1d,
    subdivide_element_2d, tri_area, GaussPoint2D,
};
use crate::solver::{quad4_shape_and_grad, ElasticMaterial2D, XfemSolution2D};

/// Auxiliary Williams asymptotic crack-tip state in tip-local Cartesian coordinates `(x_1, x_2)`.
#[derive(Debug, Clone, Copy)]
pub struct AuxiliaryState2D {
    /// Local stress `[sigma_11, sigma_22, sigma_12]`.
    pub stress: [f64; 3],
    /// Local strain `[eps_11, eps_22, gamma_12]`.
    pub strain: [f64; 3],
    /// Local `x_1`-derivative of displacement `[du_1/dx_1, du_2/dx_1]`.
    pub du_dx1: [f64; 2],
}

/// Evaluates the pure Mode-I (`K_I = 1, K_II = 0`) Williams auxiliary field at tip-local `(r, theta)`.
pub fn auxiliary_mode1(r: f64, theta: f64, mat: ElasticMaterial2D) -> AuxiliaryState2D {
    let r_safe = r.max(1e-24);
    let sr = r_safe.sqrt();
    let inv_s2pir = 1.0 / (2.0 * PI * r_safe).sqrt();

    let half = 0.5 * theta;
    let three_half = 1.5 * theta;
    let s = half.sin();
    let c = half.cos();
    let s3 = three_half.sin();
    let c3 = three_half.cos();
    let sin_t = theta.sin();
    let cos_t = theta.cos();

    let s11 = inv_s2pir * c * (1.0 - s * s3);
    let s22 = inv_s2pir * c * (1.0 + s * s3);
    let s12 = inv_s2pir * s * c * c3;

    let mu = mat.mu();
    let kappa = mat.kolosov_kappa();
    let c0 = 1.0 / (2.0 * mu * (2.0 * PI).sqrt());
    let f_k = kappa - cos_t;

    let du1_dr = 0.5 * c0 / sr * c * f_k;
    let du1_dth_r = c0 / sr * (-0.5 * s * f_k + c * sin_t);
    let du2_dr = 0.5 * c0 / sr * s * f_k;
    let du2_dth_r = c0 / sr * (0.5 * c * f_k + s * sin_t);

    let du1_dx1 = du1_dr * cos_t - du1_dth_r * sin_t;
    let du1_dx2 = du1_dr * sin_t + du1_dth_r * cos_t;
    let du2_dx1 = du2_dr * cos_t - du2_dth_r * sin_t;
    let du2_dx2 = du2_dr * sin_t + du2_dth_r * cos_t;

    AuxiliaryState2D {
        stress: [s11, s22, s12],
        strain: [du1_dx1, du2_dx2, du1_dx2 + du2_dx1],
        du_dx1: [du1_dx1, du2_dx1],
    }
}

/// Evaluates the pure Mode-II (`K_I = 0, K_II = 1`) Williams auxiliary field at tip-local `(r, theta)`.
pub fn auxiliary_mode2(r: f64, theta: f64, mat: ElasticMaterial2D) -> AuxiliaryState2D {
    let r_safe = r.max(1e-24);
    let sr = r_safe.sqrt();
    let inv_s2pir = 1.0 / (2.0 * PI * r_safe).sqrt();

    let half = 0.5 * theta;
    let three_half = 1.5 * theta;
    let s = half.sin();
    let c = half.cos();
    let s3 = three_half.sin();
    let c3 = three_half.cos();
    let sin_t = theta.sin();
    let cos_t = theta.cos();

    let s11 = -inv_s2pir * s * (2.0 + c * c3);
    let s22 = inv_s2pir * s * c * c3;
    let s12 = inv_s2pir * c * (1.0 - s * s3);

    let mu = mat.mu();
    let kappa = mat.kolosov_kappa();
    let c0 = 1.0 / (2.0 * mu * (2.0 * PI).sqrt());

    let f1 = kappa + 2.0 + cos_t;
    let f2 = kappa - 2.0 + cos_t;

    let du1_dr = 0.5 * c0 / sr * s * f1;
    let du1_dth_r = c0 / sr * (0.5 * c * f1 - s * sin_t);
    let du2_dr = -0.5 * c0 / sr * c * f2;
    let du2_dth_r = -c0 / sr * (-0.5 * s * f2 - c * sin_t);

    let du1_dx1 = du1_dr * cos_t - du1_dth_r * sin_t;
    let du1_dx2 = du1_dr * sin_t + du1_dth_r * cos_t;
    let du2_dx1 = du2_dr * cos_t - du2_dth_r * sin_t;
    let du2_dx2 = du2_dr * sin_t + du2_dth_r * cos_t;

    AuxiliaryState2D {
        stress: [s11, s22, s12],
        strain: [du1_dx1, du2_dx2, du1_dx2 + du2_dx1],
        du_dx1: [du1_dx1, du2_dx1],
    }
}

/// Erdogan-Sih (1963) maximum circumferential (hoop) tensile stress crack kink angle `theta_c`
/// in radians (`[-70.53 deg, +70.53 deg]`). Numerically stable for all `K_I >= 0, K_II in R`.
#[inline]
pub fn erdogan_sih_kink_angle(ki: f64, kii: f64) -> f64 {
    let ki_eff = ki.max(0.0);
    if kii.abs() <= 1e-14 * ki_eff.max(1e-30) {
        return 0.0;
    }
    2.0 * ((-2.0 * kii) / (ki_eff + (ki_eff * ki_eff + 8.0 * kii * kii).sqrt())).atan()
}

/// Extracted 2D Stress Intensity Factors and Erdogan-Sih propagation angle at one crack tip.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SifResult2D {
    pub ki: f64,
    pub kii: f64,
    pub j_integral: f64,
    pub theta_c_rad: f64,
    pub theta_c_deg: f64,
    pub q_radius: f64,
}

/// Evaluates the integrand of the Domain Interaction Integral `M^{(1,2)}` in tip-local coordinates.
#[inline]
pub(crate) fn interaction_integrand_local(
    stress_1: [f64; 3],
    du1_dx1: [f64; 2],
    aux: &AuxiliaryState2D,
    grad_q_loc: [f64; 2],
) -> f64 {
    // Mutual strain energy density W^(1,2) = sigma^(1)_ij eps^(2)_ij
    let w12 = stress_1[0] * aux.strain[0]
        + stress_1[1] * aux.strain[1]
        + stress_1[2] * aux.strain[2];

    // j = 1 component: sigma_i1^(1) u_{i,1}^(2) + sigma_i1^(2) u_{i,1}^(1) - W^(1,2)
    let p1 = (stress_1[0] * aux.du_dx1[0] + stress_1[2] * aux.du_dx1[1])
        + (aux.stress[0] * du1_dx1[0] + aux.stress[2] * du1_dx1[1])
        - w12;

    // j = 2 component: sigma_i2^(1) u_{i,1}^(2) + sigma_i2^(2) u_{i,1}^(1)
    let p2 = (stress_1[2] * aux.du_dx1[0] + stress_1[1] * aux.du_dx1[1])
        + (aux.stress[2] * du1_dx1[0] + aux.stress[1] * du1_dx1[1]);

    p1 * grad_q_loc[0] + p2 * grad_q_loc[1]
}

/// Rotates a global 2D symmetric stress `[sxx, syy, txy]` and displacement gradient
/// `[[dux/dx, dux/dy], [duy/dx, duy/dy]]` into the tip-local frame `(tangent, normal)`.
#[inline]
fn rotate_state_to_tip_local(
    stress_g: [f64; 3],
    grad_g: [[f64; 2]; 2],
    tip: &CrackTip2D,
) -> ([f64; 3], [f64; 2]) {
    let t = tip.tangent;
    let n = tip.normal;
    let [sxx, syy, txy] = stress_g;

    let s11 = t[0] * (sxx * t[0] + txy * t[1]) + t[1] * (txy * t[0] + syy * t[1]);
    let s22 = n[0] * (sxx * n[0] + txy * n[1]) + n[1] * (txy * n[0] + syy * n[1]);
    let s12 = t[0] * (sxx * n[0] + txy * n[1]) + t[1] * (txy * n[0] + syy * n[1]);

    // du_loc / dx_1 = Q * (grad_g * t)
    let g_t0 = grad_g[0][0] * t[0] + grad_g[0][1] * t[1];
    let g_t1 = grad_g[1][0] * t[0] + grad_g[1][1] * t[1];
    let du1_dx1 = t[0] * g_t0 + t[1] * g_t1;
    let du2_dx1 = n[0] * g_t0 + n[1] * g_t1;

    ([s11, s22, s12], [du1_dx1, du2_dx1])
}

/// Extracts exact Mode-I (`K_I`) and Mode-II (`K_II`) Stress Intensity Factors for tip `tip_idx`
/// using the Moës-Dolbow-Belytschko (1999) Domain Interaction Integral (`M`-integral) with
/// plateau weight function `q(x) = sum_I N_I(x) q_I` (`q_I = 1` for `||x_I - T|| <= q_radius`).
pub fn compute_sif_2d(sol: &XfemSolution2D, tip_idx: usize, q_radius: f64) -> SifResult2D {
    let mesh = &sol.mesh;
    let tip = sol.enrichment.tips[tip_idx];
    let r_q = q_radius.max(1.5 * mesh.h_char());
    let r_q2 = r_q * r_q;

    let mut q_nodal = vec![0.0_f64; mesh.num_nodes()];
    for i in 0..mesh.num_nodes() {
        let p = mesh.node_coords(i);
        let d2 = (p[0] - tip.pos[0]).powi(2) + (p[1] - tip.pos[1]).powi(2);
        if d2 <= r_q2 {
            q_nodal[i] = 1.0;
        }
    }

    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;

    for e in 0..mesh.num_elems() {
        let nodes = mesh.elem_nodes(e);
        let q_elem = [
            q_nodal[nodes[0]],
            q_nodal[nodes[1]],
            q_nodal[nodes[2]],
            q_nodal[nodes[3]],
        ];
        let q_sum = q_elem[0] + q_elem[1] + q_elem[2] + q_elem[3];
        // grad(q) == 0 everywhere outside the transition ring (all 0 or all 1)
        if q_sum <= 0.0 || q_sum >= 4.0 {
            continue;
        }

        let cat = sol.enrichment.elem_category[e];
        let qpts: Vec<GaussPoint2D> = match cat {
            ElementCategory::Standard | ElementCategory::Blending => {
                // High-order 5x5 Gauss in the M-integral ring
                let [x0, x1, y0, y1] = mesh.elem_bounds(e);
                let jac = 0.25 * (x1 - x0) * (y1 - y0);
                let gl = gauss_legendre_1d(5);
                let mut pts = Vec::with_capacity(25);
                for &(eta, wy) in gl {
                    let y = 0.5 * ((1.0 - eta) * y0 + (1.0 + eta) * y1);
                    for &(xi, wx) in gl {
                        let x = 0.5 * ((1.0 - xi) * x0 + (1.0 + xi) * x1);
                        pts.push(GaussPoint2D {
                            x,
                            y,
                            weight: wx * wy * jac,
                            side: 0,
                        });
                    }
                }
                pts
            }
            ElementCategory::Split => {
                let sub = subdivide_element_2d(mesh, e, &sol.crack, cat);
                let rule = dunavant_tri_13();
                let mut pts = Vec::with_capacity(sub.tris.len() * rule.len());
                for tri in sub.tris {
                    let area = tri_area(tri.verts);
                    if area <= 1e-18 {
                        continue;
                    }
                    let [a, b, c] = tri.verts;
                    for &(l1, l2, l3, w) in rule {
                        pts.push(GaussPoint2D {
                            x: l1 * a[0] + l2 * b[0] + l3 * c[0],
                            y: l1 * a[1] + l2 * b[1] + l3 * c[1],
                            weight: w * area,
                            side: tri.side,
                        });
                    }
                }
                pts
            }
            ElementCategory::Tip(_) => {
                let sub = subdivide_element_2d(mesh, e, &sol.crack, cat);
                let mut pts = Vec::new();
                for tri in sub.tris {
                    append_duffy_triangle_points(tri, 6, &mut pts);
                }
                pts
            }
        };

        for gp in qpts {
            let pos = [gp.x, gp.y];
            let [xi, eta] = mesh.physical_to_ref(e, pos);
            let (_, dn) = quad4_shape_and_grad(xi, eta, mesh.hx(), mesh.hy());

            let mut dq_dx = 0.0;
            let mut dq_dy = 0.0;
            for a in 0..4 {
                dq_dx += dn[a][0] * q_elem[a];
                dq_dy += dn[a][1] * q_elem[a];
            }
            let grad_q_loc = [
                dq_dx * tip.tangent[0] + dq_dy * tip.tangent[1],
                dq_dx * tip.normal[0] + dq_dy * tip.normal[1],
            ];

            let (grad_g, stress_g) = sol.eval_grad_u_and_stress_in_elem(e, pos, gp.side);
            let (stress_loc, du_dx1_loc) = rotate_state_to_tip_local(stress_g, grad_g, &tip);

            let (r, theta, _, _) = if gp.side != 0 {
                // Convert global crack side to tip-local side (opposite for start tip)
                let tip_side = if tip.is_start { -gp.side } else { gp.side };
                tip.local_polar_sided(pos, tip_side)
            } else {
                tip.local_polar(pos)
            };
            let _ = heaviside_side(gp.side);

            let aux1 = auxiliary_mode1(r, theta, sol.material);
            let aux2 = auxiliary_mode2(r, theta, sol.material);

            m1 += gp.weight * interaction_integrand_local(stress_loc, du_dx1_loc, &aux1, grad_q_loc);
            m2 += gp.weight * interaction_integrand_local(stress_loc, du_dx1_loc, &aux2, grad_q_loc);
        }
    }

    let e_star = sol.material.e_star();
    let ki = 0.5 * e_star * m1;
    let kii = 0.5 * e_star * m2;
    let j_integral = (ki * ki + kii * kii) / e_star;
    let theta_c_rad = erdogan_sih_kink_angle(ki, kii);

    let _ = element_quadrature_2d; // keep import clean if refactored

    SifResult2D {
        ki,
        kii,
        j_integral,
        theta_c_rad,
        theta_c_deg: theta_c_rad.to_degrees(),
        q_radius: r_q,
    }
}

/// Tada-Paris-Irwin handbook exact geometry factor `F(a/W)` for a Single-Edge Notched Tension
/// (SENT) plate under uniform far-field tensile stress `sigma_0` (better than 0.5% for all `a/W`).
pub fn tada_sent_geometry_factor(a_over_w: f64) -> f64 {
    let alpha = a_over_w;
    let half_pi_a = 0.5 * PI * alpha;
    let f1 = (2.0 / (PI * alpha) * half_pi_a.tan()).sqrt();
    let f2 = (0.752 + 2.02 * alpha + 0.37 * (1.0 - half_pi_a.sin()).powi(3)) / half_pi_a.cos();
    f1 * f2
}

/// Tada-Paris-Irwin handbook exact Mode-I SIF `K_I = sigma_0 * sqrt(pi * a) * F(a/W)`.
pub fn tada_sent_ki(sigma: f64, a: f64, w: f64) -> f64 {
    sigma * (PI * a).sqrt() * tada_sent_geometry_factor(a / w)
}

/// Analytical infinite-plate SIFs `(K_I, K_II, theta_c_deg)` for a center crack of half-length `a`
/// inclined at angle `beta_rad` relative to the horizontal (`x`-axis) under uniaxial vertical
/// tension `sigma_yy = sigma`.
pub fn griffith_inclined_exact(sigma: f64, a: f64, beta_rad: f64) -> (f64, f64, f64) {
    let k0 = sigma * (PI * a).sqrt();
    let c = beta_rad.cos();
    let s = beta_rad.sin();
    let ki = k0 * c * c;
    let kii = k0 * s * c;
    let theta_c_deg = erdogan_sih_kink_angle(ki, kii).to_degrees();
    (ki, kii, theta_c_deg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level_set::{Crack2D, Mesh2D};
    use crate::solver::PlaneMode;

    #[test]
    fn auxiliary_williams_fields_satisfy_constitutive_law_exact() {
        for mode in [PlaneMode::PlaneStress, PlaneMode::PlaneStrain] {
            let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, mode).unwrap();
            for &theta in &[-2.7, -1.2, -0.2, 0.4, 1.5, 2.9] {
                let r = 0.13;
                for aux in [auxiliary_mode1(r, theta, mat), auxiliary_mode2(r, theta, mat)] {
                    let s_check = mat.stress_from_strain(aux.strain);
                    for k in 0..3 {
                        let scale = aux.stress[0].abs().max(aux.stress[1].abs()).max(1.0);
                        assert!(
                            (s_check[k] - aux.stress[k]).abs() < 1e-11 * scale,
                            "Constitutive mismatch mode={mode:?} theta={theta} k={k}: D*eps={} vs sigma={}",
                            s_check[k],
                            aux.stress[k]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn interaction_integral_recovers_exact_williams_sifs() {
        // Integrate exact Williams Mode-I + Mode-II field over a mesh q-ring with no FEM error.
        let mesh = Mesh2D::try_new(0.0, 2.0, 0.0, 2.0, 24, 24).unwrap();
        let tip = CrackTip2D {
            pos: [1.023, 0.987],
            tangent: [0.8, 0.6],
            normal: [-0.6, 0.8],
            angle_rad: 0.6_f64.atan2(0.8),
            is_start: false,
        };
        let crack = Crack2D::edge_crack(
            [tip.pos[0] - 0.6 * tip.tangent[0], tip.pos[1] - 0.6 * tip.tangent[1]],
            tip.pos,
        )
        .unwrap();
        let mat = ElasticMaterial2D::try_new(100.0, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
        let ki_true = 2.75;
        let kii_true = -1.35;

        let r_q = 0.35;
        let q_nodal: Vec<f64> = (0..mesh.num_nodes())
            .map(|i| {
                let p = mesh.node_coords(i);
                let d = ((p[0] - tip.pos[0]).powi(2) + (p[1] - tip.pos[1]).powi(2)).sqrt();
                if d <= r_q { 1.0 } else { 0.0 }
            })
            .collect();

        let mut m1 = 0.0;
        let mut m2 = 0.0;
        let gl = gauss_legendre_1d(5);
        for e in 0..mesh.num_elems() {
            let nodes = mesh.elem_nodes(e);
            let qe = [
                q_nodal[nodes[0]],
                q_nodal[nodes[1]],
                q_nodal[nodes[2]],
                q_nodal[nodes[3]],
            ];
            let qs: f64 = qe.iter().sum();
            if qs <= 0.0 || qs >= 4.0 {
                continue;
            }
            let [x0, x1, y0, y1] = mesh.elem_bounds(e);
            let jac = 0.25 * (x1 - x0) * (y1 - y0);
            let mut qpts = Vec::new();
            let sub = subdivide_element_2d(&mesh, e, &crack, ElementCategory::Split);
            let chain = crate::level_set::clip_crack_to_box(&crack, [x0, x1, y0, y1]);
            if chain.len() >= 2 && !crate::level_set::chain_lies_on_single_edge(&chain, [x0, x1, y0, y1]) {
                for tri in sub.tris {
                    let area = tri_area(tri.verts);
                    let [a, b, c] = tri.verts;
                    for &(l1, l2, l3, w) in dunavant_tri_13() {
                        qpts.push(GaussPoint2D {
                            x: l1 * a[0] + l2 * b[0] + l3 * c[0],
                            y: l1 * a[1] + l2 * b[1] + l3 * c[1],
                            weight: w * area,
                            side: tri.side,
                        });
                    }
                }
            } else {
                for &(eta, wy) in gl {
                    let y = 0.5 * ((1.0 - eta) * y0 + (1.0 + eta) * y1);
                    for &(xi, wx) in gl {
                        let x = 0.5 * ((1.0 - xi) * x0 + (1.0 + xi) * x1);
                        qpts.push(GaussPoint2D {
                            x,
                            y,
                            weight: wx * wy * jac,
                            side: 0,
                        });
                    }
                }
            }

            for gp in qpts {
                let pos = [gp.x, gp.y];
                let [xi, eta] = mesh.physical_to_ref(e, pos);
                let (_, dn) = quad4_shape_and_grad(xi, eta, mesh.hx(), mesh.hy());
                let mut dq_dx = 0.0;
                let mut dq_dy = 0.0;
                for a in 0..4 {
                    dq_dx += dn[a][0] * qe[a];
                    dq_dy += dn[a][1] * qe[a];
                }
                let gq_loc = [
                    dq_dx * tip.tangent[0] + dq_dy * tip.tangent[1],
                    dq_dx * tip.normal[0] + dq_dy * tip.normal[1],
                ];
                let (r, theta, _, _) = tip.local_polar(pos);
                let a1 = auxiliary_mode1(r, theta, mat);
                let a2 = auxiliary_mode2(r, theta, mat);
                let s1 = [
                    ki_true * a1.stress[0] + kii_true * a2.stress[0],
                    ki_true * a1.stress[1] + kii_true * a2.stress[1],
                    ki_true * a1.stress[2] + kii_true * a2.stress[2],
                ];
                let du1 = [
                    ki_true * a1.du_dx1[0] + kii_true * a2.du_dx1[0],
                    ki_true * a1.du_dx1[1] + kii_true * a2.du_dx1[1],
                ];
                m1 += gp.weight * interaction_integrand_local(s1, du1, &a1, gq_loc);
                m2 += gp.weight * interaction_integrand_local(s1, du1, &a2, gq_loc);
            }
        }
        let ki_rec = 0.5 * mat.e_star() * m1;
        let kii_rec = 0.5 * mat.e_star() * m2;
        assert!(
            (ki_rec - ki_true).abs() / ki_true.abs() < 1e-4,
            "K_I recovery failed: got {ki_rec}, expected {ki_true}"
        );
        assert!(
            (kii_rec - kii_true).abs() / kii_true.abs() < 1e-4,
            "K_II recovery failed: got {kii_rec}, expected {kii_true}"
        );
    }

    #[test]
    fn erdogan_sih_angle_matches_45deg_analytical() {
        let theta_deg = erdogan_sih_kink_angle(1.0, 1.0).to_degrees();
        assert!((theta_deg - (-53.130_102_354_155_98)).abs() < 1e-10);
        assert!(erdogan_sih_kink_angle(1.0, 0.0).abs() < 1e-14);
        assert!((erdogan_sih_kink_angle(1.0, -1.0).to_degrees() - 53.130_102_354_155_98).abs() < 1e-10);
    }
}
