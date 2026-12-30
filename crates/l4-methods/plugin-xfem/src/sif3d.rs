//! Full 3D Mixed-Mode (`K_I, K_II, K_III`) Domain Interaction Integral along arbitrary curved
//! or non-planar 3D crack fronts + Richard (2005) 3D mixed-mode kink/twist criterion +
//! Sneddon penny-shaped & Newman-Raju semi-elliptical analytical reference formulas.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::quadrature::gauss_legendre_1d;
use crate::sif::{auxiliary_mode1, auxiliary_mode2, erdogan_sih_kink_angle, AuxiliaryState2D};
use crate::solver::{ElasticMaterial2D, PlaneMode};
use crate::solver3d_general::{hex8_general_quadrature_3d, mat_vec_3, GeneralXfemSolution3D};
use crate::surface3d::{dot3, scale3, sub3};
use crate::xfem3d::ElasticMaterial3D;

/// Local 3D Stress Intensity Factors and Richard mixed-mode fracture angles at one front vertex.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrontSif3D {
    pub front_index: usize,
    pub pos: [f64; 3],
    pub ki: f64,
    pub kii: f64,
    pub kiii: f64,
    /// Richard (2005) 3D equivalent mixed-mode SIF `K_eq`.
    pub k_eq: f64,
    /// In-plane kink angle `theta_c` (degrees) from Erdogan-Sih.
    pub theta_c_deg: f64,
    /// Out-of-plane Mode-III twist angle `psi_c` (degrees) from Richard/Schöllmann.
    pub psi_c_deg: f64,
}

/// Auxiliary 3D Williams Mode-III anti-plane tearing field (`K_III_aux = 1.0`) in local Frenet
/// coordinates `(x1 = n, x2 = b, x3 = t)`.
///
/// Only `du3/dx1`, `du3/dx2` and `s13`, `s23` are non-zero.
#[inline]
pub fn auxiliary_mode3_3d(r: f64, theta: f64, mu: f64) -> ([f64; 2], [f64; 2]) {
    let rr = r.max(1e-12);
    let fac = 1.0 / (2.0 * std::f64::consts::PI * rr).sqrt();
    let s = (0.5 * theta).sin();
    let c = (0.5 * theta).cos();
    let s13 = -fac * s;
    let s23 = fac * c;
    let du3_dx1 = s13 / mu;
    let du3_dx2 = s23 / mu;
    ([du3_dx1, du3_dx2], [s13, s23])
}

/// Richard (2005) 3D equivalent mixed-mode SIF `K_v` and out-of-plane twist angle `psi_c` (deg).
pub fn richard_3d_criterion(ki: f64, kii: f64, kiii: f64, nu: f64) -> (f64, f64, f64) {
    const ALPHA1: f64 = 1.155;
    const ALPHA2: f64 = 1.0;
    let k1_pos = ki.max(0.0);
    let k_eq = 0.5 * k1_pos
        + 0.5 * (k1_pos * k1_pos + 4.0 * (ALPHA1 * kii).powi(2) + 4.0 * (ALPHA2 * kiii).powi(2)).sqrt();
    let theta_c_deg = erdogan_sih_kink_angle(ki, kii).to_degrees();
    let denom = ((1.0 - 2.0 * nu) * ki.abs()).max(1e-12 * k_eq.max(1.0));
    let psi_c_deg = (0.5 * (2.0 * kiii).atan2(denom)).to_degrees().clamp(-45.0, 45.0);
    (k_eq, theta_c_deg, psi_c_deg)
}

/// Exact Sneddon (1946) analytical Mode-I SIF for a penny-shaped internal crack of radius `a`
/// in an infinite 3D elastic body under remote uniaxial tension `sigma`:
/// `K_I = (2 / pi) * sigma * sqrt(pi * a)`.
pub fn sneddon_penny_crack_ki(sigma: f64, radius_a: f64) -> f64 {
    (2.0 / std::f64::consts::PI) * sigma * (std::f64::consts::PI * radius_a).sqrt()
}

/// Newman-Raju (1981) Mode-I SIF for a semi-elliptical surface crack of depth `a`, surface
/// half-length `c` in a finite-thickness plate of thickness `t` and width `2b` under uniform
/// tension `sigma`, evaluated at parametric angle `phi_rad` (`phi = pi/2` at deepest point,
/// `phi = 0` at free surface).
pub fn newman_raju_semi_elliptical_ki(
    sigma: f64,
    a: f64,
    c: f64,
    t: f64,
    b: f64,
    phi_rad: f64,
) -> f64 {
    let a_over_c = (a / c).min(1.0);
    let a_over_t = (a / t).clamp(1e-4, 0.85);
    let q = 1.0 + 1.464 * a_over_c.powf(1.65);
    let m1 = 1.13 - 0.09 * a_over_c;
    let m2 = -0.54 + 0.89 / (0.2 + a_over_c);
    let m3 = 0.5 - 1.0 / (0.65 + a_over_c) + 14.0 * (1.0 - a_over_c).powf(24.0);
    let g = 1.0 + (0.1 + 0.35 * a_over_t * a_over_t) * (1.0 - phi_rad.sin()).powi(2);
    let f_phi = ((a_over_c * phi_rad.cos()).powi(2) + phi_rad.sin().powi(2)).powf(0.25);
    let f_w = (0.5 * std::f64::consts::PI * (c / b).min(0.45) * a_over_t.sqrt())
        .cos()
        .max(0.2)
        .recip()
        .sqrt();
    let f_factor = (m1 + m2 * a_over_t * a_over_t + m3 * a_over_t.powi(4)) * f_phi * g * f_w;
    sigma * (std::f64::consts::PI * a / q).sqrt() * f_factor
}

/// Rotates a symmetric 3x3 stress tensor `[sxx, syy, szz, sxy, syz, sxz]` into the local
/// orthonormal frame `R = [e1; e2; e3]` (rows are local unit axes): `S_loc = R * S * R^T`.
#[inline]
fn rotate_stress_to_local(s: [f64; 6], r: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let sm = [
        [s[0], s[3], s[5]],
        [s[3], s[1], s[4]],
        [s[5], s[4], s[2]],
    ];
    let mut tmp = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tmp[i][j] = r[i][0] * sm[0][j] + r[i][1] * sm[1][j] + r[i][2] * sm[2][j];
        }
    }
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = tmp[i][0] * r[j][0] + tmp[i][1] * r[j][1] + tmp[i][2] * r[j][2];
        }
    }
    out
}

/// Rotates a 3x3 displacement gradient `G_ij = du_i/dx_j` into local frame `R`: `G_loc = R * G * R^T`.
#[inline]
fn rotate_grad_to_local(g: [[f64; 3]; 3], r: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut tmp = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tmp[i][j] = r[i][0] * g[0][j] + r[i][1] * g[1][j] + r[i][2] * g[2][j];
        }
    }
    let mut out = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = tmp[i][0] * r[j][0] + tmp[i][1] * r[j][1] + tmp[i][2] * r[j][2];
        }
    }
    out
}

/// Computes local 3D Mixed-Mode interaction integrand `(m1, m2, m3)` at a quadrature point given:
/// - `s1`: actual 3x3 Cauchy stress in local Frenet frame `(e1=n, e2=b, e3=t)`
/// - `g1`: actual 3x3 displacement gradient `du_i/dx_j` in local Frenet frame
/// - `dq_loc`: local gradient `[dq/de1, dq/de2, dq/de3]`
/// - `(r, theta)`: local cylindrical coordinates around the crack front
pub fn interaction_integrand_3d_local(
    s1: [[f64; 3]; 3],
    g1: [[f64; 3]; 3],
    dq_loc: [f64; 3],
    r: f64,
    theta: f64,
    mat: ElasticMaterial3D,
) -> (f64, f64, f64) {
    let e_val = mat.e;
    let nu = mat.nu;
    let mu = e_val / (2.0 * (1.0 + nu));
    let mat2d = ElasticMaterial2D {
        e: e_val,
        nu,
        thickness: 1.0,
        mode: PlaneMode::PlaneStrain,
    };

    // Mode I auxiliary (2D plane strain extended to 3D with s33 = nu*(s11+s22), eps33 = 0)
    let aux1 = auxiliary_mode1(r, theta, mat2d);
    let m1 = eval_inplane_mode_integrand(s1, g1, dq_loc, aux1, nu);

    // Mode II auxiliary (2D plane strain extended to 3D)
    let aux2 = auxiliary_mode2(r, theta, mat2d);
    let m2 = eval_inplane_mode_integrand(s1, g1, dq_loc, aux2, nu);

    // Mode III auxiliary (anti-plane tearing: u3_aux, s13_aux, s23_aux)
    let ([du3_dx1_2, du3_dx2_2], [s13_2, s23_2]) = auxiliary_mode3_3d(r, theta, mu);
    // Interaction strain energy W^(1,2) = s1_ij * eps2_ij = s1_13 * du3_dx1_2 + s1_23 * du3_dx2_2
    let w12_3 = s1[0][2] * du3_dx1_2 + s1[1][2] * du3_dx2_2;
    // P_1j = s1_3j * u3_2,1 + s2_3j * u3_1,1 - W * delta_1j
    let p11_3 = s1[2][0] * du3_dx1_2 + s13_2 * g1[2][0] - w12_3;
    let p12_3 = s1[2][1] * du3_dx1_2 + s23_2 * g1[2][0];
    let p13_3 = s1[2][2] * du3_dx1_2; // s2_33 = 0
    let m3 = p11_3 * dq_loc[0] + p12_3 * dq_loc[1] + p13_3 * dq_loc[2];

    (m1, m2, m3)
}

#[inline]
fn eval_inplane_mode_integrand(
    s1: [[f64; 3]; 3],
    g1: [[f64; 3]; 3],
    dq_loc: [f64; 3],
    aux: AuxiliaryState2D,
    nu: f64,
) -> f64 {
    let s2_2d = aux.stress;
    let e2_2d = aux.strain; // [eps11, eps22, gamma12]
    let s2 = [
        [s2_2d[0], s2_2d[2], 0.0],
        [s2_2d[2], s2_2d[1], 0.0],
        [0.0, 0.0, nu * (s2_2d[0] + s2_2d[1])],
    ];
    // Interaction strain energy W^(1,2) = s1_ij * eps2_ij (only 11, 22, 12 non-zero in eps2)
    let w12 = s1[0][0] * e2_2d[0] + s1[1][1] * e2_2d[1] + s1[0][1] * e2_2d[2];

    // P_1j = sum_{i=0..2} (s1_{ij} * u2_{i,1} + s2_{ij} * u1_{i,1}) - W * delta_{1j}
    let mut sum = 0.0_f64;
    for j in 0..3 {
        let mut p1j = 0.0_f64;
        for i in 0..2 {
            p1j += s1[i][j] * aux.du_dx1[i] + s2[i][j] * g1[i][0];
        }
        if j == 2 {
            p1j += s2[2][2] * g1[2][0];
        }
        if j == 0 {
            p1j -= w12;
        }
        sum += p1j * dq_loc[j];
    }
    sum
}

/// Computes `K_I, K_II, K_III, K_eq, theta_c, psi_c` at every active front vertex of
/// `sol.surface` using a 3D cylindrical domain interaction integral of radius `r_q` and
/// axial half-length `half_len_q`.
pub fn compute_front_sifs_3d(
    sol: &GeneralXfemSolution3D,
    r_q: f64,
    half_len_q: f64,
) -> Vec<FrontSif3D> {
    let e_prime = sol.material.e / (1.0 - sol.material.nu * sol.material.nu);
    let mu = sol.material.e / (2.0 * (1.0 + sol.material.nu));
    let mesh = &sol.mesh;
    let hx = mesh.hx();
    let hy = mesh.hy();
    let hz = mesh.hz();
    let gl2 = gauss_legendre_1d(2);

    (0..sol.surface.front.len())
        .into_par_iter()
        .map(|fi| {
            let fv = sol.surface.front[fi];
            let frame = [fv.normal_n, fv.binormal_b, fv.tangent_t];
            let reach = r_q.hypot(half_len_q) + hx.max(hy).max(hz);

            // Smooth plateau-ramp weight function `q = q_r(ls.r_front) * q_s(s_along)`:
            // `ls.r_front` is perpendicular to the crack front, while `s_along = |ls.front_point - fv.pos|`
            // measures distance strictly ALONG the front curve (zero coupling between radial & axial ramps!).
            let plateau_ramp = |u: f64| -> f64 {
                if u <= 0.25 {
                    1.0
                } else if u >= 1.0 {
                    0.0
                } else {
                    (1.0 - u) / 0.75
                }
            };
            let eval_q_node_idx = |nid: usize| -> f64 {
                let ls = sol.node_ls[nid];
                let d_front = sub3(ls.front_point, fv.pos);
                let s_along = dot3(d_front, d_front).sqrt();
                plateau_ramp(ls.r_front / r_q) * plateau_ramp(s_along / half_len_q)
            };

            // Compute exact effective front integral weight
            // `A_q = integral_{front} q_interp(p(s)) * (n_seg . n_fv) ds`
            // matching a constant-direction virtual extension `q(x) * n_fv` (zero div(n_fv) curvature bias!).
            let nf_pts = sol.surface.front.len();
            let n_fsegs = sol.surface.num_front_segments();
            let mut a_q = 0.0_f64;
            let sub_n = 6usize;
            for seg in 0..n_fsegs {
                let f0 = sol.surface.front[seg];
                let f1 = sol.surface.front[(seg + 1) % nf_pts];
                let p0 = f0.pos;
                let p1 = f1.pos;
                let seg_vec = sub3(p1, p0);
                let seg_len = dot3(seg_vec, seg_vec).sqrt();
                if seg_len <= 1e-14 {
                    continue;
                }
                let ds = seg_len / (sub_n as f64);
                for k in 0..sub_n {
                    let frac = (k as f64 + 0.5) / (sub_n as f64);
                    let p_s = [
                        p0[0] + frac * seg_vec[0],
                        p0[1] + frac * seg_vec[1],
                        p0[2] + frac * seg_vec[2],
                    ];
                    let rel_s = sub3(p_s, fv.pos);
                    if dot3(rel_s, rel_s).sqrt() > reach {
                        continue;
                    }
                    let n_seg = [
                        (1.0 - frac) * f0.normal_n[0] + frac * f1.normal_n[0],
                        (1.0 - frac) * f0.normal_n[1] + frac * f1.normal_n[1],
                        (1.0 - frac) * f0.normal_n[2] + frac * f1.normal_n[2],
                    ];
                    let cos_proj = dot3(n_seg, fv.normal_n).max(0.0);
                    let pe = sol.locate_elem([
                        p_s[0].clamp(0.0, mesh.lx),
                        p_s[1].clamp(0.0, mesh.ly),
                        p_s[2].clamp(0.0, mesh.lz),
                    ]);
                    let pnodes = mesh.elem_nodes(pe);
                    let [xi, eta, zeta] = mesh.physical_to_ref(pe, p_s);
                    let (n_val, _) = crate::xfem3d::hex8_shape_and_grad(xi, eta, zeta, hx, hy, hz);
                    let mut q_interp = 0.0_f64;
                    for a in 0..8 {
                        q_interp += n_val[a] * eval_q_node_idx(pnodes[a]);
                    }
                    a_q += q_interp * cos_proj * ds;
                }
            }
            let a_q = a_q.max(1e-12);

            let ex_lo = (((fv.pos[0] - reach) / hx).floor() as isize).clamp(0, (mesh.nx - 1) as isize) as usize;
            let ex_hi = (((fv.pos[0] + reach) / hx).floor() as isize).clamp(0, (mesh.nx - 1) as isize) as usize;
            let ey_lo = (((fv.pos[1] - reach) / hy).floor() as isize).clamp(0, (mesh.ny - 1) as isize) as usize;
            let ey_hi = (((fv.pos[1] + reach) / hy).floor() as isize).clamp(0, (mesh.ny - 1) as isize) as usize;
            let ez_lo = (((fv.pos[2] - reach) / hz).floor() as isize).clamp(0, (mesh.nz - 1) as isize) as usize;
            let ez_hi = (((fv.pos[2] + reach) / hz).floor() as isize).clamp(0, (mesh.nz - 1) as isize) as usize;

            let mut m1_sum = 0.0_f64;
            let mut m2_sum = 0.0_f64;
            let mut m3_sum = 0.0_f64;

            for ey in ey_lo..=ey_hi {
                for ex in ex_lo..=ex_hi {
                    for ez in ez_lo..=ez_hi {
                        let e = mesh.elem_id(ex, ey, ez);
                        let nodes = mesh.elem_nodes(e);
                        // Nodal values of curved-front conforming plateau-ramp weight q
                        let mut q_nod = [0.0_f64; 8];
                        let mut q_min = f64::INFINITY;
                        let mut q_max = f64::NEG_INFINITY;
                        for a in 0..8 {
                            let qv = eval_q_node_idx(nodes[a]);
                            q_nod[a] = qv;
                            q_min = q_min.min(qv);
                            q_max = q_max.max(qv);
                        }
                        if q_max <= 1e-14 || (q_max - q_min) <= 1e-14 {
                            continue;
                        }

                        let cat = sol.elem_category[e];
                        let has_front = nodes.iter().any(|&nid| sol.front_dof[nid].is_some());
                        let qpts = match cat {
                            crate::level_set::ElementCategory::Standard => {
                                // Use 2x2x2 Gauss for speed in outer ring
                                let [x0, x1, y0, y1, z0, z1] = mesh.elem_bounds(e);
                                let jac = 0.125 * (x1 - x0) * (y1 - y0) * (z1 - z0);
                                let mut pts = Vec::with_capacity(8);
                                for &(zeta, wz) in gl2 {
                                    for &(eta, wy) in gl2 {
                                        for &(xi, wx) in gl2 {
                                            pts.push(crate::quadrature::GaussPoint3D {
                                                x: x0 + 0.5 * (xi + 1.0) * (x1 - x0),
                                                y: y0 + 0.5 * (eta + 1.0) * (y1 - y0),
                                                z: z0 + 0.5 * (zeta + 1.0) * (z1 - z0),
                                                weight: wx * wy * wz * jac,
                                                side: 0,
                                            });
                                        }
                                    }
                                }
                                pts
                            }
                            _ => hex8_general_quadrature_3d(mesh, e, cat, &sol.node_ls, has_front),
                        };

                        for gp in qpts {
                            let pos = [gp.x, gp.y, gp.z];
                            let [xi, eta, zeta] = mesh.physical_to_ref(e, pos);
                            let (_, dn) = crate::xfem3d::hex8_shape_and_grad(xi, eta, zeta, hx, hy, hz);
                            let mut dq_glob = [0.0_f64; 3];
                            for a in 0..8 {
                                dq_glob[0] += dn[a][0] * q_nod[a];
                                dq_glob[1] += dn[a][1] * q_nod[a];
                                dq_glob[2] += dn[a][2] * q_nod[a];
                            }
                            if dot3(dq_glob, dq_glob) <= 1e-28 {
                                continue;
                            }
                            // Constant virtual extension direction `frame` (zero div(e1) curvature bias!)
                            // paired with exact curved-front polar coords `(ls_gp.r_front, ls_gp.theta)`.
                            let ls_gp = sol.surface.eval_level_set(pos);
                            let r_loc = ls_gp.r_front;
                            if r_loc <= 1e-10 {
                                continue;
                            }
                            let dq_loc = mat_vec_3(frame, dq_glob);

                            let (grad_u_glob, stress_glob) =
                                sol.eval_grad_u_and_stress_in_elem(e, pos, gp.side);
                            let s1_loc = rotate_stress_to_local(stress_glob, frame);
                            let g1_loc = rotate_grad_to_local(grad_u_glob, frame);

                            let mut theta_loc = ls_gp.theta;
                            if gp.side != 0 && ls_gp.psi < 0.0 && ls_gp.phi.abs() < 1e-9 * r_loc {
                                theta_loc = if gp.side > 0 {
                                    std::f64::consts::PI
                                } else {
                                    -std::f64::consts::PI
                                };
                            }

                            let (i1, i2, i3) = interaction_integrand_3d_local(
                                s1_loc,
                                g1_loc,
                                dq_loc,
                                r_loc,
                                theta_loc,
                                sol.material,
                            );
                            m1_sum += i1 * gp.weight;
                            m2_sum += i2 * gp.weight;
                            m3_sum += i3 * gp.weight;
                        }
                    }
                }
            }

            let ki = 0.5 * e_prime * (m1_sum / a_q);
            let kii = 0.5 * e_prime * (m2_sum / a_q);
            let kiii = mu * (m3_sum / a_q);
            let (k_eq, theta_c_deg, psi_c_deg) =
                richard_3d_criterion(ki, kii, kiii, sol.material.nu);

            FrontSif3D {
                front_index: fi,
                pos: fv.pos,
                ki,
                kii,
                kiii,
                k_eq,
                theta_c_deg,
                psi_c_deg,
            }
        })
        .collect()
}

/// Computes the 3D propagation extension vector `[dx, dy, dz]` for every front vertex given
/// local SIFs `sifs`, base max step `delta_a_max`, Paris-like exponent `growth_exp` (`0.0` for
/// uniform advance, `2.0` for curvature-driven non-uniform advance), and `enable_twist`.
pub fn compute_3d_front_extensions(
    front: &[crate::surface3d::FrontVertex3D],
    sifs: &[FrontSif3D],
    delta_a_max: f64,
    growth_exp: f64,
    max_kink_deg: f64,
    max_twist_deg: f64,
    enable_twist: bool,
    front_closed: bool,
) -> Vec<[f64; 3]> {
    let nf = front.len();
    let k_max = sifs
        .iter()
        .map(|s| s.k_eq.max(0.0))
        .fold(0.0_f64, f64::max)
        .max(1e-12);

    // Compute front midpoint along arc length for coherent helical Mode-III twisting
    let mut s_coord = vec![0.0_f64; nf];
    for i in 1..nf {
        let d = sub3(front[i].pos, front[i - 1].pos);
        s_coord[i] = s_coord[i - 1] + dot3(d, d).sqrt();
    }
    let s_tot = s_coord.last().copied().unwrap_or(1.0).max(1e-12);
    let s_mid = 0.5 * s_tot;

    (0..nf)
        .map(|i| {
            let fv = front[i];
            let sf = sifs[i];
            let ratio = (sf.k_eq.max(0.0) / k_max).clamp(0.15, 1.0);
            let da = if growth_exp > 0.0 {
                delta_a_max * ratio.powf(growth_exp)
            } else {
                delta_a_max
            };

            let kink = sf.theta_c_deg.clamp(-max_kink_deg, max_kink_deg).to_radians();
            // Base in-plane kinked direction in local (n, b) plane
            let mut dir = [
                kink.cos() * fv.normal_n[0] + kink.sin() * fv.binormal_b[0],
                kink.cos() * fv.normal_n[1] + kink.sin() * fv.binormal_b[1],
                kink.cos() * fv.normal_n[2] + kink.sin() * fv.binormal_b[2],
            ];

            // Mode-III helical twist: under positive K_III (tau_23 > 0) with K_I > 0 (sigma_22 > 0),
            // the maximum principal tensile stress n_1 tilts into the (+e2, +e3) quadrant by psi_c,
            // so the crack surface normal aligns with n_1 => dy/dz = -tan(psi_c) (negative slope!).
            // Rotating opposite ends of the front by `-sin(psi_c) * s_norm` along `b` aligns the
            // advancing 3D crack helically perpendicular to sigma_1 so K_III relaxes toward 0!
            if enable_twist && !front_closed && nf >= 2 {
                let psi_rad = sf.psi_c_deg.clamp(-max_twist_deg, max_twist_deg).to_radians();
                let s_norm = (s_coord[i] - s_mid) / (0.5 * s_tot); // [-1, +1] across front width
                let twist_b = -0.65 * psi_rad.sin() * s_norm;
                dir = [
                    dir[0] + twist_b * fv.binormal_b[0],
                    dir[1] + twist_b * fv.binormal_b[1],
                    dir[2] + twist_b * fv.binormal_b[2],
                ];
            }

            let n_dir = dot3(dir, dir).sqrt().max(1e-12);
            scale3(dir, da / n_dir)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quadrature::gauss_legendre_1d;

    #[test]
    fn exact_3d_williams_mode1_mode2_mode3_recover_unit_sifs() {
        // Integrate exact analytical 3D Williams fields (K_I=2.5, K_II=-1.2, K_III=1.8)
        // over a cylindrical q-domain of radius R_q = 0.25, half-length L_q = 0.20!
        let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
        let e_prime = mat.e / (1.0 - mat.nu * mat.nu);
        let mu = mat.e / (2.0 * (1.0 + mat.nu));

        let ki_ex = 2.5_f64;
        let kii_ex = -1.2_f64;
        let kiii_ex = 1.8_f64;

        let r_q = 0.25_f64;
        let l_q = 0.20_f64;
        let gl_r = gauss_legendre_1d(6);
        let gl_t = gauss_legendre_1d(6);
        let gl_z = gauss_legendre_1d(4);

        let mut m1 = 0.0;
        let mut m2 = 0.0;
        let mut m3 = 0.0;
        let n_seg_t = 12usize;
        let dt = 2.0 * std::f64::consts::PI / (n_seg_t as f64);

        for &(z_ref, wz) in gl_z {
            // Split [-l_q, 0] and [0, l_q] cleanly so |z| is smooth on each half
            for sign_z in [-1.0_f64, 1.0_f64] {
                let s = sign_z * 0.5 * (z_ref + 1.0) * l_q;
                let qs = 1.0 - s.abs() / l_q;
                let dqs_ds = -sign_z / l_q;
                let w_s = wz * 0.5 * l_q;

                for &(r_ref, wr) in gl_r {
                    let r = 0.5 * (r_ref + 1.0) * r_q;
                    let qr = 1.0 - r / r_q;
                    let dqr_dr = -1.0 / r_q;
                    let w_r = wr * 0.5 * r_q;

                    for st in 0..n_seg_t {
                        let t0 = -std::f64::consts::PI + (st as f64) * dt;
                        for &(t_ref, wt) in gl_t {
                            let theta = t0 + 0.5 * (t_ref + 1.0) * dt;
                            let w_t = wt * 0.5 * dt;
                            let dvol = r * w_r * w_t * w_s;

                            let dq_loc = [
                                dqr_dr * theta.cos() * qs,
                                dqr_dr * theta.sin() * qs,
                                qr * dqs_ds,
                            ];

                            // Superpose exact Mode I + II + III fields
                            let mat2d = ElasticMaterial2D {
                                e: mat.e,
                                nu: mat.nu,
                                thickness: 1.0,
                                mode: PlaneMode::PlaneStrain,
                            };
                            let a1 = auxiliary_mode1(r, theta, mat2d);
                            let a2 = auxiliary_mode2(r, theta, mat2d);
                            let ([du3_dx1_3, du3_dx2_3], [s13_3, s23_3]) =
                                auxiliary_mode3_3d(r, theta, mu);

                            let sxx = ki_ex * a1.stress[0] + kii_ex * a2.stress[0];
                            let syy = ki_ex * a1.stress[1] + kii_ex * a2.stress[1];
                            let sxy = ki_ex * a1.stress[2] + kii_ex * a2.stress[2];
                            let szz = mat.nu * (sxx + syy);
                            let s1 = [
                                [sxx, sxy, kiii_ex * s13_3],
                                [sxy, syy, kiii_ex * s23_3],
                                [kiii_ex * s13_3, kiii_ex * s23_3, szz],
                            ];
                            let du1_dx1 = ki_ex * a1.du_dx1[0] + kii_ex * a2.du_dx1[0];
                            let du2_dx1 = ki_ex * a1.du_dx1[1] + kii_ex * a2.du_dx1[1];
                            let g1 = [
                                [du1_dx1, 0.0, 0.0],
                                [du2_dx1, 0.0, 0.0],
                                [kiii_ex * du3_dx1_3, kiii_ex * du3_dx2_3, 0.0],
                            ];

                            let (i1, i2, i3) =
                                interaction_integrand_3d_local(s1, g1, dq_loc, r, theta, mat);
                            m1 += i1 * dvol;
                            m2 += i2 * dvol;
                            m3 += i3 * dvol;
                        }
                    }
                }
            }
        }

        let a_q = l_q;
        let ki_c = 0.5 * e_prime * (m1 / a_q);
        let kii_c = 0.5 * e_prime * (m2 / a_q);
        let kiii_c = mu * (m3 / a_q);
        assert!((ki_c - ki_ex).abs() < 1e-4, "KI={} vs {}", ki_c, ki_ex);
        assert!((kii_c - kii_ex).abs() < 1e-4, "KII={} vs {}", kii_c, kii_ex);
        assert!((kiii_c - kiii_ex).abs() < 1e-4, "KIII={} vs {}", kiii_c, kiii_ex);
    }
}
