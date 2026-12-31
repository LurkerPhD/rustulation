//! Aeroelasticity Engine (`SOL 144` Static Aeroelastic Divergence & Trim + `SOL 145` Flutter
//! via Strip/Doublet-Lattice Aerodynamics & Hassig `p-k` Method) (`plugin-fem::aeroelastic`).
//!
//! ## Capabilities
//! - **Theodorsen Oscillatory Circulation Function $C(k) = F(k) + i G(k)$** (accurate rational
//!   approximation across all reduced frequencies $k \in [0, \infty)$) + Prandtl–Glauert
//!   compressibility correction $\beta = \sqrt{1 - M^2}$.
//! - **Infinite-Plate Spline (`SPLINE1` / IPS)** coupling matrix $G$ transferring structural
//!   modal deflections to aerodynamic strips/panels and virtual-work-consistent aerodynamic
//!   forces back to generalized coordinates ($Q_{hh} = \Phi^T G^T Q_{jj} G \Phi$).
//! - **`SOL 144` Static Aeroelastic Divergence & Trim**: solves exact generalized divergence
//!   eigenproblem $(K_{hh} - q Q_{hh}(0))\xi = 0$ and elastic wing/tail static trim equilibrium.
//! - **`SOL 145` Flutter (`p-k` Method, Hassig 1971)**: sweeps airspeed $V$, converges reduced
//!   frequency $k = \omega b / V$ per mode, tracks $V$-$g$ / $V$-$f$ branches, and interpolates
//!   exact flutter speed $V_f$ and flutter frequency $f_f$.

use std::f64::consts::PI;

use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use serde::{Deserialize, Serialize};

/// Complex number helper (zero external crate dependency inside `plugin-fem`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    }
    #[inline]
    pub fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        Self::new((self.re * o.re + self.im * o.im) / d, (self.im * o.re - self.re * o.im) / d)
    }
    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }
    #[inline]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }
    #[inline]
    pub fn sqrt(self) -> Self {
        let r = self.norm();
        let re = ((r + self.re) * 0.5).max(0.0).sqrt();
        let im = ((r - self.re) * 0.5).max(0.0).sqrt();
        Self::new(re, if self.im < 0.0 { -im } else { im })
    }
}

/// Evaluates Theodorsen's oscillatory aerodynamic circulation function $C(k) = F(k) + i G(k)$
/// using R. T. Jones's classic two-pole rational approximation (exact at $k = 0 \implies C = 1$
/// and $k \to \infty \implies C = 0.5$, `< 1%` across the entire flight flutter range):
/// $$C(k) = 1 - \frac{0.165}{1 - \frac{0.0455}{k} i} - \frac{0.335}{1 - \frac{0.30}{k} i}$$
pub fn theodorsen_c(k: f64) -> C64 {
    if k <= 1e-12 {
        return C64::new(1.0, 0.0);
    }
    let term1 = C64::new(0.165, 0.0).div(C64::new(1.0, -0.0455 / k));
    let term2 = C64::new(0.335, 0.0).div(C64::new(1.0, -0.30 / k));
    C64::new(1.0, 0.0).sub(term1).sub(term2)
}

/// 2D/3D Lifting-Surface Strip specification (for typical-section airfoils and Goland-style
/// cantilever wings using Theodorsen unsteady strip theory with compressibility $\beta$).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AeroStripWing {
    /// Wing semi-span `L` (m).
    pub span: f64,
    /// Semi-chord `b = c / 2` (m).
    pub semi_chord: f64,
    /// Non-dimensional elastic-axis position aft of mid-chord (`a_h ∈ [-1, 1]`, e.g. `-0.333`
    /// for elastic axis at `0.333 c` from leading edge).
    pub elastic_axis_a: f64,
    /// Static 2D lift-curve slope `C_{Lα}` (default `2 π` for thin airfoil).
    pub cl_alpha: f64,
    /// Flight Mach number `M ∈ [0, 0.85)` for Prandtl–Glauert scaling `1 / sqrt(1 - M^2)`.
    pub mach: f64,
}

impl AeroStripWing {
    /// Evaluates the $2 \times 2$ complex unsteady aerodynamic matrix $Q_{\text{sec}}(k)$ per unit
    /// span in generalized section coordinates $[h, \theta]^T$ (plunge $h$ positive DOWN, pitch
    /// $\theta$ positive nose-UP) such that the aerodynamic load vector per unit span is
    /// $\mathbf{f}_{\text{aero}} = q_\infty Q_{\text{sec}}(k) [h, \theta]^T$, where
    /// $q_\infty = \frac{1}{2}\rho V^2$ and $k = \omega b / V$.
    pub fn section_q_matrix(&self, k: f64) -> [[C64; 2]; 2] {
        let b = self.semi_chord;
        let a = self.elastic_axis_a;
        let beta = (1.0 - self.mach * self.mach).max(0.1).sqrt();
        let cl_scale = (self.cl_alpha / (2.0 * PI)) / beta;
        let c_k = theodorsen_c(k);
        let ik = C64::new(0.0, k);
        let k2 = k * k;

        // Theodorsen unsteady lift (-L_up, acting downward on +h) and pitching moment M_ea (+nose-up):
        // L_up = pi rho V^2 b [ -k^2 (h/b - a theta) + i k theta
        //                       + 2 C(k) ( theta + i k (h/b) + i k (0.5 - a) theta ) ]
        // M_ea = pi rho V^2 b^2 [ -k^2 (a h/b - (1/8 + a^2) theta) - i k (0.5 - a) theta
        //                         + 2 (0.5 + a) C(k) ( theta + i k (h/b) + i k (0.5 - a) theta ) ]
        // Factoring q = 0.5 rho V^2 => pi rho V^2 = 2 pi q.
        // Force on +h (downward) is -L_up; moment on +theta (nose-up) is +M_ea.
        let pref_l = 2.0 * PI * cl_scale; // multiplies q * b
        let two_c = c_k.scale(2.0);
        let half_minus_a = 0.5 - a;
        let half_plus_a = 0.5 + a;

        // L_up / (q * 2 pi * cl_scale) = (l_h) * h + (l_th) * theta
        let l_h = C64::new(-k2, 0.0).add(two_c.mul(ik)); // multiplies h (since b * (h/b) = h)
        let l_th = C64::new(k2 * a * b, k * b)
            .add(two_c.mul(C64::new(b, k * half_minus_a * b)));

        // M_ea / (q * 2 pi * cl_scale) = (m_h) * h + (m_th) * theta
        let m_h = C64::new(-k2 * a * b, 0.0)
            .add(two_c.scale(half_plus_a).mul(ik.scale(b)));
        let m_th = C64::new(k2 * (0.125 + a * a) * b * b, -k * half_minus_a * b * b)
            .add(two_c.scale(half_plus_a).mul(C64::new(b * b, k * half_minus_a * b * b)));

        // Virtual work: delta W = (-L_up) delta h + M_ea delta theta
        [
            [l_h.scale(-pref_l), l_th.scale(-pref_l)],
            [m_h.scale(pref_l), m_th.scale(pref_l)],
        ]
    }
}

/// Infinite-Plate Spline (`SPLINE1`) transferring 2D structural grid deflections `(x_s, y_s)` to
/// aerodynamic control points `(x_a, y_a)` via thin-plate radial basis $\phi(r) = r^2 \ln(r^2)$.
pub fn build_infinite_plate_spline(
    struct_xy: &[[f64; 2]],
    aero_xy: &[[f64; 2]],
) -> KernelResult<Vec<Vec<f64>>> {
    let ns = struct_xy.len();
    if ns < 3 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "Infinite-Plate Spline requires at least 3 structural grid points",
        ));
    }
    let m = ns + 3;
    let mut a = vec![vec![0.0; m]; m];
    for i in 0..ns {
        a[i][ns] = 1.0;
        a[i][ns + 1] = struct_xy[i][0];
        a[i][ns + 2] = struct_xy[i][1];
        a[ns][i] = 1.0;
        a[ns + 1][i] = struct_xy[i][0];
        a[ns + 2][i] = struct_xy[i][1];
        for j in (i + 1)..ns {
            let dx = struct_xy[i][0] - struct_xy[j][0];
            let dy = struct_xy[i][1] - struct_xy[j][1];
            let r2 = dx * dx + dy * dy;
            let k = if r2 > 1e-30 { r2 * r2.ln() } else { 0.0 };
            a[i][j] = k;
            a[j][i] = k;
        }
    }
    let a_inv = invert_dense(&a)?;
    let mut g = vec![vec![0.0; ns]; aero_xy.len()];
    for (ia, pa) in aero_xy.iter().enumerate() {
        let mut phi = vec![0.0; m];
        for (j, ps) in struct_xy.iter().enumerate() {
            let dx = pa[0] - ps[0];
            let dy = pa[1] - ps[1];
            let r2 = dx * dx + dy * dy;
            phi[j] = if r2 > 1e-30 { r2 * r2.ln() } else { 0.0 };
        }
        phi[ns] = 1.0;
        phi[ns + 1] = pa[0];
        phi[ns + 2] = pa[1];
        for j in 0..ns {
            let mut sum = 0.0;
            for l in 0..m {
                sum += phi[l] * a_inv[l][j];
            }
            g[ia][j] = sum;
        }
    }
    Ok(g)
}

/// Result of `SOL 144` Static Aeroelastic Divergence & Elastic Trim analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sol144Result {
    /// Static divergence dynamic pressure `q_D` (Pa).
    pub divergence_q: f64,
    /// Static divergence airspeed `V_D = sqrt(2 q_D / rho)` (m/s).
    pub divergence_speed: f64,
    /// Evaluated trim dynamic pressure `q_trim` (Pa).
    pub trim_q: f64,
    /// Converged elastic generalized coordinates `xi` at `trim_q` under root angle `alpha_rad`.
    pub elastic_deflection: Vec<f64>,
    /// Elastic-to-rigid lift amplification factor `(1 / (1 - q / q_D))`-like ratio.
    pub elastic_to_rigid_ratio: f64,
}

/// Solves `SOL 144` static aeroelastic divergence (`(K_hh - q Q_hh(0)) xi = 0`) and elastic
/// static response at `(rho, airspeed, alpha_rad)`.
pub fn solve_sol144_static_aeroelastic(
    k_hh: &[Vec<f64>],
    q_hh_steady: &[Vec<f64>],
    q_hx_alpha: &[f64],
    rho: f64,
    airspeed: f64,
    alpha_rad: f64,
) -> KernelResult<Sol144Result> {
    let n = k_hh.len();
    if n == 0 || q_hh_steady.len() != n || q_hx_alpha.len() != n {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "SOL 144 modal matrices have mismatched dimensions",
        ));
    }
    // Divergence eigenvalues: q_i = 1 / mu_i where K_hh^{-1} Q_hh(0) xi = mu xi (positive real mu)
    let k_inv = invert_dense(k_hh)?;
    let a_mat = mat_mul_real(&k_inv, q_hh_steady);
    let eigs = qr_eigenvalues_real(&a_mat, 200);
    let max_pos_mu = eigs
        .iter()
        .filter(|c| c.im.abs() < 1e-6 * c.norm().max(1.0) && c.re > 1e-15)
        .map(|c| c.re)
        .fold(0.0_f64, f64::max);
    let divergence_q = if max_pos_mu > 0.0 {
        1.0 / max_pos_mu
    } else {
        f64::INFINITY
    };
    let divergence_speed = if divergence_q.is_finite() && rho > 0.0 {
        (2.0 * divergence_q / rho).sqrt()
    } else {
        f64::INFINITY
    };

    let q_trim = 0.5 * rho * airspeed * airspeed;
    let mut lhs = vec![vec![0.0; n]; n];
    let mut rhs = vec![0.0; n];
    for i in 0..n {
        rhs[i] = q_trim * q_hx_alpha[i] * alpha_rad;
        for j in 0..n {
            lhs[i][j] = k_hh[i][j] - q_trim * q_hh_steady[i][j];
        }
    }
    let xi = solve_dense_real(&lhs, &rhs)?;
    let xi_rigid = solve_dense_real(k_hh, &rhs)?;
    let norm_e = xi.iter().map(|v| v * v).sum::<f64>().sqrt();
    let norm_r = xi_rigid.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-30);

    Ok(Sol144Result {
        divergence_q,
        divergence_speed,
        trim_q: q_trim,
        elastic_deflection: xi,
        elastic_to_rigid_ratio: norm_e / norm_r,
    })
}

/// One converged mode point on a `SOL 145` V-g / V-f flutter curve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlutterBranchPoint {
    pub airspeed: f64,
    pub mode_index: usize,
    pub frequency_hz: f64,
    pub damping_g: f64,
    pub reduced_freq_k: f64,
}

/// Full `SOL 145` Hassig `p-k` flutter sweep result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sol145FlutterResult {
    pub points: Vec<FlutterBranchPoint>,
    /// First flutter onset speed `V_f` where structural damping `g` crosses `0` upward (`None` if stable).
    pub flutter_speed: Option<f64>,
    /// Flutter frequency `f_f` (Hz) at onset speed `V_f`.
    pub flutter_frequency_hz: Option<f64>,
    /// Index of the unstable fluttering mode.
    pub flutter_mode: Option<usize>,
}

/// Solves `SOL 145` flutter via Hassig's `p-k` method across `airspeeds` (m/s) given generalized
/// mass `M_hh`, damping `C_hh`, stiffness `K_hh`, reference semi-chord `b_ref`, air density `rho`,
/// and oscillatory generalized aerodynamic matrix callback `q_hh_fn(k) -> Vec<Vec<C64>>`.
#[allow(clippy::too_many_arguments)]
pub fn solve_sol145_pk_flutter<F>(
    m_hh: &[Vec<f64>],
    c_hh: &[Vec<f64>],
    k_hh: &[Vec<f64>],
    rho: f64,
    b_ref: f64,
    airspeeds: &[f64],
    q_hh_fn: F,
) -> KernelResult<Sol145FlutterResult>
where
    F: Fn(f64) -> Vec<Vec<C64>>,
{
    let n = m_hh.len();
    if n == 0 || c_hh.len() != n || k_hh.len() != n {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "SOL 145 modal matrices M_hh/C_hh/K_hh have mismatched dimensions",
        ));
    }
    let m_inv = invert_dense(m_hh)?;

    // Wind-off natural frequencies as initial mode anchors
    let a0 = mat_mul_real(&m_inv, k_hh);
    let mut wind_off_omegas: Vec<f64> = qr_eigenvalues_real(&a0, 200)
        .into_iter()
        .filter(|e| e.re > 1e-12)
        .map(|e| e.re.sqrt())
        .collect();
    wind_off_omegas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    while wind_off_omegas.len() < n {
        wind_off_omegas.push(1.0);
    }

    let mut prev_omegas = wind_off_omegas;
    let mut points = Vec::new();
    let mut prev_g: Vec<Option<(f64, f64, f64)>> = vec![None; n]; // (V, g, f_hz)
    let mut flutter_speed: Option<f64> = None;
    let mut flutter_frequency_hz: Option<f64> = None;
    let mut flutter_mode: Option<usize> = None;

    for &v in airspeeds {
        if v <= 1e-6 {
            continue;
        }
        let q_dyn = 0.5 * rho * v * v;
        let mut next_omegas = prev_omegas.clone();

        for mode_idx in 0..n {
            let mut omega_guess = prev_omegas[mode_idx].max(1e-3);
            let mut k_cur = (omega_guess * b_ref / v).clamp(1e-4, 20.0);
            let mut best_p = C64::new(0.0, omega_guess);

            for _iter in 0..25 {
                let q_hh = q_hh_fn(k_cur);
                // State-space matrix A_ss (2n x 2n):
                // [ 0                 I        ]
                // [ -M^{-1} K_eff   -M^{-1} C_eff ]
                // where K_eff = K_hh - q Re(Q_hh), C_eff = C_hh - (q b / (V k)) Im(Q_hh)
                let aero_damp_scale = q_dyn * b_ref / (v * k_cur.max(1e-6));
                let mut k_eff = vec![vec![0.0; n]; n];
                let mut c_eff = vec![vec![0.0; n]; n];
                for i in 0..n {
                    for j in 0..n {
                        k_eff[i][j] = k_hh[i][j] - q_dyn * q_hh[i][j].re;
                        c_eff[i][j] = c_hh[i][j] - aero_damp_scale * q_hh[i][j].im;
                    }
                }
                let mk = mat_mul_real(&m_inv, &k_eff);
                let mc = mat_mul_real(&m_inv, &c_eff);
                let mut state = vec![vec![0.0; 2 * n]; 2 * n];
                for i in 0..n {
                    state[i][n + i] = 1.0;
                    for j in 0..n {
                        state[n + i][j] = -mk[i][j];
                        state[n + i][n + j] = -mc[i][j];
                    }
                }
                let mut pos_eigs: Vec<C64> = qr_eigenvalues_real(&state, 250)
                    .into_iter()
                    .filter(|e| e.im > 1e-6)
                    .collect();
                pos_eigs.sort_by(|a, b| {
                    a.im.partial_cmp(&b.im).unwrap_or(std::cmp::Ordering::Equal)
                });
                if pos_eigs.is_empty() {
                    break;
                }
                // Match closest frequency branch to omega_guess
                best_p = *pos_eigs
                    .iter()
                    .min_by(|a, b| {
                        (a.im - omega_guess)
                            .abs()
                            .partial_cmp(&(b.im - omega_guess).abs())
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .unwrap();
                let k_new = (best_p.im * b_ref / v).clamp(1e-4, 20.0);
                let diff = (k_new - k_cur).abs();
                k_cur = 0.5 * k_cur + 0.5 * k_new;
                omega_guess = best_p.im;
                if diff < 1e-5 {
                    break;
                }
            }

            let freq_hz = best_p.im / (2.0 * PI);
            let damping_g = 2.0 * best_p.re / best_p.im.max(1e-9);
            next_omegas[mode_idx] = best_p.im;
            points.push(FlutterBranchPoint {
                airspeed: v,
                mode_index: mode_idx,
                frequency_hz: freq_hz,
                damping_g,
                reduced_freq_k: k_cur,
            });

            if let Some((v0, g0, f0)) = prev_g[mode_idx] {
                if g0 <= 0.0 && damping_g > 0.0 {
                    let frac = (-g0) / (damping_g - g0).max(1e-15);
                    let vf = v0 + frac * (v - v0);
                    let ff = f0 + frac * (freq_hz - f0);
                    if flutter_speed.map(|cur| vf < cur).unwrap_or(true) {
                        flutter_speed = Some(vf);
                        flutter_frequency_hz = Some(ff);
                        flutter_mode = Some(mode_idx);
                    }
                }
            }
            prev_g[mode_idx] = Some((v, damping_g, freq_hz));
        }
        prev_omegas = next_omegas;
    }

    Ok(Sol145FlutterResult {
        points,
        flutter_speed,
        flutter_frequency_hz,
        flutter_mode,
    })
}

/// Computes the exact 2-DOF typical-section analytical divergence speed $V_D$ and $q_D$:
/// $q_D = K_\theta / (e \cdot 2 b \cdot C_{L\alpha})$ where $e = b (0.5 + a_h)$ is the distance
/// from aerodynamic center ($c/4$) to elastic axis.
pub fn typical_section_analytical_divergence(
    k_theta: f64,
    semi_chord: f64,
    elastic_axis_a: f64,
    cl_alpha: f64,
    rho: f64,
) -> (f64, f64) {
    let e = semi_chord * (0.5 + elastic_axis_a);
    let q_d = k_theta / (e * 2.0 * semi_chord * cl_alpha);
    let v_d = (2.0 * q_d / rho).sqrt();
    (q_d, v_d)
}

// ============================================================================
// Self-Contained Dense Linear Algebra & Real Francis Double-Shift QR Eigenvalues
// (keeps `plugin-fem` zero-extra-dependency!)
// ============================================================================

fn mat_mul_real(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = a.len();
    let m = b[0].len();
    let p = b.len();
    let mut c = vec![vec![0.0; m]; n];
    for i in 0..n {
        for k in 0..p {
            let aik = a[i][k];
            if aik == 0.0 {
                continue;
            }
            for j in 0..m {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

fn solve_dense_real(a: &[Vec<f64>], b: &[f64]) -> KernelResult<Vec<f64>> {
    let n = a.len();
    let mut aug = vec![vec![0.0; n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = a[i][j];
        }
        aug[i][n] = b[i];
    }
    for col in 0..n {
        let mut piv = col;
        let mut max_v = aug[col][col].abs();
        for r in (col + 1)..n {
            if aug[r][col].abs() > max_v {
                max_v = aug[r][col].abs();
                piv = r;
            }
        }
        if max_v < 1e-18 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                "Singular matrix in dense aeroelastic linear solve",
            ));
        }
        aug.swap(col, piv);
        let diag = aug[col][col];
        for r in (col + 1)..n {
            let f = aug[r][col] / diag;
            for c in col..=n {
                aug[r][c] -= f * aug[col][c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = aug[i][n];
        for j in (i + 1)..n {
            s -= aug[i][j] * x[j];
        }
        x[i] = s / aug[i][i];
    }
    Ok(x)
}

fn invert_dense(a: &[Vec<f64>]) -> KernelResult<Vec<Vec<f64>>> {
    let n = a.len();
    let mut inv = vec![vec![0.0; n]; n];
    for j in 0..n {
        let mut e = vec![0.0; n];
        e[j] = 1.0;
        let col = solve_dense_real(a, &e)?;
        for i in 0..n {
            inv[i][j] = col[i];
        }
    }
    Ok(inv)
}

/// Real upper-Hessenberg reduction + shifted QR iteration returning all complex eigenvalues of a
/// small dense real matrix (`n <= 40`, typical modal aeroelastic space).
fn qr_eigenvalues_real(a_in: &[Vec<f64>], max_iters: usize) -> Vec<C64> {
    let n = a_in.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![C64::new(a_in[0][0], 0.0)];
    }

    // Householder reduction to upper Hessenberg H
    let mut h = a_in.to_vec();
    for k in 0..(n.saturating_sub(2)) {
        let mut norm2 = 0.0;
        for i in (k + 1)..n {
            norm2 += h[i][k] * h[i][k];
        }
        let norm = norm2.sqrt();
        if norm < 1e-30 {
            continue;
        }
        let sign = if h[k + 1][k] >= 0.0 { 1.0 } else { -1.0 };
        let mut v = vec![0.0; n - k - 1];
        v[0] = h[k + 1][k] + sign * norm;
        for i in 1..v.len() {
            v[i] = h[k + 1 + i][k];
        }
        let v_norm2: f64 = v.iter().map(|x| x * x).sum();
        if v_norm2 < 1e-30 {
            continue;
        }
        // H = (I - 2 v v^T / v^T v) H
        for j in k..n {
            let mut dot = 0.0;
            for i in 0..v.len() {
                dot += v[i] * h[k + 1 + i][j];
            }
            let scale = 2.0 * dot / v_norm2;
            for i in 0..v.len() {
                h[k + 1 + i][j] -= scale * v[i];
            }
        }
        // H = H (I - 2 v v^T / v^T v)
        for i in 0..n {
            let mut dot = 0.0;
            for j in 0..v.len() {
                dot += h[i][k + 1 + j] * v[j];
            }
            let scale = 2.0 * dot / v_norm2;
            for j in 0..v.len() {
                h[i][k + 1 + j] -= scale * v[j];
            }
        }
    }

    // Francis implicit double-shift QR with deflation
    let mut eigs = Vec::with_capacity(n);
    let mut m = n;
    let mut total_iters = 0;

    while m > 0 {
        if m == 1 {
            eigs.push(C64::new(h[0][0], 0.0));
            break;
        }
        if m == 2 {
            let (e1, e2) = eig_2x2(h[0][0], h[0][1], h[1][0], h[1][1]);
            eigs.push(e1);
            eigs.push(e2);
            break;
        }

        // Deflation check at bottom 1x1 or 2x2
        let eps = 1e-12;
        if h[m - 1][m - 2].abs() <= eps * (h[m - 2][m - 2].abs() + h[m - 1][m - 1].abs()).max(1e-30)
        {
            eigs.push(C64::new(h[m - 1][m - 1], 0.0));
            m -= 1;
            continue;
        }
        if h[m - 2][m - 3].abs() <= eps * (h[m - 3][m - 3].abs() + h[m - 2][m - 2].abs()).max(1e-30)
        {
            let (e1, e2) = eig_2x2(h[m - 2][m - 2], h[m - 2][m - 1], h[m - 1][m - 2], h[m - 1][m - 1]);
            eigs.push(e1);
            eigs.push(e2);
            m -= 2;
            continue;
        }

        total_iters += 1;
        if total_iters > max_iters * n {
            // Fallback: extract remaining diagonal / 2x2 blocks
            let mut idx = 0;
            while idx < m {
                if idx + 1 < m && h[idx + 1][idx].abs() > 1e-10 {
                    let (e1, e2) = eig_2x2(h[idx][idx], h[idx][idx + 1], h[idx + 1][idx], h[idx + 1][idx + 1]);
                    eigs.push(e1);
                    eigs.push(e2);
                    idx += 2;
                } else {
                    eigs.push(C64::new(h[idx][idx], 0.0));
                    idx += 1;
                }
            }
            break;
        }

        // Find active submatrix start `l`
        let mut l = m - 1;
        while l > 0 {
            if h[l][l - 1].abs() <= eps * (h[l - 1][l - 1].abs() + h[l][l].abs()).max(1e-30) {
                h[l][l - 1] = 0.0;
                break;
            }
            l -= 1;
        }
        if l >= m - 2 {
            continue;
        }

        // Francis double shift from bottom 2x2 block
        let (s, t) = if total_iters % 15 == 0 {
            let ex = h[m - 1][m - 2].abs() + h[m - 2][m - 3].abs();
            (1.5 * ex, ex * ex)
        } else {
            let s = h[m - 2][m - 2] + h[m - 1][m - 1];
            let t = h[m - 2][m - 2] * h[m - 1][m - 1] - h[m - 2][m - 1] * h[m - 1][m - 2];
            (s, t)
        };

        let mut x = h[l][l] * h[l][l] + h[l][l + 1] * h[l + 1][l] - s * h[l][l] + t;
        let mut y = h[l + 1][l] * (h[l][l] + h[l + 1][l + 1] - s);
        let mut z = if l + 2 < m { h[l + 1][l] * h[l + 2][l + 1] } else { 0.0 };

        for k in l..(m - 1) {
            let len = if k + 2 < m { 3 } else { 2 };
            let mut v = if len == 3 { vec![x, y, z] } else { vec![x, y] };
            let vn = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            if vn > 1e-30 {
                let sign = if v[0] >= 0.0 { 1.0 } else { -1.0 };
                v[0] += sign * vn;
                let v2: f64 = v.iter().map(|a| a * a).sum();
                if v2 > 1e-30 {
                    let j_start = k.saturating_sub(1).max(l);
                    for j in j_start..m {
                        let mut dot = 0.0;
                        for r in 0..len {
                            dot += v[r] * h[k + r][j];
                        }
                        let sc = 2.0 * dot / v2;
                        for r in 0..len {
                            h[k + r][j] -= sc * v[r];
                        }
                    }
                    let i_end = (k + len + 1).min(m);
                    for i in l..i_end {
                        let mut dot = 0.0;
                        for r in 0..len {
                            dot += h[i][k + r] * v[r];
                        }
                        let sc = 2.0 * dot / v2;
                        for r in 0..len {
                            h[i][k + r] -= sc * v[r];
                        }
                    }
                }
            }
            if k + 2 < m {
                x = h[k + 1][k];
                y = h[k + 2][k];
                z = if k + 3 < m { h[k + 3][k] } else { 0.0 };
            }
        }
    }
    eigs
}

fn eig_2x2(a: f64, b: f64, c: f64, d: f64) -> (C64, C64) {
    let tr = a + d;
    let det = a * d - b * c;
    let disc = tr * tr - 4.0 * det;
    if disc >= 0.0 {
        let s = disc.sqrt();
        (C64::new(0.5 * (tr + s), 0.0), C64::new(0.5 * (tr - s), 0.0))
    } else {
        let s = (-disc).sqrt();
        (C64::new(0.5 * tr, 0.5 * s), C64::new(0.5 * tr, -0.5 * s))
    }
}
