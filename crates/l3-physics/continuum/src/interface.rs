//! Mesh-free Pointwise Interface & Contact Constitutive Laws (L3 Physics).
//!
//! Shared across all L4 numerical methods (`plugin-fem`, `plugin-xfem`, `plugin-mpm`, etc.)
//! without introducing any mesh, element, or DOF coupling:
//!
//! 1. **Incremental Signorini + Coulomb Friction Return Mapping** (`eval_signorini_coulomb_3d`):
//!    - Used by FEM Node-to-Segment (`plugin-fem::contact`) and Dual-Mortar (`plugin-fem::mortar_contact`).
//!    - Computes compressive normal pressure `p_n >= 0`, tangential friction vector `t_t` on the
//!      tangent plane `P_t = I - n ⊗ n`, stick/slip status, and exact 3x3 consistent tangent
//!      `C_loc = ∂(-p_n n + t_t) / ∂(jump)` (including unsymmetric slip-normal coupling `-μ ε_n d̂ ⊗ n`).
//! 2. **Simo–Laursen (1992) Frozen-Limit Tresca / Coulomb Augmented Lagrangian**
//!    (`eval_signorini_tresca_2d`, `eval_signorini_tresca_3d`, `uzawa_update_coulomb_2d`,
//!    `uzawa_update_coulomb_3d`):
//!    - Used by 2D & 3D XFEM crack-face contact (`plugin-xfem::contact2d`, `contact3d`).
//!    - Tension-positive signed traction convention (`p_n <= 0` compressive contact, `g_n < 0` penetration).
//!    - Inner subproblem has frozen slip bound `tau_lim = -mu * min(lam_n, 0)` → exact symmetric SPD
//!      Hessian for unconditionally stable Newton + line search; outer Uzawa drives penetration → 0
//!      and enforces exact Coulomb cone.
//! 3. **Unified Bilinear Cohesive Zone + Signorini Contact Law** (`BilinearCohesiveLaw`):
//!    - Opening (`g_n > 0`): bilinear traction-separation softening with irreversible damage `d ∈ [0, 1]`.
//!    - Closure (`g_n <= 0`): Signorini non-penetration penalty contact.

use serde::{Deserialize, Serialize};

/// Contact regime at an interface evaluation point.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContactRegime {
    /// Separated / open (`g_n > 0`, zero contact traction).
    Open,
    /// Closed in active contact without tangential slip (`||t_t|| <= μ |p_n|`).
    Stick,
    /// Closed in active contact sliding on the Coulomb friction cone (`||t_t|| == μ |p_n|`).
    Slip,
}

/// Input to incremental Signorini + Coulomb friction return mapping in 3D/2D global coordinates
/// (2D uses `normal[2] = 0`, `dg_t[2] = 0`, `t_prev[2] = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignoriniCoulombInput {
    /// Normal gap `g_n` (`g_n < 0` indicates penetration; `g_n > 0` separation).
    pub gap_n: f64,
    /// Unit contact normal `n` pointing from master/minus side into slave/plus side.
    pub normal: [f64; 3],
    /// Relative tangential slip increment `Δg_t` (already projected or raw; projected internally).
    pub dg_t: [f64; 3],
    /// Committed tangential contact traction/force from previous converged state.
    pub t_prev: [f64; 3],
    /// Whether previous converged state was slipping (used for zero-increment cone tie-break).
    pub prev_slipping: bool,
    /// Augmented-Lagrange normal multiplier `λ_n >= 0` (pass `0.0` for pure Penalty).
    pub lambda_n: f64,
    /// Normal penalty stiffness `ε_n > 0` (force/length or stress/length matching `lambda_n`).
    pub eps_n: f64,
    /// Tangential penalty stiffness `ε_t > 0`.
    pub eps_t: f64,
    /// Coulomb friction coefficient `μ >= 0` (`0.0` for frictionless).
    pub mu: f64,
    /// If true, keep normal tangent active even when `p_n == 0` at exact zero-gap touching
    /// (`gap_n <= 1e-14`), preventing rigid-body singularity on iteration 0.
    pub activate_zero_gap_touching: bool,
    /// Whether to project `t_prev` onto the current tangent plane `I - n ⊗ n` (recommended for
    /// large-sliding NTS where `n` rotates between steps).
    pub project_prev_to_tangent_plane: bool,
}

/// Output of incremental Signorini + Coulomb friction return mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SignoriniCoulombOutput {
    /// Whether contact constraint is active (or zero-gap touching when enabled).
    pub active: bool,
    /// Whether normal pressure is strictly positive (`p_n > 0`).
    pub has_positive_pressure: bool,
    /// Contact regime (`Open`, `Stick`, or `Slip`).
    pub regime: ContactRegime,
    /// Compressive normal contact pressure/force `p_n >= 0`.
    pub normal_pressure: f64,
    /// Tangential contact traction/force vector `t_t` (resisting positive `dg_t`).
    pub traction_t: [f64; 3],
    /// Total slave-side interface vector `f_loc = -p_n * n + t_t`.
    pub total_traction: [f64; 3],
    /// Exact 3x3 consistent tangent `C_loc = ∂(-p_n * n + t_t) / ∂(jump)`.
    /// Symmetric for frictionless & stick; unsymmetric (`-μ ε_n d̂ ⊗ n`) during Coulomb slip.
    pub tangent: [[f64; 3]; 3],
    /// `true` if `tangent` is symmetric (`false` during Coulomb slip).
    pub is_symmetric: bool,
}

impl Default for SignoriniCoulombOutput {
    fn default() -> Self {
        Self {
            active: false,
            has_positive_pressure: false,
            regime: ContactRegime::Open,
            normal_pressure: 0.0,
            traction_t: [0.0; 3],
            total_traction: [0.0; 3],
            tangent: [[0.0; 3]; 3],
            is_symmetric: true,
        }
    }
}

/// Evaluates pointwise incremental Signorini non-penetration + Coulomb friction return mapping
/// and its exact 3x3 consistent tangent matrix `∂(-p_n n + t_t)/∂(jump)`.
pub fn eval_signorini_coulomb_3d(inp: &SignoriniCoulombInput) -> SignoriniCoulombOutput {
    let raw_p = inp.lambda_n - inp.eps_n * inp.gap_n;
    let closed_touching = inp.activate_zero_gap_touching && inp.gap_n <= 1e-14;
    if raw_p <= 0.0 && !closed_touching {
        return SignoriniCoulombOutput::default();
    }

    let p_n = raw_p.max(0.0);
    let n = inp.normal;
    let mut c_mat = [[0.0_f64; 3]; 3];

    // Normal consistent tangent: ∂(-p_n n) / ∂(jump) = +ε_n (n ⊗ n)
    for a in 0..3 {
        for b in 0..3 {
            c_mat[a][b] = inp.eps_n * n[a] * n[b];
        }
    }

    let mut t_final = [0.0; 3];
    let mut regime = ContactRegime::Stick;
    let mut is_symmetric = true;

    if inp.mu > 0.0 {
        // Ensure tangential slip increment lies in the tangent plane P_t = I - n ⊗ n
        let dg_n = inp.dg_t[0] * n[0] + inp.dg_t[1] * n[1] + inp.dg_t[2] * n[2];
        let dg_t = [
            inp.dg_t[0] - dg_n * n[0],
            inp.dg_t[1] - dg_n * n[1],
            inp.dg_t[2] - dg_n * n[2],
        ];
        let t_base = if inp.project_prev_to_tangent_plane {
            let t_old_n = inp.t_prev[0] * n[0] + inp.t_prev[1] * n[1] + inp.t_prev[2] * n[2];
            [
                inp.t_prev[0] - t_old_n * n[0],
                inp.t_prev[1] - t_old_n * n[1],
                inp.t_prev[2] - t_old_n * n[2],
            ]
        } else {
            inp.t_prev
        };
        let t_trial = [
            t_base[0] + inp.eps_t * dg_t[0],
            t_base[1] + inp.eps_t * dg_t[1],
            t_base[2] + inp.eps_t * dg_t[2],
        ];
        let t_trial_norm =
            (t_trial[0] * t_trial[0] + t_trial[1] * t_trial[1] + t_trial[2] * t_trial[2]).sqrt();
        let dg_t_norm = (dg_t[0] * dg_t[0] + dg_t[1] * dg_t[1] + dg_t[2] * dg_t[2]).sqrt();
        let t_max = inp.mu * p_n;
        let on_committed_slip_cone = dg_t_norm <= 1e-14
            && inp.prev_slipping
            && t_max > 0.0
            && (t_trial_norm - t_max).abs() <= 1e-9 * t_max;

        if (t_trial_norm <= t_max + 1e-15 || t_trial_norm <= 1e-30) && !on_committed_slip_cone {
            // Stick state: t_t = t_trial, tangent += ε_t (I - n ⊗ n)
            regime = ContactRegime::Stick;
            t_final = t_trial;
            for a in 0..3 {
                for b in 0..3 {
                    let pt_ab = (if a == b { 1.0 } else { 0.0 }) - n[a] * n[b];
                    c_mat[a][b] += inp.eps_t * pt_ab;
                }
            }
        } else {
            // Slip state: t_t = μ p_n d̂
            // Exact consistent unsymmetric tangent:
            //   ∂t_t/∂(jump) = (μ p_n / ||t_trial||) ε_t (P_t - d̂ ⊗ d̂) - μ ε_n (d̂ ⊗ n)
            regime = ContactRegime::Slip;
            is_symmetric = false;
            let d_hat = [
                t_trial[0] / t_trial_norm,
                t_trial[1] / t_trial_norm,
                t_trial[2] / t_trial_norm,
            ];
            t_final = [t_max * d_hat[0], t_max * d_hat[1], t_max * d_hat[2]];
            let orth_coeff = (t_max / t_trial_norm) * inp.eps_t;
            let norm_coup = -inp.mu * inp.eps_n;
            for a in 0..3 {
                for b in 0..3 {
                    let pt_ab = (if a == b { 1.0 } else { 0.0 }) - n[a] * n[b];
                    c_mat[a][b] +=
                        orth_coeff * (pt_ab - d_hat[a] * d_hat[b]) + norm_coup * d_hat[a] * n[b];
                }
            }
        }
    }

    let total_traction = [
        -p_n * n[0] + t_final[0],
        -p_n * n[1] + t_final[1],
        -p_n * n[2] + t_final[2],
    ];

    SignoriniCoulombOutput {
        active: true,
        has_positive_pressure: p_n > 0.0,
        regime,
        normal_pressure: p_n,
        traction_t: t_final,
        total_traction,
        tangent: c_mat,
        is_symmetric,
    }
}

/// Uzawa Augmented-Lagrange normal pressure multiplier update (compression-positive `λ_n >= 0`):
/// `λ_n <- max(0, λ_n - ε_n * g_n)`.
#[inline]
pub fn uzawa_normal_pressure_update(lambda_n: f64, eps_n: f64, gap_n: f64) -> f64 {
    (lambda_n - eps_n * gap_n).max(0.0)
}

// ============================================================================
// Simo–Laursen (1992) Frozen-Limit Tresca / Coulomb Augmented Lagrangian
// (Tension-positive signed traction convention: p_n <= 0 compressive, g_n < 0 penetration)
// ============================================================================

/// Pointwise 2D Simo–Laursen frozen-limit contact law output (local `(n, t)` frame).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrozenTresca2DOutput {
    pub regime: ContactRegime,
    /// Normal traction `p_n <= 0` (`0.0` when open).
    pub p_n: f64,
    /// Tangential traction `t_t` (`0.0` when open).
    pub t_t: f64,
    /// Exact symmetric normal stiffness `k_nn >= 0` (`eps_n` when closed, `0.0` when open).
    pub k_nn: f64,
    /// Exact symmetric tangential stiffness `k_tt >= 0` (`eps_t` when sticking, `0.0` otherwise).
    pub k_tt: f64,
}

/// Evaluates 2D pointwise Signorini + frozen-limit Tresca contact law (Simo–Laursen 1992 inner step).
///
/// The inner subproblem minimizes a strictly convex potential with frozen slip bound `tau_lim >= 0`,
/// yielding an exact symmetric SPD tangent (`k_nn, k_tt`) and zero oscillation under Newton + line search.
#[inline]
pub fn eval_signorini_tresca_2d(
    gap_n: f64,
    slip_t: f64,
    lam_n: f64,
    lam_t: f64,
    eps_n: f64,
    eps_t: f64,
    tau_lim: f64,
) -> FrozenTresca2DOutput {
    let pn_trial = lam_n + eps_n * gap_n;
    if pn_trial >= 0.0 {
        return FrozenTresca2DOutput {
            regime: ContactRegime::Open,
            p_n: 0.0,
            t_t: 0.0,
            k_nn: 0.0,
            k_tt: 0.0,
        };
    }
    let lim = tau_lim.max(0.0);
    let tt_trial = lam_t + eps_t * slip_t;
    if tt_trial.abs() <= lim {
        FrozenTresca2DOutput {
            regime: ContactRegime::Stick,
            p_n: pn_trial,
            t_t: tt_trial,
            k_nn: eps_n,
            k_tt: if lim > 0.0 { eps_t } else { 0.0 },
        }
    } else {
        FrozenTresca2DOutput {
            regime: ContactRegime::Slip,
            p_n: pn_trial,
            t_t: if lim > 0.0 { tt_trial.signum() * lim } else { 0.0 },
            k_nn: eps_n,
            k_tt: 0.0,
        }
    }
}

/// Outer Uzawa multiplier update for 2D Signorini + Coulomb friction (tension-positive `lam_n <= 0`).
#[inline]
pub fn uzawa_update_coulomb_2d(
    gap_n: f64,
    slip_t: f64,
    lam_n: f64,
    lam_t: f64,
    eps_n: f64,
    eps_t: f64,
    mu: f64,
) -> (f64, f64, ContactRegime) {
    let pn_new = (lam_n + eps_n * gap_n).min(0.0);
    if pn_new >= 0.0 {
        return (0.0, 0.0, ContactRegime::Open);
    }
    let lim = -mu.max(0.0) * pn_new;
    let tt_trial = lam_t + eps_t * slip_t;
    if tt_trial.abs() <= lim {
        (pn_new, tt_trial, ContactRegime::Stick)
    } else {
        let tt_clamped = if lim > 0.0 { tt_trial.signum() * lim } else { 0.0 };
        (pn_new, tt_clamped, ContactRegime::Slip)
    }
}

/// Pointwise 3D Simo–Laursen frozen-limit contact law output (local `(n, t1, t2)` frame).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrozenTresca3DOutput {
    pub regime: ContactRegime,
    /// Normal traction `p_n <= 0` (`0.0` when open).
    pub p_n: f64,
    /// In-plane tangential traction `[t_1, t_2]` (`[0, 0]` when open).
    pub t_t: [f64; 2],
    /// Normal tangent stiffness `k_nn >= 0`.
    pub k_nn: f64,
    /// Isotropic tangential stick stiffness `k_tt >= 0` (`eps_t` when sticking, `0.0` on slip/open).
    pub k_tt: f64,
}

/// Evaluates 3D pointwise Signorini + isotropic frozen-limit Tresca contact law.
#[inline]
pub fn eval_signorini_tresca_3d(
    gap_n: f64,
    slip_t: [f64; 2],
    lam_n: f64,
    lam_t: [f64; 2],
    eps_n: f64,
    eps_t: f64,
    tau_lim: f64,
) -> FrozenTresca3DOutput {
    let pn_trial = lam_n + eps_n * gap_n;
    if pn_trial >= 0.0 {
        return FrozenTresca3DOutput {
            regime: ContactRegime::Open,
            p_n: 0.0,
            t_t: [0.0, 0.0],
            k_nn: 0.0,
            k_tt: 0.0,
        };
    }
    let lim = tau_lim.max(0.0);
    let tt_trial = [lam_t[0] + eps_t * slip_t[0], lam_t[1] + eps_t * slip_t[1]];
    let mag = tt_trial[0].hypot(tt_trial[1]);
    if mag <= lim {
        FrozenTresca3DOutput {
            regime: ContactRegime::Stick,
            p_n: pn_trial,
            t_t: tt_trial,
            k_nn: eps_n,
            k_tt: if lim > 0.0 { eps_t } else { 0.0 },
        }
    } else {
        let t_t = if lim > 0.0 && mag > 1e-30 {
            [tt_trial[0] * lim / mag, tt_trial[1] * lim / mag]
        } else {
            [0.0, 0.0]
        };
        FrozenTresca3DOutput {
            regime: ContactRegime::Slip,
            p_n: pn_trial,
            t_t,
            k_nn: eps_n,
            k_tt: 0.0,
        }
    }
}

/// Outer Uzawa multiplier update for 3D Signorini + isotropic Coulomb friction cone
/// (tension-positive `lam_n <= 0`).
#[inline]
pub fn uzawa_update_coulomb_3d(
    gap_n: f64,
    slip_t: [f64; 2],
    lam_n: f64,
    lam_t: [f64; 2],
    eps_n: f64,
    eps_t: f64,
    mu: f64,
) -> (f64, [f64; 2], ContactRegime) {
    let pn_new = (lam_n + eps_n * gap_n).min(0.0);
    if pn_new >= 0.0 {
        return (0.0, [0.0, 0.0], ContactRegime::Open);
    }
    let lim = -mu.max(0.0) * pn_new;
    let tt_trial = [lam_t[0] + eps_t * slip_t[0], lam_t[1] + eps_t * slip_t[1]];
    let mag = tt_trial[0].hypot(tt_trial[1]);
    if mag <= lim {
        (pn_new, tt_trial, ContactRegime::Stick)
    } else if lim > 0.0 && mag > 1e-30 {
        (
            pn_new,
            [tt_trial[0] * lim / mag, tt_trial[1] * lim / mag],
            ContactRegime::Slip,
        )
    } else {
        (pn_new, [0.0, 0.0], ContactRegime::Slip)
    }
}

// ============================================================================
// Unified Bilinear Cohesive Zone Model (CZM) + Signorini Contact Law
// ============================================================================

/// Parameters for a unified bilinear Cohesive Zone Model (opening `g_n > 0`) paired with
/// Signorini non-penetration penalty contact (closure `g_n <= 0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BilinearCohesiveLaw {
    /// Peak tensile cohesive strength `t_max > 0` (Pa).
    pub t_max: f64,
    /// Critical fracture energy `G_c > 0` (J/m^2). Final separation `δ_f = 2 G_c / t_max`.
    pub g_c: f64,
    /// Initial elastic interface stiffness `K_0 > 0` (Pa/m). Onset `δ_0 = t_max / K_0`.
    pub k_init: f64,
    /// Normal compressive contact penalty `K_c > 0` (defaults to `k_init` if <= 0).
    pub k_contact: f64,
}

/// Output of evaluating `BilinearCohesiveLaw` at normal separation `gap_n`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CohesiveEvalOutput {
    /// Normal interface traction `t_n` (tension-positive; compressive contact is `< 0`).
    pub t_n: f64,
    /// Consistent tangent `dt_n / d(gap_n)`.
    pub k_n: f64,
    /// Updated irreversible damage scalar `d ∈ [0, 1]`.
    pub damage: f64,
    /// Updated maximum historical opening `δ_max >= 0`.
    pub delta_max: f64,
}

impl BilinearCohesiveLaw {
    /// Damage onset opening `δ_0 = t_max / k_init`.
    #[inline]
    pub fn delta_onset(&self) -> f64 {
        self.t_max / self.k_init
    }

    /// Complete decohesion opening `δ_f = 2 G_c / t_max`.
    #[inline]
    pub fn delta_final(&self) -> f64 {
        2.0 * self.g_c / self.t_max
    }

    /// Evaluates traction, tangent, and irreversible damage update for normal opening `gap_n`
    /// given historical maximum opening `prev_delta_max >= 0`.
    pub fn eval_normal(&self, gap_n: f64, prev_delta_max: f64) -> CohesiveEvalOutput {
        let d0 = self.delta_onset();
        let df = self.delta_final().max(d0 * (1.0 + 1e-6));
        let prev_max = prev_delta_max.max(0.0);
        let prev_d = if prev_max <= d0 {
            0.0
        } else if prev_max >= df {
            1.0
        } else {
            (df * (prev_max - d0)) / (prev_max * (df - d0))
        };

        if gap_n <= 0.0 {
            let kc = if self.k_contact > 0.0 {
                self.k_contact
            } else {
                self.k_init
            };
            return CohesiveEvalOutput {
                t_n: kc * gap_n,
                k_n: kc,
                damage: prev_d,
                delta_max: prev_max,
            };
        }

        if gap_n <= prev_max {
            // Elastic unloading/reloading along secant stiffness `(1 - d) K_0`
            let k_sec = (1.0 - prev_d) * self.k_init;
            return CohesiveEvalOutput {
                t_n: k_sec * gap_n,
                k_n: k_sec,
                damage: prev_d,
                delta_max: prev_max,
            };
        }

        // Monotonic loading beyond previous peak
        let delta_max = gap_n;
        if gap_n <= d0 {
            CohesiveEvalOutput {
                t_n: self.k_init * gap_n,
                k_n: self.k_init,
                damage: 0.0,
                delta_max,
            }
        } else if gap_n < df {
            let d = (df * (gap_n - d0)) / (gap_n * (df - d0));
            let t_n = self.t_max * (df - gap_n) / (df - d0);
            let k_soft = -self.t_max / (df - d0);
            CohesiveEvalOutput {
                t_n,
                k_n: k_soft,
                damage: d,
                delta_max,
            }
        } else {
            CohesiveEvalOutput {
                t_n: 0.0,
                k_n: 0.0,
                damage: 1.0,
                delta_max,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consistent_coulomb_slip_tangent_matches_finite_difference() {
        let n = [0.0, 1.0, 0.0];
        let base_inp = SignoriniCoulombInput {
            gap_n: -1.5e-4,
            normal: n,
            dg_t: [3.0e-4, 0.0, -1.2e-4],
            t_prev: [10.0, 0.0, 5.0],
            prev_slipping: false,
            lambda_n: 500.0,
            eps_n: 1.0e7,
            eps_t: 5.0e6,
            mu: 0.35,
            activate_zero_gap_touching: false,
            project_prev_to_tangent_plane: true,
        };
        let out = eval_signorini_coulomb_3d(&base_inp);
        assert!(out.active && out.regime == ContactRegime::Slip && !out.is_symmetric);

        // Verify C_loc[:, j] == ∂(-p_n n + t_t) / ∂(jump_j) via central finite differences!
        // Note: jump = [dg_t[0], gap_n, dg_t[2]] when n = [0, 1, 0].
        let h = 1.0e-8;
        for j in 0..3 {
            let mut inp_p = base_inp;
            let mut inp_m = base_inp;
            if j == 1 {
                inp_p.gap_n += h;
                inp_m.gap_n -= h;
            } else {
                inp_p.dg_t[j] += h;
                inp_m.dg_t[j] -= h;
            }
            let fp = eval_signorini_coulomb_3d(&inp_p).total_traction;
            let fm = eval_signorini_coulomb_3d(&inp_m).total_traction;
            for i in 0..3 {
                let fd = (fp[i] - fm[i]) / (2.0 * h);
                let ana = out.tangent[i][j];
                let scale = ana.abs().max(fd.abs()).max(1.0);
                assert!(
                    (fd - ana).abs() / scale < 1e-6,
                    "Tangent mismatch at ({i},{j}): ana={ana:.6e} vs fd={fd:.6e}"
                );
            }
        }
    }

    #[test]
    fn simo_laursen_2d_and_3d_stick_slip_and_uzawa_cone() {
        // 2D open, stick, slip
        let open2 = eval_signorini_tresca_2d(1e-5, 0.0, 0.0, 0.0, 1e8, 5e7, 1e4);
        assert_eq!(open2.regime, ContactRegime::Open);
        let stick2 = eval_signorini_tresca_2d(-1e-4, 1e-5, -1e5, 0.0, 1e8, 5e7, 3e4);
        assert_eq!(stick2.regime, ContactRegime::Stick);
        assert_eq!(stick2.k_tt, 5e7);
        let slip2 = eval_signorini_tresca_2d(-1e-4, 1e-2, -1e5, 0.0, 1e8, 5e7, 3e4);
        assert_eq!(slip2.regime, ContactRegime::Slip);
        assert!((slip2.t_t - 3e4).abs() < 1e-9);
        assert_eq!(slip2.k_tt, 0.0);

        // 3D isotropic Coulomb cone clamp
        let (pn3, tt3, reg3) =
            uzawa_update_coulomb_3d(-1e-4, [3e-3, 4e-3], -1e5, [0.0, 0.0], 1e8, 5e7, 0.3);
        assert_eq!(reg3, ContactRegime::Slip);
        let mag = tt3[0].hypot(tt3[1]);
        assert!((mag - (-0.3 * pn3)).abs() < 1e-6);
        assert!((tt3[0] / mag - 0.6).abs() < 1e-9);
        assert!((tt3[1] / mag - 0.8).abs() < 1e-9);
    }

    #[test]
    fn bilinear_cohesive_energy_and_signorini_closure() {
        let law = BilinearCohesiveLaw {
            t_max: 2.0e6,
            g_c: 100.0,
            k_init: 1.0e11,
            k_contact: 2.0e11,
        };
        // Integrate traction-separation area from 0 to delta_final -> must equal G_c!
        let df = law.delta_final();
        let n_steps = 4000;
        let dx = df / (n_steps as f64);
        let mut area = 0.0;
        let mut dmax = 0.0;
        for k in 0..n_steps {
            let g = (k as f64 + 0.5) * dx;
            let o = law.eval_normal(g, dmax);
            dmax = o.delta_max;
            area += o.t_n * dx;
        }
        assert!((area - law.g_c).abs() / law.g_c < 1e-3, "area={area} vs G_c={}", law.g_c);

        // Closure after full damage still enforces Signorini non-penetration!
        let closed = law.eval_normal(-1e-4, df);
        assert!((closed.t_n - (-2.0e11 * 1e-4)).abs() < 1e-6);
        assert_eq!(closed.damage, 1.0);
    }
}
