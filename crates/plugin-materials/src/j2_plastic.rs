//! Associative von Mises (J2) elastoplastic constitutive model with linear isotropic
//! hardening (`material.j2_plastic`).
//!
//! ## Formulation
//! - Tension-positive continuum convention:
//!   - `Stress([σ_xx, σ_yy, σ_zz, τ_xy, τ_yz, τ_zx])`
//!   - `EngineeringStrain([ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_zx])`
//! - Yield surface:
//!   `f(σ, κ) = q(s) - (σ_y0 + H κ) <= 0`, where `q(s) = sqrt(3/2 * s : s)`.
//! - Associative radial return mapping (Simo & Hughes 1998, §3.3):
//!   - `Δγ = f_tr / (3 G + H)`
//!   - `s = (1 - 3 G Δγ / q_tr) s_tr`
//!   - `ε^p = ε^p_n + Δγ * (3/2) * (s_tr / q_tr)`
//!   - `κ = κ_n + Δγ`
//! - Exact symmetric consistent algorithmic tangent:
//!   - `C_alg = K (I ⊗ I) + 2 G θ I_dev - 2 G θ_bar (n ⊗ n)`
//!   - `θ = 1 - 3 G Δγ / q_tr`, `θ_bar = 3 G / (3 G + H) - (1 - θ)`
//! - Plane stress (`σ_zz = 0`) enforced via nested Newton return on `ε_zz` with exact
//!   static condensation of the 3D consistent algorithmic tangent.
//!
//! ## State Transaction
//! `committed_state` is strictly read-only (`&[f64]`) in SoA layout of 19 variables per point
//! (identical slot numbering to `DruckerPrager` with `kappa` at variable index 18):
//! - `0..6`:   committed stress
//! - `6..12`:  committed total engineering strain
//! - `12..18`: committed plastic engineering strain
//! - `18`:     committed equivalent plastic strain `κ = ε̄^p >= 0`

use std::collections::BTreeMap;

use kernel::plugin::{CommSideEffect, PluginDescriptor, PluginLifecycle, Symmetry, ThreadSafety};
use kernel::telemetry::KernelResult;
use kits::continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, MaterialStateLayout, Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode};
use kits::variational::MaterialSpec;
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Primary plugin registry identifier for associative J2 von Mises plasticity.
pub const J2_PLASTIC_PLUGIN_ID: &str = "material.j2_plastic";
/// Accepted legacy alias matching `mat.*` naming.
pub const J2_PLASTIC_PLUGIN_ALIAS: &str = "mat.j2_plastic";

/// Number of SoA history variables stored per material point (matches `DruckerPrager`).
pub const J2_PLASTIC_NUM_STATE_VARS: usize = 19;

const DOMAIN_MATERIALS: &str = "plugin.materials";

const STATE_VAR_NAMES: [&str; J2_PLASTIC_NUM_STATE_VARS] = [
    "stress_xx",
    "stress_yy",
    "stress_zz",
    "stress_xy",
    "stress_yz",
    "stress_zx",
    "strain_xx",
    "strain_yy",
    "strain_zz",
    "strain_xy",
    "strain_yz",
    "strain_zx",
    "eps_p_xx",
    "eps_p_yy",
    "eps_p_zz",
    "eps_p_xy",
    "eps_p_yz",
    "eps_p_zx",
    "kappa",
];

/// Per-point state snapshot unpacked from or packed into the SoA state buffer.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct J2PointState {
    pub stress: Stress,
    pub total_strain: EngineeringStrain,
    pub plastic_strain: EngineeringStrain,
    pub kappa: f64,
}

/// Result of single-point implicit radial return mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct J2PointResult {
    pub stress: Stress,
    pub tangent: [f64; 36],
    pub trial_state: J2PointState,
    pub yielded: bool,
    pub delta_gamma: f64,
}

/// Associative von Mises (J2) elastoplastic material with linear isotropic hardening `H`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct J2Plastic {
    e: f64,
    nu: f64,
    sigma_y: f64,
    hardening: f64,
}

impl J2Plastic {
    /// Constructs a validated associative J2 plasticity model.
    ///
    /// Enforces finite `E > 0`, `-1 < nu < 0.5`, `sigma_y > 0`, and `H >= 0`.
    pub fn try_new(e: f64, nu: f64, sigma_y: f64, hardening: f64) -> KernelResult<Self> {
        for (name, val) in [
            ("E", e),
            ("nu", nu),
            ("sigma_y", sigma_y),
            ("H", hardening),
        ] {
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("J2Plastic parameter '{name}' must be finite"),
                )
                .with_context_str("param", name));
            }
        }
        if e <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Young's modulus E must be > 0, got {e}"),
            )
            .with_context_str("param", "E")
            .with_context_f64("value", e));
        }
        if nu <= -1.0 || nu >= 0.5 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Poisson's ratio nu must satisfy -1 < nu < 0.5, got {nu}"),
            )
            .with_context_str("param", "nu")
            .with_context_f64("value", nu));
        }
        if sigma_y <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Initial yield stress sigma_y must be > 0, got {sigma_y}"),
            )
            .with_context_str("param", "sigma_y")
            .with_context_f64("value", sigma_y));
        }
        if hardening < 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Hardening modulus H must be >= 0, got {hardening}"),
            )
            .with_context_str("param", "H")
            .with_context_f64("value", hardening));
        }
        Ok(Self {
            e,
            nu,
            sigma_y,
            hardening,
        })
    }

    /// Constructs `J2Plastic` from a `CaseIR` parameter map.
    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let get_req = |keys: &[&str], label: &str| -> KernelResult<f64> {
            for &k in keys {
                if let Some(&v) = params.get(k) {
                    return Ok(v);
                }
            }
            Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Missing required parameter '{label}' for {J2_PLASTIC_PLUGIN_ID}"),
            )
            .with_context_str("param", label))
        };
        let e = get_req(&["E", "e", "youngs_modulus"], "E")?;
        let nu = get_req(&["nu", "poissons_ratio"], "nu")?;
        let sigma_y = get_req(&["sigma_y", "limit1", "yield_stress", "sy"], "sigma_y")?;
        let h = params
            .get("H")
            .or_else(|| params.get("h"))
            .or_else(|| params.get("hardening"))
            .copied()
            .unwrap_or(0.0);
        Self::try_new(e, nu, sigma_y, h)
    }

    /// Constructs `J2Plastic` from a `CaseIR` `MaterialSpec`.
    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        if spec.model_plugin_id != J2_PLASTIC_PLUGIN_ID
            && spec.model_plugin_id != J2_PLASTIC_PLUGIN_ALIAS
        {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets plugin '{}', expected '{}'",
                    spec.name, spec.model_plugin_id, J2_PLASTIC_PLUGIN_ID
                ),
            ));
        }
        Self::from_params(&spec.params)
    }

    #[inline]
    pub fn youngs_modulus(&self) -> f64 {
        self.e
    }

    #[inline]
    pub fn poissons_ratio(&self) -> f64 {
        self.nu
    }

    #[inline]
    pub fn yield_stress(&self) -> f64 {
        self.sigma_y
    }

    #[inline]
    pub fn hardening_modulus(&self) -> f64 {
        self.hardening
    }

    #[inline]
    pub fn shear_modulus(&self) -> f64 {
        self.e / (2.0 * (1.0 + self.nu))
    }

    #[inline]
    pub fn bulk_modulus(&self) -> f64 {
        self.e / (3.0 * (1.0 - 2.0 * self.nu))
    }

    #[inline]
    pub fn lame_lambda(&self) -> f64 {
        self.e * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
    }

    /// Associative J2 consistent tangent is always strictly symmetric.
    #[inline]
    pub fn tangent_symmetry(&self) -> Symmetry {
        Symmetry::Symmetric
    }

    /// Evaluates the von Mises yield function `f(σ, κ) = q(s) - (σ_y0 + H κ)`.
    #[inline]
    pub fn yield_function(&self, stress: &Stress, kappa: f64) -> f64 {
        (3.0 * stress.j2()).sqrt() - (self.sigma_y + self.hardening * kappa)
    }

    /// Allocates a zero-initialized SoA state buffer for `num_points` material points.
    pub fn initial_soa_state(num_points: usize) -> Vec<f64> {
        vec![0.0; J2_PLASTIC_NUM_STATE_VARS * num_points]
    }

    #[inline]
    pub fn read_soa_point(buf: &[f64], point_idx: usize, num_points: usize) -> J2PointState {
        let mut s = [0.0; 6];
        let mut e_tot = [0.0; 6];
        let mut e_p = [0.0; 6];
        for k in 0..6 {
            s[k] = buf[k * num_points + point_idx];
            e_tot[k] = buf[(6 + k) * num_points + point_idx];
            e_p[k] = buf[(12 + k) * num_points + point_idx];
        }
        let kappa = buf[18 * num_points + point_idx];
        J2PointState {
            stress: Stress(s),
            total_strain: EngineeringStrain(e_tot),
            plastic_strain: EngineeringStrain(e_p),
            kappa,
        }
    }

    #[inline]
    pub fn write_soa_point(
        buf: &mut [f64],
        point_idx: usize,
        num_points: usize,
        state: &J2PointState,
    ) {
        for k in 0..6 {
            buf[k * num_points + point_idx] = state.stress.0[k];
            buf[(6 + k) * num_points + point_idx] = state.total_strain.0[k];
            buf[(12 + k) * num_points + point_idx] = state.plastic_strain.0[k];
        }
        buf[18 * num_points + point_idx] = state.kappa;
    }

    /// Isotropic 3D elastic stiffness matrix `C^e` in row-major 6x6 Voigt format.
    #[inline]
    fn elastic_tangent_3d(&self) -> [f64; 36] {
        let g = self.shear_modulus();
        let lam = self.lame_lambda();
        let c11 = lam + 2.0 * g;
        [
            c11, lam, lam, 0.0, 0.0, 0.0,
            lam, c11, lam, 0.0, 0.0, 0.0,
            lam, lam, c11, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, g,   0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, g,   0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, g,
        ]
    }

    /// Evaluates one material point under `Solid3D`, `PlaneStrain`, or `PlaneStress`.
    pub fn evaluate_point(
        &self,
        mode: AnalysisMode,
        total_strain: EngineeringStrain,
        committed: &J2PointState,
        point_index: usize,
    ) -> KernelResult<J2PointResult> {
        if total_strain.0.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite strain component at point {point_index}"),
            )
            .with_context_usize("point_index", point_index));
        }
        if committed.kappa.is_nan()
            || committed.kappa < -1e-14
            || committed.plastic_strain.0.iter().any(|v| !v.is_finite())
        {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                format!("Invalid committed plastic state at point {point_index}"),
            )
            .with_context_usize("point_index", point_index));
        }

        match mode {
            AnalysisMode::Solid3D => Ok(self.return_map_3d(total_strain, committed)),
            AnalysisMode::PlaneStrain => {
                // Plane strain enforces ε_zz = γ_yz = γ_zx = 0; 3D radial return gives exact σ_zz.
                let eps_pe = EngineeringStrain([
                    total_strain.0[0],
                    total_strain.0[1],
                    0.0,
                    total_strain.0[3],
                    0.0,
                    0.0,
                ]);
                let mut res = self.return_map_3d(eps_pe, committed);
                // Zero out columns/rows 2, 4, 5 for out-of-plane strain components while
                // preserving row 2 coupling with in-plane (0, 1, 3) for accurate d(σ_zz)/d(ε_2D).
                for col in [2usize, 4, 5] {
                    for row in 0..6 {
                        res.tangent[6 * row + col] = 0.0;
                    }
                }
                for row in [4usize, 5] {
                    for col in 0..6 {
                        res.tangent[6 * row + col] = 0.0;
                    }
                }
                Ok(res)
            }
            AnalysisMode::PlaneStress { thickness } => {
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("PlaneStress thickness must be finite and > 0, got {thickness}"),
                    ));
                }
                self.return_map_plane_stress(total_strain, committed, point_index)
            }
        }
    }

    /// Exact closed-form 3D associative J2 radial return mapping + consistent algorithmic tangent.
    fn return_map_3d(&self, total_strain: EngineeringStrain, committed: &J2PointState) -> J2PointResult {
        let g = self.shear_modulus();
        let bulk = self.bulk_modulus();
        let lam = self.lame_lambda();
        let c11 = lam + 2.0 * g;

        // Elastic trial strain: ε^e_tr = ε_n+1 - ε^p_n
        let mut ee = [0.0; 6];
        for k in 0..6 {
            ee[k] = total_strain.0[k] - committed.plastic_strain.0[k];
        }

        // Elastic trial stress: σ_tr = C^e : ε^e_tr
        let s_tr_full = [
            c11 * ee[0] + lam * (ee[1] + ee[2]),
            c11 * ee[1] + lam * (ee[0] + ee[2]),
            c11 * ee[2] + lam * (ee[0] + ee[1]),
            g * ee[3],
            g * ee[4],
            g * ee[5],
        ];
        let p_tr = (s_tr_full[0] + s_tr_full[1] + s_tr_full[2]) / 3.0;
        let dev_tr = [
            s_tr_full[0] - p_tr,
            s_tr_full[1] - p_tr,
            s_tr_full[2] - p_tr,
            s_tr_full[3],
            s_tr_full[4],
            s_tr_full[5],
        ];
        // ||s_tr||^2 = s_xx^2 + s_yy^2 + s_zz^2 + 2*(s_xy^2 + s_yz^2 + s_zx^2)
        let dev_norm_sq = dev_tr[0] * dev_tr[0]
            + dev_tr[1] * dev_tr[1]
            + dev_tr[2] * dev_tr[2]
            + 2.0 * (dev_tr[3] * dev_tr[3] + dev_tr[4] * dev_tr[4] + dev_tr[5] * dev_tr[5]);
        let dev_norm = dev_norm_sq.sqrt();
        let q_tr = (1.5_f64 * dev_norm_sq).sqrt();

        let kappa_n = committed.kappa.max(0.0);
        let sy_n = self.sigma_y + self.hardening * kappa_n;
        let f_tr = q_tr - sy_n;

        if f_tr <= 1e-14 * self.sigma_y || dev_norm <= 1e-30 * self.e {
            let stress = Stress(s_tr_full);
            return J2PointResult {
                stress,
                tangent: self.elastic_tangent_3d(),
                trial_state: J2PointState {
                    stress,
                    total_strain,
                    plastic_strain: committed.plastic_strain,
                    kappa: kappa_n,
                },
                yielded: false,
                delta_gamma: 0.0,
            };
        }

        // Plastic radial return:
        let denom = 3.0 * g + self.hardening;
        let dgamma = f_tr / denom;
        let scale = 1.0 - (3.0 * g * dgamma) / q_tr;

        let s_new = [
            p_tr + scale * dev_tr[0],
            p_tr + scale * dev_tr[1],
            p_tr + scale * dev_tr[2],
            scale * dev_tr[3],
            scale * dev_tr[4],
            scale * dev_tr[5],
        ];
        let stress = Stress(s_new);

        // Plastic strain increment (engineering Voigt: Δγ_ij = 2 Δε_ij for i != j):
        // Δε^p_ij = Δγ * (3/2) * s_tr_ij / q_tr  (tensor)
        // Δγ^p_ij = Δγ * 3 * s_tr_ij / q_tr      (engineering shear)
        let flow_fac = 1.5 * dgamma / q_tr;
        let mut ep_new = committed.plastic_strain.0;
        ep_new[0] += flow_fac * dev_tr[0];
        ep_new[1] += flow_fac * dev_tr[1];
        ep_new[2] += flow_fac * dev_tr[2];
        ep_new[3] += 2.0 * flow_fac * dev_tr[3];
        ep_new[4] += 2.0 * flow_fac * dev_tr[4];
        ep_new[5] += 2.0 * flow_fac * dev_tr[5];
        let kappa_new = kappa_n + dgamma;

        // Exact consistent algorithmic tangent:
        // C_alg = K (I ⊗ I) + 2 G θ I_dev - 2 G θ_bar (n ⊗ n)
        // where n = dev_tr / ||dev_tr||, θ = scale, θ_bar = 3G / (3G + H) - (1 - θ).
        let theta = scale;
        let theta_bar = (3.0 * g / denom) - (1.0 - theta);
        let n_hat = [
            dev_tr[0] / dev_norm,
            dev_tr[1] / dev_norm,
            dev_tr[2] / dev_norm,
            dev_tr[3] / dev_norm,
            dev_tr[4] / dev_norm,
            dev_tr[5] / dev_norm,
        ];
        let p_dev = deviatoric_proj_voigt();
        let two_g_theta = 2.0 * g * theta;
        let two_g_theta_bar = 2.0 * g * theta_bar;

        let mut c_alg = [0.0; 36];
        for i in 0..6 {
            for j in 0..6 {
                let vol = if i < 3 && j < 3 { bulk } else { 0.0 };
                c_alg[6 * i + j] =
                    vol + two_g_theta * p_dev[6 * i + j] - two_g_theta_bar * n_hat[i] * n_hat[j];
            }
        }

        J2PointResult {
            stress,
            tangent: c_alg,
            trial_state: J2PointState {
                stress,
                total_strain,
                plastic_strain: EngineeringStrain(ep_new),
                kappa: kappa_new,
            },
            yielded: true,
            delta_gamma: dgamma,
        }
    }

    /// Exact plane-stress enforcement (`σ_zz = 0`) via nested scalar Newton on `ε_zz`
    /// plus exact static condensation of the 3D consistent tangent.
    fn return_map_plane_stress(
        &self,
        total_strain: EngineeringStrain,
        committed: &J2PointState,
        point_index: usize,
    ) -> KernelResult<J2PointResult> {
        let exx = total_strain.0[0];
        let eyy = total_strain.0[1];
        let gxy = total_strain.0[3];

        // Elastic predictor initial guess for ε_zz:
        let mut ezz = committed.plastic_strain.0[2]
            - (self.nu / (1.0 - self.nu))
                * ((exx - committed.plastic_strain.0[0]) + (eyy - committed.plastic_strain.0[1]));

        const MAX_ITERS: usize = 30;
        let tol = 1e-12 * self.e.max(self.sigma_y).max(1.0);
        let mut last_res = f64::INFINITY;

        for _iter in 0..MAX_ITERS {
            let eps_cand = EngineeringStrain([exx, eyy, ezz, gxy, 0.0, 0.0]);
            let r3d = self.return_map_3d(eps_cand, committed);
            let s_zz = r3d.stress.0[2];
            last_res = s_zz.abs();

            if last_res <= tol {
                let c22 = r3d.tangent[6 * 2 + 2];
                if !c22.is_finite() || c22.abs() <= 1e-14 * self.e {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::ReturnMappingDiverged,
                        format!("PlaneStress J2 singular C_22 ({c22}) at point {point_index}"),
                    ));
                }
                let mut c_ps = [0.0; 36];
                for &i in &[0usize, 1, 3] {
                    for &j in &[0usize, 1, 3] {
                        c_ps[6 * i + j] =
                            r3d.tangent[6 * i + j] - (r3d.tangent[6 * i + 2] * r3d.tangent[6 * 2 + j]) / c22;
                    }
                }
                let mut s_out = r3d.stress;
                s_out.0[2] = 0.0;
                s_out.0[4] = 0.0;
                s_out.0[5] = 0.0;
                let mut st_out = r3d.trial_state;
                st_out.stress = s_out;
                return Ok(J2PointResult {
                    stress: s_out,
                    tangent: c_ps,
                    trial_state: st_out,
                    yielded: r3d.yielded,
                    delta_gamma: r3d.delta_gamma,
                });
            }

            let ds_dezz = r3d.tangent[6 * 2 + 2];
            if !ds_dezz.is_finite() || ds_dezz.abs() <= 1e-14 * self.e {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::ReturnMappingDiverged,
                    format!(
                        "PlaneStress J2 singular d(sigma_zz)/d(eps_zz) ({ds_dezz}) at point {point_index}"
                    ),
                ));
            }
            let step = -s_zz / ds_dezz;
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ls in 0..8 {
                let cand = ezz + alpha * step;
                let cand_res = self
                    .return_map_3d(EngineeringStrain([exx, eyy, cand, gxy, 0.0, 0.0]), committed)
                    .stress
                    .0[2]
                    .abs();
                if cand_res < last_res || cand_res <= tol {
                    ezz = cand;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                ezz += alpha * step;
            }
        }

        Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::ReturnMappingDiverged,
            format!(
                "PlaneStress J2 return mapping failed to converge in {MAX_ITERS} iterations at point {point_index} (|sigma_zz| = {last_res})"
            ),
        ))
    }
}

#[inline]
fn deviatoric_proj_voigt() -> [f64; 36] {
    let mut p = [0.0; 36];
    let two_thirds = 2.0 / 3.0;
    let neg_third = -1.0 / 3.0;
    p[0] = two_thirds;
    p[1] = neg_third;
    p[2] = neg_third;
    p[6] = neg_third;
    p[7] = two_thirds;
    p[8] = neg_third;
    p[12] = neg_third;
    p[13] = neg_third;
    p[14] = two_thirds;
    p[21] = 0.5;
    p[28] = 0.5;
    p[35] = 0.5;
    p
}

fn validate_mode(mode: AnalysisMode) -> KernelResult<()> {
    if let AnalysisMode::PlaneStress { thickness } = mode {
        if !thickness.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "PlaneStress thickness must be finite",
            ));
        }
        if thickness <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("PlaneStress thickness must be strictly positive, got {thickness}"),
            ));
        }
    }
    Ok(())
}

impl ConstitutiveModel for J2Plastic {
    fn id(&self) -> &str {
        J2_PLASTIC_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout {
            var_names: STATE_VAR_NAMES.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        validate_mode(input.mode)?;

        let n = input.strains.len();
        if output.stresses.len() != n {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "J2Plastic::evaluate_batch stress length {} != strains length {}",
                    output.stresses.len(),
                    n
                ),
            ));
        }
        if let Some(tangents) = output.tangents.as_deref() {
            if tangents.len() != n {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "J2Plastic::evaluate_batch tangent length {} != strains length {}",
                        tangents.len(),
                        n
                    ),
                ));
            }
        }
        let expected_state_len = J2_PLASTIC_NUM_STATE_VARS * n;
        if let Some(committed) = input.committed_state {
            if committed.len() != expected_state_len {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "J2Plastic committed_state length {} != {} * {} ({})",
                        committed.len(),
                        J2_PLASTIC_NUM_STATE_VARS,
                        n,
                        expected_state_len
                    ),
                ));
            }
        }
        if let Some(trial) = output.trial_state.as_deref() {
            if trial.len() != expected_state_len {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "J2Plastic trial_state length {} != {} * {} ({})",
                        trial.len(),
                        J2_PLASTIC_NUM_STATE_VARS,
                        n,
                        expected_state_len
                    ),
                ));
            }
        }

        for idx in 0..n {
            let committed = match input.committed_state {
                Some(buf) => Self::read_soa_point(buf, idx, n),
                None => J2PointState::default(),
            };
            let res = self.evaluate_point(input.mode, input.strains[idx], &committed, idx)?;
            output.stresses[idx] = res.stress;
            if let Some(tangents) = output.tangents.as_deref_mut() {
                tangents[idx] = res.tangent;
            }
            if let Some(trial_buf) = output.trial_state.as_deref_mut() {
                Self::write_soa_point(trial_buf, idx, n, &res.trial_state);
            }
        }

        Ok(())
    }
}

/// Builds the static `PluginDescriptor` for `material.j2_plastic` with JSON Schema bounds.
pub fn j2_plastic_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        J2_PLASTIC_PLUGIN_ID,
        "material",
        crate::crate_version(),
        "Associative von Mises (J2) elastoplastic model with radial return mapping and linear isotropic hardening",
    );
    desc.provides = vec![
        "material".to_string(),
        "constitutive_model".to_string(),
        "elastoplastic".to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "J2 von Mises Elastoplastic Parameters",
        "type": "object",
        "required": ["E", "nu", "sigma_y"],
        "additionalProperties": false,
        "properties": {
            "E": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": "Young's modulus (E > 0)"
            },
            "nu": {
                "type": "number",
                "exclusiveMinimum": -1.0,
                "exclusiveMaximum": 0.5,
                "description": "Poisson's ratio (-1 < nu < 0.5)"
            },
            "sigma_y": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": "Initial von Mises yield stress (sigma_y > 0)"
            },
            "H": {
                "type": "number",
                "minimum": 0.0,
                "default": 0.0,
                "description": "Linear isotropic hardening modulus d(sigma_y)/d(eps_p) (H >= 0)"
            }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}
