//! Isotropic linear-hardening Drucker-Prager elastoplastic constitutive model (`mat.drucker_prager`).
//!
//! ## Sign & Parameter Conventions (§4.1)
//! - External stress/strain follow framework-wide **tension-positive** continuum mechanics
//!   convention (`Stress([σ_xx, σ_yy, σ_zz, τ_xy, τ_yz, τ_zx])`,
//!   `EngineeringStrain([ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_zx])`).
//! - Geotechnical parameters are specified in standard engineering form:
//!   - `E > 0`: Young's modulus
//!   - `-1 < nu < 0.5`: Poisson's ratio
//!   - `c >= 0`: initial cohesion
//!   - `0 <= phi_deg < 90`: internal friction angle (degrees)
//!   - `0 <= psi_deg <= phi_deg`: dilation angle (degrees; `psi == phi` is associated symmetric,
//!     `psi < phi` is non-associated unsymmetric)
//!   - `H >= 0`: isotropic linear cohesion hardening modulus (`c(κ) = c_0 + H κ`)
//!
//! ## Yield & Flow Potential (Mohr-Coulomb triaxial compression matching)
//! - `f(σ, κ) = sqrt(J2(s)) + η p(σ) - ξ c(κ) <= 0`
//! - `g(σ)    = sqrt(J2(s)) + η_bar p(σ)`
//! - `η     = 6 sin(φ) / (sqrt(3) (3 - sin(φ)))`
//! - `η_bar = 6 sin(ψ) / (sqrt(3) (3 - sin(ψ)))`
//! - `ξ     = 6 cos(φ) / (sqrt(3) (3 - sin(φ)))`
//!
//! ## State Transaction (§4.1 M5)
//! `committed_state` is strictly read-only (`&[f64]`) in SoA layout of 19 variables per point:
//! - `0..6`:   committed stress `[σ_xx, σ_yy, σ_zz, τ_xy, τ_yz, τ_zx]`
//! - `6..12`:  committed total engineering strain `[ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_zx]`
//! - `12..18`: committed plastic engineering strain `[ε^p_xx, ε^p_yy, ε^p_zz, γ^p_xy, γ^p_yz, γ^p_zx]`
//! - `18`:     committed equivalent plastic strain `κ >= 0`
//!
//! Every `evaluate_batch` call computes a fresh trial state from `committed_state` and the
//! candidate total strain, writing updated values only into `output.trial_state`.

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

/// Plugin registry identifier for the Drucker-Prager elastoplastic model.
pub const DRUCKER_PRAGER_PLUGIN_ID: &str = "mat.drucker_prager";

/// Number of SoA history variables stored per material point.
pub const DRUCKER_PRAGER_NUM_STATE_VARS: usize = 19;

const DOMAIN_MATERIALS: &str = "plugin.materials";

const STATE_VAR_NAMES: [&str; DRUCKER_PRAGER_NUM_STATE_VARS] = [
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

/// Return-mapping branch taken at a material point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReturnBranch {
    Elastic,
    SmoothCone,
    Apex,
}

/// Per-point state snapshot unpacked from or packed into the SoA state buffer.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DruckerPragerPointState {
    pub stress: Stress,
    pub total_strain: EngineeringStrain,
    pub plastic_strain: EngineeringStrain,
    pub kappa: f64,
}

/// Result of single-point implicit return mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DruckerPragerPointResult {
    pub stress: Stress,
    pub tangent: [f64; 36],
    pub trial_state: DruckerPragerPointState,
    pub branch: ReturnBranch,
    pub delta_gamma: f64,
}

/// Isotropic linear-hardening Drucker-Prager elastoplastic constitutive model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DruckerPrager {
    e: f64,
    nu: f64,
    cohesion: f64,
    phi_deg: f64,
    psi_deg: f64,
    hardening: f64,
}

impl DruckerPrager {
    /// Constructs a validated Drucker-Prager elastoplastic model.
    ///
    /// Enforces finite `E > 0`, `-1 < nu < 0.5`, `c >= 0`, `0 <= phi_deg < 90`,
    /// `0 <= psi_deg <= phi_deg`, and `H >= 0`.
    pub fn try_new(
        e: f64,
        nu: f64,
        cohesion: f64,
        phi_deg: f64,
        psi_deg: f64,
        hardening: f64,
    ) -> KernelResult<Self> {
        for (name, val) in [
            ("E", e),
            ("nu", nu),
            ("c", cohesion),
            ("phi_deg", phi_deg),
            ("psi_deg", psi_deg),
            ("H", hardening),
        ] {
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("DruckerPrager parameter '{name}' must be finite"),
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
        if cohesion < 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Cohesion c must be >= 0, got {cohesion}"),
            )
            .with_context_str("param", "c")
            .with_context_f64("value", cohesion));
        }
        if !(0.0..90.0).contains(&phi_deg) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Friction angle phi_deg must satisfy 0 <= phi_deg < 90, got {phi_deg}"),
            )
            .with_context_str("param", "phi_deg")
            .with_context_f64("value", phi_deg));
        }
        if psi_deg < 0.0 || psi_deg > phi_deg {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "Dilation angle psi_deg must satisfy 0 <= psi_deg <= phi_deg ({phi_deg}), got {psi_deg}"
                ),
            )
            .with_context_str("param", "psi_deg")
            .with_context_f64("value", psi_deg));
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
            cohesion,
            phi_deg,
            psi_deg,
            hardening,
        })
    }

    /// Constructs `DruckerPrager` from a `CaseIR` parameter map.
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
                format!("Missing required parameter '{label}' for {DRUCKER_PRAGER_PLUGIN_ID}"),
            )
            .with_context_str("param", label))
        };
        let e = get_req(&["E", "e", "youngs_modulus"], "E")?;
        let nu = get_req(&["nu", "poissons_ratio"], "nu")?;
        let c = get_req(&["c", "cohesion"], "c")?;
        let phi = get_req(&["phi_deg", "phi"], "phi_deg")?;
        let psi = params
            .get("psi_deg")
            .or_else(|| params.get("psi"))
            .copied()
            .unwrap_or(phi);
        let h = params
            .get("H")
            .or_else(|| params.get("hardening"))
            .copied()
            .unwrap_or(0.0);
        Self::try_new(e, nu, c, phi, psi, h)
    }

    /// Constructs `DruckerPrager` from a `CaseIR` `MaterialSpec`.
    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        if spec.model_plugin_id != DRUCKER_PRAGER_PLUGIN_ID {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets plugin '{}', expected '{}'",
                    spec.name, spec.model_plugin_id, DRUCKER_PRAGER_PLUGIN_ID
                ),
            )
            .with_context_str("model_plugin_id", &spec.model_plugin_id));
        }
        Self::from_params(&spec.params)
    }

    pub fn descriptor() -> PluginDescriptor {
        drucker_prager_plugin_descriptor()
    }

    pub fn youngs_modulus(&self) -> f64 {
        self.e
    }

    pub fn poissons_ratio(&self) -> f64 {
        self.nu
    }

    pub fn cohesion(&self) -> f64 {
        self.cohesion
    }

    pub fn phi_deg(&self) -> f64 {
        self.phi_deg
    }

    pub fn psi_deg(&self) -> f64 {
        self.psi_deg
    }

    pub fn hardening(&self) -> f64 {
        self.hardening
    }

    pub fn shear_modulus(&self) -> f64 {
        self.e / (2.0 * (1.0 + self.nu))
    }

    pub fn bulk_modulus(&self) -> f64 {
        self.e / (3.0 * (1.0 - 2.0 * self.nu))
    }

    pub fn lame_lambda(&self) -> f64 {
        self.e * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
    }

    /// Yield cone slope `η = 6 sin(φ) / (sqrt(3) (3 - sin(φ)))`.
    pub fn eta(&self) -> f64 {
        let s = self.phi_deg.to_radians().sin();
        6.0 * s / (3.0_f64.sqrt() * (3.0 - s))
    }

    /// Plastic potential slope `η_bar = 6 sin(ψ) / (sqrt(3) (3 - sin(ψ)))`.
    pub fn eta_bar(&self) -> f64 {
        let s = self.psi_deg.to_radians().sin();
        6.0 * s / (3.0_f64.sqrt() * (3.0 - s))
    }

    /// Cohesion scaling factor `ξ = 6 cos(φ) / (sqrt(3) (3 - sin(φ)))`.
    pub fn xi(&self) -> f64 {
        let rad = self.phi_deg.to_radians();
        6.0 * rad.cos() / (3.0_f64.sqrt() * (3.0 - rad.sin()))
    }

    /// Returns `true` when plastic flow is associated (`ψ == φ`), guaranteeing a symmetric tangent.
    pub fn is_associated(&self) -> bool {
        (self.psi_deg - self.phi_deg).abs() <= 1e-12
    }

    /// Declared algorithmic tangent symmetry (`Symmetry::Symmetric` for associated flow,
    /// `Symmetry::Unsymmetric` for non-associated flow `ψ < φ`).
    pub fn tangent_symmetry(&self) -> Symmetry {
        if self.is_associated() {
            Symmetry::Symmetric
        } else {
            Symmetry::Unsymmetric
        }
    }

    /// Evaluates the yield function `f(σ, κ) = sqrt(J2(s)) + η p(σ) - ξ (c_0 + H κ)`.
    pub fn yield_function(&self, stress: &Stress, kappa: f64) -> f64 {
        stress.j2().sqrt() + self.eta() * stress.p() - self.xi() * (self.cohesion + self.hardening * kappa)
    }

    /// Allocates a zero-initialized SoA state buffer for `num_points` material points.
    pub fn initial_soa_state(num_points: usize) -> Vec<f64> {
        vec![0.0; DRUCKER_PRAGER_NUM_STATE_VARS * num_points]
    }

    /// Reads one material point's state from a contiguous SoA buffer of `num_points` points.
    pub fn read_soa_point(buf: &[f64], point_idx: usize, num_points: usize) -> DruckerPragerPointState {
        let mut s = [0.0; 6];
        let mut e = [0.0; 6];
        let mut ep = [0.0; 6];
        for k in 0..6 {
            s[k] = buf[k * num_points + point_idx];
            e[k] = buf[(6 + k) * num_points + point_idx];
            ep[k] = buf[(12 + k) * num_points + point_idx];
        }
        let kappa = buf[18 * num_points + point_idx];
        DruckerPragerPointState {
            stress: Stress(s),
            total_strain: EngineeringStrain(e),
            plastic_strain: EngineeringStrain(ep),
            kappa,
        }
    }

    /// Writes one material point's state into a contiguous SoA buffer of `num_points` points.
    pub fn write_soa_point(
        buf: &mut [f64],
        point_idx: usize,
        num_points: usize,
        state: &DruckerPragerPointState,
    ) {
        for k in 0..6 {
            buf[k * num_points + point_idx] = state.stress.0[k];
            buf[(6 + k) * num_points + point_idx] = state.total_strain.0[k];
            buf[(12 + k) * num_points + point_idx] = state.plastic_strain.0[k];
        }
        buf[18 * num_points + point_idx] = state.kappa;
    }

    /// Evaluates single-point implicit return mapping and exact consistent tangent `∂σ/∂ε^eng`
    /// from `committed` state and candidate `total_strain` for the specified `AnalysisMode`.
    pub fn evaluate_point(
        &self,
        mode: AnalysisMode,
        total_strain: EngineeringStrain,
        committed: &DruckerPragerPointState,
        point_index: usize,
    ) -> KernelResult<DruckerPragerPointResult> {
        validate_mode(mode)?;
        if total_strain.0.iter().any(|v| !v.is_finite())
            || committed.stress.0.iter().any(|v| !v.is_finite())
            || committed.total_strain.0.iter().any(|v| !v.is_finite())
            || committed.plastic_strain.0.iter().any(|v| !v.is_finite())
            || !committed.kappa.is_finite()
        {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite strain or committed state at point {point_index}"),
            )
            .with_context_usize("point_index", point_index));
        }
        if committed.kappa < 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Negative committed kappa ({}) at point {point_index}", committed.kappa),
            )
            .with_context_usize("point_index", point_index));
        }

        match mode {
            AnalysisMode::Solid3D => Ok(self.return_map_3d(total_strain, committed)),
            AnalysisMode::PlaneStrain => {
                let ps_strain = EngineeringStrain([
                    total_strain.0[0],
                    total_strain.0[1],
                    0.0,
                    total_strain.0[3],
                    0.0,
                    0.0,
                ]);
                let mut res = self.return_map_3d(ps_strain, committed);
                // Zero out columns 2, 4, 5 (and rows 4, 5) to match exact PlaneStrain ∂σ/∂ε^eng
                // while preserving row 2 (∂σ_zz/∂ε_xx, ∂σ_zz/∂ε_yy, ∂σ_zz/∂γ_xy) and true σ_zz!
                let mut d_ps = [0.0; 36];
                for &r in &[0usize, 1, 2, 3] {
                    for &c in &[0usize, 1, 3] {
                        d_ps[6 * r + c] = res.tangent[6 * r + c];
                    }
                }
                res.tangent = d_ps;
                Ok(res)
            }
            AnalysisMode::PlaneStress { .. } => {
                self.return_map_plane_stress(total_strain, committed, point_index)
            }
        }
    }

    /// Exact 3D isotropic elastic stiffness matrix `D_e`.
    fn elastic_tangent_3d(&self) -> [f64; 36] {
        let lam = self.lame_lambda();
        let g = self.shear_modulus();
        let c11 = lam + 2.0 * g;
        let mut d = [0.0; 36];
        d[0] = c11;
        d[1] = lam;
        d[2] = lam;
        d[6] = lam;
        d[7] = c11;
        d[8] = lam;
        d[12] = lam;
        d[13] = lam;
        d[14] = c11;
        d[21] = g;
        d[28] = g;
        d[35] = g;
        d
    }

    /// Exact closed-form implicit backward-Euler return mapping in 3D (smooth cone + apex).
    fn return_map_3d(
        &self,
        total_strain: EngineeringStrain,
        committed: &DruckerPragerPointState,
    ) -> DruckerPragerPointResult {
        let g = self.shear_modulus();
        let k_bulk = self.bulk_modulus();
        let lam = self.lame_lambda();
        let c11 = lam + 2.0 * g;

        let eta = self.eta();
        let eta_bar = self.eta_bar();
        let xi = self.xi();
        let h = self.hardening;

        // Incremental elastic predictor from committed stress + total strain increment:
        // σ_trial = σ_n + D_e : (ε_{n+1} - ε_n)
        let de = [
            total_strain.0[0] - committed.total_strain.0[0],
            total_strain.0[1] - committed.total_strain.0[1],
            total_strain.0[2] - committed.total_strain.0[2],
            total_strain.0[3] - committed.total_strain.0[3],
            total_strain.0[4] - committed.total_strain.0[4],
            total_strain.0[5] - committed.total_strain.0[5],
        ];
        let s_trial = Stress([
            committed.stress.0[0] + c11 * de[0] + lam * (de[1] + de[2]),
            committed.stress.0[1] + lam * de[0] + c11 * de[1] + lam * de[2],
            committed.stress.0[2] + lam * (de[0] + de[1]) + c11 * de[2],
            committed.stress.0[3] + g * de[3],
            committed.stress.0[4] + g * de[4],
            committed.stress.0[5] + g * de[5],
        ]);

        let p_trial = s_trial.p();
        let dev_trial = s_trial.deviatoric().0;
        let rho_trial = s_trial.j2().sqrt();
        let c_n = self.cohesion + h * committed.kappa;
        let f_trial = rho_trial + eta * p_trial - xi * c_n;

        // 1. Elastic step
        if f_trial <= 0.0 {
            let trial_state = DruckerPragerPointState {
                stress: s_trial,
                total_strain,
                plastic_strain: committed.plastic_strain,
                kappa: committed.kappa,
            };
            return DruckerPragerPointResult {
                stress: s_trial,
                tangent: self.elastic_tangent_3d(),
                trial_state,
                branch: ReturnBranch::Elastic,
                delta_gamma: 0.0,
            };
        }

        // 2. Smooth cone trial multiplier
        let d_cone = g + k_bulk * eta * eta_bar + xi * xi * h;
        let dgamma_cone = f_trial / d_cone;
        let rho_new = rho_trial - g * dgamma_cone;

        // 2a. Smooth cone return (strictly away from hydrostatic apex)
        if rho_new > 0.0 && rho_trial > 0.0 {
            let factor = rho_new / rho_trial; // = 1 - G * dgamma / rho_trial
            let p_new = p_trial - k_bulk * eta_bar * dgamma_cone;
            let stress_new = Stress([
                factor * dev_trial[0] + p_new,
                factor * dev_trial[1] + p_new,
                factor * dev_trial[2] + p_new,
                factor * dev_trial[3],
                factor * dev_trial[4],
                factor * dev_trial[5],
            ]);

            // u = s_trial / rho_trial (stress Voigt order)
            let inv_rho = 1.0 / rho_trial;
            let u = [
                dev_trial[0] * inv_rho,
                dev_trial[1] * inv_rho,
                dev_trial[2] * inv_rho,
                dev_trial[3] * inv_rho,
                dev_trial[4] * inv_rho,
                dev_trial[5] * inv_rho,
            ];

            // Engineering plastic strain increment:
            // Δε^p_ii = Δγ (s_ii / (2 ρ) + η_bar / 3), Δγ^p_ij = Δγ (s_ij / ρ)
            let vol_third = eta_bar / 3.0;
            let mut ep_new = committed.plastic_strain.0;
            ep_new[0] += dgamma_cone * (0.5 * u[0] + vol_third);
            ep_new[1] += dgamma_cone * (0.5 * u[1] + vol_third);
            ep_new[2] += dgamma_cone * (0.5 * u[2] + vol_third);
            ep_new[3] += dgamma_cone * u[3];
            ep_new[4] += dgamma_cone * u[4];
            ep_new[5] += dgamma_cone * u[5];

            let kappa_new = committed.kappa + xi * dgamma_cone;

            // Exact consistent algorithmic tangent:
            // C_ep = 2G * factor * P_dev + (G^2 * dgamma / rho_trial) * u u^T
            //        + K * 1 1^T - (1 / D_cone) * (G u + K η_bar 1) (G u + K η 1)^T
            let p_dev = deviatoric_proj_voigt();
            let c_dev = 2.0 * g * factor;
            let c_uu = g * g * dgamma_cone * inv_rho;
            let one = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
            let mut left = [0.0; 6];
            let mut right = [0.0; 6];
            for i in 0..6 {
                left[i] = g * u[i] + k_bulk * eta_bar * one[i];
                right[i] = g * u[i] + k_bulk * eta * one[i];
            }

            let mut tangent = [0.0; 36];
            for i in 0..6 {
                for j in 0..6 {
                    tangent[6 * i + j] = c_dev * p_dev[6 * i + j]
                        + c_uu * u[i] * u[j]
                        + k_bulk * one[i] * one[j]
                        - (left[i] * right[j]) / d_cone;
                }
            }

            let trial_state = DruckerPragerPointState {
                stress: stress_new,
                total_strain,
                plastic_strain: EngineeringStrain(ep_new),
                kappa: kappa_new,
            };
            return DruckerPragerPointResult {
                stress: stress_new,
                tangent,
                trial_state,
                branch: ReturnBranch::SmoothCone,
                delta_gamma: dgamma_cone,
            };
        }

        // 2b. Apex return (s = 0, hydrostatic stress pinned to apex p = ξ c(κ) / η)
        // For zero dilation (ψ = 0, η_bar = 0) with η > 0, use associated apex volumetric flow α = η.
        let alpha_apex = if eta_bar > 0.0 { eta_bar } else { eta };
        let d_apex = k_bulk * eta * alpha_apex + xi * xi * h;
        let dgamma_apex = if d_apex > 0.0 {
            ((eta * p_trial - xi * c_n) / d_apex).max(0.0)
        } else {
            0.0
        };
        let p_new = p_trial - k_bulk * alpha_apex * dgamma_apex;
        let stress_new = Stress([p_new, p_new, p_new, 0.0, 0.0, 0.0]);

        // Relax entire trial deviatoric elastic strain plus volumetric apex plastic flow:
        let vol_third = (alpha_apex * dgamma_apex) / 3.0;
        let mut ep_new = committed.plastic_strain.0;
        ep_new[0] += dev_trial[0] / (2.0 * g) + vol_third;
        ep_new[1] += dev_trial[1] / (2.0 * g) + vol_third;
        ep_new[2] += dev_trial[2] / (2.0 * g) + vol_third;
        ep_new[3] += dev_trial[3] / g;
        ep_new[4] += dev_trial[4] / g;
        ep_new[5] += dev_trial[5] / g;

        let kappa_new = committed.kappa + xi * dgamma_apex;

        // Exact apex consistent tangent: C_ep = (K ξ^2 H / (K η α_apex + ξ^2 H)) * (1 ⊗ 1)
        let k_apex = if d_apex > 0.0 {
            k_bulk * (xi * xi * h) / d_apex
        } else {
            0.0
        };
        let mut tangent = [0.0; 36];
        for i in 0..3 {
            for j in 0..3 {
                tangent[6 * i + j] = k_apex;
            }
        }

        let trial_state = DruckerPragerPointState {
            stress: stress_new,
            total_strain,
            plastic_strain: EngineeringStrain(ep_new),
            kappa: kappa_new,
        };
        DruckerPragerPointResult {
            stress: stress_new,
            tangent,
            trial_state,
            branch: ReturnBranch::Apex,
            delta_gamma: dgamma_apex,
        }
    }

    /// Nested local scalar Newton-Raphson solver enforcing `σ_zz = 0` for `PlaneStress`,
    /// followed by exact static condensation of the consistent algorithmic tangent.
    fn return_map_plane_stress(
        &self,
        total_strain: EngineeringStrain,
        committed: &DruckerPragerPointState,
        point_index: usize,
    ) -> KernelResult<DruckerPragerPointResult> {
        let exx = total_strain.0[0];
        let eyy = total_strain.0[1];
        let gxy = total_strain.0[3];

        // Elastic plane-stress initial guess for ε_zz from in-plane strain increment.
        let dexx = exx - committed.total_strain.0[0];
        let deyy = eyy - committed.total_strain.0[1];
        let mut ezz =
            committed.total_strain.0[2] - (self.nu / (1.0 - self.nu)) * (dexx + deyy);

        let scale = 1.0_f64
            .max(self.cohesion)
            .max(self.e * (exx.abs() + eyy.abs() + gxy.abs() + 1e-6));
        let tol = 1e-13 * scale;

        const MAX_ITERS: usize = 40;
        let mut last_res = f64::INFINITY;

        for _iter in 0..MAX_ITERS {
            let eps_3d = EngineeringStrain([exx, eyy, ezz, gxy, 0.0, 0.0]);
            let r3d = self.return_map_3d(eps_3d, committed);
            let s_zz = r3d.stress.0[2];
            last_res = s_zz.abs();

            if last_res <= tol {
                let c22 = r3d.tangent[6 * 2 + 2];
                if !c22.is_finite() || c22.abs() <= 1e-14 * self.e {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::ReturnMappingDiverged,
                        format!(
                            "Singular PlaneStress tangent C_22 ({c22}) at point {point_index}"
                        ),
                    )
                    .with_context_usize("point_index", point_index)
                    .with_context_usize("gp_id", point_index)
                    .with_context_f64("c22", c22));
                }

                // Exact static condensation: C_ps[i, j] = C_3d[i, j] - C_3d[i, 2] * C_3d[2, j] / C_3d[2, 2]
                let mut d_ps = [0.0; 36];
                for &i in &[0usize, 1, 3] {
                    let ci2 = r3d.tangent[6 * i + 2];
                    for &j in &[0usize, 1, 3] {
                        let c2j = r3d.tangent[6 * 2 + j];
                        d_ps[6 * i + j] = r3d.tangent[6 * i + j] - (ci2 * c2j) / c22;
                    }
                }

                let mut stress_out = r3d.stress;
                stress_out.0[2] = 0.0;
                stress_out.0[4] = 0.0;
                stress_out.0[5] = 0.0;
                let mut state_out = r3d.trial_state;
                state_out.stress = stress_out;
                return Ok(DruckerPragerPointResult {
                    stress: stress_out,
                    tangent: d_ps,
                    trial_state: state_out,
                    branch: r3d.branch,
                    delta_gamma: r3d.delta_gamma,
                });
            }

            let ds_dezz = r3d.tangent[6 * 2 + 2];
            if !ds_dezz.is_finite() || ds_dezz.abs() <= 1e-14 * self.e {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::ReturnMappingDiverged,
                    format!(
                        "PlaneStress return mapping encountered singular d(sigma_zz)/d(eps_zz) ({ds_dezz}) at point {point_index}"
                    ),
                )
                .with_context_usize("point_index", point_index)
                .with_context_usize("gp_id", point_index)
                .with_context_f64("residual", s_zz));
            }

            let step = -s_zz / ds_dezz;
            // Damped backtracking guard across elastic-plastic / cone-apex kinks.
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
                "PlaneStress Drucker-Prager return mapping failed to converge in {MAX_ITERS} iterations at point {point_index} (|sigma_zz| = {last_res})"
            ),
        )
        .with_context_usize("point_index", point_index)
        .with_context_usize("gp_id", point_index)
        .with_context_usize("max_iters", MAX_ITERS)
        .with_context_f64("residual", last_res))
    }
}

/// Deviatoric projection matrix `P_dev` mapping engineering strain Voigt `[xx, yy, zz, γ_xy, γ_yz, γ_zx]`
/// to symmetric deviatoric tensor `[e_xx, e_yy, e_zz, e_xy, e_yz, e_zx]` so `2 G P_dev` is symmetric.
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
            )
            .with_context_f64("thickness", thickness));
        }
    }
    Ok(())
}

impl ConstitutiveModel for DruckerPrager {
    fn id(&self) -> &str {
        DRUCKER_PRAGER_PLUGIN_ID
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
                    "DruckerPrager::evaluate_batch stress length {} != strains length {}",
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
                        "DruckerPrager::evaluate_batch tangent length {} != strains length {}",
                        tangents.len(),
                        n
                    ),
                ));
            }
        }
        let expected_state_len = DRUCKER_PRAGER_NUM_STATE_VARS * n;
        if let Some(committed) = input.committed_state {
            if committed.len() != expected_state_len {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "DruckerPrager committed_state length {} != {} * {} ({})",
                        committed.len(),
                        DRUCKER_PRAGER_NUM_STATE_VARS,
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
                        "DruckerPrager trial_state length {} != {} * {} ({})",
                        trial.len(),
                        DRUCKER_PRAGER_NUM_STATE_VARS,
                        n,
                        expected_state_len
                    ),
                ));
            }
        }

        for idx in 0..n {
            let committed = match input.committed_state {
                Some(buf) => Self::read_soa_point(buf, idx, n),
                None => DruckerPragerPointState::default(),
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

/// Builds the static `PluginDescriptor` for `mat.drucker_prager` with JSON Schema bounds.
pub fn drucker_prager_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        DRUCKER_PRAGER_PLUGIN_ID,
        "material",
        crate::crate_version(),
        "Isotropic linear-hardening Drucker-Prager elastoplastic model (associated/non-associated, smooth cone + apex return)",
    );
    desc.provides = vec![
        "material".to_string(),
        "constitutive_model".to_string(),
        "elastoplastic".to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Drucker-Prager Elastoplastic Parameters",
        "type": "object",
        "required": ["E", "nu", "c", "phi_deg"],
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
            "c": {
                "type": "number",
                "minimum": 0.0,
                "description": "Initial cohesion (c >= 0)"
            },
            "phi_deg": {
                "type": "number",
                "minimum": 0.0,
                "exclusiveMaximum": 90.0,
                "description": "Friction angle in degrees (0 <= phi_deg < 90)"
            },
            "psi_deg": {
                "type": "number",
                "minimum": 0.0,
                "exclusiveMaximum": 90.0,
                "description": "Dilation angle in degrees (0 <= psi_deg <= phi_deg)"
            },
            "H": {
                "type": "number",
                "minimum": 0.0,
                "default": 0.0,
                "description": "Isotropic linear cohesion hardening modulus (H >= 0)"
            }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}
