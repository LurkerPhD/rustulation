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
use continuum::{
    symmetric_eigen_3x3, AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput,
    ConstitutiveModel, DeformationGradient, EngineeringStrain, FiniteStrainConstitutiveModel,
    MaterialStateLayout, Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode};
use continuum::MaterialSpec;
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Primary plugin registry identifier for associative J2 von Mises plasticity.
pub const J2_PLASTIC_PLUGIN_ID: &str = "material.j2_plastic";
/// Accepted legacy alias matching `mat.*` naming.
pub const J2_PLASTIC_PLUGIN_ALIAS: &str = "mat.j2_plastic";

/// Number of SoA history variables stored per material point for small-strain J2 (matches `DruckerPrager`).
pub const J2_PLASTIC_NUM_STATE_VARS: usize = 19;

/// Number of SoA history variables stored per material point for finite-strain multiplicative J2
/// (`F = F^e F^p`, Simo 1992):
/// - `0..6`: `ΔC_p^{-1} = C_p^{-1} - I` in symmetric Voigt order `[xx, yy, zz, xy, yz, zx]`
///   (zero-initialized corresponds directly to undeformed `C_p^{-1} = I`)
/// - `6`:    equivalent plastic strain `kappa >= 0`
pub const FINITE_J2_NUM_STATE_VARS: usize = 7;

const FINITE_STATE_VAR_NAMES: [&str; FINITE_J2_NUM_STATE_VARS] = [
    "d_cp_inv_xx",
    "d_cp_inv_yy",
    "d_cp_inv_zz",
    "d_cp_inv_xy",
    "d_cp_inv_yz",
    "d_cp_inv_zx",
    "kappa",
];

/// Result of principal-space Simo (1992) multiplicative J2 Hencky radial return mapping.
///
/// Shared across both L4 FEM Total Lagrangian NLGEOM and L4 MPM 3D finite-strain plasticity
/// to maintain a single L3 physics authority with exact `det(F^p) = 1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiniteJ2PrincipalReturn {
    /// Updated principal elastic logarithmic (Hencky) strains `eps_e[0..3]`.
    pub eps_e: [f64; 3],
    /// Updated principal Kirchhoff stresses `tau_p[0..3]`.
    pub tau_p: [f64; 3],
    /// Updated equivalent plastic strain `kappa_{n+1}`.
    pub kappa: f64,
    /// Incremental plastic multiplier `Δγ >= 0`.
    pub delta_gamma: f64,
    /// Incremental plastic dissipation `q_{n+1} * Δγ >= 0`.
    pub delta_dissipation: f64,
    /// Exact algorithmic principal-space derivative `∂tau_A / ∂eps_tr_B` (symmetric 3×3).
    pub dtau_deps_tr: [[f64; 3]; 3],
    /// Whether plastic yielding occurred during this increment.
    pub yielded: bool,
}

/// Per-point finite-strain multiplicative J2 history snapshot (`C_p^{-1}` and `kappa`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiniteJ2PointState {
    /// Symmetric plastic inverse right Cauchy-Green tensor `C_p^{-1} = F_p^{-1} F_p^{-T}`
    /// in Voigt order `[xx, yy, zz, xy, yz, zx]`. Identity `[1, 1, 1, 0, 0, 0]` when elastic.
    pub cp_inv: [f64; 6],
    /// Accumulated equivalent plastic strain `kappa >= 0`.
    pub kappa: f64,
}

impl Default for FiniteJ2PointState {
    fn default() -> Self {
        Self {
            cp_inv: [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            kappa: 0.0,
        }
    }
}

/// Result of single-point finite-strain multiplicative J2 evaluation (`F = F^e F^p`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FiniteJ2PointResult {
    /// 2nd Piola-Kirchhoff stress `S = F^{-1} τ F^{-T}`.
    pub pk2: Stress,
    /// Exact symmetric 6×6 Total Lagrangian algorithmic material tangent `D = ∂S / ∂E^eng`.
    pub tangent: [f64; 36],
    /// Updated trial internal state `(C_p^{-1}, kappa)`.
    pub trial_state: FiniteJ2PointState,
    /// Out-of-plane stretch `F_33` (updated under `PlaneStress`, else `F.0[8]`).
    pub f33: f64,
    /// Whether plastic yielding occurred.
    pub yielded: bool,
}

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

impl J2Plastic {
    /// Principal-space Simo (1992) multiplicative J2 Hencky radial return mapping.
    ///
    /// Given principal trial elastic Hencky strains `eps_tr = [ln λ^e_1, ln λ^e_2, ln λ^e_3]`
    /// and committed equivalent plastic strain `kappa_n`, returns the exact updated elastic
    /// Hencky strains (preserving `sum(eps_e) == sum(eps_tr)` so `det(F^p) == 1`), principal
    /// Kirchhoff stresses, plastic dissipation, and exact symmetric 3×3 principal algorithmic
    /// tangent `∂τ_A / ∂ε^e_{B,tr}`.
    #[inline]
    pub fn finite_principal_return(
        &self,
        eps_tr: [f64; 3],
        kappa_n: f64,
    ) -> FiniteJ2PrincipalReturn {
        let mu = self.shear_modulus();
        let lambda = self.lame_lambda();
        let k_bulk = lambda + (2.0 / 3.0) * mu;
        let eps_v = eps_tr[0] + eps_tr[1] + eps_tr[2];
        let mean_e = eps_v / 3.0;
        let dev_tr = [
            eps_tr[0] - mean_e,
            eps_tr[1] - mean_e,
            eps_tr[2] - mean_e,
        ];
        let dev_norm =
            (dev_tr[0] * dev_tr[0] + dev_tr[1] * dev_tr[1] + dev_tr[2] * dev_tr[2]).sqrt();
        let q_tr = 6.0_f64.sqrt() * mu * dev_norm;
        let sy_n = self.sigma_y + self.hardening * kappa_n;
        let f_tr = q_tr - sy_n;

        if f_tr <= 1e-14 * self.sigma_y || q_tr <= 1e-30 {
            let tau_p = [
                2.0 * mu * eps_tr[0] + lambda * eps_v,
                2.0 * mu * eps_tr[1] + lambda * eps_v,
                2.0 * mu * eps_tr[2] + lambda * eps_v,
            ];
            let mut dtau = [[lambda; 3]; 3];
            dtau[0][0] += 2.0 * mu;
            dtau[1][1] += 2.0 * mu;
            dtau[2][2] += 2.0 * mu;
            return FiniteJ2PrincipalReturn {
                eps_e: eps_tr,
                tau_p,
                kappa: kappa_n,
                delta_gamma: 0.0,
                delta_dissipation: 0.0,
                dtau_deps_tr: dtau,
                yielded: false,
            };
        }

        let dgamma = f_tr / (3.0 * mu + self.hardening);
        let theta = (1.0 - (3.0 * mu * dgamma) / q_tr).max(0.0);
        let eps_e = [
            theta * dev_tr[0] + mean_e,
            theta * dev_tr[1] + mean_e,
            theta * dev_tr[2] + mean_e,
        ];
        let kappa = kappa_n + dgamma;
        let q_new = self.sigma_y + self.hardening * kappa;
        let delta_dissipation = q_new * dgamma;
        let tau_p = [
            2.0 * mu * eps_e[0] + lambda * eps_v,
            2.0 * mu * eps_e[1] + lambda * eps_v,
            2.0 * mu * eps_e[2] + lambda * eps_v,
        ];

        // Unit deviatoric direction ν_A = dev_tr_A / ||dev_tr|| (Σ ν_A = 0, Σ ν_A^2 = 1)
        let inv_dn = 1.0 / dev_norm;
        let nu = [dev_tr[0] * inv_dn, dev_tr[1] * inv_dn, dev_tr[2] * inv_dn];
        let coeff_iso = 2.0 * mu * theta;
        let coeff_dir = 2.0 * mu * ((3.0 * mu) / (3.0 * mu + self.hardening) - (1.0 - theta));

        let mut dtau = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { 1.0 } else { 0.0 };
                dtau[a][b] = k_bulk + coeff_iso * (delta - 1.0 / 3.0) - coeff_dir * nu[a] * nu[b];
            }
        }

        FiniteJ2PrincipalReturn {
            eps_e,
            tau_p,
            kappa,
            delta_gamma: dgamma,
            delta_dissipation,
            dtau_deps_tr: dtau,
            yielded: true,
        }
    }

    /// Reads a single point's `FiniteJ2PointState` from the SoA buffer (encoding `ΔC_p^{-1} = C_p^{-1} - I`).
    pub fn read_finite_soa_point(buf: &[f64], point_idx: usize, n_points: usize) -> FiniteJ2PointState {
        FiniteJ2PointState {
            cp_inv: [
                1.0 + buf[point_idx],
                1.0 + buf[n_points + point_idx],
                1.0 + buf[2 * n_points + point_idx],
                buf[3 * n_points + point_idx],
                buf[4 * n_points + point_idx],
                buf[5 * n_points + point_idx],
            ],
            kappa: buf[6 * n_points + point_idx],
        }
    }

    /// Writes a single point's `FiniteJ2PointState` into the SoA buffer.
    pub fn write_finite_soa_point(
        buf: &mut [f64],
        point_idx: usize,
        n_points: usize,
        state: &FiniteJ2PointState,
    ) {
        buf[point_idx] = state.cp_inv[0] - 1.0;
        buf[n_points + point_idx] = state.cp_inv[1] - 1.0;
        buf[2 * n_points + point_idx] = state.cp_inv[2] - 1.0;
        buf[3 * n_points + point_idx] = state.cp_inv[3];
        buf[4 * n_points + point_idx] = state.cp_inv[4];
        buf[5 * n_points + point_idx] = state.cp_inv[5];
        buf[6 * n_points + point_idx] = state.kappa;
    }

    /// Evaluates full 3D finite-strain multiplicative J2 (`F = F^e F^p`) at a single point,
    /// returning PK2 stress `S`, exact algorithmic consistent tangent `D = ∂S / ∂E^eng`, and
    /// updated trial internal state `(C_p^{-1}, kappa)`.
    pub fn evaluate_finite_point_3d(
        &self,
        f: DeformationGradient,
        committed: &FiniteJ2PointState,
    ) -> KernelResult<FiniteJ2PointResult> {
        if f.0.iter().any(|v| !v.is_finite())
            || committed.cp_inv.iter().any(|v| !v.is_finite())
            || !committed.kappa.is_finite()
        {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Non-finite deformation gradient or committed state in finite-strain J2",
            ));
        }
        let j = f.det();
        if !j.is_finite() || j <= 1e-15 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive det(F) = {j:.4e} in finite-strain J2"),
            ));
        }

        // 1. Trial elastic left Cauchy-Green tensor b^e_tr = F * C_{p,n}^{-1} * F^T
        let fm = f.to_matrix();
        let cpi = committed.cp_inv;
        let cp_mat = [
            [cpi[0], cpi[3], cpi[5]],
            [cpi[3], cpi[1], cpi[4]],
            [cpi[5], cpi[4], cpi[2]],
        ];
        let mut f_cp = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                f_cp[i][k] = fm[i][0] * cp_mat[0][k]
                    + fm[i][1] * cp_mat[1][k]
                    + fm[i][2] * cp_mat[2][k];
            }
        }
        let mut be = [[0.0; 3]; 3];
        for i in 0..3 {
            for m in 0..3 {
                be[i][m] = f_cp[i][0] * fm[m][0] + f_cp[i][1] * fm[m][1] + f_cp[i][2] * fm[m][2];
            }
        }
        let be_voigt = [
            be[0][0],
            be[1][1],
            be[2][2],
            0.5 * (be[0][1] + be[1][0]),
            0.5 * (be[1][2] + be[2][1]),
            0.5 * (be[2][0] + be[0][2]),
        ];

        // 2. Spectral decomposition of b^e_tr = Σ x_A (n_A ⊗ n_A)
        let eig = symmetric_eigen_3x3(be_voigt)?;
        let x = eig.values;
        if x[0] <= 1e-18 || x[1] <= 1e-18 || x[2] <= 1e-18 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!(
                    "Non-positive eigenvalue of trial elastic Finger tensor b^e_tr: [{:.3e}, {:.3e}, {:.3e}]",
                    x[0], x[1], x[2]
                ),
            ));
        }
        let eps_tr = [0.5 * x[0].ln(), 0.5 * x[1].ln(), 0.5 * x[2].ln()];

        // 3. Principal-space Simo (1992) radial return mapping
        let ret = self.finite_principal_return(eps_tr, committed.kappa);

        // 4. Pull-back principal directions M_A = F^{-1} n_A
        let f_inv = f.inv()?.to_matrix();
        let mut m_vec = [[0.0; 3]; 3];
        for a in 0..3 {
            let n_a = eig.eigenvector(a);
            for i in 0..3 {
                m_vec[a][i] =
                    f_inv[i][0] * n_a[0] + f_inv[i][1] * n_a[1] + f_inv[i][2] * n_a[2];
            }
        }

        // Voigt symmetric rank-1 basis m_A = voigt(M_A ⊗ M_A)
        let mut m_voigt = [[0.0; 6]; 3];
        for a in 0..3 {
            let v = m_vec[a];
            m_voigt[a] = [
                v[0] * v[0],
                v[1] * v[1],
                v[2] * v[2],
                v[0] * v[1],
                v[1] * v[2],
                v[2] * v[0],
            ];
        }

        // 5. 2nd Piola-Kirchhoff stress S = Σ τ_A (M_A ⊗ M_A)
        let mut s_voigt = [0.0; 6];
        for a in 0..3 {
            let ta = ret.tau_p[a];
            for p in 0..6 {
                s_voigt[p] += ta * m_voigt[a][p];
            }
        }

        // 6. Updated C_{p,n+1}^{-1} = F^{-1} b^e_{n+1} F^{-T} = Σ exp(2 eps_e_A) (M_A ⊗ M_A)
        let cp_inv_new = if !ret.yielded {
            committed.cp_inv
        } else {
            let lam2_e = [
                (2.0 * ret.eps_e[0]).exp(),
                (2.0 * ret.eps_e[1]).exp(),
                (2.0 * ret.eps_e[2]).exp(),
            ];
            let mut cp_new = [0.0; 6];
            for a in 0..3 {
                for p in 0..6 {
                    cp_new[p] += lam2_e[a] * m_voigt[a][p];
                }
            }
            cp_new
        };

        // 7. Exact symmetric Total Lagrangian algorithmic material tangent D = 2 ∂S / ∂C:
        //    D = Σ_{A,B} a_{AB} (m_A ⊗ m_B) + Σ_{A<B} c_{ABAB} (q_{AB} ⊗ q_{AB})
        //    where q_{AB} = voigt(M_A ⊗ M_B + M_B ⊗ M_A).
        let mut d = [0.0; 36];
        for a in 0..3 {
            for b in 0..3 {
                let mut a_ab = ret.dtau_deps_tr[a][b];
                if a == b {
                    a_ab -= 2.0 * ret.tau_p[a];
                }
                for p in 0..6 {
                    let mp = a_ab * m_voigt[a][p];
                    for q in 0..6 {
                        d[6 * p + q] += mp * m_voigt[b][q];
                    }
                }
            }
        }

        const PAIRS: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
        for &(a, b) in &PAIRS {
            let diff = x[a] - x[b];
            let scale = x[a].abs().max(x[b].abs()).max(1.0);
            let c_abab = if diff.abs() > 1e-7 * scale {
                (ret.tau_p[a] * x[b] - ret.tau_p[b] * x[a]) / diff
            } else {
                // Exact L'Hôpital coalescent eigenvalue limit
                0.5 * (ret.dtau_deps_tr[a][a] - ret.dtau_deps_tr[a][b]) - ret.tau_p[a]
            };
            let va = m_vec[a];
            let vb = m_vec[b];
            let q_ab = [
                2.0 * va[0] * vb[0],
                2.0 * va[1] * vb[1],
                2.0 * va[2] * vb[2],
                va[0] * vb[1] + va[1] * vb[0],
                va[1] * vb[2] + va[2] * vb[1],
                va[2] * vb[0] + va[0] * vb[2],
            ];
            for p in 0..6 {
                let qp = c_abab * q_ab[p];
                for q in 0..6 {
                    d[6 * p + q] += qp * q_ab[q];
                }
            }
        }

        // Enforce exact bitwise symmetry
        for p in 0..6 {
            for q in (p + 1)..6 {
                let avg = 0.5 * (d[6 * p + q] + d[6 * q + p]);
                d[6 * p + q] = avg;
                d[6 * q + p] = avg;
            }
        }

        Ok(FiniteJ2PointResult {
            pk2: Stress(s_voigt),
            tangent: d,
            trial_state: FiniteJ2PointState {
                cp_inv: cp_inv_new,
                kappa: ret.kappa,
            },
            f33: f.0[8],
            yielded: ret.yielded,
        })
    }

    /// Evaluates finite-strain multiplicative J2 under `AnalysisMode::PlaneStress` (`S_33 = 0`)
    /// via nested scalar Newton iteration on `F_33` with exact static condensation of `D`.
    pub fn evaluate_finite_point_plane_stress(
        &self,
        f_in: DeformationGradient,
        committed: &FiniteJ2PointState,
    ) -> KernelResult<FiniteJ2PointResult> {
        let j2d = f_in.0[0] * f_in.0[4] - f_in.0[1] * f_in.0[3];
        if !j2d.is_finite() || j2d <= 1e-12 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive in-plane Jacobian J_2D = {j2d:.4e} in PlaneStress finite J2"),
            ));
        }
        // Initial guess from isochoric thickness ratio (or elastic estimate)
        let mut f33 = (1.0 / j2d.max(0.1)).clamp(0.1, 10.0);
        let tol = 1e-12 * self.e;
        let mut last_res = None;

        for _ in 0..40 {
            let mut f_trial = f_in;
            f_trial.0[8] = f33;
            let res = self.evaluate_finite_point_3d(f_trial, committed)?;
            let s33 = res.pk2.0[2];
            last_res = Some(res);
            if s33.abs() <= tol {
                // Exact static condensation of D for S_33 = 0:
                // D_cond[p][q] = D[p][q] - D[p][2] * D[2][q] / D[2][2]
                let d22 = res.tangent[14];
                if d22.abs() <= 1e-30 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::ReturnMappingDiverged,
                        "Singular D_3333 in PlaneStress finite-strain J2 condensation",
                    ));
                }
                let mut d_cond = res.tangent;
                for p in 0..6 {
                    for q in 0..6 {
                        if p == 2 || q == 2 {
                            d_cond[6 * p + q] = 0.0;
                        } else {
                            d_cond[6 * p + q] -= res.tangent[6 * p + 2] * res.tangent[12 + q] / d22;
                        }
                    }
                }
                let mut pk2 = res.pk2;
                pk2.0[2] = 0.0;
                return Ok(FiniteJ2PointResult {
                    pk2,
                    tangent: d_cond,
                    trial_state: res.trial_state,
                    f33,
                    yielded: res.yielded,
                });
            }
            // ∂S_33 / ∂F_33 = (∂S_33 / ∂E_33) * (∂E_33 / ∂F_33) = D_3333 * F_33
            let d22 = res.tangent[14];
            let ds_df33 = d22 * f33;
            if !ds_df33.is_finite() || ds_df33.abs() <= 1e-30 {
                break;
            }
            let step = (s33 / ds_df33).clamp(-0.5 * f33, 0.5 * f33);
            f33 = (f33 - step).max(1e-4);
        }

        let _ = last_res;
        Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::ReturnMappingDiverged,
            "PlaneStress finite-strain J2 scalar Newton for F_33 failed to converge",
        ))
    }
}

impl FiniteStrainConstitutiveModel for J2Plastic {
    fn id(&self) -> &str {
        J2_PLASTIC_PLUGIN_ID
    }

    fn finite_state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout {
            var_names: FINITE_STATE_VAR_NAMES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        }
    }

    fn evaluate_finite_batch(
        &self,
        f_batch: &[DeformationGradient],
        mode: AnalysisMode,
    ) -> KernelResult<(Vec<Stress>, Vec<[f64; 36]>)> {
        self.evaluate_finite_batch_stateful(f_batch, mode, None, None)
    }

    fn evaluate_finite_batch_stateful(
        &self,
        f_batch: &[DeformationGradient],
        mode: AnalysisMode,
        committed_state: Option<&[f64]>,
        mut trial_state: Option<&mut [f64]>,
    ) -> KernelResult<(Vec<Stress>, Vec<[f64; 36]>)> {
        validate_mode(mode)?;
        let n = f_batch.len();
        let expected_len = FINITE_J2_NUM_STATE_VARS * n;
        if let Some(c) = committed_state {
            if c.len() != expected_len {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "Finite-strain J2 committed_state length {} != {} * {} ({})",
                        c.len(),
                        FINITE_J2_NUM_STATE_VARS,
                        n,
                        expected_len
                    ),
                ));
            }
        }
        if let Some(t) = trial_state.as_deref() {
            if t.len() != expected_len {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "Finite-strain J2 trial_state length {} != {} * {} ({})",
                        t.len(),
                        FINITE_J2_NUM_STATE_VARS,
                        n,
                        expected_len
                    ),
                ));
            }
        }

        let mut pk2s = Vec::with_capacity(n);
        let mut ds = Vec::with_capacity(n);
        for idx in 0..n {
            let committed = match committed_state {
                Some(buf) => Self::read_finite_soa_point(buf, idx, n),
                None => FiniteJ2PointState::default(),
            };
            let res = match mode {
                AnalysisMode::PlaneStress { .. } => {
                    self.evaluate_finite_point_plane_stress(f_batch[idx], &committed)?
                }
                AnalysisMode::PlaneStrain | AnalysisMode::Solid3D => {
                    self.evaluate_finite_point_3d(f_batch[idx], &committed)?
                }
            };
            pk2s.push(res.pk2);
            ds.push(res.tangent);
            if let Some(t_buf) = trial_state.as_deref_mut() {
                Self::write_finite_soa_point(t_buf, idx, n, &res.trial_state);
            }
        }
        Ok((pk2s, ds))
    }

    fn plane_stress_f33(&self, f: DeformationGradient) -> KernelResult<f64> {
        let res = self.evaluate_finite_point_plane_stress(f, &FiniteJ2PointState::default())?;
        Ok(res.f33)
    }

    fn plane_stress_f33_stateful(
        &self,
        f: DeformationGradient,
        committed_pt_state: Option<&[f64]>,
    ) -> KernelResult<f64> {
        let committed = match committed_pt_state {
            Some(s) if s.len() == FINITE_J2_NUM_STATE_VARS => FiniteJ2PointState {
                cp_inv: [
                    1.0 + s[0],
                    1.0 + s[1],
                    1.0 + s[2],
                    s[3],
                    s[4],
                    s[5],
                ],
                kappa: s[6],
            },
            _ => FiniteJ2PointState::default(),
        };
        let res = self.evaluate_finite_point_plane_stress(f, &committed)?;
        Ok(res.f33)
    }
}

/// Builds the static `PluginDescriptor` for `material.j2_plastic` with JSON Schema bounds.
pub fn j2_plastic_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        J2_PLASTIC_PLUGIN_ID,
        "material",
        crate::crate_version(),
        "Associative von Mises (J2) elastoplastic model with radial return mapping, finite-strain multiplicative F = F^e F^p (Simo 1992), and linear isotropic hardening",
    );
    desc.provides = vec![
        "material".to_string(),
        "constitutive_model".to_string(),
        "elastoplastic".to_string(),
        "material.finite_strain".to_string(),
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

#[cfg(test)]
mod finite_strain_tests {
    use super::*;

    fn det_sym_voigt(v: [f64; 6]) -> f64 {
        v[0] * (v[1] * v[2] - v[4] * v[4])
            - v[3] * (v[3] * v[2] - v[4] * v[5])
            + v[5] * (v[3] * v[4] - v[1] * v[5])
    }

    /// Central finite difference of `S(F)` with respect to `E^eng = 1/2 (C - I)` via right polar
    /// stretch perturbation `F_pert = F * (I + dE)` (exact to O(h^2) for symmetric `dE`).
    fn fd_material_tangent(
        model: &J2Plastic,
        f: DeformationGradient,
        committed: &FiniteJ2PointState,
        mode: AnalysisMode,
    ) -> [f64; 36] {
        // Compute F_p = F * U_eps where U_eps^T U_eps = I + 2 dE_sym (via matrix sqrt or directly
        // solving C_pert = C + dC -> F_pert = F * C^{-1/2} * C_pert^{1/2} = F * (I + 0.5 C^{-1} dC - ...)).
        // Even simpler and exact to O(h^2): perturb F along 6 independent symmetric spatial/material
        // directions using F_pert(h) = F * (I + h * A_k), where dE_sym = 0.5*(C A_k + A_k^T C).
        // Choose A_k = C^{-1} * M_k where M_k is the k-th symmetric basis tensor so:
        //   C_pert(h) = (I + h M_k C^{-1}) C (I + h C^{-1} M_k) = C + 2 h M_k + h^2 M_k C^{-1} M_k
        //   => E_pert(h) - E_pert(-h) = 2 h M_k  EXACTLY (odd powers vanish, O(h^2) exact)!
        let c = f.right_cauchy_green();
        let c_mat = DeformationGradient::from_rows([
            [c[0], c[3], c[5]],
            [c[3], c[1], c[4]],
            [c[5], c[4], c[2]],
        ]);
        let c_inv = c_mat.inv().unwrap();
        let h = 1e-6;
        let eval_s = |fp: DeformationGradient| -> [f64; 6] {
            match mode {
                AnalysisMode::PlaneStress { .. } => model
                    .evaluate_finite_point_plane_stress(fp, committed)
                    .unwrap()
                    .pk2
                    .0,
                _ => model.evaluate_finite_point_3d(fp, committed).unwrap().pk2.0,
            }
        };

        // Engineering strain basis M_q so δE^eng_q = 1:
        // q=0,1,2: diag(1), q=3,4,5: off-diag 0.5 (since γ_ij = 2 E_ij)
        let basis_m: [[[f64; 3]; 3]; 6] = [
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.5, 0.0]],
            [[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        ];

        let mut d_fd = [0.0; 36];
        for q in 0..6 {
            if matches!(mode, AnalysisMode::PlaneStress { .. }) && (q == 2 || q == 4 || q == 5) {
                continue;
            }
            let mq = DeformationGradient::from_rows(basis_m[q]);
            let a = c_inv.mul(&mq);
            let mut ip = DeformationGradient::IDENTITY;
            let mut im = DeformationGradient::IDENTITY;
            for idx in 0..9 {
                ip.0[idx] += h * a.0[idx];
                im.0[idx] -= h * a.0[idx];
            }
            let sp = eval_s(f.mul(&ip));
            let sm = eval_s(f.mul(&im));
            for p in 0..6 {
                d_fd[6 * p + q] = (sp[p] - sm[p]) / (2.0 * h);
            }
        }
        d_fd
    }

    #[test]
    fn finite_j2_consistent_tangent_matches_fd_elastic_plastic_and_preyielded() {
        let j2 = J2Plastic::try_new(210e9, 0.3, 250e6, 5e9).unwrap();

        // 1. Elastic coalescent (isotropic) + distorted 3D F
        let f_iso = DeformationGradient::from_rows([[1.0005, 0.0, 0.0], [0.0, 1.0005, 0.0], [0.0, 0.0, 1.0005]]);
        let res_iso = j2.evaluate_finite_point_3d(f_iso, &FiniteJ2PointState::default()).unwrap();
        assert!(!res_iso.yielded);
        let fd_iso = fd_material_tangent(&j2, f_iso, &FiniteJ2PointState::default(), AnalysisMode::Solid3D);
        let err_iso = rel_err_36(&res_iso.tangent, &fd_iso);
        assert!(err_iso < 1e-6, "coalescent elastic tangent FD error = {err_iso:.3e}");

        // 2. Large-strain 3D plastic yielding from virgin state (with 3D rotation & shear!)
        let f1 = DeformationGradient::from_rows([
            [1.18, 0.09, -0.04],
            [-0.06, 0.94, 0.07],
            [0.05, -0.03, 0.92],
        ]);
        let res1 = j2.evaluate_finite_point_3d(f1, &FiniteJ2PointState::default()).unwrap();
        assert!(res1.yielded);
        assert!(res1.trial_state.kappa > 0.05);
        // Exact plastic incompressibility: det(C_p^{-1}) == 1.0
        let det_cp1 = det_sym_voigt(res1.trial_state.cp_inv);
        assert!(
            (det_cp1 - 1.0).abs() < 1e-12,
            "det(C_p^-1) = {det_cp1:.15} (expected 1.0)"
        );
        let fd1 = fd_material_tangent(&j2, f1, &FiniteJ2PointState::default(), AnalysisMode::Solid3D);
        let err1 = rel_err_36(&res1.tangent, &fd1);
        assert!(err1 < 1e-6, "virgin plastic 3D tangent FD error = {err1:.3e}");

        // 3. Second large plastic step from non-trivial committed plastic history (C_p^{-1} != I)!
        let committed2 = res1.trial_state;
        let f2 = DeformationGradient::from_rows([
            [1.32, 0.16, -0.07],
            [-0.11, 0.87, 0.12],
            [0.08, -0.09, 0.88],
        ]);
        let res2 = j2.evaluate_finite_point_3d(f2, &committed2).unwrap();
        assert!(res2.yielded);
        assert!(res2.trial_state.kappa > committed2.kappa);
        let det_cp2 = det_sym_voigt(res2.trial_state.cp_inv);
        assert!(
            (det_cp2 - 1.0).abs() < 1e-12,
            "step2 det(C_p^-1) = {det_cp2:.15} (expected 1.0)"
        );
        let fd2 = fd_material_tangent(&j2, f2, &committed2, AnalysisMode::Solid3D);
        let err2 = rel_err_36(&res2.tangent, &fd2);
        assert!(err2 < 1e-6, "pre-yielded plastic 3D tangent FD error = {err2:.3e}");

        // 4. Frame objectivity: Q * F2 produces identical PK2 stress S and material tangent D!
        let ang = 0.73_f64;
        let q = DeformationGradient::from_rows([
            [ang.cos(), -ang.sin(), 0.0],
            [ang.sin(), ang.cos(), 0.0],
            [0.0, 0.0, 1.0],
        ]);
        let res_rot = j2.evaluate_finite_point_3d(q.mul(&f2), &committed2).unwrap();
        let s_err: f64 = res2.pk2.0.iter().zip(res_rot.pk2.0.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let s_scale: f64 = res2.pk2.0.iter().map(|a| a.abs()).fold(1.0, f64::max);
        assert!(
            s_err / s_scale < 1e-12,
            "frame objectivity violated on PK2 stress: rel={:.3e} (abs={s_err:.3e})",
            s_err / s_scale
        );
        assert!(rel_err_36(&res2.tangent, &res_rot.tangent) < 1e-11);

        // 5. 2D PlaneStress finite-strain plastic yielding + condensed tangent FD check
        let f_ps = DeformationGradient::from_rows([
            [1.15, 0.06, 0.0],
            [-0.04, 0.96, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        let mode_ps = AnalysisMode::PlaneStress { thickness: 1.0 };
        let res_ps = j2.evaluate_finite_point_plane_stress(f_ps, &FiniteJ2PointState::default()).unwrap();
        assert!(res_ps.yielded);
        assert!(res_ps.pk2.0[2].abs() < 1e-8);
        let fd_ps = fd_material_tangent(&j2, f_ps, &FiniteJ2PointState::default(), mode_ps);
        let mut diff_ps = 0.0;
        let mut norm_ps = 0.0;
        for p in [0, 1, 3] {
            for q_idx in [0, 1, 3] {
                let da = res_ps.tangent[6 * p + q_idx];
                let df = fd_ps[6 * p + q_idx];
                diff_ps += (da - df).powi(2);
                norm_ps += df * df;
            }
        }
        let err_ps = diff_ps.sqrt() / norm_ps.sqrt().max(1.0);
        assert!(err_ps < 1e-5, "PlaneStress finite J2 tangent FD error = {err_ps:.3e}");
    }

    fn rel_err_36(a: &[f64; 36], b: &[f64; 36]) -> f64 {
        let diff = a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
        let norm = b.iter().map(|y| y * y).sum::<f64>().sqrt().max(1.0);
        diff / norm
    }
}
