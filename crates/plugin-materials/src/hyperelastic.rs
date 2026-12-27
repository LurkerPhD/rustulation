//! Finite-strain hyperelastic & large-deformation constitutive models (`Wave 13`):
//! - [`SaintVenantKirchhoff`] (`material.svk`): $\mathbf{S} = \mathbb{C}_{\text{iso}} : \mathbf{E}$
//!   (exact large-rotation / moderate-strain isotropic elastic model matching NASTRAN
//!   `PARAM,LGDISP,1` and Abaqus `*STEP, NLGEOM` + `*ELASTIC`).
//! - [`NeoHookean`] (`material.neo_hookean`): compressible Neo-Hookean hyperelasticity
//!   $\Psi(\mathbf{F}) = \frac{\mu}{2}(I_1 - 3) - \mu \ln J + \frac{\lambda}{2}(\ln J)^2$
//!   with exact 2nd Piola-Kirchhoff stress $\mathbf{S} = \mu(\mathbf{I} - \mathbf{C}^{-1}) + \lambda \ln J \, \mathbf{C}^{-1}$
//!   and exact closed-form 4th-order consistent tangent $\mathbb{D} = 2\,\partial \mathbf{S}/\partial \mathbf{C}$
//!   across `Solid3D`, `PlaneStrain`, and exact Newton-condensed `PlaneStress` ($S_{33} = 0$).

use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::plugin::{CommSideEffect, PluginDescriptor, PluginLifecycle, ThreadSafety};
use kernel::telemetry::KernelResult;
use kits::continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    DeformationGradient, FiniteStrainConstitutiveModel, MaterialStateLayout, Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode};
use kits::variational::MaterialSpec;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::elastic::ELASTIC_PLUGIN_ID;

const DOMAIN_MATERIALS: &str = "plugin.materials";

/// Canonical plugin identifier for Saint Venant-Kirchhoff finite-strain elasticity.
pub const SVK_PLUGIN_ID: &str = "material.svk";
/// Short plugin alias for Saint Venant-Kirchhoff.
pub const SVK_PLUGIN_ALIAS: &str = "mat.svk";

/// Canonical plugin identifier for compressible Neo-Hookean hyperelasticity.
pub const NEO_HOOKEAN_PLUGIN_ID: &str = "material.neo_hookean";
/// Short plugin alias for compressible Neo-Hookean hyperelasticity.
pub const NEO_HOOKEAN_PLUGIN_ALIAS: &str = "mat.neo_hookean";

const VOIGT_PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)];

// ============================================================================
// SaintVenantKirchhoff (`material.svk`)
// ============================================================================

/// Isotropic Saint Venant-Kirchhoff finite-strain elastic model:
/// $\mathbf{S} = \lambda \operatorname{tr}(\mathbf{E})\mathbf{I} + 2\mu \mathbf{E}$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SaintVenantKirchhoff {
    e: f64,
    nu: f64,
    lambda: f64,
    mu: f64,
}

impl SaintVenantKirchhoff {
    pub fn try_new(e: f64, nu: f64) -> KernelResult<Self> {
        if !e.is_finite() || !nu.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "SaintVenantKirchhoff parameters E and nu must be finite",
            ));
        }
        if e <= 0.0 || nu <= -1.0 || nu >= 0.5 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Invalid SaintVenantKirchhoff parameters: E={e}, nu={nu} (require E>0, -1<nu<0.5)"),
            ));
        }
        let mu = e / (2.0 * (1.0 + nu));
        let lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        Ok(Self { e, nu, lambda, mu })
    }

    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let e = params
            .get("E")
            .or_else(|| params.get("e"))
            .copied()
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("Missing required parameter 'E' for {SVK_PLUGIN_ID}"),
                )
            })?;
        let nu = params
            .get("nu")
            .or_else(|| params.get("NU"))
            .copied()
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("Missing required parameter 'nu' for {SVK_PLUGIN_ID}"),
                )
            })?;
        Self::try_new(e, nu)
    }

    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        match spec.model_plugin_id.as_str() {
            SVK_PLUGIN_ID | SVK_PLUGIN_ALIAS | ELASTIC_PLUGIN_ID | "material.elastic" => {
                Self::from_params(&spec.params)
            }
            other => Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("MaterialSpec '{}' targets '{other}', expected '{SVK_PLUGIN_ID}'", spec.name),
            )),
        }
    }

    pub fn youngs_modulus(&self) -> f64 {
        self.e
    }

    pub fn poissons_ratio(&self) -> f64 {
        self.nu
    }

    pub fn lame_lambda(&self) -> f64 {
        self.lambda
    }

    pub fn shear_modulus(&self) -> f64 {
        self.mu
    }

    /// Exact 6×6 material tangent `D = ∂S/∂E^eng` for `mode`.
    pub fn tangent_matrix(&self, mode: AnalysisMode) -> KernelResult<[f64; 36]> {
        let mut d = [0.0; 36];
        match mode {
            AnalysisMode::PlaneStress { thickness } => {
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Invalid PlaneStress thickness {thickness}"),
                    ));
                }
                let c = self.e / (1.0 - self.nu * self.nu);
                d[0] = c;
                d[1] = c * self.nu;
                d[6] = c * self.nu;
                d[7] = c;
                d[21] = self.mu;
            }
            AnalysisMode::PlaneStrain => {
                let c11 = self.lambda + 2.0 * self.mu;
                d[0] = c11;
                d[1] = self.lambda;
                d[6] = self.lambda;
                d[7] = c11;
                d[12] = self.lambda;
                d[13] = self.lambda;
                d[21] = self.mu;
            }
            AnalysisMode::Solid3D => {
                let c11 = self.lambda + 2.0 * self.mu;
                d[0] = c11;
                d[1] = self.lambda;
                d[2] = self.lambda;
                d[6] = self.lambda;
                d[7] = c11;
                d[8] = self.lambda;
                d[12] = self.lambda;
                d[13] = self.lambda;
                d[14] = c11;
                d[21] = self.mu;
                d[28] = self.mu;
                d[35] = self.mu;
            }
        }
        Ok(d)
    }

    #[inline]
    fn evaluate_pk2_point(&self, f: DeformationGradient, mode: AnalysisMode, d: &[f64; 36]) -> KernelResult<Stress> {
        if f.0.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Non-finite DeformationGradient in SaintVenantKirchhoff",
            ));
        }
        let j = match mode {
            AnalysisMode::Solid3D => f.det(),
            AnalysisMode::PlaneStrain | AnalysisMode::PlaneStress { .. } => {
                f.0[0] * f.0[4] - f.0[1] * f.0[3]
            }
        };
        if !j.is_finite() || j <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive deformation Jacobian J = {j} in SaintVenantKirchhoff"),
            ));
        }
        let f_eff = match mode {
            AnalysisMode::Solid3D => f,
            AnalysisMode::PlaneStrain | AnalysisMode::PlaneStress { .. } => DeformationGradient([
                f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, 1.0,
            ]),
        };
        let e_eng = f_eff.green_lagrange_strain();
        let mut s = [0.0; 6];
        for r in 0..6 {
            let mut sum = 0.0;
            for c in 0..6 {
                sum += d[6 * r + c] * e_eng.0[c];
            }
            s[r] = sum;
        }
        Ok(Stress(s))
    }
}

impl FiniteStrainConstitutiveModel for SaintVenantKirchhoff {
    fn id(&self) -> &str {
        SVK_PLUGIN_ID
    }

    fn evaluate_finite_batch(
        &self,
        f_batch: &[DeformationGradient],
        mode: AnalysisMode,
    ) -> KernelResult<(Vec<Stress>, Vec<[f64; 36]>)> {
        let d = self.tangent_matrix(mode)?;
        let mut stresses = Vec::with_capacity(f_batch.len());
        let tangents = vec![d; f_batch.len()];
        for &f in f_batch {
            stresses.push(self.evaluate_pk2_point(f, mode, &d)?);
        }
        Ok((stresses, tangents))
    }

    fn plane_stress_f33(&self, f: DeformationGradient) -> KernelResult<f64> {
        let f2d = DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, 1.0]);
        let e = f2d.green_lagrange_strain();
        let e33 = -(self.nu / (1.0 - self.nu)) * (e.0[0] + e.0[1]);
        let c33 = 1.0 + 2.0 * e33;
        if !c33.is_finite() || c33 <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("SaintVenantKirchhoff PlaneStress C_33 = {c33} <= 0"),
            ));
        }
        Ok(c33.sqrt())
    }
}

impl ConstitutiveModel for SaintVenantKirchhoff {
    fn id(&self) -> &str {
        SVK_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout::stateless()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        if output.stresses.len() != input.strains.len() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "{SVK_PLUGIN_ID} stresses len {} != strains len {}",
                    output.stresses.len(),
                    input.strains.len()
                ),
            ));
        }
        let d = self.tangent_matrix(input.mode)?;
        for (i, eps) in input.strains.iter().enumerate() {
            if eps.0.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite strain at batch point {i}"),
                ));
            }
            let mut sig = [0.0; 6];
            for r in 0..6 {
                let mut sum = 0.0;
                for c in 0..6 {
                    sum += d[6 * r + c] * eps.0[c];
                }
                sig[r] = sum;
            }
            output.stresses[i] = Stress(sig);
        }
        if let Some(tangents) = output.tangents.as_deref_mut() {
            if tangents.len() != input.strains.len() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "{SVK_PLUGIN_ID} tangents len {} != strains len {}",
                        tangents.len(),
                        input.strains.len()
                    ),
                ));
            }
            for t in tangents.iter_mut() {
                *t = d;
            }
        }
        Ok(())
    }
}

// ============================================================================
// NeoHookean (`material.neo_hookean`)
// ============================================================================

/// Compressible Neo-Hookean hyperelastic material:
/// $$\Psi(\mathbf{F}) = \frac{\mu}{2}(I_1 - 3) - \mu \ln J + \frac{\lambda}{2}(\ln J)^2$$
/// with exact 2nd Piola-Kirchhoff stress:
/// $$\mathbf{S} = \mu(\mathbf{I} - \mathbf{C}^{-1}) + \lambda \ln J \, \mathbf{C}^{-1}$$
/// and exact symmetric 4th-order consistent material tangent:
/// $$\mathbb{D}_{IJKL} = \lambda (C^{-1})_{IJ}(C^{-1})_{KL}
///   + (\mu - \lambda \ln J)\left[(C^{-1})_{IK}(C^{-1})_{JL} + (C^{-1})_{IL}(C^{-1})_{JK}\right]$$
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NeoHookean {
    mu: f64,
    lambda: f64,
}

impl NeoHookean {
    /// Constructs a validated compressible Neo-Hookean model from Lamé constants `(mu, lambda)`.
    pub fn try_new(mu: f64, lambda: f64) -> KernelResult<Self> {
        if !mu.is_finite() || !lambda.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "NeoHookean parameters mu and lambda must be finite",
            ));
        }
        let bulk = lambda + (2.0 / 3.0) * mu;
        if mu <= 0.0 || bulk <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "Invalid NeoHookean parameters: mu={mu}, lambda={lambda} (require mu>0 and K=lambda+2/3*mu>0)"
                ),
            ));
        }
        Ok(Self { mu, lambda })
    }

    /// Constructs from small-strain Young's modulus `E` and Poisson's ratio `nu`.
    pub fn from_young_poisson(e: f64, nu: f64) -> KernelResult<Self> {
        if !e.is_finite() || !nu.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "NeoHookean parameters E and nu must be finite",
            ));
        }
        if e <= 0.0 || nu <= -1.0 || nu >= 0.5 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Invalid NeoHookean (E={e}, nu={nu}): require E>0, -1<nu<0.5"),
            ));
        }
        let mu = e / (2.0 * (1.0 + nu));
        let lambda = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        Self::try_new(mu, lambda)
    }

    /// Constructs from Abaqus/CalculiX `*HYPERELASTIC, NEO HOOKE` constants `(C10, D1)`:
    /// `mu = 2 * C10`, `K = 2 / D1`, `lambda = K - (2/3) * mu`.
    pub fn from_abaqus_c10_d1(c10: f64, d1: f64) -> KernelResult<Self> {
        if !c10.is_finite() || !d1.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "NeoHookean parameters C10 and D1 must be finite",
            ));
        }
        if c10 <= 0.0 || d1 <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Invalid NeoHookean (C10={c10}, D1={d1}): require C10>0 and D1>0"),
            ));
        }
        let mu = 2.0 * c10;
        let bulk = 2.0 / d1;
        let lambda = bulk - (2.0 / 3.0) * mu;
        Self::try_new(mu, lambda)
    }

    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        if let (Some(&mu), Some(&lambda)) = (
            params.get("mu").or_else(|| params.get("MU")),
            params.get("lambda").or_else(|| params.get("LAMBDA")),
        ) {
            return Self::try_new(mu, lambda);
        }
        if let (Some(&c10), Some(&d1)) = (
            params.get("C10").or_else(|| params.get("c10")),
            params.get("D1").or_else(|| params.get("d1")),
        ) {
            return Self::from_abaqus_c10_d1(c10, d1);
        }
        if let (Some(&e), Some(&nu)) = (
            params.get("E").or_else(|| params.get("e")),
            params.get("nu").or_else(|| params.get("NU")),
        ) {
            return Self::from_young_poisson(e, nu);
        }
        Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::InvalidMaterialParams,
            format!(
                "{NEO_HOOKEAN_PLUGIN_ID} requires (mu, lambda), (C10, D1), or (E, nu) parameters"
            ),
        ))
    }

    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        match spec.model_plugin_id.as_str() {
            NEO_HOOKEAN_PLUGIN_ID | NEO_HOOKEAN_PLUGIN_ALIAS => Self::from_params(&spec.params),
            other => Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets '{other}', expected '{NEO_HOOKEAN_PLUGIN_ID}'",
                    spec.name
                ),
            )),
        }
    }

    pub fn shear_modulus(&self) -> f64 {
        self.mu
    }

    pub fn lame_lambda(&self) -> f64 {
        self.lambda
    }

    pub fn bulk_modulus(&self) -> f64 {
        self.lambda + (2.0 / 3.0) * self.mu
    }

    /// Small-strain linearized Young's modulus `E = mu * (3*lambda + 2*mu) / (lambda + mu)`.
    pub fn youngs_modulus(&self) -> f64 {
        self.mu * (3.0 * self.lambda + 2.0 * self.mu) / (self.lambda + self.mu)
    }

    /// Small-strain linearized Poisson's ratio `nu = lambda / (2*(lambda + mu))`.
    pub fn poissons_ratio(&self) -> f64 {
        self.lambda / (2.0 * (self.lambda + self.mu))
    }

    /// Evaluates strain energy density $\Psi(\mathbf{F})$.
    pub fn strain_energy(&self, f: DeformationGradient) -> KernelResult<f64> {
        let j = f.det();
        if !j.is_finite() || j <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive Jacobian J={j} in NeoHookean::strain_energy"),
            ));
        }
        let c = f.right_cauchy_green();
        let i1 = c[0] + c[1] + c[2];
        let ln_j = j.ln();
        Ok(0.5 * self.mu * (i1 - 3.0) - self.mu * ln_j + 0.5 * self.lambda * ln_j * ln_j)
    }

    /// Solves `S_33(C_33) = 0` for the out-of-plane Cauchy-Green component `C_33 = F_33^2 > 0`
    /// given in-plane Jacobian `j2d = det(F_2D) > 0`:
    /// `g(x) = mu * (exp(x) - 1) + 0.5 * lambda * x + lambda * ln(j2d) = 0`, where `x = ln(C_33)`.
    fn solve_plane_stress_c33(&self, j2d: f64) -> KernelResult<f64> {
        if !j2d.is_finite() || j2d <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive 2D Jacobian J_2D={j2d} in NeoHookean PlaneStress"),
            ));
        }
        let ln_j2d = j2d.ln();
        let scale = self.mu.max(self.lambda.abs()).max(1.0);
        let tol = 1e-14 * scale;

        // Initial guess from small-strain / incompressibility approximation: x = ln(C_33).
        let mut x = if self.lambda.abs() > 0.0 {
            (-self.lambda * ln_j2d / (self.mu + 0.5 * self.lambda)).clamp(-8.0, 8.0)
        } else {
            0.0
        };

        for _ in 0..40 {
            let ex = x.exp();
            let g = self.mu * (ex - 1.0) + 0.5 * self.lambda * x + self.lambda * ln_j2d;
            if g.abs() <= tol {
                return Ok(ex);
            }
            let gp = self.mu * ex + 0.5 * self.lambda;
            if !gp.is_finite() || gp.abs() <= 1e-30 {
                break;
            }
            let step = (g / gp).clamp(-2.0, 2.0);
            x -= step;
            if step.abs() <= 1e-15 * (1.0 + x.abs()) {
                return Ok(x.exp());
            }
        }

        // Safeguarded bisection fallback if Newton did not converge (e.g. extreme negative lambda).
        let f_eval = |xv: f64| self.mu * (xv.exp() - 1.0) + 0.5 * self.lambda * xv + self.lambda * ln_j2d;
        let mut lo = -20.0;
        let mut hi = 20.0;
        let mut flo = f_eval(lo);
        let fhi = f_eval(hi);
        if flo * fhi > 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("NeoHookean PlaneStress root bracket failed for J_2D={j2d}"),
            ));
        }
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            let fmid = f_eval(mid);
            if fmid.abs() <= tol || (hi - lo) <= 1e-15 {
                return Ok(mid.exp());
            }
            if flo * fmid <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
                flo = fmid;
            }
        }
        Ok((0.5 * (lo + hi)).exp())
    }

    /// Evaluates full 3D `(S, D_6x6)` from a 3D deformation gradient `F` with `det(F) > 0`.
    fn evaluate_3d_point(&self, f: DeformationGradient) -> KernelResult<(Stress, [f64; 36])> {
        if f.0.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Non-finite DeformationGradient in NeoHookean",
            ));
        }
        let j = f.det();
        if !j.is_finite() || j <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive Jacobian det(F) = {j} in NeoHookean"),
            ));
        }
        let c_mat = f.right_cauchy_green_matrix();
        let c_inv = invert_sym_3x3(&c_mat).ok_or_else(|| {
            domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Singular right Cauchy-Green tensor C in NeoHookean (J={j})"),
            )
        })?;
        let ln_j = j.ln();
        let alpha = self.lambda * ln_j - self.mu; // coefficient of C^{-1} in S = mu*I + alpha*C^{-1}
        let s = Stress([
            self.mu + alpha * c_inv[0][0],
            self.mu + alpha * c_inv[1][1],
            self.mu + alpha * c_inv[2][2],
            alpha * c_inv[0][1],
            alpha * c_inv[1][2],
            alpha * c_inv[2][0],
        ]);

        // Exact consistent material tangent D = ∂S / ∂E^eng:
        // D_{pq} = lambda * C^{-1}_{IJ} C^{-1}_{KL}
        //        + (mu - lambda ln J) * (C^{-1}_{IK} C^{-1}_{JL} + C^{-1}_{IL} C^{-1}_{JK})
        let beta = self.mu - self.lambda * ln_j;
        let mut d = [0.0; 36];
        for p in 0..6 {
            let (i, j_idx) = VOIGT_PAIRS[p];
            let cinv_ij = c_inv[i][j_idx];
            for q in p..6 {
                let (k, l) = VOIGT_PAIRS[q];
                let val = self.lambda * cinv_ij * c_inv[k][l]
                    + beta * (c_inv[i][k] * c_inv[j_idx][l] + c_inv[i][l] * c_inv[j_idx][k]);
                d[6 * p + q] = val;
                d[6 * q + p] = val;
            }
        }
        Ok((s, d))
    }

    fn evaluate_point(&self, f: DeformationGradient, mode: AnalysisMode) -> KernelResult<(Stress, [f64; 36])> {
        match mode {
            AnalysisMode::Solid3D => self.evaluate_3d_point(f),
            AnalysisMode::PlaneStrain => {
                let f2d = DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, 1.0]);
                let (s, d3) = self.evaluate_3d_point(f2d)?;
                // Plane strain: E_zz = gamma_yz = gamma_zx = 0, retain S_zz and ∂S_i/∂E_j for j in {0,1,3}.
                let mut d_pe = [0.0; 36];
                for &i in &[0usize, 1, 2, 3] {
                    for &j in &[0usize, 1, 3] {
                        d_pe[6 * i + j] = d3[6 * i + j];
                    }
                }
                Ok((s, d_pe))
            }
            AnalysisMode::PlaneStress { thickness } => {
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Invalid PlaneStress thickness {thickness}"),
                    ));
                }
                let j2d = f.0[0] * f.0[4] - f.0[1] * f.0[3];
                let c33 = self.solve_plane_stress_c33(j2d)?;
                let f_eff = DeformationGradient([
                    f.0[0],
                    f.0[1],
                    0.0,
                    f.0[3],
                    f.0[4],
                    0.0,
                    0.0,
                    0.0,
                    c33.sqrt(),
                ]);
                let (mut s, d3) = self.evaluate_3d_point(f_eff)?;
                s.0[2] = 0.0;
                s.0[4] = 0.0;
                s.0[5] = 0.0;

                // Exact static condensation of S_33 = 0: D_ps[a,b] = D_3d[a,b] - D_3d[a,2]*D_3d[2,b]/D_3d[2,2]
                let d22 = d3[6 * 2 + 2];
                if !d22.is_finite() || d22.abs() <= 1e-30 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::ReturnMappingDiverged,
                        format!("Singular D_22 = {d22} during NeoHookean PlaneStress condensation"),
                    ));
                }
                let inv_d22 = 1.0 / d22;
                let mut d_ps = [0.0; 36];
                const IN_P: [usize; 3] = [0, 1, 3];
                for &a in &IN_P {
                    for &b in &IN_P {
                        d_ps[6 * a + b] = d3[6 * a + b] - d3[6 * a + 2] * d3[6 * 2 + b] * inv_d22;
                    }
                }
                Ok((s, d_ps))
            }
        }
    }
}

impl FiniteStrainConstitutiveModel for NeoHookean {
    fn id(&self) -> &str {
        NEO_HOOKEAN_PLUGIN_ID
    }

    fn evaluate_finite_batch(
        &self,
        f_batch: &[DeformationGradient],
        mode: AnalysisMode,
    ) -> KernelResult<(Vec<Stress>, Vec<[f64; 36]>)> {
        let mut stresses = Vec::with_capacity(f_batch.len());
        let mut tangents = Vec::with_capacity(f_batch.len());
        for &f in f_batch {
            let (s, d) = self.evaluate_point(f, mode)?;
            stresses.push(s);
            tangents.push(d);
        }
        Ok((stresses, tangents))
    }

    fn plane_stress_f33(&self, f: DeformationGradient) -> KernelResult<f64> {
        let j2d = f.0[0] * f.0[4] - f.0[1] * f.0[3];
        let c33 = self.solve_plane_stress_c33(j2d)?;
        Ok(c33.sqrt())
    }
}

impl ConstitutiveModel for NeoHookean {
    fn id(&self) -> &str {
        NEO_HOOKEAN_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout::stateless()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        // Small-strain tangent at F = I coincides identically with isotropic elasticity (E, nu).
        let lin = SaintVenantKirchhoff::try_new(self.youngs_modulus(), self.poissons_ratio())?;
        lin.evaluate_batch(input, output)
    }
}

fn invert_sym_3x3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() <= 1e-30 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([
        [c00 * inv_det, c01 * inv_det, c02 * inv_det],
        [c01 * inv_det, c11 * inv_det, c12 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}

/// Resolves a `MaterialSpec` into a finite-strain constitutive model for Total Lagrangian `NLGEOM`.
pub fn finite_strain_model_from_spec(
    spec: &MaterialSpec,
) -> KernelResult<Arc<dyn FiniteStrainConstitutiveModel>> {
    match spec.model_plugin_id.as_str() {
        SVK_PLUGIN_ID | SVK_PLUGIN_ALIAS | ELASTIC_PLUGIN_ID | "material.elastic" => {
            Ok(Arc::new(SaintVenantKirchhoff::from_spec(spec)?))
        }
        NEO_HOOKEAN_PLUGIN_ID | NEO_HOOKEAN_PLUGIN_ALIAS => {
            Ok(Arc::new(NeoHookean::from_spec(spec)?))
        }
        other => Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::InvalidMaterialParams,
            format!(
                "Material '{}' (plugin '{other}') does not implement FiniteStrainConstitutiveModel for NLGEOM (supported: mat.elastic, material.svk, material.neo_hookean)",
                spec.name
            ),
        )),
    }
}

/// Static `PluginDescriptor` for `material.svk`.
pub fn svk_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SVK_PLUGIN_ID,
        "material",
        env!("CARGO_PKG_VERSION"),
        "Saint Venant-Kirchhoff finite-strain isotropic elastic model (S = C_iso : E)",
    );
    desc.provides = vec![
        "material".to_string(),
        "material.finite_strain".to_string(),
        SVK_PLUGIN_ID.to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Saint Venant-Kirchhoff Finite-Strain Elastic Parameters",
        "type": "object",
        "additionalProperties": true,
        "required": ["E", "nu"],
        "properties": {
            "E": { "type": "number", "exclusiveMinimum": 0.0 },
            "nu": { "type": "number", "exclusiveMinimum": -1.0, "exclusiveMaximum": 0.5 }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Static `PluginDescriptor` for `material.neo_hookean`.
pub fn neo_hookean_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        NEO_HOOKEAN_PLUGIN_ID,
        "material",
        env!("CARGO_PKG_VERSION"),
        "Compressible Neo-Hookean hyperelastic model (Psi = mu/2*(I1-3) - mu*ln(J) + lambda/2*(ln J)^2)",
    );
    desc.provides = vec![
        "material".to_string(),
        "material.finite_strain".to_string(),
        NEO_HOOKEAN_PLUGIN_ID.to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Compressible Neo-Hookean Hyperelastic Parameters",
        "type": "object",
        "additionalProperties": true,
        "properties": {
            "mu": { "type": "number", "exclusiveMinimum": 0.0 },
            "lambda": { "type": "number" },
            "C10": { "type": "number", "exclusiveMinimum": 0.0 },
            "D1": { "type": "number", "exclusiveMinimum": 0.0 },
            "E": { "type": "number", "exclusiveMinimum": 0.0 },
            "nu": { "type": "number", "exclusiveMinimum": -1.0, "exclusiveMaximum": 0.5 }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Central finite difference of `∂S / ∂E^eng` computed via symmetric perturbation of `F = U`
    /// where `U = sqrt(C)` so `C = U^2 = I + 2E`!
    fn fd_tangent_via_stretch(
        model: &dyn FiniteStrainConstitutiveModel,
        f: DeformationGradient,
        mode: AnalysisMode,
    ) -> [f64; 36] {
        // Compute exact symmetric C = F^T F; perturbing C_kl by ±h (for diag) or ±h/2 (for shear E_eng)
        // and reconstructing F_pert = R * sqrt(C_pert) (or simply using symmetric U = sqrt(C) since
        // S(F) depends ONLY on C = F^T F by objectivity!).
        let c0 = f.right_cauchy_green();
        let h = 1e-6;
        let mut d_fd = [0.0; 36];

        let eval_from_c = |c_voigt: [f64; 6]| -> Stress {
            // Reconstruct symmetric positive-definite U = sqrt(C) via eigendecomposition of C.
            let eig = kits::continuum::symmetric_eigen_3x3(c_voigt).unwrap();
            let mut u = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    let mut sum = 0.0;
                    for k in 0..3 {
                        sum += eig.vectors[i][k] * eig.values[k].sqrt() * eig.vectors[j][k];
                    }
                    u[i][j] = sum;
                }
            }
            let fu = DeformationGradient::from_rows(u);
            model.evaluate_finite_batch(&[fu], mode).unwrap().0[0]
        };

        // dE^eng_q -> dC_q:
        // For q in 0..3 (diag): E_qq = 0.5*(C_qq - 1) => dC_qq = 2 * dE_qq
        // For q in 3..6 (shear): E^eng_q = 2*E_ij = C_ij => dC_ij = dE^eng_q
        for q in 0..6 {
            let dc = if q < 3 { 2.0 * h } else { h };
            let mut cp = c0;
            let mut cm = c0;
            cp[q] += dc;
            cm[q] -= dc;
            let sp = eval_from_c(cp);
            let sm = eval_from_c(cm);
            for p in 0..6 {
                d_fd[6 * p + q] = (sp.0[p] - sm.0[p]) / (2.0 * h);
            }
        }
        d_fd
    }

    fn rel_err_6x6(a: &[f64; 36], b: &[f64; 36]) -> f64 {
        let diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt();
        let norm = b.iter().map(|y| y * y).sum::<f64>().sqrt();
        diff / norm.max(1.0)
    }

    #[test]
    fn svk_and_neo_hookean_consistent_tangents_match_fd_below_1e_7_all_modes() {
        let svk = SaintVenantKirchhoff::try_new(210e3, 0.3).unwrap();
        let nh = NeoHookean::from_young_poisson(10.0, 0.35).unwrap();

        let f_3d = DeformationGradient::from_rows([
            [1.25, 0.18, -0.07],
            [-0.12, 0.92, 0.14],
            [0.09, -0.11, 1.15],
        ]);
        let f_2d = DeformationGradient::from_rows([
            [1.30, 0.22, 0.0],
            [-0.15, 0.88, 0.0],
            [0.0, 0.0, 1.0],
        ]);

        for (label, model) in [
            ("SVK", &svk as &dyn FiniteStrainConstitutiveModel),
            ("NeoHookean", &nh as &dyn FiniteStrainConstitutiveModel),
        ] {
            for (mode_name, mode, f) in [
                ("Solid3D", AnalysisMode::Solid3D, f_3d),
                ("PlaneStrain", AnalysisMode::PlaneStrain, f_2d),
                ("PlaneStress", AnalysisMode::PlaneStress { thickness: 1.0 }, f_2d),
            ] {
                let (s_vec, d_vec) = model.evaluate_finite_batch(&[f], mode).unwrap();
                if matches!(mode, AnalysisMode::PlaneStress { .. }) {
                    assert!(s_vec[0].0[2].abs() < 1e-13, "{label} PlaneStress S_33 must be 0");
                }
                let d_fd = fd_tangent_via_stretch(model, f, mode);
                let err = rel_err_6x6(&d_vec[0], &d_fd);
                assert!(err < 1e-7, "{label} {mode_name} tangent FD err = {err}");
            }
        }
    }
}
