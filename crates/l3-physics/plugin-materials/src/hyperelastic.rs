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
use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    DeformationGradient, FiniteStrainConstitutiveModel, MaterialStateLayout, Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode};
use continuum::MaterialSpec;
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

/// Canonical plugin identifier for compressible Mooney-Rivlin hyperelasticity.
pub const MOONEY_RIVLIN_PLUGIN_ID: &str = "material.mooney_rivlin";
/// Short plugin alias for compressible Mooney-Rivlin hyperelasticity.
pub const MOONEY_RIVLIN_PLUGIN_ALIAS: &str = "mat.mooney_rivlin";

/// Canonical plugin identifier for compressible Yeoh hyperelasticity.
pub const YEOH_PLUGIN_ID: &str = "material.yeoh";
/// Short plugin alias for compressible Yeoh hyperelasticity.
pub const YEOH_PLUGIN_ALIAS: &str = "mat.yeoh";

/// Canonical plugin identifier for compressible N-term Ogden hyperelasticity.
pub const OGDEN_PLUGIN_ID: &str = "material.ogden";
/// Short plugin alias for compressible N-term Ogden hyperelasticity.
pub const OGDEN_PLUGIN_ALIAS: &str = "mat.ogden";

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

/// Shared plane-stress solver enforcing `S_33 = 0` for any decoupled 3D hyperelastic evaluator.
/// Solves `S_33(F(x)) = 0` where `C_33 = exp(x)`, `F_33 = exp(x/2)` using damped Newton +
/// safeguarded bisection fallback, and returns `(F_33, S_ps, D_ps)`.
fn solve_hyperelastic_plane_stress<F>(
    f: DeformationGradient,
    scale: f64,
    model_name: &str,
    eval_3d: F,
) -> KernelResult<(f64, Stress, [f64; 36])>
where
    F: Fn(DeformationGradient) -> KernelResult<(Stress, [f64; 36])>,
{
    if f.0.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::NonFiniteValue,
            format!("Non-finite DeformationGradient in {model_name} PlaneStress"),
        ));
    }
    let j2d = f.0[0] * f.0[4] - f.0[1] * f.0[3];
    if !j2d.is_finite() || j2d <= 0.0 {
        return Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::NegativeJacobian,
            format!("Non-positive 2D Jacobian J_2D={j2d} in {model_name} PlaneStress"),
        ));
    }
    let make_f = |x: f64| -> DeformationGradient {
        DeformationGradient([
            f.0[0],
            f.0[1],
            0.0,
            f.0[3],
            f.0[4],
            0.0,
            0.0,
            0.0,
            (0.5 * x).exp(),
        ])
    };
    let tol = 1e-13 * scale.max(1.0);
    // Initial guess from incompressibility: J_2D * F_33 = 1 => C_33 = J_2D^{-2} => x = -2 ln(J_2D).
    let mut x = (-2.0 * j2d.ln()).clamp(-10.0, 10.0);
    let mut converged = false;

    for _iter in 0..40 {
        let (s3, d3) = eval_3d(make_f(x))?;
        let g = s3.0[2];
        if g.abs() <= tol {
            converged = true;
            break;
        }
        // d(S_33)/dx = (dS_33 / dC_33) * C_33 = 0.5 * D_22 * exp(x)
        let gp = 0.5 * d3[6 * 2 + 2] * x.exp();
        if !gp.is_finite() || gp.abs() <= 1e-30 {
            break;
        }
        let step = (-g / gp).clamp(-2.0, 2.0);
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ls in 0..8 {
            let x_cand = x + alpha * step;
            if let Ok((s_cand, _)) = eval_3d(make_f(x_cand)) {
                if s_cand.0[2].abs() < g.abs() || s_cand.0[2].abs() <= tol {
                    x = x_cand;
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            x += alpha * step;
        }
        if (alpha * step).abs() <= 1e-15 * (1.0 + x.abs()) {
            converged = true;
            break;
        }
    }

    if !converged {
        let mut lo = -16.0_f64;
        let mut hi = 16.0_f64;
        let mut flo = eval_3d(make_f(lo))?.0.0[2];
        let fhi = eval_3d(make_f(hi))?.0.0[2];
        if flo * fhi > 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::ReturnMappingDiverged,
                format!("{model_name} PlaneStress root bracket failed for J_2D={j2d}"),
            ));
        }
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            let fmid = eval_3d(make_f(mid))?.0.0[2];
            x = mid;
            if fmid.abs() <= tol || (hi - lo) <= 1e-15 {
                break;
            }
            if flo * fmid <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
                flo = fmid;
            }
        }
    }

    let f33 = (0.5 * x).exp();
    let (mut s, d3) = eval_3d(make_f(x))?;
    s.0[2] = 0.0;
    s.0[4] = 0.0;
    s.0[5] = 0.0;

    let d22 = d3[6 * 2 + 2];
    if !d22.is_finite() || d22.abs() <= 1e-30 {
        return Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::ReturnMappingDiverged,
            format!("Singular D_22 = {d22} during {model_name} PlaneStress condensation"),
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
    Ok((f33, s, d_ps))
}

#[inline]
fn plane_strain_tangent_from_3d(d3: &[f64; 36]) -> [f64; 36] {
    let mut d_pe = [0.0; 36];
    for &i in &[0usize, 1, 2, 3] {
        for &j in &[0usize, 1, 3] {
            d_pe[6 * i + j] = d3[6 * i + j];
        }
    }
    d_pe
}

// ============================================================================
// MooneyRivlin (`material.mooney_rivlin`)
// ============================================================================

/// Compressible Mooney-Rivlin hyperelastic material (Abaqus `*HYPERELASTIC, MOONEY-RIVLIN` /
/// ANSYS `TB,HYPER,,,,MOONEY`):
/// $$W(\mathbf{C}) = C_{10}(\bar{I}_1 - 3) + C_{01}(\bar{I}_2 - 3) + \frac{1}{D_1}(J - 1)^2$$
/// with exact decoupled isochoric-volumetric 2nd Piola-Kirchhoff stress $\mathbf{S} = 2\,\partial W/\partial \mathbf{C}$
/// and exact symmetric 4th-order consistent material tangent $\mathbb{D} = 2\,\partial \mathbf{S}/\partial \mathbf{C}$.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MooneyRivlin {
    c10: f64,
    c01: f64,
    d1: f64,
}

impl MooneyRivlin {
    /// Constructs a validated compressible Mooney-Rivlin model from `(C10, C01, D1)`.
    ///
    /// Enforces finite parameters, initial shear modulus `mu_0 = 2*(C10 + C01) > 0`,
    /// and initial bulk modulus `K_0 = 2 / D1 > 0` (`D1 > 0`).
    pub fn try_new(c10: f64, c01: f64, d1: f64) -> KernelResult<Self> {
        if !c10.is_finite() || !c01.is_finite() || !d1.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "MooneyRivlin parameters C10, C01, and D1 must be finite",
            ));
        }
        if c10 + c01 <= 0.0 || d1 <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "Invalid MooneyRivlin parameters: C10={c10}, C01={c01}, D1={d1} (require C10+C01>0 and D1>0)"
                ),
            ));
        }
        Ok(Self { c10, c01, d1 })
    }

    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let c10 = params
            .get("C10")
            .or_else(|| params.get("c10"))
            .copied()
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("Missing required parameter 'C10' for {MOONEY_RIVLIN_PLUGIN_ID}"),
                )
            })?;
        let c01 = params
            .get("C01")
            .or_else(|| params.get("c01"))
            .copied()
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("Missing required parameter 'C01' for {MOONEY_RIVLIN_PLUGIN_ID}"),
                )
            })?;
        let d1 = params
            .get("D1")
            .or_else(|| params.get("d1"))
            .copied()
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("Missing required parameter 'D1' for {MOONEY_RIVLIN_PLUGIN_ID}"),
                )
            })?;
        Self::try_new(c10, c01, d1)
    }

    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        match spec.model_plugin_id.as_str() {
            MOONEY_RIVLIN_PLUGIN_ID | MOONEY_RIVLIN_PLUGIN_ALIAS => Self::from_params(&spec.params),
            other => Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets '{other}', expected '{MOONEY_RIVLIN_PLUGIN_ID}'",
                    spec.name
                ),
            )),
        }
    }

    pub fn c10(&self) -> f64 {
        self.c10
    }

    pub fn c01(&self) -> f64 {
        self.c01
    }

    pub fn d1(&self) -> f64 {
        self.d1
    }

    /// Initial small-strain shear modulus `mu_0 = 2 * (C10 + C01)`.
    pub fn initial_shear_modulus(&self) -> f64 {
        2.0 * (self.c10 + self.c01)
    }

    /// Initial small-strain bulk modulus `K_0 = 2 / D1`.
    pub fn initial_bulk_modulus(&self) -> f64 {
        2.0 / self.d1
    }

    /// Initial small-strain Young's modulus `E_0 = 9 K_0 mu_0 / (3 K_0 + mu_0)`.
    pub fn youngs_modulus(&self) -> f64 {
        let mu = self.initial_shear_modulus();
        let k = self.initial_bulk_modulus();
        9.0 * k * mu / (3.0 * k + mu)
    }

    /// Initial small-strain Poisson's ratio `nu_0 = (3 K_0 - 2 mu_0) / (2 * (3 K_0 + mu_0))`.
    pub fn poissons_ratio(&self) -> f64 {
        let mu = self.initial_shear_modulus();
        let k = self.initial_bulk_modulus();
        (3.0 * k - 2.0 * mu) / (2.0 * (3.0 * k + mu))
    }

    /// Evaluates strain energy density `W(F) = C10*(I1_bar - 3) + C01*(I2_bar - 3) + (1/D1)*(J - 1)^2`.
    pub fn strain_energy(&self, f: DeformationGradient) -> KernelResult<f64> {
        let (j, i1_bar, i2_bar) = f.isochoric_invariants()?;
        let jm1 = j - 1.0;
        Ok(self.c10 * (i1_bar - 3.0) + self.c01 * (i2_bar - 3.0) + (jm1 * jm1) / self.d1)
    }

    /// Evaluates full 3D `(S_pk2, D_material_6x6)` at deformation gradient `F`.
    pub fn evaluate_3d_point(&self, f: DeformationGradient) -> KernelResult<(Stress, [f64; 36])> {
        if f.0.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Non-finite DeformationGradient in MooneyRivlin",
            ));
        }
        let j = f.det();
        if !j.is_finite() || j <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive Jacobian det(F) = {j} in MooneyRivlin"),
            ));
        }
        let c_mat = f.right_cauchy_green_matrix();
        let c_inv = invert_sym_3x3(&c_mat).ok_or_else(|| {
            domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Singular right Cauchy-Green tensor C in MooneyRivlin (J={j})"),
            )
        })?;

        let jm23 = j.powf(-2.0 / 3.0);
        let jm43 = jm23 * jm23;

        let mut c_bar = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                c_bar[i][k] = jm23 * c_mat[i][k];
            }
        }
        let i1_bar = c_bar[0][0] + c_bar[1][1] + c_bar[2][2];
        let mut tr_cbar2 = 0.0;
        for i in 0..3 {
            for k in 0..3 {
                tr_cbar2 += c_bar[i][k] * c_bar[i][k];
            }
        }

        // Fictitious stress: S_bar = 2*(C10 + C01*I1_bar)*I - 2*C01*C_bar
        let sbar_i_coeff = 2.0 * (self.c10 + self.c01 * i1_bar);
        let tr_sbar = sbar_i_coeff * i1_bar - 2.0 * self.c01 * tr_cbar2;

        // S_iso = J^(-2/3) * S_bar - (1/3) * (S_bar : C_bar) * C^{-1}
        let mut s_iso_mat = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                let delta = if i == k { 1.0 } else { 0.0 };
                let sbar_ik = sbar_i_coeff * delta - 2.0 * self.c01 * c_bar[i][k];
                s_iso_mat[i][k] = jm23 * sbar_ik - (tr_sbar / 3.0) * c_inv[i][k];
            }
        }

        // Volumetric stress: W_vol = (1/D1)*(J-1)^2 => p = 2/D1*(J-1), p' = 2/D1
        let k_vol = 2.0 / self.d1;
        let p_vol = k_vol * (j - 1.0);
        let jp = j * p_vol;
        let j_p_plus_jpp = j * k_vol * (2.0 * j - 1.0);

        let mut s_voigt = [0.0; 6];
        for (p_idx, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
            s_voigt[p_idx] = s_iso_mat[i][k] + jp * c_inv[i][k];
        }

        // Auxiliary tensor A = d(I1_bar)/dC = J^(-2/3) * I - (1/3) * I1_bar * C^{-1}
        let mut a_mat = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                let delta = if i == k { 1.0 } else { 0.0 };
                a_mat[i][k] = jm23 * delta - (i1_bar / 3.0) * c_inv[i][k];
            }
        }

        // Exact consistent 4th-order material tangent D = C_iso + C_vol
        let mut d = [0.0; 36];
        let two_thirds = 2.0 / 3.0;
        let third = 1.0 / 3.0;
        let ninth = 1.0 / 9.0;
        for p_idx in 0..6 {
            let (i, j_i) = VOIGT_PAIRS[p_idx];
            let cinv_ij = c_inv[i][j_i];
            let cbar_ij = c_bar[i][j_i];
            let siso_ij = s_iso_mat[i][j_i];
            let a_ij = a_mat[i][j_i];
            for q_idx in p_idx..6 {
                let (k, l) = VOIGT_PAIRS[q_idx];
                let cinv_kl = c_inv[k][l];
                let cbar_kl = c_bar[k][l];
                let siso_kl = s_iso_mat[k][l];
                let a_kl = a_mat[k][l];

                let i_sym_ijkl = 0.5
                    * ((if i == k { 1.0 } else { 0.0 }) * (if j_i == l { 1.0 } else { 0.0 })
                        + (if i == l { 1.0 } else { 0.0 }) * (if j_i == k { 1.0 } else { 0.0 }));
                let i_cinv_ijkl = 0.5 * (c_inv[i][k] * c_inv[j_i][l] + c_inv[i][l] * c_inv[j_i][k]);

                let c_bar_proj = 4.0
                    * self.c01
                    * (a_ij * a_kl - jm43 * i_sym_ijkl
                        + third * jm23 * (cbar_ij * cinv_kl + cinv_ij * cbar_kl)
                        - ninth * tr_cbar2 * cinv_ij * cinv_kl);
                let c_iso = c_bar_proj
                    + two_thirds * tr_sbar * (i_cinv_ijkl - third * cinv_ij * cinv_kl)
                    - two_thirds * (cinv_ij * siso_kl + siso_ij * cinv_kl);
                let c_vol = j_p_plus_jpp * cinv_ij * cinv_kl - 2.0 * jp * i_cinv_ijkl;

                let val = c_iso + c_vol;
                d[6 * p_idx + q_idx] = val;
                d[6 * q_idx + p_idx] = val;
            }
        }
        Ok((Stress(s_voigt), d))
    }

    /// Evaluates `(S_pk2, D_6x6)` for `Solid3D`, `PlaneStrain`, or `PlaneStress`.
    pub fn evaluate_point(
        &self,
        f: DeformationGradient,
        mode: AnalysisMode,
    ) -> KernelResult<(Stress, [f64; 36])> {
        match mode {
            AnalysisMode::Solid3D => self.evaluate_3d_point(f),
            AnalysisMode::PlaneStrain => {
                let f2d = DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, 1.0]);
                let (s, d3) = self.evaluate_3d_point(f2d)?;
                Ok((s, plane_strain_tangent_from_3d(&d3)))
            }
            AnalysisMode::PlaneStress { thickness } => {
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Invalid PlaneStress thickness {thickness}"),
                    ));
                }
                let scale = self
                    .initial_shear_modulus()
                    .max(self.initial_bulk_modulus());
                let (_, s, d) =
                    solve_hyperelastic_plane_stress(f, scale, "MooneyRivlin", |fe| {
                        self.evaluate_3d_point(fe)
                    })?;
                Ok((s, d))
            }
        }
    }

    /// Evaluates `(cauchy_stress, pk2_stress, tangent_6x6)` at `F` for `mode`.
    pub fn evaluate_cauchy_point(
        &self,
        f: DeformationGradient,
        mode: AnalysisMode,
    ) -> KernelResult<(Stress, Stress, [f64; 36])> {
        let (pk2, d) = self.evaluate_point(f, mode)?;
        let f_push = match mode {
            AnalysisMode::Solid3D => f,
            AnalysisMode::PlaneStrain => {
                DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, 1.0])
            }
            AnalysisMode::PlaneStress { .. } => {
                let f33 = self.plane_stress_f33(f)?;
                DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, f33])
            }
        };
        let cauchy = f_push.push_forward_pk2_to_cauchy(pk2)?;
        Ok((cauchy, pk2, d))
    }
}

impl FiniteStrainConstitutiveModel for MooneyRivlin {
    fn id(&self) -> &str {
        MOONEY_RIVLIN_PLUGIN_ID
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
        let scale = self
            .initial_shear_modulus()
            .max(self.initial_bulk_modulus());
        let (f33, _, _) =
            solve_hyperelastic_plane_stress(f, scale, "MooneyRivlin", |fe| {
                self.evaluate_3d_point(fe)
            })?;
        Ok(f33)
    }
}

impl ConstitutiveModel for MooneyRivlin {
    fn id(&self) -> &str {
        MOONEY_RIVLIN_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout::stateless()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        let lin = SaintVenantKirchhoff::try_new(self.youngs_modulus(), self.poissons_ratio())?;
        lin.evaluate_batch(input, output)
    }
}

// ============================================================================
// Yeoh (`material.yeoh`)
// ============================================================================

/// Compressible 3rd-order Yeoh hyperelastic material (Abaqus `*HYPERELASTIC, YEOH` /
/// ANSYS `TB,HYPER,,,,YEOH`):
/// $$W(\mathbf{C}) = \sum_{i=1}^3 C_{i0}(\bar{I}_1 - 3)^i + \sum_{i=1}^3 \frac{1}{D_i}(J - 1)^{2i}$$
/// (where `D2 = 0` or `D3 = 0` disables the corresponding higher-order volumetric term, matching Abaqus).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Yeoh {
    c10: f64,
    c20: f64,
    c30: f64,
    d1: f64,
    d2: f64,
    d3: f64,
}

impl Yeoh {
    /// Constructs a validated compressible Yeoh model from `(C10, C20, C30, D1, D2, D3)`.
    ///
    /// Enforces finite parameters, `C10 > 0` (`mu_0 = 2*C10 > 0`), `D1 > 0` (`K_0 = 2/D1 > 0`),
    /// `D2 >= 0`, `D3 >= 0` (`D2 == 0` or `D3 == 0` omits that volumetric term).
    pub fn try_new(c10: f64, c20: f64, c30: f64, d1: f64, d2: f64, d3: f64) -> KernelResult<Self> {
        for (name, val) in [
            ("C10", c10),
            ("C20", c20),
            ("C30", c30),
            ("D1", d1),
            ("D2", d2),
            ("D3", d3),
        ] {
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("Yeoh parameter '{name}' must be finite"),
                ));
            }
        }
        if c10 <= 0.0 || d1 <= 0.0 || d2 < 0.0 || d3 < 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "Invalid Yeoh parameters: C10={c10}, D1={d1}, D2={d2}, D3={d3} (require C10>0, D1>0, D2>=0, D3>=0)"
                ),
            ));
        }
        Ok(Self {
            c10,
            c20,
            c30,
            d1,
            d2,
            d3,
        })
    }

    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let c10 = params
            .get("C10")
            .or_else(|| params.get("c10"))
            .copied()
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("Missing required parameter 'C10' for {YEOH_PLUGIN_ID}"),
                )
            })?;
        let c20 = params
            .get("C20")
            .or_else(|| params.get("c20"))
            .copied()
            .unwrap_or(0.0);
        let c30 = params
            .get("C30")
            .or_else(|| params.get("c30"))
            .copied()
            .unwrap_or(0.0);
        let d1 = params
            .get("D1")
            .or_else(|| params.get("d1"))
            .copied()
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("Missing required parameter 'D1' for {YEOH_PLUGIN_ID}"),
                )
            })?;
        let d2 = params
            .get("D2")
            .or_else(|| params.get("d2"))
            .copied()
            .unwrap_or(0.0);
        let d3 = params
            .get("D3")
            .or_else(|| params.get("d3"))
            .copied()
            .unwrap_or(0.0);
        Self::try_new(c10, c20, c30, d1, d2, d3)
    }

    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        match spec.model_plugin_id.as_str() {
            YEOH_PLUGIN_ID | YEOH_PLUGIN_ALIAS => Self::from_params(&spec.params),
            other => Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets '{other}', expected '{YEOH_PLUGIN_ID}'",
                    spec.name
                ),
            )),
        }
    }

    pub fn c10(&self) -> f64 {
        self.c10
    }
    pub fn c20(&self) -> f64 {
        self.c20
    }
    pub fn c30(&self) -> f64 {
        self.c30
    }
    pub fn d1(&self) -> f64 {
        self.d1
    }
    pub fn d2(&self) -> f64 {
        self.d2
    }
    pub fn d3(&self) -> f64 {
        self.d3
    }

    pub fn initial_shear_modulus(&self) -> f64 {
        2.0 * self.c10
    }

    pub fn initial_bulk_modulus(&self) -> f64 {
        2.0 / self.d1
    }

    pub fn youngs_modulus(&self) -> f64 {
        let mu = self.initial_shear_modulus();
        let k = self.initial_bulk_modulus();
        9.0 * k * mu / (3.0 * k + mu)
    }

    pub fn poissons_ratio(&self) -> f64 {
        let mu = self.initial_shear_modulus();
        let k = self.initial_bulk_modulus();
        (3.0 * k - 2.0 * mu) / (2.0 * (3.0 * k + mu))
    }

    /// Evaluates strain energy density `W(F)`.
    pub fn strain_energy(&self, f: DeformationGradient) -> KernelResult<f64> {
        let (j, i1_bar, _) = f.isochoric_invariants()?;
        let x = i1_bar - 3.0;
        let w_iso = x * (self.c10 + x * (self.c20 + x * self.c30));
        let e = j - 1.0;
        let e2 = e * e;
        let k1 = 1.0 / self.d1;
        let k2 = if self.d2 > 0.0 { 1.0 / self.d2 } else { 0.0 };
        let k3 = if self.d3 > 0.0 { 1.0 / self.d3 } else { 0.0 };
        let w_vol = e2 * (k1 + e2 * (k2 + e2 * k3));
        Ok(w_iso + w_vol)
    }

    /// Evaluates full 3D `(S_pk2, D_material_6x6)` at deformation gradient `F`.
    pub fn evaluate_3d_point(&self, f: DeformationGradient) -> KernelResult<(Stress, [f64; 36])> {
        if f.0.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Non-finite DeformationGradient in Yeoh",
            ));
        }
        let j = f.det();
        if !j.is_finite() || j <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive Jacobian det(F) = {j} in Yeoh"),
            ));
        }
        let c_mat = f.right_cauchy_green_matrix();
        let c_inv = invert_sym_3x3(&c_mat).ok_or_else(|| {
            domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Singular right Cauchy-Green tensor C in Yeoh (J={j})"),
            )
        })?;

        let jm23 = j.powf(-2.0 / 3.0);
        let i1 = c_mat[0][0] + c_mat[1][1] + c_mat[2][2];
        let i1_bar = jm23 * i1;
        let x = i1_bar - 3.0;

        let psi1 = self.c10 + 2.0 * self.c20 * x + 3.0 * self.c30 * x * x;
        let psi11 = 2.0 * self.c20 + 6.0 * self.c30 * x;

        // A = d(I1_bar)/dC = J^(-2/3) * I - (1/3) * I1_bar * C^{-1}
        let mut a_mat = [[0.0; 3]; 3];
        let mut s_iso_mat = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                let delta = if i == k { 1.0 } else { 0.0 };
                let a_ik = jm23 * delta - (i1_bar / 3.0) * c_inv[i][k];
                a_mat[i][k] = a_ik;
                s_iso_mat[i][k] = 2.0 * psi1 * a_ik;
            }
        }
        let tr_sbar = 2.0 * psi1 * i1_bar;

        // Volumetric derivatives: W_vol = k1*e^2 + k2*e^4 + k3*e^6, e = J - 1
        let e = j - 1.0;
        let e2 = e * e;
        let k1 = 1.0 / self.d1;
        let k2 = if self.d2 > 0.0 { 1.0 / self.d2 } else { 0.0 };
        let k3 = if self.d3 > 0.0 { 1.0 / self.d3 } else { 0.0 };
        let p_vol = e * (2.0 * k1 + e2 * (4.0 * k2 + 6.0 * k3 * e2));
        let pp_vol = 2.0 * k1 + e2 * (12.0 * k2 + 30.0 * k3 * e2);
        let jp = j * p_vol;
        let j_p_plus_jpp = j * (p_vol + j * pp_vol);

        let mut s_voigt = [0.0; 6];
        for (p_idx, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
            s_voigt[p_idx] = s_iso_mat[i][k] + jp * c_inv[i][k];
        }

        let mut d = [0.0; 36];
        let two_thirds = 2.0 / 3.0;
        let third = 1.0 / 3.0;
        for p_idx in 0..6 {
            let (i, j_i) = VOIGT_PAIRS[p_idx];
            let cinv_ij = c_inv[i][j_i];
            let siso_ij = s_iso_mat[i][j_i];
            let a_ij = a_mat[i][j_i];
            for q_idx in p_idx..6 {
                let (k, l) = VOIGT_PAIRS[q_idx];
                let cinv_kl = c_inv[k][l];
                let siso_kl = s_iso_mat[k][l];
                let a_kl = a_mat[k][l];

                let i_cinv_ijkl = 0.5 * (c_inv[i][k] * c_inv[j_i][l] + c_inv[i][l] * c_inv[j_i][k]);

                let c_iso = 4.0 * psi11 * a_ij * a_kl
                    + two_thirds * tr_sbar * (i_cinv_ijkl - third * cinv_ij * cinv_kl)
                    - two_thirds * (cinv_ij * siso_kl + siso_ij * cinv_kl);
                let c_vol = j_p_plus_jpp * cinv_ij * cinv_kl - 2.0 * jp * i_cinv_ijkl;

                let val = c_iso + c_vol;
                d[6 * p_idx + q_idx] = val;
                d[6 * q_idx + p_idx] = val;
            }
        }
        Ok((Stress(s_voigt), d))
    }

    pub fn evaluate_point(
        &self,
        f: DeformationGradient,
        mode: AnalysisMode,
    ) -> KernelResult<(Stress, [f64; 36])> {
        match mode {
            AnalysisMode::Solid3D => self.evaluate_3d_point(f),
            AnalysisMode::PlaneStrain => {
                let f2d = DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, 1.0]);
                let (s, d3) = self.evaluate_3d_point(f2d)?;
                Ok((s, plane_strain_tangent_from_3d(&d3)))
            }
            AnalysisMode::PlaneStress { thickness } => {
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Invalid PlaneStress thickness {thickness}"),
                    ));
                }
                let scale = self
                    .initial_shear_modulus()
                    .max(self.initial_bulk_modulus());
                let (_, s, d) =
                    solve_hyperelastic_plane_stress(f, scale, "Yeoh", |fe| {
                        self.evaluate_3d_point(fe)
                    })?;
                Ok((s, d))
            }
        }
    }

    pub fn evaluate_cauchy_point(
        &self,
        f: DeformationGradient,
        mode: AnalysisMode,
    ) -> KernelResult<(Stress, Stress, [f64; 36])> {
        let (pk2, d) = self.evaluate_point(f, mode)?;
        let f_push = match mode {
            AnalysisMode::Solid3D => f,
            AnalysisMode::PlaneStrain => {
                DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, 1.0])
            }
            AnalysisMode::PlaneStress { .. } => {
                let f33 = self.plane_stress_f33(f)?;
                DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, f33])
            }
        };
        let cauchy = f_push.push_forward_pk2_to_cauchy(pk2)?;
        Ok((cauchy, pk2, d))
    }
}

impl FiniteStrainConstitutiveModel for Yeoh {
    fn id(&self) -> &str {
        YEOH_PLUGIN_ID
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
        let scale = self
            .initial_shear_modulus()
            .max(self.initial_bulk_modulus());
        let (f33, _, _) =
            solve_hyperelastic_plane_stress(f, scale, "Yeoh", |fe| self.evaluate_3d_point(fe))?;
        Ok(f33)
    }
}

impl ConstitutiveModel for Yeoh {
    fn id(&self) -> &str {
        YEOH_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout::stateless()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        let lin = SaintVenantKirchhoff::try_new(self.youngs_modulus(), self.poissons_ratio())?;
        lin.evaluate_batch(input, output)
    }
}

// ============================================================================
// Ogden (`material.ogden`)
// ============================================================================

/// Single spectral term `(\mu_p, \alpha_p)` in the N-term Ogden strain energy density:
/// `W_p = (mu_p / alpha_p) * (lambda_bar_1^alpha_p + lambda_bar_2^alpha_p + lambda_bar_3^alpha_p - 3)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OgdenTerm {
    pub mu: f64,
    pub alpha: f64,
}

impl OgdenTerm {
    pub fn new(mu: f64, alpha: f64) -> Self {
        Self { mu, alpha }
    }
}

/// Compressible N-term Ogden hyperelastic material (Ogden 1972 / Holzapfel §6.5):
/// $$W(\bar{\lambda}_1, \bar{\lambda}_2, \bar{\lambda}_3, J)
///   = \sum_{p=1}^N \frac{\mu_p}{\alpha_p}\left(\bar{\lambda}_1^{\alpha_p} + \bar{\lambda}_2^{\alpha_p} + \bar{\lambda}_3^{\alpha_p} - 3\right)
///   + \frac{K}{2}(J - 1)^2$$
///
/// Uses `continuum::symmetric_eigen_3x3` on $\mathbf{C} = \mathbf{F}^T\mathbf{F}$ with exact
/// spectral stress and exact spectral 4th-order consistent material tangent, including the
/// midpoint-symmetrized L'Hôpital limit for coalescent/repeated eigenvalues
/// ($\lambda_a \approx \lambda_b$, zero `0/0` NaN at reference, uniaxial, or equibiaxial states).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ogden {
    terms: Vec<OgdenTerm>,
    bulk_modulus: f64,
}

impl Ogden {
    /// Constructs a validated N-term compressible Ogden model.
    ///
    /// Enforces non-empty `terms`, finite parameters, `alpha_p != 0`, `bulk_modulus > 0`,
    /// and positive initial shear modulus `mu_0 = 0.5 * sum(mu_p * alpha_p) > 0`.
    pub fn try_new(terms: Vec<OgdenTerm>, bulk_modulus: f64) -> KernelResult<Self> {
        if terms.is_empty() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                "Ogden model requires at least one OgdenTerm",
            ));
        }
        if !bulk_modulus.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Ogden bulk_modulus must be finite",
            ));
        }
        if bulk_modulus <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Ogden bulk_modulus must be > 0, got {bulk_modulus}"),
            ));
        }
        let mut sum_mu_alpha = 0.0;
        for (idx, t) in terms.iter().enumerate() {
            if !t.mu.is_finite() || !t.alpha.is_finite() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite OgdenTerm at index {idx}"),
                ));
            }
            if t.alpha.abs() <= 1e-15 {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("OgdenTerm[{idx}].alpha must be non-zero, got {}", t.alpha),
                ));
            }
            sum_mu_alpha += t.mu * t.alpha;
        }
        if 0.5 * sum_mu_alpha <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "Ogden initial shear modulus mu_0 = 0.5 * sum(mu_p * alpha_p) = {} must be > 0",
                    0.5 * sum_mu_alpha
                ),
            ));
        }
        Ok(Self {
            terms,
            bulk_modulus,
        })
    }

    /// Constructs from N Ogden terms and Abaqus compressibility constant `D1` (`K = 2 / D1`).
    pub fn from_d1(terms: Vec<OgdenTerm>, d1: f64) -> KernelResult<Self> {
        if !d1.is_finite() || d1 <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Ogden D1 must be finite and > 0, got {d1}"),
            ));
        }
        Self::try_new(terms, 2.0 / d1)
    }

    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let mut terms = Vec::new();
        let mut idx = 1usize;
        loop {
            let mu_opt = params
                .get(&format!("mu{idx}"))
                .or_else(|| params.get(&format!("MU{idx}")))
                .copied();
            let alpha_opt = params
                .get(&format!("alpha{idx}"))
                .or_else(|| params.get(&format!("ALPHA{idx}")))
                .copied();
            match (mu_opt, alpha_opt) {
                (Some(mu), Some(alpha)) => {
                    terms.push(OgdenTerm { mu, alpha });
                    idx += 1;
                }
                (None, None) => break,
                _ => {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Incomplete Ogden pair (mu{idx}, alpha{idx})"),
                    ));
                }
            }
        }
        let k = if let Some(&k_val) = params
            .get("K")
            .or_else(|| params.get("bulk_modulus"))
            .or_else(|| params.get("k"))
        {
            k_val
        } else if let Some(&d1) = params.get("D1").or_else(|| params.get("d1")) {
            if !d1.is_finite() || d1 <= 0.0 {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("Invalid Ogden D1={d1}"),
                ));
            }
            2.0 / d1
        } else {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("{OGDEN_PLUGIN_ID} requires 'K' (or 'D1') and indexed (mu1, alpha1, ...)"),
            ));
        };
        Self::try_new(terms, k)
    }

    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        match spec.model_plugin_id.as_str() {
            OGDEN_PLUGIN_ID | OGDEN_PLUGIN_ALIAS => Self::from_params(&spec.params),
            other => Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets '{other}', expected '{OGDEN_PLUGIN_ID}'",
                    spec.name
                ),
            )),
        }
    }

    pub fn terms(&self) -> &[OgdenTerm] {
        &self.terms
    }

    pub fn initial_shear_modulus(&self) -> f64 {
        0.5 * self.terms.iter().map(|t| t.mu * t.alpha).sum::<f64>()
    }

    pub fn initial_bulk_modulus(&self) -> f64 {
        self.bulk_modulus
    }

    pub fn youngs_modulus(&self) -> f64 {
        let mu = self.initial_shear_modulus();
        let k = self.bulk_modulus;
        9.0 * k * mu / (3.0 * k + mu)
    }

    pub fn poissons_ratio(&self) -> f64 {
        let mu = self.initial_shear_modulus();
        let k = self.bulk_modulus;
        (3.0 * k - 2.0 * mu) / (2.0 * (3.0 * k + mu))
    }

    /// Evaluates strain energy density `W(F)` using principal stretches of `C = F^T F`.
    pub fn strain_energy(&self, f: DeformationGradient) -> KernelResult<f64> {
        if f.0.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Non-finite DeformationGradient in Ogden::strain_energy",
            ));
        }
        let j = f.det();
        if !j.is_finite() || j <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive Jacobian det(F) = {j} in Ogden::strain_energy"),
            ));
        }
        let eig = continuum::symmetric_eigen_3x3(f.right_cauchy_green())?;
        if eig.values.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive eigenvalue of C in Ogden: {:?}", eig.values),
            ));
        }
        let jm13 = j.powf(-1.0 / 3.0);
        let lbar = [
            jm13 * eig.values[0].sqrt(),
            jm13 * eig.values[1].sqrt(),
            jm13 * eig.values[2].sqrt(),
        ];
        let mut w_iso = 0.0;
        for t in &self.terms {
            w_iso += (t.mu / t.alpha)
                * (lbar[0].powf(t.alpha) + lbar[1].powf(t.alpha) + lbar[2].powf(t.alpha) - 3.0);
        }
        let jm1 = j - 1.0;
        Ok(w_iso + 0.5 * self.bulk_modulus * jm1 * jm1)
    }

    /// Evaluates full 3D `(S_pk2, D_material_6x6)` in principal spectral representation
    /// with exact L'Hôpital coalescent-eigenvalue handling.
    pub fn evaluate_3d_point(&self, f: DeformationGradient) -> KernelResult<(Stress, [f64; 36])> {
        if f.0.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Non-finite DeformationGradient in Ogden",
            ));
        }
        let j = f.det();
        if !j.is_finite() || j <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive Jacobian det(F) = {j} in Ogden"),
            ));
        }

        let eig = continuum::symmetric_eigen_3x3(f.right_cauchy_green())?;
        let lam_sq = eig.values;
        if lam_sq.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive eigenvalue of C in Ogden: {:?}", lam_sq),
            ));
        }

        let jm13 = j.powf(-1.0 / 3.0);
        let lbar = [
            jm13 * lam_sq[0].sqrt(),
            jm13 * lam_sq[1].sqrt(),
            jm13 * lam_sq[2].sqrt(),
        ];

        // Principal Kirchhoff stresses tau_a = tau_a^iso + tau_a^vol and derivatives c_ab = lam_b * d(tau_a)/d(lam_b)
        let mut beta = [0.0; 3];
        let mut c_iso = [[0.0; 3]; 3];
        for t in &self.terms {
            let p0 = lbar[0].powf(t.alpha);
            let p1 = lbar[1].powf(t.alpha);
            let p2 = lbar[2].powf(t.alpha);
            let p_arr = [p0, p1, p2];
            let p_sum = p0 + p1 + p2;
            let mu_alpha = t.mu * t.alpha;
            for a in 0..3 {
                beta[a] += t.mu * p_arr[a];
                for b in 0..3 {
                    let delta = if a == b { 1.0 } else { 0.0 };
                    c_iso[a][b] += mu_alpha
                        * (p_arr[a] * delta - (p_arr[a] + p_arr[b]) / 3.0 + p_sum / 9.0);
                }
            }
        }
        let beta_mean = (beta[0] + beta[1] + beta[2]) / 3.0;
        let tau_vol = self.bulk_modulus * j * (j - 1.0);
        let c_vol = self.bulk_modulus * j * (2.0 * j - 1.0);

        let mut tau = [0.0; 3];
        let mut s_princ = [0.0; 3];
        for a in 0..3 {
            tau[a] = (beta[a] - beta_mean) + tau_vol;
            s_princ[a] = tau[a] / lam_sq[a];
        }

        // Principal material tangent D_ab = 2 * d(S_a)/d(Lambda_b) = (c_ab - 2*tau_a*delta_ab) / (Lambda_a * Lambda_b)
        let mut d_princ = [[0.0; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let diag_corr = if a == b { 2.0 * tau[a] } else { 0.0 };
                d_princ[a][b] = (c_iso[a][b] + c_vol - diag_corr) / (lam_sq[a] * lam_sq[b]);
            }
        }

        // Eigenprojections M_a = N_a ⊗ N_a (symmetric tensor Voigt order)
        let n_vecs = [eig.eigenvector(0), eig.eigenvector(1), eig.eigenvector(2)];
        let mut m_voigt = [[0.0; 6]; 3];
        for a in 0..3 {
            let n = n_vecs[a];
            for (p_idx, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
                m_voigt[a][p_idx] = n[i] * n[k];
            }
        }

        // Reconstruct PK2 stress S = sum_a S_a * M_a
        let mut s_voigt = [0.0; 6];
        for p_idx in 0..6 {
            s_voigt[p_idx] = s_princ[0] * m_voigt[0][p_idx]
                + s_princ[1] * m_voigt[1][p_idx]
                + s_princ[2] * m_voigt[2][p_idx];
        }

        // Pair shear-rotation terms G_ab = N_a ⊗ N_b + N_b ⊗ N_a and exact L'Hopital limits for coalescent eigenvalues
        const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        let mut h_pair = [0.0; 3];
        let mut g_voigt = [[0.0; 6]; 3];
        for (idx, &(a, b)) in PAIRS.iter().enumerate() {
            let diff = lam_sq[a] - lam_sq[b];
            let scale = lam_sq[a].max(lam_sq[b]).max(1.0);
            h_pair[idx] = if diff.abs() <= 1e-6 * scale {
                // Exact midpoint-symmetrized L'Hopital limit: O(delta^2) accuracy across coalescent boundary
                0.25 * (d_princ[a][a] + d_princ[b][b] - 2.0 * d_princ[a][b])
            } else {
                (s_princ[a] - s_princ[b]) / diff
            };
            let na = n_vecs[a];
            let nb = n_vecs[b];
            for (p_idx, &(i, k)) in VOIGT_PAIRS.iter().enumerate() {
                g_voigt[idx][p_idx] = na[i] * nb[k] + nb[i] * na[k];
            }
        }

        // Assemble 6x6 symmetric material tangent D = sum_{a,b} D_ab M_a ⊗ M_b + sum_{a<b} h_ab G_ab ⊗ G_ab
        let mut d = [0.0; 36];
        for p_idx in 0..6 {
            for q_idx in p_idx..6 {
                let mut val = 0.0;
                for a in 0..3 {
                    let map = m_voigt[a][p_idx];
                    for b in 0..3 {
                        val += d_princ[a][b] * map * m_voigt[b][q_idx];
                    }
                }
                for idx in 0..3 {
                    val += h_pair[idx] * g_voigt[idx][p_idx] * g_voigt[idx][q_idx];
                }
                d[6 * p_idx + q_idx] = val;
                d[6 * q_idx + p_idx] = val;
            }
        }

        Ok((Stress(s_voigt), d))
    }

    pub fn evaluate_point(
        &self,
        f: DeformationGradient,
        mode: AnalysisMode,
    ) -> KernelResult<(Stress, [f64; 36])> {
        match mode {
            AnalysisMode::Solid3D => self.evaluate_3d_point(f),
            AnalysisMode::PlaneStrain => {
                let f2d = DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, 1.0]);
                let (s, d3) = self.evaluate_3d_point(f2d)?;
                Ok((s, plane_strain_tangent_from_3d(&d3)))
            }
            AnalysisMode::PlaneStress { thickness } => {
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Invalid PlaneStress thickness {thickness}"),
                    ));
                }
                let scale = self
                    .initial_shear_modulus()
                    .max(self.initial_bulk_modulus());
                let (_, s, d) =
                    solve_hyperelastic_plane_stress(f, scale, "Ogden", |fe| {
                        self.evaluate_3d_point(fe)
                    })?;
                Ok((s, d))
            }
        }
    }

    pub fn evaluate_cauchy_point(
        &self,
        f: DeformationGradient,
        mode: AnalysisMode,
    ) -> KernelResult<(Stress, Stress, [f64; 36])> {
        let (pk2, d) = self.evaluate_point(f, mode)?;
        let f_push = match mode {
            AnalysisMode::Solid3D => f,
            AnalysisMode::PlaneStrain => {
                DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, 1.0])
            }
            AnalysisMode::PlaneStress { .. } => {
                let f33 = self.plane_stress_f33(f)?;
                DeformationGradient([f.0[0], f.0[1], 0.0, f.0[3], f.0[4], 0.0, 0.0, 0.0, f33])
            }
        };
        let cauchy = f_push.push_forward_pk2_to_cauchy(pk2)?;
        Ok((cauchy, pk2, d))
    }
}

impl FiniteStrainConstitutiveModel for Ogden {
    fn id(&self) -> &str {
        OGDEN_PLUGIN_ID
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
        let scale = self
            .initial_shear_modulus()
            .max(self.initial_bulk_modulus());
        let (f33, _, _) =
            solve_hyperelastic_plane_stress(f, scale, "Ogden", |fe| self.evaluate_3d_point(fe))?;
        Ok(f33)
    }
}

impl ConstitutiveModel for Ogden {
    fn id(&self) -> &str {
        OGDEN_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout::stateless()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        let lin = SaintVenantKirchhoff::try_new(self.youngs_modulus(), self.poissons_ratio())?;
        lin.evaluate_batch(input, output)
    }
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
        MOONEY_RIVLIN_PLUGIN_ID | MOONEY_RIVLIN_PLUGIN_ALIAS => {
            Ok(Arc::new(MooneyRivlin::from_spec(spec)?))
        }
        YEOH_PLUGIN_ID | YEOH_PLUGIN_ALIAS => Ok(Arc::new(Yeoh::from_spec(spec)?)),
        OGDEN_PLUGIN_ID | OGDEN_PLUGIN_ALIAS => Ok(Arc::new(Ogden::from_spec(spec)?)),
        crate::j2_plastic::J2_PLASTIC_PLUGIN_ID | crate::j2_plastic::J2_PLASTIC_PLUGIN_ALIAS => {
            Ok(Arc::new(crate::j2_plastic::J2Plastic::from_spec(spec)?))
        }
        other => Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::InvalidMaterialParams,
            format!(
                "Material '{}' (plugin '{other}') does not implement FiniteStrainConstitutiveModel for NLGEOM (supported: mat.elastic, material.svk, material.neo_hookean, material.mooney_rivlin, material.yeoh, material.ogden, material.j2_plastic)",
                spec.name
            ),
        )),
    }
}

/// Static `PluginDescriptor` for `material.mooney_rivlin`.
pub fn mooney_rivlin_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        MOONEY_RIVLIN_PLUGIN_ID,
        "material",
        env!("CARGO_PKG_VERSION"),
        "Compressible Mooney-Rivlin hyperelastic model (W = C10*(I1_bar-3) + C01*(I2_bar-3) + (1/D1)*(J-1)^2)",
    );
    desc.provides = vec![
        "material".to_string(),
        "material.finite_strain".to_string(),
        MOONEY_RIVLIN_PLUGIN_ID.to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Compressible Mooney-Rivlin Hyperelastic Parameters",
        "type": "object",
        "required": ["C10", "C01", "D1"],
        "additionalProperties": true,
        "properties": {
            "C10": { "type": "number" },
            "C01": { "type": "number" },
            "D1": { "type": "number", "exclusiveMinimum": 0.0 }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Static `PluginDescriptor` for `material.yeoh`.
pub fn yeoh_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        YEOH_PLUGIN_ID,
        "material",
        env!("CARGO_PKG_VERSION"),
        "Compressible 3rd-order Yeoh hyperelastic model (W = sum C_i0*(I1_bar-3)^i + sum (1/D_i)*(J-1)^(2i))",
    );
    desc.provides = vec![
        "material".to_string(),
        "material.finite_strain".to_string(),
        YEOH_PLUGIN_ID.to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Compressible Yeoh Hyperelastic Parameters",
        "type": "object",
        "required": ["C10", "D1"],
        "additionalProperties": true,
        "properties": {
            "C10": { "type": "number", "exclusiveMinimum": 0.0 },
            "C20": { "type": "number", "default": 0.0 },
            "C30": { "type": "number", "default": 0.0 },
            "D1": { "type": "number", "exclusiveMinimum": 0.0 },
            "D2": { "type": "number", "minimum": 0.0, "default": 0.0 },
            "D3": { "type": "number", "minimum": 0.0, "default": 0.0 }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Static `PluginDescriptor` for `material.ogden`.
pub fn ogden_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        OGDEN_PLUGIN_ID,
        "material",
        env!("CARGO_PKG_VERSION"),
        "Compressible N-term Ogden hyperelastic model (W = sum (mu_p/alpha_p)*(sum lambda_bar_a^alpha_p - 3) + K/2*(J-1)^2)",
    );
    desc.provides = vec![
        "material".to_string(),
        "material.finite_strain".to_string(),
        OGDEN_PLUGIN_ID.to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Compressible N-Term Ogden Hyperelastic Parameters",
        "type": "object",
        "additionalProperties": true,
        "properties": {
            "K": { "type": "number", "exclusiveMinimum": 0.0 },
            "D1": { "type": "number", "exclusiveMinimum": 0.0 },
            "mu1": { "type": "number" },
            "alpha1": { "type": "number" }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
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
            let eig = continuum::symmetric_eigen_3x3(c_voigt).unwrap();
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
