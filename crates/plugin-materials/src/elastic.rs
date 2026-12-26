//! Isotropic linear elastic constitutive model (`mat.elastic`).

use std::collections::BTreeMap;

use kernel::plugin::{CommSideEffect, PluginDescriptor, PluginLifecycle, ThreadSafety};
use kernel::telemetry::KernelResult;
use kits::continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, MaterialStateLayout, Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode};
use kits::variational::MaterialSpec;
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Plugin registry identifier for the isotropic linear elastic model.
pub const ELASTIC_PLUGIN_ID: &str = "mat.elastic";

const DOMAIN_MATERIALS: &str = "plugin.materials";

/// Isotropic linear elastic constitutive model (`E > 0`, `-1 < nu < 0.5`).
///
/// Follows the framework-wide tension-positive continuum convention with 6-component
/// Voigt ordering `[xx, yy, zz, xy, yz, zx]` and engineering shear strains `γ_ij = 2 ε_ij`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Elastic {
    e: f64,
    nu: f64,
}

impl Elastic {
    /// Constructs a validated isotropic linear elastic material.
    ///
    /// Enforces finite `E > 0` and `-1 < nu < 0.5` (thermodynamic stability for isotropic solids).
    pub fn try_new(e: f64, nu: f64) -> KernelResult<Self> {
        if !e.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Young's modulus E must be finite",
            )
            .with_context_str("param", "E"));
        }
        if !nu.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Poisson's ratio nu must be finite",
            )
            .with_context_str("param", "nu"));
        }
        if e <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Young's modulus E must be strictly positive, got {e}"),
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
        Ok(Self { e, nu })
    }

    /// Constructs `Elastic` from a parameter map (accepting `"E"` / `"youngs_modulus"` and `"nu"` / `"poissons_ratio"`).
    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let e = params
            .get("E")
            .or_else(|| params.get("e"))
            .or_else(|| params.get("youngs_modulus"))
            .copied()
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    "Missing required parameter 'E' for mat.elastic",
                )
                .with_context_str("param", "E")
            })?;
        let nu = params
            .get("nu")
            .or_else(|| params.get("poissons_ratio"))
            .copied()
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    "Missing required parameter 'nu' for mat.elastic",
                )
                .with_context_str("param", "nu")
            })?;
        Self::try_new(e, nu)
    }

    /// Constructs `Elastic` from a `CaseIR` `MaterialSpec`.
    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        if spec.model_plugin_id != ELASTIC_PLUGIN_ID {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets plugin '{}', expected '{}'",
                    spec.name, spec.model_plugin_id, ELASTIC_PLUGIN_ID
                ),
            )
            .with_context_str("model_plugin_id", &spec.model_plugin_id));
        }
        Self::from_params(&spec.params)
    }

    /// Returns the static `PluginDescriptor` for `mat.elastic` with JSON Schema bounds.
    pub fn descriptor() -> PluginDescriptor {
        elastic_plugin_descriptor()
    }

    pub fn youngs_modulus(&self) -> f64 {
        self.e
    }

    pub fn poissons_ratio(&self) -> f64 {
        self.nu
    }

    /// Shear modulus `G = μ = E / (2 (1 + ν))`.
    pub fn shear_modulus(&self) -> f64 {
        self.e / (2.0 * (1.0 + self.nu))
    }

    /// Bulk modulus `K = E / (3 (1 - 2 ν))`.
    pub fn bulk_modulus(&self) -> f64 {
        self.e / (3.0 * (1.0 - 2.0 * self.nu))
    }

    /// First Lamé parameter `λ = E ν / ((1 + ν)(1 - 2 ν))`.
    pub fn lame_lambda(&self) -> f64 {
        self.e * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
    }

    /// Second Lamé parameter `μ = G = E / (2 (1 + ν))`.
    pub fn lame_mu(&self) -> f64 {
        self.shear_modulus()
    }

    /// Exact 6x6 symmetric isotropic elastic tangent `∂σ/∂ε^eng` (row-major) for `Solid3D`.
    pub fn tangent_3d(&self) -> [f64; 36] {
        let lam = self.lame_lambda();
        let g = self.shear_modulus();
        let c11 = lam + 2.0 * g;
        let mut d = [0.0; 36];
        // Rows 0..3: normal components [xx, yy, zz]
        d[0] = c11;
        d[1] = lam;
        d[2] = lam;
        d[6] = lam;
        d[7] = c11;
        d[8] = lam;
        d[12] = lam;
        d[13] = lam;
        d[14] = c11;
        // Rows 3..6: engineering shear components [xy, yz, zx]
        d[21] = g;
        d[28] = g;
        d[35] = g;
        d
    }

    /// Exact 6x6 plane-stress tangent `∂σ/∂ε^eng` (row-major) with `σ_zz = τ_yz = τ_zx = 0`.
    pub fn tangent_plane_stress(&self) -> [f64; 36] {
        let c = self.e / (1.0 - self.nu * self.nu);
        let c_nu = c * self.nu;
        let g = self.shear_modulus();
        let mut d = [0.0; 36];
        d[0] = c;
        d[1] = c_nu;
        d[6] = c_nu;
        d[7] = c;
        d[21] = g;
        d
    }

    /// Exact 6x6 plane-strain tangent `∂σ/∂ε^eng` (row-major) under kinematic plane strain
    /// (`ε_zz = γ_yz = γ_zx = 0`), preserving `σ_zz = λ(ε_xx + ε_yy) = ν(σ_xx + σ_yy)`.
    pub fn tangent_plane_strain(&self) -> [f64; 36] {
        let lam = self.lame_lambda();
        let g = self.shear_modulus();
        let c11 = lam + 2.0 * g;
        let mut d = [0.0; 36];
        // σ_xx = c11 ε_xx + lam ε_yy
        d[0] = c11;
        d[1] = lam;
        // σ_yy = lam ε_xx + c11 ε_yy
        d[6] = lam;
        d[7] = c11;
        // σ_zz = lam ε_xx + lam ε_yy = nu (σ_xx + σ_yy)
        d[12] = lam;
        d[13] = lam;
        // τ_xy = G γ_xy
        d[21] = g;
        d
    }

    /// Returns the 6x6 consistent tangent `∂σ/∂ε^eng` for the requested `AnalysisMode`.
    pub fn tangent_matrix(&self, mode: AnalysisMode) -> KernelResult<[f64; 36]> {
        validate_mode(mode)?;
        Ok(match mode {
            AnalysisMode::PlaneStress { .. } => self.tangent_plane_stress(),
            AnalysisMode::PlaneStrain => self.tangent_plane_strain(),
            AnalysisMode::Solid3D => self.tangent_3d(),
        })
    }

    /// Returns the symmetric 3x3 in-plane constitutive matrix for `[xx, yy, xy]`.
    pub fn tangent_2d_in_plane(&self, mode: AnalysisMode) -> KernelResult<[[f64; 3]; 3]> {
        validate_mode(mode)?;
        match mode {
            AnalysisMode::PlaneStress { .. } => {
                let c = self.e / (1.0 - self.nu * self.nu);
                let g = self.shear_modulus();
                Ok([
                    [c, c * self.nu, 0.0],
                    [c * self.nu, c, 0.0],
                    [0.0, 0.0, g],
                ])
            }
            AnalysisMode::PlaneStrain => {
                let lam = self.lame_lambda();
                let g = self.shear_modulus();
                let c11 = lam + 2.0 * g;
                Ok([[c11, lam, 0.0], [lam, c11, 0.0], [0.0, 0.0, g]])
            }
            AnalysisMode::Solid3D => Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                "tangent_2d_in_plane is only defined for PlaneStress and PlaneStrain modes",
            )),
        }
    }

    /// Evaluates the stress tensor for a single point in the specified `AnalysisMode`.
    pub fn evaluate_point(
        &self,
        mode: AnalysisMode,
        strain: EngineeringStrain,
    ) -> KernelResult<Stress> {
        validate_mode(mode)?;
        if strain.0.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "Non-finite strain component passed to Elastic::evaluate_point",
            ));
        }
        Ok(self.stress_unchecked(mode, strain))
    }

    #[inline]
    fn stress_unchecked(&self, mode: AnalysisMode, strain: EngineeringStrain) -> Stress {
        let [exx, eyy, ezz, gxy, gyz, gzx] = strain.0;
        match mode {
            AnalysisMode::PlaneStress { .. } => {
                let c = self.e / (1.0 - self.nu * self.nu);
                let g = self.shear_modulus();
                Stress([
                    c * (exx + self.nu * eyy),
                    c * (self.nu * exx + eyy),
                    0.0,
                    g * gxy,
                    0.0,
                    0.0,
                ])
            }
            AnalysisMode::PlaneStrain => {
                let lam = self.lame_lambda();
                let g = self.shear_modulus();
                let c11 = lam + 2.0 * g;
                let sxx = c11 * exx + lam * eyy;
                let syy = lam * exx + c11 * eyy;
                // True plane-strain out-of-plane stress: σ_zz = λ(ε_xx + ε_yy) = ν(σ_xx + σ_yy).
                let szz = lam * (exx + eyy);
                Stress([sxx, syy, szz, g * gxy, 0.0, 0.0])
            }
            AnalysisMode::Solid3D => {
                let lam = self.lame_lambda();
                let g = self.shear_modulus();
                let c11 = lam + 2.0 * g;
                Stress([
                    c11 * exx + lam * (eyy + ezz),
                    lam * exx + c11 * eyy + lam * ezz,
                    lam * (exx + eyy) + c11 * ezz,
                    g * gxy,
                    g * gyz,
                    g * gzx,
                ])
            }
        }
    }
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

impl ConstitutiveModel for Elastic {
    fn id(&self) -> &str {
        ELASTIC_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout::stateless()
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
                    "Elastic::evaluate_batch stress buffer length {} != strains length {}",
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
                        "Elastic::evaluate_batch tangent buffer length {} != strains length {}",
                        tangents.len(),
                        n
                    ),
                ));
            }
        }
        if let Some(committed) = input.committed_state {
            if !committed.is_empty() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "Stateless Elastic model expects empty committed_state, got length {}",
                        committed.len()
                    ),
                ));
            }
        }
        if let Some(trial) = output.trial_state.as_deref() {
            if !trial.is_empty() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "Stateless Elastic model expects empty trial_state, got length {}",
                        trial.len()
                    ),
                ));
            }
        }

        for (idx, strain) in input.strains.iter().enumerate() {
            if strain.0.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite strain component at batch point {idx}"),
                )
                .with_context_usize("point_index", idx));
            }
            output.stresses[idx] = self.stress_unchecked(input.mode, *strain);
        }

        if let Some(tangents) = output.tangents.as_deref_mut() {
            let d = self.tangent_matrix(input.mode)?;
            for t in tangents.iter_mut() {
                *t = d;
            }
        }

        Ok(())
    }
}

/// Builds the static `PluginDescriptor` for `mat.elastic` with JSON Schema parameter bounds.
pub fn elastic_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        ELASTIC_PLUGIN_ID,
        "material",
        crate::crate_version(),
        "Isotropic linear elastic constitutive model supporting PlaneStress, PlaneStrain, and Solid3D",
    );
    desc.provides = vec![
        "material".to_string(),
        "constitutive_model".to_string(),
        "linear_elastic".to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Isotropic Linear Elastic Parameters",
        "type": "object",
        "required": ["E", "nu"],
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
            }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}
