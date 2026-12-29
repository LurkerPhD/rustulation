//! Anisotropic & orthotropic linear elastic constitutive models and exact 2D/3D Voigt rotations:
//! - `Orthotropic2D` (`mat.orthotropic2d` -> NASTRAN `MAT8`): 2D plane-stress orthotropic + transverse shear `diag(G1Z, G2Z)`.
//! - `Anisotropic2D` (`mat.anisotropic2d` -> NASTRAN `MAT2`): general symmetric 3×3 plane-stress constitutive matrix `G11..G33`.
//! - `Anisotropic3D` (`mat.anisotropic3d` -> NASTRAN `MAT9`): general symmetric 6×6 3D constitutive matrix `G11..G66`
//!   in NASTRAN / Rustulation Voigt order `[xx, yy, zz, xy, yz, zx]`.

use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::plugin::{CommSideEffect, PluginDescriptor, PluginLifecycle, ThreadSafety};
use kernel::telemetry::KernelResult;
use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    MaterialStateLayout, Stress,
};
pub use continuum::{
    rotate_shear_2x2, rotate_stiffness_2d, rotate_stiffness_3d, rotate_strain_3d_global_to_local,
    rotate_strain_3d_local_to_global, rotate_strain_vec_2d_mat_to_elem,
    rotate_stress_3d_local_to_global, rotate_stress_vec_2d, strain_transform_2d,
    strain_transform_3d_from_matrix, strain_transform_3d_global_to_local,
    strain_transform_3d_local_to_global,
};
use kits::diagnostics::{domain_error, DomainErrorCode};
use continuum::MaterialSpec;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::drucker_prager::{DruckerPrager, DRUCKER_PRAGER_PLUGIN_ID};
use crate::elastic::{Elastic, ELASTIC_PLUGIN_ID};
use crate::hyperelastic::{
    NeoHookean, SaintVenantKirchhoff, NEO_HOOKEAN_PLUGIN_ALIAS, NEO_HOOKEAN_PLUGIN_ID,
    SVK_PLUGIN_ALIAS, SVK_PLUGIN_ID,
};
use crate::j2_plastic::{J2Plastic, J2_PLASTIC_PLUGIN_ALIAS, J2_PLASTIC_PLUGIN_ID};

pub const ORTHOTROPIC2D_PLUGIN_ID: &str = "mat.orthotropic2d";
pub const ANISOTROPIC2D_PLUGIN_ID: &str = "mat.anisotropic2d";
pub const ANISOTROPIC3D_PLUGIN_ID: &str = "mat.anisotropic3d";

const DOMAIN_MATERIALS: &str = "plugin.materials";

// ============================================================================
// Orthotropic2D (MAT8)
// ============================================================================

/// 2D orthotropic plane-stress + transverse shear linear elastic material (`mat.orthotropic2d`, NASTRAN `MAT8`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Orthotropic2D {
    pub e1: f64,
    pub e2: f64,
    pub nu12: f64,
    pub g12: f64,
    pub g1z: f64,
    pub g2z: f64,
}

impl Orthotropic2D {
    /// Constructs a validated 2D orthotropic plane-stress material (`MAT8`).
    ///
    /// Per NASTRAN QRG, `g1z` and `g2z` default to `g12` when `None`.
    pub fn try_new(
        e1: f64,
        e2: f64,
        nu12: f64,
        g12: f64,
        g1z: Option<f64>,
        g2z: Option<f64>,
    ) -> KernelResult<Self> {
        let g1z_val = g1z.unwrap_or(g12);
        let g2z_val = g2z.unwrap_or(g12);
        for (name, val) in [
            ("E1", e1),
            ("E2", e2),
            ("nu12", nu12),
            ("G12", g12),
            ("G1Z", g1z_val),
            ("G2Z", g2z_val),
        ] {
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("MAT8 parameter '{name}' must be finite"),
                )
                .with_context_str("param", name));
            }
        }
        if e1 <= 0.0 || e2 <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("MAT8 moduli E1 ({e1}) and E2 ({e2}) must be strictly positive"),
            ));
        }
        if g12 < 0.0 || g1z_val < 0.0 || g2z_val < 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("MAT8 shear moduli G12 ({g12}), G1Z ({g1z_val}), G2Z ({g2z_val}) must be non-negative"),
            ));
        }
        let nu21 = nu12 * e2 / e1;
        let denom = 1.0 - nu12 * nu21;
        if denom <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MAT8 violates positive definiteness: 1 - nu12*nu21 = {denom} <= 0 (E1={e1}, E2={e2}, nu12={nu12})"
                ),
            ));
        }
        Ok(Self {
            e1,
            e2,
            nu12,
            g12,
            g1z: g1z_val,
            g2z: g2z_val,
        })
    }

    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let req = |key: &str| -> KernelResult<f64> {
            params.get(key).copied().ok_or_else(|| {
                domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("Missing required parameter '{key}' for {ORTHOTROPIC2D_PLUGIN_ID}"),
                )
                .with_context_str("param", key)
            })
        };
        let e1 = req("E1")?;
        let e2 = req("E2")?;
        let nu12 = params.get("nu12").or_else(|| params.get("NU12")).copied().unwrap_or(0.0);
        let g12 = req("G12")?;
        let g1z = params.get("G1Z").or_else(|| params.get("g1z")).copied();
        let g2z = params.get("G2Z").or_else(|| params.get("g2z")).copied();
        Self::try_new(e1, e2, nu12, g12, g1z, g2z)
    }

    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        if spec.model_plugin_id != ORTHOTROPIC2D_PLUGIN_ID {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets '{}', expected '{ORTHOTROPIC2D_PLUGIN_ID}'",
                    spec.name, spec.model_plugin_id
                ),
            ));
        }
        Self::from_params(&spec.params)
    }

    /// Exact plane-stress 3×3 stiffness matrix `Q` in material coordinates `[11, 22, 12]`.
    pub fn q_matrix(&self) -> [[f64; 3]; 3] {
        let nu21 = self.nu12 * self.e2 / self.e1;
        let denom = 1.0 - self.nu12 * nu21;
        let q11 = self.e1 / denom;
        let q22 = self.e2 / denom;
        let q12 = self.nu12 * self.e2 / denom;
        [[q11, q12, 0.0], [q12, q22, 0.0], [0.0, 0.0, self.g12]]
    }

    /// Transverse shear 2×2 modulus matrix `G_s = diag(G1Z, G2Z)` in material coordinates `[1z, 2z]`.
    pub fn transverse_shear_2x2(&self) -> [[f64; 2]; 2] {
        [[self.g1z, 0.0], [0.0, self.g2z]]
    }

    /// Embedded 6×6 plane-stress tangent in Voigt order `[xx, yy, zz, xy, yz, zx]`.
    pub fn tangent_plane_stress(&self) -> [f64; 36] {
        let q = self.q_matrix();
        let mut d = [0.0; 36];
        d[0] = q[0][0];
        d[1] = q[0][1];
        d[6] = q[1][0];
        d[7] = q[1][1];
        d[21] = q[2][2];
        d
    }
}

impl ConstitutiveModel for Orthotropic2D {
    fn id(&self) -> &str {
        ORTHOTROPIC2D_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout::stateless()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        validate_batch_buffers(self.id(), input, output)?;
        match input.mode {
            AnalysisMode::PlaneStress { thickness } => {
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Invalid PlaneStress thickness {thickness}"),
                    ));
                }
            }
            other => {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("{ORTHOTROPIC2D_PLUGIN_ID} (MAT8) supports PlaneStress only, got {other:?}"),
                ));
            }
        }
        let q = self.q_matrix();
        for (idx, eps) in input.strains.iter().enumerate() {
            if eps.0.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite strain at batch point {idx}"),
                ));
            }
            let s11 = q[0][0] * eps.0[0] + q[0][1] * eps.0[1];
            let s22 = q[1][0] * eps.0[0] + q[1][1] * eps.0[1];
            let s12 = q[2][2] * eps.0[3];
            output.stresses[idx] = Stress([s11, s22, 0.0, s12, 0.0, 0.0]);
        }
        if let Some(tangents) = output.tangents.as_deref_mut() {
            let d = self.tangent_plane_stress();
            for t in tangents.iter_mut() {
                *t = d;
            }
        }
        Ok(())
    }
}

// ============================================================================
// Anisotropic2D (MAT2)
// ============================================================================

/// 2D general symmetric anisotropic plane-stress constitutive model (`mat.anisotropic2d`, NASTRAN `MAT2`).
///
/// Permits arbitrary finite symmetric 3×3 matrices (including indefinite `PSHELL.MID4` coupling
/// matrices and upper-2×2-only `PSHELL.MID3` transverse shear matrices with `G33 == 0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Anisotropic2D {
    pub g: [[f64; 3]; 3],
}

impl Anisotropic2D {
    pub fn try_new(
        g11: f64,
        g12: f64,
        g13: f64,
        g22: f64,
        g23: f64,
        g33: f64,
    ) -> KernelResult<Self> {
        for (name, val) in [
            ("G11", g11),
            ("G12", g12),
            ("G13", g13),
            ("G22", g22),
            ("G23", g23),
            ("G33", g33),
        ] {
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("MAT2 parameter '{name}' must be finite"),
                )
                .with_context_str("param", name));
            }
        }
        Ok(Self {
            g: [[g11, g12, g13], [g12, g22, g23], [g13, g23, g33]],
        })
    }

    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let get = |k: &str| params.get(k).copied().unwrap_or(0.0);
        Self::try_new(
            get("G11"),
            get("G12"),
            get("G13"),
            get("G22"),
            get("G23"),
            get("G33"),
        )
    }

    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        if spec.model_plugin_id != ANISOTROPIC2D_PLUGIN_ID {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets '{}', expected '{ANISOTROPIC2D_PLUGIN_ID}'",
                    spec.name, spec.model_plugin_id
                ),
            ));
        }
        Self::from_params(&spec.params)
    }

    pub fn q_matrix(&self) -> [[f64; 3]; 3] {
        self.g
    }

    /// NASTRAN QRG `PSHELL` `MID3` transverse shear 2×2 matrix from `MAT2`: `[[G11, G12], [G12, G22]]`.
    pub fn transverse_shear_2x2(&self) -> [[f64; 2]; 2] {
        [[self.g[0][0], self.g[0][1]], [self.g[1][0], self.g[1][1]]]
    }

    pub fn tangent_plane_stress(&self) -> [f64; 36] {
        let g = &self.g;
        let mut d = [0.0; 36];
        const IDX: [usize; 3] = [0, 1, 3];
        for i in 0..3 {
            for j in 0..3 {
                d[6 * IDX[i] + IDX[j]] = g[i][j];
            }
        }
        d
    }
}

impl ConstitutiveModel for Anisotropic2D {
    fn id(&self) -> &str {
        ANISOTROPIC2D_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout::stateless()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        validate_batch_buffers(self.id(), input, output)?;
        match input.mode {
            AnalysisMode::PlaneStress { thickness } => {
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Invalid PlaneStress thickness {thickness}"),
                    ));
                }
            }
            other => {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("{ANISOTROPIC2D_PLUGIN_ID} (MAT2) supports PlaneStress only, got {other:?}"),
                ));
            }
        }
        let g = &self.g;
        for (idx, eps) in input.strains.iter().enumerate() {
            if eps.0.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite strain at batch point {idx}"),
                ));
            }
            let e = [eps.0[0], eps.0[1], eps.0[3]];
            let s0 = g[0][0] * e[0] + g[0][1] * e[1] + g[0][2] * e[2];
            let s1 = g[1][0] * e[0] + g[1][1] * e[1] + g[1][2] * e[2];
            let s2 = g[2][0] * e[0] + g[2][1] * e[1] + g[2][2] * e[2];
            output.stresses[idx] = Stress([s0, s1, 0.0, s2, 0.0, 0.0]);
        }
        if let Some(tangents) = output.tangents.as_deref_mut() {
            let d = self.tangent_plane_stress();
            for t in tangents.iter_mut() {
                *t = d;
            }
        }
        Ok(())
    }
}

// ============================================================================
// Anisotropic3D (MAT9)
// ============================================================================

/// 3D general symmetric anisotropic linear elastic constitutive model (`mat.anisotropic3d`, NASTRAN `MAT9`)
/// in Voigt order `[xx, yy, zz, xy, yz, zx]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Anisotropic3D {
    /// Symmetric 6×6 stiffness matrix stored as rows `d[i][j]`.
    pub d: [[f64; 6]; 6],
}

/// Canonical parameter keys for the 21 upper-triangular entries of NASTRAN `MAT9`.
pub const MAT9_UPPER_KEYS: [(usize, usize, &str); 21] = [
    (0, 0, "G11"),
    (0, 1, "G12"),
    (0, 2, "G13"),
    (0, 3, "G14"),
    (0, 4, "G15"),
    (0, 5, "G16"),
    (1, 1, "G22"),
    (1, 2, "G23"),
    (1, 3, "G24"),
    (1, 4, "G25"),
    (1, 5, "G26"),
    (2, 2, "G33"),
    (2, 3, "G34"),
    (2, 4, "G35"),
    (2, 5, "G36"),
    (3, 3, "G44"),
    (3, 4, "G45"),
    (3, 5, "G46"),
    (4, 4, "G55"),
    (4, 5, "G56"),
    (5, 5, "G66"),
];

impl Anisotropic3D {
    /// Constructs a validated 3D anisotropic constitutive matrix from its 21 upper-triangular
    /// entries `[G11..G16, G22..G26, G33..G36, G44..G46, G55..G56, G66]`.
    pub fn try_from_upper(upper: &[f64; 21]) -> KernelResult<Self> {
        let mut d = [[0.0; 6]; 6];
        for (idx, &(r, c, key)) in MAT9_UPPER_KEYS.iter().enumerate() {
            let v = upper[idx];
            if !v.is_finite() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("MAT9 parameter '{key}' must be finite"),
                )
                .with_context_str("param", key));
            }
            d[r][c] = v;
            d[c][r] = v;
        }
        Ok(Self { d })
    }

    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let mut upper = [0.0; 21];
        for (idx, &(_, _, key)) in MAT9_UPPER_KEYS.iter().enumerate() {
            upper[idx] = params.get(key).copied().unwrap_or(0.0);
        }
        Self::try_from_upper(&upper)
    }

    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        if spec.model_plugin_id != ANISOTROPIC3D_PLUGIN_ID {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets '{}', expected '{ANISOTROPIC3D_PLUGIN_ID}'",
                    spec.name, spec.model_plugin_id
                ),
            ));
        }
        Self::from_params(&spec.params)
    }

    pub fn tangent_3d(&self) -> [f64; 36] {
        let mut flat = [0.0; 36];
        for i in 0..6 {
            for j in 0..6 {
                flat[6 * i + j] = self.d[i][j];
            }
        }
        flat
    }

    /// Returns the 6×6 stiffness matrix rotated from local `basis = [e1, e2, e3]` into global Cartesian.
    pub fn tangent_3d_rotated(&self, basis: &[[f64; 3]; 3]) -> [f64; 36] {
        rotate_stiffness_3d(&self.tangent_3d(), basis)
    }
}

impl ConstitutiveModel for Anisotropic3D {
    fn id(&self) -> &str {
        ANISOTROPIC3D_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout::stateless()
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        validate_batch_buffers(self.id(), input, output)?;
        let d_full = self.tangent_3d();
        let d = match input.mode {
            AnalysisMode::Solid3D => d_full,
            AnalysisMode::PlaneStrain => {
                // Kinematic plane strain: ε_zz = γ_yz = γ_zx = 0; retain σ_zz = D[2,0]ε_xx + D[2,1]ε_yy + D[2,3]γ_xy
                let mut d_pe = [0.0; 36];
                for i in 0..6 {
                    for &j in &[0usize, 1, 3] {
                        d_pe[6 * i + j] = d_full[6 * i + j];
                    }
                }
                d_pe
            }
            AnalysisMode::PlaneStress { thickness } => {
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Invalid PlaneStress thickness {thickness}"),
                    ));
                }
                // Static condensation of out-of-plane components [2, 4, 5] if invertible
                let mut d_ps = [0.0; 36];
                const IN_P: [usize; 3] = [0, 1, 3];
                const OUT_P: [usize; 3] = [2, 4, 5];
                let mut d_oo = [[0.0; 3]; 3];
                let mut d_io = [[0.0; 3]; 3];
                let mut d_ii = [[0.0; 3]; 3];
                for a in 0..3 {
                    for b in 0..3 {
                        d_oo[a][b] = d_full[6 * OUT_P[a] + OUT_P[b]];
                        d_io[a][b] = d_full[6 * IN_P[a] + OUT_P[b]];
                        d_ii[a][b] = d_full[6 * IN_P[a] + IN_P[b]];
                    }
                }
                let q = if let Some(inv_oo) = invert_3x3(&d_oo) {
                    let mut tmp = [[0.0; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            for m in 0..3 {
                                tmp[a][b] += d_io[a][m] * inv_oo[m][b];
                            }
                        }
                    }
                    let mut q_cond = d_ii;
                    for a in 0..3 {
                        for b in 0..3 {
                            for m in 0..3 {
                                q_cond[a][b] -= tmp[a][m] * d_io[b][m];
                            }
                        }
                    }
                    q_cond
                } else {
                    d_ii
                };
                for a in 0..3 {
                    for b in 0..3 {
                        d_ps[6 * IN_P[a] + IN_P[b]] = q[a][b];
                    }
                }
                d_ps
            }
        };

        for (idx, eps) in input.strains.iter().enumerate() {
            if eps.0.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite strain at batch point {idx}"),
                ));
            }
            let mut s = [0.0; 6];
            for i in 0..6 {
                let mut acc = 0.0;
                for j in 0..6 {
                    acc += d[6 * i + j] * eps.0[j];
                }
                s[i] = acc;
            }
            output.stresses[idx] = Stress(s);
        }
        if let Some(tangents) = output.tangents.as_deref_mut() {
            for t in tangents.iter_mut() {
                *t = d;
            }
        }
        Ok(())
    }
}

fn invert_3x3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if !det.is_finite() || det.abs() <= 1e-30 {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some([
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}

fn validate_batch_buffers(
    id: &str,
    input: &ConstitutiveBatchInput<'_>,
    output: &mut ConstitutiveBatchOutput<'_>,
) -> KernelResult<()> {
    let n = input.strains.len();
    if output.stresses.len() != n {
        return Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::InvalidMaterialParams,
            format!("{id}: stress buffer length {} != strains length {n}", output.stresses.len()),
        ));
    }
    if let Some(tangents) = output.tangents.as_deref() {
        if tangents.len() != n {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("{id}: tangent buffer length {} != strains length {n}", tangents.len()),
            ));
        }
    }
    if let Some(committed) = input.committed_state {
        if !committed.is_empty() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Stateless {id} expects empty committed_state, got {}", committed.len()),
            ));
        }
    }
    if let Some(trial) = output.trial_state.as_deref() {
        if !trial.is_empty() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Stateless {id} expects empty trial_state, got {}", trial.len()),
            ));
        }
    }
    Ok(())
}

// ============================================================================
// Unified Material Factory & Plugin Descriptors
// ============================================================================

/// Instantiates any built-in `plugin-materials` constitutive model from a `MaterialSpec`.
pub fn constitutive_model_from_spec(spec: &MaterialSpec) -> KernelResult<Arc<dyn ConstitutiveModel>> {
    match spec.model_plugin_id.as_str() {
        ELASTIC_PLUGIN_ID => Ok(Arc::new(Elastic::from_spec(spec)?)),
        ORTHOTROPIC2D_PLUGIN_ID => Ok(Arc::new(Orthotropic2D::from_spec(spec)?)),
        ANISOTROPIC2D_PLUGIN_ID => Ok(Arc::new(Anisotropic2D::from_spec(spec)?)),
        ANISOTROPIC3D_PLUGIN_ID => Ok(Arc::new(Anisotropic3D::from_spec(spec)?)),
        DRUCKER_PRAGER_PLUGIN_ID => Ok(Arc::new(DruckerPrager::from_spec(spec)?)),
        J2_PLASTIC_PLUGIN_ID | J2_PLASTIC_PLUGIN_ALIAS => Ok(Arc::new(J2Plastic::from_spec(spec)?)),
        SVK_PLUGIN_ID | SVK_PLUGIN_ALIAS => Ok(Arc::new(SaintVenantKirchhoff::from_spec(spec)?)),
        NEO_HOOKEAN_PLUGIN_ID | NEO_HOOKEAN_PLUGIN_ALIAS => {
            Ok(Arc::new(NeoHookean::from_spec(spec)?))
        }
        crate::MOONEY_RIVLIN_PLUGIN_ID | crate::MOONEY_RIVLIN_PLUGIN_ALIAS => {
            Ok(Arc::new(crate::MooneyRivlin::from_spec(spec)?))
        }
        crate::YEOH_PLUGIN_ID | crate::YEOH_PLUGIN_ALIAS => {
            Ok(Arc::new(crate::Yeoh::from_spec(spec)?))
        }
        crate::OGDEN_PLUGIN_ID | crate::OGDEN_PLUGIN_ALIAS => {
            Ok(Arc::new(crate::Ogden::from_spec(spec)?))
        }
        crate::PRONY_VISCOELASTIC_PLUGIN_ID | crate::PRONY_VISCOELASTIC_PLUGIN_ALIAS => {
            Ok(Arc::new(crate::PronyViscoelastic::from_spec(spec)?))
        }
        crate::NORTON_BAILEY_CREEP_PLUGIN_ID | crate::NORTON_BAILEY_CREEP_PLUGIN_ALIAS => {
            Ok(Arc::new(crate::NortonBaileyCreep::from_spec(spec)?))
        }
        other => Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::InvalidMaterialParams,
            format!("Unsupported material plugin '{}' on MaterialSpec '{}'", other, spec.name),
        )
        .with_context_str("model_plugin_id", other)),
    }
}

pub fn orthotropic2d_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        ORTHOTROPIC2D_PLUGIN_ID,
        "material",
        crate::crate_version(),
        "2D orthotropic plane-stress + transverse shear linear elastic model (NASTRAN MAT8)",
    );
    desc.provides = vec![
        "material".to_string(),
        "constitutive_model".to_string(),
        "orthotropic_2d".to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "2D Orthotropic Linear Elastic Parameters (MAT8)",
        "type": "object",
        "required": ["E1", "E2", "G12"],
        "properties": {
            "E1": { "type": "number", "exclusiveMinimum": 0.0 },
            "E2": { "type": "number", "exclusiveMinimum": 0.0 },
            "nu12": { "type": "number" },
            "G12": { "type": "number", "minimum": 0.0 },
            "G1Z": { "type": "number", "minimum": 0.0 },
            "G2Z": { "type": "number", "minimum": 0.0 }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

pub fn anisotropic2d_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        ANISOTROPIC2D_PLUGIN_ID,
        "material",
        crate::crate_version(),
        "2D general symmetric anisotropic plane-stress linear elastic model (NASTRAN MAT2)",
    );
    desc.provides = vec![
        "material".to_string(),
        "constitutive_model".to_string(),
        "anisotropic_2d".to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "2D General Anisotropic Linear Elastic Parameters (MAT2)",
        "type": "object",
        "properties": {
            "G11": { "type": "number" },
            "G12": { "type": "number" },
            "G13": { "type": "number" },
            "G22": { "type": "number" },
            "G23": { "type": "number" },
            "G33": { "type": "number" }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

pub fn anisotropic3d_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        ANISOTROPIC3D_PLUGIN_ID,
        "material",
        crate::crate_version(),
        "3D general symmetric anisotropic linear elastic model (NASTRAN MAT9)",
    );
    desc.provides = vec![
        "material".to_string(),
        "constitutive_model".to_string(),
        "anisotropic_3d".to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "3D General Anisotropic Linear Elastic Parameters (MAT9)",
        "type": "object"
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
    use continuum::EngineeringStrain;
    use continuum::MaterialId;

    #[test]
    fn mat8_plane_stress_compliance_inverse_and_transverse_shear_defaults() {
        let spec = MaterialSpec {
            id: MaterialId(1),
            name: "carbon_epoxy".to_string(),
            model_plugin_id: ORTHOTROPIC2D_PLUGIN_ID.to_string(),
            params: BTreeMap::from([
                ("E1".to_string(), 1.5e11),
                ("E2".to_string(), 1.0e10),
                ("nu12".to_string(), 0.3),
                ("G12".to_string(), 5.0e9),
            ]),
            aliases: Vec::new(),
        };
        let m = Orthotropic2D::from_spec(&spec).unwrap();
        // G1Z/G2Z default to G12 when omitted
        assert_eq!(m.g1z, 5.0e9);
        assert_eq!(m.g2z, 5.0e9);
        let q = m.q_matrix();
        let nu21 = 0.3 * 1.0e10 / 1.5e11;
        let d = 1.0 - 0.3 * nu21;
        assert!((q[0][0] - 1.5e11 / d).abs() < 1e-3);
        assert!((q[1][1] - 1.0e10 / d).abs() < 1e-3);
        assert!((q[0][1] - 0.3 * 1.0e10 / d).abs() < 1e-3);
        assert!((q[2][2] - 5.0e9).abs() < 1e-3);

        // Isotropic limit matches Elastic PlaneStress
        let iso_m8 =
            Orthotropic2D::try_new(200e9, 200e9, 0.25, 80e9, Some(80e9), Some(80e9)).unwrap();
        let iso_m1 = Elastic::try_new(200e9, 0.25).unwrap();
        let eps = [EngineeringStrain::from_components(1e-3, -3e-4, 0.0, 5e-4, 0.0, 0.0)];
        let mut s1 = [Stress::ZERO];
        let mut s2 = [Stress::ZERO];
        let inp = ConstitutiveBatchInput {
            mode: AnalysisMode::PlaneStress { thickness: 1.0 },
            strains: &eps,
            committed_state: None,
        };
        iso_m8
            .evaluate_batch(&inp, &mut ConstitutiveBatchOutput { stresses: &mut s1, tangents: None, trial_state: None })
            .unwrap();
        iso_m1
            .evaluate_batch(&inp, &mut ConstitutiveBatchOutput { stresses: &mut s2, tangents: None, trial_state: None })
            .unwrap();
        for k in 0..6 {
            assert!((s1[0].0[k] - s2[0].0[k]).abs() < 1e-6);
        }
    }

    #[test]
    fn mat2_and_mat9_rotation_invariance_and_factory_dispatch() {
        // 2D rotation energy invariance: eps_e^T Q_rot eps_e == eps_m^T Q eps_m
        let q = [[1.5e11, 3.0e9, 1.2e9], [3.0e9, 1.0e10, -0.8e9], [1.2e9, -0.8e9, 5.0e9]];
        let theta = 37.0_f64.to_radians();
        let q_bar = rotate_stiffness_2d(&q, theta);
        let q_back = rotate_stiffness_2d(&q_bar, -theta);
        for i in 0..3 {
            for j in 0..3 {
                assert!((q[i][j] - q_back[i][j]).abs() < 1e-2);
            }
        }

        // 3D MAT9 rotation round-trip Q then Q^T restores D identically
        let d_rows: [[f64; 6]; 6] = [
            [2.0e11, 0.4e11, 0.3e11, 0.1e11, 0.0, 0.05e11],
            [0.4e11, 1.2e11, 0.2e11, 0.0, 0.03e11, 0.0],
            [0.3e11, 0.2e11, 0.9e11, 0.0, 0.0, 0.0],
            [0.1e11, 0.0, 0.0, 0.5e11, 0.02e11, 0.0],
            [0.0, 0.03e11, 0.0, 0.02e11, 0.4e11, 0.0],
            [0.05e11, 0.0, 0.0, 0.0, 0.0, 0.35e11],
        ];
        let mut d_flat = [0.0_f64; 36];
        for i in 0..6 {
            for j in 0..6 {
                d_flat[i * 6 + j] = d_rows[i][j];
            }
        }
        // Arbitrary orthonormal basis
        let a = 0.7_f64;
        let b = 0.4_f64;
        let basis = [
            [a.cos() * b.cos(), a.sin() * b.cos(), b.sin()],
            [-a.sin(), a.cos(), 0.0],
            [-a.cos() * b.sin(), -a.sin() * b.sin(), b.cos()],
        ];
        let basis_t = [
            [basis[0][0], basis[1][0], basis[2][0]],
            [basis[0][1], basis[1][1], basis[2][1]],
            [basis[0][2], basis[1][2], basis[2][2]],
        ];
        let d_rot = rotate_stiffness_3d(&d_flat, &basis);
        let d_back = rotate_stiffness_3d(&d_rot, &basis_t);
        for idx in 0..36 {
            assert!((d_flat[idx] - d_back[idx]).abs() < 1e-2);
        }

        // Factory dispatch creates Anisotropic2D and Anisotropic3D cleanly
        let mat2_spec = MaterialSpec {
            id: MaterialId(2),
            name: "m2".into(),
            model_plugin_id: ANISOTROPIC2D_PLUGIN_ID.into(),
            params: BTreeMap::from([
                ("G11".into(), 1.0e10),
                ("G22".into(), -1.0e10), // indefinite MID4 legal!
            ]),
            aliases: vec![],
        };
        assert!(constitutive_model_from_spec(&mat2_spec).is_ok());

        let mat9_spec = MaterialSpec {
            id: MaterialId(3),
            name: "m9".into(),
            model_plugin_id: ANISOTROPIC3D_PLUGIN_ID.into(),
            params: BTreeMap::from([
                ("G11".into(), 2.0e11),
                ("G22".into(), 1.0e11),
                ("G33".into(), 0.8e11),
                ("G44".into(), 0.5e11),
                ("G55".into(), 0.4e11),
                ("G66".into(), 0.3e11),
            ]),
            aliases: vec![],
        };
        assert!(constitutive_model_from_spec(&mat9_spec).is_ok());
    }
}
