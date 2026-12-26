//! Format-agnostic `CaseIR` with three-level `Element -> Property/Section -> Material`
//! hierarchy, general linear constraints `Cu = g` (`Cs` vs `Cm`), and explicit separation
//! between `IndependentLoadCase` and `SequentialStep`.

use std::collections::BTreeMap;

use kernel::telemetry::KernelResult;
use serde::{Deserialize, Serialize};

use crate::continuum::AnalysisMode;
use crate::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use crate::variational::dof::{ConstraintId, DofKind};
use crate::variational::mesh::{ElemId, MaterialId, MeshIR, NodeId, PropertyId};

/// Declarative material definition referenced by `PropertySpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialSpec {
    pub id: MaterialId,
    pub name: String,
    pub model_plugin_id: String,
    pub params: BTreeMap<String, f64>,
    pub aliases: Vec<String>,
}

fn default_one() -> f64 {
    1.0
}

fn default_shear_thickness_ratio() -> f64 {
    5.0 / 6.0
}

fn default_k6rot() -> f64 {
    100.0
}

/// Section definition carried by `PropertySpec`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SectionSpec {
    Solid2DPlaneStress {
        thickness: f64,
    },
    Solid2DPlaneStrain,
    Solid3D,
    Shell {
        thickness: f64,
        /// Optional membrane material ID (`PSHELL` `MID1`). `None` with `bending_material_id: Some(_)`
        /// models a pure bending plate with zero membrane stiffness.
        #[serde(default)]
        membrane_material_id: Option<MaterialId>,
        /// Optional bending material ID (`PSHELL` `MID2`). `None` = membrane-only shell.
        #[serde(default)]
        bending_material_id: Option<MaterialId>,
        /// Bending moment of inertia ratio `12I / T^3` (default `1.0`).
        #[serde(default = "default_one")]
        bending_inertia_ratio: f64,
        /// Optional transverse shear material ID (`PSHELL` `MID3`).
        /// `None` = Kirchhoff thin-plate limit; `Some(id)` = Mindlin-Reissner shear flexibility.
        #[serde(default)]
        shear_material_id: Option<MaterialId>,
        /// Transverse shear thickness ratio `TS / T` (default `5.0 / 6.0`).
        #[serde(default = "default_shear_thickness_ratio")]
        shear_thickness_ratio: f64,
        /// Bottom fiber distance `Z1` for stress recovery (default `-T/2`).
        #[serde(default)]
        z1: Option<f64>,
        /// Top fiber distance `Z2` for stress recovery (default `+T/2`).
        #[serde(default)]
        z2: Option<f64>,
        /// Drilling stiffness scaling factor (`PARAM,K6ROT`, default `100.0`).
        #[serde(default = "default_k6rot")]
        k6rot: f64,
        /// Mid-surface normal offset `ZOFFS` along element `+e3` (default `0.0`).
        #[serde(default)]
        z_offset: f64,
    },
    /// 2-node 3D axial + torsional rod (`CROD` / `CONROD` + `PROD`).
    Rod {
        area: f64,
        #[serde(default)]
        torsional_constant: f64,
        #[serde(default)]
        stress_coeff_c: f64,
        #[serde(default)]
        nsm: f64,
    },
    /// 2-node 3D Euler-Bernoulli / Timoshenko beam (`CBAR` / `CBEAM` + `PBAR`/`PBARL`/`PBEAM`/`PBEAML`).
    ///
    /// NASTRAN QRG Plane 1/2 convention:
    /// - `iy` = `I1`: area moment of inertia for bending in Plane 1 (`e1-e2` plane, about `e3`).
    /// - `iz` = `I2`: area moment of inertia for bending in Plane 2 (`e1-e3` plane, about `e2`).
    /// - `j` = `J`: torsional constant.
    /// - `i12` = `I12`: product of inertia (`∫ y z dA`, default `0.0`).
    /// - `k1`, `k2`: Timoshenko shear area factors `K1`, `K2` (`None` = Euler-Bernoulli rigid shear).
    /// - `nsm`: non-structural mass per unit length.
    Beam {
        area: f64,
        iy: f64,
        iz: f64,
        #[serde(default)]
        j: f64,
        #[serde(default)]
        i12: f64,
        #[serde(default)]
        k1: Option<f64>,
        #[serde(default)]
        k2: Option<f64>,
        #[serde(default)]
        nsm: f64,
    },
}

impl SectionSpec {
    /// Convenience constructor for a uniform Euler-Bernoulli / Timoshenko 3D beam.
    pub fn beam(
        area: f64,
        i1: f64,
        i2: f64,
        j: f64,
        i12: f64,
        k1: Option<f64>,
        k2: Option<f64>,
        nsm: f64,
    ) -> Self {
        Self::Beam {
            area,
            iy: i1,
            iz: i2,
            j,
            i12,
            k1,
            k2,
            nsm,
        }
    }

    /// Convenience constructor for a 3D axial + torsional rod.
    pub fn rod(area: f64, torsional_constant: f64, stress_coeff_c: f64, nsm: f64) -> Self {
        Self::Rod {
            area,
            torsional_constant,
            stress_coeff_c,
            nsm,
        }
    }

    /// Convenience constructor for a standard isotropic Mindlin-Reissner bending shell
    /// (`MID1 = MID2 = MID3 = mat_id`, `12I/T^3 = 1.0`, `TS/T = 5/6`, `K6ROT = 100.0`).
    pub fn shell_mindlin(thickness: f64, mat_id: MaterialId) -> Self {
        Self::Shell {
            thickness,
            membrane_material_id: Some(mat_id),
            bending_material_id: Some(mat_id),
            bending_inertia_ratio: 1.0,
            shear_material_id: Some(mat_id),
            shear_thickness_ratio: 5.0 / 6.0,
            z1: None,
            z2: None,
            k6rot: 100.0,
            z_offset: 0.0,
        }
    }

    /// Convenience constructor for a Kirchhoff thin-plate bending shell (`MID3 = None`).
    pub fn shell_kirchhoff(thickness: f64, mat_id: MaterialId) -> Self {
        Self::Shell {
            thickness,
            membrane_material_id: Some(mat_id),
            bending_material_id: Some(mat_id),
            bending_inertia_ratio: 1.0,
            shear_material_id: None,
            shear_thickness_ratio: 5.0 / 6.0,
            z1: None,
            z2: None,
            k6rot: 100.0,
            z_offset: 0.0,
        }
    }

    /// Returns `true` when this section defines a 3D 6-DOF bending shell element.
    pub fn is_bending_shell(&self) -> bool {
        matches!(
            self,
            Self::Shell {
                bending_material_id: Some(_),
                ..
            }
        )
    }

    /// Returns `true` for any `SectionSpec::Shell` variant (membrane-only or bending).
    pub fn is_shell(&self) -> bool {
        matches!(self, Self::Shell { .. })
    }

    /// Returns `true` for `SectionSpec::Beam`.
    pub fn is_beam(&self) -> bool {
        matches!(self, Self::Beam { .. })
    }

    /// Returns `true` for `SectionSpec::Rod`.
    pub fn is_rod(&self) -> bool {
        matches!(self, Self::Rod { .. })
    }

    /// Returns `true` for 1D structural sections (`SectionSpec::Rod` or `SectionSpec::Beam`).
    pub fn is_1d(&self) -> bool {
        self.is_beam() || self.is_rod()
    }

    pub fn analysis_mode(&self) -> Option<AnalysisMode> {
        match *self {
            Self::Solid2DPlaneStress { thickness } => Some(AnalysisMode::PlaneStress { thickness }),
            Self::Solid2DPlaneStrain => Some(AnalysisMode::PlaneStrain),
            Self::Solid3D => Some(AnalysisMode::Solid3D),
            Self::Shell { .. } | Self::Rod { .. } | Self::Beam { .. } => None,
        }
    }
}

/// Intermediate property linking element blocks to section and material definitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PropertySpec {
    pub id: PropertyId,
    pub name: String,
    pub material_id: MaterialId,
    pub section: SectionSpec,
    pub aliases: Vec<String>,
}

/// Distinguishes support rows (`Cs`) from internal multi-point constraint rows (`Cm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConstraintRowKind {
    /// External support / boundary condition row (`C_s u = g_s`).
    Support,
    /// Internal coupling row such as MPC / RBE2 / RBE3 / Periodic (`C_m u = g_m`).
    InternalMpc,
}

/// Single linear term `coeff * u(node, dof)` in a constraint row.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConstraintTerm {
    pub node: NodeId,
    pub dof: DofKind,
    pub coeff: f64,
}

/// General linear constraint equation `Σ coeff_k u_k = rhs`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearConstraintRow {
    pub id: ConstraintId,
    pub kind: ConstraintRowKind,
    pub terms: Vec<ConstraintTerm>,
    pub rhs: f64,
    pub label: Option<String>,
}

/// Named collection of general linear constraints (`C u = g`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ConstraintSet {
    pub id: u32,
    pub name: String,
    pub rows: Vec<LinearConstraintRow>,
}

impl ConstraintSet {
    pub fn new(id: u32, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            rows: Vec::new(),
        }
    }

    pub fn add_spc(
        &mut self,
        id: ConstraintId,
        node: NodeId,
        dof: DofKind,
        prescribed_value: f64,
    ) {
        self.rows.push(LinearConstraintRow {
            id,
            kind: ConstraintRowKind::Support,
            terms: vec![ConstraintTerm {
                node,
                dof,
                coeff: 1.0,
            }],
            rhs: prescribed_value,
            label: None,
        });
    }

    pub fn support_rows(&self) -> impl Iterator<Item = &LinearConstraintRow> {
        self.rows
            .iter()
            .filter(|r| r.kind == ConstraintRowKind::Support)
    }

    pub fn mpc_rows(&self) -> impl Iterator<Item = &LinearConstraintRow> {
        self.rows
            .iter()
            .filter(|r| r.kind == ConstraintRowKind::InternalMpc)
    }
}

/// Nodal concentrated force/moment load.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NodalLoad {
    pub node: NodeId,
    pub dof: DofKind,
    pub value: f64,
}

/// Distributed traction vector on a canonical element face/edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurfaceTraction {
    pub elem: ElemId,
    pub face_idx: usize,
    pub traction: [f64; 3],
}

/// Corner-varying distributed traction vectors `[t_0, ..., t_{k-1}]` on a canonical
/// element face/edge, interpolated isoparametrically over the face's corner vertices
/// (`2` for 2D edges, `3` for 3D triangular faces, `4` for 3D quadrilateral faces;
/// quadratic faces may also supply full face nodal tractions of length `3`, `6`, or `8`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaryingSurfaceTraction {
    pub elem: ElemId,
    pub face_idx: usize,
    pub corner_tractions: Vec<[f64; 3]>,
}

/// Body force per unit volume.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BodyForce {
    pub property_id: Option<PropertyId>,
    pub force_per_vol: [f64; 3],
}

/// Direction and reference frame of a 1D `PLOAD1` distributed/concentrated beam load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LineLoadType {
    Fx,
    Fy,
    Fz,
    Fxe,
    Fye,
    Fze,
    Mx,
    My,
    Mz,
    Mxe,
    Mye,
    Mze,
}

/// Position and intensity scaling convention of a 1D `PLOAD1` load.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LineLoadScale {
    /// Actual distance along element axis (`0 <= x <= L`), intensity per unit element length.
    Le,
    /// Fractional distance along element axis (`0 <= x <= 1`), intensity per unit element length.
    Fr,
    /// Actual distance along projected length, intensity per unit projected length.
    Lepr,
    /// Fractional distance along element axis (`0 <= x <= 1`), intensity per unit projected length.
    Frpr,
}

/// Distributed (trapezoidal) or concentrated line load on a 1D `CBAR`/`CBEAM` element (`PLOAD1`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LineDistributedLoad {
    pub elem: ElemId,
    pub load_type: LineLoadType,
    pub scale: LineLoadScale,
    pub x1: f64,
    pub p1: f64,
    /// When `None`, represents a concentrated force/moment `p1` at position `x1`.
    pub x2: Option<f64>,
    pub p2: f64,
}

/// Named load set.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LoadSet {
    pub id: u32,
    pub name: String,
    pub nodal_loads: Vec<NodalLoad>,
    pub tractions: Vec<SurfaceTraction>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub varying_tractions: Vec<VaryingSurfaceTraction>,
    pub body_forces: Vec<BodyForce>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub line_loads: Vec<LineDistributedLoad>,
}

/// Inheritance rule for loads or constraints in a `SequentialStep`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepInheritance {
    Inherit,
    Replace,
    Clear,
}

/// Independent load case expanding from a common base state (e.g. NASTRAN `SUBCASE`).
///
/// Independent load cases NEVER inherit converged state history from each other.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndependentLoadCase {
    pub id: u32,
    pub name: String,
    pub load_set_id: Option<u32>,
    pub constraint_set_id: Option<u32>,
}

/// History-dependent sequential analysis step (e.g. Abaqus `*STEP` / `SOL 106`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SequentialStep {
    pub id: u32,
    pub name: String,
    pub parent_step_id: Option<u32>,
    pub load_policy: StepInheritance,
    pub load_set_id: Option<u32>,
    pub constraint_policy: StepInheritance,
    pub constraint_set_id: Option<u32>,
}

/// Explicitly distinguishes independent load cases from history-inheriting sequential steps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnalysisSequence {
    IndependentCases(Vec<IndependentLoadCase>),
    SequentialSteps(Vec<SequentialStep>),
}

/// Complete format-agnostic CAE model and analysis description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseIR {
    pub name: String,
    pub mesh: MeshIR,
    pub materials: BTreeMap<MaterialId, MaterialSpec>,
    pub properties: BTreeMap<PropertyId, PropertySpec>,
    pub load_sets: BTreeMap<u32, LoadSet>,
    pub constraint_sets: BTreeMap<u32, ConstraintSet>,
    pub analysis: AnalysisSequence,
    /// Optional format-specific audit/comment metadata ignored by numerical solvers.
    pub metadata: BTreeMap<String, String>,
    /// Case-level automatic single-point constraint flag (e.g. NASTRAN `PARAM,AUTOSPC,YES|NO`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_spc: Option<bool>,
    /// Optional singularity stiffness ratio threshold (e.g. NASTRAN `PARAM,EPZERO`, default `1e-8`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auto_spc_eps: Option<f64>,
}

impl CaseIR {
    /// Validates mesh integrity and `Element -> Property -> Material` / case references.
    pub fn validate(&self) -> KernelResult<()> {
        self.mesh.validate()?;

        for block in &self.mesh.blocks {
            let prop = self.properties.get(&block.property_id).ok_or_else(|| {
                domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Element block references missing PropertyId {:?}", block.property_id),
                )
            })?;
            if !self.materials.contains_key(&prop.material_id) {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "Property {:?} references missing MaterialId {:?}",
                        prop.id, prop.material_id
                    ),
                ));
            }
            if let SectionSpec::Shell {
                thickness,
                membrane_material_id,
                bending_material_id,
                bending_inertia_ratio,
                shear_material_id,
                shear_thickness_ratio,
                k6rot,
                z_offset,
                ..
            } = prop.section
            {
                if !thickness.is_finite() || thickness <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Shell Property {:?} has invalid thickness {}", prop.id, thickness),
                    ));
                }
                if !bending_inertia_ratio.is_finite() || bending_inertia_ratio < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!(
                            "Shell Property {:?} has invalid bending_inertia_ratio {}",
                            prop.id, bending_inertia_ratio
                        ),
                    ));
                }
                if !shear_thickness_ratio.is_finite() || shear_thickness_ratio < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!(
                            "Shell Property {:?} has invalid shear_thickness_ratio {}",
                            prop.id, shear_thickness_ratio
                        ),
                    ));
                }
                if !k6rot.is_finite() || k6rot < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Shell Property {:?} has invalid k6rot {}", prop.id, k6rot),
                    ));
                }
                if !z_offset.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("Shell Property {:?} has non-finite z_offset", prop.id),
                    ));
                }
                for extra_mid in [membrane_material_id, bending_material_id, shear_material_id]
                    .into_iter()
                    .flatten()
                {
                    if !self.materials.contains_key(&extra_mid) {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidMaterialParams,
                            format!(
                                "Shell Property {:?} references missing MaterialId {:?}",
                                prop.id, extra_mid
                            ),
                        ));
                    }
                }
            } else if let SectionSpec::Rod {
                area,
                torsional_constant,
                stress_coeff_c,
                nsm,
            } = prop.section
            {
                if !area.is_finite() || area < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Rod Property {:?} has invalid area {}", prop.id, area),
                    ));
                }
                if !torsional_constant.is_finite() || torsional_constant < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!(
                            "Rod Property {:?} has invalid torsional_constant {}",
                            prop.id, torsional_constant
                        ),
                    ));
                }
                if !stress_coeff_c.is_finite() || !nsm.is_finite() || nsm < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!(
                            "Rod Property {:?} has invalid stress_coeff_c ({}) or nsm ({})",
                            prop.id, stress_coeff_c, nsm
                        ),
                    ));
                }
            } else if let SectionSpec::Beam {
                area,
                iy,
                iz,
                j,
                i12,
                k1,
                k2,
                nsm,
            } = prop.section
            {
                if !area.is_finite() || area < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Beam Property {:?} has invalid area {}", prop.id, area),
                    ));
                }
                if !iy.is_finite() || iy < 0.0 || !iz.is_finite() || iz < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Beam Property {:?} has invalid I1={} / I2={}", prop.id, iy, iz),
                    ));
                }
                if !j.is_finite() || j < 0.0 || !i12.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Beam Property {:?} has invalid J={} / I12={}", prop.id, j, i12),
                    ));
                }
                if i12 * i12 > iy * iz + 1e-10 * (iy * iz).max(1.0) {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!(
                            "Beam Property {:?} violates positive semidefiniteness I1*I2 >= I12^2 (I1={}, I2={}, I12={})",
                            prop.id, iy, iz, i12
                        ),
                    ));
                }
                for (label, k_opt) in [("K1", k1), ("K2", k2)] {
                    if let Some(k) = k_opt {
                        if !k.is_finite() || k < 0.0 {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidMaterialParams,
                                format!("Beam Property {:?} has invalid {}={}", prop.id, label, k),
                            ));
                        }
                    }
                }
                if !nsm.is_finite() || nsm < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Beam Property {:?} has invalid nsm {}", prop.id, nsm),
                    ));
                }
            }
        }

        if let Some(eps) = self.auto_spc_eps {
            if !eps.is_finite() || eps < 0.0 {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("CaseIR auto_spc_eps must be finite and non-negative, got {eps}"),
                ));
            }
        }

        match &self.analysis {
            AnalysisSequence::IndependentCases(cases) => {
                for lc in cases {
                    if let Some(lid) = lc.load_set_id {
                        if !self.load_sets.contains_key(&lid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!("Load case {} references missing load_set_id {}", lc.id, lid),
                            ));
                        }
                    }
                    if let Some(cid) = lc.constraint_set_id {
                        if !self.constraint_sets.contains_key(&cid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "Load case {} references missing constraint_set_id {}",
                                    lc.id, cid
                                ),
                            ));
                        }
                    }
                }
            }
            AnalysisSequence::SequentialSteps(steps) => {
                let mut seen = Vec::new();
                for step in steps {
                    if let Some(pid) = step.parent_step_id {
                        if !seen.contains(&pid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "SequentialStep {} references unknown or later parent_step_id {}",
                                    step.id, pid
                                ),
                            ));
                        }
                    }
                    if let Some(lid) = step.load_set_id {
                        if !self.load_sets.contains_key(&lid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!("Step {} references missing load_set_id {}", step.id, lid),
                            ));
                        }
                    }
                    if let Some(cid) = step.constraint_set_id {
                        if !self.constraint_sets.contains_key(&cid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "Step {} references missing constraint_set_id {}",
                                    step.id, cid
                                ),
                            ));
                        }
                    }
                    seen.push(step.id);
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::variational::builtin::generate_quad4_grid;

    #[test]
    fn case_ir_validates_sequential_steps_and_constraint_row_kinds() {
        let mesh = generate_quad4_grid(1.0, 1.0, 1, 1, PropertyId(1)).unwrap();
        let mut cset = ConstraintSet::new(1, "mixed");
        cset.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
        cset.rows.push(LinearConstraintRow {
            id: ConstraintId(2),
            kind: ConstraintRowKind::InternalMpc,
            terms: vec![
                ConstraintTerm {
                    node: NodeId(1),
                    dof: DofKind::Tx,
                    coeff: 1.0,
                },
                ConstraintTerm {
                    node: NodeId(2),
                    dof: DofKind::Tx,
                    coeff: -1.0,
                },
            ],
            rhs: 0.0,
            label: Some("tie_x".to_string()),
        });
        assert_eq!(cset.support_rows().count(), 1);
        assert_eq!(cset.mpc_rows().count(), 1);

        let mut materials = BTreeMap::new();
        materials.insert(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "elastic".to_string(),
                model_plugin_id: "material.elastic".to_string(),
                params: BTreeMap::new(),
                aliases: vec![],
            },
        );
        let mut properties = BTreeMap::new();
        properties.insert(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "p1".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStrain,
                aliases: vec![],
            },
        );

        let good_case = CaseIR {
            name: "seq_test".to_string(),
            mesh: mesh.clone(),
            materials: materials.clone(),
            properties: properties.clone(),
            load_sets: BTreeMap::from([(1, LoadSet::default())]),
            constraint_sets: BTreeMap::from([(1, cset.clone())]),
            analysis: AnalysisSequence::SequentialSteps(vec![
                SequentialStep {
                    id: 1,
                    name: "step1".to_string(),
                    parent_step_id: None,
                    load_policy: StepInheritance::Replace,
                    load_set_id: Some(1),
                    constraint_policy: StepInheritance::Replace,
                    constraint_set_id: Some(1),
                },
                SequentialStep {
                    id: 2,
                    name: "step2".to_string(),
                    parent_step_id: Some(1),
                    load_policy: StepInheritance::Inherit,
                    load_set_id: None,
                    constraint_policy: StepInheritance::Clear,
                    constraint_set_id: None,
                },
            ]),
            metadata: BTreeMap::new(),
            auto_spc: None,
            auto_spc_eps: None,
        };
        assert!(good_case.validate().is_ok());

        // Invalid parent step ordering must fail validation.
        let mut bad_case = good_case;
        bad_case.analysis = AnalysisSequence::SequentialSteps(vec![SequentialStep {
            id: 1,
            name: "bad_parent".to_string(),
            parent_step_id: Some(99),
            load_policy: StepInheritance::Inherit,
            load_set_id: None,
            constraint_policy: StepInheritance::Inherit,
            constraint_set_id: None,
        }]);
        assert!(bad_case.validate().is_err());
    }
}
