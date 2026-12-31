//! Format-agnostic `CaseIR` with three-level `Element -> Property/Section -> Material`
//! hierarchy, general linear constraints `Cu = g` (`Cs` vs `Cm`), and explicit separation
//! between `IndependentLoadCase` and `SequentialStep`.

use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::LocationTag;
use kernel::selection::EntitySet;
use kernel::telemetry::KernelResult;
use serde::{Deserialize, Serialize};

use continuum::AnalysisMode;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use crate::dof::{ConstraintId, DofKind};
use crate::mesh::{ElemId, MaterialId, MeshIR, NodeId, PropertyId};

pub use continuum::{MaterialSpec, Stress};

/// Single ply in a Classical Lamination Theory composite laminate (`PCOMP` / `PCOMPG`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CompositePly {
    pub material_id: MaterialId,
    pub thickness: f64,
    /// Ply fiber angle in degrees counter-clockwise about `+e3` from element material 1-axis.
    #[serde(default)]
    pub theta_deg: f64,
    /// Stress/strain output flag (`SOUT = YES`).
    #[serde(default)]
    pub sout: bool,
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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SectionSpec {
    Solid2DPlaneStress {
        thickness: f64,
    },
    Solid2DPlaneStrain,
    /// 2D Plane Strain with explicit out-of-plane thickness `t` (e.g. Abaqus `*SOLID SECTION` on `CPE4`/`CPE8`).
    Solid2DPlaneStrainThick {
        thickness: f64,
    },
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
        /// Optional membrane-bending coupling material ID (`PSHELL` `MID4`).
        /// Follows NASTRAN QRG convention `G4 = -B / T^2` (so `B = -T^2 * G4`).
        #[serde(default)]
        coupling_material_id: Option<MaterialId>,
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
        /// Non-structural mass per unit area (`PSHELL` `NSM`, default `0.0`).
        #[serde(default)]
        nsm: f64,
    },
    /// Multi-ply composite laminate shell (`PCOMP` / `PCOMPG`) via Classical Lamination Theory.
    CompositeShell {
        /// Distance from reference surface to bottom of ply 1 (`Z0`; default `-total_thickness / 2`).
        #[serde(default)]
        z0: Option<f64>,
        /// Ply stack from bottom (ply 1) to top. When `symmetric == true`, represents the bottom
        /// half of the laminate and is mirrored in reverse order above the mid-plane.
        #[serde(default)]
        plies: Vec<CompositePly>,
        /// `LAM = "SYM"` mirrors `plies` in reverse order to form a symmetric layup.
        #[serde(default)]
        symmetric: bool,
        /// Non-structural mass per unit area (`NSM`).
        #[serde(default)]
        nsm: f64,
        /// Optional reference temperature override from `PCOMP`/`PCOMPG` (`TREF`).
        #[serde(default)]
        tref: Option<f64>,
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
    /// - `neutral_axis_offset_a`, `neutral_axis_offset_b`: neutral-axis offset `[N1, N2]` relative
    ///   to shear center / reference axis in local `(e2, e3)` coordinates at ends A and B (`PBEAM`).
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
        #[serde(default)]
        neutral_axis_offset_a: [f64; 2],
        #[serde(default)]
        neutral_axis_offset_b: [f64; 2],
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
            neutral_axis_offset_a: [0.0; 2],
            neutral_axis_offset_b: [0.0; 2],
        }
    }

    /// Convenience constructor for a 3D beam with neutral-axis / shear-center offsets
    /// `[N1(A), N2(A)]` and `[N1(B), N2(B)]` in local `(e2, e3)` coordinates (`PBEAM`).
    #[allow(clippy::too_many_arguments)]
    pub fn beam_with_offsets(
        area: f64,
        i1: f64,
        i2: f64,
        j: f64,
        i12: f64,
        k1: Option<f64>,
        k2: Option<f64>,
        nsm: f64,
        neutral_axis_offset_a: [f64; 2],
        neutral_axis_offset_b: [f64; 2],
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
            neutral_axis_offset_a,
            neutral_axis_offset_b,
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
            coupling_material_id: None,
            z1: None,
            z2: None,
            k6rot: 100.0,
            z_offset: 0.0,
            nsm: 0.0,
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
            coupling_material_id: None,
            z1: None,
            z2: None,
            k6rot: 100.0,
            z_offset: 0.0,
            nsm: 0.0,
        }
    }

    /// Returns `true` when this section defines a 3D 6-DOF bending shell element.
    pub fn is_bending_shell(&self) -> bool {
        matches!(
            self,
            Self::Shell {
                bending_material_id: Some(_),
                ..
            } | Self::CompositeShell { .. }
        )
    }

    /// Returns `true` for any shell section (`SectionSpec::Shell` or `SectionSpec::CompositeShell`).
    pub fn is_shell(&self) -> bool {
        matches!(self, Self::Shell { .. } | Self::CompositeShell { .. })
    }

    /// Returns `true` for `SectionSpec::CompositeShell`.
    pub fn is_composite_shell(&self) -> bool {
        matches!(self, Self::CompositeShell { .. })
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

    /// Returns the total laminate thickness for `CompositeShell` (including `SYM` mirroring).
    pub fn composite_total_thickness(&self) -> Option<f64> {
        match self {
            Self::CompositeShell {
                plies, symmetric, ..
            } => {
                let half: f64 = plies.iter().map(|p| p.thickness).sum();
                Some(if *symmetric { 2.0 * half } else { half })
            }
            _ => None,
        }
    }

    pub fn analysis_mode(&self) -> Option<AnalysisMode> {
        match *self {
            Self::Solid2DPlaneStress { thickness } => Some(AnalysisMode::PlaneStress { thickness }),
            Self::Solid2DPlaneStrain | Self::Solid2DPlaneStrainThick { .. } => {
                Some(AnalysisMode::PlaneStrain)
            }
            Self::Solid3D => Some(AnalysisMode::Solid3D),
            Self::Shell { .. }
            | Self::CompositeShell { .. }
            | Self::Rod { .. }
            | Self::Beam { .. } => None,
        }
    }

    /// Returns the out-of-plane thickness for 2D solid sections (`1.0` for unit-thickness `Solid2DPlaneStrain`).
    pub fn solid2d_thickness(&self) -> Option<f64> {
        match *self {
            Self::Solid2DPlaneStress { thickness } | Self::Solid2DPlaneStrainThick { thickness } => {
                Some(thickness)
            }
            Self::Solid2DPlaneStrain => Some(1.0),
            _ => None,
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

/// Scalar spring element (`CELAS1` / `CELAS2` / `CELAS3` / `CELAS4` + `PELAS`).
///
/// Acts directly on `(node1, dof1)` in `node1`'s local `CD` displacement frame and optionally
/// `(node2, dof2)` in `node2`'s local `CD` displacement frame (`node2 = None` means grounded):
/// `U = 0.5 * stiffness * (u_{1,loc}[dof1] - u_{2,loc}[dof2])^2`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScalarSpringElement {
    pub id: ElemId,
    pub node1: NodeId,
    pub dof1: DofKind,
    #[serde(default)]
    pub node2: Option<(NodeId, DofKind)>,
    pub stiffness: f64,
    #[serde(default)]
    pub stress_coeff: f64,
    #[serde(default)]
    pub damping: f64,
}

/// 6-DOF generalized bushing / spring-damper element (`CBUSH` + `PBUSH`).
///
/// Connects `node_a` to `node_b` (or grounded when `node_b` is `None`) with diagonal stiffness
/// `diag(K1..K6)` in the element orthonormal frame `axes = [e1, e2, e3]` (columns in global
/// Cartesian coordinates), located at spring point `x_s = x_A + offset_a = x_B + offset_b`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BushingElement {
    pub id: ElemId,
    pub node_a: NodeId,
    #[serde(default)]
    pub node_b: Option<NodeId>,
    /// Diagonal bushing stiffness `[K1, K2, K3, K4, K5, K6]` in element frame `axes`.
    pub stiffness: [f64; 6],
    /// Orthonormal element basis `[e1, e2, e3]` expressed in global Cartesian coordinates.
    pub axes: [[f64; 3]; 3],
    /// Global rigid offset `x_s - x_A` from `node_a` to the bushing spring location.
    #[serde(default)]
    pub offset_a: [f64; 3],
    /// Global rigid offset `x_s - x_B` from `node_b` to the bushing spring location.
    #[serde(default)]
    pub offset_b: [f64; 3],
    /// Optional diagonal damping `[B1..B6]` from `PBUSH`.
    #[serde(default)]
    pub damping: [f64; 6],
    /// Optional unscaled lumped mass `M` from `PBUSH`.
    #[serde(default)]
    pub mass: f64,
}

/// Concentrated 6-DOF rigid point mass (`CONM2`).
///
/// Stores unscaled input mass `mass` and unscaled symmetric 3×3 rotational inertia matrix
/// `inertia_cg_global` about the center of gravity in global Cartesian coordinates
/// (`J = [[I11, -I21, -I31], [-I21, I22, -I32], [-I31, -I32, I33]]` rotated into global frame).
/// Physical mass/inertia is `CaseIR.wtmass * mass` and `CaseIR.wtmass * inertia_cg_global`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointMassElement {
    pub id: ElemId,
    pub node: NodeId,
    pub mass: f64,
    /// Center-of-gravity offset `x_cg - x_node` in global Cartesian coordinates.
    #[serde(default)]
    pub offset_global: [f64; 3],
    /// Symmetric 3×3 inertia matrix at CG in global Cartesian coordinates.
    #[serde(default)]
    pub inertia_cg_global: [[f64; 3]; 3],
}

/// Concentrated scalar mass element (`CMASS1` / `CMASS2` / `CMASS3` / `CMASS4` + `PMASS`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ScalarMassElement {
    pub id: ElemId,
    pub node1: NodeId,
    pub dof1: DofKind,
    #[serde(default)]
    pub node2: Option<(NodeId, DofKind)>,
    pub mass: f64,
}

/// Rotational velocity and angular acceleration body force (`RFORCE`).
///
/// At any material point `x` with radius `r = x - origin`:
/// - Centrifugal acceleration: `a_cent = -omega × (omega × r)`
/// - Euler angular-acceleration body force: `a_euler = alpha × r`
/// - Total body force per unit mass: `scale * (a_cent + a_euler)`
/// where `omega = 2π * A * n_vec` and `alpha = 2π * RACC * n_vec` in global Cartesian coordinates,
/// and `scale` carries linear `LOAD` combination scaling without squaring `omega`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RotationalBodyForce {
    pub origin: [f64; 3],
    pub omega: [f64; 3],
    #[serde(default)]
    pub alpha: [f64; 3],
    #[serde(default = "default_one")]
    pub scale: f64,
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
    /// Global gravity acceleration vectors `[gx, gy, gz]` applied to discrete point/scalar masses
    /// (`CONM2`, `CMASS*`, `PBUSH` mass) with `CaseIR.wtmass` scaling (continuum gravity uses `body_forces`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub mass_gravity_accelerations: Vec<[f64; 3]>,
    /// Centrifugal & angular-acceleration loads (`RFORCE`) applied to all continuum elements and point masses.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rotational_loads: Vec<RotationalBodyForce>,
}

/// Shell element thermal load (`TEMPP1`): average mid-plane temperature `t_avg`
/// and linear through-thickness temperature gradient `t_prime = dT/dz` along element `+e3`
/// (`T(z) = t_avg + t_prime * z`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShellThermalLoad {
    pub t_avg: f64,
    #[serde(default)]
    pub t_prime: f64,
}

/// Named static thermal load set (`TEMP`, `TEMPD`, `TEMPP1`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ThermalLoadSet {
    pub id: u32,
    pub name: String,
    /// Default nodal temperature for grid points not explicitly listed (`TEMPD`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_temp: Option<f64>,
    /// Explicit grid point temperatures (`TEMP`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nodal_temps: BTreeMap<NodeId, f64>,
    /// Element-level shell temperature & gradient overrides (`TEMPP1`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub shell_temp_gradients: BTreeMap<ElemId, ShellThermalLoad>,
}

impl ThermalLoadSet {
    /// Resolves the temperature at `node` (`nodal_temps[node]`, else `default_temp`).
    pub fn node_temp(&self, node: NodeId) -> Option<f64> {
        self.nodal_temps.get(&node).copied().or(self.default_temp)
    }
}

/// Inheritance rule for loads or constraints in a `SequentialStep`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StepInheritance {
    Inherit,
    Replace,
    Clear,
}

/// Structural solution sequence kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SolutionType {
    /// Linear Static (`SOL 101` / `SOL 1` / `SESTATIC`).
    #[default]
    Static101,
    /// Real Normal Modes (`SOL 103` / `SOL 3` / `SEMODES`).
    NormalModes103,
    /// Linear Buckling (`SOL 105` / `SOL 5` / `SEBUCKL`).
    LinearBuckling105,
    /// Nonlinear Static (`SOL 106` / `NLSTATIC`).
    NonlinearStatic106,
    /// Direct Frequency Response (`SOL 108` / `SEDFREQ` / `DFREQ`).
    DirectFreqResponse108,
    /// Modal Frequency Response (`SOL 111` / `SEMFREQ` / `MFREQ`).
    ModalFreqResponse111,
    /// Direct Transient Response (`SOL 109` / `SEDTRAN` / `DTRAN`).
    DirectTransient109,
    /// Modal Transient Response (`SOL 112` / `SEMTRAN` / `MTRAN`).
    ModalTransient112,
}

fn default_nlparm_ninc() -> usize {
    10
}

fn default_nlparm_maxiter() -> usize {
    25
}

fn default_nlparm_epsu() -> f64 {
    1e-3
}

fn default_nlparm_epsp() -> f64 {
    1e-3
}

fn default_nlparm_epsw() -> f64 {
    1e-7
}

/// Time-step integration schedule (`TSTEP`) for `SOL 109` / `SOL 112`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TstepSpec {
    pub sid: u32,
    /// Ordered segments `(n_steps, dt, no_skip)` where `no_skip >= 1` controls output decimation.
    #[serde(default)]
    pub segments: Vec<(usize, f64, usize)>,
}

impl TstepSpec {
    /// Total number of time steps across all segments.
    pub fn total_steps(&self) -> usize {
        self.segments.iter().map(|&(n, _, _)| n).sum()
    }

    /// Total simulated duration `Σ n_steps * dt`.
    pub fn total_duration(&self) -> f64 {
        self.segments.iter().map(|&(n, dt, _)| (n as f64) * dt).sum()
    }
}

/// Time-dependent tabular dynamic load (`TLOAD1`):
/// `P(t) = A * F(t - delay)` where `F` is evaluated from `TABLED1(tid)` for `t >= delay`, else `0.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tload1 {
    pub sid: u32,
    pub excite_id: u32,
    #[serde(default)]
    pub delay: f64,
    #[serde(default)]
    pub load_type: DynamicLoadType,
    pub tid: u32,
}

/// Time-dependent analytic dynamic load (`TLOAD2`):
/// For `t1 <= t - delay <= t2`, with `t_tilde = (t - delay) - t1`:
/// `P(t) = A * (t_tilde)^b * exp(c * t_tilde) * cos(2*pi*freq*t_tilde + phase_rad)`, else `0.0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tload2 {
    pub sid: u32,
    pub excite_id: u32,
    #[serde(default)]
    pub delay: f64,
    #[serde(default)]
    pub load_type: DynamicLoadType,
    #[serde(default)]
    pub t1: f64,
    #[serde(default)]
    pub t2: f64,
    #[serde(default)]
    pub freq: f64,
    #[serde(default)]
    pub phase: f64,
    #[serde(default)]
    pub c: f64,
    #[serde(default)]
    pub b: f64,
}

impl Tload2 {
    /// Evaluates the dimensionless scalar envelope `F(t)` at time `t`.
    pub fn evaluate_scalar(&self, t: f64) -> f64 {
        let t_shifted = t - self.delay;
        let eps = 1e-14 * self.t2.abs().max(self.t1.abs()).max(1.0);
        if t_shifted < self.t1 - eps || t_shifted > self.t2 + eps {
            return 0.0;
        }
        let tau = (t_shifted - self.t1).max(0.0);
        let pow_term = if self.b == 0.0 {
            1.0
        } else if tau == 0.0 {
            if self.b > 0.0 {
                0.0
            } else {
                0.0
            }
        } else {
            tau.powf(self.b)
        };
        let exp_term = if self.c == 0.0 {
            1.0
        } else {
            (self.c * tau).exp()
        };
        let angle = 2.0 * std::f64::consts::PI * self.freq * tau + self.phase.to_radians();
        pow_term * exp_term * angle.cos()
    }
}

/// Nonlinear static iteration control parameters (`NLPARM`) for `SOL 106`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NlparmSpec {
    pub id: u32,
    #[serde(default = "default_nlparm_ninc")]
    pub ninc: usize,
    #[serde(default = "default_nlparm_maxiter")]
    pub max_iter: usize,
    #[serde(default = "default_nlparm_epsu")]
    pub eps_u: f64,
    #[serde(default = "default_nlparm_epsp")]
    pub eps_p: f64,
    #[serde(default = "default_nlparm_epsw")]
    pub eps_w: f64,
}

impl Default for NlparmSpec {
    fn default() -> Self {
        Self {
            id: 1,
            ninc: default_nlparm_ninc(),
            max_iter: default_nlparm_maxiter(),
            eps_u: default_nlparm_epsu(),
            eps_p: default_nlparm_epsp(),
            eps_w: default_nlparm_epsw(),
        }
    }
}

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn default_contact_al_tol() -> f64 {
    1e-9
}

fn default_contact_al_max_iters() -> usize {
    25
}

/// Contact enforcement formulation for `SOL 106`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ContactFormulation {
    /// Normal/tangential penalty enforcement.
    #[default]
    Penalty,
    /// Augmented-Lagrange (Uzawa outer multiplier updates driving penetration below tolerance).
    AugmentedLagrange,
}

/// Master contact surface geometry specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ContactSurfaceSpec {
    /// Analytic rigid half-space passing through `origin` with outward unit normal `normal`
    /// pointing into the admissible (non-penetrating) region: `g_n = (x_s - origin) · normal >= 0`.
    RigidPlane {
        origin: [f64; 3],
        normal: [f64; 3],
    },
    /// Deformable 2D master line segments `[n0, n1]` ordered so the outward normal (pointing
    /// toward the slave) is `n = [y1 - y0, -(x1 - x0)] / L` (matching CCW element boundaries).
    DeformableSegments2D { segments: Vec<[NodeId; 2]> },
    /// Deformable 3D triangular master facets `[n0, n1, n2]` ordered so `(x1 - x0) × (x2 - x0)` points outward.
    DeformableTriFaces3D { faces: Vec<[NodeId; 3]> },
    /// Deformable 3D quadrilateral master facets `[n0, n1, n2, n3]` ordered so `(x1 - x0) × (x3 - x0)` points outward.
    DeformableQuadFaces3D { faces: Vec<[NodeId; 4]> },
    /// Element-face master surface resolved from `MeshIR` canonical outward faces `(ElemId, face_idx)`.
    ElementFaces { faces: Vec<(ElemId, usize)> },
}

/// Contact pair linking slave nodes to a rigid or deformable master surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactPairSpec {
    pub name: String,
    /// Slave nodes checked against `master`.
    pub slave_nodes: Vec<NodeId>,
    /// Rigid or deformable master contact surface.
    pub master: ContactSurfaceSpec,
    /// Penalty or Augmented-Lagrange contact enforcement.
    #[serde(default)]
    pub formulation: ContactFormulation,
    /// Reference tributary area per slave node for a pressure/overclosure law.
    /// Empty preserves the original nodal spring contract.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slave_areas: Vec<f64>,
    /// Normal penalty stiffness `ε_n > 0` (force/length for springs, force/length³ for pressure).
    pub normal_penalty: f64,
    /// Coulomb friction coefficient `μ >= 0.0` (`0.0` = frictionless).
    #[serde(default)]
    pub friction_coeff: f64,
    /// Tangential penalty stiffness `ε_t > 0` (defaults to `normal_penalty` when `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangential_penalty: Option<f64>,
    /// Maximum allowed penetration `max(-g_n)` for Augmented-Lagrange convergence.
    #[serde(default = "default_contact_al_tol")]
    pub al_penetration_tol: f64,
    /// Maximum Uzawa outer augmentation iterations per converged step.
    #[serde(default = "default_contact_al_max_iters")]
    pub al_max_augments: usize,
}

/// Frequency sweep entry (`FREQ`, `FREQ1`, `FREQ2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FrequencySpec {
    /// Explicit frequency list in Hz (`FREQ`).
    Explicit(Vec<f64>),
    /// Uniform linear frequency grid (`FREQ1`: `f_k = f1 + k * df` for `k = 0..=ndf`).
    Linear { f1: f64, df: f64, ndf: usize },
    /// Logarithmic frequency grid (`FREQ2`: `f_k = f1 * (f2 / f1)^(k / ndf)` for `k = 0..=ndf`).
    Logarithmic { f1: f64, f2: f64, ndf: usize },
}

/// Named collection of frequency excitation specifications (`FREQ` / `FREQ1` / `FREQ2` sharing `SID`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FrequencyTable {
    pub id: u32,
    #[serde(default)]
    pub specs: Vec<FrequencySpec>,
}

impl FrequencyTable {
    /// Expands all `FREQ`/`FREQ1`/`FREQ2` entries into a sorted, deduplicated list of frequencies (Hz).
    pub fn evaluate_frequencies(&self) -> Vec<f64> {
        let mut raw = Vec::new();
        for spec in &self.specs {
            match spec {
                FrequencySpec::Explicit(vals) => {
                    raw.extend(vals.iter().copied().filter(|f| f.is_finite()));
                }
                FrequencySpec::Linear { f1, df, ndf } => {
                    for k in 0..=*ndf {
                        let f = f1 + (k as f64) * df;
                        if f.is_finite() {
                            raw.push(f);
                        }
                    }
                }
                FrequencySpec::Logarithmic { f1, f2, ndf } => {
                    if *ndf == 0 {
                        if f1.is_finite() {
                            raw.push(*f1);
                        }
                    } else if *f1 > 0.0 && *f2 > 0.0 {
                        let ratio = f2 / f1;
                        let n = *ndf as f64;
                        for k in 0..=*ndf {
                            let f = if k == 0 {
                                *f1
                            } else if k == *ndf {
                                *f2
                            } else {
                                f1 * ratio.powf((k as f64) / n)
                            };
                            if f.is_finite() {
                                raw.push(f);
                            }
                        }
                    }
                }
            }
        }
        raw.sort_by(|a, b| a.total_cmp(b));
        let mut dedup: Vec<f64> = Vec::with_capacity(raw.len());
        for f in raw {
            if let Some(&prev) = dedup.last() {
                let tol = 1e-12 * prev.abs().max(1.0);
                if (f - prev).abs() <= tol {
                    continue;
                }
            }
            dedup.push(f);
        }
        dedup
    }
}

/// Interpolation axis scale for `TABLED1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum TableInterpMode {
    #[default]
    Linear,
    Log,
}

/// Piecewise-linear (or log-axis) dynamic excitation table (`TABLED1`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TableD1 {
    pub id: u32,
    #[serde(default)]
    pub x_axis: TableInterpMode,
    #[serde(default)]
    pub y_axis: TableInterpMode,
    #[serde(default)]
    pub points: Vec<(f64, f64)>,
}

impl TableD1 {
    /// Evaluates `y(x)` using linear/log interpolation and linear extrapolation outside bounds.
    pub fn evaluate(&self, x: f64) -> f64 {
        eval_piecewise_table(&self.points, x, self.x_axis, self.y_axis)
    }
}

fn eval_piecewise_table(
    points: &[(f64, f64)],
    x: f64,
    x_mode: TableInterpMode,
    y_mode: TableInterpMode,
) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    if points.len() == 1 {
        return points[0].1;
    }

    // Locate bracketing segment [idx, idx+1], clamping to first/last segment for extrapolation.
    let seg_idx = if x <= points[0].0 {
        0
    } else if x >= points[points.len() - 1].0 {
        points.len() - 2
    } else {
        let mut lo = 0usize;
        let mut hi = points.len() - 1;
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            if points[mid].0 <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };

    let (x0, y0) = points[seg_idx];
    let (x1, y1) = points[seg_idx + 1];
    if (x1 - x0).abs() <= 1e-30 * x0.abs().max(1.0) {
        return y0;
    }

    let t = match x_mode {
        TableInterpMode::Linear => (x - x0) / (x1 - x0),
        TableInterpMode::Log => {
            if x > 0.0 && x0 > 0.0 && x1 > 0.0 {
                (x.ln() - x0.ln()) / (x1.ln() - x0.ln())
            } else {
                (x - x0) / (x1 - x0)
            }
        }
    };

    match y_mode {
        TableInterpMode::Linear => y0 + t * (y1 - y0),
        TableInterpMode::Log => {
            if y0 > 0.0 && y1 > 0.0 {
                (y0.ln() + t * (y1.ln() - y0.ln())).exp()
            } else {
                y0 + t * (y1 - y0)
            }
        }
    }
}

/// Dynamic excitation spatial scale factor at a grid point DOF (`DAREA`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DareaLoad {
    pub sid: u32,
    pub node_id: NodeId,
    pub dof: DofKind,
    pub scale: f64,
}

/// Dynamic excitation type for `RLOAD1` / `RLOAD2` (`LOAD`, `DISP`, `VELO`, `ACCE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum DynamicLoadType {
    #[default]
    Load,
    Disp,
    Velo,
    Acce,
}

/// Frequency-dependent dynamic load in real/imaginary form (`RLOAD1`):
/// `P(f) = A * [C(f) + i D(f)] * exp(i * (dphase_rad - 2π f * delay))`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rload1 {
    pub sid: u32,
    pub excite_id: u32,
    #[serde(default)]
    pub delay: f64,
    #[serde(default)]
    pub dphase: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tc_table_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub td_table_id: Option<u32>,
    /// Constant `C` when `RLOAD1` field 5 is a real scalar instead of a `TABLED1` ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tc_const: Option<f64>,
    /// Constant `D` when `RLOAD1` field 6 is a real scalar instead of a `TABLED1` ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub td_const: Option<f64>,
    #[serde(default)]
    pub load_type: DynamicLoadType,
}

/// Frequency-dependent dynamic load in magnitude/phase form (`RLOAD2`):
/// `P(f) = A * B(f) * exp(i * (phi_rad(f) + dphase_rad - 2π f * delay))`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rload2 {
    pub sid: u32,
    pub excite_id: u32,
    #[serde(default)]
    pub delay: f64,
    #[serde(default)]
    pub dphase: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tb_table_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tp_table_id: Option<u32>,
    /// Constant `B` when `RLOAD2` field 5 is a real scalar instead of a `TABLED1` ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tb_const: Option<f64>,
    /// Constant phase `phi` (deg) when `RLOAD2` field 6 is a real scalar instead of a `TABLED1` ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tp_const: Option<f64>,
    #[serde(default)]
    pub load_type: DynamicLoadType,
}

/// Linear combination of dynamic load sets (`DLOAD`: `P(f) = scale * Σ s_i * P_{l_i}(f)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DloadCombo {
    pub sid: u32,
    pub scale: f64,
    #[serde(default)]
    pub terms: Vec<(f64, u32)>,
}

/// Static-to-dynamic spatial load mapping (`LSEQ`: maps `excite_id` under `LOADSET = sid`
/// to static load set `load_set_id` and/or thermal load set `temp_load_set_id`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LseqEntry {
    pub sid: u32,
    pub excite_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_set_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_load_set_id: Option<u32>,
}

/// Modal damping type for `TABDMP1` (`G`, `CRIT`, or `Q`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ModalDampingType {
    /// Structural damping `g` (`ω_j^2 (1 + i g)`).
    #[default]
    G,
    /// Critical damping ratio `ζ = c / c_cr` (`2 i ζ ω_j ω`).
    Crit,
    /// Quality / amplification factor `Q = 1 / g = 1 / (2 ζ)`.
    Q,
}

/// Modal damping vs frequency table (`TABDMP1`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TabDmp1 {
    pub id: u32,
    #[serde(default)]
    pub damping_type: ModalDampingType,
    #[serde(default)]
    pub points: Vec<(f64, f64)>,
}

impl TabDmp1 {
    /// Evaluates the raw tabular damping value at `freq_hz` (piecewise linear with linear extrapolation).
    pub fn evaluate_raw(&self, freq_hz: f64) -> f64 {
        eval_piecewise_table(
            &self.points,
            freq_hz,
            TableInterpMode::Linear,
            TableInterpMode::Linear,
        )
    }

    /// Evaluates `(structural_g, critical_zeta)` contribution for a mode at natural frequency `freq_hz`.
    pub fn evaluate_g_and_zeta(&self, freq_hz: f64) -> (f64, f64) {
        let v = self.evaluate_raw(freq_hz);
        match self.damping_type {
            ModalDampingType::G => (v, 0.0),
            ModalDampingType::Crit => (0.0, v),
            ModalDampingType::Q => {
                if v.abs() > 1e-30 {
                    (0.0, 1.0 / (2.0 * v))
                } else {
                    (0.0, 0.0)
                }
            }
        }
    }
}

/// Eigenvector normalization convention (`EIGRL` / `EIGR` / `EIGB` `NORM`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum EigenNormSpec {
    /// Mass-normalized (`φ^T M φ = 1` for `SOL 103`; `φ^T K φ = 1` for `SOL 105`).
    #[default]
    Mass,
    /// Maximum-component normalized (`max_i |φ_i| = 1`).
    Max,
}

/// Real eigenvalue extraction specification (`EIGRL`, `EIGR`, `EIGB`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EigenMethodSpec {
    pub id: u32,
    /// Lower frequency bound in Hz (`SOL 103`) or lower buckling load factor bound (`SOL 105`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v1: Option<f64>,
    /// Upper frequency bound in Hz (`SOL 103`) or upper buckling load factor bound (`SOL 105`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v2: Option<f64>,
    /// Number of roots desired (`ND`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nd: Option<usize>,
    /// Eigenvector normalization convention (`Mass` or `Max`).
    #[serde(default)]
    pub norm: EigenNormSpec,
    /// `true` for `EIGB` (buckling eigenvalue bounds); `false` for `EIGRL`/`EIGR`.
    #[serde(default)]
    pub is_buckling: bool,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_load_set_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_init_set_id: Option<u32>,
    /// Selected eigenvalue extraction method ID (`Case Control METHOD = sid`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method_id: Option<u32>,
    /// Selected static preload subcase ID (`Case Control STATSUB = sid` for `SOL 105`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub statsub_id: Option<u32>,
    /// Selected excitation frequency table ID (`Case Control FREQUENCY = sid` for `SOL 108`/`111`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_set_id: Option<u32>,
    /// Selected dynamic load set ID (`Case Control DLOAD = sid` for `SOL 108`/`111`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dload_set_id: Option<u32>,
    /// Selected modal damping table ID (`Case Control SDAMPING = sid` for `SOL 111`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sdamping_set_id: Option<u32>,
    /// Selected static-to-dynamic load sequence ID (`Case Control LOADSET = sid` for `LSEQ`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loadset_id: Option<u32>,
    /// Selected transient time-step schedule ID (`Case Control TSTEP = sid` for `SOL 109`/`112`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tstep_set_id: Option<u32>,
    /// Selected nonlinear static iteration control ID (`Case Control NLPARM = sid` for `SOL 106`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nlparm_set_id: Option<u32>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_load_set_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_init_set_id: Option<u32>,
}

/// Explicitly distinguishes independent load cases from history-inheriting sequential steps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AnalysisSequence {
    IndependentCases(Vec<IndependentLoadCase>),
    SequentialSteps(Vec<SequentialStep>),
}

mod serde_arc_mesh {
    use std::sync::Arc;

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use crate::mesh::MeshIR;

    pub fn serialize<S>(mesh: &Arc<MeshIR>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        mesh.as_ref().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Arc<MeshIR>, D::Error>
    where
        D: Deserializer<'de>,
    {
        MeshIR::deserialize(deserializer).map(Arc::new)
    }
}

/// Complete format-agnostic CAE model and analysis description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaseIR {
    pub name: String,
    #[serde(with = "serde_arc_mesh")]
    pub mesh: Arc<MeshIR>,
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
    /// Scalar spring elements (`CELAS1-4` + `PELAS`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub springs: Vec<ScalarSpringElement>,
    /// Generalized 6-DOF bushing elements (`CBUSH` + `PBUSH`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bushings: Vec<BushingElement>,
    /// Concentrated 6-DOF rigid point masses (`CONM2`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub point_masses: Vec<PointMassElement>,
    /// Scalar mass elements (`CMASS1-4` + `PMASS`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scalar_masses: Vec<ScalarMassElement>,
    /// Non-spatial 1-DOF scalar points (`SPOINT`), excluded from 3D spatial force/moment balance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scalar_points: Vec<NodeId>,
    /// Mass-to-weight scaling factor (`PARAM,WTMASS`, default `1.0`).
    #[serde(default = "default_one")]
    pub wtmass: f64,
    /// Named static thermal load sets (`TEMP`, `TEMPD`, `TEMPP1`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub thermal_load_sets: BTreeMap<u32, ThermalLoadSet>,
    /// Solution sequence type (`SOL 101` / `103` / `105` / `106`; default `Static101`).
    #[serde(default)]
    pub sol_type: SolutionType,
    /// Real eigenvalue extraction methods (`EIGRL`, `EIGR`, `EIGB`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub eigen_methods: BTreeMap<u32, EigenMethodSpec>,
    /// Coupled (consistent) mass matrix flag (`PARAM,COUPMASS,1` / `> 0`; default `false` = lumped).
    #[serde(default)]
    pub coupled_mass: bool,
    /// Frequency sweep tables (`FREQ`, `FREQ1`, `FREQ2`) keyed by `SID`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub frequency_tables: BTreeMap<u32, FrequencyTable>,
    /// Dynamic excitation interpolation tables (`TABLED1`) keyed by `TID`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub table_d1s: BTreeMap<u32, TableD1>,
    /// Dynamic spatial scale loads (`DAREA`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub darea_loads: Vec<DareaLoad>,
    /// Frequency-dependent dynamic loads in real/imaginary form (`RLOAD1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rload1s: Vec<Rload1>,
    /// Frequency-dependent dynamic loads in magnitude/phase form (`RLOAD2`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rload2s: Vec<Rload2>,
    /// Dynamic load combinations (`DLOAD`) keyed by `SID`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dload_combos: BTreeMap<u32, DloadCombo>,
    /// Static-to-dynamic load sequence mappings (`LSEQ`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lseqs: Vec<LseqEntry>,
    /// Modal damping vs frequency tables (`TABDMP1`) keyed by `TID`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tabdmp1s: BTreeMap<u32, TabDmp1>,
    /// Global uniform structural damping coefficient (`PARAM,G`, default `0.0`).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub param_g: f64,
    /// Reference angular frequency for uniform structural damping (`PARAM,W3`, default `0.0`).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub param_w3: f64,
    /// Reference angular frequency for element structural damping (`PARAM,W4`, default `0.0`).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub param_w4: f64,
    /// Transient time-step schedules (`TSTEP`) keyed by `SID`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tsteps: BTreeMap<u32, TstepSpec>,
    /// Time-dependent tabular dynamic loads (`TLOAD1`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tload1s: Vec<Tload1>,
    /// Time-dependent analytic dynamic loads (`TLOAD2`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tload2s: Vec<Tload2>,
    /// Nonlinear static iteration control cards (`NLPARM`) keyed by `ID`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub nlparms: BTreeMap<u32, NlparmSpec>,
    /// Total Lagrangian finite-strain geometric nonlinearity flag (`PARAM,LGDISP,1` / `*STEP, NLGEOM`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub nlgeom: bool,
    /// Node-to-surface / node-to-segment contact pairs for `SOL 106`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contact_pairs: Vec<ContactPairSpec>,
}

impl CaseIR {
    /// Returns a mutable reference to the mesh via copy-on-write (`Arc::make_mut`).
    ///
    /// Preserves structural sharing whenever no mutation touches the mesh itself, and clones
    /// the `MeshIR` only when this `Arc` is shared and a caller genuinely mutates mesh data.
    pub fn mesh_mut(&mut self) -> &mut MeshIR {
        Arc::make_mut(&mut self.mesh)
    }

    /// Total count of structural stiffness-bearing elements (continuum/shell/1D blocks + springs + bushings).
    pub fn total_structural_elements(&self) -> usize {
        self.mesh.num_elements() + self.springs.len() + self.bushings.len()
    }

    /// Validates mesh integrity and `Element -> Property -> Material` / case references.
    pub fn validate(&self) -> KernelResult<()> {
        self.mesh.validate()?;
        if !self.wtmass.is_finite() || self.wtmass <= 0.0 {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidMaterialParams,
                format!("CaseIR wtmass must be finite and positive, got {}", self.wtmass),
            ));
        }
        let n_nodes = self.mesh.num_nodes();
        for &sp in &self.scalar_points {
            if sp.0 >= n_nodes {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Scalar point {:?} out of bounds (num_nodes = {})", sp, n_nodes),
                ));
            }
        }
        for sp in &self.springs {
            if sp.node1.0 >= n_nodes {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("ScalarSpring {:?} node1 {:?} out of bounds", sp.id, sp.node1),
                ));
            }
            if let Some((n2, _)) = sp.node2 {
                if n2.0 >= n_nodes {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("ScalarSpring {:?} node2 {:?} out of bounds", sp.id, n2),
                    ));
                }
            }
            if !sp.stiffness.is_finite() || !sp.stress_coeff.is_finite() || !sp.damping.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("ScalarSpring {:?} contains non-finite value", sp.id),
                ));
            }
        }
        for b in &self.bushings {
            if b.node_a.0 >= n_nodes {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Bushing {:?} node_a {:?} out of bounds", b.id, b.node_a),
                ));
            }
            if let Some(nb) = b.node_b {
                if nb.0 >= n_nodes {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("Bushing {:?} node_b {:?} out of bounds", b.id, nb),
                    ));
                }
            }
            if b.stiffness.iter().any(|v| !v.is_finite())
                || b.axes.iter().flatten().any(|v| !v.is_finite())
                || b.offset_a.iter().any(|v| !v.is_finite())
                || b.offset_b.iter().any(|v| !v.is_finite())
                || !b.mass.is_finite()
            {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("Bushing {:?} contains non-finite value", b.id),
                ));
            }
        }
        for pm in &self.point_masses {
            if pm.node.0 >= n_nodes {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("PointMass {:?} node {:?} out of bounds", pm.id, pm.node),
                ));
            }
            if !pm.mass.is_finite()
                || pm.offset_global.iter().any(|v| !v.is_finite())
                || pm.inertia_cg_global.iter().flatten().any(|v| !v.is_finite())
            {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("PointMass {:?} contains non-finite value", pm.id),
                ));
            }
        }
        for sm in &self.scalar_masses {
            if sm.node1.0 >= n_nodes {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("ScalarMass {:?} node1 {:?} out of bounds", sm.id, sm.node1),
                ));
            }
            if let Some((n2, _)) = sm.node2 {
                if n2.0 >= n_nodes {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("ScalarMass {:?} node2 {:?} out of bounds", sm.id, n2),
                    ));
                }
            }
            if !sm.mass.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("ScalarMass {:?} has non-finite mass", sm.id),
                ));
            }
        }

        for block in &self.mesh.blocks {
            let prop = self.properties.get(&block.property_id).ok_or_else(|| {
                domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Element block references missing PropertyId {:?}", block.property_id),
                )
            })?;
            if !block.quad8_formulation.is_default()
                && (block.cell_type != super::mesh::CellType::Quad8 || !prop.section.is_shell())
            {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    "MITC8 is available only for Quad8 shell blocks",
                ));
            }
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
                coupling_material_id,
                k6rot,
                z_offset,
                nsm,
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
                if !nsm.is_finite() || nsm < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Shell Property {:?} has invalid nsm {}", prop.id, nsm),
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
                for extra_mid in [
                    membrane_material_id,
                    bending_material_id,
                    shear_material_id,
                    coupling_material_id,
                ]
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
            } else if let SectionSpec::CompositeShell {
                z0,
                ref plies,
                nsm,
                tref,
                k6rot,
                z_offset,
                ..
            } = prop.section
            {
                if plies.is_empty() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("CompositeShell Property {:?} has no plies", prop.id),
                    ));
                }
                if let Some(z0_v) = z0 {
                    if !z0_v.is_finite() {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::NonFiniteValue,
                            format!("CompositeShell Property {:?} has non-finite z0", prop.id),
                        ));
                    }
                }
                if !nsm.is_finite() || nsm < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("CompositeShell Property {:?} has invalid nsm {}", prop.id, nsm),
                    ));
                }
                if let Some(tr) = tref {
                    if !tr.is_finite() {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::NonFiniteValue,
                            format!("CompositeShell Property {:?} has non-finite tref", prop.id),
                        ));
                    }
                }
                if !k6rot.is_finite() || k6rot < 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("CompositeShell Property {:?} has invalid k6rot {}", prop.id, k6rot),
                    ));
                }
                if !z_offset.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("CompositeShell Property {:?} has non-finite z_offset", prop.id),
                    ));
                }
                for (p_idx, ply) in plies.iter().enumerate() {
                    if !ply.thickness.is_finite() || ply.thickness <= 0.0 {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidMaterialParams,
                            format!(
                                "CompositeShell Property {:?} ply {} has invalid thickness {}",
                                prop.id, p_idx, ply.thickness
                            ),
                        ));
                    }
                    if !ply.theta_deg.is_finite() {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::NonFiniteValue,
                            format!(
                                "CompositeShell Property {:?} ply {} has non-finite theta_deg",
                                prop.id, p_idx
                            ),
                        ));
                    }
                    if !self.materials.contains_key(&ply.material_id) {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidMaterialParams,
                            format!(
                                "CompositeShell Property {:?} ply {} references missing MaterialId {:?}",
                                prop.id, p_idx, ply.material_id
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
                neutral_axis_offset_a,
                neutral_axis_offset_b,
            } = prop.section
            {
                if neutral_axis_offset_a.iter().any(|v| !v.is_finite())
                    || neutral_axis_offset_b.iter().any(|v| !v.is_finite())
                {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!(
                            "Beam Property {:?} has non-finite neutral-axis offset",
                            prop.id
                        ),
                    ));
                }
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

        for (&tid, tls) in &self.thermal_load_sets {
            if let Some(dt) = tls.default_temp {
                if !dt.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("ThermalLoadSet {tid} has non-finite default_temp"),
                    ));
                }
            }
            for (&nid, &t) in &tls.nodal_temps {
                if nid.0 >= n_nodes {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("ThermalLoadSet {tid} references out-of-bounds {:?}", nid),
                    ));
                }
                if !t.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("ThermalLoadSet {tid} has non-finite temp at {:?}", nid),
                    ));
                }
            }
            for (&eid, st) in &tls.shell_temp_gradients {
                if !st.t_avg.is_finite() || !st.t_prime.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!(
                            "ThermalLoadSet {tid} has non-finite ShellThermalLoad on {:?}",
                            eid
                        ),
                    ));
                }
            }
        }

        for (&mid, em) in &self.eigen_methods {
            if let Some(v1) = em.v1 {
                if !v1.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("EigenMethodSpec {mid} has non-finite v1"),
                    ));
                }
            }
            if let Some(v2) = em.v2 {
                if !v2.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("EigenMethodSpec {mid} has non-finite v2"),
                    ));
                }
            }
            if let (Some(v1), Some(v2)) = (em.v1, em.v2) {
                if v1 > v2 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("EigenMethodSpec {mid} has v1 ({v1}) > v2 ({v2})"),
                    ));
                }
            }
        }

        if !self.param_g.is_finite() || !self.param_w3.is_finite() || !self.param_w4.is_finite() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!(
                    "CaseIR damping parameters must be finite (param_g={}, param_w3={}, param_w4={})",
                    self.param_g, self.param_w3, self.param_w4
                ),
            ));
        }

        for da in &self.darea_loads {
            if da.node_id.0 >= n_nodes {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "DareaLoad (sid={}) node_id {:?} out of bounds (num_nodes = {})",
                        da.sid, da.node_id, n_nodes
                    ),
                ));
            }
            if !da.scale.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("DareaLoad (sid={}) has non-finite scale", da.sid),
                ));
            }
        }

        for (&tid, tbl) in &self.table_d1s {
            for &(x, y) in &tbl.points {
                if !x.is_finite() || !y.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("TableD1 {tid} contains non-finite point ({x}, {y})"),
                    ));
                }
            }
        }

        for (&tid, td) in &self.tabdmp1s {
            for &(f, v) in &td.points {
                if !f.is_finite() || !v.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("TabDmp1 {tid} contains non-finite point ({f}, {v})"),
                    ));
                }
            }
        }

        for (&fid, ft) in &self.frequency_tables {
            for spec in &ft.specs {
                match spec {
                    FrequencySpec::Explicit(vals) => {
                        if vals.iter().any(|v| !v.is_finite() || *v < 0.0) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidMaterialParams,
                                format!("FrequencyTable {fid} FREQ contains invalid frequency"),
                            ));
                        }
                    }
                    FrequencySpec::Linear { f1, df, .. } => {
                        if !f1.is_finite() || !df.is_finite() || *f1 < 0.0 {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidMaterialParams,
                                format!("FrequencyTable {fid} FREQ1 contains invalid (f1={f1}, df={df})"),
                            ));
                        }
                    }
                    FrequencySpec::Logarithmic { f1, f2, .. } => {
                        if !f1.is_finite() || !f2.is_finite() || *f1 <= 0.0 || *f2 <= 0.0 {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidMaterialParams,
                                format!("FrequencyTable {fid} FREQ2 requires finite f1>0, f2>0"),
                            ));
                        }
                    }
                }
            }
        }

        for (&tid, ts) in &self.tsteps {
            for &(n_steps, dt, no_skip) in &ts.segments {
                if n_steps == 0 || !dt.is_finite() || dt <= 0.0 || no_skip == 0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!(
                            "TstepSpec {tid} has invalid segment (n_steps={n_steps}, dt={dt}, no_skip={no_skip})"
                        ),
                    ));
                }
            }
        }

        for (&nid, nlp) in &self.nlparms {
            if nlp.ninc == 0
                || nlp.max_iter == 0
                || !nlp.eps_u.is_finite()
                || !nlp.eps_p.is_finite()
                || !nlp.eps_w.is_finite()
            {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("NlparmSpec {nid} contains invalid increment/tolerance parameters"),
                ));
            }
        }

        for cp in &self.contact_pairs {
            if !cp.slave_areas.is_empty()
                && (cp.slave_areas.len() != cp.slave_nodes.len()
                    || cp.slave_areas.iter().any(|&a| !a.is_finite() || a <= 0.0
                        || !(a * cp.normal_penalty).is_finite()))
            {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("ContactPair '{}' requires one positive finite reference area per slave node", cp.name),
                ));
            }
            if !cp.normal_penalty.is_finite() || cp.normal_penalty <= 0.0 {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "ContactPair '{}' requires finite positive normal_penalty, got {}",
                        cp.name, cp.normal_penalty
                    ),
                ));
            }
            if !cp.friction_coeff.is_finite() || cp.friction_coeff < 0.0 {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "ContactPair '{}' requires finite non-negative friction_coeff, got {}",
                        cp.name, cp.friction_coeff
                    ),
                ));
            }
            if let Some(et) = cp.tangential_penalty {
                if !et.is_finite() || et <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!(
                            "ContactPair '{}' requires finite positive tangential_penalty, got {}",
                            cp.name, et
                        ),
                    ));
                }
            }
            if !cp.al_penetration_tol.is_finite() || cp.al_penetration_tol <= 0.0 {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "ContactPair '{}' requires finite positive al_penetration_tol, got {}",
                        cp.name, cp.al_penetration_tol
                    ),
                ));
            }
            for &sn in &cp.slave_nodes {
                if sn.0 >= n_nodes {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "ContactPair '{}' slave node {:?} out of bounds (num_nodes = {})",
                            cp.name, sn, n_nodes
                        ),
                    ));
                }
            }
            match &cp.master {
                ContactSurfaceSpec::RigidPlane { origin, normal } => {
                    if origin.iter().any(|v| !v.is_finite())
                        || normal.iter().any(|v| !v.is_finite())
                    {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::NonFiniteValue,
                            format!("ContactPair '{}' RigidPlane has non-finite values", cp.name),
                        ));
                    }
                    let n_len =
                        (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2])
                            .sqrt();
                    if n_len <= 1e-15 {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidMaterialParams,
                            format!("ContactPair '{}' RigidPlane normal must be non-zero", cp.name),
                        ));
                    }
                }
                ContactSurfaceSpec::DeformableSegments2D { segments } => {
                    for seg in segments {
                        for &nid in seg {
                            if nid.0 >= n_nodes {
                                return Err(domain_error(
                                    DOMAIN_VARIATIONAL,
                                    DomainErrorCode::InvalidTopology,
                                    format!(
                                        "ContactPair '{}' master segment node {:?} out of bounds",
                                        cp.name, nid
                                    ),
                                ));
                            }
                        }
                    }
                }
                ContactSurfaceSpec::DeformableTriFaces3D { faces } => {
                    for face in faces {
                        for &nid in face {
                            if nid.0 >= n_nodes {
                                return Err(domain_error(
                                    DOMAIN_VARIATIONAL,
                                    DomainErrorCode::InvalidTopology,
                                    format!(
                                        "ContactPair '{}' master tri face node {:?} out of bounds",
                                        cp.name, nid
                                    ),
                                ));
                            }
                        }
                    }
                }
                ContactSurfaceSpec::DeformableQuadFaces3D { faces } => {
                    for face in faces {
                        for &nid in face {
                            if nid.0 >= n_nodes {
                                return Err(domain_error(
                                    DOMAIN_VARIATIONAL,
                                    DomainErrorCode::InvalidTopology,
                                    format!(
                                        "ContactPair '{}' master quad face node {:?} out of bounds",
                                        cp.name, nid
                                    ),
                                ));
                            }
                        }
                    }
                }
                ContactSurfaceSpec::ElementFaces { faces } => {
                    let n_elems = self.mesh.num_elements();
                    for &(eid, _) in faces {
                        if eid.0 >= n_elems {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "ContactPair '{}' master element {:?} out of bounds (num_elements = {})",
                                    cp.name, eid, n_elems
                                ),
                            ));
                        }
                    }
                }
            }
        }

        match &self.analysis {
            AnalysisSequence::IndependentCases(cases) => {
                for lc in cases {
                    if let Some(tsid) = lc.tstep_set_id {
                        if !self.tsteps.contains_key(&tsid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "Load case {} references missing tstep_set_id {}",
                                    lc.id, tsid
                                ),
                            ));
                        }
                    }
                    if let Some(nlid) = lc.nlparm_set_id {
                        if !self.nlparms.contains_key(&nlid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "Load case {} references missing nlparm_set_id {}",
                                    lc.id, nlid
                                ),
                            ));
                        }
                    }
                    if let Some(fid) = lc.frequency_set_id {
                        if !self.frequency_tables.contains_key(&fid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "Load case {} references missing frequency_set_id {}",
                                    lc.id, fid
                                ),
                            ));
                        }
                    }
                    if let Some(sdid) = lc.sdamping_set_id {
                        if !self.tabdmp1s.contains_key(&sdid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "Load case {} references missing sdamping_set_id {}",
                                    lc.id, sdid
                                ),
                            ));
                        }
                    }
                    if let Some(mid) = lc.method_id {
                        if !self.eigen_methods.contains_key(&mid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!("Load case {} references missing method_id {}", lc.id, mid),
                            ));
                        }
                    }
                    if let Some(ssid) = lc.statsub_id {
                        if !cases.iter().any(|c| c.id == ssid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "Load case {} references missing statsub_id {}",
                                    lc.id, ssid
                                ),
                            ));
                        }
                    }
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
                    if let Some(tid) = lc.temp_load_set_id {
                        if !self.thermal_load_sets.contains_key(&tid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "Load case {} references missing temp_load_set_id {}",
                                    lc.id, tid
                                ),
                            ));
                        }
                    }
                    if let Some(tid) = lc.temp_init_set_id {
                        if !self.thermal_load_sets.contains_key(&tid) {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "Load case {} references missing temp_init_set_id {}",
                                    lc.id, tid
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

        if let Some(raw_init) = self.metadata.get(META_INITIAL_STRESS_JSON) {
            let entries = decode_initial_stresses_checked(raw_init)?;
            let max_elems = self.mesh.num_elements();
            for (eid, comps) in entries {
                if eid >= max_elems {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "Initial stress ElemId({eid}) out of bounds (num_elements = {max_elems})"
                        ),
                    ));
                }
                if comps.iter().any(|v| !v.is_finite()) {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("Initial stress for ElemId({eid}) contains non-finite value"),
                    ));
                }
            }
        }

        Ok(())
    }

    // ========================================================================
    // Inertia Relief (`SUPORT` / `SUPORT1`) & Surface `*TIE` Accessors
    // (Metadata-backed to preserve 100% struct-literal compatibility across crates.)
    // ========================================================================

    /// Returns global `SUPORT` reference DOFs (empty when none specified).
    pub fn suport_dofs(&self) -> Vec<SuportDof> {
        self.metadata
            .get(META_SUPORT_DEFAULT)
            .map(|s| decode_suport_dofs(s))
            .unwrap_or_default()
    }

    /// Sets global `SUPORT` reference DOFs for inertia relief.
    pub fn set_suport_dofs(&mut self, dofs: &[SuportDof]) {
        if dofs.is_empty() {
            self.metadata.remove(META_SUPORT_DEFAULT);
        } else {
            self.metadata
                .insert(META_SUPORT_DEFAULT.to_string(), encode_suport_dofs(dofs));
        }
    }

    /// Returns a named `SUPORT1` reference support set by SID, if defined.
    pub fn suport1_set(&self, sid: u32) -> Option<SuportSet> {
        let key = format!("{META_SUPORT1_PREFIX}{sid}");
        self.metadata.get(&key).map(|s| SuportSet {
            id: sid,
            dofs: decode_suport_dofs(s),
        })
    }

    /// Stores a named `SUPORT1` reference support set by SID.
    pub fn set_suport1_set(&mut self, sid: u32, dofs: &[SuportDof]) {
        let key = format!("{META_SUPORT1_PREFIX}{sid}");
        if dofs.is_empty() {
            self.metadata.remove(&key);
        } else {
            self.metadata.insert(key, encode_suport_dofs(dofs));
        }
    }

    /// Returns all defined `SUPORT1` set IDs in ascending order.
    pub fn suport1_sids(&self) -> Vec<u32> {
        let mut sids: Vec<u32> = self
            .metadata
            .keys()
            .filter_map(|k| k.strip_prefix(META_SUPORT1_PREFIX)?.parse::<u32>().ok())
            .collect();
        sids.sort_unstable();
        sids
    }

    /// Returns the `SUPORT1` SID selected for `subcase_id`, if any.
    pub fn subcase_suport1_id(&self, subcase_id: u32) -> Option<u32> {
        let key = format!("{META_SUBCASE_SUPORT1_PREFIX}{subcase_id}");
        self.metadata.get(&key)?.parse::<u32>().ok()
    }

    /// Binds a `SUPORT1` SID to `subcase_id` (from Case Control `SUPORT1 = sid`).
    pub fn set_subcase_suport1_id(&mut self, subcase_id: u32, sid: u32) {
        let key = format!("{META_SUBCASE_SUPORT1_PREFIX}{subcase_id}");
        self.metadata.insert(key, sid.to_string());
    }

    /// Resolves effective inertia-relief `SUPORT` DOFs for `subcase_id`:
    /// uses `SUPORT1` bound to `subcase_id` when defined (NASTRAN subcase override),
    /// otherwise falls back to global `SUPORT` DOFs.
    pub fn effective_suport_dofs(&self, subcase_id: u32) -> Vec<SuportDof> {
        if let Some(sid) = self.subcase_suport1_id(subcase_id) {
            if let Some(s1) = self.suport1_set(sid) {
                if !s1.dofs.is_empty() {
                    return s1.dofs;
                }
            }
        }
        self.suport_dofs()
    }

    /// Returns `true` when this case defines any `SUPORT` or `SUPORT1` inertia-relief DOFs.
    pub fn has_inertia_relief(&self) -> bool {
        self.metadata.contains_key(META_SUPORT_DEFAULT)
            || self
                .metadata
                .keys()
                .any(|k| k.starts_with(META_SUPORT1_PREFIX))
    }

    /// Returns all surface-to-surface `*TIE` constraint specifications recorded on this case.
    pub fn tie_specs(&self) -> Vec<TieConstraintSpec> {
        let mut indexed: Vec<(usize, TieConstraintSpec)> = self
            .metadata
            .iter()
            .filter_map(|(k, v)| {
                let idx = k.strip_prefix(META_TIE_PREFIX)?.parse::<usize>().ok()?;
                let spec = decode_tie_spec(v)?;
                Some((idx, spec))
            })
            .collect();
        indexed.sort_by_key(|(idx, _)| *idx);
        indexed.into_iter().map(|(_, s)| s).collect()
    }

    /// Appends a surface-to-surface `*TIE` constraint specification to this case.
    pub fn add_tie_spec(&mut self, spec: &TieConstraintSpec) {
        let next_idx = self
            .metadata
            .keys()
            .filter_map(|k| k.strip_prefix(META_TIE_PREFIX)?.parse::<usize>().ok())
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        let key = format!("{META_TIE_PREFIX}{next_idx}");
        self.metadata.insert(key, encode_tie_spec(spec));
    }

    /// Replaces all `*TIE` constraint specifications on this case.
    pub fn set_tie_specs(&mut self, specs: &[TieConstraintSpec]) {
        let old_keys: Vec<String> = self
            .metadata
            .keys()
            .filter(|k| k.starts_with(META_TIE_PREFIX))
            .cloned()
            .collect();
        for k in old_keys {
            self.metadata.remove(&k);
        }
        for (idx, spec) in specs.iter().enumerate() {
            self.metadata
                .insert(format!("{META_TIE_PREFIX}{idx}"), encode_tie_spec(spec));
        }
    }

    // ------------------------------------------------------------------------
    // Wave 16: Surface-to-Surface Mortar Contact Pairs
    // ------------------------------------------------------------------------

    /// Returns all surface-to-surface Mortar contact pair specs recorded on this case.
    pub fn mortar_contact_pairs(&self) -> Vec<MortarContactPairSpec> {
        let mut indexed: Vec<(usize, MortarContactPairSpec)> = self
            .metadata
            .iter()
            .filter_map(|(k, v)| {
                let idx = k.strip_prefix(META_MORTAR_PREFIX)?.parse::<usize>().ok()?;
                let spec = decode_mortar_contact_spec(v)?;
                Some((idx, spec))
            })
            .collect();
        indexed.sort_by_key(|(idx, _)| *idx);
        indexed.into_iter().map(|(_, s)| s).collect()
    }

    /// Appends a surface-to-surface Mortar contact pair spec to this case.
    pub fn add_mortar_contact_pair(&mut self, spec: &MortarContactPairSpec) {
        let next_idx = self
            .metadata
            .keys()
            .filter_map(|k| k.strip_prefix(META_MORTAR_PREFIX)?.parse::<usize>().ok())
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        self.metadata.insert(
            format!("{META_MORTAR_PREFIX}{next_idx}"),
            encode_mortar_contact_spec(spec),
        );
    }

    /// Replaces all surface-to-surface Mortar contact pair specs on this case.
    pub fn set_mortar_contact_pairs(&mut self, specs: &[MortarContactPairSpec]) {
        let old: Vec<String> = self
            .metadata
            .keys()
            .filter(|k| k.starts_with(META_MORTAR_PREFIX))
            .cloned()
            .collect();
        for k in old {
            self.metadata.remove(&k);
        }
        for (idx, spec) in specs.iter().enumerate() {
            self.metadata.insert(
                format!("{META_MORTAR_PREFIX}{idx}"),
                encode_mortar_contact_spec(spec),
            );
        }
    }

    // ------------------------------------------------------------------------
    // Wave 16: Bolt Pre-Tension Sections (*PRE-TENSION SECTION)
    // ------------------------------------------------------------------------

    /// Returns all bolt pre-tension section specifications recorded on this case.
    pub fn pretension_sections(&self) -> Vec<PreTensionSectionSpec> {
        let mut indexed: Vec<(usize, PreTensionSectionSpec)> = self
            .metadata
            .iter()
            .filter_map(|(k, v)| {
                let idx = k
                    .strip_prefix(META_PRETENSION_PREFIX)?
                    .parse::<usize>()
                    .ok()?;
                let spec = decode_pretension_spec(v)?;
                Some((idx, spec))
            })
            .collect();
        indexed.sort_by_key(|(idx, _)| *idx);
        indexed.into_iter().map(|(_, s)| s).collect()
    }

    /// Appends a bolt pre-tension section specification to this case.
    pub fn add_pretension_section(&mut self, spec: &PreTensionSectionSpec) {
        let next_idx = self
            .metadata
            .keys()
            .filter_map(|k| {
                k.strip_prefix(META_PRETENSION_PREFIX)?
                    .parse::<usize>()
                    .ok()
            })
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        self.metadata.insert(
            format!("{META_PRETENSION_PREFIX}{next_idx}"),
            encode_pretension_spec(spec),
        );
    }

    /// Replaces all bolt pre-tension section specifications on this case.
    pub fn set_pretension_sections(&mut self, specs: &[PreTensionSectionSpec]) {
        let old: Vec<String> = self
            .metadata
            .keys()
            .filter(|k| k.starts_with(META_PRETENSION_PREFIX))
            .cloned()
            .collect();
        for k in old {
            self.metadata.remove(&k);
        }
        for (idx, spec) in specs.iter().enumerate() {
            self.metadata.insert(
                format!("{META_PRETENSION_PREFIX}{idx}"),
                encode_pretension_spec(spec),
            );
        }
    }

    // ------------------------------------------------------------------------
    // Wave 16: Element Birth/Death (*MODEL CHANGE, REMOVE/ADD)
    // ------------------------------------------------------------------------

    /// Returns all element birth/death model-change specifications recorded on this case.
    pub fn model_changes(&self) -> Vec<ModelChangeSpec> {
        let mut indexed: Vec<(usize, ModelChangeSpec)> = self
            .metadata
            .iter()
            .filter_map(|(k, v)| {
                let idx = k
                    .strip_prefix(META_MODEL_CHANGE_PREFIX)?
                    .parse::<usize>()
                    .ok()?;
                let spec = decode_model_change_spec(v)?;
                Some((idx, spec))
            })
            .collect();
        indexed.sort_by_key(|(idx, _)| *idx);
        indexed.into_iter().map(|(_, s)| s).collect()
    }

    /// Appends a `*MODEL CHANGE` specification to this case.
    pub fn add_model_change(&mut self, spec: &ModelChangeSpec) {
        let next_idx = self
            .metadata
            .keys()
            .filter_map(|k| {
                k.strip_prefix(META_MODEL_CHANGE_PREFIX)?
                    .parse::<usize>()
                    .ok()
            })
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        self.metadata.insert(
            format!("{META_MODEL_CHANGE_PREFIX}{next_idx}"),
            encode_model_change_spec(spec),
        );
    }

    /// Replaces all `*MODEL CHANGE` specifications on this case.
    pub fn set_model_changes(&mut self, specs: &[ModelChangeSpec]) {
        let old: Vec<String> = self
            .metadata
            .keys()
            .filter(|k| k.starts_with(META_MODEL_CHANGE_PREFIX))
            .cloned()
            .collect();
        for k in old {
            self.metadata.remove(&k);
        }
        for (idx, spec) in specs.iter().enumerate() {
            self.metadata.insert(
                format!("{META_MODEL_CHANGE_PREFIX}{idx}"),
                encode_model_change_spec(spec),
            );
        }
    }

    /// Computes the active L1 [`EntitySet`] (`LocationTag::new("Cell")`) of element indices
    /// active at `up_to_step` by sequentially applying all `ModelChangeSpec`s with `step_id <= up_to_step`.
    pub fn active_element_set_for_step(&self, up_to_step: u32) -> KernelResult<EntitySet> {
        let loc = LocationTag::new("Cell");
        let mut active = EntitySet::all(loc.clone(), self.mesh.num_elements());
        let mut changes: Vec<ModelChangeSpec> = self
            .model_changes()
            .into_iter()
            .filter(|c| c.step_id <= up_to_step)
            .collect();
        changes.sort_by_key(|c| c.step_id);
        for ch in changes {
            let delta = EntitySet::new(
                loc.clone(),
                ch.elem_ids.iter().map(|e| e.0).collect(),
            );
            active = match ch.kind {
                ModelChangeKind::Remove => active.difference(&delta)?,
                ModelChangeKind::Add => active.union(&delta)?,
            };
        }
        Ok(active)
    }

    // ------------------------------------------------------------------------
    // Wave 16: Thermal Conduction (MAT4, CONV, TEMP, SOL 153/159)
    // ------------------------------------------------------------------------

    /// Returns the thermal analysis mode (`Steady` for SOL 153 / `Transient` for SOL 159), if set.
    pub fn thermal_analysis_mode(&self) -> Option<ThermalAnalysisMode> {
        match self.metadata.get(META_THERMAL_MODE).map(String::as_str) {
            Some("steady") => Some(ThermalAnalysisMode::Steady),
            Some("transient") => Some(ThermalAnalysisMode::Transient),
            _ => None,
        }
    }

    /// Sets the thermal analysis mode (`Steady` for SOL 153 / `Transient` for SOL 159).
    pub fn set_thermal_analysis_mode(&mut self, mode: ThermalAnalysisMode) {
        let val = match mode {
            ThermalAnalysisMode::Steady => "steady",
            ThermalAnalysisMode::Transient => "transient",
        };
        self.metadata
            .insert(META_THERMAL_MODE.to_string(), val.to_string());
    }

    /// Stores a NASTRAN `MAT4` thermal material property spec keyed by `MaterialId`.
    pub fn set_thermal_material(&mut self, mat: &ThermalMaterialSpec) {
        self.metadata.insert(
            format!("{META_THERMAL_MAT_PREFIX}{}", mat.id.0),
            encode_thermal_material(mat),
        );
    }

    /// Returns the thermal material spec for `mat_id`, if defined.
    pub fn thermal_material(&self, mat_id: MaterialId) -> Option<ThermalMaterialSpec> {
        let raw = self
            .metadata
            .get(&format!("{META_THERMAL_MAT_PREFIX}{}", mat_id.0))?;
        decode_thermal_material(mat_id, raw)
    }

    /// Returns all thermal material specs (`MAT4`) defined on this case.
    pub fn thermal_materials(&self) -> BTreeMap<MaterialId, ThermalMaterialSpec> {
        let mut out = BTreeMap::new();
        for (k, v) in &self.metadata {
            if let Some(id_s) = k.strip_prefix(META_THERMAL_MAT_PREFIX) {
                if let Ok(id) = id_s.parse::<u32>() {
                    let mid = MaterialId(id);
                    if let Some(m) = decode_thermal_material(mid, v) {
                        out.insert(mid, m);
                    }
                }
            }
        }
        out
    }

    /// Stores a thermal boundary condition set (Dirichlet temps, Robin convection, heat flux, volumetric heat).
    pub fn set_thermal_bc_set(&mut self, set: &ThermalBoundarySet) {
        self.metadata.insert(
            format!("{META_THERMAL_BC_PREFIX}{}", set.id),
            encode_thermal_bc_set(set),
        );
    }

    /// Returns the thermal boundary condition set for `sid`, if defined.
    pub fn thermal_bc_set(&self, sid: u32) -> Option<ThermalBoundarySet> {
        let raw = self.metadata.get(&format!("{META_THERMAL_BC_PREFIX}{sid}"))?;
        decode_thermal_bc_set(sid, raw)
    }

    /// Returns all thermal boundary condition sets defined on this case.
    pub fn thermal_bc_sets(&self) -> BTreeMap<u32, ThermalBoundarySet> {
        let mut out = BTreeMap::new();
        for (k, v) in &self.metadata {
            if let Some(id_s) = k.strip_prefix(META_THERMAL_BC_PREFIX) {
                if let Ok(sid) = id_s.parse::<u32>() {
                    if let Some(bc) = decode_thermal_bc_set(sid, v) {
                        out.insert(sid, bc);
                    }
                }
            }
        }
        out
    }

    // ------------------------------------------------------------------------
    // Wave 16: *COUPLING Kinematic / Distributing Constraints
    // ------------------------------------------------------------------------

    /// Returns all `*COUPLING` constraint specifications recorded on this case.
    pub fn coupling_constraints(&self) -> Vec<CouplingConstraintSpec> {
        let mut indexed: Vec<(usize, CouplingConstraintSpec)> = self
            .metadata
            .iter()
            .filter_map(|(k, v)| {
                let idx = k.strip_prefix(META_COUPLING_PREFIX)?.parse::<usize>().ok()?;
                let spec = decode_coupling_spec(v)?;
                Some((idx, spec))
            })
            .collect();
        indexed.sort_by_key(|(idx, _)| *idx);
        indexed.into_iter().map(|(_, s)| s).collect()
    }

    /// Appends a `*COUPLING` constraint specification to this case.
    pub fn add_coupling_constraint(&mut self, spec: &CouplingConstraintSpec) {
        let next_idx = self
            .metadata
            .keys()
            .filter_map(|k| k.strip_prefix(META_COUPLING_PREFIX)?.parse::<usize>().ok())
            .max()
            .map(|m| m + 1)
            .unwrap_or(0);
        self.metadata.insert(
            format!("{META_COUPLING_PREFIX}{next_idx}"),
            encode_coupling_spec(spec),
        );
    }

    /// Replaces all `*COUPLING` constraint specifications on this case.
    pub fn set_coupling_constraints(&mut self, specs: &[CouplingConstraintSpec]) {
        let old: Vec<String> = self
            .metadata
            .keys()
            .filter(|k| k.starts_with(META_COUPLING_PREFIX))
            .cloned()
            .collect();
        for k in old {
            self.metadata.remove(&k);
        }
        for (idx, spec) in specs.iter().enumerate() {
            self.metadata.insert(
                format!("{META_COUPLING_PREFIX}{idx}"),
                encode_coupling_spec(spec),
            );
        }
    }

    /// Returns `true` if any `*INITIAL CONDITIONS, TYPE=STRESS` residual stress entries are stored.
    pub fn has_initial_stresses(&self) -> bool {
        self.metadata.contains_key(META_INITIAL_STRESS_JSON)
    }

    /// Returns per-element initial residual Cauchy/PK2 stresses in Voigt order
    /// `[sxx, syy, szz, txy, tyz, tzx]` (`*INITIAL CONDITIONS, TYPE=STRESS`).
    pub fn initial_stresses(&self) -> BTreeMap<ElemId, Stress> {
        let Some(raw) = self.metadata.get(META_INITIAL_STRESS_JSON) else {
            return BTreeMap::new();
        };
        let Ok(entries) = decode_initial_stresses_checked(raw) else {
            return BTreeMap::new();
        };
        entries
            .into_iter()
            .map(|(eid, comps)| (ElemId(eid), Stress(comps)))
            .collect()
    }

    /// Sets per-element initial residual stresses (`*INITIAL CONDITIONS, TYPE=STRESS`).
    /// Passing an empty map clears any existing initial stresses.
    pub fn set_initial_stresses(&mut self, stresses: &BTreeMap<ElemId, Stress>) {
        if stresses.is_empty() {
            self.metadata.remove(META_INITIAL_STRESS_JSON);
            return;
        }
        let encoded = encode_initial_stresses(stresses);
        self.metadata
            .insert(META_INITIAL_STRESS_JSON.to_string(), encoded);
    }
}

fn encode_initial_stresses(stresses: &BTreeMap<ElemId, Stress>) -> String {
    let mut parts = Vec::with_capacity(stresses.len());
    for (&eid, s) in stresses {
        parts.push(format!(
            "{}:{:.17e},{:.17e},{:.17e},{:.17e},{:.17e},{:.17e}",
            eid.0, s.0[0], s.0[1], s.0[2], s.0[3], s.0[4], s.0[5]
        ));
    }
    parts.join(";")
}

fn decode_initial_stresses_checked(raw: &str) -> KernelResult<Vec<(usize, [f64; 6])>> {
    let mut out = Vec::new();
    for item in raw.split(';').filter(|s| !s.trim().is_empty()) {
        let (eid_str, comps_str) = item.split_once(':').ok_or_else(|| {
            domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidMaterialParams,
                format!("Invalid initial_stresses entry `{item}`"),
            )
        })?;
        let eid = eid_str.trim().parse::<usize>().map_err(|e| {
            domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidMaterialParams,
                format!("Invalid initial_stresses elem id `{eid_str}`: {e}"),
            )
        })?;
        let vals: Vec<f64> = comps_str
            .split(',')
            .map(|c| {
                c.trim().parse::<f64>().map_err(|e| {
                    domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Invalid initial_stresses component `{c}`: {e}"),
                    )
                })
            })
            .collect::<KernelResult<Vec<_>>>()?;
        if vals.len() != 6 {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidMaterialParams,
                format!("Expected 6 Voigt stress components for ElemId({eid}), got {}", vals.len()),
            ));
        }
        out.push((eid, [vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]]));
    }
    Ok(out)
}

const META_SUPORT_DEFAULT: &str = "fem_ir.suport.default";
const META_SUPORT1_PREFIX: &str = "fem_ir.suport1.";
const META_SUBCASE_SUPORT1_PREFIX: &str = "fem_ir.subcase_suport1.";
const META_TIE_PREFIX: &str = "fem_ir.tie.";
const META_MORTAR_PREFIX: &str = "fem_ir.mortar_contact.";
const META_PRETENSION_PREFIX: &str = "fem_ir.pretension.";
const META_MODEL_CHANGE_PREFIX: &str = "fem_ir.model_change.";
const META_THERMAL_MODE: &str = "fem_ir.thermal.mode";
const META_THERMAL_MAT_PREFIX: &str = "fem_ir.thermal_mat.";
const META_THERMAL_BC_PREFIX: &str = "fem_ir.thermal_bc.";
const META_COUPLING_PREFIX: &str = "fem_ir.coupling.";
const META_INITIAL_STRESS_JSON: &str = "fem_ir.initial_stresses.json";

/// Single statically-determinate reference DOF entry from NASTRAN `SUPORT` / `SUPORT1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SuportDof {
    pub node: NodeId,
    pub dof: DofKind,
}

/// Named inertia-relief reference support set (`SUPORT` global = ID 0, or `SUPORT1` SID).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SuportSet {
    pub id: u32,
    pub dofs: Vec<SuportDof>,
}

/// Master surface specification for surface-to-surface `*TIE` kinematic constraints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TieMasterSurface {
    /// 2D master edges (2-node linear or 3-node quadratic).
    Edges2D { edges: Vec<Vec<NodeId>> },
    /// 3D master faces (Tri3, Quad4, Tri6, or Quad8 node lists).
    Faces3D { faces: Vec<Vec<NodeId>> },
    /// Element faces resolved from `MeshIR` canonical outward faces `(ElemId, face_idx)`.
    ElementFaces { faces: Vec<(ElemId, usize)> },
}

/// Surface-to-surface `*TIE` kinematic coupling specification (Abaqus/CalculiX `*TIE`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TieConstraintSpec {
    pub name: String,
    /// Slave nodes whose displacements are constrained onto the master surface.
    pub slave_nodes: Vec<NodeId>,
    /// Optional slave element faces (`(ElemId, canonical_face_index)`) for exact
    /// surface-to-surface dual-mortar integration across non-nested dissimilar meshes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slave_faces: Vec<(ElemId, usize)>,
    /// Master surface geometry (element faces, 2D edges, or explicit 3D facets).
    pub master: TieMasterSurface,
    /// Optional maximum closest-point projection distance (`None` = automatic tolerance).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_tolerance: Option<f64>,
    /// Nodal DOFs coupled across the tie interface (empty = auto from active mesh dimension).
    #[serde(default)]
    pub coupled_dofs: Vec<DofKind>,
}

fn dof_to_code(dof: DofKind) -> u8 {
    match dof {
        DofKind::Tx => 1,
        DofKind::Ty => 2,
        DofKind::Tz => 3,
        DofKind::Rx => 4,
        DofKind::Ry => 5,
        DofKind::Rz => 6,
        DofKind::LagrangeMultiplier => 7,
        DofKind::Internal(_) => 8,
    }
}

fn code_to_dof(code: u8) -> Option<DofKind> {
    match code {
        1 => Some(DofKind::Tx),
        2 => Some(DofKind::Ty),
        3 => Some(DofKind::Tz),
        4 => Some(DofKind::Rx),
        5 => Some(DofKind::Ry),
        6 => Some(DofKind::Rz),
        _ => None,
    }
}

fn encode_suport_dofs(dofs: &[SuportDof]) -> String {
    dofs.iter()
        .map(|d| format!("{}:{}", d.node.0, dof_to_code(d.dof)))
        .collect::<Vec<_>>()
        .join(",")
}

fn decode_suport_dofs(s: &str) -> Vec<SuportDof> {
    let mut out = Vec::new();
    for tok in s.split(',') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        if let Some((n_str, d_str)) = tok.split_once(':') {
            if let (Ok(nid), Ok(code)) = (n_str.parse::<usize>(), d_str.parse::<u8>()) {
                if let Some(dof) = code_to_dof(code) {
                    out.push(SuportDof {
                        node: NodeId(nid),
                        dof,
                    });
                }
            }
        }
    }
    out
}

fn encode_tie_spec(spec: &TieConstraintSpec) -> String {
    let name_esc = spec.name.replace('|', "_").replace('\n', " ");
    let tol_s = spec
        .position_tolerance
        .map(|t| format!("{t:.17e}"))
        .unwrap_or_default();
    let dofs_s = spec
        .coupled_dofs
        .iter()
        .map(|&d| dof_to_code(d).to_string())
        .collect::<Vec<_>>()
        .join(",");
    let slaves_s = spec
        .slave_nodes
        .iter()
        .map(|n| n.0.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let (kind_tag, master_s) = match &spec.master {
        TieMasterSurface::Edges2D { edges } => (
            "E2",
            edges
                .iter()
                .map(|e| {
                    e.iter()
                        .map(|n| n.0.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .collect::<Vec<_>>()
                .join(";"),
        ),
        TieMasterSurface::Faces3D { faces } => (
            "F3",
            faces
                .iter()
                .map(|f| {
                    f.iter()
                        .map(|n| n.0.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .collect::<Vec<_>>()
                .join(";"),
        ),
        TieMasterSurface::ElementFaces { faces } => (
            "EF",
            faces
                .iter()
                .map(|&(eid, fidx)| format!("{}:{}", eid.0, fidx))
                .collect::<Vec<_>>()
                .join(";"),
        ),
    };
    let slave_faces_s = spec
        .slave_faces
        .iter()
        .map(|&(eid, fidx)| format!("{}:{}", eid.0, fidx))
        .collect::<Vec<_>>()
        .join(";");
    format!("{name_esc}|{tol_s}|{dofs_s}|{slaves_s}|{kind_tag}|{master_s}|{slave_faces_s}")
}

fn decode_tie_spec(s: &str) -> Option<TieConstraintSpec> {
    let parts: Vec<&str> = s.splitn(7, '|').collect();
    if parts.len() < 6 {
        return None;
    }
    let name = parts[0].to_string();
    let position_tolerance = if parts[1].is_empty() {
        None
    } else {
        parts[1].parse::<f64>().ok()
    };
    let coupled_dofs: Vec<DofKind> = parts[2]
        .split(',')
        .filter(|t| !t.is_empty())
        .filter_map(|t| code_to_dof(t.parse::<u8>().ok()?))
        .collect();
    let slave_nodes: Vec<NodeId> = parts[3]
        .split(',')
        .filter(|t| !t.is_empty())
        .filter_map(|t| t.parse::<usize>().ok().map(NodeId))
        .collect();
    let master = match parts[4] {
        "E2" => {
            let edges = parts[5]
                .split(';')
                .filter(|t| !t.is_empty())
                .map(|seg| {
                    seg.split(',')
                        .filter_map(|n| n.parse::<usize>().ok().map(NodeId))
                        .collect::<Vec<_>>()
                })
                .collect();
            TieMasterSurface::Edges2D { edges }
        }
        "F3" => {
            let faces = parts[5]
                .split(';')
                .filter(|t| !t.is_empty())
                .map(|seg| {
                    seg.split(',')
                        .filter_map(|n| n.parse::<usize>().ok().map(NodeId))
                        .collect::<Vec<_>>()
                })
                .collect();
            TieMasterSurface::Faces3D { faces }
        }
        "EF" => {
            let faces = parts[5]
                .split(';')
                .filter(|t| !t.is_empty())
                .filter_map(|seg| {
                    let (e, f) = seg.split_once(':')?;
                    Some((ElemId(e.parse::<usize>().ok()?), f.parse::<usize>().ok()?))
                })
                .collect();
            TieMasterSurface::ElementFaces { faces }
        }
        _ => return None,
    };
    let slave_faces = if parts.len() >= 7 {
        parts[6]
            .split(';')
            .filter(|t| !t.is_empty())
            .filter_map(|seg| {
                let (e, f) = seg.split_once(':')?;
                Some((ElemId(e.parse::<usize>().ok()?), f.parse::<usize>().ok()?))
            })
            .collect()
    } else {
        Vec::new()
    };
    Some(TieConstraintSpec {
        name,
        slave_nodes,
        slave_faces,
        master,
        position_tolerance,
        coupled_dofs,
    })
}

// ============================================================================
// Wave 16 Strongly-Typed IR Specs & Codecs
// ============================================================================

/// Surface-to-surface Wohlmuth dual-mortar contact pair specification
/// (`*CONTACT PAIR, TYPE=SURFACE TO SURFACE`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MortarContactPairSpec {
    pub name: String,
    /// Slave element faces `(ElemId, canonical_face_idx)` carrying dual basis functions.
    pub slave_faces: Vec<(ElemId, usize)>,
    /// Master element faces `(ElemId, canonical_face_idx)`.
    pub master_faces: Vec<(ElemId, usize)>,
    /// Contact enforcement formulation (`Penalty` or `AugmentedLagrange`).
    #[serde(default)]
    pub formulation: ContactFormulation,
    /// Normal penalty / augmentation parameter `ε_n > 0` (pressure per unit penetration).
    pub normal_penalty: f64,
    /// Coulomb friction coefficient `μ >= 0` (`0.0` = frictionless).
    #[serde(default)]
    pub friction_coeff: f64,
    /// Optional tangential penalty parameter `ε_t > 0` (defaults to `normal_penalty`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tangential_penalty: Option<f64>,
    /// Maximum allowed weighted penetration for Augmented-Lagrange convergence.
    #[serde(default = "default_contact_al_tol")]
    pub al_penetration_tol: f64,
    /// Maximum outer Uzawa / active-set iterations.
    #[serde(default = "default_contact_al_max_iters")]
    pub al_max_augments: usize,
    /// Optional geometric proximity tolerance for master-slave face pairing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_tolerance: Option<f64>,
}

/// Bolt pre-tension section specification (`*PRE-TENSION SECTION`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreTensionSectionSpec {
    pub name: String,
    /// Reference node whose scalar `Tx` DOF represents the bolt tightening displacement `u_pre`.
    pub ref_node: NodeId,
    /// Unit axial normal vector pointing from `-` side to `+` side of the bolt cut plane.
    pub normal: [f64; 3],
    /// Optional element faces defining the cut cross-section.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub surface_faces: Vec<(ElemId, usize)>,
    /// Optional split-cut coincident node pairs `(plus_node, minus_node)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cut_node_pairs: Vec<(NodeId, NodeId)>,
    /// Optional single-sided section nodes (when paired externally or auto-matched).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub section_nodes: Vec<NodeId>,
    /// Optional prescribed axial preload force `F_pre` (applied to `ref_node` `Tx`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preload_force: Option<f64>,
    /// Optional prescribed tightening displacement `u_pre` (SPC on `ref_node` `Tx`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preload_displacement: Option<f64>,
}

/// Kind of staged element activity change (`*MODEL CHANGE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelChangeKind {
    /// Deactivate elements (`*MODEL CHANGE, REMOVE`).
    Remove,
    /// Reactivate elements (`*MODEL CHANGE, ADD`).
    Add,
}

/// Staged element birth/death specification (`*MODEL CHANGE, REMOVE/ADD`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelChangeSpec {
    /// 1-based analysis step / stage ID where this change takes effect.
    pub step_id: u32,
    pub kind: ModelChangeKind,
    /// Elements removed or reactivated in this stage.
    pub elem_ids: Vec<ElemId>,
    /// When `true` (default for `ADD`), reactivated elements enter stress-free
    /// relative to the deformed configuration at reactivation.
    pub stress_free: bool,
}

/// Thermal analysis execution mode (`SOL 153` steady-state vs `SOL 159` transient).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThermalAnalysisMode {
    Steady,
    Transient,
}

/// Isotropic heat-transfer material property (`MAT4` in NASTRAN).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermalMaterialSpec {
    pub id: MaterialId,
    /// Thermal conductivity `k > 0` (W / (m·K)).
    pub conductivity: f64,
    /// Specific heat capacity `c_p >= 0` (J / (kg·K)).
    pub specific_heat: f64,
    /// Mass density `ρ >= 0` (kg / m³).
    pub density: f64,
    /// Optional convection film coefficient `h >= 0` (W / (m²·K), NASTRAN `MAT4` field 5).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convection_h: Option<f64>,
}

/// Fixed nodal temperature Dirichlet boundary condition (`TEMP` / `SPC` in thermal solve).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermalDirichletBc {
    pub node: NodeId,
    pub temperature: f64,
}

/// Robin surface convection boundary condition `q_n = -h (T - T_ambient)` (`CONV` / `PCONV`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermalConvectionBc {
    pub elem: ElemId,
    pub face_idx: usize,
    pub h: f64,
    pub t_ambient: f64,
}

/// Neumann surface heat flux boundary condition (positive = heat entering body).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermalFluxBc {
    pub elem: ElemId,
    pub face_idx: usize,
    pub flux: f64,
}

/// Uniform volumetric heat generation `q_vol` (W / m³) in an element.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ThermalVolumetricSource {
    pub elem: ElemId,
    pub q_vol: f64,
}

/// Named thermal boundary condition set for steady (`SOL 153`) and transient (`SOL 159`) conduction.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ThermalBoundarySet {
    pub id: u32,
    pub dirichlet: Vec<ThermalDirichletBc>,
    pub convection: Vec<ThermalConvectionBc>,
    pub fluxes: Vec<ThermalFluxBc>,
    pub sources: Vec<ThermalVolumetricSource>,
}

/// Kind of Abaqus `*COUPLING` constraint (`*KINEMATIC` -> RBE2, `*DISTRIBUTING` -> RBE3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CouplingKind {
    Kinematic,
    Distributing,
}

/// Weighting method for `*COUPLING, *DISTRIBUTING`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CouplingWeightMethod {
    #[default]
    Uniform,
    Linear,
    Quadratic,
    Cubic,
}

/// Surface-to-reference-node coupling constraint (`*COUPLING` + `*KINEMATIC` / `*DISTRIBUTING`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CouplingConstraintSpec {
    pub name: String,
    pub ref_node: NodeId,
    pub surface_nodes: Vec<NodeId>,
    /// Optional per-surface-node weights (empty = uniform `1.0`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weights: Vec<f64>,
    pub kind: CouplingKind,
    #[serde(default)]
    pub weight_method: CouplingWeightMethod,
    /// Coupled DOFs (empty = all 6 DOFs `Tx..Rz`).
    #[serde(default)]
    pub dofs: Vec<DofKind>,
}

fn encode_faces_list(faces: &[(ElemId, usize)]) -> String {
    faces
        .iter()
        .map(|&(e, f)| format!("{}:{}", e.0, f))
        .collect::<Vec<_>>()
        .join(";")
}

fn decode_faces_list(s: &str) -> Vec<(ElemId, usize)> {
    s.split(';')
        .filter(|t| !t.is_empty())
        .filter_map(|seg| {
            let (e, f) = seg.split_once(':')?;
            Some((ElemId(e.parse::<usize>().ok()?), f.parse::<usize>().ok()?))
        })
        .collect()
}

fn encode_mortar_contact_spec(spec: &MortarContactPairSpec) -> String {
    let name_esc = spec.name.replace('|', "_").replace('\n', " ");
    let form_tag = match spec.formulation {
        ContactFormulation::Penalty => "P",
        ContactFormulation::AugmentedLagrange => "AL",
    };
    let tp_s = spec
        .tangential_penalty
        .map(|v| format!("{v:.17e}"))
        .unwrap_or_default();
    let tol_s = spec
        .position_tolerance
        .map(|v| format!("{v:.17e}"))
        .unwrap_or_default();
    format!(
        "{name_esc}|{form_tag}|{:.17e}|{:.17e}|{tp_s}|{:.17e}|{}|{tol_s}|{}|{}",
        spec.normal_penalty,
        spec.friction_coeff,
        spec.al_penetration_tol,
        spec.al_max_augments,
        encode_faces_list(&spec.slave_faces),
        encode_faces_list(&spec.master_faces),
    )
}

fn decode_mortar_contact_spec(s: &str) -> Option<MortarContactPairSpec> {
    let p: Vec<&str> = s.splitn(10, '|').collect();
    if p.len() < 10 {
        return None;
    }
    let formulation = match p[1] {
        "AL" => ContactFormulation::AugmentedLagrange,
        _ => ContactFormulation::Penalty,
    };
    Some(MortarContactPairSpec {
        name: p[0].to_string(),
        formulation,
        normal_penalty: p[2].parse().ok()?,
        friction_coeff: p[3].parse().ok()?,
        tangential_penalty: if p[4].is_empty() { None } else { p[4].parse().ok() },
        al_penetration_tol: p[5].parse().ok()?,
        al_max_augments: p[6].parse().ok()?,
        position_tolerance: if p[7].is_empty() { None } else { p[7].parse().ok() },
        slave_faces: decode_faces_list(p[8]),
        master_faces: decode_faces_list(p[9]),
    })
}

fn encode_pretension_spec(spec: &PreTensionSectionSpec) -> String {
    let name_esc = spec.name.replace('|', "_").replace('\n', " ");
    let pairs_s = spec
        .cut_node_pairs
        .iter()
        .map(|&(a, b)| format!("{}:{}", a.0, b.0))
        .collect::<Vec<_>>()
        .join(";");
    let nodes_s = spec
        .section_nodes
        .iter()
        .map(|n| n.0.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let pf_s = spec
        .preload_force
        .map(|v| format!("{v:.17e}"))
        .unwrap_or_default();
    let pd_s = spec
        .preload_displacement
        .map(|v| format!("{v:.17e}"))
        .unwrap_or_default();
    format!(
        "{name_esc}|{}|{:.17e},{:.17e},{:.17e}|{}|{pairs_s}|{nodes_s}|{pf_s}|{pd_s}",
        spec.ref_node.0,
        spec.normal[0],
        spec.normal[1],
        spec.normal[2],
        encode_faces_list(&spec.surface_faces),
    )
}

fn decode_pretension_spec(s: &str) -> Option<PreTensionSectionSpec> {
    let p: Vec<&str> = s.splitn(8, '|').collect();
    if p.len() < 8 {
        return None;
    }
    let ref_node = NodeId(p[1].parse().ok()?);
    let n_parts: Vec<f64> = p[2].split(',').filter_map(|v| v.parse().ok()).collect();
    if n_parts.len() != 3 {
        return None;
    }
    let cut_node_pairs = p[4]
        .split(';')
        .filter(|t| !t.is_empty())
        .filter_map(|seg| {
            let (a, b) = seg.split_once(':')?;
            Some((NodeId(a.parse().ok()?), NodeId(b.parse().ok()?)))
        })
        .collect();
    let section_nodes = p[5]
        .split(',')
        .filter(|t| !t.is_empty())
        .filter_map(|v| v.parse().ok().map(NodeId))
        .collect();
    Some(PreTensionSectionSpec {
        name: p[0].to_string(),
        ref_node,
        normal: [n_parts[0], n_parts[1], n_parts[2]],
        surface_faces: decode_faces_list(p[3]),
        cut_node_pairs,
        section_nodes,
        preload_force: if p[6].is_empty() { None } else { p[6].parse().ok() },
        preload_displacement: if p[7].is_empty() { None } else { p[7].parse().ok() },
    })
}

fn encode_model_change_spec(spec: &ModelChangeSpec) -> String {
    let kind_s = match spec.kind {
        ModelChangeKind::Remove => "R",
        ModelChangeKind::Add => "A",
    };
    let sf_s = if spec.stress_free { "1" } else { "0" };
    let elems_s = spec
        .elem_ids
        .iter()
        .map(|e| e.0.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("{}|{kind_s}|{sf_s}|{elems_s}", spec.step_id)
}

fn decode_model_change_spec(s: &str) -> Option<ModelChangeSpec> {
    let p: Vec<&str> = s.splitn(4, '|').collect();
    if p.len() < 4 {
        return None;
    }
    let kind = match p[1] {
        "R" => ModelChangeKind::Remove,
        "A" => ModelChangeKind::Add,
        _ => return None,
    };
    let elem_ids = p[3]
        .split(',')
        .filter(|t| !t.is_empty())
        .filter_map(|v| v.parse().ok().map(ElemId))
        .collect();
    Some(ModelChangeSpec {
        step_id: p[0].parse().ok()?,
        kind,
        stress_free: p[2] != "0",
        elem_ids,
    })
}

fn encode_thermal_material(m: &ThermalMaterialSpec) -> String {
    let h_s = m
        .convection_h
        .map(|v| format!("{v:.17e}"))
        .unwrap_or_default();
    format!(
        "{:.17e}|{:.17e}|{:.17e}|{h_s}",
        m.conductivity, m.specific_heat, m.density
    )
}

fn decode_thermal_material(id: MaterialId, s: &str) -> Option<ThermalMaterialSpec> {
    let p: Vec<&str> = s.splitn(4, '|').collect();
    if p.len() < 4 {
        return None;
    }
    Some(ThermalMaterialSpec {
        id,
        conductivity: p[0].parse().ok()?,
        specific_heat: p[1].parse().ok()?,
        density: p[2].parse().ok()?,
        convection_h: if p[3].is_empty() { None } else { p[3].parse().ok() },
    })
}

fn encode_thermal_bc_set(bc: &ThermalBoundarySet) -> String {
    let dir_s = bc
        .dirichlet
        .iter()
        .map(|d| format!("{}:{:.17e}", d.node.0, d.temperature))
        .collect::<Vec<_>>()
        .join(";");
    let conv_s = bc
        .convection
        .iter()
        .map(|c| format!("{}:{}:{:.17e}:{:.17e}", c.elem.0, c.face_idx, c.h, c.t_ambient))
        .collect::<Vec<_>>()
        .join(";");
    let flux_s = bc
        .fluxes
        .iter()
        .map(|f| format!("{}:{}:{:.17e}", f.elem.0, f.face_idx, f.flux))
        .collect::<Vec<_>>()
        .join(";");
    let src_s = bc
        .sources
        .iter()
        .map(|s| format!("{}:{:.17e}", s.elem.0, s.q_vol))
        .collect::<Vec<_>>()
        .join(";");
    format!("{dir_s}|{conv_s}|{flux_s}|{src_s}")
}

fn decode_thermal_bc_set(id: u32, s: &str) -> Option<ThermalBoundarySet> {
    let p: Vec<&str> = s.splitn(4, '|').collect();
    if p.len() < 4 {
        return None;
    }
    let dirichlet = p[0]
        .split(';')
        .filter(|t| !t.is_empty())
        .filter_map(|seg| {
            let (n, t) = seg.split_once(':')?;
            Some(ThermalDirichletBc {
                node: NodeId(n.parse().ok()?),
                temperature: t.parse().ok()?,
            })
        })
        .collect();
    let convection = p[1]
        .split(';')
        .filter(|t| !t.is_empty())
        .filter_map(|seg| {
            let mut it = seg.split(':');
            Some(ThermalConvectionBc {
                elem: ElemId(it.next()?.parse().ok()?),
                face_idx: it.next()?.parse().ok()?,
                h: it.next()?.parse().ok()?,
                t_ambient: it.next()?.parse().ok()?,
            })
        })
        .collect();
    let fluxes = p[2]
        .split(';')
        .filter(|t| !t.is_empty())
        .filter_map(|seg| {
            let mut it = seg.split(':');
            Some(ThermalFluxBc {
                elem: ElemId(it.next()?.parse().ok()?),
                face_idx: it.next()?.parse().ok()?,
                flux: it.next()?.parse().ok()?,
            })
        })
        .collect();
    let sources = p[3]
        .split(';')
        .filter(|t| !t.is_empty())
        .filter_map(|seg| {
            let (e, q) = seg.split_once(':')?;
            Some(ThermalVolumetricSource {
                elem: ElemId(e.parse().ok()?),
                q_vol: q.parse().ok()?,
            })
        })
        .collect();
    Some(ThermalBoundarySet {
        id,
        dirichlet,
        convection,
        fluxes,
        sources,
    })
}

fn encode_coupling_spec(spec: &CouplingConstraintSpec) -> String {
    let name_esc = spec.name.replace('|', "_").replace('\n', " ");
    let kind_s = match spec.kind {
        CouplingKind::Kinematic => "K",
        CouplingKind::Distributing => "D",
    };
    let wm_s = match spec.weight_method {
        CouplingWeightMethod::Uniform => "U",
        CouplingWeightMethod::Linear => "L",
        CouplingWeightMethod::Quadratic => "Q",
        CouplingWeightMethod::Cubic => "C",
    };
    let nodes_s = spec
        .surface_nodes
        .iter()
        .map(|n| n.0.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let w_s = spec
        .weights
        .iter()
        .map(|w| format!("{w:.17e}"))
        .collect::<Vec<_>>()
        .join(",");
    let dofs_s = spec
        .dofs
        .iter()
        .map(|&d| dof_to_code(d).to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{name_esc}|{}|{kind_s}|{wm_s}|{nodes_s}|{w_s}|{dofs_s}",
        spec.ref_node.0
    )
}

fn decode_coupling_spec(s: &str) -> Option<CouplingConstraintSpec> {
    let p: Vec<&str> = s.splitn(7, '|').collect();
    if p.len() < 7 {
        return None;
    }
    let kind = match p[2] {
        "K" => CouplingKind::Kinematic,
        "D" => CouplingKind::Distributing,
        _ => return None,
    };
    let weight_method = match p[3] {
        "L" => CouplingWeightMethod::Linear,
        "Q" => CouplingWeightMethod::Quadratic,
        "C" => CouplingWeightMethod::Cubic,
        _ => CouplingWeightMethod::Uniform,
    };
    let surface_nodes = p[4]
        .split(',')
        .filter(|t| !t.is_empty())
        .filter_map(|v| v.parse().ok().map(NodeId))
        .collect();
    let weights = p[5]
        .split(',')
        .filter(|t| !t.is_empty())
        .filter_map(|v| v.parse().ok())
        .collect();
    let dofs = p[6]
        .split(',')
        .filter(|t| !t.is_empty())
        .filter_map(|v| code_to_dof(v.parse().ok()?))
        .collect();
    Some(CouplingConstraintSpec {
        name: p[0].to_string(),
        ref_node: NodeId(p[1].parse().ok()?),
        surface_nodes,
        weights,
        kind,
        weight_method,
        dofs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtin::generate_quad4_grid;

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
            mesh: Arc::new(mesh),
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
                    temp_load_set_id: None,
                    temp_init_set_id: None,
                },
                SequentialStep {
                    id: 2,
                    name: "step2".to_string(),
                    parent_step_id: Some(1),
                    load_policy: StepInheritance::Inherit,
                    load_set_id: None,
                    constraint_policy: StepInheritance::Clear,
                    constraint_set_id: None,
                    temp_load_set_id: None,
                    temp_init_set_id: None,
                },
            ]),
            metadata: BTreeMap::new(),
            auto_spc: None,
            auto_spc_eps: None,
            springs: Vec::new(),
            bushings: Vec::new(),
            point_masses: Vec::new(),
            scalar_masses: Vec::new(),
            scalar_points: Vec::new(),
            wtmass: 1.0,
            thermal_load_sets: BTreeMap::new(),
            sol_type: SolutionType::Static101,
            eigen_methods: BTreeMap::new(),
            coupled_mass: false,
            frequency_tables: BTreeMap::new(),
            table_d1s: BTreeMap::new(),
            darea_loads: Vec::new(),
            rload1s: Vec::new(),
            rload2s: Vec::new(),
            dload_combos: BTreeMap::new(),
            lseqs: Vec::new(),
            tabdmp1s: BTreeMap::new(),
            param_g: 0.0,
            param_w3: 0.0,
            param_w4: 0.0,
            tsteps: BTreeMap::new(),
            tload1s: Vec::new(),
            tload2s: Vec::new(),
            nlparms: BTreeMap::new(),
            nlgeom: false,
            contact_pairs: Vec::new(),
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
            temp_load_set_id: None,
            temp_init_set_id: None,
        }]);
        assert!(bad_case.validate().is_err());
    }

    #[test]
    fn frequency_table_tabled1_and_tabdmp1_evaluation() {
        let ft = FrequencyTable {
            id: 1,
            specs: vec![
                FrequencySpec::Explicit(vec![50.0, 10.0, 20.0]),
                FrequencySpec::Linear {
                    f1: 10.0,
                    df: 10.0,
                    ndf: 2,
                },
                FrequencySpec::Logarithmic {
                    f1: 10.0,
                    f2: 1000.0,
                    ndf: 2,
                },
            ],
        };
        let freqs = ft.evaluate_frequencies();
        assert_eq!(freqs.len(), 6);
        let expected = [10.0, 20.0, 30.0, 50.0, 100.0, 1000.0];
        for (a, b) in freqs.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-11, "got {a}, expected {b}");
        }

        let td_lin = TableD1 {
            id: 1,
            x_axis: TableInterpMode::Linear,
            y_axis: TableInterpMode::Linear,
            points: vec![(0.0, 1.0), (10.0, 3.0)],
        };
        assert!((td_lin.evaluate(5.0) - 2.0).abs() < 1e-14);
        assert!((td_lin.evaluate(20.0) - 5.0).abs() < 1e-14);
        assert!((td_lin.evaluate(-5.0) - 0.0).abs() < 1e-14);

        let td_log = TableD1 {
            id: 2,
            x_axis: TableInterpMode::Log,
            y_axis: TableInterpMode::Log,
            points: vec![(1.0, 1.0), (100.0, 10000.0)],
        };
        assert!((td_log.evaluate(10.0) - 100.0).abs() < 1e-11);

        let dmp_crit = TabDmp1 {
            id: 10,
            damping_type: ModalDampingType::Crit,
            points: vec![(0.0, 0.02), (100.0, 0.04)],
        };
        let (g, zeta) = dmp_crit.evaluate_g_and_zeta(50.0);
        assert_eq!(g, 0.0);
        assert!((zeta - 0.03).abs() < 1e-15);

        let dmp_q = TabDmp1 {
            id: 11,
            damping_type: ModalDampingType::Q,
            points: vec![(0.0, 25.0), (100.0, 25.0)],
        };
        let (gq, zq) = dmp_q.evaluate_g_and_zeta(40.0);
        assert_eq!(gq, 0.0);
        assert!((zq - 0.02).abs() < 1e-15);
    }
}
