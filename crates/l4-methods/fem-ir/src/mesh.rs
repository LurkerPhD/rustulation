//! Canonical `MeshIR` with `(CellType, PropertyId)` SoA element blocks, VTK node/face
//! ordering, local coordinate frames, physical groups, and bidirectional `ExternalIdMap`.

use std::collections::{BTreeMap, HashMap, HashSet};

use kernel::data_plane::LocationTag;
use kernel::selection::EntitySet;
use kernel::telemetry::KernelResult;
use kits::spatial::{select_points, GeometryPredicate};
use serde::{Deserialize, Serialize};

use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ElemId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PropertyId(pub u32);

pub use continuum::MaterialId;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FrameId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GroupId(pub u32);

/// Supported solid, shell, and 1D structural element topologies following canonical VTK/CGNS ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CellType {
    Line2,
    Tri3,
    Tri6,
    Quad4,
    Quad8,
    Tet4,
    Tet10,
    Hex8,
    Hex20,
    Wedge6,
    Wedge15,
    Pyramid5,
}

const LINE2_COORDS: [[f64; 3]; 2] = [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
const TRI3_COORDS: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
const TRI6_COORDS: [[f64; 3]; 6] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.5, 0.0, 0.0],
    [0.5, 0.5, 0.0],
    [0.0, 0.5, 0.0],
];
const QUAD4_COORDS: [[f64; 3]; 4] = [
    [-1.0, -1.0, 0.0],
    [1.0, -1.0, 0.0],
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
];
const QUAD8_COORDS: [[f64; 3]; 8] = [
    [-1.0, -1.0, 0.0],
    [1.0, -1.0, 0.0],
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
];
const TET4_COORDS: [[f64; 3]; 4] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];
const TET10_COORDS: [[f64; 3]; 10] = [
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.5, 0.0, 0.0],
    [0.5, 0.5, 0.0],
    [0.0, 0.5, 0.0],
    [0.0, 0.0, 0.5],
    [0.5, 0.0, 0.5],
    [0.0, 0.5, 0.5],
];
const HEX8_COORDS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];
const HEX20_COORDS: [[f64; 3]; 20] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
    [0.0, -1.0, -1.0],
    [1.0, 0.0, -1.0],
    [0.0, 1.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, -1.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [-1.0, 0.0, 1.0],
    [-1.0, -1.0, 0.0],
    [1.0, -1.0, 0.0],
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
];
const WEDGE6_COORDS: [[f64; 3]; 6] = [
    [0.0, 0.0, -1.0],
    [1.0, 0.0, -1.0],
    [0.0, 1.0, -1.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
];
const WEDGE15_COORDS: [[f64; 3]; 15] = [
    [0.0, 0.0, -1.0],
    [1.0, 0.0, -1.0],
    [0.0, 1.0, -1.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    // Bottom triangle midsides (0-1, 1-2, 2-0)
    [0.5, 0.0, -1.0],
    [0.5, 0.5, -1.0],
    [0.0, 0.5, -1.0],
    // Top triangle midsides (3-4, 4-5, 5-3) -- canonical VTK_QUADRATIC_WEDGE ordering
    [0.5, 0.0, 1.0],
    [0.5, 0.5, 1.0],
    [0.0, 0.5, 1.0],
    // Vertical edge midsides (0-3, 1-4, 2-5)
    [0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
];
const PYRAMID5_COORDS: [[f64; 3]; 5] = [
    [-1.0, -1.0, 0.0],
    [1.0, -1.0, 0.0],
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

const LINE2_FACES: [&[usize]; 0] = [];
const TRI3_FACES: [&[usize]; 3] = [&[0, 1], &[1, 2], &[2, 0]];
const TRI6_FACES: [&[usize]; 3] = [&[0, 1, 3], &[1, 2, 4], &[2, 0, 5]];
const QUAD4_FACES: [&[usize]; 4] = [&[0, 1], &[1, 2], &[2, 3], &[3, 0]];
const QUAD8_FACES: [&[usize]; 4] = [&[0, 1, 4], &[1, 2, 5], &[2, 3, 6], &[3, 0, 7]];
const TET4_FACES: [&[usize]; 4] = [&[0, 2, 1], &[0, 1, 3], &[1, 2, 3], &[2, 0, 3]];
const TET10_FACES: [&[usize]; 4] = [
    &[0, 2, 1, 6, 5, 4],
    &[0, 1, 3, 4, 8, 7],
    &[1, 2, 3, 5, 9, 8],
    &[2, 0, 3, 6, 7, 9],
];
const HEX8_FACES: [&[usize]; 6] = [
    &[0, 3, 2, 1],
    &[4, 5, 6, 7],
    &[0, 1, 5, 4],
    &[1, 2, 6, 5],
    &[2, 3, 7, 6],
    &[3, 0, 4, 7],
];
const HEX20_FACES: [&[usize]; 6] = [
    &[0, 3, 2, 1, 11, 10, 9, 8],
    &[4, 5, 6, 7, 12, 13, 14, 15],
    &[0, 1, 5, 4, 8, 17, 12, 16],
    &[1, 2, 6, 5, 9, 18, 13, 17],
    &[2, 3, 7, 6, 10, 19, 14, 18],
    &[3, 0, 4, 7, 11, 16, 15, 19],
];
const WEDGE6_FACES: [&[usize]; 5] = [
    &[0, 2, 1],
    &[3, 4, 5],
    &[0, 1, 4, 3],
    &[1, 2, 5, 4],
    &[2, 0, 3, 5],
];
const WEDGE15_FACES: [&[usize]; 5] = [
    &[0, 2, 1, 8, 7, 6],
    &[3, 4, 5, 9, 10, 11],
    &[0, 1, 4, 3, 6, 13, 9, 12],
    &[1, 2, 5, 4, 7, 14, 10, 13],
    &[2, 0, 3, 5, 8, 12, 11, 14],
];
const PYRAMID5_FACES: [&[usize]; 5] = [
    &[0, 3, 2, 1],
    &[0, 1, 4],
    &[1, 2, 4],
    &[2, 3, 4],
    &[3, 0, 4],
];

impl CellType {
    pub fn num_nodes(&self) -> usize {
        match self {
            Self::Line2 => 2,
            Self::Tri3 => 3,
            Self::Tri6 => 6,
            Self::Quad4 => 4,
            Self::Quad8 => 8,
            Self::Tet4 => 4,
            Self::Tet10 => 10,
            Self::Hex8 => 8,
            Self::Hex20 => 20,
            Self::Wedge6 => 6,
            Self::Wedge15 => 15,
            Self::Pyramid5 => 5,
        }
    }

    pub fn dimension(&self) -> usize {
        match self {
            Self::Line2 => 1,
            Self::Tri3 | Self::Tri6 | Self::Quad4 | Self::Quad8 => 2,
            Self::Tet4
            | Self::Tet10
            | Self::Hex8
            | Self::Hex20
            | Self::Wedge6
            | Self::Wedge15
            | Self::Pyramid5 => 3,
        }
    }

    /// Standard VTK cell type ID for Binary VTU export.
    pub fn vtk_cell_type_id(&self) -> u8 {
        match self {
            Self::Line2 => 3,
            Self::Tri3 => 5,
            Self::Tri6 => 22,
            Self::Quad4 => 9,
            Self::Quad8 => 23,
            Self::Tet4 => 10,
            Self::Tet10 => 24,
            Self::Hex8 => 12,
            Self::Hex20 => 25,
            Self::Wedge6 => 13,
            Self::Wedge15 => 26,
            Self::Pyramid5 => 14,
        }
    }

    /// Canonical VTK reference-element node coordinates.
    pub fn reference_node_coords(&self) -> &'static [[f64; 3]] {
        match self {
            Self::Line2 => &LINE2_COORDS,
            Self::Tri3 => &TRI3_COORDS,
            Self::Tri6 => &TRI6_COORDS,
            Self::Quad4 => &QUAD4_COORDS,
            Self::Quad8 => &QUAD8_COORDS,
            Self::Tet4 => &TET4_COORDS,
            Self::Tet10 => &TET10_COORDS,
            Self::Hex8 => &HEX8_COORDS,
            Self::Hex20 => &HEX20_COORDS,
            Self::Wedge6 => &WEDGE6_COORDS,
            Self::Wedge15 => &WEDGE15_COORDS,
            Self::Pyramid5 => &PYRAMID5_COORDS,
        }
    }

    /// Canonical outward-oriented boundary edges (2D) or faces (3D).
    pub fn canonical_faces(&self) -> &'static [&'static [usize]] {
        match self {
            Self::Line2 => &LINE2_FACES,
            Self::Tri3 => &TRI3_FACES,
            Self::Tri6 => &TRI6_FACES,
            Self::Quad4 => &QUAD4_FACES,
            Self::Quad8 => &QUAD8_FACES,
            Self::Tet4 => &TET4_FACES,
            Self::Tet10 => &TET10_FACES,
            Self::Hex8 => &HEX8_FACES,
            Self::Hex20 => &HEX20_FACES,
            Self::Wedge6 => &WEDGE6_FACES,
            Self::Wedge15 => &WEDGE15_FACES,
            Self::Pyramid5 => &PYRAMID5_FACES,
        }
    }
}

/// Element formulation controlling 3D hexahedral (`Hex8`) strain/integration enhancement.
///
/// Carried per `ElementBlock` with `#[serde(default)]` for full backward compatibility
/// with existing serialized `CaseIR` JSON payloads. Non-`Hex8` element blocks ignore this field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Solid3DFormulation {
    /// Standard full 2x2x2 isoparametric Gauss-Legendre integration
    /// (NASTRAN `PSOLID` `IN=TWO`/`THREE` + `ISOP=FULL`/`1`, Abaqus `C3D8`).
    #[default]
    Standard,
    /// Hughes (1980) selective B-bar volumetric projection
    /// (eliminates volumetric locking as `nu -> 0.5` or under isochoric plastic flow).
    SelectiveBBar,
    /// Wilson-Taylor / QM6-3D 9-DOF incompatible bubble modes (`M_k(xi_k) = 1 - xi_k^2`)
    /// with Taylor et al. (1976) `(det(J_0) / det(J)) * J_0^{-T}` patch-test correction
    /// (NASTRAN `PSOLID` `IN=BUBBLE, ISOP=FULL`, Abaqus `C3D8I`).
    IncompatibleBubble,
    /// Andelfinger-Ramm (1993) 21-mode covariant Enhanced Assumed Strain (`EAS-21`:
    /// 9 normal + 12 shear modes pushed forward via `(det(J_0) / det(J)) * T_0`).
    /// Algebraically identical to MSC NASTRAN `PSOLID` default (`IN=blank/BUBBLE`,
    /// `ISOP=blank/REDUCED`) on rectangular bricks, rank-sufficient (zero hourglass modes),
    /// and exact on the 3D distorted patch test to machine precision.
    Eas21,
}

impl Solid3DFormulation {
    pub fn is_default(&self) -> bool {
        matches!(self, Self::Standard)
    }
}

/// Element formulation controlling 4-node quadrilateral shell (`Quad4`) membrane and transverse
/// shear behavior (mapped from NASTRAN `PARAM,QUAD4TYP`).
///
/// Carried per `ElementBlock` with `#[serde(default)]` for full backward compatibility
/// with existing serialized `CaseIR` JSON payloads. Non-`Quad4` element blocks ignore this field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quad4Formulation {
    /// Default MSC NASTRAN `CQUAD4`: Taylor-corrected 4-DOF QM6 incompatible membrane modes
    /// + MITC4 covariant transverse shear without residual bending flexibility.
    #[default]
    Default,
    /// Bathe & Dvorkin (1985) pure MITC4 (`PARAM,QUAD4TYP,MITC4`): bilinear isoparametric Q4
    /// membrane + pure MITC4 transverse shear (no QM6, no RBF).
    Mitc4,
    /// Original MITC4+ covariant membrane field (`PARAM,QUAD4TYP,MITC4+`).
    Mitc4Plus,
    /// Improved MITC4+ membrane interpolation (Ko, Lee & Bathe 2017).
    /// Explicit Rust/CaseIR selection, since the deck token does not encode a revision.
    Mitc4Plus2017,
    /// QM6 membrane with MacNeal (1978) residual bending flexibility.
    /// Explicit Rust/CaseIR selection, with the default formulation unchanged.
    Qm6Rbf,
    /// MYSTRAN `MIN4` (`PARAM,QUAD4TYP,MIN4`): selective-reduced-shear `QMEM1` membrane
    /// + MITC4 transverse shear without residual bending flexibility.
    Min4,
    /// MYSTRAN `MIN4T` (`PARAM,QUAD4TYP,MIN4T`): selective-reduced-shear `QMEM1` membrane
    /// + MITC4 transverse shear without residual bending flexibility.
    Min4T,
}

impl Quad4Formulation {
    pub fn is_default(&self) -> bool {
        matches!(self, Self::Default)
    }

    /// Returns `true` when Taylor-corrected 4-DOF QM6 incompatible membrane modes are enabled.
    #[inline]
    pub fn uses_qm6(self) -> bool {
        matches!(self, Self::Default | Self::Qm6Rbf)
    }

    /// Returns `true` when Hughes / MYSTRAN `QMEM1` selective reduced membrane shear (`B_bar_xy`)
    /// is used instead of full 2×2 membrane shear integration.
    #[inline]
    pub fn uses_sri_shear(self) -> bool {
        matches!(self, Self::Min4 | Self::Min4T)
    }

    /// Returns `true` when MacNeal (1978) residual bending flexibility (RBF) is added to
    /// transverse shear compliance `C_s = D_s^{-1} + F_RBF`.
    #[inline]
    pub fn uses_rbf(self) -> bool {
        matches!(self, Self::Qm6Rbf)
    }
}

/// Quadratic shell interpolation. MITC8 currently requires a planar mid-surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Quad8Formulation {
    #[default]
    ReducedShear,
    Mitc8,
}

impl Quad8Formulation {
    pub fn is_default(&self) -> bool {
        *self == Self::ReducedShear
    }
}

/// Per-element 1D structural member orientation, end pin releases, and rigid end offsets
/// (for `CellType::Line2` `CBAR` / `CBEAM` elements).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Line2ElementAux {
    /// Orientation vector `v` in global Cartesian coordinates lying in Plane 1 (`e1-e2`).
    pub v_orient: [f64; 3],
    /// End-A local DOF release bitmask (bits 0..5 = local DOFs 1..6: `u1, v2, v3, th1, th2, th3`).
    #[serde(default)]
    pub pa: u8,
    /// End-B local DOF release bitmask (bits 0..5 = local DOFs 1..6: `u1, v2, v3, th1, th2, th3`).
    #[serde(default)]
    pub pb: u8,
    /// End-A rigid end offset vector `w_A` in global Cartesian coordinates (`x_A' = x_A + wa`).
    #[serde(default)]
    pub wa: [f64; 3],
    /// End-B rigid end offset vector `w_B` in global Cartesian coordinates (`x_B' = x_B + wb`).
    #[serde(default)]
    pub wb: [f64; 3],
}

impl Default for Line2ElementAux {
    fn default() -> Self {
        Self {
            v_orient: [0.0, 1.0, 0.0],
            pa: 0,
            pb: 0,
            wa: [0.0; 3],
            wb: [0.0; 3],
        }
    }
}

/// Per-element material coordinate orientation for 2D/shell elements (`THETA` / `MCID`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ShellMaterialOrientation {
    /// Material 1-axis rotated counter-clockwise by `theta_deg` degrees about element `+e3`
    /// from edge `G1 -> G2` (NASTRAN QRG `THETA` convention).
    ThetaDeg(f64),
    /// Material 1-axis obtained by projecting the referenced coordinate frame's local x-axis
    /// onto the shell element plane (NASTRAN QRG `MCID` convention).
    Frame(FrameId),
}

impl Default for ShellMaterialOrientation {
    fn default() -> Self {
        Self::ThetaDeg(0.0)
    }
}

/// Contiguous element block bucketed by `(CellType, PropertyId)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementBlock {
    pub cell_type: CellType,
    pub property_id: PropertyId,
    pub elem_ids: Vec<ElemId>,
    /// Flat row-major connectivity of length `elem_ids.len() * cell_type.num_nodes()`.
    pub connectivity: Vec<NodeId>,
    /// 3D solid element formulation (used for `Hex8` and `Wedge6` blocks; defaults to `Standard`).
    #[serde(default, skip_serializing_if = "Solid3DFormulation::is_default")]
    pub solid3d_formulation: Solid3DFormulation,
    /// 4-node shell element formulation (used for `Quad4` blocks; defaults to MSC `CQUAD4`).
    #[serde(default, skip_serializing_if = "Quad4Formulation::is_default")]
    pub quad4_formulation: Quad4Formulation,
    /// 8-node shell interpolation. Older documents retain reduced transverse shear.
    #[serde(default, skip_serializing_if = "Quad8Formulation::is_default")]
    pub quad8_formulation: Quad8Formulation,
    /// Optional per-element 1D orientation/release/offset metadata for `CellType::Line2` blocks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub line2_aux: Vec<Line2ElementAux>,
    /// Optional per-element material orientation (`THETA` / `MCID`) for shell/2D element blocks.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shell_mat_orient: Vec<ShellMaterialOrientation>,
    /// Optional material coordinate frame (`PSOLID.CORDM`) for 3D solid blocks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_frame_id: Option<FrameId>,
    /// Optional custom Rust `ElementKernel` plugin identifier registered in `ElementRegistry`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_id: Option<String>,
    /// Optional scalar parameters forwarded directly to the custom `ElementKernel`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub kernel_params: BTreeMap<String, f64>,
}

impl ElementBlock {
    pub fn new(cell_type: CellType, property_id: PropertyId) -> Self {
        Self {
            cell_type,
            property_id,
            elem_ids: Vec::new(),
            connectivity: Vec::new(),
            solid3d_formulation: Solid3DFormulation::Standard,
            quad4_formulation: Quad4Formulation::Default,
            quad8_formulation: Quad8Formulation::default(),
            line2_aux: Vec::new(),
            shell_mat_orient: Vec::new(),
            material_frame_id: None,
            kernel_id: None,
            kernel_params: BTreeMap::new(),
        }
    }

    /// Binds this element block to a custom Rust `ElementKernel` plugin ID and scalar parameters.
    pub fn with_custom_kernel(
        mut self,
        kernel_id: impl Into<String>,
        params: BTreeMap<String, f64>,
    ) -> Self {
        self.kernel_id = Some(kernel_id.into());
        self.kernel_params = params;
        self
    }

    pub fn with_solid3d_formulation(mut self, formulation: Solid3DFormulation) -> Self {
        self.solid3d_formulation = formulation;
        self
    }

    pub fn with_material_frame(mut self, frame_id: FrameId) -> Self {
        self.material_frame_id = Some(frame_id);
        self
    }

    pub fn push_element(&mut self, elem_id: ElemId, nodes: &[NodeId]) -> KernelResult<()> {
        if nodes.len() != self.cell_type.num_nodes() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "CellType {:?} requires {} nodes, got {}",
                    self.cell_type,
                    self.cell_type.num_nodes(),
                    nodes.len()
                ),
            ));
        }
        self.elem_ids.push(elem_id);
        self.connectivity.extend_from_slice(nodes);
        Ok(())
    }

    /// Appends a 2-node 1D structural element together with its per-element orientation/release/offset metadata.
    pub fn push_line2_element(
        &mut self,
        elem_id: ElemId,
        nodes: [NodeId; 2],
        aux: Line2ElementAux,
    ) -> KernelResult<()> {
        if self.cell_type != CellType::Line2 {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "push_line2_element requires CellType::Line2, got {:?}",
                    self.cell_type
                ),
            ));
        }
        self.elem_ids.push(elem_id);
        self.connectivity.extend_from_slice(&nodes);
        self.line2_aux.push(aux);
        Ok(())
    }

    pub fn num_elems(&self) -> usize {
        self.elem_ids.len()
    }

    pub fn nodes_of(&self, local_idx: usize) -> &[NodeId] {
        let npe = self.cell_type.num_nodes();
        let start = local_idx * npe;
        &self.connectivity[start..start + npe]
    }

    pub fn line2_aux_of(&self, local_idx: usize) -> Option<&Line2ElementAux> {
        self.line2_aux.get(local_idx)
    }

    /// Appends a shell/2D element with an explicit material orientation (`THETA` or `MCID`).
    pub fn push_shell_element_with_orient(
        &mut self,
        elem_id: ElemId,
        nodes: &[NodeId],
        orient: ShellMaterialOrientation,
    ) -> KernelResult<()> {
        let prev_len = self.elem_ids.len();
        self.push_element(elem_id, nodes)?;
        if self.shell_mat_orient.is_empty() && !matches!(orient, ShellMaterialOrientation::ThetaDeg(t) if t == 0.0) {
            self.shell_mat_orient
                .resize(prev_len, ShellMaterialOrientation::ThetaDeg(0.0));
            self.shell_mat_orient.push(orient);
        } else if !self.shell_mat_orient.is_empty() {
            self.shell_mat_orient.push(orient);
        }
        Ok(())
    }

    /// Returns the material orientation for `local_idx` (defaults to `ThetaDeg(0.0)` when omitted).
    pub fn shell_orient_of(&self, local_idx: usize) -> ShellMaterialOrientation {
        self.shell_mat_orient
            .get(local_idx)
            .copied()
            .unwrap_or(ShellMaterialOrientation::ThetaDeg(0.0))
    }

    pub fn validate(&self, num_nodes: usize) -> KernelResult<()> {
        let expected = self.elem_ids.len() * self.cell_type.num_nodes();
        if self.connectivity.len() != expected {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "ElementBlock connectivity length {} != num_elems * nodes_per_elem ({})",
                    self.connectivity.len(),
                    expected
                ),
            ));
        }
        if !self.line2_aux.is_empty() {
            if self.cell_type != CellType::Line2 {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "line2_aux is only valid on CellType::Line2 blocks, got {:?}",
                        self.cell_type
                    ),
                ));
            }
            if self.line2_aux.len() != self.elem_ids.len() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "ElementBlock line2_aux length {} != num_elems ({})",
                        self.line2_aux.len(),
                        self.elem_ids.len()
                    ),
                ));
            }
            for (idx, aux) in self.line2_aux.iter().enumerate() {
                if aux.v_orient.iter().any(|v| !v.is_finite())
                    || aux.wa.iter().any(|v| !v.is_finite())
                    || aux.wb.iter().any(|v| !v.is_finite())
                {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("Line2ElementAux at index {idx} contains non-finite value"),
                    ));
                }
            }
        }
        if !self.shell_mat_orient.is_empty() {
            if self.shell_mat_orient.len() != self.elem_ids.len() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "ElementBlock shell_mat_orient length {} != num_elems ({})",
                        self.shell_mat_orient.len(),
                        self.elem_ids.len()
                    ),
                ));
            }
            for (idx, orient) in self.shell_mat_orient.iter().enumerate() {
                if let ShellMaterialOrientation::ThetaDeg(deg) = orient {
                    if !deg.is_finite() {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::NonFiniteValue,
                            format!(
                                "ShellMaterialOrientation::ThetaDeg at index {idx} is non-finite"
                            ),
                        ));
                    }
                }
            }
        }
        for &nid in &self.connectivity {
            if nid.0 >= num_nodes {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Node index {} out of bounds (num_nodes = {})", nid.0, num_nodes),
                ));
            }
        }
        Ok(())
    }
}

/// Coordinate frame geometry type (maps cleanly to `.bdf` `CORD2R/C/S`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FrameKind {
    Rectangular,
    Cylindrical,
    Spherical,
}

/// Local coordinate frame attached to nodes (`CD`) or geometry definition (`CP`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LocalFrame {
    pub id: FrameId,
    pub kind: FrameKind,
    pub origin: [f64; 3],
    /// Orthonormal basis vectors `[e1, e2, e3]` expressed in global Cartesian coordinates.
    pub axes: [[f64; 3]; 3],
}

impl LocalFrame {
    pub fn global() -> Self {
        Self {
            id: FrameId(0),
            kind: FrameKind::Rectangular,
            origin: [0.0, 0.0, 0.0],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
    }

    /// Returns the local-to-global orthogonal basis `[e1, e2, e3]` at a global point `point`.
    pub fn basis_at(&self, point: [f64; 3]) -> [[f64; 3]; 3] {
        match self.kind {
            FrameKind::Rectangular => self.axes,
            FrameKind::Cylindrical => {
                let d = [
                    point[0] - self.origin[0],
                    point[1] - self.origin[1],
                    point[2] - self.origin[2],
                ];
                let x_loc = dot3(d, self.axes[0]);
                let y_loc = dot3(d, self.axes[1]);
                let r = (x_loc * x_loc + y_loc * y_loc).sqrt();
                if r <= 1e-15 {
                    return self.axes;
                }
                let c = x_loc / r;
                let s = y_loc / r;
                let er = add_scaled3(self.axes[0], c, self.axes[1], s);
                let et = add_scaled3(self.axes[0], -s, self.axes[1], c);
                [er, et, self.axes[2]]
            }
            FrameKind::Spherical => {
                let d = [
                    point[0] - self.origin[0],
                    point[1] - self.origin[1],
                    point[2] - self.origin[2],
                ];
                let x_loc = dot3(d, self.axes[0]);
                let y_loc = dot3(d, self.axes[1]);
                let z_loc = dot3(d, self.axes[2]);
                let rho = (x_loc * x_loc + y_loc * y_loc + z_loc * z_loc).sqrt();
                let r_xy = (x_loc * x_loc + y_loc * y_loc).sqrt();
                if rho <= 1e-15 || r_xy <= 1e-15 {
                    return self.axes;
                }
                let cp = x_loc / r_xy;
                let sp = y_loc / r_xy;
                let ct = z_loc / rho;
                let st = r_xy / rho;
                let e_phi = add_scaled3(self.axes[0], -sp, self.axes[1], cp);
                let e_xy = add_scaled3(self.axes[0], cp, self.axes[1], sp);
                let e_r = add_scaled3(e_xy, st, self.axes[2], ct);
                let e_theta = add_scaled3(e_xy, ct, self.axes[2], -st);
                [e_r, e_theta, e_phi]
            }
        }
    }

    /// Transforms a 3D vector from this local frame at `point` into global Cartesian coordinates:
    /// `v_global = Q * v_local = e1 * v_local[0] + e2 * v_local[1] + e3 * v_local[2]`.
    pub fn local_to_global_vec(&self, point: [f64; 3], v_local: [f64; 3]) -> [f64; 3] {
        let b = self.basis_at(point);
        [
            b[0][0] * v_local[0] + b[1][0] * v_local[1] + b[2][0] * v_local[2],
            b[0][1] * v_local[0] + b[1][1] * v_local[1] + b[2][1] * v_local[2],
            b[0][2] * v_local[0] + b[1][2] * v_local[1] + b[2][2] * v_local[2],
        ]
    }

    /// Transforms a 3D vector from global Cartesian coordinates into this local frame at `point`:
    /// `v_local = Q^T * v_global = [e1 · v_global, e2 · v_global, e3 · v_global]`.
    pub fn global_to_local_vec(&self, point: [f64; 3], v_global: [f64; 3]) -> [f64; 3] {
        let b = self.basis_at(point);
        [
            dot3(b[0], v_global),
            dot3(b[1], v_global),
            dot3(b[2], v_global),
        ]
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn add_scaled3(a: [f64; 3], sa: f64, b: [f64; 3], sb: f64) -> [f64; 3] {
    [
        a[0] * sa + b[0] * sb,
        a[1] * sa + b[1] * sb,
        a[2] * sa + b[2] * sb,
    ]
}

/// Element inclusion rule when lifting a point predicate onto finite elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionMode {
    /// Element is selected if its geometric centroid satisfies the predicate.
    Centroid,
    /// Element is selected if ALL of its corner/element nodes satisfy the predicate.
    AllNodes,
    /// Element is selected if ANY of its nodes satisfies the predicate.
    AnyNode,
}

/// Named node/element group carrying semantic names and aliases (e.g. `$ HMNAME`, `$ ANSA_NAME`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicalGroup {
    pub id: GroupId,
    pub name: String,
    pub aliases: Vec<String>,
    pub nodes: Vec<NodeId>,
    pub elements: Vec<ElemId>,
}

/// Bidirectional mapping between internal dense IDs and original external `.bdf`/`.inp` IDs.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalIdMap {
    pub node_int_to_ext: Vec<i64>,
    pub node_ext_to_int: HashMap<i64, NodeId>,
    pub elem_int_to_ext: Vec<i64>,
    pub elem_ext_to_int: HashMap<i64, ElemId>,
    pub prop_int_to_ext: BTreeMap<PropertyId, i64>,
    pub prop_ext_to_int: HashMap<i64, PropertyId>,
    pub mat_int_to_ext: BTreeMap<MaterialId, i64>,
    pub mat_ext_to_int: HashMap<i64, MaterialId>,
}

impl ExternalIdMap {
    /// Creates a 1-based external ID mapping (`internal i <-> external i + 1`).
    pub fn one_based(num_nodes: usize, num_elems: usize) -> Self {
        let mut map = Self::default();
        for i in 0..num_nodes {
            let ext = (i + 1) as i64;
            map.node_int_to_ext.push(ext);
            map.node_ext_to_int.insert(ext, NodeId(i));
        }
        for i in 0..num_elems {
            let ext = (i + 1) as i64;
            map.elem_int_to_ext.push(ext);
            map.elem_ext_to_int.insert(ext, ElemId(i));
        }
        map
    }

    pub fn external_node_id(&self, id: NodeId) -> Option<i64> {
        self.node_int_to_ext.get(id.0).copied()
    }

    pub fn internal_node_id(&self, ext: i64) -> Option<NodeId> {
        self.node_ext_to_int.get(&ext).copied()
    }

    pub fn external_elem_id(&self, id: ElemId) -> Option<i64> {
        self.elem_int_to_ext.get(id.0).copied()
    }

    pub fn internal_elem_id(&self, ext: i64) -> Option<ElemId> {
        self.elem_ext_to_int.get(&ext).copied()
    }
}

/// Format-agnostic mesh intermediate representation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshIR {
    pub coords: Vec<[f64; 3]>,
    pub blocks: Vec<ElementBlock>,
    pub groups: Vec<PhysicalGroup>,
    pub frames: BTreeMap<FrameId, LocalFrame>,
    pub node_frames: BTreeMap<NodeId, FrameId>,
    pub external_ids: ExternalIdMap,
    pub units_tag: Option<String>,
}

impl MeshIR {
    pub fn num_nodes(&self) -> usize {
        self.coords.len()
    }

    pub fn num_elements(&self) -> usize {
        self.blocks.iter().map(ElementBlock::num_elems).sum()
    }

    /// Estimates heap + struct memory footprint in bytes for deduplicated `Arc<MeshIR>` accounting.
    pub fn estimated_bytes(&self) -> usize {
        let coords = self.coords.len() * std::mem::size_of::<[f64; 3]>();
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| {
                std::mem::size_of::<ElementBlock>()
                    + b.elem_ids.len() * std::mem::size_of::<ElemId>()
                    + b.connectivity.len() * std::mem::size_of::<NodeId>()
                    + b.shell_mat_orient.len() * std::mem::size_of::<ShellMaterialOrientation>()
                    + b.line2_aux.len() * std::mem::size_of::<Line2ElementAux>()
            })
            .sum();
        let groups: usize = self
            .groups
            .iter()
            .map(|g| {
                std::mem::size_of::<PhysicalGroup>()
                    + g.name.len()
                    + g.nodes.len() * std::mem::size_of::<NodeId>()
                    + g.elements.len() * std::mem::size_of::<ElemId>()
            })
            .sum();
        let frames = self.frames.len() * std::mem::size_of::<LocalFrame>()
            + self.node_frames.len() * (std::mem::size_of::<NodeId>() + std::mem::size_of::<FrameId>());
        let ext_ids = (self.external_ids.node_int_to_ext.len()
            + self.external_ids.elem_int_to_ext.len())
            * (std::mem::size_of::<i64>() * 2 + std::mem::size_of::<usize>());
        std::mem::size_of::<MeshIR>() + coords + blocks + groups + frames + ext_ids
    }

    pub fn coord(&self, node: NodeId) -> [f64; 3] {
        self.coords[node.0]
    }

    /// Returns the orthonormal local-to-global basis `[e1, e2, e3]` at `node` (its `CD` frame).
    ///
    /// Nodes without an entry in `node_frames` use the global Cartesian identity basis.
    /// Fails closed with `DomainErrorCode::InvalidTopology` if `node` is out of bounds or
    /// references a missing `FrameId`.
    pub fn node_basis(&self, node: NodeId) -> KernelResult<[[f64; 3]; 3]> {
        if node.0 >= self.coords.len() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "NodeId {:?} out of bounds (num_nodes = {})",
                    node,
                    self.coords.len()
                ),
            ));
        }
        match self.node_frames.get(&node) {
            None => Ok([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            Some(&fid) => {
                let frame = self.frames.get(&fid).ok_or_else(|| {
                    domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("node_frames references missing FrameId {:?} for {:?}", fid, node),
                    )
                })?;
                Ok(frame.basis_at(self.coords[node.0]))
            }
        }
    }

    pub fn group_by_name(&self, name: &str) -> Option<&PhysicalGroup> {
        self.groups
            .iter()
            .find(|g| g.name == name || g.aliases.iter().any(|a| a == name))
    }

    /// Computes `[x, y, z]` geometric centroids for all elements in flat block order.
    pub fn element_centroids(&self) -> Vec<[f64; 3]> {
        let mut out = Vec::with_capacity(self.num_elements());
        for block in &self.blocks {
            let nn = block.cell_type.num_nodes();
            let inv = 1.0 / (nn as f64);
            for e in 0..block.num_elems() {
                let conn = &block.connectivity[e * nn..(e + 1) * nn];
                let mut c = [0.0_f64; 3];
                for &nid in conn {
                    let p = self.coords[nid.0];
                    c[0] += p[0];
                    c[1] += p[1];
                    c[2] += p[2];
                }
                out.push([c[0] * inv, c[1] * inv, c[2] * inv]);
            }
        }
        out
    }

    /// Computes geometric measure (length for 1D, area for 2D, volume for 3D) for all elements
    /// in flat block order, suitable for subdomain scalar integration `\int_\Omega f d\Omega`.
    pub fn element_measures(&self) -> Vec<f64> {
        fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
        }
        fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        }
        fn norm3(v: [f64; 3]) -> f64 {
            (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
        }
        fn tet_vol(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
            let ab = sub3(b, a);
            let ac = sub3(c, a);
            let ad = sub3(d, a);
            dot3(ab, cross3(ac, ad)).abs() / 6.0
        }

        let mut out = Vec::with_capacity(self.num_elements());
        for block in &self.blocks {
            let nn = block.cell_type.num_nodes();
            for e in 0..block.num_elems() {
                let conn = &block.connectivity[e * nn..(e + 1) * nn];
                let p = |k: usize| self.coords[conn[k].0];
                let m = match block.cell_type {
                    CellType::Line2 => norm3(sub3(p(1), p(0))),
                    CellType::Tri3 | CellType::Tri6 => {
                        0.5 * norm3(cross3(sub3(p(1), p(0)), sub3(p(2), p(0))))
                    }
                    CellType::Quad4 | CellType::Quad8 => {
                        let a1 = 0.5 * norm3(cross3(sub3(p(1), p(0)), sub3(p(2), p(0))));
                        let a2 = 0.5 * norm3(cross3(sub3(p(2), p(0)), sub3(p(3), p(0))));
                        a1 + a2
                    }
                    CellType::Tet4 | CellType::Tet10 => tet_vol(p(0), p(1), p(2), p(3)),
                    CellType::Pyramid5 => {
                        tet_vol(p(0), p(1), p(2), p(4)) + tet_vol(p(0), p(2), p(3), p(4))
                    }
                    CellType::Wedge6 | CellType::Wedge15 => {
                        tet_vol(p(0), p(1), p(2), p(3))
                            + tet_vol(p(1), p(2), p(3), p(4))
                            + tet_vol(p(2), p(3), p(4), p(5))
                    }
                    CellType::Hex8 | CellType::Hex20 => {
                        // Exact 6-tetrahedron decomposition of hexahedron corners 0..8.
                        tet_vol(p(0), p(1), p(3), p(4))
                            + tet_vol(p(1), p(2), p(3), p(6))
                            + tet_vol(p(1), p(4), p(5), p(6))
                            + tet_vol(p(3), p(4), p(6), p(7))
                            + tet_vol(p(1), p(3), p(4), p(6))
                    }
                };
                out.push(m);
            }
        }
        out
    }

    /// Selects nodes satisfying a declarative L2 [`GeometryPredicate`].
    pub fn select_nodes(&self, pred: &GeometryPredicate) -> KernelResult<EntitySet> {
        select_points(&self.coords, LocationTag::new("Node"), pred)
    }

    /// Selects elements (by flat global element index `0..self.num_elements()`) satisfying
    /// a declarative L2 [`GeometryPredicate`] under [`SelectionMode`].
    pub fn select_elements(
        &self,
        pred: &GeometryPredicate,
        mode: SelectionMode,
    ) -> KernelResult<EntitySet> {
        match mode {
            SelectionMode::Centroid => {
                let centroids = self.element_centroids();
                select_points(&centroids, LocationTag::new("Element"), pred)
            }
            SelectionMode::AllNodes | SelectionMode::AnyNode => {
                let node_set = self.select_nodes(pred)?;
                let mut elem_hits = Vec::new();
                let mut flat_idx = 0usize;
                for block in &self.blocks {
                    let nn = block.cell_type.num_nodes();
                    for e in 0..block.num_elems() {
                        let conn = &block.connectivity[e * nn..(e + 1) * nn];
                        let matched = match mode {
                            SelectionMode::AllNodes => {
                                conn.iter().all(|nid| node_set.contains(nid.0))
                            }
                            SelectionMode::AnyNode => {
                                conn.iter().any(|nid| node_set.contains(nid.0))
                            }
                            SelectionMode::Centroid => unreachable!(),
                        };
                        if matched {
                            elem_hits.push(flat_idx);
                        }
                        flat_idx += 1;
                    }
                }
                Ok(EntitySet::new(LocationTag::new("Element"), elem_hits))
            }
        }
    }

    /// Integrates a per-element scalar field over a selected subdomain `domain`:
    /// `\int_\Omega f \, d\Omega = \sum_{e \in \Omega} |K_e| f_e`.
    pub fn integrate_element_scalar(
        &self,
        domain: &EntitySet,
        elem_values: &[f64],
    ) -> KernelResult<f64> {
        let n_elems = self.num_elements();
        if elem_values.len() != n_elems {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "integrate_element_scalar expected {} values, got {}",
                    n_elems,
                    elem_values.len()
                ),
            ));
        }
        let measures = self.element_measures();
        let mut acc = 0.0_f64;
        for &idx in domain.as_slice() {
            if idx >= n_elems {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("EntitySet element index {idx} out of bounds (num_elements={n_elems})"),
                ));
            }
            let val = elem_values[idx];
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite element value at index {idx}"),
                ));
            }
            acc += measures[idx] * val;
        }
        Ok(acc)
    }

    /// Validates coordinates, element block connectivities, unique element IDs, and node frames.
    pub fn validate(&self) -> KernelResult<()> {
        for (idx, c) in self.coords.iter().enumerate() {
            if c.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("Node {} has non-finite coordinates", idx),
                ));
            }
        }
        let mut seen_elems = HashSet::new();
        for block in &self.blocks {
            block.validate(self.coords.len())?;
            if let Some(fid) = block.material_frame_id {
                if fid != FrameId(0) && !self.frames.contains_key(&fid) {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("ElementBlock material_frame_id references missing {:?}", fid),
                    ));
                }
            }
            for orient in &block.shell_mat_orient {
                if let ShellMaterialOrientation::Frame(fid) = orient {
                    if *fid != FrameId(0) && !self.frames.contains_key(fid) {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidTopology,
                            format!("shell_mat_orient references missing {:?}", fid),
                        ));
                    }
                }
            }
            for &eid in &block.elem_ids {
                if !seen_elems.insert(eid) {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("Duplicate ElemId {:?}", eid),
                    ));
                }
            }
        }
        for (&nid, &fid) in &self.node_frames {
            if nid.0 >= self.coords.len() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("node_frames references invalid NodeId {:?}", nid),
                ));
            }
            if !self.frames.contains_key(&fid) {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("node_frames references missing FrameId {:?}", fid),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vtk_canonical_cells_have_consistent_coords_and_outward_faces() {
        let all_cells = [
            CellType::Line2,
            CellType::Tri3,
            CellType::Quad4,
            CellType::Quad8,
            CellType::Tet4,
            CellType::Tet10,
            CellType::Hex8,
            CellType::Hex20,
            CellType::Wedge6,
            CellType::Wedge15,
            CellType::Pyramid5,
        ];
        for ct in all_cells {
            let coords = ct.reference_node_coords();
            assert_eq!(coords.len(), ct.num_nodes());

            // Centroid of reference element.
            let mut centroid = [0.0; 3];
            for c in coords {
                for k in 0..3 {
                    centroid[k] += c[k] / (coords.len() as f64);
                }
            }

            for face in ct.canonical_faces() {
                for &idx in *face {
                    assert!(idx < ct.num_nodes());
                }
                if ct.dimension() == 3 {
                    let p0 = coords[face[0]];
                    let p1 = coords[face[1]];
                    let p2 = coords[face[2]];
                    let u = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                    let v = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                    let n = [
                        u[1] * v[2] - u[2] * v[1],
                        u[2] * v[0] - u[0] * v[2],
                        u[0] * v[1] - u[1] * v[0],
                    ];
                    let to_face = [p0[0] - centroid[0], p0[1] - centroid[1], p0[2] - centroid[2]];
                    assert!(
                        dot3(n, to_face) > 0.0,
                        "Face {:?} of {:?} is not outward-oriented",
                        face,
                        ct
                    );
                }
            }
        }
    }

    #[test]
    fn local_frame_vector_transforms_and_node_basis_round_trip() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let frame_rect = LocalFrame {
            id: FrameId(1),
            kind: FrameKind::Rectangular,
            origin: [0.0; 3],
            axes: [[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]],
        };
        let v_loc = [2.0, -3.0, 5.0];
        let v_glob = frame_rect.local_to_global_vec([1.0, 2.0, 3.0], v_loc);
        let v_back = frame_rect.global_to_local_vec([1.0, 2.0, 3.0], v_glob);
        for k in 0..3 {
            assert!((v_back[k] - v_loc[k]).abs() < 1e-14);
        }
        assert!((v_glob[0] - (5.0 * s)).abs() < 1e-14);
        assert!((v_glob[1] - (-1.0 * s)).abs() < 1e-14);
        assert!((v_glob[2] - 5.0).abs() < 1e-14);

        let frame_cyl = LocalFrame {
            id: FrameId(2),
            kind: FrameKind::Cylindrical,
            origin: [0.0; 3],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        };
        let pt = [0.0, 2.0, 1.0]; // theta = 90 deg => er = +y, et = -x, ez = +z
        let mut mesh = MeshIR {
            coords: vec![[0.0, 0.0, 0.0], pt],
            frames: BTreeMap::from([(FrameId(1), frame_rect), (FrameId(2), frame_cyl)]),
            node_frames: BTreeMap::from([(NodeId(1), FrameId(2))]),
            ..Default::default()
        };
        let b0 = mesh.node_basis(NodeId(0)).unwrap();
        assert_eq!(b0, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let b1 = mesh.node_basis(NodeId(1)).unwrap();
        assert!((b1[0][1] - 1.0).abs() < 1e-15 && (b1[1][0] + 1.0).abs() < 1e-15);

        mesh.node_frames.insert(NodeId(0), FrameId(99));
        assert!(mesh.node_basis(NodeId(0)).is_err());
    }
}
