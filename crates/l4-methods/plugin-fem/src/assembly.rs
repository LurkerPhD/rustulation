//! SoA-bucketed global FEM assembly (`Builder -> Frozen CscMatrix`) for all v0.1 solid elements
//! (`Tri3`, `Quad4`, `Quad8`, `Tet4`, `Tet10`, `Hex8`, `Hex20`), optional selective `B-bar`,
//! consistent Neumann traction/pressure/body-force assembly, constraint matrix assembly,
//! and linear + nonlinear incremental tangent & internal-force recovery.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, DeviceKind, FieldBuffer, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PrecondRequirement, Symmetry, SystemProperties,
};
use kernel::telemetry::KernelResult;
use continuum::{
    rotate_shear_2x2, rotate_stiffness_2d, rotate_stiffness_3d, rotate_strain_3d_global_to_local,
    rotate_stress_3d_local_to_global, rotate_stress_vec_2d, AnalysisMode, ConstitutiveBatchInput,
    ConstitutiveBatchOutput, ConstitutiveModel, EngineeringStrain, FiniteStrainConstitutiveModel,
    Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_FEM};
use fem_ir::{
    compute_support_reactions, AnalysisSequence, CaseIR, CellType, CompositePly, ConstraintSet,
    DofKind, DofLayout, DofLayoutBuilder, ElemId, ElementBlock, FrameId, LoadSet, LocalFrame,
    MaterialId, MeshIR, NodeId, PhysicalSystem, PropertyId, Quad4Formulation, SectionSpec,
    Solid3DFormulation,
    ThermalLoadSet,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::beam::{
    beam_body_forces_global, beam_geometry, beam_global_stiffness, beam_pload1_global,
    beam_recover_with_thermal, beam_thermal_loads_global, rod_body_forces_12, rod_body_forces_6,
    rod_geometry, rod_recover_12_with_thermal, rod_recover_6_with_thermal, rod_stiffness_12x12,
    rod_stiffness_6x6, rod_thermal_loads_12, rod_thermal_loads_6, BeamMaterial, BeamProperties,
    RodProperties,
};
use crate::constraints::assemble_constraint_matrices;
use crate::contact::{assemble_contact_contributions, ContactAssemblyOutput, ContactState};
use crate::nlgeom::assemble_total_lagrangian_stateful_into;
use crate::prestressed::ElementActivityMask;
use crate::discrete::{
    bushing_active_dof_flags, bushing_kinematic_rows, point_mass_gravity_load,
    point_mass_rforce_load, rforce_acceleration_at, scalar_spring_vector,
    scatter_scalar_mass_gravity,
};
use crate::element_kernel::{ElementEvalContext, ElementKernel, ElementRegistry};
use crate::hex20::{
    hex20_element_body_forces, hex20_element_internal_forces, hex20_element_stiffness,
    hex20_gauss_points, hex20_gauss_rule, hex20_shape, hex20_strain_at, quad8_face_3d_pressure,
    quad8_face_3d_traction_bilinear, quad8_face_3d_traction_quadratic,
    quad8_face_3d_traction_uniform, Hex20GeometryAtPoint,
};
use crate::hex8::{
    hex8_apply_bbar, hex8_bubble_ba, hex8_condensed_stiffness, hex8_condensed_thermal_loads,
    hex8_eas21_ba, hex8_element_body_forces, hex8_element_internal_forces, hex8_element_stiffness,
    hex8_enhanced_residual_and_kaa, hex8_enhanced_strain_at, hex8_gauss_points, hex8_shape,
    hex8_strain_at, quad4_face_3d_pressure, quad4_face_3d_traction_bilinear,
    quad4_face_3d_traction_uniform, solve_dense_linear_system, Hex8GeometryAtPoint,
    HEX8_BUBBLE_MODES, HEX8_EAS21_MODES, HEX8_GAUSS_POINTS, HEX8_GAUSS_WEIGHTS,
};
use crate::pyramid5::{
    pyramid5_element_body_forces, pyramid5_element_internal_forces, pyramid5_element_stiffness,
    pyramid5_gauss_points, pyramid5_shape, pyramid5_strain_at, Pyramid5GeometryAtPoint,
    PYRAMID5_GAUSS_POINTS, PYRAMID5_GAUSS_WEIGHTS,
};
use crate::quad4::{
    extract_in_plane_tangent_3x3, quad4_apply_bbar, quad4_edge_traction_linear,
    quad4_edge_traction_uniform, quad4_element_body_forces, quad4_element_internal_forces,
    quad4_element_stiffness, quad4_gauss_points, quad4_shape, quad4_strain_at,
    Quad4GeometryAtPoint, QUAD4_GAUSS_POINTS, QUAD4_GAUSS_WEIGHTS,
};
use crate::quad8::{
    quad8_edge_pressure, quad8_edge_traction_quadratic, quad8_edge_traction_uniform,
    quad8_element_body_forces, quad8_element_internal_forces, quad8_element_stiffness,
    quad8_gauss_points, quad8_shape, quad8_strain_at, Quad8GeometryAtPoint, QUAD8_GAUSS_POINTS,
    QUAD8_GAUSS_WEIGHTS,
};
use crate::shell::{
    quad4_shell_body_forces, quad4_shell_geometry, quad4_shell_recover_with_thermal,
    quad4_shell_stiffness, quad4_shell_surface_traction, quad4_shell_thermal_loads,
    quad8_shell_body_forces, quad8_shell_geometry, quad8_shell_recover_with_thermal,
    quad8_shell_stiffness, quad8_shell_surface_traction, quad8_shell_thermal_loads,
    shell_element_theta_rad, tri3_shell_body_forces, tri3_shell_geometry,
    tri3_shell_recover_with_thermal, tri3_shell_stiffness, tri3_shell_surface_traction,
    tri3_shell_thermal_loads, tri6_shell_body_forces, tri6_shell_geometry,
    tri6_shell_recover_with_thermal, tri6_shell_stiffness, tri6_shell_surface_traction,
    tri6_shell_thermal_loads, Quad4ShellGeometry, Quad8ShellGeometry, ShellConstitutive,
    ShellElemThermal, Tri3ShellGeometry, Tri6ShellGeometry,
};
use crate::tet10::{
    tet10_element_body_forces, tet10_element_internal_forces, tet10_element_stiffness,
    tet10_gauss_points, tet10_shape, tet10_strain_at, tri6_face_pressure,
    tri6_face_traction_linear, tri6_face_traction_quadratic, tri6_face_traction_uniform,
    Tet10GeometryAtPoint, TET10_GAUSS_POINTS, TET10_GAUSS_WEIGHTS,
};
use crate::tet4::{
    tet4_element_body_forces, tet4_element_internal_forces, tet4_element_stiffness,
    tet4_gauss_point, tet4_strain_at, tri3_face_pressure, tri3_face_traction_linear,
    tri3_face_traction_uniform, Tet4GeometryAtPoint, TET4_GAUSS_WEIGHT,
};
use crate::tri3::{
    tri3_element_body_forces, tri3_element_internal_forces, tri3_element_stiffness,
    tri3_gauss_point, tri3_strain_at, Tri3GeometryAtPoint, TRI3_GAUSS_WEIGHT,
};
use crate::tri6::{
    tri6_edge_traction_quadratic, tri6_edge_traction_uniform, tri6_element_body_forces,
    tri6_element_internal_forces, tri6_element_stiffness, tri6_gauss_points, tri6_shape,
    tri6_strain_at, Tri6GeometryAtPoint, TRI6_GAUSS_POINTS,
};
use crate::wedge15::{
    wedge15_element_body_forces, wedge15_element_internal_forces, wedge15_element_stiffness,
    wedge15_gauss_points, wedge15_gauss_rule, wedge15_shape, wedge15_strain_at,
    Wedge15GeometryAtPoint,
};
use crate::wedge6::{
    wedge6_bubble_ba, wedge6_condensed_stiffness, wedge6_condensed_thermal_loads, wedge6_eas9_ba,
    wedge6_element_body_forces, wedge6_element_internal_forces, wedge6_element_stiffness,
    wedge6_enhanced_residual_and_kaa, wedge6_enhanced_strain_at, wedge6_gauss_points, wedge6_shape,
    wedge6_strain_at, Wedge6GeometryAtPoint, WEDGE6_BUBBLE_MODES, WEDGE6_EAS9_MODES,
    WEDGE6_GAUSS_POINTS, WEDGE6_GAUSS_WEIGHTS,
};

/// Extracts a sub-block containing only elements at `local_indices` while preserving all
/// per-element auxiliary metadata (`line2_aux`, `shell_mat_orient`, formulations, custom kernel).
fn slice_element_block(block: &ElementBlock, local_indices: &[usize]) -> ElementBlock {
    let npe = block.cell_type.num_nodes();
    let mut elem_ids = Vec::with_capacity(local_indices.len());
    let mut connectivity = Vec::with_capacity(local_indices.len() * npe);
    let mut line2_aux = if block.line2_aux.len() == block.elem_ids.len() {
        Vec::with_capacity(local_indices.len())
    } else {
        Vec::new()
    };
    let mut shell_mat_orient = if block.shell_mat_orient.len() == block.elem_ids.len() {
        Vec::with_capacity(local_indices.len())
    } else {
        Vec::new()
    };
    for &li in local_indices {
        elem_ids.push(block.elem_ids[li]);
        connectivity.extend_from_slice(block.nodes_of(li));
        if !block.line2_aux.is_empty() && li < block.line2_aux.len() {
            line2_aux.push(block.line2_aux[li]);
        }
        if !block.shell_mat_orient.is_empty() && li < block.shell_mat_orient.len() {
            shell_mat_orient.push(block.shell_mat_orient[li]);
        }
    }
    ElementBlock {
        cell_type: block.cell_type,
        property_id: block.property_id,
        elem_ids,
        connectivity,
        solid3d_formulation: block.solid3d_formulation,
        quad4_formulation: block.quad4_formulation,
        quad8_formulation: block.quad8_formulation,
        line2_aux,
        shell_mat_orient,
        material_frame_id: block.material_frame_id,
        kernel_id: block.kernel_id.clone(),
        kernel_params: block.kernel_params.clone(),
    }
}

/// Active thermal load context resolved from `CaseIR.thermal_load_sets`.
#[derive(Clone, Copy)]
struct ThermalContext<'a> {
    load_set: &'a ThermalLoadSet,
    init_set: Option<&'a ThermalLoadSet>,
}

/// Returns the canonical number of Gauss integration points per element for `cell_type`.
pub fn gauss_points_per_cell(cell_type: CellType) -> usize {
    match cell_type {
        CellType::Line2 => 1,
        CellType::Tri3 => 1,
        CellType::Tri6 => 3,
        CellType::Quad4 => 4,
        CellType::Quad8 => 9,
        CellType::Tet4 => 1,
        CellType::Tet10 => 4,
        CellType::Hex8 => 8,
        CellType::Hex20 => 27,
        CellType::Wedge6 => 6,
        CellType::Wedge15 => 21,
        CellType::Pyramid5 => 8,
    }
}

/// Mutable triplet-based builder that freezes into a validated immutable `CscMatrix`.
#[derive(Debug, Clone)]
pub struct SparseMatrixBuilder {
    nrows: usize,
    ncols: usize,
    storage: MatrixStorage,
    triplets: Vec<(usize, usize, f64)>,
}

impl SparseMatrixBuilder {
    pub fn new(nrows: usize, ncols: usize, storage: MatrixStorage) -> Self {
        Self {
            nrows,
            ncols,
            storage,
            triplets: Vec::new(),
        }
    }

    pub fn with_capacity(
        nrows: usize,
        ncols: usize,
        storage: MatrixStorage,
        capacity: usize,
    ) -> Self {
        Self {
            nrows,
            ncols,
            storage,
            triplets: Vec::with_capacity(capacity),
        }
    }

    pub fn nrows(&self) -> usize {
        self.nrows
    }

    pub fn ncols(&self) -> usize {
        self.ncols
    }

    pub fn storage(&self) -> MatrixStorage {
        self.storage
    }

    /// Pushes a single `(row, col, value)` entry respecting `self.storage`.
    #[inline]
    pub fn add_entry(&mut self, row: usize, col: usize, value: f64) {
        let keep = match self.storage {
            MatrixStorage::General => true,
            MatrixStorage::SymmetricLower => row >= col,
            MatrixStorage::SymmetricUpper => row <= col,
        };
        if keep {
            self.triplets.push((row, col, value));
        }
    }

    /// Alias for [`Self::add_entry`].
    #[inline]
    pub fn add(&mut self, row: usize, col: usize, value: f64) {
        self.add_entry(row, col, value);
    }

    /// Returns accumulated `(row, col, value)` triplets prior to freezing.
    pub fn triplets(&self) -> &[(usize, usize, f64)] {
        &self.triplets
    }

    /// Scatters an `N x N` element matrix into the builder using global DOF indices.
    pub fn add_element_matrix<const N: usize>(&mut self, dofs: &[usize; N], ke: &[[f64; N]; N]) {
        for a in 0..N {
            let r = dofs[a];
            for b in 0..N {
                let c = dofs[b];
                self.add_entry(r, c, ke[a][b]);
            }
        }
    }

    /// Scatters an `8 x 8` element matrix into the builder using global DOF indices.
    pub fn add_element_matrix_8x8(&mut self, dofs: &[usize; 8], ke: &[[f64; 8]; 8]) {
        self.add_element_matrix(dofs, ke);
    }

    /// Freezes the accumulated triplets into a validated `CscMatrix`, summing duplicates.
    pub fn freeze(self) -> KernelResult<CscMatrix> {
        if let Some(&(r, c, _)) = self.triplets.iter().find(|&&(_, _, v)| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite matrix entry at ({r}, {c}) in SparseMatrixBuilder::freeze"),
            ));
        }
        CscMatrix::from_triplets(self.nrows, self.ncols, self.storage, &self.triplets)
    }
}

/// Configuration controlling FEM stiffness and internal-force assembly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FemAssemblyConfig {
    /// Target storage symmetry for the assembled global stiffness matrix.
    pub storage: MatrixStorage,
    /// When `true`, forces strictly single-threaded deterministic execution (no Rayon fan-out).
    pub deterministic: bool,
    /// Subcase identifier stamped on the produced `PhysicalSystem`.
    pub subcase_id: u32,
}

impl Default for FemAssemblyConfig {
    fn default() -> Self {
        Self {
            storage: MatrixStorage::SymmetricLower,
            deterministic: false,
            subcase_id: 1,
        }
    }
}

/// Optional linearly varying Neumann traction along a canonical 2D linear element edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LinearEdgeTraction {
    pub elem: ElemId,
    pub face_idx: usize,
    pub traction_n0: [f64; 2],
    pub traction_n1: [f64; 2],
}

/// Uniform scalar pressure on a canonical outward-oriented element face (2D edge or 3D face).
///
/// Positive pressure acts inward (`t = -pressure * n_outward`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurfacePressure {
    pub elem: ElemId,
    pub face_idx: usize,
    pub pressure: f64,
}

/// Additional Neumann boundary loads supplied alongside `CaseIR`'s `LoadSet`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExtraNeumannLoads {
    pub linear_edge_tractions: Vec<LinearEdgeTraction>,
    pub surface_pressures: Vec<SurfacePressure>,
}

/// Per-block SoA history state buffer matching `ConstitutiveModel::state_layout`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockMaterialState {
    pub block_index: usize,
    pub num_gp: usize,
    pub num_vars: usize,
    /// Flat SoA layout `[var0_gp0..var0_gpN, var1_gp0..var1_gpN, ...]` of length `num_vars * num_gp`.
    pub data: Vec<f64>,
}

/// Immutable/snapshotable material point history state across all mesh element blocks (§4.1 M5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FemMaterialState {
    pub blocks: Vec<BlockMaterialState>,
    /// Committed contact state (Augmented-Lagrange multipliers, tangential slip history, committed `u`).
    pub contact: ContactState,
}

/// Result of one nonlinear incremental assembly call (`assemble_tangent_and_internal_forces`).
#[derive(Debug, Clone, PartialEq)]
pub struct NonlinearAssemblyResult {
    /// Assembled consistent tangent stiffness matrix `K_t(u_trial)` in configured `MatrixStorage`.
    pub tangent: CscMatrix,
    /// Physical-space internal force vector `f_int(u_trial)` matching `PhysicalSystem.dof_layout`.
    pub f_int: Vec<f64>,
    /// Fresh trial material state computed from `committed_state` (caller commits only on convergence).
    pub trial_state: FemMaterialState,
    /// Per-block recovered Gauss-point strains and stresses at `u_trial`.
    pub blocks: Vec<BlockGaussRecovery>,
    /// Observed algorithmic tangent symmetry (`Symmetry::Symmetric` vs `Symmetry::Unsymmetric`).
    pub symmetry: Symmetry,
    /// Contact assembly diagnostics and rigid-plane contact reactions.
    pub contact: ContactAssemblyOutput,
}

impl NonlinearAssemblyResult {
    /// Computes the residual `r = f_int(u_trial) - f_ext` (§4.3).
    pub fn residual(&self, physical: &PhysicalSystem) -> KernelResult<Vec<f64>> {
        if self.f_int.len() != physical.f_ext.len() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "f_int length {} != PhysicalSystem.f_ext length {}",
                    self.f_int.len(),
                    physical.f_ext.len()
                ),
            ));
        }
        Ok(self
            .f_int
            .iter()
            .zip(physical.f_ext.iter())
            .map(|(fi, fe)| fi - fe)
            .collect())
    }
}

/// Recovered Gauss-point strains, stresses, and physical coordinates for one `(CellType, PropertyId)` block.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockGaussRecovery {
    pub block_index: usize,
    pub cell_type: CellType,
    pub property_id: PropertyId,
    pub material_id: MaterialId,
    pub gauss_points_per_elem: usize,
    pub elem_ids: Vec<ElemId>,
    pub external_elem_ids: Vec<Option<i64>>,
    /// Physical `[x, y, z]` coordinates of each Gauss point (`z = 0.0` for 2D elements).
    pub gauss_coords: Vec<[f64; 3]>,
    /// Contiguous SoA buffer of Gauss-point engineering strains (`gauss_points_per_elem * num_elems`).
    pub strains: Vec<EngineeringStrain>,
    /// Contiguous SoA buffer of Gauss-point Cauchy stresses (`gauss_points_per_elem * num_elems`).
    pub stresses: Vec<Stress>,
}

impl BlockGaussRecovery {
    /// Returns the Gauss-point strains and stresses for `local_elem_idx` in this block.
    pub fn element_slice(&self, local_elem_idx: usize) -> (&[EngineeringStrain], &[Stress]) {
        let gp = self.gauss_points_per_elem;
        let start = local_elem_idx * gp;
        (&self.strains[start..start + gp], &self.stresses[start..start + gp])
    }

    /// Exports Gauss-point stresses as a flat zero-copy `FieldBuffer` of shape `[num_gp, 6]`.
    pub fn to_stress_field_buffer(
        &self,
        name: impl Into<String>,
        units: Option<String>,
    ) -> KernelResult<FieldBuffer> {
        let mut flat = Vec::with_capacity(self.stresses.len() * 6);
        for s in &self.stresses {
            flat.extend_from_slice(&s.0);
        }
        FieldBuffer::new_f64(
            name,
            vec![self.stresses.len(), 6],
            LocationKind::GaussPoint.to_tag(),
            units,
            flat,
        )
    }

    /// Exports Gauss-point strains as a flat zero-copy `FieldBuffer` of shape `[num_gp, 6]`.
    pub fn to_strain_field_buffer(
        &self,
        name: impl Into<String>,
        units: Option<String>,
    ) -> KernelResult<FieldBuffer> {
        let mut flat = Vec::with_capacity(self.strains.len() * 6);
        for e in &self.strains {
            flat.extend_from_slice(&e.0);
        }
        FieldBuffer::new_f64(
            name,
            vec![self.strains.len(), 6],
            LocationKind::GaussPoint.to_tag(),
            units,
            flat,
        )
    }
}

/// Physical-space internal force vector and Gauss-point stress/strain recovery result.
#[derive(Debug, Clone, PartialEq)]
pub struct InternalForceRecovery {
    /// Physical-space internal nodal force vector `f_int(u)` matching `PhysicalSystem.dof_layout`.
    pub f_int: Vec<f64>,
    /// Per-block Gauss-point strains and stresses.
    pub blocks: Vec<BlockGaussRecovery>,
}

impl InternalForceRecovery {
    /// Computes the physical-space equilibrium residual `r = f_int(u) - f_ext` (§4.3).
    pub fn residual(&self, physical: &PhysicalSystem) -> KernelResult<Vec<f64>> {
        if self.f_int.len() != physical.f_ext.len() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "f_int length {} != PhysicalSystem.f_ext length {}",
                    self.f_int.len(),
                    physical.f_ext.len()
                ),
            ));
        }
        Ok(self
            .f_int
            .iter()
            .zip(physical.f_ext.iter())
            .map(|(fi, fe)| fi - fe)
            .collect())
    }

    /// Computes support reactions `R_s = (f_int - f_ext) - q_m` using the exact §4.3 convention.
    pub fn support_reactions(
        &self,
        physical: &PhysicalSystem,
        lambda_mpc: Option<&[f64]>,
    ) -> KernelResult<Vec<f64>> {
        compute_support_reactions(
            &self.f_int,
            &physical.f_ext,
            physical.constraints_mpc.as_ref().map(|(c, _)| c),
            lambda_mpc,
        )
    }
}

/// Linear & nonlinear FEM assembler operating on SoA `(CellType, PropertyId)` element blocks
/// supporting all v0.1 solid elements (`Tri3`, `Quad4`, `Quad8`, `Tet4`, `Tet10`, `Hex8`, `Hex20`),
/// optional Hughes `B-bar` on `Quad4` (PlaneStrain) & `Hex8`, and `RBE2`/`MPC` constraints.
pub struct FemAssembler {
    config: FemAssemblyConfig,
    use_bbar: bool,
    nlgeom: bool,
    hex8_formulation_override: Option<Solid3DFormulation>,
    activity_mask: Option<ElementActivityMask>,
    materials: BTreeMap<MaterialId, Arc<dyn ConstitutiveModel>>,
    finite_materials: BTreeMap<MaterialId, Arc<dyn FiniteStrainConstitutiveModel>>,
    element_kernels: ElementRegistry,
}

impl FemAssembler {
    pub fn new(config: FemAssemblyConfig) -> Self {
        Self {
            config,
            use_bbar: false,
            nlgeom: false,
            hex8_formulation_override: None,
            activity_mask: None,
            materials: BTreeMap::new(),
            finite_materials: BTreeMap::new(),
            element_kernels: ElementRegistry::new(),
        }
    }

    /// Attaches an [`ElementActivityMask`] (built over L1 `EntitySet`) for staged element
    /// birth/death (`*MODEL CHANGE, REMOVE/ADD`): deactivated elements contribute negligible
    /// stabilization stiffness (`1e-9`) and zero body/thermal loads, while stress-free
    /// reactivated elements subtract their birth reference displacement `u_birth`.
    pub fn with_activity_mask(mut self, mask: ElementActivityMask) -> Self {
        self.activity_mask = Some(mask);
        self
    }

    /// Sets or clears the active [`ElementActivityMask`] on this assembler.
    pub fn set_activity_mask(&mut self, mask: Option<ElementActivityMask>) {
        self.activity_mask = mask;
    }

    /// Returns the active [`ElementActivityMask`], if configured.
    pub fn activity_mask(&self) -> Option<&ElementActivityMask> {
        self.activity_mask.as_ref()
    }

    /// Registers a custom Rust [`ElementKernel`] plugin for blocks specifying `block.kernel_id`.
    pub fn with_element_kernel(mut self, kernel: Arc<dyn ElementKernel>) -> KernelResult<Self> {
        self.element_kernels.register(kernel)?;
        Ok(self)
    }

    /// Mutable registration of a custom Rust [`ElementKernel`] plugin.
    pub fn register_element_kernel(&mut self, kernel: Arc<dyn ElementKernel>) -> KernelResult<()> {
        self.element_kernels.register(kernel)
    }

    /// Accesses the registered custom [`ElementRegistry`].
    pub fn element_kernels(&self) -> &ElementRegistry {
        &self.element_kernels
    }

    /// Enables or disables Total Lagrangian finite-strain (`NLGEOM`) nonlinear assembly.
    pub fn with_nlgeom(mut self, nlgeom: bool) -> Self {
        self.nlgeom = nlgeom;
        self
    }

    /// Registers a finite-strain constitutive model (`FiniteStrainConstitutiveModel`) for `NLGEOM`.
    pub fn register_finite_material(
        &mut self,
        mat_id: MaterialId,
        model: Arc<dyn FiniteStrainConstitutiveModel>,
    ) {
        self.finite_materials.insert(mat_id, model);
    }

    /// Builder-style finite-strain material registration.
    pub fn with_finite_material(
        mut self,
        mat_id: MaterialId,
        model: Arc<dyn FiniteStrainConstitutiveModel>,
    ) -> Self {
        self.finite_materials.insert(mat_id, model);
        self
    }

    /// Enables or disables Hughes selective B-bar volumetric projection for `Quad4` (PlaneStrain)
    /// and `Hex8` elements to eliminate volumetric locking near `ν -> 0.5` or under isochoric plasticity.
    pub fn with_bbar(mut self, enabled: bool) -> Self {
        self.use_bbar = enabled;
        self
    }

    pub fn set_bbar(&mut self, enabled: bool) {
        self.use_bbar = enabled;
    }

    pub fn uses_bbar(&self) -> bool {
        self.use_bbar
    }

    /// Overrides the `Solid3DFormulation` used for all `Hex8` element blocks during assembly and recovery.
    pub fn with_hex8_formulation(mut self, formulation: Solid3DFormulation) -> Self {
        self.hex8_formulation_override = Some(formulation);
        self
    }

    pub fn set_hex8_formulation(&mut self, formulation: Option<Solid3DFormulation>) {
        self.hex8_formulation_override = formulation;
    }

    pub fn hex8_formulation_override(&self) -> Option<Solid3DFormulation> {
        self.hex8_formulation_override
    }

    fn effective_hex8_formulation(&self, block: &ElementBlock) -> Solid3DFormulation {
        if let Some(override_f) = self.hex8_formulation_override {
            return override_f;
        }
        if self.use_bbar && block.solid3d_formulation == Solid3DFormulation::Standard {
            return Solid3DFormulation::SelectiveBBar;
        }
        block.solid3d_formulation
    }

    pub fn with_material(mut self, id: MaterialId, model: Arc<dyn ConstitutiveModel>) -> Self {
        self.materials.insert(id, model);
        self
    }

    pub fn register_material(&mut self, id: MaterialId, model: Arc<dyn ConstitutiveModel>) {
        self.materials.insert(id, model);
    }

    pub fn config(&self) -> &FemAssemblyConfig {
        &self.config
    }

    /// Builds a deterministic serial `DofLayout` from element blocks (`2D`: `Tx/Ty`, `3D`: `Tx/Ty/Tz`).
    pub fn build_dof_layout(mesh: &MeshIR) -> KernelResult<DofLayout> {
        Self::build_dof_layout_with_constraints(mesh, None)
    }

    /// Builds a deterministic serial `DofLayout` from element blocks plus on-demand DOFs
    /// referenced by internal MPC / RBE2 rows (e.g. master-node `[Tx, Ty, Tz, Rx, Ry, Rz]`).
    pub fn build_dof_layout_with_constraints(
        mesh: &MeshIR,
        constraint_set: Option<&ConstraintSet>,
    ) -> KernelResult<DofLayout> {
        mesh.validate()?;
        let mut builder = DofLayoutBuilder::new();
        for block in &mesh.blocks {
            match block.cell_type {
                CellType::Line2 => {
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &[DofKind::Tx, DofKind::Ty, DofKind::Tz]);
                    }
                }
                CellType::Tri3 | CellType::Tri6 | CellType::Quad4 | CellType::Quad8 => {
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &[DofKind::Tx, DofKind::Ty]);
                    }
                }
                CellType::Tet4
                | CellType::Tet10
                | CellType::Hex8
                | CellType::Hex20
                | CellType::Wedge6
                | CellType::Wedge15
                | CellType::Pyramid5 => {
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &[DofKind::Tx, DofKind::Ty, DofKind::Tz]);
                    }
                }
            }
        }

        if let Some(cset) = constraint_set {
            for row in cset.mpc_rows() {
                for term in &row.terms {
                    if term.node.0 >= mesh.num_nodes() {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!(
                                "MPC constraint {:?} references out-of-bounds {:?} (num_nodes = {})",
                                row.id,
                                term.node,
                                mesh.num_nodes()
                            ),
                        ));
                    }
                    builder.activate_node_dofs(term.node, &[term.dof]);
                }
            }
        }

        Ok(builder.build_serial())
    }

    /// Builds a deterministic serial `DofLayout` aware of `CaseIR` section physics:
    /// - `SectionSpec::Shell` blocks activate all 6 DOFs `[Tx, Ty, Tz, Rx, Ry, Rz]`.
    /// - 2D solid blocks (`Solid2DPlaneStress` / `Solid2DPlaneStrain`) activate `[Tx, Ty]`.
    /// - 3D solid blocks (`Solid3D`) activate `[Tx, Ty, Tz]`.
    /// Builds a deterministic serial `DofLayout` from `CaseIR` using `self.element_kernels`
    /// for any custom `ElementKernel` blocks, falling back to built-in section DOF rules.
    pub fn build_dof_layout_for_case_with_kernels(
        &self,
        case: &CaseIR,
        constraint_set: Option<&ConstraintSet>,
    ) -> KernelResult<DofLayout> {
        if self.element_kernels.is_empty()
            && case.mesh.blocks.iter().all(|b| b.kernel_id.is_none())
        {
            return Self::build_dof_layout_for_case(case, constraint_set);
        }
        case.validate()?;
        let mut builder = DofLayoutBuilder::new();
        for block in &case.mesh.blocks {
            if let Some(ref kid) = block.kernel_id {
                let kernel = self.element_kernels.get(kid).ok_or_else(|| {
                    kernel::telemetry::DiagnosticError::new(
                        kernel::telemetry::ErrorDomain::PLUGIN,
                        kernel::telemetry::ErrorCode::PLUGIN_NOT_FOUND,
                        format!("Custom ElementKernel '{kid}' is not registered in FemAssembler"),
                    )
                })?;
                if kernel.supported_cell_type() != block.cell_type {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "Custom ElementKernel '{kid}' expects {:?}, but block has {:?}",
                            kernel.supported_cell_type(),
                            block.cell_type
                        ),
                    ));
                }
                let dofs = kernel.node_dofs();
                for &nid in &block.connectivity {
                    builder.activate_node_dofs(nid, dofs);
                }
                continue;
            }
            let prop = case.properties.get(&block.property_id).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing PropertySpec for {:?}", block.property_id),
                )
            })?;
            match &prop.section {
                SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. } => {
                    const SHELL_6DOFS: [DofKind; 6] = [
                        DofKind::Tx,
                        DofKind::Ty,
                        DofKind::Tz,
                        DofKind::Rx,
                        DofKind::Ry,
                        DofKind::Rz,
                    ];
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &SHELL_6DOFS);
                    }
                }
                SectionSpec::Solid2DPlaneStress { .. }
                | SectionSpec::Solid2DPlaneStrain
                | SectionSpec::Solid2DPlaneStrainThick { .. } => {
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &[DofKind::Tx, DofKind::Ty]);
                    }
                }
                SectionSpec::Solid3D => {
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &[DofKind::Tx, DofKind::Ty, DofKind::Tz]);
                    }
                }
                SectionSpec::Rod {
                    torsional_constant, ..
                } => {
                    if *torsional_constant > 0.0 {
                        const ROD_6DOFS: [DofKind; 6] = [
                            DofKind::Tx,
                            DofKind::Ty,
                            DofKind::Tz,
                            DofKind::Rx,
                            DofKind::Ry,
                            DofKind::Rz,
                        ];
                        for &nid in &block.connectivity {
                            builder.activate_node_dofs(nid, &ROD_6DOFS);
                        }
                    } else {
                        for &nid in &block.connectivity {
                            builder.activate_node_dofs(
                                nid,
                                &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
                            );
                        }
                    }
                }
                SectionSpec::Beam { .. } => {
                    const BEAM_6DOFS: [DofKind; 6] = [
                        DofKind::Tx,
                        DofKind::Ty,
                        DofKind::Tz,
                        DofKind::Rx,
                        DofKind::Ry,
                        DofKind::Rz,
                    ];
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &BEAM_6DOFS);
                    }
                }
            }
        }
        if let Some(cset) = constraint_set {
            for row in &cset.rows {
                for term in &row.terms {
                    if row.kind != fem_ir::ConstraintRowKind::Support || row.terms.len() > 1 {
                        builder.activate_node_dofs(term.node, &[term.dof]);
                    }
                }
            }
        }
        Ok(builder.build_serial())
    }

    /// - Internal MPC/RBE2 rows activate any additional referenced DOFs on demand.
    pub fn build_dof_layout_for_case(
        case: &CaseIR,
        constraint_set: Option<&ConstraintSet>,
    ) -> KernelResult<DofLayout> {
        case.validate()?;
        let mut builder = DofLayoutBuilder::new();
        for block in &case.mesh.blocks {
            let prop = case.properties.get(&block.property_id).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing PropertySpec for {:?}", block.property_id),
                )
            })?;
            match &prop.section {
                SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. } => {
                    const SHELL_6DOFS: [DofKind; 6] = [
                        DofKind::Tx,
                        DofKind::Ty,
                        DofKind::Tz,
                        DofKind::Rx,
                        DofKind::Ry,
                        DofKind::Rz,
                    ];
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &SHELL_6DOFS);
                    }
                }
                SectionSpec::Solid2DPlaneStress { .. }
                | SectionSpec::Solid2DPlaneStrain
                | SectionSpec::Solid2DPlaneStrainThick { .. } => {
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &[DofKind::Tx, DofKind::Ty]);
                    }
                }
                SectionSpec::Solid3D => {
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &[DofKind::Tx, DofKind::Ty, DofKind::Tz]);
                    }
                }
                SectionSpec::Rod {
                    torsional_constant, ..
                } => {
                    if *torsional_constant > 0.0 {
                        const ROD_6DOFS: [DofKind; 6] = [
                            DofKind::Tx,
                            DofKind::Ty,
                            DofKind::Tz,
                            DofKind::Rx,
                            DofKind::Ry,
                            DofKind::Rz,
                        ];
                        for &nid in &block.connectivity {
                            builder.activate_node_dofs(nid, &ROD_6DOFS);
                        }
                    } else {
                        for &nid in &block.connectivity {
                            builder.activate_node_dofs(
                                nid,
                                &[DofKind::Tx, DofKind::Ty, DofKind::Tz],
                            );
                        }
                    }
                }
                SectionSpec::Beam { .. } => {
                    const BEAM_6DOFS: [DofKind; 6] = [
                        DofKind::Tx,
                        DofKind::Ty,
                        DofKind::Tz,
                        DofKind::Rx,
                        DofKind::Ry,
                        DofKind::Rz,
                    ];
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &BEAM_6DOFS);
                    }
                }
            }
        }

        // Activate DOFs owned by discrete scalar springs (`CELAS1-4`).
        for sp in &case.springs {
            builder.activate_node_dofs(sp.node1, &[sp.dof1]);
            if let Some((n2, d2)) = sp.node2 {
                builder.activate_node_dofs(n2, &[d2]);
            }
        }

        // Activate DOFs owned by generalized 6-DOF bushings (`CBUSH`).
        for b in &case.bushings {
            let (has_trans, rot_a, rot_b) = bushing_active_dof_flags(b);
            if has_trans {
                builder.activate_node_dofs(b.node_a, &[DofKind::Tx, DofKind::Ty, DofKind::Tz]);
                if let Some(nb) = b.node_b {
                    builder.activate_node_dofs(nb, &[DofKind::Tx, DofKind::Ty, DofKind::Tz]);
                }
            }
            if rot_a {
                builder.activate_node_dofs(b.node_a, &[DofKind::Rx, DofKind::Ry, DofKind::Rz]);
            }
            if rot_b {
                if let Some(nb) = b.node_b {
                    builder.activate_node_dofs(nb, &[DofKind::Rx, DofKind::Ry, DofKind::Rz]);
                }
            }
        }

        if let Some(cset) = constraint_set {
            for row in cset.mpc_rows() {
                for term in &row.terms {
                    if term.node.0 >= case.mesh.num_nodes() {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!(
                                "MPC constraint {:?} references out-of-bounds {:?} (num_nodes = {})",
                                row.id,
                                term.node,
                                case.mesh.num_nodes()
                            ),
                        ));
                    }
                    builder.activate_node_dofs(term.node, &[term.dof]);
                }
            }

            // For nodes with a local CD frame touched by discrete scalar springs (`CELAS`),
            // if support rows constrain the remaining components of the translational or
            // rotational triplet, activate the full 3-DOF triplet so `LocalFrameRotationPass`
            // rotates the node cleanly and `u_full` remains strictly global Cartesian!
            if !case.mesh.node_frames.is_empty() && !case.springs.is_empty() {
                let mut sup_dofs: HashMap<NodeId, Vec<DofKind>> = HashMap::new();
                for row in cset.support_rows() {
                    if row.terms.len() == 1 {
                        let t = row.terms[0];
                        sup_dofs.entry(t.node).or_default().push(t.dof);
                    }
                }
                let mut spring_nodes_trans: Vec<NodeId> = Vec::new();
                let mut spring_nodes_rot: Vec<NodeId> = Vec::new();
                for sp in &case.springs {
                    let mut record = |nid: NodeId, dof: DofKind| {
                        if !case.mesh.node_frames.contains_key(&nid) {
                            return;
                        }
                        match dof {
                            DofKind::Tx | DofKind::Ty | DofKind::Tz => spring_nodes_trans.push(nid),
                            DofKind::Rx | DofKind::Ry | DofKind::Rz => spring_nodes_rot.push(nid),
                            _ => {}
                        }
                    };
                    record(sp.node1, sp.dof1);
                    if let Some((n2, d2)) = sp.node2 {
                        record(n2, d2);
                    }
                }
                for nid in spring_nodes_trans {
                    if let Some(sd) = sup_dofs.get(&nid) {
                        for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                            if sd.contains(&dk) {
                                builder.activate_node_dofs(nid, &[dk]);
                            }
                        }
                    }
                }
                for nid in spring_nodes_rot {
                    if let Some(sd) = sup_dofs.get(&nid) {
                        for dk in [DofKind::Rx, DofKind::Ry, DofKind::Rz] {
                            if sd.contains(&dk) {
                                builder.activate_node_dofs(nid, &[dk]);
                            }
                        }
                    }
                }
            }
        }

        Ok(builder.build_serial())
    }

    /// Allocates a zero-initialized SoA `FemMaterialState` matching every block's registered model.
    pub fn initial_material_state(&self, case: &CaseIR) -> KernelResult<FemMaterialState> {
        case.validate()?;
        let mut blocks = Vec::with_capacity(case.mesh.blocks.len());
        let use_nlgeom = self.nlgeom || case.nlgeom;
        for (block_index, block) in case.mesh.blocks.iter().enumerate() {
            let prop = case.properties.get(&block.property_id).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing PropertySpec for {:?}", block.property_id),
                )
            })?;
            let num_gp = block.num_elems() * gauss_points_per_cell(block.cell_type);
            let num_vars = if use_nlgeom {
                if prop.section.analysis_mode().is_some() {
                    self.finite_materials
                        .get(&prop.material_id)
                        .map(|m| m.finite_state_layout().num_vars())
                        .unwrap_or(0)
                } else {
                    0
                }
            } else if block.kernel_id.is_some() || prop.section.is_1d() {
                0
            } else {
                self.resolve_material(prop.material_id)?
                    .state_layout()
                    .num_vars()
            };
            blocks.push(BlockMaterialState {
                block_index,
                num_gp,
                num_vars,
                data: vec![0.0; num_vars * num_gp],
            });
        }
        let n_dofs = if case.contact_pairs.is_empty() {
            0
        } else {
            Self::build_dof_layout_for_case(case, None)?.num_dofs()
        };
        Ok(FemMaterialState {
            blocks,
            contact: ContactState::initial_for_case(case, n_dofs),
        })
    }

    /// Allocates a zero-initialized SoA `FemMaterialState` with exact `n_dofs` for contact history.
    pub fn initial_material_state_for_dofs(
        &self,
        case: &CaseIR,
        n_dofs: usize,
    ) -> KernelResult<FemMaterialState> {
        let mut st = self.initial_material_state(case)?;
        st.contact = ContactState::initial_for_case(case, n_dofs);
        Ok(st)
    }

    /// Assembles a `PhysicalSystem` for the specified `IndependentLoadCase` ID in `case.analysis`.
    pub fn assemble_linear_subcase(
        &self,
        case: &CaseIR,
        subcase_id: u32,
        versions: VersionChain,
    ) -> KernelResult<PhysicalSystem> {
        let lc = match &case.analysis {
            AnalysisSequence::IndependentCases(cases) => {
                cases.iter().find(|c| c.id == subcase_id).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!("IndependentLoadCase {subcase_id} not found in CaseIR"),
                    )
                })?
            }
            AnalysisSequence::SequentialSteps(_) => {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    "assemble_linear_subcase requires AnalysisSequence::IndependentCases",
                ));
            }
        };

        let mut cfg = self.config;
        cfg.subcase_id = subcase_id;
        let sub_assembler = FemAssembler {
            config: cfg,
            use_bbar: self.use_bbar,
            nlgeom: self.nlgeom,
            hex8_formulation_override: self.hex8_formulation_override,
            activity_mask: self.activity_mask.clone(),
            materials: self.materials.clone(),
            finite_materials: self.finite_materials.clone(),
            element_kernels: self.element_kernels.clone(),
        };
        sub_assembler.assemble_physical_system_with_thermal(
            case,
            lc.load_set_id,
            &ExtraNeumannLoads::default(),
            lc.constraint_set_id,
            lc.temp_load_set_id,
            lc.temp_init_set_id,
            versions,
        )
    }

    /// Assembles the untransformed physical-space linear system `PhysicalSystem` (`K`, `f_ext`, `C_s`, `C_m`).
    pub fn assemble_physical_system(
        &self,
        case: &CaseIR,
        load_set_id: Option<u32>,
        constraint_set_id: Option<u32>,
        versions: VersionChain,
    ) -> KernelResult<PhysicalSystem> {
        self.assemble_physical_system_with_thermal(
            case,
            load_set_id,
            &ExtraNeumannLoads::default(),
            constraint_set_id,
            None,
            None,
            versions,
        )
    }

    /// Assembles `PhysicalSystem` with optional extra linearly varying 2D Neumann edge tractions.
    pub fn assemble_physical_system_with_linear_tractions(
        &self,
        case: &CaseIR,
        load_set_id: Option<u32>,
        extra_linear_tractions: &[LinearEdgeTraction],
        constraint_set_id: Option<u32>,
        versions: VersionChain,
    ) -> KernelResult<PhysicalSystem> {
        let extra = ExtraNeumannLoads {
            linear_edge_tractions: extra_linear_tractions.to_vec(),
            surface_pressures: Vec::new(),
        };
        self.assemble_physical_system_with_thermal(
            case,
            load_set_id,
            &extra,
            constraint_set_id,
            None,
            None,
            versions,
        )
    }

    /// Assembles `PhysicalSystem` with optional extra linear edge tractions and surface pressures.
    pub fn assemble_physical_system_with_extra_loads(
        &self,
        case: &CaseIR,
        load_set_id: Option<u32>,
        extra_loads: &ExtraNeumannLoads,
        constraint_set_id: Option<u32>,
        versions: VersionChain,
    ) -> KernelResult<PhysicalSystem> {
        self.assemble_physical_system_with_thermal(
            case,
            load_set_id,
            extra_loads,
            constraint_set_id,
            None,
            None,
            versions,
        )
    }

    /// Assembles `PhysicalSystem` including mechanical loads (`load_set_id`, `extra_loads`) AND
    /// consistent static thermal loads (`temp_load_set_id`, optional `temp_init_set_id`).
    ///
    /// Note: `PhysicalSystem.f_ext` stores the total solver RHS `f_mech + f_thermal`.
    #[allow(clippy::too_many_arguments)]
    pub fn assemble_physical_system_with_thermal(
        &self,
        case: &CaseIR,
        load_set_id: Option<u32>,
        extra_loads: &ExtraNeumannLoads,
        constraint_set_id: Option<u32>,
        temp_load_set_id: Option<u32>,
        temp_init_set_id: Option<u32>,
        versions: VersionChain,
    ) -> KernelResult<PhysicalSystem> {
        case.validate()?;
        let constraint_set = match constraint_set_id {
            Some(cid) => Some(case.constraint_sets.get(&cid).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("ConstraintSet {cid} not found in CaseIR"),
                )
            })?),
            None => None,
        };

        let dof_layout = self.build_dof_layout_for_case_with_kernels(case, constraint_set)?;
        let n_dofs = dof_layout.num_dofs();
        let approx_triplets = estimate_triplet_capacity_for_case(case, self.config.storage);

        let mut builder =
            SparseMatrixBuilder::with_capacity(n_dofs, n_dofs, self.config.storage, approx_triplets);
        let require_sym = self.config.storage != MatrixStorage::General;
        let mut all_symmetric = true;
        let mut f_ext = vec![0.0; n_dofs];

        let load_set = match load_set_id {
            Some(lid) => Some(case.load_sets.get(&lid).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("LoadSet {lid} not found in CaseIR"),
                )
            })?),
            None => None,
        };
        let thermal_ctx = resolve_thermal_context(case, temp_load_set_id, temp_init_set_id)?;

        let mut elem_lookup: HashMap<ElemId, (usize, usize)> =
            HashMap::with_capacity(case.mesh.num_elements());
        for (b_idx, block) in case.mesh.blocks.iter().enumerate() {
            for (local_idx, &eid) in block.elem_ids.iter().enumerate() {
                elem_lookup.insert(eid, (b_idx, local_idx));
            }
        }

        let zero_u = vec![0.0; n_dofs];
        for (block_index, block) in case.mesh.blocks.iter().enumerate() {
            if block.num_elems() == 0 {
                continue;
            }
            let sym = self.eval_block_with_activity(
                case,
                block_index,
                block,
                &dof_layout,
                &zero_u,
                None,
                require_sym,
                Some(&mut builder),
                None,
                load_set,
                thermal_ctx.as_ref(),
                Some(&mut f_ext),
                false,
            )?;
            all_symmetric &= sym.is_symmetric;
        }

        // Assemble discrete scalar springs (`CELAS1-4`) and 6-DOF bushings (`CBUSH`).
        self.assemble_discrete_elements(case, &dof_layout, &zero_u, Some(&mut builder), None)?;

        if let Some(ls) = load_set {
            self.assemble_nodal_and_surface_loads(case, &dof_layout, &elem_lookup, ls, &mut f_ext)?;
        }
        for lt in &extra_loads.linear_edge_tractions {
            assemble_linear_edge_traction(case, &dof_layout, &elem_lookup, lt, &mut f_ext)?;
        }
        for sp in &extra_loads.surface_pressures {
            self.assemble_surface_pressure(case, &dof_layout, &elem_lookup, sp, &mut f_ext)?;
        }

        let (constraints_support, constraints_mpc) = match constraint_set {
            Some(cset) => assemble_constraint_matrices(cset, &dof_layout)?,
            None => (None, None),
        };

        let stiffness = builder.freeze()?;
        let symmetry = if all_symmetric {
            Symmetry::Symmetric
        } else {
            Symmetry::Unsymmetric
        };
        let has_grounded_elastic = case
            .springs
            .iter()
            .any(|s| s.node2.is_none() && s.stiffness > 0.0)
            || case
                .bushings
                .iter()
                .any(|b| b.node_b.is_none() && b.stiffness.iter().any(|&k| k > 0.0));
        let expected_definiteness = if !all_symmetric {
            ExpectedDefiniteness::Unknown
        } else if constraints_support.is_some() || has_grounded_elastic {
            ExpectedDefiniteness::PositiveDefinite
        } else {
            ExpectedDefiniteness::PositiveSemiDefinite
        };
        let properties = SystemProperties {
            symmetry,
            expected_definiteness,
            needs_pivoting: if all_symmetric {
                NeedsPivoting::No
            } else {
                NeedsPivoting::Partial
            },
            precond_requirement: PrecondRequirement::Unknown,
            storage: self.config.storage,
            device: DeviceKind::Cpu,
            dim: Some((n_dofs, n_dofs)),
            is_saddle_point: false,
        };

        Ok(PhysicalSystem {
            versions,
            subcase_id: self.config.subcase_id,
            dof_layout,
            stiffness,
            f_ext,
            constraints_support,
            constraints_mpc,
            properties,
        })
    }

    /// Assembles ONLY the consistent static thermal load vector `f_thermal` (`∫ B^T D ε_th dV`)
    /// matching `dof_layout`, without assembling stiffness or mechanical loads.
    pub fn assemble_thermal_load_vector(
        &self,
        case: &CaseIR,
        dof_layout: &DofLayout,
        temp_load_set_id: Option<u32>,
        temp_init_set_id: Option<u32>,
    ) -> KernelResult<Vec<f64>> {
        let n_dofs = dof_layout.num_dofs();
        let mut f_th = vec![0.0; n_dofs];
        let Some(thermal_ctx) = resolve_thermal_context(case, temp_load_set_id, temp_init_set_id)?
        else {
            return Ok(f_th);
        };
        let zero_u = vec![0.0; n_dofs];
        for (block_index, block) in case.mesh.blocks.iter().enumerate() {
            if block.num_elems() == 0 {
                continue;
            }
            self.eval_block_dispatch(
                case,
                block_index,
                block,
                dof_layout,
                &zero_u,
                None,
                false,
                None,
                None,
                None,
                Some(&thermal_ctx),
                Some(&mut f_th),
                false,
            )?;
        }
        // Keep `assemble_thermal_load_vector` strictly pure thermal when the case also
        // carries `*INITIAL CONDITIONS, TYPE=STRESS` residual stresses.
        if case.has_initial_stresses() {
            let f_init = self.assemble_initial_stress_load_vector(case, dof_layout)?;
            for (dst, &fi) in f_th.iter_mut().zip(f_init.iter()) {
                *dst -= fi;
            }
        }
        Ok(f_th)
    }

    /// Assembles ONLY the equivalent nodal load vector `f_init = -∫ B^T σ_0 dV` contributed by
    /// `*INITIAL CONDITIONS, TYPE=STRESS` residual stresses (zero when none are defined).
    pub fn assemble_initial_stress_load_vector(
        &self,
        case: &CaseIR,
        dof_layout: &DofLayout,
    ) -> KernelResult<Vec<f64>> {
        let n_dofs = dof_layout.num_dofs();
        let mut f_init = vec![0.0; n_dofs];
        if !case.has_initial_stresses() {
            return Ok(f_init);
        }
        let zero_u = vec![0.0; n_dofs];
        for (block_index, block) in case.mesh.blocks.iter().enumerate() {
            if block.num_elems() == 0 {
                continue;
            }
            self.eval_block_dispatch(
                case,
                block_index,
                block,
                dof_layout,
                &zero_u,
                None,
                false,
                None,
                None,
                None,
                None,
                Some(&mut f_init),
                false,
            )?;
        }
        Ok(f_init)
    }

    /// Computes physical-space internal nodal forces `f_int(u)` and Gauss-point strains/stresses
    /// using the registered `ConstitutiveModel`s (stateless / virgin committed state, zero thermal load).
    pub fn compute_internal_forces(
        &self,
        case: &CaseIR,
        physical: &PhysicalSystem,
        u: &[f64],
    ) -> KernelResult<InternalForceRecovery> {
        self.compute_internal_forces_with_thermal(case, physical, u, None, None)
    }

    /// Computes physical-space internal nodal forces `f_int(u) = ∫ B^T D(Bu - ε_th) dV = K u - f_th`
    /// and thermal-strain-subtracted Gauss-point Cauchy stresses `σ = D(Bu - ε_th)`.
    pub fn compute_internal_forces_with_thermal(
        &self,
        case: &CaseIR,
        physical: &PhysicalSystem,
        u: &[f64],
        temp_load_set_id: Option<u32>,
        temp_init_set_id: Option<u32>,
    ) -> KernelResult<InternalForceRecovery> {
        case.validate()?;
        let n_dofs = physical.dof_layout.num_dofs();
        validate_displacement_vec(u, n_dofs)?;
        let thermal_ctx = resolve_thermal_context(case, temp_load_set_id, temp_init_set_id)?;

        let mut f_int = vec![0.0; n_dofs];
        let mut recovered_blocks = Vec::with_capacity(case.mesh.blocks.len());

        for (block_index, block) in case.mesh.blocks.iter().enumerate() {
            let res = self.eval_block_with_activity(
                case,
                block_index,
                block,
                &physical.dof_layout,
                u,
                None,
                false,
                None,
                Some(&mut f_int),
                None,
                thermal_ctx.as_ref(),
                None,
                true,
            )?;
            recovered_blocks.push(res.recovery.expect("recovery requested"));
        }

        self.assemble_discrete_elements(case, &physical.dof_layout, u, None, Some(&mut f_int))?;

        Ok(InternalForceRecovery {
            f_int,
            blocks: recovered_blocks,
        })
    }

    /// Assembles the global physical-space symmetric mass matrix `M` (`CscMatrix`) respecting
    /// `case.wtmass` and `coupled` (`PARAM,COUPMASS`), matching `self.config.storage`.
    pub fn assemble_mass(
        &self,
        case: &CaseIR,
        layout: &DofLayout,
        coupled: bool,
    ) -> KernelResult<CscMatrix> {
        crate::mass::assemble_mass_matrix(case, layout, self.config.storage, coupled)
    }

    /// Assembles the global physical-space symmetric geometric stiffness matrix `K_g(u_static)`
    /// for `SOL 105` linear buckling (`(K + λ K_g) φ = 0`), without thermal preload.
    pub fn assemble_geometric_stiffness(
        &self,
        case: &CaseIR,
        layout: &DofLayout,
        u_static: &[f64],
    ) -> KernelResult<CscMatrix> {
        crate::geom_stiff::assemble_geometric_stiffness_matrix(
            self,
            case,
            layout,
            u_static,
            None,
            None,
            self.config.storage,
        )
    }

    /// Assembles the global physical-space symmetric geometric stiffness matrix `K_g(u_static)`
    /// for `SOL 105` linear buckling, accounting for optional thermal preload sets.
    pub fn assemble_geometric_stiffness_with_thermal(
        &self,
        case: &CaseIR,
        layout: &DofLayout,
        u_static: &[f64],
        temp_load_set_id: Option<u32>,
        temp_init_set_id: Option<u32>,
    ) -> KernelResult<CscMatrix> {
        crate::geom_stiff::assemble_geometric_stiffness_matrix(
            self,
            case,
            layout,
            u_static,
            temp_load_set_id,
            temp_init_set_id,
            self.config.storage,
        )
    }

    /// Recovers Gauss-point strains and stresses per block on a `DofLayout` (used by `geom_stiff`).
    pub(crate) fn compute_block_gauss_recovery_with_thermal(
        &self,
        case: &CaseIR,
        layout: &DofLayout,
        u: &[f64],
        temp_load_set_id: Option<u32>,
        temp_init_set_id: Option<u32>,
    ) -> KernelResult<Vec<BlockGaussRecovery>> {
        let n_dofs = layout.num_dofs();
        validate_displacement_vec(u, n_dofs)?;
        let thermal_ctx = resolve_thermal_context(case, temp_load_set_id, temp_init_set_id)?;
        let mut recovered_blocks = Vec::with_capacity(case.mesh.blocks.len());
        for (block_index, block) in case.mesh.blocks.iter().enumerate() {
            let res = self.eval_block_dispatch(
                case,
                block_index,
                block,
                layout,
                u,
                None,
                false,
                None,
                None,
                None,
                thermal_ctx.as_ref(),
                None,
                true,
            )?;
            recovered_blocks.push(res.recovery.expect("recovery requested"));
        }
        Ok(recovered_blocks)
    }

    pub(crate) fn resolve_1d_material_pub(
        &self,
        case: &CaseIR,
        mat_id: MaterialId,
    ) -> KernelResult<BeamMaterial> {
        self.resolve_1d_material(case, mat_id)
    }

    pub(crate) fn resolve_shell_constitutive_pub(
        &self,
        case: &CaseIR,
        property_id: PropertyId,
    ) -> KernelResult<(ShellConstitutive, MaterialId)> {
        self.resolve_shell_constitutive(case, property_id)
    }

    /// Computes physical-space internal forces contributed by discrete elements that are NOT
    /// intrinsically rigid-body self-equilibrating in global 3D space:
    /// - Grounded `CBUSH` bushings (`node_b.is_none()`)
    /// - Grounded `CELAS` scalar springs (`node2.is_none()`)
    /// - Optionally 2-node scalar `CELAS` springs (`include_two_node_celas = true`), which in
    ///   NASTRAN connect arbitrary scalar DOFs without applying counter-moments across non-coincident nodes.
    pub fn compute_discrete_ground_reactions(
        &self,
        case: &CaseIR,
        layout: &DofLayout,
        u: &[f64],
        include_two_node_celas: bool,
    ) -> KernelResult<Vec<f64>> {
        let mut r_ground = vec![0.0_f64; layout.num_dofs()];
        for sp in &case.springs {
            if !include_two_node_celas && sp.node2.is_some() {
                continue;
            }
            if sp.stiffness == 0.0 {
                continue;
            }
            let v = scalar_spring_vector(&case.mesh, layout, sp)?;
            let vu: f64 = v.iter().map(|&(i, vi)| vi * u[i]).sum();
            let scale = -sp.stiffness * vu;
            for (i, vi) in v {
                r_ground[i] += scale * vi;
            }
        }
        for b in &case.bushings {
            if b.node_b.is_some() {
                continue;
            }
            let rows = bushing_kinematic_rows(layout, b)?;
            for (axis, row) in rows.iter().enumerate() {
                let k_i = b.stiffness[axis];
                if k_i == 0.0 || row.is_empty() {
                    continue;
                }
                let ru: f64 = row.iter().map(|&(i, ri)| ri * u[i]).sum();
                let scale = -k_i * ru;
                for &(i, ri) in row {
                    r_ground[i] += scale * ri;
                }
            }
        }
        Ok(r_ground)
    }

    fn assemble_discrete_elements(
        &self,
        case: &CaseIR,
        layout: &DofLayout,
        u: &[f64],
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
    ) -> KernelResult<()> {
        for sp in &case.springs {
            if sp.stiffness == 0.0 {
                continue;
            }
            let v = scalar_spring_vector(&case.mesh, layout, sp)?;
            if let Some(b) = builder.as_deref_mut() {
                for &(r, vr) in &v {
                    for &(c, vc) in &v {
                        b.add_entry(r, c, sp.stiffness * vr * vc);
                    }
                }
            }
            if let Some(fi) = f_int.as_deref_mut() {
                let vu: f64 = v.iter().map(|&(i, vi)| vi * u[i]).sum();
                let scale = sp.stiffness * vu;
                for &(i, vi) in &v {
                    fi[i] += scale * vi;
                }
            }
        }

        for bsh in &case.bushings {
            let rows = bushing_kinematic_rows(layout, bsh)?;
            for (axis, row) in rows.iter().enumerate() {
                let k_i = bsh.stiffness[axis];
                if k_i == 0.0 || row.is_empty() {
                    continue;
                }
                if let Some(b) = builder.as_deref_mut() {
                    for &(r, vr) in row {
                        for &(c, vc) in row {
                            b.add_entry(r, c, k_i * vr * vc);
                        }
                    }
                }
                if let Some(fi) = f_int.as_deref_mut() {
                    let ru: f64 = row.iter().map(|&(i, ri)| ri * u[i]).sum();
                    let scale = k_i * ru;
                    for &(i, ri) in row {
                        fi[i] += scale * ri;
                    }
                }
            }
        }

        Ok(())
    }

    /// Nonlinear incremental assembly (§4.1 M5): evaluates consistent tangent `K_t(u_trial)`,
    /// internal forces `f_int(u_trial)`, Gauss-point stresses/strains, and fresh `trial_state`
    /// starting strictly from read-only `committed_state` without mutating it.
    pub fn assemble_tangent_and_internal_forces(
        &self,
        case: &CaseIR,
        physical: &PhysicalSystem,
        u_trial: &[f64],
        committed_state: &FemMaterialState,
    ) -> KernelResult<NonlinearAssemblyResult> {
        case.validate()?;
        let n_dofs = physical.dof_layout.num_dofs();
        validate_displacement_vec(u_trial, n_dofs)?;
        if committed_state.blocks.len() != case.mesh.blocks.len() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "committed_state block count {} != MeshIR block count {}",
                    committed_state.blocks.len(),
                    case.mesh.blocks.len()
                ),
            ));
        }

        let approx_triplets = estimate_triplet_capacity_for_case(case, self.config.storage);
        let mut builder =
            SparseMatrixBuilder::with_capacity(n_dofs, n_dofs, self.config.storage, approx_triplets);
        let require_sym = self.config.storage != MatrixStorage::General;
        let mut f_int = vec![0.0; n_dofs];
        let mut recovered_blocks = Vec::with_capacity(case.mesh.blocks.len());
        let mut trial_blocks = Vec::with_capacity(case.mesh.blocks.len());
        let mut all_symmetric = true;
        let use_nlgeom = self.nlgeom || case.nlgeom;

        if use_nlgeom {
            let (nl_blocks, _, _, nl_trial_states) = assemble_total_lagrangian_stateful_into(
                case,
                &physical.dof_layout,
                u_trial,
                &self.finite_materials,
                Some(&committed_state.blocks),
                &mut builder,
                &mut f_int,
            )?;
            recovered_blocks.extend(nl_blocks);
            trial_blocks.extend(nl_trial_states);
        } else {
            for (block_index, block) in case.mesh.blocks.iter().enumerate() {
                let committed_block = &committed_state.blocks[block_index];
                let res = self.eval_block_with_activity(
                    case,
                    block_index,
                    block,
                    &physical.dof_layout,
                    u_trial,
                    Some(committed_block),
                    require_sym,
                    Some(&mut builder),
                    Some(&mut f_int),
                    None,
                    None,
                    None,
                    true,
                )?;
                all_symmetric &= res.is_symmetric;
                recovered_blocks.push(res.recovery.expect("recovery requested"));
                trial_blocks.push(res.trial_state.expect("trial state produced"));
            }
        }

        self.assemble_discrete_elements(
            case,
            &physical.dof_layout,
            u_trial,
            Some(&mut builder),
            Some(&mut f_int),
        )?;

        let contact_out = assemble_contact_contributions(
            case,
            &physical.dof_layout,
            u_trial,
            &committed_state.contact,
            Some(&mut builder),
            &mut f_int,
        )?;
        all_symmetric &= contact_out.is_symmetric;

        let tangent = builder.freeze()?;
        let symmetry = if all_symmetric {
            Symmetry::Symmetric
        } else {
            Symmetry::Unsymmetric
        };

        Ok(NonlinearAssemblyResult {
            tangent,
            f_int,
            trial_state: FemMaterialState {
                blocks: trial_blocks,
                contact: contact_out.trial_state.clone(),
            },
            blocks: recovered_blocks,
            symmetry,
            contact: contact_out,
        })
    }

    /// Fast internal-force-only stateful evaluation (`builder = None`, skipping stiffness matrix
    /// assembly for small-strain elastoplasticity) for Explicit Central-Difference Dynamics.
    pub fn assemble_internal_forces_stateful(
        &self,
        case: &CaseIR,
        physical: &PhysicalSystem,
        u_trial: &[f64],
        committed_state: &FemMaterialState,
    ) -> KernelResult<(Vec<f64>, FemMaterialState)> {
        let use_nlgeom = self.nlgeom || case.nlgeom;
        if use_nlgeom {
            let nl = self.assemble_tangent_and_internal_forces(
                case,
                physical,
                u_trial,
                committed_state,
            )?;
            return Ok((nl.f_int, nl.trial_state));
        }
        case.validate()?;
        let n_dofs = physical.dof_layout.num_dofs();
        validate_displacement_vec(u_trial, n_dofs)?;
        if committed_state.blocks.len() != case.mesh.blocks.len() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "committed_state block count {} != MeshIR block count {}",
                    committed_state.blocks.len(),
                    case.mesh.blocks.len()
                ),
            ));
        }
        let mut f_int = vec![0.0; n_dofs];
        let mut trial_blocks = Vec::with_capacity(case.mesh.blocks.len());
        for (block_index, block) in case.mesh.blocks.iter().enumerate() {
            let committed_block = &committed_state.blocks[block_index];
            let res = self.eval_block_with_activity(
                case,
                block_index,
                block,
                &physical.dof_layout,
                u_trial,
                Some(committed_block),
                false,
                None,
                Some(&mut f_int),
                None,
                None,
                None,
                false,
            )?;
            trial_blocks.push(res.trial_state.expect("trial state produced"));
        }
        self.assemble_discrete_elements(
            case,
            &physical.dof_layout,
            u_trial,
            None,
            Some(&mut f_int),
        )?;
        let contact_out = assemble_contact_contributions(
            case,
            &physical.dof_layout,
            u_trial,
            &committed_state.contact,
            None,
            &mut f_int,
        )?;
        Ok((
            f_int,
            FemMaterialState {
                blocks: trial_blocks,
                contact: contact_out.trial_state,
            },
        ))
    }

    fn resolve_material(&self, mat_id: MaterialId) -> KernelResult<&dyn ConstitutiveModel> {
        self.materials
            .get(&mat_id)
            .map(|m| m.as_ref())
            .ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("No ConstitutiveModel registered for {:?}", mat_id),
                )
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_custom_kernel_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        kernel_id: &str,
        dof_layout: &DofLayout,
        u: &[f64],
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let kernel = self.element_kernels.get(kernel_id).ok_or_else(|| {
            kernel::telemetry::DiagnosticError::new(
                kernel::telemetry::ErrorDomain::PLUGIN,
                kernel::telemetry::ErrorCode::PLUGIN_NOT_FOUND,
                format!("Custom ElementKernel '{kernel_id}' is not registered in FemAssembler"),
            )
        })?;
        if kernel.supported_cell_type() != block.cell_type {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "Custom ElementKernel '{kernel_id}' expects {:?}, got {:?}",
                    kernel.supported_cell_type(),
                    block.cell_type
                ),
            ));
        }

        let prop = case.properties.get(&block.property_id);
        let mat_id = prop.map(|p| p.material_id);
        let mat_model = mat_id.and_then(|id| self.materials.get(&id).map(|m| m.as_ref()));
        let mat_params = mat_id.and_then(|id| case.materials.get(&id).map(|m| &m.params));

        let node_dofs = kernel.node_dofs();
        let n_nodes = block.cell_type.num_nodes();
        let ndof_e = n_nodes * node_dofs.len();
        let need_tangent = builder.is_some();

        let eval_one = |local_idx: usize| -> KernelResult<(Vec<usize>, crate::element_kernel::ElementEvalOutput)> {
            let elem_id = block.elem_ids[local_idx];
            let conn = &block.connectivity[local_idx * n_nodes..(local_idx + 1) * n_nodes];
            let mut coords = Vec::with_capacity(n_nodes);
            let mut edofs = Vec::with_capacity(ndof_e);
            let mut u_elem = Vec::with_capacity(ndof_e);
            for &nid in conn {
                coords.push(case.mesh.coord(nid));
                for &dk in node_dofs {
                    let dof = dof_layout.node_dof(nid, dk).ok_or_else(|| {
                        domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!(
                                "Custom ElementKernel '{kernel_id}' missing DOF ({nid:?}, {dk:?})"
                            ),
                        )
                    })?;
                    edofs.push(dof);
                    u_elem.push(u[dof]);
                }
            }
            let ctx = ElementEvalContext {
                elem_id,
                coords: &coords,
                u_elem: &u_elem,
                material: mat_model,
                material_params: mat_params,
                kernel_params: &block.kernel_params,
            };
            let out = kernel.evaluate(&ctx, need_tangent)?;
            if need_tangent {
                let ke = out.ke.as_ref().ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!("Custom ElementKernel '{kernel_id}' omitted tangent Ke when need_tangent=true"),
                    )
                })?;
                if ke.len() != ndof_e * ndof_e || ke.iter().any(|v| !v.is_finite()) {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::NonFiniteValue,
                        format!(
                            "Custom ElementKernel '{kernel_id}' returned invalid Ke (len={}, expected {})",
                            ke.len(),
                            ndof_e * ndof_e
                        ),
                    ));
                }
                if require_sym && !out.is_symmetric {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "Custom ElementKernel '{kernel_id}' returned unsymmetric tangent under symmetric storage"
                        ),
                    ));
                }
            }
            if let Some(ref fi) = out.fe_int {
                if fi.len() != ndof_e || fi.iter().any(|v| !v.is_finite()) {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::NonFiniteValue,
                        format!("Custom ElementKernel '{kernel_id}' returned invalid fe_int"),
                    ));
                }
            }
            if let Some(ref fe) = out.fe_ext {
                if fe.len() != ndof_e || fe.iter().any(|v| !v.is_finite()) {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::NonFiniteValue,
                        format!("Custom ElementKernel '{kernel_id}' returned invalid fe_ext"),
                    ));
                }
            }
            Ok((edofs, out))
        };

        let results: Vec<(Vec<usize>, crate::element_kernel::ElementEvalOutput)> =
            if self.config.deterministic || block.num_elems() < 32 {
                (0..block.num_elems())
                    .map(eval_one)
                    .collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..block.num_elems())
                    .into_par_iter()
                    .map(eval_one)
                    .collect::<KernelResult<Vec<_>>>()?
            };

        let mut all_sym = true;
        for (edofs, out) in results {
            all_sym &= out.is_symmetric;
            if let (Some(ref mut b), Some(ref ke)) = (builder.as_deref_mut(), out.ke) {
                for r in 0..ndof_e {
                    let gr = edofs[r];
                    let row_off = r * ndof_e;
                    for c in 0..ndof_e {
                        let val = ke[row_off + c];
                        if val != 0.0 {
                            b.add_entry(gr, edofs[c], val);
                        }
                    }
                }
            }
            if let (Some(ref mut fi_glob), Some(ref fi)) = (f_int.as_deref_mut(), out.fe_int) {
                for (r, &gr) in edofs.iter().enumerate() {
                    fi_glob[gr] += fi[r];
                }
            }
            if let (Some(ref mut fe_glob), Some(ref fe)) = (f_ext.as_deref_mut(), out.fe_ext) {
                for (r, &gr) in edofs.iter().enumerate() {
                    fe_glob[gr] += fe[r];
                }
            }
        }

        let num_gp = block.num_elems() * gauss_points_per_cell(block.cell_type);
        let recovery = if want_recovery {
            let mut gauss_coords = Vec::with_capacity(block.num_elems());
            for local_idx in 0..block.num_elems() {
                let conn = &block.connectivity[local_idx * n_nodes..(local_idx + 1) * n_nodes];
                let mut c = [0.0; 3];
                for &nid in conn {
                    let p = case.mesh.coord(nid);
                    c[0] += p[0];
                    c[1] += p[1];
                    c[2] += p[2];
                }
                let inv = 1.0 / (n_nodes as f64);
                gauss_coords.push([c[0] * inv, c[1] * inv, c[2] * inv]);
            }
            let external_elem_ids = block
                .elem_ids
                .iter()
                .map(|&eid| case.mesh.external_ids.external_elem_id(eid))
                .collect();
            Some(BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id.unwrap_or(MaterialId(0)),
                gauss_points_per_elem: 1,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains: vec![EngineeringStrain::ZERO; block.num_elems()],
                stresses: vec![Stress::ZERO; block.num_elems()],
            })
        } else {
            None
        };
        Ok(BlockEvalOutput {
            is_symmetric: all_sym,
            recovery,
            trial_state: Some(BlockMaterialState {
                block_index,
                num_gp,
                num_vars: 0,
                data: Vec::new(),
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    /// Universal activity-mask & stress-free birth-displacement wrapper around
    /// [`Self::eval_block_dispatch`]. Zero overhead when `self.activity_mask` is `None`.
    #[allow(clippy::too_many_arguments)]
    fn eval_block_with_activity(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let Some(mask) = &self.activity_mask else {
            return self.eval_block_dispatch(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            );
        };

        let all_active_no_birth = block
            .elem_ids
            .iter()
            .all(|&eid| mask.is_active(eid) && mask.birth_displacement(eid).is_none());
        if all_active_no_birth {
            return self.eval_block_dispatch(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            );
        }

        // Partition local element indices in this block into:
        // 1. Active without birth displacement
        // 2. Deactivated (scaled by mask.deactivated_scale(), zero external body/thermal load)
        // 3. Active with stress-free birth displacement (evaluated per unique birth vector)
        let mut active_plain: Vec<usize> = Vec::new();
        let mut dead_indices: Vec<usize> = Vec::new();
        let mut born_indices: Vec<(usize, &[f64])> = Vec::new();
        for (li, &eid) in block.elem_ids.iter().enumerate() {
            if !mask.is_active(eid) {
                dead_indices.push(li);
            } else if let Some(ub) = mask.birth_displacement(eid) {
                born_indices.push((li, ub));
            } else {
                active_plain.push(li);
            }
        }

        let mut all_sym = true;
        let gp_per_elem = gauss_points_per_cell(block.cell_type);
        let n_elems = block.num_elems();
        let total_gp = n_elems * gp_per_elem;
        let mut merged_recovery: Option<BlockGaussRecovery> = None;
        let mut merged_trial: Option<BlockMaterialState> = committed_block.map(|cb| {
            BlockMaterialState {
                block_index,
                num_gp: total_gp,
                num_vars: cb.num_vars,
                data: cb.data.clone(),
            }
        });

        let slice_committed = |cb: &BlockMaterialState, indices: &[usize]| -> BlockMaterialState {
            let sub_gp = indices.len() * gp_per_elem;
            let mut data = vec![0.0; cb.num_vars * sub_gp];
            for v in 0..cb.num_vars {
                let src_base = v * cb.num_gp;
                let dst_base = v * sub_gp;
                for (sub_i, &orig_i) in indices.iter().enumerate() {
                    let s0 = src_base + orig_i * gp_per_elem;
                    let d0 = dst_base + sub_i * gp_per_elem;
                    data[d0..d0 + gp_per_elem].copy_from_slice(&cb.data[s0..s0 + gp_per_elem]);
                }
            }
            BlockMaterialState {
                block_index,
                num_gp: sub_gp,
                num_vars: cb.num_vars,
                data,
            }
        };

        let mut merge_trial = |indices: &[usize], sub_ts: &BlockMaterialState| {
            let target = merged_trial.get_or_insert_with(|| BlockMaterialState {
                block_index,
                num_gp: total_gp,
                num_vars: sub_ts.num_vars,
                data: vec![0.0; sub_ts.num_vars * total_gp],
            });
            for v in 0..sub_ts.num_vars {
                let src_base = v * sub_ts.num_gp;
                let dst_base = v * target.num_gp;
                for (sub_i, &orig_i) in indices.iter().enumerate() {
                    let s0 = src_base + sub_i * gp_per_elem;
                    let d0 = dst_base + orig_i * gp_per_elem;
                    target.data[d0..d0 + gp_per_elem]
                        .copy_from_slice(&sub_ts.data[s0..s0 + gp_per_elem]);
                }
            }
        };

        let mut merge_rec = |indices: &[usize], sub_rec: BlockGaussRecovery, scale: f64| {
            let target = merged_recovery.get_or_insert_with(|| BlockGaussRecovery {
                block_index,
                cell_type: sub_rec.cell_type,
                property_id: sub_rec.property_id,
                material_id: sub_rec.material_id,
                gauss_points_per_elem: sub_rec.gauss_points_per_elem,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids: vec![None; n_elems],
                gauss_coords: vec![[0.0; 3]; n_elems * gp_per_elem],
                strains: vec![EngineeringStrain([0.0; 6]); n_elems * gp_per_elem],
                stresses: vec![Stress([0.0; 6]); n_elems * gp_per_elem],
            });
            let gpe = sub_rec.gauss_points_per_elem;
            for (sub_i, &orig_i) in indices.iter().enumerate() {
                target.external_elem_ids[orig_i] = sub_rec.external_elem_ids[sub_i];
                for g in 0..gpe {
                    let dst = orig_i * gpe + g;
                    let src = sub_i * gpe + g;
                    target.gauss_coords[dst] = sub_rec.gauss_coords[src];
                    let mut st = sub_rec.strains[src];
                    let mut sg = sub_rec.stresses[src];
                    if (scale - 1.0).abs() > 0.0 {
                        for k in 0..6 {
                            st.0[k] *= scale;
                            sg.0[k] *= scale;
                        }
                    }
                    target.strains[dst] = st;
                    target.stresses[dst] = sg;
                }
            }
        };

        // 1. Plain active elements
        if !active_plain.is_empty() {
            let sub = slice_element_block(block, &active_plain);
            let sub_cb = committed_block.map(|cb| slice_committed(cb, &active_plain));
            let out = self.eval_block_dispatch(
                case,
                block_index,
                &sub,
                dof_layout,
                u,
                sub_cb.as_ref(),
                require_sym,
                builder.as_deref_mut(),
                f_int.as_deref_mut(),
                load_set,
                thermal_ctx,
                f_ext.as_deref_mut(),
                want_recovery,
            )?;
            all_sym &= out.is_symmetric;
            if let Some(rec) = out.recovery {
                merge_rec(&active_plain, rec, 1.0);
            }
            if let Some(ts) = out.trial_state {
                merge_trial(&active_plain, &ts);
            }
        }

        // 2. Deactivated elements: stabilization stiffness `scale * K_e`, zero body/thermal load,
        //    material history remains frozen at `committed_block`.
        if !dead_indices.is_empty() {
            let scale = mask.deactivated_scale();
            let sub = slice_element_block(block, &dead_indices);
            let mut tmp_k = builder
                .as_ref()
                .map(|b| SparseMatrixBuilder::new(b.nrows(), b.ncols(), b.storage()));
            let mut tmp_fint = f_int.as_ref().map(|fi| vec![0.0; fi.len()]);
            let out = self.eval_block_dispatch(
                case,
                block_index,
                &sub,
                dof_layout,
                u,
                None,
                require_sym,
                tmp_k.as_mut(),
                tmp_fint.as_deref_mut(),
                None,
                None,
                None,
                want_recovery,
            )?;
            all_sym &= out.is_symmetric;
            if let (Some(dst_k), Some(src_k)) = (builder.as_deref_mut(), tmp_k) {
                for &(r, c, v) in src_k.triplets() {
                    dst_k.add_entry(r, c, scale * v);
                }
            }
            if let (Some(dst_f), Some(src_f)) = (f_int.as_deref_mut(), tmp_fint) {
                for (d, s) in dst_f.iter_mut().zip(src_f.iter()) {
                    *d += scale * *s;
                }
            }
            if let Some(rec) = out.recovery {
                merge_rec(&dead_indices, rec, scale);
            }
        }

        // 3. Stress-free reactivated elements:
        //    - Stiffness K_e is full (`1.0`).
        //    - In linear assembly (`f_ext.is_some()`), add birth-strain correction `+K_e u_birth`
        //      to `f_ext` so `K_e (u - u_birth)` produces zero stress at `u = u_birth`!
        //    - In nonlinear / recovery evaluation (`f_ext.is_none()`), evaluate tangent, internal
        //      forces, and stresses directly at `u_eff = u - u_birth` with `committed_block`!
        for (li, u_birth) in born_indices {
            if u_birth.len() != u.len() {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "Birth displacement length {} != DOF count {} for {:?}",
                        u_birth.len(),
                        u.len(),
                        block.elem_ids[li]
                    ),
                ));
            }
            let single = [li];
            let sub = slice_element_block(block, &single);
            let u_eff: Vec<f64> = u
                .iter()
                .zip(u_birth.iter())
                .map(|(&ui, &ubi)| ui - ubi)
                .collect();

            if f_ext.is_some() {
                // Linear assembly path: assemble stiffness + external loads, plus `+K_e u_birth`.
                if builder.is_some() || f_ext.is_some() {
                    let out = self.eval_block_dispatch(
                        case,
                        block_index,
                        &sub,
                        dof_layout,
                        u,
                        None,
                        require_sym,
                        builder.as_deref_mut(),
                        None,
                        load_set,
                        thermal_ctx,
                        f_ext.as_deref_mut(),
                        false,
                    )?;
                    all_sym &= out.is_symmetric;

                    if let Some(fe) = f_ext.as_deref_mut() {
                        let mut f_birth = vec![0.0; u.len()];
                        self.eval_block_dispatch(
                            case,
                            block_index,
                            &sub,
                            dof_layout,
                            u_birth,
                            None,
                            false,
                            None,
                            Some(&mut f_birth),
                            None,
                            None,
                            None,
                            false,
                        )?;
                        for (dst, &fb) in fe.iter_mut().zip(f_birth.iter()) {
                            *dst += fb;
                        }
                    }
                }
                if f_int.is_some() || want_recovery {
                    let out = self.eval_block_dispatch(
                        case,
                        block_index,
                        &sub,
                        dof_layout,
                        &u_eff,
                        None,
                        false,
                        None,
                        f_int.as_deref_mut(),
                        None,
                        thermal_ctx,
                        None,
                        want_recovery,
                    )?;
                    all_sym &= out.is_symmetric;
                    if let Some(rec) = out.recovery {
                        merge_rec(&single, rec, 1.0);
                    }
                }
            } else {
                // Nonlinear / recovery path: evaluate tangent, f_int, stresses, and trial state at u_eff.
                let sub_cb = committed_block.map(|cb| slice_committed(cb, &single));
                let out = self.eval_block_dispatch(
                    case,
                    block_index,
                    &sub,
                    dof_layout,
                    &u_eff,
                    sub_cb.as_ref(),
                    require_sym,
                    builder.as_deref_mut(),
                    f_int.as_deref_mut(),
                    None,
                    thermal_ctx,
                    None,
                    want_recovery,
                )?;
                all_sym &= out.is_symmetric;
                if let Some(rec) = out.recovery {
                    merge_rec(&single, rec, 1.0);
                }
                if let Some(ts) = out.trial_state {
                    merge_trial(&single, &ts);
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: all_sym,
            recovery: merged_recovery,
            trial_state: merged_trial,
        })
    }

    fn eval_block_dispatch(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        builder: Option<&mut SparseMatrixBuilder>,
        f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        if let Some(ref kernel_id) = block.kernel_id {
            return self.eval_custom_kernel_block(
                case,
                block_index,
                block,
                kernel_id,
                dof_layout,
                u,
                require_sym,
                builder,
                f_int,
                f_ext,
                want_recovery,
            );
        }
        let section_opt = case.properties.get(&block.property_id).map(|p| &p.section);
        if let Some(SectionSpec::Rod { .. }) = section_opt {
            return self.eval_rod_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            );
        }
        if let Some(SectionSpec::Beam { .. }) = section_opt {
            return self.eval_beam_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            );
        }

        let is_shell = section_opt.map(|s| s.is_shell()).unwrap_or(false);
        if is_shell {
            return match block.cell_type {
                CellType::Tri3 => self.eval_shell_tri3_block(
                    case,
                    block_index,
                    block,
                    dof_layout,
                    u,
                    committed_block,
                    builder,
                    f_int,
                    load_set,
                    thermal_ctx,
                    f_ext,
                    want_recovery,
                ),
                CellType::Tri6 => self.eval_shell_tri6_block(
                    case,
                    block_index,
                    block,
                    dof_layout,
                    u,
                    committed_block,
                    builder,
                    f_int,
                    load_set,
                    thermal_ctx,
                    f_ext,
                    want_recovery,
                ),
                CellType::Quad4 => self.eval_shell_quad4_block(
                    case,
                    block_index,
                    block,
                    dof_layout,
                    u,
                    committed_block,
                    builder,
                    f_int,
                    load_set,
                    thermal_ctx,
                    f_ext,
                    want_recovery,
                ),
                CellType::Quad8 => self.eval_shell_quad8_block(
                    case,
                    block_index,
                    block,
                    dof_layout,
                    u,
                    committed_block,
                    builder,
                    f_int,
                    load_set,
                    thermal_ctx,
                    f_ext,
                    want_recovery,
                ),
                other => Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::UnsupportedElement,
                    format!("SectionSpec::Shell is not supported for {:?}", other),
                )),
            };
        }

        match block.cell_type {
            CellType::Line2 => Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                "CellType::Line2 requires SectionSpec::Rod or SectionSpec::Beam",
            )),
            CellType::Tri3 => self.eval_tri3_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
            CellType::Tri6 => self.eval_tri6_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
            CellType::Quad4 => self.eval_quad4_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
            CellType::Quad8 => self.eval_quad8_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
            CellType::Tet4 => self.eval_tet4_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
            CellType::Tet10 => self.eval_tet10_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
            CellType::Hex8 => self.eval_hex8_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
            CellType::Hex20 => self.eval_hex20_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
            CellType::Wedge6 => self.eval_wedge6_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
            CellType::Wedge15 => self.eval_wedge15_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
            CellType::Pyramid5 => self.eval_pyramid5_block(
                case,
                block_index,
                block,
                dof_layout,
                u,
                committed_block,
                require_sym,
                builder,
                f_int,
                load_set,
                thermal_ctx,
                f_ext,
                want_recovery,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_tri6_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let (mode, thickness, mat_id) = resolve_2d_section(case, block.property_id, CellType::Tri6)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 3, external_elem_ids, model));
        }

        let map_elem = |e: usize| -> KernelResult<([usize; 12], [Tri6GeometryAtPoint; 3], [EngineeringStrain; 3])> {
            let nodes = block.nodes_of(e);
            let dofs = solid2d_elem_dofs::<6, 12>(dof_layout, nodes)?;
            let coords = node_coords_2d::<6>(&case.mesh, nodes);
            let gps = tri6_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let u_e = gather_dofs::<12>(u, &dofs);
            let eps = [
                tri6_strain_at(&gps[0], &u_e),
                tri6_strain_at(&gps[1], &u_e),
                tri6_strain_at(&gps[2], &u_e),
            ];
            Ok((dofs, gps, eps))
        };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_elem).collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems * 3);
        let mut strains = Vec::with_capacity(num_elems * 3);
        for (_, gps, eps) in &per_elem {
            for gp in 0..3 {
                gauss_coords.push([gps[gp].phys_xy[0], gps[gp].phys_xy[1], 0.0]);
                strains.push(eps[gp]);
            }
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            mode,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            let build_ke = |e: usize| -> KernelResult<[[f64; 12]; 12]> {
                let t3 = [
                    tangents_ref[3 * e],
                    tangents_ref[3 * e + 1],
                    tangents_ref[3 * e + 2],
                ];
                tri6_element_stiffness(&per_elem[e].1, &t3, thickness, require_sym)
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect::<KernelResult<Vec<_>>>()?
            };
            for (e, ke) in kes.iter().enumerate() {
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            for e in 0..num_elems {
                let s3 = [stresses[3 * e], stresses[3 * e + 1], stresses[3 * e + 2]];
                let fe = tri6_element_internal_forces(&per_elem[e].1, &s3, thickness);
                for a in 0..12 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let s3 = [stresses[3 * e], stresses[3 * e + 1], stresses[3 * e + 2]];
                    let fe = tri6_element_internal_forces(&per_elem[e].1, &s3, thickness);
                    for a in 0..12 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                let b2 = [bf.force_per_vol[0], bf.force_per_vol[1]];
                for (dofs, gps, _) in &per_elem {
                    let fe = tri6_element_body_forces(gps, b2, thickness);
                    for a in 0..12 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: true,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 3,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_tri3_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let (mode, thickness, mat_id) = resolve_2d_section(case, block.property_id, CellType::Tri3)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 1, external_elem_ids, model));
        }

        let map_elem = |e: usize| -> KernelResult<([usize; 6], Tri3GeometryAtPoint, EngineeringStrain)> {
            let nodes = block.nodes_of(e);
            let dofs = solid2d_elem_dofs::<3, 6>(dof_layout, nodes)?;
            let coords = node_coords_2d::<3>(&case.mesh, nodes);
            let gauss = tri3_gauss_point(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let u_e = gather_dofs::<6>(u, &dofs);
            let strain = tri3_strain_at(&gauss.b, &u_e);
            Ok((dofs, gauss, strain))
        };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_elem).collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems);
        let mut strains = Vec::with_capacity(num_elems);
        for (_, g, eps) in &per_elem {
            gauss_coords.push([g.coords[0], g.coords[1], 0.0]);
            strains.push(*eps);
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            mode,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            let build_ke = |e: usize| -> KernelResult<([[f64; 6]; 6], bool)> {
                tri3_element_stiffness(&per_elem[e].1, &tangents_ref[e], thickness, require_sym)
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect::<KernelResult<Vec<_>>>()?
            };
            for (e, (ke, sym)) in kes.iter().enumerate() {
                block_is_sym &= *sym;
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            let elem_fi: Vec<[f64; 6]> = if self.config.deterministic {
                (0..num_elems)
                    .map(|e| tri3_element_internal_forces(&per_elem[e].1, &stresses[e], thickness))
                    .collect()
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| tri3_element_internal_forces(&per_elem[e].1, &stresses[e], thickness))
                    .collect()
            };
            for (e, fe) in elem_fi.iter().enumerate() {
                for a in 0..6 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let fe = tri3_element_internal_forces(&per_elem[e].1, &stresses[e], thickness);
                    for a in 0..6 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                let b2 = [bf.force_per_vol[0], bf.force_per_vol[1]];
                for (e, (dofs, g, _)) in per_elem.iter().enumerate() {
                    let _ = e;
                    let fe = tri3_element_body_forces(g, b2, thickness);
                    for a in 0..6 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 1,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_quad4_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let (mode, thickness, mat_id) = resolve_2d_section(case, block.property_id, CellType::Quad4)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 4, external_elem_ids, model));
        }

        let apply_bbar = self.use_bbar && matches!(mode, AnalysisMode::PlaneStrain);
        let map_elem =
            |e: usize| -> KernelResult<([usize; 8], [Quad4GeometryAtPoint; 4], [EngineeringStrain; 4])> {
                let nodes = block.nodes_of(e);
                let dofs = solid2d_elem_dofs::<4, 8>(dof_layout, nodes)?;
                let coords = node_coords_2d::<4>(&case.mesh, nodes);
                let mut gauss =
                    quad4_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
                if apply_bbar {
                    quad4_apply_bbar(&mut gauss);
                }
                let u_e = gather_dofs::<8>(u, &dofs);
                let strains = [
                    quad4_strain_at(&gauss[0].b, &u_e),
                    quad4_strain_at(&gauss[1].b, &u_e),
                    quad4_strain_at(&gauss[2].b, &u_e),
                    quad4_strain_at(&gauss[3].b, &u_e),
                ];
                Ok((dofs, gauss, strains))
            };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_elem).collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems * 4);
        let mut strains = Vec::with_capacity(num_elems * 4);
        for (_, g4, e4) in &per_elem {
            for gp in 0..4 {
                gauss_coords.push([g4[gp].coords[0], g4[gp].coords[1], 0.0]);
                strains.push(e4[gp]);
            }
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            mode,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            block_is_sym = tangents_ref.iter().all(|d6| {
                let d = extract_in_plane_tangent_3x3(d6);
                let s = d.iter().flatten().map(|v| v.abs()).fold(1.0_f64, f64::max);
                (d[0][1] - d[1][0]).abs() <= 1e-13 * s
                    && (d[0][2] - d[2][0]).abs() <= 1e-13 * s
                    && (d[1][2] - d[2][1]).abs() <= 1e-13 * s
            });
            let build_ke = |e: usize| -> KernelResult<[[f64; 8]; 8]> {
                let gp_t = [
                    tangents_ref[4 * e],
                    tangents_ref[4 * e + 1],
                    tangents_ref[4 * e + 2],
                    tangents_ref[4 * e + 3],
                ];
                quad4_element_stiffness(&per_elem[e].1, &gp_t, thickness, require_sym)
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect::<KernelResult<Vec<_>>>()?
            };
            for (e, ke) in kes.iter().enumerate() {
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            let elem_fi: Vec<[f64; 8]> = if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let s4 = [
                            stresses[4 * e],
                            stresses[4 * e + 1],
                            stresses[4 * e + 2],
                            stresses[4 * e + 3],
                        ];
                        quad4_element_internal_forces(&per_elem[e].1, &s4, thickness)
                    })
                    .collect()
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let s4 = [
                            stresses[4 * e],
                            stresses[4 * e + 1],
                            stresses[4 * e + 2],
                            stresses[4 * e + 3],
                        ];
                        quad4_element_internal_forces(&per_elem[e].1, &s4, thickness)
                    })
                    .collect()
            };
            for (e, fe) in elem_fi.iter().enumerate() {
                for a in 0..8 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let s4 = [
                        stresses[4 * e],
                        stresses[4 * e + 1],
                        stresses[4 * e + 2],
                        stresses[4 * e + 3],
                    ];
                    let fe = quad4_element_internal_forces(&per_elem[e].1, &s4, thickness);
                    for a in 0..8 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                let b2 = [bf.force_per_vol[0], bf.force_per_vol[1]];
                for (dofs, g4, _) in &per_elem {
                    let fe = quad4_element_body_forces(g4, b2, thickness);
                    for a in 0..8 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 4,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_quad8_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let (mode, thickness, mat_id) = resolve_2d_section(case, block.property_id, CellType::Quad8)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 9, external_elem_ids, model));
        }

        let map_elem =
            |e: usize| -> KernelResult<([usize; 16], [Quad8GeometryAtPoint; 9], [EngineeringStrain; 9])> {
                let nodes = block.nodes_of(e);
                let dofs = solid2d_elem_dofs::<8, 16>(dof_layout, nodes)?;
                let coords = node_coords_2d::<8>(&case.mesh, nodes);
                let gauss =
                    quad8_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
                let u_e = gather_dofs::<16>(u, &dofs);
                let mut strains = [EngineeringStrain::ZERO; 9];
                for gp in 0..9 {
                    strains[gp] = quad8_strain_at(&gauss[gp].b, &u_e);
                }
                Ok((dofs, gauss, strains))
            };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_elem).collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems * 9);
        let mut strains = Vec::with_capacity(num_elems * 9);
        for (_, g9, e9) in &per_elem {
            for gp in 0..9 {
                gauss_coords.push([g9[gp].coords[0], g9[gp].coords[1], 0.0]);
                strains.push(e9[gp]);
            }
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            mode,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            let build_ke = |e: usize| -> KernelResult<([[f64; 16]; 16], bool)> {
                let gp_t: [[f64; 36]; 9] = tangents_ref[9 * e..9 * e + 9]
                    .try_into()
                    .expect("9 tangents");
                quad8_element_stiffness(&per_elem[e].1, &gp_t, thickness, require_sym)
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect::<KernelResult<Vec<_>>>()?
            };
            for (e, (ke, sym)) in kes.iter().enumerate() {
                block_is_sym &= *sym;
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            let elem_fi: Vec<[f64; 16]> = if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let s9: [Stress; 9] =
                            stresses[9 * e..9 * e + 9].try_into().expect("9 stresses");
                        quad8_element_internal_forces(&per_elem[e].1, &s9, thickness)
                    })
                    .collect()
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let s9: [Stress; 9] =
                            stresses[9 * e..9 * e + 9].try_into().expect("9 stresses");
                        quad8_element_internal_forces(&per_elem[e].1, &s9, thickness)
                    })
                    .collect()
            };
            for (e, fe) in elem_fi.iter().enumerate() {
                for a in 0..16 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let s9: [Stress; 9] =
                        stresses[9 * e..9 * e + 9].try_into().expect("9 stresses");
                    let fe = quad8_element_internal_forces(&per_elem[e].1, &s9, thickness);
                    for a in 0..16 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                let b2 = [bf.force_per_vol[0], bf.force_per_vol[1]];
                for (dofs, g9, _) in &per_elem {
                    let fe = quad8_element_body_forces(g9, b2, thickness);
                    for a in 0..16 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 9,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_tet4_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Tet4)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 1, external_elem_ids, model));
        }

        let map_elem =
            |e: usize| -> KernelResult<([usize; 12], Tet4GeometryAtPoint, EngineeringStrain)> {
                let nodes = block.nodes_of(e);
                let dofs = solid3d_elem_dofs::<4, 12>(dof_layout, nodes)?;
                let coords = node_coords_3d::<4>(&case.mesh, nodes);
                let gauss =
                    tet4_gauss_point(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
                let u_e = gather_dofs::<12>(u, &dofs);
                let strain = tet4_strain_at(&gauss.b, &u_e);
                Ok((dofs, gauss, strain))
            };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_elem).collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems);
        let mut strains = Vec::with_capacity(num_elems);
        for (_, g, eps) in &per_elem {
            gauss_coords.push(g.coords);
            strains.push(*eps);
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            AnalysisMode::Solid3D,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            let build_ke = |e: usize| -> KernelResult<([[f64; 12]; 12], bool)> {
                tet4_element_stiffness(&per_elem[e].1, &tangents_ref[e], require_sym)
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect::<KernelResult<Vec<_>>>()?
            };
            for (e, (ke, sym)) in kes.iter().enumerate() {
                block_is_sym &= *sym;
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            let elem_fi: Vec<[f64; 12]> = if self.config.deterministic {
                (0..num_elems)
                    .map(|e| tet4_element_internal_forces(&per_elem[e].1, &stresses[e]))
                    .collect()
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| tet4_element_internal_forces(&per_elem[e].1, &stresses[e]))
                    .collect()
            };
            for (e, fe) in elem_fi.iter().enumerate() {
                for a in 0..12 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let fe = tet4_element_internal_forces(&per_elem[e].1, &stresses[e]);
                    for a in 0..12 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                for (dofs, g, _) in &per_elem {
                    let fe = tet4_element_body_forces(g, bf.force_per_vol);
                    for a in 0..12 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 1,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_tet10_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Tet10)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 4, external_elem_ids, model));
        }

        let map_elem =
            |e: usize| -> KernelResult<([usize; 30], [Tet10GeometryAtPoint; 4], [EngineeringStrain; 4])> {
                let nodes = block.nodes_of(e);
                let dofs = solid3d_elem_dofs::<10, 30>(dof_layout, nodes)?;
                let coords = node_coords_3d::<10>(&case.mesh, nodes);
                let gauss =
                    tet10_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
                let u_e = gather_dofs::<30>(u, &dofs);
                let strains = [
                    tet10_strain_at(&gauss[0].b, &u_e),
                    tet10_strain_at(&gauss[1].b, &u_e),
                    tet10_strain_at(&gauss[2].b, &u_e),
                    tet10_strain_at(&gauss[3].b, &u_e),
                ];
                Ok((dofs, gauss, strains))
            };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_elem).collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems * 4);
        let mut strains = Vec::with_capacity(num_elems * 4);
        for (_, g4, e4) in &per_elem {
            for gp in 0..4 {
                gauss_coords.push(g4[gp].coords);
                strains.push(e4[gp]);
            }
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            AnalysisMode::Solid3D,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            let build_ke = |e: usize| -> KernelResult<([[f64; 30]; 30], bool)> {
                let gp_t = [
                    tangents_ref[4 * e],
                    tangents_ref[4 * e + 1],
                    tangents_ref[4 * e + 2],
                    tangents_ref[4 * e + 3],
                ];
                tet10_element_stiffness(&per_elem[e].1, &gp_t, require_sym)
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect::<KernelResult<Vec<_>>>()?
            };
            for (e, (ke, sym)) in kes.iter().enumerate() {
                block_is_sym &= *sym;
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            let elem_fi: Vec<[f64; 30]> = if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let s4 = [
                            stresses[4 * e],
                            stresses[4 * e + 1],
                            stresses[4 * e + 2],
                            stresses[4 * e + 3],
                        ];
                        tet10_element_internal_forces(&per_elem[e].1, &s4)
                    })
                    .collect()
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let s4 = [
                            stresses[4 * e],
                            stresses[4 * e + 1],
                            stresses[4 * e + 2],
                            stresses[4 * e + 3],
                        ];
                        tet10_element_internal_forces(&per_elem[e].1, &s4)
                    })
                    .collect()
            };
            for (e, fe) in elem_fi.iter().enumerate() {
                for a in 0..30 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let s4 = [
                        stresses[4 * e],
                        stresses[4 * e + 1],
                        stresses[4 * e + 2],
                        stresses[4 * e + 3],
                    ];
                    let fe = tet10_element_internal_forces(&per_elem[e].1, &s4);
                    for a in 0..30 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                for (dofs, g4, _) in &per_elem {
                    let fe = tet10_element_body_forces(g4, bf.force_per_vol);
                    for a in 0..30 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 4,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_hex8_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Hex8)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 8, external_elem_ids, model));
        }

        let formulation = self.effective_hex8_formulation(block);
        match formulation {
            Solid3DFormulation::IncompatibleBubble => {
                return self.eval_hex8_enhanced_block::<HEX8_BUBBLE_MODES>(
                    case,
                    block_index,
                    block,
                    mat_id,
                    model,
                    &external_elem_ids,
                    dof_layout,
                    u,
                    committed_block,
                    require_sym,
                    builder,
                    f_int,
                    load_set,
                    thermal_ctx,
                    f_ext,
                    want_recovery,
                    hex8_bubble_ba,
                );
            }
            Solid3DFormulation::Eas21 => {
                return self.eval_hex8_enhanced_block::<HEX8_EAS21_MODES>(
                    case,
                    block_index,
                    block,
                    mat_id,
                    model,
                    &external_elem_ids,
                    dof_layout,
                    u,
                    committed_block,
                    require_sym,
                    builder,
                    f_int,
                    load_set,
                    thermal_ctx,
                    f_ext,
                    want_recovery,
                    hex8_eas21_ba,
                );
            }
            Solid3DFormulation::Standard | Solid3DFormulation::SelectiveBBar => {}
        }

        let apply_bbar = formulation == Solid3DFormulation::SelectiveBBar;
        let map_elem =
            |e: usize| -> KernelResult<([usize; 24], [Hex8GeometryAtPoint; 8], [EngineeringStrain; 8])> {
                let nodes = block.nodes_of(e);
                let dofs = solid3d_elem_dofs::<8, 24>(dof_layout, nodes)?;
                let coords = node_coords_3d::<8>(&case.mesh, nodes);
                let mut gauss =
                    hex8_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
                if apply_bbar {
                    hex8_apply_bbar(&mut gauss);
                }
                let u_e = gather_dofs::<24>(u, &dofs);
                let mut strains = [EngineeringStrain::ZERO; 8];
                for gp in 0..8 {
                    strains[gp] = hex8_strain_at(&gauss[gp].b, &u_e);
                }
                Ok((dofs, gauss, strains))
            };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_elem).collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems * 8);
        let mut strains = Vec::with_capacity(num_elems * 8);
        for (_, g8, e8) in &per_elem {
            for gp in 0..8 {
                gauss_coords.push(g8[gp].coords);
                strains.push(e8[gp]);
            }
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            AnalysisMode::Solid3D,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            let build_ke = |e: usize| -> KernelResult<([[f64; 24]; 24], bool)> {
                let gp_t: [[f64; 36]; 8] = tangents_ref[8 * e..8 * e + 8]
                    .try_into()
                    .expect("8 tangents");
                hex8_element_stiffness(&per_elem[e].1, &gp_t, require_sym)
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect::<KernelResult<Vec<_>>>()?
            };
            for (e, (ke, sym)) in kes.iter().enumerate() {
                block_is_sym &= *sym;
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            let elem_fi: Vec<[f64; 24]> = if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let s8: [Stress; 8] =
                            stresses[8 * e..8 * e + 8].try_into().expect("8 stresses");
                        hex8_element_internal_forces(&per_elem[e].1, &s8)
                    })
                    .collect()
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let s8: [Stress; 8] =
                            stresses[8 * e..8 * e + 8].try_into().expect("8 stresses");
                        hex8_element_internal_forces(&per_elem[e].1, &s8)
                    })
                    .collect()
            };
            for (e, fe) in elem_fi.iter().enumerate() {
                for a in 0..24 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let s8: [Stress; 8] =
                        stresses[8 * e..8 * e + 8].try_into().expect("8 stresses");
                    let fe = hex8_element_internal_forces(&per_elem[e].1, &s8);
                    for a in 0..24 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                for (dofs, g8, _) in &per_elem {
                    let fe = hex8_element_body_forces(g8, bf.force_per_vol);
                    for a in 0..24 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 8,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_hex8_enhanced_block<const M: usize>(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        mat_id: MaterialId,
        model: &dyn ConstitutiveModel,
        external_elem_ids: &[Option<i64>],
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
        build_ba: fn(
            &[[f64; 3]; 8],
            &[Hex8GeometryAtPoint; 8],
            Option<ElemId>,
            Option<i64>,
        ) -> KernelResult<[[[f64; M]; 6]; 8]>,
    ) -> KernelResult<BlockEvalOutput> {
        let num_elems = block.num_elems();
        let num_gp = num_elems * 8;
        let num_vars = model.state_layout().num_vars();

        // Validate committed_block shape up front if provided.
        if let Some(cb) = committed_block {
            if cb.num_gp != num_gp || cb.num_vars != num_vars || cb.data.len() != num_vars * num_gp {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "Block {block_index} committed_state mismatch: got ({} gp, {} vars, len {}), expected ({} gp, {} vars, len {})",
                        cb.num_gp,
                        cb.num_vars,
                        cb.data.len(),
                        num_gp,
                        num_vars,
                        num_vars * num_gp
                    ),
                ));
            }
        }

        // Fast linear-assembly path when u is identically zero, no recovery/f_int is requested,
        // and no nonlinear history state is active (e.g. SOL 101 K assembly).
        let is_zero_u = f_int.is_none()
            && !want_recovery
            && committed_block.is_none()
            && u.iter().all(|&v| v == 0.0);

        if is_zero_u {
            let map_geom = |e: usize| -> KernelResult<(
                [usize; 24],
                [Hex8GeometryAtPoint; 8],
                [[[f64; M]; 6]; 8],
            )> {
                let nodes = block.nodes_of(e);
                let dofs = solid3d_elem_dofs::<8, 24>(dof_layout, nodes)?;
                let coords = node_coords_3d::<8>(&case.mesh, nodes);
                let gauss =
                    hex8_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
                let ba = build_ba(&coords, &gauss, Some(block.elem_ids[e]), external_elem_ids[e])?;
                Ok((dofs, gauss, ba))
            };
            let per_elem = if self.config.deterministic {
                (0..num_elems).map(map_geom).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(map_geom)
                    .collect::<KernelResult<Vec<_>>>()?
            };

            let mut gauss_coords = Vec::with_capacity(num_gp);
            for (_, g8, _) in &per_elem {
                for gp in 0..8 {
                    gauss_coords.push(g8[gp].coords);
                }
            }
            let zero_strains = vec![EngineeringStrain::ZERO; num_gp];
            let (stresses, tangents, _) = eval_constitutive_block(
                case,
                mat_id,
                model,
                AnalysisMode::Solid3D,
                &gauss_coords,
                &zero_strains,
                None,
                block_index,
                block,
                external_elem_ids,
                thermal_ctx,
                true,
            )?;
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");

            let mut block_is_sym = true;
            if let Some(b) = builder.as_deref_mut() {
                let build_ke = |e: usize| -> KernelResult<([[f64; 24]; 24], bool)> {
                    let gp_t: [[f64; 36]; 8] = tangents_ref[8 * e..8 * e + 8]
                        .try_into()
                        .expect("8 tangents");
                    hex8_condensed_stiffness::<M>(&per_elem[e].1, &per_elem[e].2, &gp_t, require_sym)
                };
                let kes = if self.config.deterministic {
                    (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
                } else {
                    (0..num_elems)
                        .into_par_iter()
                        .map(build_ke)
                        .collect::<KernelResult<Vec<_>>>()?
                };
                for (e, (ke, sym)) in kes.iter().enumerate() {
                    block_is_sym &= *sym;
                    b.add_element_matrix(&per_elem[e].0, ke);
                }
            }

            if thermal_ctx.is_some() || case.has_initial_stresses() {
                if let Some(fext) = f_ext.as_deref_mut() {
                    for e in 0..num_elems {
                        let gp_t: [[f64; 36]; 8] = tangents_ref[8 * e..8 * e + 8]
                            .try_into()
                            .expect("8 tangents");
                        let mut sigma_th = [Stress::ZERO; 8];
                        for gp in 0..8 {
                            let s = stresses[8 * e + gp].0;
                            sigma_th[gp] = Stress([-s[0], -s[1], -s[2], -s[3], -s[4], -s[5]]);
                        }
                        if sigma_th.iter().any(|s| s.0.iter().any(|&v| v != 0.0)) {
                            let f_th_e = hex8_condensed_thermal_loads::<M>(
                                &per_elem[e].1,
                                &per_elem[e].2,
                                &gp_t,
                                &sigma_th,
                            )?;
                            for a in 0..24 {
                                fext[per_elem[e].0[a]] += f_th_e[a];
                            }
                        }
                    }
                }
            }

            if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
                for bf in &ls.body_forces {
                    if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                        continue;
                    }
                    validate_body_force(bf.force_per_vol)?;
                    for (dofs, g8, _) in &per_elem {
                        let fe = hex8_element_body_forces(g8, bf.force_per_vol);
                        for a in 0..24 {
                            fext[dofs[a]] += fe[a];
                        }
                    }
                }
            }

            return Ok(BlockEvalOutput {
                is_symmetric: block_is_sym,
                recovery: None,
                trial_state: None,
            });
        }

        // General variationally consistent element condensation path (handles both linear
        // elastic recovery in 1 solve and nonlinear SOL 106 elastoplasticity via local Newton).
        struct ElemEnhancedOut {
            dofs: [usize; 24],
            gauss: [Hex8GeometryAtPoint; 8],
            strains: [EngineeringStrain; 8],
            stresses: [Stress; 8],
            f_int_e: [f64; 24],
            ke: Option<([[f64; 24]; 24], bool)>,
            trial_elem_state: Option<Vec<f64>>,
        }

        let need_ke = builder.is_some();
        let init_stress_map = if case.has_initial_stresses() {
            Some(case.initial_stresses())
        } else {
            None
        };
        let eval_elem = |e: usize| -> KernelResult<ElemEnhancedOut> {
            let elem_sig0 = init_stress_map
                .as_ref()
                .and_then(|m| m.get(&block.elem_ids[e]))
                .copied();
            let nodes = block.nodes_of(e);
            let dofs = solid3d_elem_dofs::<8, 24>(dof_layout, nodes)?;
            let coords = node_coords_3d::<8>(&case.mesh, nodes);
            let gauss = hex8_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let ba = build_ba(&coords, &gauss, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let u_e = gather_dofs::<24>(u, &dofs);

            // Slice element's committed state (SoA layout: [var0_gp0..7, var1_gp0..7, ...]).
            let committed_elem: Option<Vec<f64>> = committed_block.and_then(|cb| {
                if num_vars == 0 {
                    None
                } else {
                    let mut buf = vec![0.0; num_vars * 8];
                    for v in 0..num_vars {
                        let src_off = v * num_gp + 8 * e;
                        buf[v * 8..v * 8 + 8].copy_from_slice(&cb.data[src_off..src_off + 8]);
                    }
                    Some(buf)
                }
            });

            let mut alpha = [0.0; M];
            let mut strains_8 = [EngineeringStrain::ZERO; 8];
            let mut stresses_8 = [Stress::ZERO; 8];
            let mut tangents_8 = [[0.0; 36]; 8];
            let mut trial_elem_buf = committed_block.map(|_| vec![0.0; num_vars * 8]);

            let mut g0_inf = 0.0_f64;
            let mut converged = false;
            const MAX_LOCAL_ITERS: usize = 20;

            let mat_spec = case.materials.get(&mat_id);
            let alpha_voigt = mat_spec.map(|m| m.thermal_expansion_voigt()).unwrap_or([0.0; 6]);
            let mat_tref = mat_spec.map(|m| m.tref()).unwrap_or(0.0);
            let has_alpha = alpha_voigt.iter().any(|&v| v != 0.0);
            let cordm_frame = resolve_block_material_frame(case, block)?;
            let mut gp_dt = [0.0; 8];
            if let Some(tctx) = thermal_ctx {
                if has_alpha {
                    let mut node_dt = [0.0; 8];
                    for a in 0..8 {
                        if let Some(t_load) = tctx.load_set.node_temp(nodes[a]) {
                            let t_ref = tctx
                                .init_set
                                .and_then(|is| is.node_temp(nodes[a]))
                                .unwrap_or(mat_tref);
                            node_dt[a] = t_load - t_ref;
                        }
                    }
                    for gp in 0..8 {
                        let [xi, eta, zeta] = HEX8_GAUSS_POINTS[gp];
                        let sh = hex8_shape(xi, eta, zeta);
                        let mut dt = 0.0;
                        for a in 0..8 {
                            dt += sh.n[a] * node_dt[a];
                        }
                        gp_dt[gp] = dt;
                    }
                }
            }
            let gp_bases: Option<[[[f64; 3]; 3]; 8]> = cordm_frame.map(|frame| {
                let mut bs = [[[0.0; 3]; 3]; 8];
                for gp in 0..8 {
                    bs[gp] = frame.basis_at(gauss[gp].coords);
                }
                bs
            });

            for iter in 0..MAX_LOCAL_ITERS {
                let mut eval_strains_8 = [EngineeringStrain::ZERO; 8];
                for gp in 0..8 {
                    strains_8[gp] = hex8_enhanced_strain_at(&gauss[gp].b, &ba[gp], &u_e, &alpha);
                    let mut e_loc = if let Some(ref bs) = gp_bases {
                        rotate_strain_3d_global_to_local(strains_8[gp], &bs[gp])
                    } else {
                        strains_8[gp]
                    };
                    if has_alpha && gp_dt[gp] != 0.0 {
                        for k in 0..6 {
                            e_loc.0[k] -= alpha_voigt[k] * gp_dt[gp];
                        }
                    }
                    eval_strains_8[gp] = e_loc;
                }

                if let Some(ref mut tb) = trial_elem_buf {
                    tb.fill(0.0);
                }
                let input = ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &eval_strains_8,
                    committed_state: committed_elem.as_deref(),
                };
                let mut output = ConstitutiveBatchOutput {
                    stresses: &mut stresses_8,
                    tangents: Some(&mut tangents_8),
                    trial_state: if num_vars == 0 {
                        None
                    } else {
                        trial_elem_buf.as_deref_mut()
                    },
                };
                model.evaluate_batch(&input, &mut output).map_err(|mut err| {
                    err = err.with_context_usize("elem_id", block.elem_ids[e].0);
                    if let Some(ext_id) = external_elem_ids[e] {
                        err = err.with_context_i64("external_elem_id", ext_id);
                    }
                    err
                })?;

                if let Some(ref bs) = gp_bases {
                    for gp in 0..8 {
                        stresses_8[gp] = rotate_stress_3d_local_to_global(stresses_8[gp], &bs[gp]);
                        tangents_8[gp] = rotate_stiffness_3d(&tangents_8[gp], &bs[gp]);
                    }
                }
                if let Some(sig0) = elem_sig0 {
                    for s in &mut stresses_8 {
                        for k in 0..6 {
                            s.0[k] += sig0.0[k];
                        }
                    }
                }

                if stresses_8
                    .iter()
                    .any(|s| s.0.iter().any(|v| !v.is_finite()))
                {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::NonFiniteValue,
                        format!(
                            "Constitutive model '{}' returned non-finite stress in enhanced Hex8 elem {:?}",
                            model.id(),
                            block.elem_ids[e]
                        ),
                    ));
                }

                let (g, kaa) = hex8_enhanced_residual_and_kaa(&gauss, &ba, &stresses_8, &tangents_8);
                let g_inf = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                let f_u_tmp = hex8_element_internal_forces(&gauss, &stresses_8);
                let f_u_inf = f_u_tmp.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                let mut d_eps_scale = 0.0_f64;
                for gp in 0..8 {
                    let mut d_inf = 0.0_f64;
                    for r in 0..6 {
                        let mut rs = 0.0_f64;
                        for c in 0..6 {
                            rs += tangents_8[gp][r * 6 + c].abs();
                        }
                        d_inf = d_inf.max(rs);
                    }
                    let mut e_inf = 0.0_f64;
                    for k in 0..6 {
                        e_inf = e_inf.max(strains_8[gp].0[k].abs());
                        if has_alpha && gp_dt[gp] != 0.0 {
                            e_inf = e_inf.max((alpha_voigt[k] * gp_dt[gp]).abs());
                        }
                    }
                    d_eps_scale = d_eps_scale.max(d_inf * e_inf * gauss[gp].det_j.abs());
                }

                if iter == 0 {
                    g0_inf = g_inf;
                    let init_scale = f_u_inf.max(d_eps_scale);
                    if g_inf == 0.0 || (init_scale > 0.0 && g_inf <= 1e-12 * init_scale) {
                        converged = true;
                        break;
                    }
                } else {
                    let scale = g0_inf.max(f_u_inf).max(d_eps_scale).max(1e-30);
                    if g_inf <= 1e-12 * scale {
                        converged = true;
                        break;
                    }
                }

                let mut neg_g = [0.0; M];
                for m in 0..M {
                    neg_g[m] = -g[m];
                }
                let da = solve_dense_linear_system(&kaa, &neg_g)?;
                let mut da_inf = 0.0_f64;
                let mut alpha_inf = 0.0_f64;
                for m in 0..M {
                    alpha[m] += da[m];
                    da_inf = da_inf.max(da[m].abs());
                    alpha_inf = alpha_inf.max(alpha[m].abs());
                }
                if iter > 0
                    && da_inf <= 1e-13 * alpha_inf.max(1.0)
                    && g_inf <= 1e-10 * g0_inf.max(f_u_inf).max(d_eps_scale).max(1e-30)
                {
                    converged = true;
                    break;
                }
            }

            if !converged {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "Enhanced Hex8 internal-mode condensation failed to converge in {MAX_LOCAL_ITERS} iterations for elem {:?}",
                        block.elem_ids[e]
                    ),
                ));
            }

            let f_int_e = hex8_element_internal_forces(&gauss, &stresses_8);
            let ke = if need_ke {
                Some(hex8_condensed_stiffness::<M>(
                    &gauss,
                    &ba,
                    &tangents_8,
                    require_sym,
                )?)
            } else {
                None
            };

            Ok(ElemEnhancedOut {
                dofs,
                gauss,
                strains: strains_8,
                stresses: stresses_8,
                f_int_e,
                ke,
                trial_elem_state: trial_elem_buf,
            })
        };

        let per_elem = if self.config.deterministic {
            (0..num_elems).map(eval_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(eval_elem)
                .collect::<KernelResult<Vec<_>>>()?
        };

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            for elem_out in &per_elem {
                let (ke, sym) = elem_out.ke.as_ref().expect("condensed stiffness built");
                block_is_sym &= *sym;
                b.add_element_matrix(&elem_out.dofs, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            for elem_out in &per_elem {
                for a in 0..24 {
                    fi[elem_out.dofs[a]] += elem_out.f_int_e[a];
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                for elem_out in &per_elem {
                    let fe = hex8_element_body_forces(&elem_out.gauss, bf.force_per_vol);
                    for a in 0..24 {
                        fext[elem_out.dofs[a]] += fe[a];
                    }
                }
            }
        }

        let trial_state = committed_block.map(|_| {
            let mut data = vec![0.0; num_vars * num_gp];
            if num_vars > 0 {
                for (e, elem_out) in per_elem.iter().enumerate() {
                    let eb = elem_out
                        .trial_elem_state
                        .as_ref()
                        .expect("element trial state");
                    for v in 0..num_vars {
                        let dst_off = v * num_gp + 8 * e;
                        data[dst_off..dst_off + 8].copy_from_slice(&eb[v * 8..v * 8 + 8]);
                    }
                }
            }
            BlockMaterialState {
                block_index,
                num_gp,
                num_vars,
                data,
            }
        });

        let recovery = want_recovery.then(|| {
            let mut gauss_coords = Vec::with_capacity(num_gp);
            let mut strains = Vec::with_capacity(num_gp);
            let mut stresses = Vec::with_capacity(num_gp);
            for elem_out in &per_elem {
                for gp in 0..8 {
                    gauss_coords.push(elem_out.gauss[gp].coords);
                    strains.push(elem_out.strains[gp]);
                    stresses.push(elem_out.stresses[gp]);
                }
            }
            BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 8,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids: external_elem_ids.to_vec(),
                gauss_coords,
                strains,
                stresses,
            }
        });

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery,
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_hex20_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Hex20)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 27, external_elem_ids, model));
        }

        let map_elem = |e: usize| -> KernelResult<(
            [usize; 60],
            Vec<Hex20GeometryAtPoint>,
            Vec<EngineeringStrain>,
        )> {
            let nodes = block.nodes_of(e);
            let dofs = solid3d_elem_dofs::<20, 60>(dof_layout, nodes)?;
            let coords = node_coords_3d::<20>(&case.mesh, nodes);
            let gauss =
                hex20_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let u_e = gather_dofs::<60>(u, &dofs);
            let strains: Vec<EngineeringStrain> = gauss
                .iter()
                .map(|g| hex20_strain_at(&g.b, &u_e))
                .collect();
            Ok((dofs, gauss, strains))
        };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_elem).collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems * 27);
        let mut strains = Vec::with_capacity(num_elems * 27);
        for (_, g27, e27) in &per_elem {
            for gp in 0..27 {
                gauss_coords.push(g27[gp].coords);
                strains.push(e27[gp]);
            }
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            AnalysisMode::Solid3D,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            let build_ke = |e: usize| -> KernelResult<([[f64; 60]; 60], bool)> {
                hex20_element_stiffness(
                    &per_elem[e].1,
                    &tangents_ref[27 * e..27 * e + 27],
                    require_sym,
                )
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect::<KernelResult<Vec<_>>>()?
            };
            for (e, (ke, sym)) in kes.iter().enumerate() {
                block_is_sym &= *sym;
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            let elem_fi: Vec<[f64; 60]> = if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        hex20_element_internal_forces(
                            &per_elem[e].1,
                            &stresses[27 * e..27 * e + 27],
                        )
                    })
                    .collect()
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        hex20_element_internal_forces(
                            &per_elem[e].1,
                            &stresses[27 * e..27 * e + 27],
                        )
                    })
                    .collect()
            };
            for (e, fe) in elem_fi.iter().enumerate() {
                for a in 0..60 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let fe = hex20_element_internal_forces(
                        &per_elem[e].1,
                        &stresses[27 * e..27 * e + 27],
                    );
                    for a in 0..60 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                for (dofs, g27, _) in &per_elem {
                    let fe = hex20_element_body_forces(g27, bf.force_per_vol);
                    for a in 0..60 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 27,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_wedge6_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Wedge6)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(
                block_index,
                block,
                mat_id,
                6,
                external_elem_ids,
                model,
            ));
        }

        match block.solid3d_formulation {
            Solid3DFormulation::IncompatibleBubble => {
                return self.eval_wedge6_enhanced_block::<WEDGE6_BUBBLE_MODES>(
                    case,
                    block_index,
                    block,
                    mat_id,
                    model,
                    &external_elem_ids,
                    dof_layout,
                    u,
                    committed_block,
                    require_sym,
                    builder,
                    f_int,
                    load_set,
                    thermal_ctx,
                    f_ext,
                    want_recovery,
                    wedge6_bubble_ba,
                );
            }
            Solid3DFormulation::Eas21 => {
                return self.eval_wedge6_enhanced_block::<WEDGE6_EAS9_MODES>(
                    case,
                    block_index,
                    block,
                    mat_id,
                    model,
                    &external_elem_ids,
                    dof_layout,
                    u,
                    committed_block,
                    require_sym,
                    builder,
                    f_int,
                    load_set,
                    thermal_ctx,
                    f_ext,
                    want_recovery,
                    wedge6_eas9_ba,
                );
            }
            Solid3DFormulation::Standard | Solid3DFormulation::SelectiveBBar => {}
        }

        let map_elem =
            |e: usize| -> KernelResult<([usize; 18], [Wedge6GeometryAtPoint; 6], [EngineeringStrain; 6])> {
                let nodes = block.nodes_of(e);
                let dofs = solid3d_elem_dofs::<6, 18>(dof_layout, nodes)?;
                let coords = node_coords_3d::<6>(&case.mesh, nodes);
                let gauss =
                    wedge6_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
                let u_e = gather_dofs::<18>(u, &dofs);
                let mut strains = [EngineeringStrain::ZERO; 6];
                for gp in 0..6 {
                    strains[gp] = wedge6_strain_at(&gauss[gp].b, &u_e);
                }
                Ok((dofs, gauss, strains))
            };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(map_elem)
                .collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems * 6);
        let mut strains = Vec::with_capacity(num_elems * 6);
        for (_, g6, e6) in &per_elem {
            for gp in 0..6 {
                gauss_coords.push(g6[gp].coords);
                strains.push(e6[gp]);
            }
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            AnalysisMode::Solid3D,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            let build_ke = |e: usize| -> KernelResult<([[f64; 18]; 18], bool)> {
                let gp_t: [[f64; 36]; 6] = tangents_ref[6 * e..6 * e + 6]
                    .try_into()
                    .expect("6 tangents");
                wedge6_element_stiffness(&per_elem[e].1, &gp_t, require_sym)
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(build_ke)
                    .collect::<KernelResult<Vec<_>>>()?
            };
            for (e, (ke, sym)) in kes.iter().enumerate() {
                block_is_sym &= *sym;
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            let elem_fi: Vec<[f64; 18]> = if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let s6: [Stress; 6] =
                            stresses[6 * e..6 * e + 6].try_into().expect("6 stresses");
                        wedge6_element_internal_forces(&per_elem[e].1, &s6)
                    })
                    .collect()
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let s6: [Stress; 6] =
                            stresses[6 * e..6 * e + 6].try_into().expect("6 stresses");
                        wedge6_element_internal_forces(&per_elem[e].1, &s6)
                    })
                    .collect()
            };
            for (e, fe) in elem_fi.iter().enumerate() {
                for a in 0..18 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let s6: [Stress; 6] =
                        stresses[6 * e..6 * e + 6].try_into().expect("6 stresses");
                    let fe = wedge6_element_internal_forces(&per_elem[e].1, &s6);
                    for a in 0..18 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                for (dofs, g6, _) in &per_elem {
                    let fe = wedge6_element_body_forces(g6, bf.force_per_vol);
                    for a in 0..18 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 6,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_wedge6_enhanced_block<const M: usize>(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        mat_id: MaterialId,
        model: &dyn ConstitutiveModel,
        external_elem_ids: &[Option<i64>],
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
        build_ba: fn(
            &[[f64; 3]; 6],
            &[Wedge6GeometryAtPoint; 6],
            Option<ElemId>,
            Option<i64>,
        ) -> KernelResult<[[[f64; M]; 6]; 6]>,
    ) -> KernelResult<BlockEvalOutput> {
        let num_elems = block.num_elems();
        let num_gp = num_elems * 6;
        let num_vars = model.state_layout().num_vars();

        if let Some(cb) = committed_block {
            if cb.num_gp != num_gp || cb.num_vars != num_vars || cb.data.len() != num_vars * num_gp
            {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "Block {block_index} committed_state mismatch: got ({} gp, {} vars, len {}), expected ({} gp, {} vars, len {})",
                        cb.num_gp,
                        cb.num_vars,
                        cb.data.len(),
                        num_gp,
                        num_vars,
                        num_vars * num_gp
                    ),
                ));
            }
        }

        let is_zero_u = f_int.is_none()
            && !want_recovery
            && committed_block.is_none()
            && u.iter().all(|&v| v == 0.0);

        if is_zero_u {
            let map_geom = |e: usize| -> KernelResult<(
                [usize; 18],
                [Wedge6GeometryAtPoint; 6],
                [[[f64; M]; 6]; 6],
            )> {
                let nodes = block.nodes_of(e);
                let dofs = solid3d_elem_dofs::<6, 18>(dof_layout, nodes)?;
                let coords = node_coords_3d::<6>(&case.mesh, nodes);
                let gauss =
                    wedge6_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
                let ba = build_ba(&coords, &gauss, Some(block.elem_ids[e]), external_elem_ids[e])?;
                Ok((dofs, gauss, ba))
            };
            let per_elem = if self.config.deterministic {
                (0..num_elems).map(map_geom).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(map_geom)
                    .collect::<KernelResult<Vec<_>>>()?
            };

            let mut gauss_coords = Vec::with_capacity(num_gp);
            for (_, g6, _) in &per_elem {
                for gp in 0..6 {
                    gauss_coords.push(g6[gp].coords);
                }
            }
            let zero_strains = vec![EngineeringStrain::ZERO; num_gp];
            let (stresses, tangents, _) = eval_constitutive_block(
                case,
                mat_id,
                model,
                AnalysisMode::Solid3D,
                &gauss_coords,
                &zero_strains,
                None,
                block_index,
                block,
                external_elem_ids,
                thermal_ctx,
                true,
            )?;
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");

            let mut block_is_sym = true;
            if let Some(b) = builder.as_deref_mut() {
                let build_ke = |e: usize| -> KernelResult<([[f64; 18]; 18], bool)> {
                    let gp_t: [[f64; 36]; 6] = tangents_ref[6 * e..6 * e + 6]
                        .try_into()
                        .expect("6 tangents");
                    wedge6_condensed_stiffness::<M>(
                        &per_elem[e].1,
                        &per_elem[e].2,
                        &gp_t,
                        require_sym,
                    )
                };
                let kes = if self.config.deterministic {
                    (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
                } else {
                    (0..num_elems)
                        .into_par_iter()
                        .map(build_ke)
                        .collect::<KernelResult<Vec<_>>>()?
                };
                for (e, (ke, sym)) in kes.iter().enumerate() {
                    block_is_sym &= *sym;
                    b.add_element_matrix(&per_elem[e].0, ke);
                }
            }

            if thermal_ctx.is_some() || case.has_initial_stresses() {
                if let Some(fext) = f_ext.as_deref_mut() {
                    for e in 0..num_elems {
                        let gp_t: [[f64; 36]; 6] = tangents_ref[6 * e..6 * e + 6]
                            .try_into()
                            .expect("6 tangents");
                        let mut sigma_th = [Stress::ZERO; 6];
                        for gp in 0..6 {
                            let s = stresses[6 * e + gp].0;
                            sigma_th[gp] = Stress([-s[0], -s[1], -s[2], -s[3], -s[4], -s[5]]);
                        }
                        if sigma_th.iter().any(|s| s.0.iter().any(|&v| v != 0.0)) {
                            let f_th_e = wedge6_condensed_thermal_loads::<M>(
                                &per_elem[e].1,
                                &per_elem[e].2,
                                &gp_t,
                                &sigma_th,
                            )?;
                            for a in 0..18 {
                                fext[per_elem[e].0[a]] += f_th_e[a];
                            }
                        }
                    }
                }
            }

            if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
                for bf in &ls.body_forces {
                    if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                        continue;
                    }
                    validate_body_force(bf.force_per_vol)?;
                    for (dofs, g6, _) in &per_elem {
                        let fe = wedge6_element_body_forces(g6, bf.force_per_vol);
                        for a in 0..18 {
                            fext[dofs[a]] += fe[a];
                        }
                    }
                }
            }

            return Ok(BlockEvalOutput {
                is_symmetric: block_is_sym,
                recovery: None,
                trial_state: None,
            });
        }

        struct WedgeEnhancedOut {
            dofs: [usize; 18],
            gauss: [Wedge6GeometryAtPoint; 6],
            strains: [EngineeringStrain; 6],
            stresses: [Stress; 6],
            f_int_e: [f64; 18],
            ke: Option<([[f64; 18]; 18], bool)>,
            trial_elem_state: Option<Vec<f64>>,
        }

        let need_ke = builder.is_some();
        let init_stress_map = if case.has_initial_stresses() {
            Some(case.initial_stresses())
        } else {
            None
        };
        let eval_elem = |e: usize| -> KernelResult<WedgeEnhancedOut> {
            let elem_sig0 = init_stress_map
                .as_ref()
                .and_then(|m| m.get(&block.elem_ids[e]))
                .copied();
            let nodes = block.nodes_of(e);
            let dofs = solid3d_elem_dofs::<6, 18>(dof_layout, nodes)?;
            let coords = node_coords_3d::<6>(&case.mesh, nodes);
            let gauss =
                wedge6_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let ba = build_ba(&coords, &gauss, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let u_e = gather_dofs::<18>(u, &dofs);

            let committed_elem: Option<Vec<f64>> = committed_block.and_then(|cb| {
                if num_vars == 0 {
                    None
                } else {
                    let mut buf = vec![0.0; num_vars * 6];
                    for v in 0..num_vars {
                        let src_off = v * num_gp + 6 * e;
                        buf[v * 6..v * 6 + 6].copy_from_slice(&cb.data[src_off..src_off + 6]);
                    }
                    Some(buf)
                }
            });

            let mut alpha = [0.0; M];
            let mut strains_6 = [EngineeringStrain::ZERO; 6];
            let mut stresses_6 = [Stress::ZERO; 6];
            let mut tangents_6 = [[0.0; 36]; 6];
            let mut trial_elem_buf = committed_block.map(|_| vec![0.0; num_vars * 6]);

            let mut g0_inf = 0.0_f64;
            let mut converged = false;
            const MAX_LOCAL_ITERS: usize = 20;

            let mat_spec = case.materials.get(&mat_id);
            let alpha_voigt = mat_spec
                .map(|m| m.thermal_expansion_voigt())
                .unwrap_or([0.0; 6]);
            let mat_tref = mat_spec.map(|m| m.tref()).unwrap_or(0.0);
            let has_alpha = alpha_voigt.iter().any(|&v| v != 0.0);
            let cordm_frame = resolve_block_material_frame(case, block)?;
            let mut gp_dt = [0.0; 6];
            if let Some(tctx) = thermal_ctx {
                if has_alpha {
                    let mut node_dt = [0.0; 6];
                    for a in 0..6 {
                        if let Some(t_load) = tctx.load_set.node_temp(nodes[a]) {
                            let t_ref = tctx
                                .init_set
                                .and_then(|is| is.node_temp(nodes[a]))
                                .unwrap_or(mat_tref);
                            node_dt[a] = t_load - t_ref;
                        }
                    }
                    for gp in 0..6 {
                        let [r, s, zeta] = WEDGE6_GAUSS_POINTS[gp];
                        let sh = wedge6_shape(r, s, zeta);
                        let mut dt = 0.0;
                        for a in 0..6 {
                            dt += sh.n[a] * node_dt[a];
                        }
                        gp_dt[gp] = dt;
                    }
                }
            }
            let gp_bases: Option<[[[f64; 3]; 3]; 6]> = cordm_frame.map(|frame| {
                let mut bs = [[[0.0; 3]; 3]; 6];
                for gp in 0..6 {
                    bs[gp] = frame.basis_at(gauss[gp].coords);
                }
                bs
            });

            for iter in 0..MAX_LOCAL_ITERS {
                let mut eval_strains_6 = [EngineeringStrain::ZERO; 6];
                for gp in 0..6 {
                    strains_6[gp] =
                        wedge6_enhanced_strain_at(&gauss[gp].b, &ba[gp], &u_e, &alpha);
                    let mut e_loc = if let Some(ref bs) = gp_bases {
                        rotate_strain_3d_global_to_local(strains_6[gp], &bs[gp])
                    } else {
                        strains_6[gp]
                    };
                    if has_alpha && gp_dt[gp] != 0.0 {
                        for k in 0..6 {
                            e_loc.0[k] -= alpha_voigt[k] * gp_dt[gp];
                        }
                    }
                    eval_strains_6[gp] = e_loc;
                }

                if let Some(ref mut tb) = trial_elem_buf {
                    tb.fill(0.0);
                }
                let input = ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &eval_strains_6,
                    committed_state: committed_elem.as_deref(),
                };
                let mut output = ConstitutiveBatchOutput {
                    stresses: &mut stresses_6,
                    tangents: Some(&mut tangents_6),
                    trial_state: if num_vars == 0 {
                        None
                    } else {
                        trial_elem_buf.as_deref_mut()
                    },
                };
                model.evaluate_batch(&input, &mut output).map_err(|mut err| {
                    err = err.with_context_usize("elem_id", block.elem_ids[e].0);
                    if let Some(ext_id) = external_elem_ids[e] {
                        err = err.with_context_i64("external_elem_id", ext_id);
                    }
                    err
                })?;

                if let Some(ref bs) = gp_bases {
                    for gp in 0..6 {
                        stresses_6[gp] = rotate_stress_3d_local_to_global(stresses_6[gp], &bs[gp]);
                        tangents_6[gp] = rotate_stiffness_3d(&tangents_6[gp], &bs[gp]);
                    }
                }
                if let Some(sig0) = elem_sig0 {
                    for s in &mut stresses_6 {
                        for k in 0..6 {
                            s.0[k] += sig0.0[k];
                        }
                    }
                }

                if stresses_6
                    .iter()
                    .any(|s| s.0.iter().any(|v| !v.is_finite()))
                {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::NonFiniteValue,
                        format!(
                            "Constitutive model '{}' returned non-finite stress in enhanced Wedge6 elem {:?}",
                            model.id(),
                            block.elem_ids[e]
                        ),
                    ));
                }

                let (g, kaa) =
                    wedge6_enhanced_residual_and_kaa(&gauss, &ba, &stresses_6, &tangents_6);
                let g_inf = g.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                let f_u_tmp = wedge6_element_internal_forces(&gauss, &stresses_6);
                let f_u_inf = f_u_tmp.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                let mut d_eps_scale = 0.0_f64;
                for gp in 0..6 {
                    let mut d_inf = 0.0_f64;
                    for r in 0..6 {
                        let mut rs = 0.0_f64;
                        for c in 0..6 {
                            rs += tangents_6[gp][r * 6 + c].abs();
                        }
                        d_inf = d_inf.max(rs);
                    }
                    let mut e_inf = 0.0_f64;
                    for k in 0..6 {
                        e_inf = e_inf.max(strains_6[gp].0[k].abs());
                        if has_alpha && gp_dt[gp] != 0.0 {
                            e_inf = e_inf.max((alpha_voigt[k] * gp_dt[gp]).abs());
                        }
                    }
                    d_eps_scale = d_eps_scale.max(d_inf * e_inf * gauss[gp].det_j.abs());
                }

                if iter == 0 {
                    g0_inf = g_inf;
                    let init_scale = f_u_inf.max(d_eps_scale);
                    if g_inf == 0.0 || (init_scale > 0.0 && g_inf <= 1e-12 * init_scale) {
                        converged = true;
                        break;
                    }
                } else {
                    let scale = g0_inf.max(f_u_inf).max(d_eps_scale).max(1e-30);
                    if g_inf <= 1e-12 * scale {
                        converged = true;
                        break;
                    }
                }

                let mut neg_g = [0.0; M];
                for m in 0..M {
                    neg_g[m] = -g[m];
                }
                let da = solve_dense_linear_system(&kaa, &neg_g)?;
                let mut da_inf = 0.0_f64;
                let mut alpha_inf = 0.0_f64;
                for m in 0..M {
                    alpha[m] += da[m];
                    da_inf = da_inf.max(da[m].abs());
                    alpha_inf = alpha_inf.max(alpha[m].abs());
                }
                if iter > 0
                    && da_inf <= 1e-13 * alpha_inf.max(1.0)
                    && g_inf <= 1e-10 * g0_inf.max(f_u_inf).max(d_eps_scale).max(1e-30)
                {
                    converged = true;
                    break;
                }
            }

            if !converged {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "Enhanced Wedge6 internal-mode condensation failed to converge in {MAX_LOCAL_ITERS} iterations for elem {:?}",
                        block.elem_ids[e]
                    ),
                ));
            }

            let f_int_e = wedge6_element_internal_forces(&gauss, &stresses_6);
            let ke = if need_ke {
                Some(wedge6_condensed_stiffness::<M>(
                    &gauss,
                    &ba,
                    &tangents_6,
                    require_sym,
                )?)
            } else {
                None
            };

            Ok(WedgeEnhancedOut {
                dofs,
                gauss,
                strains: strains_6,
                stresses: stresses_6,
                f_int_e,
                ke,
                trial_elem_state: trial_elem_buf,
            })
        };

        let elem_outs = if self.config.deterministic {
            (0..num_elems)
                .map(eval_elem)
                .collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(eval_elem)
                .collect::<KernelResult<Vec<_>>>()?
        };

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            for out in &elem_outs {
                if let Some((ref ke, sym)) = out.ke {
                    block_is_sym &= sym;
                    b.add_element_matrix(&out.dofs, ke);
                }
            }
        }
        if let Some(fi) = f_int.as_deref_mut() {
            for out in &elem_outs {
                for a in 0..18 {
                    fi[out.dofs[a]] += out.f_int_e[a];
                }
            }
        }
        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                for out in &elem_outs {
                    let fe = wedge6_element_body_forces(&out.gauss, bf.force_per_vol);
                    for a in 0..18 {
                        fext[out.dofs[a]] += fe[a];
                    }
                }
            }
        }

        let trial_state = committed_block.map(|_| {
            let mut data = vec![0.0; num_vars * num_gp];
            if num_vars > 0 {
                for (e, out) in elem_outs.iter().enumerate() {
                    if let Some(ref buf) = out.trial_elem_state {
                        for v in 0..num_vars {
                            let dst_off = v * num_gp + 6 * e;
                            data[dst_off..dst_off + 6].copy_from_slice(&buf[v * 6..v * 6 + 6]);
                        }
                    }
                }
            }
            BlockMaterialState {
                block_index,
                num_gp,
                num_vars,
                data,
            }
        });

        let recovery = want_recovery.then(|| {
            let mut gauss_coords = Vec::with_capacity(num_gp);
            let mut strains = Vec::with_capacity(num_gp);
            let mut stresses = Vec::with_capacity(num_gp);
            for out in &elem_outs {
                for gp in 0..6 {
                    gauss_coords.push(out.gauss[gp].coords);
                    strains.push(out.strains[gp]);
                    stresses.push(out.stresses[gp]);
                }
            }
            BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 6,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids: external_elem_ids.to_vec(),
                gauss_coords,
                strains,
                stresses,
            }
        });

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery,
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_wedge15_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Wedge15)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(
                block_index,
                block,
                mat_id,
                21,
                external_elem_ids,
                model,
            ));
        }

        let map_elem = |e: usize| -> KernelResult<(
            [usize; 45],
            [Wedge15GeometryAtPoint; 21],
            [EngineeringStrain; 21],
        )> {
            let nodes = block.nodes_of(e);
            let dofs = solid3d_elem_dofs::<15, 45>(dof_layout, nodes)?;
            let coords = node_coords_3d::<15>(&case.mesh, nodes);
            let gauss =
                wedge15_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let u_e = gather_dofs::<45>(u, &dofs);
            let mut strains = [EngineeringStrain::ZERO; 21];
            for gp in 0..21 {
                strains[gp] = wedge15_strain_at(&gauss[gp].b, &u_e);
            }
            Ok((dofs, gauss, strains))
        };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(map_elem)
                .collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems * 21);
        let mut strains = Vec::with_capacity(num_elems * 21);
        for (_, g21, e21) in &per_elem {
            for gp in 0..21 {
                gauss_coords.push(g21[gp].coords);
                strains.push(e21[gp]);
            }
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            AnalysisMode::Solid3D,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            let build_ke = |e: usize| -> KernelResult<([[f64; 45]; 45], bool)> {
                let gp_t: [[f64; 36]; 21] = tangents_ref[21 * e..21 * e + 21]
                    .try_into()
                    .expect("21 tangents");
                wedge15_element_stiffness(&per_elem[e].1, &gp_t, require_sym)
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(build_ke)
                    .collect::<KernelResult<Vec<_>>>()?
            };
            for (e, (ke, sym)) in kes.iter().enumerate() {
                block_is_sym &= *sym;
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            let elem_fi: Vec<[f64; 45]> = if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let s21: [Stress; 21] =
                            stresses[21 * e..21 * e + 21].try_into().expect("21 stresses");
                        wedge15_element_internal_forces(&per_elem[e].1, &s21)
                    })
                    .collect()
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let s21: [Stress; 21] =
                            stresses[21 * e..21 * e + 21].try_into().expect("21 stresses");
                        wedge15_element_internal_forces(&per_elem[e].1, &s21)
                    })
                    .collect()
            };
            for (e, fe) in elem_fi.iter().enumerate() {
                for a in 0..45 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let s21: [Stress; 21] =
                        stresses[21 * e..21 * e + 21].try_into().expect("21 stresses");
                    let fe = wedge15_element_internal_forces(&per_elem[e].1, &s21);
                    for a in 0..45 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                for (dofs, g21, _) in &per_elem {
                    let fe = wedge15_element_body_forces(g21, bf.force_per_vol);
                    for a in 0..45 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 21,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_pyramid5_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        require_sym: bool,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Pyramid5)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(
                block_index,
                block,
                mat_id,
                8,
                external_elem_ids,
                model,
            ));
        }

        let map_elem =
            |e: usize| -> KernelResult<([usize; 15], [Pyramid5GeometryAtPoint; 8], [EngineeringStrain; 8])> {
                let nodes = block.nodes_of(e);
                let dofs = solid3d_elem_dofs::<5, 15>(dof_layout, nodes)?;
                let coords = node_coords_3d::<5>(&case.mesh, nodes);
                let gauss =
                    pyramid5_gauss_points(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
                let u_e = gather_dofs::<15>(u, &dofs);
                let mut strains = [EngineeringStrain::ZERO; 8];
                for gp in 0..8 {
                    strains[gp] = pyramid5_strain_at(&gauss[gp].b, &u_e);
                }
                Ok((dofs, gauss, strains))
            };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_elem).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(map_elem)
                .collect::<KernelResult<Vec<_>>>()?
        };

        let mut gauss_coords = Vec::with_capacity(num_elems * 8);
        let mut strains = Vec::with_capacity(num_elems * 8);
        for (_, g8, e8) in &per_elem {
            for gp in 0..8 {
                gauss_coords.push(g8[gp].coords);
                strains.push(e8[gp]);
            }
        }

        let need_tangent = builder.is_some();
        let (stresses, tangents, trial_state) = eval_constitutive_block(
            case,
            mat_id,
            model,
            AnalysisMode::Solid3D,
            &gauss_coords,
            &strains,
            committed_block,
            block_index,
            block,
            &external_elem_ids,
            thermal_ctx,
            need_tangent,
        )?;

        let mut block_is_sym = true;
        if let Some(b) = builder.as_deref_mut() {
            let tangents_ref = tangents.as_ref().expect("tangents evaluated");
            let build_ke = |e: usize| -> KernelResult<([[f64; 15]; 15], bool)> {
                let gp_t: [[f64; 36]; 8] = tangents_ref[8 * e..8 * e + 8]
                    .try_into()
                    .expect("8 tangents");
                pyramid5_element_stiffness(&per_elem[e].1, &gp_t, require_sym)
            };
            let kes = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(build_ke)
                    .collect::<KernelResult<Vec<_>>>()?
            };
            for (e, (ke, sym)) in kes.iter().enumerate() {
                block_is_sym &= *sym;
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        if let Some(fi) = f_int.as_deref_mut() {
            let elem_fi: Vec<[f64; 15]> = if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let s8: [Stress; 8] =
                            stresses[8 * e..8 * e + 8].try_into().expect("8 stresses");
                        pyramid5_element_internal_forces(&per_elem[e].1, &s8)
                    })
                    .collect()
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let s8: [Stress; 8] =
                            stresses[8 * e..8 * e + 8].try_into().expect("8 stresses");
                        pyramid5_element_internal_forces(&per_elem[e].1, &s8)
                    })
                    .collect()
            };
            for (e, fe) in elem_fi.iter().enumerate() {
                for a in 0..15 {
                    fi[per_elem[e].0[a]] += fe[a];
                }
            }
        }

        if thermal_ctx.is_some() || case.has_initial_stresses() {
            if let Some(fext) = f_ext.as_deref_mut() {
                for e in 0..num_elems {
                    let s8: [Stress; 8] =
                        stresses[8 * e..8 * e + 8].try_into().expect("8 stresses");
                    let fe = pyramid5_element_internal_forces(&per_elem[e].1, &s8);
                    for a in 0..15 {
                        fext[per_elem[e].0[a]] -= fe[a];
                    }
                }
            }
        }

        if let (Some(ls), Some(fext)) = (load_set, f_ext.as_deref_mut()) {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                validate_body_force(bf.force_per_vol)?;
                for (dofs, g8, _) in &per_elem {
                    let fe = pyramid5_element_body_forces(g8, bf.force_per_vol);
                    for a in 0..15 {
                        fext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(BlockEvalOutput {
            is_symmetric: block_is_sym,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 8,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    fn resolve_plane_stress_3x3(
        &self,
        mat_id: MaterialId,
        thickness: f64,
    ) -> KernelResult<[[f64; 3]; 3]> {
        let model = self.resolve_material(mat_id)?;
        let strains = [EngineeringStrain::ZERO];
        let mut stresses = [Stress::ZERO];
        let mut tangents = [[0.0; 36]];
        let input = ConstitutiveBatchInput {
            mode: AnalysisMode::PlaneStress { thickness },
            strains: &strains,
            committed_state: None,
        };
        let mut output = ConstitutiveBatchOutput {
            stresses: &mut stresses,
            tangents: Some(&mut tangents),
            trial_state: None,
        };
        model.evaluate_batch(&input, &mut output)?;
        Ok(extract_in_plane_tangent_3x3(&tangents[0]))
    }

    fn resolve_transverse_shear_2x2(
        &self,
        case: &CaseIR,
        mat_id: MaterialId,
        thickness: f64,
    ) -> KernelResult<[[f64; 2]; 2]> {
        let Some(spec) = case.materials.get(&mat_id) else {
            let g = self.resolve_plane_stress_3x3(mat_id, thickness)?[2][2];
            return Ok([[g, 0.0], [0.0, g]]);
        };
        match spec.model_plugin_id.as_str() {
            "mat.orthotropic2d" => {
                let g12 = spec.params.get("G12").copied().unwrap_or(0.0);
                let g1z = spec
                    .params
                    .get("G1Z")
                    .or_else(|| spec.params.get("g1z"))
                    .copied()
                    .unwrap_or(g12);
                let g2z = spec
                    .params
                    .get("G2Z")
                    .or_else(|| spec.params.get("g2z"))
                    .copied()
                    .unwrap_or(g12);
                Ok([[g1z, 0.0], [0.0, g2z]])
            }
            "mat.anisotropic2d" => {
                let g11 = spec.params.get("G11").copied().unwrap_or(0.0);
                let g12 = spec.params.get("G12").copied().unwrap_or(0.0);
                let g22 = spec.params.get("G22").copied().unwrap_or(0.0);
                Ok([[g11, g12], [g12, g22]])
            }
            _ => {
                let g = spec
                    .params
                    .get("G")
                    .copied()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(self.resolve_plane_stress_3x3(mat_id, thickness)?[2][2]);
                Ok([[g, 0.0], [0.0, g]])
            }
        }
    }

    fn resolve_shell_constitutive(
        &self,
        case: &CaseIR,
        property_id: PropertyId,
    ) -> KernelResult<(ShellConstitutive, MaterialId)> {
        let prop = case.properties.get(&property_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing PropertySpec for {:?}", property_id),
            )
        })?;
        match &prop.section {
            SectionSpec::Shell {
                thickness,
                membrane_material_id,
                bending_material_id,
                bending_inertia_ratio,
                shear_material_id,
                shear_thickness_ratio,
                coupling_material_id,
                z1,
                z2,
                k6rot,
                z_offset,
                ..
            } => {
                let thickness = *thickness;
                let bending_inertia_ratio = *bending_inertia_ratio;
                let shear_thickness_ratio = *shear_thickness_ratio;
                let k6rot = *k6rot;
                let z_offset = *z_offset;

                let eff_mem_mid = membrane_material_id.or_else(|| {
                    if bending_material_id.is_none() {
                        Some(prop.material_id)
                    } else {
                        None
                    }
                });
                let has_membrane = eff_mem_mid.is_some();
                let has_bending = bending_material_id.is_some() && bending_inertia_ratio > 0.0;

                let c_m = match eff_mem_mid {
                    Some(mid1) => self.resolve_plane_stress_3x3(mid1, thickness)?,
                    None => [[0.0; 3]; 3],
                };
                let mut d_m = [[0.0; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        d_m[i][j] = thickness * c_m[i][j];
                    }
                }

                let c_b = match bending_material_id {
                    Some(mid2) => self.resolve_plane_stress_3x3(*mid2, thickness)?,
                    None => [[0.0; 3]; 3],
                };
                let bend_scale = bending_inertia_ratio * (thickness * thickness * thickness) / 12.0;
                let mut d_b = [[0.0; 3]; 3];
                for i in 0..3 {
                    for j in 0..3 {
                        d_b[i][j] = bend_scale * c_b[i][j];
                    }
                }

                // PSHELL MID4: NASTRAN QRG convention G4 = -B / T^2 => B = -T^2 * G4.
                let mut d_mb = [[0.0; 3]; 3];
                let mut has_coupling = false;
                if let Some(mid4) = coupling_material_id {
                    let c_4 = self.resolve_plane_stress_3x3(*mid4, thickness)?;
                    let t2 = thickness * thickness;
                    for i in 0..3 {
                        for j in 0..3 {
                            d_mb[i][j] = -t2 * c_4[i][j];
                            if d_mb[i][j].abs() > 0.0 {
                                has_coupling = true;
                            }
                        }
                    }
                }

                let d_s = match shear_material_id {
                    Some(mid3) if shear_thickness_ratio > 0.0 => {
                        let gs = self.resolve_transverse_shear_2x2(case, *mid3, thickness)?;
                        let s = shear_thickness_ratio * thickness;
                        let ds = [
                            [s * gs[0][0], s * gs[0][1]],
                            [s * gs[1][0], s * gs[1][1]],
                        ];
                        let det = ds[0][0] * ds[1][1] - ds[0][1] * ds[1][0];
                        if det > 1e-30 {
                            Some(ds)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                let alpha_m = eff_mem_mid
                    .and_then(|mid| case.materials.get(&mid))
                    .map(|m| m.thermal_expansion_2d())
                    .unwrap_or([0.0; 3]);
                let tref_m = eff_mem_mid
                    .and_then(|mid| case.materials.get(&mid))
                    .map(|m| m.tref())
                    .unwrap_or(0.0);
                let a_alpha = mat3_vec3(&d_m, alpha_m);
                let n_th_tref_offset = [
                    a_alpha[0] * tref_m,
                    a_alpha[1] * tref_m,
                    a_alpha[2] * tref_m,
                ];

                let alpha_b = bending_material_id
                    .and_then(|mid| case.materials.get(&mid))
                    .map(|m| m.thermal_expansion_2d())
                    .unwrap_or([0.0; 3]);
                let tref_b = bending_material_id
                    .and_then(|mid| case.materials.get(&mid))
                    .map(|m| m.tref())
                    .unwrap_or(0.0);
                let d_alpha = mat3_vec3(&d_b, alpha_b);

                let (b_alpha, m_th_tref_offset) = if let Some(mid4) = coupling_material_id {
                    let alpha_4 = case
                        .materials
                        .get(mid4)
                        .map(|m| m.thermal_expansion_2d())
                        .unwrap_or([0.0; 3]);
                    let tref_4 = case.materials.get(mid4).map(|m| m.tref()).unwrap_or(0.0);
                    let ba = mat3_vec3(&d_mb, alpha_4);
                    (ba, [ba[0] * tref_4, ba[1] * tref_4, ba[2] * tref_4])
                } else {
                    ([0.0; 3], [0.0; 3])
                };

                let g_ref = if has_membrane && c_m[2][2] > 0.0 {
                    c_m[2][2]
                } else if has_bending && c_b[2][2] > 0.0 {
                    c_b[2][2]
                } else {
                    let c0 = self.resolve_plane_stress_3x3(prop.material_id, thickness)?;
                    c0[2][2].max(0.25 * (c0[0][0].abs() + c0[1][1].abs()))
                };

                let sc = ShellConstitutive {
                    thickness,
                    has_membrane,
                    has_bending,
                    has_coupling,
                    is_composite: false,
                    c_m,
                    d_m,
                    c_b,
                    d_b,
                    d_mb,
                    d_s,
                    a_alpha,
                    b_alpha,
                    d_alpha,
                    n_th_tref_offset,
                    m_th_tref_offset,
                    alpha_m,
                    alpha_b,
                    tref_m,
                    tref_b,
                    g_ref,
                    k6rot,
                    z1: z1.unwrap_or(-0.5 * thickness),
                    z2: z2.unwrap_or(0.5 * thickness),
                    z_offset,
                    quad4_formulation: Quad4Formulation::Default,
                };
                Ok((sc, prop.material_id))
            }
            SectionSpec::CompositeShell {
                z0,
                plies,
                symmetric,
                tref,
                k6rot,
                z_offset,
                ..
            } => {
                let mut full_plies: Vec<CompositePly> = plies.clone();
                if *symmetric {
                    for ply in plies.iter().rev() {
                        full_plies.push(*ply);
                    }
                }
                let total_t: f64 = full_plies.iter().map(|p| p.thickness).sum();
                if !total_t.is_finite() || total_t <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("CompositeShell {:?} has invalid total thickness {}", property_id, total_t),
                    ));
                }

                let z0_val = z0.unwrap_or(-0.5 * total_t);
                let mut z_cur = z0_val;
                let mut a_mat = [[0.0; 3]; 3];
                let mut b_mat = [[0.0; 3]; 3];
                let mut d_mat = [[0.0; 3]; 3];
                let mut as_naive = [[0.0; 2]; 2];
                let mut a_alpha = [0.0; 3];
                let mut b_alpha = [0.0; 3];
                let mut d_alpha = [0.0; 3];
                let mut n_th_tref_offset = [0.0; 3];
                let mut m_th_tref_offset = [0.0; 3];
                const PCOMP_SHEAR_CORR: f64 = 5.0 / 6.0;

                // Store per-ply (z_bot, z_top, Q_bar, Gs_bar) for exact Whitney-Pagano
                // through-thickness transverse shear flexibility integration.
                let mut ply_data: Vec<(f64, f64, [[f64; 3]; 3], [[f64; 2]; 2])> =
                    Vec::with_capacity(full_plies.len());

                for ply in &full_plies {
                    let z_bot = z_cur;
                    let z_top = z_cur + ply.thickness;
                    z_cur = z_top;

                    let dz = z_top - z_bot;
                    let dz2 = 0.5 * (z_top * z_top - z_bot * z_bot);
                    let dz3 = (z_top * z_top * z_top - z_bot * z_bot * z_bot) / 3.0;
                    let theta_rad = ply.theta_deg.to_radians();

                    let q_local = self.resolve_plane_stress_3x3(ply.material_id, ply.thickness)?;
                    let q_bar = rotate_stiffness_2d(&q_local, theta_rad);

                    let gs_local =
                        self.resolve_transverse_shear_2x2(case, ply.material_id, ply.thickness)?;
                    let gs_bar = rotate_shear_2x2(&gs_local, theta_rad);

                    for i in 0..3 {
                        for j in 0..3 {
                            a_mat[i][j] += dz * q_bar[i][j];
                            b_mat[i][j] += dz2 * q_bar[i][j];
                            d_mat[i][j] += dz3 * q_bar[i][j];
                        }
                    }
                    for i in 0..2 {
                        for j in 0..2 {
                            as_naive[i][j] += PCOMP_SHEAR_CORR * dz * gs_bar[i][j];
                        }
                    }
                    ply_data.push((z_bot, z_top, q_bar, gs_bar));

                    let mat_spec = case.materials.get(&ply.material_id);
                    let alpha_local = mat_spec
                        .map(|m| m.thermal_expansion_2d())
                        .unwrap_or([0.0; 3]);
                    let ply_tref = tref.unwrap_or_else(|| mat_spec.map(|m| m.tref()).unwrap_or(0.0));
                    let q_alpha_local = mat3_vec3(&q_local, alpha_local);
                    let q_alpha_bar = rotate_stress_vec_2d(q_alpha_local, theta_rad);

                    for i in 0..3 {
                        a_alpha[i] += dz * q_alpha_bar[i];
                        b_alpha[i] += dz2 * q_alpha_bar[i];
                        d_alpha[i] += dz3 * q_alpha_bar[i];
                        n_th_tref_offset[i] += dz * ply_tref * q_alpha_bar[i];
                        m_th_tref_offset[i] += dz2 * ply_tref * q_alpha_bar[i];
                    }
                }

                // Exact Whitney-Pagano / NASTRAN PCOMP transverse shear stiffness A_s = S_s^{-1}.
                // Integrates parabolic through-thickness shear stress distribution T(z) from ply
                // bending stiffness Q_bar_k (about the neutral plane A^{-1} B) against ply shear
                // compliance G_{s,k}^{-1} via exact 3-point Gauss-Legendre per ply (degree 4 exact).
                // Reduces identically to (5/6) * G_s * t for any homogeneous plate and captures
                // soft-core sandwich laminates and unsymmetric multi-ply layups accurately.
                let as_mat = compute_whitney_pagano_shear(&a_mat, &b_mat, &d_mat, &ply_data)
                    .unwrap_or(as_naive);

                let a_scale = a_mat
                    .iter()
                    .flatten()
                    .map(|v| v.abs())
                    .fold(0.0_f64, f64::max)
                    * total_t;
                let has_coupling = b_mat
                    .iter()
                    .flatten()
                    .any(|v| v.abs() > 1e-13 * a_scale.max(1e-30));

                let mut c_m = [[0.0; 3]; 3];
                let mut c_b = [[0.0; 3]; 3];
                let inv_t = 1.0 / total_t;
                let inv_i = 12.0 / (total_t * total_t * total_t);
                for i in 0..3 {
                    for j in 0..3 {
                        c_m[i][j] = a_mat[i][j] * inv_t;
                        c_b[i][j] = d_mat[i][j] * inv_i;
                    }
                }

                let det_as = as_mat[0][0] * as_mat[1][1] - as_mat[0][1] * as_mat[1][0];
                let d_s = if det_as > 1e-30 { Some(as_mat) } else { None };
                let g_ref = if c_m[2][2] > 0.0 {
                    c_m[2][2]
                } else {
                    0.25 * (c_m[0][0].abs() + c_m[1][1].abs())
                };
                let primary_mid = full_plies[0].material_id;

                let sc = ShellConstitutive {
                    thickness: total_t,
                    has_membrane: true,
                    has_bending: true,
                    has_coupling,
                    is_composite: true,
                    c_m,
                    d_m: a_mat,
                    c_b,
                    d_b: d_mat,
                    d_mb: b_mat,
                    d_s,
                    a_alpha,
                    b_alpha,
                    d_alpha,
                    n_th_tref_offset,
                    m_th_tref_offset,
                    alpha_m: [0.0; 3],
                    alpha_b: [0.0; 3],
                    tref_m: tref.unwrap_or(0.0),
                    tref_b: tref.unwrap_or(0.0),
                    g_ref,
                    k6rot: *k6rot,
                    z1: z0_val,
                    z2: z0_val + total_t,
                    z_offset: *z_offset,
                    quad4_formulation: Quad4Formulation::Default,
                };
                Ok((sc, primary_mid))
            }
            other => Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                format!(
                    "Expected SectionSpec::Shell or CompositeShell for {:?}, got {:?}",
                    property_id, other
                ),
            )),
        }
    }

    fn resolve_1d_material(
        &self,
        case: &CaseIR,
        mat_id: MaterialId,
    ) -> KernelResult<BeamMaterial> {
        let spec = case.materials.get(&mat_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("Missing MaterialSpec for {:?}", mat_id),
            )
        })?;
        let e_param = spec
            .params
            .get("E")
            .or_else(|| spec.params.get("e"))
            .or_else(|| spec.params.get("youngs_modulus"))
            .copied();
        let g_param = spec
            .params
            .get("G")
            .or_else(|| spec.params.get("g"))
            .or_else(|| spec.params.get("shear_modulus"))
            .copied();
        let nu_param = spec
            .params
            .get("nu")
            .or_else(|| spec.params.get("poissons_ratio"))
            .copied();

        let (e, g) = match (e_param, g_param, nu_param) {
            (Some(e), Some(g), _) => (e, g),
            (Some(e), None, Some(nu)) => (e, e / (2.0 * (1.0 + nu))),
            (Some(e), None, None) => (e, 0.0),
            (None, Some(g), Some(nu)) => (2.0 * g * (1.0 + nu), g),
            (None, Some(g), None) => (0.0, g),
            (None, None, _) => {
                // Fallback to registered ConstitutiveModel (e.g. unit test models with empty params)
                let c = self.resolve_plane_stress_3x3(mat_id, 1.0)?;
                let g_val = c[2][2];
                let nu_val = if c[0][0].abs() > 1e-30 {
                    c[0][1] / c[0][0]
                } else {
                    0.0
                };
                let e_val = c[0][0] * (1.0 - nu_val * nu_val);
                (e_val, g_val)
            }
        };
        if !e.is_finite() || !g.is_finite() || e < 0.0 || g < 0.0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("Invalid 1D material moduli E={e}, G={g} for {:?}", mat_id),
            ));
        }
        Ok(BeamMaterial { e, g })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_rod_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        if block.cell_type != CellType::Line2 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                format!("SectionSpec::Rod requires CellType::Line2, got {:?}", block.cell_type),
            ));
        }
        let prop = case.properties.get(&block.property_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing PropertySpec for {:?}", block.property_id),
            )
        })?;
        let SectionSpec::Rod {
            area,
            torsional_constant,
            stress_coeff_c,
            nsm,
        } = prop.section
        else {
            unreachable!()
        };
        let mat = self.resolve_1d_material(case, prop.material_id)?;
        let mat_spec = case.materials.get(&prop.material_id);
        let alpha_axial = mat_spec.map(|m| m.thermal_expansion_axial()).unwrap_or(0.0);
        let mat_tref = mat_spec.map(|m| m.tref()).unwrap_or(0.0);
        let props = RodProperties {
            area,
            j: torsional_constant,
            stress_coeff_c,
            nsm,
        };
        let has_torsion = torsional_constant > 0.0;
        let bf_area_scale = if area > 0.0 { area } else { 1.0 };
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);

        let mut gauss_coords = Vec::with_capacity(if want_recovery { num_elems } else { 0 });
        let mut strains = Vec::with_capacity(if want_recovery { num_elems } else { 0 });
        let mut stresses = Vec::with_capacity(if want_recovery { num_elems } else { 0 });

        let init_stresses_map = if case.has_initial_stresses() {
            Some(case.initial_stresses())
        } else {
            None
        };
        for e in 0..num_elems {
            let nodes = block.nodes_of(e);
            let coords = node_coords_3d::<2>(&case.mesh, nodes);
            let geom = rod_geometry(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let dt_avg = resolve_line2_delta_t(nodes, mat_tref, thermal_ctx);
            let sig0_axial = init_stresses_map
                .as_ref()
                .and_then(|m| m.get(&block.elem_ids[e]))
                .map(|s| s.0[0])
                .unwrap_or(0.0);
            let eps_pre_eff = alpha_axial * dt_avg - if mat.e > 0.0 { sig0_axial / mat.e } else { 0.0 };

            if has_torsion {
                let dofs = shell_elem_dofs::<2, 12>(dof_layout, nodes)?;
                if let Some(b) = builder.as_deref_mut() {
                    let ke = rod_stiffness_12x12(&geom, mat, props);
                    b.add_element_matrix(&dofs, &ke);
                }
                if f_int.is_some() || want_recovery {
                    let u_e = gather_dofs::<12>(u, &dofs);
                    let (fe, eps, sig) =
                        rod_recover_12_with_thermal(&geom, mat, props, &u_e, 1.0, eps_pre_eff);
                    if let Some(fi) = f_int.as_deref_mut() {
                        for a in 0..12 {
                            fi[dofs[a]] += fe[a];
                        }
                    }
                    if want_recovery {
                        gauss_coords.push(geom.midpoint);
                        strains.push(eps);
                        stresses.push(sig);
                    }
                }
                if let Some(fext) = f_ext.as_deref_mut() {
                    let eff_load = (if thermal_ctx.is_some() { alpha_axial * dt_avg } else { 0.0 })
                        - if mat.e > 0.0 { sig0_axial / mat.e } else { 0.0 };
                    if eff_load != 0.0 {
                        let f_th = rod_thermal_loads_12(&geom, mat, props, 1.0, eff_load);
                        for a in 0..12 {
                            fext[dofs[a]] += f_th[a];
                        }
                    }
                    if let Some(ls) = load_set {
                        for bf in &ls.body_forces {
                            if bf.property_id.is_some() && bf.property_id != Some(block.property_id)
                            {
                                continue;
                            }
                            validate_body_force(bf.force_per_vol)?;
                            let f_line = [
                                bf.force_per_vol[0] * bf_area_scale,
                                bf.force_per_vol[1] * bf_area_scale,
                                bf.force_per_vol[2] * bf_area_scale,
                            ];
                            let fe = rod_body_forces_12(&geom, f_line);
                            for a in 0..12 {
                                fext[dofs[a]] += fe[a];
                            }
                        }
                    }
                }
            } else {
                let dofs = solid3d_elem_dofs::<2, 6>(dof_layout, nodes)?;
                if let Some(b) = builder.as_deref_mut() {
                    let ke = rod_stiffness_6x6(&geom, mat, props);
                    b.add_element_matrix(&dofs, &ke);
                }
                if f_int.is_some() || want_recovery {
                    let u_e = gather_dofs::<6>(u, &dofs);
                    let (fe, eps, sig) =
                        rod_recover_6_with_thermal(&geom, mat, props, &u_e, 1.0, eps_pre_eff);
                    if let Some(fi) = f_int.as_deref_mut() {
                        for a in 0..6 {
                            fi[dofs[a]] += fe[a];
                        }
                    }
                    if want_recovery {
                        gauss_coords.push(geom.midpoint);
                        strains.push(eps);
                        stresses.push(sig);
                    }
                }
                if let Some(fext) = f_ext.as_deref_mut() {
                    let eff_load = (if thermal_ctx.is_some() { alpha_axial * dt_avg } else { 0.0 })
                        - if mat.e > 0.0 { sig0_axial / mat.e } else { 0.0 };
                    if eff_load != 0.0 {
                        let f_th = rod_thermal_loads_6(&geom, mat, props, 1.0, eff_load);
                        for a in 0..6 {
                            fext[dofs[a]] += f_th[a];
                        }
                    }
                    if let Some(ls) = load_set {
                        for bf in &ls.body_forces {
                            if bf.property_id.is_some() && bf.property_id != Some(block.property_id)
                            {
                                continue;
                            }
                            validate_body_force(bf.force_per_vol)?;
                            let f_line = [
                                bf.force_per_vol[0] * bf_area_scale,
                                bf.force_per_vol[1] * bf_area_scale,
                                bf.force_per_vol[2] * bf_area_scale,
                            ];
                            let fe = rod_body_forces_6(&geom, f_line);
                            for a in 0..6 {
                                fext[dofs[a]] += fe[a];
                            }
                        }
                    }
                }
            }
        }

        let trial_state = committed_block.map(|_| BlockMaterialState {
            block_index,
            num_gp: num_elems,
            num_vars: 0,
            data: Vec::new(),
        });

        Ok(BlockEvalOutput {
            is_symmetric: true,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: prop.material_id,
                gauss_points_per_elem: 1,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_beam_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        if block.cell_type != CellType::Line2 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                format!("SectionSpec::Beam requires CellType::Line2, got {:?}", block.cell_type),
            ));
        }
        let prop = case.properties.get(&block.property_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing PropertySpec for {:?}", block.property_id),
            )
        })?;
        let SectionSpec::Beam {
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
        else {
            unreachable!()
        };
        let mat = self.resolve_1d_material(case, prop.material_id)?;
        let mat_spec = case.materials.get(&prop.material_id);
        let alpha_axial = mat_spec.map(|m| m.thermal_expansion_axial()).unwrap_or(0.0);
        let mat_tref = mat_spec.map(|m| m.tref()).unwrap_or(0.0);
        let props = BeamProperties {
            area,
            i1: iy,
            i2: iz,
            j,
            i12,
            k1,
            k2,
            nsm,
            neutral_axis_offset_a,
            neutral_axis_offset_b,
        };
        let bf_area_scale = if area > 0.0 { area } else { 1.0 };
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);

        let mut gauss_coords = Vec::with_capacity(if want_recovery { num_elems } else { 0 });
        let mut strains = Vec::with_capacity(if want_recovery { num_elems } else { 0 });
        let mut stresses = Vec::with_capacity(if want_recovery { num_elems } else { 0 });

        let init_stresses_map = if case.has_initial_stresses() {
            Some(case.initial_stresses())
        } else {
            None
        };
        for e in 0..num_elems {
            let nodes = block.nodes_of(e);
            let dofs = shell_elem_dofs::<2, 12>(dof_layout, nodes)?;
            let coords = node_coords_3d::<2>(&case.mesh, nodes);
            let aux = block.line2_aux_of(e).copied().unwrap_or_default();
            let geom = beam_geometry(
                &coords,
                aux.v_orient,
                aux.wa,
                aux.wb,
                aux.pa,
                aux.pb,
                Some(block.elem_ids[e]),
                external_elem_ids[e],
            )?;
            let dt_avg = resolve_line2_delta_t(nodes, mat_tref, thermal_ctx);
            let sig0_axial = init_stresses_map
                .as_ref()
                .and_then(|m| m.get(&block.elem_ids[e]))
                .map(|s| s.0[0])
                .unwrap_or(0.0);
            let eps_pre_eff = alpha_axial * dt_avg - if mat.e > 0.0 { sig0_axial / mat.e } else { 0.0 };

            if let Some(b) = builder.as_deref_mut() {
                let ke = beam_global_stiffness(&geom, mat, props);
                b.add_element_matrix(&dofs, &ke);
            }
            if f_int.is_some() || want_recovery {
                let u_e = gather_dofs::<12>(u, &dofs);
                let (fe, eps, sig) =
                    beam_recover_with_thermal(&geom, mat, props, &u_e, 1.0, eps_pre_eff);
                if let Some(fi) = f_int.as_deref_mut() {
                    for a in 0..12 {
                        fi[dofs[a]] += fe[a];
                    }
                }
                if want_recovery {
                    gauss_coords.push(geom.midpoint);
                    strains.push(eps);
                    stresses.push(sig);
                }
            }
            if let Some(fext) = f_ext.as_deref_mut() {
                let eff_load = (if thermal_ctx.is_some() { alpha_axial * dt_avg } else { 0.0 })
                    - if mat.e > 0.0 { sig0_axial / mat.e } else { 0.0 };
                if eff_load != 0.0 {
                    let f_th = beam_thermal_loads_global(&geom, mat, props, 1.0, eff_load);
                    for a in 0..12 {
                        fext[dofs[a]] += f_th[a];
                    }
                }
                if let Some(ls) = load_set {
                    for bf in &ls.body_forces {
                        if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                            continue;
                        }
                        validate_body_force(bf.force_per_vol)?;
                        let f_line = [
                            bf.force_per_vol[0] * bf_area_scale,
                            bf.force_per_vol[1] * bf_area_scale,
                            bf.force_per_vol[2] * bf_area_scale,
                        ];
                        let fe = beam_body_forces_global(&geom, mat, props, f_line);
                        for a in 0..12 {
                            fext[dofs[a]] += fe[a];
                        }
                    }
                }
            }
        }

        let trial_state = committed_block.map(|_| BlockMaterialState {
            block_index,
            num_gp: num_elems,
            num_vars: 0,
            data: Vec::new(),
        });

        Ok(BlockEvalOutput {
            is_symmetric: true,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: prop.material_id,
                gauss_points_per_elem: 1,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_shell_tri3_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let (mut base_mat, mat_id) = self.resolve_shell_constitutive(case, block.property_id)?;
        base_mat.quad4_formulation = block.quad4_formulation;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 1, external_elem_ids, model));
        }

        let map_geom = |e: usize| -> KernelResult<([usize; 18], Tri3ShellGeometry, ShellConstitutive)> {
            let nodes = block.nodes_of(e);
            let dofs = shell_elem_dofs::<3, 18>(dof_layout, nodes)?;
            let coords = node_coords_3d::<3>(&case.mesh, nodes);
            let geom = tri3_shell_geometry(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let edge01 = [
                geom.local_xy[1][0] - geom.local_xy[0][0],
                geom.local_xy[1][1] - geom.local_xy[0][1],
            ];
            let theta = shell_element_theta_rad(
                &geom.frame,
                edge01,
                block.shell_orient_of(e),
                &case.mesh.frames,
            )?;
            let emat = base_mat.rotated(theta);
            Ok((dofs, geom, emat))
        };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_geom).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_geom).collect::<KernelResult<Vec<_>>>()?
        };

        if let Some(b) = builder.as_deref_mut() {
            let build_ke = |e: usize| tri3_shell_stiffness(&per_elem[e].1, &per_elem[e].2);
            let kes: Vec<[[f64; 18]; 18]> = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect()
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect()
            };
            for (e, ke) in kes.iter().enumerate() {
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        let mut gauss_coords = Vec::new();
        let mut strains = Vec::new();
        let mut stresses = Vec::new();
        if f_int.is_some() || want_recovery {
            let eval_rec = |e: usize| {
                let u_e = gather_dofs::<18>(u, &per_elem[e].0);
                let th = build_shell_elem_thermal::<3>(
                    block.elem_ids[e],
                    block.nodes_of(e),
                    thermal_ctx,
                );
                tri3_shell_recover_with_thermal(&per_elem[e].1, &per_elem[e].2, &u_e, th.as_ref())
            };
            let recs: Vec<_> = if self.config.deterministic {
                (0..num_elems).map(eval_rec).collect()
            } else {
                (0..num_elems).into_par_iter().map(eval_rec).collect()
            };
            if want_recovery {
                gauss_coords.reserve(num_elems);
                strains.reserve(num_elems);
                stresses.reserve(num_elems);
            }
            for (e, (fe, gp_c, eps, sig)) in recs.into_iter().enumerate() {
                if let Some(fi) = f_int.as_deref_mut() {
                    for a in 0..18 {
                        fi[per_elem[e].0[a]] += fe[a];
                    }
                }
                if want_recovery {
                    gauss_coords.push(gp_c);
                    strains.push(eps);
                    stresses.push(sig);
                }
            }
        }

        if let Some(fext) = f_ext.as_deref_mut() {
            if thermal_ctx.is_some() {
                for e in 0..num_elems {
                    if let Some(th) = build_shell_elem_thermal::<3>(
                        block.elem_ids[e],
                        block.nodes_of(e),
                        thermal_ctx,
                    ) {
                        let f_th = tri3_shell_thermal_loads(&per_elem[e].1, &per_elem[e].2, &th);
                        for a in 0..18 {
                            fext[per_elem[e].0[a]] += f_th[a];
                        }
                    }
                }
            }
            if let Some(ls) = load_set {
                for bf in &ls.body_forces {
                    if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                        continue;
                    }
                    validate_body_force(bf.force_per_vol)?;
                    for (dofs, geom, emat) in &per_elem {
                        let fe = tri3_shell_body_forces(geom, emat, bf.force_per_vol);
                        for a in 0..18 {
                            fext[dofs[a]] += fe[a];
                        }
                    }
                }
            }
        }

        let trial_state = committed_block.map(|cb| BlockMaterialState {
            block_index,
            num_gp: num_elems,
            num_vars: cb.num_vars,
            data: cb.data.clone(),
        });

        Ok(BlockEvalOutput {
            is_symmetric: true,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 1,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_shell_quad4_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let (mut base_mat, mat_id) = self.resolve_shell_constitutive(case, block.property_id)?;
        base_mat.quad4_formulation = block.quad4_formulation;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 4, external_elem_ids, model));
        }

        let map_geom = |e: usize| -> KernelResult<([usize; 24], Quad4ShellGeometry, ShellConstitutive)> {
            let nodes = block.nodes_of(e);
            let dofs = shell_elem_dofs::<4, 24>(dof_layout, nodes)?;
            let coords = node_coords_3d::<4>(&case.mesh, nodes);
            let geom = quad4_shell_geometry(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let edge01 = [
                geom.local_xy[1][0] - geom.local_xy[0][0],
                geom.local_xy[1][1] - geom.local_xy[0][1],
            ];
            let theta = shell_element_theta_rad(
                &geom.frame,
                edge01,
                block.shell_orient_of(e),
                &case.mesh.frames,
            )?;
            let emat = base_mat.rotated(theta);
            Ok((dofs, geom, emat))
        };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_geom).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_geom).collect::<KernelResult<Vec<_>>>()?
        };

        if let Some(b) = builder.as_deref_mut() {
            let build_ke = |e: usize| quad4_shell_stiffness(&per_elem[e].1, &per_elem[e].2);
            let kes: Vec<[[f64; 24]; 24]> = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect()
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect()
            };
            for (e, ke) in kes.iter().enumerate() {
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        let mut gauss_coords = Vec::new();
        let mut strains = Vec::new();
        let mut stresses = Vec::new();
        if f_int.is_some() || want_recovery {
            let eval_rec = |e: usize| {
                let u_e = gather_dofs::<24>(u, &per_elem[e].0);
                let th = build_shell_elem_thermal::<4>(
                    block.elem_ids[e],
                    block.nodes_of(e),
                    thermal_ctx,
                );
                quad4_shell_recover_with_thermal(&per_elem[e].1, &per_elem[e].2, &u_e, th.as_ref())
            };
            let recs: Vec<_> = if self.config.deterministic {
                (0..num_elems).map(eval_rec).collect()
            } else {
                (0..num_elems).into_par_iter().map(eval_rec).collect()
            };
            if want_recovery {
                gauss_coords.reserve(num_elems * 4);
                strains.reserve(num_elems * 4);
                stresses.reserve(num_elems * 4);
            }
            for (e, (fe, gp_c, eps4, sig4)) in recs.into_iter().enumerate() {
                if let Some(fi) = f_int.as_deref_mut() {
                    for a in 0..24 {
                        fi[per_elem[e].0[a]] += fe[a];
                    }
                }
                if want_recovery {
                    gauss_coords.extend_from_slice(&gp_c);
                    strains.extend_from_slice(&eps4);
                    stresses.extend_from_slice(&sig4);
                }
            }
        }

        if let Some(fext) = f_ext.as_deref_mut() {
            if thermal_ctx.is_some() {
                for e in 0..num_elems {
                    if let Some(th) = build_shell_elem_thermal::<4>(
                        block.elem_ids[e],
                        block.nodes_of(e),
                        thermal_ctx,
                    ) {
                        let f_th = quad4_shell_thermal_loads(&per_elem[e].1, &per_elem[e].2, &th);
                        for a in 0..24 {
                            fext[per_elem[e].0[a]] += f_th[a];
                        }
                    }
                }
            }
            if let Some(ls) = load_set {
                for bf in &ls.body_forces {
                    if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                        continue;
                    }
                    validate_body_force(bf.force_per_vol)?;
                    for (dofs, geom, emat) in &per_elem {
                        let fe = quad4_shell_body_forces(geom, emat, bf.force_per_vol);
                        for a in 0..24 {
                            fext[dofs[a]] += fe[a];
                        }
                    }
                }
            }
        }

        let trial_state = committed_block.map(|cb| BlockMaterialState {
            block_index,
            num_gp: num_elems * 4,
            num_vars: cb.num_vars,
            data: cb.data.clone(),
        });

        Ok(BlockEvalOutput {
            is_symmetric: true,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 4,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_shell_tri6_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let (base_mat, mat_id) = self.resolve_shell_constitutive(case, block.property_id)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 3, external_elem_ids, model));
        }

        let map_geom = |e: usize| -> KernelResult<([usize; 36], Tri6ShellGeometry, ShellConstitutive)> {
            let nodes = block.nodes_of(e);
            let dofs = shell_elem_dofs::<6, 36>(dof_layout, nodes)?;
            let coords = node_coords_3d::<6>(&case.mesh, nodes);
            let geom = tri6_shell_geometry(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?;
            let edge01 = [
                geom.local_xy[1][0] - geom.local_xy[0][0],
                geom.local_xy[1][1] - geom.local_xy[0][1],
            ];
            let theta = shell_element_theta_rad(
                &geom.frame,
                edge01,
                block.shell_orient_of(e),
                &case.mesh.frames,
            )?;
            let emat = base_mat.rotated(theta);
            Ok((dofs, geom, emat))
        };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_geom).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_geom).collect::<KernelResult<Vec<_>>>()?
        };

        if let Some(b) = builder.as_deref_mut() {
            let build_ke = |e: usize| tri6_shell_stiffness(&per_elem[e].1, &per_elem[e].2);
            let kes: Vec<[[f64; 36]; 36]> = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect()
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect()
            };
            for (e, ke) in kes.iter().enumerate() {
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        let mut gauss_coords = Vec::new();
        let mut strains = Vec::new();
        let mut stresses = Vec::new();
        if f_int.is_some() || want_recovery {
            let eval_rec = |e: usize| {
                let u_e = gather_dofs::<36>(u, &per_elem[e].0);
                let th = build_shell_elem_thermal::<6>(
                    block.elem_ids[e],
                    block.nodes_of(e),
                    thermal_ctx,
                );
                tri6_shell_recover_with_thermal(&per_elem[e].1, &per_elem[e].2, &u_e, th.as_ref())
            };
            let recs: Vec<_> = if self.config.deterministic {
                (0..num_elems).map(eval_rec).collect()
            } else {
                (0..num_elems).into_par_iter().map(eval_rec).collect()
            };
            if want_recovery {
                gauss_coords.reserve(num_elems * 3);
                strains.reserve(num_elems * 3);
                stresses.reserve(num_elems * 3);
            }
            for (e, (fe, gp_c, eps3, sig3)) in recs.into_iter().enumerate() {
                if let Some(fi) = f_int.as_deref_mut() {
                    for a in 0..36 {
                        fi[per_elem[e].0[a]] += fe[a];
                    }
                }
                if want_recovery {
                    gauss_coords.extend_from_slice(&gp_c);
                    strains.extend_from_slice(&eps3);
                    stresses.extend_from_slice(&sig3);
                }
            }
        }

        if let Some(fext) = f_ext.as_deref_mut() {
            if thermal_ctx.is_some() {
                for e in 0..num_elems {
                    if let Some(th) = build_shell_elem_thermal::<6>(
                        block.elem_ids[e],
                        block.nodes_of(e),
                        thermal_ctx,
                    ) {
                        let f_th = tri6_shell_thermal_loads(&per_elem[e].1, &per_elem[e].2, &th);
                        for a in 0..36 {
                            fext[per_elem[e].0[a]] += f_th[a];
                        }
                    }
                }
            }
            if let Some(ls) = load_set {
                for bf in &ls.body_forces {
                    if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                        continue;
                    }
                    validate_body_force(bf.force_per_vol)?;
                    for (dofs, geom, emat) in &per_elem {
                        let fe = tri6_shell_body_forces(geom, emat, bf.force_per_vol);
                        for a in 0..36 {
                            fext[dofs[a]] += fe[a];
                        }
                    }
                }
            }
        }

        let trial_state = committed_block.map(|cb| BlockMaterialState {
            block_index,
            num_gp: num_elems * 3,
            num_vars: cb.num_vars,
            data: cb.data.clone(),
        });

        Ok(BlockEvalOutput {
            is_symmetric: true,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 3,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_shell_quad8_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &ElementBlock,
        dof_layout: &DofLayout,
        u: &[f64],
        committed_block: Option<&BlockMaterialState>,
        mut builder: Option<&mut SparseMatrixBuilder>,
        mut f_int: Option<&mut [f64]>,
        load_set: Option<&LoadSet>,
        thermal_ctx: Option<&ThermalContext<'_>>,
        mut f_ext: Option<&mut [f64]>,
        want_recovery: bool,
    ) -> KernelResult<BlockEvalOutput> {
        let (mut base_mat, mat_id) = self.resolve_shell_constitutive(case, block.property_id)?;
        base_mat.quad4_formulation = block.quad4_formulation;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids = collect_external_ids(case, block);
        if num_elems == 0 {
            return Ok(empty_block_output(block_index, block, mat_id, 9, external_elem_ids, model));
        }

        let map_geom = |e: usize| -> KernelResult<([usize; 48], Quad8ShellGeometry, ShellConstitutive)> {
            let nodes = block.nodes_of(e);
            let dofs = shell_elem_dofs::<8, 48>(dof_layout, nodes)?;
            let coords = node_coords_3d::<8>(&case.mesh, nodes);
            let geom = quad8_shell_geometry(&coords, Some(block.elem_ids[e]), external_elem_ids[e])?
                .with_formulation(block.quad8_formulation)?;
            let edge01 = [
                geom.local_xy[1][0] - geom.local_xy[0][0],
                geom.local_xy[1][1] - geom.local_xy[0][1],
            ];
            let theta = shell_element_theta_rad(
                &geom.frame,
                edge01,
                block.shell_orient_of(e),
                &case.mesh.frames,
            )?;
            let emat = base_mat.rotated(theta);
            Ok((dofs, geom, emat))
        };
        let per_elem = if self.config.deterministic {
            (0..num_elems).map(map_geom).collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems).into_par_iter().map(map_geom).collect::<KernelResult<Vec<_>>>()?
        };

        if let Some(b) = builder.as_deref_mut() {
            let build_ke = |e: usize| quad8_shell_stiffness(&per_elem[e].1, &per_elem[e].2);
            let kes: Vec<[[f64; 48]; 48]> = if self.config.deterministic {
                (0..num_elems).map(build_ke).collect()
            } else {
                (0..num_elems).into_par_iter().map(build_ke).collect()
            };
            for (e, ke) in kes.iter().enumerate() {
                b.add_element_matrix(&per_elem[e].0, ke);
            }
        }

        let mut gauss_coords = Vec::new();
        let mut strains = Vec::new();
        let mut stresses = Vec::new();
        if f_int.is_some() || want_recovery {
            let eval_rec = |e: usize| {
                let u_e = gather_dofs::<48>(u, &per_elem[e].0);
                let th = build_shell_elem_thermal::<8>(
                    block.elem_ids[e],
                    block.nodes_of(e),
                    thermal_ctx,
                );
                quad8_shell_recover_with_thermal(&per_elem[e].1, &per_elem[e].2, &u_e, th.as_ref())
            };
            let recs: Vec<_> = if self.config.deterministic {
                (0..num_elems).map(eval_rec).collect()
            } else {
                (0..num_elems).into_par_iter().map(eval_rec).collect()
            };
            if want_recovery {
                gauss_coords.reserve(num_elems * 9);
                strains.reserve(num_elems * 9);
                stresses.reserve(num_elems * 9);
            }
            for (e, (fe, gp_c, eps9, sig9)) in recs.into_iter().enumerate() {
                if let Some(fi) = f_int.as_deref_mut() {
                    for a in 0..48 {
                        fi[per_elem[e].0[a]] += fe[a];
                    }
                }
                if want_recovery {
                    gauss_coords.extend_from_slice(&gp_c);
                    strains.extend_from_slice(&eps9);
                    stresses.extend_from_slice(&sig9);
                }
            }
        }

        if let Some(fext) = f_ext.as_deref_mut() {
            if thermal_ctx.is_some() {
                for e in 0..num_elems {
                    if let Some(th) = build_shell_elem_thermal::<8>(
                        block.elem_ids[e],
                        block.nodes_of(e),
                        thermal_ctx,
                    ) {
                        let f_th = quad8_shell_thermal_loads(&per_elem[e].1, &per_elem[e].2, &th);
                        for a in 0..48 {
                            fext[per_elem[e].0[a]] += f_th[a];
                        }
                    }
                }
            }
            if let Some(ls) = load_set {
                for bf in &ls.body_forces {
                    if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                        continue;
                    }
                    validate_body_force(bf.force_per_vol)?;
                    for (dofs, geom, emat) in &per_elem {
                        let fe = quad8_shell_body_forces(geom, emat, bf.force_per_vol);
                        for a in 0..48 {
                            fext[dofs[a]] += fe[a];
                        }
                    }
                }
            }
        }

        let trial_state = committed_block.map(|cb| BlockMaterialState {
            block_index,
            num_gp: num_elems * 9,
            num_vars: cb.num_vars,
            data: cb.data.clone(),
        });

        Ok(BlockEvalOutput {
            is_symmetric: true,
            recovery: want_recovery.then(|| BlockGaussRecovery {
                block_index,
                cell_type: block.cell_type,
                property_id: block.property_id,
                material_id: mat_id,
                gauss_points_per_elem: 9,
                elem_ids: block.elem_ids.clone(),
                external_elem_ids,
                gauss_coords,
                strains,
                stresses,
            }),
            trial_state,
        })
    }
}

struct BlockEvalOutput {
    is_symmetric: bool,
    recovery: Option<BlockGaussRecovery>,
    trial_state: Option<BlockMaterialState>,
}

fn empty_block_output(
    block_index: usize,
    block: &ElementBlock,
    mat_id: MaterialId,
    gauss_points_per_elem: usize,
    external_elem_ids: Vec<Option<i64>>,
    model: &dyn ConstitutiveModel,
) -> BlockEvalOutput {
    let num_vars = model.state_layout().num_vars();
    BlockEvalOutput {
        is_symmetric: true,
        recovery: Some(BlockGaussRecovery {
            block_index,
            cell_type: block.cell_type,
            property_id: block.property_id,
            material_id: mat_id,
            gauss_points_per_elem,
            elem_ids: Vec::new(),
            external_elem_ids,
            gauss_coords: Vec::new(),
            strains: Vec::new(),
            stresses: Vec::new(),
        }),
        trial_state: Some(BlockMaterialState {
            block_index,
            num_gp: 0,
            num_vars,
            data: Vec::new(),
        }),
    }
}

fn collect_external_ids(case: &CaseIR, block: &ElementBlock) -> Vec<Option<i64>> {
    block
        .elem_ids
        .iter()
        .map(|&eid| case.mesh.external_ids.external_elem_id(eid))
        .collect()
}

#[inline]
fn mat3_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn invert_3x3_sym(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let a = m[0][0];
    let b = m[0][1];
    let c = m[0][2];
    let d = m[1][0];
    let e = m[1][1];
    let f = m[1][2];
    let g = m[2][0];
    let h = m[2][1];
    let i = m[2][2];

    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let det = a * c00 + b * c01 + c * c02;
    let scale = a.abs().max(e.abs()).max(i.abs());
    if !det.is_finite() || scale <= 0.0 || det.abs() <= 1e-24 * scale * scale * scale {
        return None;
    }
    let inv_det = 1.0 / det;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;
    Some([
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ])
}

#[inline]
fn mat3_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

/// Exact Whitney-Pagano / NASTRAN `PCOMP` 2×2 transverse shear stiffness matrix `A_s = S_s^{-1}`.
///
/// Integrates the equilibrium-consistent parabolic through-thickness shear stress distribution
/// `R(z) = -∫_{z_0}^z Q_bar(s) (s I - A^{-1} B) (D^*)^{-1} ds` (with `D^* = D - B A^{-1} B`)
/// against ply transverse shear compliance `G_{s,k}^{-1}` using exact 3-point Gauss-Legendre
/// quadrature per ply (integrating degree-4 polynomials identically).
///
/// - Reduces identically to `(5/6) * G_s * t` for any homogeneous isotropic or rotated orthotropic plate.
/// - Captures soft-core sandwich laminates (`A_s ≈ G_c d^2 / t_c`) and unsymmetric multi-ply layups.
fn compute_whitney_pagano_shear(
    a_mat: &[[f64; 3]; 3],
    b_mat: &[[f64; 3]; 3],
    d_mat: &[[f64; 3]; 3],
    plies: &[(f64, f64, [[f64; 3]; 3], [[f64; 2]; 2])],
) -> Option<[[f64; 2]; 2]> {
    let inv_a = invert_3x3_sym(a_mat)?;
    let a_inv_b = mat3_mul(&inv_a, b_mat);
    let b_ainv_b = mat3_mul(b_mat, &a_inv_b);
    let mut d_star = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            d_star[i][j] = d_mat[i][j] - b_ainv_b[i][j];
        }
    }
    let inv_d = invert_3x3_sym(&d_star)?;
    let a_inv_b_inv_d = mat3_mul(&a_inv_b, &inv_d);

    const GL_X: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
    const GL_W: [f64; 3] = [5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0];

    let mut r_prev = [[0.0; 3]; 3];
    let mut s_s = [[0.0; 2]; 2];

    for &(z_bot, z_top, ref q_bar, ref gs_bar) in plies {
        let det_gs = gs_bar[0][0] * gs_bar[1][1] - gs_bar[0][1] * gs_bar[1][0];
        let gs_scale = gs_bar[0][0].abs().max(gs_bar[1][1].abs());
        if !det_gs.is_finite() || gs_scale <= 0.0 || det_gs <= 1e-24 * gs_scale * gs_scale {
            return None;
        }
        let inv_gs = [
            [gs_bar[1][1] / det_gs, -gs_bar[0][1] / det_gs],
            [-gs_bar[1][0] / det_gs, gs_bar[0][0] / det_gs],
        ];
        let m_k = mat3_mul(q_bar, &inv_d);
        let n_k = mat3_mul(q_bar, &a_inv_b_inv_d);

        let half = 0.5 * (z_top - z_bot);
        let mid = 0.5 * (z_top + z_bot);
        for (&xi, &wt) in GL_X.iter().zip(GL_W.iter()) {
            let z = mid + half * xi;
            let c1 = 0.5 * (z * z - z_bot * z_bot);
            let c0 = z - z_bot;
            // T(z) = [[R_{0,0}, R_{2,1}], [R_{2,0}, R_{1,1}]]
            let t00 = r_prev[0][0] - (c1 * m_k[0][0] - c0 * n_k[0][0]);
            let t01 = r_prev[2][1] - (c1 * m_k[2][1] - c0 * n_k[2][1]);
            let t10 = r_prev[2][0] - (c1 * m_k[2][0] - c0 * n_k[2][0]);
            let t11 = r_prev[1][1] - (c1 * m_k[1][1] - c0 * n_k[1][1]);
            let t = [[t00, t01], [t10, t11]];

            let mut inv_gs_t = [[0.0; 2]; 2];
            for r in 0..2 {
                for c in 0..2 {
                    inv_gs_t[r][c] = inv_gs[r][0] * t[0][c] + inv_gs[r][1] * t[1][c];
                }
            }
            let w_z = half * wt;
            for i in 0..2 {
                for j in 0..2 {
                    s_s[i][j] += w_z * (t[0][i] * inv_gs_t[0][j] + t[1][i] * inv_gs_t[1][j]);
                }
            }
        }

        let c1_top = 0.5 * (z_top * z_top - z_bot * z_bot);
        let c0_top = z_top - z_bot;
        for i in 0..3 {
            for j in 0..3 {
                r_prev[i][j] -= c1_top * m_k[i][j] - c0_top * n_k[i][j];
            }
        }
    }

    let off = 0.5 * (s_s[0][1] + s_s[1][0]);
    s_s[0][1] = off;
    s_s[1][0] = off;
    let det_s = s_s[0][0] * s_s[1][1] - s_s[0][1] * s_s[1][0];
    let s_scale = s_s[0][0].abs().max(s_s[1][1].abs());
    if !det_s.is_finite() || s_scale <= 0.0 || det_s <= 1e-24 * s_scale * s_scale {
        return None;
    }
    let a_s = [
        [s_s[1][1] / det_s, -s_s[0][1] / det_s],
        [-s_s[1][0] / det_s, s_s[0][0] / det_s],
    ];
    if a_s[0][0] > 0.0 && a_s[1][1] > 0.0 && a_s.iter().flatten().all(|v| v.is_finite()) {
        Some(a_s)
    } else {
        None
    }
}

fn resolve_thermal_context<'a>(
    case: &'a CaseIR,
    temp_load_set_id: Option<u32>,
    temp_init_set_id: Option<u32>,
) -> KernelResult<Option<ThermalContext<'a>>> {
    let Some(load_id) = temp_load_set_id else {
        return Ok(None);
    };
    let load_set = case.thermal_load_sets.get(&load_id).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("ThermalLoadSet {load_id} not found in CaseIR"),
        )
    })?;
    let init_set = match temp_init_set_id {
        Some(init_id) => Some(case.thermal_load_sets.get(&init_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Initial ThermalLoadSet {init_id} not found in CaseIR"),
            )
        })?),
        None => None,
    };
    Ok(Some(ThermalContext { load_set, init_set }))
}

fn resolve_block_material_frame(
    case: &CaseIR,
    block: &ElementBlock,
) -> KernelResult<Option<LocalFrame>> {
    let Some(fid) = block.material_frame_id else {
        return Ok(None);
    };
    if fid == FrameId(0) {
        return Ok(None);
    }
    let frame = *case.mesh.frames.get(&fid).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("ElementBlock material_frame_id references missing {:?}", fid),
        )
    })?;
    Ok(Some(frame))
}

fn resolve_line2_delta_t(
    nodes: &[NodeId],
    mat_tref: f64,
    thermal_ctx: Option<&ThermalContext<'_>>,
) -> f64 {
    let Some(tctx) = thermal_ctx else {
        return 0.0;
    };
    let mut sum = 0.0;
    let mut count = 0;
    for &nid in nodes.iter().take(2) {
        if let Some(t_load) = tctx.load_set.node_temp(nid) {
            let t_ref = tctx
                .init_set
                .and_then(|is| is.node_temp(nid))
                .unwrap_or(mat_tref);
            sum += t_load - t_ref;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        sum / (count as f64)
    }
}

fn build_shell_elem_thermal<const N: usize>(
    elem_id: ElemId,
    nodes: &[NodeId],
    thermal_ctx: Option<&ThermalContext<'_>>,
) -> Option<ShellElemThermal<N>> {
    let tctx = thermal_ctx?;
    let tempp1 = tctx.load_set.shell_temp_gradients.get(&elem_id).copied();
    let mut t_nodes_arr = [0.0; N];
    let mut has_any_node_t = false;
    for a in 0..N {
        if let Some(tv) = tctx.load_set.node_temp(nodes[a]) {
            t_nodes_arr[a] = tv;
            has_any_node_t = true;
        }
    }
    let t_nodes = if has_any_node_t {
        Some(t_nodes_arr)
    } else {
        None
    };
    if tempp1.is_none() && t_nodes.is_none() {
        return None;
    }
    let t_init_nodes = tctx.init_set.and_then(|is| {
        let mut init_arr = [0.0; N];
        let mut has_any = false;
        for a in 0..N {
            if let Some(ti) = is.node_temp(nodes[a]) {
                init_arr[a] = ti;
                has_any = true;
            }
        }
        has_any.then_some(init_arr)
    });
    Some(ShellElemThermal {
        t_nodes,
        t_init_nodes,
        tempp1,
    })
}

fn compute_block_gp_delta_t(
    block: &ElementBlock,
    mat_tref: f64,
    thermal_ctx: &ThermalContext<'_>,
) -> Vec<f64> {
    let num_elems = block.num_elems();
    let gpe = gauss_points_per_cell(block.cell_type);
    let mut out = vec![0.0; num_elems * gpe];

    let node_dt = |nid: NodeId| -> f64 {
        match thermal_ctx.load_set.node_temp(nid) {
            Some(t_load) => {
                let t_ref = thermal_ctx
                    .init_set
                    .and_then(|is| is.node_temp(nid))
                    .unwrap_or(mat_tref);
                t_load - t_ref
            }
            None => 0.0,
        }
    };

    match block.cell_type {
        CellType::Tri3 => {
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                out[e] = (node_dt(ns[0]) + node_dt(ns[1]) + node_dt(ns[2])) / 3.0;
            }
        }
        CellType::Tri6 => {
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                let mut dts = [0.0; 6];
                for a in 0..6 {
                    dts[a] = node_dt(ns[a]);
                }
                for (gp, &(r, s)) in TRI6_GAUSS_POINTS.iter().enumerate() {
                    let sh = tri6_shape(r, s);
                    out[3 * e + gp] = (0..6).map(|a| sh.n[a] * dts[a]).sum();
                }
            }
        }
        CellType::Quad4 => {
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                let dts = [node_dt(ns[0]), node_dt(ns[1]), node_dt(ns[2]), node_dt(ns[3])];
                for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
                    let s = quad4_shape(xi, eta);
                    out[4 * e + gp] = (0..4).map(|a| s.n[a] * dts[a]).sum();
                }
            }
        }
        CellType::Quad8 => {
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                let mut dts = [0.0; 8];
                for a in 0..8 {
                    dts[a] = node_dt(ns[a]);
                }
                for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
                    let s = quad8_shape(xi, eta);
                    out[9 * e + gp] = (0..8).map(|a| s.n[a] * dts[a]).sum();
                }
            }
        }
        CellType::Tet4 => {
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                out[e] = 0.25 * (node_dt(ns[0]) + node_dt(ns[1]) + node_dt(ns[2]) + node_dt(ns[3]));
            }
        }
        CellType::Tet10 => {
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                let mut dts = [0.0; 10];
                for a in 0..10 {
                    dts[a] = node_dt(ns[a]);
                }
                for (gp, &[xi, eta, zeta]) in TET10_GAUSS_POINTS.iter().enumerate() {
                    let s = tet10_shape(xi, eta, zeta);
                    out[4 * e + gp] = (0..10).map(|a| s.n[a] * dts[a]).sum();
                }
            }
        }
        CellType::Hex8 => {
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                let mut dts = [0.0; 8];
                for a in 0..8 {
                    dts[a] = node_dt(ns[a]);
                }
                for (gp, &[xi, eta, zeta]) in HEX8_GAUSS_POINTS.iter().enumerate() {
                    let s = hex8_shape(xi, eta, zeta);
                    out[8 * e + gp] = (0..8).map(|a| s.n[a] * dts[a]).sum();
                }
            }
        }
        CellType::Hex20 => {
            let (gps, _) = hex20_gauss_rule();
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                let mut dts = [0.0; 20];
                for a in 0..20 {
                    dts[a] = node_dt(ns[a]);
                }
                for (gp, &[xi, eta, zeta]) in gps.iter().enumerate() {
                    let s = hex20_shape(xi, eta, zeta);
                    out[27 * e + gp] = (0..20).map(|a| s.n[a] * dts[a]).sum();
                }
            }
        }
        CellType::Wedge6 => {
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                let mut dts = [0.0; 6];
                for a in 0..6 {
                    dts[a] = node_dt(ns[a]);
                }
                for (gp, &[r, s_coord, zeta]) in WEDGE6_GAUSS_POINTS.iter().enumerate() {
                    let sh = wedge6_shape(r, s_coord, zeta);
                    out[6 * e + gp] = (0..6).map(|a| sh.n[a] * dts[a]).sum();
                }
            }
        }
        CellType::Wedge15 => {
            let rule = wedge15_gauss_rule();
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                let mut dts = [0.0; 15];
                for a in 0..15 {
                    dts[a] = node_dt(ns[a]);
                }
                for (gp, &([r, s_coord, zeta], _)) in rule.iter().enumerate() {
                    let sh = wedge15_shape(r, s_coord, zeta);
                    out[21 * e + gp] = (0..15).map(|a| sh.n[a] * dts[a]).sum();
                }
            }
        }
        CellType::Pyramid5 => {
            for e in 0..num_elems {
                let ns = block.nodes_of(e);
                let mut dts = [0.0; 5];
                for a in 0..5 {
                    dts[a] = node_dt(ns[a]);
                }
                for (gp, &[u, v, zeta]) in PYRAMID5_GAUSS_POINTS.iter().enumerate() {
                    let sh = pyramid5_shape(u, v, zeta);
                    out[8 * e + gp] = (0..5).map(|a| sh.n[a] * dts[a]).sum();
                }
            }
        }
        CellType::Line2 => {}
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn eval_constitutive_block(
    case: &CaseIR,
    mat_id: MaterialId,
    model: &dyn ConstitutiveModel,
    mode: AnalysisMode,
    gauss_coords: &[[f64; 3]],
    strains: &[EngineeringStrain],
    committed_block: Option<&BlockMaterialState>,
    block_index: usize,
    block: &ElementBlock,
    external_elem_ids: &[Option<i64>],
    thermal_ctx: Option<&ThermalContext<'_>>,
    need_tangent: bool,
) -> KernelResult<(Vec<Stress>, Option<Vec<[f64; 36]>>, Option<BlockMaterialState>)> {
    let gp_per_elem = gauss_points_per_cell(block.cell_type);
    let num_gp = strains.len();
    let num_vars = model.state_layout().num_vars();

    let committed_slice = match committed_block {
        Some(cb) => {
            if cb.num_gp != num_gp || cb.num_vars != num_vars || cb.data.len() != num_vars * num_gp {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "Block {block_index} committed_state mismatch: got ({} gp, {} vars, len {}), expected ({} gp, {} vars, len {})",
                        cb.num_gp,
                        cb.num_vars,
                        cb.data.len(),
                        num_gp,
                        num_vars,
                        num_vars * num_gp
                    ),
                ));
            }
            if num_vars == 0 {
                None
            } else {
                Some(cb.data.as_slice())
            }
        }
        None => None,
    };

    let mat_spec = case.materials.get(&mat_id);
    let alpha_voigt = mat_spec
        .map(|m| m.thermal_expansion_voigt())
        .unwrap_or([0.0; 6]);
    let mat_tref = mat_spec.map(|m| m.tref()).unwrap_or(0.0);
    let has_alpha = alpha_voigt.iter().any(|&v| v != 0.0);
    let gp_dt: Option<Vec<f64>> = if has_alpha {
        thermal_ctx.map(|tctx| compute_block_gp_delta_t(block, mat_tref, tctx))
    } else {
        None
    };

    let cordm_frame = resolve_block_material_frame(case, block)?;
    let has_2d_orient = !block.shell_mat_orient.is_empty() && block.cell_type.dimension() == 2;

    // Optional per-GP local basis (from 3D PSOLID.CORDM or 2D element THETA/MCID).
    let gp_bases: Option<Vec<[[f64; 3]; 3]>> = if let Some(frame) = cordm_frame {
        Some(gauss_coords.iter().map(|&pt| frame.basis_at(pt)).collect())
    } else if has_2d_orient {
        let mut bases = Vec::with_capacity(num_gp);
        let xy_frame = crate::shell::ShellFrame {
            origin: [0.0; 3],
            basis: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        };
        for e in 0..block.num_elems() {
            let ns = block.nodes_of(e);
            let p0 = case.mesh.coords[ns[0].0];
            let p1 = case.mesh.coords[ns[1].0];
            let edge01 = [p1[0] - p0[0], p1[1] - p0[1]];
            let mut f = xy_frame;
            f.origin = p0;
            let theta = shell_element_theta_rad(
                &f,
                edge01,
                block.shell_orient_of(e),
                &case.mesh.frames,
            )?;
            let (s, c) = theta.sin_cos();
            let basis = [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]];
            for _ in 0..gp_per_elem {
                bases.push(basis);
            }
        }
        Some(bases)
    } else {
        None
    };

    // For PlaneStrain with out-of-plane thermal expansion (α_zz != 0), evaluate via Solid3D
    // so ε_zz_el = -α_zz ΔT produces exact σ_xx/σ_yy Poisson restraint and exact σ_zz!
    let eval_mode = if matches!(mode, AnalysisMode::PlaneStrain)
        && gp_dt.is_some()
        && alpha_voigt[2] != 0.0
        && matches!(model.id(), "mat.elastic" | "mat.anisotropic3d")
    {
        AnalysisMode::Solid3D
    } else {
        mode
    };

    let modified_strains: Option<Vec<EngineeringStrain>> =
        if gp_bases.is_some() || gp_dt.is_some() {
            let mut buf = Vec::with_capacity(num_gp);
            for gp in 0..num_gp {
                let mut e_loc = if let Some(ref bases) = gp_bases {
                    rotate_strain_3d_global_to_local(strains[gp], &bases[gp])
                } else {
                    strains[gp]
                };
                if let Some(ref dts) = gp_dt {
                    let dt = dts[gp];
                    if dt != 0.0 {
                        for k in 0..6 {
                            e_loc.0[k] -= alpha_voigt[k] * dt;
                        }
                    }
                }
                buf.push(e_loc);
            }
            Some(buf)
        } else {
            None
        };
    let eval_strains: &[EngineeringStrain] = modified_strains.as_deref().unwrap_or(strains);

    let mut stresses = vec![Stress::ZERO; num_gp];
    let mut tangents = need_tangent.then(|| vec![[0.0; 36]; num_gp]);
    let mut trial_buf = committed_block.map(|_| vec![0.0; num_vars * num_gp]);

    let input = ConstitutiveBatchInput {
        mode: eval_mode,
        strains: eval_strains,
        committed_state: committed_slice,
    };
    let mut output = ConstitutiveBatchOutput {
        stresses: &mut stresses,
        tangents: tangents.as_deref_mut(),
        trial_state: if num_vars == 0 {
            None
        } else {
            trial_buf.as_deref_mut()
        },
    };
    model.evaluate_batch(&input, &mut output).map_err(|mut err| {
        if let Some(pt_idx) = err.context.get("point_index").and_then(|v| v.as_u64()) {
            let pt = pt_idx as usize;
            let local_e = pt / gp_per_elem;
            let local_gp = pt % gp_per_elem;
            if let Some(&eid) = block.elem_ids.get(local_e) {
                err = err
                    .with_context_usize("elem_id", eid.0)
                    .with_context_usize("gp_id", local_gp);
                if let Some(Some(ext_id)) = external_elem_ids.get(local_e) {
                    err = err.with_context_i64("external_elem_id", *ext_id);
                }
            }
        }
        err
    })?;

    if let Some(ref bases) = gp_bases {
        for gp in 0..num_gp {
            stresses[gp] = rotate_stress_3d_local_to_global(stresses[gp], &bases[gp]);
        }
        if let Some(ref mut t_vec) = tangents {
            for gp in 0..num_gp {
                t_vec[gp] = rotate_stiffness_3d(&t_vec[gp], &bases[gp]);
            }
        }
    }

    if case.has_initial_stresses() {
        let init_map = case.initial_stresses();
        for (local_e, &eid) in block.elem_ids.iter().enumerate() {
            if let Some(sig0) = init_map.get(&eid) {
                let base = local_e * gp_per_elem;
                for g in 0..gp_per_elem {
                    for k in 0..6 {
                        stresses[base + g].0[k] += sig0.0[k];
                    }
                }
            }
        }
    }

    if let Some((gp_idx, _)) = stresses
        .iter()
        .enumerate()
        .find(|(_, s)| s.0.iter().any(|v| !v.is_finite()))
    {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            format!(
                "Constitutive model '{}' returned non-finite stress at block {block_index} Gauss point {gp_idx}",
                model.id()
            ),
        ));
    }

    let trial_state = trial_buf.map(|data| BlockMaterialState {
        block_index,
        num_gp,
        num_vars,
        data,
    });
    Ok((stresses, tangents, trial_state))
}

fn validate_displacement_vec(u: &[f64], n_dofs: usize) -> KernelResult<()> {
    if u.len() != n_dofs {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!(
                "Displacement vector length {} != PhysicalSystem DOF count {}",
                u.len(),
                n_dofs
            ),
        ));
    }
    if u.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite displacement entry passed to FEM evaluator",
        ));
    }
    Ok(())
}

fn validate_body_force(bf: [f64; 3]) -> KernelResult<()> {
    if bf.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite body force entry in LoadSet",
        ));
    }
    Ok(())
}

fn estimate_triplet_capacity_for_case(case: &CaseIR, storage: MatrixStorage) -> usize {
    case.mesh
        .blocks
        .iter()
        .map(|b| {
            let dof_per_node = match case.properties.get(&b.property_id).map(|p| &p.section) {
                Some(SectionSpec::Shell { .. })
                | Some(SectionSpec::CompositeShell { .. })
                | Some(SectionSpec::Beam { .. }) => 6,
                Some(SectionSpec::Rod {
                    torsional_constant, ..
                }) => {
                    if *torsional_constant > 0.0 {
                        6
                    } else {
                        3
                    }
                }
                _ => b.cell_type.dimension(),
            };
            let edofs = b.cell_type.num_nodes() * dof_per_node;
            let per_elem = match storage {
                MatrixStorage::General => edofs * edofs,
                MatrixStorage::SymmetricLower | MatrixStorage::SymmetricUpper => {
                    edofs * (edofs + 1) / 2
                }
            };
            b.num_elems() * per_elem
        })
        .sum::<usize>()
        + case.springs.len() * 16
        + case.bushings.len() * 144
}

#[inline]
fn gather_dofs<const N: usize>(u: &[f64], dofs: &[usize; N]) -> [f64; N] {
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = u[dofs[i]];
    }
    out
}

fn resolve_2d_section(
    case: &CaseIR,
    property_id: PropertyId,
    cell_type: CellType,
) -> KernelResult<(AnalysisMode, f64, MaterialId)> {
    let prop = case.properties.get(&property_id).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Missing PropertySpec for {:?}", property_id),
        )
    })?;

    match &prop.section {
        SectionSpec::Solid2DPlaneStress { thickness } => {
            let thickness = *thickness;
            if !thickness.is_finite() || thickness <= 0.0 {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "Property {:?} has invalid plane-stress thickness {}",
                        property_id, thickness
                    ),
                ));
            }
            Ok((
                AnalysisMode::PlaneStress { thickness },
                thickness,
                prop.material_id,
            ))
        }
        SectionSpec::Solid2DPlaneStrain => Ok((AnalysisMode::PlaneStrain, 1.0, prop.material_id)),
        SectionSpec::Solid2DPlaneStrainThick { thickness } => {
            let thickness = *thickness;
            if !thickness.is_finite() || thickness <= 0.0 {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "Property {:?} has invalid plane-strain thickness {}",
                        property_id, thickness
                    ),
                ));
            }
            Ok((AnalysisMode::PlaneStrain, thickness, prop.material_id))
        }
        other => Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::UnsupportedElement,
            format!(
                "{:?} requires Solid2DPlaneStress or Solid2DPlaneStrain section, got {:?}",
                cell_type, other
            ),
        )),
    }
}

fn resolve_solid3d_section(
    case: &CaseIR,
    property_id: PropertyId,
    cell_type: CellType,
) -> KernelResult<MaterialId> {
    let prop = case.properties.get(&property_id).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Missing PropertySpec for {:?}", property_id),
        )
    })?;
    match &prop.section {
        SectionSpec::Solid3D => Ok(prop.material_id),
        other => Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::UnsupportedElement,
            format!("{:?} requires SectionSpec::Solid3D, got {:?}", cell_type, other),
        )),
    }
}

fn node_coords_2d<const N: usize>(mesh: &MeshIR, nodes: &[NodeId]) -> [[f64; 2]; N] {
    let mut out = [[0.0; 2]; N];
    for a in 0..N {
        out[a] = [mesh.coords[nodes[a].0][0], mesh.coords[nodes[a].0][1]];
    }
    out
}

fn node_coords_3d<const N: usize>(mesh: &MeshIR, nodes: &[NodeId]) -> [[f64; 3]; N] {
    let mut out = [[0.0; 3]; N];
    for a in 0..N {
        out[a] = mesh.coords[nodes[a].0];
    }
    out
}

fn solid2d_elem_dofs<const NODES: usize, const DOFS: usize>(
    layout: &DofLayout,
    nodes: &[NodeId],
) -> KernelResult<[usize; DOFS]> {
    debug_assert_eq!(NODES * 2, DOFS);
    let mut dofs = [0usize; DOFS];
    for a in 0..NODES {
        dofs[2 * a] = layout.node_dof(nodes[a], DofKind::Tx).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing Tx DOF for {:?}", nodes[a]),
            )
        })?;
        dofs[2 * a + 1] = layout.node_dof(nodes[a], DofKind::Ty).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing Ty DOF for {:?}", nodes[a]),
            )
        })?;
    }
    Ok(dofs)
}

fn solid3d_elem_dofs<const NODES: usize, const DOFS: usize>(
    layout: &DofLayout,
    nodes: &[NodeId],
) -> KernelResult<[usize; DOFS]> {
    debug_assert_eq!(NODES * 3, DOFS);
    let mut dofs = [0usize; DOFS];
    for a in 0..NODES {
        dofs[3 * a] = layout.node_dof(nodes[a], DofKind::Tx).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing Tx DOF for {:?}", nodes[a]),
            )
        })?;
        dofs[3 * a + 1] = layout.node_dof(nodes[a], DofKind::Ty).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing Ty DOF for {:?}", nodes[a]),
            )
        })?;
        dofs[3 * a + 2] = layout.node_dof(nodes[a], DofKind::Tz).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing Tz DOF for {:?}", nodes[a]),
            )
        })?;
    }
    Ok(dofs)
}

fn shell_elem_dofs<const NODES: usize, const DOFS: usize>(
    layout: &DofLayout,
    nodes: &[NodeId],
) -> KernelResult<[usize; DOFS]> {
    debug_assert_eq!(NODES * 6, DOFS);
    const KINDS: [DofKind; 6] = [
        DofKind::Tx,
        DofKind::Ty,
        DofKind::Tz,
        DofKind::Rx,
        DofKind::Ry,
        DofKind::Rz,
    ];
    let mut dofs = [0usize; DOFS];
    for a in 0..NODES {
        for (k, &dk) in KINDS.iter().enumerate() {
            dofs[6 * a + k] = layout.node_dof(nodes[a], dk).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing {:?} DOF for shell {:?}", dk, nodes[a]),
                )
            })?;
        }
    }
    Ok(dofs)
}

impl FemAssembler {
    fn assemble_nodal_and_surface_loads(
        &self,
        case: &CaseIR,
        layout: &DofLayout,
        elem_lookup: &HashMap<ElemId, (usize, usize)>,
        load_set: &LoadSet,
        f_ext: &mut [f64],
    ) -> KernelResult<()> {
        for nl in &load_set.nodal_loads {
            if !nl.value.is_finite() {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    "Non-finite nodal load value",
                ));
            }
            let dof = layout.node_dof(nl.node, nl.dof).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("NodalLoad references inactive DOF ({:?}, {:?})", nl.node, nl.dof),
                )
            })?;
            f_ext[dof] += nl.value;
        }

        for tr in &load_set.tractions {
            if tr.traction.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    "Non-finite surface traction entry",
                ));
            }
            let &(b_idx, local_idx) = elem_lookup.get(&tr.elem).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("SurfaceTraction references unknown {:?}", tr.elem),
                )
            })?;
            let block = &case.mesh.blocks[b_idx];
            let nodes = block.nodes_of(local_idx);
            let is_shell = case
                .properties
                .get(&block.property_id)
                .map(|p| p.section.is_shell())
                .unwrap_or(false);

            if is_shell {
                let (mat, _) = self.resolve_shell_constitutive(case, block.property_id)?;
                let ext_id = case.mesh.external_ids.external_elem_id(tr.elem);
                match block.cell_type {
                    CellType::Tri3 => {
                        let dofs = shell_elem_dofs::<3, 18>(layout, nodes)?;
                        let coords = node_coords_3d::<3>(&case.mesh, nodes);
                        let geom = tri3_shell_geometry(&coords, Some(tr.elem), ext_id)?;
                        let fe = tri3_shell_surface_traction(&geom, &mat, &[tr.traction; 3]);
                        for a in 0..18 {
                            f_ext[dofs[a]] += fe[a];
                        }
                    }
                    CellType::Tri6 => {
                        let dofs = shell_elem_dofs::<6, 36>(layout, nodes)?;
                        let coords = node_coords_3d::<6>(&case.mesh, nodes);
                        let geom = tri6_shell_geometry(&coords, Some(tr.elem), ext_id)?;
                        let fe = tri6_shell_surface_traction(&geom, &mat, &[tr.traction; 3]);
                        for a in 0..36 {
                            f_ext[dofs[a]] += fe[a];
                        }
                    }
                    CellType::Quad4 => {
                        let dofs = shell_elem_dofs::<4, 24>(layout, nodes)?;
                        let coords = node_coords_3d::<4>(&case.mesh, nodes);
                        let geom = quad4_shell_geometry(&coords, Some(tr.elem), ext_id)?;
                        let fe = quad4_shell_surface_traction(&coords, &geom, &mat, &[tr.traction; 4]);
                        for a in 0..24 {
                            f_ext[dofs[a]] += fe[a];
                        }
                    }
                    CellType::Quad8 => {
                        let dofs = shell_elem_dofs::<8, 48>(layout, nodes)?;
                        let coords = node_coords_3d::<8>(&case.mesh, nodes);
                        let geom = quad8_shell_geometry(&coords, Some(tr.elem), ext_id)?;
                        let fe = quad8_shell_surface_traction(&coords, &geom, &mat, &[tr.traction; 4]);
                        for a in 0..48 {
                            f_ext[dofs[a]] += fe[a];
                        }
                    }
                    other => {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::UnsupportedElement,
                            format!("Shell surface traction unsupported for {:?}", other),
                        ));
                    }
                }
                continue;
            }

            let faces = block.cell_type.canonical_faces();
            let face = faces.get(tr.face_idx).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "SurfaceTraction face_idx {} out of range for {:?}",
                        tr.face_idx, block.cell_type
                    ),
                )
            })?;

            match block.cell_type {
                CellType::Line2 => {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::UnsupportedElement,
                        "SurfaceTraction is not supported on 1D CellType::Line2 elements (use line_loads)",
                    ));
                }
                CellType::Tri3 | CellType::Quad4 => {
                    let (_, thickness, _) =
                        resolve_2d_section(case, block.property_id, block.cell_type)?;
                    let f_nodes = [nodes[face[0]], nodes[face[1]]];
                    let p0 = [case.mesh.coords[f_nodes[0].0][0], case.mesh.coords[f_nodes[0].0][1]];
                    let p1 = [case.mesh.coords[f_nodes[1].0][0], case.mesh.coords[f_nodes[1].0][1]];
                    let fe = quad4_edge_traction_uniform(
                        p0,
                        p1,
                        [tr.traction[0], tr.traction[1]],
                        thickness,
                    )?;
                    scatter_face_forces_2d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Tri6 => {
                    let (_, thickness, _) =
                        resolve_2d_section(case, block.property_id, block.cell_type)?;
                    let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                    let coords = [
                        [case.mesh.coords[f_nodes[0].0][0], case.mesh.coords[f_nodes[0].0][1]],
                        [case.mesh.coords[f_nodes[1].0][0], case.mesh.coords[f_nodes[1].0][1]],
                        [case.mesh.coords[f_nodes[2].0][0], case.mesh.coords[f_nodes[2].0][1]],
                    ];
                    let fe = tri6_edge_traction_uniform(
                        coords,
                        [tr.traction[0], tr.traction[1]],
                        thickness,
                    )?;
                    scatter_face_forces_2d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Quad8 => {
                    let (_, thickness, _) =
                        resolve_2d_section(case, block.property_id, block.cell_type)?;
                    let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                    let coords = [
                        [case.mesh.coords[f_nodes[0].0][0], case.mesh.coords[f_nodes[0].0][1]],
                        [case.mesh.coords[f_nodes[1].0][0], case.mesh.coords[f_nodes[1].0][1]],
                        [case.mesh.coords[f_nodes[2].0][0], case.mesh.coords[f_nodes[2].0][1]],
                    ];
                    let fe = quad8_edge_traction_uniform(
                        &coords,
                        [tr.traction[0], tr.traction[1]],
                        thickness,
                    )?;
                    scatter_face_forces_2d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Tet4 => {
                    let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                    let fe = tri3_face_traction_uniform(
                        case.mesh.coords[f_nodes[0].0],
                        case.mesh.coords[f_nodes[1].0],
                        case.mesh.coords[f_nodes[2].0],
                        tr.traction,
                    )?;
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Tet10 => {
                    let f_nodes = [
                        nodes[face[0]],
                        nodes[face[1]],
                        nodes[face[2]],
                        nodes[face[3]],
                        nodes[face[4]],
                        nodes[face[5]],
                    ];
                    let coords = node_coords_3d::<6>(&case.mesh, &f_nodes);
                    let fe = tri6_face_traction_uniform(&coords, tr.traction)?;
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Hex8 => {
                    let f_nodes = [
                        nodes[face[0]],
                        nodes[face[1]],
                        nodes[face[2]],
                        nodes[face[3]],
                    ];
                    let coords = node_coords_3d::<4>(&case.mesh, &f_nodes);
                    let fe = quad4_face_3d_traction_uniform(&coords, tr.traction)?;
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Hex20 => {
                    let f_nodes = [
                        nodes[face[0]],
                        nodes[face[1]],
                        nodes[face[2]],
                        nodes[face[3]],
                        nodes[face[4]],
                        nodes[face[5]],
                        nodes[face[6]],
                        nodes[face[7]],
                    ];
                    let coords = node_coords_3d::<8>(&case.mesh, &f_nodes);
                    let fe = quad8_face_3d_traction_uniform(&coords, tr.traction)?;
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Wedge6 | CellType::Pyramid5 => match face.len() {
                    3 => {
                        let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                        let fe = tri3_face_traction_uniform(
                            case.mesh.coords[f_nodes[0].0],
                            case.mesh.coords[f_nodes[1].0],
                            case.mesh.coords[f_nodes[2].0],
                            tr.traction,
                        )?;
                        scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                    }
                    4 => {
                        let f_nodes = [
                            nodes[face[0]],
                            nodes[face[1]],
                            nodes[face[2]],
                            nodes[face[3]],
                        ];
                        let coords = node_coords_3d::<4>(&case.mesh, &f_nodes);
                        let fe = quad4_face_3d_traction_uniform(&coords, tr.traction)?;
                        scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                    }
                    other => {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!("Unexpected face node count {other} for {:?}", block.cell_type),
                        ));
                    }
                },
                CellType::Wedge15 => match face.len() {
                    6 => {
                        let f_nodes = [
                            nodes[face[0]],
                            nodes[face[1]],
                            nodes[face[2]],
                            nodes[face[3]],
                            nodes[face[4]],
                            nodes[face[5]],
                        ];
                        let coords = node_coords_3d::<6>(&case.mesh, &f_nodes);
                        let fe = tri6_face_traction_uniform(&coords, tr.traction)?;
                        scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                    }
                    8 => {
                        let f_nodes = [
                            nodes[face[0]],
                            nodes[face[1]],
                            nodes[face[2]],
                            nodes[face[3]],
                            nodes[face[4]],
                            nodes[face[5]],
                            nodes[face[6]],
                            nodes[face[7]],
                        ];
                        let coords = node_coords_3d::<8>(&case.mesh, &f_nodes);
                        let fe = quad8_face_3d_traction_uniform(&coords, tr.traction)?;
                        scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                    }
                    other => {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!("Unexpected face node count {other} for Wedge15"),
                        ));
                    }
                },
            }
        }

        for vtr in &load_set.varying_tractions {
            if vtr
                .corner_tractions
                .iter()
                .any(|t| t.iter().any(|v| !v.is_finite()))
            {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    "Non-finite varying surface traction entry",
                ));
            }
            let &(b_idx, local_idx) = elem_lookup.get(&vtr.elem).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("VaryingSurfaceTraction references unknown {:?}", vtr.elem),
                )
            })?;
            let block = &case.mesh.blocks[b_idx];
            let nodes = block.nodes_of(local_idx);
            let is_shell = case
                .properties
                .get(&block.property_id)
                .map(|p| p.section.is_shell())
                .unwrap_or(false);

            if is_shell {
                let (mat, _) = self.resolve_shell_constitutive(case, block.property_id)?;
                let ext_id = case.mesh.external_ids.external_elem_id(vtr.elem);
                match block.cell_type {
                    CellType::Tri3 => {
                        if vtr.corner_tractions.len() != 3 {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "VaryingSurfaceTraction on Tri3 shell expects 3 corner tractions, got {}",
                                    vtr.corner_tractions.len()
                                ),
                            ));
                        }
                        let dofs = shell_elem_dofs::<3, 18>(layout, nodes)?;
                        let coords = node_coords_3d::<3>(&case.mesh, nodes);
                        let geom = tri3_shell_geometry(&coords, Some(vtr.elem), ext_id)?;
                        let fe = tri3_shell_surface_traction(
                            &geom,
                            &mat,
                            &[
                                vtr.corner_tractions[0],
                                vtr.corner_tractions[1],
                                vtr.corner_tractions[2],
                            ],
                        );
                        for a in 0..18 {
                            f_ext[dofs[a]] += fe[a];
                        }
                    }
                    CellType::Tri6 => {
                        if vtr.corner_tractions.len() != 3 && vtr.corner_tractions.len() != 6 {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "VaryingSurfaceTraction on Tri6 shell expects 3 or 6 tractions, got {}",
                                    vtr.corner_tractions.len()
                                ),
                            ));
                        }
                        let dofs = shell_elem_dofs::<6, 36>(layout, nodes)?;
                        let coords = node_coords_3d::<6>(&case.mesh, nodes);
                        let geom = tri6_shell_geometry(&coords, Some(vtr.elem), ext_id)?;
                        let fe =
                            tri6_shell_surface_traction(&geom, &mat, &vtr.corner_tractions);
                        for a in 0..36 {
                            f_ext[dofs[a]] += fe[a];
                        }
                    }
                    CellType::Quad4 => {
                        if vtr.corner_tractions.len() != 4 {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "VaryingSurfaceTraction on Quad4 shell expects 4 corner tractions, got {}",
                                    vtr.corner_tractions.len()
                                ),
                            ));
                        }
                        let dofs = shell_elem_dofs::<4, 24>(layout, nodes)?;
                        let coords = node_coords_3d::<4>(&case.mesh, nodes);
                        let geom = quad4_shell_geometry(&coords, Some(vtr.elem), ext_id)?;
                        let fe = quad4_shell_surface_traction(
                            &coords,
                            &geom,
                            &mat,
                            &[
                                vtr.corner_tractions[0],
                                vtr.corner_tractions[1],
                                vtr.corner_tractions[2],
                                vtr.corner_tractions[3],
                            ],
                        );
                        for a in 0..24 {
                            f_ext[dofs[a]] += fe[a];
                        }
                    }
                    CellType::Quad8 => {
                        if vtr.corner_tractions.len() != 4 && vtr.corner_tractions.len() != 8 {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "VaryingSurfaceTraction on Quad8 shell expects 4 or 8 tractions, got {}",
                                    vtr.corner_tractions.len()
                                ),
                            ));
                        }
                        let dofs = shell_elem_dofs::<8, 48>(layout, nodes)?;
                        let coords = node_coords_3d::<8>(&case.mesh, nodes);
                        let geom = quad8_shell_geometry(&coords, Some(vtr.elem), ext_id)?;
                        let fe = quad8_shell_surface_traction(
                            &coords,
                            &geom,
                            &mat,
                            &vtr.corner_tractions,
                        );
                        for a in 0..48 {
                            f_ext[dofs[a]] += fe[a];
                        }
                    }
                    other => {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::UnsupportedElement,
                            format!("Shell varying surface traction unsupported for {:?}", other),
                        ));
                    }
                }
                continue;
            }

            let faces = block.cell_type.canonical_faces();
            let face = faces.get(vtr.face_idx).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "VaryingSurfaceTraction face_idx {} out of range for {:?}",
                        vtr.face_idx, block.cell_type
                    ),
                )
            })?;

            match block.cell_type {
                CellType::Line2 => {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::UnsupportedElement,
                        "VaryingSurfaceTraction is not supported on 1D CellType::Line2 elements (use line_loads)",
                    ));
                }
                CellType::Tri3 | CellType::Quad4 => {
                    if vtr.corner_tractions.len() != 2 {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!(
                                "VaryingSurfaceTraction on {:?} edge expects 2 corner tractions, got {}",
                                block.cell_type,
                                vtr.corner_tractions.len()
                            ),
                        ));
                    }
                    let (_, thickness, _) =
                        resolve_2d_section(case, block.property_id, block.cell_type)?;
                    let f_nodes = [nodes[face[0]], nodes[face[1]]];
                    let p0 = [case.mesh.coords[f_nodes[0].0][0], case.mesh.coords[f_nodes[0].0][1]];
                    let p1 = [case.mesh.coords[f_nodes[1].0][0], case.mesh.coords[f_nodes[1].0][1]];
                    let t0 = [vtr.corner_tractions[0][0], vtr.corner_tractions[0][1]];
                    let t1 = [vtr.corner_tractions[1][0], vtr.corner_tractions[1][1]];
                    let fe = quad4_edge_traction_linear(p0, p1, t0, t1, thickness)?;
                    scatter_face_forces_2d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Tri6 => {
                    let (_, thickness, _) =
                        resolve_2d_section(case, block.property_id, block.cell_type)?;
                    let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                    let coords = [
                        [case.mesh.coords[f_nodes[0].0][0], case.mesh.coords[f_nodes[0].0][1]],
                        [case.mesh.coords[f_nodes[1].0][0], case.mesh.coords[f_nodes[1].0][1]],
                        [case.mesh.coords[f_nodes[2].0][0], case.mesh.coords[f_nodes[2].0][1]],
                    ];
                    let edge_t = match vtr.corner_tractions.len() {
                        2 => {
                            let t0 = [vtr.corner_tractions[0][0], vtr.corner_tractions[0][1]];
                            let t1 = [vtr.corner_tractions[1][0], vtr.corner_tractions[1][1]];
                            let tm = [0.5 * (t0[0] + t1[0]), 0.5 * (t0[1] + t1[1])];
                            [t0, t1, tm]
                        }
                        3 => [
                            [vtr.corner_tractions[0][0], vtr.corner_tractions[0][1]],
                            [vtr.corner_tractions[1][0], vtr.corner_tractions[1][1]],
                            [vtr.corner_tractions[2][0], vtr.corner_tractions[2][1]],
                        ],
                        other => {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "VaryingSurfaceTraction on Tri6 edge expects 2 or 3 tractions, got {other}"
                                ),
                            ));
                        }
                    };
                    let fe = tri6_edge_traction_quadratic(coords, edge_t, thickness)?;
                    scatter_face_forces_2d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Quad8 => {
                    let (_, thickness, _) =
                        resolve_2d_section(case, block.property_id, block.cell_type)?;
                    let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                    let coords = [
                        [case.mesh.coords[f_nodes[0].0][0], case.mesh.coords[f_nodes[0].0][1]],
                        [case.mesh.coords[f_nodes[1].0][0], case.mesh.coords[f_nodes[1].0][1]],
                        [case.mesh.coords[f_nodes[2].0][0], case.mesh.coords[f_nodes[2].0][1]],
                    ];
                    let edge_t = match vtr.corner_tractions.len() {
                        2 => {
                            let t0 = [vtr.corner_tractions[0][0], vtr.corner_tractions[0][1]];
                            let t1 = [vtr.corner_tractions[1][0], vtr.corner_tractions[1][1]];
                            let tm = [0.5 * (t0[0] + t1[0]), 0.5 * (t0[1] + t1[1])];
                            [t0, t1, tm]
                        }
                        3 => [
                            [vtr.corner_tractions[0][0], vtr.corner_tractions[0][1]],
                            [vtr.corner_tractions[1][0], vtr.corner_tractions[1][1]],
                            [vtr.corner_tractions[2][0], vtr.corner_tractions[2][1]],
                        ],
                        other => {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "VaryingSurfaceTraction on Quad8 edge expects 2 or 3 tractions, got {other}"
                                ),
                            ));
                        }
                    };
                    let fe = quad8_edge_traction_quadratic(&coords, &edge_t, thickness)?;
                    scatter_face_forces_2d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Tet4 => {
                    if vtr.corner_tractions.len() != 3 {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!(
                                "VaryingSurfaceTraction on Tet4 face expects 3 corner tractions, got {}",
                                vtr.corner_tractions.len()
                            ),
                        ));
                    }
                    let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                    let fe = tri3_face_traction_linear(
                        case.mesh.coords[f_nodes[0].0],
                        case.mesh.coords[f_nodes[1].0],
                        case.mesh.coords[f_nodes[2].0],
                        vtr.corner_tractions[0],
                        vtr.corner_tractions[1],
                        vtr.corner_tractions[2],
                    )?;
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Tet10 => {
                    let f_nodes = [
                        nodes[face[0]],
                        nodes[face[1]],
                        nodes[face[2]],
                        nodes[face[3]],
                        nodes[face[4]],
                        nodes[face[5]],
                    ];
                    let coords = node_coords_3d::<6>(&case.mesh, &f_nodes);
                    let fe = match vtr.corner_tractions.len() {
                        3 => tri6_face_traction_linear(
                            &coords,
                            &[
                                vtr.corner_tractions[0],
                                vtr.corner_tractions[1],
                                vtr.corner_tractions[2],
                            ],
                        )?,
                        6 => tri6_face_traction_quadratic(
                            &coords,
                            &[
                                vtr.corner_tractions[0],
                                vtr.corner_tractions[1],
                                vtr.corner_tractions[2],
                                vtr.corner_tractions[3],
                                vtr.corner_tractions[4],
                                vtr.corner_tractions[5],
                            ],
                        )?,
                        other => {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "VaryingSurfaceTraction on Tet10 face expects 3 or 6 tractions, got {other}"
                                ),
                            ));
                        }
                    };
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Hex8 => {
                    if vtr.corner_tractions.len() != 4 {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!(
                                "VaryingSurfaceTraction on Hex8 face expects 4 corner tractions, got {}",
                                vtr.corner_tractions.len()
                            ),
                        ));
                    }
                    let f_nodes = [
                        nodes[face[0]],
                        nodes[face[1]],
                        nodes[face[2]],
                        nodes[face[3]],
                    ];
                    let coords = node_coords_3d::<4>(&case.mesh, &f_nodes);
                    let fe = quad4_face_3d_traction_bilinear(
                        &coords,
                        &[
                            vtr.corner_tractions[0],
                            vtr.corner_tractions[1],
                            vtr.corner_tractions[2],
                            vtr.corner_tractions[3],
                        ],
                    )?;
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Hex20 => {
                    let f_nodes = [
                        nodes[face[0]],
                        nodes[face[1]],
                        nodes[face[2]],
                        nodes[face[3]],
                        nodes[face[4]],
                        nodes[face[5]],
                        nodes[face[6]],
                        nodes[face[7]],
                    ];
                    let coords = node_coords_3d::<8>(&case.mesh, &f_nodes);
                    let fe = match vtr.corner_tractions.len() {
                        4 => quad8_face_3d_traction_bilinear(
                            &coords,
                            &[
                                vtr.corner_tractions[0],
                                vtr.corner_tractions[1],
                                vtr.corner_tractions[2],
                                vtr.corner_tractions[3],
                            ],
                        )?,
                        8 => quad8_face_3d_traction_quadratic(
                            &coords,
                            &[
                                vtr.corner_tractions[0],
                                vtr.corner_tractions[1],
                                vtr.corner_tractions[2],
                                vtr.corner_tractions[3],
                                vtr.corner_tractions[4],
                                vtr.corner_tractions[5],
                                vtr.corner_tractions[6],
                                vtr.corner_tractions[7],
                            ],
                        )?,
                        other => {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "VaryingSurfaceTraction on Hex20 face expects 4 or 8 tractions, got {other}"
                                ),
                            ));
                        }
                    };
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                }
                CellType::Wedge6 | CellType::Pyramid5 => match face.len() {
                    3 => {
                        if vtr.corner_tractions.len() != 3 {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "VaryingSurfaceTraction on {:?} tri face expects 3 corner tractions, got {}",
                                    block.cell_type,
                                    vtr.corner_tractions.len()
                                ),
                            ));
                        }
                        let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                        let fe = tri3_face_traction_linear(
                            case.mesh.coords[f_nodes[0].0],
                            case.mesh.coords[f_nodes[1].0],
                            case.mesh.coords[f_nodes[2].0],
                            vtr.corner_tractions[0],
                            vtr.corner_tractions[1],
                            vtr.corner_tractions[2],
                        )?;
                        scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                    }
                    4 => {
                        if vtr.corner_tractions.len() != 4 {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "VaryingSurfaceTraction on {:?} quad face expects 4 corner tractions, got {}",
                                    block.cell_type,
                                    vtr.corner_tractions.len()
                                ),
                            ));
                        }
                        let f_nodes = [
                            nodes[face[0]],
                            nodes[face[1]],
                            nodes[face[2]],
                            nodes[face[3]],
                        ];
                        let coords = node_coords_3d::<4>(&case.mesh, &f_nodes);
                        let fe = quad4_face_3d_traction_bilinear(
                            &coords,
                            &[
                                vtr.corner_tractions[0],
                                vtr.corner_tractions[1],
                                vtr.corner_tractions[2],
                                vtr.corner_tractions[3],
                            ],
                        )?;
                        scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                    }
                    other => {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!("Unexpected face node count {other} for {:?}", block.cell_type),
                        ));
                    }
                },
                CellType::Wedge15 => match face.len() {
                    6 => {
                        let f_nodes = [
                            nodes[face[0]],
                            nodes[face[1]],
                            nodes[face[2]],
                            nodes[face[3]],
                            nodes[face[4]],
                            nodes[face[5]],
                        ];
                        let coords = node_coords_3d::<6>(&case.mesh, &f_nodes);
                        let fe = match vtr.corner_tractions.len() {
                            3 => tri6_face_traction_linear(
                                &coords,
                                &[
                                    vtr.corner_tractions[0],
                                    vtr.corner_tractions[1],
                                    vtr.corner_tractions[2],
                                ],
                            )?,
                            6 => tri6_face_traction_quadratic(
                                &coords,
                                &[
                                    vtr.corner_tractions[0],
                                    vtr.corner_tractions[1],
                                    vtr.corner_tractions[2],
                                    vtr.corner_tractions[3],
                                    vtr.corner_tractions[4],
                                    vtr.corner_tractions[5],
                                ],
                            )?,
                            other => {
                                return Err(domain_error(
                                    DOMAIN_FEM,
                                    DomainErrorCode::InvalidTopology,
                                    format!(
                                        "VaryingSurfaceTraction on Wedge15 Tri6 face expects 3 or 6 tractions, got {other}"
                                    ),
                                ));
                            }
                        };
                        scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                    }
                    8 => {
                        let f_nodes = [
                            nodes[face[0]],
                            nodes[face[1]],
                            nodes[face[2]],
                            nodes[face[3]],
                            nodes[face[4]],
                            nodes[face[5]],
                            nodes[face[6]],
                            nodes[face[7]],
                        ];
                        let coords = node_coords_3d::<8>(&case.mesh, &f_nodes);
                        let fe = match vtr.corner_tractions.len() {
                            4 => quad8_face_3d_traction_bilinear(
                                &coords,
                                &[
                                    vtr.corner_tractions[0],
                                    vtr.corner_tractions[1],
                                    vtr.corner_tractions[2],
                                    vtr.corner_tractions[3],
                                ],
                            )?,
                            8 => quad8_face_3d_traction_quadratic(
                                &coords,
                                &[
                                    vtr.corner_tractions[0],
                                    vtr.corner_tractions[1],
                                    vtr.corner_tractions[2],
                                    vtr.corner_tractions[3],
                                    vtr.corner_tractions[4],
                                    vtr.corner_tractions[5],
                                    vtr.corner_tractions[6],
                                    vtr.corner_tractions[7],
                                ],
                            )?,
                            other => {
                                return Err(domain_error(
                                    DOMAIN_FEM,
                                    DomainErrorCode::InvalidTopology,
                                    format!(
                                        "VaryingSurfaceTraction on Wedge15 Quad8 face expects 4 or 8 tractions, got {other}"
                                    ),
                                ));
                            }
                        };
                        scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
                    }
                    other => {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!("Unexpected face node count {other} for Wedge15"),
                        ));
                    }
                },
            }
        }

        for ll in &load_set.line_loads {
            let &(b_idx, local_idx) = elem_lookup.get(&ll.elem).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("LineDistributedLoad (PLOAD1) references unknown {:?}", ll.elem),
                )
            })?;
            let block = &case.mesh.blocks[b_idx];
            if block.cell_type != CellType::Line2 {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::UnsupportedElement,
                    format!(
                        "LineDistributedLoad (PLOAD1) requires CellType::Line2 beam, got {:?}",
                        block.cell_type
                    ),
                ));
            }
            let prop = case.properties.get(&block.property_id).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing PropertySpec for {:?}", block.property_id),
                )
            })?;
            let SectionSpec::Beam {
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
            else {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::UnsupportedElement,
                    format!(
                        "LineDistributedLoad (PLOAD1) requires SectionSpec::Beam, got {:?}",
                        prop.section
                    ),
                ));
            };
            let mat = self.resolve_1d_material(case, prop.material_id)?;
            let props = BeamProperties {
                area,
                i1: iy,
                i2: iz,
                j,
                i12,
                k1,
                k2,
                nsm,
                neutral_axis_offset_a,
                neutral_axis_offset_b,
            };
            let nodes = block.nodes_of(local_idx);
            let dofs = shell_elem_dofs::<2, 12>(layout, nodes)?;
            let coords = node_coords_3d::<2>(&case.mesh, nodes);
            let aux = block.line2_aux_of(local_idx).copied().unwrap_or_default();
            let ext_id = case.mesh.external_ids.external_elem_id(ll.elem);
            let geom = beam_geometry(
                &coords,
                aux.v_orient,
                aux.wa,
                aux.wb,
                aux.pa,
                aux.pb,
                Some(ll.elem),
                ext_id,
            )?;
            let fe = beam_pload1_global(&geom, mat, props, ll)?;
            for a in 0..12 {
                f_ext[dofs[a]] += fe[a];
            }
        }

        // Discrete point-mass (`CONM2`), scalar-mass (`CMASS*`), and bushing-mass (`PBUSH M`) gravity loads.
        const SIX_DOFS: [DofKind; 6] = [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ];
        for &accel_g in &load_set.mass_gravity_accelerations {
            validate_body_force(accel_g)?;
            for pm in &case.point_masses {
                let fm = point_mass_gravity_load(pm, case.wtmass, accel_g);
                for (k, &dk) in SIX_DOFS.iter().enumerate() {
                    if fm[k] != 0.0 {
                        if let Some(idx) = layout.node_dof(pm.node, dk) {
                            f_ext[idx] += fm[k];
                        }
                    }
                }
            }
            for sm in &case.scalar_masses {
                scatter_scalar_mass_gravity(&case.mesh, layout, sm, case.wtmass, accel_g, f_ext)?;
            }
            for b in &case.bushings {
                if b.mass == 0.0 {
                    continue;
                }
                let m_phys = case.wtmass * b.mass;
                let frac = if b.node_b.is_some() { 0.5 } else { 1.0 };
                let f_end = [
                    frac * m_phys * accel_g[0],
                    frac * m_phys * accel_g[1],
                    frac * m_phys * accel_g[2],
                ];
                for (k, &dk) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
                    if let Some(idx) = layout.node_dof(b.node_a, dk) {
                        f_ext[idx] += f_end[k];
                    }
                    if let Some(nb) = b.node_b {
                        if let Some(idx) = layout.node_dof(nb, dk) {
                            f_ext[idx] += f_end[k];
                        }
                    }
                }
            }
        }

        // Rotational centrifugal & angular-acceleration loads (`RFORCE`) on continuum blocks & point masses.
        if !load_set.rotational_loads.is_empty() {
            self.assemble_rotational_loads(case, layout, &load_set.rotational_loads, f_ext)?;
        }

        Ok(())
    }

    fn assemble_rotational_loads(
        &self,
        case: &CaseIR,
        layout: &DofLayout,
        rot_loads: &[fem_ir::RotationalBodyForce],
        f_ext: &mut [f64],
    ) -> KernelResult<()> {
        const SIX_DOFS: [DofKind; 6] = [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ];
        const G2: f64 = 0.577_350_269_189_625_7;

        for rf in rot_loads {
            if rf.origin.iter().any(|v| !v.is_finite())
                || rf.omega.iter().any(|v| !v.is_finite())
                || rf.alpha.iter().any(|v| !v.is_finite())
                || !rf.scale.is_finite()
            {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    "Non-finite RotationalBodyForce (RFORCE) entry",
                ));
            }
            if rf.scale == 0.0
                || (rf.omega == [0.0; 3] && rf.alpha == [0.0; 3])
            {
                continue;
            }

            // 1. Continuum, shell, and 1D element blocks.
            for block in &case.mesh.blocks {
                let prop = case.properties.get(&block.property_id).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!("Missing PropertySpec for {:?}", block.property_id),
                    )
                })?;
                let rho_mat = case
                    .materials
                    .get(&prop.material_id)
                    .and_then(|m| m.params.get("rho").copied())
                    .unwrap_or(0.0);

                match &prop.section {
                    SectionSpec::Rod { area, nsm, .. } | SectionSpec::Beam { area, nsm, .. } => {
                        let area = *area;
                        let nsm = *nsm;
                        let mass_per_len = case.wtmass * (rho_mat * area + nsm);
                        if mass_per_len == 0.0 {
                            continue;
                        }
                        for e in 0..block.num_elems() {
                            let nodes = block.nodes_of(e);
                            let p0 = case.mesh.coords[nodes[0].0];
                            let p1 = case.mesh.coords[nodes[1].0];
                            let dx = p1[0] - p0[0];
                            let dy = p1[1] - p0[1];
                            let dz = p1[2] - p0[2];
                            let len = (dx * dx + dy * dy + dz * dz).sqrt();
                            let half_l = 0.5 * len;
                            let mut fe = [[0.0; 3]; 2];
                            for &xi in &[-G2, G2] {
                                let n0 = 0.5 * (1.0 - xi);
                                let n1 = 0.5 * (1.0 + xi);
                                let x_gp = [
                                    n0 * p0[0] + n1 * p1[0],
                                    n0 * p0[1] + n1 * p1[1],
                                    n0 * p0[2] + n1 * p1[2],
                                ];
                                let acc = rforce_acceleration_at(rf, x_gp);
                                for k in 0..3 {
                                    let f_gp = mass_per_len * acc[k] * half_l;
                                    fe[0][k] += n0 * f_gp;
                                    fe[1][k] += n1 * f_gp;
                                }
                            }
                            for (a, &nid) in nodes.iter().enumerate() {
                                for (k, &dk) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
                                    if let Some(idx) = layout.node_dof(nid, dk) {
                                        f_ext[idx] += fe[a][k];
                                    }
                                }
                            }
                        }
                    }
                    SectionSpec::Shell { .. } | SectionSpec::CompositeShell { .. } => {
                        let area_density = match &prop.section {
                            SectionSpec::Shell { thickness, nsm, .. } => {
                                case.wtmass * (rho_mat * (*thickness) + *nsm)
                            }
                            SectionSpec::CompositeShell {
                                plies,
                                symmetric,
                                nsm,
                                ..
                            } => {
                                let ply_mass: f64 = plies
                                    .iter()
                                    .map(|p| {
                                        let r = case
                                            .materials
                                            .get(&p.material_id)
                                            .map(|m| m.density())
                                            .unwrap_or(0.0);
                                        r * p.thickness
                                    })
                                    .sum();
                                let mult = if *symmetric { 2.0 } else { 1.0 };
                                case.wtmass * (mult * ply_mass + *nsm)
                            }
                            _ => 0.0,
                        };
                        if area_density == 0.0 {
                            continue;
                        }
                        for e in 0..block.num_elems() {
                            let nodes = block.nodes_of(e);
                            let ext_id = case.mesh.external_ids.external_elem_id(block.elem_ids[e]);
                            match block.cell_type {
                                CellType::Tri3 => {
                                    let coords = node_coords_3d::<3>(&case.mesh, nodes);
                                    let geom = tri3_shell_geometry(&coords, Some(block.elem_ids[e]), ext_id)?;
                                    let xc = [
                                        (coords[0][0] + coords[1][0] + coords[2][0]) / 3.0,
                                        (coords[0][1] + coords[1][1] + coords[2][1]) / 3.0,
                                        (coords[0][2] + coords[1][2] + coords[2][2]) / 3.0,
                                    ];
                                    let acc = rforce_acceleration_at(rf, xc);
                                    let f_node = area_density * geom.area / 3.0;
                                    for &nid in nodes {
                                        for (k, &dk) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
                                            if let Some(idx) = layout.node_dof(nid, dk) {
                                                f_ext[idx] += f_node * acc[k];
                                            }
                                        }
                                    }
                                }
                                CellType::Quad4 => {
                                    let coords = node_coords_3d::<4>(&case.mesh, nodes);
                                    let geom = quad4_shell_geometry(&coords, Some(block.elem_ids[e]), ext_id)?;
                                    let g4 = quad4_gauss_points(&geom.local_xy, Some(block.elem_ids[e]), ext_id)?;
                                    let mut fe = [0.0; 12];
                                    for gp in 0..4 {
                                        let g = &g4[gp];
                                        let mut x_gp = [0.0; 3];
                                        for a in 0..4 {
                                            for k in 0..3 {
                                                x_gp[k] += g.n[a] * coords[a][k];
                                            }
                                        }
                                        let acc = rforce_acceleration_at(rf, x_gp);
                                        let w = area_density * g.det_j * QUAD4_GAUSS_WEIGHTS[gp];
                                        for a in 0..4 {
                                            for k in 0..3 {
                                                fe[3 * a + k] += w * g.n[a] * acc[k];
                                            }
                                        }
                                    }
                                    scatter_face_forces_3d(layout, nodes, &fe, f_ext)?;
                                }
                                CellType::Quad8 => {
                                    let coords = node_coords_3d::<8>(&case.mesh, nodes);
                                    let geom = quad8_shell_geometry(&coords, Some(block.elem_ids[e]), ext_id)?;
                                    let g9 = quad8_gauss_points(&geom.local_xy, Some(block.elem_ids[e]), ext_id)?;
                                    let mut fe = [0.0; 24];
                                    for gp in 0..9 {
                                        let g = &g9[gp];
                                        let mut x_gp = [0.0; 3];
                                        for a in 0..8 {
                                            for k in 0..3 {
                                                x_gp[k] += g.n[a] * coords[a][k];
                                            }
                                        }
                                        let acc = rforce_acceleration_at(rf, x_gp);
                                        let w = area_density * g.det_j * QUAD8_GAUSS_WEIGHTS[gp];
                                        for a in 0..8 {
                                            for k in 0..3 {
                                                fe[3 * a + k] += w * g.n[a] * acc[k];
                                            }
                                        }
                                    }
                                    scatter_face_forces_3d(layout, nodes, &fe, f_ext)?;
                                }
                                _ => {}
                            }
                        }
                    }
                    SectionSpec::Solid2DPlaneStress { thickness } => {
                        let rho_phys = case.wtmass * rho_mat;
                        if rho_phys == 0.0 {
                            continue;
                        }
                        self.assemble_2d_block_rforce(case, block, layout, rho_phys, *thickness, rf, f_ext)?;
                    }
                    SectionSpec::Solid2DPlaneStrain => {
                        let rho_phys = case.wtmass * rho_mat;
                        if rho_phys == 0.0 {
                            continue;
                        }
                        self.assemble_2d_block_rforce(case, block, layout, rho_phys, 1.0, rf, f_ext)?;
                    }
                    SectionSpec::Solid2DPlaneStrainThick { thickness } => {
                        let rho_phys = case.wtmass * rho_mat;
                        if rho_phys == 0.0 {
                            continue;
                        }
                        self.assemble_2d_block_rforce(case, block, layout, rho_phys, *thickness, rf, f_ext)?;
                    }
                    SectionSpec::Solid3D => {
                        let rho_phys = case.wtmass * rho_mat;
                        if rho_phys == 0.0 {
                            continue;
                        }
                        self.assemble_3d_block_rforce(case, block, layout, rho_phys, rf, f_ext)?;
                    }
                }
            }

            // 2. Concentrated 6-DOF point masses (`CONM2`).
            for pm in &case.point_masses {
                let fm = point_mass_rforce_load(pm, case.mesh.coords[pm.node.0], case.wtmass, rf);
                for (k, &dk) in SIX_DOFS.iter().enumerate() {
                    if fm[k] != 0.0 {
                        if let Some(idx) = layout.node_dof(pm.node, dk) {
                            f_ext[idx] += fm[k];
                        }
                    }
                }
            }

            // 3. Lumped bushing mass (`PBUSH M`).
            for b in &case.bushings {
                if b.mass == 0.0 {
                    continue;
                }
                let m_phys = case.wtmass * b.mass;
                let pa = case.mesh.coords[b.node_a.0];
                let xs = [pa[0] + b.offset_a[0], pa[1] + b.offset_a[1], pa[2] + b.offset_a[2]];
                let acc = rforce_acceleration_at(rf, xs);
                let frac = if b.node_b.is_some() { 0.5 } else { 1.0 };
                for (k, &dk) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
                    let fv = frac * m_phys * acc[k];
                    if let Some(idx) = layout.node_dof(b.node_a, dk) {
                        f_ext[idx] += fv;
                    }
                    if let Some(nb) = b.node_b {
                        if let Some(idx) = layout.node_dof(nb, dk) {
                            f_ext[idx] += fv;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_2d_block_rforce(
        &self,
        case: &CaseIR,
        block: &ElementBlock,
        layout: &DofLayout,
        rho_phys: f64,
        thickness: f64,
        rf: &fem_ir::RotationalBodyForce,
        f_ext: &mut [f64],
    ) -> KernelResult<()> {
        for e in 0..block.num_elems() {
            let nodes = block.nodes_of(e);
            let ext_id = case.mesh.external_ids.external_elem_id(block.elem_ids[e]);
            match block.cell_type {
                CellType::Tri3 => {
                    let coords = node_coords_2d::<3>(&case.mesh, nodes);
                    let g = tri3_gauss_point(&coords, Some(block.elem_ids[e]), ext_id)?;
                    let acc = rforce_acceleration_at(rf, [g.coords[0], g.coords[1], 0.0]);
                    let factor = thickness * rho_phys * g.det_j * TRI3_GAUSS_WEIGHT;
                    let mut fe = [0.0; 6];
                    for a in 0..3 {
                        fe[2 * a] += factor * g.n[a] * acc[0];
                        fe[2 * a + 1] += factor * g.n[a] * acc[1];
                    }
                    scatter_face_forces_2d(layout, nodes, &fe, f_ext)?;
                }
                CellType::Quad4 => {
                    let coords = node_coords_2d::<4>(&case.mesh, nodes);
                    let g4 = quad4_gauss_points(&coords, Some(block.elem_ids[e]), ext_id)?;
                    let mut fe = [0.0; 8];
                    for gp in 0..4 {
                        let acc = rforce_acceleration_at(rf, [g4[gp].coords[0], g4[gp].coords[1], 0.0]);
                        let factor = thickness * rho_phys * g4[gp].det_j * QUAD4_GAUSS_WEIGHTS[gp];
                        for a in 0..4 {
                            fe[2 * a] += factor * g4[gp].n[a] * acc[0];
                            fe[2 * a + 1] += factor * g4[gp].n[a] * acc[1];
                        }
                    }
                    scatter_face_forces_2d(layout, nodes, &fe, f_ext)?;
                }
                CellType::Quad8 => {
                    let coords = node_coords_2d::<8>(&case.mesh, nodes);
                    let g9 = quad8_gauss_points(&coords, Some(block.elem_ids[e]), ext_id)?;
                    let mut fe = [0.0; 16];
                    for gp in 0..9 {
                        let acc = rforce_acceleration_at(rf, [g9[gp].coords[0], g9[gp].coords[1], 0.0]);
                        let factor = thickness * rho_phys * g9[gp].det_j * QUAD8_GAUSS_WEIGHTS[gp];
                        for a in 0..8 {
                            fe[2 * a] += factor * g9[gp].n[a] * acc[0];
                            fe[2 * a + 1] += factor * g9[gp].n[a] * acc[1];
                        }
                    }
                    scatter_face_forces_2d(layout, nodes, &fe, f_ext)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn assemble_3d_block_rforce(
        &self,
        case: &CaseIR,
        block: &ElementBlock,
        layout: &DofLayout,
        rho_phys: f64,
        rf: &fem_ir::RotationalBodyForce,
        f_ext: &mut [f64],
    ) -> KernelResult<()> {
        let hex20_rule = hex20_gauss_rule();
        let wedge15_rule = wedge15_gauss_rule();
        for e in 0..block.num_elems() {
            let nodes = block.nodes_of(e);
            let ext_id = case.mesh.external_ids.external_elem_id(block.elem_ids[e]);
            match block.cell_type {
                CellType::Tet4 => {
                    let coords = node_coords_3d::<4>(&case.mesh, nodes);
                    let g = tet4_gauss_point(&coords, Some(block.elem_ids[e]), ext_id)?;
                    let acc = rforce_acceleration_at(rf, g.coords);
                    let factor = rho_phys * g.det_j * TET4_GAUSS_WEIGHT;
                    let mut fe = [0.0; 12];
                    for a in 0..4 {
                        for k in 0..3 {
                            fe[3 * a + k] += factor * g.n[a] * acc[k];
                        }
                    }
                    scatter_face_forces_3d(layout, nodes, &fe, f_ext)?;
                }
                CellType::Tet10 => {
                    let coords = node_coords_3d::<10>(&case.mesh, nodes);
                    let g4 = tet10_gauss_points(&coords, Some(block.elem_ids[e]), ext_id)?;
                    let mut fe = [0.0; 30];
                    for gp in 0..4 {
                        let acc = rforce_acceleration_at(rf, g4[gp].coords);
                        let factor = rho_phys * g4[gp].det_j * TET10_GAUSS_WEIGHTS[gp];
                        for a in 0..10 {
                            for k in 0..3 {
                                fe[3 * a + k] += factor * g4[gp].n[a] * acc[k];
                            }
                        }
                    }
                    scatter_face_forces_3d(layout, nodes, &fe, f_ext)?;
                }
                CellType::Hex8 => {
                    let coords = node_coords_3d::<8>(&case.mesh, nodes);
                    let g8 = hex8_gauss_points(&coords, Some(block.elem_ids[e]), ext_id)?;
                    let mut fe = [0.0; 24];
                    for gp in 0..8 {
                        let acc = rforce_acceleration_at(rf, g8[gp].coords);
                        let factor = rho_phys * g8[gp].det_j * HEX8_GAUSS_WEIGHTS[gp];
                        for a in 0..8 {
                            for k in 0..3 {
                                fe[3 * a + k] += factor * g8[gp].n[a] * acc[k];
                            }
                        }
                    }
                    scatter_face_forces_3d(layout, nodes, &fe, f_ext)?;
                }
                CellType::Hex20 => {
                    let coords = node_coords_3d::<20>(&case.mesh, nodes);
                    let g27 = hex20_gauss_points(&coords, Some(block.elem_ids[e]), ext_id)?;
                    let mut fe = [0.0; 60];
                    for gp in 0..27 {
                        let acc = rforce_acceleration_at(rf, g27[gp].coords);
                        let factor = rho_phys * g27[gp].det_j * hex20_rule.1[gp];
                        for a in 0..20 {
                            for k in 0..3 {
                                fe[3 * a + k] += factor * g27[gp].n[a] * acc[k];
                            }
                        }
                    }
                    scatter_face_forces_3d(layout, nodes, &fe, f_ext)?;
                }
                CellType::Wedge6 => {
                    let coords = node_coords_3d::<6>(&case.mesh, nodes);
                    let g6 = wedge6_gauss_points(&coords, Some(block.elem_ids[e]), ext_id)?;
                    let mut fe = [0.0; 18];
                    for gp in 0..6 {
                        let acc = rforce_acceleration_at(rf, g6[gp].coords);
                        let factor = rho_phys * g6[gp].det_j * WEDGE6_GAUSS_WEIGHTS[gp];
                        for a in 0..6 {
                            for k in 0..3 {
                                fe[3 * a + k] += factor * g6[gp].n[a] * acc[k];
                            }
                        }
                    }
                    scatter_face_forces_3d(layout, nodes, &fe, f_ext)?;
                }
                CellType::Wedge15 => {
                    let coords = node_coords_3d::<15>(&case.mesh, nodes);
                    let g21 = wedge15_gauss_points(&coords, Some(block.elem_ids[e]), ext_id)?;
                    let mut fe = [0.0; 45];
                    for gp in 0..21 {
                        let acc = rforce_acceleration_at(rf, g21[gp].coords);
                        let factor = rho_phys * g21[gp].det_j * wedge15_rule[gp].1;
                        for a in 0..15 {
                            for k in 0..3 {
                                fe[3 * a + k] += factor * g21[gp].n[a] * acc[k];
                            }
                        }
                    }
                    scatter_face_forces_3d(layout, nodes, &fe, f_ext)?;
                }
                CellType::Pyramid5 => {
                    let coords = node_coords_3d::<5>(&case.mesh, nodes);
                    let g8 = pyramid5_gauss_points(&coords, Some(block.elem_ids[e]), ext_id)?;
                    let mut fe = [0.0; 15];
                    for gp in 0..8 {
                        let acc = rforce_acceleration_at(rf, g8[gp].coords);
                        let factor = rho_phys * g8[gp].det_j * PYRAMID5_GAUSS_WEIGHTS[gp];
                        for a in 0..5 {
                            for k in 0..3 {
                                fe[3 * a + k] += factor * g8[gp].n[a] * acc[k];
                            }
                        }
                    }
                    scatter_face_forces_3d(layout, nodes, &fe, f_ext)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn assemble_surface_pressure(
        &self,
        case: &CaseIR,
        layout: &DofLayout,
        elem_lookup: &HashMap<ElemId, (usize, usize)>,
        sp: &SurfacePressure,
        f_ext: &mut [f64],
    ) -> KernelResult<()> {
        if !sp.pressure.is_finite() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                "Non-finite surface pressure value",
            ));
        }
        let &(b_idx, local_idx) = elem_lookup.get(&sp.elem).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("SurfacePressure references unknown {:?}", sp.elem),
            )
        })?;
        let block = &case.mesh.blocks[b_idx];
        let nodes = block.nodes_of(local_idx);
        let is_shell = case
            .properties
            .get(&block.property_id)
            .map(|p| p.section.is_shell())
            .unwrap_or(false);

        if is_shell {
            let (mat, _) = self.resolve_shell_constitutive(case, block.property_id)?;
            let ext_id = case.mesh.external_ids.external_elem_id(sp.elem);
            match block.cell_type {
                CellType::Tri3 => {
                    let dofs = shell_elem_dofs::<3, 18>(layout, nodes)?;
                    let coords = node_coords_3d::<3>(&case.mesh, nodes);
                    let geom = tri3_shell_geometry(&coords, Some(sp.elem), ext_id)?;
                    let e3 = geom.frame.basis[2];
                    let t = [sp.pressure * e3[0], sp.pressure * e3[1], sp.pressure * e3[2]];
                    let fe = tri3_shell_surface_traction(&geom, &mat, &[t; 3]);
                    for a in 0..18 {
                        f_ext[dofs[a]] += fe[a];
                    }
                    return Ok(());
                }
                CellType::Tri6 => {
                    let dofs = shell_elem_dofs::<6, 36>(layout, nodes)?;
                    let coords = node_coords_3d::<6>(&case.mesh, nodes);
                    let geom = tri6_shell_geometry(&coords, Some(sp.elem), ext_id)?;
                    let e3 = geom.frame.basis[2];
                    let t = [sp.pressure * e3[0], sp.pressure * e3[1], sp.pressure * e3[2]];
                    let fe = tri6_shell_surface_traction(&geom, &mat, &[t; 3]);
                    for a in 0..36 {
                        f_ext[dofs[a]] += fe[a];
                    }
                    return Ok(());
                }
                CellType::Quad4 => {
                    let dofs = shell_elem_dofs::<4, 24>(layout, nodes)?;
                    let coords = node_coords_3d::<4>(&case.mesh, nodes);
                    let geom = quad4_shell_geometry(&coords, Some(sp.elem), ext_id)?;
                    let e3 = geom.frame.basis[2];
                    let t = [sp.pressure * e3[0], sp.pressure * e3[1], sp.pressure * e3[2]];
                    let fe = quad4_shell_surface_traction(&coords, &geom, &mat, &[t; 4]);
                    for a in 0..24 {
                        f_ext[dofs[a]] += fe[a];
                    }
                    return Ok(());
                }
                CellType::Quad8 => {
                    let dofs = shell_elem_dofs::<8, 48>(layout, nodes)?;
                    let coords = node_coords_3d::<8>(&case.mesh, nodes);
                    let geom = quad8_shell_geometry(&coords, Some(sp.elem), ext_id)?;
                    let e3 = geom.frame.basis[2];
                    let t = [sp.pressure * e3[0], sp.pressure * e3[1], sp.pressure * e3[2]];
                    let fe = quad8_shell_surface_traction(&coords, &geom, &mat, &[t; 4]);
                    for a in 0..48 {
                        f_ext[dofs[a]] += fe[a];
                    }
                    return Ok(());
                }
                other => {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::UnsupportedElement,
                        format!("Shell SurfacePressure unsupported for {:?}", other),
                    ));
                }
            }
        }

        let faces = block.cell_type.canonical_faces();
        let face = faces.get(sp.face_idx).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "SurfacePressure face_idx {} out of range for {:?}",
                    sp.face_idx, block.cell_type
                ),
            )
        })?;

        match block.cell_type {
            CellType::Line2 => Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                "SurfacePressure is not supported on 1D CellType::Line2 elements",
            )),
            CellType::Tri3 | CellType::Quad4 => {
                let (_, thickness, _) =
                    resolve_2d_section(case, block.property_id, block.cell_type)?;
                let f_nodes = [nodes[face[0]], nodes[face[1]]];
                let p0 = [case.mesh.coords[f_nodes[0].0][0], case.mesh.coords[f_nodes[0].0][1]];
                let p1 = [case.mesh.coords[f_nodes[1].0][0], case.mesh.coords[f_nodes[1].0][1]];
                let dx = p1[0] - p0[0];
                let dy = p1[1] - p0[1];
                let len = (dx * dx + dy * dy).sqrt();
                if !len.is_finite() || len <= 0.0 {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        "Degenerate zero-length 2D edge in SurfacePressure",
                    ));
                }
                let traction = [-sp.pressure * dy / len, sp.pressure * dx / len];
                let fe = quad4_edge_traction_uniform(p0, p1, traction, thickness)?;
                scatter_face_forces_2d(layout, &f_nodes, &fe, f_ext)
            }
            CellType::Tri6 | CellType::Quad8 => {
                let (_, thickness, _) =
                    resolve_2d_section(case, block.property_id, block.cell_type)?;
                let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                let coords = [
                    [case.mesh.coords[f_nodes[0].0][0], case.mesh.coords[f_nodes[0].0][1]],
                    [case.mesh.coords[f_nodes[1].0][0], case.mesh.coords[f_nodes[1].0][1]],
                    [case.mesh.coords[f_nodes[2].0][0], case.mesh.coords[f_nodes[2].0][1]],
                ];
                let fe = quad8_edge_pressure(&coords, sp.pressure, thickness)?;
                scatter_face_forces_2d(layout, &f_nodes, &fe, f_ext)
            }
            CellType::Tet4 => {
                let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                let fe = tri3_face_pressure(
                    case.mesh.coords[f_nodes[0].0],
                    case.mesh.coords[f_nodes[1].0],
                    case.mesh.coords[f_nodes[2].0],
                    sp.pressure,
                )?;
                scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)
            }
            CellType::Tet10 => {
                let f_nodes = [
                    nodes[face[0]],
                    nodes[face[1]],
                    nodes[face[2]],
                    nodes[face[3]],
                    nodes[face[4]],
                    nodes[face[5]],
                ];
                let coords = node_coords_3d::<6>(&case.mesh, &f_nodes);
                let fe = tri6_face_pressure(&coords, sp.pressure)?;
                scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)
            }
            CellType::Hex8 => {
                let f_nodes = [
                    nodes[face[0]],
                    nodes[face[1]],
                    nodes[face[2]],
                    nodes[face[3]],
                ];
                let coords = node_coords_3d::<4>(&case.mesh, &f_nodes);
                let fe = quad4_face_3d_pressure(&coords, sp.pressure)?;
                scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)
            }
            CellType::Hex20 => {
                let f_nodes = [
                    nodes[face[0]],
                    nodes[face[1]],
                    nodes[face[2]],
                    nodes[face[3]],
                    nodes[face[4]],
                    nodes[face[5]],
                    nodes[face[6]],
                    nodes[face[7]],
                ];
                let coords = node_coords_3d::<8>(&case.mesh, &f_nodes);
                let fe = quad8_face_3d_pressure(&coords, sp.pressure)?;
                scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)
            }
            CellType::Wedge6 | CellType::Pyramid5 => match face.len() {
                3 => {
                    let f_nodes = [nodes[face[0]], nodes[face[1]], nodes[face[2]]];
                    let fe = tri3_face_pressure(
                        case.mesh.coords[f_nodes[0].0],
                        case.mesh.coords[f_nodes[1].0],
                        case.mesh.coords[f_nodes[2].0],
                        sp.pressure,
                    )?;
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)
                }
                4 => {
                    let f_nodes = [
                        nodes[face[0]],
                        nodes[face[1]],
                        nodes[face[2]],
                        nodes[face[3]],
                    ];
                    let coords = node_coords_3d::<4>(&case.mesh, &f_nodes);
                    let fe = quad4_face_3d_pressure(&coords, sp.pressure)?;
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)
                }
                other => Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Unexpected face node count {other} for {:?}", block.cell_type),
                )),
            },
            CellType::Wedge15 => match face.len() {
                6 => {
                    let f_nodes = [
                        nodes[face[0]],
                        nodes[face[1]],
                        nodes[face[2]],
                        nodes[face[3]],
                        nodes[face[4]],
                        nodes[face[5]],
                    ];
                    let coords = node_coords_3d::<6>(&case.mesh, &f_nodes);
                    let fe = tri6_face_pressure(&coords, sp.pressure)?;
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)
                }
                8 => {
                    let f_nodes = [
                        nodes[face[0]],
                        nodes[face[1]],
                        nodes[face[2]],
                        nodes[face[3]],
                        nodes[face[4]],
                        nodes[face[5]],
                        nodes[face[6]],
                        nodes[face[7]],
                    ];
                    let coords = node_coords_3d::<8>(&case.mesh, &f_nodes);
                    let fe = quad8_face_3d_pressure(&coords, sp.pressure)?;
                    scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)
                }
                other => Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Unexpected face node count {other} for Wedge15"),
                )),
            },
        }
    }
}

fn assemble_linear_edge_traction(
    case: &CaseIR,
    layout: &DofLayout,
    elem_lookup: &HashMap<ElemId, (usize, usize)>,
    tr: &LinearEdgeTraction,
    f_ext: &mut [f64],
) -> KernelResult<()> {
    let &(b_idx, local_idx) = elem_lookup.get(&tr.elem).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("LinearEdgeTraction references unknown {:?}", tr.elem),
        )
    })?;
    let block = &case.mesh.blocks[b_idx];
    if !matches!(block.cell_type, CellType::Quad4 | CellType::Tri3) {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::UnsupportedElement,
            format!(
                "LinearEdgeTraction requires 2D Quad4 or Tri3 element, got {:?}",
                block.cell_type
            ),
        ));
    }
    let (_, thickness, _) = resolve_2d_section(case, block.property_id, block.cell_type)?;
    let faces = block.cell_type.canonical_faces();
    let face = faces.get(tr.face_idx).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!(
                "LinearEdgeTraction face_idx {} out of range for {:?}",
                tr.face_idx, block.cell_type
            ),
        )
    })?;
    let nodes = block.nodes_of(local_idx);
    let f_nodes = [nodes[face[0]], nodes[face[1]]];
    let p0 = [case.mesh.coords[f_nodes[0].0][0], case.mesh.coords[f_nodes[0].0][1]];
    let p1 = [case.mesh.coords[f_nodes[1].0][0], case.mesh.coords[f_nodes[1].0][1]];
    let fe = quad4_edge_traction_linear(p0, p1, tr.traction_n0, tr.traction_n1, thickness)?;
    scatter_face_forces_2d(layout, &f_nodes, &fe, f_ext)
}

fn scatter_face_forces_2d(
    layout: &DofLayout,
    face_nodes: &[NodeId],
    fe: &[f64],
    f_ext: &mut [f64],
) -> KernelResult<()> {
    for (a, &nid) in face_nodes.iter().enumerate() {
        let dx = layout.node_dof(nid, DofKind::Tx).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing Tx DOF for {:?}", nid),
            )
        })?;
        let dy = layout.node_dof(nid, DofKind::Ty).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing Ty DOF for {:?}", nid),
            )
        })?;
        f_ext[dx] += fe[2 * a];
        f_ext[dy] += fe[2 * a + 1];
    }
    Ok(())
}

fn scatter_face_forces_3d(
    layout: &DofLayout,
    face_nodes: &[NodeId],
    fe: &[f64],
    f_ext: &mut [f64],
) -> KernelResult<()> {
    for (a, &nid) in face_nodes.iter().enumerate() {
        let dx = layout.node_dof(nid, DofKind::Tx).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing Tx DOF for {:?}", nid),
            )
        })?;
        let dy = layout.node_dof(nid, DofKind::Ty).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing Ty DOF for {:?}", nid),
            )
        })?;
        let dz = layout.node_dof(nid, DofKind::Tz).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing Tz DOF for {:?}", nid),
            )
        })?;
        f_ext[dx] += fe[3 * a];
        f_ext[dy] += fe[3 * a + 1];
        f_ext[dz] += fe[3 * a + 2];
    }
    Ok(())
}
