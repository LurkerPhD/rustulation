//! SoA-bucketed `Quad4` / `Tet4` / `Hex8` global assembly (`Builder -> Frozen CscMatrix`),
//! consistent Neumann traction/pressure/body-force assembly, constraint matrix assembly,
//! and physical-space internal force / Gauss-point recovery.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, DeviceKind, FieldBuffer, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PrecondRequirement, Symmetry, SystemProperties,
};
use kernel::telemetry::KernelResult;
use kits::continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_FEM};
use kits::variational::{
    compute_support_reactions, AnalysisSequence, CaseIR, CellType, ConstraintSet, DofKind,
    DofLayout, DofLayoutBuilder, ElemId, LoadSet, MaterialId, MeshIR, NodeId, PhysicalSystem,
    PropertyId, SectionSpec,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::constraints::assemble_constraint_matrices;
use crate::hex8::{
    hex8_element_body_forces, hex8_element_internal_forces, hex8_element_stiffness,
    hex8_gauss_points, hex8_strain_at, quad4_face_3d_pressure, quad4_face_3d_traction_uniform,
    Hex8GeometryAtPoint,
};
use crate::quad4::{
    extract_in_plane_tangent_3x3, quad4_edge_traction_linear, quad4_edge_traction_uniform,
    quad4_element_body_forces, quad4_element_internal_forces, quad4_element_stiffness,
    quad4_gauss_points, quad4_strain_at, Quad4GeometryAtPoint,
};
use crate::tet4::{
    tet4_element_body_forces, tet4_element_internal_forces, tet4_element_stiffness,
    tet4_gauss_point, tet4_strain_at, tri3_face_pressure, tri3_face_traction_uniform,
    Tet4GeometryAtPoint,
};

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
    ///
    /// For `SymmetricLower` only entries with `row >= col` are kept; for `SymmetricUpper`
    /// only entries with `row <= col` are kept; for `General` all entries are kept.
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

/// Optional linearly varying Neumann traction along a canonical 2D element edge.
///
/// `traction_n0` applies at the first local node of `face_idx`, and `traction_n1` at the second.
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

/// Linear & internal-force FEM assembler operating on SoA `(CellType, PropertyId)` element blocks
/// supporting `Quad4`, `Tet4`, and `Hex8` (including mixed 3D `Tet4 + Hex8` meshes).
pub struct FemAssembler {
    config: FemAssemblyConfig,
    materials: BTreeMap<MaterialId, Arc<dyn ConstitutiveModel>>,
}

impl FemAssembler {
    pub fn new(config: FemAssemblyConfig) -> Self {
        Self {
            config,
            materials: BTreeMap::new(),
        }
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

    /// Builds a deterministic serial `DofLayout` from element blocks (`Quad4`: `Tx/Ty`,
    /// `Tet4`/`Hex8`: `Tx/Ty/Tz`).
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
                CellType::Quad4 => {
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &[DofKind::Tx, DofKind::Ty]);
                    }
                }
                CellType::Tet4 | CellType::Hex8 => {
                    for &nid in &block.connectivity {
                        builder.activate_node_dofs(nid, &[DofKind::Tx, DofKind::Ty, DofKind::Tz]);
                    }
                }
                other => {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::UnsupportedElement,
                        format!(
                            "FemAssembler supports Quad4, Tet4, and Hex8 only, got {:?}",
                            other
                        ),
                    ));
                }
            }
        }

        // Activate on-demand DOFs referenced by internal MPC / RBE2 coupling equations
        // (e.g., master reference node translations and rotations Rx/Ry/Rz per §4.2).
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
            materials: self.materials.clone(),
        };
        sub_assembler.assemble_physical_system(case, lc.load_set_id, lc.constraint_set_id, versions)
    }

    /// Assembles the untransformed physical-space linear system `PhysicalSystem` (`K`, `f_ext`, `C_s`, `C_m`).
    pub fn assemble_physical_system(
        &self,
        case: &CaseIR,
        load_set_id: Option<u32>,
        constraint_set_id: Option<u32>,
        versions: VersionChain,
    ) -> KernelResult<PhysicalSystem> {
        self.assemble_physical_system_with_extra_loads(
            case,
            load_set_id,
            &ExtraNeumannLoads::default(),
            constraint_set_id,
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
        self.assemble_physical_system_with_extra_loads(
            case,
            load_set_id,
            &extra,
            constraint_set_id,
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

        let dof_layout = Self::build_dof_layout_with_constraints(&case.mesh, constraint_set)?;
        let n_dofs = dof_layout.num_dofs();

        let approx_triplets: usize = case
            .mesh
            .blocks
            .iter()
            .map(|b| {
                let edofs = match b.cell_type {
                    CellType::Quad4 => 8,
                    CellType::Tet4 => 12,
                    CellType::Hex8 => 24,
                    _ => 0,
                };
                let per_elem = match self.config.storage {
                    MatrixStorage::General => edofs * edofs,
                    MatrixStorage::SymmetricLower | MatrixStorage::SymmetricUpper => {
                        edofs * (edofs + 1) / 2
                    }
                };
                b.num_elems() * per_elem
            })
            .sum();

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

        // Pre-index element locations for O(1) traction/pressure lookup.
        let mut elem_lookup: HashMap<ElemId, (usize, usize)> =
            HashMap::with_capacity(case.mesh.num_elements());
        for (b_idx, block) in case.mesh.blocks.iter().enumerate() {
            for (local_idx, &eid) in block.elem_ids.iter().enumerate() {
                elem_lookup.insert(eid, (b_idx, local_idx));
            }
        }

        // Assemble each (CellType, PropertyId) SoA block.
        for (block_index, block) in case.mesh.blocks.iter().enumerate() {
            let num_elems = block.num_elems();
            if num_elems == 0 {
                continue;
            }

            match block.cell_type {
                CellType::Quad4 => {
                    let sym = self.assemble_quad4_block(
                        case,
                        block_index,
                        block,
                        &dof_layout,
                        require_sym,
                        load_set,
                        &mut builder,
                        &mut f_ext,
                    )?;
                    all_symmetric &= sym;
                }
                CellType::Tet4 => {
                    let sym = self.assemble_tet4_block(
                        case,
                        block_index,
                        block,
                        &dof_layout,
                        require_sym,
                        load_set,
                        &mut builder,
                        &mut f_ext,
                    )?;
                    all_symmetric &= sym;
                }
                CellType::Hex8 => {
                    let sym = self.assemble_hex8_block(
                        case,
                        block_index,
                        block,
                        &dof_layout,
                        require_sym,
                        load_set,
                        &mut builder,
                        &mut f_ext,
                    )?;
                    all_symmetric &= sym;
                }
                other => {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::UnsupportedElement,
                        format!(
                            "FemAssembler supports Quad4, Tet4, and Hex8 only, got {:?}",
                            other
                        ),
                    ));
                }
            }
        }

        // Assemble nodal loads and uniform surface tractions from LoadSet.
        if let Some(ls) = load_set {
            assemble_nodal_and_surface_loads(case, &dof_layout, &elem_lookup, ls, &mut f_ext)?;
        }

        // Assemble extra linearly varying 2D edge tractions.
        for lt in &extra_loads.linear_edge_tractions {
            assemble_linear_edge_traction(case, &dof_layout, &elem_lookup, lt, &mut f_ext)?;
        }

        // Assemble extra uniform surface pressures (Quad4/Tet4/Hex8).
        for sp in &extra_loads.surface_pressures {
            assemble_surface_pressure(case, &dof_layout, &elem_lookup, sp, &mut f_ext)?;
        }

        // Assemble support (C_s) and internal MPC (C_m) constraint matrices if present.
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
        let expected_definiteness = if !all_symmetric {
            ExpectedDefiniteness::Unknown
        } else if constraints_support.is_some() {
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

    #[allow(clippy::too_many_arguments)]
    fn assemble_quad4_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &kits::variational::ElementBlock,
        dof_layout: &DofLayout,
        require_sym: bool,
        load_set: Option<&LoadSet>,
        builder: &mut SparseMatrixBuilder,
        f_ext: &mut [f64],
    ) -> KernelResult<bool> {
        let num_elems = block.num_elems();
        let (mode, thickness, mat_id) = resolve_quad4_section(case, block.property_id)?;
        let model = self.resolve_material(mat_id)?;

        let block_gauss: Vec<[Quad4GeometryAtPoint; 4]> = if self.config.deterministic {
            (0..num_elems)
                .map(|e| {
                    let nodes = block.nodes_of(e);
                    let coords = quad4_node_coords_2d(&case.mesh, nodes);
                    let eid = block.elem_ids[e];
                    let ext_id = case.mesh.external_ids.external_elem_id(eid);
                    quad4_gauss_points(&coords, Some(eid), ext_id)
                })
                .collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(|e| {
                    let nodes = block.nodes_of(e);
                    let coords = quad4_node_coords_2d(&case.mesh, nodes);
                    let eid = block.elem_ids[e];
                    let ext_id = case.mesh.external_ids.external_elem_id(eid);
                    quad4_gauss_points(&coords, Some(eid), ext_id)
                })
                .collect::<KernelResult<Vec<_>>>()?
        };

        let num_gp = num_elems * 4;
        let tangents = eval_block_tangents(model, mode, num_gp, block_index)?;
        let block_is_sym = tangents.iter().all(|d6| {
            let d = extract_in_plane_tangent_3x3(d6);
            let s = d.iter().flatten().map(|v| v.abs()).fold(1.0_f64, f64::max);
            (d[0][1] - d[1][0]).abs() <= 1e-13 * s
                && (d[0][2] - d[2][0]).abs() <= 1e-13 * s
                && (d[1][2] - d[2][1]).abs() <= 1e-13 * s
        });

        let elem_contributions: Vec<([usize; 8], [[f64; 8]; 8])> = if self.config.deterministic {
            (0..num_elems)
                .map(|e| {
                    let dofs = quad4_elem_dofs(dof_layout, block.nodes_of(e))?;
                    let gp_t = [
                        tangents[4 * e],
                        tangents[4 * e + 1],
                        tangents[4 * e + 2],
                        tangents[4 * e + 3],
                    ];
                    let ke =
                        quad4_element_stiffness(&block_gauss[e], &gp_t, thickness, require_sym)?;
                    Ok((dofs, ke))
                })
                .collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(|e| {
                    let dofs = quad4_elem_dofs(dof_layout, block.nodes_of(e))?;
                    let gp_t = [
                        tangents[4 * e],
                        tangents[4 * e + 1],
                        tangents[4 * e + 2],
                        tangents[4 * e + 3],
                    ];
                    let ke =
                        quad4_element_stiffness(&block_gauss[e], &gp_t, thickness, require_sym)?;
                    Ok((dofs, ke))
                })
                .collect::<KernelResult<Vec<_>>>()?
        };

        for (dofs, ke) in &elem_contributions {
            builder.add_element_matrix(dofs, ke);
        }

        if let Some(ls) = load_set {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                if bf.force_per_vol.iter().any(|v| !v.is_finite()) {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::NonFiniteValue,
                        "Non-finite body force entry in LoadSet",
                    ));
                }
                let b2 = [bf.force_per_vol[0], bf.force_per_vol[1]];
                for (e, (dofs, _)) in elem_contributions.iter().enumerate() {
                    let fe = quad4_element_body_forces(&block_gauss[e], b2, thickness);
                    for a in 0..8 {
                        f_ext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(block_is_sym)
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_tet4_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &kits::variational::ElementBlock,
        dof_layout: &DofLayout,
        require_sym: bool,
        load_set: Option<&LoadSet>,
        builder: &mut SparseMatrixBuilder,
        f_ext: &mut [f64],
    ) -> KernelResult<bool> {
        let num_elems = block.num_elems();
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Tet4)?;
        let model = self.resolve_material(mat_id)?;

        let block_gauss: Vec<Tet4GeometryAtPoint> = if self.config.deterministic {
            (0..num_elems)
                .map(|e| {
                    let nodes = block.nodes_of(e);
                    let coords = node_coords_3d::<4>(&case.mesh, nodes);
                    let eid = block.elem_ids[e];
                    let ext_id = case.mesh.external_ids.external_elem_id(eid);
                    tet4_gauss_point(&coords, Some(eid), ext_id)
                })
                .collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(|e| {
                    let nodes = block.nodes_of(e);
                    let coords = node_coords_3d::<4>(&case.mesh, nodes);
                    let eid = block.elem_ids[e];
                    let ext_id = case.mesh.external_ids.external_elem_id(eid);
                    tet4_gauss_point(&coords, Some(eid), ext_id)
                })
                .collect::<KernelResult<Vec<_>>>()?
        };

        let tangents = eval_block_tangents(model, AnalysisMode::Solid3D, num_elems, block_index)?;

        let elem_contributions: Vec<([usize; 12], [[f64; 12]; 12], bool)> =
            if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let dofs = solid3d_elem_dofs::<4, 12>(dof_layout, block.nodes_of(e))?;
                        let (ke, sym) =
                            tet4_element_stiffness(&block_gauss[e], &tangents[e], require_sym)?;
                        Ok((dofs, ke, sym))
                    })
                    .collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let dofs = solid3d_elem_dofs::<4, 12>(dof_layout, block.nodes_of(e))?;
                        let (ke, sym) =
                            tet4_element_stiffness(&block_gauss[e], &tangents[e], require_sym)?;
                        Ok((dofs, ke, sym))
                    })
                    .collect::<KernelResult<Vec<_>>>()?
            };

        let mut block_is_sym = true;
        for (dofs, ke, sym) in &elem_contributions {
            block_is_sym &= *sym;
            builder.add_element_matrix(dofs, ke);
        }

        if let Some(ls) = load_set {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                if bf.force_per_vol.iter().any(|v| !v.is_finite()) {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::NonFiniteValue,
                        "Non-finite body force entry in LoadSet",
                    ));
                }
                for (e, (dofs, _, _)) in elem_contributions.iter().enumerate() {
                    let fe = tet4_element_body_forces(&block_gauss[e], bf.force_per_vol);
                    for a in 0..12 {
                        f_ext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(block_is_sym)
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_hex8_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &kits::variational::ElementBlock,
        dof_layout: &DofLayout,
        require_sym: bool,
        load_set: Option<&LoadSet>,
        builder: &mut SparseMatrixBuilder,
        f_ext: &mut [f64],
    ) -> KernelResult<bool> {
        let num_elems = block.num_elems();
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Hex8)?;
        let model = self.resolve_material(mat_id)?;

        let block_gauss: Vec<[Hex8GeometryAtPoint; 8]> = if self.config.deterministic {
            (0..num_elems)
                .map(|e| {
                    let nodes = block.nodes_of(e);
                    let coords = node_coords_3d::<8>(&case.mesh, nodes);
                    let eid = block.elem_ids[e];
                    let ext_id = case.mesh.external_ids.external_elem_id(eid);
                    hex8_gauss_points(&coords, Some(eid), ext_id)
                })
                .collect::<KernelResult<Vec<_>>>()?
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(|e| {
                    let nodes = block.nodes_of(e);
                    let coords = node_coords_3d::<8>(&case.mesh, nodes);
                    let eid = block.elem_ids[e];
                    let ext_id = case.mesh.external_ids.external_elem_id(eid);
                    hex8_gauss_points(&coords, Some(eid), ext_id)
                })
                .collect::<KernelResult<Vec<_>>>()?
        };

        let num_gp = num_elems * 8;
        let tangents = eval_block_tangents(model, AnalysisMode::Solid3D, num_gp, block_index)?;

        let elem_contributions: Vec<([usize; 24], [[f64; 24]; 24], bool)> =
            if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let dofs = solid3d_elem_dofs::<8, 24>(dof_layout, block.nodes_of(e))?;
                        let gp_t: [[f64; 36]; 8] =
                            tangents[8 * e..8 * e + 8].try_into().expect("8 tangents");
                        let (ke, sym) =
                            hex8_element_stiffness(&block_gauss[e], &gp_t, require_sym)?;
                        Ok((dofs, ke, sym))
                    })
                    .collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let dofs = solid3d_elem_dofs::<8, 24>(dof_layout, block.nodes_of(e))?;
                        let gp_t: [[f64; 36]; 8] =
                            tangents[8 * e..8 * e + 8].try_into().expect("8 tangents");
                        let (ke, sym) =
                            hex8_element_stiffness(&block_gauss[e], &gp_t, require_sym)?;
                        Ok((dofs, ke, sym))
                    })
                    .collect::<KernelResult<Vec<_>>>()?
            };

        let mut block_is_sym = true;
        for (dofs, ke, sym) in &elem_contributions {
            block_is_sym &= *sym;
            builder.add_element_matrix(dofs, ke);
        }

        if let Some(ls) = load_set {
            for bf in &ls.body_forces {
                if bf.property_id.is_some() && bf.property_id != Some(block.property_id) {
                    continue;
                }
                if bf.force_per_vol.iter().any(|v| !v.is_finite()) {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::NonFiniteValue,
                        "Non-finite body force entry in LoadSet",
                    ));
                }
                for (e, (dofs, _, _)) in elem_contributions.iter().enumerate() {
                    let fe = hex8_element_body_forces(&block_gauss[e], bf.force_per_vol);
                    for a in 0..24 {
                        f_ext[dofs[a]] += fe[a];
                    }
                }
            }
        }

        Ok(block_is_sym)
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

    /// Computes physical-space internal nodal forces `f_int(u)` and Gauss-point strains/stresses
    /// using the registered `ConstitutiveModel`s (matching `r = f_int(u) - f_ext`).
    pub fn compute_internal_forces(
        &self,
        case: &CaseIR,
        physical: &PhysicalSystem,
        u: &[f64],
    ) -> KernelResult<InternalForceRecovery> {
        case.validate()?;
        let n_dofs = physical.dof_layout.num_dofs();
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
                "Non-finite displacement entry passed to compute_internal_forces",
            ));
        }

        let mut f_int = vec![0.0; n_dofs];
        let mut recovered_blocks = Vec::with_capacity(case.mesh.blocks.len());

        for (block_index, block) in case.mesh.blocks.iter().enumerate() {
            let block_rec = match block.cell_type {
                CellType::Quad4 => {
                    self.recover_quad4_block(case, block_index, block, physical, u, &mut f_int)?
                }
                CellType::Tet4 => {
                    self.recover_tet4_block(case, block_index, block, physical, u, &mut f_int)?
                }
                CellType::Hex8 => {
                    self.recover_hex8_block(case, block_index, block, physical, u, &mut f_int)?
                }
                other => {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::UnsupportedElement,
                        format!(
                            "compute_internal_forces supports Quad4, Tet4, and Hex8 only, got {:?}",
                            other
                        ),
                    ));
                }
            };
            recovered_blocks.push(block_rec);
        }

        Ok(InternalForceRecovery {
            f_int,
            blocks: recovered_blocks,
        })
    }

    fn recover_quad4_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &kits::variational::ElementBlock,
        physical: &PhysicalSystem,
        u: &[f64],
        f_int: &mut [f64],
    ) -> KernelResult<BlockGaussRecovery> {
        let (mode, thickness, mat_id) = resolve_quad4_section(case, block.property_id)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids: Vec<Option<i64>> = block
            .elem_ids
            .iter()
            .map(|&eid| case.mesh.external_ids.external_elem_id(eid))
            .collect();

        if num_elems == 0 {
            return Ok(empty_block_recovery(
                block_index,
                block,
                mat_id,
                4,
                external_elem_ids,
            ));
        }

        let per_elem: Vec<([usize; 8], [Quad4GeometryAtPoint; 4], [EngineeringStrain; 4])> =
            if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let nodes = block.nodes_of(e);
                        let dofs = quad4_elem_dofs(&physical.dof_layout, nodes)?;
                        let u_e = gather_dofs::<8>(u, &dofs);
                        let coords = quad4_node_coords_2d(&case.mesh, nodes);
                        let eid = block.elem_ids[e];
                        let gauss = quad4_gauss_points(&coords, Some(eid), external_elem_ids[e])?;
                        let strains = [
                            quad4_strain_at(&gauss[0].b, &u_e),
                            quad4_strain_at(&gauss[1].b, &u_e),
                            quad4_strain_at(&gauss[2].b, &u_e),
                            quad4_strain_at(&gauss[3].b, &u_e),
                        ];
                        Ok((dofs, gauss, strains))
                    })
                    .collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let nodes = block.nodes_of(e);
                        let dofs = quad4_elem_dofs(&physical.dof_layout, nodes)?;
                        let u_e = gather_dofs::<8>(u, &dofs);
                        let coords = quad4_node_coords_2d(&case.mesh, nodes);
                        let eid = block.elem_ids[e];
                        let gauss = quad4_gauss_points(&coords, Some(eid), external_elem_ids[e])?;
                        let strains = [
                            quad4_strain_at(&gauss[0].b, &u_e),
                            quad4_strain_at(&gauss[1].b, &u_e),
                            quad4_strain_at(&gauss[2].b, &u_e),
                            quad4_strain_at(&gauss[3].b, &u_e),
                        ];
                        Ok((dofs, gauss, strains))
                    })
                    .collect::<KernelResult<Vec<_>>>()?
            };

        let num_gp = num_elems * 4;
        let mut gauss_coords = Vec::with_capacity(num_gp);
        let mut strains = Vec::with_capacity(num_gp);
        for (_, gauss, elem_strains) in &per_elem {
            for gp in 0..4 {
                gauss_coords.push([gauss[gp].coords[0], gauss[gp].coords[1], 0.0]);
                strains.push(elem_strains[gp]);
            }
        }

        let stresses = eval_block_stresses(model, mode, &strains, block_index)?;

        let elem_fint: Vec<[f64; 8]> = if self.config.deterministic {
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

        for (e, fe) in elem_fint.iter().enumerate() {
            let dofs = &per_elem[e].0;
            for a in 0..8 {
                f_int[dofs[a]] += fe[a];
            }
        }

        Ok(BlockGaussRecovery {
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
        })
    }

    fn recover_tet4_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &kits::variational::ElementBlock,
        physical: &PhysicalSystem,
        u: &[f64],
        f_int: &mut [f64],
    ) -> KernelResult<BlockGaussRecovery> {
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Tet4)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids: Vec<Option<i64>> = block
            .elem_ids
            .iter()
            .map(|&eid| case.mesh.external_ids.external_elem_id(eid))
            .collect();

        if num_elems == 0 {
            return Ok(empty_block_recovery(
                block_index,
                block,
                mat_id,
                1,
                external_elem_ids,
            ));
        }

        let per_elem: Vec<([usize; 12], Tet4GeometryAtPoint, EngineeringStrain)> =
            if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let nodes = block.nodes_of(e);
                        let dofs = solid3d_elem_dofs::<4, 12>(&physical.dof_layout, nodes)?;
                        let u_e = gather_dofs::<12>(u, &dofs);
                        let coords = node_coords_3d::<4>(&case.mesh, nodes);
                        let eid = block.elem_ids[e];
                        let gauss = tet4_gauss_point(&coords, Some(eid), external_elem_ids[e])?;
                        let strain = tet4_strain_at(&gauss.b, &u_e);
                        Ok((dofs, gauss, strain))
                    })
                    .collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let nodes = block.nodes_of(e);
                        let dofs = solid3d_elem_dofs::<4, 12>(&physical.dof_layout, nodes)?;
                        let u_e = gather_dofs::<12>(u, &dofs);
                        let coords = node_coords_3d::<4>(&case.mesh, nodes);
                        let eid = block.elem_ids[e];
                        let gauss = tet4_gauss_point(&coords, Some(eid), external_elem_ids[e])?;
                        let strain = tet4_strain_at(&gauss.b, &u_e);
                        Ok((dofs, gauss, strain))
                    })
                    .collect::<KernelResult<Vec<_>>>()?
            };

        let mut gauss_coords = Vec::with_capacity(num_elems);
        let mut strains = Vec::with_capacity(num_elems);
        for (_, gauss, strain) in &per_elem {
            gauss_coords.push(gauss.coords);
            strains.push(*strain);
        }

        let stresses = eval_block_stresses(model, AnalysisMode::Solid3D, &strains, block_index)?;

        let elem_fint: Vec<[f64; 12]> = if self.config.deterministic {
            (0..num_elems)
                .map(|e| tet4_element_internal_forces(&per_elem[e].1, &stresses[e]))
                .collect()
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(|e| tet4_element_internal_forces(&per_elem[e].1, &stresses[e]))
                .collect()
        };

        for (e, fe) in elem_fint.iter().enumerate() {
            let dofs = &per_elem[e].0;
            for a in 0..12 {
                f_int[dofs[a]] += fe[a];
            }
        }

        Ok(BlockGaussRecovery {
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
        })
    }

    fn recover_hex8_block(
        &self,
        case: &CaseIR,
        block_index: usize,
        block: &kits::variational::ElementBlock,
        physical: &PhysicalSystem,
        u: &[f64],
        f_int: &mut [f64],
    ) -> KernelResult<BlockGaussRecovery> {
        let mat_id = resolve_solid3d_section(case, block.property_id, CellType::Hex8)?;
        let model = self.resolve_material(mat_id)?;
        let num_elems = block.num_elems();
        let external_elem_ids: Vec<Option<i64>> = block
            .elem_ids
            .iter()
            .map(|&eid| case.mesh.external_ids.external_elem_id(eid))
            .collect();

        if num_elems == 0 {
            return Ok(empty_block_recovery(
                block_index,
                block,
                mat_id,
                8,
                external_elem_ids,
            ));
        }

        let per_elem: Vec<([usize; 24], [Hex8GeometryAtPoint; 8], [EngineeringStrain; 8])> =
            if self.config.deterministic {
                (0..num_elems)
                    .map(|e| {
                        let nodes = block.nodes_of(e);
                        let dofs = solid3d_elem_dofs::<8, 24>(&physical.dof_layout, nodes)?;
                        let u_e = gather_dofs::<24>(u, &dofs);
                        let coords = node_coords_3d::<8>(&case.mesh, nodes);
                        let eid = block.elem_ids[e];
                        let gauss = hex8_gauss_points(&coords, Some(eid), external_elem_ids[e])?;
                        let mut strains = [EngineeringStrain::ZERO; 8];
                        for gp in 0..8 {
                            strains[gp] = hex8_strain_at(&gauss[gp].b, &u_e);
                        }
                        Ok((dofs, gauss, strains))
                    })
                    .collect::<KernelResult<Vec<_>>>()?
            } else {
                (0..num_elems)
                    .into_par_iter()
                    .map(|e| {
                        let nodes = block.nodes_of(e);
                        let dofs = solid3d_elem_dofs::<8, 24>(&physical.dof_layout, nodes)?;
                        let u_e = gather_dofs::<24>(u, &dofs);
                        let coords = node_coords_3d::<8>(&case.mesh, nodes);
                        let eid = block.elem_ids[e];
                        let gauss = hex8_gauss_points(&coords, Some(eid), external_elem_ids[e])?;
                        let mut strains = [EngineeringStrain::ZERO; 8];
                        for gp in 0..8 {
                            strains[gp] = hex8_strain_at(&gauss[gp].b, &u_e);
                        }
                        Ok((dofs, gauss, strains))
                    })
                    .collect::<KernelResult<Vec<_>>>()?
            };

        let num_gp = num_elems * 8;
        let mut gauss_coords = Vec::with_capacity(num_gp);
        let mut strains = Vec::with_capacity(num_gp);
        for (_, gauss, elem_strains) in &per_elem {
            for gp in 0..8 {
                gauss_coords.push(gauss[gp].coords);
                strains.push(elem_strains[gp]);
            }
        }

        let stresses = eval_block_stresses(model, AnalysisMode::Solid3D, &strains, block_index)?;

        let elem_fint: Vec<[f64; 24]> = if self.config.deterministic {
            (0..num_elems)
                .map(|e| {
                    let s8: [Stress; 8] = stresses[8 * e..8 * e + 8].try_into().expect("8 stresses");
                    hex8_element_internal_forces(&per_elem[e].1, &s8)
                })
                .collect()
        } else {
            (0..num_elems)
                .into_par_iter()
                .map(|e| {
                    let s8: [Stress; 8] = stresses[8 * e..8 * e + 8].try_into().expect("8 stresses");
                    hex8_element_internal_forces(&per_elem[e].1, &s8)
                })
                .collect()
        };

        for (e, fe) in elem_fint.iter().enumerate() {
            let dofs = &per_elem[e].0;
            for a in 0..24 {
                f_int[dofs[a]] += fe[a];
            }
        }

        Ok(BlockGaussRecovery {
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
        })
    }
}

fn empty_block_recovery(
    block_index: usize,
    block: &kits::variational::ElementBlock,
    mat_id: MaterialId,
    gauss_points_per_elem: usize,
    external_elem_ids: Vec<Option<i64>>,
) -> BlockGaussRecovery {
    BlockGaussRecovery {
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
    }
}

fn eval_block_tangents(
    model: &dyn ConstitutiveModel,
    mode: AnalysisMode,
    num_gp: usize,
    block_index: usize,
) -> KernelResult<Vec<[f64; 36]>> {
    let zero_strains = vec![EngineeringStrain::ZERO; num_gp];
    let mut stresses = vec![Stress::ZERO; num_gp];
    let mut tangents = vec![[0.0; 36]; num_gp];
    let input = ConstitutiveBatchInput {
        mode,
        strains: &zero_strains,
        committed_state: None,
    };
    let mut output = ConstitutiveBatchOutput {
        stresses: &mut stresses,
        tangents: Some(&mut tangents),
        trial_state: None,
    };
    model.evaluate_batch(&input, &mut output)?;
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
    Ok(tangents)
}

fn eval_block_stresses(
    model: &dyn ConstitutiveModel,
    mode: AnalysisMode,
    strains: &[EngineeringStrain],
    block_index: usize,
) -> KernelResult<Vec<Stress>> {
    let mut stresses = vec![Stress::ZERO; strains.len()];
    let input = ConstitutiveBatchInput {
        mode,
        strains,
        committed_state: None,
    };
    let mut output = ConstitutiveBatchOutput {
        stresses: &mut stresses,
        tangents: None,
        trial_state: None,
    };
    model.evaluate_batch(&input, &mut output)?;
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
    Ok(stresses)
}

#[inline]
fn gather_dofs<const N: usize>(u: &[f64], dofs: &[usize; N]) -> [f64; N] {
    let mut out = [0.0; N];
    for i in 0..N {
        out[i] = u[dofs[i]];
    }
    out
}

fn resolve_quad4_section(
    case: &CaseIR,
    property_id: PropertyId,
) -> KernelResult<(AnalysisMode, f64, MaterialId)> {
    let prop = case.properties.get(&property_id).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Missing PropertySpec for {:?}", property_id),
        )
    })?;

    match prop.section {
        SectionSpec::Solid2DPlaneStress { thickness } => {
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
        other => Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::UnsupportedElement,
            format!(
                "Quad4 requires Solid2DPlaneStress or Solid2DPlaneStrain section, got {:?}",
                other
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
    match prop.section {
        SectionSpec::Solid3D => Ok(prop.material_id),
        other => Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::UnsupportedElement,
            format!("{:?} requires SectionSpec::Solid3D, got {:?}", cell_type, other),
        )),
    }
}

fn quad4_node_coords_2d(mesh: &MeshIR, nodes: &[NodeId]) -> [[f64; 2]; 4] {
    [
        [mesh.coords[nodes[0].0][0], mesh.coords[nodes[0].0][1]],
        [mesh.coords[nodes[1].0][0], mesh.coords[nodes[1].0][1]],
        [mesh.coords[nodes[2].0][0], mesh.coords[nodes[2].0][1]],
        [mesh.coords[nodes[3].0][0], mesh.coords[nodes[3].0][1]],
    ]
}

fn node_coords_3d<const N: usize>(mesh: &MeshIR, nodes: &[NodeId]) -> [[f64; 3]; N] {
    let mut out = [[0.0; 3]; N];
    for a in 0..N {
        out[a] = mesh.coords[nodes[a].0];
    }
    out
}

fn quad4_elem_dofs(layout: &DofLayout, nodes: &[NodeId]) -> KernelResult<[usize; 8]> {
    let mut dofs = [0usize; 8];
    for a in 0..4 {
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

fn assemble_nodal_and_surface_loads(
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
        let nodes = block.nodes_of(local_idx);

        match block.cell_type {
            CellType::Quad4 => {
                let (_, thickness, _) = resolve_quad4_section(case, block.property_id)?;
                let n0 = nodes[face[0]];
                let n1 = nodes[face[1]];
                let p0 = [case.mesh.coords[n0.0][0], case.mesh.coords[n0.0][1]];
                let p1 = [case.mesh.coords[n1.0][0], case.mesh.coords[n1.0][1]];
                let fe =
                    quad4_edge_traction_uniform(p0, p1, [tr.traction[0], tr.traction[1]], thickness)?;
                scatter_edge_forces_2d(layout, n0, n1, &fe, f_ext)?;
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
            CellType::Hex8 => {
                let f_nodes = [
                    nodes[face[0]],
                    nodes[face[1]],
                    nodes[face[2]],
                    nodes[face[3]],
                ];
                let coords = [
                    case.mesh.coords[f_nodes[0].0],
                    case.mesh.coords[f_nodes[1].0],
                    case.mesh.coords[f_nodes[2].0],
                    case.mesh.coords[f_nodes[3].0],
                ];
                let fe = quad4_face_3d_traction_uniform(&coords, tr.traction)?;
                scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)?;
            }
            other => {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::UnsupportedElement,
                    format!("SurfaceTraction unsupported for {:?}", other),
                ));
            }
        }
    }

    Ok(())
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
    if block.cell_type != CellType::Quad4 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::UnsupportedElement,
            format!(
                "LinearEdgeTraction requires 2D Quad4 element, got {:?}",
                block.cell_type
            ),
        ));
    }
    let (_, thickness, _) = resolve_quad4_section(case, block.property_id)?;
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
    let n0 = nodes[face[0]];
    let n1 = nodes[face[1]];
    let p0 = [case.mesh.coords[n0.0][0], case.mesh.coords[n0.0][1]];
    let p1 = [case.mesh.coords[n1.0][0], case.mesh.coords[n1.0][1]];
    let fe = quad4_edge_traction_linear(p0, p1, tr.traction_n0, tr.traction_n1, thickness)?;
    scatter_edge_forces_2d(layout, n0, n1, &fe, f_ext)
}

fn assemble_surface_pressure(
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
    let nodes = block.nodes_of(local_idx);

    match block.cell_type {
        CellType::Quad4 => {
            let (_, thickness, _) = resolve_quad4_section(case, block.property_id)?;
            let n0 = nodes[face[0]];
            let n1 = nodes[face[1]];
            let p0 = [case.mesh.coords[n0.0][0], case.mesh.coords[n0.0][1]];
            let p1 = [case.mesh.coords[n1.0][0], case.mesh.coords[n1.0][1]];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let len = (dx * dx + dy * dy).sqrt();
            if !len.is_finite() || len <= 0.0 {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    "Degenerate zero-length Quad4 edge in SurfacePressure",
                ));
            }
            // Counter-clockwise edge outward normal = (dy/L, -dx/L); inward pressure traction = -p * n.
            let traction = [-sp.pressure * dy / len, sp.pressure * dx / len];
            let fe = quad4_edge_traction_uniform(p0, p1, traction, thickness)?;
            scatter_edge_forces_2d(layout, n0, n1, &fe, f_ext)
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
        CellType::Hex8 => {
            let f_nodes = [
                nodes[face[0]],
                nodes[face[1]],
                nodes[face[2]],
                nodes[face[3]],
            ];
            let coords = [
                case.mesh.coords[f_nodes[0].0],
                case.mesh.coords[f_nodes[1].0],
                case.mesh.coords[f_nodes[2].0],
                case.mesh.coords[f_nodes[3].0],
            ];
            let fe = quad4_face_3d_pressure(&coords, sp.pressure)?;
            scatter_face_forces_3d(layout, &f_nodes, &fe, f_ext)
        }
        other => Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::UnsupportedElement,
            format!("SurfacePressure unsupported for {:?}", other),
        )),
    }
}

fn scatter_edge_forces_2d(
    layout: &DofLayout,
    n0: NodeId,
    n1: NodeId,
    fe: &[f64; 4],
    f_ext: &mut [f64],
) -> KernelResult<()> {
    let d0x = layout.node_dof(n0, DofKind::Tx).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Missing Tx DOF for {:?}", n0),
        )
    })?;
    let d0y = layout.node_dof(n0, DofKind::Ty).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Missing Ty DOF for {:?}", n0),
        )
    })?;
    let d1x = layout.node_dof(n1, DofKind::Tx).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Missing Tx DOF for {:?}", n1),
        )
    })?;
    let d1y = layout.node_dof(n1, DofKind::Ty).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Missing Ty DOF for {:?}", n1),
        )
    })?;
    f_ext[d0x] += fe[0];
    f_ext[d0y] += fe[1];
    f_ext[d1x] += fe[2];
    f_ext[d1y] += fe[3];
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
