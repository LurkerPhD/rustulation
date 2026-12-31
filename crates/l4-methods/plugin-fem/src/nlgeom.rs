//! Total Lagrangian finite-strain (`NLGEOM`) element formulation and global assembly (`Wave 13`).
//!
//! Supports all 2D (`Tri3`, `Quad4`, `Quad8`) and 3D (`Tet4`, `Tet10`, `Hex8`, `Hex20`) solid
//! elements using contiguous SoA batch constitutive calls (`FiniteStrainConstitutiveModel::evaluate_finite_batch`):
//! - Deformation gradient: $\mathbf{F} = \mathbf{I} + \sum_a \mathbf{u}_a \otimes \nabla_X N_a$
//! - Exact nonlinear strain-displacement matrix $\mathbf{B}_L(\mathbf{F})$ (`δE^eng = B_L δu`)
//! - Internal force vector: $\mathbf{f}_{\text{int}} = \int_{\Omega_0} \mathbf{B}_L^T \mathbf{S} \, dV_0$
//! - Exact consistent tangent:
//!   $\mathbf{K}_T = \mathbf{K}_M + \mathbf{K}_G = \int_{\Omega_0} \mathbf{B}_L^T \mathbb{D} \mathbf{B}_L \, dV_0 + \int_{\Omega_0} ((\nabla_X N)^T \mathbf{S} (\nabla_X N)) \otimes \mathbf{I}_d \, dV_0$

use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::plugin::Symmetry;
use kernel::telemetry::KernelResult;
use continuum::{
    AnalysisMode, DeformationGradient, EngineeringStrain, FiniteStrainConstitutiveModel, Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use fem_ir::{CaseIR, CellType, DofKind, DofLayout, ElementBlock, MaterialId, NodeId};

use crate::assembly::{BlockGaussRecovery, BlockMaterialState, SparseMatrixBuilder};
use crate::beam::{
    beam_geometry, beam_global_stiffness, beam_recover_with_thermal, BeamMaterial, BeamProperties,
};
use crate::corotational::{
    basis_rows_to_rotation_matrix, eval_corotational_element, local_deformation_to_initial_global,
    rotate_global_stiffness_to_local, CorotationalFrameKind,
};
use crate::hex20::{hex20_gauss_points, hex20_gauss_rule};
use crate::hex8::{hex8_gauss_points, HEX8_GAUSS_WEIGHTS};
use crate::pyramid5::{pyramid5_gauss_points, PYRAMID5_GAUSS_WEIGHTS};
use crate::quad4::{extract_in_plane_tangent_3x3, quad4_gauss_points, QUAD4_GAUSS_WEIGHTS};
use crate::quad8::{quad8_gauss_points, QUAD8_GAUSS_WEIGHTS};
use crate::shell::{
    quad4_shell_geometry, quad4_shell_recover_with_thermal, quad4_shell_stiffness,
    quad8_shell_geometry, quad8_shell_recover_with_thermal, quad8_shell_stiffness,
    shell_element_theta_rad, tri3_shell_geometry, tri3_shell_recover_with_thermal,
    tri3_shell_stiffness, tri6_shell_geometry, tri6_shell_recover_with_thermal,
    tri6_shell_stiffness, ShellConstitutive,
};
use crate::tet10::{tet10_gauss_points, TET10_GAUSS_WEIGHTS};
use crate::tet4::{tet4_gauss_point, TET4_GAUSS_WEIGHT};
use crate::tri3::{tri3_gauss_point, TRI3_GAUSS_WEIGHT};
use crate::tri6::{tri6_gauss_points, TRI6_GAUSS_WEIGHTS};
use crate::wedge15::{wedge15_gauss_points, wedge15_gauss_rule};
use crate::wedge6::{wedge6_gauss_points, WEDGE6_GAUSS_WEIGHTS};

/// Output of Total Lagrangian finite-strain assembly across all solid element blocks.
#[derive(Debug, Clone, PartialEq)]
pub struct TotalLagrangianResult {
    /// Assembled global consistent tangent `K_T = K_M + K_G`.
    pub tangent: CscMatrix,
    /// Assembled physical-space internal force vector `f_int(u)`.
    pub f_int: Vec<f64>,
    /// Per-block Gauss-point Green-Lagrange strains (`E`) and Cauchy stresses (`σ = (1/J) F S F^T`).
    pub blocks: Vec<BlockGaussRecovery>,
    /// Per-block Gauss-point 2nd Piola-Kirchhoff stresses (`S`).
    pub pk2_stresses: Vec<Vec<Stress>>,
    /// Per-block Gauss-point deformation gradients (`F`).
    pub deformation_gradients: Vec<Vec<DeformationGradient>>,
    /// Algorithmic symmetry of `K_T`.
    pub symmetry: Symmetry,
}

/// Assembles Total Lagrangian consistent tangent `K_T = K_M + K_G`, internal forces `f_int`,
/// Green-Lagrange strains `E`, PK2 stresses `S`, and Cauchy stresses `σ` for all solid blocks.
pub fn assemble_total_lagrangian(
    case: &CaseIR,
    dof_layout: &DofLayout,
    u_trial: &[f64],
    finite_models: &BTreeMap<MaterialId, Arc<dyn FiniteStrainConstitutiveModel>>,
    storage: MatrixStorage,
) -> KernelResult<TotalLagrangianResult> {
    case.validate()?;
    let n_dofs = dof_layout.num_dofs();
    if u_trial.len() != n_dofs {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Displacement vector length {} != num_dofs {n_dofs}", u_trial.len()),
        ));
    }
    if u_trial.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite displacement passed to assemble_total_lagrangian",
        ));
    }

    let mut builder = SparseMatrixBuilder::new(n_dofs, n_dofs, storage);
    let mut f_int = vec![0.0; n_dofs];
    let (blocks, pk2_stresses, deformation_gradients) = assemble_total_lagrangian_into(
        case,
        dof_layout,
        u_trial,
        finite_models,
        &mut builder,
        &mut f_int,
    )?;
    let tangent = builder.freeze()?;
    Ok(TotalLagrangianResult {
        tangent,
        f_int,
        blocks,
        pk2_stresses,
        deformation_gradients,
        symmetry: Symmetry::Symmetric,
    })
}

/// Appends Total Lagrangian solid element tangents and internal forces into an existing
/// `SparseMatrixBuilder` and `f_int` accumulator (stateless compatibility wrapper).
#[allow(clippy::type_complexity)]
pub fn assemble_total_lagrangian_into(
    case: &CaseIR,
    dof_layout: &DofLayout,
    u_trial: &[f64],
    finite_models: &BTreeMap<MaterialId, Arc<dyn FiniteStrainConstitutiveModel>>,
    builder: &mut SparseMatrixBuilder,
    f_int: &mut [f64],
) -> KernelResult<(
    Vec<BlockGaussRecovery>,
    Vec<Vec<Stress>>,
    Vec<Vec<DeformationGradient>>,
)> {
    let (blocks, pk2, fs, _) = assemble_total_lagrangian_stateful_into(
        case,
        dof_layout,
        u_trial,
        finite_models,
        None,
        builder,
        f_int,
    )?;
    Ok((blocks, pk2, fs))
}

/// Stateful Total Lagrangian assembly across all 2D/3D solids (`Tri3/6, Quad4/8, Tet4/10,
/// Hex8/20, Wedge6/15, Pyramid5`) and 1D finite-strain `Rod` trusses, threading read-only
/// `committed_blocks` history into stateful `FiniteStrainConstitutiveModel` plugins (e.g.
/// multiplicative finite-strain J2 plasticity) and returning fresh `trial_blocks`.
#[allow(clippy::type_complexity)]
pub fn assemble_total_lagrangian_stateful_into(
    case: &CaseIR,
    dof_layout: &DofLayout,
    u_trial: &[f64],
    finite_models: &BTreeMap<MaterialId, Arc<dyn FiniteStrainConstitutiveModel>>,
    committed_blocks: Option<&[BlockMaterialState]>,
    builder: &mut SparseMatrixBuilder,
    f_int: &mut [f64],
) -> KernelResult<(
    Vec<BlockGaussRecovery>,
    Vec<Vec<Stress>>,
    Vec<Vec<DeformationGradient>>,
    Vec<BlockMaterialState>,
)> {
    let mut blocks = Vec::with_capacity(case.mesh.blocks.len());
    let mut pk2_all = Vec::with_capacity(case.mesh.blocks.len());
    let mut f_all = Vec::with_capacity(case.mesh.blocks.len());
    let mut trial_states = Vec::with_capacity(case.mesh.blocks.len());

    for (block_index, block) in case.mesh.blocks.iter().enumerate() {
        let prop = case.properties.get(&block.property_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing PropertyId {:?} in NLGEOM assembly", block.property_id),
            )
        })?;

        // Total Lagrangian 3D finite-strain truss/rod (`CellType::Line2` + `SectionSpec::Rod`)
        if let fem_ir::SectionSpec::Rod { area, .. } = prop.section {
            if block.cell_type == CellType::Line2 {
                let mat_spec = case.materials.get(&prop.material_id).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidMaterialParams,
                        format!("Missing MaterialId {:?} for NLGEOM Rod block", prop.material_id),
                    )
                })?;
                let e_mod = mat_spec.params.get("E").copied().unwrap_or(0.0);
                let (rec, pk2, fs) = eval_tl_rod_block(
                    case,
                    block_index,
                    block,
                    prop.material_id,
                    area,
                    e_mod,
                    dof_layout,
                    u_trial,
                    builder,
                    f_int,
                )?;
                let num_gp = rec.stresses.len();
                blocks.push(rec);
                pk2_all.push(pk2);
                f_all.push(fs);
                trial_states.push(BlockMaterialState {
                    block_index,
                    num_gp,
                    num_vars: 0,
                    data: Vec::new(),
                });
                continue;
            }
        }

        // Element-Independent Co-Rotational 3D Beam (`CellType::Line2` + `SectionSpec::Beam`)
        if matches!(prop.section, fem_ir::SectionSpec::Beam { .. })
            && block.cell_type == CellType::Line2
        {
            let (rec, pk2, fs) = eval_corotational_beam_block(
                case,
                block_index,
                block,
                prop,
                dof_layout,
                u_trial,
                builder,
                f_int,
            )?;
            let num_gp = rec.stresses.len();
            blocks.push(rec);
            pk2_all.push(pk2);
            f_all.push(fs);
            trial_states.push(BlockMaterialState {
                block_index,
                num_gp,
                num_vars: 0,
                data: Vec::new(),
            });
            continue;
        }

        // Element-Independent Co-Rotational 3D Shell (`Tri3`, `Quad4`, `Tri6`, `Quad8`)
        if matches!(
            prop.section,
            fem_ir::SectionSpec::Shell { .. } | fem_ir::SectionSpec::CompositeShell { .. }
        ) && matches!(
            block.cell_type,
            CellType::Tri3 | CellType::Quad4 | CellType::Tri6 | CellType::Quad8
        ) {
            let (rec, pk2, fs) = eval_corotational_shell_block(
                case,
                block_index,
                block,
                dof_layout,
                u_trial,
                builder,
                f_int,
            )?;
            let num_gp = rec.stresses.len();
            blocks.push(rec);
            pk2_all.push(pk2);
            f_all.push(fs);
            trial_states.push(BlockMaterialState {
                block_index,
                num_gp,
                num_vars: 0,
                data: Vec::new(),
            });
            continue;
        }

        let mode = prop.section.analysis_mode().ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                format!(
                    "Section {:?} on block {block_index} is unsupported under NLGEOM",
                    prop.section
                ),
            )
        })?;
        let model = finite_models.get(&prop.material_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "No FiniteStrainConstitutiveModel registered for {:?}",
                    prop.material_id
                ),
            )
        })?;
        let committed_block = committed_blocks.and_then(|bs| bs.get(block_index));
        let thickness_2d = prop.section.solid2d_thickness().unwrap_or(1.0);

        let (rec, pk2, fs, trial_st) = match block.cell_type {
            CellType::Tri3 | CellType::Tri6 | CellType::Quad4 | CellType::Quad8 => eval_tl_2d_block(
                case,
                block_index,
                block,
                prop.material_id,
                mode,
                thickness_2d,
                dof_layout,
                u_trial,
                model.as_ref(),
                committed_block,
                builder,
                f_int,
            )?,
            CellType::Tet4
            | CellType::Tet10
            | CellType::Hex8
            | CellType::Hex20
            | CellType::Wedge6
            | CellType::Wedge15
            | CellType::Pyramid5 => eval_tl_3d_block(
                case,
                block_index,
                block,
                prop.material_id,
                mode,
                dof_layout,
                u_trial,
                model.as_ref(),
                committed_block,
                builder,
                f_int,
            )?,
            other => {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::UnsupportedElement,
                    format!(
                        "CellType {:?} is unsupported under NLGEOM Total Lagrangian (supported: Line2 Rod, Tri3, Tri6, Quad4, Quad8, Tet4, Tet10, Hex8, Hex20, Wedge6, Wedge15, Pyramid5)",
                        other
                    ),
                ));
            }
        };

        blocks.push(rec);
        pk2_all.push(pk2);
        f_all.push(fs);
        trial_states.push(trial_st);
    }

    Ok((blocks, pk2_all, f_all, trial_states))
}

struct Gp2D {
    coords: [f64; 3],
    dv0: f64,
    dn_dx: Vec<f64>,
    dn_dy: Vec<f64>,
}

struct Gp3D {
    coords: [f64; 3],
    dv0: f64,
    dn_dx: Vec<f64>,
    dn_dy: Vec<f64>,
    dn_dz: Vec<f64>,
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn eval_tl_2d_block(
    case: &CaseIR,
    block_index: usize,
    block: &ElementBlock,
    material_id: MaterialId,
    mode: AnalysisMode,
    thickness: f64,
    dof_layout: &DofLayout,
    u_trial: &[f64],
    model: &dyn FiniteStrainConstitutiveModel,
    committed_block: Option<&BlockMaterialState>,
    builder: &mut SparseMatrixBuilder,
    f_int: &mut [f64],
) -> KernelResult<(
    BlockGaussRecovery,
    Vec<Stress>,
    Vec<DeformationGradient>,
    BlockMaterialState,
)> {
    let n_nodes = block.cell_type.num_nodes();
    let n_elem = block.num_elems();
    let n_gp_per_elem = match block.cell_type {
        CellType::Tri3 => 1,
        CellType::Tri6 => 3,
        CellType::Quad4 => 4,
        CellType::Quad8 => 9,
        _ => unreachable!(),
    };
    let total_gp = n_elem * n_gp_per_elem;
    let ndof_e = 2 * n_nodes;

    let mut elem_dofs: Vec<Vec<usize>> = Vec::with_capacity(n_elem);
    let mut gp_geom: Vec<Gp2D> = Vec::with_capacity(total_gp);
    let mut f_batch: Vec<DeformationGradient> = Vec::with_capacity(total_gp);
    let mut strains: Vec<EngineeringStrain> = Vec::with_capacity(total_gp);
    let mut gauss_coords: Vec<[f64; 3]> = Vec::with_capacity(total_gp);
    let mut external_elem_ids: Vec<Option<i64>> = Vec::with_capacity(n_elem);

    for local_idx in 0..n_elem {
        let conn = block.nodes_of(local_idx);
        let elem_id = block.elem_ids[local_idx];
        let ext_id = case.mesh.external_ids.external_elem_id(elem_id);
        external_elem_ids.push(ext_id);

        let mut dofs = Vec::with_capacity(ndof_e);
        let mut ue = Vec::with_capacity(ndof_e);
        for &nid in conn {
            let dx = dof_layout.node_dof(nid, DofKind::Tx).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing Tx DOF for {:?} in 2D NLGEOM block {block_index}", nid),
                )
            })?;
            let dy = dof_layout.node_dof(nid, DofKind::Ty).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing Ty DOF for {:?} in 2D NLGEOM block {block_index}", nid),
                )
            })?;
            dofs.push(dx);
            dofs.push(dy);
            ue.push(u_trial[dx]);
            ue.push(u_trial[dy]);
        }

        let elem_gps: Vec<Gp2D> = match block.cell_type {
            CellType::Tri3 => {
                let mut xy = [[0.0; 2]; 3];
                for a in 0..3 {
                    let c = case.mesh.coords[conn[a].0];
                    xy[a] = [c[0], c[1]];
                }
                let g = tri3_gauss_point(&xy, Some(elem_id), ext_id)?;
                vec![Gp2D {
                    coords: [g.coords[0], g.coords[1], 0.0],
                    dv0: g.det_j * TRI3_GAUSS_WEIGHT * thickness,
                    dn_dx: g.dn_dx.to_vec(),
                    dn_dy: g.dn_dy.to_vec(),
                }]
            }
            CellType::Tri6 => {
                let mut xy = [[0.0; 2]; 6];
                for a in 0..6 {
                    let c = case.mesh.coords[conn[a].0];
                    xy[a] = [c[0], c[1]];
                }
                let gs = tri6_gauss_points(&xy, Some(elem_id), ext_id)?;
                gs.iter()
                    .zip(TRI6_GAUSS_WEIGHTS.iter())
                    .map(|(g, &w)| Gp2D {
                        coords: [g.phys_xy[0], g.phys_xy[1], 0.0],
                        dv0: g.det_j * w * thickness,
                        dn_dx: g.dn_dx.to_vec(),
                        dn_dy: g.dn_dy.to_vec(),
                    })
                    .collect()
            }
            CellType::Quad4 => {
                let mut xy = [[0.0; 2]; 4];
                for a in 0..4 {
                    let c = case.mesh.coords[conn[a].0];
                    xy[a] = [c[0], c[1]];
                }
                let gs = quad4_gauss_points(&xy, Some(elem_id), ext_id)?;
                gs.iter()
                    .zip(QUAD4_GAUSS_WEIGHTS.iter())
                    .map(|(g, &w)| Gp2D {
                        coords: [g.coords[0], g.coords[1], 0.0],
                        dv0: g.det_j * w * thickness,
                        dn_dx: g.dn_dx.to_vec(),
                        dn_dy: g.dn_dy.to_vec(),
                    })
                    .collect()
            }
            CellType::Quad8 => {
                let mut xy = [[0.0; 2]; 8];
                for a in 0..8 {
                    let c = case.mesh.coords[conn[a].0];
                    xy[a] = [c[0], c[1]];
                }
                let gs = quad8_gauss_points(&xy, Some(elem_id), ext_id)?;
                gs.iter()
                    .zip(QUAD8_GAUSS_WEIGHTS.iter())
                    .map(|(g, &w)| Gp2D {
                        coords: [g.coords[0], g.coords[1], 0.0],
                        dv0: g.det_j * w * thickness,
                        dn_dx: g.dn_dx.to_vec(),
                        dn_dy: g.dn_dy.to_vec(),
                    })
                    .collect()
            }
            _ => unreachable!(),
        };

        for gp in elem_gps {
            let mut h00 = 0.0;
            let mut h01 = 0.0;
            let mut h10 = 0.0;
            let mut h11 = 0.0;
            for a in 0..n_nodes {
                let ux = ue[2 * a];
                let uy = ue[2 * a + 1];
                let nx = gp.dn_dx[a];
                let ny = gp.dn_dy[a];
                h00 += ux * nx;
                h01 += ux * ny;
                h10 += uy * nx;
                h11 += uy * ny;
            }
            let f = DeformationGradient([
                1.0 + h00,
                h01,
                0.0,
                h10,
                1.0 + h11,
                0.0,
                0.0,
                0.0,
                1.0,
            ]);
            let j2d = f.0[0] * f.0[4] - f.0[1] * f.0[3];
            if !j2d.is_finite() || j2d <= 0.0 {
                let mut err = domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NegativeJacobian,
                    format!(
                        "Inverted element deformation gradient (J_2D = {j2d:.4e}) on {:?} in NLGEOM",
                        elem_id
                    ),
                );
                if let Some(eid) = ext_id {
                    err = err.with_context_i64("external_elem_id", eid);
                }
                return Err(err);
            }
            gauss_coords.push(gp.coords);
            strains.push(f.green_lagrange_strain());
            f_batch.push(f);
            gp_geom.push(gp);
        }
        elem_dofs.push(dofs);
    }

    // Single contiguous SoA constitutive batch call for the entire block!
    let num_vars = model.finite_state_layout().num_vars();
    let committed_slice: Option<&[f64]> = if num_vars > 0 {
        committed_block.and_then(|cb| {
            if cb.num_vars == num_vars && cb.data.len() == num_vars * total_gp {
                Some(cb.data.as_slice())
            } else {
                None
            }
        })
    } else {
        None
    };
    let mut trial_data = if num_vars > 0 {
        vec![0.0; num_vars * total_gp]
    } else {
        Vec::new()
    };
    let (mut pk2_batch, d_batch) = model.evaluate_finite_batch_stateful(
        &f_batch,
        mode,
        committed_slice,
        if num_vars > 0 {
            Some(trial_data.as_mut_slice())
        } else {
            None
        },
    )?;
    if case.has_initial_stresses() {
        let init_map = case.initial_stresses();
        for (local_idx, &eid) in block.elem_ids.iter().enumerate() {
            if let Some(sig0) = init_map.get(&eid) {
                let base = local_idx * n_gp_per_elem;
                for g in 0..n_gp_per_elem {
                    for k in 0..6 {
                        pk2_batch[base + g].0[k] += sig0.0[k];
                    }
                }
            }
        }
    }

    let mut cauchy_stresses = Vec::with_capacity(total_gp);
    let mut bl = vec![0.0_f64; 3 * ndof_e];
    let mut ke = vec![0.0_f64; ndof_e * ndof_e];
    let mut fe = vec![0.0_f64; ndof_e];

    for local_idx in 0..n_elem {
        ke.fill(0.0);
        fe.fill(0.0);
        let gp_base = local_idx * n_gp_per_elem;
        for g in 0..n_gp_per_elem {
            let idx = gp_base + g;
            let gp = &gp_geom[idx];
            let f = f_batch[idx];
            let s = pk2_batch[idx];
            let d3 = extract_in_plane_tangent_3x3(&d_batch[idx]);
            let dv0 = gp.dv0;

            let f00 = f.0[0];
            let f01 = f.0[1];
            let f10 = f.0[3];
            let f11 = f.0[4];

            // Build nonlinear B_L(F) of shape 3 x (2*n_nodes)
            for a in 0..n_nodes {
                let nx = gp.dn_dx[a];
                let ny = gp.dn_dy[a];
                let c0 = 2 * a;
                let c1 = c0 + 1;
                bl[c0] = f00 * nx;
                bl[c1] = f10 * nx;
                bl[ndof_e + c0] = f01 * ny;
                bl[ndof_e + c1] = f11 * ny;
                bl[2 * ndof_e + c0] = f00 * ny + f01 * nx;
                bl[2 * ndof_e + c1] = f10 * ny + f11 * nx;
            }

            let s2d = [s.0[0], s.0[1], s.0[3]];
            // f_int += B_L^T * S * dv0
            for i in 0..ndof_e {
                let b0 = bl[i];
                let b1 = bl[ndof_e + i];
                let b2 = bl[2 * ndof_e + i];
                fe[i] += (b0 * s2d[0] + b1 * s2d[1] + b2 * s2d[2]) * dv0;
            }

            // K_M += B_L^T * D_2d * B_L * dv0
            for i in 0..ndof_e {
                let b0 = bl[i];
                let b1 = bl[ndof_e + i];
                let b2 = bl[2 * ndof_e + i];
                let db0 = (d3[0][0] * b0 + d3[0][1] * b1 + d3[0][2] * b2) * dv0;
                let db1 = (d3[1][0] * b0 + d3[1][1] * b1 + d3[1][2] * b2) * dv0;
                let db2 = (d3[2][0] * b0 + d3[2][1] * b1 + d3[2][2] * b2) * dv0;
                let row_off = i * ndof_e;
                for j in 0..ndof_e {
                    ke[row_off + j] +=
                        db0 * bl[j] + db1 * bl[ndof_e + j] + db2 * bl[2 * ndof_e + j];
                }
            }

            // K_G += ((grad N)^T * S * (grad N)) ⊗ I_2 * dv0
            let sxx = s.0[0];
            let syy = s.0[1];
            let sxy = s.0[3];
            for a in 0..n_nodes {
                let ax = gp.dn_dx[a];
                let ay = gp.dn_dy[a];
                let sax = sxx * ax + sxy * ay;
                let say = sxy * ax + syy * ay;
                for b in 0..n_nodes {
                    let g_ab = (sax * gp.dn_dx[b] + say * gp.dn_dy[b]) * dv0;
                    ke[(2 * a) * ndof_e + (2 * b)] += g_ab;
                    ke[(2 * a + 1) * ndof_e + (2 * b + 1)] += g_ab;
                }
            }

            // Push PK2 forward to physical Cauchy stress σ = (1/J) F S F^T
            let f_push = if matches!(mode, AnalysisMode::PlaneStress { .. }) {
                let f33 = if let Some(cs) = committed_slice {
                    let mut pt_st = vec![0.0; num_vars];
                    for v in 0..num_vars {
                        pt_st[v] = cs[v * total_gp + idx];
                    }
                    model.plane_stress_f33_stateful(f, Some(&pt_st))?
                } else {
                    model.plane_stress_f33(f)?
                };
                DeformationGradient([f00, f01, 0.0, f10, f11, 0.0, 0.0, 0.0, f33])
            } else {
                f
            };
            cauchy_stresses.push(f_push.push_forward_pk2_to_cauchy(s)?);
        }

        let dofs = &elem_dofs[local_idx];
        for i in 0..ndof_e {
            f_int[dofs[i]] += fe[i];
            let row_off = i * ndof_e;
            for j in 0..ndof_e {
                builder.add_entry(dofs[i], dofs[j], ke[row_off + j]);
            }
        }
    }

    let rec = BlockGaussRecovery {
        block_index,
        cell_type: block.cell_type,
        property_id: block.property_id,
        material_id,
        gauss_points_per_elem: n_gp_per_elem,
        elem_ids: block.elem_ids.clone(),
        external_elem_ids,
        gauss_coords,
        strains,
        stresses: cauchy_stresses,
    };
    let trial_state = BlockMaterialState {
        block_index,
        num_gp: total_gp,
        num_vars,
        data: trial_data,
    };
    Ok((rec, pk2_batch, f_batch, trial_state))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn eval_tl_3d_block(
    case: &CaseIR,
    block_index: usize,
    block: &ElementBlock,
    material_id: MaterialId,
    mode: AnalysisMode,
    dof_layout: &DofLayout,
    u_trial: &[f64],
    model: &dyn FiniteStrainConstitutiveModel,
    committed_block: Option<&BlockMaterialState>,
    builder: &mut SparseMatrixBuilder,
    f_int: &mut [f64],
) -> KernelResult<(
    BlockGaussRecovery,
    Vec<Stress>,
    Vec<DeformationGradient>,
    BlockMaterialState,
)> {
    let n_nodes = block.cell_type.num_nodes();
    let n_elem = block.num_elems();
    let n_gp_per_elem = match block.cell_type {
        CellType::Tet4 => 1,
        CellType::Tet10 => 4,
        CellType::Hex8 => 8,
        CellType::Hex20 => 27,
        CellType::Wedge6 => 6,
        CellType::Wedge15 => 21,
        CellType::Pyramid5 => 8,
        _ => unreachable!(),
    };
    let total_gp = n_elem * n_gp_per_elem;
    let ndof_e = 3 * n_nodes;

    let mut elem_dofs: Vec<Vec<usize>> = Vec::with_capacity(n_elem);
    let mut gp_geom: Vec<Gp3D> = Vec::with_capacity(total_gp);
    let mut f_batch: Vec<DeformationGradient> = Vec::with_capacity(total_gp);
    let mut strains: Vec<EngineeringStrain> = Vec::with_capacity(total_gp);
    let mut gauss_coords: Vec<[f64; 3]> = Vec::with_capacity(total_gp);
    let mut external_elem_ids: Vec<Option<i64>> = Vec::with_capacity(n_elem);
    let hex20_weights = if block.cell_type == CellType::Hex20 {
        Some(hex20_gauss_rule().1)
    } else {
        None
    };
    let wedge15_rule = if block.cell_type == CellType::Wedge15 {
        Some(wedge15_gauss_rule())
    } else {
        None
    };

    for local_idx in 0..n_elem {
        let conn = block.nodes_of(local_idx);
        let elem_id = block.elem_ids[local_idx];
        let ext_id = case.mesh.external_ids.external_elem_id(elem_id);
        external_elem_ids.push(ext_id);

        let mut dofs = Vec::with_capacity(ndof_e);
        let mut ue = Vec::with_capacity(ndof_e);
        for &nid in conn {
            for dof in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                let d = dof_layout.node_dof(nid, dof).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "Missing {:?} DOF for {:?} in 3D NLGEOM block {block_index}",
                            dof, nid
                        ),
                    )
                })?;
                dofs.push(d);
                ue.push(u_trial[d]);
            }
        }

        let elem_gps: Vec<Gp3D> = match block.cell_type {
            CellType::Tet4 => {
                let mut xyz = [[0.0; 3]; 4];
                for a in 0..4 {
                    xyz[a] = case.mesh.coords[conn[a].0];
                }
                let g = tet4_gauss_point(&xyz, Some(elem_id), ext_id)?;
                vec![Gp3D {
                    coords: g.coords,
                    dv0: g.det_j * TET4_GAUSS_WEIGHT,
                    dn_dx: g.dn_dx.to_vec(),
                    dn_dy: g.dn_dy.to_vec(),
                    dn_dz: g.dn_dz.to_vec(),
                }]
            }
            CellType::Tet10 => {
                let mut xyz = [[0.0; 3]; 10];
                for a in 0..10 {
                    xyz[a] = case.mesh.coords[conn[a].0];
                }
                let gs = tet10_gauss_points(&xyz, Some(elem_id), ext_id)?;
                gs.iter()
                    .zip(TET10_GAUSS_WEIGHTS.iter())
                    .map(|(g, &w)| Gp3D {
                        coords: g.coords,
                        dv0: g.det_j * w,
                        dn_dx: g.dn_dx.to_vec(),
                        dn_dy: g.dn_dy.to_vec(),
                        dn_dz: g.dn_dz.to_vec(),
                    })
                    .collect()
            }
            CellType::Hex8 => {
                let mut xyz = [[0.0; 3]; 8];
                for a in 0..8 {
                    xyz[a] = case.mesh.coords[conn[a].0];
                }
                let gs = hex8_gauss_points(&xyz, Some(elem_id), ext_id)?;
                gs.iter()
                    .zip(HEX8_GAUSS_WEIGHTS.iter())
                    .map(|(g, &w)| Gp3D {
                        coords: g.coords,
                        dv0: g.det_j * w,
                        dn_dx: g.dn_dx.to_vec(),
                        dn_dy: g.dn_dy.to_vec(),
                        dn_dz: g.dn_dz.to_vec(),
                    })
                    .collect()
            }
            CellType::Hex20 => {
                let mut xyz = [[0.0; 3]; 20];
                for a in 0..20 {
                    xyz[a] = case.mesh.coords[conn[a].0];
                }
                let gs = hex20_gauss_points(&xyz, Some(elem_id), ext_id)?;
                let weights = hex20_weights.as_ref().unwrap();
                gs.iter()
                    .zip(weights.iter())
                    .map(|(g, &w)| Gp3D {
                        coords: g.coords,
                        dv0: g.det_j * w,
                        dn_dx: g.dn_dx.to_vec(),
                        dn_dy: g.dn_dy.to_vec(),
                        dn_dz: g.dn_dz.to_vec(),
                    })
                    .collect()
            }
            CellType::Wedge6 => {
                let mut xyz = [[0.0; 3]; 6];
                for a in 0..6 {
                    xyz[a] = case.mesh.coords[conn[a].0];
                }
                let gs = wedge6_gauss_points(&xyz, Some(elem_id), ext_id)?;
                gs.iter()
                    .zip(WEDGE6_GAUSS_WEIGHTS.iter())
                    .map(|(g, &w)| Gp3D {
                        coords: g.coords,
                        dv0: g.det_j * w,
                        dn_dx: g.dn_dx.to_vec(),
                        dn_dy: g.dn_dy.to_vec(),
                        dn_dz: g.dn_dz.to_vec(),
                    })
                    .collect()
            }
            CellType::Wedge15 => {
                let mut xyz = [[0.0; 3]; 15];
                for a in 0..15 {
                    xyz[a] = case.mesh.coords[conn[a].0];
                }
                let gs = wedge15_gauss_points(&xyz, Some(elem_id), ext_id)?;
                let rule = wedge15_rule.as_ref().unwrap();
                gs.iter()
                    .zip(rule.iter())
                    .map(|(g, &(_, w))| Gp3D {
                        coords: g.coords,
                        dv0: g.det_j * w,
                        dn_dx: g.dn_dx.to_vec(),
                        dn_dy: g.dn_dy.to_vec(),
                        dn_dz: g.dn_dz.to_vec(),
                    })
                    .collect()
            }
            CellType::Pyramid5 => {
                let mut xyz = [[0.0; 3]; 5];
                for a in 0..5 {
                    xyz[a] = case.mesh.coords[conn[a].0];
                }
                let gs = pyramid5_gauss_points(&xyz, Some(elem_id), ext_id)?;
                gs.iter()
                    .zip(PYRAMID5_GAUSS_WEIGHTS.iter())
                    .map(|(g, &w)| Gp3D {
                        coords: g.coords,
                        dv0: g.det_j * w,
                        dn_dx: g.dn_dx.to_vec(),
                        dn_dy: g.dn_dy.to_vec(),
                        dn_dz: g.dn_dz.to_vec(),
                    })
                    .collect()
            }
            _ => unreachable!(),
        };

        for gp in elem_gps {
            let mut f_mat = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            for a in 0..n_nodes {
                let ux = ue[3 * a];
                let uy = ue[3 * a + 1];
                let uz = ue[3 * a + 2];
                let gx = gp.dn_dx[a];
                let gy = gp.dn_dy[a];
                let gz = gp.dn_dz[a];
                f_mat[0][0] += ux * gx;
                f_mat[0][1] += ux * gy;
                f_mat[0][2] += ux * gz;
                f_mat[1][0] += uy * gx;
                f_mat[1][1] += uy * gy;
                f_mat[1][2] += uy * gz;
                f_mat[2][0] += uz * gx;
                f_mat[2][1] += uz * gy;
                f_mat[2][2] += uz * gz;
            }
            let f = DeformationGradient::from_rows(f_mat);
            let j = f.det();
            if !j.is_finite() || j <= 0.0 {
                let mut err = domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NegativeJacobian,
                    format!(
                        "Inverted element deformation gradient (det(F) = {j:.4e}) on {:?} in 3D NLGEOM",
                        elem_id
                    ),
                );
                if let Some(eid) = ext_id {
                    err = err.with_context_i64("external_elem_id", eid);
                }
                return Err(err);
            }
            gauss_coords.push(gp.coords);
            strains.push(f.green_lagrange_strain());
            f_batch.push(f);
            gp_geom.push(gp);
        }
        elem_dofs.push(dofs);
    }

    // Single contiguous SoA constitutive batch call for the entire 3D block!
    let num_vars = model.finite_state_layout().num_vars();
    let committed_slice: Option<&[f64]> = if num_vars > 0 {
        committed_block.and_then(|cb| {
            if cb.num_vars == num_vars && cb.data.len() == num_vars * total_gp {
                Some(cb.data.as_slice())
            } else {
                None
            }
        })
    } else {
        None
    };
    let mut trial_data = if num_vars > 0 {
        vec![0.0; num_vars * total_gp]
    } else {
        Vec::new()
    };
    let (mut pk2_batch, d_batch) = model.evaluate_finite_batch_stateful(
        &f_batch,
        mode,
        committed_slice,
        if num_vars > 0 {
            Some(trial_data.as_mut_slice())
        } else {
            None
        },
    )?;
    if case.has_initial_stresses() {
        let init_map = case.initial_stresses();
        for (local_idx, &eid) in block.elem_ids.iter().enumerate() {
            if let Some(sig0) = init_map.get(&eid) {
                let base = local_idx * n_gp_per_elem;
                for g in 0..n_gp_per_elem {
                    for k in 0..6 {
                        pk2_batch[base + g].0[k] += sig0.0[k];
                    }
                }
            }
        }
    }

    let mut cauchy_stresses = Vec::with_capacity(total_gp);
    let mut bl = vec![0.0_f64; 6 * ndof_e];
    let mut ke = vec![0.0_f64; ndof_e * ndof_e];
    let mut fe = vec![0.0_f64; ndof_e];

    for local_idx in 0..n_elem {
        ke.fill(0.0);
        fe.fill(0.0);
        let gp_base = local_idx * n_gp_per_elem;
        for g in 0..n_gp_per_elem {
            let idx = gp_base + g;
            let gp = &gp_geom[idx];
            let f = f_batch[idx];
            let f_mat = f.to_matrix();
            let s = pk2_batch[idx];
            let d = &d_batch[idx];
            let dv0 = gp.dv0;

            // Build nonlinear B_L(F) of shape 6 x (3*n_nodes) in Voigt order [xx, yy, zz, xy, yz, zx]
            for a in 0..n_nodes {
                let gx = gp.dn_dx[a];
                let gy = gp.dn_dy[a];
                let gz = gp.dn_dz[a];
                for k in 0..3 {
                    let col = 3 * a + k;
                    let fk0 = f_mat[k][0];
                    let fk1 = f_mat[k][1];
                    let fk2 = f_mat[k][2];
                    bl[col] = fk0 * gx;
                    bl[ndof_e + col] = fk1 * gy;
                    bl[2 * ndof_e + col] = fk2 * gz;
                    bl[3 * ndof_e + col] = fk0 * gy + fk1 * gx;
                    bl[4 * ndof_e + col] = fk1 * gz + fk2 * gy;
                    bl[5 * ndof_e + col] = fk2 * gx + fk0 * gz;
                }
            }

            // f_int += B_L^T * S * dv0
            for i in 0..ndof_e {
                let mut sum = 0.0;
                for p in 0..6 {
                    sum += bl[p * ndof_e + i] * s.0[p];
                }
                fe[i] += sum * dv0;
            }

            // K_M += B_L^T * D * B_L * dv0
            for i in 0..ndof_e {
                let mut bi = [0.0; 6];
                for p in 0..6 {
                    bi[p] = bl[p * ndof_e + i];
                }
                let mut dbi = [0.0; 6];
                for p in 0..6 {
                    let mut acc = 0.0;
                    for q in 0..6 {
                        acc += d[6 * p + q] * bi[q];
                    }
                    dbi[p] = acc * dv0;
                }
                let row_off = i * ndof_e;
                for j in 0..ndof_e {
                    let mut sum = 0.0;
                    for p in 0..6 {
                        sum += dbi[p] * bl[p * ndof_e + j];
                    }
                    ke[row_off + j] += sum;
                }
            }

            // K_G += ((grad N)^T * S * (grad N)) ⊗ I_3 * dv0
            let s_mat = s.to_matrix();
            for a in 0..n_nodes {
                let ax = gp.dn_dx[a];
                let ay = gp.dn_dy[a];
                let az = gp.dn_dz[a];
                let sax = s_mat[0][0] * ax + s_mat[0][1] * ay + s_mat[0][2] * az;
                let say = s_mat[1][0] * ax + s_mat[1][1] * ay + s_mat[1][2] * az;
                let saz = s_mat[2][0] * ax + s_mat[2][1] * ay + s_mat[2][2] * az;
                for b in 0..n_nodes {
                    let g_ab = (sax * gp.dn_dx[b] + say * gp.dn_dy[b] + saz * gp.dn_dz[b]) * dv0;
                    for k in 0..3 {
                        ke[(3 * a + k) * ndof_e + (3 * b + k)] += g_ab;
                    }
                }
            }

            cauchy_stresses.push(f.push_forward_pk2_to_cauchy(s)?);
        }

        let dofs = &elem_dofs[local_idx];
        for i in 0..ndof_e {
            f_int[dofs[i]] += fe[i];
            let row_off = i * ndof_e;
            for j in 0..ndof_e {
                builder.add_entry(dofs[i], dofs[j], ke[row_off + j]);
            }
        }
    }

    let rec = BlockGaussRecovery {
        block_index,
        cell_type: block.cell_type,
        property_id: block.property_id,
        material_id,
        gauss_points_per_elem: n_gp_per_elem,
        elem_ids: block.elem_ids.clone(),
        external_elem_ids,
        gauss_coords,
        strains,
        stresses: cauchy_stresses,
    };
    let trial_state = BlockMaterialState {
        block_index,
        num_gp: total_gp,
        num_vars,
        data: trial_data,
    };
    Ok((rec, pk2_batch, f_batch, trial_state))
}

/// Total Lagrangian finite-strain 3D truss/rod block (`CellType::Line2` + `SectionSpec::Rod`).
///
/// Exact Green-Lagrange axial strain `E = (L^2 - L_0^2) / (2 L_0^2)`, Saint Venant-Kirchhoff
/// 2nd Piola-Kirchhoff stress `S = E_mod * E`, internal force `f_B = -f_A = (A S / L_0) x`,
/// and exact consistent tangent `K_BB = K_AA = -K_AB = (E_mod A / L_0^3) x x^T + (A S / L_0) I_3`.
#[allow(clippy::too_many_arguments)]
fn eval_tl_rod_block(
    case: &CaseIR,
    block_index: usize,
    block: &ElementBlock,
    material_id: MaterialId,
    area: f64,
    e_mod: f64,
    dof_layout: &DofLayout,
    u_trial: &[f64],
    builder: &mut SparseMatrixBuilder,
    f_int: &mut [f64],
) -> KernelResult<(BlockGaussRecovery, Vec<Stress>, Vec<DeformationGradient>)> {
    let n_elem = block.num_elems();
    let mut gauss_coords = Vec::with_capacity(n_elem);
    let mut strains = Vec::with_capacity(n_elem);
    let mut cauchy_stresses = Vec::with_capacity(n_elem);
    let mut pk2_batch = Vec::with_capacity(n_elem);
    let mut f_batch = Vec::with_capacity(n_elem);
    let mut external_elem_ids = Vec::with_capacity(n_elem);

    for e in 0..n_elem {
        let conn = block.nodes_of(e);
        let eid = block.elem_ids[e];
        external_elem_ids.push(case.mesh.external_ids.external_elem_id(eid));

        let x0_a = case.mesh.coords[conn[0].0];
        let x0_b = case.mesh.coords[conn[1].0];
        let dx0 = [x0_b[0] - x0_a[0], x0_b[1] - x0_a[1], x0_b[2] - x0_a[2]];
        let l0_sq = dx0[0] * dx0[0] + dx0[1] * dx0[1] + dx0[2] * dx0[2];
        let l0 = l0_sq.sqrt();
        if !l0.is_finite() || l0 <= 1e-15 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NegativeJacobian,
                format!("Degenerate NLGEOM Line2 rod element {:?}", eid),
            ));
        }

        let mut dofs = [0usize; 6];
        let mut ua = [0.0; 3];
        let mut ub = [0.0; 3];
        for (c, &dk) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
            let da = dof_layout.node_dof(conn[0], dk).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing {:?} DOF for {:?} in NLGEOM rod", dk, conn[0]),
                )
            })?;
            let db = dof_layout.node_dof(conn[1], dk).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing {:?} DOF for {:?} in NLGEOM rod", dk, conn[1]),
                )
            })?;
            dofs[c] = da;
            dofs[3 + c] = db;
            ua[c] = u_trial[da];
            ub[c] = u_trial[db];
        }

        let x = [
            dx0[0] + (ub[0] - ua[0]),
            dx0[1] + (ub[1] - ua[1]),
            dx0[2] + (ub[2] - ua[2]),
        ];
        let l_sq = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
        let l = l_sq.sqrt();
        let e_gl = (l_sq - l0_sq) / (2.0 * l0_sq);
        let s0_axial = if case.has_initial_stresses() {
            case.initial_stresses()
                .get(&eid)
                .map(|s| s.0[0])
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let s_pk2 = e_mod * e_gl + s0_axial;
        let coeff_f = area * s_pk2 / l0;
        let coeff_km = e_mod * area / (l0 * l0 * l0);

        for i in 0..3 {
            let fi = coeff_f * x[i];
            f_int[dofs[i]] -= fi;
            f_int[dofs[3 + i]] += fi;
            for j in 0..3 {
                let k_ij = coeff_km * x[i] * x[j] + if i == j { coeff_f } else { 0.0 };
                builder.add_entry(dofs[i], dofs[j], k_ij);
                builder.add_entry(dofs[i], dofs[3 + j], -k_ij);
                builder.add_entry(dofs[3 + i], dofs[j], -k_ij);
                builder.add_entry(dofs[3 + i], dofs[3 + j], k_ij);
            }
        }

        let stretch = l / l0;
        gauss_coords.push([
            0.5 * (x0_a[0] + x0_b[0]),
            0.5 * (x0_a[1] + x0_b[1]),
            0.5 * (x0_a[2] + x0_b[2]),
        ]);
        strains.push(EngineeringStrain([e_gl, 0.0, 0.0, 0.0, 0.0, 0.0]));
        pk2_batch.push(Stress([s_pk2, 0.0, 0.0, 0.0, 0.0, 0.0]));
        cauchy_stresses.push(Stress([s_pk2 * stretch * stretch, 0.0, 0.0, 0.0, 0.0, 0.0]));
        f_batch.push(DeformationGradient([
            stretch, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
        ]));
    }

    let rec = BlockGaussRecovery {
        block_index,
        cell_type: block.cell_type,
        property_id: block.property_id,
        material_id,
        gauss_points_per_elem: 1,
        elem_ids: block.elem_ids.clone(),
        external_elem_ids,
        gauss_coords,
        strains,
        stresses: cauchy_stresses,
    };
    Ok((rec, pk2_batch, f_batch))
}

/// Resolves 1D elastic moduli `(E, G)` directly from `CaseIR.materials`.
fn resolve_nlgeom_beam_material(case: &CaseIR, mat_id: MaterialId) -> KernelResult<BeamMaterial> {
    let spec = case.materials.get(&mat_id).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Missing MaterialSpec for {:?} in NLGEOM beam", mat_id),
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
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("NLGEOM beam material {:?} missing E/G parameters", mat_id),
            ));
        }
    };
    Ok(BeamMaterial { e, g })
}

/// Resolves 2D plane-stress 3×3 stiffness `C` directly from a `MaterialSpec` (isotropic or MAT8 orthotropic).
fn resolve_nlgeom_plane_stress_3x3(
    case: &CaseIR,
    mat_id: MaterialId,
) -> KernelResult<([[f64; 3]; 3], f64)> {
    let spec = case.materials.get(&mat_id).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Missing MaterialSpec for {:?} in NLGEOM shell", mat_id),
        )
    })?;
    if let (Some(&e1), Some(&e2), Some(&nu12), Some(&g12)) = (
        spec.params.get("E1"),
        spec.params.get("E2"),
        spec.params.get("nu12"),
        spec.params.get("G12"),
    ) {
        let nu21 = nu12 * (e2 / e1);
        let denom = 1.0 - nu12 * nu21;
        let c = [
            [e1 / denom, nu12 * e2 / denom, 0.0],
            [nu12 * e2 / denom, e2 / denom, 0.0],
            [0.0, 0.0, g12],
        ];
        return Ok((c, g12));
    }
    let e = spec
        .params
        .get("E")
        .or_else(|| spec.params.get("e"))
        .copied()
        .ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("NLGEOM shell material {:?} missing E or E1/E2", mat_id),
            )
        })?;
    let nu = spec
        .params
        .get("nu")
        .or_else(|| spec.params.get("poissons_ratio"))
        .copied()
        .unwrap_or(0.3);
    let g = spec
        .params
        .get("G")
        .copied()
        .unwrap_or_else(|| e / (2.0 * (1.0 + nu)));
    let scale = e / (1.0 - nu * nu);
    let c = [
        [scale, scale * nu, 0.0],
        [scale * nu, scale, 0.0],
        [0.0, 0.0, g],
    ];
    Ok((c, g))
}

/// Resolves 2×2 transverse shear stiffness `G_s` directly from `CaseIR.materials`.
fn resolve_nlgeom_transverse_shear_2x2(
    case: &CaseIR,
    mat_id: MaterialId,
) -> KernelResult<[[f64; 2]; 2]> {
    let spec = case.materials.get(&mat_id).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Missing MaterialSpec for {:?} in NLGEOM shell shear", mat_id),
        )
    })?;
    if let (Some(&g1z), Some(&g2z)) = (spec.params.get("G1Z"), spec.params.get("G2Z")) {
        return Ok([[g1z, 0.0], [0.0, g2z]]);
    }
    let (_, g) = resolve_nlgeom_plane_stress_3x3(case, mat_id)?;
    Ok([[g, 0.0], [0.0, g]])
}

/// Resolves `ShellConstitutive` directly from `CaseIR` for both `PSHELL` and `PCOMP` under NLGEOM.
fn resolve_nlgeom_shell_constitutive(
    case: &CaseIR,
    block: &ElementBlock,
) -> KernelResult<(ShellConstitutive, MaterialId)> {
    let prop = case.properties.get(&block.property_id).ok_or_else(|| {
        domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!("Missing PropertyId {:?} for NLGEOM shell", block.property_id),
        )
    })?;
    match &prop.section {
        fem_ir::SectionSpec::Shell {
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
            let t = *thickness;
            let eff_mem_mid = membrane_material_id.or_else(|| {
                if bending_material_id.is_none() {
                    Some(prop.material_id)
                } else {
                    None
                }
            });
            let has_membrane = eff_mem_mid.is_some();
            let has_bending = bending_material_id.is_some() && *bending_inertia_ratio > 0.0;
            let (c_m, g_m) = match eff_mem_mid {
                Some(mid1) => resolve_nlgeom_plane_stress_3x3(case, mid1)?,
                None => ([[0.0; 3]; 3], 0.0),
            };
            let mut d_m = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    d_m[i][j] = t * c_m[i][j];
                }
            }
            let (c_b, g_b) = match bending_material_id {
                Some(mid2) => resolve_nlgeom_plane_stress_3x3(case, *mid2)?,
                None => ([[0.0; 3]; 3], 0.0),
            };
            let b_scale = *bending_inertia_ratio * (t * t * t) / 12.0;
            let mut d_b = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    d_b[i][j] = b_scale * c_b[i][j];
                }
            }
            let mut d_mb = [[0.0; 3]; 3];
            let mut has_coupling = false;
            if let Some(mid4) = coupling_material_id {
                let (c4, _) = resolve_nlgeom_plane_stress_3x3(case, *mid4)?;
                let t2 = t * t;
                for i in 0..3 {
                    for j in 0..3 {
                        d_mb[i][j] = -t2 * c4[i][j];
                        if d_mb[i][j].abs() > 0.0 {
                            has_coupling = true;
                        }
                    }
                }
            }
            let d_s = match shear_material_id {
                Some(mid3) if *shear_thickness_ratio > 0.0 => {
                    let gs = resolve_nlgeom_transverse_shear_2x2(case, *mid3)?;
                    let s = *shear_thickness_ratio * t;
                    let ds = [[s * gs[0][0], s * gs[0][1]], [s * gs[1][0], s * gs[1][1]]];
                    let det = ds[0][0] * ds[1][1] - ds[0][1] * ds[1][0];
                    (det > 1e-30).then_some(ds)
                }
                _ => None,
            };
            let g_ref = if g_m > 0.0 { g_m } else { g_b };
            let rep_mid = eff_mem_mid.or(*bending_material_id).unwrap_or(prop.material_id);
            Ok((
                ShellConstitutive {
                    thickness: t,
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
                    a_alpha: [0.0; 3],
                    b_alpha: [0.0; 3],
                    d_alpha: [0.0; 3],
                    n_th_tref_offset: [0.0; 3],
                    m_th_tref_offset: [0.0; 3],
                    alpha_m: [0.0; 3],
                    alpha_b: [0.0; 3],
                    tref_m: 0.0,
                    tref_b: 0.0,
                    g_ref,
                    k6rot: *k6rot,
                    z1: z1.unwrap_or(-0.5 * t),
                    z2: z2.unwrap_or(0.5 * t),
                    z_offset: *z_offset,
                    quad4_formulation: block.quad4_formulation,
                },
                rep_mid,
            ))
        }
        fem_ir::SectionSpec::CompositeShell {
            plies,
            z0,
            k6rot,
            z_offset,
            ..
        } => {
            let total_t: f64 = plies.iter().map(|p| p.thickness).sum();
            let z_start = z0.unwrap_or(-0.5 * total_t);
            let mut d_m = [[0.0; 3]; 3];
            let mut d_mb = [[0.0; 3]; 3];
            let mut d_b = [[0.0; 3]; 3];
            let mut d_s_acc = [[0.0; 2]; 2];
            let mut g_ref = 0.0_f64;
            let mut z_cur = z_start;
            for ply in plies {
                let (c_ply, g_ply) = resolve_nlgeom_plane_stress_3x3(case, ply.material_id)?;
                let q_bar = continuum::rotate_stiffness_2d(&c_ply, ply.theta_deg.to_radians());
                let z_next = z_cur + ply.thickness;
                let dz1 = z_next - z_cur;
                let dz2 = 0.5 * (z_next * z_next - z_cur * z_cur);
                let dz3 = (z_next.powi(3) - z_cur.powi(3)) / 3.0;
                for i in 0..3 {
                    for j in 0..3 {
                        d_m[i][j] += q_bar[i][j] * dz1;
                        d_mb[i][j] += q_bar[i][j] * dz2;
                        d_b[i][j] += q_bar[i][j] * dz3;
                    }
                }
                let gs = resolve_nlgeom_transverse_shear_2x2(case, ply.material_id)?;
                let gs_rot = continuum::rotate_shear_2x2(&gs, ply.theta_deg.to_radians());
                for i in 0..2 {
                    for j in 0..2 {
                        d_s_acc[i][j] += (5.0 / 6.0) * gs_rot[i][j] * dz1;
                    }
                }
                g_ref = g_ref.max(g_ply);
                z_cur = z_next;
            }
            let mut c_m = [[0.0; 3]; 3];
            let mut c_b = [[0.0; 3]; 3];
            let mut has_coupling = false;
            for i in 0..3 {
                for j in 0..3 {
                    c_m[i][j] = d_m[i][j] / total_t;
                    c_b[i][j] = 12.0 * d_b[i][j] / total_t.powi(3);
                    if d_mb[i][j].abs() > 1e-12 * d_m[0][0].abs().max(1.0) * total_t {
                        has_coupling = true;
                    }
                }
            }
            let det_s = d_s_acc[0][0] * d_s_acc[1][1] - d_s_acc[0][1] * d_s_acc[1][0];
            let rep_mid = plies.first().map(|p| p.material_id).unwrap_or(prop.material_id);
            Ok((
                ShellConstitutive {
                    thickness: total_t,
                    has_membrane: true,
                    has_bending: true,
                    has_coupling,
                    is_composite: true,
                    c_m,
                    d_m,
                    c_b,
                    d_b,
                    d_mb,
                    d_s: (det_s > 1e-30).then_some(d_s_acc),
                    a_alpha: [0.0; 3],
                    b_alpha: [0.0; 3],
                    d_alpha: [0.0; 3],
                    n_th_tref_offset: [0.0; 3],
                    m_th_tref_offset: [0.0; 3],
                    alpha_m: [0.0; 3],
                    alpha_b: [0.0; 3],
                    tref_m: 0.0,
                    tref_b: 0.0,
                    g_ref,
                    k6rot: *k6rot,
                    z1: z_start,
                    z2: z_start + total_t,
                    z_offset: *z_offset,
                    quad4_formulation: block.quad4_formulation,
                },
                rep_mid,
            ))
        }
        other => Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::UnsupportedElement,
            format!("Expected Shell or CompositeShell section in NLGEOM shell block, got {:?}", other),
        )),
    }
}

fn gather_6dof_node_dofs(dof_layout: &DofLayout, nodes: &[NodeId]) -> KernelResult<Vec<usize>> {
    const KINDS: [DofKind; 6] = [
        DofKind::Tx,
        DofKind::Ty,
        DofKind::Tz,
        DofKind::Rx,
        DofKind::Ry,
        DofKind::Rz,
    ];
    let mut dofs = Vec::with_capacity(6 * nodes.len());
    for &nid in nodes {
        for dk in KINDS {
            let d = dof_layout.node_dof(nid, dk).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing {:?} DOF for {:?} in co-rotational NLGEOM block", dk, nid),
                )
            })?;
            dofs.push(d);
        }
    }
    Ok(dofs)
}

/// Element-Independent Co-Rotational (EICR) 3D Beam assembly (`Line2` + `SectionSpec::Beam`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn eval_corotational_beam_block(
    case: &CaseIR,
    block_index: usize,
    block: &ElementBlock,
    prop: &fem_ir::PropertySpec,
    dof_layout: &DofLayout,
    u_trial: &[f64],
    builder: &mut SparseMatrixBuilder,
    f_int: &mut [f64],
) -> KernelResult<(BlockGaussRecovery, Vec<Stress>, Vec<DeformationGradient>)> {
    let fem_ir::SectionSpec::Beam {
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
    let mat = resolve_nlgeom_beam_material(case, prop.material_id)?;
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

    let n_elem = block.num_elems();
    let mut gauss_coords = Vec::with_capacity(n_elem);
    let mut strains = Vec::with_capacity(n_elem);
    let mut stresses = Vec::with_capacity(n_elem);
    let mut pk2_batch = Vec::with_capacity(n_elem);
    let mut f_batch = Vec::with_capacity(n_elem);
    let mut external_elem_ids = Vec::with_capacity(n_elem);

    for e in 0..n_elem {
        let conn = block.nodes_of(e);
        let eid = block.elem_ids[e];
        let ext_id = case.mesh.external_ids.external_elem_id(eid);
        external_elem_ids.push(ext_id);

        let dofs = gather_6dof_node_dofs(dof_layout, conn)?;
        let coords = [case.mesh.coords[conn[0].0], case.mesh.coords[conn[1].0]];
        let aux = block.line2_aux_of(e).copied().unwrap_or_default();
        let geom = beam_geometry(
            &coords,
            aux.v_orient,
            aux.wa,
            aux.wb,
            aux.pa,
            aux.pb,
            Some(eid),
            ext_id,
        )?;
        let kg0 = beam_global_stiffness(&geom, mat, props);
        let kg0_flat: Vec<f64> = kg0.iter().flat_map(|r| r.iter().copied()).collect();
        let r0 = basis_rows_to_rotation_matrix([geom.e1, geom.e2, geom.e3]);
        let k_loc = rotate_global_stiffness_to_local(&kg0_flat, 2, r0);

        let u_e: Vec<f64> = dofs.iter().map(|&d| u_trial[d]).collect();
        let cr = eval_corotational_element(
            CorotationalFrameKind::BeamLine2,
            &coords,
            r0,
            &k_loc,
            &u_e,
        )?;

        for i in 0..12 {
            f_int[dofs[i]] += cr.f_int[i];
            let row = i * 12;
            for j_col in 0..12 {
                builder.add_entry(dofs[i], dofs[j_col], cr.k_tangent[row + j_col]);
            }
        }

        let u_eff_vec = local_deformation_to_initial_global(&cr.d_local, 2, r0);
        let mut u_eff = [0.0; 12];
        u_eff.copy_from_slice(&u_eff_vec);
        let (_, eps, sig) = beam_recover_with_thermal(&geom, mat, props, &u_eff, 0.0, 0.0);
        gauss_coords.push(geom.midpoint);
        strains.push(eps);
        stresses.push(sig);
        pk2_batch.push(sig);
        f_batch.push(DeformationGradient::from_rows(cr.r_current));
    }

    let rec = BlockGaussRecovery {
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
    };
    Ok((rec, pk2_batch, f_batch))
}

/// Element-Independent Co-Rotational (EICR) 3D Shell assembly (`Tri3`, `Quad4`, `Tri6`, `Quad8`).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn eval_corotational_shell_block(
    case: &CaseIR,
    block_index: usize,
    block: &ElementBlock,
    dof_layout: &DofLayout,
    u_trial: &[f64],
    builder: &mut SparseMatrixBuilder,
    f_int: &mut [f64],
) -> KernelResult<(BlockGaussRecovery, Vec<Stress>, Vec<DeformationGradient>)> {
    let (base_mat, rep_mid) = resolve_nlgeom_shell_constitutive(case, block)?;
    let n_elem = block.num_elems();
    let n_nodes = block.cell_type.num_nodes();
    let ndof = 6 * n_nodes;
    let n_gp_per_elem = match block.cell_type {
        CellType::Tri3 => 1,
        CellType::Quad4 => 4,
        CellType::Tri6 => 3,
        CellType::Quad8 => 9,
        _ => unreachable!(),
    };
    let kind = match block.cell_type {
        CellType::Tri3 | CellType::Tri6 => CorotationalFrameKind::ShellTri,
        CellType::Quad4 | CellType::Quad8 => CorotationalFrameKind::ShellQuad,
        _ => unreachable!(),
    };

    let mut gauss_coords = Vec::with_capacity(n_elem * n_gp_per_elem);
    let mut strains = Vec::with_capacity(n_elem * n_gp_per_elem);
    let mut stresses = Vec::with_capacity(n_elem * n_gp_per_elem);
    let mut pk2_batch = Vec::with_capacity(n_elem * n_gp_per_elem);
    let mut f_batch = Vec::with_capacity(n_elem * n_gp_per_elem);
    let mut external_elem_ids = Vec::with_capacity(n_elem);

    for e in 0..n_elem {
        let conn = block.nodes_of(e);
        let eid = block.elem_ids[e];
        let ext_id = case.mesh.external_ids.external_elem_id(eid);
        external_elem_ids.push(ext_id);

        let dofs = gather_6dof_node_dofs(dof_layout, conn)?;
        let coords: Vec<[f64; 3]> = conn.iter().map(|nid| case.mesh.coords[nid.0]).collect();
        let u_e: Vec<f64> = dofs.iter().map(|&d| u_trial[d]).collect();

        match block.cell_type {
            CellType::Tri3 => {
                let c3 = [coords[0], coords[1], coords[2]];
                let geom = tri3_shell_geometry(&c3, Some(eid), ext_id)?;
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
                let kg0: Vec<f64> = tri3_shell_stiffness(&geom, &emat)
                    .iter()
                    .flat_map(|r| r.iter().copied())
                    .collect();
                let r0 = basis_rows_to_rotation_matrix(geom.frame.basis);
                let k_loc = rotate_global_stiffness_to_local(&kg0, 3, r0);
                let cr = eval_corotational_element(kind, &coords, r0, &k_loc, &u_e)?;
                for i in 0..ndof {
                    f_int[dofs[i]] += cr.f_int[i];
                    let row = i * ndof;
                    for j in 0..ndof {
                        builder.add_entry(dofs[i], dofs[j], cr.k_tangent[row + j]);
                    }
                }
                let u_eff_v = local_deformation_to_initial_global(&cr.d_local, 3, r0);
                let mut u_eff = [0.0; 18];
                u_eff.copy_from_slice(&u_eff_v);
                let (_, gc, eps, sig) = tri3_shell_recover_with_thermal(&geom, &emat, &u_eff, None);
                gauss_coords.push(gc);
                strains.push(eps);
                stresses.push(sig);
                pk2_batch.push(sig);
                f_batch.push(DeformationGradient::from_rows(cr.r_current));
            }
            CellType::Quad4 => {
                let c4 = [coords[0], coords[1], coords[2], coords[3]];
                let geom = quad4_shell_geometry(&c4, Some(eid), ext_id)?;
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
                let kg0: Vec<f64> = quad4_shell_stiffness(&geom, &emat)
                    .iter()
                    .flat_map(|r| r.iter().copied())
                    .collect();
                let r0 = basis_rows_to_rotation_matrix(geom.frame.basis);
                let k_loc = rotate_global_stiffness_to_local(&kg0, 4, r0);
                let cr = eval_corotational_element(kind, &coords, r0, &k_loc, &u_e)?;
                for i in 0..ndof {
                    f_int[dofs[i]] += cr.f_int[i];
                    let row = i * ndof;
                    for j in 0..ndof {
                        builder.add_entry(dofs[i], dofs[j], cr.k_tangent[row + j]);
                    }
                }
                let u_eff_v = local_deformation_to_initial_global(&cr.d_local, 4, r0);
                let mut u_eff = [0.0; 24];
                u_eff.copy_from_slice(&u_eff_v);
                let (_, gcs, eps4, sig4) =
                    quad4_shell_recover_with_thermal(&geom, &emat, &u_eff, None);
                let r_f = DeformationGradient::from_rows(cr.r_current);
                for g in 0..4 {
                    gauss_coords.push(gcs[g]);
                    strains.push(eps4[g]);
                    stresses.push(sig4[g]);
                    pk2_batch.push(sig4[g]);
                    f_batch.push(r_f);
                }
            }
            CellType::Tri6 => {
                let c6 = [
                    coords[0], coords[1], coords[2], coords[3], coords[4], coords[5],
                ];
                let geom = tri6_shell_geometry(&c6, Some(eid), ext_id)?;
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
                let kg0: Vec<f64> = tri6_shell_stiffness(&geom, &emat)
                    .iter()
                    .flat_map(|r| r.iter().copied())
                    .collect();
                let r0 = basis_rows_to_rotation_matrix(geom.frame.basis);
                let k_loc = rotate_global_stiffness_to_local(&kg0, 6, r0);
                let cr = eval_corotational_element(kind, &coords, r0, &k_loc, &u_e)?;
                for i in 0..ndof {
                    f_int[dofs[i]] += cr.f_int[i];
                    let row = i * ndof;
                    for j in 0..ndof {
                        builder.add_entry(dofs[i], dofs[j], cr.k_tangent[row + j]);
                    }
                }
                let u_eff_v = local_deformation_to_initial_global(&cr.d_local, 6, r0);
                let mut u_eff = [0.0; 36];
                u_eff.copy_from_slice(&u_eff_v);
                let (_, gcs, eps3, sig3) =
                    tri6_shell_recover_with_thermal(&geom, &emat, &u_eff, None);
                let r_f = DeformationGradient::from_rows(cr.r_current);
                for g in 0..3 {
                    gauss_coords.push(gcs[g]);
                    strains.push(eps3[g]);
                    stresses.push(sig3[g]);
                    pk2_batch.push(sig3[g]);
                    f_batch.push(r_f);
                }
            }
            CellType::Quad8 => {
                let c8 = [
                    coords[0], coords[1], coords[2], coords[3], coords[4], coords[5], coords[6],
                    coords[7],
                ];
                let mut geom = quad8_shell_geometry(&c8, Some(eid), ext_id)?;
                geom.formulation = block.quad8_formulation;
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
                let kg0: Vec<f64> = quad8_shell_stiffness(&geom, &emat)
                    .iter()
                    .flat_map(|r| r.iter().copied())
                    .collect();
                let r0 = basis_rows_to_rotation_matrix(geom.frame.basis);
                let k_loc = rotate_global_stiffness_to_local(&kg0, 8, r0);
                let cr = eval_corotational_element(kind, &coords, r0, &k_loc, &u_e)?;
                for i in 0..ndof {
                    f_int[dofs[i]] += cr.f_int[i];
                    let row = i * ndof;
                    for j in 0..ndof {
                        builder.add_entry(dofs[i], dofs[j], cr.k_tangent[row + j]);
                    }
                }
                let u_eff_v = local_deformation_to_initial_global(&cr.d_local, 8, r0);
                let mut u_eff = [0.0; 48];
                u_eff.copy_from_slice(&u_eff_v);
                let (_, gcs, eps9, sig9) =
                    quad8_shell_recover_with_thermal(&geom, &emat, &u_eff, None);
                let r_f = DeformationGradient::from_rows(cr.r_current);
                for g in 0..9 {
                    gauss_coords.push(gcs[g]);
                    strains.push(eps9[g]);
                    stresses.push(sig9[g]);
                    pk2_batch.push(sig9[g]);
                    f_batch.push(r_f);
                }
            }
            _ => unreachable!(),
        }
    }

    let rec = BlockGaussRecovery {
        block_index,
        cell_type: block.cell_type,
        property_id: block.property_id,
        material_id: rep_mid,
        gauss_points_per_elem: n_gp_per_elem,
        elem_ids: block.elem_ids.clone(),
        external_elem_ids,
        gauss_coords,
        strains,
        stresses,
    };
    Ok((rec, pk2_batch, f_batch))
}

/// Helper to validate that every element block in a `CaseIR` is supported under `NLGEOM`
/// (Total Lagrangian 2D/3D solids & rods + Element-Independent Co-Rotational 3D beams & shells).
pub fn validate_nlgeom_supported_case(case: &CaseIR) -> KernelResult<()> {
    for (block_index, block) in case.mesh.blocks.iter().enumerate() {
        let prop = case.properties.get(&block.property_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing PropertyId {:?} on block {block_index}", block.property_id),
            )
        })?;
        if matches!(
            prop.section,
            fem_ir::SectionSpec::Rod { .. } | fem_ir::SectionSpec::Beam { .. }
        ) && block.cell_type == CellType::Line2
        {
            continue;
        }
        if matches!(
            prop.section,
            fem_ir::SectionSpec::Shell { .. } | fem_ir::SectionSpec::CompositeShell { .. }
        ) && matches!(
            block.cell_type,
            CellType::Tri3 | CellType::Quad4 | CellType::Tri6 | CellType::Quad8
        ) {
            continue;
        }
        if prop.section.analysis_mode().is_none() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                format!(
                    "NLGEOM does not support section {:?} on CellType {:?}",
                    prop.section, block.cell_type
                ),
            ));
        }
        if !matches!(
            block.cell_type,
            CellType::Tri3
                | CellType::Tri6
                | CellType::Quad4
                | CellType::Quad8
                | CellType::Tet4
                | CellType::Tet10
                | CellType::Hex8
                | CellType::Hex20
                | CellType::Wedge6
                | CellType::Wedge15
                | CellType::Pyramid5
        ) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                format!(
                    "NLGEOM does not support CellType {:?} (supported: Line2 Rod/Beam, Tri3, Tri6, Quad4, Quad8, Tet4, Tet10, Hex8, Hex20, Wedge6, Wedge15, Pyramid5)",
                    block.cell_type
                ),
            ));
        }
    }
    Ok(())
}

/// Helper for computing the node coordinates in current (deformed) configuration `x = X + u`.
pub fn deformed_node_coords(case: &CaseIR, dof_layout: &DofLayout, u: &[f64], nid: NodeId) -> [f64; 3] {
    let base = case.mesh.coords[nid.0];
    let ux = dof_layout.node_dof(nid, DofKind::Tx).map(|d| u[d]).unwrap_or(0.0);
    let uy = dof_layout.node_dof(nid, DofKind::Ty).map(|d| u[d]).unwrap_or(0.0);
    let uz = dof_layout.node_dof(nid, DofKind::Tz).map(|d| u[d]).unwrap_or(0.0);
    [base[0] + ux, base[1] + uy, base[2] + uz]
}
