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

use crate::assembly::{BlockGaussRecovery, SparseMatrixBuilder};
use crate::hex20::{hex20_gauss_points, hex20_gauss_rule};
use crate::hex8::{hex8_gauss_points, HEX8_GAUSS_WEIGHTS};
use crate::quad4::{extract_in_plane_tangent_3x3, quad4_gauss_points, QUAD4_GAUSS_WEIGHTS};
use crate::quad8::{quad8_gauss_points, QUAD8_GAUSS_WEIGHTS};
use crate::tet10::{tet10_gauss_points, TET10_GAUSS_WEIGHTS};
use crate::tet4::{tet4_gauss_point, TET4_GAUSS_WEIGHT};
use crate::tri3::{tri3_gauss_point, TRI3_GAUSS_WEIGHT};
use crate::tri6::{tri6_gauss_points, TRI6_GAUSS_WEIGHTS};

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
/// `SparseMatrixBuilder` and `f_int` accumulator (used by `FemAssembler` to combine NLGEOM
/// solids with discrete springs/bushings and contact mechanics).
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
    let mut blocks = Vec::with_capacity(case.mesh.blocks.len());
    let mut pk2_all = Vec::with_capacity(case.mesh.blocks.len());
    let mut f_all = Vec::with_capacity(case.mesh.blocks.len());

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
                blocks.push(rec);
                pk2_all.push(pk2);
                f_all.push(fs);
                continue;
            }
        }

        let mode = prop.section.analysis_mode().ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                format!(
                    "Section {:?} on block {block_index} is unsupported under NLGEOM (Total Lagrangian supports 2D/3D solids and 1D Rod trusses)",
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
        let thickness_2d = prop.section.solid2d_thickness().unwrap_or(1.0);

        let (rec, pk2, fs) = match block.cell_type {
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
                builder,
                f_int,
            )?,
            CellType::Tet4 | CellType::Tet10 | CellType::Hex8 | CellType::Hex20 => {
                eval_tl_3d_block(
                    case,
                    block_index,
                    block,
                    prop.material_id,
                    mode,
                    dof_layout,
                    u_trial,
                    model.as_ref(),
                    builder,
                    f_int,
                )?
            }
            other => {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::UnsupportedElement,
                    format!(
                        "CellType {:?} is unsupported under NLGEOM Total Lagrangian (supported: Line2 Rod, Tri3, Tri6, Quad4, Quad8, Tet4, Tet10, Hex8, Hex20)",
                        other
                    ),
                ));
            }
        };

        blocks.push(rec);
        pk2_all.push(pk2);
        f_all.push(fs);
    }

    Ok((blocks, pk2_all, f_all))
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

#[allow(clippy::too_many_arguments)]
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
    builder: &mut SparseMatrixBuilder,
    f_int: &mut [f64],
) -> KernelResult<(BlockGaussRecovery, Vec<Stress>, Vec<DeformationGradient>)> {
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
    let (pk2_batch, d_batch) = model.evaluate_finite_batch(&f_batch, mode)?;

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
                let f33 = model.plane_stress_f33(f)?;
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
    Ok((rec, pk2_batch, f_batch))
}

#[allow(clippy::too_many_arguments)]
fn eval_tl_3d_block(
    case: &CaseIR,
    block_index: usize,
    block: &ElementBlock,
    material_id: MaterialId,
    mode: AnalysisMode,
    dof_layout: &DofLayout,
    u_trial: &[f64],
    model: &dyn FiniteStrainConstitutiveModel,
    builder: &mut SparseMatrixBuilder,
    f_int: &mut [f64],
) -> KernelResult<(BlockGaussRecovery, Vec<Stress>, Vec<DeformationGradient>)> {
    let n_nodes = block.cell_type.num_nodes();
    let n_elem = block.num_elems();
    let n_gp_per_elem = match block.cell_type {
        CellType::Tet4 => 1,
        CellType::Tet10 => 4,
        CellType::Hex8 => 8,
        CellType::Hex20 => 27,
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
    let (pk2_batch, d_batch) = model.evaluate_finite_batch(&f_batch, mode)?;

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
    Ok((rec, pk2_batch, f_batch))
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
        let s_pk2 = e_mod * e_gl;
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

/// Helper to register default finite-strain models on a `BTreeMap` if callers already know the model.
pub fn validate_nlgeom_supported_case(case: &CaseIR) -> KernelResult<()> {
    for (block_index, block) in case.mesh.blocks.iter().enumerate() {
        let prop = case.properties.get(&block.property_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing PropertyId {:?} on block {block_index}", block.property_id),
            )
        })?;
        if matches!(prop.section, fem_ir::SectionSpec::Rod { .. }) && block.cell_type == CellType::Line2 {
            continue;
        }
        if prop.section.analysis_mode().is_none() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                format!(
                    "NLGEOM does not support section {:?} (only 2D/3D solid sections and 1D Rod trusses are supported)",
                    prop.section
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
        ) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::UnsupportedElement,
                format!(
                    "NLGEOM does not support CellType {:?} (supported: Line2 Rod, Tri3, Tri6, Quad4, Quad8, Tet4, Tet10, Hex8, Hex20)",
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
