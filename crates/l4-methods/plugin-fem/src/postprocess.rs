//! Pure FEM post-processing, tie-constraint expansion, equilibrium verification, and field
//! extraction helpers (`plugin-fem::postprocess`).
//!
//! Keeps FEM-specific field building, stress/strain aggregation, complex harmonic nodal fields,
//! GPST nodal DOF grouping, and `*TIE` constraint expansion inside `plugin-fem` rather than
//! `control`.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use continuum::Stress;
use fem_ir::{
    compute_equilibrium_metrics, AnalysisSequence, CaseIR, ConstraintSet, DofKind, DofLayout,
    DofOwner, EquilibriumMetrics, MaterialId, NodeId, SectionSpec,
};
use kernel::data_plane::{CscMatrix, FieldBuffer};
use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_VARIATIONAL};

use crate::assembly::InternalForceRecovery;
use crate::tie::TieConstraintBuilder;

/// Automatically expands any `*TIE` (`TieConstraintSpec`) entries on `case` via
/// [`TieConstraintBuilder`] into `InternalMpc` rows attached to every subcase's `ConstraintSet`.
pub fn expand_case_ties_if_present(case: &CaseIR) -> KernelResult<Cow<'_, CaseIR>> {
    let tie_specs = case.tie_specs();
    if tie_specs.is_empty() {
        return Ok(Cow::Borrowed(case));
    }
    let mut expanded = case.clone();
    let mut next_cid = expanded
        .constraint_sets
        .values()
        .flat_map(|cs| cs.rows.iter().map(|r| r.id.0))
        .max()
        .unwrap_or(0)
        + 1;
    let builder = TieConstraintBuilder::default();
    let mut all_tie_rows = Vec::new();
    for spec in &tie_specs {
        let out = builder.build(&expanded.mesh, spec, &mut next_cid)?;
        all_tie_rows.extend(out.rows);
    }
    if all_tie_rows.is_empty() {
        return Ok(Cow::Borrowed(case));
    }

    for cs in expanded.constraint_sets.values_mut() {
        cs.rows.extend(all_tie_rows.iter().cloned());
    }
    let needs_default_cs = match &expanded.analysis {
        AnalysisSequence::IndependentCases(cases) => {
            cases.iter().any(|lc| lc.constraint_set_id.is_none())
        }
        AnalysisSequence::SequentialSteps(steps) => {
            steps.iter().any(|st| st.constraint_set_id.is_none())
        }
    };
    if needs_default_cs {
        let new_id = expanded.constraint_sets.keys().max().copied().unwrap_or(0) + 1;
        let mut cs = ConstraintSet::new(new_id, "TIE_AUTO");
        cs.rows = all_tie_rows;
        expanded.constraint_sets.insert(new_id, cs);
        match &mut expanded.analysis {
            AnalysisSequence::IndependentCases(cases) => {
                for lc in cases {
                    if lc.constraint_set_id.is_none() {
                        lc.constraint_set_id = Some(new_id);
                    }
                }
            }
            AnalysisSequence::SequentialSteps(steps) => {
                for st in steps {
                    if st.constraint_set_id.is_none() {
                        st.constraint_set_id = Some(new_id);
                    }
                }
            }
        }
    }
    expanded.set_tie_specs(&[]);
    Ok(Cow::Owned(expanded))
}

/// Computes infinity-norm residual `(||C u_loc - g||_inf, ||g||_inf)` for one constraint block.
pub fn compute_constraint_block_residual_inf(
    c: &CscMatrix,
    u_loc: &[f64],
    g: &[f64],
) -> KernelResult<(f64, f64)> {
    let m = c.nrows();
    let n = c.ncols();
    if g.len() != m || u_loc.len() != n {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            format!(
                "Constraint residual dimension mismatch: C is {}x{}, u_loc len {}, g len {}",
                m,
                n,
                u_loc.len(),
                g.len()
            ),
        ));
    }
    let mut cu = vec![0.0_f64; m];
    for col in 0..n {
        let u_col = u_loc[col];
        if u_col == 0.0 {
            continue;
        }
        for idx in c.col_ptrs()[col]..c.col_ptrs()[col + 1] {
            let row = c.row_indices()[idx];
            cu[row] += c.values()[idx] * u_col;
        }
    }
    let mut max_res = 0.0_f64;
    let mut max_g = 0.0_f64;
    for i in 0..m {
        let r = (cu[i] - g[i]).abs();
        if !r.is_finite() {
            return Ok((f64::INFINITY, f64::INFINITY));
        }
        max_res = max_res.max(r);
        max_g = max_g.max(g[i].abs());
    }
    Ok((max_res, max_g))
}

/// Computes 3D global static force & moment equilibrium metrics for `case` under `f_ext` and
/// `support_reactions_global`.
pub fn compute_case_equilibrium(
    case: &CaseIR,
    layout: &DofLayout,
    stiffness: &CscMatrix,
    u_full: &[f64],
    f_ext: &[f64],
    support_reactions_global: &[f64],
) -> KernelResult<EquilibriumMetrics> {
    let mut actions = Vec::with_capacity(case.mesh.num_nodes() * 2);
    let mut max_f = 0.0_f64;
    let mut max_m = 0.0_f64;
    let mut max_f_ext = 0.0_f64;
    let mut max_m_ext = 0.0_f64;

    let mut is_scalar_point = vec![false; case.mesh.num_nodes()];
    for &sp in &case.scalar_points {
        if sp.0 < is_scalar_point.len() {
            is_scalar_point[sp.0] = true;
        }
    }

    let mut bb_min = [f64::INFINITY; 3];
    let mut bb_max = [f64::NEG_INFINITY; 3];
    for c in &case.mesh.coords {
        for k in 0..3 {
            bb_min[k] = bb_min[k].min(c[k]);
            bb_max[k] = bb_max[k].max(c[k]);
        }
    }

    for nid in 0..case.mesh.num_nodes() {
        if is_scalar_point[nid] {
            continue;
        }
        let pos = case.mesh.coords[nid];
        let mut fe = [0.0; 3];
        let mut me = [0.0; 3];
        let mut re = [0.0; 3];
        let mut mr = [0.0; 3];
        let mut has_fe = false;
        let mut has_re = false;

        for (k, dof_kind) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].iter().enumerate() {
            if let Some(idx) = layout.node_dof(NodeId(nid), *dof_kind) {
                if f_ext[idx] != 0.0 {
                    fe[k] = f_ext[idx];
                    has_fe = true;
                }
                if support_reactions_global[idx] != 0.0 {
                    re[k] = support_reactions_global[idx];
                    has_re = true;
                }
            }
        }
        for (k, dof_kind) in [DofKind::Rx, DofKind::Ry, DofKind::Rz].iter().enumerate() {
            if let Some(idx) = layout.node_dof(NodeId(nid), *dof_kind) {
                if f_ext[idx] != 0.0 {
                    me[k] = f_ext[idx];
                    has_fe = true;
                }
                if support_reactions_global[idx] != 0.0 {
                    mr[k] = support_reactions_global[idx];
                    has_re = true;
                }
            }
        }
        if has_fe {
            let fe_mag = (fe[0] * fe[0] + fe[1] * fe[1] + fe[2] * fe[2]).sqrt();
            let me_mag = (me[0] * me[0] + me[1] * me[1] + me[2] * me[2]).sqrt();
            max_f = max_f.max(fe_mag);
            max_m = max_m.max(me_mag);
            max_f_ext = max_f_ext.max(fe_mag);
            max_m_ext = max_m_ext.max(me_mag);
            actions.push((pos, fe, me));
        }
        if has_re {
            let re_mag = (re[0] * re[0] + re[1] * re[1] + re[2] * re[2]).sqrt();
            let mr_mag = (mr[0] * mr[0] + mr[1] * mr[1] + mr[2] * mr[2]).sqrt();
            max_f = max_f.max(re_mag);
            max_m = max_m.max(mr_mag);
            actions.push((pos, re, mr));
        }
    }

    let char_len = if !case.mesh.coords.is_empty() {
        let dx = bb_max[0] - bb_min[0];
        let dy = bb_max[1] - bb_min[1];
        let dz = bb_max[2] - bb_min[2];
        (dx * dx + dy * dy + dz * dz).sqrt().max(1.0)
    } else {
        1.0
    };

    let u_inf = u_full.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let k_u_scale = stiffness.norm_inf() * u_inf;
    let char_force = if max_f_ext == 0.0
        && max_m_ext == 0.0
        && k_u_scale > 0.0
        && max_f <= 1e-8 * k_u_scale
    {
        k_u_scale.max(1.0)
    } else {
        max_f.max(max_m / char_len).max(1.0)
    };

    compute_equilibrium_metrics([0.0, 0.0, 0.0], &actions, char_force, char_len)
}

/// Extracts a 3-component nodal [`FieldBuffer`] (`[num_nodes, 3]`) plus `(max_mag, max_ext_node)`.
pub fn build_nodal_vector_field(
    name: &str,
    case: &CaseIR,
    layout: &DofLayout,
    vec: &[f64],
    dofs: &[DofKind; 3],
) -> KernelResult<(FieldBuffer, f64, Option<i64>)> {
    let n_nodes = case.mesh.num_nodes();
    let mut flat = vec![0.0_f64; n_nodes * 3];
    let mut max_mag = -1.0_f64;
    let mut max_ext_node = None;

    for nid in 0..n_nodes {
        let mut comp = [0.0_f64; 3];
        for (k, &dk) in dofs.iter().enumerate() {
            if let Some(idx) = layout.node_dof(NodeId(nid), dk) {
                comp[k] = vec[idx];
            }
        }
        flat[nid * 3] = comp[0];
        flat[nid * 3 + 1] = comp[1];
        flat[nid * 3 + 2] = comp[2];
        let mag = (comp[0] * comp[0] + comp[1] * comp[1] + comp[2] * comp[2]).sqrt();
        if mag > max_mag {
            max_mag = mag;
            max_ext_node = case.mesh.external_ids.external_node_id(NodeId(nid));
        }
    }

    let field = FieldBuffer::new_f64(
        name,
        vec![n_nodes, 3],
        LocationKind::Node.to_tag(),
        case.mesh.units_tag.clone(),
        flat,
    )?;
    Ok((field, max_mag.max(0.0), max_ext_node))
}

/// Packs Gauss-point and element-averaged Cauchy stresses, strains, and von Mises invariants
/// from an [`InternalForceRecovery`] into zero-copy [`FieldBuffer`]s.
#[allow(clippy::type_complexity)]
pub fn build_stress_and_strain_fields(
    case: &CaseIR,
    recovery: &InternalForceRecovery,
) -> KernelResult<(
    FieldBuffer,
    FieldBuffer,
    FieldBuffer,
    FieldBuffer,
    f64,
    Option<i64>,
    Arc<[Range<usize>]>,
)> {
    let total_gp: usize = recovery.blocks.iter().map(|b| b.stresses.len()).sum();
    let total_elems: usize = case.mesh.num_elements();

    let mut gp_stress_flat = Vec::with_capacity(total_gp * 6);
    let mut gp_strain_flat = Vec::with_capacity(total_gp * 6);
    let mut gp_ranges = vec![0..0; total_elems];
    let mut elem_stress_flat = Vec::with_capacity(total_elems * 6);
    let mut elem_vm_flat = Vec::with_capacity(total_elems);

    let mut max_vm = -1.0_f64;
    let mut max_vm_ext_elem = None;

    for blk in &recovery.blocks {
        let start = gp_stress_flat.len() / 6;
        let count = blk.gauss_points_per_elem;
        if blk.elem_ids.len().checked_mul(count) != Some(blk.stresses.len())
            || blk.strains.len() != blk.stresses.len()
        {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                "Inconsistent element and Gauss field lengths",
            ));
        }
        for (local, elem) in blk.elem_ids.iter().enumerate() {
            let range = gp_ranges.get_mut(elem.0).ok_or_else(|| {
                domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    "Invalid recovered element ID",
                )
            })?;
            if range.start != range.end {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    "Duplicate recovered element ID",
                ));
            }
            let offset = start + local * count;
            *range = offset..offset + count;
        }
        for s in &blk.stresses {
            gp_stress_flat.extend_from_slice(&s.0);
        }
        for e in &blk.strains {
            gp_strain_flat.extend_from_slice(&e.0);
        }
        let gpe = blk.gauss_points_per_elem.max(1);
        for local_e in 0..blk.elem_ids.len() {
            let (_eps_slice, sig_slice) = blk.element_slice(local_e);
            let mut avg = [0.0_f64; 6];
            for s in sig_slice {
                for k in 0..6 {
                    avg[k] += s.0[k] / (gpe as f64);
                }
            }
            elem_stress_flat.extend_from_slice(&avg);
            let vm = Stress(avg).q();
            elem_vm_flat.push(vm);
            if vm > max_vm {
                max_vm = vm;
                max_vm_ext_elem = blk.external_elem_ids[local_e];
            }
        }
    }

    let stress_gp = FieldBuffer::new_f64(
        "stress",
        vec![total_gp, 6],
        LocationKind::GaussPoint.to_tag(),
        case.mesh.units_tag.clone(),
        gp_stress_flat,
    )?;
    let strain_gp = FieldBuffer::new_f64(
        "strain",
        vec![total_gp, 6],
        LocationKind::GaussPoint.to_tag(),
        case.mesh.units_tag.clone(),
        gp_strain_flat,
    )?;
    let stress_elem = FieldBuffer::new_f64(
        "stress_elem",
        vec![total_elems, 6],
        LocationKind::ElementCenter.to_tag(),
        case.mesh.units_tag.clone(),
        elem_stress_flat,
    )?;
    let vm_elem = FieldBuffer::new_f64(
        "von_mises",
        vec![total_elems],
        LocationKind::ElementCenter.to_tag(),
        case.mesh.units_tag.clone(),
        elem_vm_flat,
    )?;

    Ok((
        stress_gp,
        strain_gp,
        stress_elem,
        vm_elem,
        max_vm.max(0.0),
        max_vm_ext_elem,
        gp_ranges.into(),
    ))
}

/// Returns true if `mat_id` is referenced by any non-1D continuum or shell section in `case`.
pub fn material_used_by_continuum(case: &CaseIR, mat_id: MaterialId) -> bool {
    for prop in case.properties.values() {
        if prop.section.is_1d() {
            continue;
        }
        if prop.material_id == mat_id {
            return true;
        }
        match &prop.section {
            SectionSpec::Shell {
                membrane_material_id,
                bending_material_id,
                shear_material_id,
                coupling_material_id,
                ..
            } => {
                if *membrane_material_id == Some(mat_id)
                    || *bending_material_id == Some(mat_id)
                    || *shear_material_id == Some(mat_id)
                    || *coupling_material_id == Some(mat_id)
                {
                    return true;
                }
            }
            SectionSpec::CompositeShell { plies, .. } => {
                if plies.iter().any(|p| p.material_id == mat_id) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Groups surviving free DOFs (indexed in the reduced system) into per-node translational
/// `[Tx, Ty, Tz]` and rotational `[Rx, Ry, Rz]` blocks for NASTRAN GPST singularity checks.
pub fn build_reduced_nodal_blocks(
    layout: &DofLayout,
    reduced_to_full: &[usize],
) -> Vec<Vec<usize>> {
    let mut node_trans: BTreeMap<NodeId, Vec<(u8, usize)>> = BTreeMap::new();
    let mut node_rot: BTreeMap<NodeId, Vec<(u8, usize)>> = BTreeMap::new();
    for (red_idx, &full_idx) in reduced_to_full.iter().enumerate() {
        let Some(key) = layout.key(full_idx) else {
            continue;
        };
        let DofOwner::Node(nid) = key.owner else {
            continue;
        };
        match key.kind {
            DofKind::Tx => node_trans.entry(nid).or_default().push((0, red_idx)),
            DofKind::Ty => node_trans.entry(nid).or_default().push((1, red_idx)),
            DofKind::Tz => node_trans.entry(nid).or_default().push((2, red_idx)),
            DofKind::Rx => node_rot.entry(nid).or_default().push((0, red_idx)),
            DofKind::Ry => node_rot.entry(nid).or_default().push((1, red_idx)),
            DofKind::Rz => node_rot.entry(nid).or_default().push((2, red_idx)),
            _ => {}
        }
    }
    let mut blocks = Vec::with_capacity(node_trans.len() + node_rot.len());
    for mut entries in node_trans.into_values() {
        if entries.len() >= 2 {
            entries.sort_by_key(|&(c, _)| c);
            blocks.push(entries.into_iter().map(|(_, idx)| idx).collect());
        }
    }
    for mut entries in node_rot.into_values() {
        if entries.len() >= 2 {
            entries.sort_by_key(|&(c, _)| c);
            blocks.push(entries.into_iter().map(|(_, idx)| idx).collect());
        }
    }
    blocks
}

/// Builds `(re_field, im_field, mag_field, max_mag, max_ext_node)` from full physical-space
/// complex displacement vectors `(u_re, u_im)`.
pub fn build_complex_nodal_fields(
    case: &CaseIR,
    layout: &DofLayout,
    u_re: &[f64],
    u_im: &[f64],
) -> KernelResult<(FieldBuffer, FieldBuffer, FieldBuffer, f64, Option<i64>)> {
    let n_nodes = case.mesh.num_nodes();
    let dofs = [DofKind::Tx, DofKind::Ty, DofKind::Tz];
    let mut re_data = vec![0.0_f64; n_nodes * 3];
    let mut im_data = vec![0.0_f64; n_nodes * 3];
    let mut mag_data = vec![0.0_f64; n_nodes * 3];
    let mut max_mag = 0.0_f64;
    let mut max_node: Option<i64> = None;

    for i in 0..n_nodes {
        let nid = NodeId(i);
        let mut sq = 0.0_f64;
        for (c, &dk) in dofs.iter().enumerate() {
            let (vr, vi) = layout
                .node_dof(nid, dk)
                .map(|idx| (u_re[idx], u_im[idx]))
                .unwrap_or((0.0, 0.0));
            re_data[i * 3 + c] = vr;
            im_data[i * 3 + c] = vi;
            mag_data[i * 3 + c] = vr.hypot(vi);
            sq += vr * vr + vi * vi;
        }
        let mag = sq.sqrt();
        if mag > max_mag || max_node.is_none() {
            max_mag = mag;
            max_node = case.mesh.external_ids.external_node_id(nid);
        }
    }

    if max_mag == 0.0 {
        for (&r, &im) in u_re.iter().zip(u_im.iter()) {
            max_mag = max_mag.max(r.hypot(im));
        }
    }

    let loc = LocationKind::Node.to_tag();
    let units = case.mesh.units_tag.clone();
    let re_field = FieldBuffer::new_f64(
        "displacement_re",
        vec![n_nodes, 3],
        loc.clone(),
        units.clone(),
        re_data,
    )?;
    let im_field = FieldBuffer::new_f64(
        "displacement_im",
        vec![n_nodes, 3],
        loc.clone(),
        units.clone(),
        im_data,
    )?;
    let mag_field = FieldBuffer::new_f64(
        "displacement_mag",
        vec![n_nodes, 3],
        loc,
        units,
        mag_data,
    )?;
    Ok((re_field, im_field, mag_field, max_mag, max_node))
}
