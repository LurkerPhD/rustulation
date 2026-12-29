//! Nodal stress smoothing operators (`fem.smooth_nodal_average`, `fem.smooth_nodal_spr`)
//! with `per_property_group = true` default (§5.2).
//!
//! Raw Gauss-point stress buffers in `InternalForceRecovery` are never mutated or overwritten;
//! smoothed nodal stresses are returned in separate `SmoothedNodalStressGroup` containers and
//! exported as `LocationKind::Node` `FieldBuffer`s.

use std::collections::{BTreeMap, BTreeSet};

use kernel::data_plane::FieldBuffer;
use kernel::plugin::{CommSideEffect, PluginDescriptor, PluginLifecycle, ThreadSafety};
use kernel::telemetry::KernelResult;
use continuum::Stress;
use kits::diagnostics::{domain_error, DomainErrorCode, LocationKind, DOMAIN_FEM};
use fem_ir::{CaseIR, CellType, MaterialId, NodeId, PropertyId};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::assembly::InternalForceRecovery;
use crate::hex8::hex8_shape;
use crate::quad4::quad4_shape;

/// Plugin identifier for element-extrapolated nodal stress averaging.
pub const FEM_SMOOTH_AVERAGE_PLUGIN_ID: &str = "fem.smooth_nodal_average";

/// Plugin identifier for Zienkiewicz-Zhu superconvergent patch recovery (SPR).
pub const FEM_SMOOTH_SPR_PLUGIN_ID: &str = "fem.smooth_nodal_spr";

/// Nodal stress smoothing algorithm selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SmoothingMethod {
    /// Element-level Gauss-to-node extrapolation followed by nodal averaging.
    NodalAverage,
    /// Zienkiewicz-Zhu least-squares Superconvergent Patch Recovery (SPR).
    SuperconvergentPatchRecovery,
}

/// Configuration for nodal stress smoothing (§5.2: `per_property_group = true` by default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SmoothingConfig {
    pub method: SmoothingMethod,
    /// When `true` (default), smooths each `PropertyId` partition independently so material
    /// interface stress jumps are never smeared across different properties/materials.
    pub per_property_group: bool,
}

impl Default for SmoothingConfig {
    fn default() -> Self {
        Self {
            method: SmoothingMethod::SuperconvergentPatchRecovery,
            per_property_group: true,
        }
    }
}

/// Smoothed nodal stress field for one property partition (or global mesh when opted out).
#[derive(Debug, Clone, PartialEq)]
pub struct SmoothedNodalStressGroup {
    pub property_id: Option<PropertyId>,
    pub material_id: Option<MaterialId>,
    pub node_ids: Vec<NodeId>,
    pub external_node_ids: Vec<Option<i64>>,
    pub stresses: Vec<Stress>,
}

impl SmoothedNodalStressGroup {
    /// Looks up the smoothed stress at `node` within this group.
    pub fn stress_at(&self, node: NodeId) -> Option<Stress> {
        self.node_ids
            .binary_search(&node)
            .ok()
            .map(|idx| self.stresses[idx])
    }

    /// Exports this smoothed group as a `LocationKind::Node` `FieldBuffer` of shape `[num_nodes, 6]`,
    /// strictly separate from raw `GaussPoint` buffers.
    pub fn to_field_buffer(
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
            LocationKind::Node.to_tag(),
            units,
            flat,
        )
    }
}

/// Complete smoothed nodal stress output partitioned according to `SmoothingConfig`.
#[derive(Debug, Clone, PartialEq)]
pub struct SmoothedStressResult {
    pub method: SmoothingMethod,
    pub per_property_group: bool,
    pub groups: Vec<SmoothedNodalStressGroup>,
}

impl SmoothedStressResult {
    /// Returns the smoothed stress partition for a specific `PropertyId` (when `per_property_group = true`).
    pub fn group_for_property(&self, property_id: PropertyId) -> Option<&SmoothedNodalStressGroup> {
        self.groups
            .iter()
            .find(|g| g.property_id == Some(property_id))
    }

    /// Returns the single global group when `per_property_group = false`.
    pub fn global_group(&self) -> Option<&SmoothedNodalStressGroup> {
        if !self.per_property_group {
            self.groups.first()
        } else {
            None
        }
    }
}

/// Smooths raw Gauss-point stresses from `recovery` into nodal stresses according to `config`.
///
/// With `config.per_property_group == true` (the default), each `PropertyId` partition is
/// smoothed independently so material interface jumps are preserved exactly.
pub fn smooth_nodal_stresses(
    case: &CaseIR,
    recovery: &InternalForceRecovery,
    config: &SmoothingConfig,
) -> KernelResult<SmoothedStressResult> {
    if recovery.blocks.len() != case.mesh.blocks.len() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!(
                "Recovery block count {} != MeshIR block count {}",
                recovery.blocks.len(),
                case.mesh.blocks.len()
            ),
        ));
    }

    // Group block indices by partition key (Some(property_id) or None for global).
    let mut partitions: BTreeMap<Option<PropertyId>, Vec<usize>> = BTreeMap::new();
    for (b_idx, block) in case.mesh.blocks.iter().enumerate() {
        let key = if config.per_property_group {
            Some(block.property_id)
        } else {
            None
        };
        partitions.entry(key).or_default().push(b_idx);
    }

    let mut groups = Vec::with_capacity(partitions.len());
    for (prop_key, block_indices) in partitions {
        let material_id = prop_key.and_then(|pid| case.properties.get(&pid).map(|p| p.material_id));
        let group = match config.method {
            SmoothingMethod::NodalAverage => {
                smooth_partition_average(case, recovery, prop_key, material_id, &block_indices)?
            }
            SmoothingMethod::SuperconvergentPatchRecovery => {
                smooth_partition_spr(case, recovery, prop_key, material_id, &block_indices)?
            }
        };
        groups.push(group);
    }

    Ok(SmoothedStressResult {
        method: config.method,
        per_property_group: config.per_property_group,
        groups,
    })
}

fn smooth_partition_average(
    case: &CaseIR,
    recovery: &InternalForceRecovery,
    property_id: Option<PropertyId>,
    material_id: Option<MaterialId>,
    block_indices: &[usize],
) -> KernelResult<SmoothedNodalStressGroup> {
    let mut accum: BTreeMap<NodeId, ([f64; 6], usize)> = BTreeMap::new();

    for &b_idx in block_indices {
        let block = &case.mesh.blocks[b_idx];
        let rec = &recovery.blocks[b_idx];
        let gp_per_elem = rec.gauss_points_per_elem;
        let npe = block.cell_type.num_nodes();

        for e in 0..block.num_elems() {
            let nodes = block.nodes_of(e);
            let gp_start = e * gp_per_elem;
            let gp_stresses = &rec.stresses[gp_start..gp_start + gp_per_elem];
            let gp_coords = &rec.gauss_coords[gp_start..gp_start + gp_per_elem];
            let nodal_stresses =
                extrapolate_element_stresses(case, block.cell_type, nodes, gp_coords, gp_stresses);

            for a in 0..npe {
                let entry = accum.entry(nodes[a]).or_insert(([0.0; 6], 0));
                for k in 0..6 {
                    entry.0[k] += nodal_stresses[a].0[k];
                }
                entry.1 += 1;
            }
        }
    }

    let mut node_ids = Vec::with_capacity(accum.len());
    let mut external_node_ids = Vec::with_capacity(accum.len());
    let mut stresses = Vec::with_capacity(accum.len());
    for (nid, (sum, count)) in accum {
        let inv = 1.0 / (count as f64);
        node_ids.push(nid);
        external_node_ids.push(case.mesh.external_ids.external_node_id(nid));
        stresses.push(Stress([
            sum[0] * inv,
            sum[1] * inv,
            sum[2] * inv,
            sum[3] * inv,
            sum[4] * inv,
            sum[5] * inv,
        ]));
    }

    Ok(SmoothedNodalStressGroup {
        property_id,
        material_id,
        node_ids,
        external_node_ids,
        stresses,
    })
}

fn extrapolate_element_stresses(
    case: &CaseIR,
    cell_type: CellType,
    nodes: &[NodeId],
    gp_coords: &[[f64; 3]],
    gp_stresses: &[Stress],
) -> Vec<Stress> {
    let npe = cell_type.num_nodes();
    match cell_type {
        CellType::Line2 | CellType::Tri3 | CellType::Tet4 => vec![gp_stresses[0]; npe],
        CellType::Quad4 => {
            // Exact bilinear extrapolation from 2x2 Gauss points (±1/sqrt(3)) to corners (±1).
            let ref_coords = CellType::Quad4.reference_node_coords();
            let s3 = 3.0_f64.sqrt();
            let mut out = vec![Stress::ZERO; 4];
            for a in 0..4 {
                let shape = quad4_shape(ref_coords[a][0] * s3, ref_coords[a][1] * s3);
                let mut s = [0.0; 6];
                for gp in 0..4 {
                    for k in 0..6 {
                        s[k] += shape.n[gp] * gp_stresses[gp].0[k];
                    }
                }
                out[a] = Stress(s);
            }
            out
        }
        CellType::Hex8 => {
            // Exact trilinear extrapolation from 2x2x2 Gauss points (±1/sqrt(3)) to corners (±1).
            let ref_coords = CellType::Hex8.reference_node_coords();
            let s3 = 3.0_f64.sqrt();
            let mut out = vec![Stress::ZERO; 8];
            for a in 0..8 {
                let shape = hex8_shape(
                    ref_coords[a][0] * s3,
                    ref_coords[a][1] * s3,
                    ref_coords[a][2] * s3,
                );
                let mut s = [0.0; 6];
                for gp in 0..8 {
                    for k in 0..6 {
                        s[k] += shape.n[gp] * gp_stresses[gp].0[k];
                    }
                }
                out[a] = Stress(s);
            }
            out
        }
        CellType::Tri6
        | CellType::Quad8
        | CellType::Tet10
        | CellType::Hex20
        | CellType::Wedge6
        | CellType::Wedge15
        | CellType::Pyramid5 => {
            // Local polynomial least-squares fit from element GPs to element nodes.
            let dim = cell_type.dimension();
            let try_quad = matches!(
                cell_type,
                CellType::Tri6 | CellType::Quad8 | CellType::Tet10 | CellType::Hex20 | CellType::Wedge15
            );
            let samples: Vec<([f64; 3], Stress)> = gp_coords
                .iter()
                .copied()
                .zip(gp_stresses.iter().copied())
                .collect();
            let mut out = Vec::with_capacity(npe);
            for &nid in nodes {
                let x = case.mesh.coords[nid.0];
                out.push(fit_patch_polynomial(x, &samples, dim, try_quad));
            }
            out
        }
    }
}

fn smooth_partition_spr(
    case: &CaseIR,
    recovery: &InternalForceRecovery,
    property_id: Option<PropertyId>,
    material_id: Option<MaterialId>,
    block_indices: &[usize],
) -> KernelResult<SmoothedNodalStressGroup> {
    // Collect per-element GP sample ranges and node-to-element adjacency strictly inside this partition.
    let mut elem_samples: Vec<Vec<([f64; 3], Stress)>> = Vec::new();
    let mut elem_nodes: Vec<Vec<NodeId>> = Vec::new();
    let mut node_to_elems: BTreeMap<NodeId, Vec<usize>> = BTreeMap::new();
    let mut is_3d = false;
    let mut has_quadratic = false;

    for &b_idx in block_indices {
        let block = &case.mesh.blocks[b_idx];
        let rec = &recovery.blocks[b_idx];
        if block.cell_type.dimension() == 3 {
            is_3d = true;
        }
        if matches!(
            block.cell_type,
            CellType::Quad8 | CellType::Tet10 | CellType::Hex20 | CellType::Wedge15
        ) {
            has_quadratic = true;
        }
        let gp_per_elem = rec.gauss_points_per_elem;
        for e in 0..block.num_elems() {
            let local_elem_id = elem_samples.len();
            let gp_start = e * gp_per_elem;
            let samples: Vec<([f64; 3], Stress)> = (0..gp_per_elem)
                .map(|g| (rec.gauss_coords[gp_start + g], rec.stresses[gp_start + g]))
                .collect();
            let nodes = block.nodes_of(e).to_vec();
            for &nid in &nodes {
                node_to_elems.entry(nid).or_default().push(local_elem_id);
            }
            elem_samples.push(samples);
            elem_nodes.push(nodes);
        }
    }

    let dim = if is_3d { 3 } else { 2 };
    let min_target_gps = if has_quadratic {
        if dim == 2 {
            6
        } else {
            10
        }
    } else if dim == 2 {
        3
    } else {
        4
    };

    let mut node_ids = Vec::with_capacity(node_to_elems.len());
    let mut external_node_ids = Vec::with_capacity(node_to_elems.len());
    let mut stresses = Vec::with_capacity(node_to_elems.len());

    for (&nid, incident_elems) in &node_to_elems {
        let mut patch_elems: BTreeSet<usize> = incident_elems.iter().copied().collect();
        let mut gp_count: usize = patch_elems.iter().map(|&e| elem_samples[e].len()).sum();

        // If a boundary/corner patch has fewer GPs than polynomial terms (e.g. single Tri3/Tet4 corner),
        // expand by 1-ring element neighbors strictly within the SAME property partition.
        if gp_count < min_target_gps {
            let initial: Vec<usize> = patch_elems.iter().copied().collect();
            for e in initial {
                for &nbr_node in &elem_nodes[e] {
                    if let Some(nbr_elems) = node_to_elems.get(&nbr_node) {
                        for &ne in nbr_elems {
                            patch_elems.insert(ne);
                        }
                    }
                }
            }
            gp_count = patch_elems.iter().map(|&e| elem_samples[e].len()).sum();
        }

        let mut samples = Vec::with_capacity(gp_count);
        for &e in &patch_elems {
            samples.extend_from_slice(&elem_samples[e]);
        }

        let x_node = case.mesh.coords[nid.0];
        let stress = fit_patch_polynomial(x_node, &samples, dim, has_quadratic);
        node_ids.push(nid);
        external_node_ids.push(case.mesh.external_ids.external_node_id(nid));
        stresses.push(stress);
    }

    Ok(SmoothedNodalStressGroup {
        property_id,
        material_id,
        node_ids,
        external_node_ids,
        stresses,
    })
}

/// Evaluates centered/scaled polynomial least-squares patch recovery at `x_center`.
///
/// Tries quadratic basis (when `try_quadratic` and enough samples), then linear basis,
/// then constant patch mean if the local patch geometry is rank-deficient.
fn fit_patch_polynomial(
    x_center: [f64; 3],
    samples: &[([f64; 3], Stress)],
    dim: usize,
    try_quadratic: bool,
) -> Stress {
    if samples.is_empty() {
        return Stress::ZERO;
    }

    let mut h_scale = 0.0_f64;
    for &(pt, _) in samples {
        let dx = pt[0] - x_center[0];
        let dy = pt[1] - x_center[1];
        let dz = if dim == 3 { pt[2] - x_center[2] } else { 0.0 };
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist > h_scale {
            h_scale = dist;
        }
    }
    if h_scale <= 1e-14 {
        return mean_stress(samples);
    }
    let inv_h = 1.0 / h_scale;

    if dim == 2 {
        if try_quadratic && samples.len() >= 6 {
            if let Some(s) = solve_normal_eq::<6>(x_center, inv_h, samples, basis_2d_quad) {
                return s;
            }
        }
        if samples.len() >= 3 {
            if let Some(s) = solve_normal_eq::<3>(x_center, inv_h, samples, basis_2d_lin) {
                return s;
            }
        }
    } else {
        if try_quadratic && samples.len() >= 10 {
            if let Some(s) = solve_normal_eq::<10>(x_center, inv_h, samples, basis_3d_quad) {
                return s;
            }
        }
        if samples.len() >= 4 {
            if let Some(s) = solve_normal_eq::<4>(x_center, inv_h, samples, basis_3d_lin) {
                return s;
            }
        }
    }

    mean_stress(samples)
}

fn mean_stress(samples: &[([f64; 3], Stress)]) -> Stress {
    let mut sum = [0.0; 6];
    for &(_, s) in samples {
        for k in 0..6 {
            sum[k] += s.0[k];
        }
    }
    let inv = 1.0 / (samples.len() as f64);
    Stress([
        sum[0] * inv,
        sum[1] * inv,
        sum[2] * inv,
        sum[3] * inv,
        sum[4] * inv,
        sum[5] * inv,
    ])
}

#[inline]
fn basis_2d_lin(x: f64, y: f64, _z: f64) -> [f64; 3] {
    [1.0, x, y]
}

#[inline]
fn basis_2d_quad(x: f64, y: f64, _z: f64) -> [f64; 6] {
    [1.0, x, y, x * x, x * y, y * y]
}

#[inline]
fn basis_3d_lin(x: f64, y: f64, z: f64) -> [f64; 4] {
    [1.0, x, y, z]
}

#[inline]
fn basis_3d_quad(x: f64, y: f64, z: f64) -> [f64; 10] {
    [1.0, x, y, z, x * x, y * y, z * z, x * y, y * z, z * x]
}

/// Solves `(P^T P) A = P^T S` for 6 stress components simultaneously and returns `A[0, :]`
/// (the value at the centered evaluation point `x_hat = 0`).
fn solve_normal_eq<const M: usize>(
    x_center: [f64; 3],
    inv_h: f64,
    samples: &[([f64; 3], Stress)],
    basis_fn: fn(f64, f64, f64) -> [f64; M],
) -> Option<Stress> {
    let mut ata = [[0.0; M]; M];
    let mut atb = [[0.0; 6]; M];

    for &(pt, s) in samples {
        let xh = (pt[0] - x_center[0]) * inv_h;
        let yh = (pt[1] - x_center[1]) * inv_h;
        let zh = (pt[2] - x_center[2]) * inv_h;
        let p = basis_fn(xh, yh, zh);
        for i in 0..M {
            for j in 0..M {
                ata[i][j] += p[i] * p[j];
            }
            for k in 0..6 {
                atb[i][k] += p[i] * s.0[k];
            }
        }
    }

    let mut max_diag = 0.0_f64;
    for i in 0..M {
        max_diag = max_diag.max(ata[i][i].abs());
    }
    if max_diag <= 1e-14 {
        return None;
    }

    // Gaussian elimination with partial pivoting on small M x M (M <= 10).
    for col in 0..M {
        let mut pivot_row = col;
        let mut pivot_val = ata[col][col].abs();
        for r in (col + 1)..M {
            let v = ata[r][col].abs();
            if v > pivot_val {
                pivot_val = v;
                pivot_row = r;
            }
        }
        if !pivot_val.is_finite() || pivot_val <= 1e-11 * max_diag {
            return None;
        }
        if pivot_row != col {
            ata.swap(col, pivot_row);
            atb.swap(col, pivot_row);
        }
        let piv = ata[col][col];
        for r in (col + 1)..M {
            let factor = ata[r][col] / piv;
            ata[r][col] = 0.0;
            for j in (col + 1)..M {
                ata[r][j] -= factor * ata[col][j];
            }
            for k in 0..6 {
                atb[r][k] -= factor * atb[col][k];
            }
        }
    }

    // Back-substitution for all 6 stress components.
    let mut sol = [[0.0; 6]; M];
    for r in (0..M).rev() {
        let diag = ata[r][r];
        for k in 0..6 {
            let mut sum = atb[r][k];
            for j in (r + 1)..M {
                sum -= ata[r][j] * sol[j][k];
            }
            let val = sum / diag;
            if !val.is_finite() {
                return None;
            }
            sol[r][k] = val;
        }
    }

    // Because basis[0] == 1 and all higher monomials vanish at x_hat = 0, value at x_center is sol[0].
    Some(Stress(sol[0]))
}

/// Static `PluginDescriptor` for `fem.smooth_nodal_average`.
pub fn fem_smooth_average_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        FEM_SMOOTH_AVERAGE_PLUGIN_ID,
        "post_smoothing",
        crate::crate_version(),
        "Element-extrapolated nodal stress averaging with per-property group partitioning",
    );
    desc.provides = vec!["post_smoothing".to_string(), "nodal_stress".to_string()];
    desc.requires = vec!["method.fem".to_string()];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Nodal Average Stress Smoothing",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "per_property_group": {
                "type": "boolean",
                "default": true,
                "description": "Smooth each PropertyId group independently to preserve material-interface jumps"
            }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Static `PluginDescriptor` for `fem.smooth_nodal_spr`.
pub fn fem_smooth_spr_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        FEM_SMOOTH_SPR_PLUGIN_ID,
        "post_smoothing",
        crate::crate_version(),
        "Zienkiewicz-Zhu superconvergent patch recovery (SPR) with per-property group partitioning",
    );
    desc.provides = vec!["post_smoothing".to_string(), "nodal_stress".to_string()];
    desc.requires = vec!["method.fem".to_string()];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Superconvergent Patch Recovery (SPR) Stress Smoothing",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "per_property_group": {
                "type": "boolean",
                "default": true,
                "description": "Smooth each PropertyId group independently to preserve material-interface jumps"
            }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}
