//! Bolt Pre-Tension (`*PRE-TENSION SECTION`) & Staged Element Birth/Death (`*MODEL CHANGE`).
//!
//! ## Element Birth/Death (`ElementActivityMask`)
//! Built over L1 [`kernel::selection::EntitySet`] (`LocationTag::new("Cell")`):
//! - Active elements contribute full stiffness (`1.0`), full loads, and full stress/internal force.
//! - Deactivated elements contribute negligible stabilization stiffness (`deactivated_scale = 1e-9`,
//!   preventing singular DOFs for nodes connected exclusively to deactivated elements) and zero
//!   external body/thermal loads.
//! - **Stress-free reactivation (`birth_displacements`)**: when an element deactivated in Stage $k$
//!   is reactivated in Stage $k+1$ with `stress_free = true`, its birth reference displacement
//!   $u_0^{(e)} = u^{(k)}|_e$ is recorded. In Stage $k+1$, its strain is measured relative to
//!   $u_0^{(e)}$:
//!   $$\varepsilon_e(u) = B_e (u_e - u_{0,e}), \qquad f_{\text{int},e}(u) = K_e (u_e - u_{0,e})$$
//!   so global assembly adds the birth-strain force vector $+K_e u_{0,e}$ to $f_{\text{ext}}$ and
//!   reactivation produces **exact zero stress (`< 1e-12`)** at $u = u^{(k)}$!
//!
//! ## Bolt Pre-Tension (`PreTensionBuilder`)
//! Implements Abaqus `*PRE-TENSION SECTION` kinematics on a split bolt cross-section:
//! - Reference node `ref_node` carries scalar tightening displacement $u_{\text{pre}}$ on `Tx`.
//! - For every cut node pair $(n_+, n_-)$ across the section with axial unit normal $\mathbf{n}$:
//!   - Normal tightening constraint: $(\mathbf{u}_+ - \mathbf{u}_-) \cdot \mathbf{n} + u_{\text{pre}} = 0$
//!   - Transverse alignment constraints: $(\mathbf{u}_+ - \mathbf{u}_-) \cdot \mathbf{t}_\alpha = 0$
//! - Work-conjugate force $F_{\text{pre}}$ applied on `ref_node` (`Tx`) enforces **exact axial
//!   bolt preload equilibrium** $\sum_k \lambda_k = F_{\text{pre}}$ (`< 1e-12`)!
//! - Subsequent service steps lock the bolt by applying SPC $u(\text{ref\_node}, T_x) = u_{\text{pre}}^*$.

use std::collections::{BTreeMap, BTreeSet};

use fem_ir::{
    CaseIR, ConstraintId, ConstraintRowKind, ConstraintSet, ConstraintTerm, DofKind, DofLayout,
    ElemId, LinearConstraintRow, LoadSet, MeshIR, ModelChangeKind, ModelChangeSpec, NodalLoad,
    NodeId, PreTensionSectionSpec,
};
use kernel::data_plane::LocationTag;
use kernel::selection::EntitySet;
use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use kits::spatial::KdTree3D;
use serde::{Deserialize, Serialize};

/// Default stabilization stiffness scale for deactivated (`*MODEL CHANGE, REMOVE`) elements.
pub const DEFAULT_DEACTIVATED_ELEMENT_SCALE: f64 = 1e-9;

/// Per-element activity mask built over L1 [`EntitySet`] plus optional stress-free birth
/// reference displacements for reactivated elements.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElementActivityMask {
    /// Active element indices (`LocationTag::new("Cell")`, matching `ElemId(idx)`).
    active_elements: EntitySet,
    /// Stabilization stiffness factor applied to deactivated elements (default `1e-9`).
    deactivated_scale: f64,
    /// Full-DOF birth reference displacement vectors keyed by `ElemId` for elements reactivated
    /// stress-free (`ε = B (u - u_birth)`, `f_int = K (u - u_birth)`).
    /// Stored as full physical-DOF slices indexed by `DofLayout` so assembly can gather
    /// element DOFs directly.
    birth_u_by_elem: BTreeMap<ElemId, Vec<f64>>,
}

impl ElementActivityMask {
    /// Creates an activity mask with all `[0..num_elements)` active.
    pub fn all_active(num_elements: usize) -> Self {
        Self {
            active_elements: EntitySet::all(LocationTag::new("Cell"), num_elements),
            deactivated_scale: DEFAULT_DEACTIVATED_ELEMENT_SCALE,
            birth_u_by_elem: BTreeMap::new(),
        }
    }

    /// Creates an activity mask directly from an L1 [`EntitySet`] (`LocationTag("Cell")`).
    pub fn from_entity_set(active_elements: EntitySet, deactivated_scale: f64) -> KernelResult<Self> {
        if active_elements.location().as_str() != "Cell" {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "ElementActivityMask requires EntitySet location 'Cell', got '{}'",
                    active_elements.location().as_str()
                ),
            ));
        }
        if !deactivated_scale.is_finite() || deactivated_scale < 0.0 || deactivated_scale > 1.0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "deactivated_scale must be in [0, 1], got {deactivated_scale}"
                ),
            ));
        }
        Ok(Self {
            active_elements,
            deactivated_scale,
            birth_u_by_elem: BTreeMap::new(),
        })
    }

    /// Builds the active element set at `up_to_step` by sequentially applying `ModelChangeSpec`s
    /// using L1 [`EntitySet`] set algebra (`difference` / `union`).
    pub fn from_model_changes(
        num_elements: usize,
        changes: &[ModelChangeSpec],
        up_to_step: u32,
        deactivated_scale: f64,
    ) -> KernelResult<Self> {
        let loc = LocationTag::new("Cell");
        let mut active = EntitySet::all(loc.clone(), num_elements);
        let mut ordered: Vec<&ModelChangeSpec> =
            changes.iter().filter(|c| c.step_id <= up_to_step).collect();
        ordered.sort_by_key(|c| c.step_id);
        for ch in ordered {
            let delta = EntitySet::new(
                loc.clone(),
                ch.elem_ids.iter().map(|e| e.0).collect(),
            );
            active = match ch.kind {
                ModelChangeKind::Remove => active.difference(&delta)?,
                ModelChangeKind::Add => active.union(&delta)?,
            };
        }
        Self::from_entity_set(active, deactivated_scale)
    }

    /// Deactivates `elems` using L1 [`EntitySet::difference`], returning a new mask.
    pub fn deactivate(&self, elems: &[ElemId]) -> KernelResult<Self> {
        let delta = EntitySet::new(
            LocationTag::new("Cell"),
            elems.iter().map(|e| e.0).collect(),
        );
        let next_active = self.active_elements.difference(&delta)?;
        let mut birth_u_by_elem = self.birth_u_by_elem.clone();
        for e in elems {
            birth_u_by_elem.remove(e);
        }
        Ok(Self {
            active_elements: next_active,
            deactivated_scale: self.deactivated_scale,
            birth_u_by_elem,
        })
    }

    /// Reactivates `elems` using L1 [`EntitySet::union`]. When `stress_free_u` is `Some(u_prev)`,
    /// records `u_prev` as the birth reference displacement for every newly reactivated element
    /// so its strain/stress starts at exact zero (`ε = B (u - u_prev)`).
    pub fn reactivate(
        &self,
        elems: &[ElemId],
        stress_free_u: Option<&[f64]>,
    ) -> KernelResult<Self> {
        let delta = EntitySet::new(
            LocationTag::new("Cell"),
            elems.iter().map(|e| e.0).collect(),
        );
        let next_active = self.active_elements.union(&delta)?;
        let mut birth_u_by_elem = self.birth_u_by_elem.clone();
        if let Some(u_prev) = stress_free_u {
            for &e in elems {
                if !self.is_active(e) {
                    birth_u_by_elem.insert(e, u_prev.to_vec());
                }
            }
        }
        Ok(Self {
            active_elements: next_active,
            deactivated_scale: self.deactivated_scale,
            birth_u_by_elem,
        })
    }

    /// Returns the underlying L1 [`EntitySet`] of active elements.
    pub fn entity_set(&self) -> &EntitySet {
        &self.active_elements
    }

    /// Returns the stabilization stiffness factor for deactivated elements.
    pub fn deactivated_scale(&self) -> f64 {
        self.deactivated_scale
    }

    /// Returns `true` if `elem` is currently active.
    pub fn is_active(&self, elem: ElemId) -> bool {
        self.active_elements.contains(elem.0)
    }

    /// Returns `1.0` if `elem` is active, else `deactivated_scale` (default `1e-9`).
    pub fn stiffness_scale(&self, elem: ElemId) -> f64 {
        if self.is_active(elem) {
            1.0
        } else {
            self.deactivated_scale
        }
    }

    /// Returns the full-DOF birth reference displacement vector for `elem`, if it was
    /// reactivated stress-free.
    pub fn birth_displacement(&self, elem: ElemId) -> Option<&[f64]> {
        self.birth_u_by_elem.get(&elem).map(Vec::as_slice)
    }

    /// Returns `true` if any element has a recorded stress-free birth displacement.
    pub fn has_birth_displacements(&self) -> bool {
        !self.birth_u_by_elem.is_empty()
    }

    /// Returns the count of active elements.
    pub fn active_count(&self) -> usize {
        self.active_elements.len()
    }
}

/// Output produced by [`PreTensionBuilder::build`].
#[derive(Debug, Clone, PartialEq)]
pub struct PreTensionBuildOutput {
    /// Linear `InternalMpc` rows enforcing axial pre-tension and transverse continuity across the bolt cut.
    pub mpc_rows: Vec<LinearConstraintRow>,
    /// Optional SPC row if `preload_displacement` is prescribed on `ref_node`.
    pub displacement_spc: Option<LinearConstraintRow>,
    /// Optional nodal force load on `ref_node` (`Tx`) if `preload_force` is prescribed.
    pub force_load: Option<NodalLoad>,
    /// Resolved `(plus_node, minus_node)` cut node pairs.
    pub cut_pairs: Vec<(NodeId, NodeId)>,
    /// Normalized unit axial normal vector.
    pub unit_normal: [f64; 3],
}

/// Builder generating exact `*PRE-TENSION SECTION` axial constraint rows and preload forces/SPCs.
#[derive(Debug, Clone, Copy)]
pub struct PreTensionBuilder {
    /// Maximum distance between coincident `+`/`-` cut nodes when auto-pairing split meshes.
    pub coincident_tol: f64,
    /// When `true` (default), also couples transverse displacements across the cut plane so the
    /// bolt cannot shear/separate laterally while tightening axially.
    pub couple_transverse: bool,
}

impl Default for PreTensionBuilder {
    fn default() -> Self {
        Self {
            coincident_tol: 1e-6,
            couple_transverse: true,
        }
    }
}

impl PreTensionBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Expands `spec` into exact linear `InternalMpc` rows (plus optional force load or
    /// prescribed tightening displacement SPC on `spec.ref_node`).
    pub fn build(
        &self,
        mesh: &MeshIR,
        spec: &PreTensionSectionSpec,
        next_constraint_id: &mut u32,
    ) -> KernelResult<PreTensionBuildOutput> {
        mesh.validate()?;
        if spec.ref_node.0 >= mesh.num_nodes() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "PreTensionSectionSpec '{}' ref_node {:?} out of bounds (num_nodes = {})",
                    spec.name,
                    spec.ref_node,
                    mesh.num_nodes()
                ),
            ));
        }

        let n_len = (spec.normal[0] * spec.normal[0]
            + spec.normal[1] * spec.normal[1]
            + spec.normal[2] * spec.normal[2])
            .sqrt();
        if !n_len.is_finite() || n_len <= 1e-15 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "PreTensionSectionSpec '{}' requires a non-zero normal vector",
                    spec.name
                ),
            ));
        }
        let unit_n = [
            spec.normal[0] / n_len,
            spec.normal[1] / n_len,
            spec.normal[2] / n_len,
        ];

        let max_dim = mesh
            .blocks
            .iter()
            .map(|b| b.cell_type.dimension())
            .max()
            .unwrap_or(3);
        let spatial_dim = if max_dim <= 2 { 2 } else { 3 };
        let dof_kinds = [DofKind::Tx, DofKind::Ty, DofKind::Tz];

        // Resolve cut node pairs:
        // 1. Explicit `cut_node_pairs` if provided.
        // 2. Otherwise collect nodes from `surface_faces` (or `section_nodes`) and auto-pair
        //    coincident split nodes on the opposite side of the bolt cut via KdTree3D!
        let cut_pairs = if !spec.cut_node_pairs.is_empty() {
            spec.cut_node_pairs.clone()
        } else {
            self.auto_resolve_cut_pairs(mesh, spec, unit_n)?
        };

        let tangents = build_orthogonal_tangents(unit_n, spatial_dim);
        let n_tangents = if spatial_dim <= 2 { 1 } else { 2 };
        let mut mpc_rows = Vec::new();

        if !cut_pairs.is_empty() {
            for (pair_idx, &(n_plus, n_minus)) in cut_pairs.iter().enumerate() {
                if n_plus.0 >= mesh.num_nodes() || n_minus.0 >= mesh.num_nodes() {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "PreTensionSectionSpec '{}' cut pair ({:?}, {:?}) out of bounds",
                            spec.name, n_plus, n_minus
                        ),
                    ));
                }

                // Axial tightening constraint:
                //   (u_plus - u_minus) · n + u_pre = 0
                // Work-conjugate load +F_pre on ref_node Tx produces +F_pre tension in bolt!
                let mut terms = Vec::with_capacity(2 * spatial_dim + 1);
                for c in 0..spatial_dim {
                    if unit_n[c].abs() > 1e-14 {
                        terms.push(ConstraintTerm {
                            node: n_plus,
                            dof: dof_kinds[c],
                            coeff: unit_n[c],
                        });
                        terms.push(ConstraintTerm {
                            node: n_minus,
                            dof: dof_kinds[c],
                            coeff: -unit_n[c],
                        });
                    }
                }
                terms.push(ConstraintTerm {
                    node: spec.ref_node,
                    dof: DofKind::Tx,
                    coeff: 1.0,
                });
                let cid = ConstraintId(*next_constraint_id);
                *next_constraint_id += 1;
                mpc_rows.push(LinearConstraintRow {
                    id: cid,
                    kind: ConstraintRowKind::InternalMpc,
                    terms,
                    rhs: 0.0,
                    label: Some(format!("pretension:{}:axial:{pair_idx}", spec.name)),
                });

                // Transverse continuity: (u_plus - u_minus) · t_a = 0
                if self.couple_transverse {
                    for (t_idx, t_vec) in tangents.iter().take(n_tangents).enumerate() {
                        let mut t_terms = Vec::with_capacity(2 * spatial_dim);
                        for c in 0..spatial_dim {
                            if t_vec[c].abs() > 1e-14 {
                                t_terms.push(ConstraintTerm {
                                    node: n_plus,
                                    dof: dof_kinds[c],
                                    coeff: t_vec[c],
                                });
                                t_terms.push(ConstraintTerm {
                                    node: n_minus,
                                    dof: dof_kinds[c],
                                    coeff: -t_vec[c],
                                });
                            }
                        }
                        if !t_terms.is_empty() {
                            let cid = ConstraintId(*next_constraint_id);
                            *next_constraint_id += 1;
                            mpc_rows.push(LinearConstraintRow {
                                id: cid,
                                kind: ConstraintRowKind::InternalMpc,
                                terms: t_terms,
                                rhs: 0.0,
                                label: Some(format!(
                                    "pretension:{}:tang{t_idx}:{pair_idx}",
                                    spec.name
                                )),
                            });
                        }
                    }
                }
            }
        } else if !spec.section_nodes.is_empty() {
            // Single-sided end-face pre-tension: u_k · n + u_pre = 0
            for (k_idx, &nid) in spec.section_nodes.iter().enumerate() {
                if nid.0 >= mesh.num_nodes() {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "PreTensionSectionSpec '{}' section node {:?} out of bounds",
                            spec.name, nid
                        ),
                    ));
                }
                let mut terms = Vec::with_capacity(spatial_dim + 1);
                for c in 0..spatial_dim {
                    if unit_n[c].abs() > 1e-14 {
                        terms.push(ConstraintTerm {
                            node: nid,
                            dof: dof_kinds[c],
                            coeff: unit_n[c],
                        });
                    }
                }
                terms.push(ConstraintTerm {
                    node: spec.ref_node,
                    dof: DofKind::Tx,
                    coeff: 1.0,
                });
                let cid = ConstraintId(*next_constraint_id);
                *next_constraint_id += 1;
                mpc_rows.push(LinearConstraintRow {
                    id: cid,
                    kind: ConstraintRowKind::InternalMpc,
                    terms,
                    rhs: 0.0,
                    label: Some(format!("pretension:{}:end:{k_idx}", spec.name)),
                });
            }
        } else {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "PreTensionSectionSpec '{}' has no cut_node_pairs, surface_faces, or section_nodes",
                    spec.name
                ),
            ));
        }

        let displacement_spc = spec.preload_displacement.map(|u_pre| {
            let cid = ConstraintId(*next_constraint_id);
            *next_constraint_id += 1;
            LinearConstraintRow {
                id: cid,
                kind: ConstraintRowKind::Support,
                terms: vec![ConstraintTerm {
                    node: spec.ref_node,
                    dof: DofKind::Tx,
                    coeff: 1.0,
                }],
                rhs: u_pre,
                label: Some(format!("pretension:{}:disp", spec.name)),
            }
        });

        let force_load = spec.preload_force.map(|f_pre| NodalLoad {
            node: spec.ref_node,
            dof: DofKind::Tx,
            value: f_pre,
        });

        Ok(PreTensionBuildOutput {
            mpc_rows,
            displacement_spc,
            force_load,
            cut_pairs,
            unit_normal: unit_n,
        })
    }

    /// Convenience helper: applies a `PreTensionSectionSpec` onto `(cset, lset)`.
    /// When `lock_displacement` is `Some(u_locked)`, locks `ref_node` at `u_locked` (Step 2+)
    /// and omits the preload force; otherwise applies `spec.preload_force` / `spec.preload_displacement`.
    pub fn apply_to_case_sets(
        &self,
        mesh: &MeshIR,
        spec: &PreTensionSectionSpec,
        cset: &mut ConstraintSet,
        lset: Option<&mut LoadSet>,
        lock_displacement: Option<f64>,
    ) -> KernelResult<PreTensionBuildOutput> {
        let mut next_id = cset.rows.iter().map(|r| r.id.0).max().unwrap_or(0) + 1;
        let out = self.build(mesh, spec, &mut next_id)?;
        cset.rows.extend(out.mpc_rows.iter().cloned());
        if let Some(u_lock) = lock_displacement {
            let cid = ConstraintId(next_id);
            cset.add_spc(cid, spec.ref_node, DofKind::Tx, u_lock);
        } else {
            if let Some(ref spc) = out.displacement_spc {
                cset.rows.push(spc.clone());
            }
            if let (Some(load), Some(ls)) = (out.force_load, lset) {
                ls.nodal_loads.push(load);
            }
        }
        Ok(out)
    }

    fn auto_resolve_cut_pairs(
        &self,
        mesh: &MeshIR,
        spec: &PreTensionSectionSpec,
        unit_n: [f64; 3],
    ) -> KernelResult<Vec<(NodeId, NodeId)>> {
        // Collect candidate surface nodes from surface_faces (or section_nodes)
        let mut surf_nodes: BTreeSet<NodeId> = spec.section_nodes.iter().copied().collect();
        let mut elem_map: BTreeMap<ElemId, (usize, usize)> = BTreeMap::new();
        for (bi, block) in mesh.blocks.iter().enumerate() {
            for (li, &eid) in block.elem_ids.iter().enumerate() {
                elem_map.insert(eid, (bi, li));
            }
        }
        // Determine whether surface_faces sit on the + or - side by checking element centroids
        let mut surf_side_sign = 0.0_f64;
        for &(eid, fidx) in &spec.surface_faces {
            let &(bi, li) = elem_map.get(&eid).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("PreTensionSectionSpec '{}' references missing {:?}", spec.name, eid),
                )
            })?;
            let block = &mesh.blocks[bi];
            let conn = block.nodes_of(li);
            let f_local = block.cell_type.canonical_faces().get(fidx).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("PreTensionSectionSpec '{}' invalid face_idx {fidx}", spec.name),
                )
            })?;
            let mut fc = [0.0; 3];
            for &loc in *f_local {
                let nid = conn[loc];
                surf_nodes.insert(nid);
                let p = mesh.coords[nid.0];
                fc[0] += p[0];
                fc[1] += p[1];
                fc[2] += p[2];
            }
            let nf = f_local.len() as f64;
            fc = [fc[0] / nf, fc[1] / nf, fc[2] / nf];
            let mut ec = [0.0; 3];
            for &nid in conn {
                let p = mesh.coords[nid.0];
                ec[0] += p[0];
                ec[1] += p[1];
                ec[2] += p[2];
            }
            let ne = conn.len() as f64;
            ec = [ec[0] / ne, ec[1] / ne, ec[2] / ne];
            // If element centroid is in +n direction from face centroid, surface_faces are on + side!
            surf_side_sign += (ec[0] - fc[0]) * unit_n[0]
                + (ec[1] - fc[1]) * unit_n[1]
                + (ec[2] - fc[2]) * unit_n[2];
        }

        if surf_nodes.is_empty() {
            return Ok(Vec::new());
        }

        // Build KdTree3D over all non-surface, non-ref mesh nodes to find coincident partner nodes!
        let mut other_nodes: Vec<NodeId> = Vec::new();
        let mut other_pts: Vec<[f64; 3]> = Vec::new();
        for idx in 0..mesh.num_nodes() {
            let nid = NodeId(idx);
            if nid == spec.ref_node || surf_nodes.contains(&nid) {
                continue;
            }
            other_nodes.push(nid);
            other_pts.push(mesh.coords[idx]);
        }
        if other_pts.is_empty() {
            return Ok(Vec::new());
        }

        let tree = KdTree3D::build(&other_pts)?;
        let mut pairs = Vec::new();
        for &snid in &surf_nodes {
            let p = mesh.coords[snid.0];
            let hits = tree.within_radius(p, self.coincident_tol);
            if let Some((best_idx, _)) = hits
                .into_iter()
                .min_by(|a, b| a.1.total_cmp(&b.1))
            {
                let partner = other_nodes[best_idx];
                if surf_side_sign >= 0.0 {
                    pairs.push((snid, partner));
                } else {
                    pairs.push((partner, snid));
                }
            }
        }
        Ok(pairs)
    }
}

/// Computes the exact total axial force transmitted across a pre-tension section from
/// recovered physical-space internal forces `f_int` on the `+`-side cut nodes:
/// `F_bolt = -Σ_{n_+} f_int(n_+) · n` (positive = tension).
pub fn compute_pretension_section_force(
    layout: &DofLayout,
    f_int: &[f64],
    plus_nodes: &[NodeId],
    normal: [f64; 3],
) -> f64 {
    let n_len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
    if n_len <= 1e-15 {
        return 0.0;
    }
    let un = [normal[0] / n_len, normal[1] / n_len, normal[2] / n_len];
    let dof_kinds = [DofKind::Tx, DofKind::Ty, DofKind::Tz];
    let mut sum = 0.0;
    for &nid in plus_nodes {
        for c in 0..3 {
            if let Some(d) = layout.node_dof(nid, dof_kinds[c]) {
                sum -= f_int[d] * un[c];
            }
        }
    }
    sum
}

/// Builds an [`ElementActivityMask`] for `case` at `step_id` using `case.model_changes()`.
pub fn activity_mask_from_case(
    case: &CaseIR,
    step_id: u32,
    deactivated_scale: f64,
) -> KernelResult<ElementActivityMask> {
    let active = case.active_element_set_for_step(step_id)?;
    ElementActivityMask::from_entity_set(active, deactivated_scale)
}

fn build_orthogonal_tangents(n: [f64; 3], spatial_dim: usize) -> [[f64; 3]; 2] {
    if spatial_dim <= 2 {
        return [[-n[1], n[0], 0.0], [0.0, 0.0, 1.0]];
    }
    let ref_v = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let dot = ref_v[0] * n[0] + ref_v[1] * n[1] + ref_v[2] * n[2];
    let raw = [
        ref_v[0] - dot * n[0],
        ref_v[1] - dot * n[1],
        ref_v[2] - dot * n[2],
    ];
    let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
    let t1 = [raw[0] / len, raw[1] / len, raw[2] / len];
    let t2 = [
        n[1] * t1[2] - n[2] * t1[1],
        n[2] * t1[0] - n[0] * t1[2],
        n[0] * t1[1] - n[1] * t1[0],
    ];
    [t1, t2]
}
