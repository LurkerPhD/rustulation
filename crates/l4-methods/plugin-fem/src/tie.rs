//! Surface-to-Surface `*TIE` Kinematic Constraint Builder (`TieConstraintBuilder`).
//!
//! Uses L2 [`kits::spatial::KdTree3D`] for fast `O(N_slave log N_master)` candidate face lookup
//! and exact closest-point projection onto master edges (`Line2`/`Line3`) and 3D faces
//! (`Tri3`, `Quad4`, `Tri6`, `Quad8`) to generate exact shape-function-weighted linear
//! `InternalMpc` rows:
//!
//! ```text
//! u_slave(dof) - Σ_a N_a(ξ*) u_{master,a}(dof) = 0
//! ```
//!
//! Because `Σ_a N_a(ξ*) = 1` and `Σ_a N_a(ξ*) x_a = x_proj`, every affine displacement field
//! (constant stress / constant strain patch) satisfies these constraints to machine precision
//! (`< 1e-14`), guaranteeing exact patch-test transfer across dissimilar meshes!

use std::collections::{BTreeMap, HashSet};

use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use kits::spatial::KdTree3D;
use fem_ir::{
    ConstraintId, ConstraintRowKind, ConstraintSet, ConstraintTerm, DofKind, ElemId,
    LinearConstraintRow, MeshIR, NodeId, TieConstraintSpec, TieMasterSurface,
};

use crate::quad4::{quad4_shape, QUAD4_GAUSS_POINTS, QUAD4_GAUSS_WEIGHTS};
use crate::quad8::quad8_shape;
use crate::tri6::{tri6_shape, TRI6_GAUSS_6PT_POINTS, TRI6_GAUSS_6PT_WEIGHTS};

/// Summary of one slave-node projection produced by [`TieConstraintBuilder`].
#[derive(Debug, Clone, PartialEq)]
pub struct TiedSlaveProjection {
    pub slave_node: NodeId,
    pub master_nodes: Vec<NodeId>,
    pub weights: Vec<f64>,
    pub distance: f64,
    pub projected_point: [f64; 3],
}

/// Complete output of [`TieConstraintBuilder::build`].
#[derive(Debug, Clone, PartialEq)]
pub struct TieBuildOutput {
    pub rows: Vec<LinearConstraintRow>,
    pub projections: Vec<TiedSlaveProjection>,
    pub untied_slaves: Vec<NodeId>,
    pub max_projection_distance: f64,
}

#[derive(Debug, Clone)]
enum MasterPrimitive {
    Line2([NodeId; 2]),
    Line3([NodeId; 3]),
    Tri3([NodeId; 3]),
    Quad4([NodeId; 4]),
    Tri6([NodeId; 6]),
    Quad8([NodeId; 8]),
}

impl MasterPrimitive {
    fn nodes(&self) -> &[NodeId] {
        match self {
            Self::Line2(n) => n,
            Self::Line3(n) => n,
            Self::Tri3(n) => n,
            Self::Quad4(n) => n,
            Self::Tri6(n) => n,
            Self::Quad8(n) => n,
        }
    }

    fn centroid(&self, mesh: &MeshIR) -> [f64; 3] {
        let nodes = self.nodes();
        let inv = 1.0 / (nodes.len() as f64);
        let mut c = [0.0; 3];
        for &nid in nodes {
            let p = mesh.coords[nid.0];
            c[0] += p[0] * inv;
            c[1] += p[1] * inv;
            c[2] += p[2] * inv;
        }
        c
    }

    fn bounding_radius(&self, mesh: &MeshIR, centroid: [f64; 3]) -> f64 {
        self.nodes()
            .iter()
            .map(|&nid| dist3(mesh.coords[nid.0], centroid))
            .fold(0.0_f64, f64::max)
    }

    /// Computes exact closest-point projection `(projected_point, dist_sq, weights)`.
    fn project(&self, mesh: &MeshIR, query: [f64; 3]) -> ([f64; 3], f64, Vec<f64>) {
        match self {
            Self::Line2(n) => {
                let p0 = mesh.coords[n[0].0];
                let p1 = mesh.coords[n[1].0];
                let (pt, d2, t) = project_segment(query, p0, p1);
                (pt, d2, vec![1.0 - t, t])
            }
            Self::Line3(n) => {
                let p0 = mesh.coords[n[0].0];
                let p1 = mesh.coords[n[1].0];
                let p2 = mesh.coords[n[2].0];
                project_line3(query, [p0, p1, p2])
            }
            Self::Tri3(n) => {
                let p0 = mesh.coords[n[0].0];
                let p1 = mesh.coords[n[1].0];
                let p2 = mesh.coords[n[2].0];
                let (pt, d2, w) = project_tri3(query, [p0, p1, p2]);
                (pt, d2, w.to_vec())
            }
            Self::Quad4(n) => {
                let pts = [
                    mesh.coords[n[0].0],
                    mesh.coords[n[1].0],
                    mesh.coords[n[2].0],
                    mesh.coords[n[3].0],
                ];
                let (pt, d2, w) = project_quad4(query, pts);
                (pt, d2, w.to_vec())
            }
            Self::Tri6(n) => {
                let pts = [
                    mesh.coords[n[0].0],
                    mesh.coords[n[1].0],
                    mesh.coords[n[2].0],
                    mesh.coords[n[3].0],
                    mesh.coords[n[4].0],
                    mesh.coords[n[5].0],
                ];
                let (pt, d2, w) = project_tri6(query, pts);
                (pt, d2, w.to_vec())
            }
            Self::Quad8(n) => {
                let pts = [
                    mesh.coords[n[0].0],
                    mesh.coords[n[1].0],
                    mesh.coords[n[2].0],
                    mesh.coords[n[3].0],
                    mesh.coords[n[4].0],
                    mesh.coords[n[5].0],
                    mesh.coords[n[6].0],
                    mesh.coords[n[7].0],
                ];
                let (pt, d2, w) = project_quad8(query, pts);
                (pt, d2, w.to_vec())
            }
        }
    }
}

/// Surface-to-surface `*TIE` builder generating shape-function-weighted `InternalMpc` rows
/// via L2 [`KdTree3D`] closest-point projection.
#[derive(Debug, Clone)]
pub struct TieConstraintBuilder {
    /// Number of nearest master vertices queried in `KdTree3D` per slave node.
    pub k_nearest_vertices: usize,
    /// Relative auto-tolerance fraction of master face diameter when `position_tolerance` is `None`.
    pub auto_tol_fraction: f64,
    /// Weight pruning threshold below which tiny shape-function terms are dropped.
    pub weight_eps: f64,
}

impl Default for TieConstraintBuilder {
    fn default() -> Self {
        Self {
            k_nearest_vertices: 16,
            auto_tol_fraction: 0.1,
            weight_eps: 1e-13,
        }
    }
}

impl TieConstraintBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Generates `InternalMpc` equations for `spec` on `mesh`, allocating `ConstraintId`s
    /// starting at `*next_constraint_id`.
    pub fn build(
        &self,
        mesh: &MeshIR,
        spec: &TieConstraintSpec,
        next_constraint_id: &mut u32,
    ) -> KernelResult<TieBuildOutput> {
        mesh.validate()?;
        let primitives = resolve_master_primitives(mesh, &spec.master)?;
        if primitives.is_empty() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("TieConstraintSpec '{}' has an empty master surface", spec.name),
            ));
        }

        // Determine coupled DOFs (use explicit list, else infer from mesh dimension).
        let coupled_dofs: Vec<DofKind> = if !spec.coupled_dofs.is_empty() {
            spec.coupled_dofs.clone()
        } else {
            let max_dim = mesh
                .blocks
                .iter()
                .map(|b| b.cell_type.dimension())
                .max()
                .unwrap_or(3);
            if max_dim <= 2 {
                vec![DofKind::Tx, DofKind::Ty]
            } else {
                vec![DofKind::Tx, DofKind::Ty, DofKind::Tz]
            }
        };

        // Build KdTree3D over ALL unique master face vertices + centroids so anisotropic faces
        // are always found cleanly in O(log N_master).
        let mut vertex_to_prims: BTreeMap<NodeId, Vec<usize>> = BTreeMap::new();
        let mut prim_centroids = Vec::with_capacity(primitives.len());
        let mut prim_radii = Vec::with_capacity(primitives.len());
        for (p_idx, prim) in primitives.iter().enumerate() {
            let c = prim.centroid(mesh);
            let r = prim.bounding_radius(mesh, c);
            prim_centroids.push(c);
            prim_radii.push(r);
            for &nid in prim.nodes() {
                vertex_to_prims.entry(nid).or_default().push(p_idx);
            }
        }

        let mut tree_points: Vec<[f64; 3]> =
            Vec::with_capacity(vertex_to_prims.len() + primitives.len());
        let mut tree_point_prims: Vec<Vec<usize>> =
            Vec::with_capacity(vertex_to_prims.len() + primitives.len());
        for (&nid, plist) in &vertex_to_prims {
            tree_points.push(mesh.coords[nid.0]);
            tree_point_prims.push(plist.clone());
        }
        for (p_idx, &c) in prim_centroids.iter().enumerate() {
            tree_points.push(c);
            tree_point_prims.push(vec![p_idx]);
        }
        let kdtree = KdTree3D::build(&tree_points)?;
        let max_prim_radius = prim_radii.iter().copied().fold(0.0_f64, f64::max);

        let mut seen_slaves: HashSet<NodeId> = HashSet::new();
        let mut rows = Vec::new();
        let mut projections = Vec::new();
        let mut untied_slaves = Vec::new();
        let mut max_proj_dist = 0.0_f64;

        // Optional Surface-to-Surface Dual-Mortar coupling weights (Wohlmuth 2000 / Puso 2004):
        // When slave element faces are provided, compute exact biorthogonal dual-mortar weights
        // `W = D^{-1} M` via KdTree3D candidate pruning + exact polygon/segment overlap clipping,
        // guaranteeing machine-precision constant-stress patch transfer across ANY non-nested
        // dissimilar mesh (e.g., 2x2 coarse tied to 3x3 fine)!
        let mortar_weights: BTreeMap<NodeId, (Vec<NodeId>, Vec<f64>, f64)> =
            if !spec.slave_faces.is_empty() {
                compute_dual_mortar_weights(
                    mesh,
                    &spec.slave_faces,
                    &primitives,
                    &kdtree,
                    &tree_point_prims,
                    max_prim_radius,
                    spec.position_tolerance,
                    self.auto_tol_fraction,
                    self.weight_eps,
                )?
            } else {
                BTreeMap::new()
            };

        for &slave in &spec.slave_nodes {
            if slave.0 >= mesh.num_nodes() {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "TieConstraintSpec '{}' slave {:?} out of bounds (num_nodes = {})",
                        spec.name,
                        slave,
                        mesh.num_nodes()
                    ),
                ));
            }
            if !seen_slaves.insert(slave) {
                continue;
            }
            // Skip if slave node is already part of the master surface (avoid self-tie u_s - u_s = 0).
            if vertex_to_prims.contains_key(&slave) {
                continue;
            }

            let xs = mesh.coords[slave.0];

            // Prefer exact Dual-Mortar surface-to-surface weights when available for this slave node;
            // fall back to KdTree3D closest-point node-to-surface projection otherwise.
            let (filtered_nodes, filtered_weights, dist, proj_pt) =
                if let Some((mnodes, mweights, mdist)) = mortar_weights.get(&slave) {
                    let mut proj = [0.0; 3];
                    for (&mn, &w) in mnodes.iter().zip(mweights.iter()) {
                        let pm = mesh.coords[mn.0];
                        proj[0] += w * pm[0];
                        proj[1] += w * pm[1];
                        proj[2] += w * pm[2];
                    }
                    (mnodes.clone(), mweights.clone(), *mdist, proj)
                } else {
                    let k_query = self.k_nearest_vertices.min(tree_points.len()).max(1);
                    let nearest = kdtree.k_nearest(xs, k_query);

                    let mut candidate_prims: HashSet<usize> = HashSet::new();
                    for (pt_idx, _) in &nearest {
                        for &p_idx in &tree_point_prims[*pt_idx] {
                            candidate_prims.insert(p_idx);
                        }
                    }
                    if let Some(&(_, d2_min)) = nearest.first() {
                        let search_r = d2_min.sqrt() + max_prim_radius * 2.0 + 1e-12;
                        for (pt_idx, _) in kdtree.within_radius(xs, search_r) {
                            for &p_idx in &tree_point_prims[pt_idx] {
                                candidate_prims.insert(p_idx);
                            }
                        }
                    }

                    let mut best: Option<(usize, [f64; 3], f64, Vec<f64>)> = None;
                    for p_idx in candidate_prims {
                        let (proj, d2, w) = primitives[p_idx].project(mesh, xs);
                        let replace = match &best {
                            None => true,
                            Some((best_idx, _, best_d2, _)) => {
                                d2 < *best_d2 - 1e-24
                                    || ((d2 - *best_d2).abs() <= 1e-24 && p_idx < *best_idx)
                            }
                        };
                        if replace {
                            best = Some((p_idx, proj, d2, w));
                        }
                    }

                    let Some((best_p_idx, proj_pt, best_d2, raw_weights)) = best else {
                        untied_slaves.push(slave);
                        continue;
                    };
                    let dist = best_d2.sqrt();
                    let face_size = (2.0 * prim_radii[best_p_idx]).max(1e-12);
                    let tol = spec
                        .position_tolerance
                        .unwrap_or_else(|| (self.auto_tol_fraction * face_size).max(1e-6));
                    if dist > tol {
                        untied_slaves.push(slave);
                        continue;
                    }

                    let master_nodes_raw = primitives[best_p_idx].nodes();
                    let mut f_nodes = Vec::with_capacity(master_nodes_raw.len());
                    let mut f_weights = Vec::with_capacity(raw_weights.len());
                    let mut w_sum = 0.0;
                    for (&mn, &w) in master_nodes_raw.iter().zip(raw_weights.iter()) {
                        if w.abs() > self.weight_eps {
                            f_nodes.push(mn);
                            f_weights.push(w);
                            w_sum += w;
                        }
                    }
                    if f_nodes.is_empty() || w_sum.abs() <= 1e-15 {
                        untied_slaves.push(slave);
                        continue;
                    }
                    for w in &mut f_weights {
                        *w /= w_sum;
                    }
                    (f_nodes, f_weights, dist, proj_pt)
                };

            // Generate exact shape-function-weighted InternalMpc rows (local-frame CD aware!).
            let basis_s = mesh.node_basis(slave)?;
            let mut master_bases = Vec::with_capacity(filtered_nodes.len());
            for &mn in &filtered_nodes {
                master_bases.push(mesh.node_basis(mn)?);
            }

            let trans_dofs = [DofKind::Tx, DofKind::Ty, DofKind::Tz];
            let rot_dofs = [DofKind::Rx, DofKind::Ry, DofKind::Rz];

            for &dof in &coupled_dofs {
                let mut terms = Vec::with_capacity(1 + filtered_nodes.len() * 3);
                // Dependent slave DOF first with coefficient +1.0
                terms.push(ConstraintTerm {
                    node: slave,
                    dof,
                    coeff: 1.0,
                });

                let (axis, group_dofs) = match dof {
                    DofKind::Tx => (0, trans_dofs),
                    DofKind::Ty => (1, trans_dofs),
                    DofKind::Tz => (2, trans_dofs),
                    DofKind::Rx => (0, rot_dofs),
                    DofKind::Ry => (1, rot_dofs),
                    DofKind::Rz => (2, rot_dofs),
                    _ => continue,
                };
                let e_sa = basis_s[axis];

                for (m_i, (&mn, &w)) in filtered_nodes
                    .iter()
                    .zip(filtered_weights.iter())
                    .enumerate()
                {
                    let basis_m = master_bases[m_i];
                    for b in 0..3 {
                        let proj = dot3(e_sa, basis_m[b]);
                        let coeff = -w * proj;
                        if coeff.abs() > 1e-15 {
                            terms.push(ConstraintTerm {
                                node: mn,
                                dof: group_dofs[b],
                                coeff,
                            });
                        }
                    }
                }

                let cid = ConstraintId(*next_constraint_id);
                *next_constraint_id += 1;
                rows.push(LinearConstraintRow {
                    id: cid,
                    kind: ConstraintRowKind::InternalMpc,
                    terms,
                    rhs: 0.0,
                    label: Some(format!("TIE:{}_n{}_{:?}", spec.name, slave.0, dof)),
                });
            }

            max_proj_dist = max_proj_dist.max(dist);
            projections.push(TiedSlaveProjection {
                slave_node: slave,
                master_nodes: filtered_nodes,
                weights: filtered_weights,
                distance: dist,
                projected_point: proj_pt,
            });
        }

        Ok(TieBuildOutput {
            rows,
            projections,
            untied_slaves,
            max_projection_distance: max_proj_dist,
        })
    }

    /// Convenience helper: appends generated `*TIE` `InternalMpc` rows directly into a `ConstraintSet`.
    pub fn append_to_constraint_set(
        &self,
        mesh: &MeshIR,
        spec: &TieConstraintSpec,
        cset: &mut ConstraintSet,
    ) -> KernelResult<TieBuildOutput> {
        let mut next_id = cset.rows.iter().map(|r| r.id.0).max().unwrap_or(0) + 1;
        let out = self.build(mesh, spec, &mut next_id)?;
        cset.rows.extend(out.rows.iter().cloned());
        Ok(out)
    }
}

fn resolve_master_primitives(
    mesh: &MeshIR,
    master: &TieMasterSurface,
) -> KernelResult<Vec<MasterPrimitive>> {
    let n_nodes = mesh.num_nodes();
    let validate_nodes = |nodes: &[NodeId]| -> KernelResult<()> {
        for &nid in nodes {
            if nid.0 >= n_nodes {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Tie master node {:?} out of bounds (num_nodes = {n_nodes})", nid),
                ));
            }
        }
        Ok(())
    };

    let mut out = Vec::new();
    match master {
        TieMasterSurface::Edges2D { edges } => {
            for e in edges {
                validate_nodes(e)?;
                match e.len() {
                    2 => out.push(MasterPrimitive::Line2([e[0], e[1]])),
                    3 => out.push(MasterPrimitive::Line3([e[0], e[1], e[2]])),
                    other => {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!("Unsupported 2D tie master edge with {other} nodes"),
                        ));
                    }
                }
            }
        }
        TieMasterSurface::Faces3D { faces } => {
            for f in faces {
                validate_nodes(f)?;
                match f.len() {
                    3 => out.push(MasterPrimitive::Tri3([f[0], f[1], f[2]])),
                    4 => out.push(MasterPrimitive::Quad4([f[0], f[1], f[2], f[3]])),
                    6 => out.push(MasterPrimitive::Tri6([f[0], f[1], f[2], f[3], f[4], f[5]])),
                    8 => out.push(MasterPrimitive::Quad8([
                        f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7],
                    ])),
                    other => {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!("Unsupported 3D tie master face with {other} nodes"),
                        ));
                    }
                }
            }
        }
        TieMasterSurface::ElementFaces { faces } => {
            // Map ElemId -> (block_idx, local_idx) once.
            let mut elem_map: BTreeMap<ElemId, (usize, usize)> = BTreeMap::new();
            for (b_idx, block) in mesh.blocks.iter().enumerate() {
                for (l_idx, &eid) in block.elem_ids.iter().enumerate() {
                    elem_map.insert(eid, (b_idx, l_idx));
                }
            }
            for &(eid, face_idx) in faces {
                let &(b_idx, l_idx) = elem_map.get(&eid).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!("Tie master references missing {:?}", eid),
                    )
                })?;
                let block = &mesh.blocks[b_idx];
                let canon_faces = block.cell_type.canonical_faces();
                let face_local = canon_faces.get(face_idx).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "Tie master face_idx {face_idx} out of range for {:?} (has {})",
                            block.cell_type,
                            canon_faces.len()
                        ),
                    )
                })?;
                let enodes = block.nodes_of(l_idx);
                let fnodes: Vec<NodeId> = face_local.iter().map(|&k| enodes[k]).collect();
                match fnodes.len() {
                    2 => out.push(MasterPrimitive::Line2([fnodes[0], fnodes[1]])),
                    3 => {
                        if block.cell_type.dimension() == 2 {
                            out.push(MasterPrimitive::Line3([fnodes[0], fnodes[1], fnodes[2]]));
                        } else {
                            out.push(MasterPrimitive::Tri3([fnodes[0], fnodes[1], fnodes[2]]));
                        }
                    }
                    4 => out.push(MasterPrimitive::Quad4([
                        fnodes[0], fnodes[1], fnodes[2], fnodes[3],
                    ])),
                    6 => out.push(MasterPrimitive::Tri6([
                        fnodes[0], fnodes[1], fnodes[2], fnodes[3], fnodes[4], fnodes[5],
                    ])),
                    8 => out.push(MasterPrimitive::Quad8([
                        fnodes[0], fnodes[1], fnodes[2], fnodes[3], fnodes[4], fnodes[5],
                        fnodes[6], fnodes[7],
                    ])),
                    other => {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::InvalidTopology,
                            format!("Unsupported tie master element face with {other} nodes"),
                        ));
                    }
                }
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Exact Closest-Point Projections & Shape-Function Weights
// ============================================================================

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = sub3(a, b);
    dot3(d, d)
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    dist_sq3(a, b).sqrt()
}

/// Exact closest-point projection onto line segment `[p0, p1]`, returning `(pt, dist_sq, t ∈ [0,1])`.
fn project_segment(q: [f64; 3], p0: [f64; 3], p1: [f64; 3]) -> ([f64; 3], f64, f64) {
    let d = sub3(p1, p0);
    let denom = dot3(d, d);
    let t = if denom <= 1e-30 {
        0.0
    } else {
        (dot3(sub3(q, p0), d) / denom).clamp(0.0, 1.0)
    };
    let pt = [
        p0[0] + t * d[0],
        p0[1] + t * d[1],
        p0[2] + t * d[2],
    ];
    (pt, dist_sq3(q, pt), t)
}

/// Newton closest-point projection onto quadratic 3-node edge `[p0, p1, p_mid]` (`s ∈ [-1, 1]`).
fn project_line3(q: [f64; 3], pts: [[f64; 3]; 3]) -> ([f64; 3], f64, Vec<f64>) {
    let (_, _, t_lin) = project_segment(q, pts[0], pts[1]);
    let mut s = (2.0 * t_lin - 1.0).clamp(-1.0, 1.0);
    for _ in 0..16 {
        let n = [0.5 * s * (s - 1.0), 0.5 * s * (s + 1.0), 1.0 - s * s];
        let dn = [s - 0.5, s + 0.5, -2.0 * s];
        let d2n = [1.0, 1.0, -2.0];
        let mut x = [0.0; 3];
        let mut dx = [0.0; 3];
        let mut d2x = [0.0; 3];
        for k in 0..3 {
            x[k] = n[0] * pts[0][k] + n[1] * pts[1][k] + n[2] * pts[2][k];
            dx[k] = dn[0] * pts[0][k] + dn[1] * pts[1][k] + dn[2] * pts[2][k];
            d2x[k] = d2n[0] * pts[0][k] + d2n[1] * pts[1][k] + d2n[2] * pts[2][k];
        }
        let r = sub3(x, q);
        let grad = dot3(r, dx);
        let hess = dot3(dx, dx) + dot3(r, d2x);
        if hess.abs() <= 1e-30 {
            break;
        }
        let ds = (-grad / hess).clamp(-0.5, 0.5);
        let s_new = (s + ds).clamp(-1.0, 1.0);
        if (s_new - s).abs() <= 1e-14 {
            s = s_new;
            break;
        }
        s = s_new;
    }
    let n = [0.5 * s * (s - 1.0), 0.5 * s * (s + 1.0), 1.0 - s * s];
    let pt = [
        n[0] * pts[0][0] + n[1] * pts[1][0] + n[2] * pts[2][0],
        n[0] * pts[0][1] + n[1] * pts[1][1] + n[2] * pts[2][1],
        n[0] * pts[0][2] + n[1] * pts[1][2] + n[2] * pts[2][2],
    ];
    (pt, dist_sq3(q, pt), n.to_vec())
}

/// Exact Voronoi-region closest-point projection onto triangle `[a, b, c]` (Ericson §5.1.5).
/// Returns `(projected_point, dist_sq, barycentric_weights [w0, w1, w2])`.
fn project_tri3(p: [f64; 3], pts: [[f64; 3]; 3]) -> ([f64; 3], f64, [f64; 3]) {
    let [a, b, c] = pts;
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);

    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, dist_sq3(p, a), [1.0, 0.0, 0.0]);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, dist_sq3(p, b), [0.0, 1.0, 0.0]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let pt = [a[0] + v * ab[0], a[1] + v * ab[1], a[2] + v * ab[2]];
        return (pt, dist_sq3(p, pt), [1.0 - v, v, 0.0]);
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, dist_sq3(p, c), [0.0, 0.0, 1.0]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let pt = [a[0] + w * ac[0], a[1] + w * ac[1], a[2] + w * ac[2]];
        return (pt, dist_sq3(p, pt), [1.0 - w, 0.0, w]);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let bc = sub3(c, b);
        let pt = [b[0] + w * bc[0], b[1] + w * bc[1], b[2] + w * bc[2]];
        return (pt, dist_sq3(p, pt), [0.0, 1.0 - w, w]);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    let pt = [
        u * a[0] + v * b[0] + w * c[0],
        u * a[1] + v * b[1] + w * c[1],
        u * a[2] + v * b[2] + w * c[2],
    ];
    (pt, dist_sq3(p, pt), [u, v, w])
}

/// Closest-point projection onto bilinear `Quad4` face `[p0, p1, p2, p3]` via projected Gauss-Newton
/// + exact 4-edge fallback when clamped to boundary.
fn project_quad4(q: [f64; 3], pts: [[f64; 3]; 4]) -> ([f64; 3], f64, [f64; 4]) {
    let mut xi = 0.0_f64;
    let mut eta = 0.0_f64;

    for _ in 0..20 {
        let s = quad4_shape(xi, eta);
        let mut x = [0.0; 3];
        let mut dx_dxi = [0.0; 3];
        let mut dx_deta = [0.0; 3];
        for a in 0..4 {
            for k in 0..3 {
                x[k] += s.n[a] * pts[a][k];
                dx_dxi[k] += s.dn_dxi[a] * pts[a][k];
                dx_deta[k] += s.dn_deta[a] * pts[a][k];
            }
        }
        let r = sub3(x, q);
        let g0 = dot3(r, dx_dxi);
        let g1 = dot3(r, dx_deta);
        let h00 = dot3(dx_dxi, dx_dxi);
        let h01 = dot3(dx_dxi, dx_deta);
        let h11 = dot3(dx_deta, dx_deta);
        let det = h00 * h11 - h01 * h01;
        if det <= 1e-30 {
            break;
        }
        let dxi = -(h11 * g0 - h01 * g1) / det;
        let deta = -(-h01 * g0 + h00 * g1) / det;
        let xi_new = (xi + dxi).clamp(-1.0, 1.0);
        let eta_new = (eta + deta).clamp(-1.0, 1.0);
        if (xi_new - xi).abs() <= 1e-14 && (eta_new - eta).abs() <= 1e-14 {
            xi = xi_new;
            eta = eta_new;
            break;
        }
        xi = xi_new;
        eta = eta_new;
    }

    let s = quad4_shape(xi, eta);
    let mut best_pt = [0.0; 3];
    for a in 0..4 {
        for k in 0..3 {
            best_pt[k] += s.n[a] * pts[a][k];
        }
    }
    let mut best_d2 = dist_sq3(q, best_pt);
    let mut best_w = s.n;

    // If converged onto or near a boundary, verify exact edge projections to handle skewed edges cleanly.
    if xi.abs() > 1.0 - 1e-9 || eta.abs() > 1.0 - 1e-9 {
        let edges = [(0, 1), (1, 2), (2, 3), (3, 0)];
        for (i, j) in edges {
            let (pt, d2, t) = project_segment(q, pts[i], pts[j]);
            if d2 < best_d2 {
                best_d2 = d2;
                best_pt = pt;
                best_w = [0.0; 4];
                best_w[i] = 1.0 - t;
                best_w[j] = t;
            }
        }
    }

    (best_pt, best_d2, best_w)
}

/// Closest-point projection onto quadratic `Tri6` face using projected Gauss-Newton starting from
/// exact `Tri3` corner projection.
fn project_tri6(q: [f64; 3], pts: [[f64; 3]; 6]) -> ([f64; 3], f64, [f64; 6]) {
    let (_, _, w3) = project_tri3(q, [pts[0], pts[1], pts[2]]);
    let mut r = w3[1];
    let mut s = w3[2];

    for _ in 0..20 {
        let sh = tri6_shape(r, s);
        let mut x = [0.0; 3];
        let mut dx_dr = [0.0; 3];
        let mut dx_ds = [0.0; 3];
        for a in 0..6 {
            for k in 0..3 {
                x[k] += sh.n[a] * pts[a][k];
                dx_dr[k] += sh.dn_dr[a] * pts[a][k];
                dx_ds[k] += sh.dn_ds[a] * pts[a][k];
            }
        }
        let res = sub3(x, q);
        let g0 = dot3(res, dx_dr);
        let g1 = dot3(res, dx_ds);
        let h00 = dot3(dx_dr, dx_dr);
        let h01 = dot3(dx_dr, dx_ds);
        let h11 = dot3(dx_ds, dx_ds);
        let det = h00 * h11 - h01 * h01;
        if det <= 1e-30 {
            break;
        }
        let dr = -(h11 * g0 - h01 * g1) / det;
        let ds = -(-h01 * g0 + h00 * g1) / det;
        let (r_new, s_new) = clamp_to_reference_triangle(r + dr, s + ds);
        if (r_new - r).abs() <= 1e-14 && (s_new - s).abs() <= 1e-14 {
            r = r_new;
            s = s_new;
            break;
        }
        r = r_new;
        s = s_new;
    }

    let sh = tri6_shape(r, s);
    let mut pt = [0.0; 3];
    for a in 0..6 {
        for k in 0..3 {
            pt[k] += sh.n[a] * pts[a][k];
        }
    }
    (pt, dist_sq3(q, pt), sh.n)
}

/// Closest-point projection onto quadratic `Quad8` face via projected Gauss-Newton.
fn project_quad8(q: [f64; 3], pts: [[f64; 3]; 8]) -> ([f64; 3], f64, [f64; 8]) {
    let mut xi = 0.0_f64;
    let mut eta = 0.0_f64;
    for _ in 0..24 {
        let sh = quad8_shape(xi, eta);
        let mut x = [0.0; 3];
        let mut dx_dxi = [0.0; 3];
        let mut dx_deta = [0.0; 3];
        for a in 0..8 {
            for k in 0..3 {
                x[k] += sh.n[a] * pts[a][k];
                dx_dxi[k] += sh.dn_dxi[a] * pts[a][k];
                dx_deta[k] += sh.dn_deta[a] * pts[a][k];
            }
        }
        let res = sub3(x, q);
        let g0 = dot3(res, dx_dxi);
        let g1 = dot3(res, dx_deta);
        let h00 = dot3(dx_dxi, dx_dxi);
        let h01 = dot3(dx_dxi, dx_deta);
        let h11 = dot3(dx_deta, dx_deta);
        let det = h00 * h11 - h01 * h01;
        if det <= 1e-30 {
            break;
        }
        let dxi = -(h11 * g0 - h01 * g1) / det;
        let deta = -(-h01 * g0 + h00 * g1) / det;
        let xi_new = (xi + dxi).clamp(-1.0, 1.0);
        let eta_new = (eta + deta).clamp(-1.0, 1.0);
        if (xi_new - xi).abs() <= 1e-14 && (eta_new - eta).abs() <= 1e-14 {
            xi = xi_new;
            eta = eta_new;
            break;
        }
        xi = xi_new;
        eta = eta_new;
    }

    let sh = quad8_shape(xi, eta);
    let mut pt = [0.0; 3];
    for a in 0..8 {
        for k in 0..3 {
            pt[k] += sh.n[a] * pts[a][k];
        }
    }
    (pt, dist_sq3(q, pt), sh.n)
}

#[inline]
fn clamp_to_reference_triangle(r: f64, s: f64) -> (f64, f64) {
    if r >= 0.0 && s >= 0.0 && r + s <= 1.0 {
        return (r, s);
    }
    if r < 0.0 && s < 0.0 {
        return (0.0, 0.0);
    }
    if r < 0.0 {
        return (0.0, s.clamp(0.0, 1.0));
    }
    if s < 0.0 {
        return (r.clamp(0.0, 1.0), 0.0);
    }
    // Project orthogonally onto hypotenuse r + s = 1
    let t = 0.5 * (r - s + 1.0);
    let rc = t.clamp(0.0, 1.0);
    (rc, 1.0 - rc)
}

// ============================================================================
// Surface-to-Surface Dual Mortar `*TIE` (Wohlmuth 2000 / Puso 2004)
// ============================================================================

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Solves a small dense `n x n` linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_tiny_dense(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for k in 0..n {
        let mut piv = k;
        let mut max_v = a[k][k].abs();
        for i in (k + 1)..n {
            if a[i][k].abs() > max_v {
                max_v = a[i][k].abs();
                piv = i;
            }
        }
        if max_v <= 1e-24 {
            return None;
        }
        if piv != k {
            a.swap(k, piv);
            b.swap(k, piv);
        }
        let diag = a[k][k];
        for i in (k + 1)..n {
            let factor = a[i][k] / diag;
            a[i][k] = 0.0;
            for j in (k + 1)..n {
                a[i][j] -= factor * a[k][j];
            }
            b[i] -= factor * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut rhs = b[i];
        for j in (i + 1)..n {
            rhs -= a[i][j] * x[j];
        }
        x[i] = rhs / a[i][i];
    }
    Some(x)
}

/// Computes the exact element-local Wohlmuth dual basis matrix `A_e = diag(d_e) * M_e^{-1}`
/// such that `Φ_i(x) = Σ_k A_e[i][k] N_k(x)` satisfies BOTH:
/// - Exact partition of unity: `Σ_i Φ_i(x) ≡ 1`,
/// - Exact diagonal biorthogonality: `∫_e Φ_i N_j dΓ = δ_ij d_e[i] = δ_ij ∫_e N_i dΓ`.
fn compute_dual_basis_matrix(m_e: &[Vec<f64>], d_e: &[f64]) -> Option<Vec<Vec<f64>>> {
    let n = d_e.len();
    let mut a_e = vec![vec![0.0; n]; n];
    for i in 0..n {
        let mut rhs = vec![0.0; n];
        rhs[i] = d_e[i];
        // M_e is symmetric, so row i of diag(d_e) * M_e^{-1} solves M_e * row_i = d_e[i] * e_i
        let row = solve_tiny_dense(m_e.to_vec(), rhs)?;
        a_e[i] = row;
    }
    Some(a_e)
}

/// 2D signed area of a simple polygon.
fn polygon_area_2d(poly: &[[f64; 2]]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut s = 0.0;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        s += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * s
}

/// Ensures a 2D polygon is oriented counter-clockwise (positive signed area).
fn ensure_ccw_2d(mut poly: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    if polygon_area_2d(&poly) < 0.0 {
        poly.reverse();
    }
    poly
}

/// Sutherland-Hodgman exact 2D convex polygon clipping (`subject` clipped by CCW `clip`).
fn clip_polygon_2d(subject: &[[f64; 2]], clip_ccw: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut output = subject.to_vec();
    let m = clip_ccw.len();
    if m < 3 || output.len() < 3 {
        return Vec::new();
    }
    for i in 0..m {
        let a = clip_ccw[i];
        let b = clip_ccw[(i + 1) % m];
        let ab = [b[0] - a[0], b[1] - a[1]];
        let input = output;
        output = Vec::new();
        if input.is_empty() {
            break;
        }
        let cross_ab = |p: [f64; 2]| ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0]);
        let mut s = *input.last().unwrap();
        let mut ds = cross_ab(s);
        for &e in &input {
            let de = cross_ab(e);
            let s_in = ds >= -1e-13;
            let e_in = de >= -1e-13;
            if e_in {
                if !s_in {
                    let denom = ds - de;
                    if denom.abs() > 1e-24 {
                        let t = (ds / denom).clamp(0.0, 1.0);
                        output.push([s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])]);
                    }
                }
                output.push(e);
            } else if s_in {
                let denom = ds - de;
                if denom.abs() > 1e-24 {
                    let t = (ds / denom).clamp(0.0, 1.0);
                    output.push([s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])]);
                }
            }
            s = e;
            ds = de;
        }
    }
    output
}

/// Raw Wohlmuth dual-mortar surface matrices shared between `*TIE` and surface-to-surface Mortar contact.
#[derive(Debug, Clone)]
pub(crate) struct DualMortarRaw {
    /// Diagonal mortar area/length `D_j = ∫_{Γ_s} N_j^S dΓ` per slave node.
    pub diag_d: BTreeMap<NodeId, f64>,
    /// Sparse coupling matrix `M_{j,a} = ∫_{Γ_s ∩ Γ_m} Φ_j^S N_a^M dΓ`.
    pub mortar_m: BTreeMap<NodeId, BTreeMap<NodeId, f64>>,
    /// Area-weighted unit contact normal at each slave node pointing FROM master INTO slave (`-n_slave_outward`).
    pub contact_normals: BTreeMap<NodeId, [f64; 3]>,
    /// Maximum geometric distance encountered during overlap integration at each slave node.
    #[allow(dead_code)]
    pub max_node_dist: BTreeMap<NodeId, f64>,
    /// Spatial dimension (`2` for 2D edge mortar, `3` for 3D face mortar).
    pub spatial_dim: usize,
}

/// Computes exact raw Wohlmuth dual-mortar matrices `(D, M)` and contact normals over
/// `slave_faces` vs `master_faces` using L2 [`KdTree3D`] + Sutherland-Hodgman polygon clipping.
pub(crate) fn compute_dual_mortar_raw(
    mesh: &MeshIR,
    slave_faces: &[(ElemId, usize)],
    master_faces: &[(ElemId, usize)],
    position_tolerance: Option<f64>,
    auto_tol_fraction: f64,
) -> KernelResult<DualMortarRaw> {
    let master_prims = resolve_master_primitives(
        mesh,
        &TieMasterSurface::ElementFaces {
            faces: master_faces.to_vec(),
        },
    )?;
    if master_prims.is_empty() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "Dual-mortar interface has empty master surface",
        ));
    }

    let mut vertex_to_prims: BTreeMap<NodeId, Vec<usize>> = BTreeMap::new();
    let mut prim_centroids = Vec::with_capacity(master_prims.len());
    let mut prim_radii = Vec::with_capacity(master_prims.len());
    for (p_idx, prim) in master_prims.iter().enumerate() {
        let c = prim.centroid(mesh);
        let r = prim.bounding_radius(mesh, c);
        prim_centroids.push(c);
        prim_radii.push(r);
        for &nid in prim.nodes() {
            vertex_to_prims.entry(nid).or_default().push(p_idx);
        }
    }
    let mut tree_points: Vec<[f64; 3]> =
        Vec::with_capacity(vertex_to_prims.len() + master_prims.len());
    let mut tree_point_prims: Vec<Vec<usize>> =
        Vec::with_capacity(vertex_to_prims.len() + master_prims.len());
    for (&nid, plist) in &vertex_to_prims {
        tree_points.push(mesh.coords[nid.0]);
        tree_point_prims.push(plist.clone());
    }
    for (p_idx, &c) in prim_centroids.iter().enumerate() {
        tree_points.push(c);
        tree_point_prims.push(vec![p_idx]);
    }
    let kdtree = KdTree3D::build(&tree_points)?;
    let max_master_radius = prim_radii.iter().copied().fold(0.0_f64, f64::max);

    let slave_prims = resolve_master_primitives(
        mesh,
        &TieMasterSurface::ElementFaces {
            faces: slave_faces.to_vec(),
        },
    )?;

    let mut diag_d: BTreeMap<NodeId, f64> = BTreeMap::new();
    let mut mortar_m: BTreeMap<NodeId, BTreeMap<NodeId, f64>> = BTreeMap::new();
    let mut normal_accum: BTreeMap<NodeId, [f64; 3]> = BTreeMap::new();
    let mut max_node_dist: BTreeMap<NodeId, f64> = BTreeMap::new();
    let mut spatial_dim = 2usize;

    const GL3_PTS: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
    const GL3_WTS: [f64; 3] = [
        0.555_555_555_555_555_6,
        0.888_888_888_888_888_8,
        0.555_555_555_555_555_6,
    ];

    for sprim in &slave_prims {
        let sc = sprim.centroid(mesh);
        let sr = sprim.bounding_radius(mesh, sc);
        let tol = position_tolerance
            .unwrap_or_else(|| (auto_tol_fraction * (2.0 * sr).max(1e-12)).max(1e-6));
        let search_r = sr + max_master_radius * 2.0 + tol + 1e-12;

        let mut cand_masters: HashSet<usize> = HashSet::new();
        for (pt_idx, _) in kdtree.within_radius(sc, search_r) {
            for &mp_idx in &tree_point_prims[pt_idx] {
                cand_masters.insert(mp_idx);
            }
        }
        if cand_masters.is_empty() {
            continue;
        }

        match sprim {
            MasterPrimitive::Line2(sn) => {
                let p0 = mesh.coords[sn[0].0];
                let p1 = mesh.coords[sn[1].0];
                let edge_vec = sub3(p1, p0);
                let len = norm3(edge_vec);
                if len <= 1e-15 {
                    continue;
                }
                let t_dir = [edge_vec[0] / len, edge_vec[1] / len, edge_vec[2] / len];
                // Canonical 2D CCW edge outward normal is [dy/L, -dx/L, 0], so contact normal
                // pointing from master into slave is -n_slave = [-dy/L, dx/L, 0].
                let n_contact = [-edge_vec[1] / len, edge_vec[0] / len, 0.0];
                for &snid in sn {
                    *diag_d.entry(snid).or_insert(0.0) += 0.5 * len;
                    let na = normal_accum.entry(snid).or_insert([0.0; 3]);
                    na[0] += 0.5 * len * n_contact[0];
                    na[1] += 0.5 * len * n_contact[1];
                }

                for &mp_idx in &cand_masters {
                    let mprim = &master_prims[mp_idx];
                    let (q0, q1) = match mprim {
                        MasterPrimitive::Line2(mn) => (mesh.coords[mn[0].0], mesh.coords[mn[1].0]),
                        MasterPrimitive::Line3(mn) => (mesh.coords[mn[0].0], mesh.coords[mn[1].0]),
                        _ => continue,
                    };
                    let u0 = dot3(sub3(q0, p0), t_dir) / len;
                    let u1 = dot3(sub3(q1, p0), t_dir) / len;
                    let ua = u0.min(u1).max(0.0);
                    let ub = u0.max(u1).min(1.0);
                    if ub - ua <= 1e-13 {
                        continue;
                    }
                    let mid = 0.5 * (ua + ub);
                    let half = 0.5 * (ub - ua);
                    for (gp, &xi) in GL3_PTS.iter().enumerate() {
                        let u = mid + half * xi;
                        let x_gp = [
                            p0[0] + u * edge_vec[0],
                            p0[1] + u * edge_vec[1],
                            p0[2] + u * edge_vec[2],
                        ];
                        let (_, d2, wm) = mprim.project(mesh, x_gp);
                        let dist = d2.sqrt();
                        if dist > tol {
                            continue;
                        }
                        let w_gp = len * half * GL3_WTS[gp];
                        let phi = [2.0 - 3.0 * u, 3.0 * u - 1.0];
                        for (si, &snid) in sn.iter().enumerate() {
                            let d_entry = max_node_dist.entry(snid).or_insert(0.0);
                            *d_entry = d_entry.max(dist);
                            let row = mortar_m.entry(snid).or_default();
                            for (&mnid, &wma) in mprim.nodes().iter().zip(wm.iter()) {
                                *row.entry(mnid).or_insert(0.0) += w_gp * phi[si] * wma;
                            }
                        }
                    }
                }
            }
            MasterPrimitive::Tri3(sn) => {
                spatial_dim = 3;
                let pts = [mesh.coords[sn[0].0], mesh.coords[sn[1].0], mesh.coords[sn[2].0]];
                let v1 = sub3(pts[1], pts[0]);
                let v2 = sub3(pts[2], pts[0]);
                let n_raw = cross3(v1, v2);
                let two_area = norm3(n_raw);
                if two_area <= 1e-15 {
                    continue;
                }
                let area = 0.5 * two_area;
                // Canonical face outward normal is e3 = (v1 x v2) / |v1 x v2|;
                // contact normal pointing from master into slave is -e3.
                let e3 = [n_raw[0] / two_area, n_raw[1] / two_area, n_raw[2] / two_area];
                let n_contact = [-e3[0], -e3[1], -e3[2]];
                let l1 = norm3(v1);
                let e1 = [v1[0] / l1, v1[1] / l1, v1[2] / l1];
                let e2 = cross3(e3, e1);
                let origin = pts[0];

                let mut m_e = vec![vec![area / 12.0; 3]; 3];
                for i in 0..3 {
                    m_e[i][i] = area / 6.0;
                }
                let d_e = vec![area / 3.0; 3];
                let Some(a_e) = compute_dual_basis_matrix(&m_e, &d_e) else {
                    continue;
                };
                for i in 0..3 {
                    *diag_d.entry(sn[i]).or_insert(0.0) += d_e[i];
                    let na = normal_accum.entry(sn[i]).or_insert([0.0; 3]);
                    for k in 0..3 {
                        na[k] += d_e[i] * n_contact[k];
                    }
                }

                let proj_2d = |p: [f64; 3]| -> [f64; 2] {
                    let d = sub3(p, origin);
                    [dot3(d, e1), dot3(d, e2)]
                };
                let slave_poly = ensure_ccw_2d(pts.iter().map(|&p| proj_2d(p)).collect());

                for &mp_idx in &cand_masters {
                    let mprim = &master_prims[mp_idx];
                    let m_corners: Vec<[f64; 3]> = match mprim {
                        MasterPrimitive::Tri3(n) => n.iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Quad4(n) => n.iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Tri6(n) => n[..3].iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Quad8(n) => n[..4].iter().map(|id| mesh.coords[id.0]).collect(),
                        _ => continue,
                    };
                    let master_poly = ensure_ccw_2d(m_corners.iter().map(|&p| proj_2d(p)).collect());
                    let clipped = clip_polygon_2d(&master_poly, &slave_poly);
                    if clipped.len() < 3 || polygon_area_2d(&clipped).abs() <= 1e-14 * area {
                        continue;
                    }
                    integrate_mortar_polygon_3d(
                        mesh,
                        origin,
                        e1,
                        e2,
                        &clipped,
                        sprim,
                        sn,
                        &a_e,
                        mprim,
                        tol,
                        &mut mortar_m,
                        &mut max_node_dist,
                    );
                }
            }
            MasterPrimitive::Quad4(sn) => {
                spatial_dim = 3;
                let pts = [
                    mesh.coords[sn[0].0],
                    mesh.coords[sn[1].0],
                    mesh.coords[sn[2].0],
                    mesh.coords[sn[3].0],
                ];
                let d1 = sub3(pts[2], pts[0]);
                let d2 = sub3(pts[3], pts[1]);
                let n_raw = cross3(d1, d2);
                let n_len = norm3(n_raw);
                if n_len <= 1e-15 {
                    continue;
                }
                let e3 = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];
                let n_contact = [-e3[0], -e3[1], -e3[2]];
                let e01 = sub3(pts[1], pts[0]);
                let e01_proj = sub3(
                    e01,
                    [
                        e3[0] * dot3(e01, e3),
                        e3[1] * dot3(e01, e3),
                        e3[2] * dot3(e01, e3),
                    ],
                );
                let l1 = norm3(e01_proj);
                if l1 <= 1e-15 {
                    continue;
                }
                let e1 = [e01_proj[0] / l1, e01_proj[1] / l1, e01_proj[2] / l1];
                let e2 = cross3(e3, e1);
                let origin = pts[0];

                let mut m_e = vec![vec![0.0; 4]; 4];
                let mut d_e = vec![0.0; 4];
                let mut slave_area = 0.0;
                for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
                    let s = quad4_shape(xi, eta);
                    let mut dx_dxi = [0.0; 3];
                    let mut dx_deta = [0.0; 3];
                    for a in 0..4 {
                        for k in 0..3 {
                            dx_dxi[k] += s.dn_dxi[a] * pts[a][k];
                            dx_deta[k] += s.dn_deta[a] * pts[a][k];
                        }
                    }
                    let da = norm3(cross3(dx_dxi, dx_deta)) * QUAD4_GAUSS_WEIGHTS[gp];
                    slave_area += da;
                    for i in 0..4 {
                        d_e[i] += da * s.n[i];
                        for j in 0..4 {
                            m_e[i][j] += da * s.n[i] * s.n[j];
                        }
                    }
                }
                if slave_area <= 1e-15 {
                    continue;
                }
                let Some(a_e) = compute_dual_basis_matrix(&m_e, &d_e) else {
                    continue;
                };
                for i in 0..4 {
                    *diag_d.entry(sn[i]).or_insert(0.0) += d_e[i];
                    let na = normal_accum.entry(sn[i]).or_insert([0.0; 3]);
                    for k in 0..3 {
                        na[k] += d_e[i] * n_contact[k];
                    }
                }

                let proj_2d = |p: [f64; 3]| -> [f64; 2] {
                    let d = sub3(p, origin);
                    [dot3(d, e1), dot3(d, e2)]
                };
                let slave_poly = ensure_ccw_2d(pts.iter().map(|&p| proj_2d(p)).collect());

                for &mp_idx in &cand_masters {
                    let mprim = &master_prims[mp_idx];
                    let m_corners: Vec<[f64; 3]> = match mprim {
                        MasterPrimitive::Tri3(n) => n.iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Quad4(n) => n.iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Tri6(n) => n[..3].iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Quad8(n) => n[..4].iter().map(|id| mesh.coords[id.0]).collect(),
                        _ => continue,
                    };
                    let master_poly = ensure_ccw_2d(m_corners.iter().map(|&p| proj_2d(p)).collect());
                    let clipped = clip_polygon_2d(&master_poly, &slave_poly);
                    if clipped.len() < 3 || polygon_area_2d(&clipped).abs() <= 1e-14 * slave_area {
                        continue;
                    }
                    integrate_mortar_polygon_3d(
                        mesh,
                        origin,
                        e1,
                        e2,
                        &clipped,
                        sprim,
                        sn,
                        &a_e,
                        mprim,
                        tol,
                        &mut mortar_m,
                        &mut max_node_dist,
                    );
                }
            }
            _ => {}
        }
    }

    let mut contact_normals = BTreeMap::new();
    for (nid, n) in normal_accum {
        let len = norm3(n);
        if len > 1e-15 {
            contact_normals.insert(nid, [n[0] / len, n[1] / len, n[2] / len]);
        }
    }

    Ok(DualMortarRaw {
        diag_d,
        mortar_m,
        contact_normals,
        max_node_dist,
        spatial_dim,
    })
}

/// Computes exact Surface-to-Surface Dual-Mortar coupling weights `W_{j,a} = M_{j,a} / D_j`
/// for slave nodes belonging to `slave_faces`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn compute_dual_mortar_weights(
    mesh: &MeshIR,
    slave_faces: &[(ElemId, usize)],
    master_prims: &[MasterPrimitive],
    kdtree: &KdTree3D,
    tree_point_prims: &[Vec<usize>],
    max_master_radius: f64,
    position_tolerance: Option<f64>,
    auto_tol_fraction: f64,
    weight_eps: f64,
) -> KernelResult<BTreeMap<NodeId, (Vec<NodeId>, Vec<f64>, f64)>> {
    let slave_prims = resolve_master_primitives(
        mesh,
        &TieMasterSurface::ElementFaces {
            faces: slave_faces.to_vec(),
        },
    )?;

    // Global diagonal D_j = ∫_Γ N_j^S dΓ and sparse coupling M_{j,a} = ∫_Γ Φ_j^S N_a^M dΓ
    let mut diag_d: BTreeMap<NodeId, f64> = BTreeMap::new();
    let mut mortar_m: BTreeMap<NodeId, BTreeMap<NodeId, f64>> = BTreeMap::new();
    let mut max_node_dist: BTreeMap<NodeId, f64> = BTreeMap::new();

    // 3-point Gauss-Legendre rule on [-1, 1] for 1D edge mortar integration (exact up to deg 5)
    const GL3_PTS: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
    const GL3_WTS: [f64; 3] = [
        0.555_555_555_555_555_6,
        0.888_888_888_888_888_8,
        0.555_555_555_555_555_6,
    ];

    for sprim in &slave_prims {
        let sc = sprim.centroid(mesh);
        let sr = sprim.bounding_radius(mesh, sc);
        let tol = position_tolerance
            .unwrap_or_else(|| (auto_tol_fraction * (2.0 * sr).max(1e-12)).max(1e-6));
        let search_r = sr + max_master_radius * 2.0 + tol + 1e-12;

        let mut cand_masters: HashSet<usize> = HashSet::new();
        for (pt_idx, _) in kdtree.within_radius(sc, search_r) {
            for &mp_idx in &tree_point_prims[pt_idx] {
                cand_masters.insert(mp_idx);
            }
        }
        if cand_masters.is_empty() {
            continue;
        }

        match sprim {
            MasterPrimitive::Line2(sn) => {
                let p0 = mesh.coords[sn[0].0];
                let p1 = mesh.coords[sn[1].0];
                let edge_vec = sub3(p1, p0);
                let len = norm3(edge_vec);
                if len <= 1e-15 {
                    continue;
                }
                let t_dir = [edge_vec[0] / len, edge_vec[1] / len, edge_vec[2] / len];
                // Exact 1D lumped diagonal d_e = [L/2, L/2]
                *diag_d.entry(sn[0]).or_insert(0.0) += 0.5 * len;
                *diag_d.entry(sn[1]).or_insert(0.0) += 0.5 * len;

                for &mp_idx in &cand_masters {
                    let mprim = &master_prims[mp_idx];
                    let (q0, q1) = match mprim {
                        MasterPrimitive::Line2(mn) => (mesh.coords[mn[0].0], mesh.coords[mn[1].0]),
                        MasterPrimitive::Line3(mn) => (mesh.coords[mn[0].0], mesh.coords[mn[1].0]),
                        _ => continue,
                    };
                    let u0 = dot3(sub3(q0, p0), t_dir) / len;
                    let u1 = dot3(sub3(q1, p0), t_dir) / len;
                    let ua = u0.min(u1).max(0.0);
                    let ub = u0.max(u1).min(1.0);
                    if ub - ua <= 1e-13 {
                        continue;
                    }
                    let mid = 0.5 * (ua + ub);
                    let half = 0.5 * (ub - ua);
                    for (gp, &xi) in GL3_PTS.iter().enumerate() {
                        let u = mid + half * xi;
                        let x_gp = [
                            p0[0] + u * edge_vec[0],
                            p0[1] + u * edge_vec[1],
                            p0[2] + u * edge_vec[2],
                        ];
                        let (_, d2, wm) = mprim.project(mesh, x_gp);
                        let dist = d2.sqrt();
                        if dist > tol {
                            continue;
                        }
                        let w_gp = len * half * GL3_WTS[gp];
                        // Exact 1D Wohlmuth dual basis on [0, 1]: Φ0 = 2 - 3u, Φ1 = 3u - 1
                        let phi = [2.0 - 3.0 * u, 3.0 * u - 1.0];
                        for (si, &snid) in sn.iter().enumerate() {
                            let d_entry = max_node_dist.entry(snid).or_insert(0.0);
                            *d_entry = d_entry.max(dist);
                            let row = mortar_m.entry(snid).or_default();
                            for (&mnid, &wma) in mprim.nodes().iter().zip(wm.iter()) {
                                *row.entry(mnid).or_insert(0.0) += w_gp * phi[si] * wma;
                            }
                        }
                    }
                }
            }
            MasterPrimitive::Tri3(sn) => {
                let pts = [mesh.coords[sn[0].0], mesh.coords[sn[1].0], mesh.coords[sn[2].0]];
                let v1 = sub3(pts[1], pts[0]);
                let v2 = sub3(pts[2], pts[0]);
                let n_raw = cross3(v1, v2);
                let two_area = norm3(n_raw);
                if two_area <= 1e-15 {
                    continue;
                }
                let area = 0.5 * two_area;
                let e3 = [n_raw[0] / two_area, n_raw[1] / two_area, n_raw[2] / two_area];
                let l1 = norm3(v1);
                let e1 = [v1[0] / l1, v1[1] / l1, v1[2] / l1];
                let e2 = cross3(e3, e1);
                let origin = pts[0];

                // Exact Tri3 mass matrix M_ij = (area/12)*(1 + δ_ij) and d_i = area/3
                let mut m_e = vec![vec![area / 12.0; 3]; 3];
                for i in 0..3 {
                    m_e[i][i] = area / 6.0;
                }
                let d_e = vec![area / 3.0; 3];
                let Some(a_e) = compute_dual_basis_matrix(&m_e, &d_e) else {
                    continue;
                };
                for i in 0..3 {
                    *diag_d.entry(sn[i]).or_insert(0.0) += d_e[i];
                }

                let proj_2d = |p: [f64; 3]| -> [f64; 2] {
                    let d = sub3(p, origin);
                    [dot3(d, e1), dot3(d, e2)]
                };
                let slave_poly = ensure_ccw_2d(pts.iter().map(|&p| proj_2d(p)).collect());

                for &mp_idx in &cand_masters {
                    let mprim = &master_prims[mp_idx];
                    let m_corners: Vec<[f64; 3]> = match mprim {
                        MasterPrimitive::Tri3(n) => n.iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Quad4(n) => n.iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Tri6(n) => n[..3].iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Quad8(n) => n[..4].iter().map(|id| mesh.coords[id.0]).collect(),
                        _ => continue,
                    };
                    let master_poly = ensure_ccw_2d(m_corners.iter().map(|&p| proj_2d(p)).collect());
                    let clipped = clip_polygon_2d(&master_poly, &slave_poly);
                    if clipped.len() < 3 || polygon_area_2d(&clipped).abs() <= 1e-14 * area {
                        continue;
                    }
                    integrate_mortar_polygon_3d(
                        mesh,
                        origin,
                        e1,
                        e2,
                        &clipped,
                        sprim,
                        sn,
                        &a_e,
                        mprim,
                        tol,
                        &mut mortar_m,
                        &mut max_node_dist,
                    );
                }
            }
            MasterPrimitive::Quad4(sn) => {
                let pts = [
                    mesh.coords[sn[0].0],
                    mesh.coords[sn[1].0],
                    mesh.coords[sn[2].0],
                    mesh.coords[sn[3].0],
                ];
                let d1 = sub3(pts[2], pts[0]);
                let d2 = sub3(pts[3], pts[1]);
                let n_raw = cross3(d1, d2);
                let n_len = norm3(n_raw);
                if n_len <= 1e-15 {
                    continue;
                }
                let e3 = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];
                let e01 = sub3(pts[1], pts[0]);
                let e01_proj = sub3(e01, [e3[0] * dot3(e01, e3), e3[1] * dot3(e01, e3), e3[2] * dot3(e01, e3)]);
                let l1 = norm3(e01_proj);
                if l1 <= 1e-15 {
                    continue;
                }
                let e1 = [e01_proj[0] / l1, e01_proj[1] / l1, e01_proj[2] / l1];
                let e2 = cross3(e3, e1);
                let origin = pts[0];

                // Exact 2x2 Gauss integration of Quad4 mass matrix M_e and lumped d_e
                let mut m_e = vec![vec![0.0; 4]; 4];
                let mut d_e = vec![0.0; 4];
                let mut slave_area = 0.0;
                for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
                    let s = quad4_shape(xi, eta);
                    let mut dx_dxi = [0.0; 3];
                    let mut dx_deta = [0.0; 3];
                    for a in 0..4 {
                        for k in 0..3 {
                            dx_dxi[k] += s.dn_dxi[a] * pts[a][k];
                            dx_deta[k] += s.dn_deta[a] * pts[a][k];
                        }
                    }
                    let da = norm3(cross3(dx_dxi, dx_deta)) * QUAD4_GAUSS_WEIGHTS[gp];
                    slave_area += da;
                    for i in 0..4 {
                        d_e[i] += da * s.n[i];
                        for j in 0..4 {
                            m_e[i][j] += da * s.n[i] * s.n[j];
                        }
                    }
                }
                if slave_area <= 1e-15 {
                    continue;
                }
                let Some(a_e) = compute_dual_basis_matrix(&m_e, &d_e) else {
                    continue;
                };
                for i in 0..4 {
                    *diag_d.entry(sn[i]).or_insert(0.0) += d_e[i];
                }

                let proj_2d = |p: [f64; 3]| -> [f64; 2] {
                    let d = sub3(p, origin);
                    [dot3(d, e1), dot3(d, e2)]
                };
                let slave_poly = ensure_ccw_2d(pts.iter().map(|&p| proj_2d(p)).collect());

                for &mp_idx in &cand_masters {
                    let mprim = &master_prims[mp_idx];
                    let m_corners: Vec<[f64; 3]> = match mprim {
                        MasterPrimitive::Tri3(n) => n.iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Quad4(n) => n.iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Tri6(n) => n[..3].iter().map(|id| mesh.coords[id.0]).collect(),
                        MasterPrimitive::Quad8(n) => n[..4].iter().map(|id| mesh.coords[id.0]).collect(),
                        _ => continue,
                    };
                    let master_poly = ensure_ccw_2d(m_corners.iter().map(|&p| proj_2d(p)).collect());
                    let clipped = clip_polygon_2d(&master_poly, &slave_poly);
                    if clipped.len() < 3 || polygon_area_2d(&clipped).abs() <= 1e-14 * slave_area {
                        continue;
                    }
                    integrate_mortar_polygon_3d(
                        mesh,
                        origin,
                        e1,
                        e2,
                        &clipped,
                        sprim,
                        sn,
                        &a_e,
                        mprim,
                        tol,
                        &mut mortar_m,
                        &mut max_node_dist,
                    );
                }
            }
            _ => {
                // Quadratic slave faces fall back gracefully to KdTree3D closest-point projection.
            }
        }
    }

    // Assemble final normalized dual-mortar coupling rows W_{j,a} = M_{j,a} / D_j
    let mut out = BTreeMap::new();
    for (snid, d_val) in diag_d {
        if d_val <= 1e-15 {
            continue;
        }
        let Some(row_map) = mortar_m.get(&snid) else {
            continue;
        };
        let row_sum: f64 = row_map.values().sum();
        // Verify full overlap coverage (Σ_a M_{j,a} == D_j); overhanging boundary nodes fall back to NTS.
        if ((row_sum / d_val) - 1.0).abs() > 1e-4 {
            continue;
        }
        let mut nodes = Vec::with_capacity(row_map.len());
        let mut weights = Vec::with_capacity(row_map.len());
        let mut w_sum = 0.0;
        for (&mnid, &m_val) in row_map {
            let w = m_val / d_val;
            if w.abs() > weight_eps {
                nodes.push(mnid);
                weights.push(w);
                w_sum += w;
            }
        }
        if !nodes.is_empty() && w_sum.abs() > 1e-15 {
            for w in &mut weights {
                *w /= w_sum;
            }
            let dist = max_node_dist.get(&snid).copied().unwrap_or(0.0);
            out.insert(snid, (nodes, weights, dist));
        }
    }

    Ok(out)
}

/// Integrates `∫_poly Φ_i^S(x) N_a^M(x) dΓ` over a convex 2D overlap polygon mapped into 3D
/// using fan triangulation + 6-point Dunavant Gauss quadrature (exact up to polynomial degree 4).
#[allow(clippy::too_many_arguments)]
fn integrate_mortar_polygon_3d(
    mesh: &MeshIR,
    origin: [f64; 3],
    e1: [f64; 3],
    e2: [f64; 3],
    clipped_2d: &[[f64; 2]],
    slave_prim: &MasterPrimitive,
    slave_nodes: &[NodeId],
    dual_a_e: &[Vec<f64>],
    master_prim: &MasterPrimitive,
    tol: f64,
    mortar_m: &mut BTreeMap<NodeId, BTreeMap<NodeId, f64>>,
    max_node_dist: &mut BTreeMap<NodeId, f64>,
) {
    let n_s = slave_nodes.len();
    let v0 = clipped_2d[0];
    for k in 1..(clipped_2d.len() - 1) {
        let v1 = clipped_2d[k];
        let v2 = clipped_2d[k + 1];
        let two_a = ((v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])).abs();
        if two_a <= 1e-18 {
            continue;
        }
        // Note: TRI6_GAUSS_6PT_WEIGHTS sum to 0.5 (reference triangle area = 0.5),
        // so physical area weight = two_a * TRI6_GAUSS_6PT_WEIGHTS[gp] (sums to 0.5 * two_a = tri_area!).
        for (gp, &(r, s)) in TRI6_GAUSS_6PT_POINTS.iter().enumerate() {
            let l0 = 1.0 - r - s;
            let u = l0 * v0[0] + r * v1[0] + s * v2[0];
            let v = l0 * v0[1] + r * v1[1] + s * v2[1];
            let x_gp = [
                origin[0] + u * e1[0] + v * e2[0],
                origin[1] + u * e1[1] + v * e2[1],
                origin[2] + u * e1[2] + v * e2[2],
            ];
            let (_, d2_m, wm) = master_prim.project(mesh, x_gp);
            let dist = d2_m.sqrt();
            if dist > tol {
                continue;
            }
            let (_, _, ws) = slave_prim.project(mesh, x_gp);
            let w_gp = two_a * TRI6_GAUSS_6PT_WEIGHTS[gp];
            for i in 0..n_s {
                let mut phi_i = 0.0;
                for j in 0..n_s {
                    phi_i += dual_a_e[i][j] * ws[j];
                }
                let snid = slave_nodes[i];
                let d_entry = max_node_dist.entry(snid).or_insert(0.0);
                *d_entry = d_entry.max(dist);
                let row = mortar_m.entry(snid).or_default();
                for (&mnid, &wma) in master_prim.nodes().iter().zip(wm.iter()) {
                    *row.entry(mnid).or_insert(0.0) += w_gp * phi_i * wma;
                }
            }
        }
    }
}
