//! Node-to-Surface & Node-to-Segment Contact Mechanics (`Wave 13`).
//!
//! Supports:
//! - **Node-to-Rigid-Plane**: analytic rigid half-space $(\mathbf{x}_0, \mathbf{n})$
//! - **Deformable-to-Deformable Node-to-Segment (2D)** and **Node-to-Triangle / Node-to-Quad-Face (3D)**
//!   with 100% self-equilibrating action-reaction distribution (`+1` on slave, `-N_a(ξ)` on master nodes)
//! - **Penalty** and **Augmented-Lagrange** (Uzawa multiplier updates $\lambda_n \leftarrow \max(0, \lambda_n - \epsilon_n g_n)$)
//! - **Frictionless** ($\mu = 0$) and **Coulomb Friction** ($\mu > 0$) with elastic-plastic stick-slip
//!   tangential return mapping and exact consistent tangent (including unsymmetric slip-normal coupling).

use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use fem_ir::{
    CaseIR, CellType, ContactFormulation, ContactPairSpec, ContactSurfaceSpec, DofKind, DofLayout,
    ElemId, NodeId,
};
use rstar::{primitives::{GeomWithData, Rectangle}, RTree};
use serde::{Deserialize, Serialize};

use crate::assembly::SparseMatrixBuilder;

/// Per-slave-node contact state (persisted in `FemMaterialState.contact` across converged steps).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct ContactPointState {
    /// Augmented-Lagrange normal multiplier `λ_n >= 0` (always `0.0` for pure Penalty).
    pub lambda_n: f64,
    /// Committed tangential contact force vector on slave node (`f_{c,t,s}^{int}`, resisting slip).
    pub t_tangential: [f64; 3],
    /// Whether this slave node was in active contact (`p_n > 0`) at last evaluation.
    pub active: bool,
    /// Whether Coulomb friction was slipping (`||t_trial|| > μ p_n`) at last evaluation.
    pub slipping: bool,
    /// Normal gap `g_n` at last evaluation (`g_n < 0` indicates penetration).
    pub gap_n: f64,
    /// Normal contact force magnitude `p_n >= 0` at last evaluation.
    pub normal_force: f64,
}

/// Per-contact-pair history state.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ContactPairState {
    pub pair_index: usize,
    pub points: Vec<ContactPointState>,
}

/// Complete contact state across all `CaseIR.contact_pairs` plus committed nodal displacements
/// for incremental tangential slip `Δg_t`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ContactState {
    pub pairs: Vec<ContactPairState>,
    /// Committed full physical-space displacement vector from the start of the current increment.
    pub u_committed: Vec<f64>,
}

impl ContactState {
    /// Creates an empty initial contact state matching `case.contact_pairs` and `n_dofs`.
    pub fn initial_for_case(case: &CaseIR, n_dofs: usize) -> Self {
        let pairs = case
            .contact_pairs
            .iter()
            .enumerate()
            .map(|(pair_index, cp)| ContactPairState {
                pair_index,
                points: vec![ContactPointState::default(); cp.slave_nodes.len()],
            })
            .collect();
        Self {
            pairs,
            u_committed: if case.contact_pairs.is_empty() {
                Vec::new()
            } else {
                vec![0.0; n_dofs]
            },
        }
    }

    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Maximum penetration `max(0, -g_n)` across all contact pairs (or only AL pairs when `al_only == true`).
    pub fn max_penetration(&self, case: &CaseIR, al_only: bool) -> f64 {
        let mut max_pen = 0.0_f64;
        for (p_idx, ps) in self.pairs.iter().enumerate() {
            if let Some(spec) = case.contact_pairs.get(p_idx) {
                if al_only && spec.formulation != ContactFormulation::AugmentedLagrange {
                    continue;
                }
                for pt in &ps.points {
                    if pt.active || pt.gap_n < 0.0 {
                        max_pen = max_pen.max((-pt.gap_n).max(0.0));
                    }
                }
            }
        }
        max_pen
    }

    /// Performs one Uzawa Augmented-Lagrange multiplier update
    /// `λ_n <- max(0, λ_n - ε_n * g_n)` on `self` using gaps from `trial`, without altering
    /// `self.u_committed` or `t_tangential` (so plastic/frictional dissipation is never double-counted!).
    pub fn update_augmented_lagrange_multipliers(&mut self, case: &CaseIR, trial: &ContactState) {
        for (p_idx, spec) in case.contact_pairs.iter().enumerate() {
            if spec.formulation != ContactFormulation::AugmentedLagrange {
                continue;
            }
            if let (Some(dst_pair), Some(src_pair)) =
                (self.pairs.get_mut(p_idx), trial.pairs.get(p_idx))
            {
                for (i, (dst, src)) in dst_pair.points.iter_mut().zip(src_pair.points.iter()).enumerate() {
                    let area = spec.slave_areas.get(i).copied().unwrap_or(1.0);
                    let updated = (dst.lambda_n - spec.normal_penalty * area * src.gap_n).max(0.0);
                    dst.lambda_n = updated;
                }
            }
        }
    }
}

/// Diagnostics and rigid-contact reaction summary returned by `assemble_contact_contributions`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ContactAssemblyOutput {
    /// Fresh trial contact state (with `u_committed = u_trial` and trial `t_tangential`,
    /// preserving `lambda_n` from committed state; caller commits only on step convergence).
    pub trial_state: ContactState,
    /// `false` if any active contact point is in Coulomb slip (unsymmetric `d̂ ⊗ n` tangent).
    pub is_symmetric: bool,
    /// Number of active slave contact points (`p_n > 0`).
    pub active_count: usize,
    /// Number of active slave points in stick state (`μ > 0`, `||t_trial|| <= μ p_n`).
    pub stick_count: usize,
    /// Number of active slave points in slip state (`μ > 0`, `||t_trial|| > μ p_n`).
    pub slip_count: usize,
    /// Maximum penetration `max(0, -g_n)` across all active slave nodes.
    pub max_penetration: f64,
    /// Sum of normal contact force magnitudes `Σ p_n` across all active slave nodes.
    pub total_normal_force: f64,
    /// Sum of tangential contact force magnitudes `Σ ||t_t||` across all active slave nodes.
    pub total_tangential_force: f64,
    /// Full physical-DOF reaction vector `-f_{c,rigid}^{int}` exerted by rigid-plane obstacles
    /// onto deformable slave nodes (zero when no rigid-plane contact is active).
    pub rigid_contact_reactions: Vec<f64>,
}

/// Resolved geometric master surface ready for closest-point queries.
enum ResolvedMaster {
    RigidPlane {
        origin: [f64; 3],
        normal: [f64; 3],
    },
    Segments2D(Vec<[NodeId; 2]>),
    TriFaces3D(Vec<[NodeId; 3]>),
    QuadFaces3D(Vec<[NodeId; 4]>),
    Mixed3D {
        tris: Vec<[NodeId; 3]>,
        quads: Vec<[NodeId; 4]>,
    },
}

#[derive(Debug, PartialEq)]
struct ProjectionHit {
    gap_n: f64,
    normal: [f64; 3],
    /// Master facet nodes and their shape function values `N_a(ξ)` (empty for `RigidPlane`).
    master_nodes: Vec<(NodeId, f64)>,
}

/// Assembles all contact internal forces and consistent contact tangent matrices into
/// `f_int` and `builder`, strictly reading `committed_contact` without mutating it.
pub fn assemble_contact_contributions(
    case: &CaseIR,
    dof_layout: &DofLayout,
    u_trial: &[f64],
    committed_contact: &ContactState,
    builder: Option<&mut SparseMatrixBuilder>,
    f_int: &mut [f64],
) -> KernelResult<ContactAssemblyOutput> {
    let n_dofs = dof_layout.num_dofs();
    if case.contact_pairs.is_empty() {
        return Ok(ContactAssemblyOutput {
            trial_state: ContactState::default(),
            is_symmetric: true,
            rigid_contact_reactions: vec![0.0; n_dofs],
            ..ContactAssemblyOutput::default()
        });
    }

    let u_comm: &[f64] = if committed_contact.u_committed.len() == n_dofs {
        &committed_contact.u_committed
    } else {
        // Fallback for fresh/zero state if caller passed default empty u_committed
        &[]
    };

    let mut builder_opt = builder;
    let mut trial_pairs = Vec::with_capacity(case.contact_pairs.len());
    let mut is_symmetric = true;
    let mut active_count = 0usize;
    let mut stick_count = 0usize;
    let mut slip_count = 0usize;
    let mut max_penetration = 0.0_f64;
    let mut total_normal_force = 0.0_f64;
    let mut total_tangential_force = 0.0_f64;
    let mut rigid_contact_reactions = vec![0.0_f64; n_dofs];

    // Precompute current (deformed) coordinates for all nodes once.
    let n_nodes = case.mesh.num_nodes();
    let mut x_curr = Vec::with_capacity(n_nodes);
    for nid in 0..n_nodes {
        let base = case.mesh.coords[nid];
        let node = NodeId(nid);
        let ux = dof_layout.node_dof(node, DofKind::Tx).map(|d| u_trial[d]).unwrap_or(0.0);
        let uy = dof_layout.node_dof(node, DofKind::Ty).map(|d| u_trial[d]).unwrap_or(0.0);
        let uz = dof_layout.node_dof(node, DofKind::Tz).map(|d| u_trial[d]).unwrap_or(0.0);
        x_curr.push([base[0] + ux, base[1] + uy, base[2] + uz]);
    }

    let node_delta_u = |nid: NodeId| -> [f64; 3] {
        let get_du = |dof: DofKind| -> f64 {
            match dof_layout.node_dof(nid, dof) {
                Some(d) => {
                    let prev = u_comm.get(d).copied().unwrap_or(0.0);
                    u_trial[d] - prev
                }
                None => 0.0,
            }
        };
        [get_du(DofKind::Tx), get_du(DofKind::Ty), get_du(DofKind::Tz)]
    };

    for (pair_index, spec) in case.contact_pairs.iter().enumerate() {
        let resolved_master = resolve_master_surface(case, spec)?;
        let index = FacetIndex::build(&resolved_master, &x_curr);
        let is_rigid_master = matches!(resolved_master, ResolvedMaster::RigidPlane { .. });
        let is_2d_contact = matches!(resolved_master, ResolvedMaster::Segments2D(_))
            || (is_rigid_master && case.mesh.blocks.iter().all(|b| b.cell_type.dimension() == 2));
        let dim = if is_2d_contact { 2 } else { 3 };
        let mu = spec.friction_coeff;

        let comm_pair = committed_contact.pairs.get(pair_index);
        let mut trial_points = Vec::with_capacity(spec.slave_nodes.len());

        for (s_idx, &slave_nid) in spec.slave_nodes.iter().enumerate() {
            let area = spec.slave_areas.get(s_idx).copied().unwrap_or(1.0);
            let eps_n = spec.normal_penalty * area;
            let eps_t = spec.tangential_penalty.unwrap_or(eps_n);
            let comm_pt = comm_pair
                .and_then(|p| p.points.get(s_idx))
                .copied()
                .unwrap_or_default();
            let lambda_n = match spec.formulation {
                ContactFormulation::Penalty => 0.0,
                ContactFormulation::AugmentedLagrange => comm_pt.lambda_n,
            };

            let xs = x_curr[slave_nid.0];
            let projection = match &index {
                Some(tree) => tree.project(xs, slave_nid, &x_curr),
                None => project_slave_onto_master(xs, slave_nid, &resolved_master, &x_curr),
            };
            let Some(hit) = projection else {
                trial_points.push(ContactPointState {
                    lambda_n,
                    t_tangential: [0.0; 3],
                    active: false,
                    slipping: false,
                    gap_n: f64::INFINITY,
                    normal_force: 0.0,
                });
                continue;
            };

            let raw_p = lambda_n - eps_n * hit.gap_n;
            let closed_touching = hit.gap_n <= 1e-14;
            if raw_p <= 0.0 && !closed_touching {
                trial_points.push(ContactPointState {
                    lambda_n,
                    t_tangential: [0.0; 3],
                    active: false,
                    slipping: false,
                    gap_n: hit.gap_n,
                    normal_force: 0.0,
                });
                continue;
            }

            // Active or initially-closed touching contact: assemble normal tangent K_{c,n}
            // so bodies resting at g_n == 0 are non-singular on iteration 0!
            let p_n = raw_p.max(0.0);
            let n = hit.normal;
            if p_n > 0.0 {
                active_count += 1;
                max_penetration = max_penetration.max((-hit.gap_n).max(0.0));
                total_normal_force += p_n;
            }

            // Nodes & weights: slave (+1.0), master facet nodes (-N_a)
            let mut nodes_w: Vec<(NodeId, f64)> = Vec::with_capacity(1 + hit.master_nodes.len());
            nodes_w.push((slave_nid, 1.0));
            for &(mn, na) in &hit.master_nodes {
                nodes_w.push((mn, -na));
            }

            // 1. Normal contact force: f_{c,n,I}^{int} = -w_I * p_n * n
            for &(nid, w) in &nodes_w {
                for k in 0..dim {
                    if let Some(d) = dof_layout.node_dof(nid, dof_for_axis(k)) {
                        let contrib = -w * p_n * n[k];
                        f_int[d] += contrib;
                        if is_rigid_master && nid == slave_nid {
                            rigid_contact_reactions[d] -= contrib;
                        }
                    }
                }
            }

            // Normal consistent tangent: K_{c,n,IJ} = eps_n * w_I * w_J * (n ⊗ n)
            if let Some(ref mut b) = builder_opt {
                for &(ni, wi) in &nodes_w {
                    for &(nj, wj) in &nodes_w {
                        let scale = eps_n * wi * wj;
                        for r in 0..dim {
                            if let Some(dr) = dof_layout.node_dof(ni, dof_for_axis(r)) {
                                for c in 0..dim {
                                    if let Some(dc) = dof_layout.node_dof(nj, dof_for_axis(c)) {
                                        b.add_entry(dr, dc, scale * n[r] * n[c]);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 2. Coulomb Friction (elastic-plastic tangential return mapping)
            let mut t_final = [0.0; 3];
            let mut slipping = false;
            if mu > 0.0 {
                // Relative displacement increment Δu_rel = Δu_s - Σ N_a Δu_{m_a} = Σ w_I Δu_I
                let mut du_rel = [0.0; 3];
                for &(nid, w) in &nodes_w {
                    let du = node_delta_u(nid);
                    for k in 0..dim {
                        du_rel[k] += w * du[k];
                    }
                }
                let du_n = du_rel[0] * n[0] + du_rel[1] * n[1] + du_rel[2] * n[2];
                let mut dg_t = [0.0; 3];
                for k in 0..dim {
                    dg_t[k] = du_rel[k] - du_n * n[k];
                }

                // Project committed tangential force onto current tangent plane P_t = I - n ⊗ n
                let t_old = comm_pt.t_tangential;
                let t_old_n = t_old[0] * n[0] + t_old[1] * n[1] + t_old[2] * n[2];
                let mut t_trial = [0.0; 3];
                for k in 0..dim {
                    t_trial[k] = (t_old[k] - t_old_n * n[k]) + eps_t * dg_t[k];
                }
                let t_trial_norm =
                    (t_trial[0] * t_trial[0] + t_trial[1] * t_trial[1] + t_trial[2] * t_trial[2])
                        .sqrt();
                let dg_t_norm =
                    (dg_t[0] * dg_t[0] + dg_t[1] * dg_t[1] + dg_t[2] * dg_t[2]).sqrt();
                let t_max = mu * p_n;
                let on_committed_slip_cone = dg_t_norm <= 1e-14
                    && comm_pt.slipping
                    && t_max > 0.0
                    && (t_trial_norm - t_max).abs() <= 1e-9 * t_max;

                if (t_trial_norm <= t_max || t_trial_norm <= 1e-30) && !on_committed_slip_cone {
                    // Stick state
                    stick_count += 1;
                    t_final = t_trial;
                    total_tangential_force += t_trial_norm;

                    // Stick tangent: K_{c,t,IJ} = eps_t * w_I * w_J * (I - n ⊗ n)
                    if let Some(ref mut b) = builder_opt {
                        for &(ni, wi) in &nodes_w {
                            for &(nj, wj) in &nodes_w {
                                let scale = eps_t * wi * wj;
                                for r in 0..dim {
                                    if let Some(dr) = dof_layout.node_dof(ni, dof_for_axis(r)) {
                                        for c in 0..dim {
                                            if let Some(dc) =
                                                dof_layout.node_dof(nj, dof_for_axis(c))
                                            {
                                                let pt_rc =
                                                    (if r == c { 1.0 } else { 0.0 }) - n[r] * n[c];
                                                b.add_entry(dr, dc, scale * pt_rc);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Slip state: t_t = μ p_n d̂
                    slipping = true;
                    slip_count += 1;
                    is_symmetric = false;
                    let d_hat = [
                        t_trial[0] / t_trial_norm,
                        t_trial[1] / t_trial_norm,
                        t_trial[2] / t_trial_norm,
                    ];
                    for k in 0..dim {
                        t_final[k] = t_max * d_hat[k];
                    }
                    total_tangential_force += t_max;

                    // Exact consistent slip tangent:
                    // ∂(w_I t_t)/∂u_J = w_I w_J [ (μ p_n / ||t_trial||) * eps_t * (P_t - d̂ ⊗ d̂)
                    //                             - μ * eps_n * (d̂ ⊗ n) ]
                    let orth_coeff = (t_max / t_trial_norm) * eps_t;
                    let norm_coup = -mu * eps_n;
                    if let Some(ref mut b) = builder_opt {
                        for &(ni, wi) in &nodes_w {
                            for &(nj, wj) in &nodes_w {
                                let wij = wi * wj;
                                for r in 0..dim {
                                    if let Some(dr) = dof_layout.node_dof(ni, dof_for_axis(r)) {
                                        for c in 0..dim {
                                            if let Some(dc) =
                                                dof_layout.node_dof(nj, dof_for_axis(c))
                                            {
                                                let pt_rc =
                                                    (if r == c { 1.0 } else { 0.0 }) - n[r] * n[c];
                                                let orth_rc = pt_rc - d_hat[r] * d_hat[c];
                                                let val = wij
                                                    * (orth_coeff * orth_rc
                                                        + norm_coup * d_hat[r] * n[c]);
                                                if val != 0.0 {
                                                    b.add_entry(dr, dc, val);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Assemble tangential force f_{c,t,I}^{int} = +w_I * t_t
                for &(nid, w) in &nodes_w {
                    for k in 0..dim {
                        if let Some(d) = dof_layout.node_dof(nid, dof_for_axis(k)) {
                            let contrib = w * t_final[k];
                            f_int[d] += contrib;
                            if is_rigid_master && nid == slave_nid {
                                rigid_contact_reactions[d] -= contrib;
                            }
                        }
                    }
                }
            }

            trial_points.push(ContactPointState {
                lambda_n,
                t_tangential: t_final,
                active: true,
                slipping,
                gap_n: hit.gap_n,
                normal_force: p_n,
            });
        }

        trial_pairs.push(ContactPairState {
            pair_index,
            points: trial_points,
        });
    }

    Ok(ContactAssemblyOutput {
        trial_state: ContactState {
            pairs: trial_pairs,
            u_committed: u_trial.to_vec(),
        },
        is_symmetric,
        active_count,
        stick_count,
        slip_count,
        max_penetration,
        total_normal_force,
        total_tangential_force,
        rigid_contact_reactions,
    })
}

#[inline]
fn dof_for_axis(k: usize) -> DofKind {
    match k {
        0 => DofKind::Tx,
        1 => DofKind::Ty,
        _ => DofKind::Tz,
    }
}

fn resolve_master_surface(case: &CaseIR, spec: &ContactPairSpec) -> KernelResult<ResolvedMaster> {
    match &spec.master {
        ContactSurfaceSpec::RigidPlane { origin, normal } => {
            let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
            if !len.is_finite() || len <= 1e-15 {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidMaterialParams,
                    format!("ContactPair '{}' RigidPlane normal has zero length", spec.name),
                ));
            }
            Ok(ResolvedMaster::RigidPlane {
                origin: *origin,
                normal: [normal[0] / len, normal[1] / len, normal[2] / len],
            })
        }
        ContactSurfaceSpec::DeformableSegments2D { segments } => {
            Ok(ResolvedMaster::Segments2D(segments.clone()))
        }
        ContactSurfaceSpec::DeformableTriFaces3D { faces } => {
            Ok(ResolvedMaster::TriFaces3D(faces.clone()))
        }
        ContactSurfaceSpec::DeformableQuadFaces3D { faces } => {
            Ok(ResolvedMaster::QuadFaces3D(faces.clone()))
        }
        ContactSurfaceSpec::ElementFaces { faces } => {
            let mut segs_2d = Vec::new();
            let mut tris_3d = Vec::new();
            let mut quads_3d = Vec::new();
            for &(eid, face_idx) in faces {
                let (cell_type, conn) = find_elem_connectivity(case, eid)?;
                let canon_faces = cell_type.canonical_faces();
                let local_face = canon_faces.get(face_idx).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "ContactPair '{}' face_idx {face_idx} out of range for {:?} ({:?})",
                            spec.name, eid, cell_type
                        ),
                    )
                })?;
                match cell_type {
                    CellType::Tri3 | CellType::Quad4 => {
                        segs_2d.push([conn[local_face[0]], conn[local_face[1]]]);
                    }
                    CellType::Tri6 | CellType::Quad8 => {
                        // Canonical quadratic edges are [corner, corner, midpoint].
                        // Retain the midpoint as a force-bearing master DOF and
                        // preserve the orientation of both linear subsegments.
                        let start = conn[local_face[0]];
                        let end = conn[local_face[1]];
                        let mid = conn[local_face[2]];
                        segs_2d.push([start, mid]);
                        segs_2d.push([mid, end]);
                    }
                    CellType::Tet4 | CellType::Tet10 => {
                        tris_3d.push([
                            conn[local_face[0]],
                            conn[local_face[1]],
                            conn[local_face[2]],
                        ]);
                    }
                    CellType::Hex8 | CellType::Hex20 => {
                        quads_3d.push([
                            conn[local_face[0]],
                            conn[local_face[1]],
                            conn[local_face[2]],
                            conn[local_face[3]],
                        ]);
                    }
                    CellType::Wedge6 | CellType::Wedge15 | CellType::Pyramid5 => {
                        if local_face.len() == 3 || local_face.len() == 6 {
                            tris_3d.push([
                                conn[local_face[0]],
                                conn[local_face[1]],
                                conn[local_face[2]],
                            ]);
                        } else {
                            quads_3d.push([
                                conn[local_face[0]],
                                conn[local_face[1]],
                                conn[local_face[2]],
                                conn[local_face[3]],
                            ]);
                        }
                    }
                    CellType::Line2 => {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::UnsupportedElement,
                            format!(
                                "ContactPair '{}' cannot use 1D Line2 {:?} as master face",
                                spec.name, eid
                            ),
                        ));
                    }
                }
            }
            if !segs_2d.is_empty() && tris_3d.is_empty() && quads_3d.is_empty() {
                Ok(ResolvedMaster::Segments2D(segs_2d))
            } else if segs_2d.is_empty() && quads_3d.is_empty() {
                Ok(ResolvedMaster::TriFaces3D(tris_3d))
            } else if segs_2d.is_empty() && tris_3d.is_empty() {
                Ok(ResolvedMaster::QuadFaces3D(quads_3d))
            } else {
                Ok(ResolvedMaster::Mixed3D {
                    tris: tris_3d,
                    quads: quads_3d,
                })
            }
        }
    }
}

fn find_elem_connectivity(case: &CaseIR, eid: ElemId) -> KernelResult<(CellType, &[NodeId])> {
    for block in &case.mesh.blocks {
        if let Some(pos) = block.elem_ids.iter().position(|&id| id == eid) {
            return Ok((block.cell_type, block.nodes_of(pos)));
        }
    }
    Err(domain_error(
        DOMAIN_FEM,
        DomainErrorCode::InvalidTopology,
        format!("Contact master ElemId {:?} not found in MeshIR", eid),
    ))
}

const EDGE_TOL: f64 = 1e-4;

#[derive(Clone, Copy)]
enum Facet {
    Segment([NodeId; 2]),
    Triangle([NodeId; 3]),
    Quad([NodeId; 4]),
}

impl Facet {
    fn nodes(&self) -> &[NodeId] {
        match self {
            Self::Segment(nodes) => nodes,
            Self::Triangle(nodes) => nodes,
            Self::Quad(nodes) => nodes,
        }
    }

    fn project(&self, xs: [f64; 3], id: NodeId, x: &[[f64; 3]]) -> Option<ProjectionHit> {
        use std::slice::from_ref;
        match self {
            Self::Segment(nodes) => project_onto_segments_2d(xs, id, from_ref(nodes), x),
            Self::Triangle(nodes) => project_onto_tris_3d(xs, id, from_ref(nodes), x),
            Self::Quad(nodes) => project_onto_quads_3d(xs, id, from_ref(nodes), x),
        }
    }
}

/// Bulk-loaded hierarchy of deformed facet AABBs. Rebuild on every trial:
/// reusing bounds across a Newton update could miss a newly contacting face.
struct FacetIndex {
    tree: RTree<GeomWithData<Rectangle<[f64; 3]>, (usize, Facet)>>,
    planar: bool,
}

impl FacetIndex {
    fn build(master: &ResolvedMaster, x: &[[f64; 3]]) -> Option<Self> {
        let (segments, tris, quads): (&[_], &[_], &[_]) = match master {
            ResolvedMaster::RigidPlane { .. } => return None,
            ResolvedMaster::Segments2D(s) => (s, &[], &[]),
            ResolvedMaster::TriFaces3D(t) => (&[], t, &[]),
            ResolvedMaster::QuadFaces3D(q) => (&[], &[], q),
            ResolvedMaster::Mixed3D { tris, quads } => (&[], tris, quads),
        };
        if segments.len() + tris.len() + quads.len() < 16 {
            return None;
        }
        let planar = !segments.is_empty();
        let faces = segments.iter().copied().map(Facet::Segment)
            .chain(tris.iter().copied().map(Facet::Triangle))
            .chain(quads.iter().copied().map(Facet::Quad));
        let mut entries = Vec::with_capacity(segments.len() + tris.len() + quads.len());
        for (order, face) in faces.enumerate() {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for &nid in face.nodes() {
                for (d, &v) in x[nid.0].iter().enumerate() {
                    lo[d] = lo[d].min(v);
                    hi[d] = hi[d].max(v);
                }
            }
            if planar {
                lo[2] = 0.0;
                hi[2] = 0.0;
            }
            // Projection accepts a narrow parametric band beyond the edges.
            // Cover the extrapolation of both natural coordinates plus roundoff.
            let mut extent = 0.0_f64;
            let mut scale = 1.0_f64;
            for d in 0..3 {
                extent = extent.max(hi[d] - lo[d]);
                scale = scale.max(hi[d].abs()).max(lo[d].abs());
            }
            let pad = 4.0 * EDGE_TOL * extent + 64.0 * f64::EPSILON * scale;
            let bounds = Rectangle::from_corners(lo.map(|v| v - pad), hi.map(|v| v + pad));
            entries.push(GeomWithData::new(bounds, (order, face)));
        }
        Some(Self { tree: RTree::bulk_load(entries), planar })
    }

    fn project(&self, mut xs: [f64; 3], id: NodeId, x: &[[f64; 3]]) -> Option<ProjectionHit> {
        if self.planar {
            xs[2] = 0.0;
        }
        let mut best: Option<(f64, usize, ProjectionHit)> = None;
        for (entry, lower_sq) in self.tree.nearest_neighbor_iter_with_distance_2(&xs) {
            if best.as_ref().is_some_and(|(d, _, _)| lower_sq > d * d) {
                break;
            }
            let (order, face) = entry.data;
            let Some(hit) = face.project(xs, id, x) else { continue };
            let distance = hit.gap_n.abs();
            // Preserve the original master order on shared edges and corners.
            if best.as_ref().is_none_or(|(d, i, _)| (distance, order) < (*d, *i)) {
                best = Some((distance, order, hit));
            }
        }
        best.map(|(_, _, hit)| hit)
    }
}

fn project_slave_onto_master(
    xs: [f64; 3],
    slave_nid: NodeId,
    master: &ResolvedMaster,
    x_curr: &[[f64; 3]],
) -> Option<ProjectionHit> {
    match master {
        ResolvedMaster::RigidPlane { origin, normal } => {
            let dx = [xs[0] - origin[0], xs[1] - origin[1], xs[2] - origin[2]];
            let gap_n = dx[0] * normal[0] + dx[1] * normal[1] + dx[2] * normal[2];
            Some(ProjectionHit {
                gap_n,
                normal: *normal,
                master_nodes: Vec::new(),
            })
        }
        ResolvedMaster::Segments2D(segs) => project_onto_segments_2d(xs, slave_nid, segs, x_curr),
        ResolvedMaster::TriFaces3D(tris) => project_onto_tris_3d(xs, slave_nid, tris, x_curr),
        ResolvedMaster::QuadFaces3D(quads) => project_onto_quads_3d(xs, slave_nid, quads, x_curr),
        ResolvedMaster::Mixed3D { tris, quads } => {
            let h1 = project_onto_tris_3d(xs, slave_nid, tris, x_curr);
            let h2 = project_onto_quads_3d(xs, slave_nid, quads, x_curr);
            match (h1, h2) {
                (Some(a), Some(b)) => {
                    if a.gap_n.abs() <= b.gap_n.abs() {
                        Some(a)
                    } else {
                        Some(b)
                    }
                }
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                (None, None) => None,
            }
        }
    }
}

fn project_onto_segments_2d(
    xs: [f64; 3],
    slave_nid: NodeId,
    segs: &[[NodeId; 2]],
    x_curr: &[[f64; 3]],
) -> Option<ProjectionHit> {
    let mut best: Option<(f64, ProjectionHit)> = None;
    for &[m0, m1] in segs {
        if m0 == slave_nid || m1 == slave_nid {
            continue;
        }
        let x0 = x_curr[m0.0];
        let x1 = x_curr[m1.0];
        let ex = x1[0] - x0[0];
        let ey = x1[1] - x0[1];
        let len_sq = ex * ex + ey * ey;
        if len_sq <= 1e-30 {
            continue;
        }
        let len = len_sq.sqrt();
        let xi_raw = ((xs[0] - x0[0]) * ex + (xs[1] - x0[1]) * ey) / len_sq;
        if xi_raw < -EDGE_TOL || xi_raw > 1.0 + EDGE_TOL {
            continue;
        }
        let xi = xi_raw.clamp(0.0, 1.0);
        // Outward normal for CCW 2D boundary segment [m0 -> m1]: n = [ey, -ex] / len
        let n = [ey / len, -ex / len, 0.0];
        let xm = [x0[0] + xi * ex, x0[1] + xi * ey, 0.0];
        let gap_n = (xs[0] - xm[0]) * n[0] + (xs[1] - xm[1]) * n[1];
        let dist = gap_n.abs();
        if best.as_ref().is_none_or(|(bd, _)| dist < *bd) {
            best = Some((
                dist,
                ProjectionHit {
                    gap_n,
                    normal: n,
                    master_nodes: vec![(m0, 1.0 - xi), (m1, xi)],
                },
            ));
        }
    }
    best.map(|(_, h)| h)
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn project_onto_tris_3d(
    xs: [f64; 3],
    slave_nid: NodeId,
    tris: &[[NodeId; 3]],
    x_curr: &[[f64; 3]],
) -> Option<ProjectionHit> {
    let mut best: Option<(f64, ProjectionHit)> = None;
    for &[m0, m1, m2] in tris {
        if m0 == slave_nid || m1 == slave_nid || m2 == slave_nid {
            continue;
        }
        let x0 = x_curr[m0.0];
        let x1 = x_curr[m1.0];
        let x2 = x_curr[m2.0];
        let e1 = sub3(x1, x0);
        let e2 = sub3(x2, x0);
        let n_raw = cross3(e1, e2);
        let n_len = dot3(n_raw, n_raw).sqrt();
        if n_len <= 1e-30 {
            continue;
        }
        let n = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];
        let r = sub3(xs, x0);
        let a11 = dot3(e1, e1);
        let a12 = dot3(e1, e2);
        let a22 = dot3(e2, e2);
        let det = a11 * a22 - a12 * a12;
        if det.abs() <= 1e-30 {
            continue;
        }
        let b1 = dot3(r, e1);
        let b2 = dot3(r, e2);
        let xi1_raw = (a22 * b1 - a12 * b2) / det;
        let xi2_raw = (a11 * b2 - a12 * b1) / det;
        if xi1_raw < -EDGE_TOL || xi2_raw < -EDGE_TOL || (xi1_raw + xi2_raw) > 1.0 + EDGE_TOL {
            continue;
        }
        let mut xi1 = xi1_raw.max(0.0);
        let mut xi2 = xi2_raw.max(0.0);
        let sum = xi1 + xi2;
        if sum > 1.0 {
            xi1 /= sum;
            xi2 /= sum;
        }
        let xi0 = 1.0 - xi1 - xi2;
        let xm = [
            xi0 * x0[0] + xi1 * x1[0] + xi2 * x2[0],
            xi0 * x0[1] + xi1 * x1[1] + xi2 * x2[1],
            xi0 * x0[2] + xi1 * x1[2] + xi2 * x2[2],
        ];
        let gap_n = dot3(sub3(xs, xm), n);
        let dist = gap_n.abs();
        if best.as_ref().is_none_or(|(bd, _)| dist < *bd) {
            best = Some((
                dist,
                ProjectionHit {
                    gap_n,
                    normal: n,
                    master_nodes: vec![(m0, xi0), (m1, xi1), (m2, xi2)],
                },
            ));
        }
    }
    best.map(|(_, h)| h)
}

fn project_onto_quads_3d(
    xs: [f64; 3],
    slave_nid: NodeId,
    quads: &[[NodeId; 4]],
    x_curr: &[[f64; 3]],
) -> Option<ProjectionHit> {
    const XI_A: [f64; 4] = [-1.0, 1.0, 1.0, -1.0];
    const ETA_A: [f64; 4] = [-1.0, -1.0, 1.0, 1.0];

    let mut best: Option<(f64, ProjectionHit)> = None;
    for &[m0, m1, m2, m3] in quads {
        if m0 == slave_nid || m1 == slave_nid || m2 == slave_nid || m3 == slave_nid {
            continue;
        }
        let nodes = [m0, m1, m2, m3];
        let xq = [x_curr[m0.0], x_curr[m1.0], x_curr[m2.0], x_curr[m3.0]];

        // Local Newton closest-point projection onto bilinear quad surface x_m(xi, eta)
        let mut xi = 0.0_f64;
        let mut eta = 0.0_f64;
        for _ in 0..12 {
            let mut xm = [0.0; 3];
            let mut dxi = [0.0; 3];
            let mut deta = [0.0; 3];
            let mut dxi_deta = [0.0; 3];
            for a in 0..4 {
                let n_a = 0.25 * (1.0 + XI_A[a] * xi) * (1.0 + ETA_A[a] * eta);
                let dn_dxi = 0.25 * XI_A[a] * (1.0 + ETA_A[a] * eta);
                let dn_deta = 0.25 * ETA_A[a] * (1.0 + XI_A[a] * xi);
                let d2 = 0.25 * XI_A[a] * ETA_A[a];
                for k in 0..3 {
                    xm[k] += n_a * xq[a][k];
                    dxi[k] += dn_dxi * xq[a][k];
                    deta[k] += dn_deta * xq[a][k];
                    dxi_deta[k] += d2 * xq[a][k];
                }
            }
            let r = sub3(xs, xm);
            let f1 = dot3(r, dxi);
            let f2 = dot3(r, deta);
            if f1.abs() <= 1e-13 && f2.abs() <= 1e-13 {
                break;
            }
            let j11 = dot3(dxi, dxi);
            let j22 = dot3(deta, deta);
            let j12 = dot3(dxi, deta) - dot3(r, dxi_deta);
            let det = j11 * j22 - j12 * j12;
            if det.abs() <= 1e-30 {
                break;
            }
            let step_xi = (j22 * f1 - j12 * f2) / det;
            let step_eta = (j11 * f2 - j12 * f1) / det;
            xi += step_xi;
            eta += step_eta;
            if step_xi.abs() <= 1e-13 && step_eta.abs() <= 1e-13 {
                break;
            }
        }

        if xi < -1.0 - EDGE_TOL || xi > 1.0 + EDGE_TOL || eta < -1.0 - EDGE_TOL || eta > 1.0 + EDGE_TOL
        {
            continue;
        }
        let xi_c = xi.clamp(-1.0, 1.0);
        let eta_c = eta.clamp(-1.0, 1.0);
        let mut xm = [0.0; 3];
        let mut dxi = [0.0; 3];
        let mut deta = [0.0; 3];
        let mut shapes = [0.0; 4];
        for a in 0..4 {
            let n_a = 0.25 * (1.0 + XI_A[a] * xi_c) * (1.0 + ETA_A[a] * eta_c);
            let dn_dxi = 0.25 * XI_A[a] * (1.0 + ETA_A[a] * eta_c);
            let dn_deta = 0.25 * ETA_A[a] * (1.0 + XI_A[a] * xi_c);
            shapes[a] = n_a;
            for k in 0..3 {
                xm[k] += n_a * xq[a][k];
                dxi[k] += dn_dxi * xq[a][k];
                deta[k] += dn_deta * xq[a][k];
            }
        }
        let n_raw = cross3(dxi, deta);
        let n_len = dot3(n_raw, n_raw).sqrt();
        if n_len <= 1e-30 {
            continue;
        }
        let n = [n_raw[0] / n_len, n_raw[1] / n_len, n_raw[2] / n_len];
        let gap_n = dot3(sub3(xs, xm), n);
        let dist = gap_n.abs();
        if best.as_ref().is_none_or(|(bd, _)| dist < *bd) {
            best = Some((
                dist,
                ProjectionHit {
                    gap_n,
                    normal: n,
                    master_nodes: (0..4).map(|a| (nodes[a], shapes[a])).collect(),
                },
            ));
        }
    }
    best.map(|(_, h)| h)
}

#[cfg(test)]
mod index_tests {
    use super::*;

    #[test]
    fn indexed_projection_matches_scan_under_deformation_and_edge_ties() {
        let mut x = Vec::new();
        let mut quads = Vec::new();
        let mut tris = Vec::new();
        let mut segments = Vec::new();
        for i in 0..64 {
            let n = x.len();
            let l = i as f64;
            x.extend_from_slice(&[
                [l, 0.0, 0.0],
                [l + 1.0, 0.0, 0.0],
                [l + 1.0, 1.0, 0.0],
                [l, 1.0, 0.0],
            ]);
            let nodes = [NodeId(n), NodeId(n + 1), NodeId(n + 2), NodeId(n + 3)];
            quads.push(nodes);
            tris.push([nodes[0], nodes[1], nodes[2]]);
            segments.push([nodes[0], nodes[1]]);
        }
        let masters = [
            ResolvedMaster::Segments2D(segments),
            ResolvedMaster::TriFaces3D(tris.clone()),
            ResolvedMaster::QuadFaces3D(quads.clone()),
            ResolvedMaster::Mixed3D { tris, quads },
        ];
        for pass in 0..2 {
            if pass == 1 {
                for (i, value) in x.iter_mut().enumerate() {
                    value[2] = 0.01 * (i as f64).sin();
                }
            }
            for master in &masters {
                let index = FacetIndex::build(master, &x).unwrap();
                for (id, query) in [
                    (NodeId(999), [4.0, 0.0, 0.0]),
                    (NodeId(999), [-0.00003, 0.5, 0.0]),
                    (NodeId(999), [31.72, 0.27, -0.001]),
                    (NodeId(999), [61.0, 0.2, 1.5]),
                    (NodeId(999), [82.0, 0.5, 0.0]),
                    (NodeId(0), [0.25, 0.02, 0.1]),
                ] {
                    assert_eq!(
                        index.project(query, id, &x),
                        project_slave_onto_master(query, id, master, &x)
                    );
                }
            }
        }
    }
}
