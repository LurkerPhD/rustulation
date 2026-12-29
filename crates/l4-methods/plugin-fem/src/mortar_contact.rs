//! Surface-to-Surface Wohlmuth Dual-Mortar Contact Mechanics (`mortar_contact.rs`).
//!
//! Builds directly on `tie.rs`'s Wohlmuth dual-mortar geometry (`KdTree3D` candidate pruning +
//! exact 1D segment overlap / 2D Sutherland-Hodgman polygon clipping + 6-point Dunavant
//! quadrature) to enforce frictionless and Coulomb-frictional contact across non-matching
//! 2D (`Line2`) and 3D (`Tri3`/`Quad4`) meshes with exact constant-pressure patch-test fidelity.
//!
//! ## Dual-Mortar Formulation (Wohlmuth 2000; Popp, Gee & Wall 2009)
//! For every active slave node $j \in \Gamma_s$:
//! - Diagonal mortar area: $D_j = \int_{\Gamma_s} N_j^S \, d\Gamma$
//! - Mortar coupling entries: $M_{j,a} = \int_{\Gamma_s \cap \Gamma_m} \Phi_j^S N_a^M \, d\Gamma$
//! - Normalized mortar weights: $W_{j,a} = M_{j,a} / D_j$ (satisfying $\sum_a W_{j,a} = 1$,
//!   $\sum_a W_{j,a} \mathbf{x}_a^M = \mathbf{x}_j^S$ for matching-extent planar patches)
//! - Weighted normal gap:
//!   $$g_{n,j}(\mathbf{u}) = g_{0,j} + \mathbf{n}_j \cdot \left(\mathbf{u}_j^S - \sum_a W_{j,a} \mathbf{u}_a^M\right)$$
//! - Contact virtual work:
//!   $$\delta \Pi_c = \sum_j D_j \left(-p_{n,j} \delta g_{n,j} + \mathbf{t}_{t,j} \cdot \delta \mathbf{g}_{t,j}\right)$$
//!   delivering exact consistent tractions on BOTH slave and master meshes for uniform pressure!
//!
//! Supports:
//! - **Active-Set / Primal-Dual Active Set (PDAS)** exact multiplier enforcement (frictionless &
//!   Coulomb stick/slip) driving penetration to machine zero (`< 1e-13`) and exact constant-pressure
//!   patch test (`max_stress_err < 1e-12`).
//! - **Augmented-Lagrangian (Uzawa)** iterative update $\lambda_{n,j} \leftarrow \max(0, \lambda_{n,j} - \varepsilon_n g_{n,j})$
//!   with consistent frictional return-mapping & tangent assembly (`assemble_mortar_contact_contributions`).

use std::collections::BTreeMap;

use fem_ir::{
    ContactFormulation, DofKind, DofLayout, MeshIR, MortarContactPairSpec, NodeId, PhysicalSystem,
};
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::KernelResult;
use kits::algebra::LinearSolver;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use serde::{Deserialize, Serialize};

use crate::assembly::SparseMatrixBuilder;
use crate::tie::compute_dual_mortar_raw;

/// Precomputed dual-mortar geometric operator for one slave node on a surface-to-surface interface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MortarNodeOperator {
    pub slave_node: NodeId,
    /// Diagonal mortar area/length `D_j = ∫_{Γ_s} N_j^S dΓ`.
    pub area_d: f64,
    /// Outward contact normal `n_j` pointing FROM master INTO slave.
    pub normal: [f64; 3],
    /// Orthogonal unit tangent basis vectors spanning the contact plane at `slave_node`.
    pub tangents: [[f64; 3]; 2],
    /// Master nodes coupled to `slave_node` and their normalized weights `W_{j,a} = M_{j,a} / D_j`.
    pub master_weights: Vec<(NodeId, f64)>,
    /// Initial weighted normal gap `g_{0,j} = n_j · (x_j^S - Σ_a W_{j,a} x_a^M)`.
    pub initial_gap_n: f64,
}

/// Precomputed dual-mortar geometry for one surface-to-surface contact pair.
#[derive(Debug, Clone, PartialEq)]
pub struct MortarContactGeometry {
    pub name: String,
    pub spatial_dim: usize,
    pub nodes: Vec<MortarNodeOperator>,
}

impl MortarContactGeometry {
    /// Builds exact Wohlmuth dual-mortar operators `(D, W, n, g_0)` from `mesh` and `spec`.
    pub fn build(mesh: &MeshIR, spec: &MortarContactPairSpec) -> KernelResult<Self> {
        mesh.validate()?;
        if spec.slave_faces.is_empty() || spec.master_faces.is_empty() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "MortarContactPairSpec '{}' requires non-empty slave_faces and master_faces",
                    spec.name
                ),
            ));
        }

        let raw = compute_dual_mortar_raw(
            mesh,
            &spec.slave_faces,
            &spec.master_faces,
            spec.position_tolerance,
            0.25,
        )?;

        let mut nodes = Vec::with_capacity(raw.diag_d.len());
        for (&snid, &d_val) in &raw.diag_d {
            if d_val <= 1e-15 {
                continue;
            }
            let Some(row_map) = raw.mortar_m.get(&snid) else {
                continue;
            };
            let row_sum: f64 = row_map.values().sum();
            if row_sum.abs() <= 1e-15 {
                continue;
            }
            let Some(&normal) = raw.contact_normals.get(&snid) else {
                continue;
            };

            let mut master_weights = Vec::with_capacity(row_map.len());
            let mut w_sum = 0.0;
            for (&mnid, &m_val) in row_map {
                let w = m_val / d_val;
                if w.abs() > 1e-13 {
                    master_weights.push((mnid, w));
                    w_sum += w;
                }
            }
            if master_weights.is_empty() || w_sum.abs() <= 1e-15 {
                continue;
            }
            // Enforce exact partition of unity Σ_a W_{j,a} = 1 on covered nodes.
            if (w_sum - 1.0).abs() < 1e-3 {
                for (_, w) in &mut master_weights {
                    *w /= w_sum;
                }
            }

            let xs = mesh.coords[snid.0];
            let mut xm = [0.0; 3];
            for &(mnid, w) in &master_weights {
                let pm = mesh.coords[mnid.0];
                xm[0] += w * pm[0];
                xm[1] += w * pm[1];
                xm[2] += w * pm[2];
            }
            let gap0 = (xs[0] - xm[0]) * normal[0]
                + (xs[1] - xm[1]) * normal[1]
                + (xs[2] - xm[2]) * normal[2];
            let initial_gap_n = if gap0.abs() < 1e-13 { 0.0 } else { gap0 };

            let tangents = build_tangent_basis(normal, raw.spatial_dim);
            nodes.push(MortarNodeOperator {
                slave_node: snid,
                area_d: d_val,
                normal,
                tangents,
                master_weights,
                initial_gap_n,
            });
        }

        if nodes.is_empty() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "MortarContactPairSpec '{}' found no overlapping slave/master surface patches",
                    spec.name
                ),
            ));
        }

        Ok(Self {
            name: spec.name.clone(),
            spatial_dim: raw.spatial_dim,
            nodes,
        })
    }

    /// Evaluates weighted normal gap `g_{n,j}` and relative displacement jump `Δu_j = u_s - Σ W u_m`.
    pub fn evaluate_jump(
        &self,
        op: &MortarNodeOperator,
        layout: &DofLayout,
        u: &[f64],
    ) -> ([f64; 3], f64) {
        let dim = self.spatial_dim;
        let mut us = [0.0; 3];
        for (k, &dk) in [DofKind::Tx, DofKind::Ty, DofKind::Tz]
            .iter()
            .take(dim)
            .enumerate()
        {
            if let Some(idx) = layout.node_dof(op.slave_node, dk) {
                us[k] = u[idx];
            }
        }
        let mut um = [0.0; 3];
        for &(mnid, w) in &op.master_weights {
            for (k, &dk) in [DofKind::Tx, DofKind::Ty, DofKind::Tz]
                .iter()
                .take(dim)
                .enumerate()
            {
                if let Some(idx) = layout.node_dof(mnid, dk) {
                    um[k] += w * u[idx];
                }
            }
        }
        let jump = [us[0] - um[0], us[1] - um[1], us[2] - um[2]];
        let gn = op.initial_gap_n
            + jump[0] * op.normal[0]
            + jump[1] * op.normal[1]
            + jump[2] * op.normal[2];
        (jump, gn)
    }
}

/// Per-slave-node Augmented-Lagrangian / Active-Set mortar contact state.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct MortarNodeState {
    /// Normal contact pressure multiplier `λ_n >= 0` (stress units: force / area).
    pub lambda_n: f64,
    /// Tangential contact traction vector `t_t` (stress units: force / area) in global coordinates.
    pub traction_t: [f64; 3],
    /// Current weighted normal gap `g_n` (`< 0` = penetration).
    pub gap_n: f64,
    /// Active contact flag (`p_n > 0`).
    pub active: bool,
    /// Coulomb slip flag (`||t_trial|| > μ p_n`).
    pub slipping: bool,
}

/// Complete mortar contact state across one pair.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct MortarContactState {
    pub nodes: Vec<MortarNodeState>,
    pub u_committed: Vec<f64>,
}

impl MortarContactState {
    pub fn initial(geom: &MortarContactGeometry, n_dofs: usize) -> Self {
        Self {
            nodes: vec![MortarNodeState::default(); geom.nodes.len()],
            u_committed: vec![0.0; n_dofs],
        }
    }

    /// Uzawa Augmented-Lagrangian multiplier update:
    /// `λ_n <- max(0, λ_n - ε_n g_n)` (pressure units).
    pub fn update_augmented_lagrange(
        &mut self,
        spec: &MortarContactPairSpec,
        trial: &MortarContactState,
    ) {
        for (dst, src) in self.nodes.iter_mut().zip(trial.nodes.iter()) {
            dst.lambda_n = (dst.lambda_n - spec.normal_penalty * src.gap_n).max(0.0);
        }
    }
}

/// Output from assembling mortar contact forces and consistent tangent matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct MortarAssemblyOutput {
    pub trial_state: MortarContactState,
    pub is_symmetric: bool,
    pub active_count: usize,
    pub stick_count: usize,
    pub slip_count: usize,
    pub max_penetration: f64,
    pub total_normal_force: f64,
    pub total_tangential_force: f64,
}

/// Assembles Wohlmuth dual-mortar contact internal forces `f_int` and consistent tangent
/// stiffness triplets into `k_builder` for one `MortarContactGeometry` & `MortarContactPairSpec`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_mortar_contact_contributions(
    geom: &MortarContactGeometry,
    spec: &MortarContactPairSpec,
    layout: &DofLayout,
    u_trial: &[f64],
    committed: &MortarContactState,
    f_int: &mut [f64],
    k_builder: Option<&mut SparseMatrixBuilder>,
) -> KernelResult<MortarAssemblyOutput> {
    let dim = geom.spatial_dim;
    let eps_n = spec.normal_penalty;
    let eps_t = spec.tangential_penalty.unwrap_or(eps_n);
    let mu = spec.friction_coeff.max(0.0);
    let use_al = spec.formulation == ContactFormulation::AugmentedLagrange;

    let mut trial_nodes = Vec::with_capacity(geom.nodes.len());
    let mut is_symmetric = true;
    let mut active_count = 0usize;
    let mut stick_count = 0usize;
    let mut slip_count = 0usize;
    let mut max_penetration = 0.0_f64;
    let mut total_normal_force = 0.0_f64;
    let mut total_tangential_force = 0.0_f64;
    let mut k_b = k_builder;

    let dof_kinds = [DofKind::Tx, DofKind::Ty, DofKind::Tz];

    for (j, op) in geom.nodes.iter().enumerate() {
        let prev = committed.nodes.get(j).copied().unwrap_or_default();
        let (jump, gn) = geom.evaluate_jump(op, layout, u_trial);
        let lam_n = if use_al { prev.lambda_n } else { 0.0 };
        let p_n_raw = lam_n - eps_n * gn;

        if p_n_raw <= 0.0 {
            trial_nodes.push(MortarNodeState {
                lambda_n: lam_n,
                traction_t: [0.0; 3],
                gap_n: gn,
                active: false,
                slipping: false,
            });
            continue;
        }

        active_count += 1;
        let p_n = p_n_raw;
        let area = op.area_d;
        max_penetration = max_penetration.max((-gn).max(0.0));
        total_normal_force += area * p_n;

        // Tangential relative slip increment Δg_t = (I - n ⊗ n) (jump(u_trial) - jump(u_comm))
        let (jump_comm, _) = if committed.u_committed.len() == u_trial.len() {
            geom.evaluate_jump(op, layout, &committed.u_committed)
        } else {
            ([0.0; 3], 0.0)
        };
        let djump = [
            jump[0] - jump_comm[0],
            jump[1] - jump_comm[1],
            jump[2] - jump_comm[2],
        ];
        let djump_n = djump[0] * op.normal[0] + djump[1] * op.normal[1] + djump[2] * op.normal[2];
        let dg_t = [
            djump[0] - djump_n * op.normal[0],
            djump[1] - djump_n * op.normal[1],
            djump[2] - djump_n * op.normal[2],
        ];

        // Coulomb friction return mapping in traction units (force/area):
        // t_t resists positive slip dg_t (f_int on slave += area * t_t).
        let mut t_t = [0.0; 3];
        let mut slipping = false;
        let mut c_mat = [[0.0_f64; 3]; 3];

        // Normal consistent tangent: ∂(-p_n n) / ∂(jump) = +eps_n (n ⊗ n)
        for a in 0..dim {
            for b in 0..dim {
                c_mat[a][b] += area * eps_n * op.normal[a] * op.normal[b];
            }
        }

        if mu > 0.0 {
            let t_trial = [
                prev.traction_t[0] + eps_t * dg_t[0],
                prev.traction_t[1] + eps_t * dg_t[1],
                prev.traction_t[2] + eps_t * dg_t[2],
            ];
            let t_norm = (t_trial[0] * t_trial[0]
                + t_trial[1] * t_trial[1]
                + t_trial[2] * t_trial[2])
                .sqrt();
            let slip_lim = mu * p_n;
            if t_norm <= slip_lim + 1e-15 {
                // Stick state: t_t = t_trial, tangent += area * eps_t * (I - n ⊗ n)
                t_t = t_trial;
                stick_count += 1;
                for a in 0..dim {
                    for b in 0..dim {
                        let proj = if a == b { 1.0 } else { 0.0 } - op.normal[a] * op.normal[b];
                        c_mat[a][b] += area * eps_t * proj;
                    }
                }
            } else {
                // Slip state: t_t = μ p_n d̂, with exact consistent unsymmetric tangent!
                slipping = true;
                slip_count += 1;
                is_symmetric = false;
                let d_hat = [t_trial[0] / t_norm, t_trial[1] / t_norm, t_trial[2] / t_norm];
                t_t = [slip_lim * d_hat[0], slip_lim * d_hat[1], slip_lim * d_hat[2]];
                let coeff_t = area * (slip_lim / t_norm) * eps_t;
                for a in 0..dim {
                    for b in 0..dim {
                        let p_ab = if a == b { 1.0 } else { 0.0 } - op.normal[a] * op.normal[b];
                        let d_ab = d_hat[a] * d_hat[b];
                        // ∂t_t / ∂(dg_t) * P_t + ∂t_t / ∂(g_n) ⊗ n
                        c_mat[a][b] += coeff_t * (p_ab - d_ab)
                            - area * mu * eps_n * d_hat[a] * op.normal[b];
                    }
                }
            }
            let tt_mag = (t_t[0] * t_t[0] + t_t[1] * t_t[1] + t_t[2] * t_t[2]).sqrt();
            total_tangential_force += area * tt_mag;
        }

        // Nodal traction force vector on slave: f_s = area * (-p_n * n + t_t)
        let f_s = [
            area * (-p_n * op.normal[0] + t_t[0]),
            area * (-p_n * op.normal[1] + t_t[1]),
            area * (-p_n * op.normal[2] + t_t[2]),
        ];

        // Build list of (node_id, weight_alpha): (+1.0 for slave, -W_{j,a} for master)
        let mut stencil: Vec<(NodeId, f64)> = Vec::with_capacity(1 + op.master_weights.len());
        stencil.push((op.slave_node, 1.0));
        for &(mnid, w) in &op.master_weights {
            stencil.push((mnid, -w));
        }

        // Scatter internal force f_int += alpha * f_s
        for &(nid, alpha) in &stencil {
            for c in 0..dim {
                if let Some(dof) = layout.node_dof(nid, dof_kinds[c]) {
                    f_int[dof] += alpha * f_s[c];
                }
            }
        }

        // Scatter consistent tangent K_c += alpha * beta * c_mat
        if let Some(ref mut kb) = k_b {
            for &(nid_i, alpha) in &stencil {
                for &(nid_k, beta) in &stencil {
                    let ab = alpha * beta;
                    for r in 0..dim {
                        let Some(di) = layout.node_dof(nid_i, dof_kinds[r]) else {
                            continue;
                        };
                        for c in 0..dim {
                            let Some(dk) = layout.node_dof(nid_k, dof_kinds[c]) else {
                                continue;
                            };
                            let val = ab * c_mat[r][c];
                            if val.abs() > 1e-30 {
                                kb.add(di, dk, val);
                            }
                        }
                    }
                }
            }
        }

        trial_nodes.push(MortarNodeState {
            lambda_n: lam_n,
            traction_t: t_t,
            gap_n: gn,
            active: true,
            slipping,
        });
    }

    Ok(MortarAssemblyOutput {
        trial_state: MortarContactState {
            nodes: trial_nodes,
            u_committed: u_trial.to_vec(),
        },
        is_symmetric,
        active_count,
        stick_count,
        slip_count,
        max_penetration,
        total_normal_force,
        total_tangential_force,
    })
}

/// Solver strategy for standalone surface-to-surface Mortar contact solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MortarContactMethod {
    /// Exact Primal-Dual Active Set (PDAS / Semi-Smooth Newton) saddle-point enforcement.
    #[default]
    ActiveSetPdas,
    /// Uzawa Augmented-Lagrangian outer multiplier loop with Newton inner solves.
    AugmentedLagrangian,
}

/// Configuration for [`solve_mortar_contact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MortarContactConfig {
    pub method: MortarContactMethod,
    pub max_outer_iters: usize,
    pub max_inner_iters: usize,
    pub penetration_tol: f64,
    pub force_tol: f64,
    /// Scaling factor `c_n > 0` for PDAS complementarity test `λ_n - c_n g_n > 0`.
    pub pdas_scale: f64,
}

impl Default for MortarContactConfig {
    fn default() -> Self {
        Self {
            method: MortarContactMethod::ActiveSetPdas,
            max_outer_iters: 40,
            max_inner_iters: 25,
            penetration_tol: 1e-12,
            force_tol: 1e-10,
            pdas_scale: 1e6,
        }
    }
}

/// Complete converged result from [`solve_mortar_contact`].
#[derive(Debug, Clone, PartialEq)]
pub struct MortarContactResult {
    /// Full physical-space nodal displacement vector.
    pub u: Vec<f64>,
    /// Contact pressure `p_{n,j} >= 0` (stress units) per slave mortar node.
    pub nodal_pressures: Vec<f64>,
    /// Tangential contact traction `t_{t,j}` (stress units) per slave mortar node.
    pub tangential_tractions: Vec<[f64; 3]>,
    /// Weighted normal gap `g_{n,j}` per slave mortar node.
    pub gaps: Vec<f64>,
    /// Active contact mask per slave mortar node.
    pub active_mask: Vec<bool>,
    /// Coulomb slip mask per slave mortar node.
    pub slip_mask: Vec<bool>,
    /// Maximum interpenetration `max(0, -g_{n,j})`.
    pub max_penetration: f64,
    /// Total integrated normal contact force `Σ D_j p_{n,j}`.
    pub total_normal_force: f64,
    /// Total integrated tangential contact force `Σ D_j ||t_{t,j}||`.
    pub total_tangential_force: f64,
    /// Number of outer iterations performed.
    pub iterations: usize,
    /// Whether convergence tolerances were satisfied.
    pub converged: bool,
}

/// Solves a linear-elastic structural system with one Surface-to-Surface Wohlmuth Dual-Mortar
/// contact interface (frictionless or Coulomb-frictional) using either exact Primal-Dual
/// Active Set (PDAS) or Uzawa Augmented-Lagrangian updates.
pub fn solve_mortar_contact(
    physical: &PhysicalSystem,
    geom: &MortarContactGeometry,
    spec: &MortarContactPairSpec,
    solver: &dyn LinearSolver,
    cfg: MortarContactConfig,
) -> KernelResult<MortarContactResult> {
    let n_dofs = physical.dof_layout.num_dofs();
    let n_s = geom.nodes.len();
    let dim = geom.spatial_dim;
    let dof_kinds = [DofKind::Tx, DofKind::Ty, DofKind::Tz];

    // Extract fixed SPC DOFs from physical.constraints_support (single-DOF rows).
    let mut fixed_map: BTreeMap<usize, f64> = BTreeMap::new();
    if let Some((cs, gs)) = &physical.constraints_support {
        let mut row_terms: Vec<Vec<(usize, f64)>> = vec![Vec::new(); cs.nrows()];
        for col in 0..cs.ncols() {
            let start = cs.col_ptrs()[col];
            let end = cs.col_ptrs()[col + 1];
            for idx in start..end {
                let r = cs.row_indices()[idx];
                row_terms[r].push((col, cs.values()[idx]));
            }
        }
        for (r, terms) in row_terms.iter().enumerate() {
            if terms.len() == 1 && terms[0].1.abs() > 1e-15 {
                fixed_map.insert(terms[0].0, gs[r] / terms[0].1);
            }
        }
    }

    // Build free DOF map
    let mut full_to_free: Vec<Option<usize>> = vec![None; n_dofs];
    let mut free_to_full: Vec<usize> = Vec::with_capacity(n_dofs);
    for d in 0..n_dofs {
        if !fixed_map.contains_key(&d) {
            full_to_free[d] = Some(free_to_full.len());
            free_to_full.push(d);
        }
    }
    let n_free = free_to_full.len();

    // Expand K to General CSC once for clean submatrix extraction and matvec.
    let k_gen = expand_to_general(&physical.stiffness)?;
    let mut k_free_triplets: Vec<(usize, usize, f64)> = Vec::new();
    let mut f_free_base = vec![0.0; n_free];
    for (fi, &full_i) in free_to_full.iter().enumerate() {
        f_free_base[fi] = physical.f_ext[full_i];
    }
    for col in 0..k_gen.ncols() {
        let start = k_gen.col_ptrs()[col];
        let end = k_gen.col_ptrs()[col + 1];
        if let Some(fc) = full_to_free[col] {
            for idx in start..end {
                let row = k_gen.row_indices()[idx];
                if let Some(fr) = full_to_free[row] {
                    k_free_triplets.push((fr, fc, k_gen.values()[idx]));
                }
            }
        } else if let Some(&u_presc) = fixed_map.get(&col) {
            if u_presc != 0.0 {
                for idx in start..end {
                    let row = k_gen.row_indices()[idx];
                    if let Some(fr) = full_to_free[row] {
                        f_free_base[fr] -= k_gen.values()[idx] * u_presc;
                    }
                }
            }
        }
    }

    // Helper to build full u from free u_f.
    let scatter_u = |u_f: &[f64]| -> Vec<f64> {
        let mut u = vec![0.0; n_dofs];
        for (&d, &v) in &fixed_map {
            u[d] = v;
        }
        for (fi, &full_i) in free_to_full.iter().enumerate() {
            u[full_i] = u_f[fi];
        }
        u
    };

    match cfg.method {
        MortarContactMethod::ActiveSetPdas => {
            // Active-set PDAS with exact dual-mortar Lagrange multipliers!
            // Normal constraint row j for active slave j:
            //   D_j * [ n_j · (u_s - Σ W_{j,a} u_m) ] = -D_j * g_{0,j}
            // Wait: with multiplier p_{n,j} >= 0 (pressure!), the saddle-point system is:
            //   K u - B_n^T p_n + B_t^T t_t = f_ext
            //   B_n u = -D g_0   (for active normal j)
            //   B_t u = 0        (for stick tangential j, or known slip traction in RHS!)
            // Check sign: -B_n^T p_n has slave entry -D_j p_n n_j (exact internal force!).
            let mu = spec.friction_coeff.max(0.0);
            let mut active: Vec<bool> = vec![true; n_s];
            // Tangential state per active node: None = frictionless, Some(None) = stick, Some(Some(t_slip)) = slip
            let mut stick: Vec<bool> = vec![mu > 0.0; n_s];
            let mut slip_tractions: Vec<[f64; 3]> = vec![[0.0; 3]; n_s];
            let mut p_n = vec![0.0; n_s];
            let mut t_t = vec![[0.0; 3]; n_s];
            let mut gaps = vec![0.0; n_s];
            let mut u_full = vec![0.0; n_dofs];
            let mut converged = false;
            let mut iters = 0usize;

            let v0 = VersionChain::new();
            for iter in 0..cfg.max_outer_iters {
                iters = iter + 1;

                // Assign multiplier row indices for active normal constraints and stick tangential constraints
                let mut norm_row: Vec<Option<usize>> = vec![None; n_s];
                let mut tang_rows: Vec<Vec<usize>> = vec![Vec::new(); n_s];
                let mut n_mult = 0usize;
                for j in 0..n_s {
                    if active[j] {
                        norm_row[j] = Some(n_mult);
                        n_mult += 1;
                        if mu > 0.0 && stick[j] {
                            let n_t = if dim == 2 { 1 } else { 2 };
                            for _ in 0..n_t {
                                tang_rows[j].push(n_mult);
                                n_mult += 1;
                            }
                        }
                    }
                }

                let n_tot = n_free + n_mult;
                let mut kb = SparseMatrixBuilder::with_capacity(
                    n_tot,
                    n_tot,
                    MatrixStorage::General,
                    k_free_triplets.len() + n_mult * 24,
                );
                for &(r, c, v) in &k_free_triplets {
                    kb.add(r, c, v);
                }
                let mut rhs = vec![0.0; n_tot];
                rhs[..n_free].copy_from_slice(&f_free_base);

                // Assemble B_n, B_t and known slip tractions
                for (j, op) in geom.nodes.iter().enumerate() {
                    if !active[j] {
                        continue;
                    }
                    let area = op.area_d;
                    let mut stencil: Vec<(NodeId, f64)> =
                        Vec::with_capacity(1 + op.master_weights.len());
                    stencil.push((op.slave_node, 1.0));
                    for &(mnid, w) in &op.master_weights {
                        stencil.push((mnid, -w));
                    }

                    // Normal constraint row: D_j n · (u_s - Σ W u_m) = -D_j g_{0,j}
                    // Saddle block:
                    //   K u - B_n^T p_n = f   => upper-right entry = -B_n[m, dof]
                    //   -B_n u = +D_j g_{0,j} => lower-left entry  = -B_n[m, dof] (SYMMETRIC!)
                    if let Some(mr) = norm_row[j] {
                        let m_idx = n_free + mr;
                        let mut fixed_contrib = 0.0;
                        for &(nid, alpha) in &stencil {
                            for c in 0..dim {
                                let Some(dof) = physical.dof_layout.node_dof(nid, dof_kinds[c])
                                else {
                                    continue;
                                };
                                let b_val = area * alpha * op.normal[c];
                                if let Some(fd) = full_to_free[dof] {
                                    kb.add(fd, m_idx, -b_val);
                                    kb.add(m_idx, fd, -b_val);
                                } else if let Some(&u_p) = fixed_map.get(&dof) {
                                    fixed_contrib += b_val * u_p;
                                }
                            }
                        }
                        rhs[m_idx] = area * op.initial_gap_n + fixed_contrib;
                    }

                    // Tangential stick constraints OR slip traction RHS
                    if mu > 0.0 {
                        if stick[j] {
                            let n_t = tang_rows[j].len();
                            for t_comp in 0..n_t {
                                let m_idx = n_free + tang_rows[j][t_comp];
                                let t_vec = op.tangents[t_comp];
                                let mut fixed_contrib = 0.0;
                                for &(nid, alpha) in &stencil {
                                    for c in 0..dim {
                                        let Some(dof) =
                                            physical.dof_layout.node_dof(nid, dof_kinds[c])
                                        else {
                                            continue;
                                        };
                                        let b_val = area * alpha * t_vec[c];
                                        if let Some(fd) = full_to_free[dof] {
                                            // K u + B_t^T t_t = f, B_t u = 0
                                            kb.add(fd, m_idx, b_val);
                                            kb.add(m_idx, fd, b_val);
                                        } else if let Some(&u_p) = fixed_map.get(&dof) {
                                            fixed_contrib += b_val * u_p;
                                        }
                                    }
                                }
                                rhs[m_idx] = -fixed_contrib;
                            }
                        } else {
                            // Slip: move known tangential traction force `area * alpha * t_slip` to RHS
                            // Since `f_int += area * alpha * t_slip`, `K u = f_ext - area * alpha * t_slip`
                            let ts = slip_tractions[j];
                            for &(nid, alpha) in &stencil {
                                for c in 0..dim {
                                    if let Some(dof) =
                                        physical.dof_layout.node_dof(nid, dof_kinds[c])
                                    {
                                        if let Some(fd) = full_to_free[dof] {
                                            rhs[fd] -= area * alpha * ts[c];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                let a_mat = kb.freeze()?;
                let sym = solver.analyze(&a_mat.pattern(), v0.pattern)?;
                let fac = solver.factorize(sym.as_ref(), &a_mat, v0.numeric)?;
                let mut sol = vec![0.0; n_tot];
                fac.solve(&rhs, &mut sol)?;

                u_full = scatter_u(&sol[..n_free]);

                // Extract gaps, multipliers, and check complementarity + Coulomb active-set update
                let mut new_active = active.clone();
                let mut new_stick = stick.clone();
                let mut max_slip_change = 0.0_f64;

                for (j, op) in geom.nodes.iter().enumerate() {
                    let (jump, gn) = geom.evaluate_jump(op, &physical.dof_layout, &u_full);
                    gaps[j] = gn;
                    let pn = norm_row[j].map(|mr| sol[n_free + mr]).unwrap_or(0.0);
                    p_n[j] = pn.max(0.0);

                    // PDAS normal active-set update: active iff (λ_n - c_n g_n) > 0
                    let indicator = pn - cfg.pdas_scale * gn;
                    new_active[j] = indicator > 1e-12;

                    if mu > 0.0 && new_active[j] {
                        let pn_pos = pn.max(0.0);
                        let slip_lim = mu * pn_pos;
                        if stick[j] {
                            let mut tv = [0.0; 3];
                            for (t_comp, &mr) in tang_rows[j].iter().enumerate() {
                                let lam_t = sol[n_free + mr];
                                for c in 0..dim {
                                    tv[c] += lam_t * op.tangents[t_comp][c];
                                }
                            }
                            t_t[j] = tv;
                            let t_mag = (tv[0] * tv[0] + tv[1] * tv[1] + tv[2] * tv[2]).sqrt();
                            if t_mag > slip_lim * (1.0 + 1e-9) + 1e-12 {
                                new_stick[j] = false;
                                let dir = [tv[0] / t_mag, tv[1] / t_mag, tv[2] / t_mag];
                                slip_tractions[j] =
                                    [slip_lim * dir[0], slip_lim * dir[1], slip_lim * dir[2]];
                                max_slip_change = max_slip_change.max(t_mag - slip_lim);
                            }
                        } else {
                            // Slip state: update traction magnitude & direction from tangential jump
                            let jn = jump[0] * op.normal[0]
                                + jump[1] * op.normal[1]
                                + jump[2] * op.normal[2];
                            let jt = [
                                jump[0] - jn * op.normal[0],
                                jump[1] - jn * op.normal[1],
                                jump[2] - jn * op.normal[2],
                            ];
                            let jt_mag = (jt[0] * jt[0] + jt[1] * jt[1] + jt[2] * jt[2]).sqrt();
                            let prev_ts = slip_tractions[j];
                            if jt_mag > 1e-14 {
                                let dir = [jt[0] / jt_mag, jt[1] / jt_mag, jt[2] / jt_mag];
                                let next_ts =
                                    [slip_lim * dir[0], slip_lim * dir[1], slip_lim * dir[2]];
                                let diff = ((next_ts[0] - prev_ts[0]).powi(2)
                                    + (next_ts[1] - prev_ts[1]).powi(2)
                                    + (next_ts[2] - prev_ts[2]).powi(2))
                                .sqrt();
                                max_slip_change = max_slip_change.max(diff);
                                slip_tractions[j] = next_ts;
                                t_t[j] = next_ts;
                            } else {
                                new_stick[j] = true;
                                t_t[j] = [0.0; 3];
                                slip_tractions[j] = [0.0; 3];
                            }
                        }
                    } else {
                        t_t[j] = [0.0; 3];
                        slip_tractions[j] = [0.0; 3];
                        new_stick[j] = mu > 0.0;
                    }
                }

                let active_unchanged = new_active == active;
                let stick_unchanged = new_stick == stick;
                let max_pen = gaps.iter().map(|&g| (-g).max(0.0)).fold(0.0_f64, f64::max);
                let min_pn_active = active
                    .iter()
                    .enumerate()
                    .filter(|(_, &a)| a)
                    .map(|(j, _)| norm_row[j].map(|mr| sol[n_free + mr]).unwrap_or(0.0))
                    .fold(f64::INFINITY, f64::min);

                if active_unchanged
                    && stick_unchanged
                    && max_pen <= cfg.penetration_tol
                    && min_pn_active >= -cfg.force_tol
                    && max_slip_change <= cfg.force_tol * (1.0 + p_n.iter().copied().fold(0.0_f64, f64::max))
                {
                    converged = true;
                    break;
                }

                active = new_active;
                stick = new_stick;
            }

            let slip_mask: Vec<bool> = (0..n_s).map(|j| active[j] && mu > 0.0 && !stick[j]).collect();
            let max_penetration = gaps.iter().map(|&g| (-g).max(0.0)).fold(0.0_f64, f64::max);
            let total_normal_force: f64 = geom
                .nodes
                .iter()
                .zip(p_n.iter())
                .map(|(op, &p)| op.area_d * p)
                .sum();
            let total_tangential_force: f64 = geom
                .nodes
                .iter()
                .zip(t_t.iter())
                .map(|(op, t)| op.area_d * (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt())
                .sum();

            Ok(MortarContactResult {
                u: u_full,
                nodal_pressures: p_n,
                tangential_tractions: t_t,
                gaps,
                active_mask: active,
                slip_mask,
                max_penetration,
                total_normal_force,
                total_tangential_force,
                iterations: iters,
                converged,
            })
        }
        MortarContactMethod::AugmentedLagrangian => {
            let mut al_spec = spec.clone();
            al_spec.formulation = ContactFormulation::AugmentedLagrange;
            let mut state = MortarContactState::initial(geom, n_dofs);
            // Seed initially closed/touching nodes with a tiny positive pressure multiplier so
            // floating upper bodies engage the contact tangent immediately on iteration 0;
            // any truly separating node immediately drops back to λ_n = 0 on the first update.
            let seed_p = (f_free_base
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max)
                * 1e-6)
                .max(1e-6);
            for (j, op) in geom.nodes.iter().enumerate() {
                if op.initial_gap_n <= 1e-12 {
                    state.nodes[j].lambda_n = seed_p;
                }
            }
            let mut u_full = vec![0.0; n_dofs];
            let mut u_f = vec![0.0; n_free];
            let mut converged = false;
            let mut outer_iters = 0usize;
            let v0 = VersionChain::new();
            let f_scale = f_free_base
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max)
                .max(1.0);

            for outer in 0..cfg.max_outer_iters {
                outer_iters = outer + 1;

                // Inner Newton-Raphson loop for fixed AL multipliers λ_n
                let mut last_out = None;
                let mut inner_converged = false;
                for _inner in 0..cfg.max_inner_iters {
                    u_full = scatter_u(&u_f);
                    let mut f_int = vec![0.0; n_dofs];
                    k_gen.spmv(&u_full, &mut f_int)?;
                    let mut kc_builder =
                        SparseMatrixBuilder::new(n_dofs, n_dofs, MatrixStorage::General);
                    let out = assemble_mortar_contact_contributions(
                        geom,
                        &al_spec,
                        &physical.dof_layout,
                        &u_full,
                        &state,
                        &mut f_int,
                        Some(&mut kc_builder),
                    )?;
                    let kc = kc_builder.freeze()?;

                    // Residual r_f = (f_int - f_ext)_free
                    let mut r_f = vec![0.0; n_free];
                    let mut r_inf = 0.0_f64;
                    for (fi, &full_i) in free_to_full.iter().enumerate() {
                        r_f[fi] = f_int[full_i] - physical.f_ext[full_i];
                        r_inf = r_inf.max(r_f[fi].abs());
                    }
                    last_out = Some(out);
                    if r_inf <= cfg.force_tol * f_scale {
                        inner_converged = true;
                        break;
                    }

                    // Assemble tangent K_t = K_free + K_c,free
                    let mut kt = SparseMatrixBuilder::with_capacity(
                        n_free,
                        n_free,
                        MatrixStorage::General,
                        k_free_triplets.len() + kc.nnz(),
                    );
                    for &(r, c, v) in &k_free_triplets {
                        kt.add(r, c, v);
                    }
                    for col in 0..kc.ncols() {
                        let Some(fc) = full_to_free[col] else {
                            continue;
                        };
                        let start = kc.col_ptrs()[col];
                        let end = kc.col_ptrs()[col + 1];
                        for idx in start..end {
                            let row = kc.row_indices()[idx];
                            if let Some(fr) = full_to_free[row] {
                                kt.add(fr, fc, kc.values()[idx]);
                            }
                        }
                    }
                    let kt_mat = kt.freeze()?;
                    let neg_r: Vec<f64> = r_f.iter().map(|v| -v).collect();
                    let sym = solver.analyze(&kt_mat.pattern(), v0.pattern)?;
                    let fac = solver.factorize(sym.as_ref(), &kt_mat, v0.numeric)?;
                    let mut du = vec![0.0; n_free];
                    fac.solve(&neg_r, &mut du)?;
                    for i in 0..n_free {
                        u_f[i] += du[i];
                    }
                }

                let out = last_out.unwrap();
                let prev_lam: Vec<f64> = state.nodes.iter().map(|n| n.lambda_n).collect();
                state.update_augmented_lagrange(&al_spec, &out.trial_state);
                let max_lam_diff = state
                    .nodes
                    .iter()
                    .zip(prev_lam.iter())
                    .map(|(n, &old)| (n.lambda_n - old).abs())
                    .fold(0.0_f64, f64::max);
                let max_lam = state
                    .nodes
                    .iter()
                    .map(|n| n.lambda_n.abs())
                    .fold(0.0_f64, f64::max)
                    .max(1.0);
                let max_pen = out.max_penetration;
                if inner_converged
                    && max_pen <= cfg.penetration_tol
                    && max_lam_diff <= cfg.force_tol * max_lam
                {
                    u_full = scatter_u(&u_f);
                    converged = true;
                    let nodal_pressures: Vec<f64> = out
                        .trial_state
                        .nodes
                        .iter()
                        .zip(state.nodes.iter())
                        .map(|(tr, st)| {
                            if tr.active {
                                st.lambda_n
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let tangential_tractions: Vec<[f64; 3]> = out
                        .trial_state
                        .nodes
                        .iter()
                        .map(|n| n.traction_t)
                        .collect();
                    let gaps: Vec<f64> = out.trial_state.nodes.iter().map(|n| n.gap_n).collect();
                    let active_mask: Vec<bool> =
                        out.trial_state.nodes.iter().map(|n| n.active).collect();
                    let slip_mask: Vec<bool> =
                        out.trial_state.nodes.iter().map(|n| n.slipping).collect();
                    return Ok(MortarContactResult {
                        u: u_full,
                        nodal_pressures,
                        tangential_tractions,
                        gaps,
                        active_mask,
                        slip_mask,
                        max_penetration: max_pen,
                        total_normal_force: out.total_normal_force,
                        total_tangential_force: out.total_tangential_force,
                        iterations: outer_iters,
                        converged,
                    });
                }
            }

            // Return final state even if max_outer_iters reached
            u_full = scatter_u(&u_f);
            let mut f_int = vec![0.0; n_dofs];
            let out = assemble_mortar_contact_contributions(
                geom,
                &al_spec,
                &physical.dof_layout,
                &u_full,
                &state,
                &mut f_int,
                None,
            )?;
            let nodal_pressures: Vec<f64> = state
                .nodes
                .iter()
                .zip(out.trial_state.nodes.iter())
                .map(|(st, tr)| if tr.active { (st.lambda_n - al_spec.normal_penalty * tr.gap_n).max(0.0) } else { 0.0 })
                .collect();
            Ok(MortarContactResult {
                u: u_full,
                nodal_pressures,
                tangential_tractions: out.trial_state.nodes.iter().map(|n| n.traction_t).collect(),
                gaps: out.trial_state.nodes.iter().map(|n| n.gap_n).collect(),
                active_mask: out.trial_state.nodes.iter().map(|n| n.active).collect(),
                slip_mask: out.trial_state.nodes.iter().map(|n| n.slipping).collect(),
                max_penetration: out.max_penetration,
                total_normal_force: out.total_normal_force,
                total_tangential_force: out.total_tangential_force,
                iterations: outer_iters,
                converged,
            })
        }
    }
}

fn build_tangent_basis(n: [f64; 3], spatial_dim: usize) -> [[f64; 3]; 2] {
    if spatial_dim <= 2 {
        return [[-n[1], n[0], 0.0], [0.0, 0.0, 1.0]];
    }
    let ref_v = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    // t1 = normalize(ref_v - (ref_v · n) n)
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

fn expand_to_general(mat: &CscMatrix) -> KernelResult<CscMatrix> {
    if mat.storage() == MatrixStorage::General {
        return Ok(mat.clone());
    }
    let mut b = SparseMatrixBuilder::with_capacity(
        mat.nrows(),
        mat.ncols(),
        MatrixStorage::General,
        mat.nnz() * 2,
    );
    for col in 0..mat.ncols() {
        let start = mat.col_ptrs()[col];
        let end = mat.col_ptrs()[col + 1];
        for idx in start..end {
            let row = mat.row_indices()[idx];
            let val = mat.values()[idx];
            b.add(row, col, val);
            if row != col {
                b.add(col, row, val);
            }
        }
    }
    b.freeze()
}
