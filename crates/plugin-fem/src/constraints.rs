//! RBE2 kinematic rigid-body coupling and general linear MPC constraint builders (`Cu = g`).
//!
//! Strictly separates external support rows (`ConstraintRowKind::Support` -> `C_s`) from
//! internal kinematic coupling rows (`ConstraintRowKind::InternalMpc` -> `C_m`) per §4.2–4.3.

use std::collections::{BTreeMap, HashSet};

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use kits::variational::{
    ConstraintId, ConstraintRowKind, ConstraintSet, ConstraintTerm, DofKind, DofLayout,
    LinearConstraintRow, MeshIR, NodeId,
};
use serde::{Deserialize, Serialize};

/// Kinematic rigid-body element (`RBE2`) coupling an independent master node `m` to
/// dependent slave nodes `s ∈ slaves` via small-rotation kinematics:
///
/// `u_s_glob = u_m_glob + θ_m_glob × (x_s - x_m)`, `θ_s_glob = θ_m_glob`
///
/// When master and/or slave nodes carry local displacement coordinate frames (`mesh.node_frames`,
/// matching NASTRAN `CD` and `LocalFrameRotationPass` where `u_glob = Q * u_loc`), each row is
/// expressed directly in the nodal local `CD` coordinates:
/// - Translations (`Tx/Ty/Tz`, row `a ∈ 0..3`):
///   `u_s_loc[a] - Σ_b (e_{s,a} · e_{m,b}) u_m_loc[b] + Σ_b (e_{s,a} · (r × e_{m,b})) θ_m_loc[b] = 0`
/// - Rotations (`Rx/Ry/Rz`, row `a ∈ 0..3`):
///   `θ_s_loc[a] - Σ_b (e_{s,a} · e_{m,b}) θ_m_loc[b] = 0`
///
/// Each generated `InternalMpc` row places the dependent slave DOF first with coefficient `+1.0`,
/// dropping near-zero coefficients (`|coeff| <= 1e-15`). When `Q_m = Q_s = I`, this reduces
/// identically to the standard global-frame equations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rbe2Spec {
    pub master: NodeId,
    pub slaves: Vec<NodeId>,
    pub slave_dofs: Vec<DofKind>,
    /// When `true`, includes master rotational lever-arm terms `θ_m × r`.
    /// When `false`, generates pure translational ties `u_s - u_m = 0`.
    pub couple_master_rotation: bool,
    /// When `true`, uses full 3D `(Rx, Ry, Rz)` lever-arm coupling; when `false`, uses 2D in-plane `Rz` only.
    pub is_3d: bool,
    pub label: Option<String>,
}

impl Rbe2Spec {
    /// Standard 3D solid `RBE2` coupling slave translations `[Tx, Ty, Tz]` to master `[Tx, Ty, Tz, Rx, Ry, Rz]`.
    pub fn solid_3d(master: NodeId, slaves: Vec<NodeId>) -> Self {
        Self {
            master,
            slaves,
            slave_dofs: vec![DofKind::Tx, DofKind::Ty, DofKind::Tz],
            couple_master_rotation: true,
            is_3d: true,
            label: None,
        }
    }

    /// Full 6-DOF 3D `RBE2` coupling both translations and rotations `[Tx, Ty, Tz, Rx, Ry, Rz]`.
    pub fn solid_3d_full(master: NodeId, slaves: Vec<NodeId>) -> Self {
        Self {
            master,
            slaves,
            slave_dofs: vec![
                DofKind::Tx,
                DofKind::Ty,
                DofKind::Tz,
                DofKind::Rx,
                DofKind::Ry,
                DofKind::Rz,
            ],
            couple_master_rotation: true,
            is_3d: true,
            label: None,
        }
    }

    /// Planar 2D `RBE2` coupling slave `[Tx, Ty]` to master `[Tx, Ty, Rz]`.
    pub fn planar_2d(master: NodeId, slaves: Vec<NodeId>) -> Self {
        Self {
            master,
            slaves,
            slave_dofs: vec![DofKind::Tx, DofKind::Ty],
            couple_master_rotation: true,
            is_3d: false,
            label: None,
        }
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn without_master_rotation(mut self) -> Self {
        self.couple_master_rotation = false;
        self
    }
}

/// Single weighted independent DOF entry `(node, dof, weight)` for an `RBE3` interpolation element.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rbe3IndependentDof {
    pub node: NodeId,
    pub dof: DofKind,
    pub weight: f64,
}

/// Weighted least-squares rigid-body interpolation element (`RBE3`).
///
/// Expresses the dependent DOFs `ref_dofs` of `ref_node` (in `ref_node`'s local `CD` frame)
/// as the weighted least-squares rigid-body motion of the independent DOF cloud `independent`
/// (each in its node's local `CD` frame), matching MSC NASTRAN's exact `RBE3` formulation:
/// - Characteristic length `L_c = (1 / N) Σ ||x_i - x_ref||` (or `1.0` if coincident),
/// - Nondimensionalized 6×6 symmetric normal system `A_hat = S_hat^T W S_hat` solved via
///   symmetric Jacobi pseudoinverse (handles signed weights, collinear/2D clouds, and
///   independent rotational DOFs cleanly),
/// - Strictly self-equilibrating `ConstraintRowKind::InternalMpc` equations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rbe3Spec {
    pub ref_node: NodeId,
    pub ref_dofs: Vec<DofKind>,
    pub independent: Vec<Rbe3IndependentDof>,
    pub label: Option<String>,
}

impl Rbe3Spec {
    pub fn new(
        ref_node: NodeId,
        ref_dofs: Vec<DofKind>,
        independent: Vec<Rbe3IndependentDof>,
    ) -> Self {
        Self {
            ref_node,
            ref_dofs,
            independent,
            label: None,
        }
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

/// Expands an `Rbe3Spec` into `ConstraintRowKind::InternalMpc` rows (starting IDs at `*next_id`).
pub fn expand_rbe3_rows(
    mesh: &MeshIR,
    spec: &Rbe3Spec,
    next_id: &mut u32,
) -> KernelResult<Vec<LinearConstraintRow>> {
    if spec.ref_node.0 >= mesh.num_nodes() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!(
                "RBE3 ref_node {:?} out of bounds (num_nodes = {})",
                spec.ref_node,
                mesh.num_nodes()
            ),
        ));
    }
    if spec.ref_dofs.is_empty() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "RBE3 requires at least one dependent reference DOF (REFC)",
        ));
    }
    if spec.independent.is_empty() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "RBE3 requires at least one independent DOF entry",
        ));
    }

    let x_ref = mesh.coords[spec.ref_node.0];
    if x_ref.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NonFiniteValue,
            format!("RBE3 ref_node {:?} has non-finite coordinates", spec.ref_node),
        ));
    }

    let mut seen_ref_dofs = HashSet::with_capacity(spec.ref_dofs.len());
    for &dof in &spec.ref_dofs {
        if !seen_ref_dofs.insert(dof) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                format!("Duplicate DOF {:?} in RBE3 ref_dofs", dof),
            ));
        }
        if !matches!(
            dof,
            DofKind::Tx | DofKind::Ty | DofKind::Tz | DofKind::Rx | DofKind::Ry | DofKind::Rz
        ) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("RBE3 does not support reference DOF {:?}", dof),
            ));
        }
    }

    // Validate independent entries and collect active (non-zero weight) entries.
    let mut active_ind: Vec<Rbe3IndependentDof> = Vec::with_capacity(spec.independent.len());
    let mut uniq_nodes: Vec<NodeId> = Vec::new();
    let mut uniq_set: HashSet<NodeId> = HashSet::new();
    for &entry in &spec.independent {
        if entry.node.0 >= mesh.num_nodes() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "RBE3 independent node {:?} out of bounds (num_nodes = {})",
                    entry.node,
                    mesh.num_nodes()
                ),
            ));
        }
        if !entry.weight.is_finite() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                "RBE3 independent weight must be finite",
            ));
        }
        if !matches!(
            entry.dof,
            DofKind::Tx | DofKind::Ty | DofKind::Tz | DofKind::Rx | DofKind::Ry | DofKind::Rz
        ) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("RBE3 does not support independent DOF {:?}", entry.dof),
            ));
        }
        if entry.node == spec.ref_node && seen_ref_dofs.contains(&entry.dof) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                format!(
                    "RBE3 ref_node {:?} DOF {:?} cannot be both dependent and independent",
                    spec.ref_node, entry.dof
                ),
            ));
        }
        let xi = mesh.coords[entry.node.0];
        if xi.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                format!("RBE3 independent node {:?} has non-finite coordinates", entry.node),
            ));
        }
        if entry.weight != 0.0 {
            active_ind.push(entry);
            if uniq_set.insert(entry.node) {
                uniq_nodes.push(entry.node);
            }
        }
    }

    if active_ind.is_empty() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            "RBE3 has no independent DOFs with non-zero weight",
        ));
    }

    // MSC NASTRAN exact characteristic length L_c = average distance from REFGRID to unique
    // independent grids (1.0 when all independent grids coincide with REFGRID).
    let avg_dist_ref: f64 = uniq_nodes
        .iter()
        .map(|&nid| {
            let p = mesh.coords[nid.0];
            let dx = p[0] - x_ref[0];
            let dy = p[1] - x_ref[1];
            let dz = p[2] - x_ref[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .sum::<f64>()
        / (uniq_nodes.len() as f64);
    let l_c = if avg_dist_ref > 1e-12 {
        avg_dist_ref
    } else {
        1.0
    };

    // Centering origin x_c for optimal conditioning and canonical rank-deficient minimum-norm fit.
    let mut w_signed_sum = 0.0_f64;
    let mut w_abs_sum = 0.0_f64;
    let mut wx_sum = [0.0_f64; 3];
    let has_trans = active_ind
        .iter()
        .any(|e| matches!(e.dof, DofKind::Tx | DofKind::Ty | DofKind::Tz));
    for e in &active_ind {
        if has_trans && !matches!(e.dof, DofKind::Tx | DofKind::Ty | DofKind::Tz) {
            continue;
        }
        let p = mesh.coords[e.node.0];
        w_signed_sum += e.weight;
        w_abs_sum += e.weight.abs();
        for k in 0..3 {
            wx_sum[k] += e.weight * p[k];
        }
    }
    let x_c = if w_signed_sum.abs() > 1e-12 * w_abs_sum.max(1.0) {
        [
            wx_sum[0] / w_signed_sum,
            wx_sum[1] / w_signed_sum,
            wx_sum[2] / w_signed_sum,
        ]
    } else {
        let mut mean = [0.0_f64; 3];
        let inv_n = 1.0 / (uniq_nodes.len() as f64);
        for &nid in &uniq_nodes {
            let p = mesh.coords[nid.0];
            for k in 0..3 {
                mean[k] += p[k] * inv_n;
            }
        }
        mean
    };

    // Precompute nondimensionalized rigid-body kinematics rows s_hat_k for state a_hat = [u_c; L_c * theta].
    let mut s_rows: Vec<[f64; 6]> = Vec::with_capacity(active_ind.len());
    let mut a_hat = [[0.0_f64; 6]; 6];
    for entry in &active_ind {
        let basis = mesh.node_basis(entry.node)?;
        let p = mesh.coords[entry.node.0];
        let r_hat = [
            (p[0] - x_c[0]) / l_c,
            (p[1] - x_c[1]) / l_c,
            (p[2] - x_c[2]) / l_c,
        ];
        let row = match entry.dof {
            DofKind::Tx | DofKind::Ty | DofKind::Tz => {
                let axis = match entry.dof {
                    DofKind::Tx => 0,
                    DofKind::Ty => 1,
                    DofKind::Tz => 2,
                    _ => unreachable!(),
                };
                let e = basis[axis];
                let m = cross3(r_hat, e);
                [e[0], e[1], e[2], m[0], m[1], m[2]]
            }
            DofKind::Rx | DofKind::Ry | DofKind::Rz => {
                let axis = match entry.dof {
                    DofKind::Rx => 0,
                    DofKind::Ry => 1,
                    DofKind::Rz => 2,
                    _ => unreachable!(),
                };
                let e = basis[axis];
                [0.0, 0.0, 0.0, e[0], e[1], e[2]]
            }
            _ => unreachable!(),
        };
        for i in 0..6 {
            for j in 0..6 {
                a_hat[i][j] += entry.weight * row[i] * row[j];
            }
        }
        s_rows.push(row);
    }

    // Symmetrize and compute Moore-Penrose pseudoinverse A_hat^+ via 6x6 symmetric Jacobi.
    for i in 0..6 {
        for j in (i + 1)..6 {
            let avg = 0.5 * (a_hat[i][j] + a_hat[j][i]);
            a_hat[i][j] = avg;
            a_hat[j][i] = avg;
        }
    }
    let (eigvals, eigvecs) = symmetric_jacobi_6x6(a_hat);
    let max_abs_eig = eigvals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if max_abs_eig <= 1e-30 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            "RBE3 normal matrix S^T W S is identically zero",
        ));
    }
    let eig_tol = 1e-12 * max_abs_eig;
    let mut a_pinv = [[0.0_f64; 6]; 6];
    for m in 0..6 {
        let lam = eigvals[m];
        if lam.abs() > eig_tol {
            let inv_lam = 1.0 / lam;
            for i in 0..6 {
                for j in 0..6 {
                    a_pinv[i][j] += inv_lam * eigvecs[i][m] * eigvecs[j][m];
                }
            }
        }
    }

    let basis_ref = mesh.node_basis(spec.ref_node)?;
    let r_ref_hat = [
        (x_ref[0] - x_c[0]) / l_c,
        (x_ref[1] - x_c[1]) / l_c,
        (x_ref[2] - x_c[2]) / l_c,
    ];
    let base_label = spec.label.as_deref().unwrap_or("rbe3");
    const COEFF_EPS: f64 = 1e-15;

    let mut rows = Vec::with_capacity(spec.ref_dofs.len());
    for &ref_dof in &spec.ref_dofs {
        let h = match ref_dof {
            DofKind::Tx | DofKind::Ty | DofKind::Tz => {
                let axis = match ref_dof {
                    DofKind::Tx => 0,
                    DofKind::Ty => 1,
                    DofKind::Tz => 2,
                    _ => unreachable!(),
                };
                let e = basis_ref[axis];
                let m = cross3(r_ref_hat, e);
                [e[0], e[1], e[2], m[0], m[1], m[2]]
            }
            DofKind::Rx | DofKind::Ry | DofKind::Rz => {
                let axis = match ref_dof {
                    DofKind::Rx => 0,
                    DofKind::Ry => 1,
                    DofKind::Rz => 2,
                    _ => unreachable!(),
                };
                let e = basis_ref[axis];
                [0.0, 0.0, 0.0, e[0] / l_c, e[1] / l_c, e[2] / l_c]
            }
            _ => unreachable!(),
        };

        let mut p = [0.0_f64; 6];
        for i in 0..6 {
            let mut sum = 0.0;
            for j in 0..6 {
                sum += a_pinv[i][j] * h[j];
            }
            p[i] = sum;
        }

        // Accumulate independent DOF coefficients cleanly in deterministic order.
        let mut ind_coeffs: BTreeMap<(NodeId, DofKind), f64> = BTreeMap::new();
        for (entry, s_k) in active_ind.iter().zip(s_rows.iter()) {
            let dot_ps: f64 = (0..6).map(|k| p[k] * s_k[k]).sum();
            let scale_k = match entry.dof {
                DofKind::Rx | DofKind::Ry | DofKind::Rz => l_c,
                _ => 1.0,
            };
            let c_k = -entry.weight * scale_k * dot_ps;
            *ind_coeffs.entry((entry.node, entry.dof)).or_insert(0.0) += c_k;
        }

        let mut terms = Vec::with_capacity(1 + ind_coeffs.len());
        terms.push(ConstraintTerm {
            node: spec.ref_node,
            dof: ref_dof,
            coeff: 1.0,
        });
        for ((nid, dof), coeff) in ind_coeffs {
            if coeff.abs() > COEFF_EPS {
                terms.push(ConstraintTerm {
                    node: nid,
                    dof,
                    coeff,
                });
            }
        }

        let cid = ConstraintId(*next_id);
        *next_id += 1;
        rows.push(LinearConstraintRow {
            id: cid,
            kind: ConstraintRowKind::InternalMpc,
            terms,
            rhs: 0.0,
            label: Some(format!("{base_label}_n{}_{:?}", spec.ref_node.0, ref_dof)),
        });
    }

    Ok(rows)
}

/// Cyclic Jacobi eigendecomposition of a real symmetric 6×6 matrix `A = V diag(vals) V^T`.
/// Returns `(eigenvalues, V)` where column `m` of `V` (`vecs[row][m]`) is the eigenvector for `vals[m]`.
fn symmetric_jacobi_6x6(mut a: [[f64; 6]; 6]) -> ([f64; 6], [[f64; 6]; 6]) {
    let mut v = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        v[i][i] = 1.0;
    }
    for _sweep in 0..100 {
        let mut max_off = 0.0_f64;
        let mut max_diag = 1.0_f64;
        for i in 0..6 {
            max_diag = max_diag.max(a[i][i].abs());
            for j in (i + 1)..6 {
                max_off = max_off.max(a[i][j].abs());
            }
        }
        if max_off <= 1e-15 * max_diag {
            break;
        }
        for p in 0..6 {
            for q in (p + 1)..6 {
                let apq = a[p][q];
                if apq.abs() <= 1e-30 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                for r in 0..6 {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..6 {
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut vals = [0.0; 6];
    for i in 0..6 {
        vals[i] = a[i][i];
    }
    (vals, v)
}

/// Fluent builder for constructing validated `ConstraintSet`s mixing SPC (`C_s`),
/// general linear MPC (`C_m`), and `RBE2` rigid-body couplings (`C_m`).
#[derive(Debug, Clone)]
pub struct MpcBuilder {
    set: ConstraintSet,
    next_id: u32,
}

impl MpcBuilder {
    pub fn new(id: u32, name: impl Into<String>) -> Self {
        Self {
            set: ConstraintSet::new(id, name),
            next_id: 1,
        }
    }

    /// Starts from an existing `ConstraintSet`, continuing `ConstraintId` allocation above existing IDs.
    pub fn from_existing(set: ConstraintSet) -> Self {
        let max_id = set.rows.iter().map(|r| r.id.0).max().unwrap_or(0);
        Self {
            set,
            next_id: max_id + 1,
        }
    }

    fn alloc_id(&mut self) -> ConstraintId {
        let id = ConstraintId(self.next_id);
        self.next_id += 1;
        id
    }

    /// Adds a single-point support constraint (`C_s`): `u(node, dof) = prescribed_value`.
    pub fn add_spc(
        &mut self,
        node: NodeId,
        dof: DofKind,
        prescribed_value: f64,
    ) -> KernelResult<&mut Self> {
        self.add_support_equation(
            vec![ConstraintTerm {
                node,
                dof,
                coeff: 1.0,
            }],
            prescribed_value,
            None,
        )
    }

    /// Adds a general linear support constraint row (`C_s`): `Σ coeff_k u_k = rhs`.
    pub fn add_support_equation(
        &mut self,
        terms: Vec<ConstraintTerm>,
        rhs: f64,
        label: Option<String>,
    ) -> KernelResult<&mut Self> {
        self.push_row(ConstraintRowKind::Support, terms, rhs, label)
    }

    /// Adds a general internal linear MPC equation (`C_m`): `Σ coeff_k u_k = rhs`.
    pub fn add_mpc_equation(
        &mut self,
        terms: Vec<ConstraintTerm>,
        rhs: f64,
        label: Option<String>,
    ) -> KernelResult<&mut Self> {
        self.push_row(ConstraintRowKind::InternalMpc, terms, rhs, label)
    }

    /// Adds a direct DOF tie (`C_m`): `u(slave, dof) - u(master, dof) = offset`.
    pub fn add_tie_dof(
        &mut self,
        slave: NodeId,
        master: NodeId,
        dof: DofKind,
        offset: f64,
    ) -> KernelResult<&mut Self> {
        if slave == master {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                format!("Cannot tie node {:?} to itself on {:?}", slave, dof),
            ));
        }
        self.add_mpc_equation(
            vec![
                ConstraintTerm {
                    node: slave,
                    dof,
                    coeff: 1.0,
                },
                ConstraintTerm {
                    node: master,
                    dof,
                    coeff: -1.0,
                },
            ],
            offset,
            Some(format!("tie_{:?}", dof)),
        )
    }

    /// Generates and appends `RBE2` internal MPC rows (`C_m`) from `mesh` coordinates and `spec`.
    pub fn add_rbe2(&mut self, mesh: &MeshIR, spec: &Rbe2Spec) -> KernelResult<&mut Self> {
        if spec.master.0 >= mesh.num_nodes() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "RBE2 master {:?} out of bounds (num_nodes = {})",
                    spec.master,
                    mesh.num_nodes()
                ),
            ));
        }
        if spec.slaves.is_empty() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                "RBE2 requires at least one slave node",
            ));
        }
        if spec.slave_dofs.is_empty() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                "RBE2 requires at least one coupled slave DOF",
            ));
        }

        let xm = mesh.coords[spec.master.0];
        if xm.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                format!("RBE2 master {:?} has non-finite coordinates", spec.master),
            ));
        }

        let mut seen_slaves = HashSet::with_capacity(spec.slaves.len());
        for &slave in &spec.slaves {
            if slave.0 >= mesh.num_nodes() {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "RBE2 slave {:?} out of bounds (num_nodes = {})",
                        slave,
                        mesh.num_nodes()
                    ),
                ));
            }
            if slave == spec.master {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::SingularConstraint,
                    format!("RBE2 slave {:?} cannot equal master node", slave),
                ));
            }
            if !seen_slaves.insert(slave) {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::SingularConstraint,
                    format!("Duplicate RBE2 slave node {:?}", slave),
                ));
            }
            let xs = mesh.coords[slave.0];
            if xs.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    format!("RBE2 slave {:?} has non-finite coordinates", slave),
                ));
            }
        }

        let mut seen_dofs = HashSet::with_capacity(spec.slave_dofs.len());
        for &dof in &spec.slave_dofs {
            if !seen_dofs.insert(dof) {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::SingularConstraint,
                    format!("Duplicate DOF {:?} in RBE2 slave_dofs", dof),
                ));
            }
            if !matches!(
                dof,
                DofKind::Tx | DofKind::Ty | DofKind::Tz | DofKind::Rx | DofKind::Ry | DofKind::Rz
            ) {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("RBE2 does not support DOF kind {:?}", dof),
                ));
            }
            if !spec.is_3d && matches!(dof, DofKind::Tz | DofKind::Rx | DofKind::Ry) {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!("Planar 2D RBE2 cannot couple out-of-plane DOF {:?}", dof),
                ));
            }
        }

        let basis_m = mesh.node_basis(spec.master)?;
        let trans_dofs = [DofKind::Tx, DofKind::Ty, DofKind::Tz];
        let rot_dofs = [DofKind::Rx, DofKind::Ry, DofKind::Rz];
        const COEFF_EPS: f64 = 1e-15;

        let base_label = spec.label.as_deref().unwrap_or("rbe2");
        for &slave in &spec.slaves {
            let xs = mesh.coords[slave.0];
            let basis_s = mesh.node_basis(slave)?;
            let r = [xs[0] - xm[0], xs[1] - xm[1], xs[2] - xm[2]];

            for &dof in &spec.slave_dofs {
                let mut terms = Vec::with_capacity(7);
                // Always put the dependent slave DOF first with coefficient +1.0.
                terms.push(ConstraintTerm {
                    node: slave,
                    dof,
                    coeff: 1.0,
                });

                match dof {
                    DofKind::Tx | DofKind::Ty | DofKind::Tz => {
                        let a = match dof {
                            DofKind::Tx => 0,
                            DofKind::Ty => 1,
                            DofKind::Tz => 2,
                            _ => unreachable!(),
                        };
                        let e_sa = basis_s[a];
                        if !spec.is_3d && dot3(e_sa, basis_m[2]).abs() > 1e-12 {
                            return Err(domain_error(
                                DOMAIN_FEM,
                                DomainErrorCode::InvalidTopology,
                                format!(
                                    "Planar 2D RBE2 cannot couple rotated out-of-plane frame between master {:?} and slave {:?}",
                                    spec.master, slave
                                ),
                            ));
                        }
                        let trans_range = if spec.is_3d { 0..3 } else { 0..2 };
                        for b in trans_range {
                            let c_u = -dot3(e_sa, basis_m[b]);
                            if c_u.abs() > COEFF_EPS {
                                terms.push(ConstraintTerm {
                                    node: spec.master,
                                    dof: trans_dofs[b],
                                    coeff: c_u,
                                });
                            }
                        }
                        if spec.couple_master_rotation {
                            let rot_range = if spec.is_3d { 0..3 } else { 2..3 };
                            for b in rot_range {
                                let r_cross_emb = cross3(r, basis_m[b]);
                                let c_th = dot3(e_sa, r_cross_emb);
                                if c_th.abs() > COEFF_EPS {
                                    terms.push(ConstraintTerm {
                                        node: spec.master,
                                        dof: rot_dofs[b],
                                        coeff: c_th,
                                    });
                                }
                            }
                        }
                    }
                    DofKind::Rx | DofKind::Ry | DofKind::Rz => {
                        let a = match dof {
                            DofKind::Rx => 0,
                            DofKind::Ry => 1,
                            DofKind::Rz => 2,
                            _ => unreachable!(),
                        };
                        let e_sa = basis_s[a];
                        let rot_range = if spec.is_3d { 0..3 } else { 2..3 };
                        for b in rot_range {
                            let c_th = -dot3(e_sa, basis_m[b]);
                            if c_th.abs() > COEFF_EPS {
                                terms.push(ConstraintTerm {
                                    node: spec.master,
                                    dof: rot_dofs[b],
                                    coeff: c_th,
                                });
                            }
                        }
                    }
                    _ => unreachable!(),
                }

                let row_label = format!("{base_label}_n{}_{:?}", slave.0, dof);
                self.add_mpc_equation(terms, 0.0, Some(row_label))?;
            }
        }

        Ok(self)
    }

    /// Generates and appends `RBE3` internal MPC rows (`C_m`) from `mesh` coordinates and `spec`.
    pub fn add_rbe3(&mut self, mesh: &MeshIR, spec: &Rbe3Spec) -> KernelResult<&mut Self> {
        let rows = expand_rbe3_rows(mesh, spec, &mut self.next_id)?;
        self.set.rows.extend(rows);
        Ok(self)
    }

    fn push_row(
        &mut self,
        kind: ConstraintRowKind,
        terms: Vec<ConstraintTerm>,
        rhs: f64,
        label: Option<String>,
    ) -> KernelResult<&mut Self> {
        if !rhs.is_finite() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                "Constraint RHS must be finite",
            ));
        }
        if terms.is_empty() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                "Constraint equation must contain at least one term",
            ));
        }
        let mut any_nonzero = false;
        for t in &terms {
            if !t.coeff.is_finite() {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    "Constraint coefficient must be finite",
                ));
            }
            if t.coeff != 0.0 {
                any_nonzero = true;
            }
        }
        if !any_nonzero {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                "Constraint equation has all-zero coefficients",
            ));
        }

        let id = self.alloc_id();
        self.set.rows.push(LinearConstraintRow {
            id,
            kind,
            terms,
            rhs,
            label,
        });
        Ok(self)
    }

    pub fn build(self) -> ConstraintSet {
        self.set
    }
}

/// Pair of assembled support `(C_s, g_s)` and internal MPC `(C_m, g_m)` linear systems.
pub type AssembledConstraints = (Option<(CscMatrix, Vec<f64>)>, Option<(CscMatrix, Vec<f64>)>);

/// Assembles `ConstraintSet` rows into separate `General` sparse matrices `C_s u = g_s`
/// (supports) and `C_m u = g_m` (internal MPCs / RBE2) against `layout`.
///
/// Single-term zero-valued support constraints (`rhs == 0.0`) referencing an inactive DOF
/// (such as rotational DOFs `Rx/Ry/Rz` on 3D solid nodes or `Tz/Rx/Ry/Rz` on 2D planar nodes)
/// are pruned cleanly; non-zero enforced constraints (`rhs != 0.0`) on inactive DOFs still
/// fail closed with `DomainErrorCode::InvalidTopology`.
pub fn assemble_constraint_matrices(
    cset: &ConstraintSet,
    layout: &DofLayout,
) -> KernelResult<AssembledConstraints> {
    let (assembled, _) = assemble_constraint_matrices_with_pruned_count(cset, layout)?;
    Ok(assembled)
}

/// Same as `assemble_constraint_matrices`, also returning the count of pruned zero-valued
/// inactive-DOF single-point support constraints for diagnostics/audit telemetry.
pub fn assemble_constraint_matrices_with_pruned_count(
    cset: &ConstraintSet,
    layout: &DofLayout,
) -> KernelResult<(AssembledConstraints, usize)> {
    let n_dofs = layout.num_dofs();

    let mut sup_triplets = Vec::new();
    let mut sup_rhs = Vec::new();
    let mut pruned_inactive_spcs = 0usize;
    for row in cset.support_rows() {
        if !row.rhs.is_finite() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite support constraint RHS in {:?}", row.id),
            ));
        }
        if row.terms.is_empty() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                format!("Empty support constraint row {:?}", row.id),
            ));
        }
        if row.terms.len() == 1 {
            let term = row.terms[0];
            if !term.coeff.is_finite() {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite constraint coefficient in {:?}", row.id),
                ));
            }
            match layout.node_dof(term.node, term.dof) {
                Some(col) => {
                    let row_idx = sup_rhs.len();
                    sup_triplets.push((row_idx, col, term.coeff));
                    sup_rhs.push(row.rhs);
                }
                None if row.rhs == 0.0 => {
                    pruned_inactive_spcs += 1;
                    continue;
                }
                None => {
                    return Err(domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "Support constraint {:?} references inactive DOF ({:?}, {:?}) with non-zero RHS {}",
                            row.id, term.node, term.dof, row.rhs
                        ),
                    ));
                }
            }
            continue;
        }

        let row_idx = sup_rhs.len();
        for term in &row.terms {
            if !term.coeff.is_finite() {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite constraint coefficient in {:?}", row.id),
                ));
            }
            let col = layout.node_dof(term.node, term.dof).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "Support constraint {:?} references inactive DOF ({:?}, {:?})",
                        row.id, term.node, term.dof
                    ),
                )
            })?;
            sup_triplets.push((row_idx, col, term.coeff));
        }
        sup_rhs.push(row.rhs);
    }

    let mut mpc_triplets = Vec::new();
    let mut mpc_rhs = Vec::new();
    for (row_idx, row) in cset.mpc_rows().enumerate() {
        if !row.rhs.is_finite() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite MPC constraint RHS in {:?}", row.id),
            ));
        }
        if row.terms.is_empty() {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                format!("Empty MPC constraint row {:?}", row.id),
            ));
        }
        for term in &row.terms {
            if !term.coeff.is_finite() {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite constraint coefficient in {:?}", row.id),
                ));
            }
            let col = layout.node_dof(term.node, term.dof).ok_or_else(|| {
                domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "MPC constraint {:?} references inactive DOF ({:?}, {:?})",
                        row.id, term.node, term.dof
                    ),
                )
            })?;
            mpc_triplets.push((row_idx, col, term.coeff));
        }
        mpc_rhs.push(row.rhs);
    }

    let support = if sup_rhs.is_empty() {
        None
    } else {
        let mat = CscMatrix::from_triplets(
            sup_rhs.len(),
            n_dofs,
            MatrixStorage::General,
            &sup_triplets,
        )?;
        Some((mat, sup_rhs))
    };

    let mpc = if mpc_rhs.is_empty() {
        None
    } else {
        let mat = CscMatrix::from_triplets(
            mpc_rhs.len(),
            n_dofs,
            MatrixStorage::General,
            &mpc_triplets,
        )?;
        Some((mat, mpc_rhs))
    };

    Ok(((support, mpc), pruned_inactive_spcs))
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use kits::variational::{FrameId, FrameKind, LocalFrame};
    use std::collections::BTreeMap;

    #[test]
    fn rbe2_with_rotated_master_and_slave_cd_frames_satisfies_exact_rigid_kinematics() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        // Master CD=1: 45 deg around Z.
        let frame_m = LocalFrame {
            id: FrameId(1),
            kind: FrameKind::Rectangular,
            origin: [0.0; 3],
            axes: [[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]],
        };
        // Slave CD=2: 30 deg around X.
        let c30 = (30.0_f64.to_radians()).cos();
        let s30 = (30.0_f64.to_radians()).sin();
        let frame_s = LocalFrame {
            id: FrameId(2),
            kind: FrameKind::Rectangular,
            origin: [0.0; 3],
            axes: [[1.0, 0.0, 0.0], [0.0, c30, s30], [0.0, -s30, c30]],
        };

        let xm = [0.2, -0.3, 1.0];
        let xs1 = [1.5, 0.7, 0.0]; // rotated slave (CD=2)
        let xs2 = [0.5, 1.2, -0.4]; // global slave (CD=0)
        let mesh = MeshIR {
            coords: vec![xm, xs1, xs2],
            frames: BTreeMap::from([(FrameId(1), frame_m), (FrameId(2), frame_s)]),
            node_frames: BTreeMap::from([(NodeId(0), FrameId(1)), (NodeId(1), FrameId(2))]),
            ..Default::default()
        };

        let spec = Rbe2Spec::solid_3d_full(NodeId(0), vec![NodeId(1), NodeId(2)]);
        let mut builder = MpcBuilder::new(1, "rotated_rbe2");
        builder.add_rbe2(&mesh, &spec).unwrap();
        let cset = builder.build();
        assert_eq!(cset.rows.len(), 12);

        // Construct an arbitrary global rigid-body motion (u_m_glob, theta_m_glob).
        let u_m_glob = [0.11, -0.07, 0.05];
        let th_m_glob = [0.02, -0.03, 0.04];

        let u_m_loc = frame_m.global_to_local_vec(xm, u_m_glob);
        let th_m_loc = frame_m.global_to_local_vec(xm, th_m_glob);

        let r1 = [xs1[0] - xm[0], xs1[1] - xm[1], xs1[2] - xm[2]];
        let u_s1_glob = {
            let rot = cross3(th_m_glob, r1);
            [u_m_glob[0] + rot[0], u_m_glob[1] + rot[1], u_m_glob[2] + rot[2]]
        };
        let u_s1_loc = frame_s.global_to_local_vec(xs1, u_s1_glob);
        let th_s1_loc = frame_s.global_to_local_vec(xs1, th_m_glob);

        let r2 = [xs2[0] - xm[0], xs2[1] - xm[1], xs2[2] - xm[2]];
        let u_s2_glob = {
            let rot = cross3(th_m_glob, r2);
            [u_m_glob[0] + rot[0], u_m_glob[1] + rot[1], u_m_glob[2] + rot[2]]
        };

        let dof_val = |node: NodeId, dof: DofKind| -> f64 {
            match (node.0, dof) {
                (0, DofKind::Tx) => u_m_loc[0],
                (0, DofKind::Ty) => u_m_loc[1],
                (0, DofKind::Tz) => u_m_loc[2],
                (0, DofKind::Rx) => th_m_loc[0],
                (0, DofKind::Ry) => th_m_loc[1],
                (0, DofKind::Rz) => th_m_loc[2],
                (1, DofKind::Tx) => u_s1_loc[0],
                (1, DofKind::Ty) => u_s1_loc[1],
                (1, DofKind::Tz) => u_s1_loc[2],
                (1, DofKind::Rx) => th_s1_loc[0],
                (1, DofKind::Ry) => th_s1_loc[1],
                (1, DofKind::Rz) => th_s1_loc[2],
                (2, DofKind::Tx) => u_s2_glob[0],
                (2, DofKind::Ty) => u_s2_glob[1],
                (2, DofKind::Tz) => u_s2_glob[2],
                (2, DofKind::Rx) => th_m_glob[0],
                (2, DofKind::Ry) => th_m_glob[1],
                (2, DofKind::Rz) => th_m_glob[2],
                _ => unreachable!(),
            }
        };

        for row in &cset.rows {
            let residual: f64 = row
                .terms
                .iter()
                .map(|t| t.coeff * dof_val(t.node, t.dof))
                .sum::<f64>()
                - row.rhs;
            assert!(
                residual.abs() < 1e-14,
                "Row {:?} ({:?}) violated rigid kinematics: residual = {}",
                row.id,
                row.label,
                residual
            );
        }
    }
}
