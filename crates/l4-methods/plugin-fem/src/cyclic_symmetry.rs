//! Cyclic Symmetry (`*CYCLIC SYMMETRY MODEL` / NASTRAN `CYJOIN`) for Turbomachinery Blisks,
//! Impellers, and Periodic Rotating Structures (`plugin-fem::cyclic_symmetry`).
//!
//! Solves a single fundamental sector of angular span $\alpha = 2\pi / N$ across arbitrary
//! Fourier nodal diameters $k \in \{0, 1, \dots, \lfloor N/2 \rfloor\}$:
//! - $k = 0$ (axisymmetric): $u_s = R(\alpha) u_m$ (real sector, size $n_{\text{indep}}$)
//! - $k = N/2$ (even $N$, alternating): $u_s = -R(\alpha) u_m$ (real sector, size $n_{\text{indep}}$)
//! - $1 \le k < N/2$ (cosine/sine travelling-wave harmonics): real symmetric doubled system
//!   of size $2 n_{\text{indep}}$ enforcing:
//!   $$\begin{bmatrix} u_s^c \\ u_s^s \end{bmatrix} =
//!     \begin{bmatrix} \cos(k\alpha) R(\alpha) & -\sin(k\alpha) R(\alpha) \\
//!                     \sin(k\alpha) R(\alpha) &  \cos(k\alpha) R(\alpha) \end{bmatrix}
//!     \begin{bmatrix} u_m^c \\ u_m^s \end{bmatrix}$$
//!
//! Reproduces the exact natural frequencies and static response of a full $360^\circ$ $N$-sector
//! assembly at $O(1/N)$ memory and $O(1/N^2)$ compute cost!

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::TAU;

use fem_ir::{DofKind, DofLayout, MeshIR, NodeId};
use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use serde::{Deserialize, Serialize};

/// Specification of a cyclically symmetric fundamental sector (`N` identical sectors around axis).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CyclicSymmetrySpec {
    /// Total number of sectors around the full $360^\circ$ circumference ($N \ge 2$).
    pub num_sectors: usize,
    /// Point on the cyclic symmetry axis.
    pub axis_origin: [f64; 3],
    /// Direction vector of the cyclic symmetry axis (normalized internally).
    pub axis_dir: [f64; 3],
    /// Ordered matching pairs `(master_low_angle, slave_high_angle)` such that rotating
    /// `master` by $+\alpha = 2\pi / N$ around `(axis_origin, axis_dir)` lands on `slave`.
    pub boundary_pairs: Vec<(NodeId, NodeId)>,
}

impl CyclicSymmetrySpec {
    pub fn sector_angle(&self) -> f64 {
        TAU / (self.num_sectors.max(1) as f64)
    }

    pub fn max_nodal_diameter(&self) -> usize {
        self.num_sectors / 2
    }

    pub fn unit_axis(&self) -> KernelResult<[f64; 3]> {
        let [ax, ay, az] = self.axis_dir;
        let n = (ax * ax + ay * ay + az * az).sqrt();
        if !n.is_finite() || n < 1e-15 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                "CyclicSymmetrySpec axis_dir must be non-zero",
            ));
        }
        Ok([ax / n, ay / n, az / n])
    }
}

/// Returns the $3 \times 3$ Rodrigues rotation matrix $R(\mathbf{a}, \theta)$ rotating a 3D vector
/// right-handedly by angle `theta` (radians) around unit axis `axis`.
pub fn rodrigues_rotation(axis: [f64; 3], theta: f64) -> [[f64; 3]; 3] {
    let [kx, ky, kz] = axis;
    let c = theta.cos();
    let s = theta.sin();
    let omc = 1.0 - c;
    [
        [c + kx * kx * omc, kx * ky * omc - kz * s, kx * kz * omc + ky * s],
        [ky * kx * omc + kz * s, c + ky * ky * omc, ky * kz * omc - kx * s],
        [kz * kx * omc - ky * s, kz * ky * omc + kx * s, c + kz * kz * omc],
    ]
}

/// Rotates a 3D point `p` around `(origin, unit_axis)` by `theta` radians.
pub fn rotate_point_around_axis(
    p: [f64; 3],
    origin: [f64; 3],
    unit_axis: [f64; 3],
    theta: f64,
) -> [f64; 3] {
    let r = rodrigues_rotation(unit_axis, theta);
    let d = [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]];
    [
        origin[0] + r[0][0] * d[0] + r[0][1] * d[1] + r[0][2] * d[2],
        origin[1] + r[1][0] * d[0] + r[1][1] * d[1] + r[1][2] * d[2],
        origin[2] + r[2][0] * d[0] + r[2][1] * d[1] + r[2][2] * d[2],
    ]
}

/// Automatically detects `(master, slave)` cyclic boundary node pairs by rotating candidate nodes
/// by $+\alpha = 2\pi / N$ around `(axis_origin, axis_dir)` and matching within `tol`.
pub fn detect_cyclic_boundary_pairs(
    mesh: &MeshIR,
    axis_origin: [f64; 3],
    axis_dir: [f64; 3],
    num_sectors: usize,
    tol: f64,
) -> KernelResult<Vec<(NodeId, NodeId)>> {
    if num_sectors < 2 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "Cyclic symmetry requires num_sectors >= 2",
        ));
    }
    let spec_tmp = CyclicSymmetrySpec {
        num_sectors,
        axis_origin,
        axis_dir,
        boundary_pairs: Vec::new(),
    };
    let axis = spec_tmp.unit_axis()?;
    let alpha = spec_tmp.sector_angle();
    let tol2 = tol * tol;

    let mut pairs = Vec::new();
    let mut used_slave = HashSet::new();
    for i in 0..mesh.num_nodes() {
        let p_rot = rotate_point_around_axis(mesh.coords[i], axis_origin, axis, alpha);
        let mut best: Option<(usize, f64)> = None;
        for j in 0..mesh.num_nodes() {
            if j == i || used_slave.contains(&j) {
                continue;
            }
            let q = mesh.coords[j];
            let dx = p_rot[0] - q[0];
            let dy = p_rot[1] - q[1];
            let dz = p_rot[2] - q[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= tol2 && best.map(|(_, bd)| d2 < bd).unwrap_or(true) {
                best = Some((j, d2));
            }
        }
        if let Some((j, _)) = best {
            used_slave.insert(j);
            pairs.push((NodeId(i), NodeId(j)));
        }
    }
    Ok(pairs)
}

/// Reduced cyclic symmetry system for one nodal diameter `k`.
#[derive(Debug, Clone)]
pub struct CyclicReducedSystem {
    pub nodal_diameter: usize,
    pub is_doubled_harmonic: bool,
    pub num_sector_dofs: usize,
    pub num_reduced_dofs: usize,
    /// Sparse transformation `T` (`n_full_block × n_reduced`) mapping reduced coordinates `q`
    /// to sector DOFs `u_sector = T q` (for doubled harmonics `n_full_block = 2 * n_sector`,
    /// stacked as `[u_cos; u_sin]`).
    pub transform: CscMatrix,
    pub k_red: CscMatrix,
    pub m_red: Option<CscMatrix>,
    pub f_red: Option<Vec<f64>>,
}

/// Computes `A_red = T^T A T` in exact CSC arithmetic (returns `General` symmetric CSC).
fn triple_product_tt_a_t(t_mat: &CscMatrix, a_mat: &CscMatrix) -> KernelResult<CscMatrix> {
    let n_full = t_mat.nrows();
    let n_red = t_mat.ncols();
    if a_mat.nrows() != n_full || a_mat.ncols() != n_full {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!(
                "Cyclic triple product dimension mismatch: T is {}x{}, A is {}x{}",
                n_full,
                n_red,
                a_mat.nrows(),
                a_mat.ncols()
            ),
        ));
    }

    // Build full general view of A (expanding SymmetricLower/Upper if needed)
    let mut a_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_full];
    let stor = a_mat.storage();
    for col in 0..n_full {
        for idx in a_mat.col_ptrs()[col]..a_mat.col_ptrs()[col + 1] {
            let row = a_mat.row_indices()[idx];
            let val = a_mat.values()[idx];
            if val == 0.0 {
                continue;
            }
            a_rows[row].push((col, val));
            if stor != MatrixStorage::General && row != col {
                a_rows[col].push((row, val));
            }
        }
    }

    // Build T^T as row-indexed sparse map: row_of_t[full_row] -> Vec<(red_col, val)>
    let mut t_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_full];
    for rcol in 0..n_red {
        for idx in t_mat.col_ptrs()[rcol]..t_mat.col_ptrs()[rcol + 1] {
            let frow = t_mat.row_indices()[idx];
            let val = t_mat.values()[idx];
            if val != 0.0 {
                t_rows[frow].push((rcol, val));
            }
        }
    }

    // For each reduced column j: w = A * T[:, j], then col_j = T^T * w
    let mut raw_cols: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n_red];
    let mut w_map: BTreeMap<usize, f64> = BTreeMap::new();
    for j in 0..n_red {
        w_map.clear();
        for idx in t_mat.col_ptrs()[j]..t_mat.col_ptrs()[j + 1] {
            let k = t_mat.row_indices()[idx];
            let t_kj = t_mat.values()[idx];
            for &(i, a_ik) in &a_rows[k] {
                *w_map.entry(i).or_insert(0.0) += a_ik * t_kj;
            }
        }
        for (&i, &wi) in &w_map {
            if wi.abs() < 1e-30 {
                continue;
            }
            for &(ri, t_i_ri) in &t_rows[i] {
                *raw_cols[j].entry(ri).or_insert(0.0) += t_i_ri * wi;
            }
        }
    }

    // Symmetrize `0.5 * (B + B^T)` so floating-point cancellation at O(eps * ||K||) preserves
    // exact bit-level symmetry `B_ij == B_ji` required by symmetric eigensolvers.
    let mut sym_cols: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n_red];
    for j in 0..n_red {
        for (&i, &v) in &raw_cols[j] {
            if i == j {
                *sym_cols[j].entry(i).or_insert(0.0) += v;
            } else {
                let half = 0.5 * v;
                *sym_cols[j].entry(i).or_insert(0.0) += half;
                *sym_cols[i].entry(j).or_insert(0.0) += half;
            }
        }
    }

    let mut col_ptrs = Vec::with_capacity(n_red + 1);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs.push(0);
    for col in sym_cols {
        for (ri, v) in col {
            if v.abs() > 1e-18 {
                row_indices.push(ri);
                values.push(v);
            }
        }
        col_ptrs.push(row_indices.len());
    }

    CscMatrix::try_new(
        n_red,
        n_red,
        MatrixStorage::General,
        DeviceKind::Cpu,
        col_ptrs,
        row_indices,
        values,
    )
}

/// Builds a block-diagonal `2n × 2n` matrix `diag(A, A)` for doubled cosine/sine harmonics.
fn block_diag_double(a: &CscMatrix) -> KernelResult<CscMatrix> {
    let n = a.nrows();
    let n2 = 2 * n;
    let stor = a.storage();
    let mut cols: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n2];
    for c in 0..n {
        for idx in a.col_ptrs()[c]..a.col_ptrs()[c + 1] {
            let r = a.row_indices()[idx];
            let v = a.values()[idx];
            if v == 0.0 {
                continue;
            }
            *cols[c].entry(r).or_insert(0.0) += v;
            *cols[n + c].entry(n + r).or_insert(0.0) += v;
            if stor != MatrixStorage::General && r != c {
                *cols[r].entry(c).or_insert(0.0) += v;
                *cols[n + r].entry(n + c).or_insert(0.0) += v;
            }
        }
    }
    let mut col_ptrs = Vec::with_capacity(n2 + 1);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs.push(0);
    for col in cols {
        for (r, v) in col {
            if v != 0.0 {
                row_indices.push(r);
                values.push(v);
            }
        }
        col_ptrs.push(row_indices.len());
    }
    CscMatrix::try_new(
        n2,
        n2,
        MatrixStorage::General,
        DeviceKind::Cpu,
        col_ptrs,
        row_indices,
        values,
    )
}

/// Builds the reduced cyclic symmetry stiffness/mass/load system for nodal diameter `k`
/// (`0 <= k <= N / 2`) with homogeneous fixed DOFs `fixed_dofs` eliminated simultaneously.
#[allow(clippy::too_many_arguments)]
pub fn build_cyclic_sector_system(
    spec: &CyclicSymmetrySpec,
    layout: &DofLayout,
    k_sector: &CscMatrix,
    m_sector: Option<&CscMatrix>,
    f_sector: Option<&[f64]>,
    fixed_dofs: &[usize],
    nodal_diameter: usize,
) -> KernelResult<CyclicReducedSystem> {
    if spec.num_sectors < 2 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            "CyclicSymmetrySpec requires num_sectors >= 2",
        ));
    }
    if nodal_diameter > spec.max_nodal_diameter() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!(
                "nodal_diameter {nodal_diameter} exceeds N/2 = {}",
                spec.max_nodal_diameter()
            ),
        ));
    }

    let n_sec = layout.num_dofs();
    let axis = spec.unit_axis()?;
    let alpha = spec.sector_angle();
    let rot = rodrigues_rotation(axis, alpha);
    let fixed_set: HashSet<usize> = fixed_dofs.iter().copied().collect();

    // Map each slave DOF -> linear combination of master DOFs via R(alpha)
    let mut slave_map: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    let trans_kinds = [DofKind::Tx, DofKind::Ty, DofKind::Tz];
    let rot_kinds = [DofKind::Rx, DofKind::Ry, DofKind::Rz];

    for &(m_node, s_node) in &spec.boundary_pairs {
        for group in [&trans_kinds, &rot_kinds] {
            let m_dofs: [Option<usize>; 3] = [
                layout.node_dof(m_node, group[0]),
                layout.node_dof(m_node, group[1]),
                layout.node_dof(m_node, group[2]),
            ];
            let s_dofs: [Option<usize>; 3] = [
                layout.node_dof(s_node, group[0]),
                layout.node_dof(s_node, group[1]),
                layout.node_dof(s_node, group[2]),
            ];
            for r in 0..3 {
                if let Some(sd) = s_dofs[r] {
                    let mut terms = Vec::new();
                    for c in 0..3 {
                        if let Some(md) = m_dofs[c] {
                            let coeff = rot[r][c];
                            if coeff.abs() > 1e-15 && !fixed_set.contains(&md) {
                                terms.push((md, coeff));
                            }
                        }
                    }
                    slave_map.insert(sd, terms);
                }
            }
        }
    }

    // Independent free DOFs on the fundamental sector (neither fixed nor slave)
    let mut indep_dofs = Vec::new();
    let mut full_to_indep = vec![usize::MAX; n_sec];
    for d in 0..n_sec {
        if !fixed_set.contains(&d) && !slave_map.contains_key(&d) {
            full_to_indep[d] = indep_dofs.len();
            indep_dofs.push(d);
        }
    }
    let n_ind = indep_dofs.len();

    let is_real_single = nodal_diameter == 0
        || (spec.num_sectors % 2 == 0 && nodal_diameter == spec.num_sectors / 2);

    if is_real_single {
        let sign = if nodal_diameter == 0 { 1.0 } else { -1.0 };
        let mut t_cols: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n_ind];
        for (col_i, &fd) in indep_dofs.iter().enumerate() {
            t_cols[col_i].insert(fd, 1.0);
        }
        for (&sd, terms) in &slave_map {
            if fixed_set.contains(&sd) {
                continue;
            }
            for &(md, coeff) in terms {
                let ci = full_to_indep[md];
                if ci != usize::MAX {
                    *t_cols[ci].entry(sd).or_insert(0.0) += sign * coeff;
                }
            }
        }
        let t_mat = build_csc_from_col_maps(n_sec, n_ind, t_cols)?;
        let k_red = triple_product_tt_a_t(&t_mat, k_sector)?;
        let m_red = match m_sector {
            Some(m) => Some(triple_product_tt_a_t(&t_mat, m)?),
            None => None,
        };
        let f_red = f_sector.map(|f| {
            let mut fr = vec![0.0; n_ind];
            for col in 0..n_ind {
                let mut sum = 0.0;
                for idx in t_mat.col_ptrs()[col]..t_mat.col_ptrs()[col + 1] {
                    sum += t_mat.values()[idx] * f[t_mat.row_indices()[idx]];
                }
                fr[col] = sum;
            }
            fr
        });
        Ok(CyclicReducedSystem {
            nodal_diameter,
            is_doubled_harmonic: false,
            num_sector_dofs: n_sec,
            num_reduced_dofs: n_ind,
            transform: t_mat,
            k_red,
            m_red,
            f_red,
        })
    } else {
        // Cosine/Sine doubled real harmonic system (2 * n_ind DOFs)
        let phase = (nodal_diameter as f64) * alpha;
        let cp = phase.cos();
        let sp = phase.sin();
        let n_red = 2 * n_ind;
        let mut t_cols: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); n_red];

        // Independent DOFs: cos block -> [0..n_sec), sin block -> [n_sec..2*n_sec)
        for (ci, &fd) in indep_dofs.iter().enumerate() {
            t_cols[ci].insert(fd, 1.0);
            t_cols[n_ind + ci].insert(n_sec + fd, 1.0);
        }
        // Slave DOFs:
        // u_s^c =  cos(k a) R u_m^c - sin(k a) R u_m^s
        // u_s^s =  sin(k a) R u_m^c + cos(k a) R u_m^s
        for (&sd, terms) in &slave_map {
            if fixed_set.contains(&sd) {
                continue;
            }
            for &(md, coeff) in terms {
                let ci = full_to_indep[md];
                if ci != usize::MAX {
                    if (cp * coeff).abs() > 1e-15 {
                        *t_cols[ci].entry(sd).or_insert(0.0) += cp * coeff;
                        *t_cols[n_ind + ci].entry(n_sec + sd).or_insert(0.0) += cp * coeff;
                    }
                    if (sp * coeff).abs() > 1e-15 {
                        *t_cols[n_ind + ci].entry(sd).or_insert(0.0) -= sp * coeff;
                        *t_cols[ci].entry(n_sec + sd).or_insert(0.0) += sp * coeff;
                    }
                }
            }
        }
        let t_mat = build_csc_from_col_maps(2 * n_sec, n_red, t_cols)?;
        let k_dbl = block_diag_double(k_sector)?;
        let k_red = triple_product_tt_a_t(&t_mat, &k_dbl)?;
        let m_red = match m_sector {
            Some(m) => {
                let m_dbl = block_diag_double(m)?;
                Some(triple_product_tt_a_t(&t_mat, &m_dbl)?)
            }
            None => None,
        };
        Ok(CyclicReducedSystem {
            nodal_diameter,
            is_doubled_harmonic: true,
            num_sector_dofs: n_sec,
            num_reduced_dofs: n_red,
            transform: t_mat,
            k_red,
            m_red,
            f_red: None,
        })
    }
}

fn build_csc_from_col_maps(
    nrows: usize,
    ncols: usize,
    cols: Vec<BTreeMap<usize, f64>>,
) -> KernelResult<CscMatrix> {
    let mut col_ptrs = Vec::with_capacity(ncols + 1);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs.push(0);
    for col in cols {
        for (r, v) in col {
            if v.abs() > 1e-18 {
                row_indices.push(r);
                values.push(v);
            }
        }
        col_ptrs.push(row_indices.len());
    }
    CscMatrix::try_new(
        nrows,
        ncols,
        MatrixStorage::General,
        DeviceKind::Cpu,
        col_ptrs,
        row_indices,
        values,
    )
}

/// Expands a reduced cyclic mode vector `q_red` for nodal diameter `k` into sector `s` (`0..N`)
/// physical-space displacements (`u_sector_s` in the global frame).
pub fn expand_cyclic_vector_to_sector(
    sys: &CyclicReducedSystem,
    spec: &CyclicSymmetrySpec,
    layout: &DofLayout,
    q_red: &[f64],
    sector_index: usize,
) -> KernelResult<Vec<f64>> {
    if q_red.len() != sys.num_reduced_dofs {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!(
                "q_red len {} != num_reduced_dofs {}",
                q_red.len(),
                sys.num_reduced_dofs
            ),
        ));
    }
    let mut u_blk = vec![0.0; sys.transform.nrows()];
    sys.transform.spmv(q_red, &mut u_blk)?;

    let n_sec = sys.num_sector_dofs;
    let alpha = spec.sector_angle();
    let s_angle = (sector_index as f64) * alpha;
    let k_angle = (sys.nodal_diameter as f64) * s_angle;
    let u_base: Vec<f64> = if sys.is_doubled_harmonic {
        let ck = k_angle.cos();
        let sk = k_angle.sin();
        (0..n_sec)
            .map(|i| ck * u_blk[i] - sk * u_blk[n_sec + i])
            .collect()
    } else if sys.nodal_diameter == 0 {
        u_blk
    } else {
        let sign = if sector_index % 2 == 0 { 1.0 } else { -1.0 };
        u_blk.into_iter().map(|v| sign * v).collect()
    };

    // Rotate local sector displacement vectors to sector `sector_index` global orientation
    let axis = spec.unit_axis()?;
    let r_s = rodrigues_rotation(axis, s_angle);
    let mut u_global = u_base.clone();
    let groups = [
        [DofKind::Tx, DofKind::Ty, DofKind::Tz],
        [DofKind::Rx, DofKind::Ry, DofKind::Rz],
    ];
    let n_nodes = layout
        .keys()
        .iter()
        .filter_map(|k| match k.owner {
            fem_ir::DofOwner::Node(nid) => Some(nid.0 + 1),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    for nid in 0..n_nodes {
        for g in &groups {
            let ds = [
                layout.node_dof(NodeId(nid), g[0]),
                layout.node_dof(NodeId(nid), g[1]),
                layout.node_dof(NodeId(nid), g[2]),
            ];
            let v = [
                ds[0].map(|d| u_base[d]).unwrap_or(0.0),
                ds[1].map(|d| u_base[d]).unwrap_or(0.0),
                ds[2].map(|d| u_base[d]).unwrap_or(0.0),
            ];
            for row in 0..3 {
                if let Some(d) = ds[row] {
                    u_global[d] = r_s[row][0] * v[0] + r_s[row][1] * v[1] + r_s[row][2] * v[2];
                }
            }
        }
    }
    Ok(u_global)
}
