//! Domain Decomposition Graph Partitioner + Multi-Rank Distributed Halo SpMV & PCG.
//!
//! Pure-Rust implementation (zero external dependencies; compiles under `--no-default-features`):
//! - [`partition_graph_rcb`]: Recursive Coordinate Bisection (RCB) with Greedy BFS fallback for
//!   degenerate coordinates and deterministic cut-reducing load-balanced boundary refinement,
//!   producing balanced owned ranges + exact send/recv [`HaloSchedule`] maps across `P` ranks.
//! - [`DistributedCscMatrix`], [`exchange_halo`], [`distributed_spmv`], and [`distributed_pcg`]:
//!   distributed matrix-vector product and Preconditioned Conjugate Gradient operating over
//!   `kernel::comm::CommBackend` (including [`MockMultiRankComm`] for deterministic multi-rank
//!   verification) with local Identity, Jacobi, or local block SA-AMG preconditioning.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use kernel::comm::{global_dot_f64, CommBackend, MockMultiRank, PartitionedIndexMap};
use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::algebra::{IterativeSolveStats, Preconditioner};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};

use crate::amg::{AmgConfig, AmgPrecondPlugin};

/// Alias to `kernel::comm::MockMultiRank` for deterministic multi-rank testing.
pub type MockMultiRankComm = MockMultiRank;

/// Exact per-rank halo send/recv schedule derived from a [`PartitionMap`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HaloSchedule {
    pub rank: usize,
    pub num_ranks: usize,
    /// Sorted global DOF/node IDs owned by `rank` (local indices `0..owned_global_ids.len()`).
    pub owned_global_ids: Vec<usize>,
    /// Sorted global DOF/node IDs needed as ghosts by `rank` (local indices `owned_len..total_len`).
    pub ghost_global_ids: Vec<usize>,
    /// Owning remote rank for each entry in `ghost_global_ids` (parallel slice).
    pub ghost_owners: Vec<usize>,
    /// Exact receive map: `remote_rank -> Vec<(local_ghost_idx, global_id)>` sorted by `global_id`.
    pub recv_from: BTreeMap<usize, Vec<(usize, usize)>>,
    /// Exact send map: `remote_rank -> Vec<(local_owned_idx, global_id)>` sorted by `global_id`.
    /// Mirrors `remote_rank.recv_from[self.rank]` with identical global ID ordering.
    pub send_to: BTreeMap<usize, Vec<(usize, usize)>>,
}

impl HaloSchedule {
    pub fn owned_len(&self) -> usize {
        self.owned_global_ids.len()
    }

    pub fn ghost_len(&self) -> usize {
        self.ghost_global_ids.len()
    }

    pub fn total_len(&self) -> usize {
        self.owned_len() + self.ghost_len()
    }

    pub fn total_send_count(&self) -> usize {
        self.send_to.values().map(Vec::len).sum()
    }

    pub fn total_recv_count(&self) -> usize {
        self.recv_from.values().map(Vec::len).sum()
    }

    /// Converts this schedule into a `kernel::comm::PartitionedIndexMap`.
    pub fn to_index_map(&self) -> KernelResult<PartitionedIndexMap> {
        let ghosts: Vec<(usize, usize)> = self
            .ghost_global_ids
            .iter()
            .copied()
            .zip(self.ghost_owners.iter().copied())
            .collect();
        PartitionedIndexMap::try_new(
            self.rank,
            self.num_ranks,
            self.owned_global_ids.clone(),
            ghosts,
        )
    }
}

/// Complete domain decomposition map across `num_ranks` partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionMap {
    pub num_ranks: usize,
    pub total_dofs: usize,
    /// Owning rank `0..num_ranks` for each global index `0..total_dofs`.
    pub owner_of: Vec<usize>,
    /// Sorted owned global indices per rank.
    pub rank_owned: Vec<Vec<usize>>,
    /// Exact halo exchange schedule per rank.
    pub halo_schedules: Vec<HaloSchedule>,
}

impl PartitionMap {
    /// Builds a `PartitionedIndexMap` for the requested `rank`.
    pub fn index_map_for_rank(&self, rank: usize) -> KernelResult<PartitionedIndexMap> {
        let sched = self.halo_schedules.get(rank).ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Rank {} out of range for PartitionMap with {} ranks",
                    rank, self.num_ranks
                ),
            )
        })?;
        sched.to_index_map()
    }

    /// Counts undirected cross-partition edges `(u, v)` with `u < v` and `owner[u] != owner[v]`.
    pub fn edge_cut(&self, adj: &[Vec<usize>]) -> usize {
        let mut cut = 0usize;
        for (u, nbrs) in adj.iter().enumerate() {
            let ru = self.owner_of[u];
            for &v in nbrs {
                if u < v && self.owner_of[v] != ru {
                    cut += 1;
                }
            }
        }
        cut
    }

    /// Load imbalance ratio `max_rank_owned / mean_rank_owned` (`1.0` = perfectly balanced).
    pub fn load_imbalance(&self) -> f64 {
        if self.total_dofs == 0 || self.num_ranks == 0 {
            return 1.0;
        }
        let max_len = self
            .rank_owned
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(0) as f64;
        let avg = self.total_dofs as f64 / self.num_ranks as f64;
        max_len / avg
    }

    /// Verifies exact send/recv halo conservation across all rank pairs `(a, b)`.
    pub fn verify_halo_conservation(&self) -> KernelResult<()> {
        if self.halo_schedules.len() != self.num_ranks {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::COMM_ERROR,
                "halo_schedules length mismatch",
            ));
        }
        let mut total_owned = 0usize;
        for (r, sched) in self.halo_schedules.iter().enumerate() {
            total_owned += sched.owned_len();
            if sched.rank != r {
                return Err(DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::COMM_ERROR,
                    format!("Schedule rank {} != index {}", sched.rank, r),
                ));
            }
            for (&dst, send_list) in &sched.send_to {
                let recv_list = self.halo_schedules[dst]
                    .recv_from
                    .get(&r)
                    .ok_or_else(|| {
                        DiagnosticError::new(
                            ErrorDomain::COMM,
                            ErrorCode::COMM_ERROR,
                            format!(
                                "Halo mismatch: rank {} sends to {}, but {} has no recv_from[{}]",
                                r, dst, dst, r
                            ),
                        )
                    })?;
                let send_gids: Vec<usize> = send_list.iter().map(|&(_, g)| g).collect();
                let recv_gids: Vec<usize> = recv_list.iter().map(|&(_, g)| g).collect();
                if send_gids != recv_gids {
                    return Err(DiagnosticError::new(
                        ErrorDomain::COMM,
                        ErrorCode::COMM_ERROR,
                        format!(
                            "Halo global ID mismatch between send {}->{} and recv {}<-{}",
                            r, dst, dst, r
                        ),
                    ));
                }
            }
            for (&src, recv_list) in &sched.recv_from {
                let send_list = self.halo_schedules[src].send_to.get(&r).ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::COMM,
                        ErrorCode::COMM_ERROR,
                        format!(
                            "Halo mismatch: rank {} recvs from {}, but {} has no send_to[{}]",
                            r, src, src, r
                        ),
                    )
                })?;
                if send_list.len() != recv_list.len() {
                    return Err(DiagnosticError::new(
                        ErrorDomain::COMM,
                        ErrorCode::COMM_ERROR,
                        "Halo send/recv length mismatch",
                    ));
                }
            }
        }
        if total_owned != self.total_dofs {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::COMM_ERROR,
                format!(
                    "Partition ownership sum {} != total_dofs {}",
                    total_owned, self.total_dofs
                ),
            ));
        }
        Ok(())
    }
}

/// Extracts a symmetrized adjacency list (without self-loops, sorted deduplicated neighbors)
/// directly from any `CscMatrix` (`SymmetricLower`, `SymmetricUpper`, or `General`).
pub fn adjacency_from_csc(matrix: &CscMatrix) -> KernelResult<Vec<Vec<usize>>> {
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!(
                "adjacency_from_csc requires square matrix, got {}x{}",
                n,
                matrix.ncols()
            ),
        ));
    }
    let mut adj = vec![Vec::<usize>::new(); n];
    for col in 0..n {
        for idx in matrix.col_ptrs()[col]..matrix.col_ptrs()[col + 1] {
            let row = matrix.row_indices()[idx];
            if row != col {
                adj[row].push(col);
                adj[col].push(row);
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }
    Ok(adj)
}

/// Builds exact per-rank [`HaloSchedule`] maps from an `owner_of` assignment and graph adjacency.
fn build_partition_map(
    owner_of: Vec<usize>,
    adj: &[Vec<usize>],
    num_ranks: usize,
) -> KernelResult<PartitionMap> {
    let n = owner_of.len();
    let mut rank_owned = vec![Vec::<usize>::new(); num_ranks];
    for (g, &r) in owner_of.iter().enumerate() {
        rank_owned[r].push(g);
    }

    // Build global->local owned lookup per rank.
    let mut owned_local_pos = vec![0usize; n];
    for owned in &rank_owned {
        for (loc, &g) in owned.iter().enumerate() {
            owned_local_pos[g] = loc;
        }
    }

    // Determine ghost sets per rank: any neighbor v of owned u where owner_of[v] != r.
    let mut rank_ghost_sets: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_ranks];
    for (u, nbrs) in adj.iter().enumerate() {
        let ru = owner_of[u];
        for &v in nbrs {
            if v == u {
                continue;
            }
            let rv = owner_of[v];
            if rv != ru {
                // Symmetric adjacency guarantees both directions; insert both defensively.
                rank_ghost_sets[ru].insert(v);
                rank_ghost_sets[rv].insert(u);
            }
        }
    }

    let mut halo_schedules = Vec::with_capacity(num_ranks);
    for r in 0..num_ranks {
        let owned_global_ids = rank_owned[r].clone();
        let owned_len = owned_global_ids.len();
        let ghost_global_ids: Vec<usize> = rank_ghost_sets[r].iter().copied().collect();
        let ghost_owners: Vec<usize> = ghost_global_ids.iter().map(|&g| owner_of[g]).collect();

        let mut recv_from: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for (g_offset, (&gid, &owner)) in ghost_global_ids
            .iter()
            .zip(ghost_owners.iter())
            .enumerate()
        {
            recv_from
                .entry(owner)
                .or_default()
                .push((owned_len + g_offset, gid));
        }

        halo_schedules.push(HaloSchedule {
            rank: r,
            num_ranks,
            owned_global_ids,
            ghost_global_ids,
            ghost_owners,
            recv_from,
            send_to: BTreeMap::new(),
        });
    }

    // Populate exact mirror `send_to` on every owner rank from remote `recv_from`.
    for receiver in 0..num_ranks {
        let recv_entries: Vec<(usize, Vec<usize>)> = halo_schedules[receiver]
            .recv_from
            .iter()
            .map(|(&sender, pairs)| (sender, pairs.iter().map(|&(_, g)| g).collect()))
            .collect();
        for (sender, gids) in recv_entries {
            let send_pairs: Vec<(usize, usize)> =
                gids.into_iter().map(|g| (owned_local_pos[g], g)).collect();
            halo_schedules[sender]
                .send_to
                .insert(receiver, send_pairs);
        }
    }

    let map = PartitionMap {
        num_ranks,
        total_dofs: n,
        owner_of,
        rank_owned,
        halo_schedules,
    };
    map.verify_halo_conservation()?;
    Ok(map)
}

fn rcb_recursive(
    nodes: &mut [usize],
    coords: &[[f64; 3]],
    rank_start: usize,
    num_parts: usize,
    owner_of: &mut [usize],
) {
    if num_parts <= 1 || nodes.is_empty() {
        for &u in nodes.iter() {
            owner_of[u] = rank_start;
        }
        return;
    }

    // Find bounding box and longest coordinate axis.
    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [f64::NEG_INFINITY; 3];
    for &u in nodes.iter() {
        for d in 0..3 {
            let v = coords[u][d];
            if v < min_c[d] {
                min_c[d] = v;
            }
            if v > max_c[d] {
                max_c[d] = v;
            }
        }
    }
    let mut best_axis = 0usize;
    let mut best_span = max_c[0] - min_c[0];
    for d in 1..3 {
        let span = max_c[d] - min_c[d];
        if span > best_span {
            best_span = span;
            best_axis = d;
        }
    }

    let a1 = (best_axis + 1) % 3;
    let a2 = (best_axis + 2) % 3;
    nodes.sort_by(|&u, &v| {
        coords[u][best_axis]
            .total_cmp(&coords[v][best_axis])
            .then_with(|| coords[u][a1].total_cmp(&coords[v][a1]))
            .then_with(|| coords[u][a2].total_cmp(&coords[v][a2]))
            .then_with(|| u.cmp(&v))
    });

    let p_left = num_parts / 2;
    let p_right = num_parts - p_left;
    let n_left = (nodes.len() * p_left) / num_parts;
    let (left, right) = nodes.split_at_mut(n_left);
    rcb_recursive(left, coords, rank_start, p_left, owner_of);
    rcb_recursive(right, coords, rank_start + p_left, p_right, owner_of);
}

/// Greedy BFS level-set load-balanced partitioning (used when coordinates are degenerate).
fn greedy_bfs_partition(adj: &[Vec<usize>], num_ranks: usize) -> Vec<usize> {
    let n = adj.len();
    let mut owner_of = vec![usize::MAX; n];
    let mut assigned = 0usize;

    // Exact balanced quotas: first `rem` ranks get `base + 1`, rest get `base`.
    let base = n / num_ranks;
    let rem = n % num_ranks;
    let mut next_seed: Option<usize> = None;

    for rank in 0..num_ranks {
        let quota = base + usize::from(rank < rem);
        let mut count = 0usize;
        let mut queue = VecDeque::new();

        if quota > 0 {
            if let Some(seed) = next_seed.take().filter(|&u| owner_of[u] == usize::MAX) {
                owner_of[seed] = rank;
                queue.push_back(seed);
                count += 1;
                assigned += 1;
            }
        }

        while count < quota && assigned < n {
            if queue.is_empty() {
                // Seed from lowest-degree unassigned node (pseudo-peripheral heuristic).
                let seed = (0..n)
                    .filter(|&u| owner_of[u] == usize::MAX)
                    .min_by_key(|&u| (adj[u].len(), u))
                    .unwrap();
                owner_of[seed] = rank;
                queue.push_back(seed);
                count += 1;
                assigned += 1;
                if count >= quota {
                    break;
                }
            }
            if let Some(u) = queue.pop_front() {
                for &v in &adj[u] {
                    if owner_of[v] == usize::MAX {
                        owner_of[v] = rank;
                        queue.push_back(v);
                        count += 1;
                        assigned += 1;
                        if count >= quota {
                            break;
                        }
                    }
                }
            }
        }

        // Choose an adjacent unassigned boundary node as the seed for the next rank.
        next_seed = None;
        while let Some(u) = queue.pop_front() {
            if let Some(&v) = adj[u].iter().find(|&&w| owner_of[w] == usize::MAX) {
                next_seed = Some(v);
                break;
            }
        }
    }

    // Safety sweep in case any node remained unassigned (cannot happen, defensive).
    for o in &mut owner_of {
        if *o == usize::MAX {
            *o = num_ranks - 1;
        }
    }
    owner_of
}

/// Deterministic cut-reducing boundary refinement that preserves `max_size - min_size <= 1`.
fn refine_boundary_balance(owner_of: &mut [usize], adj: &[Vec<usize>], num_ranks: usize) {
    let n = owner_of.len();
    if num_ranks <= 1 || n <= num_ranks {
        return;
    }
    let min_allowed = n / num_ranks;
    let max_allowed = min_allowed + usize::from(!n.is_multiple_of(num_ranks));
    let mut counts = vec![0usize; num_ranks];
    for &r in owner_of.iter() {
        counts[r] += 1;
    }

    // At most 2 deterministic greedy passes to reduce cross-partition cut without hurting balance.
    for _pass in 0..2 {
        let mut moved = false;
        for u in 0..n {
            let cur = owner_of[u];
            if counts[cur] <= min_allowed {
                continue;
            }
            let mut deg_in_cur = 0usize;
            let mut best_dst = cur;
            let mut best_deg = 0usize;
            for &v in &adj[u] {
                if owner_of[v] == cur {
                    deg_in_cur += 1;
                }
            }
            // Check candidate neighboring ranks.
            for &v in &adj[u] {
                let cand = owner_of[v];
                if cand == cur || counts[cand] >= max_allowed {
                    continue;
                }
                let deg_in_cand = adj[u].iter().filter(|&&w| owner_of[w] == cand).count();
                if deg_in_cand > deg_in_cur
                    && (deg_in_cand > best_deg || (deg_in_cand == best_deg && cand < best_dst))
                {
                    best_deg = deg_in_cand;
                    best_dst = cand;
                }
            }
            if best_dst != cur {
                owner_of[u] = best_dst;
                counts[cur] -= 1;
                counts[best_dst] += 1;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
}

/// Partitions a mesh/DOF graph into `num_ranks` balanced subdomains using Recursive Coordinate
/// Bisection (RCB) + Greedy BFS load-balanced refinement, producing exact [`HaloSchedule`] maps.
pub fn partition_graph_rcb(
    coords: &[[f64; 3]],
    adj: &[Vec<usize>],
    num_ranks: usize,
) -> KernelResult<PartitionMap> {
    if num_ranks == 0 {
        return Err(DiagnosticError::new(
            ErrorDomain::COMM,
            ErrorCode::INVALID_ARGUMENT,
            "partition_graph_rcb requires num_ranks >= 1",
        ));
    }
    let n = coords.len();
    if adj.len() != n {
        return Err(DiagnosticError::new(
            ErrorDomain::COMM,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "partition_graph_rcb coords len ({}) != adj len ({})",
                n,
                adj.len()
            ),
        ));
    }
    for (u, c) in coords.iter().enumerate() {
        if c.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite coordinate at node {}", u),
            ));
        }
    }
    for (u, nbrs) in adj.iter().enumerate() {
        for &v in nbrs {
            if v >= n {
                return Err(DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Adjacency index {} out of range (n={}) at node {}", v, n, u),
                ));
            }
        }
    }

    if n == 0 {
        return build_partition_map(Vec::new(), adj, num_ranks);
    }
    if num_ranks == 1 {
        return build_partition_map(vec![0usize; n], adj, 1);
    }

    // Check if coordinates have non-zero spatial extent; otherwise use Greedy BFS directly.
    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [f64::NEG_INFINITY; 3];
    for c in coords {
        for d in 0..3 {
            min_c[d] = min_c[d].min(c[d]);
            max_c[d] = max_c[d].max(c[d]);
        }
    }
    let has_extent = (0..3).any(|d| (max_c[d] - min_c[d]) > 0.0);

    let mut owner_of = if has_extent {
        let mut nodes: Vec<usize> = (0..n).collect();
        let mut owners = vec![0usize; n];
        rcb_recursive(&mut nodes, coords, 0, num_ranks, &mut owners);
        owners
    } else {
        greedy_bfs_partition(adj, num_ranks)
    };

    refine_boundary_balance(&mut owner_of, adj, num_ranks);
    build_partition_map(owner_of, adj, num_ranks)
}

/// Expands a nodal [`PartitionMap`] into a DOF-level [`PartitionMap`] for multi-DOF meshes
/// (e.g., 3 DOFs/node in 3D linear elasticity), keeping all DOFs of each node co-located on
/// the same rank.
pub fn expand_nodal_partition_to_dofs(
    node_partition: &PartitionMap,
    dofs_per_node: usize,
    dof_adj: &[Vec<usize>],
) -> KernelResult<PartitionMap> {
    if dofs_per_node == 0 {
        return Err(DiagnosticError::new(
            ErrorDomain::COMM,
            ErrorCode::INVALID_ARGUMENT,
            "dofs_per_node must be >= 1",
        ));
    }
    let expected_dofs = node_partition.total_dofs * dofs_per_node;
    if dof_adj.len() != expected_dofs {
        return Err(DiagnosticError::new(
            ErrorDomain::COMM,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "dof_adj len ({}) != node_partition.total_dofs * dofs_per_node ({})",
                dof_adj.len(),
                expected_dofs
            ),
        ));
    }
    let mut owner_of = Vec::with_capacity(expected_dofs);
    for &node_rank in &node_partition.owner_of {
        for _ in 0..dofs_per_node {
            owner_of.push(node_rank);
        }
    }
    build_partition_map(owner_of, dof_adj, node_partition.num_ranks)
}

// ============================================================================
// Distributed Sparse Matrix, Halo Exchange, SpMV, and Distributed PCG
// ============================================================================

/// Explicit halo exchange wrapper verifying [`HaloSchedule`] consistency with
/// [`PartitionedIndexMap`] and invoking [`CommBackend::halo_exchange_f64`].
pub fn exchange_halo(
    comm: &dyn CommBackend,
    schedule: &HaloSchedule,
    map: &PartitionedIndexMap,
    local_values: &mut [f64],
) -> KernelResult<()> {
    if schedule.rank != comm.rank() || schedule.num_ranks != comm.size() {
        return Err(DiagnosticError::new(
            ErrorDomain::COMM,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "HaloSchedule (rank={}, size={}) does not match communicator (rank={}, size={})",
                schedule.rank,
                schedule.num_ranks,
                comm.rank(),
                comm.size()
            ),
        ));
    }
    if map.owned_len() != schedule.owned_len() || map.ghost_len() != schedule.ghost_len() {
        return Err(DiagnosticError::new(
            ErrorDomain::COMM,
            ErrorCode::INVALID_ARGUMENT,
            "HaloSchedule dimensions do not match PartitionedIndexMap",
        ));
    }
    comm.halo_exchange_f64(map, local_values)
}

/// Per-rank slice of a globally distributed sparse matrix (`owned_len x total_len`),
/// storing complete owned rows (with owned + ghost column indices) plus the local owned-owned
/// diagonal block `A_rr` for local block-Jacobi / local SA-AMG preconditioning.
#[derive(Debug, Clone)]
pub struct DistributedCscMatrix {
    index_map: PartitionedIndexMap,
    halo_schedule: HaloSchedule,
    /// Complete local rows (`0..owned_len`) in CSR over local columns `0..total_len`.
    row_ptrs: Vec<usize>,
    col_indices: Vec<usize>,
    values: Vec<f64>,
    /// Diagonal entries for owned rows (`len == owned_len`).
    local_diag: Vec<f64>,
    /// Local owned-owned SPD diagonal block `A_rr` (`owned_len x owned_len`) in CSC.
    local_owned_block: CscMatrix,
}

impl DistributedCscMatrix {
    /// Distributes a global `CscMatrix` (`SymmetricLower`, `SymmetricUpper`, or `General`)
    /// onto `rank` according to `partition`.
    pub fn from_global_csc(
        global: &CscMatrix,
        partition: &PartitionMap,
        rank: usize,
    ) -> KernelResult<Self> {
        if global.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!(
                    "DistributedCscMatrix supports CPU only, got {:?}",
                    global.device()
                ),
            ));
        }
        let n = global.nrows();
        if n != global.ncols() || n != partition.total_dofs {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_SPARSE_MATRIX,
                format!(
                    "Global matrix {}x{} does not match partition total_dofs {}",
                    n,
                    global.ncols(),
                    partition.total_dofs
                ),
            ));
        }

        let halo_schedule = partition
            .halo_schedules
            .get(rank)
            .ok_or_else(|| {
                DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Invalid rank {} for {} ranks", rank, partition.num_ranks),
                )
            })?
            .clone();
        let index_map = halo_schedule.to_index_map()?;
        let owned_len = index_map.owned_len();

        let expanded;
        let full = if global.storage() == MatrixStorage::General {
            global
        } else {
            expanded = global.expand_to_general()?;
            &expanded
        };
        let csr = full.to_csr()?;

        let mut row_ptrs = Vec::with_capacity(owned_len + 1);
        row_ptrs.push(0usize);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();
        let mut local_diag = vec![0.0_f64; owned_len];
        let mut block_triplets = Vec::new();

        for (local_row, &global_row) in index_map.owned_global_ids().iter().enumerate() {
            let mut row_entries: Vec<(usize, f64)> = Vec::new();
            for idx in csr.row_ptrs()[global_row]..csr.row_ptrs()[global_row + 1] {
                let global_col = csr.col_indices()[idx];
                let val = csr.values()[idx];
                let local_col = index_map.local_id(global_col).ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::COMM,
                        ErrorCode::COMM_ERROR,
                        format!(
                            "Column {} in owned row {} missing from rank {} PartitionedIndexMap (incomplete adjacency?)",
                            global_col, global_row, rank
                        ),
                    )
                })?;
                if local_col == local_row {
                    local_diag[local_row] = val;
                }
                if local_col < owned_len {
                    block_triplets.push((local_row, local_col, val));
                }
                row_entries.push((local_col, val));
            }
            row_entries.sort_unstable_by_key(|&(c, _)| c);
            for (c, v) in row_entries {
                col_indices.push(c);
                values.push(v);
            }
            row_ptrs.push(col_indices.len());
        }

        let local_owned_block = CscMatrix::from_triplets(
            owned_len,
            owned_len,
            MatrixStorage::General,
            &block_triplets,
        )?;

        Ok(Self {
            index_map,
            halo_schedule,
            row_ptrs,
            col_indices,
            values,
            local_diag,
            local_owned_block,
        })
    }

    /// True distributed local assembly constructor: builds this rank's `DistributedCscMatrix`
    /// purely from locally assembled `(global_row, global_col, value)` triplets touching
    /// `owned_global_ids`, with **ZERO global matrix allocation** on any rank.
    ///
    /// Duplicate `(global_row, global_col)` contributions (standard in FEM/FVM element assembly)
    /// are automatically summed. Off-rank column indices are discovered as ghosts via
    /// `owner_of_global` and packed into `PartitionedIndexMap` for `MpiComm`.
    pub fn from_local_triplets<F>(
        rank: usize,
        num_ranks: usize,
        mut owned_global_ids: Vec<usize>,
        owner_of_global: F,
        local_triplets: &[(usize, usize, f64)],
    ) -> KernelResult<Self>
    where
        F: Fn(usize) -> usize,
    {
        if num_ranks == 0 || rank >= num_ranks {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::INVALID_ARGUMENT,
                format!("Invalid rank {rank} for num_ranks {num_ranks}"),
            ));
        }
        owned_global_ids.sort_unstable();
        owned_global_ids.dedup();
        let owned_len = owned_global_ids.len();

        let mut owned_map: HashMap<usize, usize> = HashMap::with_capacity(owned_len * 2);
        for (loc, &gid) in owned_global_ids.iter().enumerate() {
            owned_map.insert(gid, loc);
        }

        // Collect all off-rank ghost columns referenced by owned rows.
        let mut ghost_set: BTreeSet<usize> = BTreeSet::new();
        for &(gr, gc, val) in local_triplets {
            if !val.is_finite() {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("Non-finite triplet value ({val}) at ({gr}, {gc}) on rank {rank}"),
                ));
            }
            if !owned_map.contains_key(&gr) {
                return Err(DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::COMM_ERROR,
                    format!("Local triplet row {gr} is not owned by rank {rank}"),
                ));
            }
            if !owned_map.contains_key(&gc) {
                ghost_set.insert(gc);
            }
        }

        let ghost_global_ids: Vec<usize> = ghost_set.into_iter().collect();
        let mut ghost_owners = Vec::with_capacity(ghost_global_ids.len());
        let mut recv_from: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        let mut ghost_map: HashMap<usize, usize> = HashMap::with_capacity(ghost_global_ids.len() * 2);

        for (gi, &gid) in ghost_global_ids.iter().enumerate() {
            let owner = owner_of_global(gid);
            if owner >= num_ranks || owner == rank {
                return Err(DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::COMM_ERROR,
                    format!("Invalid ghost owner {owner} for global DOF {gid} on rank {rank}"),
                ));
            }
            let local_col = owned_len + gi;
            ghost_owners.push(owner);
            ghost_map.insert(gid, local_col);
            recv_from.entry(owner).or_default().push((local_col, gid));
        }

        let halo_schedule = HaloSchedule {
            rank,
            num_ranks,
            owned_global_ids,
            ghost_global_ids,
            ghost_owners,
            recv_from,
            send_to: BTreeMap::new(),
        };
        let index_map = halo_schedule.to_index_map()?;

        // Group and sum duplicate column entries per owned local row.
        let mut rows_raw: Vec<Vec<(usize, f64)>> = vec![Vec::new(); owned_len];
        for &(gr, gc, val) in local_triplets {
            let lr = owned_map[&gr];
            let lc = owned_map
                .get(&gc)
                .copied()
                .or_else(|| ghost_map.get(&gc).copied())
                .expect("column discovered above");
            rows_raw[lr].push((lc, val));
        }

        let mut row_ptrs = Vec::with_capacity(owned_len + 1);
        row_ptrs.push(0usize);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();
        let mut local_diag = vec![0.0_f64; owned_len];
        let mut block_triplets = Vec::new();

        for (lr, mut entries) in rows_raw.into_iter().enumerate() {
            entries.sort_unstable_by_key(|&(c, _)| c);
            let mut merged: Vec<(usize, f64)> = Vec::with_capacity(entries.len());
            for (c, v) in entries {
                if let Some(last) = merged.last_mut() {
                    if last.0 == c {
                        last.1 += v;
                        continue;
                    }
                }
                merged.push((c, v));
            }
            for (c, v) in merged {
                if c == lr {
                    local_diag[lr] = v;
                }
                if c < owned_len {
                    block_triplets.push((lr, c, v));
                }
                col_indices.push(c);
                values.push(v);
            }
            row_ptrs.push(col_indices.len());
        }

        let local_owned_block = CscMatrix::from_triplets(
            owned_len,
            owned_len,
            MatrixStorage::General,
            &block_triplets,
        )?;

        Ok(Self {
            index_map,
            halo_schedule,
            row_ptrs,
            col_indices,
            values,
            local_diag,
            local_owned_block,
        })
    }

    pub fn index_map(&self) -> &PartitionedIndexMap {
        &self.index_map
    }

    pub fn halo_schedule(&self) -> &HaloSchedule {
        &self.halo_schedule
    }

    pub fn owned_len(&self) -> usize {
        self.index_map.owned_len()
    }

    pub fn ghost_len(&self) -> usize {
        self.index_map.ghost_len()
    }

    pub fn total_len(&self) -> usize {
        self.index_map.total_len()
    }

    pub fn local_diagonal(&self) -> &[f64] {
        &self.local_diag
    }

    pub fn local_owned_block(&self) -> &CscMatrix {
        &self.local_owned_block
    }

    /// Scatters a global vector into this rank's local buffer (`owned` filled, `ghost` zeroed).
    pub fn scatter_vector(&self, global: &[f64]) -> KernelResult<Vec<f64>> {
        let mut local = vec![0.0_f64; self.total_len()];
        for (loc, &gid) in self.index_map.owned_global_ids().iter().enumerate() {
            let &v = global.get(gid).ok_or_else(|| {
                DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Global index {} out of range for vector len {}", gid, global.len()),
                )
            })?;
            local[loc] = v;
        }
        Ok(local)
    }

    /// Reassembles a global vector from every rank's `(rank, local_owned_slice)` output.
    pub fn gather_global_vector(
        partition: &PartitionMap,
        rank_locals: &[(usize, Vec<f64>)],
    ) -> KernelResult<Vec<f64>> {
        let mut global = vec![0.0_f64; partition.total_dofs];
        let mut seen = vec![false; partition.total_dofs];
        for (rank, local) in rank_locals {
            let owned = partition.rank_owned.get(*rank).ok_or_else(|| {
                DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Invalid rank {} in gather_global_vector", rank),
                )
            })?;
            if local.len() < owned.len() {
                return Err(DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Rank {} local vector len {} < owned len {}",
                        rank,
                        local.len(),
                        owned.len()
                    ),
                ));
            }
            for (loc, &gid) in owned.iter().enumerate() {
                global[gid] = local[loc];
                seen[gid] = true;
            }
        }
        if let Some(missing) = seen.iter().position(|&s| !s) {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::COMM_ERROR,
                format!("Missing global DOF {} during gather_global_vector", missing),
            ));
        }
        Ok(global)
    }
}

/// Executes a distributed sparse matrix-vector product `y = A * x` across `P` ranks:
/// 1. Refreshes ghost entries of `x_local` via [`exchange_halo`].
/// 2. Computes `y_local[0..owned_len] = A_local * x_local[0..total_len]` (zeroing ghost slots of `y_local`).
pub fn distributed_spmv(
    comm: &dyn CommBackend,
    mat: &DistributedCscMatrix,
    x_local: &mut [f64],
    y_local: &mut [f64],
) -> KernelResult<()> {
    let total = mat.total_len();
    let owned = mat.owned_len();
    if x_local.len() != total || y_local.len() != total {
        return Err(DiagnosticError::new(
            ErrorDomain::COMM,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "distributed_spmv buffer mismatch: expected total_len {}, got x={}, y={}",
                total,
                x_local.len(),
                y_local.len()
            ),
        ));
    }

    exchange_halo(comm, mat.halo_schedule(), mat.index_map(), x_local)?;

    for i in 0..owned {
        let mut acc = 0.0_f64;
        for idx in mat.row_ptrs[i]..mat.row_ptrs[i + 1] {
            acc += mat.values[idx] * x_local[mat.col_indices[idx]];
        }
        y_local[i] = acc;
    }
    for v in &mut y_local[owned..total] {
        *v = 0.0;
    }
    Ok(())
}

/// Local SPD block preconditioner option for [`distributed_pcg`].
///
/// Every variant defines a block-diagonal SPD preconditioner `M = diag(M_0, ..., M_{P-1})`
/// requiring zero extra communication while staying strictly SPD globally for PCG.
#[derive(Debug, Clone)]
pub enum DistributedPreconditioner {
    /// Identity (`M = I`).
    Identity,
    /// Point-Jacobi (`M = diag(A)`).
    Jacobi,
    /// Block-Jacobi with local SA-AMG V-cycle on each rank's owned diagonal block `A_rr`.
    LocalAmg(AmgConfig),
}

enum BuiltLocalPrecond {
    Identity,
    Jacobi(Vec<f64>),
    LocalAmg(AmgPrecondPlugin),
}

impl BuiltLocalPrecond {
    fn build(kind: &DistributedPreconditioner, mat: &DistributedCscMatrix) -> KernelResult<Self> {
        match kind {
            DistributedPreconditioner::Identity => Ok(Self::Identity),
            DistributedPreconditioner::Jacobi => {
                let mut inv_d = Vec::with_capacity(mat.owned_len());
                for (i, &d) in mat.local_diagonal().iter().enumerate() {
                    if !d.is_finite() || d <= 0.0 {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::NUMERICAL_FAILURE,
                            format!(
                                "Distributed Jacobi requires strictly positive diagonal, got {} at local row {}",
                                d, i
                            ),
                        ));
                    }
                    inv_d.push(1.0 / d);
                }
                Ok(Self::Jacobi(inv_d))
            }
            DistributedPreconditioner::LocalAmg(cfg) => {
                let amg = AmgPrecondPlugin::try_from_csc(mat.local_owned_block(), cfg.clone())?;
                Ok(Self::LocalAmg(amg))
            }
        }
    }

    fn apply_owned(&self, r_owned: &[f64], z_owned: &mut [f64]) -> KernelResult<()> {
        match self {
            Self::Identity => {
                z_owned.copy_from_slice(r_owned);
                Ok(())
            }
            Self::Jacobi(inv_d) => {
                for i in 0..r_owned.len() {
                    z_owned[i] = r_owned[i] * inv_d[i];
                }
                Ok(())
            }
            Self::LocalAmg(amg) => amg.apply(r_owned, z_owned),
        }
    }
}

/// Distributed Preconditioned Conjugate Gradient (`PCG`) across `P` ranks over `CommBackend`.
///
/// - Uses explicit halo exchanges inside [`distributed_spmv`] at every iteration.
/// - Uses `global_dot_f64` (`all_reduce_sum_f64` strictly over owned entries — ghosts are never
///   double-counted).
/// - Exchanges halos on `x_local` upon completion so both owned and ghost entries are valid.
pub fn distributed_pcg(
    comm: &dyn CommBackend,
    mat: &DistributedCscMatrix,
    precond: &DistributedPreconditioner,
    rhs_local: &[f64],
    x_local: &mut [f64],
    tol: f64,
    max_iters: usize,
) -> KernelResult<IterativeSolveStats> {
    let owned = mat.owned_len();
    let total = mat.total_len();
    if rhs_local.len() != total || x_local.len() != total {
        return Err(DiagnosticError::new(
            ErrorDomain::COMM,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "distributed_pcg buffer mismatch: expected total_len {}, got rhs={}, x={}",
                total,
                rhs_local.len(),
                x_local.len()
            ),
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!("distributed_pcg tol must be finite and > 0, got {}", tol),
        ));
    }
    if rhs_local[..owned].iter().any(|v| !v.is_finite())
        || x_local[..owned].iter().any(|v| !v.is_finite())
    {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            "Non-finite input vector in distributed_pcg",
        ));
    }

    let map = mat.index_map();
    let pc = BuiltLocalPrecond::build(precond, mat)?;

    let b_norm = global_dot_f64(comm, map, rhs_local, rhs_local)?.sqrt();
    if b_norm == 0.0 {
        x_local.fill(0.0);
        return Ok(IterativeSolveStats {
            iterations: 0,
            final_residual: 0.0,
            converged: true,
        });
    }

    // r = b - A * x
    let mut ax = vec![0.0_f64; total];
    distributed_spmv(comm, mat, x_local, &mut ax)?;
    let mut r = vec![0.0_f64; total];
    for i in 0..owned {
        r[i] = rhs_local[i] - ax[i];
    }

    let init_res = global_dot_f64(comm, map, &r, &r)?.sqrt();
    if init_res / b_norm <= tol {
        exchange_halo(comm, mat.halo_schedule(), map, x_local)?;
        return Ok(IterativeSolveStats {
            iterations: 0,
            final_residual: init_res / b_norm,
            converged: true,
        });
    }

    let mut z = vec![0.0_f64; total];
    pc.apply_owned(&r[..owned], &mut z[..owned])?;

    let mut p = z.clone();
    let mut ap = vec![0.0_f64; total];
    let mut rz = global_dot_f64(comm, map, &r, &z)?;

    let mut last_rel_res = init_res / b_norm;
    for iter in 1..=max_iters {
        distributed_spmv(comm, mat, &mut p, &mut ap)?;
        let pap = global_dot_f64(comm, map, &p, &ap)?;
        if !pap.is_finite() || pap <= 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "distributed_pcg breakdown at iter {}: p^T A p = {} (matrix not SPD)",
                    iter, pap
                ),
            ));
        }

        let alpha = rz / pap;
        for i in 0..owned {
            x_local[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }

        let r_norm = global_dot_f64(comm, map, &r, &r)?.sqrt();
        last_rel_res = r_norm / b_norm;
        if !last_rel_res.is_finite() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite residual in distributed_pcg at iter {}", iter),
            ));
        }
        if last_rel_res <= tol {
            exchange_halo(comm, mat.halo_schedule(), map, x_local)?;
            return Ok(IterativeSolveStats {
                iterations: iter,
                final_residual: last_rel_res,
                converged: true,
            });
        }

        pc.apply_owned(&r[..owned], &mut z[..owned])?;
        let rz_new = global_dot_f64(comm, map, &r, &z)?;
        let beta = rz_new / rz;
        for i in 0..owned {
            p[i] = z[i] + beta * p[i];
        }
        rz = rz_new;
    }

    exchange_halo(comm, mat.halo_schedule(), map, x_local)?;
    Ok(IterativeSolveStats {
        iterations: max_iters,
        final_residual: last_rel_res,
        converged: false,
    })
}

#[cfg(test)]
mod tests {
    use std::thread;

    use super::*;

    fn grid_2d_poisson(nx: usize, ny: usize) -> (Vec<[f64; 3]>, CscMatrix) {
        let n = nx * ny;
        let mut coords = Vec::with_capacity(n);
        let mut triplets = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let id = iy * nx + ix;
                coords.push([ix as f64, iy as f64, 0.0]);
                triplets.push((id, id, 4.0));
                if ix + 1 < nx {
                    triplets.push((iy * nx + (ix + 1), id, -1.0));
                }
                if iy + 1 < ny {
                    triplets.push(((iy + 1) * nx + ix, id, -1.0));
                }
            }
        }
        let mat = CscMatrix::from_triplets(n, n, MatrixStorage::SymmetricLower, &triplets).unwrap();
        (coords, mat)
    }

    #[test]
    fn rcb_partition_balance_and_halo_conservation() {
        let (coords, mat) = grid_2d_poisson(10, 10);
        let adj = adjacency_from_csc(&mat).unwrap();
        let part = partition_graph_rcb(&coords, &adj, 4).unwrap();
        part.verify_halo_conservation().unwrap();
        assert_eq!(part.total_dofs, 100);
        for owned in &part.rank_owned {
            assert_eq!(owned.len(), 25);
        }
        assert!((part.load_imbalance() - 1.0).abs() < 1e-12);
        // 10x10 grid split into 4 quadrants has exact cut 10 + 10 = 20 edges!
        assert!(part.edge_cut(&adj) <= 24, "edge_cut={}", part.edge_cut(&adj));
    }

    #[test]
    fn distributed_spmv_and_pcg_4_ranks_match_serial_exactly() {
        let (coords, mat) = grid_2d_poisson(12, 12);
        let adj = adjacency_from_csc(&mat).unwrap();
        let part = partition_graph_rcb(&coords, &adj, 4).unwrap();
        let n = mat.nrows();

        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.19).sin() + 1.0).collect();
        let mut b = vec![0.0_f64; n];
        mat.spmv(&x_true, &mut b).unwrap();

        let world = MockMultiRankComm::new_world(4).unwrap();
        let handles: Vec<_> = world
            .into_iter()
            .map(|comm| {
                let r = comm.rank();
                let dmat = DistributedCscMatrix::from_global_csc(&mat, &part, r).unwrap();
                let b_loc = dmat.scatter_vector(&b).unwrap();
                let mut x_probe = dmat.scatter_vector(&x_true).unwrap();
                thread::spawn(move || {
                    // 1. Verify distributed_spmv matches serial A * x_true == b.
                    let mut y_loc = vec![0.0_f64; dmat.total_len()];
                    distributed_spmv(&comm, &dmat, &mut x_probe, &mut y_loc).unwrap();
                    for i in 0..dmat.owned_len() {
                        assert!(
                            (y_loc[i] - b_loc[i]).abs() < 1e-13,
                            "rank {} spmv mismatch at {}: {} vs {}",
                            r,
                            i,
                            y_loc[i],
                            b_loc[i]
                        );
                    }

                    // 2. Solve via 4-rank distributed_pcg with local SA-AMG preconditioning.
                    let mut x_sol = vec![0.0_f64; dmat.total_len()];
                    let stats = distributed_pcg(
                        &comm,
                        &dmat,
                        &DistributedPreconditioner::LocalAmg(AmgConfig::default()),
                        &b_loc,
                        &mut x_sol,
                        1e-12,
                        500,
                    )
                    .unwrap();
                    assert!(stats.converged, "rank {} did not converge: {:?}", r, stats);
                    (r, x_sol, stats)
                })
            })
            .collect();

        let mut rank_results = Vec::new();
        for h in handles {
            let (r, x_sol, _stats) = h.join().unwrap();
            rank_results.push((r, x_sol));
        }

        let x_global = DistributedCscMatrix::gather_global_vector(&part, &rank_results).unwrap();
        let max_err = x_global
            .iter()
            .zip(x_true.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-10,
            "4-rank distributed_pcg max error {} >= 1e-10",
            max_err
        );
    }

    #[test]
    fn greedy_bfs_fallback_for_degenerate_coordinates() {
        let (_coords, mat) = grid_2d_poisson(8, 8);
        let adj = adjacency_from_csc(&mat).unwrap();
        let deg_coords = vec![[0.0, 0.0, 0.0]; 64];
        let part = partition_graph_rcb(&deg_coords, &adj, 4).unwrap();
        part.verify_halo_conservation().unwrap();
        assert!((part.load_imbalance() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn from_local_triplets_assembles_without_global_matrix_and_sums_duplicates() {
        // 4-node 1D bar partitioned across 2 ranks: rank 0 owns {0, 1}, rank 1 owns {2, 3}.
        // Supply split/duplicate triplets as in element-by-element FEM assembly.
        let r0 = DistributedCscMatrix::from_local_triplets(
            0,
            2,
            vec![0, 1],
            |g| usize::from(g >= 2),
            &[
                (0, 0, 2.0),
                (0, 1, -1.0),
                (1, 0, -1.0),
                (1, 1, 1.0),
                (1, 1, 1.0), // duplicate summed -> 2.0
                (1, 2, -1.0),
            ],
        )
        .unwrap();
        assert_eq!(r0.owned_len(), 2);
        assert_eq!(r0.ghost_len(), 1);
        assert_eq!(r0.local_diagonal(), &[2.0, 2.0]);
        assert_eq!(r0.index_map().ghost_global_ids(), &[2]);
    }
}
