//! Partitioned index map and communication backends (`SerialComm`, `MockMultiRank`).
//!
//! Global norms and reductions operate exclusively over `owned` indices via
//! `CommBackend::all_reduce_*`, guaranteeing ghost entries are never double-counted.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Barrier, Mutex};

use crate::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

/// Maps local partition indices (`0..owned_len` owned, `owned_len..total_len` ghost)
/// to global indices and ghost owner partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionedIndexMap {
    partition: usize,
    size: usize,
    owned_global_ids: Vec<usize>,
    ghost_global_ids: Vec<usize>,
    ghost_owners: Vec<usize>,
    global_to_local: HashMap<usize, usize>,
}

impl PartitionedIndexMap {
    /// Creates a single-partition map where all indices `0..len` are owned locally.
    pub fn serial(len: usize) -> Self {
        let owned_global_ids: Vec<usize> = (0..len).collect();
        let global_to_local: HashMap<usize, usize> = (0..len).map(|i| (i, i)).collect();
        Self {
            partition: 0,
            size: 1,
            owned_global_ids,
            ghost_global_ids: Vec::new(),
            ghost_owners: Vec::new(),
            global_to_local,
        }
    }

    /// Validates and constructs a multi-partition index map.
    ///
    /// `ghost_entries` contains `(global_id, owner_partition)` pairs.
    pub fn try_new(
        partition: usize,
        size: usize,
        owned_global_ids: Vec<usize>,
        ghost_entries: Vec<(usize, usize)>,
    ) -> KernelResult<Self> {
        if size == 0 || partition >= size {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::INVALID_ARGUMENT,
                format!("Invalid partition {} for world size {}", partition, size),
            ));
        }

        let mut seen = HashSet::with_capacity(owned_global_ids.len() + ghost_entries.len());
        let mut global_to_local = HashMap::with_capacity(owned_global_ids.len() + ghost_entries.len());

        for (local, &gid) in owned_global_ids.iter().enumerate() {
            if !seen.insert(gid) {
                return Err(DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Duplicate owned global index {}", gid),
                ));
            }
            global_to_local.insert(gid, local);
        }

        let owned_len = owned_global_ids.len();
        let mut ghost_global_ids = Vec::with_capacity(ghost_entries.len());
        let mut ghost_owners = Vec::with_capacity(ghost_entries.len());

        for (offset, (gid, owner)) in ghost_entries.into_iter().enumerate() {
            if owner >= size || owner == partition {
                return Err(DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Ghost index {} has invalid owner {} (self={}, size={})",
                        gid, owner, partition, size
                    ),
                ));
            }
            if !seen.insert(gid) {
                return Err(DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Ghost global index {} duplicates an owned or prior ghost index", gid),
                ));
            }
            ghost_global_ids.push(gid);
            ghost_owners.push(owner);
            global_to_local.insert(gid, owned_len + offset);
        }

        Ok(Self {
            partition,
            size,
            owned_global_ids,
            ghost_global_ids,
            ghost_owners,
            global_to_local,
        })
    }

    pub fn partition(&self) -> usize {
        self.partition
    }

    pub fn world_size(&self) -> usize {
        self.size
    }

    pub fn owned_len(&self) -> usize {
        self.owned_global_ids.len()
    }

    pub fn ghost_len(&self) -> usize {
        self.ghost_global_ids.len()
    }

    pub fn total_len(&self) -> usize {
        self.owned_len() + self.ghost_len()
    }

    pub fn is_owned_local(&self, local_idx: usize) -> bool {
        local_idx < self.owned_len()
    }

    pub fn is_ghost_local(&self, local_idx: usize) -> bool {
        local_idx >= self.owned_len() && local_idx < self.total_len()
    }

    pub fn owned_global_ids(&self) -> &[usize] {
        &self.owned_global_ids
    }

    pub fn ghost_global_ids(&self) -> &[usize] {
        &self.ghost_global_ids
    }

    pub fn ghost_owners(&self) -> &[usize] {
        &self.ghost_owners
    }

    pub fn global_id(&self, local_idx: usize) -> Option<usize> {
        if local_idx < self.owned_len() {
            Some(self.owned_global_ids[local_idx])
        } else {
            self.ghost_global_ids
                .get(local_idx - self.owned_len())
                .copied()
        }
    }

    pub fn local_id(&self, global_id: usize) -> Option<usize> {
        self.global_to_local.get(&global_id).copied()
    }

    /// Returns the owned prefix slice of a local vector of length `total_len()`.
    pub fn owned_slice<'a, T>(&self, local_vec: &'a [T]) -> KernelResult<&'a [T]> {
        if local_vec.len() != self.total_len() {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Local vector length {} does not match PartitionedIndexMap total_len {}",
                    local_vec.len(),
                    self.total_len()
                ),
            ));
        }
        Ok(&local_vec[..self.owned_len()])
    }
}

/// Communication abstraction threaded through numerical operators.
pub trait CommBackend: Send + Sync {
    fn rank(&self) -> usize;
    fn size(&self) -> usize;
    fn barrier(&self) -> KernelResult<()>;
    fn all_reduce_sum_f64(&self, local: f64) -> KernelResult<f64>;
    fn all_reduce_max_f64(&self, local: f64) -> KernelResult<f64>;
    fn all_reduce_sum_slice(&self, local: &[f64]) -> KernelResult<Vec<f64>>;
    fn halo_exchange_f64(
        &self,
        map: &PartitionedIndexMap,
        local_values: &mut [f64],
    ) -> KernelResult<()>;
}

/// Global inner product over owned entries only (ghosts are never double-counted).
pub fn global_dot_f64(
    comm: &dyn CommBackend,
    map: &PartitionedIndexMap,
    a: &[f64],
    b: &[f64],
) -> KernelResult<f64> {
    let a_owned = map.owned_slice(a)?;
    let b_owned = map.owned_slice(b)?;
    let local_sum: f64 = a_owned.iter().zip(b_owned.iter()).map(|(x, y)| x * y).sum();
    comm.all_reduce_sum_f64(local_sum)
}

/// Global Euclidean norm over owned entries only.
pub fn global_norm_l2_f64(
    comm: &dyn CommBackend,
    map: &PartitionedIndexMap,
    a: &[f64],
) -> KernelResult<f64> {
    Ok(global_dot_f64(comm, map, a, a)?.sqrt())
}

fn max_propagate_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Global infinity norm over owned entries only. Propagates `NaN` rather than dropping it.
pub fn global_norm_inf_f64(
    comm: &dyn CommBackend,
    map: &PartitionedIndexMap,
    a: &[f64],
) -> KernelResult<f64> {
    let a_owned = map.owned_slice(a)?;
    let local_max = a_owned
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, max_propagate_nan);
    comm.all_reduce_max_f64(local_max)
}

/// Single-partition serial communicator (zero overhead).
#[derive(Debug, Default, Clone, Copy)]
pub struct SerialComm;

impl CommBackend for SerialComm {
    fn rank(&self) -> usize {
        0
    }

    fn size(&self) -> usize {
        1
    }

    fn barrier(&self) -> KernelResult<()> {
        Ok(())
    }

    fn all_reduce_sum_f64(&self, local: f64) -> KernelResult<f64> {
        Ok(local)
    }

    fn all_reduce_max_f64(&self, local: f64) -> KernelResult<f64> {
        Ok(local)
    }

    fn all_reduce_sum_slice(&self, local: &[f64]) -> KernelResult<Vec<f64>> {
        Ok(local.to_vec())
    }

    fn halo_exchange_f64(
        &self,
        map: &PartitionedIndexMap,
        local_values: &mut [f64],
    ) -> KernelResult<()> {
        if local_values.len() != map.total_len() {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "halo_exchange buffer length {} != map total_len {}",
                    local_values.len(),
                    map.total_len()
                ),
            ));
        }
        if map.ghost_len() != 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::COMM_ERROR,
                "SerialComm cannot exchange non-empty ghost entries",
            ));
        }
        Ok(())
    }
}

struct MockSharedState {
    scalar_slots: Vec<f64>,
    slice_slots: Vec<Vec<f64>>,
    halo_table: HashMap<(usize, usize), f64>, // (owner_partition, global_id) -> value
}

/// In-memory multi-partition communicator for testing Halo exchange and collective reductions.
#[derive(Clone)]
pub struct MockMultiRank {
    partition: usize,
    size: usize,
    barrier: Arc<Barrier>,
    shared: Arc<Mutex<MockSharedState>>,
}

impl MockMultiRank {
    /// Creates a synchronized in-memory world of `size` partitions (`0..size`).
    pub fn new_world(size: usize) -> KernelResult<Vec<Self>> {
        if size == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::INVALID_ARGUMENT,
                "MockMultiRank world size must be >= 1",
            ));
        }
        let barrier = Arc::new(Barrier::new(size));
        let shared = Arc::new(Mutex::new(MockSharedState {
            scalar_slots: vec![0.0; size],
            slice_slots: vec![Vec::new(); size],
            halo_table: HashMap::new(),
        }));
        Ok((0..size)
            .map(|partition| Self {
                partition,
                size,
                barrier: Arc::clone(&barrier),
                shared: Arc::clone(&shared),
            })
            .collect())
    }
}

impl CommBackend for MockMultiRank {
    fn rank(&self) -> usize {
        self.partition
    }

    fn size(&self) -> usize {
        self.size
    }

    fn barrier(&self) -> KernelResult<()> {
        self.barrier.wait();
        Ok(())
    }

    fn all_reduce_sum_f64(&self, local: f64) -> KernelResult<f64> {
        {
            let mut guard = self.shared.lock().expect("mock comm mutex poisoned");
            guard.scalar_slots[self.partition] = local;
        }
        self.barrier.wait();
        let sum = {
            let guard = self.shared.lock().expect("mock comm mutex poisoned");
            // Deterministic partition-order summation.
            guard.scalar_slots.iter().copied().sum::<f64>()
        };
        self.barrier.wait();
        Ok(sum)
    }

    fn all_reduce_max_f64(&self, local: f64) -> KernelResult<f64> {
        {
            let mut guard = self.shared.lock().expect("mock comm mutex poisoned");
            guard.scalar_slots[self.partition] = local;
        }
        self.barrier.wait();
        let max_val = {
            let guard = self.shared.lock().expect("mock comm mutex poisoned");
            guard
                .scalar_slots
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, max_propagate_nan)
        };
        self.barrier.wait();
        Ok(max_val)
    }

    fn all_reduce_sum_slice(&self, local: &[f64]) -> KernelResult<Vec<f64>> {
        {
            let mut guard = self.shared.lock().expect("mock comm mutex poisoned");
            guard.slice_slots[self.partition] = local.to_vec();
        }
        self.barrier.wait();
        let result = {
            let guard = self.shared.lock().expect("mock comm mutex poisoned");
            let expected_len = guard.slice_slots[0].len();
            if guard.slice_slots.iter().any(|s| s.len() != expected_len) {
                Err(DiagnosticError::new(
                    ErrorDomain::COMM,
                    ErrorCode::COMM_ERROR,
                    "Mismatched slice lengths across partitions in all_reduce_sum_slice",
                ))
            } else {
                let mut acc = vec![0.0; expected_len];
                for s in &guard.slice_slots {
                    for (dst, &src) in acc.iter_mut().zip(s.iter()) {
                        *dst += src;
                    }
                }
                Ok(acc)
            }
        };
        self.barrier.wait();
        result
    }

    fn halo_exchange_f64(
        &self,
        map: &PartitionedIndexMap,
        local_values: &mut [f64],
    ) -> KernelResult<()> {
        if map.partition() != self.partition || map.world_size() != self.size {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::INVALID_ARGUMENT,
                "PartitionedIndexMap does not match MockMultiRank partition/world size",
            ));
        }
        if local_values.len() != map.total_len() {
            return Err(DiagnosticError::new(
                ErrorDomain::COMM,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "halo_exchange buffer length {} != map total_len {}",
                    local_values.len(),
                    map.total_len()
                ),
            ));
        }

        // Phase 1: publish owned entries.
        {
            let mut guard = self.shared.lock().expect("mock comm mutex poisoned");
            for (local_idx, &gid) in map.owned_global_ids().iter().enumerate() {
                guard
                    .halo_table
                    .insert((self.partition, gid), local_values[local_idx]);
            }
        }
        self.barrier.wait();

        // Phase 2: fetch ghost entries from their owners.
        let fetch_res = {
            let guard = self.shared.lock().expect("mock comm mutex poisoned");
            let owned_len = map.owned_len();
            let mut err = None;
            for (g_idx, (&gid, &owner)) in map
                .ghost_global_ids()
                .iter()
                .zip(map.ghost_owners().iter())
                .enumerate()
            {
                match guard.halo_table.get(&(owner, gid)) {
                    Some(&val) => local_values[owned_len + g_idx] = val,
                    None => {
                        err = Some(DiagnosticError::new(
                            ErrorDomain::COMM,
                            ErrorCode::COMM_ERROR,
                            format!(
                                "Missing ghost value for global id {} from owner partition {}",
                                gid, owner
                            ),
                        ));
                        break;
                    }
                }
            }
            err
        };

        self.barrier.wait();
        if self.partition == 0 {
            let mut guard = self.shared.lock().expect("mock comm mutex poisoned");
            guard.halo_table.clear();
        }
        self.barrier.wait();

        if let Some(e) = fetch_res {
            return Err(e);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn mock_multi_rank_halo_and_all_reduce_no_ghost_double_count() {
        let world = MockMultiRank::new_world(3).unwrap();
        // Global vector: [10, 20, 30, 40, 50, 60]
        // Part 0 owns [0, 1], ghost [(2, 1)]
        // Part 1 owns [2, 3], ghost [(1, 0), (4, 2)]
        // Part 2 owns [4, 5], ghost [(3, 1)]
        let maps = vec![
            PartitionedIndexMap::try_new(0, 3, vec![0, 1], vec![(2, 1)]).unwrap(),
            PartitionedIndexMap::try_new(1, 3, vec![2, 3], vec![(1, 0), (4, 2)]).unwrap(),
            PartitionedIndexMap::try_new(2, 3, vec![4, 5], vec![(3, 1)]).unwrap(),
        ];
        let initial_vecs = vec![
            vec![10.0, 20.0, -999.0],
            vec![30.0, 40.0, -999.0, -999.0],
            vec![50.0, 60.0, -999.0],
        ];

        let handles: Vec<_> = world
            .into_iter()
            .zip(maps)
            .zip(initial_vecs)
            .map(|((comm, map), mut vec)| {
                thread::spawn(move || {
                    comm.halo_exchange_f64(&map, &mut vec).unwrap();
                    let l2 = global_norm_l2_f64(&comm, &map, &vec).unwrap();
                    let linf = global_norm_inf_f64(&comm, &map, &vec).unwrap();
                    let sum_slice = comm
                        .all_reduce_sum_slice(&[vec[0], vec[1]])
                        .unwrap();
                    (comm.rank(), vec, l2, linf, sum_slice)
                })
            })
            .collect();

        let expected_l2 = (10.0_f64.powi(2)
            + 20.0_f64.powi(2)
            + 30.0_f64.powi(2)
            + 40.0_f64.powi(2)
            + 50.0_f64.powi(2)
            + 60.0_f64.powi(2))
        .sqrt();

        for h in handles {
            let (r, vec, l2, linf, sum_slice) = h.join().unwrap();
            assert!((l2 - expected_l2).abs() < 1e-12);
            assert!((linf - 60.0).abs() < 1e-12);
            assert_eq!(sum_slice, vec![90.0, 120.0]);
            match r {
                0 => assert_eq!(vec, vec![10.0, 20.0, 30.0]),
                1 => assert_eq!(vec, vec![30.0, 40.0, 20.0, 50.0]),
                2 => assert_eq!(vec, vec![50.0, 60.0, 40.0]),
                _ => unreachable!(),
            }
        }
    }

    #[test]
    fn partitioned_index_map_rejects_overlap_and_invalid_owners() {
        // Ghost overlaps owned
        assert!(PartitionedIndexMap::try_new(0, 2, vec![0, 1], vec![(1, 1)]).is_err());
        // Ghost owner equals self
        assert!(PartitionedIndexMap::try_new(0, 2, vec![0, 1], vec![(2, 0)]).is_err());
        // Duplicate owned
        assert!(PartitionedIndexMap::try_new(0, 2, vec![0, 0], vec![]).is_err());
        // SerialComm rejects non-empty ghosts
        let map = PartitionedIndexMap::try_new(0, 2, vec![0], vec![(1, 1)]).unwrap();
        let mut buf = vec![1.0, 0.0];
        assert!(SerialComm.halo_exchange_f64(&map, &mut buf).is_err());
    }

    #[test]
    fn norm_inf_and_all_reduce_max_propagate_nan() {
        let serial_map = PartitionedIndexMap::serial(2);
        let res = global_norm_inf_f64(&SerialComm, &serial_map, &[f64::NAN, 3.0]).unwrap();
        assert!(res.is_nan());

        let world = MockMultiRank::new_world(2).unwrap();
        let handles: Vec<_> = world
            .into_iter()
            .enumerate()
            .map(|(r, comm)| {
                thread::spawn(move || {
                    let local = if r == 0 { f64::NAN } else { 5.0 };
                    comm.all_reduce_max_f64(local).unwrap()
                })
            })
            .collect();
        for h in handles {
            assert!(h.join().unwrap().is_nan());
        }
    }
}
