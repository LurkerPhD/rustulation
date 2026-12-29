//! World-only rsmpi backend. Every rank must enter collectives in the same order.
//! The host owns MPI initialization and finalization. No MPI handle enters kernel.
use kernel::comm::{CommBackend, PartitionedIndexMap};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use mpi::collective::SystemOperation;
use mpi::datatype::{Partition, PartitionMut};
use mpi::environment::{threading_support, Threading, Universe};
use mpi::traits::*;
use mpi::Count;

fn error(reason: &str) -> DiagnosticError {
    DiagnosticError::new(ErrorDomain::COMM, ErrorCode::COMM_ERROR, reason)
}

/// A rank-local immutable plan. Exchange global IDs once at construction, then
/// transfer only the requested scalar values, including for noncontiguous IDs.
pub struct MpiComm<'u> {
    universe: &'u Universe,
    map: PartitionedIndexMap,
    sends: Plan,
    receives: Plan,
}

struct Plan {
    counts: Vec<Count>,
    offsets: Vec<Count>,
    indices: Vec<usize>,
}

fn agree(universe: &Universe, ok: bool, reason: &str) -> KernelResult<()> {
    let mut success = 0i32;
    universe
        .world()
        .all_reduce_into(&i32::from(ok), &mut success, SystemOperation::min());
    if success == 0 {
        return Err(error(reason));
    }
    Ok(())
}

impl Plan {
    fn from_counts(counts: Vec<Count>) -> Self {
        let mut total = 0;
        let offsets = counts
            .iter()
            .map(|n| {
                let offset = total;
                total += n;
                offset
            })
            .collect();
        Self {
            counts,
            offsets,
            indices: Vec::with_capacity(total as usize),
        }
    }
    fn exchange<T: Equivalence>(
        &self,
        universe: &Universe,
        data: &[T],
        other: &Plan,
        out: &mut [T],
    ) {
        let tx = Partition::new(data, &self.counts[..], &self.offsets[..]);
        let mut rx = PartitionMut::new(out, &other.counts[..], &other.offsets[..]);
        universe.world().all_to_all_varcount_into(&tx, &mut rx);
    }
}

impl<'u> MpiComm<'u> {
    /// Collective constructor. Requires MPI_THREAD_MULTIPLE because CommBackend
    /// is Send + Sync. A mismatched owner or invalid map fails on all ranks.
    pub fn new(universe: &'u Universe, map: &PartitionedIndexMap) -> KernelResult<Self> {
        if threading_support() != Threading::Multiple {
            return Err(error("MpiComm requires MPI_THREAD_MULTIPLE"));
        }
        let world = universe.world();
        let size = world.size() as usize;
        agree(
            universe,
            map.partition() == world.rank() as usize
                && map.world_size() == size
                && Count::try_from(map.ghost_len()).is_ok(),
            "MPI partition or ghost count mismatch",
        )?;
        let mut counts = vec![0i32; size];
        for &owner in map.ghost_owners() {
            counts[owner] += 1;
        }
        let mut incoming = vec![0i32; size];
        world.all_to_all_into(&counts[..], &mut incoming[..]);
        agree(
            universe,
            incoming
                .iter()
                .try_fold(0i32, |a, b| a.checked_add(*b))
                .is_some(),
            "MPI send count exceeds MPI_Count range",
        )?;
        let mut receives = Plan::from_counts(counts);
        let mut sends = Plan::from_counts(incoming);
        let mut next = receives.offsets.clone();
        let mut requests = vec![0u64; map.ghost_len()];
        receives.indices.resize(map.ghost_len(), 0);
        for (i, (&owner, &gid)) in map
            .ghost_owners()
            .iter()
            .zip(map.ghost_global_ids())
            .enumerate()
        {
            let pos = next[owner] as usize;
            next[owner] += 1;
            receives.indices[pos] = map.owned_len() + i;
            requests[pos] = gid as u64;
        }
        let mut ids = vec![0u64; sends.counts.iter().sum::<Count>() as usize];
        receives.exchange(universe, &requests, &sends, &mut ids);
        for id in &ids {
            if let Some(i) = map
                .local_id(*id as usize)
                .filter(|i| map.is_owned_local(*i))
            {
                sends.indices.push(i);
            }
        }
        agree(
            universe,
            sends.indices.len() == ids.len(),
            "MPI ghost requested from non-owner",
        )?;
        Ok(Self {
            universe,
            map: map.clone(),
            sends,
            receives,
        })
    }
}

impl CommBackend for MpiComm<'_> {
    fn rank(&self) -> usize {
        self.map.partition()
    }
    fn size(&self) -> usize {
        self.map.world_size()
    }
    fn barrier(&self) -> KernelResult<()> {
        self.universe.world().barrier();
        Ok(())
    }
    fn all_reduce_sum_f64(&self, local: f64) -> KernelResult<f64> {
        let mut value = 0.0;
        self.universe
            .world()
            .all_reduce_into(&local, &mut value, SystemOperation::sum());
        Ok(value)
    }
    fn all_reduce_max_f64(&self, local: f64) -> KernelResult<f64> {
        // MPI_MAX alone may drop NaNs depending on the reduction order.
        let mut pair = [0.0; 2];
        self.universe.world().all_reduce_into(
            &[local, if local.is_nan() { 1.0 } else { 0.0 }][..],
            &mut pair[..],
            SystemOperation::max(),
        );
        Ok(if pair[1] != 0.0 { f64::NAN } else { pair[0] })
    }
    fn all_reduce_sum_slice(&self, local: &[f64]) -> KernelResult<Vec<f64>> {
        let mut max_len = 0u64;
        let world = self.universe.world();
        world.all_reduce_into(&(local.len() as u64), &mut max_len, SystemOperation::max());
        agree(
            self.universe,
            max_len == local.len() as u64 && Count::try_from(max_len).is_ok(),
            "MPI vector reduction length mismatch or overflow",
        )?;
        let mut values = vec![0.0; local.len()];
        world.all_reduce_into(local, &mut values[..], SystemOperation::sum());
        Ok(values)
    }
    fn halo_exchange_f64(&self, map: &PartitionedIndexMap, local: &mut [f64]) -> KernelResult<()> {
        agree(
            self.universe,
            local.len() == self.map.total_len() && *map == self.map,
            "MPI halo map or buffer differs from the registered partition",
        )?;
        let send: Vec<_> = self.sends.indices.iter().map(|i| local[*i]).collect();
        let mut recv = vec![0.0; self.receives.indices.len()];
        self.sends
            .exchange(self.universe, &send, &self.receives, &mut recv);
        for (&i, v) in self.receives.indices.iter().zip(recv) {
            local[i] = v;
        }
        Ok(())
    }
}
