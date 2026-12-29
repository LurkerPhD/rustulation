//! Run with mpiexec -n 4. The 1D Dirichlet problem has exact solution u_i = i(n+1-i)/2.
use kernel::comm::{CommBackend, PartitionedIndexMap};
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::telemetry::KernelResult;
use mpi::{traits::*, Threading};
use plugin_solvers::{
    adjacency_from_csc, catalog::DISTRIBUTED_PCG_ID, mpi_comm::MpiComm, partition_graph_rcb,
    solvers, DistributedCscMatrix, DistributedPreconditioner, SolverFactory,
};

fn main() -> KernelResult<()> {
    let (universe, _) =
        mpi::initialize_with_threading(Threading::Multiple).expect("MPI initialization");
    let world = universe.world();
    let rank = world.rank() as usize;
    let size = world.size() as usize;
    let n = 37;
    let coords: Vec<_> = (0..n).map(|i| [i as f64, 0.0, 0.0]).collect();
    let mut entries = Vec::new();
    for i in 0..n {
        entries.push((i, i, 2.0));
        if i > 0 {
            entries.push((i, i - 1, -1.0));
        }
    }
    let matrix = CscMatrix::from_triplets(n, n, MatrixStorage::SymmetricLower, &entries)?;
    let partition = partition_graph_rcb(&coords, &adjacency_from_csc(&matrix)?, size)?;
    let local = DistributedCscMatrix::from_global_csc(&matrix, &partition, rank)?;
    let comm = MpiComm::new(&universe, local.index_map())?;
    assert!(comm
        .all_reduce_max_f64(if rank == 0 { f64::NAN } else { 1.0 })?
        .is_nan());
    assert_eq!(
        comm.all_reduce_sum_slice(&[rank as f64, 1.0])?,
        vec![(size * (size - 1) / 2) as f64, size as f64]
    );
    if size > 1 {
        // All peers must reject malformed collective input, including ranks with valid local data.
        assert!(comm.all_reduce_sum_slice(&vec![1.0; rank + 1]).is_err());
        let bad = PartitionedIndexMap::try_new(
            rank,
            size,
            vec![rank],
            if rank == 0 {
                vec![(n + size, 1)]
            } else {
                vec![]
            },
        )?;
        assert!(MpiComm::new(&universe, &bad).is_err());
    }
    let b = local.scatter_vector(&vec![1.0; n])?;
    let mut x = vec![0.0; local.total_len()];
    let SolverFactory::Distributed(solve) = solvers().factory(DISTRIBUTED_PCG_ID)? else {
        unreachable!("distributed backend is linked")
    };
    let stats = solve(
        &comm,
        &local,
        &DistributedPreconditioner::Jacobi,
        &b,
        &mut x,
        1e-12,
        100,
    )?;
    stats.require_convergence(1e-12)?;
    let mut max_error = 0.0_f64;
    for (i, value) in x.iter().enumerate() {
        let j = local.index_map().global_id(i).unwrap() + 1;
        let exact = (j * (n + 1 - j)) as f64 / 2.0;
        max_error = max_error.max((value - exact).abs());
    }
    let error = comm.all_reduce_max_f64(max_error)?;
    assert!(error < 1e-10);
    if rank == 0 {
        println!(
            "ranks={size} iterations={} max_abs_error={error:e}",
            stats.iterations
        );
    }
    comm.barrier()
}
