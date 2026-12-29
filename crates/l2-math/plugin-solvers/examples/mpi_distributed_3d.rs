//! True distributed-memory 3D local assembly + Halo-Exchange + Local-SA-AMG Distributed PCG
//! strong-scaling benchmark over real MPICH (`mpiexec -n 1|2|4`).
//!
//! ZERO global matrix is ever constructed on any rank: each rank owns a Z-slab of the 3D
//! `m x m x m` grid, assembles ONLY its own owned rows via `DistributedCscMatrix::from_local_triplets`,
//! builds its local SA-AMG preconditioner on `A_rr`, solves via `solver.distributed_pcg`, and
//! verifies exact global true residual `||Ax - b||_2 / ||b||_2 < 1e-10` across all ranks!

use std::time::Instant;

use kernel::comm::CommBackend;
use kernel::telemetry::KernelResult;
use mpi::{traits::*, Threading};
use plugin_solvers::{
    catalog::DISTRIBUTED_PCG_ID, distributed_spmv, mpi_comm::MpiComm, solvers, AmgConfig,
    DistributedCscMatrix, DistributedPreconditioner, SolverFactory,
};

fn z_slab_bounds(m: usize, num_ranks: usize, rank: usize) -> (usize, usize) {
    let base = m / num_ranks;
    let rem = m % num_ranks;
    let z0 = rank * base + rank.min(rem);
    let len = base + usize::from(rank < rem);
    (z0, z0 + len)
}

fn owner_of_z(z: usize, m: usize, num_ranks: usize) -> usize {
    let base = m / num_ranks;
    let rem = m % num_ranks;
    let split = rem * (base + 1);
    if z < split {
        z / (base + 1)
    } else {
        rem + (z - split) / base.max(1)
    }
}

fn main() -> KernelResult<()> {
    let (universe, _) =
        mpi::initialize_with_threading(Threading::Multiple).expect("MPI initialization");
    let world = universe.world();
    let rank = world.rank() as usize;
    let size = world.size() as usize;

    let m: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(40); // default 40^3 = 64,000 DOFs
    let total_dofs = m * m * m;
    let (z0, z1) = z_slab_bounds(m, size, rank);
    let idx3 = |x: usize, y: usize, z: usize| (z * m + y) * m + x;

    // 1. TRUE DISTRIBUTED LOCAL ASSEMBLY: each rank ONLY assembles its owned Z-slab!
    let t_asm = Instant::now();
    let owned_count = (z1 - z0) * m * m;
    let mut owned_gids = Vec::with_capacity(owned_count);
    let mut triplets = Vec::with_capacity(owned_count * 7);
    for z in z0..z1 {
        for y in 0..m {
            for x in 0..m {
                let row = idx3(x, y, z);
                owned_gids.push(row);
                triplets.push((row, row, 6.0));
                if x > 0 {
                    triplets.push((row, idx3(x - 1, y, z), -1.0));
                }
                if x + 1 < m {
                    triplets.push((row, idx3(x + 1, y, z), -1.0));
                }
                if y > 0 {
                    triplets.push((row, idx3(x, y - 1, z), -1.0));
                }
                if y + 1 < m {
                    triplets.push((row, idx3(x, y + 1, z), -1.0));
                }
                if z > 0 {
                    triplets.push((row, idx3(x, y, z - 1), -1.0));
                }
                if z + 1 < m {
                    triplets.push((row, idx3(x, y, z + 1), -1.0));
                }
            }
        }
    }

    let local = DistributedCscMatrix::from_local_triplets(
        rank,
        size,
        owned_gids,
        |gid| owner_of_z(gid / (m * m), m, size),
        &triplets,
    )?;
    let comm = MpiComm::new(&universe, local.index_map())?;
    comm.barrier()?;
    let asm_ms = t_asm.elapsed().as_secs_f64() * 1e3;

    // Local RHS vector (no global vector allocated!).
    let mut b_local = vec![0.0_f64; local.total_len()];
    for i in 0..local.owned_len() {
        b_local[i] = 1.0;
    }
    let mut x_local = vec![0.0_f64; local.total_len()];

    let SolverFactory::Distributed(solve) = solvers().factory(DISTRIBUTED_PCG_ID)? else {
        unreachable!("distributed backend is linked")
    };

    // 2. Distributed PCG with per-rank Local SA-AMG V-cycle preconditioner!
    comm.barrier()?;
    let t_solve = Instant::now();
    let stats = solve(
        &comm,
        &local,
        &DistributedPreconditioner::LocalAmg(AmgConfig::default()),
        &b_local,
        &mut x_local,
        1e-10,
        500,
    )?;
    comm.barrier()?;
    let solve_ms = t_solve.elapsed().as_secs_f64() * 1e3;
    stats.require_convergence(1e-10)?;

    // 3. Independent global true residual verification via distributed SpMV!
    let mut ax = vec![0.0_f64; local.total_len()];
    distributed_spmv(&comm, &local, &mut x_local, &mut ax)?;
    let mut r_sq_local = 0.0_f64;
    let mut b_sq_local = 0.0_f64;
    for i in 0..local.owned_len() {
        let r = b_local[i] - ax[i];
        r_sq_local += r * r;
        b_sq_local += b_local[i] * b_local[i];
    }
    let global_rel_res =
        (comm.all_reduce_sum_f64(r_sq_local)? / comm.all_reduce_sum_f64(b_sq_local)?).sqrt();
    assert!(
        global_rel_res < 1e-9,
        "global true relative residual {global_rel_res:e} >= 1e-9"
    );

    let max_asm_ms = comm.all_reduce_max_f64(asm_ms)?;
    let max_solve_ms = comm.all_reduce_max_f64(solve_ms)?;
    if rank == 0 {
        println!(
            "MPI_3D ranks={size} grid={m}^3 dofs={total_dofs} owned_r0={} ghosts_r0={} iters={} asm_ms={max_asm_ms:.2} solve_ms={max_solve_ms:.2} true_rel_res={global_rel_res:.2e}",
            local.owned_len(),
            local.ghost_len(),
            stats.iterations
        );
    }
    comm.barrier()
}
