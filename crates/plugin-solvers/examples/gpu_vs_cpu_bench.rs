//! Live CPU vs Local AMD RX 9070 Vulkan Compute FP64 GPU benchmark on 3D Poisson grids.
//!
//! Run with:
//! `cargo run --release -p plugin-solvers --example gpu_vs_cpu_bench`

use std::sync::Arc;
use std::time::Instant;

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kits::algebra::IterativeLinearSolver;
use plugin_solvers::{
    probe_vulkan_gpus, JacobiPrecondPlugin, KrystPcgConfig, KrystPcgSolver, VulkanPcgSolver,
};

fn poisson_3d_spd(m: usize) -> CscMatrix {
    let n = m * m * m;
    let mut triplets = Vec::with_capacity(n * 4);
    for z in 0..m {
        for y in 0..m {
            for x in 0..m {
                let id = (z * m + y) * m + x;
                triplets.push((id, id, 6.0));
                if x + 1 < m {
                    triplets.push((id + 1, id, -1.0));
                }
                if y + 1 < m {
                    triplets.push((id + m, id, -1.0));
                }
                if z + 1 < m {
                    triplets.push((id + m * m, id, -1.0));
                }
            }
        }
    }
    CscMatrix::from_triplets(n, n, MatrixStorage::SymmetricLower, &triplets).unwrap()
}

fn main() {
    let gpus = probe_vulkan_gpus().expect("probe_vulkan_gpus");
    for g in &gpus {
        println!(
            "Detected GPU[{}]: {} (type={}, f64={}, VRAM={} MiB)",
            g.index,
            g.name,
            g.device_type,
            g.shader_float64,
            g.device_local_vram_bytes / (1024 * 1024)
        );
    }

    let gpu = VulkanPcgSolver::try_new(None).expect("VulkanPcgSolver");
    let cpu = KrystPcgSolver::new(KrystPcgConfig { deterministic: false });

    println!(
        "\n{:>8} {:>10} {:>6} {:>12} {:>12} {:>12} {:>9} {:>10}",
        "DOFs", "NNZ(sym)", "Iters", "CPU PCG(ms)", "GPU Up(ms)", "GPU Sol(ms)", "Speedup", "MaxDiff"
    );
    println!("{}", "-".repeat(88));

    for &m in &[32usize, 50, 64, 80] {
        let a = poisson_3d_spd(m);
        let n = a.nrows();
        let rhs = vec![1.0_f64; n];

        let mut u_cpu = vec![0.0_f64; n];
        let t_cpu = Instant::now();
        let pc = Arc::new(JacobiPrecondPlugin::try_from_csc(&a).unwrap());
        let st_cpu = cpu
            .solve_assembled(&a, Some(pc), &rhs, &mut u_cpu, 1e-10, 2000)
            .unwrap();
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1e3;

        let mut u_gpu = vec![0.0_f64; n];
        let rep_gpu = gpu.solve_csc(&a, &rhs, &mut u_gpu, 1e-10, 2000).unwrap();

        let max_diff = u_cpu
            .iter()
            .zip(&u_gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let speedup = cpu_ms / rep_gpu.solve_ms;
        println!(
            "{:>8} {:>10} {:>6} {:>12.2} {:>12.2} {:>12.2} {:>8.2}x {:>10.2e}",
            n,
            a.nnz(),
            rep_gpu.stats.iterations,
            cpu_ms,
            rep_gpu.upload_ms,
            rep_gpu.solve_ms,
            speedup,
            max_diff
        );
        assert!(st_cpu.converged && rep_gpu.stats.converged);
        assert!(max_diff < 1e-7);
    }
}
