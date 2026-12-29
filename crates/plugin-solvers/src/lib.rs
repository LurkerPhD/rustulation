//! Constraint passes, algebraic `SystemPass` transforms, orthogonal preconditioners,
//! and third-party linear solver adapters plugin crate.
//!
//! ## Feature Quarantine
//! All third-party numerical solver crates are strictly quarantined behind Cargo features:
//! - `backend-faer` (default): `faer 0.24.4` (`solver.faer_llt`, `solver.faer_lu`) and
//!   `faer-precond 0.2.0` (`precond.jacobi`, `precond.ic0`, `precond.ilu0`).
//! - `backend-krylov` (default): `kryst 4.3.0` (`solver.pcg`, `solver.gmres`) and
//!   `oxiblas-sparse 0.2.4` (`solver.minres`).
//!
//! Compiling with `--no-default-features` builds all pure-Rust `SystemPass` transforms
//! and plugin registration helpers with zero third-party linear algebra dependencies.

use kernel::plugin::{PluginDescriptor, PluginRegistry};
use kernel::telemetry::KernelResult;
use serde::{Deserialize, Serialize};

/// Canonical plugin slot name for orthogonal preconditioners.
pub const PRECOND_SLOT: &str = "preconditioner";

pub mod catalog;
pub use catalog::{install_solver_catalog, solvers, SolverCatalog, SolverFactory, SolverOptions};
pub mod amg;
mod dynlib;
pub mod mkl_pardiso;
pub mod nonlinear;
pub mod ooc;
#[cfg(feature = "mpi")]
pub mod mpi_comm;
#[cfg(feature = "backend-mumps")]
pub mod mumps;
#[cfg(feature = "backend-superlu")]
pub mod superlu;
pub mod partition;
pub mod passes;
pub mod selector;
pub mod spc;
pub mod umfpack;
pub mod vulkan_gpu;

#[cfg(feature = "backend-faer")]
pub mod complex_solver;

#[cfg(feature = "backend-faer")]
pub mod eigen;

#[cfg(feature = "backend-faer")]
pub mod faer_llt;

#[cfg(feature = "backend-faer")]
pub mod faer_lu;

#[cfg(feature = "backend-faer")]
pub mod precond;

#[cfg(feature = "backend-krylov")]
pub mod krylov;

pub use amg::{
    amg_precond_descriptor, AmgConfig, AmgPrecondPlugin, AmgSmoother, PRECOND_AMG_ID,
};
pub use nonlinear::{
    estimate_convergence_orders, modified_newton_solver_descriptor, newton_solver_descriptor,
    step_increment, step_iteration, CutbackConfig, FullNewtonSolver, IncrementRecord,
    IncrementalNonlinearDriver, IncrementalResult, IterationOutcome, IterationState,
    LineSearchConfig, ModifiedNewtonSolver, NewtonConfig, NewtonMethod, NonlinearEvaluator,
    StepOutcome, StepStats, TrialEvaluation, NONLINEAR_MODIFIED_NEWTON_ID, NONLINEAR_NEWTON_ID,
    NONLINEAR_SOLVER_SLOT,
};
pub use ooc::{validate_ooc_scratch_dir, SolverResourceConfig};
pub use partition::{
    adjacency_from_csc, distributed_pcg, distributed_spmv, exchange_halo,
    expand_nodal_partition_to_dofs, partition_graph_rcb, DistributedCscMatrix,
    DistributedPreconditioner, HaloSchedule, MockMultiRankComm, PartitionMap,
};
pub use passes::{
    auto_spc_descriptor, equilibration_scaling_descriptor, expand_symmetry_descriptor,
    lagrange_constraint_descriptor, local_frame_rotation_descriptor, penalty_constraint_descriptor,
    reordering_descriptor, verify_matrix_descriptor, AutoSpcPass, AutoSpcReport,
    EquilibrationScalingPass, ExpandSymmetryPass, LagrangeConstraintPass, LocalFrameRotationPass,
    MatrixVerificationReport, PenaltyConditionReport, PenaltyConstraintPass, ReorderingPass,
    VerifyMatrixConfig, VerifyMatrixPass, CONSTRAINT_LAGRANGE_ID, CONSTRAINT_PENALTY_ID,
    PASS_AUTO_SPC_ID, PASS_EQUILIBRATION_SCALING_ID, PASS_EXPAND_SYMMETRY_ID,
    PASS_LOCAL_FRAME_ROTATION_ID, PASS_REORDERING_ID, PASS_VERIFY_MATRIX_ID, SYSTEM_PASS_SLOT,
};
pub use selector::{
    auto_solve_csc, select_solver_for_matrix, select_solver_plan, solver_auto_descriptor,
    solver_select_descriptor, AutoSolveReport, MatrixClass, MatrixProfile, SelectionHints,
    SolverAttemptRecord, SolverCandidate, SolverPlan, SOLVER_AUTO_ID, SOLVER_SELECTOR_SLOT,
    SOLVER_SELECT_ID,
};
pub use vulkan_gpu::{
    probe_vulkan_gpus, vulkan_pcg_descriptor, VulkanDeviceInfo, VulkanGpuSolveReport,
    VulkanPcgSolver, SOLVER_VULKAN_PCG_ID,
};
pub use spc::{
    elimination_mpc_descriptor, spc_elimination_descriptor, EliminationConstraintPass,
    SpcEliminationPass, CONSTRAINT_ELIMINATION_ID, CONSTRAINT_ELIMINATION_MPC_ID,
    CONSTRAINT_PASS_SLOT,
};

#[cfg(feature = "backend-faer")]
pub use complex_solver::{
    complex_backward_error, complex_direct_descriptor, ComplexDirectSolver, ComplexHarmonicSweep,
    ComplexSolveOutput, ComplexSolverConfig, SOLVER_COMPLEX_DIRECT_ID,
};

#[cfg(feature = "backend-faer")]
pub use eigen::{
    eigen_lanczos_descriptor, eigen_subspace_descriptor, EigenConfig, EigenMode,
    EigenNormalization, EigenProblemKind, EigenSolution, EigenSolver, EigenStats, EigenTarget,
    EigenWindow, ShiftInvertLanczosSolver, SubspaceIterationSolver, EIGEN_SOLVER_SLOT,
    SOLVER_EIGEN_LANCZOS_ID, SOLVER_EIGEN_SUBSPACE_ID,
};

#[cfg(feature = "backend-faer")]
pub use faer_llt::{
    faer_llt_descriptor, FaerLltConfig, FaerLltSolver, FaerNumericFactor, FaerSymbolicFactor,
    SupernodalMode, LINEAR_SOLVER_SLOT, SOLVER_FAER_LLT_ID,
};

#[cfg(feature = "backend-faer")]
pub use faer_lu::{
    faer_lu_descriptor, FaerLuConfig, FaerLuNumericFactor, FaerLuSolver, FaerLuSymbolicFactor,
    SOLVER_FAER_LU_ID,
};

#[cfg(feature = "backend-faer")]
pub use precond::{
    ic0_precond_descriptor, ilu0_precond_descriptor, jacobi_precond_descriptor, Ic0PrecondPlugin,
    Ilu0PrecondPlugin, JacobiPrecondPlugin, PRECOND_IC0_ID, PRECOND_ILU0_ID, PRECOND_JACOBI_ID,
};

#[cfg(feature = "backend-krylov")]
pub use krylov::{
    gmres_solver_descriptor, minres_solver_descriptor, pcg_solver_descriptor, KrystGmresConfig,
    KrystGmresSolver, KrystPcgConfig, KrystPcgSolver, OxiblasMinresConfig, OxiblasMinresSolver,
    ITERATIVE_SOLVER_SLOT, SOLVER_GMRES_ID, SOLVER_MINRES_ID, SOLVER_PCG_ID,
};

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Per-solve numerical diagnostics computed after a direct linear solve (§7.2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolveStats {
    /// Linear system backward error `||Ax - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)`.
    pub backward_error: f64,
    /// Dimension `n` of the solved linear system.
    pub dim: usize,
    /// Number of right-hand side columns solved.
    pub nrhs: usize,
    /// Whether the underlying symbolic factorization was reused across numeric updates.
    pub symbolic_reused: bool,
}

/// Returns all static `PluginDescriptor`s enabled by current Cargo features.
pub fn plugin_descriptors() -> Vec<PluginDescriptor> {
    #[allow(unused_mut)]
    let mut descriptors = vec![
        spc_elimination_descriptor(),
        elimination_mpc_descriptor(),
        expand_symmetry_descriptor(),
        local_frame_rotation_descriptor(),
        auto_spc_descriptor(),
        penalty_constraint_descriptor(),
        lagrange_constraint_descriptor(),
        equilibration_scaling_descriptor(),
        reordering_descriptor(),
        verify_matrix_descriptor(),
        amg_precond_descriptor(),
        solver_select_descriptor(),
        solver_auto_descriptor(),
    ];

    #[cfg(feature = "backend-faer")]
    {
        descriptors.push(jacobi_precond_descriptor());
        descriptors.push(ic0_precond_descriptor());
        descriptors.push(ilu0_precond_descriptor());
    }

    descriptors.extend(solvers().descriptors().into_iter().cloned());
    descriptors
}

/// Registers all enabled `plugin-solvers` descriptors into a `PluginRegistry`.
pub fn register_plugins(registry: &mut PluginRegistry) -> KernelResult<()> {
    for desc in plugin_descriptors() {
        registry.register(desc)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use kernel::data_plane::{CscMatrix, MatrixStorage};
    use kernel::pass::VersionChain;
    use kernel::plugin::{
        ExpectedDefiniteness, NeedsPivoting, PluginRegistry, PrecondRequirement, Symmetry,
        SystemProperties,
    };
    use kernel::telemetry::{ErrorCode, MemoryEventSink};
    use kits::diagnostics::DomainErrorCode;
    use kits::variational::case::{
        ConstraintRowKind, ConstraintSet, ConstraintTerm, LinearConstraintRow,
    };
    use kits::variational::dof::{ConstraintId, DofKind, DofLayoutBuilder, DofOwner};
    use kits::variational::mesh::NodeId;
    use kits::variational::system::{
        compute_support_reactions, PhysicalSystem, RecoveryStack, ReducedSystem, SystemPass,
        SystemSolution,
    };

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    /// 3-node 1D bar with 2 springs: k1 = 10 (DOF 0-1), k2 = 20 (DOF 1-2).
    fn two_spring_stiffness(storage: MatrixStorage) -> CscMatrix {
        let triplets: Vec<(usize, usize, f64)> = match storage {
            MatrixStorage::General => vec![
                (0, 0, 10.0),
                (0, 1, -10.0),
                (1, 0, -10.0),
                (1, 1, 30.0),
                (1, 2, -20.0),
                (2, 1, -20.0),
                (2, 2, 20.0),
            ],
            MatrixStorage::SymmetricLower => vec![
                (0, 0, 10.0),
                (1, 0, -10.0),
                (1, 1, 30.0),
                (2, 1, -20.0),
                (2, 2, 20.0),
            ],
            MatrixStorage::SymmetricUpper => vec![
                (0, 0, 10.0),
                (0, 1, -10.0),
                (1, 1, 30.0),
                (1, 2, -20.0),
                (2, 2, 20.0),
            ],
        };
        CscMatrix::from_triplets(3, 3, storage, &triplets).unwrap()
    }

    fn make_two_spring_physical_system(
        storage: MatrixStorage,
        f_ext: Vec<f64>,
    ) -> PhysicalSystem {
        let mut b = DofLayoutBuilder::new();
        b.activate_node_dofs(NodeId(0), &[DofKind::Tx]);
        b.activate_node_dofs(NodeId(1), &[DofKind::Tx]);
        b.activate_node_dofs(NodeId(2), &[DofKind::Tx]);
        let dof_layout = b.build_serial();
        PhysicalSystem {
            versions: VersionChain::new(),
            subcase_id: 1,
            dof_layout,
            stiffness: two_spring_stiffness(storage),
            f_ext,
            constraints_support: None,
            constraints_mpc: None,
            properties: SystemProperties {
                symmetry: Symmetry::Symmetric,
                expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
                needs_pivoting: NeedsPivoting::No,
                precond_requirement: PrecondRequirement::None,
                storage,
                dim: Some((3, 3)),
                ..Default::default()
            },
        }
    }

    /// Tiny dense Gaussian elimination helper for feature-independent unit tests (`--no-default-features`).
    fn dense_solve(a: &CscMatrix, b: &[f64]) -> Vec<f64> {
        let n = a.nrows();
        let gen = a.expand_to_general().unwrap();
        let mut m = vec![vec![0.0; n + 1]; n];
        for col in 0..n {
            for idx in gen.col_ptrs()[col]..gen.col_ptrs()[col + 1] {
                m[gen.row_indices()[idx]][col] = gen.values()[idx];
            }
        }
        for i in 0..n {
            m[i][n] = b[i];
        }
        for k in 0..n {
            let mut piv = k;
            for r in (k + 1)..n {
                if m[r][k].abs() > m[piv][k].abs() {
                    piv = r;
                }
            }
            m.swap(k, piv);
            let pv = m[k][k];
            for j in k..=n {
                m[k][j] /= pv;
            }
            for r in 0..n {
                if r != k && m[r][k] != 0.0 {
                    let f = m[r][k];
                    for j in k..=n {
                        m[r][j] -= f * m[k][j];
                    }
                }
            }
        }
        (0..n).map(|i| m[i][n]).collect()
    }

    #[test]
    fn types_are_send_sync() {
        assert_send_sync::<SpcEliminationPass>();
        assert_send_sync::<EliminationConstraintPass>();
        assert_send_sync::<ExpandSymmetryPass>();
        assert_send_sync::<LocalFrameRotationPass>();
        assert_send_sync::<AutoSpcPass>();
        assert_send_sync::<PenaltyConstraintPass>();
        assert_send_sync::<LagrangeConstraintPass>();
        assert_send_sync::<EquilibrationScalingPass>();
        assert_send_sync::<ReorderingPass>();
        assert_send_sync::<VerifyMatrixPass>();
        assert_send_sync::<FullNewtonSolver>();
        assert_send_sync::<ModifiedNewtonSolver>();
        assert_send_sync::<IncrementalNonlinearDriver>();

        #[cfg(feature = "backend-faer")]
        {
            assert_send_sync::<FaerLltSolver>();
            assert_send_sync::<FaerSymbolicFactor>();
            assert_send_sync::<FaerNumericFactor>();
            assert_send_sync::<FaerLuSolver>();
            assert_send_sync::<FaerLuSymbolicFactor>();
            assert_send_sync::<FaerLuNumericFactor>();
            assert_send_sync::<ComplexDirectSolver>();
            assert_send_sync::<ComplexHarmonicSweep>();
            assert_send_sync::<ShiftInvertLanczosSolver>();
            assert_send_sync::<SubspaceIterationSolver>();
            assert_send_sync::<JacobiPrecondPlugin>();
            assert_send_sync::<Ic0PrecondPlugin>();
            assert_send_sync::<Ilu0PrecondPlugin>();
        }

        #[cfg(feature = "backend-krylov")]
        {
            assert_send_sync::<KrystPcgSolver>();
            assert_send_sync::<KrystGmresSolver>();
            assert_send_sync::<OxiblasMinresSolver>();
        }
    }

    #[test]
    fn spc_elimination_zero_prescribed_all_storages() {
        for storage in [
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ] {
            let phys = make_two_spring_physical_system(storage, vec![0.0, 0.0, 20.0]);
            let orig_k = phys.stiffness.clone();
            let orig_f = phys.f_ext.clone();

            let pass = Arc::new(SpcEliminationPass::try_new(vec![(0, 0.0)]).unwrap());
            let (reduced, token) = pass.forward(phys.into_initial_reduced()).unwrap();

            assert_eq!(phys.stiffness, orig_k);
            assert_eq!(phys.f_ext, orig_f);
            assert_eq!(reduced.active_dof_count, 2);
            assert_eq!(reduced.matrix.storage(), storage);

            let mut stack = RecoveryStack::new();
            stack.push(pass, token);
            let recovered = stack
                .recover(SystemSolution {
                    versions: reduced.versions,
                    subcase_id: reduced.subcase_id,
                    u: vec![2.0, 3.0],
                    lambda_support: None,
                    lambda_mpc: None,
                })
                .unwrap();

            assert_eq!(recovered.versions, phys.versions);
            assert_eq!(recovered.u, vec![0.0, 2.0, 3.0]);

            let mut f_int = vec![0.0; 3];
            phys.stiffness.spmv(&recovered.u, &mut f_int).unwrap();
            let r = compute_support_reactions(&f_int, &phys.f_ext, None, None).unwrap();
            assert!((r[0] - (-20.0)).abs() < 1e-13);
            assert!(r[1].abs() < 1e-13);
            assert!(r[2].abs() < 1e-13);
        }
    }

    #[test]
    fn spc_elimination_nonzero_prescribed_all_storages_and_exact_reactions() {
        let g0 = 1.5;
        let g2 = 4.5;
        let f1 = 5.0;
        let u1_exact = 11.0 / 3.0;

        for storage in [
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ] {
            let phys = make_two_spring_physical_system(storage, vec![0.0, f1, 0.0]);
            let pass = Arc::new(SpcEliminationPass::try_new(vec![(2, g2), (0, g0)]).unwrap());
            let (reduced, token) = pass.forward(phys.into_initial_reduced()).unwrap();

            let u_free = vec![reduced.rhs[0] / reduced.matrix.values()[0]];
            assert!((u_free[0] - u1_exact).abs() < 1e-14);

            let mut stack = RecoveryStack::new();
            stack.push(pass, token);
            let recovered = stack
                .recover(SystemSolution {
                    versions: reduced.versions,
                    subcase_id: reduced.subcase_id,
                    u: u_free,
                    lambda_support: None,
                    lambda_mpc: None,
                })
                .unwrap();

            assert!((recovered.u[0] - g0).abs() < 1e-15);
            assert!((recovered.u[1] - u1_exact).abs() < 1e-14);
            assert!((recovered.u[2] - g2).abs() < 1e-15);

            let mut k_u = vec![0.0; 3];
            phys.stiffness.spmv(&recovered.u, &mut k_u).unwrap();
            let r = compute_support_reactions(&k_u, &phys.f_ext, None, None).unwrap();
            assert!((r[0] - (-65.0 / 3.0)).abs() < 1e-12);
            assert!(r[1].abs() < 1e-12);
            assert!((r[2] - (50.0 / 3.0)).abs() < 1e-12);
        }
    }

    #[test]
    fn spc_elimination_rejects_version_subcase_and_token_mismatches() {
        let phys = make_two_spring_physical_system(MatrixStorage::SymmetricLower, vec![0.0, 1.0, 2.0]);
        let pass = Arc::new(SpcEliminationPass::try_new(vec![(0, 0.25)]).unwrap());
        let (reduced, token) = pass.forward(phys.into_initial_reduced()).unwrap();

        let valid_sol = SystemSolution {
            versions: reduced.versions,
            subcase_id: reduced.subcase_id,
            u: vec![0.5, 0.75],
            lambda_support: None,
            lambda_mpc: None,
        };

        let mut bad_num = valid_sol.clone();
        bad_num.versions = bad_num.versions.bump_numeric();
        assert_eq!(
            pass.backward(bad_num, &token).unwrap_err().code.as_str(),
            DomainErrorCode::UndoTokenMismatch.as_str()
        );

        let mut bad_rhs = valid_sol.clone();
        bad_rhs.versions = bad_rhs.versions.bump_rhs_only();
        assert_eq!(
            pass.backward(bad_rhs, &token).unwrap_err().code.as_str(),
            DomainErrorCode::UndoTokenMismatch.as_str()
        );

        let mut bad_sc = valid_sol.clone();
        bad_sc.subcase_id = 99;
        assert_eq!(
            pass.backward(bad_sc, &token).unwrap_err().code.as_str(),
            DomainErrorCode::UndoTokenMismatch.as_str()
        );

        let mut stack = RecoveryStack::new();
        stack.push(pass.clone(), token.clone());
        let mut stale = valid_sol.clone();
        stale.versions = phys.versions;
        assert_eq!(
            stack.recover(stale).unwrap_err().code.as_str(),
            DomainErrorCode::UndoTokenMismatch.as_str()
        );

        let mut nan_sol = valid_sol;
        nan_sol.u[0] = f64::NAN;
        assert_eq!(
            pass.backward(nan_sol, &token).unwrap_err().code.as_str(),
            DomainErrorCode::NonFiniteValue.as_str()
        );
    }

    #[test]
    fn spc_constructors_and_edge_cases() {
        let dedup = SpcEliminationPass::try_new(vec![(1, 0.5), (1, 0.5)]).unwrap();
        assert_eq!(dedup.prescribed(), &[(1, 0.5)]);
        assert_eq!(
            SpcEliminationPass::try_new(vec![(1, 0.5), (1, 1.5)])
                .unwrap_err()
                .code
                .as_str(),
            DomainErrorCode::SingularConstraint.as_str()
        );

        let mut b = DofLayoutBuilder::new();
        b.activate_node_dofs(NodeId(0), &[DofKind::Tx]);
        b.activate_node_dofs(NodeId(1), &[DofKind::Tx]);
        let layout = b.build_serial();

        let mut cset = ConstraintSet::new(1, "spc");
        cset.rows.push(LinearConstraintRow {
            id: ConstraintId(1),
            kind: ConstraintRowKind::Support,
            terms: vec![ConstraintTerm {
                node: NodeId(0),
                dof: DofKind::Tx,
                coeff: 2.0,
            }],
            rhs: 6.0,
            label: None,
        });
        let pass = SpcEliminationPass::from_constraint_set(&cset, &layout).unwrap();
        assert_eq!(pass.prescribed(), &[(0, 3.0)]);

        cset.rows.push(LinearConstraintRow {
            id: ConstraintId(2),
            kind: ConstraintRowKind::InternalMpc,
            terms: vec![
                ConstraintTerm { node: NodeId(0), dof: DofKind::Tx, coeff: 1.0 },
                ConstraintTerm { node: NodeId(1), dof: DofKind::Tx, coeff: -1.0 },
            ],
            rhs: 0.0,
            label: None,
        });
        assert_eq!(
            SpcEliminationPass::from_constraint_set(&cset, &layout)
                .unwrap_err()
                .code
                .as_str(),
            ErrorCode::CAPABILITY_MISMATCH
        );
    }

    #[test]
    fn penalty_pass_convergence_slope_and_condition_warning_gate() {
        // §7.2 baseline 1: K = C = f = 1, g = 0, alpha = 1e3, 1e4, 1e5.
        // Exact solution: (1 + alpha) u = 1 => u = 1 / (1 + alpha), violation v(alpha) = |Cu - g| = u.
        let k1 = CscMatrix::from_triplets(1, 1, MatrixStorage::SymmetricLower, &[(0, 0, 1.0)]).unwrap();
        let c1 = CscMatrix::from_triplets(1, 1, MatrixStorage::General, &[(0, 0, 1.0)]).unwrap();

        let mut violations = Vec::new();
        for alpha in [1e3_f64, 1e4, 1e5] {
            let sys = ReducedSystem {
                versions: VersionChain::new(),
                subcase_id: 1,
                matrix: k1.clone(),
                rhs: vec![1.0],
                properties: SystemProperties {
                    symmetry: Symmetry::Symmetric,
                    expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
                    storage: MatrixStorage::SymmetricLower,
                    dim: Some((1, 1)),
                    ..Default::default()
                },
                active_dof_count: 1,
            };
            let pass = Arc::new(
                PenaltyConstraintPass::with_threshold(alpha, 1e12, Some((c1.clone(), vec![0.0])), None)
                    .unwrap(),
            );
            let (red, tok) = pass.forward(sys).unwrap();
            let u = vec![red.rhs[0] / red.matrix.values()[0]];
            let mut stack = RecoveryStack::new();
            stack.push(pass, tok);
            let sol = stack
                .recover(SystemSolution {
                    versions: red.versions,
                    subcase_id: 1,
                    u,
                    lambda_support: None,
                    lambda_mpc: None,
                })
                .unwrap();
            violations.push(sol.u[0].abs());
            // Penalty multiplier lambda = alpha * (u - 0) approaches reaction r = f_int - f_ext = u - 1 -> -1.
            // Note: u = 1/(1+alpha), so lambda = alpha/(1+alpha) = 1 - u (opposite sign of reaction since f_int - f_ext + C^T lambda = 0 => u - 1 + lambda = 0 => lambda = 1 - u!).
            let lam = sol.lambda_support.unwrap()[0];
            assert!((lam - alpha / (1.0 + alpha)).abs() < 1e-12);
        }

        let slope_1 = (violations[0] / violations[1]).log10();
        let slope_2 = (violations[1] / violations[2]).log10();
        assert!((0.95..=1.05).contains(&slope_1), "slope_1 = {}", slope_1);
        assert!((0.95..=1.05).contains(&slope_2), "slope_2 = {}", slope_2);
        assert!(violations[1] <= 1e-4, "v(1e4) = {}", violations[1]);

        // §7.2 baseline 2: K = I_2, C = [1, 0], verify condition number `1 + alpha` warning!
        let eye2 = CscMatrix::from_triplets(
            2,
            2,
            MatrixStorage::SymmetricLower,
            &[(0, 0, 1.0), (1, 1, 1.0)],
        )
        .unwrap();
        let c_row = CscMatrix::from_triplets(1, 2, MatrixStorage::General, &[(0, 0, 1.0)]).unwrap();
        let sink = Arc::new(MemoryEventSink::new());
        let alpha_warn = 1e6;
        let pass_warn = PenaltyConstraintPass::with_threshold(
            alpha_warn,
            1e5,
            Some((c_row, vec![0.0])),
            None,
        )
        .unwrap()
        .with_event_sink(sink.clone());

        let sys2 = ReducedSystem {
            versions: VersionChain::new(),
            subcase_id: 1,
            matrix: eye2,
            rhs: vec![1.0, 2.0],
            properties: SystemProperties::default(),
            active_dof_count: 2,
        };
        let _ = pass_warn.forward(sys2).unwrap();
        let report = pass_warn.last_report().unwrap();
        assert!((report.estimated_condition - (1.0 + alpha_warn)).abs() < 1e-9);
        assert!(report.warning_emitted);
        assert!(report.warning.is_some());
        assert_eq!(sink.len(), 1);
    }

    #[test]
    fn lagrange_and_elimination_mpc_reject_duplicates_and_match_exact_reactions() {
        // 4-DOF two-spring chain connected by MPC u1 - u2 = 0:
        // Spring 1 (k=10): DOF 0-1; Spring 2 (k=20): DOF 2-3;
        // Support: u0 = 0.2; MPC: u1 - u2 = 0.0; external force f3 = 40.0.
        let k = CscMatrix::from_triplets(
            4,
            4,
            MatrixStorage::SymmetricLower,
            &[
                (0, 0, 10.0),
                (1, 0, -10.0),
                (1, 1, 10.0),
                (2, 2, 20.0),
                (3, 2, -20.0),
                (3, 3, 20.0),
            ],
        )
        .unwrap();
        let f_ext = vec![0.0, 0.0, 0.0, 40.0];
        let c_s = CscMatrix::from_triplets(1, 4, MatrixStorage::General, &[(0, 0, 1.0)]).unwrap();
        let g_s = vec![0.2];
        let c_m = CscMatrix::from_triplets(
            1,
            4,
            MatrixStorage::General,
            &[(0, 1, 1.0), (0, 2, -1.0)],
        )
        .unwrap();
        let g_m = vec![0.0];

        let base_sys = ReducedSystem {
            versions: VersionChain::new(),
            subcase_id: 1,
            matrix: k.clone(),
            rhs: f_ext.clone(),
            properties: SystemProperties {
                symmetry: Symmetry::Symmetric,
                expected_definiteness: ExpectedDefiniteness::PositiveSemiDefinite,
                storage: MatrixStorage::SymmetricLower,
                dim: Some((4, 4)),
                ..Default::default()
            },
            active_dof_count: 4,
        };

        // 1. Exact EliminationConstraintPass
        let elim = Arc::new(
            EliminationConstraintPass::try_new(
                Some((c_s.clone(), g_s.clone())),
                Some((c_m.clone(), g_m.clone())),
            )
            .unwrap(),
        );
        let (red_elim, tok_elim) = elim.forward(base_sys.clone()).unwrap();
        assert_eq!(red_elim.active_dof_count, 2);
        let u_master = dense_solve(&red_elim.matrix, &red_elim.rhs);
        let mut stack_e = RecoveryStack::new();
        stack_e.push(elim.clone(), tok_elim.clone());
        let sol_elim = stack_e
            .recover(SystemSolution {
                versions: red_elim.versions,
                subcase_id: 1,
                u: u_master,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();

        let mut f_int_e = vec![0.0; 4];
        k.spmv(&sol_elim.u, &mut f_int_e).unwrap();
        let (lam_s_e, lam_m_e) = elim.recover_multipliers(&f_int_e, &f_ext, &tok_elim).unwrap();
        let rxn_e = compute_support_reactions(
            &f_int_e,
            &f_ext,
            Some(&c_m),
            lam_m_e.as_deref(),
        )
        .unwrap();

        // 2. Exact LagrangeConstraintPass
        let lag = Arc::new(
            LagrangeConstraintPass::try_new(
                Some((c_s.clone(), g_s.clone())),
                Some((c_m.clone(), g_m.clone())),
            )
            .unwrap(),
        );
        let (red_lag, tok_lag) = lag.forward(base_sys.clone()).unwrap();
        assert_eq!(red_lag.active_dof_count, 6);
        assert!(red_lag.properties.is_saddle_point);
        assert_eq!(
            red_lag.properties.expected_definiteness,
            ExpectedDefiniteness::Indefinite
        );
        assert_eq!(red_lag.properties.needs_pivoting, NeedsPivoting::Partial);
        let u_aug = dense_solve(&red_lag.matrix, &red_lag.rhs);
        let mut stack_l = RecoveryStack::new();
        stack_l.push(lag, tok_lag);
        let sol_lag = stack_l
            .recover(SystemSolution {
                versions: red_lag.versions,
                subcase_id: 1,
                u: u_aug,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();

        let mut f_int_l = vec![0.0; 4];
        k.spmv(&sol_lag.u, &mut f_int_l).unwrap();
        let rxn_l = compute_support_reactions(
            &f_int_l,
            &f_ext,
            Some(&c_m),
            sol_lag.lambda_mpc.as_deref(),
        )
        .unwrap();

        // Both exact methods agree to machine precision on u, lambda_s, lambda_m, and R_s!
        for i in 0..4 {
            assert!((sol_elim.u[i] - sol_lag.u[i]).abs() < 1e-12);
            assert!((rxn_e[i] - rxn_l[i]).abs() < 1e-12);
        }
        assert!((lam_s_e.unwrap()[0] - sol_lag.lambda_support.unwrap()[0]).abs() < 1e-12);
        assert!((lam_m_e.unwrap()[0] - sol_lag.lambda_mpc.unwrap()[0]).abs() < 1e-12);
        // Exact analytical check: u = [0.2, 4.2, 4.2, 6.2], R_s = [-40, 0, 0, 0]!
        assert!((sol_lag.u[0] - 0.2).abs() < 1e-12);
        assert!((sol_lag.u[1] - 4.2).abs() < 1e-12);
        assert!((sol_lag.u[2] - 4.2).abs() < 1e-12);
        assert!((sol_lag.u[3] - 6.2).abs() < 1e-12);
        assert!((rxn_l[0] - (-40.0)).abs() < 1e-12);
        assert!(rxn_l[1].abs() < 1e-12);
        assert!(rxn_l[2].abs() < 1e-12);
        assert!(rxn_l[3].abs() < 1e-12);

        // Augment DofLayout activates DofOwner::Constraint multipliers.
        let mut lb = DofLayoutBuilder::new();
        lb.activate_node_dofs(NodeId(0), &[DofKind::Tx]);
        let aug_layout = LagrangeConstraintPass::augment_dof_layout(
            &lb.build_serial(),
            &[ConstraintId(10), ConstraintId(11)],
        );
        assert!(aug_layout
            .local_index(DofOwner::Constraint(ConstraintId(10)), DofKind::LagrangeMultiplier)
            .is_some());

        // Duplicate / linearly dependent MPC rows MUST be rejected by BOTH Lagrange and Elimination!
        let c_dup = CscMatrix::from_triplets(
            2,
            4,
            MatrixStorage::General,
            &[
                (0, 1, 1.0),
                (0, 2, -1.0),
                (1, 1, 2.0),
                (1, 2, -2.0),
            ],
        )
        .unwrap();
        let lag_dup = LagrangeConstraintPass::try_new(None, Some((c_dup.clone(), vec![0.0, 0.0]))).unwrap();
        assert_eq!(
            lag_dup.forward(base_sys.clone()).err().unwrap().code.as_str(),
            DomainErrorCode::SingularConstraint.as_str()
        );
        let elim_dup = EliminationConstraintPass::try_new(None, Some((c_dup, vec![0.0, 0.0]))).unwrap();
        assert_eq!(
            elim_dup.forward(base_sys).err().unwrap().code.as_str(),
            DomainErrorCode::SingularConstraint.as_str()
        );
    }

    #[test]
    fn auto_spc_and_verify_matrix_passes_report_diagnostics() {
        // Matrix with a zero diagonal at DOF 2 (e.g. uncoupled drilling rotation).
        let k = CscMatrix::from_triplets(
            3,
            3,
            MatrixStorage::SymmetricLower,
            &[(0, 0, 10.0), (1, 0, -2.0), (1, 1, 5.0)],
        )
        .unwrap();
        let sys = ReducedSystem {
            versions: VersionChain::new(),
            subcase_id: 1,
            matrix: k,
            rhs: vec![8.0, 3.0, 0.0],
            properties: SystemProperties {
                symmetry: Symmetry::Symmetric,
                expected_definiteness: ExpectedDefiniteness::PositiveSemiDefinite,
                storage: MatrixStorage::SymmetricLower,
                dim: Some((3, 3)),
                ..Default::default()
            },
            active_dof_count: 3,
        };

        // VerifyMatrixPass detects zero diagonal at DOF 2 and rejects if configured.
        let verify_strict = VerifyMatrixPass::new(VerifyMatrixConfig {
            reject_zero_diagonal: true,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            verify_strict.forward(sys.clone()).err().unwrap().code.as_str(),
            ErrorCode::NUMERICAL_FAILURE
        );
        assert_eq!(verify_strict.last_report().unwrap().zero_diagonal_dofs, vec![2]);

        // AutoSpcPass constrains DOF 2 -> 0.0, emits event, and restores 0.0 in backward.
        let sink = Arc::new(MemoryEventSink::new());
        let auto_spc = Arc::new(AutoSpcPass::try_new(1e-12).unwrap().with_event_sink(sink.clone()));
        let (red, tok) = auto_spc.forward(sys).unwrap();
        assert_eq!(red.active_dof_count, 2);
        assert_eq!(auto_spc.last_report().unwrap().constrained_dofs, vec![(2, 0.0)]);
        assert_eq!(sink.len(), 1);

        let u_free = dense_solve(&red.matrix, &red.rhs);
        let mut stack = RecoveryStack::new();
        stack.push(auto_spc, tok);
        let recovered = stack
            .recover(SystemSolution {
                versions: red.versions,
                subcase_id: 1,
                u: u_free,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();
        assert!((recovered.u[0] - 1.0).abs() < 1e-13);
        assert!((recovered.u[1] - 1.0).abs() < 1e-13);
        assert_eq!(recovered.u[2], 0.0);
    }

    #[test]
    fn combined_local_frame_mpc_scaling_reordering_recovery_stack() {
        // 2-node 2D elastic spring system (4 DOFs: [u0x, u0y, u1x, u1y]):
        // SPD stiffness K with cross-coupling, rotated node 1 by 35 degrees,
        // non-zero prescribed u0x = 0.1, MPC u1x_local = 0.0 (inclined roller in local frame!),
        // followed by EquilibrationScalingPass, ReorderingPass (RCM), and VerifyMatrixPass!
        let k = CscMatrix::from_triplets(
            4,
            4,
            MatrixStorage::SymmetricLower,
            &[
                (0, 0, 120.0),
                (1, 0, 15.0),
                (1, 1, 80.0),
                (2, 0, -40.0),
                (2, 1, -5.0),
                (2, 2, 150.0),
                (3, 0, -10.0),
                (3, 1, -30.0),
                (3, 2, 25.0),
                (3, 3, 95.0),
            ],
        )
        .unwrap();
        let f = vec![5.0, -12.0, 20.0, 14.0];
        let theta = 35.0_f64.to_radians();

        let base_sys = ReducedSystem {
            versions: VersionChain::new(),
            subcase_id: 7,
            matrix: k.clone(),
            rhs: f.clone(),
            properties: SystemProperties {
                symmetry: Symmetry::Symmetric,
                expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
                storage: MatrixStorage::SymmetricLower,
                dim: Some((4, 4)),
                ..Default::default()
            },
            active_dof_count: 4,
        };

        // Constraints in rotated space: u0x = 0.1 and u1x_local - 0.5*u0y = 0.05 (non-trivial MPC!).
        let c_s = CscMatrix::from_triplets(1, 4, MatrixStorage::General, &[(0, 0, 1.0)]).unwrap();
        let c_m = CscMatrix::from_triplets(
            1,
            4,
            MatrixStorage::General,
            &[(0, 2, 1.0), (0, 1, -0.5)],
        )
        .unwrap();

        // Pipeline A: LocalFrame -> EliminationMPC -> EquilibrationScaling -> Reordering (RCM) -> VerifyMatrix
        let p_rot = Arc::new(LocalFrameRotationPass::from_2d_angles(&[(2, 3, theta)]).unwrap());
        let p_elim = Arc::new(
            EliminationConstraintPass::try_new(
                Some((c_s.clone(), vec![0.1])),
                Some((c_m.clone(), vec![0.05])),
            )
            .unwrap(),
        );
        let p_scale = Arc::new(EquilibrationScalingPass::default());
        let p_rcm = Arc::new(ReorderingPass::new());
        let p_verify = Arc::new(VerifyMatrixPass::default());

        let mut stack_a = RecoveryStack::new();
        let (s1, t1) = p_rot.forward(base_sys.clone()).unwrap();
        stack_a.push(p_rot.clone(), t1);
        let (s2, t2) = p_elim.forward(s1).unwrap();
        stack_a.push(p_elim, t2);
        let (s3, t3) = p_scale.forward(s2).unwrap();
        stack_a.push(p_scale, t3);
        let (s4, t4) = p_rcm.forward(s3).unwrap();
        stack_a.push(p_rcm, t4);
        let (s5, t5) = p_verify.forward(s4).unwrap();
        stack_a.push(p_verify, t5);

        let u_a_red = dense_solve(&s5.matrix, &s5.rhs);
        let sol_a = stack_a
            .recover(SystemSolution {
                versions: s5.versions,
                subcase_id: 7,
                u: u_a_red,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();
        assert_eq!(sol_a.versions, base_sys.versions);

        // Pipeline B: LocalFrame -> Lagrange -> ExpandSymmetry -> dense_solve
        let p_lag = Arc::new(
            LagrangeConstraintPass::try_new(
                Some((c_s, vec![0.1])),
                Some((c_m, vec![0.05])),
            )
            .unwrap(),
        );
        let p_exp = Arc::new(ExpandSymmetryPass::new());
        let mut stack_b = RecoveryStack::new();
        let (b1, bt1) = p_rot.forward(base_sys.clone()).unwrap();
        stack_b.push(p_rot, bt1);
        let (b2, bt2) = p_lag.forward(b1).unwrap();
        stack_b.push(p_lag, bt2);
        let (b3, bt3) = p_exp.forward(b2).unwrap();
        assert_eq!(b3.matrix.storage(), MatrixStorage::General);
        stack_b.push(p_exp, bt3);

        let u_b_red = dense_solve(&b3.matrix, &b3.rhs);
        let sol_b = stack_b
            .recover(SystemSolution {
                versions: b3.versions,
                subcase_id: 7,
                u: u_b_red,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();
        assert_eq!(sol_b.versions, base_sys.versions);

        // Full global-frame displacements MUST match to machine precision!
        for i in 0..4 {
            assert!(
                (sol_a.u[i] - sol_b.u[i]).abs() < 1e-12,
                "u[{}] mismatch: {} vs {}",
                i,
                sol_a.u[i],
                sol_b.u[i]
            );
        }
        // Check inclined local constraint: (cos*u2 + sin*u3) - 0.5*u1 == 0.05!
        let u1x_local = theta.cos() * sol_a.u[2] + theta.sin() * sol_a.u[3];
        assert!((sol_a.u[0] - 0.1).abs() < 1e-13);
        assert!((u1x_local - 0.5 * sol_a.u[1] - 0.05).abs() < 1e-13);
    }

    #[test]
    fn plugin_registration_and_m2_capability_negotiation_matrix() {
        let mut reg = PluginRegistry::new();
        register_plugins(&mut reg).unwrap();
        assert!(reg.get(CONSTRAINT_ELIMINATION_ID).is_some());
        assert!(reg.get(CONSTRAINT_ELIMINATION_MPC_ID).is_some());
        assert!(reg.get(CONSTRAINT_PENALTY_ID).is_some());
        assert!(reg.get(CONSTRAINT_LAGRANGE_ID).is_some());
        assert!(reg.get(PASS_EXPAND_SYMMETRY_ID).is_some());
        assert!(reg.get(PASS_LOCAL_FRAME_ROTATION_ID).is_some());
        assert!(reg.get(PASS_AUTO_SPC_ID).is_some());
        assert!(reg.get(PASS_EQUILIBRATION_SCALING_ID).is_some());
        assert!(reg.get(PASS_REORDERING_ID).is_some());
        assert!(reg.get(PASS_VERIFY_MATRIX_ID).is_some());
        assert!(reg.get(NONLINEAR_NEWTON_ID).is_some());
        assert!(reg.get(NONLINEAR_MODIFIED_NEWTON_ID).is_some());

        #[cfg(feature = "backend-faer")]
        {
            assert!(reg.get(SOLVER_FAER_LLT_ID).is_some());
            assert!(reg.get(SOLVER_FAER_LU_ID).is_some());
            assert!(reg.get(SOLVER_EIGEN_LANCZOS_ID).is_some());
            assert!(reg.get(SOLVER_EIGEN_SUBSPACE_ID).is_some());
            assert!(reg.get(PRECOND_JACOBI_ID).is_some());
            assert!(reg.get(PRECOND_IC0_ID).is_some());
            assert!(reg.get(PRECOND_ILU0_ID).is_some());

            // SymmetricLower + solver.faer_lu MUST fail and suggest pass.expand_symmetry!
            let sym_lower_indef = SystemProperties {
                symmetry: Symmetry::Symmetric,
                expected_definiteness: ExpectedDefiniteness::Indefinite,
                needs_pivoting: NeedsPivoting::Partial,
                precond_requirement: PrecondRequirement::None,
                storage: MatrixStorage::SymmetricLower,
                dim: Some((10, 10)),
                is_saddle_point: true,
                ..Default::default()
            };
            let err = reg
                .validate_solver_compatibility(&sym_lower_indef, SOLVER_FAER_LU_ID, None)
                .unwrap_err();
            assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
            assert!(err
                .suggestions
                .iter()
                .any(|s| s.plugin_id.as_deref() == Some(PASS_EXPAND_SYMMETRY_ID)));

            // General saddle-point rejects LLT, accepts faer_lu!
            let gen_saddle = SystemProperties {
                storage: MatrixStorage::General,
                ..sym_lower_indef.clone()
            };
            let err_llt = reg
                .validate_solver_compatibility(&gen_saddle, SOLVER_FAER_LLT_ID, None)
                .unwrap_err();
            assert_eq!(err_llt.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
            assert_eq!(
                err_llt.suggestions[0].plugin_id.as_deref(),
                Some(SOLVER_FAER_LU_ID)
            );
            assert!(reg
                .validate_solver_compatibility(&gen_saddle, SOLVER_FAER_LU_ID, None)
                .is_ok());
        }

        #[cfg(all(feature = "backend-faer", feature = "backend-krylov"))]
        {
            let saddle = SystemProperties {
                symmetry: Symmetry::Symmetric,
                expected_definiteness: ExpectedDefiniteness::Indefinite,
                needs_pivoting: NeedsPivoting::Partial,
                precond_requirement: PrecondRequirement::SymmetricPositiveDefinite,
                storage: MatrixStorage::General,
                dim: Some((10, 10)),
                is_saddle_point: true,
                ..Default::default()
            };

            // Saddle-point + PCG rejected!
            assert_eq!(
                reg.validate_solver_compatibility(&saddle, SOLVER_PCG_ID, Some(PRECOND_JACOBI_ID))
                    .unwrap_err()
                    .code
                    .as_str(),
                ErrorCode::CAPABILITY_MISMATCH
            );

            // MINRES + ILU0 rejected!
            assert_eq!(
                reg.validate_solver_compatibility(&saddle, SOLVER_MINRES_ID, Some(PRECOND_ILU0_ID))
                    .unwrap_err()
                    .code
                    .as_str(),
                ErrorCode::CAPABILITY_MISMATCH
            );

            // MINRES + identity (None) and MINRES + Jacobi accepted!
            let id_dec = reg
                .validate_solver_compatibility(&saddle, SOLVER_MINRES_ID, None)
                .unwrap();
            assert!(id_dec.uses_identity_precond);
            assert!(reg
                .validate_solver_compatibility(&saddle, SOLVER_MINRES_ID, Some(PRECOND_JACOBI_ID))
                .is_ok());

            // GMRES + ILU0 on General accepted; GMRES on SymmetricLower rejected with expand suggestion!
            let mut gmres_sys = saddle.clone();
            gmres_sys.precond_requirement = PrecondRequirement::Any;
            assert!(reg
                .validate_solver_compatibility(&gmres_sys, SOLVER_GMRES_ID, Some(PRECOND_ILU0_ID))
                .is_ok());
            gmres_sys.storage = MatrixStorage::SymmetricLower;
            let err_gmres = reg
                .validate_solver_compatibility(&gmres_sys, SOLVER_GMRES_ID, None)
                .unwrap_err();
            assert_eq!(err_gmres.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
            assert!(err_gmres
                .suggestions
                .iter()
                .any(|s| s.plugin_id.as_deref() == Some(PASS_EXPAND_SYMMETRY_ID)));
        }
    }

    #[cfg(feature = "backend-faer")]
    mod faer_tests {
        use kits::variational::solver::{LinearSolver, Preconditioner};

        use super::*;

        fn poisson_5x5(storage: MatrixStorage, scale: f64) -> CscMatrix {
            let mut triplets = Vec::new();
            for i in 0..5 {
                triplets.push((i, i, 2.0 * scale));
                if i + 1 < 5 {
                    match storage {
                        MatrixStorage::SymmetricLower => triplets.push((i + 1, i, -1.0 * scale)),
                        MatrixStorage::SymmetricUpper => triplets.push((i, i + 1, -1.0 * scale)),
                        MatrixStorage::General => {
                            triplets.push((i + 1, i, -1.0 * scale));
                            triplets.push((i, i + 1, -1.0 * scale));
                        }
                    }
                }
            }
            CscMatrix::from_triplets(5, 5, storage, &triplets).unwrap()
        }

        #[test]
        fn faer_llt_solves_spd_single_and_multi_rhs_all_storages_and_modes() {
            let x1_true = [1.0, -2.0, 3.5, 0.25, -1.75];
            let x2_true = [0.0, 4.0, -1.0, 2.0, 5.0];

            for storage in [
                MatrixStorage::SymmetricLower,
                MatrixStorage::SymmetricUpper,
                MatrixStorage::General,
            ] {
                for (deterministic, threads, mode) in [
                    (true, 1, SupernodalMode::Auto),
                    (true, 4, SupernodalMode::ForceSimplicial),
                    (false, 2, SupernodalMode::ForceSupernodal),
                ] {
                    let a = poisson_5x5(storage, 1.0);
                    let mut b1 = [0.0; 5];
                    let mut b2 = [0.0; 5];
                    a.spmv(&x1_true, &mut b1).unwrap();
                    a.spmv(&x2_true, &mut b2).unwrap();

                    let solver = FaerLltSolver::new(FaerLltConfig {
                        deterministic,
                        thread_budget: threads,
                        supernodal_mode: mode,
                        ..Default::default()
                    })
                    .unwrap();

                    let v = VersionChain::new();
                    let sym = solver.analyze_typed(&a.pattern(), v.pattern).unwrap();
                    let fac = solver.factorize_typed(&sym, &a, v.numeric).unwrap();

                    let mut out1 = [0.0; 5];
                    let stats = fac.solve_with_stats(&b1, &mut out1).unwrap();
                    assert!(stats.backward_error < 1e-14);
                    for i in 0..5 {
                        assert!((out1[i] - x1_true[i]).abs() < 1e-13);
                    }

                    let mut m1 = [0.0; 5];
                    let mut m2 = [0.0; 5];
                    let multi_stats = fac
                        .solve_multi_with_stats(&[&b1[..], &b2[..]], &mut [&mut m1[..], &mut m2[..]])
                        .unwrap();
                    assert!(multi_stats[0].backward_error < 1e-14);
                    assert!(multi_stats[1].backward_error < 1e-14);
                    for i in 0..5 {
                        assert!((m1[i] - x1_true[i]).abs() < 1e-13);
                        assert!((m2[i] - x2_true[i]).abs() < 1e-13);
                    }
                }
            }
        }

        #[test]
        fn faer_llt_reuses_symbolic_and_reports_non_positive_pivot() {
            let a1 = poisson_5x5(MatrixStorage::SymmetricLower, 1.0);
            let a2 = a1
                .with_updated_values(a1.values().iter().map(|v| v * 3.0).collect())
                .unwrap();

            let mut solver = FaerLltSolver::default();
            let v0 = VersionChain::new();
            let sym = solver.analyze(&a1.pattern(), v0.pattern).unwrap();
            let fac1 = solver.factorize(sym.as_ref(), &a1, v0.numeric).unwrap();
            let v1 = v0.bump_numeric();
            let fac2 = solver.factorize(sym.as_ref(), &a2, v1.numeric).unwrap();
            assert_eq!(solver.symbolic_analyze_count(), 1);
            assert_eq!(solver.symbolic_reuse_count(), 1);

            let rhs = [1.0, 2.0, 3.0, 4.0, 5.0];
            let (mut x1, mut x2) = ([0.0; 5], [0.0; 5]);
            fac1.solve(&rhs, &mut x1).unwrap();
            fac2.solve(&rhs, &mut x2).unwrap();
            for i in 0..5 {
                assert!((x1[i] - 3.0 * x2[i]).abs() < 1e-13);
            }

            // Config version change rejects stale symbolic handle.
            solver.set_config_version(v0.solver_config);
            let sym_cfg = solver.analyze(&a1.pattern(), v0.pattern).unwrap();
            solver.set_config_version(v0.bump_solver_config(false).solver_config);
            assert_eq!(
                solver
                    .factorize(sym_cfg.as_ref(), &a1, v0.numeric)
                    .err()
                    .unwrap()
                    .code
                    .as_str(),
                ErrorCode::VERSION_MISMATCH
            );

            // Indefinite saddle-point fails with NonPositivePivot + faer_lu suggestion.
            let saddle = CscMatrix::from_triplets(
                3,
                3,
                MatrixStorage::SymmetricLower,
                &[(0, 0, 2.0), (1, 1, 2.0), (2, 0, 1.0), (2, 2, 0.0)],
            )
            .unwrap();
            let vs = VersionChain::new();
            let ss = solver.analyze(&saddle.pattern(), vs.pattern).unwrap();
            let err = solver.factorize(ss.as_ref(), &saddle, vs.numeric).err().unwrap();
            assert_eq!(err.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
            assert!(err
                .suggestions
                .iter()
                .any(|s| s.plugin_id.as_deref() == Some(SOLVER_FAER_LU_ID)));
        }

        #[test]
        fn faer_lu_solves_saddle_point_and_unsymmetric_with_symbolic_reuse() {
            // Symmetric indefinite Lagrange saddle-point:
            // [[2, 0, 1], [0, 3, -1], [1, -1, 0]] x = [4, 5, 1]
            let saddle = CscMatrix::from_triplets(
                3,
                3,
                MatrixStorage::General,
                &[
                    (0, 0, 2.0),
                    (0, 2, 1.0),
                    (1, 1, 3.0),
                    (1, 2, -1.0),
                    (2, 0, 1.0),
                    (2, 1, -1.0),
                ],
            )
            .unwrap();
            let x_true = [2.0, 1.0, 0.0]; // [4, 3, 1] -> compute exact b
            let mut b = [0.0; 3];
            saddle.spmv(&x_true, &mut b).unwrap();

            let mut solver = FaerLuSolver::new(FaerLuConfig {
                deterministic: true,
                thread_budget: 1,
                ..Default::default()
            })
            .unwrap();
            let v0 = VersionChain::new();
            let sym = solver.analyze_typed(&saddle.pattern(), v0.pattern).unwrap();
            let fac1 = solver.factorize_typed(&sym, &saddle, v0.numeric).unwrap();
            let mut out = [0.0; 3];
            let stats = fac1.solve_with_stats(&b, &mut out).unwrap();
            assert!(stats.backward_error < 1e-14);
            for i in 0..3 {
                assert!((out[i] - x_true[i]).abs() < 1e-13);
            }

            // Symbolic reuse on updated numeric values (unsymmetric update on same pattern!).
            let scaled_vals: Vec<f64> = saddle.values().iter().map(|v| v * 2.5).collect();
            let saddle2 = saddle.with_updated_values(scaled_vals).unwrap();
            let v1 = v0.bump_numeric();
            let fac2 = solver.factorize_typed(&sym, &saddle2, v1.numeric).unwrap();
            assert!(fac2.symbolic_reused());
            assert_eq!(solver.symbolic_analyze_count(), 1);
            assert_eq!(solver.symbolic_reuse_count(), 1);

            let mut out2 = [0.0; 3];
            let stats2 = fac2.solve_with_stats(&b, &mut out2).unwrap();
            assert!(stats2.backward_error < 1e-14);
            for i in 0..3 {
                assert!((out2[i] - x_true[i] / 2.5).abs() < 1e-13);
            }

            // Half-triangle storage MUST be rejected with pass.expand_symmetry suggestion!
            let half = CscMatrix::from_triplets(
                2,
                2,
                MatrixStorage::SymmetricLower,
                &[(0, 0, 2.0), (1, 1, 3.0)],
            )
            .unwrap();
            let err_half = solver.analyze(&half.pattern(), VersionChain::new().pattern).err().unwrap();
            assert_eq!(err_half.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
            assert!(err_half
                .suggestions
                .iter()
                .any(|s| s.plugin_id.as_deref() == Some(PASS_EXPAND_SYMMETRY_ID)));

            // SolverConfigVersion invalidation.
            solver.set_config_version(v0.solver_config);
            let sym_cfg = solver.analyze(&saddle.pattern(), v0.pattern).unwrap();
            solver.set_config_version(v0.bump_solver_config(false).solver_config);
            assert_eq!(
                solver
                    .factorize(sym_cfg.as_ref(), &saddle, v0.numeric)
                    .err()
                    .unwrap()
                    .code
                    .as_str(),
                ErrorCode::VERSION_MISMATCH
            );
        }

        #[test]
        fn faer_lu_distinguishes_structural_zero_pivot_and_numerical_singularity() {
            let solver = FaerLuSolver::default();

            // 1. Structurally singular matrix (empty column 1) -> SymbolicSingular => ZeroPivot (structural).
            let struct_sing = CscMatrix::from_triplets(
                2,
                2,
                MatrixStorage::General,
                &[(0, 0, 1.0)],
            )
            .unwrap();
            let v1 = VersionChain::new();
            let s1 = solver.analyze(&struct_sing.pattern(), v1.pattern).unwrap();
            let err1 = solver
                .factorize(s1.as_ref(), &struct_sing, v1.numeric)
                .err()
                .expect("structurally singular matrix must fail LU");
            assert_eq!(err1.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
            assert_eq!(
                err1.context.get("pivot_kind").and_then(|v| v.as_str()),
                Some("structural_zero_pivot")
            );

            // 2. Numerically singular [[1, 1], [1, 1]] (faer pitfall #5: factorize_numeric_lu returns Ok,
            //    probe catches zero U-pivot / Inf / NaN at factorize time!).
            let num_sing = CscMatrix::from_triplets(
                2,
                2,
                MatrixStorage::General,
                &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
            )
            .unwrap();
            let v2 = VersionChain::new();
            let s2 = solver.analyze(&num_sing.pattern(), v2.pattern).unwrap();
            let err2 = solver
                .factorize(s2.as_ref(), &num_sing, v2.numeric)
                .err()
                .expect("numerically singular [[1,1],[1,1]] must be caught by probe");
            assert_eq!(err2.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
            assert_eq!(
                err2.context.get("pivot_kind").and_then(|v| v.as_str()),
                Some("numerical_zero_u_pivot")
            );
        }

        #[test]
        fn precond_jacobi_ic0_and_ilu0_setup_refactorize_and_apply() {
            let spd = poisson_5x5(MatrixStorage::SymmetricLower, 1.0);
            let spd2 = spd
                .with_updated_values(spd.values().iter().map(|v| v * 4.0).collect())
                .unwrap();

            // Jacobi (SPD)
            let mut jac = JacobiPrecondPlugin::try_from_csc(&spd).unwrap();
            assert!(jac.is_spd());
            let mut z = [0.0; 5];
            jac.apply(&[2.0; 5], &mut z).unwrap();
            assert_eq!(z, [1.0; 5]);

            // Jacobi via trait LinearOperator::setup
            jac.setup(&spd2).unwrap();
            jac.apply(&[8.0; 5], &mut z).unwrap();
            assert_eq!(z, [1.0; 5]);

            // Jacobi rejects non-positive diagonal
            let bad_diag = CscMatrix::from_triplets(
                2,
                2,
                MatrixStorage::SymmetricLower,
                &[(0, 0, 2.0), (1, 1, -1.0)],
            )
            .unwrap();
            assert_eq!(
                JacobiPrecondPlugin::try_from_csc(&bad_diag)
                    .unwrap_err()
                    .code
                    .as_str(),
                ErrorCode::NUMERICAL_FAILURE
            );

            // IC(0) (SPD) + zero-alloc refactorize_from_csc
            let mut ic0 = Ic0PrecondPlugin::try_from_csc(&spd).unwrap();
            assert!(ic0.is_spd());
            let mut z_ic1 = [0.0; 5];
            ic0.apply(&[1.0, 0.0, 0.0, 0.0, 0.0], &mut z_ic1).unwrap();
            // For tridiagonal SPD, IC(0) has zero fill => exact Cholesky inverse!
            let mut check = [0.0; 5];
            spd.spmv(&z_ic1, &mut check).unwrap();
            assert!((check[0] - 1.0).abs() < 1e-13);
            for c in &check[1..] {
                assert!(c.abs() < 1e-13);
            }
            ic0.refactorize_from_csc(&spd2).unwrap();
            let mut z_ic2 = [0.0; 5];
            ic0.apply(&[4.0, 0.0, 0.0, 0.0, 0.0], &mut z_ic2).unwrap();
            for i in 0..5 {
                assert!((z_ic2[i] - z_ic1[i]).abs() < 1e-13);
            }

            // ILU(0) (non-SPD) + refactorize_from_csc
            let mut ilu0 = Ilu0PrecondPlugin::try_from_csc(&spd).unwrap();
            assert!(!ilu0.is_spd());
            let mut z_ilu = [0.0; 5];
            ilu0.apply(&[1.0, 0.0, 0.0, 0.0, 0.0], &mut z_ilu).unwrap();
            for i in 0..5 {
                assert!((z_ilu[i] - z_ic1[i]).abs() < 1e-13);
            }
            ilu0.refactorize_from_csc(&spd2).unwrap();
        }

        #[test]
        fn full_newton_with_faer_llt_reuses_symbolic_across_steps_and_faer_lu_handles_unsymmetric_tangent() {
            struct CoupledPoly {
                unsymmetric: bool,
            }
            impl NonlinearEvaluator for CoupledPoly {
                type CommittedState = Vec<f64>;
                type TrialHandle = Vec<f64>;
                fn num_dofs(&self) -> usize {
                    2
                }
                fn evaluate_trial(
                    &self,
                    _committed: &Self::CommittedState,
                    u: &[f64],
                    lf: f64,
                    need_tangent: bool,
                ) -> KernelResult<TrialEvaluation<Vec<f64>>> {
                    let (f0, f1, k01, k10) = if self.unsymmetric {
                        (
                            3.0 * u[0] + 0.5 * u[0].powi(3) - 0.8 * u[1],
                            -0.3 * u[0] + 4.0 * u[1] + 0.5 * u[1].powi(3),
                            -0.8,
                            -0.3,
                        )
                    } else {
                        (
                            3.0 * u[0] + 0.5 * u[0].powi(3) - 0.5 * u[1],
                            -0.5 * u[0] + 4.0 * u[1] + 0.5 * u[1].powi(3),
                            -0.5,
                            -0.5,
                        )
                    };
                    let f_int = vec![f0, f1];
                    let f_ext = vec![8.0 * lf, 6.0 * lf];
                    let residual = vec![f_ext[0] - f_int[0], f_ext[1] - f_int[1]];
                    let tangent = if need_tangent {
                        let k00 = 3.0 + 1.5 * u[0] * u[0];
                        let k11 = 4.0 + 1.5 * u[1] * u[1];
                        if self.unsymmetric {
                            Some(CscMatrix::from_triplets(
                                2,
                                2,
                                MatrixStorage::General,
                                &[(0, 0, k00), (0, 1, k01), (1, 0, k10), (1, 1, k11)],
                            )?)
                        } else {
                            Some(CscMatrix::from_triplets(
                                2,
                                2,
                                MatrixStorage::SymmetricLower,
                                &[(0, 0, k00), (1, 0, k10), (1, 1, k11)],
                            )?)
                        }
                    } else {
                        None
                    };
                    Ok(TrialEvaluation {
                        tangent,
                        f_int,
                        f_ext,
                        residual,
                        physical_system: None,
                        trial: u.to_vec(),
                    })
                }
                fn commit_trial(
                    &self,
                    _committed: &Self::CommittedState,
                    u: &[f64],
                    _lf: f64,
                    _t: Vec<f64>,
                ) -> KernelResult<Vec<f64>> {
                    Ok(u.to_vec())
                }
            }

            let newton = FullNewtonSolver::new(NewtonConfig {
                rel_tol: 1e-12,
                abs_tol: 1e-12,
                max_iters: 20,
                ..Default::default()
            })
            .unwrap();

            // 1. Symmetric SPD tangent with FaerLltSolver: symbolic analyzed ONCE across all increments!
            let llt = FaerLltSolver::default();
            let res_llt = newton
                .run_incremental(
                    CutbackConfig {
                        initial_step_size: 0.5,
                        max_step_size: 0.5,
                        ..Default::default()
                    },
                    vec![0.0, 0.0],
                    &[0.0, 0.0],
                    0.0,
                    &[1.0],
                    &CoupledPoly { unsymmetric: false },
                    &llt,
                    None,
                    None,
                )
                .unwrap();
            assert_eq!(res_llt.increments.len(), 2);
            assert_eq!(llt.symbolic_analyze_count(), 1);
            assert!(llt.symbolic_reuse_count() >= 2);

            // 2. Unsymmetric tangent (non-associated plasticity analog) with FaerLuSolver!
            let lu = FaerLuSolver::default();
            let res_lu = newton
                .run_incremental(
                    CutbackConfig {
                        initial_step_size: 0.5,
                        max_step_size: 0.5,
                        ..Default::default()
                    },
                    vec![0.0, 0.0],
                    &[0.0, 0.0],
                    0.0,
                    &[1.0],
                    &CoupledPoly { unsymmetric: true },
                    &lu,
                    None,
                    None,
                )
                .unwrap();
            assert_eq!(res_lu.increments.len(), 2);
            assert_eq!(lu.symbolic_analyze_count(), 1);
            assert!(lu.symbolic_reuse_count() >= 2);
        }
    }

    #[cfg(all(feature = "backend-faer", feature = "backend-krylov"))]
    mod krylov_tests {
        use kits::variational::solver::{IdentityPreconditioner, IterativeLinearSolver};

        use super::*;

        fn poisson_n(n: usize, storage: MatrixStorage) -> CscMatrix {
            let mut triplets = Vec::new();
            for i in 0..n {
                triplets.push((i, i, 2.0));
                if i + 1 < n {
                    match storage {
                        MatrixStorage::SymmetricLower => triplets.push((i + 1, i, -1.0)),
                        MatrixStorage::SymmetricUpper => triplets.push((i, i + 1, -1.0)),
                        MatrixStorage::General => {
                            triplets.push((i + 1, i, -1.0));
                            triplets.push((i, i + 1, -1.0));
                        }
                    }
                }
            }
            CscMatrix::from_triplets(n, n, storage, &triplets).unwrap()
        }

        #[test]
        fn pcg_converges_with_none_jacobi_and_ic0_and_rejects_ilu0() {
            let a = poisson_n(12, MatrixStorage::SymmetricLower);
            let x_true: Vec<f64> = (0..12).map(|i| ((i + 1) as f64) * 0.25).collect();
            let mut b = vec![0.0; 12];
            a.spmv(&x_true, &mut b).unwrap();

            let pcg = KrystPcgSolver::default();

            // 1. Unpreconditioned
            let mut x0 = vec![0.0; 12];
            let s0 = pcg.solve(&a, None, &b, &mut x0, 1e-12, 200).unwrap();
            assert!(s0.converged, "PCG none failed: {:?}", s0);
            for i in 0..12 {
                assert!((x0[i] - x_true[i]).abs() < 1e-10);
            }

            // 2. Jacobi preconditioner (via Arc fast path)
            let jac = Arc::new(JacobiPrecondPlugin::try_from_csc(&a).unwrap());
            let mut x1 = vec![0.0; 12];
            let s1 = pcg.solve_csc(&a, Some(jac), &b, &mut x1, 1e-12, 200).unwrap();
            assert!(s1.converged);
            for i in 0..12 {
                assert!((x1[i] - x_true[i]).abs() < 1e-10);
            }

            // 3. IC(0) preconditioner (exact on 1D tridiagonal -> converges in 1-2 iters!)
            let ic0 = Arc::new(Ic0PrecondPlugin::try_from_csc(&a).unwrap());
            let mut x2 = vec![0.0; 12];
            let s2 = pcg.solve_csc(&a, Some(ic0), &b, &mut x2, 1e-12, 50).unwrap();
            assert!(s2.converged);
            assert!(s2.iterations <= 3, "IC0 on tridiagonal took {} iters", s2.iterations);
            for i in 0..12 {
                assert!((x2[i] - x_true[i]).abs() < 1e-10);
            }

            // 4. Non-SPD ILU(0) MUST be rejected by PCG with CAPABILITY_MISMATCH!
            let ilu0 = Ilu0PrecondPlugin::try_from_csc(&a).unwrap();
            let mut x_bad = vec![0.0; 12];
            assert_eq!(
                pcg.solve(&a, Some(&ilu0), &b, &mut x_bad, 1e-10, 50)
                    .unwrap_err()
                    .code
                    .as_str(),
                ErrorCode::CAPABILITY_MISMATCH
            );
        }

        #[test]
        fn gmres_solves_unsymmetric_and_saddle_point_with_ilu0() {
            // Unsymmetric 5x5 convection-diffusion matrix
            let mut triplets = Vec::new();
            for i in 0..5 {
                triplets.push((i, i, 4.0));
                if i + 1 < 5 {
                    triplets.push((i, i + 1, -1.5));
                    triplets.push((i + 1, i, -0.5));
                }
            }
            let a = CscMatrix::from_triplets(5, 5, MatrixStorage::General, &triplets).unwrap();
            let x_true = [1.0, -2.0, 0.5, 3.0, -1.5];
            let mut b = [0.0; 5];
            a.spmv(&x_true, &mut b).unwrap();

            let gmres = KrystGmresSolver::try_new(KrystGmresConfig {
                restart: 10,
                deterministic: true,
            })
            .unwrap();
            let ilu0 = Arc::new(Ilu0PrecondPlugin::try_from_csc(&a).unwrap());
            let mut x = [0.0; 5];
            let stats = gmres
                .solve_csc(&a, Some(ilu0), &b, &mut x, 1e-12, 50)
                .unwrap();
            assert!(stats.converged, "GMRES+ILU0 stats: {:?}", stats);
            for i in 0..5 {
                assert!((x[i] - x_true[i]).abs() < 1e-10);
            }

            // Saddle-point solved by unpreconditioned GMRES
            let saddle = CscMatrix::from_triplets(
                3,
                3,
                MatrixStorage::General,
                &[
                    (0, 0, 2.0),
                    (0, 2, 1.0),
                    (1, 1, 3.0),
                    (1, 2, -1.0),
                    (2, 0, 1.0),
                    (2, 1, -1.0),
                ],
            )
            .unwrap();
            let xs = [1.5, -0.5, 2.0];
            let mut bs = [0.0; 3];
            saddle.spmv(&xs, &mut bs).unwrap();
            let mut x_out = [0.0; 3];
            let st_s = gmres.solve_csc(&saddle, None, &bs, &mut x_out, 1e-12, 50).unwrap();
            assert!(st_s.converged);
            for i in 0..3 {
                assert!((x_out[i] - xs[i]).abs() < 1e-10);
            }
        }

        #[test]
        fn oxiblas_minres_solves_spd_and_saddle_point_and_rejects_ilu0() {
            let minres = OxiblasMinresSolver::default();

            // 1. 10x10 1D Poisson SPD (verified broken in kryst, exact in oxiblas-sparse per #5!)
            let poisson = poisson_n(10, MatrixStorage::SymmetricLower);
            let x_p: Vec<f64> = (0..10).map(|i| (i as f64 + 1.0) * 0.5).collect();
            let mut b_p = vec![0.0; 10];
            poisson.spmv(&x_p, &mut b_p).unwrap();

            let mut out_p = vec![0.0; 10];
            let sp = minres
                .solve_csc(&poisson, None, &b_p, &mut out_p, 1e-12, 100)
                .unwrap();
            assert!(sp.converged, "MINRES Poisson failed: {:?}", sp);
            for i in 0..10 {
                assert!((out_p[i] - x_p[i]).abs() < 1e-10);
            }

            // 2. 3x3 symmetric indefinite saddle-point: unpreconditioned AND SPD-preconditioned!
            let saddle = CscMatrix::from_triplets(
                3,
                3,
                MatrixStorage::SymmetricLower,
                &[(0, 0, 2.0), (1, 1, 3.0), (2, 0, 1.0), (2, 1, -1.0)],
            )
            .unwrap();
            let x_s = [2.0, -1.0, 0.5];
            let mut b_s = [0.0; 3];
            saddle.spmv(&x_s, &mut b_s).unwrap();

            let mut out_s1 = [0.0; 3];
            let s1 = minres
                .solve_csc(&saddle, None, &b_s, &mut out_s1, 1e-12, 50)
                .unwrap();
            assert!(s1.converged);
            for i in 0..3 {
                assert!((out_s1[i] - x_s[i]).abs() < 1e-10);
            }

            // Identity preconditioner (guaranteed SPD)
            let id_pc = IdentityPreconditioner;
            let mut out_s2 = [0.0; 3];
            let s2 = minres
                .solve_csc(&saddle, Some(&id_pc), &b_s, &mut out_s2, 1e-12, 50)
                .unwrap();
            assert!(s2.converged);
            for i in 0..3 {
                assert!((out_s2[i] - x_s[i]).abs() < 1e-10);
            }

            // SPD diagonal preconditioner on Poisson
            let jac = JacobiPrecondPlugin::try_from_csc(&poisson).unwrap();
            let mut out_p2 = vec![0.0; 10];
            let sp2 = minres
                .solve_csc(&poisson, Some(&jac), &b_p, &mut out_p2, 1e-12, 100)
                .unwrap();
            assert!(sp2.converged);
            for i in 0..10 {
                assert!((out_p2[i] - x_p[i]).abs() < 1e-10);
            }

            // 3. Non-SPD ILU(0) MUST be rejected by MINRES with CAPABILITY_MISMATCH!
            let ilu0 = Ilu0PrecondPlugin::try_from_csc(&poisson).unwrap();
            let mut out_bad = vec![0.0; 10];
            assert_eq!(
                minres
                    .solve_csc(&poisson, Some(&ilu0), &b_p, &mut out_bad, 1e-10, 50)
                    .unwrap_err()
                    .code
                    .as_str(),
                ErrorCode::CAPABILITY_MISMATCH
            );

            // 4. Unsymmetric matrix MUST be rejected by MINRES!
            let unsym = CscMatrix::from_triplets(
                2,
                2,
                MatrixStorage::General,
                &[(0, 0, 2.0), (0, 1, 1.0), (1, 0, 3.0), (1, 1, 2.0)],
            )
            .unwrap();
            let mut out_u = [0.0; 2];
            assert_eq!(
                minres
                    .solve_csc(&unsym, None, &[1.0, 1.0], &mut out_u, 1e-10, 20)
                    .unwrap_err()
                    .code
                    .as_str(),
                ErrorCode::CAPABILITY_MISMATCH
            );
        }
    }
}
