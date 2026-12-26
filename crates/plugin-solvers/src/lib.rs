//! Constraint passes and third-party linear solver adapters plugin crate.
//!
//! ## Feature Quarantine
//! Third-party solver backend `faer` is strictly quarantined behind Cargo feature
//! `backend-faer` (enabled by default). Compiling with `--no-default-features`
//! builds all pure-Rust constraint passes and plugin registration descriptors with
//! zero third-party linear algebra dependencies.

use kernel::plugin::{PluginDescriptor, PluginRegistry};
use kernel::telemetry::KernelResult;
use serde::{Deserialize, Serialize};

pub mod spc;

#[cfg(feature = "backend-faer")]
pub mod faer_llt;

pub use spc::{
    spc_elimination_descriptor, SpcEliminationPass, CONSTRAINT_ELIMINATION_ID,
    CONSTRAINT_PASS_SLOT,
};

#[cfg(feature = "backend-faer")]
pub use faer_llt::{
    faer_llt_descriptor, FaerLltConfig, FaerLltSolver, FaerNumericFactor, FaerSymbolicFactor,
    SupernodalMode, LINEAR_SOLVER_SLOT, SOLVER_FAER_LLT_ID,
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
    let mut descriptors = vec![spc_elimination_descriptor()];
    #[cfg(feature = "backend-faer")]
    {
        descriptors.push(faer_llt_descriptor());
    }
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
    use kernel::telemetry::ErrorCode;
    use kits::diagnostics::DomainErrorCode;
    use kits::variational::case::{ConstraintRowKind, ConstraintSet, ConstraintTerm, LinearConstraintRow};
    use kits::variational::dof::{ConstraintId, DofKind, DofLayoutBuilder};
    use kits::variational::mesh::NodeId;
    use kits::variational::system::{
        compute_support_reactions, PhysicalSystem, RecoveryStack, SystemPass, SystemSolution,
    };

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    /// 3-node 1D bar with 2 springs: k1 = 10 (DOF 0-1), k2 = 20 (DOF 1-2).
    /// Full stiffness matrix (symmetric):
    ///   [ 10, -10,   0 ]
    ///   [-10,  30, -20 ]
    ///   [  0, -20,  20 ]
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

    #[test]
    fn types_are_send_sync() {
        assert_send_sync::<SpcEliminationPass>();
        #[cfg(feature = "backend-faer")]
        {
            assert_send_sync::<FaerLltSolver>();
            assert_send_sync::<FaerSymbolicFactor>();
            assert_send_sync::<FaerNumericFactor>();
        }
    }

    #[test]
    fn spc_elimination_zero_prescribed_all_storages() {
        // Fix DOF 0 = 0, force +20 at DOF 2:
        // K_ff = [[30, -20], [-20, 20]], f_f = [0, 20]
        // Exact u_f = [2.0, 3.0], full u = [0.0, 2.0, 3.0]
        // Exact reaction r = K_orig * u - f_orig = [-20.0, 0.0, 0.0]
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

            // PhysicalSystem must remain completely untouched.
            assert_eq!(phys.stiffness, orig_k);
            assert_eq!(phys.f_ext, orig_f);

            // ReducedSystem preserves storage, symmetry, SPD, and updates dimensions.
            assert_eq!(reduced.active_dof_count, 2);
            assert_eq!(reduced.matrix.nrows(), 2);
            assert_eq!(reduced.matrix.ncols(), 2);
            assert_eq!(reduced.matrix.storage(), storage);
            assert_eq!(reduced.properties.dim, Some((2, 2)));
            assert_eq!(reduced.properties.symmetry, Symmetry::Symmetric);
            assert_eq!(
                reduced.properties.expected_definiteness,
                ExpectedDefiniteness::PositiveDefinite
            );
            assert_eq!(reduced.rhs, vec![0.0, 20.0]);

            // Verify K_ff * [2, 3] == [0, 20].
            let mut check = [0.0; 2];
            reduced.matrix.spmv(&[2.0, 3.0], &mut check).unwrap();
            assert!((check[0] - 0.0).abs() < 1e-14);
            assert!((check[1] - 20.0).abs() < 1e-14);

            // Recover full displacement through RecoveryStack.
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

            // Exact reactions from untouched PhysicalSystem: r = K_orig * u - f_orig.
            let mut f_int = vec![0.0; 3];
            phys.stiffness.spmv(&recovered.u, &mut f_int).unwrap();
            let r = compute_support_reactions(&f_int, &phys.f_ext, None, None).unwrap();
            assert!((r[0] - (-20.0)).abs() < 1e-13);
            assert!(r[1].abs() < 1e-13);
            assert!(r[2].abs() < 1e-13);
            // Global force equilibrium: sum(f_ext) + sum(r) = 20 + (-20) = 0.
            assert!((phys.f_ext.iter().sum::<f64>() + r.iter().sum::<f64>()).abs() < 1e-13);
        }
    }

    #[test]
    fn spc_elimination_nonzero_prescribed_all_storages_and_exact_reactions() {
        // Prescribed u_0 = 1.5, u_2 = 4.5, external load f_1 = 5.0 at free middle DOF 1.
        // Equilibrium at DOF 1: -10*u_0 + 30*u_1 - 20*u_2 = 5.0
        // => 30*u_1 = 5.0 + 10*1.5 + 20*4.5 = 110.0 => u_1 = 110.0 / 30.0 = 11/3.
        // Reactions r = K_orig * u - f_orig:
        //   r_0 = 10*(1.5) - 10*(11/3) = 15 - 110/3 = -65/3
        //   r_1 = 0
        //   r_2 = -20*(11/3) + 20*(4.5) = -220/3 + 90 = 50/3
        // Global force balance: r_0 + f_1 + r_2 = -65/3 + 15/3 + 50/3 = 0!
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

            assert_eq!(reduced.active_dof_count, 1);
            assert_eq!(reduced.matrix.values(), &[30.0]);
            assert!((reduced.rhs[0] - 110.0).abs() < 1e-12);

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

            // Exact reactions r = K_orig * u - f_orig
            let mut k_u = vec![0.0; 3];
            phys.stiffness.spmv(&recovered.u, &mut k_u).unwrap();
            let r = compute_support_reactions(&k_u, &phys.f_ext, None, None).unwrap();
            assert!((r[0] - (-65.0 / 3.0)).abs() < 1e-12);
            assert!(r[1].abs() < 1e-12);
            assert!((r[2] - (50.0 / 3.0)).abs() < 1e-12);
            assert!((r.iter().sum::<f64>() + phys.f_ext.iter().sum::<f64>()).abs() < 1e-12);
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

        // 1. Direct backward rejects bumped numeric version.
        let mut bad_num = valid_sol.clone();
        bad_num.versions = bad_num.versions.bump_numeric();
        assert_eq!(
            pass.backward(bad_num, &token).unwrap_err().code.as_str(),
            DomainErrorCode::UndoTokenMismatch.as_str()
        );

        // 2. Direct backward rejects bumped RHS version.
        let mut bad_rhs = valid_sol.clone();
        bad_rhs.versions = bad_rhs.versions.bump_rhs_only();
        assert_eq!(
            pass.backward(bad_rhs, &token).unwrap_err().code.as_str(),
            DomainErrorCode::UndoTokenMismatch.as_str()
        );

        // 3. Direct backward rejects wrong subcase.
        let mut bad_sc = valid_sol.clone();
        bad_sc.subcase_id = 99;
        assert_eq!(
            pass.backward(bad_sc, &token).unwrap_err().code.as_str(),
            DomainErrorCode::UndoTokenMismatch.as_str()
        );

        // 4. RecoveryStack also rejects stale version.
        let mut stack = RecoveryStack::new();
        stack.push(pass.clone(), token.clone());
        let mut stale = valid_sol.clone();
        stale.versions = phys.versions; // physical versions instead of reduced versions!
        assert_eq!(
            stack.recover(stale).unwrap_err().code.as_str(),
            DomainErrorCode::UndoTokenMismatch.as_str()
        );

        // 5. Direct backward rejects non-finite reduced solution.
        let mut nan_sol = valid_sol;
        nan_sol.u[0] = f64::NAN;
        assert_eq!(
            pass.backward(nan_sol, &token).unwrap_err().code.as_str(),
            DomainErrorCode::NonFiniteValue.as_str()
        );
    }

    #[test]
    fn spc_constructors_and_edge_cases() {
        // Duplicate identical DOF deduplicates; conflicting duplicate fails.
        let dedup = SpcEliminationPass::try_new(vec![(1, 0.5), (1, 0.5)]).unwrap();
        assert_eq!(dedup.prescribed(), &[(1, 0.5)]);
        assert_eq!(
            SpcEliminationPass::try_new(vec![(1, 0.5), (1, 1.5)])
                .unwrap_err()
                .code
                .as_str(),
            DomainErrorCode::SingularConstraint.as_str()
        );
        assert_eq!(
            SpcEliminationPass::try_new(vec![(0, f64::NAN)])
                .unwrap_err()
                .code
                .as_str(),
            DomainErrorCode::NonFiniteValue.as_str()
        );

        // from_constraint_set accepts scaled SPC (2*u_0 = 6 => u_0 = 3) and rejects MPC.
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

        // from_support_matrix
        let c_s = CscMatrix::from_triplets(
            1,
            3,
            MatrixStorage::General,
            &[(0, 2, 4.0)],
        )
        .unwrap();
        let from_mat = SpcEliminationPass::from_support_matrix(&c_s, &[8.0]).unwrap();
        assert_eq!(from_mat.prescribed(), &[(2, 2.0)]);

        // All DOFs constrained (0x0 reduced system) recovers all prescribed values.
        let phys = make_two_spring_physical_system(MatrixStorage::SymmetricLower, vec![1.0, 2.0, 3.0]);
        let all_fixed = Arc::new(
            SpcEliminationPass::try_new(vec![(0, 1.0), (1, 2.0), (2, 3.0)]).unwrap(),
        );
        let (red_empty, tok_empty) = all_fixed.forward(phys.into_initial_reduced()).unwrap();
        assert_eq!(red_empty.active_dof_count, 0);
        assert_eq!(red_empty.matrix.nrows(), 0);
        assert!(red_empty.rhs.is_empty());
        let rec_empty = all_fixed
            .backward(
                SystemSolution {
                    versions: red_empty.versions,
                    subcase_id: red_empty.subcase_id,
                    u: vec![],
                    lambda_support: None,
                    lambda_mpc: None,
                },
                &tok_empty,
            )
            .unwrap();
        assert_eq!(rec_empty.u, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn plugin_registration_and_capability_negotiation() {
        let mut reg = PluginRegistry::new();
        register_plugins(&mut reg).unwrap();
        assert!(reg.get(CONSTRAINT_ELIMINATION_ID).is_some());

        #[cfg(feature = "backend-faer")]
        {
            assert!(reg.get(SOLVER_FAER_LLT_ID).is_some());

            // SPD symmetric system is accepted by solver.faer_llt.
            let spd = SystemProperties {
                symmetry: Symmetry::Symmetric,
                expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
                needs_pivoting: NeedsPivoting::No,
                precond_requirement: PrecondRequirement::None,
                storage: MatrixStorage::SymmetricLower,
                dim: Some((10, 10)),
                is_saddle_point: false,
                ..Default::default()
            };
            assert!(reg
                .validate_solver_compatibility(&spd, SOLVER_FAER_LLT_ID, None)
                .is_ok());

            // Saddle-point indefinite system MUST be rejected with CAPABILITY_MISMATCH.
            let saddle = SystemProperties {
                symmetry: Symmetry::Symmetric,
                expected_definiteness: ExpectedDefiniteness::Indefinite,
                needs_pivoting: NeedsPivoting::Partial,
                precond_requirement: PrecondRequirement::None,
                storage: MatrixStorage::General,
                dim: Some((10, 10)),
                is_saddle_point: true,
                ..Default::default()
            };
            assert_eq!(
                reg.validate_solver_compatibility(&saddle, SOLVER_FAER_LLT_ID, None)
                    .unwrap_err()
                    .code
                    .as_str(),
                ErrorCode::CAPABILITY_MISMATCH
            );
        }
    }

    #[cfg(feature = "backend-faer")]
    mod faer_tests {
        use kits::variational::solver::LinearSolver;

        use super::*;

        /// 5x5 1D Poisson SPD tridiagonal matrix: diag = 2, off-diag = -1.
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

                    // Single RHS
                    let mut out1 = [0.0; 5];
                    let stats = fac.solve_with_stats(&b1, &mut out1).unwrap();
                    assert!(stats.backward_error < 1e-14, "berr={}", stats.backward_error);
                    assert_eq!(stats.dim, 5);
                    assert_eq!(stats.nrhs, 1);
                    for i in 0..5 {
                        assert!((out1[i] - x1_true[i]).abs() < 1e-13);
                    }

                    // Multi RHS
                    let mut m1 = [0.0; 5];
                    let mut m2 = [0.0; 5];
                    let multi_stats = fac
                        .solve_multi_with_stats(&[&b1[..], &b2[..]], &mut [&mut m1[..], &mut m2[..]])
                        .unwrap();
                    assert_eq!(multi_stats.len(), 2);
                    assert!(multi_stats[0].backward_error < 1e-14);
                    assert!(multi_stats[1].backward_error < 1e-14);
                    for i in 0..5 {
                        assert!((m1[i] - x1_true[i]).abs() < 1e-13);
                        assert!((m2[i] - x2_true[i]).abs() < 1e-13);
                    }

                    // Zero RHS => exact zero solution and 0.0 backward error.
                    let mut zero_out = [99.0; 5];
                    let zstats = fac.solve_with_stats(&[0.0; 5], &mut zero_out).unwrap();
                    assert_eq!(zstats.backward_error, 0.0);
                    assert_eq!(zero_out, [0.0; 5]);
                }
            }
        }

        #[test]
        fn faer_llt_reuses_symbolic_across_numeric_updates_and_rejects_version_mismatches() {
            let a1 = poisson_5x5(MatrixStorage::SymmetricLower, 1.0);
            let a2 = a1
                .with_updated_values(a1.values().iter().map(|v| v * 3.0).collect())
                .unwrap();

            let mut solver = FaerLltSolver::default();
            let v0 = VersionChain::new();

            // Trait-object path (`dyn LinearSolver`).
            let dyn_solver: &dyn LinearSolver = &solver;
            let sym = dyn_solver.analyze(&a1.pattern(), v0.pattern).unwrap();
            assert_eq!(solver.symbolic_analyze_count(), 1);
            assert_eq!(solver.symbolic_reuse_count(), 0);

            // First factorization uses the symbolic factor for the first time.
            let fac1 = dyn_solver.factorize(sym.as_ref(), &a1, v0.numeric).unwrap();
            assert_eq!(solver.symbolic_analyze_count(), 1);
            assert_eq!(solver.factorize_count(), 1);
            assert_eq!(solver.symbolic_reuse_count(), 0);

            // Numeric-only bump preserves PatternVersion -> symbolic factor MUST be reused!
            let v1 = v0.bump_numeric();
            let fac2 = dyn_solver.factorize(sym.as_ref(), &a2, v1.numeric).unwrap();
            assert_eq!(solver.symbolic_analyze_count(), 1);
            assert_eq!(solver.factorize_count(), 2);
            assert_eq!(solver.symbolic_reuse_count(), 1);

            // Check solutions differ by exact 1/3 factor.
            let rhs = [1.0, 2.0, 3.0, 4.0, 5.0];
            let mut x1 = [0.0; 5];
            let mut x2 = [0.0; 5];
            fac1.solve(&rhs, &mut x1).unwrap();
            fac2.solve(&rhs, &mut x2).unwrap();
            for i in 0..5 {
                assert!((x1[i] - 3.0 * x2[i]).abs() < 1e-13);
            }

            // PatternVersion bump -> factorize with old symbolic handle MUST fail with VERSION_MISMATCH.
            let v_new_pat = v1.bump_pattern();
            assert_eq!(
                dyn_solver
                    .factorize(sym.as_ref(), &a2, v_new_pat.numeric)
                    .err()
                    .expect("pattern version mismatch must fail")
                    .code
                    .as_str(),
                ErrorCode::VERSION_MISMATCH
            );

            // SolverConfigVersion change -> factorize with old symbolic handle MUST fail with VERSION_MISMATCH.
            solver.set_config_version(v0.solver_config);
            let sym_cfg = solver.analyze(&a1.pattern(), v0.pattern).unwrap();
            let v_cfg_bumped = v0.bump_solver_config(false);
            solver.set_config_version(v_cfg_bumped.solver_config);
            assert_eq!(
                solver
                    .factorize(sym_cfg.as_ref(), &a1, v0.numeric)
                    .err()
                    .expect("solver config version mismatch must fail")
                    .code
                    .as_str(),
                ErrorCode::VERSION_MISMATCH
            );

            // Typed factorize also rejects config_epoch / supernodal_mode mismatch.
            let mut typed_solver = FaerLltSolver::default();
            let sym_typed = typed_solver.analyze_typed(&a1.pattern(), v0.pattern).unwrap();
            typed_solver
                .set_config(FaerLltConfig {
                    supernodal_mode: SupernodalMode::ForceSimplicial,
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(
                typed_solver
                    .factorize_typed(&sym_typed, &a1, v0.numeric)
                    .err()
                    .expect("supernodal_mode config change must invalidate symbolic handle")
                    .code
                    .as_str(),
                ErrorCode::VERSION_MISMATCH
            );
        }

        #[test]
        fn faer_llt_reports_non_positive_pivot_on_indefinite_and_singular_matrices() {
            let solver = FaerLltSolver::default();

            // 1. Symmetric indefinite saddle-point matrix [[2, 0, 1], [0, 2, 0], [1, 0, 0]].
            let saddle = CscMatrix::from_triplets(
                3,
                3,
                MatrixStorage::SymmetricLower,
                &[(0, 0, 2.0), (1, 1, 2.0), (2, 0, 1.0), (2, 2, 0.0)],
            )
            .unwrap();
            let v = VersionChain::new();
            let sym = solver.analyze(&saddle.pattern(), v.pattern).unwrap();
            let err = solver
                .factorize(sym.as_ref(), &saddle, v.numeric)
                .err()
                .expect("saddle-point matrix must fail Cholesky");
            assert_eq!(err.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
            assert_eq!(
                err.context.get("backend").and_then(|v| v.as_str()),
                Some(SOLVER_FAER_LLT_ID)
            );
            assert_eq!(
                err.context.get("faer_error").and_then(|v| v.as_str()),
                Some("NonPositivePivot")
            );
            assert!(err
                .suggestions
                .iter()
                .any(|s| s.plugin_id.as_deref() == Some("solver.faer_lu")));

            // 2. Negative definite matrix [[-4, 1], [1, -4]].
            let neg_def = CscMatrix::from_triplets(
                2,
                2,
                MatrixStorage::SymmetricLower,
                &[(0, 0, -4.0), (1, 0, 1.0), (1, 1, -4.0)],
            )
            .unwrap();
            let v2 = VersionChain::new();
            let sym2 = solver.analyze(&neg_def.pattern(), v2.pattern).unwrap();
            let err2 = solver
                .factorize(sym2.as_ref(), &neg_def, v2.numeric)
                .err()
                .expect("negative definite matrix must fail Cholesky");
            assert_eq!(err2.code.as_str(), ErrorCode::NUMERICAL_FAILURE);

            // 3. Structurally missing zero diagonal [[0, 1], [1, 2]] must report NonPositivePivot cleanly.
            let missing_diag = CscMatrix::from_triplets(
                2,
                2,
                MatrixStorage::SymmetricLower,
                &[(1, 0, 1.0), (1, 1, 2.0)],
            )
            .unwrap();
            let v3 = VersionChain::new();
            let sym3 = solver.analyze(&missing_diag.pattern(), v3.pattern).unwrap();
            let err3 = solver
                .factorize(sym3.as_ref(), &missing_diag, v3.numeric)
                .err()
                .expect("missing zero diagonal must fail Cholesky");
            assert_eq!(err3.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
        }

        #[test]
        fn faer_llt_rejects_unsymmetric_general_and_non_finite_inputs() {
            let solver = FaerLltSolver::default();

            // Unsymmetric General matrix [[4, 1], [2, 4]].
            let unsym = CscMatrix::from_triplets(
                2,
                2,
                MatrixStorage::General,
                &[(0, 0, 4.0), (0, 1, 1.0), (1, 0, 2.0), (1, 1, 4.0)],
            )
            .unwrap();
            let v = VersionChain::new();
            let sym = solver.analyze(&unsym.pattern(), v.pattern).unwrap();
            assert_eq!(
                solver
                    .factorize(sym.as_ref(), &unsym, v.numeric)
                    .err()
                    .unwrap()
                    .code
                    .as_str(),
                ErrorCode::CAPABILITY_MISMATCH
            );

            // Non-finite matrix entry.
            let nan_mat = CscMatrix::from_triplets(
                2,
                2,
                MatrixStorage::SymmetricLower,
                &[(0, 0, 4.0), (1, 0, f64::NAN), (1, 1, 4.0)],
            )
            .unwrap();
            let v_nan = VersionChain::new();
            let sym_nan = solver.analyze(&nan_mat.pattern(), v_nan.pattern).unwrap();
            assert_eq!(
                solver
                    .factorize(sym_nan.as_ref(), &nan_mat, v_nan.numeric)
                    .err()
                    .unwrap()
                    .code
                    .as_str(),
                DomainErrorCode::NonFiniteValue.as_str()
            );

            // Non-finite RHS entry.
            let spd = poisson_5x5(MatrixStorage::SymmetricLower, 1.0);
            let v_ok = VersionChain::new();
            let sym_ok = solver.analyze(&spd.pattern(), v_ok.pattern).unwrap();
            let fac_ok = solver.factorize(sym_ok.as_ref(), &spd, v_ok.numeric).unwrap();
            let mut out = [0.0; 5];
            assert_eq!(
                fac_ok
                    .solve(&[1.0, f64::INFINITY, 0.0, 0.0, 0.0], &mut out)
                    .unwrap_err()
                    .code
                    .as_str(),
                DomainErrorCode::NonFiniteValue.as_str()
            );
        }

        #[test]
        fn end_to_end_spc_elimination_plus_faer_llt_plus_reaction_recovery() {
            // 4-node 3-spring chain: k = 100 each, fixed u_0 = 0.1, u_3 = 0.5,
            // external nodal forces f_1 = 25.0, f_2 = -10.0.
            let k_orig = CscMatrix::from_triplets(
                4,
                4,
                MatrixStorage::SymmetricLower,
                &[
                    (0, 0, 100.0),
                    (1, 0, -100.0),
                    (1, 1, 200.0),
                    (2, 1, -100.0),
                    (2, 2, 200.0),
                    (3, 2, -100.0),
                    (3, 3, 100.0),
                ],
            )
            .unwrap();
            let f_orig = vec![0.0, 25.0, -10.0, 0.0];

            let mut b = DofLayoutBuilder::new();
            for i in 0..4 {
                b.activate_node_dofs(NodeId(i), &[DofKind::Tx]);
            }
            let phys = PhysicalSystem {
                versions: VersionChain::new(),
                subcase_id: 1,
                dof_layout: b.build_serial(),
                stiffness: k_orig.clone(),
                f_ext: f_orig.clone(),
                constraints_support: None,
                constraints_mpc: None,
                properties: SystemProperties {
                    symmetry: Symmetry::Symmetric,
                    expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
                    needs_pivoting: NeedsPivoting::No,
                    precond_requirement: PrecondRequirement::None,
                    storage: MatrixStorage::SymmetricLower,
                    dim: Some((4, 4)),
                    ..Default::default()
                },
            };

            // Stage 1: SPC elimination (non-zero prescribed displacements).
            let spc = Arc::new(SpcEliminationPass::try_new(vec![(0, 0.1), (3, 0.5)]).unwrap());
            let (reduced, token) = spc.forward(phys.into_initial_reduced()).unwrap();
            let mut stack = RecoveryStack::new();
            stack.push(spc.clone(), token.clone());

            // Stage 2: FaerLltSolver solve.
            let solver = FaerLltSolver::new(FaerLltConfig {
                deterministic: true,
                thread_budget: 1,
                ..Default::default()
            })
            .unwrap();
            let sym = solver
                .analyze_typed(&reduced.matrix.pattern(), reduced.versions.pattern)
                .unwrap();
            let fac = solver
                .factorize_typed(&sym, &reduced.matrix, reduced.versions.numeric)
                .unwrap();

            let mut u_free = vec![0.0; reduced.active_dof_count];
            let stats = fac.solve_with_stats(&reduced.rhs, &mut u_free).unwrap();
            assert!(stats.backward_error < 1e-14);

            // Stage 3: Full displacement recovery via RecoveryStack.
            let full_sol = stack
                .recover(SystemSolution {
                    versions: reduced.versions,
                    subcase_id: reduced.subcase_id,
                    u: u_free,
                    lambda_support: None,
                    lambda_mpc: None,
                })
                .unwrap();

            assert_eq!(full_sol.versions, phys.versions);
            assert!((full_sol.u[0] - 0.1).abs() < 1e-15);
            assert!((full_sol.u[3] - 0.5).abs() < 1e-15);

            // Stage 4: Exact reactions from untouched PhysicalSystem: r = K_orig * u - f_orig.
            let mut f_int = vec![0.0; 4];
            phys.stiffness.spmv(&full_sol.u, &mut f_int).unwrap();
            let reactions = compute_support_reactions(&f_int, &phys.f_ext, None, None).unwrap();

            // Free DOFs (1 and 2) have zero residual/reaction; total force sum is zero.
            assert!(reactions[1].abs() < 1e-12);
            assert!(reactions[2].abs() < 1e-12);
            let total_ext: f64 = phys.f_ext.iter().sum();
            let total_rxn: f64 = reactions.iter().sum();
            assert!((total_ext + total_rxn).abs() < 1e-12);

            // Stage 5: Second subcase reusing the EXACT SAME numeric factorization via transform_rhs_only!
            let f_sc2 = vec![0.0, 50.0, 10.0, 0.0];
            let spc_sc2 = Arc::new(SpcEliminationPass::try_new(vec![(0, 0.0), (3, 0.0)]).unwrap());

            // transform_rhs_only MUST reject a bumped NumericVersion (stiffness changed).
            assert_eq!(
                spc_sc2
                    .transform_rhs_only(&phys.stiffness, &f_sc2, &token, 2, phys.versions.bump_numeric())
                    .err()
                    .expect("transform_rhs_only must reject changed NumericVersion")
                    .code
                    .as_str(),
                ErrorCode::VERSION_MISMATCH
            );

            let v_sc2_phys = phys.versions.bump_rhs_only();
            let (rhs_sc2, tok_sc2) = spc_sc2
                .transform_rhs_only(&phys.stiffness, &f_sc2, &token, 2, v_sc2_phys)
                .unwrap();

            // NumericVersion is preserved -> fac can be reused directly!
            assert_eq!(tok_sc2.after_versions.numeric, reduced.versions.numeric);
            let mut u_free_sc2 = vec![0.0; 2];
            let stats2 = fac.solve_with_stats(&rhs_sc2, &mut u_free_sc2).unwrap();
            assert!(stats2.backward_error < 1e-14);

            let sc2_after_versions = tok_sc2.after_versions;
            let mut stack2 = RecoveryStack::new();
            stack2.push(spc_sc2, tok_sc2);

            // Matching subcase 2 token recovers exact full displacements and reactions!
            let full_sc2 = stack2
                .recover(SystemSolution {
                    versions: sc2_after_versions,
                    subcase_id: 2,
                    u: u_free_sc2.clone(),
                    lambda_support: None,
                    lambda_mpc: None,
                })
                .unwrap();
            assert_eq!(full_sc2.versions, v_sc2_phys);
            assert_eq!(full_sc2.u[0], 0.0);
            assert_eq!(full_sc2.u[3], 0.0);
            let mut f_int_sc2 = vec![0.0; 4];
            phys.stiffness.spmv(&full_sc2.u, &mut f_int_sc2).unwrap();
            let rxn_sc2 = compute_support_reactions(&f_int_sc2, &f_sc2, None, None).unwrap();
            assert!(rxn_sc2[1].abs() < 1e-12);
            assert!(rxn_sc2[2].abs() < 1e-12);
            assert!((f_sc2.iter().sum::<f64>() + rxn_sc2.iter().sum::<f64>()).abs() < 1e-12);

            // A freshly bumped unrelated RHS version MUST be rejected by RecoveryStack!
            let bad_sc2 = stack2.recover(SystemSolution {
                versions: reduced.versions.bump_rhs_only(),
                subcase_id: 2,
                u: u_free_sc2,
                lambda_support: None,
                lambda_mpc: None,
            });
            assert_eq!(
                bad_sc2.unwrap_err().code.as_str(),
                DomainErrorCode::UndoTokenMismatch.as_str()
            );
        }
    }
}
