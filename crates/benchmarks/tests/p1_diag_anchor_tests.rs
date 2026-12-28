//! P1-5 & P1-7 integration tests:
//! - P1-7A: Evidence-bounded singularity diagnostics in `solver.faer_lu` (never falsely claiming
//!   direct U-diagonal or unique original GRID when evidence comes from probe back-substitution).
//! - P1-5: Streaming step summaries, memory-bounded compatible nonlinear anchors, failure-time
//!   anchor exposure, solver-method resume, and strict version/path incompatibility rejection.

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use kits::variational::solver::LinearSolver;
use plugin_solvers::nonlinear::{
    AnchorRetentionPolicy, CutbackConfig, IncrementalNonlinearDriver, LineSearchConfig,
    NewtonConfig, NewtonMethod, NonlinearEvaluator, TrialEvaluation,
};
use plugin_solvers::{FaerLuConfig, FaerLuSolver};

/// Builds a 10x10 coupled General CSC matrix whose last two rows are linearly dependent
/// (`row 8 == row 9`) and coupled upstream through an upper-triangular band so that probe
/// back-substitution propagates non-finite values across multiple active-space indices.
fn coupled_singular_10x10() -> CscMatrix {
    let n = 10usize;
    let mut triplets = Vec::new();
    for i in 0..8 {
        triplets.push((i, i, 4.0));
        // Upper-triangular coupling so back-substitution propagates NaN/Inf from rows 8..9 upward!
        triplets.push((i, i + 1, -1.0));
        if i + 2 < n {
            triplets.push((i, i + 2, -0.5));
        }
    }
    // Identical rows 8 and 9 -> rank 9, exact numerical zero U-pivot in faer LU.
    for row in [8usize, 9usize] {
        triplets.push((row, 8, 2.0));
        triplets.push((row, 9, 2.0));
    }
    CscMatrix::from_triplets(n, n, MatrixStorage::General, &triplets).unwrap()
}

#[test]
fn faer_lu_probe_backsub_diagnostics_are_evidence_bounded() {
    let solver = FaerLuSolver::default();

    // 1. Coupled 10x10 numerically singular matrix -> probe back-substitution detects non-finite entries.
    let mat = coupled_singular_10x10();
    let vc = VersionChain::new();
    let sym = solver.analyze(&mat.pattern(), vc.pattern).unwrap();
    let err = solver
        .factorize(sym.as_ref(), &mat, vc.numeric)
        .err()
        .expect("coupled singular 10x10 matrix must fail LU factorization");

    assert_eq!(err.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
    assert_eq!(
        err.context.get("diagnostic_source").and_then(|v| v.as_str()),
        Some("faer_lu_probe_backsub"),
        "Must honestly report probe back-substitution rather than claiming direct U-diagonal"
    );
    assert_eq!(
        err.context.get("index_space").and_then(|v| v.as_str()),
        Some("solver_active_space")
    );
    assert_eq!(
        err.context
            .get("localization_confidence")
            .and_then(|v| v.as_str()),
        Some("low_backsub_propagation"),
        "Probe back-substitution must NOT claim high_direct_pivot confidence"
    );
    // Must NEVER fabricate an original GRID ID.
    assert!(
        !err.context.contains_key("external_node_id") && !err.context.contains_key("grid_id"),
        "Solver-layer diagnostic must not fabricate an unmapped original GRID ID: {:?}",
        err.context
    );

    let candidates = err
        .context
        .get("candidate_indices")
        .and_then(|v| v.as_array())
        .expect("candidate_indices must be a JSON array");
    assert!(!candidates.is_empty());
    assert!(
        candidates.len() <= 8,
        "candidate_indices must be capped at 8, got {}",
        candidates.len()
    );
    let total_nf = err
        .context
        .get("total_non_finite_count")
        .and_then(|v| v.as_u64())
        .expect("total_non_finite_count must be recorded");
    assert!(
        total_nf >= 2,
        "Coupled back-substitution propagation should affect multiple solver indices, got {}",
        total_nf
    );
    if total_nf > 8 {
        assert_eq!(candidates.len(), 8);
    }

    // 2. Ill-conditioned Hilbert matrix exceeding strict probe backward-error tolerance
    //    -> triggers SingularFactorSuspected with localization_confidence == "unknown"
    //    and empty candidate_indices (never fabricating a localized pivot index)!
    let strict_solver = FaerLuSolver::new(FaerLuConfig {
        singularity_residual_tol: 1e-18,
        ..FaerLuConfig::default()
    })
    .unwrap();
    let hn = 6usize;
    let mut hilb_triplets = Vec::new();
    for i in 0..hn {
        for j in 0..hn {
            hilb_triplets.push((i, j, 1.0 / ((i + j + 1) as f64)));
        }
    }
    let nearly_sing =
        CscMatrix::from_triplets(hn, hn, MatrixStorage::General, &hilb_triplets).unwrap();
    let vc2 = VersionChain::new();
    let sym2 = strict_solver
        .analyze(&nearly_sing.pattern(), vc2.pattern)
        .unwrap();
    let err2 = strict_solver
        .factorize(sym2.as_ref(), &nearly_sing, vc2.numeric)
        .err()
        .expect("Ill-conditioned Hilbert matrix must exceed strict probe backward-error tolerance");
    assert_eq!(err2.code.as_str(), ErrorCode::NUMERICAL_FAILURE);
    assert_eq!(
        err2.context.get("pivot_kind").and_then(|v| v.as_str()),
        Some("numerical_singularity")
    );
    assert_eq!(
        err2.context.get("diagnostic_source").and_then(|v| v.as_str()),
        Some("faer_lu_probe_backsub")
    );
    assert_eq!(
        err2.context.get("index_space").and_then(|v| v.as_str()),
        Some("solver_active_space")
    );
    assert_eq!(
        err2.context
            .get("localization_confidence")
            .and_then(|v| v.as_str()),
        Some("unknown")
    );
    assert_eq!(
        err2.context
            .get("candidate_indices")
            .and_then(|v| v.as_array())
            .map(|a| a.len()),
        Some(0)
    );

    // 3. Structural singularity (empty column 2) -> direct symbolic provenance.
    let struct_sing = CscMatrix::from_triplets(
        3,
        3,
        MatrixStorage::General,
        &[(0, 0, 2.0), (1, 1, 3.0)],
    )
    .unwrap();
    let vc3 = VersionChain::new();
    let sym3 = solver.analyze(&struct_sing.pattern(), vc3.pattern).unwrap();
    let err3 = solver
        .factorize(sym3.as_ref(), &struct_sing, vc3.numeric)
        .err()
        .expect("empty column must trigger SymbolicSingular");
    assert_eq!(
        err3.context.get("diagnostic_source").and_then(|v| v.as_str()),
        Some("faer_lu_symbolic_analysis")
    );
    assert_eq!(
        err3.context.get("index_space").and_then(|v| v.as_str()),
        Some("solver_active_space")
    );
    assert_eq!(
        err3.context
            .get("localization_confidence")
            .and_then(|v| v.as_str()),
        Some("high_direct_pivot")
    );
}

/// 1D isotropic-hardening elastoplastic bar with an optional max step strain gate.
#[derive(Clone, Debug, PartialEq)]
struct PlasticBarState {
    u_committed: f64,
    eps_p: f64,
    kappa: f64,
    history_pad: Vec<f64>,
}

struct PlasticBarEvaluator {
    e_mod: f64,
    sigma_y0: f64,
    h_mod: f64,
    f_max: f64,
    max_step_du: f64,
}

impl NonlinearEvaluator for PlasticBarEvaluator {
    type CommittedState = PlasticBarState;
    type TrialHandle = (f64, f64);

    fn num_dofs(&self) -> usize {
        1
    }

    fn evaluate_trial(
        &self,
        committed: &Self::CommittedState,
        u_trial: &[f64],
        load_factor: f64,
        need_tangent: bool,
    ) -> KernelResult<TrialEvaluation<Self::TrialHandle>> {
        let u = u_trial[0];
        let du = u - committed.u_committed;
        if du.abs() > self.max_step_du {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::ReturnMappingDiverged,
                format!(
                    "Return mapping failed: |du|={:.4} > max_step_du={:.4}",
                    du.abs(),
                    self.max_step_du
                ),
            ));
        }

        let sig_trial = self.e_mod * (u - committed.eps_p);
        let yield_lim = self.sigma_y0 + self.h_mod * committed.kappa;
        let f_val = sig_trial.abs() - yield_lim;
        let (sig, k_t, eps_p, kappa) = if f_val <= 0.0 {
            (sig_trial, self.e_mod, committed.eps_p, committed.kappa)
        } else {
            let d_gam = f_val / (self.e_mod + self.h_mod);
            let sgn = sig_trial.signum();
            let sig = sig_trial - self.e_mod * d_gam * sgn;
            let eps_p = committed.eps_p + d_gam * sgn;
            let kappa = committed.kappa + d_gam;
            let e_ep = (self.e_mod * self.h_mod) / (self.e_mod + self.h_mod);
            (sig, e_ep, eps_p, kappa)
        };

        let f_int = vec![sig];
        let f_ext = vec![self.f_max * load_factor];
        let residual = vec![f_ext[0] - f_int[0]];
        let tangent = if need_tangent {
            Some(CscMatrix::from_triplets(
                1,
                1,
                MatrixStorage::General,
                &[(0, 0, k_t)],
            )?)
        } else {
            None
        };
        Ok(TrialEvaluation {
            tangent,
            f_int,
            f_ext,
            residual,
            physical_system: None,
            trial: (eps_p, kappa),
        })
    }

    fn commit_trial(
        &self,
        committed: &Self::CommittedState,
        u_converged: &[f64],
        _load_factor: f64,
        trial: Self::TrialHandle,
    ) -> KernelResult<Self::CommittedState> {
        Ok(PlasticBarState {
            u_committed: u_converged[0],
            eps_p: trial.0,
            kappa: trial.1,
            history_pad: committed.history_pad.clone(),
        })
    }

    fn estimate_state_bytes(&self, committed: &Self::CommittedState) -> usize {
        std::mem::size_of::<PlasticBarState>()
            + committed.history_pad.len() * std::mem::size_of::<f64>()
    }
}

#[test]
fn bounded_anchor_retention_failure_recovery_and_compatibility_rejection() {
    let eval = PlasticBarEvaluator {
        e_mod: 100.0,
        sigma_y0: 10.0,
        h_mod: 20.0,
        f_max: 20.0,
        max_step_du: 10.0,
    };
    let init_state = PlasticBarState {
        u_committed: 0.0,
        eps_p: 0.0,
        kappa: 0.0,
        history_pad: vec![0.0; 128], // ~1 KB per anchor state
    };
    let lin = FaerLuSolver::default();

    // -----------------------------------------------------------------------
    // 1. 10 increments with max_anchors = 2 & retain_all_step_displacements = false
    // -----------------------------------------------------------------------
    let driver_10 = IncrementalNonlinearDriver::new(
        NewtonConfig {
            method: NewtonMethod::FullNewton,
            rel_tol: 1e-12,
            abs_tol: 1e-12,
            max_iters: 20,
            ..Default::default()
        },
        CutbackConfig {
            initial_step_size: 0.1,
            min_step_size: 1e-3,
            max_step_size: 0.1,
            cutback_factor: 0.5,
            growth_factor: 1.0,
            growth_iter_threshold: 0,
            max_cutbacks: 0,
        },
    )
    .unwrap()
    .with_retention(AnchorRetentionPolicy {
        max_anchors: 2,
        max_anchor_bytes: None,
        retain_all_step_displacements: false,
    })
    .with_compatibility("model_hash_v1", "mat_ver_v1");

    let mut streamed_steps = Vec::new();
    let mut observer = |s: &plugin_solvers::nonlinear::IncrementSummary,
                        _u: &[f64],
                        _c: &PlasticBarState|
     -> KernelResult<()> {
        streamed_steps.push(s.step_index);
        Ok(())
    };

    let res = driver_10
        .run_incremental_with_anchors(
            init_state.clone(),
            &[0.0],
            0.0,
            &[1.0],
            &eval,
            &lin,
            None,
            None,
            Some(&mut observer),
        )
        .expect("10-step run should converge");

    assert_eq!(res.summaries.len(), 10);
    assert_eq!(streamed_steps, (1..=10).collect::<Vec<_>>());
    // Bounded memory: per-step converged_u MUST NOT be retained by default!
    assert!(
        res.increments.iter().all(|rec| rec.converged_u.is_empty()),
        "IncrementRecord::converged_u must stay empty when retain_all_step_displacements == false"
    );
    // Bounded anchor ring: at most 2 retained anchors (steps 9 and 10)!
    assert_eq!(res.anchors.len(), 2);
    assert_eq!(res.anchors[0].step_index, 9);
    assert_eq!(res.anchors[1].step_index, 10);
    assert_eq!(res.anchors[1].path_cursor.len(), 10);
    assert!(res.summaries.last().unwrap().max_abs_u > 0.6);

    // Byte-budget cap: allow only 1 anchor's worth of bytes -> retains strictly 1 anchor!
    let single_anchor_bytes = res.anchors[1].estimated_bytes;
    let driver_byte_cap = driver_10
        .clone()
        .with_retention(AnchorRetentionPolicy {
            max_anchors: 5,
            max_anchor_bytes: Some(single_anchor_bytes + 64),
            retain_all_step_displacements: false,
        });
    let res_capped = driver_byte_cap
        .run_incremental_with_anchors(
            init_state.clone(),
            &[0.0],
            0.0,
            &[1.0],
            &eval,
            &lin,
            None,
            None,
            None,
        )
        .unwrap();
    assert_eq!(
        res_capped.anchors.len(),
        1,
        "max_anchor_bytes budget must cap retained anchors to 1"
    );
    assert_eq!(res_capped.anchors[0].step_index, 10);

    // -----------------------------------------------------------------------
    // 2. Expose last valid anchor on failure, reject incompatible resume,
    //    and resume cleanly with a DIFFERENT solver method!
    // -----------------------------------------------------------------------
    let gated_eval = PlasticBarEvaluator {
        e_mod: 100.0,
        sigma_y0: 10.0,
        h_mod: 20.0,
        f_max: 20.0,
        max_step_du: 0.12, // Elastic steps up to lambda=0.5 succeed (du=0.05), plastic step at 0.75 fails!
    };

    // Fragile ModifiedNewton with max_cutbacks=0 fails right after yielding starts at lambda=0.5 -> 0.75!
    let fragile_driver = IncrementalNonlinearDriver::new(
        NewtonConfig {
            method: NewtonMethod::ModifiedNewton,
            rel_tol: 1e-12,
            abs_tol: 1e-12,
            max_iters: 10,
            line_search: None,
            ..Default::default()
        },
        CutbackConfig {
            initial_step_size: 0.25,
            min_step_size: 0.2,
            max_step_size: 0.25,
            cutback_factor: 0.5,
            growth_factor: 1.0,
            growth_iter_threshold: 0,
            max_cutbacks: 0,
        },
    )
    .unwrap()
    .with_retention(AnchorRetentionPolicy {
        max_anchors: 2,
        max_anchor_bytes: None,
        retain_all_step_displacements: false,
    })
    .with_compatibility("model_hash_v1", "mat_ver_v1");

    let failure = fragile_driver
        .run_incremental_with_anchors(
            init_state.clone(),
            &[0.0],
            0.0,
            &[1.0, 0.0],
            &gated_eval,
            &lin,
            None,
            None,
            None,
        )
        .expect_err("Fragile driver with max_cutbacks=0 must fail on large plastic jump");

    let capped = fragile_driver.with_retention(AnchorRetentionPolicy {
        max_anchors: 2,
        max_anchor_bytes: Some(1),
        retain_all_step_displacements: false,
    });
    let rejected = capped.run_incremental_with_anchors(
        init_state.clone(), &[0.0], 0.0, &[1.0, 0.0], &gated_eval, &lin, None, None, None,
    ).unwrap_err();
    assert!(rejected.anchors.is_empty());
    assert!(rejected.last_valid_anchor.is_none());

    let last_anchor = failure
        .last_valid_anchor
        .clone()
        .expect("Failure must expose the last valid converged anchor");
    assert_eq!(last_anchor.step_index, 2);
    assert!((last_anchor.load_factor - 0.5).abs() < 1e-12);
    assert_eq!(last_anchor.path_cursor, vec![0.25, 0.5]);
    assert_eq!(
        failure
            .error
            .context
            .get("last_valid_anchor_step_index")
            .and_then(|v| v.as_u64()),
        Some(2)
    );

    // Compatibility checks: reject material mismatch, model mismatch, and divergent path!
    assert!(last_anchor.is_compatible_with("model_hash_v1", "mat_ver_v1", &[0.25, 0.5]));
    assert!(!last_anchor.is_compatible_with("model_hash_v2", "mat_ver_v1", &[0.25, 0.5]));
    assert!(!last_anchor.is_compatible_with("model_hash_v1", "mat_ver_v2", &[0.25, 0.5]));
    assert!(!last_anchor.is_compatible_with("model_hash_v1", "mat_ver_v1", &[0.25, 0.5, 1.0, 0.5]));

    // Robust FullNewton + LineSearch + cutback driver to resume from last_anchor!
    let robust_driver = IncrementalNonlinearDriver::new(
        NewtonConfig {
            method: NewtonMethod::FullNewton,
            rel_tol: 1e-12,
            abs_tol: 1e-12,
            max_iters: 20,
            line_search: Some(LineSearchConfig::default()),
            ..Default::default()
        },
        CutbackConfig {
            initial_step_size: 0.1,
            min_step_size: 1e-3,
            max_step_size: 0.25,
            cutback_factor: 0.5,
            growth_factor: 1.25,
            growth_iter_threshold: 4,
            max_cutbacks: 16,
        },
    )
    .unwrap()
    .with_retention(AnchorRetentionPolicy {
        max_anchors: 2,
        max_anchor_bytes: None,
        retain_all_step_displacements: false,
    })
    .with_compatibility("model_hash_v1", "mat_ver_v1");

    // Reject resume when material version mismatches!
    let mat_mismatch = robust_driver
        .resume_from_anchor(
            &last_anchor,
            "model_hash_v1",
            "mat_ver_DIFFERENT",
            &[0.25, 0.5],
            &[1.0, 0.0],
            &gated_eval,
            &lin,
            None,
            None,
            None,
        )
        .expect_err("Resume with mismatched material_version must be rejected");
    assert_eq!(mat_mismatch.error.code.as_str(), ErrorCode::VERSION_MISMATCH);

    // Reject resume when path prefix mismatches!
    let path_mismatch = robust_driver
        .resume_from_anchor(
            &last_anchor,
            "model_hash_v1",
            "mat_ver_v1",
            &[0.25, 1.0, 0.5],
            &[1.0, 0.0],
            &gated_eval,
            &lin,
            None,
            None,
            None,
        )
        .expect_err("Resume with mismatched path_cursor must be rejected");
    assert_eq!(path_mismatch.error.code.as_str(), ErrorCode::VERSION_MISMATCH);

    // Compatible resume with FullNewton + LineSearch + cutbacks completes [1.0, 0.0] cleanly!
    let resumed = robust_driver
        .resume_from_anchor(
            &last_anchor,
            "model_hash_v1",
            "mat_ver_v1",
            &[0.25, 0.5],
            &[1.0, 0.0],
            &gated_eval,
            &lin,
            None,
            None,
            None,
        )
        .expect("Compatible resume from last valid anchor must succeed");

    assert!(resumed.final_load_factor.abs() < 1e-12);
    assert_eq!(&resumed.path_cursor[..2], &[0.25, 0.5]);
    assert!(resumed.anchors.len() <= 2);

    // Compare resumed final plastic state against a direct full run from scratch!
    let direct = robust_driver
        .run_incremental_with_anchors(
            init_state,
            &[0.0],
            0.0,
            &[1.0, 0.0],
            &gated_eval,
            &lin,
            None,
            None,
            None,
        )
        .unwrap();
    assert!((resumed.final_u[0] - direct.final_u[0]).abs() < 1e-12);
    assert!((resumed.committed_state.eps_p - direct.committed_state.eps_p).abs() < 1e-12);
    assert!((resumed.committed_state.kappa - direct.committed_state.kappa).abs() < 1e-12);
}
