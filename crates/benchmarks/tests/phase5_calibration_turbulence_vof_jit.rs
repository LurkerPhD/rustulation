//! Phase 5 end-to-end verification tests:
//! 1. SQLite historical self-calibration feedback loop into `solver.auto`
//! 2. FVM RANS turbulence modeling (Standard k-ε & Menter k-ω SST + y+ wall law)
//! 3. FVM VOF two-phase interface capturing (strict boundedness, exact volume conservation, CSF curvature)
//! 4. On-demand C99 Codegen + `dlopen` quasi-JIT constitutive compiler with content-hash cache

use std::collections::BTreeMap;
use std::sync::Arc;

use continuum::{AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, EngineeringStrain, Stress};
use control::{
    build_builtin_case, builtin_operator_registry, BuiltinModelSpec, ControlSession,
    OperatorContext, ReducedSystemArtifact, StateBag,
};
use fem_ir::ReducedSystem;
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::SystemProperties;
use kernel::session::CancellationToken;
use plugin_fvm::{
    evaluate_vof_state, solve_rans_turbulence, step_vof_advection, wall_law_u_plus, FvMesh,
    RansModelKind, RansTurbulenceSpec, VofConfig,
};
use plugin_io::SqliteSessionStore;
use plugin_solvers::MatrixProfile;

#[test]
fn sqlite_historical_calibration_steers_solver_auto_and_records_benchmark() {
    // 1. Build a 40x40 SPD tridiagonal matrix (1D Laplacian) where heuristic defaults to direct `solver.faer_llt`.
    let n = 40usize;
    let mut triplets = Vec::new();
    for i in 0..n {
        triplets.push((i, i, 4.0));
        if i + 1 < n {
            triplets.push((i + 1, i, -1.0));
        }
    }
    let mat = CscMatrix::from_triplets(n, n, MatrixStorage::SymmetricLower, &triplets)
        .expect("build SPD CSC");
    let rhs = vec![1.0; n];
    let prof = MatrixProfile::extract(&mat).expect("profile");
    let cls = format!("{:?}", prof.inferred_class);

    // 2. Attach in-memory SQLite store to ControlSession and seed history where `solver.pcg` + `precond.amg`
    //    significantly outperformed `solver.faer_llt` on this matrix scale/class.
    let case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 1.0,
        nx: 2,
        ny: 1,
        e: 200e9,
        nu: 0.3,
        traction: 1e6,
        thickness: 0.1,
        units_tag: None,
    })
    .expect("builtin case");
    let mut session = ControlSession::new(case).expect("session");
    let store = Arc::new(SqliteSessionStore::open_in_memory().expect("in-memory sqlite"));
    session
        .attach_existing_sqlite_store(Arc::clone(&store))
        .expect("attach sqlite");

    for _ in 0..3 {
        store
            .record_solver_benchmark(
                &cls,
                prof.dim,
                prof.nnz,
                prof.estimated_graph_dim,
                prof.diag_spread,
                "solver.faer_llt",
                None,
                15.0,
                None,
                None,
                Some(1e-15),
                true,
            )
            .expect("seed faer_llt");
        store
            .record_solver_benchmark(
                &cls,
                prof.dim,
                prof.nnz,
                prof.estimated_graph_dim,
                prof.diag_spread,
                "solver.pcg",
                Some("precond.amg"),
                1.2,
                None,
                Some(12),
                Some(1e-12),
                true,
            )
            .expect("seed pcg+amg");
    }

    // 3. Execute `solver.auto` via OperatorRegistry on this ControlSession.
    let reg = builtin_operator_registry();
    let op = reg.get("solver.auto").expect("solver.auto registered");
    let mut bag = StateBag::new();
    let reduced = ReducedSystem {
        subcase_id: 1,
        active_dof_count: n,
        matrix: mat,
        rhs,
        properties: SystemProperties::default(),
        versions: VersionChain::new(),
    };
    bag.insert("sol.algebraic", Arc::new(ReducedSystemArtifact(reduced)));

    let params = serde_json::json!({});
    let inputs = BTreeMap::new();
    let outputs = BTreeMap::new();
    let cancel = CancellationToken::new();
    let mut ctx = OperatorContext {
        state_bag: &mut bag,
        params: &params,
        inputs: &inputs,
        outputs: &outputs,
        cancel: &cancel,
        host: Some(&mut session),
    };

    let out = op.execute(&mut ctx).expect("solver.auto execute");
    assert_eq!(out["calibration_source"], "sqlite_history");
    assert_eq!(out["selected_solver_id"], "solver.pcg");
    assert_eq!(out["selected_precond_id"], "precond.amg");
    assert!(out["backward_error"].as_f64().unwrap() < 1e-9);
    assert!(out["wall_ms"].as_f64().unwrap() >= 0.0);

    // 4. Verify the executed solve was automatically recorded back into SQLite (3 seeded + 1 new = 4).
    let rec = store
        .recommend_calibrated_solver(&cls, prof.dim, prof.estimated_graph_dim)
        .expect("query calibration")
        .expect("recommendation present");
    assert_eq!(rec.solver_id, "solver.pcg");
    assert_eq!(rec.precond_id.as_deref(), Some("precond.amg"));
    assert_eq!(rec.sample_count, 4);
}

#[test]
fn fvm_rans_k_epsilon_and_k_omega_sst_channel_turbulence() {
    // 2D channel [0, 2] x [0, 1], 16 x 12 cells, Poiseuille-like shear profile u_x(y) = 4 y (1 - y)
    let mesh = FvMesh::structured_2d(2.0, 1.0, 16, 12, 0.1).expect("channel mesh");
    let n = mesh.num_cells();
    let u_x: Vec<f64> = mesh
        .cell_centers
        .iter()
        .map(|c| {
            let y = c[1];
            4.0 * y * (1.0 - y)
        })
        .collect();
    let u_y = vec![0.0; n];

    // Check wall-law u+(y+) viscous sublayer & log layer transition
    assert!((wall_law_u_plus(5.0) - 5.0).abs() < 1e-12);
    let u_log = wall_law_u_plus(100.0);
    assert!((u_log - (9.8 * 100.0_f64).ln() / 0.41).abs() < 1e-12);

    for model in [RansModelKind::StandardKEpsilon, RansModelKind::KOmegaSst] {
        let spec = RansTurbulenceSpec {
            model,
            nu_laminar: 1e-4,
            k_inlet: 1e-2,
            diss_inlet: if model == RansModelKind::StandardKEpsilon { 0.1 } else { 10.0 },
            wall_patches: vec!["bottom".to_string(), "top".to_string()],
            under_relaxation: 0.4,
            max_iters: 60,
            tol: 1e-5,
        };
        let res = solve_rans_turbulence(&mesh, &u_x, &u_y, None, &spec).expect("solve RANS");
        assert_eq!(res.k.len(), n);
        assert!(res.k.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(res.dissipation.iter().all(|&v| v.is_finite() && v > 0.0));
        assert!(res.nu_t.iter().all(|&v| v.is_finite() && v >= 0.0));
        assert!(res.y_plus.iter().all(|&v| v.is_finite() && v > 0.0));
        let max_nu_t = res.nu_t.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            max_nu_t > 1e-6,
            "{model:?}: expected positive eddy viscosity in sheared channel, got {max_nu_t}"
        );
    }
}

#[test]
fn fvm_vof_droplet_advection_is_bounded_conservative_and_computes_csf_curvature() {
    let mesh = FvMesh::structured_2d(1.0, 1.0, 20, 20, 0.1).expect("vof mesh");

    // Circular water droplet centered at (0.35, 0.50), radius R = 0.18
    let mut alpha: Vec<f64> = mesh
        .cell_centers
        .iter()
        .map(|c| {
            let r = ((c[0] - 0.35).powi(2) + (c[1] - 0.50).powi(2)).sqrt();
            if r <= 0.18 { 1.0 } else { 0.0 }
        })
        .collect();

    // Divergence-free solid-body vortex velocity u = (-pi*(y-0.5), pi*(x-0.5)) * 0.2
    let u_x: Vec<f64> = mesh.cell_centers.iter().map(|c| -0.2 * (c[1] - 0.5)).collect();
    let u_y: Vec<f64> = mesh.cell_centers.iter().map(|c| 0.2 * (c[0] - 0.5)).collect();

    let cfg = VofConfig::default();
    let init = evaluate_vof_state(&mesh, &alpha, &cfg);
    assert!(init.total_phase1_volume > 0.0);
    let max_curv = init
        .curvature
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let max_csf = init
        .surface_tension_force
        .iter()
        .map(|f| (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt())
        .fold(0.0_f64, f64::max);
    assert!(max_curv > 0.5, "droplet interface must have non-zero curvature, got {max_curv}");
    assert!(max_csf > 1e-3, "droplet interface must have non-zero CSF force, got {max_csf}");

    // Advance 20 explicit steps at small CFL
    let dt = 0.02;
    let mut state = init.clone();
    for _ in 0..20 {
        state = step_vof_advection(&mesh, &alpha, &u_x, &u_y, None, dt, &cfg).expect("vof step");
        alpha = state.alpha.clone();
        assert!(state.min_alpha >= 0.0 && state.max_alpha <= 1.0);
    }

    let vol_rel_err =
        (state.total_phase1_volume - init.total_phase1_volume).abs() / init.total_phase1_volume;
    assert!(
        vol_rel_err < 1e-12,
        "VOF discrete volume conservation violated: rel_err={vol_rel_err:.3e}"
    );
}

#[cfg(unix)]
#[test]
fn c99_quasi_jit_constitutive_compiles_caches_and_matches_analytical_stress_and_tangent() {
    use plugin_materials::{compile_and_load_c99_constitutive, JitConstitutiveSpec};

    // Custom nonlinear isotropic law: sigma_ii = lam*tr(e) + 2*mu*e_ii + beta*e_ii^3, sigma_ij = mu*g_ij
    let lam = 100_000.0;
    let mu = 75_000.0;
    let beta = 2.0e8;
    let mut params = BTreeMap::new();
    params.insert("LAM".to_string(), lam);
    params.insert("MU".to_string(), mu);
    params.insert("BETA".to_string(), beta);

    let spec = JitConstitutiveSpec {
        plugin_id: "mat.jit_cubic_iso".to_string(),
        params,
        stress_body_c99: r#"
            double tr = e[0] + e[1] + e[2];
            s[0] = LAM * tr + 2.0 * MU * e[0] + BETA * e[0] * e[0] * e[0];
            s[1] = LAM * tr + 2.0 * MU * e[1] + BETA * e[1] * e[1] * e[1];
            s[2] = LAM * tr + 2.0 * MU * e[2] + BETA * e[2] * e[2] * e[2];
            s[3] = MU * e[3];
            s[4] = MU * e[4];
            s[5] = MU * e[5];
        "#
        .to_string(),
        fd_step: 1e-7,
        tangent_body_c99: None,
    };

    let cache_dir = std::env::temp_dir().join(format!(
        "rustulation_jit_c99_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&cache_dir);

    // First call: cold compile via cc -O3 -shared
    let (model1, rep1) =
        compile_and_load_c99_constitutive(&spec, &cache_dir).expect("cold JIT compile");
    assert!(!rep1.cache_hit);
    assert!(rep1.so_path.is_file());
    assert_eq!(model1.id(), "mat.jit_cubic_iso");

    // Second call: instant content-hash cache hit (skips cc)
    let (model2, rep2) =
        compile_and_load_c99_constitutive(&spec, &cache_dir).expect("warm JIT cache hit");
    assert!(rep2.cache_hit);
    assert_eq!(rep1.content_hash, rep2.content_hash);

    // Verify exact nonlinear stress & central-difference tangent against analytical formulas
    let eps = EngineeringStrain::from_components(0.012, -0.005, 0.003, 0.004, -0.002, 0.001);
    let mut stresses = [Stress::ZERO];
    let mut tangents = [[0.0_f64; 36]];
    model2
        .evaluate_batch(
            &ConstitutiveBatchInput {
                mode: AnalysisMode::Solid3D,
                strains: &[eps],
                committed_state: None,
            },
            &mut ConstitutiveBatchOutput {
                stresses: &mut stresses,
                tangents: Some(&mut tangents),
                trial_state: None,
            },
        )
        .expect("JIT evaluate_batch");

    let tr = eps.0[0] + eps.0[1] + eps.0[2];
    let expected_s = [
        lam * tr + 2.0 * mu * eps.0[0] + beta * eps.0[0].powi(3),
        lam * tr + 2.0 * mu * eps.0[1] + beta * eps.0[1].powi(3),
        lam * tr + 2.0 * mu * eps.0[2] + beta * eps.0[2].powi(3),
        mu * eps.0[3],
        mu * eps.0[4],
        mu * eps.0[5],
    ];
    for i in 0..6 {
        let rel = (stresses[0].0[i] - expected_s[i]).abs() / expected_s[i].abs().max(1.0);
        assert!(rel < 1e-12, "stress[{i}] mismatch: got {}, exp {}", stresses[0].0[i], expected_s[i]);
    }

    // Analytical tangent diagonal C_00 = lam + 2*mu + 3*beta*e0^2, C_01 = lam, C_33 = mu
    let c00_exp = lam + 2.0 * mu + 3.0 * beta * eps.0[0].powi(2);
    let c00_rel = (tangents[0][0] - c00_exp).abs() / c00_exp;
    assert!(c00_rel < 1e-8, "C_00 tangent mismatch: got {}, exp {}", tangents[0][0], c00_exp);
    assert!((tangents[0][1] - lam).abs() / lam < 1e-8);
    assert!((tangents[0][21] - mu).abs() / mu < 1e-8);

    let _ = std::fs::remove_dir_all(&cache_dir);
}
