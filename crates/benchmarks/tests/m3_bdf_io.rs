//! M3 End-to-End NASTRAN `.bdf` + Multi-`SUBCASE` + IO/TUI Verification Benchmarks
//! (§5.1, §5.2, §7.1–7.3 M3).
//!
//! Exercises the complete Rust-side M3 pipeline:
//! - Real `.bdf` fixtures under `crates/benchmarks/golden/` (`CORD2R` local frames `CD`,
//!   `RBE2`/`MPC`, `$ HMNAME`, `IgnoredNonPhysical` cards, `CHEXA`/`CTETRA`/`CQUAD4`,
//!   `PLOAD4`/`FORCE`/`GRAV`, multi-`SUBCASE` independence)
//! - Multi-`SUBCASE` factorization reuse (`FaerLltSolver::solve_multi_with_stats`) & §7.2
//!   dual-spring cache invalidation (`k1=1, k2=2` -> exact `1.0` and `0.5` matching cold start)
//! - Fail-Closed `UnsupportedPhysics` & hard-error `ALTER` (`UnsupportedAlterCard`)
//! - Binary Base64+zlib `VtuPvdSink` (with `quick-xml` validation + bit-exact decode),
//!   `CsvSink`, `MemoryProbeSink`, `JsonlEventSink` + static HTML dashboard, and headless
//!   `TuiEventSink` + `ratatui::TestBackend` rendering
//! - Optional local `RUSTULATION_GOLDEN_DIR` hook (gracefully skipped when unset).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use deck::{
    error_code as deck_error_code, import_deck_path, DeckError, DeckFormat, FidelityLevel,
    ImportOptions, LossyDowngradeConfirmation,
};
use kernel::data_plane::{FieldBuffer, LocationTag, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::PluginRegistry;
use kernel::telemetry::{Event, EventKind, EventSink};
use kits::continuum::{ConstitutiveModel, Stress};
use kits::diagnostics::{LOC_ELEMENT_CENTER, LOC_GAUSS_POINT, LOC_GLOBAL, LOC_NODE};
use kits::variational::solver::{ResultKey, ResultSink};
use kits::variational::{
    compute_equilibrium_metrics, compute_support_reactions, linear_backward_error,
    AnalysisSequence, CaseIR, DofKind, DofLayout, FrameId, MeshIR, NodeId, PhysicalSystem,
    RecoveryStack, SystemPass, SystemSolution,
};
use plugin_fem::{FemAssembler, FemAssemblyConfig, InternalForceRecovery};
use plugin_io::{
    decode_vtk_f64_array, decode_vtk_i64_array, read_events_jsonl, write_static_dashboard_html,
    CsvSink, JsonlEventSink, MemoryProbeSink, RunSummary, VtuCompression, VtuPvdConfig,
    VtuPvdSink, IO_CHECKPOINT_DIR_ID, IO_EXPORT_CSV_ID, IO_EXPORT_VTU_ID, IO_JSONL_EVENTS_ID,
    IO_MEMORY_PROBE_ID,
};
use plugin_materials::Elastic;
use plugin_solvers::{
    EliminationConstraintPass, ExpandSymmetryPass, FaerLltConfig, FaerLltSolver, FaerLuConfig,
    FaerLuSolver, LagrangeConstraintPass, LocalFrameRotationPass, SpcEliminationPass,
};
use plugin_tui::{render_frame, TuiEventSink, TUI_EVENT_SINK_ID};
use quick_xml::events::Event as XmlEvent;
use quick_xml::reader::Reader;
use quick_xml::XmlVersion;
use ratatui::backend::TestBackend;
use ratatui::Terminal;
use serde_json::{json, Value};

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

fn golden_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("golden")
}

fn temp_test_dir(tag: &str) -> PathBuf {
    let id = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustulation_m3_bench_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Builds a `FemAssembler` populated with `Elastic` models for every material in `case`.
fn build_elastic_assembler(case: &CaseIR, storage: MatrixStorage) -> FemAssembler {
    let mut asm = FemAssembler::new(FemAssemblyConfig {
        storage,
        deterministic: true,
        subcase_id: 1,
    });
    for (&mid, spec) in &case.materials {
        let model = Arc::new(Elastic::from_spec(spec).expect("valid MAT1 elastic params"));
        asm.register_material(mid, model as Arc<dyn ConstitutiveModel>);
    }
    asm
}

/// Builds a `LocalFrameRotationPass` from `mesh.node_frames` (`CORD2R` `CD` frames).
///
/// `LocalFrame.axes` stores `[e_x, e_y, e_z]` as rows in global coordinates, so the
/// column-basis rotation `R` satisfying `u_global = R * u_local` is `transpose(axes)`.
fn build_local_frame_pass(mesh: &MeshIR, layout: &DofLayout) -> LocalFrameRotationPass {
    let mut rots = Vec::new();
    for (&nid, &fid) in &mesh.node_frames {
        if fid == FrameId(0) {
            continue;
        }
        let frame = mesh.frames[&fid];
        let ax = frame.axes;
        let r = [
            [ax[0][0], ax[1][0], ax[2][0]],
            [ax[0][1], ax[1][1], ax[2][1]],
            [ax[0][2], ax[1][2], ax[2][2]],
        ];
        if let (Some(dx), Some(dy), Some(dz)) = (
            layout.node_dof(nid, DofKind::Tx),
            layout.node_dof(nid, DofKind::Ty),
            layout.node_dof(nid, DofKind::Tz),
        ) {
            rots.push(([dx, dy, dz], r));
        }
    }
    LocalFrameRotationPass::from_3d_frames(&rots).expect("valid 3D CORD2R rotation frames")
}

/// Transforms a vector from global coordinates into nodal local frames (`v_local = R^T v_global`).
fn global_to_local_vec(mesh: &MeshIR, layout: &DofLayout, v_global: &[f64]) -> Vec<f64> {
    let mut v_local = v_global.to_vec();
    for (&nid, &fid) in &mesh.node_frames {
        if fid == FrameId(0) {
            continue;
        }
        let ax = mesh.frames[&fid].axes;
        if let (Some(dx), Some(dy), Some(dz)) = (
            layout.node_dof(nid, DofKind::Tx),
            layout.node_dof(nid, DofKind::Ty),
            layout.node_dof(nid, DofKind::Tz),
        ) {
            let vg = [v_global[dx], v_global[dy], v_global[dz]];
            // R^T * vg = [e_x . vg, e_y . vg, e_z . vg]
            v_local[dx] = ax[0][0] * vg[0] + ax[0][1] * vg[1] + ax[0][2] * vg[2];
            v_local[dy] = ax[1][0] * vg[0] + ax[1][1] * vg[1] + ax[1][2] * vg[2];
            v_local[dz] = ax[2][0] * vg[0] + ax[2][1] * vg[1] + ax[2][2] * vg[2];
        }
    }
    v_local
}

/// Collects global 3D nodal actions `(x_i, F_i, M_i)` for §7.2 equilibrium verification.
fn build_equilibrium_actions(
    mesh: &MeshIR,
    layout: &DofLayout,
    f_ext: &[f64],
    r_support: &[f64],
    support_mask: &[bool],
) -> Vec<([f64; 3], [f64; 3], [f64; 3])> {
    let mut actions = Vec::with_capacity(mesh.num_nodes() * 2);
    for nid in 0..mesh.num_nodes() {
        let node = NodeId(nid);
        let pos = mesh.coords[nid];
        let mut fe = [0.0; 3];
        let mut me = [0.0; 3];
        let mut fr = [0.0; 3];
        let mut mr = [0.0; 3];
        let mut has_e = false;
        let mut has_r = false;

        for (k, kind) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].into_iter().enumerate() {
            if let Some(d) = layout.node_dof(node, kind) {
                if f_ext[d] != 0.0 {
                    fe[k] = f_ext[d];
                    has_e = true;
                }
                if support_mask[d] {
                    fr[k] = r_support[d];
                    has_r = true;
                }
            }
        }
        for (k, kind) in [DofKind::Rx, DofKind::Ry, DofKind::Rz].into_iter().enumerate() {
            if let Some(d) = layout.node_dof(node, kind) {
                if f_ext[d] != 0.0 {
                    me[k] = f_ext[d];
                    has_e = true;
                }
                if support_mask[d] {
                    mr[k] = r_support[d];
                    has_r = true;
                }
            }
        }
        if has_e {
            actions.push((pos, fe, me));
        }
        if has_r {
            actions.push((pos, fr, mr));
        }
    }
    actions
}

struct SolvedSubcase {
    physical: PhysicalSystem,
    u_full: Vec<f64>,
    recovery: InternalForceRecovery,
    r_support: Vec<f64>,
    support_mask: Vec<bool>,
    backward_error: f64,
}

/// Solves a single `IndependentLoadCase` from `case` via
/// `LocalFrameRotationPass -> EliminationConstraintPass -> FaerLltSolver -> RecoveryStack`.
fn solve_subcase_elimination_llt(case: &CaseIR, subcase_id: u32) -> SolvedSubcase {
    let asm = build_elastic_assembler(case, MatrixStorage::SymmetricLower);
    let phys = asm
        .assemble_linear_subcase(case, subcase_id, VersionChain::new())
        .unwrap();

    let n_dofs = phys.dof_layout.num_dofs();
    let mut support_mask = vec![false; n_dofs];
    if let Some((c_s, _)) = &phys.constraints_support {
        for col in 0..c_s.ncols() {
            if c_s.col_ptrs()[col] < c_s.col_ptrs()[col + 1] {
                support_mask[col] = true;
            }
        }
    }

    let p_rot = Arc::new(build_local_frame_pass(&case.mesh, &phys.dof_layout));
    let p_elim = Arc::new(
        EliminationConstraintPass::try_new(
            phys.constraints_support.clone(),
            phys.constraints_mpc.clone(),
        )
        .unwrap(),
    );

    let mut stack = RecoveryStack::new();
    let (s1, t1) = p_rot.forward(phys.into_initial_reduced()).unwrap();
    stack.push(p_rot, t1);
    let (s2, t2) = p_elim.forward(s1).unwrap();
    let elim_token = t2.clone();
    stack.push(Arc::clone(&p_elim) as Arc<dyn SystemPass>, t2);

    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();
    let sym = llt
        .analyze_typed(&s2.matrix.pattern(), s2.versions.pattern)
        .unwrap();
    let fac = llt
        .factorize_typed(&sym, &s2.matrix, s2.versions.numeric)
        .unwrap();
    let mut u_red = vec![0.0; s2.active_dof_count];
    let stats = fac.solve_with_stats(&s2.rhs, &mut u_red).unwrap();
    let checked_berr = linear_backward_error(&s2.matrix, &u_red, &s2.rhs).unwrap();
    assert!((stats.backward_error - checked_berr).abs() <= 1e-15);

    let sol = stack
        .recover(SystemSolution {
            versions: s2.versions,
            subcase_id: s2.subcase_id,
            u: u_red,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    assert_eq!(sol.versions, phys.versions);

    let recovery = asm.compute_internal_forces(case, &phys, &sol.u).unwrap();
    let f_int_loc = global_to_local_vec(&case.mesh, &phys.dof_layout, &recovery.f_int);
    let f_ext_loc = global_to_local_vec(&case.mesh, &phys.dof_layout, &phys.f_ext);
    let (_, lambda_mpc) = p_elim
        .recover_multipliers(&f_int_loc, &f_ext_loc, &elim_token)
        .unwrap();
    let r_support = recovery
        .support_reactions(&phys, lambda_mpc.as_deref())
        .unwrap();

    SolvedSubcase {
        physical: phys,
        u_full: sol.u,
        recovery,
        r_support,
        support_mask,
        backward_error: stats.backward_error,
    }
}

/// Gate 1 (§5.1, §7.1–7.2 M3):
/// 1. Real `.bdf` containing `CORD2R` (`CD=50`), `RBE2`, `$ HMNAME`, `IgnoredNonPhysical` cards
///    (`TITLE`/`SUBTITLE`/`ECHO`/`PLOTEL`/`PARAM,POST`/`DISPLACEMENT`), `CHEXA`/`PSOLID`/`MAT1`,
///    `FORCE`/`GRAV`/`LOAD`/`PLOAD4`, and 2 `SUBCASE`s -> solved with `LocalFrameRotationPass +
///    EliminationConstraintPass + FaerLlt` and cross-validated against `LocalFrameRotationPass +
///    LagrangeConstraintPass + ExpandSymmetryPass + FaerLu`.
/// 2. Real `.bdf` 3D `CTETRA` uniaxial tension cube -> verified against exact analytical solution
///    in `golden.json` (`e_u < 1e-12`, `e_sigma < 1e-12`, left reaction `-100.0`, equilibrium `< 1e-11`).
#[test]
fn m3_gate1_real_bdf_cord2r_rbe2_multi_subcase_and_tetra_analytical() {
    // --- Part A: Solid cantilever with CORD2R, RBE2, HMNAME, IgnoredNonPhysical, 2 SUBCASEs ---
    let dir_a = golden_root().join("solid_cantilever_cord2r_rbe2");
    let golden_a: Value =
        serde_json::from_str(&fs::read_to_string(dir_a.join("golden.json")).unwrap()).unwrap();
    let (case_a, report_a) = import_deck_path(
        &dir_a.join("model.bdf"),
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .unwrap();

    // Verify lossless physics import with IgnoredNonPhysical warnings (PLOTEL, TITLE, ECHO, etc.).
    assert!(report_a.lossless);
    assert_eq!(report_a.unsupported_physics_count, 0);
    assert!(
        report_a.ignored_non_physical_count >= 4,
        "Expected IgnoredNonPhysical items (TITLE, ECHO, PLOTEL, PARAM,POST), got {}",
        report_a.ignored_non_physical_count
    );
    assert!(report_a
        .items
        .iter()
        .any(|i| i.card_name == "PLOTEL" && i.fidelity.is_ignored_non_physical()));
    assert_eq!(report_a.mesh_quality.negative_jacobian_elements.len(), 0);

    // Verify ExternalIdMap, HMNAME semantic metadata/aliases, CORD2R local frame, and 2 SUBCASEs.
    assert_eq!(
        case_a.mesh.num_nodes(),
        golden_a["expected_num_nodes"].as_u64().unwrap() as usize
    );
    assert_eq!(
        case_a.mesh.num_elements(),
        golden_a["expected_num_elements"].as_u64().unwrap() as usize
    );
    let expected_ext_nodes: Vec<i64> = golden_a["expected_external_node_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(case_a.mesh.external_ids.node_int_to_ext, expected_ext_nodes);
    let expected_ext_elems: Vec<i64> = golden_a["expected_external_elem_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(case_a.mesh.external_ids.elem_int_to_ext, expected_ext_elems);

    // Round-trip external <-> internal ID lookup on custom IDs (master 9001, elem 5002).
    let master_nid = case_a.mesh.external_ids.internal_node_id(9001).unwrap();
    assert_eq!(case_a.mesh.external_ids.external_node_id(master_nid), Some(9001));
    let elem2_id = case_a.mesh.external_ids.internal_elem_id(5002).unwrap();
    assert_eq!(case_a.mesh.external_ids.external_elem_id(elem2_id), Some(5002));

    // Verify $ HMNAME semantic extraction on property and material.
    let prop10 = case_a.properties.values().next().unwrap();
    assert!(
        prop10.name == golden_a["expected_hmname_comp"].as_str().unwrap()
            || prop10
                .aliases
                .iter()
                .any(|a| a == golden_a["expected_hmname_comp"].as_str().unwrap())
    );
    let mat10 = case_a.materials.values().next().unwrap();
    assert!(
        mat10.name == golden_a["expected_hmname_mat"].as_str().unwrap()
            || mat10
                .aliases
                .iter()
                .any(|a| a == golden_a["expected_hmname_mat"].as_str().unwrap())
    );

    // Verify CORD2R (CID 50) attached to left-face nodes 1001..1004 via CD.
    assert_eq!(case_a.mesh.node_frames.len(), 4);
    for ext_gid in 1001..=1004 {
        let nid = case_a.mesh.external_ids.internal_node_id(ext_gid).unwrap();
        let fid = case_a.mesh.node_frames[&nid];
        let ax = case_a.mesh.frames[&fid].axes;
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
        assert!((ax[0][0] - inv_sqrt2).abs() < 1e-12 && (ax[0][1] - inv_sqrt2).abs() < 1e-12);
        assert!((ax[2][2] - 1.0).abs() < 1e-12);
    }

    // Verify NASTRAN SUBCASEs mapped strictly to IndependentLoadCase (never SequentialStep).
    let subcases = match &case_a.analysis {
        AnalysisSequence::IndependentCases(cases) => cases,
        AnalysisSequence::SequentialSteps(_) => panic!("SUBCASE must map to IndependentCases"),
    };
    assert_eq!(subcases.len(), 2);
    assert_eq!(subcases[0].id, 10);
    assert_eq!(subcases[1].id, 20);

    // Solve BOTH subcases via Elimination+LLT and cross-validate against Lagrange+Expand+LU!
    let eq_tol = golden_a["tolerances"]["equilibrium_max"].as_f64().unwrap();
    let berr_tol = golden_a["tolerances"]["linear_backward_error"].as_f64().unwrap();
    let u_tol = golden_a["tolerances"]["l1_displacement_rel"].as_f64().unwrap();

    for sc_id in [10u32, 20u32] {
        let solved = solve_subcase_elimination_llt(&case_a, sc_id);
        assert!(solved.backward_error < berr_tol);

        // Cross-validate against LagrangeConstraintPass + ExpandSymmetryPass + FaerLuSolver.
        let p_rot = Arc::new(build_local_frame_pass(&case_a.mesh, &solved.physical.dof_layout));
        let p_lag = Arc::new(
            LagrangeConstraintPass::try_new(
                solved.physical.constraints_support.clone(),
                solved.physical.constraints_mpc.clone(),
            )
            .unwrap(),
        );
        let p_exp = Arc::new(ExpandSymmetryPass::new());
        let mut stack_lu = RecoveryStack::new();
        let (r1, tk1) = p_rot
            .forward(solved.physical.into_initial_reduced())
            .unwrap();
        stack_lu.push(p_rot, tk1);
        let (r2, tk2) = p_lag.forward(r1).unwrap();
        stack_lu.push(p_lag, tk2);
        let (r3, tk3) = p_exp.forward(r2).unwrap();
        stack_lu.push(p_exp, tk3);

        let lu = FaerLuSolver::new(FaerLuConfig {
            deterministic: true,
            thread_budget: 1,
            ..Default::default()
        })
        .unwrap();
        let sym_lu = lu
            .analyze_typed(&r3.matrix.pattern(), r3.versions.pattern)
            .unwrap();
        let fac_lu = lu
            .factorize_typed(&sym_lu, &r3.matrix, r3.versions.numeric)
            .unwrap();
        let mut u_red_lu = vec![0.0; r3.active_dof_count];
        let st_lu = fac_lu.solve_with_stats(&r3.rhs, &mut u_red_lu).unwrap();
        assert!(st_lu.backward_error < berr_tol);

        let sol_lu = stack_lu
            .recover(SystemSolution {
                versions: r3.versions,
                subcase_id: sc_id,
                u: u_red_lu,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap();

        let u_scale = 1e-4_f64.max(
            sol_lu
                .u
                .iter()
                .map(|v| v.abs())
                .fold(0.0_f64, f64::max),
        );
        let max_du = solved
            .u_full
            .iter()
            .zip(sol_lu.u.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_du / u_scale < u_tol,
            "SUBCASE {sc_id} Elimination vs Lagrange u mismatch: {}",
            max_du / u_scale
        );

        // Verify f_int(u) == K_orig * u and R_s = r - q_m has zero non-support residuals.
        let mut ku = vec![0.0; solved.physical.dof_layout.num_dofs()];
        solved.physical.stiffness.spmv(&solved.u_full, &mut ku).unwrap();
        let r_s_lu = compute_support_reactions(
            &ku,
            &solved.physical.f_ext,
            solved.physical.constraints_mpc.as_ref().map(|(c, _)| c),
            sol_lu.lambda_mpc.as_deref(),
        )
        .unwrap();
        let f_scale = 100.0_f64.max(r_s_lu.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
        let max_dr = solved
            .r_support
            .iter()
            .zip(r_s_lu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_dr / f_scale < u_tol);

        for (d, &is_sup) in solved.support_mask.iter().enumerate() {
            if !is_sup {
                assert!(
                    solved.r_support[d].abs() / f_scale < 1e-11,
                    "SUBCASE {sc_id} non-support DOF {d} residual {}",
                    solved.r_support[d]
                );
            }
        }

        // SUBCASE 20 PLOAD4 (-100 MPa on 1x1 face) must yield exact resultant Fx = +100 N!
        if sc_id == 20 {
            let total_fx: f64 = (0..case_a.mesh.num_nodes())
                .filter_map(|nid| solved.physical.dof_layout.node_dof(NodeId(nid), DofKind::Tx))
                .map(|d| solved.physical.f_ext[d])
                .sum();
            let expected_fx = golden_a["subcase_20_expected_total_fx"].as_f64().unwrap();
            assert!(
                (total_fx - expected_fx).abs() < 1e-12,
                "SUBCASE 20 PLOAD4 total Fx = {total_fx}, expected {expected_fx}"
            );
        }

        // Global 3D force & moment equilibrium < 1e-11.
        let actions = build_equilibrium_actions(
            &case_a.mesh,
            &solved.physical.dof_layout,
            &solved.physical.f_ext,
            &solved.r_support,
            &solved.support_mask,
        );
        let eq = compute_equilibrium_metrics([0.4, -0.3, 0.7], &actions, 100.0, 2.5).unwrap();
        assert!(
            eq.force_error.max(eq.moment_error) < eq_tol,
            "SUBCASE {sc_id} equilibrium failed: e_F={}, e_M={}",
            eq.force_error,
            eq.moment_error
        );
    }

    // --- Part B: Analytical 3D CTETRA uniaxial tension cube from `.bdf` + `golden.json` ---
    let dir_b = golden_root().join("uniaxial_tetra_cube");
    let golden_b: Value =
        serde_json::from_str(&fs::read_to_string(dir_b.join("golden.json")).unwrap()).unwrap();
    let (case_b, report_b) = import_deck_path(
        &dir_b.join("model.bdf"),
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .unwrap();
    assert!(report_b.lossless);
    assert_eq!(case_b.mesh.num_elements(), 6);

    let solved_b = solve_subcase_elimination_llt(&case_b, 1);
    assert!(
        solved_b.backward_error < golden_b["tolerances"]["linear_backward_error"].as_f64().unwrap()
    );

    let ux1 = golden_b["analytical"]["ux_at_x1"].as_f64().unwrap();
    let uy1 = golden_b["analytical"]["uy_at_y1"].as_f64().unwrap();
    let uz1 = golden_b["analytical"]["uz_at_z1"].as_f64().unwrap();
    let sxx_ref = golden_b["analytical"]["sigma_xx"].as_f64().unwrap();
    let u_tol_b = golden_b["tolerances"]["l1_displacement_rel"].as_f64().unwrap();
    let s_tol_b = golden_b["tolerances"]["l1_stress_rel"].as_f64().unwrap();

    for nid in 0..case_b.mesh.num_nodes() {
        let [x, y, z] = case_b.mesh.coords[nid];
        let ux = solved_b.u_full[solved_b
            .physical
            .dof_layout
            .node_dof(NodeId(nid), DofKind::Tx)
            .unwrap()];
        let uy = solved_b.u_full[solved_b
            .physical
            .dof_layout
            .node_dof(NodeId(nid), DofKind::Ty)
            .unwrap()];
        let uz = solved_b.u_full[solved_b
            .physical
            .dof_layout
            .node_dof(NodeId(nid), DofKind::Tz)
            .unwrap()];
        assert!((ux - ux1 * x).abs() / ux1 < u_tol_b);
        assert!((uy - uy1 * y).abs() / ux1 < u_tol_b);
        assert!((uz - uz1 * z).abs() / ux1 < u_tol_b);
    }

    let exact_s = Stress::from_components(sxx_ref, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (gp, s) in solved_b.recovery.blocks[0].stresses.iter().enumerate() {
        let err = s
            .0
            .iter()
            .zip(exact_s.0.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
            / sxx_ref;
        assert!(err < s_tol_b, "CTETRA GP {gp} stress error = {err}");
    }

    let left_rx: f64 = [101i64, 104, 105, 108]
        .iter()
        .map(|&gid| {
            let nid = case_b.mesh.external_ids.internal_node_id(gid).unwrap();
            let d = solved_b
                .physical
                .dof_layout
                .node_dof(nid, DofKind::Tx)
                .unwrap();
            solved_b.r_support[d]
        })
        .sum();
    let expected_rx = golden_b["analytical"]["left_face_total_rx"].as_f64().unwrap();
    assert!((left_rx - expected_rx).abs() < 1e-11 * expected_rx.abs());

    let actions_b = build_equilibrium_actions(
        &case_b.mesh,
        &solved_b.physical.dof_layout,
        &solved_b.physical.f_ext,
        &solved_b.r_support,
        &solved_b.support_mask,
    );
    let eq_b = compute_equilibrium_metrics([0.2, 0.3, 0.4], &actions_b, 100.0, 1.0).unwrap();
    assert!(
        eq_b.force_error.max(eq_b.moment_error)
            < golden_b["tolerances"]["equilibrium_max"].as_f64().unwrap()
    );
}

/// Gate 2 (§3.3 & §7.2 M3):
/// 1. Multi-`SUBCASE` factorization reuse (`factorize_count == 1`, `solve_multi_with_stats`) on
///    shared `SPC` + multiple `LOAD` subcases matches independent cold solves to `< 1e-12`.
/// 2. Dual-spring §7.2 cache benchmark (`k1 = 1, k2 = 2`, unit load at middle):
///    - SUBCASE 1 (fix left): `u_mid = 1.0`
///    - SUBCASE 2 (fix right): `u_mid = 0.5` (changed `SPC` invalidates factorization -> cold match!)
///    - SUBCASE 3 (fix left, 3x load): `u_mid = 3.0` (reuses SUBCASE 1 factorization!).
#[test]
fn m3_gate2_multi_subcase_factorization_reuse_and_dual_spring_cache() {
    // --- Part A: Shared-SPC multi-SUBCASE factorization reuse via solve_multi_with_stats ---
    let cant_path = golden_root().join("solid_cantilever_cord2r_rbe2/model.bdf");
    let (cant_case, _) = import_deck_path(
        &cant_path,
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .unwrap();

    // Cold independent solves for SUBCASE 10 and SUBCASE 20.
    let cold_10 = solve_subcase_elimination_llt(&cant_case, 10);
    let cold_20 = solve_subcase_elimination_llt(&cant_case, 20);

    // Reused-factorization multi-subcase solve sharing K_red (SPC=100 identical across both).
    let asm = build_elastic_assembler(&cant_case, MatrixStorage::SymmetricLower);
    let v_base = VersionChain::new();
    let phys_10 = asm.assemble_linear_subcase(&cant_case, 10, v_base).unwrap();
    // SUBCASE 20 shares identical stiffness and constraints; only RHS changes -> bump_rhs_only().
    let phys_20 = asm
        .assemble_linear_subcase(&cant_case, 20, v_base.bump_rhs_only())
        .unwrap();
    assert_eq!(phys_10.stiffness, phys_20.stiffness);

    let p_rot = Arc::new(build_local_frame_pass(&cant_case.mesh, &phys_10.dof_layout));
    let p_elim = Arc::new(
        EliminationConstraintPass::try_new(
            phys_10.constraints_support.clone(),
            phys_10.constraints_mpc.clone(),
        )
        .unwrap(),
    );

    let (r10_1, t10_1) = p_rot.forward(phys_10.into_initial_reduced()).unwrap();
    let (r10_2, t10_2) = p_elim.forward(r10_1).unwrap();
    let (r20_1, t20_1) = p_rot.forward(phys_20.into_initial_reduced()).unwrap();
    let (r20_2, t20_2) = p_elim.forward(r20_1).unwrap();
    assert_eq!(r10_2.matrix, r20_2.matrix);

    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();
    let sym = llt
        .analyze_typed(&r10_2.matrix.pattern(), r10_2.versions.pattern)
        .unwrap();
    let fac = llt
        .factorize_typed(&sym, &r10_2.matrix, r10_2.versions.numeric)
        .unwrap();
    assert_eq!(llt.symbolic_analyze_count(), 1);
    assert_eq!(llt.factorize_count(), 1);

    // Solve BOTH subcase RHS columns in a single batched triangular solve!
    let mut u10_red = vec![0.0; r10_2.active_dof_count];
    let mut u20_red = vec![0.0; r20_2.active_dof_count];
    let multi_stats = fac
        .solve_multi_with_stats(
            &[&r10_2.rhs[..], &r20_2.rhs[..]],
            &mut [&mut u10_red[..], &mut u20_red[..]],
        )
        .unwrap();
    assert_eq!(llt.factorize_count(), 1, "Factorization must be reused across SUBCASE 10 & 20");
    assert!(multi_stats[0].backward_error < 1e-12);
    assert!(multi_stats[1].backward_error < 1e-12);

    let mut stack_10 = RecoveryStack::new();
    stack_10.push(Arc::clone(&p_rot) as Arc<dyn SystemPass>, t10_1);
    stack_10.push(Arc::clone(&p_elim) as Arc<dyn SystemPass>, t10_2);
    let sol_10 = stack_10
        .recover(SystemSolution {
            versions: r10_2.versions,
            subcase_id: 10,
            u: u10_red,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();

    let mut stack_20 = RecoveryStack::new();
    stack_20.push(p_rot, t20_1);
    stack_20.push(p_elim, t20_2);
    let sol_20 = stack_20
        .recover(SystemSolution {
            versions: r20_2.versions,
            subcase_id: 20,
            u: u20_red,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();

    for (tag, reused, cold) in [
        ("SUBCASE 10", &sol_10.u, &cold_10.u_full),
        ("SUBCASE 20", &sol_20.u, &cold_20.u_full),
    ] {
        let scale = 1e-4_f64.max(cold.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
        let diff = reused
            .iter()
            .zip(cold.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff / scale < 1e-12,
            "{tag} reused factorization differs from cold start: rel={}",
            diff / scale
        );
    }

    // --- Part B: §7.2 Dual-Spring Cache Benchmark (k1 = 1, k2 = 2) ---
    let ds_dir = golden_root().join("multi_subcase_dual_spring");
    let ds_golden: Value =
        serde_json::from_str(&fs::read_to_string(ds_dir.join("golden.json")).unwrap()).unwrap();
    let (ds_case, ds_report) = import_deck_path(
        &ds_dir.join("model.bdf"),
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .unwrap();
    assert!(ds_report.lossless);

    let asm_ds = build_elastic_assembler(&ds_case, MatrixStorage::SymmetricLower);
    let llt_ds = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();

    let v_sc1 = VersionChain::new();
    let phys_sc1 = asm_ds.assemble_linear_subcase(&ds_case, 1, v_sc1).unwrap();
    let (cs1, gs1) = phys_sc1.constraints_support.as_ref().unwrap();
    let spc_sc1 = Arc::new(SpcEliminationPass::from_support_matrix(cs1, gs1).unwrap());
    let (red_sc1, tok_sc1) = spc_sc1.forward(phys_sc1.into_initial_reduced()).unwrap();

    // Factorize SUBCASE 1 (left fixed, k1 = 1).
    let sym_sc1 = llt_ds
        .analyze_typed(&red_sc1.matrix.pattern(), red_sc1.versions.pattern)
        .unwrap();
    let fac_sc1 = llt_ds
        .factorize_typed(&sym_sc1, &red_sc1.matrix, red_sc1.versions.numeric)
        .unwrap();
    assert_eq!(llt_ds.factorize_count(), 1);

    let mut u_red_sc1 = vec![0.0; red_sc1.active_dof_count];
    let st1 = fac_sc1
        .solve_with_stats(&red_sc1.rhs, &mut u_red_sc1)
        .unwrap();
    assert!(st1.backward_error < 1e-12);
    let mut stack_sc1 = RecoveryStack::new();
    stack_sc1.push(Arc::clone(&spc_sc1) as Arc<dyn SystemPass>, tok_sc1.clone());
    let sol_sc1 = stack_sc1
        .recover(SystemSolution {
            versions: red_sc1.versions,
            subcase_id: 1,
            u: u_red_sc1,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();

    // SUBCASE 3 shares SPC=10 with SUBCASE 1 -> transform_rhs_only reuses `fac_sc1` (0 extra factorize)!
    let phys_sc3 = asm_ds
        .assemble_linear_subcase(&ds_case, 3, v_sc1.bump_rhs_only())
        .unwrap();
    let (rhs_sc3, tok_sc3) = spc_sc1
        .transform_rhs_only(
            &phys_sc3.stiffness,
            &phys_sc3.f_ext,
            &tok_sc1,
            3,
            phys_sc3.versions,
        )
        .unwrap();
    let mut u_red_sc3 = vec![0.0; red_sc1.active_dof_count];
    let st3 = fac_sc1.solve_with_stats(&rhs_sc3, &mut u_red_sc3).unwrap();
    assert!(st3.backward_error < 1e-12);
    assert_eq!(
        llt_ds.factorize_count(),
        1,
        "SUBCASE 3 (same SPC=10, changed LOAD) must reuse SUBCASE 1 factorization"
    );
    let sc3_after_versions = tok_sc3.after_versions;
    let mut stack_sc3 = RecoveryStack::new();
    stack_sc3.push(Arc::clone(&spc_sc1) as Arc<dyn SystemPass>, tok_sc3);
    let sol_sc3 = stack_sc3
        .recover(SystemSolution {
            versions: sc3_after_versions,
            subcase_id: 3,
            u: u_red_sc3,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();

    // SUBCASE 2 changes SPC (SPC=20 fixes right end) -> MUST reject transform_rhs_only reuse
    // and re-factorize cleanly from invalidated DofLayoutVersion/PatternVersion/NumericVersion!
    let v_sc2 = v_sc1.bump_dof_layout();
    let phys_sc2 = asm_ds.assemble_linear_subcase(&ds_case, 2, v_sc2).unwrap();
    let (cs2, gs2) = phys_sc2.constraints_support.as_ref().unwrap();
    let spc_sc2 = Arc::new(SpcEliminationPass::from_support_matrix(cs2, gs2).unwrap());
    assert!(
        spc_sc2
            .transform_rhs_only(
                &phys_sc2.stiffness,
                &phys_sc2.f_ext,
                &tok_sc1,
                2,
                phys_sc2.versions,
            )
            .is_err(),
        "Changed SPC set must refuse RHS-only factorization reuse"
    );

    let (red_sc2, tok_sc2) = spc_sc2.forward(phys_sc2.into_initial_reduced()).unwrap();
    let sym_sc2 = llt_ds
        .analyze_typed(&red_sc2.matrix.pattern(), red_sc2.versions.pattern)
        .unwrap();
    let fac_sc2 = llt_ds
        .factorize_typed(&sym_sc2, &red_sc2.matrix, red_sc2.versions.numeric)
        .unwrap();
    assert_eq!(llt_ds.factorize_count(), 2);

    let mut u_red_sc2 = vec![0.0; red_sc2.active_dof_count];
    let st2 = fac_sc2
        .solve_with_stats(&red_sc2.rhs, &mut u_red_sc2)
        .unwrap();
    assert!(st2.backward_error < 1e-12);
    let mut stack_sc2 = RecoveryStack::new();
    stack_sc2.push(spc_sc2, tok_sc2);
    let sol_sc2 = stack_sc2
        .recover(SystemSolution {
            versions: red_sc2.versions,
            subcase_id: 2,
            u: u_red_sc2,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();

    // Verify exact middle-node displacements against golden.json AND independent cold solves!
    let mid_nodes = [
        ds_case.mesh.external_ids.internal_node_id(2).unwrap(),
        ds_case.mesh.external_ids.internal_node_id(5).unwrap(),
    ];
    let tol_ds = ds_golden["tolerances"]["l1_displacement_abs"].as_f64().unwrap();
    let exp_1 = ds_golden["expected_middle_ux"]["subcase_1"].as_f64().unwrap();
    let exp_2 = ds_golden["expected_middle_ux"]["subcase_2"].as_f64().unwrap();
    let exp_3 = ds_golden["expected_middle_ux"]["subcase_3"].as_f64().unwrap();

    let cold_ds_1 = solve_subcase_elimination_llt(&ds_case, 1);
    let cold_ds_2 = solve_subcase_elimination_llt(&ds_case, 2);
    let cold_ds_3 = solve_subcase_elimination_llt(&ds_case, 3);

    for (sc_label, sol, cold, expected_mid) in [
        ("SUBCASE 1", &sol_sc1.u, &cold_ds_1.u_full, exp_1),
        ("SUBCASE 2", &sol_sc2.u, &cold_ds_2.u_full, exp_2),
        ("SUBCASE 3", &sol_sc3.u, &cold_ds_3.u_full, exp_3),
    ] {
        for &mn in &mid_nodes {
            let d = phys_sc1.dof_layout.node_dof(mn, DofKind::Tx).unwrap();
            assert!(
                (sol[d] - expected_mid).abs() < tol_ds,
                "{sc_label} middle node {:?} u_x = {}, expected {expected_mid}",
                mn,
                sol[d]
            );
        }
        let cold_diff = sol
            .iter()
            .zip(cold.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            cold_diff < tol_ds,
            "{sc_label} differs from cold start by {cold_diff}"
        );
    }
}

/// Gate 3 (§5.1 & §7.1 M3):
/// - Native NASTRAN `ALTER` ALWAYS fails hard with `DeckError::UnsupportedAlterCard`, even when
///   `fail_on_unsupported_physics = false` or wildcard `LossyDowngradeConfirmation` is supplied.
/// - `UnsupportedPhysics` (`CONM2`) is Fail-Closed by default and only imports when explicitly
///   confirmed via `LossyDowngradeConfirmation`, marking `report.lossless == false`.
#[test]
fn m3_gate3_fail_closed_and_alter_hard_error() {
    // 1. Native NASTRAN ALTER hard error (cannot be bypassed by any option!).
    let alter_path = golden_root().join("alter_rejected/model.bdf");
    let err_default = import_deck_path(
        &alter_path,
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(err_default, DeckError::UnsupportedAlterCard { .. }));
    assert_eq!(
        err_default.to_diagnostic().code.as_str(),
        deck_error_code::UNSUPPORTED_ALTER_CARD
    );

    let bypass_opts = ImportOptions {
        fail_on_unsupported_physics: false,
        downgrade_confirmations: vec![LossyDowngradeConfirmation::new(
            "*",
            "attempting wildcard bypass of ALTER",
        )],
        ..Default::default()
    };
    let err_bypass = import_deck_path(&alter_path, Some(DeckFormat::NastranBdf), &bypass_opts)
        .unwrap_err();
    assert!(
        matches!(err_bypass, DeckError::UnsupportedAlterCard { .. }),
        "ALTER must remain a hard error even with wildcard downgrade confirmation"
    );

    // 2. UnsupportedPhysics (CGAP) Fail-Closed by default -> explicit confirmation unlocks solve.
    let unsup_path = golden_root().join("unsupported_physics/model.bdf");
    let err_blocked = import_deck_path(
        &unsup_path,
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(
        err_blocked,
        DeckError::UnsupportedPhysicsBlocked { count: 1, .. }
    ));
    assert_eq!(
        err_blocked.to_diagnostic().code.as_str(),
        deck_error_code::UNSUPPORTED_PHYSICS_BLOCKED
    );

    let confirmed_opts = ImportOptions {
        fail_on_unsupported_physics: true,
        downgrade_confirmations: vec![LossyDowngradeConfirmation::new(
            "CGAP",
            "Static SOL 101 test ignores contact gap element CGAP",
        )
        .with_confirmed_by("m3_benchmark_reviewer")],
        ..Default::default()
    };
    let (case_deg, report_deg) =
        import_deck_path(&unsup_path, Some(DeckFormat::NastranBdf), &confirmed_opts).unwrap();
    assert!(
        !report_deg.lossless,
        "Downgraded import must NEVER be marked lossless"
    );
    assert_eq!(report_deg.accepted_downgrades.len(), 1);
    assert!(report_deg
        .items
        .iter()
        .any(|i| i.card_name == "CGAP" && matches!(i.fidelity, FidelityLevel::Unsupported(_))));

    // The explicitly confirmed downgraded model solves cleanly through SOL 101.
    let solved_deg = solve_subcase_elimination_llt(&case_deg, 1);
    assert!(solved_deg.backward_error < 1e-12);
}

#[derive(Debug, Default)]
struct ParsedVtu {
    compressor: Option<String>,
    piece_num_points: Option<usize>,
    piece_num_cells: Option<usize>,
    point_data_parent: Option<String>,
    cell_data_parent: Option<String>,
    points_parent: Option<String>,
    cells_parent: Option<String>,
    arrays: BTreeMap<(String, String), (usize, String)>, // (section, name) -> (ncomp, b64)
}

fn parse_vtu_xml(xml: &str) -> ParsedVtu {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut parsed = ParsedVtu::default();
    let mut stack: Vec<String> = Vec::new();
    let mut active: Option<(String, String, usize)> = None;

    loop {
        match reader.read_event().expect("valid VTU XML") {
            XmlEvent::Start(e) => {
                let tag = e.name().as_ref().to_string();
                let parent = stack.last().cloned();
                match tag.as_str() {
                    "VTKFile" => {
                        for attr in e.attributes().flatten() {
                            if attr.key.as_ref() == "compressor" {
                                parsed.compressor = Some(
                                    attr.normalized_value(XmlVersion::default())
                                        .unwrap()
                                        .into_owned(),
                                );
                            }
                        }
                    }
                    "Piece" => {
                        for attr in e.attributes().flatten() {
                            let v = attr
                                .normalized_value(XmlVersion::default())
                                .unwrap()
                                .into_owned();
                            if attr.key.as_ref() == "NumberOfPoints" {
                                parsed.piece_num_points = Some(v.parse().unwrap());
                            } else if attr.key.as_ref() == "NumberOfCells" {
                                parsed.piece_num_cells = Some(v.parse().unwrap());
                            }
                        }
                    }
                    "PointData" => parsed.point_data_parent = parent,
                    "CellData" => parsed.cell_data_parent = parent,
                    "Points" => parsed.points_parent = parent,
                    "Cells" => parsed.cells_parent = parent,
                    "DataArray" => {
                        let mut name = String::new();
                        let mut ncomp = 1usize;
                        for attr in e.attributes().flatten() {
                            let v = attr
                                .normalized_value(XmlVersion::default())
                                .unwrap()
                                .into_owned();
                            if attr.key.as_ref() == "Name" {
                                name = v;
                            } else if attr.key.as_ref() == "NumberOfComponents" {
                                ncomp = v.parse().unwrap();
                            }
                        }
                        active = Some((parent.unwrap_or_default(), name, ncomp));
                    }
                    _ => {}
                }
                stack.push(tag);
            }
            XmlEvent::Text(t) => {
                if let Some((ref section, ref name, ncomp)) = active {
                    let text = t.xml_content(XmlVersion::default()).into_owned();
                    parsed
                        .arrays
                        .insert((section.clone(), name.clone()), (ncomp, text));
                }
            }
            XmlEvent::End(e) => {
                let tag = e.name().as_ref().to_string();
                if tag == "DataArray" {
                    active = None;
                }
                assert_eq!(stack.pop().as_deref(), Some(tag.as_str()));
            }
            XmlEvent::Eof => break,
            _ => {}
        }
    }
    assert!(stack.is_empty());
    parsed
}

/// Gate 4 (§5.2 & §7.1 M3): End-to-end SOL 101 export into Binary Base64+zlib `VtuPvdSink`,
/// `CsvSink`, `MemoryProbeSink`, `JsonlEventSink` (+ static HTML dashboard), and headless
/// `TuiEventSink` + `ratatui::TestBackend`, plus `PluginRegistry` registration of all IO/TUI plugins.
#[test]
fn m3_gate4_vtu_pvd_csv_memory_probe_jsonl_html_and_tui_end_to_end() {
    // 1. Register all M3 IO & TUI plugins cleanly.
    let mut reg = PluginRegistry::new();
    plugin_io::register_plugins(&mut reg).unwrap();
    plugin_tui::register_plugins(&mut reg).unwrap();
    for id in [
        IO_EXPORT_VTU_ID,
        IO_EXPORT_CSV_ID,
        IO_MEMORY_PROBE_ID,
        IO_JSONL_EVENTS_ID,
        IO_CHECKPOINT_DIR_ID,
        TUI_EVENT_SINK_ID,
    ] {
        assert!(reg.get(id).is_some(), "Missing registered plugin '{id}'");
    }

    // 2. Import & solve real BDF (both SUBCASE 10 and SUBCASE 20).
    let bdf_path = golden_root().join("solid_cantilever_cord2r_rbe2/model.bdf");
    let (case, _) = import_deck_path(
        &bdf_path,
        Some(DeckFormat::NastranBdf),
        &ImportOptions::default(),
    )
    .unwrap();
    let solved_10 = solve_subcase_elimination_llt(&case, 10);
    let solved_20 = solve_subcase_elimination_llt(&case, 20);

    // Helper: pack nodal [ux, uy, uz] into a `[num_nodes, 3]` FieldBuffer.
    let pack_nodal_disp = |s: &SolvedSubcase| -> Vec<f64> {
        let mut flat = Vec::with_capacity(case.mesh.num_nodes() * 3);
        for nid in 0..case.mesh.num_nodes() {
            let n = NodeId(nid);
            flat.push(s.u_full[s.physical.dof_layout.node_dof(n, DofKind::Tx).unwrap()]);
            flat.push(s.u_full[s.physical.dof_layout.node_dof(n, DofKind::Ty).unwrap()]);
            flat.push(s.u_full[s.physical.dof_layout.node_dof(n, DofKind::Tz).unwrap()]);
        }
        flat
    };
    let pack_elem_avg_stress = |s: &SolvedSubcase| -> Vec<f64> {
        let blk = &s.recovery.blocks[0];
        let gp_per_e = blk.gauss_points_per_elem;
        let mut flat = Vec::with_capacity(blk.elem_ids.len() * 6);
        for e in 0..blk.elem_ids.len() {
            let mut avg = [0.0; 6];
            for gp in 0..gp_per_e {
                let st = blk.stresses[e * gp_per_e + gp].0;
                for k in 0..6 {
                    avg[k] += st[k] / (gp_per_e as f64);
                }
            }
            flat.extend_from_slice(&avg);
        }
        flat
    };

    let disp_10_vals = pack_nodal_disp(&solved_10);
    let disp_20_vals = pack_nodal_disp(&solved_20);
    let stress_10_elem_vals = pack_elem_avg_stress(&solved_10);

    let disp_10_buf = FieldBuffer::new_f64(
        "displacement",
        vec![case.mesh.num_nodes(), 3],
        LocationTag::new(LOC_NODE),
        Some("mm".to_string()),
        disp_10_vals.clone(),
    )
    .unwrap();
    let disp_20_buf = FieldBuffer::new_f64(
        "displacement",
        vec![case.mesh.num_nodes(), 3],
        LocationTag::new(LOC_NODE),
        Some("mm".to_string()),
        disp_20_vals.clone(),
    )
    .unwrap();
    let elem_stress_10_buf = FieldBuffer::new_f64(
        "stress",
        vec![case.mesh.num_elements(), 6],
        LocationTag::new(LOC_ELEMENT_CENTER),
        Some("MPa".to_string()),
        stress_10_elem_vals.clone(),
    )
    .unwrap();
    let gp_stress_10_buf = solved_10.recovery.blocks[0]
        .to_stress_field_buffer("stress_gp", Some("MPa".to_string()))
        .unwrap();
    let global_berr_buf = FieldBuffer::new_f64(
        "backward_error",
        vec![1],
        LocationTag::new(LOC_GLOBAL),
        None,
        vec![solved_10.backward_error],
    )
    .unwrap();

    // 3. Binary Base64 + zlib VTU/PVD export & round-trip XML/Base64 decode verification.
    let vtu_dir = temp_test_dir("vtu_pvd");
    let compression = VtuCompression::Zlib {
        level: 6,
        block_size: 256,
    };
    let mut vtu_cfg = VtuPvdConfig::new(&vtu_dir);
    vtu_cfg.compression = compression;
    let mut vtu_sink = VtuPvdSink::new((*case.mesh).clone(), vtu_cfg).unwrap();
    vtu_sink.set_timestep("main", 10, 0, 1.0);
    vtu_sink.set_timestep("main", 20, 0, 2.0);

    let k10_node = ResultKey {
        branch_id: "main".into(),
        subcase_id: 10,
        step_id: 0,
        location: LocationTag::new(LOC_NODE),
    };
    let k10_elem = ResultKey {
        branch_id: "main".into(),
        subcase_id: 10,
        step_id: 0,
        location: LocationTag::new(LOC_ELEMENT_CENTER),
    };
    let k10_gp = ResultKey {
        branch_id: "main".into(),
        subcase_id: 10,
        step_id: 0,
        location: LocationTag::new(LOC_GAUSS_POINT),
    };
    let k20_node = ResultKey {
        branch_id: "main".into(),
        subcase_id: 20,
        step_id: 0,
        location: LocationTag::new(LOC_NODE),
    };

    vtu_sink.write_field(&k10_node, &disp_10_buf).unwrap();
    vtu_sink.write_field(&k10_elem, &elem_stress_10_buf).unwrap();
    vtu_sink.write_field(&k10_gp, &gp_stress_10_buf).unwrap();
    vtu_sink
        .write_per_property_smoothed("main", 10, 0, &elem_stress_10_buf)
        .unwrap();
    vtu_sink.write_field(&k20_node, &disp_20_buf).unwrap();
    vtu_sink.flush().unwrap();

    assert_eq!(vtu_sink.written_entries().len(), 2);
    let sc10_entry = vtu_sink
        .written_entries()
        .iter()
        .find(|e| e.subcase_id == 10)
        .unwrap();
    let vtu_xml = fs::read_to_string(&sc10_entry.full_path).unwrap();
    let parsed = parse_vtu_xml(&vtu_xml);

    assert_eq!(parsed.compressor.as_deref(), Some("vtkZLibDataCompressor"));
    assert_eq!(parsed.point_data_parent.as_deref(), Some("Piece"));
    assert_eq!(parsed.cell_data_parent.as_deref(), Some("Piece"));
    assert_eq!(parsed.points_parent.as_deref(), Some("Piece"));
    assert_eq!(parsed.cells_parent.as_deref(), Some("Piece"));
    assert_eq!(parsed.piece_num_points, Some(13));
    assert_eq!(parsed.piece_num_cells, Some(2));

    let (ncomp, disp_b64) = &parsed.arrays[&("PointData".into(), "displacement".into())];
    assert_eq!(*ncomp, 3);
    let decoded_disp = decode_vtk_f64_array(disp_b64, compression).unwrap();
    assert_eq!(decoded_disp.len(), disp_10_vals.len());
    for (got, expected) in decoded_disp.iter().zip(disp_10_vals.iter()) {
        assert_eq!(got.to_bits(), expected.to_bits(), "VTU displacement not bit-exact");
    }

    let (_, ext_node_b64) = &parsed.arrays[&("PointData".into(), "external_node_id".into())];
    assert_eq!(
        decode_vtk_i64_array(ext_node_b64, compression).unwrap(),
        case.mesh.external_ids.node_int_to_ext
    );
    let (_, ext_elem_b64) = &parsed.arrays[&("CellData".into(), "external_elem_id".into())];
    assert_eq!(
        decode_vtk_i64_array(ext_elem_b64, compression).unwrap(),
        vec![5001, 5002]
    );

    let pvd_xml = fs::read_to_string(vtu_sink.pvd_path()).unwrap();
    assert!(pvd_xml.contains("subcase=10") && pvd_xml.contains("subcase=20"));

    // 4. CSV export verification (external IDs + exact tables).
    let csv_dir = temp_test_dir("csv");
    let mut csv_sink = CsvSink::new((*case.mesh).clone(), &csv_dir).unwrap();
    csv_sink.write_field(&k10_node, &disp_10_buf).unwrap();
    csv_sink.write_field(&k10_elem, &elem_stress_10_buf).unwrap();
    csv_sink.write_field(&k10_gp, &gp_stress_10_buf).unwrap();
    csv_sink
        .write_field(
            &ResultKey {
                branch_id: "main".into(),
                subcase_id: 10,
                step_id: 0,
                location: LocationTag::new(LOC_GLOBAL),
            },
            &global_berr_buf,
        )
        .unwrap();
    csv_sink.flush().unwrap();

    let nodes_csv = fs::read_to_string(csv_dir.join("main_sc10_step0_nodes.csv")).unwrap();
    assert!(nodes_csv.starts_with("external_node_id,x,y,z,displacement_0,displacement_1,displacement_2"));
    assert!(nodes_csv.contains("\n9001,2.5,0.5,0.5,"));
    let elems_csv = fs::read_to_string(csv_dir.join("main_sc10_step0_elements.csv")).unwrap();
    assert!(elems_csv.contains("\n5001,10,Hex8,"));
    assert!(elems_csv.contains("\n5002,10,Hex8,"));

    // 5. MemoryProbeSink zero-disk capture & external-ID extrema stats.
    let mut probe = MemoryProbeSink::with_external_ids(case.mesh.external_ids.clone());
    probe.write_field(&k10_node, &disp_10_buf).unwrap();
    probe.write_field(&k20_node, &disp_20_buf).unwrap();
    let stats_10 = probe.stats(&k10_node, "displacement").unwrap();
    assert_eq!(stats_10.count, 13 * 3);
    assert!(stats_10.max_abs > 0.0 && stats_10.l2_norm > 0.0);
    assert_eq!(
        stats_10.max_abs_location.external_id,
        Some(9001),
        "Tip RBE2 master node 9001 should carry peak displacement in cantilever SUBCASE 10"
    );

    // 6. JsonlEventSink + static HTML dashboard + headless TuiEventSink rendering.
    let run_dir = temp_test_dir("events_tui");
    let jsonl_sink = JsonlEventSink::new(&run_dir).unwrap();
    let tui_sink = TuiEventSink::with_title("M3 SOL 101 Live Monitor");

    let actions_10 = build_equilibrium_actions(
        &case.mesh,
        &solved_10.physical.dof_layout,
        &solved_10.physical.f_ext,
        &solved_10.r_support,
        &solved_10.support_mask,
    );
    let eq_10 = compute_equilibrium_metrics([0.0; 3], &actions_10, 100.0, 2.5).unwrap();
    assert!(eq_10.force_error.max(eq_10.moment_error) < 1e-11);

    let events = vec![
        Event {
            seq: 1,
            timestamp_ms: 10,
            source: "deck.nastran".into(),
            kind: EventKind::Progress {
                stage: "SOL 101".into(),
                current: 1,
                total: Some(2),
                message: Some("SUBCASE 10 solved".into()),
            },
        },
        Event {
            seq: 2,
            timestamp_ms: 20,
            source: "solver.faer_llt".into(),
            kind: EventKind::Metric {
                name: "linear.backward_error".into(),
                value: solved_10.backward_error.max(1e-16),
                unit: None,
                tags: BTreeMap::from([("subcase".into(), "10".into())]),
            },
        },
        Event {
            seq: 3,
            timestamp_ms: 25,
            source: "fem.assemble".into(),
            kind: EventKind::Timing {
                name: "assemble_hex8".into(),
                duration_ms: 1.25,
            },
        },
        Event {
            seq: 4,
            timestamp_ms: 30,
            source: "equilibrium".into(),
            kind: EventKind::Custom {
                kind: "equilibrium".into(),
                payload: json!({
                    "passed": true,
                    "force_error": eq_10.force_error,
                    "moment_error": eq_10.moment_error,
                    "tolerance": 1e-11
                }),
            },
        },
    ];
    for ev in events {
        jsonl_sink.emit(ev.clone());
        tui_sink.emit(ev);
    }
    jsonl_sink.flush().unwrap();

    let reloaded = read_events_jsonl(jsonl_sink.events_path()).unwrap();
    assert_eq!(reloaded.len(), 4);
    let summary: RunSummary =
        serde_json::from_str(&fs::read_to_string(jsonl_sink.summary_path()).unwrap()).unwrap();
    assert_eq!(summary.equilibrium.passed, Some(true));

    let html_path = run_dir.join("dashboard.html");
    write_static_dashboard_html(&run_dir, &html_path).unwrap();
    let html = fs::read_to_string(&html_path).unwrap();
    assert!(html.contains("<!DOCTYPE html>") && html.contains("<svg "));
    assert!(html.contains("data-equilibrium=\"PASS\""));
    assert!(html.contains("assemble_hex8"));

    // Headless ratatui TestBackend render of TuiEventSink state (no live TTY required).
    let tui_state = tui_sink.state_snapshot();
    let backend = TestBackend::new(100, 30);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal
        .draw(|frame| render_frame(frame, &tui_state))
        .expect("headless TUI render");
    let buf = terminal.backend().buffer();
    let mut rendered = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            rendered.push_str(buf[(x, y)].symbol());
        }
        rendered.push('\n');
    }
    assert!(rendered.contains("M3 SOL 101 Live Monitor"));
    assert!(rendered.contains("PASS"));

    let _ = fs::remove_dir_all(&vtu_dir);
    let _ = fs::remove_dir_all(&csv_dir);
    let _ = fs::remove_dir_all(&run_dir);
}

/// Gate 5 (§7.3): Optional local commercial/private golden directory hook driven by
/// `RUSTULATION_GOLDEN_DIR`. Gracefully skips when unset so CI stays copyright-clean and green.
#[test]
fn m3_gate5_optional_local_golden_dir_hook() {
    let Ok(dir_str) = std::env::var("RUSTULATION_GOLDEN_DIR") else {
        return;
    };
    let root = PathBuf::from(&dir_str);
    if !root.is_dir() {
        return;
    }

    let entries = fs::read_dir(&root).expect("read RUSTULATION_GOLDEN_DIR");
    for entry in entries.flatten() {
        let case_dir = entry.path();
        if !case_dir.is_dir() {
            continue;
        }
        let bdf = case_dir.join("model.bdf");
        let golden = case_dir.join("golden.json");
        if !bdf.is_file() || !golden.is_file() {
            continue;
        }
        let meta: Value =
            serde_json::from_str(&fs::read_to_string(&golden).expect("read golden.json"))
                .expect("parse golden.json");
        assert!(meta.is_object(), "golden.json must be a JSON object");

        let (case, report) = import_deck_path(
            &bdf,
            Some(DeckFormat::NastranBdf),
            &ImportOptions::default(),
        )
        .unwrap_or_else(|e| panic!("Failed to import local golden {}: {e}", bdf.display()));
        case.validate().unwrap();
        assert!(
            report.unsupported_physics_count == 0,
            "Local golden {} has unsupported physics cards",
            bdf.display()
        );
    }
}

/// Regression benchmark for Bug S3 & Bug S1:
/// - Rotated `CD != 0` partial-DOF enforced SPCs (45° rotated `CHEXA` models) must achieve
///   global force and moment equilibrium `eq_F < 1e-12` and `eq_M < 1e-12` (never 41.4% = √2-1).
/// - Loaded-node model with rotated `CD != 0` master/slave `Rbe2Spec` + partial local SPC +
///   external forces/moments must achieve `eq_F < 1e-12`, `eq_M < 1e-12`, and match between
///   `Elimination` (`FaerLlt`) and `Lagrange` (`FaerLu`) to `< 1e-11`.
#[test]
fn bug_s3_s1_rotated_cd_enforced_spc_loaded_node_and_rbe2_equilibrium() {
    use control::{
        ConstraintMethod, ControlSession, LinearSolverChoice, SubcaseSolveConfig,
    };
    use deck::import_deck_str;
    use kits::variational::{
        CellType, ConstraintId, ConstraintSet, ElemId, ElementBlock, ExternalIdMap, FrameKind,
        IndependentLoadCase, LoadSet, LocalFrame, MaterialId, MaterialSpec, NodalLoad, PropertyId,
        PropertySpec, SectionSpec,
    };
    use plugin_fem::{MpcBuilder, Rbe2Spec};
    use plugin_materials::ELASTIC_PLUGIN_ID;

    // 1. 45-deg rotated cube with partial local-CD=1 SPC on DOF 3 (repro of NAS S30 rotated bug).
    let bdf_rot_xz = r#"SOL 101
CEND
DISPLACEMENT = ALL
SPC = 1
BEGIN BULK
GRID           1       0   0.0+0   0.0+0   0.0+0       0
GRID*                  2               0 7.07106781187-4           0.0+0*
*       -7.07106781187-4               0
GRID*                  3               0 7.07106781187-4           1.0-3*
*       -7.07106781187-4               0
GRID           4       0   0.0+0   1.0-3   0.0+0       0
GRID*                  5               0 7.07106781187-4           0.0+0*
*        7.07106781187-4               1
GRID*                  6               0 1.41421356237-3           0.0+0*
*       -1.1694812212-18               1
GRID*                  7               0 1.41421356237-3           1.0-3*
*       -1.1694812212-18               1
GRID*                  8               0 7.07106781187-4           1.0-3*
*        7.07106781187-4               1
MAT1           1  2.0+11  1.0+11   0.0+0   0.0+0   0.0+0   0.0+0
CORD2R*                1               0           0.0+0           0.0+0*
*                  0.0+0 7.07106781187-1           0.0+0 7.07106781187-1*
*        7.07106781187-1           0.0+0-7.07106781187-1                *
*
SPC            1       1       1   0.0+0
SPC            1       1       2   0.0+0
SPC            1       1       3   0.0+0
SPC            1       2       1   0.0+0
SPC            1       2       2   0.0+0
SPC            1       2       3   0.0+0
SPC            1       3       1   0.0+0
SPC            1       3       2   0.0+0
SPC            1       3       3   0.0+0
SPC            1       4       1   0.0+0
SPC            1       4       2   0.0+0
SPC            1       4       3   0.0+0
SPC            1       5       3  -1.0-4
SPC            1       6       3  -1.0-4
SPC            1       7       3  -1.0-4
SPC            1       8       3  -1.0-4
PSOLID         2       1       0       2               1
CHEXA          1       2       8       4       3       7       5       1+
+              2       6
ENDDATA
"#;
    let (case1, rep1) = import_deck_str(
        DeckFormat::NastranBdf,
        bdf_rot_xz,
        &ImportOptions::default(),
    )
    .expect("import rotated XZ BDF");
    assert_eq!(rep1.unsupported_physics_count, 0);
    let mut sess1 = ControlSession::new(case1).unwrap();
    let res1 = sess1.solve_sol101(None, None).unwrap();
    let sc1 = res1.first_subcase().unwrap();
    assert!(
        sc1.equilibrium.force_error < 1e-12,
        "Rotated XZ partial-SPC eq_F = {} (expected < 1e-12)",
        sc1.equilibrium.force_error
    );
    assert!(
        sc1.equilibrium.moment_error < 1e-12,
        "Rotated XZ partial-SPC eq_M = {} (expected < 1e-12)",
        sc1.equilibrium.moment_error
    );
    // Exact uniaxial compression along rotated e3 = (1/sqrt2, 0, 1/sqrt2) with nu=0:
    let expected_comp = -1e-4 * std::f64::consts::FRAC_1_SQRT_2;
    for ext_gid in 5..=8 {
        let nid = sc1.external_ids.internal_node_id(ext_gid).unwrap();
        let ux = sc1.u_full[sc1.dof_layout.node_dof(nid, DofKind::Tx).unwrap()];
        let uy = sc1.u_full[sc1.dof_layout.node_dof(nid, DofKind::Ty).unwrap()];
        let uz = sc1.u_full[sc1.dof_layout.node_dof(nid, DofKind::Tz).unwrap()];
        assert!((ux - expected_comp).abs() < 1e-12, "node {ext_gid} ux={ux}");
        assert!(uy.abs() < 1e-12, "node {ext_gid} uy={uy}");
        assert!((uz - expected_comp).abs() < 1e-12, "node {ext_gid} uz={uz}");
    }

    // 2. Unit cube with 45-deg XY rotated CD=1 partial SPCs (repro of chexa_strain_xy_bug).
    let bdf_rot_xy = r#"SOL 101
CEND
DISPLACEMENT = ALL
SPC = 1
BEGIN BULK
GRID*                  1               0              0.              0.*
*                     0.               0
GRID*                  2               0              1.              0.*
*                     0.               1
GRID*                  3               0              1.              1.*
*                     0.               1
GRID*                  4               0              0.              1.*
*                     0.               1
GRID*                  5               0              0.              0.*
*                     1.               0
GRID*                  6               0              1.              0.*
*                     1.               1
GRID*                  7               0              1.              1.*
*                     1.               1
GRID*                  8               0              0.              1.*
*                     1.               1
MAT1*                  1            100.                              0.*
*                     0.              0.              0.
CORD2R*                1               0              0.              0.*
*                     0.              0.              0.              1.*
*            0.707106781     0.707106781              0.                *
*
SPC*                   1               1               1              0.*
*
SPC*                   1               1               2              0.*
*
SPC*                   1               1               3              0.*
*
SPC*                   1               2               1            0.05*
*
SPC*                   1               2               3              0.*
*
SPC*                   1               3               1             0.1*
*
SPC*                   1               3               3              0.*
*
SPC*                   1               4               1            0.05*
*
SPC*                   1               4               3              0.*
*
SPC*                   1               5               1              0.*
*
SPC*                   1               5               2              0.*
*
SPC*                   1               6               1            0.05*
*
SPC*                   1               7               1             0.1*
*
SPC*                   1               8               1            0.05*
*
PSOLID*                2               1               0               2*
*                                   FULL
CHEXA*                 1               2               1               2*
*                      3               4               5               6*
*                      7               8                                *
*
ENDDATA
"#;
    let (case2, rep2) = import_deck_str(
        DeckFormat::NastranBdf,
        bdf_rot_xy,
        &ImportOptions::default(),
    )
    .expect("import rotated XY BDF");
    assert_eq!(rep2.unsupported_physics_count, 0);
    let mut sess2 = ControlSession::new(case2).unwrap();
    let res2 = sess2.solve_sol101(None, None).unwrap();
    let sc2 = res2.first_subcase().unwrap();
    assert!(
        sc2.equilibrium.force_error < 1e-12,
        "Rotated XY partial-SPC eq_F = {} (expected < 1e-12)",
        sc2.equilibrium.force_error
    );
    assert!(
        sc2.equilibrium.moment_error < 1e-12,
        "Rotated XY partial-SPC eq_M = {} (expected < 1e-12)",
        sc2.equilibrium.moment_error
    );

    // 3. Programmatic loaded-node model with rotated CD frames on BOTH support nodes AND RBE2
    //    master/slave nodes + applied global FORCE & MOMENT + partial local SPC on RBE2 master!
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let c30 = (30.0_f64.to_radians()).cos();
    let s30 = (30.0_f64.to_radians()).sin();
    let frame1 = LocalFrame {
        id: FrameId(1),
        kind: FrameKind::Rectangular,
        origin: [0.0; 3],
        axes: [[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]],
    };
    let frame2 = LocalFrame {
        id: FrameId(2),
        kind: FrameKind::Rectangular,
        origin: [0.0; 3],
        axes: [[c30, 0.0, s30], [0.0, 1.0, 0.0], [-s30, 0.0, c30]],
    };

    let mut block = ElementBlock::new(CellType::Hex8, PropertyId(1));
    block
        .push_element(
            ElemId(0),
            &[
                NodeId(0),
                NodeId(1),
                NodeId(2),
                NodeId(3),
                NodeId(4),
                NodeId(5),
                NodeId(6),
                NodeId(7),
            ],
        )
        .unwrap();

    let mesh3 = MeshIR {
        coords: vec![
            [0.0, 0.0, 0.0], // 0 (bottom-left)
            [1.0, 0.0, 0.0], // 1 (right)
            [1.0, 1.0, 0.0], // 2 (right)
            [0.0, 1.0, 0.0], // 3 (left)
            [0.0, 0.0, 1.0], // 4 (left)
            [1.0, 0.0, 1.0], // 5 (right)
            [1.0, 1.0, 1.0], // 6 (right)
            [0.0, 1.0, 1.0], // 7 (left)
            [1.5, 0.5, 0.5], // 8 (RBE2 master, rotated CD=1)
        ],
        blocks: vec![block],
        groups: vec![],
        frames: BTreeMap::from([(FrameId(1), frame1), (FrameId(2), frame2)]),
        // Rotated CD=2 on left-face node 4 and right-face slave node 5; CD=1 on RBE2 master node 8!
        node_frames: BTreeMap::from([
            (NodeId(4), FrameId(2)),
            (NodeId(5), FrameId(2)),
            (NodeId(8), FrameId(1)),
        ]),
        external_ids: ExternalIdMap::one_based(9, 1),
        units_tag: Some("SI".to_string()),
    };

    let mut cbuilder = MpcBuilder::new(1, "rotated_support_and_rbe2");
    for &nid in &[NodeId(0), NodeId(3), NodeId(4), NodeId(7)] {
        cbuilder.add_spc(nid, DofKind::Tx, 0.0).unwrap();
        cbuilder.add_spc(nid, DofKind::Ty, 0.0).unwrap();
        cbuilder.add_spc(nid, DofKind::Tz, 0.0).unwrap();
    }
    // Partial rotated local SPC on RBE2 master node 8: u_loc_x = 0.01 (Ty_loc, Tz_loc, Rx..Rz free!)
    cbuilder.add_spc(NodeId(8), DofKind::Tx, 0.01).unwrap();
    let rbe2 = Rbe2Spec::solid_3d(NodeId(8), vec![NodeId(1), NodeId(2), NodeId(5), NodeId(6)]);
    cbuilder.add_rbe2(&mesh3, &rbe2).unwrap();
    let cset3: ConstraintSet = cbuilder.build();
    let _ = ConstraintId(1);

    let lset3 = LoadSet {
        id: 1,
        name: "rotated_loads".to_string(),
        nodal_loads: vec![
            NodalLoad {
                node: NodeId(8),
                dof: DofKind::Tx,
                value: 150.0,
            },
            NodalLoad {
                node: NodeId(8),
                dof: DofKind::Ty,
                value: -80.0,
            },
            NodalLoad {
                node: NodeId(8),
                dof: DofKind::Tz,
                value: 60.0,
            },
            NodalLoad {
                node: NodeId(8),
                dof: DofKind::Rx,
                value: 25.0,
            },
            NodalLoad {
                node: NodeId(8),
                dof: DofKind::Ry,
                value: -15.0,
            },
            NodalLoad {
                node: NodeId(8),
                dof: DofKind::Rz,
                value: 35.0,
            },
        ],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    let case3 = CaseIR {
        name: "rotated_cd_loaded_rbe2".to_string(),
        mesh: std::sync::Arc::new(mesh3),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "steel".to_string(),
                model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
                params: BTreeMap::from([("E".to_string(), 1.0e5), ("nu".to_string(), 0.3)]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "solid".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::from([(1, lset3)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset3)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "LC1".to_string(),
            load_set_id: Some(1),
            constraint_set_id: Some(1),
            temp_load_set_id: None,
            temp_init_set_id: None,
method_id: None,
statsub_id: None,
            frequency_set_id: None,
            dload_set_id: None,
            sdamping_set_id: None,
            loadset_id: None,
            tstep_set_id: None,
            nlparm_set_id: None,
        }]),
        metadata: BTreeMap::new(),
        auto_spc: None,
        auto_spc_eps: None,
        springs: Vec::new(),
        bushings: Vec::new(),
        point_masses: Vec::new(),
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        sol_type: kits::variational::SolutionType::Static101,
        eigen_methods: BTreeMap::new(),
        coupled_mass: false,
        frequency_tables: BTreeMap::new(),
        table_d1s: BTreeMap::new(),
        darea_loads: Vec::new(),
        rload1s: Vec::new(),
        rload2s: Vec::new(),
        dload_combos: BTreeMap::new(),
        lseqs: Vec::new(),
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps: BTreeMap::new(),
        tload1s: Vec::new(),
        tload2s: Vec::new(),
        nlparms: BTreeMap::new(),
        nlgeom: false,
        contact_pairs: Vec::new(),
    };
    case3.validate().unwrap();

    // Solve with Elimination + FaerLlt AND cross-validate with Lagrange + FaerLu!
    let mut sess_elim = ControlSession::new(case3.clone()).unwrap();
    let res_elim = sess_elim.solve_sol101(None, None).unwrap();
    let sc_elim = res_elim.first_subcase().unwrap();

    let mut sess_lag = ControlSession::new(case3)
        .unwrap()
        .with_default_solve_config(SubcaseSolveConfig {
            constraint_method: ConstraintMethod::Lagrange,
            solver: LinearSolverChoice::FaerLu,
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            ..Default::default()
        });
    let res_lag = sess_lag.solve_sol101(None, None).unwrap();
    let sc_lag = res_lag.first_subcase().unwrap();

    for (label, sc) in [("Elimination", sc_elim), ("Lagrange", sc_lag)] {
        assert!(
            sc.equilibrium.force_error < 1e-12,
            "{label} rotated loaded+RBE2 eq_F = {} (expected < 1e-12)",
            sc.equilibrium.force_error
        );
        assert!(
            sc.equilibrium.moment_error < 1e-12,
            "{label} rotated loaded+RBE2 eq_M = {} (expected < 1e-12)",
            sc.equilibrium.moment_error
        );
        // Verify partial local-CD=1 SPC on master node 8: e1 . u_m_glob == 0.01.
        let ux = sc.u_full[sc.dof_layout.node_dof(NodeId(8), DofKind::Tx).unwrap()];
        let uy = sc.u_full[sc.dof_layout.node_dof(NodeId(8), DofKind::Ty).unwrap()];
        let uz = sc.u_full[sc.dof_layout.node_dof(NodeId(8), DofKind::Tz).unwrap()];
        let u_loc = frame1.global_to_local_vec([1.5, 0.5, 0.5], [ux, uy, uz]);
        assert!(
            (u_loc[0] - 0.01).abs() < 1e-13,
            "{label} master local Tx = {} != 0.01",
            u_loc[0]
        );
    }

    let u_scale = sc_lag
        .u_full
        .iter()
        .map(|v| v.abs())
        .fold(1e-6_f64, f64::max);
    let max_du = sc_elim
        .u_full
        .iter()
        .zip(sc_lag.u_full.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_du / u_scale < 1e-11,
        "Elimination vs Lagrange mismatch on rotated RBE2+loaded model: rel={}",
        max_du / u_scale
    );
}
