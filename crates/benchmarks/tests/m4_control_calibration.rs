//! M4 Control-Plane, Parameter Calibration & M6 Portable Replay End-to-End Benchmarks (§7.1–7.2):
//!
//! - Gate 1: Named-entity mutation (`$ HMNAME` / dynamic alias `"边界条件A"`), `ModelCatalog`,
//!   `preview_mutation` (`VersionLayer` invalidation & warnings), `apply_mutation`, re-solve,
//!   `diff_snapshots` (displacement/stress deltas & extrema migration), and exact `rollback`.
//! - Gate 2: `SnapshotTree` deduplicated `Arc` memory accounting, fork `VersionChain` isolation,
//!   rebuildable-`SolverCache`-first eviction + lossless `DirectoryCheckpointStore` spill/reload
//!   under tight memory budget, and explicit `SNAPSHOT_EVICTED` / `CHECKPOINT_NOT_FOUND` errors
//!   (never silent fallback).
//! - Gate 3: Full-context `evaluate_target` mismatch rejection on all 7 required context fields
//!   (plus `step_id`), zero-reference handling (`MaxRelErr == None`), §7.2 synthetic `(E*, nu*)`
//!   parameter inversion with explicit 2x2 sensitivity matrix column-independence & condition-number
//!   gate, and an unidentifiable 1-observation counterexample (axial-only `u_x`) that MUST be
//!   flagged non-identifiable despite tiny observation residual.
//! - Gate 4: M6 `Portable` workflow freeze to `workflow.json`, non-Python `rustulation` CLI
//!   execution (`validate`, `catalog`, `run`) matching in-process solve to `< 1e-12`, and
//!   `WorkflowValidator` + CLI rejection of non-portable Python callbacks with exact `node_id` &
//!   `source_location`.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use control::{
    batch_evaluate, control_error_code, diff_snapshots, evaluate_target, preview_mutation,
    BatchCandidate, BuiltinModelSpec, ControlSession, EntityKind, EntitySelector,
    EvaluationContext, ExecutionTier, GoldenTarget, ModelCatalog, ModelMutation, PortableExecutor,
    QuantityTarget, SmoothingMode, SnapshotStorageState, SourceLocation, TargetSample,
    ToleranceSpec, ToleranceTier, WorkflowExportFormat, WorkflowNode, WorkflowNodeKind,
    WorkflowSpec, WorkflowValidator,
};
use deck::{import_deck_path, import_deck_str, DeckFormat, ImportOptions};
use kernel::data_plane::{FieldBuffer, LocationTag};
use kernel::pass::VersionLayer;
use kernel::session::{Budget, CancellationToken, RetentionPolicy, SnapshotId};
use kits::diagnostics::{LOC_ELEMENT_CENTER, LOC_NODE};
use fem_ir::builtin::generate_quad4_grid;
use fem_ir::{
    AnalysisSequence, CaseIR, ConstraintId, ConstraintSet, DofKind, ElemId, IndependentLoadCase,
    LoadSet, MaterialId, MaterialSpec, NodeId, PropertyId, PropertySpec, SectionSpec,
    SurfaceTraction,
};
use plugin_io::DirectoryCheckpointStore;
use plugin_materials::ELASTIC_PLUGIN_ID;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);
static RUSTULATION_BIN: OnceLock<PathBuf> = OnceLock::new();

fn temp_dir(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustulation_m4_bench_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn golden_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("golden").join(rel)
}

/// Builds the workspace `rustulation` CLI binary once and returns its executable path.
fn rustulation_cli_bin() -> &'static PathBuf {
    RUSTULATION_BIN.get_or_init(|| {
        let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        // Detect release vs debug across both classic (`target/<profile>/deps/<bin>`) and
        // Cargo 1.94+ build-dir (`target/<profile>/build/<pkg>/<hash>/out/<bin>`) layouts.
        let current = std::env::current_exe().expect("locate current test executable");
        let is_release = current
            .components()
            .any(|c| c.as_os_str() == "release");

        let mut cmd = Command::new(env!("CARGO"));
        cmd.args(["build", "--quiet", "--bin", "rustulation"]);
        if is_release {
            cmd.arg("--release");
        }
        let status = cmd
            .current_dir(workspace_root)
            .status()
            .expect("invoke cargo build --bin rustulation");
        assert!(status.success(), "cargo build --bin rustulation failed");

        let exe_name = format!("rustulation{}", std::env::consts::EXE_SUFFIX);
        let target_dir = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| workspace_root.join("target"));
        let profile_name = if is_release { "release" } else { "debug" };
        let bin_path = target_dir.join(profile_name).join(&exe_name);
        assert!(
            bin_path.is_file(),
            "expected rustulation CLI binary at {}",
            bin_path.display()
        );
        bin_path
    })
}

/// Builds a 2x2 plane-stress uniaxial tension `Quad4` plate (`L = 2, H = 2, t = 1`) with units
/// `"MPa-mm-N"` for memory-governance and `(E*, nu*)` parameter inversion benchmarks.
///
/// Exact analytical plane-stress solution under uniform right-edge traction `t`:
/// - `u_x(x, y) = t * x / E`
/// - `u_y(x, y) = -nu * t * y / E`
fn build_uniaxial_plate(e: f64, nu: f64, traction: f64) -> CaseIR {
    let mut mesh = generate_quad4_grid(2.0, 2.0, 2, 2, PropertyId(1)).expect("quad4 grid");
    mesh.units_tag = Some("MPa-mm-N".to_string());

    let mut cset = ConstraintSet::new(1, "left_fixed");
    let mut cid = 1u32;
    for &nid in &mesh.group_by_name("left").expect("left group").nodes {
        cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
        cid += 1;
    }
    cset.add_spc(ConstraintId(cid), NodeId(0), DofKind::Ty, 0.0);

    let lset = LoadSet {
        id: 1,
        name: "right_traction".to_string(),
        nodal_loads: vec![],
        tractions: vec![
            SurfaceTraction {
                elem: ElemId(1),
                face_idx: 1,
                traction: [traction, 0.0, 0.0],
            },
            SurfaceTraction {
                elem: ElemId(3),
                face_idx: 1,
                traction: [traction, 0.0, 0.0],
            },
        ],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    let case = CaseIR {
        name: "m4_uniaxial_plate".to_string(),
        mesh: std::sync::Arc::new(mesh),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "plate_steel".to_string(),
                model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
                params: BTreeMap::from([("E".to_string(), e), ("nu".to_string(), nu)]),
                aliases: vec!["target_mat".to_string()],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "plate_section".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::from([(1, lset)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "UNIAXIAL_LC1".to_string(),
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
        sol_type: fem_ir::SolutionType::Static101,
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
    case.validate().expect("valid uniaxial plate CaseIR");
    case
}

/// Singular-value and identifiability summary for an `m x 2` real sensitivity matrix `J`.
#[derive(Debug, Clone, Copy)]
struct SensitivityMetrics {
    sigma_max: f64,
    sigma_min: f64,
    cond_2: f64,
    /// `|det(J)|` when `m == 2`, else `0.0`.
    abs_det: f64,
    identifiable: bool,
}

/// Computes exact 2-column singular values `(sigma_max, sigma_min)` and 2-norm condition number
/// `cond_2(J) = sigma_max / sigma_min` via the symmetric `2 x 2` Gram matrix `J^T J`.
fn analyze_two_param_sensitivity(rows: &[[f64; 2]], cond_limit: f64) -> SensitivityMetrics {
    let mut a = 0.0_f64; // (J^T J)_{00}
    let mut b = 0.0_f64; // (J^T J)_{01}
    let mut c = 0.0_f64; // (J^T J)_{11}
    for &[j0, j1] in rows {
        a += j0 * j0;
        b += j0 * j1;
        c += j1 * j1;
    }
    let trace = a + c;
    let disc = ((a - c) * (a - c) + 4.0 * b * b).sqrt();
    let lam_max = 0.5 * (trace + disc);
    let lam_min = (0.5 * (trace - disc)).max(0.0);

    let sigma_max = lam_max.sqrt();
    let sigma_min = lam_min.sqrt();
    let cond_2 = if sigma_min <= 1e-14 * sigma_max.max(1.0) {
        f64::INFINITY
    } else {
        sigma_max / sigma_min
    };
    let abs_det = if rows.len() == 2 {
        (rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0]).abs()
    } else {
        0.0
    };
    let identifiable = rows.len() >= 2 && cond_2.is_finite() && cond_2 <= cond_limit;
    SensitivityMetrics {
        sigma_max,
        sigma_min,
        cond_2,
        abs_det,
        identifiable,
    }
}

// ============================================================================
// Gate 1: Named-Entity Mutation, ModelCatalog, Preview, Diff & Exact Rollback
// ============================================================================

#[test]
fn m4_gate1_named_entity_mutation_preview_diff_and_rollback() {
    // 1. Import real golden `.bdf` with `$ HMNAME COMP 10 "HEX_CANTILEVER"`,
    //    `$ HMNAME MAT 10 "STEEL_ISO"`, CORD2R, RBE2, and 2 subcases.
    let bdf_path = golden_path("solid_cantilever_cord2r_rbe2/model.bdf");
    let (case, import_report) =
        import_deck_path(&bdf_path, Some(DeckFormat::NastranBdf), &ImportOptions::default())
            .expect("import golden solid_cantilever_cord2r_rbe2.bdf");
    assert_eq!(import_report.unsupported_physics_count, 0);

    let mut session = ControlSession::new(case).expect("create ControlSession");

    // Verify `$ HMNAME` auto-ingestion in EntityRegistry.
    let steel = session
        .registry()
        .resolve(EntityKind::Material, &EntitySelector::name("STEEL_ISO"))
        .expect("resolve $HMNAME MAT STEEL_ISO");
    assert_eq!(steel.external_id, Some(10));
    assert!(steel.tags.contains("source:hmname"));

    let prop = session
        .registry()
        .resolve(EntityKind::Property, &EntitySelector::name("HEX_CANTILEVER"))
        .expect("resolve $HMNAME COMP HEX_CANTILEVER");
    assert_eq!(prop.external_id, Some(10));
    assert!(prop.tags.contains("source:hmname"));

    // Register dynamic Unicode business alias `"边界条件A"` on ConstraintSet 100.
    session
        .register_alias(
            EntityKind::ConstraintSet,
            &EntitySelector::internal_id(100),
            "边界条件A",
        )
        .expect("register Unicode alias 边界条件A");
    let bc_rec = session
        .registry()
        .resolve(EntityKind::ConstraintSet, &EntitySelector::name("边界条件A"))
        .expect("resolve dynamic alias 边界条件A");
    assert_eq!(bc_rec.internal_id, 100);

    // Inspect compact low-token ModelCatalog.
    let catalog = ModelCatalog::from_case(
        session.current_case().expect("resident base case"),
        session.registry(),
    );
    assert_eq!(catalog.num_nodes, 13);
    assert_eq!(catalog.num_elements, 2);
    assert_eq!(catalog.subcases.len(), 2);
    let bb = catalog.global_bbox.expect("global bbox");
    assert!((bb.min[0] - 0.0).abs() < 1e-12 && (bb.max[0] - 2.5).abs() < 1e-12);
    assert!(catalog
        .materials
        .iter()
        .any(|m| m.name == "STEEL_ISO" && (m.params["E"] - 210_000.0).abs() < 1e-9));
    assert!(catalog
        .boundary_conditions
        .iter()
        .any(|b| b.internal_id == 100 && b.aliases.iter().any(|a| a == "边界条件A")));
    assert!(catalog
        .loads
        .iter()
        .any(|l| l.internal_id == 200 && l.resultant_direction.is_some()));
    let compact_json = catalog.to_compact_json().expect("serialize ModelCatalog");
    let catalog_rt: ModelCatalog =
        serde_json::from_str(&compact_json).expect("deserialize ModelCatalog");
    assert_eq!(catalog_rt.model_name, catalog.model_name);
    assert_eq!(catalog_rt.num_nodes, catalog.num_nodes);
    assert_eq!(catalog_rt.num_elements, catalog.num_elements);
    assert_eq!(catalog_rt.materials, catalog.materials);
    assert_eq!(catalog_rt.properties, catalog.properties);
    assert_eq!(catalog_rt.boundary_conditions, catalog.boundary_conditions);
    assert_eq!(catalog_rt.subcases, catalog.subcases);
    assert_eq!(catalog_rt.loads.len(), catalog.loads.len());
    for (a, b) in catalog_rt.loads.iter().zip(catalog.loads.iter()) {
        assert_eq!(a.internal_id, b.internal_id);
        for k in 0..3 {
            assert!((a.resultant_force[k] - b.resultant_force[k]).abs() < 1e-12);
        }
    }

    // Baseline solve on both subcases (10 and 20).
    let snap_base = session.current_snapshot_id();
    let res_base = session.solve_sol101(None, None).expect("baseline SOL 101");
    let sc10_base = &res_base.subcases[&10];
    let sc20_base = &res_base.subcases[&20];
    assert!(sc10_base.equilibrium.force_error < 1e-10);
    assert!(sc20_base.equilibrium.force_error < 1e-10);

    // Preview invalid material mutation (`nu = 0.5`): valid == false, transactional apply refuses.
    let bad_nu = ModelMutation::UpdateMaterialParam {
        target: EntitySelector::name("STEEL_ISO"),
        param: "nu".to_string(),
        value: 0.5,
    };
    let bad_prev = preview_mutation(&session, &bad_nu).expect("preview bad nu");
    assert!(!bad_prev.valid);
    assert!(!bad_prev.warnings.is_empty());
    assert!(session.apply_mutation(bad_nu, "reject nu=0.5").is_err());
    assert_eq!(
        session.current_snapshot_id(),
        snap_base,
        "Rejected mutation must not commit a snapshot"
    );

    // Preview `RemoveBc` using dynamic alias `"边界条件A"`: DofLayout invalidation + UNDER_CONSTRAINED!
    let remove_bc = ModelMutation::RemoveBc {
        target: EntitySelector::name("边界条件A"),
        node_group: None,
        dofs: Some(vec![DofKind::Tx, DofKind::Ty, DofKind::Tz]),
    };
    let bc_prev = preview_mutation(&session, &remove_bc).expect("preview RemoveBc");
    assert_eq!(bc_prev.earliest_invalidated_layer, VersionLayer::DofLayout);
    assert!(bc_prev.invalidates_sparsity_pattern);
    assert!(bc_prev.impacted_nodes + bc_prev.impacted_elements >= 1);
    assert!(bc_prev
        .warnings
        .iter()
        .any(|w| w.code == control_error_code::UNDER_CONSTRAINED));

    // Preview & apply `ScaleLoad` on LoadSet 201 (SUBCASE 20): RhsOnly, preserves sparsity pattern!
    let scale_load = ModelMutation::ScaleLoad {
        target: EntitySelector::internal_id(201),
        factor: 2.0,
    };
    let scale_prev = preview_mutation(&session, &scale_load).expect("preview ScaleLoad");
    assert!(scale_prev.valid);
    assert_eq!(scale_prev.earliest_invalidated_layer, VersionLayer::RhsOnly);
    assert!(!scale_prev.invalidates_sparsity_pattern);
    assert!(scale_prev.impacted_nodes + scale_prev.impacted_elements >= 1);
    assert!(!scale_prev.diffs.is_empty());

    let (snap_scaled, _) = session
        .apply_mutation(scale_load, "double SUBCASE 20 end pressure")
        .expect("apply ScaleLoad");
    let res_scaled = session
        .solve_sol101(Some(&[20]), None)
        .expect("re-solve after ScaleLoad");
    assert!(
        (res_scaled.subcases[&20].max_displacement - 2.0 * sc20_base.max_displacement).abs()
            < 1e-11
    );
    assert!(
        (res_scaled.subcases[&20].max_von_mises - 2.0 * sc20_base.max_von_mises).abs() < 1e-8
    );

    // Preview & apply `UpdateMaterialParam` on `"STEEL_ISO"` (halve E -> Numeric layer).
    let halve_e = ModelMutation::UpdateMaterialParam {
        target: EntitySelector::name("STEEL_ISO"),
        param: "E".to_string(),
        value: 105_000.0,
    };
    let mat_prev = preview_mutation(&session, &halve_e).expect("preview UpdateMaterialParam");
    assert!(mat_prev.valid);
    assert_eq!(mat_prev.earliest_invalidated_layer, VersionLayer::Numeric);
    assert!(!mat_prev.invalidates_sparsity_pattern);
    assert!(!mat_prev.diffs.is_empty());

    let (snap_soft, _) = session
        .apply_mutation(halve_e, "halve STEEL_ISO Young's modulus")
        .expect("apply UpdateMaterialParam");
    let res_soft = session
        .solve_sol101(Some(&[20]), None)
        .expect("re-solve after halving E");
    // 2x load * 2x compliance = 4x displacement, 2x stress relative to snap_base!
    assert!(
        (res_soft.subcases[&20].max_displacement - 4.0 * sc20_base.max_displacement).abs() < 1e-10
    );

    // `diff_snapshots` between `snap_base` and `snap_soft` on SUBCASE 20.
    let diff = diff_snapshots(&session, snap_base, snap_soft, 20).expect("diff_snapshots");
    assert!(
        (diff.delta_max_displacement - 3.0 * sc20_base.max_displacement).abs() < 1e-10,
        "delta_max_displacement={}",
        diff.delta_max_displacement
    );
    assert!(
        (diff.delta_max_von_mises - sc20_base.max_von_mises).abs() < 1e-8,
        "delta_max_von_mises={}",
        diff.delta_max_von_mises
    );
    assert!(diff.field_l2_deltas["displacement"] > 0.0);
    assert!(diff.field_l2_deltas["von_mises"] > 0.0);
    assert_ne!(snap_scaled, snap_soft);

    // `rollback` back to `snap_base` and verify exact original CaseIR and solve results!
    session.rollback(snap_base).expect("rollback to snap_base");
    assert_eq!(session.current_snapshot_id(), snap_base);
    let restored_e = session.current_case().unwrap().materials[&MaterialId(10)].params["E"];
    assert!((restored_e - 210_000.0).abs() < 1e-12);
    let res_rolled = session
        .solve_sol101(None, None)
        .expect("re-solve after rollback");
    for (&sc_id, orig_sc) in &res_base.subcases {
        let cur_sc = &res_rolled.subcases[&sc_id];
        for (a, b) in orig_sc.u_full.iter().zip(cur_sc.u_full.iter()) {
            assert!(
                (a - b).abs() < 1e-13,
                "Subcase {sc_id} rollback mismatch: {a} vs {b}"
            );
        }
        assert!((orig_sc.max_von_mises - cur_sc.max_von_mises).abs() < 1e-12);
    }

    // 2. Verify extrema migration (`displacement_extrema_migrated` & `von_mises_extrema_migrated`)
    //    on a real 2-component `$HMNAME` BDF when relocating boundary support from left to right!
    let dual_bdf = r#"SOL 101
CEND
SUBCASE 1
  LABEL = DUAL_BAR
  SPC = 10
  LOAD = 20
BEGIN BULK
$HMNAME COMP 1 "LeftSegment"
$HMNAME COMP 2 "RightSegment"
$HMNAME MAT 1 "MatLeft"
$HMNAME MAT 2 "MatRight"
$HMNAME SPC 10 "ClampBC"
$HMNAME LOADCOL 20 "CenterLoad"
GRID,101,,0.0,0.0,0.0
GRID,102,,1.0,0.0,0.0
GRID,103,,2.0,0.0,0.0
GRID,201,,0.0,1.0,0.0
GRID,202,,1.0,1.0,0.0
GRID,203,,2.0,1.0,0.0
CQUAD4,501,1,101,102,202,201
CQUAD4,502,2,102,103,203,202
PSHELL,1,1,1.0
PSHELL,2,2,1.0
MAT1,1,100.0,,0.0
MAT1,2,200.0,,0.0
SPC1,10,2,101,102,103,201,202,203
SPC1,10,1,101,201
FORCE,20,102,,5.0,1.0,0.0,0.0
FORCE,20,202,,5.0,1.0,0.0,0.0
ENDDATA
"#;
    let (dual_case, _) =
        import_deck_str(DeckFormat::NastranBdf, dual_bdf, &ImportOptions::default())
            .expect("import dual_bdf");
    let mut dual_sess = ControlSession::new(dual_case).expect("dual ControlSession");
    let dual_base = dual_sess.current_snapshot_id();
    let dual_r0 = dual_sess.solve_sol101(Some(&[1]), None).expect("solve left-fixed");
    // Left fixed -> LeftSegment (elem 501) carries stress 10.0, RightSegment (elem 502) unstressed.
    assert_eq!(dual_r0.subcases[&1].max_von_mises_ext_elem, Some(501));

    // Move axial clamp from left (101, 201) to right (103, 203).
    dual_sess
        .apply_mutation(
            ModelMutation::UpdateBc {
                target: EntitySelector::name("ClampBC"),
                node_group: None,
                external_node_ids: Some(vec![101, 102, 103, 201, 202, 203]),
                dofs: vec![DofKind::Ty],
                value: 0.0,
                replace_existing: true,
            },
            "keep Ty=0 everywhere",
        )
        .expect("reset Ty");
    let (dual_right, _) = dual_sess
        .apply_mutation(
            ModelMutation::UpdateBc {
                target: EntitySelector::name("ClampBC"),
                node_group: None,
                external_node_ids: Some(vec![103, 203]),
                dofs: vec![DofKind::Tx],
                value: 0.0,
                replace_existing: false,
            },
            "clamp right end",
        )
        .expect("clamp right");
    let dual_r1 = dual_sess.solve_sol101(Some(&[1]), None).expect("solve right-fixed");
    assert_eq!(dual_r1.subcases[&1].max_von_mises_ext_elem, Some(502));

    let dual_diff = diff_snapshots(&dual_sess, dual_base, dual_right, 1).expect("dual diff");
    assert!(
        dual_diff.displacement_extrema_migrated,
        "Displacement extrema must migrate from right free tip to left free tip ({:?} -> {:?})",
        dual_diff.max_displacement_node_a, dual_diff.max_displacement_node_b
    );
    assert!(
        dual_diff.stress_extrema_migrated,
        "von Mises extrema must migrate from elem 501 to elem 502 ({:?} -> {:?})",
        dual_diff.max_von_mises_elem_a, dual_diff.max_von_mises_elem_b
    );

    // Rollback dual session to base and verify exact match with initial solve!
    dual_sess.rollback(dual_base).expect("rollback dual session");
    let dual_rb = dual_sess.solve_sol101(Some(&[1]), None).expect("solve after rollback");
    for (a, b) in dual_r0.subcases[&1]
        .u_full
        .iter()
        .zip(dual_rb.subcases[&1].u_full.iter())
    {
        assert!((a - b).abs() < 1e-13);
    }
}

// ============================================================================
// Gate 2: SnapshotTree Eviction, Spill/Reload & Fork Isolation
// ============================================================================

#[test]
fn m4_gate2_snapshot_tree_eviction_spill_reload_and_fork_isolation() {
    let dir = temp_dir("snapshot_spill");
    let store = DirectoryCheckpointStore::new(&dir).expect("create DirectoryCheckpointStore");

    let mut session = ControlSession::new(build_uniaxial_plate(210_000.0, 0.3, 100.0))
        .expect("ControlSession")
        .with_checkpoint_store(store);

    let root_id = session.current_snapshot_id();
    let shared_buf = FieldBuffer::new_f64(
        "probe_field",
        vec![4096],
        LocationTag::new(LOC_NODE),
        Some("mm".to_string()),
        (0..4096).map(|i| (i as f64) * 0.5).collect(),
    )
    .expect("create FieldBuffer");
    session
        .tree_mut()
        .attach_buffers(root_id, vec![shared_buf.clone()])
        .expect("attach root buffer");

    // 1. Deduplicated Arc accounting: shared fork counts Arc ONCE; CoW copy counts separately!
    let mem_root = session.memory_usage();
    assert_eq!(mem_root.unique_buffer_arcs, 1);
    assert_eq!(mem_root.snapshot_buffer_bytes, 4096 * 8);

    let fork_a = session
        .fork(root_id, "branch_alpha", "fork alpha")
        .expect("fork alpha");
    let mem_fork = session.memory_usage();
    assert_eq!(
        mem_fork.unique_buffer_arcs, 1,
        "Fork sharing Arc buffer must count it only once"
    );
    assert_eq!(
        mem_fork.snapshot_buffer_bytes,
        mem_root.snapshot_buffer_bytes
    );

    let cow_buf = shared_buf
        .cow_update_f64(|s| {
            s[0] = -42.25;
        })
        .expect("CoW update");
    session
        .tree_mut()
        .attach_buffers(fork_a, vec![cow_buf])
        .expect("attach CoW buffer");
    let mem_cow = session.memory_usage();
    assert_eq!(mem_cow.unique_buffer_arcs, 2);
    assert_eq!(mem_cow.snapshot_buffer_bytes, 4096 * 8 * 2);

    // 2. Forked branch isolation: sibling mutations get distinct child VersionChain IDs
    //    and isolated CaseIR states.
    let root_ver = session.tree().get(root_id).unwrap().versions;
    let (snap_a, _) = session
        .apply_mutation_on(
            root_id,
            Some("branch_alpha".to_string()),
            ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name("plate_steel"),
                param: "E".to_string(),
                value: 175_000.0,
            },
            "alpha E=175GPa",
        )
        .expect("mutate branch_alpha");
    let (snap_b, _) = session
        .apply_mutation_on(
            root_id,
            Some("branch_beta".to_string()),
            ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name("plate_steel"),
                param: "E".to_string(),
                value: 250_000.0,
            },
            "beta E=250GPa",
        )
        .expect("mutate branch_beta");

    let ver_a = session.tree().get(snap_a).unwrap().versions;
    let ver_b = session.tree().get(snap_b).unwrap().versions;
    assert_ne!(ver_a.numeric.id, ver_b.numeric.id);
    assert_ne!(ver_a.numeric.id, root_ver.numeric.id);
    assert_eq!(ver_a.numeric.parent, Some(root_ver.numeric.id));
    assert_eq!(ver_b.numeric.parent, Some(root_ver.numeric.id));
    assert_eq!(ver_a.pattern, root_ver.pattern);
    assert_eq!(ver_b.pattern, root_ver.pattern);
    assert!(
        (session.tree().get(snap_a).unwrap().case.as_ref().unwrap().materials[&MaterialId(1)]
            .params["E"]
            - 175_000.0)
            .abs()
            < 1e-12
    );
    assert!(
        (session.tree().get(snap_b).unwrap().case.as_ref().unwrap().materials[&MaterialId(1)]
            .params["E"]
            - 250_000.0)
            .abs()
            < 1e-12
    );

    // 3. Cache-first eviction + lossless DirectoryCheckpointStore spill/reload under tight budget!
    let _ = session.solve_sol101(Some(&[1]), None).expect("warm SolverCache");
    assert!(session.solver_cache().estimated_bytes() > 0);

    let snap_a_payload = FieldBuffer::new_f64(
        "alpha_payload",
        vec![4096],
        LocationTag::new(LOC_NODE),
        Some("mm".to_string()),
        (0..4096).map(|i| (i as f64) * 3.125).collect(),
    )
    .expect("alpha payload");
    session
        .tree_mut()
        .attach_buffers(snap_a, vec![snap_a_payload.clone()])
        .expect("attach snap_a payload");

    let tight_limit = mem_root.snapshot_case_bytes + mem_root.snapshot_buffer_bytes + 32_768;
    session.set_memory_limit_bytes_override(Some(tight_limit));
    let gov = session
        .enforce_memory_budget()
        .expect("enforce tight memory budget");
    assert_eq!(
        gov.rebuildable_cache_bytes, 0,
        "Rebuildable SolverCache MUST be evicted first"
    );
    assert!(session.solver_cache().stats().evictions > 0);
    assert_eq!(
        session.tree().get(root_id).unwrap().state,
        SnapshotStorageState::Resident,
        "Pinned root snapshot must stay resident"
    );
    assert!(matches!(
        session.tree().get(fork_a).unwrap().state,
        SnapshotStorageState::SpilledToDisk { .. }
    ));
    assert!(matches!(
        session.tree().get(snap_a).unwrap().state,
        SnapshotStorageState::SpilledToDisk { .. }
    ));

    // Reload spilled `snap_a` losslessly via `rollback`.
    session.set_memory_limit_bytes_override(None);
    session.rollback(snap_a).expect("reload spilled snap_a");
    assert_eq!(session.current_snapshot_id(), snap_a);
    assert_eq!(
        session.tree().get(snap_a).unwrap().state,
        SnapshotStorageState::Resident
    );
    assert!(
        (session.current_case().unwrap().materials[&MaterialId(1)].params["E"] - 175_000.0).abs()
            < 1e-12
    );
    assert_eq!(
        session.tree().get(snap_a).unwrap().field_buffers[0]
            .as_f64_slice()
            .unwrap(),
        snap_a_payload.as_f64_slice().unwrap()
    );
    let reloaded_solve = session
        .solve_sol101(Some(&[1]), None)
        .expect("solve reloaded snap_a");
    let expected_ux = 100.0 * 2.0 / 175_000.0;
    let u_s = reloaded_solve.subcases[&1]
        .displacement_field
        .as_f64_slice()
        .unwrap();
    // Node 8 is top-right corner (x=2, y=2).
    assert!((u_s[8 * 3] - expected_ux).abs() < 1e-12);

    // 4. Corrupting/removing a spilled checkpoint returns explicit error (NEVER silent fallback).
    let fork_dir = session
        .tree()
        .checkpoint_store()
        .unwrap()
        .snapshot_dir(fork_a);
    fs::remove_dir_all(&fork_dir).expect("delete spilled checkpoint dir");
    let corrupt_err = session
        .rollback(fork_a)
        .expect_err("missing checkpoint must error");
    assert_eq!(corrupt_err.code.as_str(), "CHECKPOINT_NOT_FOUND");
    assert_eq!(
        session.current_snapshot_id(),
        snap_a,
        "Failed reload must never silently switch current snapshot"
    );

    // 5. Unpinned unspilled eviction (`RetentionPolicy::KeepLast(1)` without checkpoint store)
    //    returns explicit `SNAPSHOT_EVICTED` and never falls back silently!
    let mut mem_only = ControlSession::new(build_uniaxial_plate(210_000.0, 0.3, 100.0))
        .expect("memory-only session")
        .with_retention(RetentionPolicy::KeepLast(1));
    let (s2, _) = mem_only
        .apply_mutation(
            ModelMutation::ScaleLoad {
                target: EntitySelector::name("right_traction"),
                factor: 1.5,
            },
            "s2",
        )
        .expect("s2");
    let (_s3, _) = mem_only
        .apply_mutation(
            ModelMutation::ScaleLoad {
                target: EntitySelector::name("right_traction"),
                factor: 1.2,
            },
            "s3",
        )
        .expect("s3");
    let (s4, _) = mem_only
        .apply_mutation(
            ModelMutation::ScaleLoad {
                target: EntitySelector::name("right_traction"),
                factor: 1.1,
            },
            "s4",
        )
        .expect("s4");
    assert_eq!(
        mem_only.tree().get(s2).unwrap().state,
        SnapshotStorageState::Evicted
    );
    let evicted_err = mem_only
        .rollback(s2)
        .expect_err("rollback to evicted snapshot must fail");
    assert_eq!(
        evicted_err.code.as_str(),
        control_error_code::SNAPSHOT_EVICTED
    );
    assert_eq!(
        mem_only.current_snapshot_id(),
        s4,
        "SNAPSHOT_EVICTED must leave current_snapshot_id unchanged"
    );
    assert_eq!(
        mem_only
            .rollback(SnapshotId(42_424))
            .expect_err("missing snapshot")
            .code
            .as_str(),
        control_error_code::SNAPSHOT_NOT_FOUND
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// Gate 3: Full-Context evaluate_target + §7.2 (E*, nu*) Inversion & Identifiability
// ============================================================================

#[test]
fn m4_gate3_evaluate_target_full_context_and_e_nu_parameter_inversion() {
    // Ground-truth parameters for 2x2 plane-stress plate (L = 2, H = 2, traction = 100 MPa).
    let e_star = 210_000.0_f64;
    let nu_star = 0.32_f64;
    let traction = 100.0_f64;
    let length = 2.0_f64;

    // Exact analytical observations at top-right corner node (internal 8, external ID 9, x=2, y=2):
    //   u_x* = t * L / E*,  u_y* = -nu* * t * L / E*
    let ux_obs = traction * length / e_star;
    let uy_obs = -nu_star * traction * length / e_star;
    let obs_scale = (ux_obs * ux_obs + uy_obs * uy_obs).sqrt();

    // Part A: Full-context `evaluate_target` mismatch rejection + zero-reference handling.
    let truth_case = build_uniaxial_plate(e_star, nu_star, traction);
    let mut truth_sess = ControlSession::new(truth_case).expect("truth session");
    let truth_run = truth_sess.solve_sol101(Some(&[1]), None).expect("solve truth");
    let truth_sc = &truth_run.subcases[&1];

    let base_ctx = EvaluationContext {
        units_tag: "MPa-mm-N".to_string(),
        coord_frame: "Global".to_string(),
        subcase_id: 1,
        step_id: 0,
        location: LocationTag::new(LOC_NODE),
        component_order: vec!["Tx".to_string(), "Ty".to_string()],
        smoothing_mode: SmoothingMode::Raw,
        property_group: None,
    };

    let full_target = GoldenTarget {
        name: "synthetic_e_nu_obs".to_string(),
        quantities: vec![QuantityTarget {
            quantity_name: "displacement".to_string(),
            context: base_ctx.clone(),
            tolerance: ToleranceSpec {
                abs_tol: 1e-10,
                rel_tol: 1e-4,
                ref_floor: 1e-9,
                tier: Some(ToleranceTier::L1),
            },
            samples: vec![TargetSample {
                external_id: 9,
                gp_index: None,
                values: vec![ux_obs, uy_obs],
            }],
            top_k: 2,
        }],
    };
    let truth_eval = evaluate_target(truth_sc, &full_target).expect("truth eval");
    assert!(truth_eval.passed);
    assert!(truth_eval.quantities[0].rmse < 1e-12);

    // Reject mismatches on ALL 7 required context fields (+ step_id) with EVALUATION_CONTEXT_MISMATCH!
    let mismatch_cases: Vec<(&str, EvaluationContext)> = vec![
        (
            "units_tag",
            EvaluationContext {
                units_tag: "SI".to_string(),
                ..base_ctx.clone()
            },
        ),
        (
            "coord_frame",
            EvaluationContext {
                coord_frame: "CORD2R_50".to_string(),
                ..base_ctx.clone()
            },
        ),
        (
            "subcase_id",
            EvaluationContext {
                subcase_id: 99,
                ..base_ctx.clone()
            },
        ),
        (
            "step_id",
            EvaluationContext {
                step_id: 1,
                ..base_ctx.clone()
            },
        ),
        (
            "location",
            EvaluationContext {
                location: LocationTag::new(LOC_ELEMENT_CENTER),
                ..base_ctx.clone()
            },
        ),
        (
            "component_order",
            EvaluationContext {
                component_order: vec!["Ty".to_string(), "Tx".to_string()],
                ..base_ctx.clone()
            },
        ),
        (
            "smoothing_mode",
            EvaluationContext {
                smoothing_mode: SmoothingMode::GlobalAverage,
                ..base_ctx.clone()
            },
        ),
        (
            "property_group",
            EvaluationContext {
                property_group: Some(1),
                ..base_ctx.clone()
            },
        ),
    ];
    for (field_name, bad_ctx) in mismatch_cases {
        let mut bad_target = full_target.clone();
        bad_target.quantities[0].context = bad_ctx;
        let err = evaluate_target(truth_sc, &bad_target)
            .expect_err("mismatched evaluation context must fail");
        assert_eq!(
            err.code.as_str(),
            control_error_code::EVALUATION_CONTEXT_MISMATCH,
            "Mismatch on `{field_name}` must return EVALUATION_CONTEXT_MISMATCH"
        );
        assert!(
            err.context["mismatches"].get(field_name).is_some(),
            "Expected mismatch entry for `{field_name}`, got {:?}",
            err.context
        );
    }

    // Zero-reference target (origin node external ID 1 has u_x = 0, u_y = 0):
    // MUST score via `|q - q*| <= a + r|q*|` with `max_rel_err == None`!
    let zero_ref_target = GoldenTarget {
        name: "zero_ref_origin".to_string(),
        quantities: vec![QuantityTarget {
            quantity_name: "displacement".to_string(),
            context: base_ctx.clone(),
            tolerance: ToleranceSpec {
                abs_tol: 1e-11,
                rel_tol: 1e-4,
                ref_floor: 1e-8,
                tier: Some(ToleranceTier::L1),
            },
            samples: vec![TargetSample {
                external_id: 1,
                gp_index: None,
                values: vec![0.0, 0.0],
            }],
            top_k: 2,
        }],
    };
    let zrep = evaluate_target(truth_sc, &zero_ref_target).expect("zero-ref eval");
    assert!(zrep.passed);
    assert_eq!(zrep.quantities[0].max_rel_err, None);
    assert_eq!(zrep.quantities[0].zero_ref_count, 2);
    assert!(zrep.quantities[0].zero_ref_max_abs_err.unwrap() < 1e-12);

    // Part B: §7.2 Synthetic `(E*, nu*)` Parameter Inversion with axial + transverse observations.
    let mut e_cur = 145_000.0_f64;
    let mut nu_cur = 0.21_f64;
    let e_ref = 200_000.0_f64;
    let h = 1e-5_f64;

    let mut session =
        ControlSession::new(build_uniaxial_plate(e_cur, nu_cur, traction)).expect("inv session");
    let base_snap = session.current_snapshot_id();
    let _ = session
        .solve_sol101(Some(&[1]), None)
        .expect("warm symbolic cache");

    let budget = Budget {
        max_threads: 4,
        ..Default::default()
    };
    let cancel = CancellationToken::new();

    let mut last_metrics: Option<SensitivityMetrics> = None;
    for _iter in 0..10 {
        let candidates = vec![
            BatchCandidate {
                label: "cur".to_string(),
                mutations: vec![
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("plate_steel"),
                        param: "E".to_string(),
                        value: e_cur,
                    },
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("plate_steel"),
                        param: "nu".to_string(),
                        value: nu_cur,
                    },
                ],
            },
            BatchCandidate {
                label: "dE".to_string(),
                mutations: vec![
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("plate_steel"),
                        param: "E".to_string(),
                        value: e_cur + h * e_ref,
                    },
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("plate_steel"),
                        param: "nu".to_string(),
                        value: nu_cur,
                    },
                ],
            },
            BatchCandidate {
                label: "dnu".to_string(),
                mutations: vec![
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("plate_steel"),
                        param: "E".to_string(),
                        value: e_cur,
                    },
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("plate_steel"),
                        param: "nu".to_string(),
                        value: nu_cur + h,
                    },
                ],
            },
        ];

        let table = batch_evaluate(
            &mut session,
            base_snap,
            candidates,
            Some(&full_target),
            &budget,
            &cancel,
        )
        .expect("batch_evaluate Jacobian probes");

        // Verify thread budget & in-memory MemoryProbeSink.
        assert_eq!(table.thread_plan.active_branches, 3);
        assert!(table.max_observed_concurrent <= budget.max_threads);
        assert_eq!(table.succeeded_count(), 3);
        assert!(
            !table.probe.is_empty(),
            "batch_evaluate must capture outputs into MemoryProbeSink"
        );

        let read_u9 = |row_idx: usize| -> [f64; 2] {
            let sid = table.rows[row_idx].snapshot_id.expect("candidate snapshot");
            let sc = &session.tree().get(sid).unwrap().last_result.as_ref().unwrap().subcases[&1];
            let s = sc.displacement_field.as_f64_slice().unwrap();
            [s[8 * 3], s[8 * 3 + 1]]
        };

        let u0 = read_u9(0);
        let u_de = read_u9(1);
        let u_dnu = read_u9(2);

        // Dimensionless residual `r` and 2x2 sensitivity matrix `J = d(u/obs_scale) / d(p_dimless)`.
        let r = [(u0[0] - ux_obs) / obs_scale, (u0[1] - uy_obs) / obs_scale];
        let j = [
            [(u_de[0] - u0[0]) / (h * obs_scale), (u_dnu[0] - u0[0]) / (h * obs_scale)],
            [(u_de[1] - u0[1]) / (h * obs_scale), (u_dnu[1] - u0[1]) / (h * obs_scale)],
        ];

        // Explicitly verify local 2x2 sensitivity matrix column independence & bounded cond_2(J)!
        let metrics = analyze_two_param_sensitivity(&j, 20.0);
        assert!(
            metrics.identifiable,
            "2-observation (u_x, u_y) sensitivity matrix must be well-conditioned: {metrics:?}"
        );
        assert!(
            metrics.abs_det > 1e-4,
            "Columns must be linearly independent: |det(J)|={}",
            metrics.abs_det
        );
        assert!(
            metrics.sigma_max >= metrics.sigma_min && metrics.sigma_min > 1e-2,
            "Non-degenerate singular values required: sigma_max={}, sigma_min={}",
            metrics.sigma_max,
            metrics.sigma_min
        );
        assert!(
            metrics.cond_2 < 20.0,
            "Bounded condition number required: cond_2(J)={}",
            metrics.cond_2
        );
        last_metrics = Some(metrics);

        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        let dp0 = -(j[1][1] * r[0] - j[0][1] * r[1]) / det;
        let dp1 = -(-j[1][0] * r[0] + j[0][0] * r[1]) / det;
        e_cur += dp0 * e_ref;
        nu_cur += dp1;

        if (r[0] * r[0] + r[1] * r[1]).sqrt() < 1e-11 {
            break;
        }
    }
    assert!(last_metrics.is_some());

    // §7.2 gate: max(|E/E* - 1|, |nu - nu*|) < 1e-4 AND normalized observation RMSE < 1e-4!
    let param_err = ((e_cur / e_star) - 1.0).abs().max((nu_cur - nu_star).abs());
    assert!(
        param_err < 1e-4,
        "Parameter inversion error {param_err:.3e} >= 1e-4 (E={e_cur}, nu={nu_cur})"
    );

    session.rollback(base_snap).expect("rollback to base");
    session
        .apply_mutation(
            ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name("plate_steel"),
                param: "E".to_string(),
                value: e_cur,
            },
            "apply inverted E",
        )
        .expect("apply E");
    session
        .apply_mutation(
            ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name("plate_steel"),
                param: "nu".to_string(),
                value: nu_cur,
            },
            "apply inverted nu",
        )
        .expect("apply nu");
    let final_run = session.solve_sol101(Some(&[1]), None).expect("final solve");
    let final_eval = evaluate_target(&final_run.subcases[&1], &full_target).expect("final eval");
    assert!(final_eval.passed);
    let norm_rmse = final_eval.quantities[0].rmse / obs_scale;
    assert!(
        norm_rmse < 1e-4,
        "Normalized observation RMSE {norm_rmse:.3e} >= 1e-4"
    );

    // Part C: Unidentifiable 1-observation counterexample (axial-only `u_x`, no transverse `u_y`).
    // Even with a wildly wrong Poisson ratio (`nu_wrong = 0.10 != 0.32`), `u_x` matches `ux_obs`
    // to machine precision because `du_x / dnu == 0` in uniaxial plane stress!
    // The sensitivity gate MUST report non-identifiability (`identifiable == false`, `cond_2 == inf`).
    let nu_wrong = 0.10_f64;
    let axial_only_cands = vec![
        BatchCandidate {
            label: "wrong_nu".to_string(),
            mutations: vec![
                ModelMutation::UpdateMaterialParam {
                    target: EntitySelector::name("plate_steel"),
                    param: "E".to_string(),
                    value: e_star,
                },
                ModelMutation::UpdateMaterialParam {
                    target: EntitySelector::name("plate_steel"),
                    param: "nu".to_string(),
                    value: nu_wrong,
                },
            ],
        },
        BatchCandidate {
            label: "wrong_nu_dE".to_string(),
            mutations: vec![
                ModelMutation::UpdateMaterialParam {
                    target: EntitySelector::name("plate_steel"),
                    param: "E".to_string(),
                    value: e_star + h * e_ref,
                },
                ModelMutation::UpdateMaterialParam {
                    target: EntitySelector::name("plate_steel"),
                    param: "nu".to_string(),
                    value: nu_wrong,
                },
            ],
        },
        BatchCandidate {
            label: "wrong_nu_dnu".to_string(),
            mutations: vec![
                ModelMutation::UpdateMaterialParam {
                    target: EntitySelector::name("plate_steel"),
                    param: "E".to_string(),
                    value: e_star,
                },
                ModelMutation::UpdateMaterialParam {
                    target: EntitySelector::name("plate_steel"),
                    param: "nu".to_string(),
                    value: nu_wrong + h,
                },
            ],
        },
    ];
    let axial_table = batch_evaluate(
        &mut session,
        base_snap,
        axial_only_cands,
        None,
        &budget,
        &cancel,
    )
    .expect("batch_evaluate axial-only probes");
    let read_ux9 = |row_idx: usize| -> f64 {
        let sid = axial_table.rows[row_idx].snapshot_id.unwrap();
        let sc = &session.tree().get(sid).unwrap().last_result.as_ref().unwrap().subcases[&1];
        sc.displacement_field.as_f64_slice().unwrap()[8 * 3]
    };
    let ux0 = read_ux9(0);
    let ux_de = read_ux9(1);
    let ux_dnu = read_ux9(2);

    // Confirm that axial-only observation error is near zero even though `|nu_wrong - nu*| = 0.22`!
    assert!(
        ((ux0 - ux_obs) / ux_obs).abs() < 1e-12,
        "Wrong nu=0.10 still reproduces axial u_x exactly"
    );
    assert!((nu_wrong - nu_star).abs() > 0.20);

    // Compute 1x2 axial sensitivity matrix and verify the identifiability gate REJECTS it!
    let j_axial = [[
        (ux_de - ux0) / (h * ux_obs),
        (ux_dnu - ux0) / (h * ux_obs),
    ]];
    assert!(
        j_axial[0][1].abs() < 1e-10,
        "Expected d(u_x)/d(nu) == 0, got {}",
        j_axial[0][1]
    );
    let axial_metrics = analyze_two_param_sensitivity(&j_axial, 20.0);
    assert!(
        !axial_metrics.identifiable,
        "Axial-only 1-observation case MUST be flagged non-identifiable: {axial_metrics:?}"
    );
    assert!(axial_metrics.sigma_max > 1e-2 && axial_metrics.sigma_min < 1e-10);
    assert!(
        axial_metrics.cond_2.is_infinite(),
        "Expected infinite condition number for rank-1 sensitivity matrix, got {}",
        axial_metrics.cond_2
    );
}

// ============================================================================
// Gate 4: M6 Portable Freeze & Non-Python `rustulation` CLI Replay
// ============================================================================

#[test]
fn m4_gate4_m6_portable_freeze_and_non_python_rustulation_cli_replay() {
    let dir = temp_dir("portable_cli_replay");

    // 1. Build a pure-Rust Traceable WorkflowSpec, freeze to Portable, and save to `workflow.json`.
    let mut spec = WorkflowSpec::new("m6_portable_uniaxial_replay", ExecutionTier::Traceable);
    spec.push_node(WorkflowNode::new(
        "build_plate",
        WorkflowNodeKind::BuildBuiltinModel {
            spec: BuiltinModelSpec::UniaxialQuad4 {
                length: 2.0,
                nx: 2,
                ny: 2,
                e: 210_000.0,
                nu: 0.30,
                traction: 100.0,
                thickness: 1.0,
                units_tag: Some("MPa-mm-N".to_string()),
            },
        },
    ))
    .push_node(
        WorkflowNode::new(
            "alias_bc",
            WorkflowNodeKind::RegisterAlias {
                entity_kind: EntityKind::ConstraintSet,
                target: EntitySelector::name("left_support"),
                alias: "边界条件A".to_string(),
            },
        )
        .depends_on("build_plate"),
    )
    .push_node(
        WorkflowNode::new(
            "scale_traction",
            WorkflowNodeKind::ApplyMutation {
                mutation: ModelMutation::ScaleLoad {
                    target: EntitySelector::name("right_tension"),
                    factor: 1.5,
                },
                message: "1.5x axial traction".to_string(),
            },
        )
        .depends_on("alias_bc"),
    )
    .push_node(
        WorkflowNode::new(
            "solve_101",
            WorkflowNodeKind::SolveSol101 {
                subcases: Some(vec![1]),
                default_config: None,
            },
        )
        .depends_on("scale_traction"),
    )
    .push_node(
        WorkflowNode::new(
            "check_analytical",
            WorkflowNodeKind::EvaluateTarget {
                subcase_id: 1,
                target: GoldenTarget {
                    name: "analytical_1_5x".to_string(),
                    quantities: vec![QuantityTarget {
                        quantity_name: "displacement".to_string(),
                        context: EvaluationContext {
                            units_tag: "MPa-mm-N".to_string(),
                            coord_frame: "Global".to_string(),
                            subcase_id: 1,
                            step_id: 0,
                            location: LocationTag::new(LOC_NODE),
                            component_order: vec!["Tx".to_string(), "Ty".to_string()],
                            smoothing_mode: SmoothingMode::Raw,
                            property_group: None,
                        },
                        tolerance: ToleranceSpec {
                            abs_tol: 1e-11,
                            rel_tol: 1e-11,
                            ref_floor: 1e-9,
                            tier: Some(ToleranceTier::L1),
                        },
                        // Top-right corner node (external ID 9, x=2, y=2):
                        // u_x = (150 * 2) / 210_000, u_y = -0.3 * (150 * 2) / 210_000
                        samples: vec![TargetSample {
                            external_id: 9,
                            gp_index: None,
                            values: vec![300.0 / 210_000.0, -0.3 * 300.0 / 210_000.0],
                        }],
                        top_k: 2,
                    }],
                },
            },
        )
        .depends_on("solve_101"),
    )
    .push_node(
        WorkflowNode::new(
            "probe_export",
            WorkflowNodeKind::ExportResults {
                output_dir: None,
                format: WorkflowExportFormat::MemoryProbe,
            },
        )
        .depends_on("check_analytical"),
    )
    .push_node(
        WorkflowNode::new("catalog_gen", WorkflowNodeKind::GenerateCatalog)
            .depends_on("probe_export"),
    );

    let validator = WorkflowValidator::new();
    let frozen = validator
        .freeze_to_portable(&spec)
        .expect("freeze pure-Rust workflow to Portable");
    assert_eq!(frozen.tier, ExecutionTier::Portable);

    let wf_path = dir.join("workflow.json");
    frozen.save_path(&wf_path).expect("write workflow.json");

    // In-process PortableExecutor baseline for exact `< 1e-12` comparison with CLI binary.
    let inproc = PortableExecutor::new()
        .execute(&frozen, Some(&dir), None)
        .expect("in-process PortableExecutor");
    assert_eq!(inproc.executed_nodes.len(), 7);
    assert!(inproc.target_evaluations[0].passed);
    let inproc_sc = &inproc.last_solve.as_ref().unwrap().subcases[&1];

    // 2. Invoke the compiled zero-Python `rustulation` CLI binary (`validate`, `catalog`, `run`)!
    let cli = rustulation_cli_bin();

    // `rustulation validate <workflow.json> --portable`
    let val_ok = Command::new(cli)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .args(["validate", wf_path.to_str().unwrap(), "--portable"])
        .output()
        .expect("run rustulation validate");
    assert!(
        val_ok.status.success(),
        "rustulation validate failed: {}",
        String::from_utf8_lossy(&val_ok.stderr)
    );

    // `rustulation run <workflow.json> --json` — must match in-process solve to `< 1e-12`!
    let run_wf = Command::new(cli)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .args(["run", wf_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run rustulation run workflow.json");
    assert!(
        run_wf.status.success(),
        "rustulation run workflow.json failed: {}",
        String::from_utf8_lossy(&run_wf.stderr)
    );
    let wf_json: serde_json::Value =
        serde_json::from_slice(&run_wf.stdout).expect("parse CLI workflow JSON");
    assert_eq!(wf_json["workflow"], "m6_portable_uniaxial_replay");
    assert_eq!(wf_json["target_evaluations"][0]["passed"], true);
    let cli_max_u = wf_json["subcases"][0]["max_displacement"].as_f64().unwrap();
    let cli_max_vm = wf_json["subcases"][0]["max_von_mises"].as_f64().unwrap();
    let cli_eq_f = wf_json["subcases"][0]["equilibrium_force_error"]
        .as_f64()
        .unwrap();
    assert!(
        (cli_max_u - inproc_sc.max_displacement).abs() < 1e-12,
        "CLI max_displacement {cli_max_u} != in-process {}",
        inproc_sc.max_displacement
    );
    assert!(
        (cli_max_vm - inproc_sc.max_von_mises).abs() < 1e-12,
        "CLI max_von_mises {cli_max_vm} != in-process {}",
        inproc_sc.max_von_mises
    );
    assert!(
        (cli_eq_f - inproc_sc.equilibrium.force_error).abs() < 1e-12,
        "CLI eq_F {cli_eq_f} != in-process {}",
        inproc_sc.equilibrium.force_error
    );

    // `rustulation catalog <golden.bdf> --compact` & `rustulation run <golden.bdf> --json`
    let bdf_path = golden_path("solid_cantilever_cord2r_rbe2/model.bdf");
    let cat_out = Command::new(cli)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .args(["catalog", bdf_path.to_str().unwrap(), "--compact"])
        .output()
        .expect("run rustulation catalog");
    assert!(
        cat_out.status.success(),
        "rustulation catalog failed: {}",
        String::from_utf8_lossy(&cat_out.stderr)
    );
    let cli_catalog: ModelCatalog =
        serde_json::from_slice(&cat_out.stdout).expect("parse CLI ModelCatalog");
    assert_eq!(cli_catalog.num_nodes, 13);
    assert_eq!(cli_catalog.num_elements, 2);
    assert!(cli_catalog
        .materials
        .iter()
        .any(|m| m.name == "STEEL_ISO"));

    let run_bdf = Command::new(cli)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .args(["run", bdf_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run rustulation run model.bdf");
    assert!(
        run_bdf.status.success(),
        "rustulation run model.bdf failed: {}",
        String::from_utf8_lossy(&run_bdf.stderr)
    );
    let bdf_json: serde_json::Value =
        serde_json::from_slice(&run_bdf.stdout).expect("parse CLI BDF JSON");
    let (case_ref, _) =
        import_deck_path(&bdf_path, Some(DeckFormat::NastranBdf), &ImportOptions::default())
            .expect("import golden BDF");
    let mut ref_sess = ControlSession::new(case_ref).expect("ref ControlSession");
    let ref_solve = ref_sess.solve_sol101(None, None).expect("ref solve");
    let cli_subcases = bdf_json["subcases"].as_array().expect("subcases array");
    assert_eq!(cli_subcases.len(), ref_solve.subcases.len());
    for entry in cli_subcases {
        let sc_id = entry["subcase_id"].as_u64().unwrap() as u32;
        let ref_sc = &ref_solve.subcases[&sc_id];
        let u_cli = entry["max_displacement"].as_f64().unwrap();
        let vm_cli = entry["max_von_mises"].as_f64().unwrap();
        assert!(
            (u_cli - ref_sc.max_displacement).abs() < 1e-12,
            "BDF subcase {sc_id} CLI max_u {u_cli} != in-process {}",
            ref_sc.max_displacement
        );
        assert!(
            (vm_cli - ref_sc.max_von_mises).abs() < 1e-12,
            "BDF subcase {sc_id} CLI max_vm {vm_cli} != in-process {}",
            ref_sc.max_von_mises
        );
    }

    // 3. Reject non-portable Python callback with exact `node_id` & `source_location`
    //    in BOTH `WorkflowValidator::freeze_to_portable` AND `rustulation validate --portable`!
    let mut bad_spec = spec.clone();
    bad_spec.push_node(
        WorkflowNode::new(
            "py_custom_hook_11",
            WorkflowNodeKind::PythonCallback {
                callable_name: "compute_custom_objective".to_string(),
                reason: Some("closure captures live Python state".to_string()),
            },
        )
        .depends_on("solve_101")
        .with_source(SourceLocation {
            file: "scripts/calibrate_plate.py".to_string(),
            line: 142,
            column: Some(8),
            symbol: Some("optimize_plate".to_string()),
        }),
    );

    let freeze_err = validator
        .freeze_to_portable(&bad_spec)
        .expect_err("PythonCallback MUST be rejected during Portable freeze");
    assert_eq!(
        freeze_err.code.as_str(),
        control_error_code::NON_PORTABLE_WORKFLOW
    );
    assert_eq!(
        freeze_err.context["node_id"],
        serde_json::json!("py_custom_hook_11")
    );
    assert_eq!(
        freeze_err.context["source_file"],
        serde_json::json!("scripts/calibrate_plate.py")
    );
    assert_eq!(freeze_err.context["source_line"], serde_json::json!(142));
    assert_eq!(freeze_err.context["source_column"], serde_json::json!(8));

    let bad_wf_path = dir.join("bad_workflow.json");
    bad_spec
        .save_path(&bad_wf_path)
        .expect("write bad_workflow.json");
    let val_bad = Command::new(cli)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .args(["validate", bad_wf_path.to_str().unwrap(), "--portable"])
        .output()
        .expect("run rustulation validate bad_workflow.json");
    assert!(!val_bad.status.success());
    let bad_stderr = String::from_utf8_lossy(&val_bad.stderr);
    assert!(bad_stderr.contains("NON_PORTABLE_WORKFLOW"));
    assert!(bad_stderr.contains("py_custom_hook_11"));
    assert!(bad_stderr.contains("scripts/calibrate_plate.py"));
    assert!(bad_stderr.contains("142"));

    let _ = fs::remove_dir_all(&dir);
}

/// Regression test for Bug S5: `rustulation run --format <auto|bdf|inp|json>` allows NASTRAN-95
/// `.inp` files (or non-standard extensions) to be executed directly as NASTRAN BDF.
#[test]
fn bug_s5_rustulation_run_format_override_executes_nastran_inp_file() {
    let dir = temp_dir("cli_run_format");
    let cli = rustulation_cli_bin();

    // Copy a real NASTRAN BDF model to a `.inp` filename (mimicking NASTRAN-95 `.inp` decks).
    let src_bdf = golden_path("solid_cantilever_cord2r_rbe2/model.bdf");
    let nastran_inp = dir.join("nastran95_demo.inp");
    fs::copy(&src_bdf, &nastran_inp).expect("copy golden BDF to .inp");

    // In-process baseline solve for exact `< 1e-12` comparison.
    let (case_ref, _) =
        import_deck_path(&src_bdf, Some(DeckFormat::NastranBdf), &ImportOptions::default())
            .expect("import reference BDF");
    let mut ref_sess = ControlSession::new(case_ref).expect("ref ControlSession");
    let ref_solve = ref_sess.solve_sol101(None, None).expect("ref SOL 101");

    // 1. `--format bdf` on a `.inp` file succeeds and matches in-process solve to `< 1e-12`.
    let run_fmt = Command::new(cli)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .args([
            "run",
            "--format",
            "bdf",
            nastran_inp.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rustulation run --format bdf");
    assert!(
        run_fmt.status.success(),
        "rustulation run --format bdf failed: {}",
        String::from_utf8_lossy(&run_fmt.stderr)
    );
    let json_out: serde_json::Value =
        serde_json::from_slice(&run_fmt.stdout).expect("parse CLI JSON");
    let subcases = json_out["subcases"].as_array().expect("subcases array");
    assert_eq!(subcases.len(), ref_solve.subcases.len());
    for entry in subcases {
        let sc_id = entry["subcase_id"].as_u64().unwrap() as u32;
        let ref_sc = &ref_solve.subcases[&sc_id];
        let u_cli = entry["max_displacement"].as_f64().unwrap();
        let vm_cli = entry["max_von_mises"].as_f64().unwrap();
        let eq_f = entry["equilibrium_force_error"].as_f64().unwrap();
        let eq_m = entry["equilibrium_moment_error"].as_f64().unwrap();
        assert!((u_cli - ref_sc.max_displacement).abs() < 1e-12);
        assert!((vm_cli - ref_sc.max_von_mises).abs() < 1e-12);
        assert!(eq_f < 1e-12, "subcase {sc_id} eq_F={eq_f}");
        assert!(eq_m < 1e-12, "subcase {sc_id} eq_M={eq_m}");
    }

    // 2. Short flag `-f bdf` also works, and `--format auto` works on `.bdf`.
    let run_short = Command::new(cli)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .args(["run", "-f", "bdf", nastran_inp.to_str().unwrap(), "--json"])
        .output()
        .expect("run rustulation run -f bdf");
    assert!(
        run_short.status.success(),
        "rustulation run -f bdf failed: {}",
        String::from_utf8_lossy(&run_short.stderr)
    );

    let run_auto = Command::new(cli)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .args([
            "run",
            "--format",
            "auto",
            src_bdf.to_str().unwrap(),
            "--json",
        ])
        .output()
        .expect("run rustulation run --format auto");
    assert!(
        run_auto.status.success(),
        "rustulation run --format auto failed: {}",
        String::from_utf8_lossy(&run_auto.stderr)
    );

    // 3. Unknown `--format` fails cleanly with a descriptive error.
    let run_bad = Command::new(cli)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .args(["run", "--format", "bogus", nastran_inp.to_str().unwrap()])
        .output()
        .expect("run rustulation run --format bogus");
    assert!(!run_bad.status.success());
    let stderr = String::from_utf8_lossy(&run_bad.stderr);
    assert!(
        stderr.contains("unknown deck format"),
        "expected unknown deck format error, got: {stderr}"
    );

    let _ = fs::remove_dir_all(&dir);
}
