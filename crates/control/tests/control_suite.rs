//! Comprehensive M4 + M6 verification suite for `crates/control`:
//! 1. `SnapshotTree` fork / rollback / deduplicated memory accounting / cache-first eviction /
//!    `DirectoryCheckpointStore` spill-reload / unrecoverable rollback errors
//! 2. `EntityRegistry` (`$ HMNAME` / `$ ANSA_NAME` auto-ingestion + dynamic Unicode aliases) & `ModelCatalog`
//! 3. `ModelMutation` + `preview_mutation` + transactional `apply_mutation` + `diff_snapshots`
//! 4. Full-context `evaluate_target` (every context mismatch rejected, per-property smoothing,
//!    zero-reference handling, Top-K & stiffness direction)
//! 5. Dual-spring §7.2 cache invalidation (hot re-solve == cold start) & RHS-only factorization reuse
//! 6. `batch_evaluate` + `race_parallel` + strict thread budget (`A = min(B, N)`, `max(1, N/A)`) +
//!    cooperative `CancellationToken` + `MemoryProbeSink`
//! 7. M6 `ExecutionTier` (`Eager`/`Traceable`/`Portable`) freeze/replay, non-portable Python callback
//!    rejection with exact node ID & source location, and `rustulation` CLI end-to-end tests.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use control::{
    batch_evaluate, control_error_code, diff_snapshots, evaluate_target, preview_mutation,
    BatchCandidate, BranchSpec, BuiltinModelSpec, ConstraintMethod, ControlSession,
    DeviationDirection, EntityKind, EntityRegistry, EntitySelector, EvaluationContext,
    ExecutionTier, GoldenTarget, LinearSolverChoice, ModelCatalog, ModelMutation,
    PortableExecutor, QuantityTarget, SmoothingMode, SnapshotStorageState, SourceLocation,
    TargetSample, ToleranceSpec, ToleranceTier, TrialStatus, WorkflowExportFormat, WorkflowNode,
    WorkflowNodeKind, WorkflowSpec, WorkflowValidator,
};
use deck::{import_deck_str, DeckFormat, DeckImporter, ImportOptions};
use kernel::data_plane::{FieldBuffer, LocationTag};
use kernel::pass::VersionLayer;
use kernel::session::{Budget, CancellationToken, RetentionPolicy, SnapshotId};
use kernel::telemetry::ErrorCode;
use kits::diagnostics::{LOC_ELEMENT_CENTER, LOC_NODE};
use kits::variational::builtin::generate_quad4_grid;
use kits::variational::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    ExternalIdMap, FrameId, GroupId, IndependentLoadCase, LoadSet, LocalFrame, MaterialId,
    MaterialSpec, MeshIR, NodalLoad, NodeId, PhysicalGroup, PropertyId, PropertySpec, SectionSpec,
    SurfaceTraction,
};
use plugin_io::{DirectoryCheckpointStore, SqliteSessionStore, LOC_NODE_SMOOTHED};
use plugin_materials::ELASTIC_PLUGIN_ID;

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustulation_control_{tag}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Builds the §7.2 exact series dual-spring model (`k1 = 1.0`, `k2 = 2.0`) using two unit-square
/// `Quad4` elements (`E1 = 1.0`, `E2 = 2.0`, `nu = 0.0`, `thickness = 1.0`, `u_y = 0` everywhere,
/// total unit load `F_x = 1.0` split `0.5 + 0.5` on the middle `x = 1` edge).
///
/// Exact analytical displacements:
/// - Left edge fixed (`x = 0`): `u_x(x = 1) = 1.0 / k1 = 1.0`
/// - Right edge fixed (`x = 2`): `u_x(x = 1) = 1.0 / k2 = 0.5`
fn build_dual_spring_quad4_case() -> CaseIR {
    let coords = vec![
        [0.0, 0.0, 0.0], // 0 (ext 101) left-bottom
        [1.0, 0.0, 0.0], // 1 (ext 102) mid-bottom
        [2.0, 0.0, 0.0], // 2 (ext 103) right-bottom
        [0.0, 1.0, 0.0], // 3 (ext 201) left-top
        [1.0, 1.0, 0.0], // 4 (ext 202) mid-top
        [2.0, 1.0, 0.0], // 5 (ext 203) right-top
    ];

    let mut b1 = ElementBlock::new(CellType::Quad4, PropertyId(10));
    b1.push_element(ElemId(0), &[NodeId(0), NodeId(1), NodeId(4), NodeId(3)])
        .unwrap();
    let mut b2 = ElementBlock::new(CellType::Quad4, PropertyId(20));
    b2.push_element(ElemId(1), &[NodeId(1), NodeId(2), NodeId(5), NodeId(4)])
        .unwrap();

    let mut ext = ExternalIdMap::default();
    for (i, &en) in [101i64, 102, 103, 201, 202, 203].iter().enumerate() {
        ext.node_int_to_ext.push(en);
        ext.node_ext_to_int.insert(en, NodeId(i));
    }
    for (i, &ee) in [5001i64, 5002].iter().enumerate() {
        ext.elem_int_to_ext.push(ee);
        ext.elem_ext_to_int.insert(ee, ElemId(i));
    }
    ext.prop_int_to_ext.insert(PropertyId(10), 10);
    ext.prop_ext_to_int.insert(10, PropertyId(10));
    ext.prop_int_to_ext.insert(PropertyId(20), 20);
    ext.prop_ext_to_int.insert(20, PropertyId(20));
    ext.mat_int_to_ext.insert(MaterialId(1), 1);
    ext.mat_ext_to_int.insert(1, MaterialId(1));
    ext.mat_int_to_ext.insert(MaterialId(2), 2);
    ext.mat_ext_to_int.insert(2, MaterialId(2));

    let groups = vec![
        PhysicalGroup {
            id: GroupId(1),
            name: "left".to_string(),
            aliases: vec!["left_end".to_string()],
            nodes: vec![NodeId(0), NodeId(3)],
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(2),
            name: "middle".to_string(),
            aliases: vec![],
            nodes: vec![NodeId(1), NodeId(4)],
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(3),
            name: "right".to_string(),
            aliases: vec!["right_end".to_string()],
            nodes: vec![NodeId(2), NodeId(5)],
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(4),
            name: "all_nodes".to_string(),
            aliases: vec![],
            nodes: (0..6).map(NodeId).collect(),
            elements: vec![],
        },
        PhysicalGroup {
            id: GroupId(5),
            name: "spring_left_region".to_string(),
            aliases: vec![],
            nodes: vec![],
            elements: vec![ElemId(0)],
        },
    ];

    let mesh = MeshIR {
        coords,
        blocks: vec![b1, b2],
        groups,
        frames: BTreeMap::from([(FrameId(0), LocalFrame::global())]),
        node_frames: BTreeMap::new(),
        external_ids: ext,
        units_tag: Some("SI".to_string()),
    };

    let materials = BTreeMap::from([
        (
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "spring_1".to_string(),
                model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
                params: BTreeMap::from([("E".to_string(), 1.0), ("nu".to_string(), 0.0)]),
                aliases: vec!["k1".to_string()],
            },
        ),
        (
            MaterialId(2),
            MaterialSpec {
                id: MaterialId(2),
                name: "spring_2".to_string(),
                model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
                params: BTreeMap::from([("E".to_string(), 2.0), ("nu".to_string(), 0.0)]),
                aliases: vec!["k2".to_string()],
            },
        ),
    ]);

    let properties = BTreeMap::from([
        (
            PropertyId(10),
            PropertySpec {
                id: PropertyId(10),
                name: "left_bar".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        ),
        (
            PropertyId(20),
            PropertySpec {
                id: PropertyId(20),
                name: "right_bar".to_string(),
                material_id: MaterialId(2),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        ),
    ]);

    // ConstraintSet 1: fix left edge in Tx + all nodes in Ty (pure 1D axial response).
    let mut cset_left = ConstraintSet::new(1, "support_bc");
    let mut cid = 1u32;
    for nid in 0..6 {
        cset_left.add_spc(ConstraintId(cid), NodeId(nid), DofKind::Ty, 0.0);
        cid += 1;
    }
    cset_left.add_spc(ConstraintId(cid), NodeId(0), DofKind::Tx, 0.0);
    cid += 1;
    cset_left.add_spc(ConstraintId(cid), NodeId(3), DofKind::Tx, 0.0);

    // LoadSet 1: unit force (+1.0) at middle x=1 split evenly across the 2 middle nodes.
    let lset1 = LoadSet {
        id: 1,
        name: "mid_unit_force".to_string(),
        nodal_loads: vec![
            NodalLoad {
                node: NodeId(1),
                dof: DofKind::Tx,
                value: 0.5,
            },
            NodalLoad {
                node: NodeId(4),
                dof: DofKind::Tx,
                value: 0.5,
            },
        ],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    // LoadSet 2: 3x unit force (+3.0) at middle x=1 sharing the exact same SPCs as Subcase 1!
    let lset2 = LoadSet {
        id: 2,
        name: "mid_triple_force".to_string(),
        nodal_loads: vec![
            NodalLoad {
                node: NodeId(1),
                dof: DofKind::Tx,
                value: 1.5,
            },
            NodalLoad {
                node: NodeId(4),
                dof: DofKind::Tx,
                value: 1.5,
            },
        ],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    let case = CaseIR {
        name: "dual_spring_quad4".to_string(),
        mesh: std::sync::Arc::new(mesh),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, lset1), (2, lset2)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset_left)]),
        analysis: AnalysisSequence::IndependentCases(vec![
            IndependentLoadCase {
                id: 1,
                name: "SC1_UNIT".to_string(),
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
            },
            IndependentLoadCase {
                id: 2,
                name: "SC2_TRIPLE".to_string(),
                load_set_id: Some(2),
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
            },
        ]),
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
    case.validate().unwrap();
    case
}

/// Builds a 2x2 uniaxial tension Quad4 case with units `"MPa-mm-N"`.
fn build_uniaxial_case(e: f64, nu: f64, traction: f64) -> CaseIR {
    let mut mesh = generate_quad4_grid(2.0, 2.0, 2, 2, PropertyId(1)).unwrap();
    mesh.units_tag = Some("MPa-mm-N".to_string());

    let mut cset = ConstraintSet::new(1, "left_fixed");
    let mut cid = 1u32;
    for &nid in &mesh.group_by_name("left").unwrap().nodes {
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
        name: "uniaxial_plate".to_string(),
        mesh: std::sync::Arc::new(mesh),
        materials: BTreeMap::from([
            (
                MaterialId(1),
                MaterialSpec {
                    id: MaterialId(1),
                    name: "steel".to_string(),
                    model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
                    params: BTreeMap::from([("E".to_string(), e), ("nu".to_string(), nu)]),
                    aliases: vec!["base_steel".to_string()],
                },
            ),
            (
                MaterialId(2),
                MaterialSpec {
                    id: MaterialId(2),
                    name: "aluminum".to_string(),
                    model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
                    params: BTreeMap::from([("E".to_string(), e * 0.5), ("nu".to_string(), nu)]),
                    aliases: vec!["soft_al".to_string()],
                },
            ),
        ]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "plate_prop".to_string(),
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
    case.validate().unwrap();
    case
}

// ============================================================================
// 1. SnapshotTree fork / rollback / deduplicated memory / eviction / spill-reload
// ============================================================================

#[test]
fn snapshot_tree_dedup_memory_fork_eviction_and_spill_reload() {
    let dir = temp_dir("spill_store");
    let store = DirectoryCheckpointStore::new(&dir).unwrap();

    let case = build_uniaxial_case(210_000.0, 0.3, 100.0);
    let mut session = ControlSession::new(case)
        .unwrap()
        .with_checkpoint_store(store);

    let root_id = session.current_snapshot_id();
    // Attach a 32 KiB FieldBuffer to root.
    let big_buf = FieldBuffer::new_f64(
        "probe_vec",
        vec![4096],
        LocationTag::new(LOC_NODE),
        Some("mm".to_string()),
        (0..4096).map(|i| (i as f64) * 0.25).collect(),
    )
    .unwrap();
    session
        .tree_mut()
        .attach_buffers(root_id, vec![big_buf.clone()])
        .unwrap();

    let mem_root = session.memory_usage();
    assert_eq!(mem_root.unique_buffer_arcs, 1);
    assert_eq!(mem_root.snapshot_buffer_bytes, 4096 * 8);

    // Forking shares the exact same Arc<[f64]> -> deduplicated accounting MUST count it ONCE!
    let fork_a = session.fork(root_id, "branch_a", "fork A").unwrap();
    let mem_after_fork = session.memory_usage();
    assert_eq!(mem_after_fork.unique_buffer_arcs, 1);
    assert_eq!(
        mem_after_fork.snapshot_buffer_bytes,
        mem_root.snapshot_buffer_bytes
    );

    // CoW update on fork_a allocates a distinct Arc -> counted separately!
    let cow_buf = big_buf
        .cow_update_f64(|s| {
            s[0] = 999.5;
        })
        .unwrap();
    session
        .tree_mut()
        .attach_buffers(fork_a, vec![cow_buf.clone()])
        .unwrap();
    let mem_after_cow = session.memory_usage();
    assert_eq!(mem_after_cow.unique_buffer_arcs, 2);
    assert_eq!(mem_after_cow.snapshot_buffer_bytes, 4096 * 8 * 2);

    // Two sibling mutations forked from root_id MUST receive distinct child VersionChain IDs
    // with parent == Some(root_ver)!
    let root_ver = session.tree().get(root_id).unwrap().versions;
    let (mut_a, _) = session
        .apply_mutation_on(
            root_id,
            Some("branch_a".to_string()),
            ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name("steel"),
                param: "E".to_string(),
                value: 180_000.0,
            },
            "branch A stiffness",
        )
        .unwrap();
    let (mut_b, _) = session
        .apply_mutation_on(
            root_id,
            Some("branch_b".to_string()),
            ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name("steel"),
                param: "E".to_string(),
                value: 240_000.0,
            },
            "branch B stiffness",
        )
        .unwrap();
    let ver_a = session.tree().get(mut_a).unwrap().versions;
    let ver_b = session.tree().get(mut_b).unwrap().versions;
    assert_ne!(ver_a.numeric.id, ver_b.numeric.id);
    assert_ne!(ver_a.numeric.id, root_ver.numeric.id);
    assert_eq!(ver_a.numeric.parent, Some(root_ver.numeric.id));
    assert_eq!(ver_b.numeric.parent, Some(root_ver.numeric.id));
    assert_eq!(ver_a.pattern, root_ver.pattern);

    // Solve on mut_b to populate rebuildable SolverCache, then enforce a tight memory budget:
    // 1) Rebuildable SolverCache MUST be evicted FIRST;
    // 2) Unpinned older snapshots (fork_a, mut_a) spill to disk via DirectoryCheckpointStore;
    // 3) Pinned root_id and current mut_b remain Resident!
    let _ = session.solve_sol101(Some(&[1]), None).unwrap();
    assert!(session.solver_cache().estimated_bytes() > 0);

    // Attach large unique buffer to mut_a so spilling mut_a + fork_a drops memory below budget.
    let mut_a_buf = FieldBuffer::new_f64(
        "mut_a_payload",
        vec![4096],
        LocationTag::new(LOC_NODE),
        Some("mm".to_string()),
        (0..4096).map(|i| (i as f64) * 1.5).collect(),
    )
    .unwrap();
    session
        .tree_mut()
        .attach_buffers(mut_a, vec![mut_a_buf.clone()])
        .unwrap();

    // Limit allows pinned root + active mut_b, forcing cache eviction + spill of fork_a and mut_a.
    let limit = mem_root.snapshot_case_bytes + mem_root.snapshot_buffer_bytes + 32_768;
    session.set_memory_limit_bytes_override(Some(limit));
    let gov = session.enforce_memory_budget().unwrap();
    assert_eq!(gov.rebuildable_cache_bytes, 0, "SolverCache must evict first");
    assert!(session.solver_cache().stats().evictions > 0);
    assert_eq!(
        session.tree().get(root_id).unwrap().state,
        SnapshotStorageState::Resident,
        "Pinned root must never be evicted"
    );
    assert!(matches!(
        session.tree().get(fork_a).unwrap().state,
        SnapshotStorageState::SpilledToDisk { .. }
    ));
    assert!(matches!(
        session.tree().get(mut_a).unwrap().state,
        SnapshotStorageState::SpilledToDisk { .. }
    ));

    // Rollback to spilled mut_a MUST reload losslessly from DirectoryCheckpointStore!
    session.set_memory_limit_bytes_override(None);
    session.rollback(mut_a).unwrap();
    assert_eq!(session.current_snapshot_id(), mut_a);
    assert_eq!(
        session.tree().get(mut_a).unwrap().state,
        SnapshotStorageState::Resident
    );
    let reloaded_e = session.current_case().unwrap().materials[&MaterialId(1)].params["E"];
    assert_eq!(reloaded_e, 180_000.0);
    assert_eq!(
        session.tree().get(mut_a).unwrap().field_buffers[0]
            .as_f64_slice()
            .unwrap(),
        mut_a_buf.as_f64_slice().unwrap()
    );

    // Corrupt/delete spilled checkpoint for fork_a on disk -> rollback MUST return explicit
    // DiagnosticError and NEVER silently fall back to another snapshot!
    let snap_dir = session
        .tree()
        .checkpoint_store()
        .unwrap()
        .snapshot_dir(fork_a);
    fs::remove_dir_all(&snap_dir).unwrap();
    let err = session.rollback(fork_a).unwrap_err();
    assert_eq!(err.code.as_str(), "CHECKPOINT_NOT_FOUND");
    assert_eq!(
        session.current_snapshot_id(),
        mut_a,
        "Failed rollback must not silently switch snapshots"
    );

    // Without a checkpoint store, KeepLast(1) evicts older unpinned snapshots -> rollback returns SNAPSHOT_EVICTED!
    let mut mem_only = ControlSession::new(build_uniaxial_case(210_000.0, 0.3, 100.0))
        .unwrap()
        .with_retention(RetentionPolicy::KeepLast(1));
    let (s2, _) = mem_only
        .apply_mutation(
            ModelMutation::ScaleLoad {
                target: EntitySelector::name("right_traction"),
                factor: 2.0,
            },
            "s2",
        )
        .unwrap();
    let (_s3, _) = mem_only
        .apply_mutation(
            ModelMutation::ScaleLoad {
                target: EntitySelector::name("right_traction"),
                factor: 1.5,
            },
            "s3",
        )
        .unwrap();
    let (s4, _) = mem_only
        .apply_mutation(
            ModelMutation::ScaleLoad {
                target: EntitySelector::name("right_traction"),
                factor: 1.2,
            },
            "s4",
        )
        .unwrap();
    assert_eq!(
        mem_only.tree().get(s2).unwrap().state,
        SnapshotStorageState::Evicted
    );
    let evict_err = mem_only.rollback(s2).unwrap_err();
    assert_eq!(evict_err.code.as_str(), control_error_code::SNAPSHOT_EVICTED);
    assert_eq!(mem_only.current_snapshot_id(), s4);

    // Missing snapshot ID -> SNAPSHOT_NOT_FOUND.
    assert_eq!(
        mem_only.rollback(SnapshotId(9999)).unwrap_err().code.as_str(),
        control_error_code::SNAPSHOT_NOT_FOUND
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. EntityRegistry ($ HMNAME / $ ANSA_NAME + aliases) & ModelCatalog
// ============================================================================

#[test]
fn entity_registry_ingests_hmname_ansa_and_builds_compact_model_catalog() {
    let bdf = r#"
SOL 101
CEND
TITLE = Bracket Control Test
SUBCASE 1
  LABEL = TipLoad
  SPC = 10
  LOAD = 20
BEGIN BULK
$HMNAME COMP 1 "BracketPlate"
$ANSA_NAME;1;MAT1;Ti6Al4V;
$HMNAME LOADCOL 20 "TipForce"
$HMNAME SPC 10 "WallClamp"
GRID,1,,0.0,0.0,0.0
GRID,2,,2.0,0.0,0.0
GRID,3,,2.0,1.0,0.0
GRID,4,,0.0,1.0,0.0
CQUAD4,101,1,1,2,3,4
PSHELL,1,1,0.5
MAT1,1,110000.0,,0.34
SPC1,10,12,1,4
FORCE,20,2,,50.0,1.0,0.0,0.0
FORCE,20,3,,50.0,1.0,0.0,0.0
ENDDATA
"#;

    let (case, _report) =
        import_deck_str(DeckFormat::NastranBdf, bdf, &ImportOptions::default()).unwrap();
    let mut reg = EntityRegistry::from_case(&case);

    // Auto-ingested $ HMNAME / $ ANSA_NAME names and source tags!
    let mat = reg
        .resolve(EntityKind::Material, &EntitySelector::name("Ti6Al4V"))
        .unwrap();
    assert_eq!(mat.external_id, Some(1));
    assert!(mat.tags.contains("source:ansa_name"));

    let prop = reg
        .resolve(EntityKind::Property, &EntitySelector::name("BracketPlate"))
        .unwrap();
    assert_eq!(prop.external_id, Some(1));
    assert!(prop.tags.contains("source:hmname"));

    let load = reg
        .resolve(EntityKind::LoadSet, &EntitySelector::name("TipForce"))
        .unwrap();
    assert_eq!(load.internal_id, 20);

    // Dynamic business alias registration (e.g. "边界条件A")!
    reg.register_alias(
        EntityKind::ConstraintSet,
        &EntitySelector::name("WallClamp"),
        "边界条件A",
    )
    .unwrap();
    let bc = reg
        .resolve(EntityKind::ConstraintSet, &EntitySelector::name("边界条件A"))
        .unwrap();
    assert_eq!(bc.internal_id, 10);

    // Missing entity produces ENTITY_NOT_FOUND with available list.
    let err = reg
        .resolve(EntityKind::Material, &EntitySelector::name("Unobtanium"))
        .unwrap_err();
    assert_eq!(err.code.as_str(), control_error_code::ENTITY_NOT_FOUND);

    // Compact ModelCatalog summary!
    let catalog = ModelCatalog::from_case(&case, &reg);
    assert_eq!(catalog.num_nodes, 4);
    assert_eq!(catalog.num_elements, 1);
    let bb = catalog.global_bbox.unwrap();
    assert_eq!(bb.min, [0.0, 0.0, 0.0]);
    assert_eq!(bb.max, [2.0, 1.0, 0.0]);
    assert_eq!(catalog.loads.len(), 1);
    assert!((catalog.loads[0].resultant_force[0] - 100.0).abs() < 1e-12);
    assert_eq!(catalog.loads[0].resultant_direction, Some([1.0, 0.0, 0.0]));
    assert!(catalog.boundary_conditions[0]
        .aliases
        .contains(&"边界条件A".to_string()));

    let json = catalog.to_compact_json().unwrap();
    let parsed: ModelCatalog = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, catalog);
}

// ============================================================================
// 3. ModelMutation + preview_mutation + apply_mutation + diff_snapshots
// ============================================================================

#[test]
fn model_mutation_preview_transactional_apply_and_diff_snapshots() {
    let case = build_uniaxial_case(200_000.0, 0.3, 100.0);
    let mut session = ControlSession::new(case).unwrap();
    session
        .register_alias(
            EntityKind::ConstraintSet,
            &EntitySelector::name("left_fixed"),
            "边界条件A",
        )
        .unwrap();

    let snap_base = session.current_snapshot_id();
    let res_base = session.solve_sol101(Some(&[1]), None).unwrap();
    let u_base = res_base.subcases[&1].max_displacement;

    // 1. Preview invalid material param (nu = 0.5) -> valid == false, transactional apply rejects!
    let bad_mat = ModelMutation::UpdateMaterialParam {
        target: EntitySelector::name("steel"),
        param: "nu".to_string(),
        value: 0.5,
    };
    let bad_prev = preview_mutation(&session, &bad_mat).unwrap();
    assert!(!bad_prev.valid);
    assert!(!bad_prev.warnings.is_empty());
    assert!(session.apply_mutation(bad_mat, "bad nu").is_err());
    assert_eq!(
        session.current_snapshot_id(),
        snap_base,
        "Rejected mutation must not commit a snapshot"
    );

    // 2. Preview removing BCs -> warns UNDER_CONSTRAINED and invalidates DofLayout/Pattern!
    let rem_bc = ModelMutation::RemoveBc {
        target: EntitySelector::name("边界条件A"),
        node_group: Some(EntitySelector::name("left")),
        dofs: Some(vec![DofKind::Tx]),
    };
    let rem_prev = preview_mutation(&session, &rem_bc).unwrap();
    assert_eq!(rem_prev.earliest_invalidated_layer, VersionLayer::DofLayout);
    assert!(rem_prev.invalidates_sparsity_pattern);
    assert!(rem_prev
        .warnings
        .iter()
        .any(|w| w.code == control_error_code::UNDER_CONSTRAINED));

    // 3. Preview ScaleLoad -> RhsOnly (does NOT invalidate sparsity pattern!), apply & solve!
    let scale_mut = ModelMutation::ScaleLoad {
        target: EntitySelector::name("right_traction"),
        factor: 2.0,
    };
    let scale_prev = preview_mutation(&session, &scale_mut).unwrap();
    assert!(scale_prev.valid);
    assert_eq!(scale_prev.earliest_invalidated_layer, VersionLayer::RhsOnly);
    assert!(!scale_prev.invalidates_sparsity_pattern);

    let (_snap_2x, _) = session.apply_mutation(scale_mut, "double load").unwrap();
    let res_2x = session.solve_sol101(Some(&[1]), None).unwrap();
    assert!(res_2x.subcases[&1].factorization_reused);
    assert!((res_2x.subcases[&1].max_displacement - 2.0 * u_base).abs() < 1e-12);

    // 4. SwapRegionMaterial to aluminum (half E -> another 2x displacement = 4x base)!
    let swap_mut = ModelMutation::SwapRegionMaterial {
        region_or_property: EntitySelector::name("plate_prop"),
        new_material: EntitySelector::name("soft_al"),
    };
    let swap_prev = preview_mutation(&session, &swap_mut).unwrap();
    assert_eq!(swap_prev.earliest_invalidated_layer, VersionLayer::Numeric);
    assert!(!swap_prev.invalidates_sparsity_pattern);
    let (snap_al, _) = session.apply_mutation(swap_mut, "swap to aluminum").unwrap();
    let res_al = session.solve_sol101(Some(&[1]), None).unwrap();
    assert!(res_al.subcases[&1].symbolic_reused);
    assert!(!res_al.subcases[&1].factorization_reused);
    assert!((res_al.subcases[&1].max_displacement - 4.0 * u_base).abs() < 1e-12);

    // 5. diff_snapshots between snap_base and snap_al!
    let diff = diff_snapshots(&session, snap_base, snap_al, 1).unwrap();
    assert!((diff.delta_max_displacement - 3.0 * u_base).abs() < 1e-12);
    assert!((diff.delta_max_von_mises - res_base.subcases[&1].max_von_mises).abs() < 1e-9);
    assert!(diff.field_l2_deltas["displacement"] > 0.0);

    // 6. SetSubcaseConstraintMethod(Lagrange) + SetSubcaseSolver(FaerLu) solves identically!
    let lag_prev = preview_mutation(
        &session,
        &ModelMutation::SetSubcaseConstraintMethod {
            subcase: EntitySelector::name("LC1"),
            method: ConstraintMethod::Lagrange,
        },
    )
    .unwrap();
    assert!(lag_prev
        .warnings
        .iter()
        .any(|w| w.code == "CAPABILITY_MISMATCH"));

    let _ = session
        .apply_mutation(
            ModelMutation::SetSubcaseConstraintMethod {
                subcase: EntitySelector::name("LC1"),
                method: ConstraintMethod::Lagrange,
            },
            "lagrange",
        )
        .unwrap();
    let _ = session
        .apply_mutation(
            ModelMutation::SetSubcaseSolver {
                subcase: EntitySelector::name("LC1"),
                solver: LinearSolverChoice::FaerLu,
            },
            "faer_lu",
        )
        .unwrap();
    let res_lag = session.solve_sol101(Some(&[1]), None).unwrap();
    assert!((res_lag.subcases[&1].max_displacement - 4.0 * u_base).abs() < 1e-11);
}

// ============================================================================
// 4. Full-context evaluate_target: mismatch rejection, per-property, zero-ref
// ============================================================================

#[test]
fn evaluate_target_enforces_full_context_per_property_and_zero_ref_rules() {
    let case = build_dual_spring_quad4_case();
    let mut session = ControlSession::new(case).unwrap();
    let run = session.solve_sol101(Some(&[1]), None).unwrap();
    let sc1 = &run.subcases[&1];

    // Exact displacement target aligned via non-contiguous ExternalIdMap (101, 102, 103, 202).
    let base_ctx = EvaluationContext {
        units_tag: "SI".to_string(),
        coord_frame: "Global".to_string(),
        subcase_id: 1,
        step_id: 0,
        location: LocationTag::new(LOC_NODE),
        component_order: vec!["Tx".to_string(), "Ty".to_string()],
        smoothing_mode: SmoothingMode::Raw,
        property_group: None,
    };
    let good_target = GoldenTarget {
        name: "dual_spring_sc1".to_string(),
        quantities: vec![QuantityTarget {
            quantity_name: "displacement".to_string(),
            context: base_ctx.clone(),
            tolerance: ToleranceSpec {
                abs_tol: 1e-11,
                rel_tol: 1e-11,
                ref_floor: 1e-9,
                tier: Some(ToleranceTier::L1),
            },
            samples: vec![
                TargetSample {
                    external_id: 101,
                    gp_index: None,
                    values: vec![0.0, 0.0],
                },
                TargetSample {
                    external_id: 102,
                    gp_index: None,
                    values: vec![1.0, 0.0],
                },
                TargetSample {
                    external_id: 103,
                    gp_index: None,
                    values: vec![1.0, 0.0],
                },
                TargetSample {
                    external_id: 202,
                    gp_index: None,
                    values: vec![1.0, 0.0],
                },
            ],
            top_k: 3,
        }],
    };
    let rep = evaluate_target(sc1, &good_target).unwrap();
    assert!(rep.passed);
    assert!(rep.quantities[0].rmse < 1e-12);
    assert!(rep.quantities[0].max_rel_err.unwrap() < 1e-12);
    assert_eq!(rep.quantities[0].zero_ref_count, 5); // 0.0 entries counted separately!

    // Reject EVERY single context mismatch field individually!
    let mismatch_cases: Vec<(&str, EvaluationContext)> = vec![
        ("units_tag", EvaluationContext { units_tag: "mm-N-MPa".into(), ..base_ctx.clone() }),
        ("coord_frame", EvaluationContext { coord_frame: "CORD2R_50".into(), ..base_ctx.clone() }),
        ("subcase_id", EvaluationContext { subcase_id: 2, ..base_ctx.clone() }),
        ("step_id", EvaluationContext { step_id: 1, ..base_ctx.clone() }),
        ("location", EvaluationContext { location: LocationTag::new(LOC_ELEMENT_CENTER), ..base_ctx.clone() }),
        ("component_order", EvaluationContext { component_order: vec!["Ty".into(), "Tx".into()], ..base_ctx.clone() }),
        ("smoothing_mode", EvaluationContext { smoothing_mode: SmoothingMode::GlobalAverage, ..base_ctx.clone() }),
        ("property_group", EvaluationContext { property_group: Some(10), ..base_ctx.clone() }),
    ];
    for (field_name, bad_ctx) in mismatch_cases {
        let mut t = good_target.clone();
        t.quantities[0].context = bad_ctx;
        let err = evaluate_target(sc1, &t).unwrap_err();
        assert_eq!(
            err.code.as_str(),
            control_error_code::EVALUATION_CONTEXT_MISMATCH,
            "Mismatch on {field_name} MUST refuse to score"
        );
        assert!(
            err.context["mismatches"].get(field_name).is_some(),
            "Expected mismatch key '{field_name}' in diagnostic context: {:?}",
            err.context
        );
    }

    // Per-property-group smoothed stress evaluation:
    // Left element (prop 10) carries stress sigma_xx = 1.0, right element (prop 20) carries sigma_xx = 0.0.
    // Shared interface node 102 MUST preserve 1.0 on prop 10 and 0.0 on prop 20!
    let sm_prop10 = GoldenTarget {
        name: "prop10_smoothed_stress".to_string(),
        quantities: vec![QuantityTarget {
            quantity_name: "stress".to_string(),
            context: EvaluationContext {
                units_tag: "SI".into(),
                coord_frame: "Global".into(),
                subcase_id: 1,
                step_id: 0,
                location: LocationTag::new(LOC_NODE_SMOOTHED),
                component_order: vec!["xx", "yy", "zz", "xy", "yz", "zx"]
                    .into_iter()
                    .map(String::from)
                    .collect(),
                smoothing_mode: SmoothingMode::PerPropertyGroup,
                property_group: Some(10),
            },
            tolerance: ToleranceSpec {
                abs_tol: 1e-10,
                rel_tol: 1e-10,
                ref_floor: 1e-8,
                tier: Some(ToleranceTier::L1),
            },
            samples: vec![TargetSample {
                external_id: 102,
                gp_index: None,
                values: vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            }],
            top_k: 2,
        }],
    };
    assert!(evaluate_target(sc1, &sm_prop10).unwrap().passed);

    // Missing property_group on PerPropertyGroup smoothing MUST be rejected!
    let mut missing_pg = sm_prop10.clone();
    missing_pg.quantities[0].context.property_group = None;
    assert_eq!(
        evaluate_target(sc1, &missing_pg).unwrap_err().code.as_str(),
        control_error_code::EVALUATION_CONTEXT_MISMATCH
    );

    // Zero-reference-only target: MaxRelErr MUST be None (N/A) and scored strictly via abs_tol!
    let zero_only = GoldenTarget {
        name: "zero_ref_only".to_string(),
        quantities: vec![QuantityTarget {
            quantity_name: "displacement".to_string(),
            context: base_ctx.clone(),
            tolerance: ToleranceSpec {
                abs_tol: 1e-10,
                rel_tol: 1e-4,
                ref_floor: 1e-6,
                tier: Some(ToleranceTier::L1),
            },
            samples: vec![TargetSample {
                external_id: 101,
                gp_index: None,
                values: vec![0.0, 0.0],
            }],
            top_k: 2,
        }],
    };
    let zrep = evaluate_target(sc1, &zero_only).unwrap();
    assert!(zrep.passed);
    assert_eq!(zrep.quantities[0].max_rel_err, None);
    assert_eq!(zrep.quantities[0].zero_ref_count, 2);
    assert!(zrep.quantities[0].zero_ref_max_abs_err.unwrap() < 1e-12);

    // Stiffness direction check: compare stiffer model (E1 = 2.0 => u_mid = 0.5) against ref u_mid = 1.0 => TooStiff!
    session
        .apply_mutation(
            ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name("spring_1"),
                param: "E".into(),
                value: 2.0,
            },
            "stiffer k1",
        )
        .unwrap();
    let stiff_run = session.solve_sol101(Some(&[1]), None).unwrap();
    let stiff_eval = evaluate_target(&stiff_run.subcases[&1], &good_target).unwrap();
    assert!(!stiff_eval.passed);
    assert_eq!(
        stiff_eval.quantities[0].overall_direction,
        DeviationDirection::TooStiff
    );
    assert_eq!(
        stiff_eval.quantities[0].top_k_deviations[0].direction,
        DeviationDirection::TooStiff
    );
}

// ============================================================================
// 5. Dual-spring §7.2 cache invalidation (hot re-solve == cold start) & RHS reuse
// ============================================================================

#[test]
fn dual_spring_rhs_factorization_reuse_and_bc_change_matches_cold_start() {
    let base_case = build_dual_spring_quad4_case();
    let mut session = ControlSession::new(base_case.clone()).unwrap();
    let base_snap = session.current_snapshot_id();

    // Multi-subcase solve on base: SC1 (F=1) and SC2 (F=3) share identical SPCs & NumericVersion!
    let run_base = session.solve_sol101(None, None).unwrap();
    let sc1 = &run_base.subcases[&1];
    let sc2 = &run_base.subcases[&2];

    let mid_dof = sc1.dof_layout.node_dof(NodeId(1), DofKind::Tx).unwrap();
    assert!((sc1.u_full[mid_dof] - 1.0).abs() < 1e-12);
    assert!((sc2.u_full[mid_dof] - 3.0).abs() < 1e-12);
    assert!(!sc1.factorization_reused);
    assert!(
        sc2.factorization_reused,
        "SC2 sharing identical SPC + NumericVersion MUST reuse SC1 factorization!"
    );
    assert_eq!(session.solver_cache().stats().numeric_hits, 1);

    // RHS-only mutation (ScaleLoad by 5.0 on SC1) -> MUST ALSO reuse factorization!
    let (_snap_5x, prev_5x) = session
        .apply_mutation(
            ModelMutation::ScaleLoad {
                target: EntitySelector::name("mid_unit_force"),
                factor: 5.0,
            },
            "5x load",
        )
        .unwrap();
    assert_eq!(prev_5x.earliest_invalidated_layer, VersionLayer::RhsOnly);
    let run_5x = session.solve_sol101(Some(&[1]), None).unwrap();
    assert!(run_5x.subcases[&1].factorization_reused);
    assert!((run_5x.subcases[&1].u_full[mid_dof] - 5.0).abs() < 1e-12);
    assert_eq!(session.solver_cache().stats().numeric_hits, 2);

    // Hot BC change from base_snap: move fixed Tx support from `left` to `right` (keeping Ty=0 on all nodes).
    session.rollback(base_snap).unwrap();
    let (_snap_bc_clear, _) = session
        .apply_mutation(
            ModelMutation::UpdateBc {
                target: EntitySelector::name("support_bc"),
                node_group: Some(EntitySelector::name("all_nodes")),
                external_node_ids: None,
                dofs: vec![DofKind::Ty],
                value: 0.0,
                replace_existing: true,
            },
            "reset Ty=0 on all nodes",
        )
        .unwrap();
    let (snap_right_fixed, prev_bc) = session
        .apply_mutation(
            ModelMutation::UpdateBc {
                target: EntitySelector::name("support_bc"),
                node_group: Some(EntitySelector::name("right")),
                external_node_ids: None,
                dofs: vec![DofKind::Tx],
                value: 0.0,
                replace_existing: false,
            },
            "fix right edge instead of left",
        )
        .unwrap();
    assert_eq!(prev_bc.earliest_invalidated_layer, VersionLayer::DofLayout);
    assert!(prev_bc.invalidates_sparsity_pattern);

    let hot_right = session.solve_sol101(Some(&[1]), None).unwrap();
    let sc_hot = &hot_right.subcases[&1];
    assert!(
        !sc_hot.factorization_reused,
        "BC change MUST invalidate cached factorization!"
    );
    assert!(
        (sc_hot.u_full[mid_dof] - 0.5).abs() < 1e-12,
        "Right-fixed dual spring u_mid expected 0.5, got {}",
        sc_hot.u_full[mid_dof]
    );

    // Compare hot re-solve against a brand-new cold-start ControlSession on the exact same CaseIR!
    let cold_case = session.tree().get(snap_right_fixed).unwrap().case.as_deref().unwrap().clone();
    let mut cold_session = ControlSession::new(cold_case).unwrap();
    let cold_right = cold_session.solve_sol101(Some(&[1]), None).unwrap();
    let sc_cold = &cold_right.subcases[&1];
    for (a, b) in sc_hot.u_full.iter().zip(sc_cold.u_full.iter()) {
        assert!((a - b).abs() < 1e-13, "Hot re-solve {a} != cold start {b}");
    }

    // Verify diff_snapshots detects displacement extrema migration when swapping left vs right support!
    let diff = diff_snapshots(&session, base_snap, snap_right_fixed, 1).unwrap();
    assert!((diff.max_displacement_a - 1.0).abs() < 1e-12);
    assert!((diff.max_displacement_b - 0.5).abs() < 1e-12);
    assert!((diff.delta_max_displacement - (-0.5)).abs() < 1e-12);
    assert!(
        diff.displacement_extrema_migrated,
        "Swapping fixed end from left to right should migrate peak displacement node ({:?} -> {:?})",
        diff.max_displacement_node_a,
        diff.max_displacement_node_b
    );

    // Non-zero prescribed displacement update on the EXACT same constrained DOFs invalidates
    // RhsOnly, reuses factorization, and matches an independent cold start!
    session.rollback(base_snap).unwrap();
    let (snap_nz, prev_nz) = session
        .apply_mutation(
            ModelMutation::UpdateBc {
                target: EntitySelector::name("support_bc"),
                node_group: Some(EntitySelector::name("left")),
                external_node_ids: None,
                dofs: vec![DofKind::Tx],
                value: 0.25,
                replace_existing: false,
            },
            "prescribe u_x = 0.25 on left edge",
        )
        .unwrap();
    assert_eq!(prev_nz.earliest_invalidated_layer, VersionLayer::RhsOnly);
    let hot_nz = session.solve_sol101(Some(&[1]), None).unwrap();
    assert!(hot_nz.subcases[&1].factorization_reused);
    assert!((hot_nz.subcases[&1].u_full[mid_dof] - 1.25).abs() < 1e-12);

    let cold_nz_case = session.tree().get(snap_nz).unwrap().case.as_deref().unwrap().clone();
    let mut cold_nz_sess = ControlSession::new(cold_nz_case).unwrap();
    let cold_nz = cold_nz_sess.solve_sol101(Some(&[1]), None).unwrap();
    for (a, b) in hot_nz.subcases[&1]
        .u_full
        .iter()
        .zip(cold_nz.subcases[&1].u_full.iter())
    {
        assert!((a - b).abs() < 1e-13);
    }

    // Independent multi-subcase CaseIR where SC1 fixes left and SC3 fixes right MUST NOT
    // reuse SC1's factorization for SC3!
    let mut multi_bc_case = base_case;
    let mut cset_right = ConstraintSet::new(2, "support_right");
    let mut cid = 1u32;
    for nid in 0..6 {
        cset_right.add_spc(ConstraintId(cid), NodeId(nid), DofKind::Ty, 0.0);
        cid += 1;
    }
    cset_right.add_spc(ConstraintId(cid), NodeId(2), DofKind::Tx, 0.0);
    cid += 1;
    cset_right.add_spc(ConstraintId(cid), NodeId(5), DofKind::Tx, 0.0);
    multi_bc_case.constraint_sets.insert(2, cset_right);
    if let AnalysisSequence::IndependentCases(ref mut lcs) = multi_bc_case.analysis {
        lcs.push(IndependentLoadCase {
            id: 3,
            name: "SC3_RIGHT_FIXED".to_string(),
            load_set_id: Some(1),
            constraint_set_id: Some(2),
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
        });
    }
    let mut multi_sess = ControlSession::new(multi_bc_case).unwrap();
    let multi_res = multi_sess.solve_sol101(None, None).unwrap();
    assert!((multi_res.subcases[&1].u_full[mid_dof] - 1.0).abs() < 1e-12);
    assert!((multi_res.subcases[&2].u_full[mid_dof] - 3.0).abs() < 1e-12);
    assert!((multi_res.subcases[&3].u_full[mid_dof] - 0.5).abs() < 1e-12);
    assert!(multi_res.subcases[&2].factorization_reused);
    assert!(
        !multi_res.subcases[&3].factorization_reused,
        "SC3 with different ConstraintSet MUST NOT reuse SC1 factorization"
    );
}

// ============================================================================
// 6. batch_evaluate + race_parallel + thread budget + cancellation
// ============================================================================

#[test]
fn batch_evaluate_obeys_thread_budget_reuses_cache_and_honors_cancellation() {
    let base_case = build_dual_spring_quad4_case();
    let mut session = ControlSession::new(base_case).unwrap();
    let base_snap = session.current_snapshot_id();
    // Warm up base symbolic + numeric cache once.
    let _ = session.solve_sol101(Some(&[1]), None).unwrap();

    // Submit 12 candidates with max_threads = 4 => A = min(12, 4) = 4, threads_per_branch = 1, queued = 8.
    let candidates: Vec<BatchCandidate> = (1..=12)
        .map(|k| BatchCandidate {
            label: format!("E1_{k}"),
            mutations: vec![ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name("spring_1"),
                param: "E".into(),
                value: k as f64,
            }],
        })
        .collect();

    let budget = Budget {
        max_threads: 4,
        ..Default::default()
    };
    let cancel = CancellationToken::new();
    let table = batch_evaluate(&mut session, base_snap, candidates, None, &budget, &cancel).unwrap();

    assert_eq!(table.thread_plan.active_branches, 4);
    assert_eq!(table.thread_plan.threads_per_branch, 1);
    assert_eq!(table.thread_plan.queued_branches, 8);
    assert!(table.max_observed_concurrent <= 4);
    assert_eq!(table.succeeded_count(), 12);
    assert_eq!(table.rows.len(), 12);
    // In-memory MemoryProbeSink captured fields for all 12 candidates with zero disk I/O!
    assert!(!table.probe.is_empty());

    // Exact physics check: for k1 = k (1..=12), u_mid = 1.0 / k!
    for (idx, row) in table.rows.iter().enumerate() {
        let k = (idx + 1) as f64;
        let expected_u = 1.0 / k;
        assert!(
            (row.max_displacement.unwrap() - expected_u).abs() < 1e-12,
            "Candidate {} expected u={}, got {:?}",
            row.label,
            expected_u,
            row.max_displacement
        );
        // Every candidate reused the warmed symbolic factorization!
        assert!(row.symbolic_reused, "Candidate {} should reuse symbolic analysis", row.label);
        assert!(!row.factorization_reused);
        // Each candidate received its own distinct child VersionChain & SnapshotId!
        assert!(row.snapshot_id.is_some());
    }

    // Verify 8 threads across 3 branches => active_branches = 3, threads_per_branch = 2!
    let race_branches = vec![
        BranchSpec {
            branch_id: "r1".into(),
            message: "r1".into(),
            mutations: vec![ModelMutation::ScaleLoad {
                target: EntitySelector::name("mid_unit_force"),
                factor: 2.0,
            }],
            solve: true,
            subcase_ids: Some(vec![1]),
        },
        BranchSpec {
            branch_id: "r2".into(),
            message: "r2".into(),
            mutations: vec![ModelMutation::ScaleLoad {
                target: EntitySelector::name("mid_unit_force"),
                factor: 3.0,
            }],
            solve: true,
            subcase_ids: Some(vec![1]),
        },
        BranchSpec {
            branch_id: "r3".into(),
            message: "r3".into(),
            mutations: vec![ModelMutation::ScaleLoad {
                target: EntitySelector::name("mid_unit_force"),
                factor: 4.0,
            }],
            solve: true,
            subcase_ids: Some(vec![1]),
        },
    ];
    let race_budget = Budget {
        max_threads: 8,
        ..Default::default()
    };
    let race_rep = session
        .race_parallel(base_snap, race_branches, &race_budget, &CancellationToken::new())
        .unwrap();
    assert_eq!(race_rep.thread_plan.active_branches, 3);
    assert_eq!(race_rep.thread_plan.threads_per_branch, 2);
    assert!(race_rep.max_observed_concurrent <= 3);
    assert_eq!(race_rep.branches[0].threads_allocated, 2);

    // Cooperative CancellationToken: pre-cancelled token cancels every candidate cleanly!
    let pre_cancelled = CancellationToken::new();
    pre_cancelled.cancel();
    let cancelled_table = batch_evaluate(
        &mut session,
        base_snap,
        vec![
            BatchCandidate {
                label: "c1".into(),
                mutations: vec![],
            },
            BatchCandidate {
                label: "c2".into(),
                mutations: vec![],
            },
        ],
        None,
        &budget,
        &pre_cancelled,
    )
    .unwrap();
    assert_eq!(cancelled_table.cancelled_count(), 2);
    for row in &cancelled_table.rows {
        assert_eq!(row.status, TrialStatus::Cancelled);
        assert_eq!(
            row.error.as_ref().unwrap().code.as_str(),
            ErrorCode::BUDGET_EXHAUSTED
        );
    }
}

// ============================================================================
// 7. M6 Portable freeze / pure-Rust replay, callback rejection, and CLI binary
// ============================================================================

#[test]
fn portable_workflow_freeze_replay_callback_rejection_and_cli() {
    let dir = temp_dir("portable_cli");

    // 1. Build a Traceable workflow and freeze it to Portable -> JSON -> pure-Rust replay!
    let mut spec = WorkflowSpec::new("uniaxial_portable_replay", ExecutionTier::Traceable);
    spec.push_node(WorkflowNode::new(
        "load_model",
        WorkflowNodeKind::BuildBuiltinModel {
            spec: BuiltinModelSpec::UniaxialQuad4 {
                length: 2.0,
                nx: 2,
                ny: 2,
                e: 200_000.0,
                nu: 0.3,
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
        .depends_on("load_model"),
    )
    .push_node(
        WorkflowNode::new(
            "double_load",
            WorkflowNodeKind::ApplyMutation {
                mutation: ModelMutation::ScaleLoad {
                    target: EntitySelector::name("right_tension"),
                    factor: 2.0,
                },
                message: "2x traction".to_string(),
            },
        )
        .depends_on("alias_bc"),
    )
    .push_node(
        WorkflowNode::new(
            "solve",
            WorkflowNodeKind::SolveSol101 {
                subcases: Some(vec![1]),
                default_config: None,
            },
        )
        .depends_on("double_load"),
    )
    .push_node(
        WorkflowNode::new(
            "eval",
            WorkflowNodeKind::EvaluateTarget {
                subcase_id: 1,
                target: GoldenTarget {
                    name: "analytical_2x".to_string(),
                    quantities: vec![QuantityTarget {
                        quantity_name: "displacement".to_string(),
                        context: EvaluationContext {
                            units_tag: "MPa-mm-N".into(),
                            coord_frame: "Global".into(),
                            subcase_id: 1,
                            step_id: 0,
                            location: LocationTag::new(LOC_NODE),
                            component_order: vec!["Tx".into(), "Ty".into()],
                            smoothing_mode: SmoothingMode::Raw,
                            property_group: None,
                        },
                        tolerance: ToleranceSpec {
                            abs_tol: 1e-11,
                            rel_tol: 1e-11,
                            ref_floor: 1e-9,
                            tier: Some(ToleranceTier::L1),
                        },
                        // Right-bottom node (external id 3, x=2, y=0): u_x = (200 * 2) / 200_000 = 2e-3, u_y = 0
                        samples: vec![TargetSample {
                            external_id: 3,
                            gp_index: None,
                            values: vec![2.0e-3, 0.0],
                        }],
                        top_k: 2,
                    }],
                },
            },
        )
        .depends_on("solve"),
    )
    .push_node(
        WorkflowNode::new(
            "export_probe",
            WorkflowNodeKind::ExportResults {
                output_dir: None,
                format: WorkflowExportFormat::MemoryProbe,
            },
        )
        .depends_on("eval"),
    )
    .push_node(
        WorkflowNode::new("catalog", WorkflowNodeKind::GenerateCatalog).depends_on("export_probe"),
    );

    let validator = WorkflowValidator::new();
    let frozen = validator.freeze_to_portable(&spec).unwrap();
    assert_eq!(frozen.tier, ExecutionTier::Portable);

    let wf_path = dir.join("workflow.json");
    frozen.save_path(&wf_path).unwrap();
    let reloaded = WorkflowSpec::load_path(&wf_path).unwrap();
    assert_eq!(reloaded, frozen);

    let executor = PortableExecutor::new();
    let run_report = executor.execute(&reloaded, Some(&dir), None).unwrap();
    assert_eq!(run_report.executed_nodes.len(), 7);
    assert_eq!(run_report.target_evaluations.len(), 1);
    assert!(run_report.target_evaluations[0].passed);
    assert!(!run_report.probe.is_empty());

    // 2. Non-portable Python callback MUST be rejected during freeze with exact node_id & source_location!
    let mut bad_wf = spec.clone();
    bad_wf.push_node(
        WorkflowNode::new(
            "py_hook_7",
            WorkflowNodeKind::PythonCallback {
                callable_name: "user_custom_postprocess".to_string(),
                reason: Some("closure captures numpy array".to_string()),
            },
        )
        .depends_on("solve")
        .with_source(SourceLocation {
            file: "examples/optimize_plate.py".to_string(),
            line: 84,
            column: Some(12),
            symbol: Some("run_design_loop".to_string()),
        }),
    );

    let cb_err = validator.freeze_to_portable(&bad_wf).unwrap_err();
    assert_eq!(cb_err.code.as_str(), control_error_code::NON_PORTABLE_WORKFLOW);
    assert_eq!(cb_err.context["node_id"], serde_json::json!("py_hook_7"));
    assert_eq!(
        cb_err.context["source_file"],
        serde_json::json!("examples/optimize_plate.py")
    );
    assert_eq!(cb_err.context["source_line"], serde_json::json!(84));
    assert_eq!(cb_err.context["source_column"], serde_json::json!(12));

    // Dynamic control flow MUST be rejected in BOTH Traceable and Portable tiers!
    let mut dyn_wf = WorkflowSpec::new("dynamic_branch", ExecutionTier::Traceable);
    dyn_wf.push_node(
        WorkflowNode::new(
            "dyn_if_3",
            WorkflowNodeKind::DynamicControlFlow {
                construct: "if max_stress > yield_limit".to_string(),
            },
        )
        .with_source(SourceLocation {
            file: "examples/adaptive.py".to_string(),
            line: 29,
            column: None,
            symbol: None,
        }),
    );
    let dyn_err = validator.validate(&dyn_wf).unwrap_err();
    assert_eq!(
        dyn_err.code.as_str(),
        control_error_code::NON_TRACEABLE_WORKFLOW
    );
    assert_eq!(dyn_err.context["node_id"], serde_json::json!("dyn_if_3"));
    assert_eq!(dyn_err.context["source_line"], serde_json::json!(29));

    // 3. Test zero-dep `rustulation` CLI binary (`validate`, `run`, `catalog`)!
    let bin = env!("CARGO_BIN_EXE_rustulation");

    let bad_wf_path = dir.join("bad_workflow.json");
    bad_wf.save_path(&bad_wf_path).unwrap();

    // `rustulation validate <workflow.json> --portable` succeeds.
    let val_ok = Command::new(bin)
        .args(["validate", wf_path.to_str().unwrap(), "--portable"])
        .output()
        .unwrap();
    assert!(
        val_ok.status.success(),
        "validate failed: {}",
        String::from_utf8_lossy(&val_ok.stderr)
    );

    // `rustulation validate <bad_workflow.json> --portable` exits non-zero and prints node_id + line 84!
    let val_bad = Command::new(bin)
        .args(["validate", bad_wf_path.to_str().unwrap(), "--portable"])
        .output()
        .unwrap();
    assert!(!val_bad.status.success());
    let stderr_bad = String::from_utf8_lossy(&val_bad.stderr);
    assert!(stderr_bad.contains("NON_PORTABLE_WORKFLOW"));
    assert!(stderr_bad.contains("py_hook_7"));
    assert!(stderr_bad.contains("84"));

    // `rustulation run <workflow.json> --json` replays without Python!
    let run_wf = Command::new(bin)
        .args(["run", wf_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        run_wf.status.success(),
        "run workflow failed: {}",
        String::from_utf8_lossy(&run_wf.stderr)
    );
    let run_json: serde_json::Value = serde_json::from_slice(&run_wf.stdout).unwrap();
    assert_eq!(run_json["workflow"], "uniaxial_portable_replay");
    assert_eq!(run_json["target_evaluations"][0]["passed"], true);

    // Write a real .bdf deck and test `rustulation catalog <model.bdf>` and `rustulation run <model.bdf> --json`!
    let bdf_path = dir.join("plate.bdf");
    fs::write(
        &bdf_path,
        r#"SOL 101
CEND
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
$HMNAME COMP 1 "TestPlate"
$HMNAME MAT 1 "Steel200"
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,1.0,1.0,0.0
GRID,4,,0.0,1.0,0.0
CQUAD4,1,1,1,2,3,4
PSHELL,1,1,1.0
MAT1,1,1000.0,,0.0
SPC1,1,1,1,4
SPC1,1,2,1
FORCE,1,2,,50.0,1.0,0.0,0.0
FORCE,1,3,,50.0,1.0,0.0,0.0
ENDDATA
"#,
    )
    .unwrap();

    let cat_out = Command::new(bin)
        .args(["catalog", bdf_path.to_str().unwrap(), "--compact"])
        .output()
        .unwrap();
    assert!(
        cat_out.status.success(),
        "catalog failed: {}",
        String::from_utf8_lossy(&cat_out.stderr)
    );
    let cat_parsed: ModelCatalog = serde_json::from_slice(&cat_out.stdout).unwrap();
    assert_eq!(cat_parsed.num_nodes, 4);
    assert_eq!(cat_parsed.num_elements, 1);

    let run_bdf = Command::new(bin)
        .args(["run", bdf_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        run_bdf.status.success(),
        "run bdf failed: {}",
        String::from_utf8_lossy(&run_bdf.stderr)
    );
    let bdf_json: serde_json::Value = serde_json::from_slice(&run_bdf.stdout).unwrap();
    let max_u = bdf_json["subcases"][0]["max_displacement"].as_f64().unwrap();
    // Exact uniaxial displacement: F = 100, A = 1, L = 1, E = 1000 => u = 0.1!
    assert!((max_u - 0.1).abs() < 1e-12, "max_u = {max_u}");

    // 4. WorkflowValidator rejects cycles, incompatible versions, and unsupported devices.
    let mut cyc_wf = WorkflowSpec::new("cyclic", ExecutionTier::Portable);
    cyc_wf
        .push_node(
            WorkflowNode::new(
                "a",
                WorkflowNodeKind::GenerateCatalog,
            )
            .depends_on("b"),
        )
        .push_node(
            WorkflowNode::new(
                "b",
                WorkflowNodeKind::GenerateCatalog,
            )
            .depends_on("a"),
        );
    assert_eq!(
        validator.validate(&cyc_wf).unwrap_err().code.as_str(),
        ErrorCode::DAG_CYCLE
    );

    let mut bad_ver = spec.clone();
    bad_ver.nodes[0].plugin_version = "9.9.0".to_string();
    assert_eq!(
        validator
            .freeze_to_portable(&bad_ver)
            .unwrap_err()
            .code
            .as_str(),
        ErrorCode::PROTOCOL_VERSION_MISMATCH
    );

    let mut bad_dev = spec.clone();
    bad_dev.nodes[0].device = kernel::data_plane::DeviceKind::Cuda(0);
    assert_eq!(
        validator
            .freeze_to_portable(&bad_dev)
            .unwrap_err()
            .code
            .as_str(),
        ErrorCode::UNSUPPORTED_DEVICE
    );

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 8. M4 §7.2 Parameter Inversion Closed Loop (E*, nu*) + Ambiguity Diagnostics
// ============================================================================

#[test]
fn m4_parameter_inversion_recovers_e_and_nu_and_registry_rejects_ambiguous_alias() {
    // Ground truth parameters for 2x2 uniaxial plane-stress plate (L = 2, t = 100):
    //   u_x(x=2, y=2) = t * 2 / E*
    //   u_y(x=2, y=2) = -nu* * t * 2 / E*
    let e_star = 210_000.0_f64;
    let nu_star = 0.32_f64;
    let traction = 100.0_f64;
    let length = 2.0_f64;

    let ux_obs = traction * length / e_star;
    let uy_obs = -nu_star * traction * length / e_star;

    // Start from an inaccurate initial guess (E0 = 150_000, nu0 = 0.22).
    let mut e_cur = 150_000.0_f64;
    let mut nu_cur = 0.22_f64;

    let base_case = build_uniaxial_case(e_cur, nu_cur, traction);
    let mut session = ControlSession::new(base_case).unwrap();

    // Verify EntityRegistry rejects ambiguous alias collisions cleanly.
    session
        .register_alias(EntityKind::Material, &EntitySelector::name("steel"), "shared_mat")
        .unwrap();
    session
        .register_alias(
            EntityKind::Material,
            &EntitySelector::name("aluminum"),
            "shared_mat",
        )
        .unwrap();
    assert_eq!(
        session
            .registry()
            .resolve(EntityKind::Material, &EntitySelector::name("shared_mat"))
            .unwrap_err()
            .code
            .as_str(),
        control_error_code::AMBIGUOUS_ENTITY
    );

    let base_snap = session.current_snapshot_id();
    let _ = session.solve_sol101(Some(&[1]), None).unwrap();

    // Top-right corner of 2x2 grid is node index 8 (external ID 9), at (x=2, y=2).
    let target = GoldenTarget {
        name: "synthetic_e_nu_calibration".to_string(),
        quantities: vec![QuantityTarget {
            quantity_name: "displacement".to_string(),
            context: EvaluationContext {
                units_tag: "MPa-mm-N".into(),
                coord_frame: "Global".into(),
                subcase_id: 1,
                step_id: 0,
                location: LocationTag::new(LOC_NODE),
                component_order: vec!["Tx".into(), "Ty".into()],
                smoothing_mode: SmoothingMode::Raw,
                property_group: None,
            },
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

    let budget = Budget {
        max_threads: 4,
        ..Default::default()
    };
    let cancel = CancellationToken::new();

    // Dimensionless Gauss-Newton loop using parallel `batch_evaluate` for finite-difference Jacobian!
    let obs_scale = (ux_obs * ux_obs + uy_obs * uy_obs).sqrt();
    let e_ref = 200_000.0_f64;
    let h = 1e-5_f64;

    for _iter in 0..8 {
        let cands = vec![
            BatchCandidate {
                label: "cur".into(),
                mutations: vec![
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("steel"),
                        param: "E".into(),
                        value: e_cur,
                    },
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("steel"),
                        param: "nu".into(),
                        value: nu_cur,
                    },
                ],
            },
            BatchCandidate {
                label: "dE".into(),
                mutations: vec![
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("steel"),
                        param: "E".into(),
                        value: e_cur + h * e_ref,
                    },
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("steel"),
                        param: "nu".into(),
                        value: nu_cur,
                    },
                ],
            },
            BatchCandidate {
                label: "dnu".into(),
                mutations: vec![
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("steel"),
                        param: "E".into(),
                        value: e_cur,
                    },
                    ModelMutation::UpdateMaterialParam {
                        target: EntitySelector::name("steel"),
                        param: "nu".into(),
                        value: nu_cur + h,
                    },
                ],
            },
        ];

        let table =
            batch_evaluate(&mut session, base_snap, cands, Some(&target), &budget, &cancel)
                .unwrap();

        let extract_u9 = |row_idx: usize| -> [f64; 2] {
            let sid = table.rows[row_idx].snapshot_id.unwrap();
            let sc = &session.tree().get(sid).unwrap().last_result.as_ref().unwrap().subcases[&1];
            let s = sc.displacement_field.as_f64_slice().unwrap();
            [s[8 * 3], s[8 * 3 + 1]]
        };

        let u0 = extract_u9(0);
        let u_de = extract_u9(1);
        let u_dnu = extract_u9(2);

        // Dimensionless residual & 2x2 sensitivity matrix J = d(u/obs_scale) / d(p_dimless).
        let r = [(u0[0] - ux_obs) / obs_scale, (u0[1] - uy_obs) / obs_scale];
        let j00 = (u_de[0] - u0[0]) / (h * obs_scale);
        let j10 = (u_de[1] - u0[1]) / (h * obs_scale);
        let j01 = (u_dnu[0] - u0[0]) / (h * obs_scale);
        let j11 = (u_dnu[1] - u0[1]) / (h * obs_scale);

        // Verify sensitivity columns are linearly independent (well-conditioned 2x2 Jacobian).
        let det = j00 * j11 - j01 * j10;
        assert!(det.abs() > 1e-4, "Sensitivity matrix nearly singular: det={det}");

        // Solve J * dp = -r
        let dp0 = -(j11 * r[0] - j01 * r[1]) / det;
        let dp1 = -(-j10 * r[0] + j00 * r[1]) / det;

        e_cur += dp0 * e_ref;
        nu_cur += dp1;

        if (r[0] * r[0] + r[1] * r[1]).sqrt() < 1e-10 {
            break;
        }
    }

    // §7.2 M4 gate: max(|E/E* - 1|, |nu - nu*|) < 1e-4 AND normalized observation RMSE < 1e-4!
    let param_err = ((e_cur / e_star) - 1.0).abs().max((nu_cur - nu_star).abs());
    assert!(
        param_err < 1e-4,
        "Parameter inversion error {param_err} >= 1e-4 (E={e_cur}, nu={nu_cur})"
    );

    // Final verification via evaluate_target!
    session.rollback(base_snap).unwrap();
    session
        .apply_mutation(
            ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name("steel"),
                param: "E".into(),
                value: e_cur,
            },
            "calibrated E",
        )
        .unwrap();
    session
        .apply_mutation(
            ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name("steel"),
                param: "nu".into(),
                value: nu_cur,
            },
            "calibrated nu",
        )
        .unwrap();
    let final_run = session.solve_sol101(Some(&[1]), None).unwrap();
    let eval = evaluate_target(&final_run.subcases[&1], &target).unwrap();
    assert!(eval.passed);
    let norm_rmse = eval.quantities[0].rmse / obs_scale;
    assert!(norm_rmse < 1e-4, "Normalized observation RMSE {norm_rmse} >= 1e-4");
}

#[test]
fn sqlite_session_store_autologging_and_rustulation_history_cli() {
    let dir = temp_dir("sqlite_history");
    let db_path = dir.join("history.sqlite");

    let case = control::build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 1.0,
        nx: 2,
        ny: 2,
        e: 1000.0,
        nu: 0.3,
        traction: 10.0,
        thickness: 1.0,
        units_tag: Some("SI".to_string()),
    })
    .unwrap();

    let mut session = ControlSession::new(case)
        .unwrap()
        .with_budget(Budget {
            max_threads: 2,
            ..Budget::default()
        });
    let store = session.attach_sqlite_store(&db_path).unwrap();
    let sid = session.session_id().to_string();
    assert!(session.sqlite_store().is_some());

    let snap0 = session.current_snapshot_id();
    let mat_name = session.catalog().unwrap().materials[0].name.clone();

    // Custom interaction
    let custom_id = session
        .record_interaction(
            "engineer",
            "hypothesis",
            "Test stiffened cantilever rib modulus hypothesis",
            serde_json::json!({"target_material": mat_name, "note": "baseline check"}),
        )
        .unwrap();
    assert!(custom_id.is_some());

    // Solve baseline
    session.solve_sol101(Some(&[1]), None).unwrap();

    // Evaluate baseline against exact uniaxial target (node 3 at x=1,y=0 => u_x=0.01)
    let target = GoldenTarget {
        name: "uniaxial_baseline".to_string(),
        quantities: vec![QuantityTarget {
            quantity_name: "displacement".to_string(),
            context: EvaluationContext {
                units_tag: "SI".to_string(),
                coord_frame: "Global".to_string(),
                subcase_id: 1,
                step_id: 0,
                location: LocationTag::new(LOC_NODE),
                component_order: vec!["Tx".into(), "Ty".into(), "Tz".into()],
                smoothing_mode: SmoothingMode::Raw,
                property_group: None,
            },
            tolerance: ToleranceSpec {
                abs_tol: 1e-10,
                rel_tol: 1e-9,
                ref_floor: 1e-8,
                tier: Some(ToleranceTier::L1),
            },
            samples: vec![TargetSample {
                external_id: 3,
                gp_index: None,
                values: vec![0.01, 0.0, 0.0],
            }],
            top_k: 3,
        }],
    };
    let eval_rep = session.evaluate_target(&target, Some(1)).unwrap();
    assert!(eval_rep.passed);

    // Explicit snapshot
    let snap_cp = session.snapshot("baseline checkpoint before mutation").unwrap();
    assert_ne!(snap_cp, snap0);

    // Apply mutation
    let (snap_mut, preview) = session
        .apply_mutation(
            ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name(mat_name.clone()),
                param: "E".into(),
                value: 2000.0,
            },
            "double Young modulus for stiffness check",
        )
        .unwrap();
    assert!(preview.valid);
    assert_ne!(snap_mut, snap_cp);

    // Fork & rollback
    let fork_id = session.fork(snap0, "alt_branch", "explore alternate stiffness").unwrap();
    assert_ne!(fork_id, snap0);
    session.rollback(snap0).unwrap();

    // Batch evaluate with target
    let budget = Budget {
        max_threads: 2,
        ..Budget::default()
    };
    let cancel = CancellationToken::with_budget(&budget);
    let cands = vec![
        BatchCandidate {
            label: "E_1000".into(),
            mutations: vec![],
        },
        BatchCandidate {
            label: "E_2000".into(),
            mutations: vec![ModelMutation::UpdateMaterialParam {
                target: EntitySelector::name(mat_name),
                param: "E".into(),
                value: 2000.0,
            }],
        },
    ];
    let table = session
        .batch_evaluate(snap0, cands, Some(&target), &budget, &cancel)
        .unwrap();
    assert_eq!(table.rows.len(), 2);

    // Verify all tables populated in SQLite store
    let sessions = store.list_sessions().unwrap();
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].session_id, sid);

    let interactions = store.query_interactions(&sid, None).unwrap();
    let kinds: Vec<&str> = interactions.iter().map(|i| i.kind.as_str()).collect();
    for expected_kind in [
        "session_created",
        "hypothesis",
        "solve_sol101",
        "evaluate_target",
        "snapshot",
        "apply_mutation",
        "fork",
        "rollback",
        "batch_evaluate",
    ] {
        assert!(
            kinds.contains(&expected_kind),
            "Missing auto-logged interaction kind '{expected_kind}' in {kinds:?}"
        );
    }

    let mutations = store.query_mutations(&sid).unwrap();
    assert_eq!(mutations.len(), 1);
    assert!(mutations[0].before_snapshot_id.as_deref().unwrap().ends_with(&format!("snap_{}", snap_cp.0)));
    assert!(mutations[0].after_snapshot_id.as_deref().unwrap().ends_with(&format!("snap_{}", snap_mut.0)));
    assert!(mutations[0].preview_json.contains("\"valid\":true"));

    let snapshots = store.query_snapshots(&sid).unwrap();
    assert!(snapshots.len() >= 5);

    let evaluations = store.query_evaluations(&sid).unwrap();
    // 1 direct evaluate_target + 2 batch_evaluate candidates
    assert_eq!(evaluations.len(), 3);
    assert!(evaluations[0].passed);

    let events = store.query_events(&sid, None).unwrap();
    assert!(
        events.iter().any(|e| e.kind == "solve_sol101"),
        "Missing solve_sol101 event in SQLite events table"
    );
    assert!(
        events.iter().any(|e| e.kind == "batch_evaluate"),
        "Missing batch_evaluate event in SQLite events table"
    );

    // FTS5 search
    let hits = store.search_interactions("stiffened").unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].kind, "hypothesis");

    // Verify `rustulation history` CLI subcommand (list, --session, --search, --json)
    let bin = env!("CARGO_BIN_EXE_rustulation");

    let out_list = Command::new(bin)
        .args(["history", db_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run rustulation history");
    assert!(
        out_list.status.success(),
        "rustulation history failed: {}",
        String::from_utf8_lossy(&out_list.stderr)
    );
    let list_json: serde_json::Value = serde_json::from_slice(&out_list.stdout).unwrap();
    assert_eq!(list_json["sessions"].as_array().unwrap().len(), 1);
    assert_eq!(list_json["sessions"][0]["session_id"], sid);

    let out_sess = Command::new(bin)
        .args(["history", db_path.to_str().unwrap(), "--session", &sid, "--json"])
        .output()
        .expect("run rustulation history --session");
    assert!(out_sess.status.success());
    let sess_json: serde_json::Value = serde_json::from_slice(&out_sess.stdout).unwrap();
    assert_eq!(sess_json["mutations"].as_array().unwrap().len(), 1);
    assert_eq!(sess_json["evaluations"].as_array().unwrap().len(), 3);

    let out_search = Command::new(bin)
        .args([
            "history",
            db_path.to_str().unwrap(),
            "--search",
            "stiffened",
            "--json",
        ])
        .output()
        .expect("run rustulation history --search");
    assert!(out_search.status.success());
    let search_json: serde_json::Value = serde_json::from_slice(&out_search.stdout).unwrap();
    assert_eq!(search_json["hits"].as_array().unwrap().len(), 1);
    assert_eq!(search_json["hits"][0]["kind"], "hypothesis");

    // Reopen from disk to confirm durability
    drop(store);
    drop(session);
    let reopened = SqliteSessionStore::open(&db_path).unwrap();
    assert_eq!(reopened.search_interactions("stiffened").unwrap().len(), 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn bdf_bug1_prune_zero_inactive_spcs_and_reject_nonzero_inactive_spcs() {
    // 3D solid Hex8 with standard NASTRAN `SPC1 ... 123456` and `SPC1 ... 456` (zero inactive Rx/Ry/Rz)
    let bdf_3d = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
MAT1,1,1.0+6,,0.0
PSOLID,1,1
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
GRID,5,,0.,0.,1.
GRID,6,,1.,0.,1.
GRID,7,,1.,1.,1.
GRID,8,,0.,1.,1.
CHEXA,1,1,1,2,3,4,5,6,
,7,8
SPC1,1,123456,1,2,3,4
SPC1,1,456,5,THRU,8
FORCE,1,5,0,25.0,0.0,0.0,1.0
FORCE,1,6,0,25.0,0.0,0.0,1.0
FORCE,1,7,0,25.0,0.0,0.0,1.0
FORCE,1,8,0,25.0,0.0,0.0,1.0
ENDDATA
";
    let (case_3d, rep_3d) = deck::NastranImporter
        .import_str(bdf_3d, &deck::ImportOptions::default())
        .unwrap();
    assert!(rep_3d.can_solve());
    let mut sess_3d = ControlSession::new(case_3d).unwrap();
    let res_3d = sess_3d.solve_sol101(None, None).unwrap();
    let sc = res_3d.first_subcase().unwrap();
    // Uniaxial tension: sigma_zz = 100 / 1 = 100, eps_zz = 100 / 1e6 = 1e-4 -> u_z(top) = 1e-4
    assert!((sc.max_displacement - 1.0e-4).abs() < 1e-12);
    assert!(sc.equilibrium.force_error < 1e-14);

    // 2D planar membrane with zero inactive DOFs `345` (Tz/Rx/Ry)
    let bdf_2d = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
MAT1,1,1.0+6,,0.0
PSHELL,1,1,1.0
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
CQUAD4,1,1,1,2,3,4
SPC1,1,345,1,THRU,4
SPC1,1,12,1
SPC1,1,1,4
FORCE,1,2,0,50.0,1.0,0.0,0.0
FORCE,1,3,0,50.0,1.0,0.0,0.0
ENDDATA
";
    let (case_2d, _) = deck::NastranImporter
        .import_str(bdf_2d, &deck::ImportOptions::default())
        .unwrap();
    let mut sess_2d = ControlSession::new(case_2d).unwrap();
    let res_2d = sess_2d.solve_sol101(None, None).unwrap();
    let sc_2d = res_2d.first_subcase().unwrap();
    assert!((sc_2d.max_displacement - 1.0e-4).abs() < 1e-12);
    assert!(sc_2d.equilibrium.force_error < 1e-14);

    // Non-zero enforced displacement on an inactive DOF (Rx = 0.01 on 3D solid node 5) MUST fail closed!
    let bdf_nonzero_inactive = bdf_3d.replace("SPC1,1,456,5,THRU,8", "SPC,1,5,4,0.01");
    let (case_bad, _) = deck::NastranImporter
        .import_str(&bdf_nonzero_inactive, &deck::ImportOptions::default())
        .unwrap();
    let mut sess_bad = ControlSession::new(case_bad).unwrap();
    let err = sess_bad.solve_sol101(None, None).unwrap_err();
    assert_eq!(
        err.code.as_str(),
        kits::diagnostics::DomainErrorCode::InvalidTopology.as_str()
    );
}

#[test]
fn bdf_bug2_pload4_bilinear_nonuniform_exact_nodal_reactions() {
    let bdf = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
MAT1    1       1.0+9           0.0
PSOLID  1       1
GRID    1               0.      0.      0.
GRID    2               1.      0.      0.
GRID    3               1.      1.      0.
GRID    4               0.      1.      0.
GRID    5               0.      0.      1.
GRID    6               1.      0.      1.
GRID    7               1.      1.      1.
GRID    8               0.      1.      1.
CHEXA   1       1       1       2       3       4       5       6       +H1
+H1     7       8
SPC1    1       123     1       2       3       4
PLOAD4  1       1       0.0     0.0     80.0    80.0    5       7
ENDDATA
";
    let (case, rep) = deck::NastranImporter
        .import_str(bdf, &deck::ImportOptions::default())
        .unwrap();
    assert!(rep.lossless);
    assert_eq!(rep.approximate_count, 0);

    let mut sess = ControlSession::new(case).unwrap();
    let res = sess.solve_sol101(None, None).unwrap();
    let sc = res.first_subcase().unwrap();

    // Bottom nodes 1,2,3,4 (internal NodeId 0,1,2,3) reactions must be exact [20/3, 20/3, 40/3, 40/3]!
    let expected = [20.0 / 3.0, 20.0 / 3.0, 40.0 / 3.0, 40.0 / 3.0];
    for (nid, &exp_rz) in expected.iter().enumerate() {
        let dof = sc.dof_layout.node_dof(NodeId(nid), DofKind::Tz).unwrap();
        let rz = sc.reactions[dof];
        assert!(
            (rz - exp_rz).abs() < 1e-10,
            "Node {} Rz = {}, expected {}",
            nid + 1,
            rz,
            exp_rz
        );
    }
    assert!(sc.equilibrium.force_error < 1e-14);
    assert!(sc.equilibrium.moment_error < 1e-14);

    // Also verify Hex20 bilinear PLOAD4 equilibrium & exact resultant force = 40.0!
    let bdf_hex20 = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
MAT1,1,1.0+9,,0.0
PSOLID,1,1
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
GRID,5,,0.,0.,1.
GRID,6,,1.,0.,1.
GRID,7,,1.,1.,1.
GRID,8,,0.,1.,1.
GRID,9,,0.5,0.,0.
GRID,10,,1.,0.5,0.
GRID,11,,0.5,1.,0.
GRID,12,,0.,0.5,0.
GRID,13,,0.,0.,0.5
GRID,14,,1.,0.,0.5
GRID,15,,1.,1.,0.5
GRID,16,,0.,1.,0.5
GRID,17,,0.5,0.,1.
GRID,18,,1.,0.5,1.
GRID,19,,0.5,1.,1.
GRID,20,,0.,0.5,1.
CHEXA,1,1,1,2,3,4,5,6,
,7,8,9,10,11,12,13,14,
,15,16,17,18,19,20
SPC1,1,123,1,2,3,4,9,10,
,11,12
PLOAD4,1,1,0.0,0.0,80.0,80.0,5,7
ENDDATA
";
    let (case20, _) = deck::NastranImporter
        .import_str(bdf_hex20, &deck::ImportOptions::default())
        .unwrap();
    let mut sess20 = ControlSession::new(case20).unwrap();
    let res20 = sess20.solve_sol101(None, None).unwrap();
    let sc20 = res20.first_subcase().unwrap();
    let total_rz: f64 = [0usize, 1, 2, 3, 8, 9, 10, 11]
        .iter()
        .map(|&nid| sc20.reactions[sc20.dof_layout.node_dof(NodeId(nid), DofKind::Tz).unwrap()])
        .sum();
    assert!((total_rz - 40.0).abs() < 1e-10, "Hex20 total Rz = {total_rz}");
    assert!(sc20.equilibrium.force_error < 1e-14);
    assert!(sc20.equilibrium.moment_error < 1e-14);
}

#[test]
fn bdf_bug6_zero_free_dof_kinematic_solve_and_rigid_equilibrium_scaling() {
    // 1. Fully constrained 0-free-DOF kinematic model (SPC + RBE2 eliminating all 30 DOFs)
    let bdf_rbe2_0dof = "\
SOL 101
CEND
SPC = 1
BEGIN BULK
MAT1    1       1.0+6           0.25
PSOLID  1       1
GRID    1               0.      0.      0.
GRID    2               1.      0.      0.
GRID    3               1.      1.      0.
GRID    4               0.      1.      0.
GRID    5               0.      0.      1.
GRID    6               1.      0.      1.
GRID    7               1.      1.      1.
GRID    8               0.      1.      1.
GRID    9               1.      0.5     0.5
CHEXA   1       1       1       2       3       4       5       6       +H1
+H1     7       8
SPC1    1       123     1       4       5       8
SPC     1       9       1       0.01
SPC     1       9       2       0.0
SPC     1       9       3       0.0
SPC     1       9       4       0.0
SPC     1       9       5       0.0
SPC     1       9       6       0.0
RBE2    5       9       123     2       3       7       6
ENDDATA
";
    let (case0, _) = deck::NastranImporter
        .import_str(bdf_rbe2_0dof, &deck::ImportOptions::default())
        .unwrap();
    let mut sess0 = ControlSession::new(case0).unwrap();
    let res0 = sess0.solve_sol101(None, None).unwrap();
    let sc0 = res0.first_subcase().unwrap();
    assert_eq!(sc0.backward_error, 0.0);
    // Right-face slave nodes 2,3,6,7 (internal 1,2,5,6) must inherit exact u_x = 0.01!
    for nid in [1usize, 2, 5, 6] {
        let dof = sc0.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap();
        assert!((sc0.u_full[dof] - 0.01).abs() < 1e-14);
    }
    assert!(sc0.equilibrium.force_error < 1e-13);
    assert!(sc0.equilibrium.moment_error < 1e-13);

    // 2. Pure-SPC 0-free-DOF high-E zero-external-load rigid-body translation (Bug #6a + #6c)
    let bdf_rigid = "\
SOL 101
CEND
SPC = 1
BEGIN BULK
MAT1,1,2.1+11,,0.3
PSOLID,1,1
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
GRID,5,,0.,0.,1.
GRID,6,,1.,0.,1.
GRID,7,,1.,1.,1.
GRID,8,,0.,1.,1.
CHEXA,1,1,1,2,3,4,5,6,
,7,8
SPC,1,1,1,0.1
SPC,1,2,1,0.1
SPC,1,3,1,0.1
SPC,1,4,1,0.1
SPC,1,5,1,0.1
SPC,1,6,1,0.1
SPC,1,7,1,0.1
SPC,1,8,1,0.1
SPC1,1,23,1,THRU,8
ENDDATA
";
    let (case_rigid, _) = deck::NastranImporter
        .import_str(bdf_rigid, &deck::ImportOptions::default())
        .unwrap();
    let mut sess_rigid = ControlSession::new(case_rigid).unwrap();
    let res_rigid = sess_rigid.solve_sol101(None, None).unwrap();
    let sc_rigid = res_rigid.first_subcase().unwrap();
    assert!((sc_rigid.max_displacement - 0.1).abs() < 1e-14);
    assert!(
        sc_rigid.equilibrium.force_error < 1e-12,
        "Zero-load rigid translation eq_F inflated to {}",
        sc_rigid.equilibrium.force_error
    );
    assert!(
        sc_rigid.equilibrium.moment_error < 1e-12,
        "Zero-load rigid translation eq_M inflated to {}",
        sc_rigid.equilibrium.moment_error
    );
}

#[test]
fn bdf_bug6_rustulation_run_cli_allow_downgrade() {
    let dir = std::env::temp_dir().join(format!(
        "rustulation_cli_downgrade_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let bdf_path = dir.join("model_with_conm2.bdf");

    let bdf = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
MAT1,1,1.0+6,,0.0
PSOLID,1,1
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
GRID,5,,0.,0.,1.
GRID,6,,1.,0.,1.
GRID,7,,1.,1.,1.
GRID,8,,0.,1.,1.
CHEXA,1,1,1,2,3,4,5,6,
,7,8
CGAP,99,1,5,6
SPC1,1,123456,1,2,3,4
FORCE,1,5,0,25.0,0.,0.,1.
FORCE,1,6,0,25.0,0.,0.,1.
FORCE,1,7,0,25.0,0.,0.,1.
FORCE,1,8,0,25.0,0.,0.,1.
ENDDATA
";
    fs::write(&bdf_path, bdf).unwrap();

    let bin = env!("CARGO_BIN_EXE_rustulation");

    // Without --allow-downgrade: must fail closed!
    let out_blocked = Command::new(bin)
        .args(["run", bdf_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run rustulation run blocked");
    assert!(
        !out_blocked.status.success(),
        "Expected Fail-Closed without --allow-downgrade"
    );

    // With `--allow-downgrade CGAP` (optional rationale omitted): must succeed!
    let out_short = Command::new(bin)
        .args([
            "run",
            bdf_path.to_str().unwrap(),
            "--allow-downgrade",
            "CGAP",
            "--json",
        ])
        .output()
        .expect("run rustulation run --allow-downgrade CGAP");
    assert!(
        out_short.status.success(),
        "rustulation run --allow-downgrade CGAP failed: {}",
        String::from_utf8_lossy(&out_short.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&out_short.stdout).unwrap();
    let max_u = parsed["subcases"][0]["max_displacement"].as_f64().unwrap();
    assert!((max_u - 1.0e-4).abs() < 1e-12);

    // With `--allow-downgrade CGAP:static_no_gap` (explicit rationale): must also succeed!
    let out_full = Command::new(bin)
        .args([
            "run",
            bdf_path.to_str().unwrap(),
            "--allow-downgrade",
            "CGAP:static_no_gap",
            "--json",
        ])
        .output()
        .expect("run rustulation run --allow-downgrade CGAP:static_no_gap");
    assert!(
        out_full.status.success(),
        "rustulation run --allow-downgrade with rationale failed: {}",
        String::from_utf8_lossy(&out_full.stderr)
    );

    let _ = fs::remove_dir_all(&dir);
}
