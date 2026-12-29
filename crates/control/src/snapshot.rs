//! Git-style `SnapshotTree`, deduplicated memory governance with cache eviction &
//! spill-to-disk via `DirectoryCheckpointStore`, `ControlSession`, `race_parallel`,
//! and parallel `batch_evaluate` (§3.4, §6.2).

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use kernel::data_plane::{DType, FieldBuffer};
use kernel::pass::VersionChain;
use kernel::session::{
    compute_thread_budget, Budget, CancellationToken, RetentionPolicy, SnapshotId,
    ThreadBudgetPlan,
};
use kernel::telemetry::{
    DiagnosticError, ErrorCode, ErrorDomain, Event, EventKind, EventSink, KernelResult,
};
use kits::variational::CaseIR;
use plugin_io::{
    CheckpointBundle, CheckpointMetadata, DirectoryCheckpointStore, MemoryProbeSink,
    SqliteSessionStore,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::{control_error, control_error_code};
use crate::evaluation::{
    evaluate_target, evaluate_target_for_step, BatchCandidate, BatchTrialRow, GoldenTarget,
    TargetEvalReport, TrialStatus, TrialTable,
};
use crate::mutation::{
    apply_case_mutation, diff_subcase_results, preview_case_mutation, ModelMutation,
    MutationPreview, SnapshotDiff,
};
use crate::preflight::{preflight_analyze, PreflightReport};
use crate::registry::{EntityKind, EntityRegistry, EntitySelector, ModelCatalog};
use crate::fem_nonlinear::{Sol106Config, Sol106RunResult};
use crate::sol_ops::{
    AttemptIdArtifact, Sol101OverrideConfigsArtifact, Sol103ConfigArtifact, Sol105ConfigArtifact,
    Sol106ConfigArtifact, Sol108ConfigArtifact, Sol109ConfigArtifact, Sol111ConfigArtifact,
    Sol112ConfigArtifact, SLOT_SOL101_ATTEMPT_ID, SLOT_SOL101_OVERRIDE_CONFIGS,
    SLOT_SOL103_CONFIG_OVERRIDE, SLOT_SOL105_CONFIG_OVERRIDE, SLOT_SOL106_CONFIG_OVERRIDE,
    SLOT_SOL108_CONFIG_OVERRIDE, SLOT_SOL109_CONFIG_OVERRIDE, SLOT_SOL111_CONFIG_OVERRIDE,
    SLOT_SOL112_CONFIG_OVERRIDE,
};
use crate::solver_runner::{
    run_sol101, validate_subcase_solve_config, Sol101RunResult, Sol103Config, Sol103RunResult,
    Sol105Config, Sol105RunResult, Sol108Config, Sol108RunResult, Sol109Config, Sol109RunResult,
    Sol111Config, Sol111RunResult, Sol112Config, Sol112RunResult, SolverCache, SubcaseSolveConfig,
};
use crate::state_bag::{MeshArtifact, StateArtifact, StateBag, SLOT_MODEL_MESH};
use crate::workflow::{builtin_sol_workflow_with_subcases, PortableExecutor};

/// Residency state of a snapshot node in `SnapshotTree`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotStorageState {
    /// Full `CaseIR` and `FieldBuffer`s are resident in memory.
    Resident,
    /// Payload has been spilled losslessly to `DirectoryCheckpointStore` and released from RAM.
    SpilledToDisk { checkpoint_id: SnapshotId },
    /// Unpinned payload was evicted from RAM without a checkpoint store; unrecoverable.
    Evicted,
}

/// Snapshot node stored in `SnapshotTree`.
#[derive(Debug, Clone)]
pub struct SnapshotNode {
    pub id: SnapshotId,
    pub parent_id: Option<SnapshotId>,
    pub branch_id: String,
    pub versions: VersionChain,
    pub message: String,
    pub created_at_ms: u64,
    pub retention: RetentionPolicy,
    pub pinned: bool,
    pub state: SnapshotStorageState,
    pub case: Option<Arc<CaseIR>>,
    pub solve_configs: BTreeMap<u32, SubcaseSolveConfig>,
    pub field_buffers: Vec<FieldBuffer>,
    pub last_result: Option<Arc<Sol101RunResult>>,
    /// Non-static result identity. Typed payload lives in the snapshot StateBag.
    pub other_result: Option<(u64, &'static str)>,
    pub tags: BTreeMap<String, String>,
    /// Extensible domain-agnostic artifact bag (§8.1 #1) synchronized with standard slots
    /// such as `"model.mesh"` (`MeshArtifact(Arc<MeshIR>)`) and open to custom FDM/FVM/MPM artifacts.
    pub state_bag: StateBag,
}

/// Deduplicated memory accounting summary for `SnapshotTree` + `SolverCache` (§3.4, §8.1 #1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryUsageReport {
    pub total_bytes: usize,
    pub snapshot_mesh_bytes: usize,
    pub snapshot_case_bytes: usize,
    pub snapshot_buffer_bytes: usize,
    pub snapshot_artifact_bytes: usize,
    pub rebuildable_cache_bytes: usize,
    pub unique_mesh_arcs: usize,
    pub unique_case_arcs: usize,
    pub unique_buffer_arcs: usize,
    pub unique_artifact_arcs: usize,
    pub resident_snapshots: usize,
    pub spilled_snapshots: usize,
    pub evicted_snapshots: usize,
}

/// Specification for one branch inside `race_parallel`.
#[derive(Debug, Clone)]
pub struct BranchSpec {
    pub branch_id: String,
    pub message: String,
    pub mutations: Vec<ModelMutation>,
    pub solve: bool,
    pub subcase_ids: Option<Vec<u32>>,
}

/// Outcome of one branch inside `race_parallel`.
#[derive(Debug, Clone)]
pub struct BranchOutcome {
    pub branch_id: String,
    pub status: TrialStatus,
    pub snapshot_id: Option<SnapshotId>,
    pub versions: Option<VersionChain>,
    pub result: Option<Arc<Sol101RunResult>>,
    pub error: Option<DiagnosticError>,
    pub threads_allocated: usize,
    pub elapsed_ms: f64,
}

/// Summary report returned by `race_parallel`.
#[derive(Debug, Clone)]
pub struct RaceParallelReport {
    pub base_snapshot: SnapshotId,
    pub thread_plan: ThreadBudgetPlan,
    pub max_observed_concurrent: usize,
    pub branches: Vec<BranchOutcome>,
}

/// Git-style immutable-lineage snapshot tree with deduplicated `Arc` memory accounting,
/// retention governance, rebuildable-cache-first eviction, and lossless disk spilling.
pub struct SnapshotTree {
    next_id: AtomicU64,
    nodes: BTreeMap<SnapshotId, SnapshotNode>,
    insertion_order: Vec<SnapshotId>,
    current: SnapshotId,
    default_retention: RetentionPolicy,
    checkpoint_store: Option<DirectoryCheckpointStore>,
    memory_limit_bytes_override: Option<usize>,
}

impl SnapshotTree {
    // Stage only metadata. Mesh, field payloads, results and artifacts remain Arc-shared.
    // Governance may evict several nodes, so saving just the current node is insufficient.
    fn staged(&self) -> Self {
        Self {
            next_id: AtomicU64::new(self.next_id.load(Ordering::Relaxed)),
            nodes: self.nodes.clone(),
            insertion_order: self.insertion_order.clone(),
            current: self.current,
            default_retention: self.default_retention,
            checkpoint_store: self.checkpoint_store.clone(),
            memory_limit_bytes_override: self.memory_limit_bytes_override,
        }
    }

    /// Creates a new `SnapshotTree` rooted at `base_case` (pinned by default as base anchor).
    pub fn new(
        base_case: CaseIR,
        message: impl Into<String>,
        default_retention: RetentionPolicy,
    ) -> Self {
        let root_id = SnapshotId(1);
        let base_arc = Arc::new(base_case);
        let mut state_bag = StateBag::new();
        state_bag.insert(
            SLOT_MODEL_MESH,
            Arc::new(MeshArtifact::new(Arc::clone(&base_arc.mesh))),
        );
        let root = SnapshotNode {
            id: root_id,
            parent_id: None,
            branch_id: "main".to_string(),
            versions: VersionChain::new(),
            message: message.into(),
            created_at_ms: now_epoch_ms(),
            retention: RetentionPolicy::Pinned,
            pinned: true,
            state: SnapshotStorageState::Resident,
            case: Some(base_arc),
            solve_configs: BTreeMap::new(),
            field_buffers: Vec::new(),
            last_result: None,
            other_result: None,
            tags: BTreeMap::new(),
            state_bag,
        };
        let mut nodes = BTreeMap::new();
        nodes.insert(root_id, root);
        Self {
            next_id: AtomicU64::new(2),
            nodes,
            insertion_order: vec![root_id],
            current: root_id,
            default_retention,
            checkpoint_store: None,
            memory_limit_bytes_override: None,
        }
    }

    pub fn with_checkpoint_store(mut self, store: DirectoryCheckpointStore) -> Self {
        self.checkpoint_store = Some(store);
        self
    }

    pub fn set_checkpoint_store(&mut self, store: DirectoryCheckpointStore) {
        self.checkpoint_store = Some(store);
    }

    pub fn checkpoint_store(&self) -> Option<&DirectoryCheckpointStore> {
        self.checkpoint_store.as_ref()
    }

    /// Overrides memory governance threshold in exact bytes (useful alongside `Budget.max_memory_mb`).
    pub fn set_memory_limit_bytes_override(&mut self, limit_bytes: Option<usize>) {
        self.memory_limit_bytes_override = limit_bytes;
    }

    pub fn set_default_retention(&mut self, policy: RetentionPolicy) {
        self.default_retention = policy;
    }

    pub fn current_id(&self) -> SnapshotId {
        self.current
    }

    pub fn current(&self) -> &SnapshotNode {
        &self.nodes[&self.current]
    }

    pub fn get(&self, id: SnapshotId) -> Option<&SnapshotNode> {
        self.nodes.get(&id)
    }

    pub fn get_mut(&mut self, id: SnapshotId) -> Option<&mut SnapshotNode> {
        self.nodes.get_mut(&id)
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn snapshot_ids(&self) -> &[SnapshotId] {
        &self.insertion_order
    }

    /// Marks or unmarks a snapshot as `Pinned` (exempt from eviction and spilling).
    pub fn set_pinned(&mut self, id: SnapshotId, pinned: bool) -> KernelResult<()> {
        let node = self.nodes.get_mut(&id).ok_or_else(|| {
            control_error(
                control_error_code::SNAPSHOT_NOT_FOUND,
                format!("Snapshot {:?} not found", id),
            )
        })?;
        node.pinned = pinned;
        if pinned {
            node.retention = RetentionPolicy::Pinned;
        } else if node.retention == RetentionPolicy::Pinned {
            node.retention = self.default_retention;
        }
        Ok(())
    }

    /// Sets a specific retention policy on a snapshot node.
    pub fn set_retention(&mut self, id: SnapshotId, policy: RetentionPolicy) -> KernelResult<()> {
        let node = self.nodes.get_mut(&id).ok_or_else(|| {
            control_error(
                control_error_code::SNAPSHOT_NOT_FOUND,
                format!("Snapshot {:?} not found", id),
            )
        })?;
        node.retention = policy;
        node.pinned = policy == RetentionPolicy::Pinned;
        Ok(())
    }

    /// Returns the lineage path from root down to `id`.
    pub fn lineage(&self, id: SnapshotId) -> KernelResult<Vec<SnapshotId>> {
        if !self.nodes.contains_key(&id) {
            return Err(control_error(
                control_error_code::SNAPSHOT_NOT_FOUND,
                format!("Snapshot {:?} not found", id),
            ));
        }
        let mut path = Vec::new();
        let mut cur = Some(id);
        while let Some(sid) = cur {
            path.push(sid);
            cur = self.nodes.get(&sid).and_then(|n| n.parent_id);
        }
        path.reverse();
        Ok(path)
    }

    /// Commits a new child snapshot under `parent_id`, returning its new `SnapshotId`.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_child(
        &mut self,
        parent_id: SnapshotId,
        branch_id: impl Into<String>,
        versions: VersionChain,
        message: impl Into<String>,
        case: Arc<CaseIR>,
        solve_configs: BTreeMap<u32, SubcaseSolveConfig>,
        field_buffers: Vec<FieldBuffer>,
        last_result: Option<Arc<Sol101RunResult>>,
        retention: Option<RetentionPolicy>,
    ) -> KernelResult<SnapshotId> {
        if !self.nodes.contains_key(&parent_id) {
            return Err(control_error(
                control_error_code::SNAPSHOT_NOT_FOUND,
                format!("Parent snapshot {:?} not found", parent_id),
            ));
        }
        let mut state_bag = self
            .nodes
            .get(&parent_id)
            .map(|p| p.state_bag.clone())
            .unwrap_or_default();
        state_bag.insert(
            SLOT_MODEL_MESH,
            Arc::new(MeshArtifact::new(Arc::clone(&case.mesh))),
        );
        let parent = &self.nodes[&parent_id];
        let other_result = if parent.versions == versions && last_result.is_none() {
            parent.other_result
        } else {
            if let Some((_, slot)) = parent.other_result {
                state_bag.remove(slot);
            }
            None
        };
        let id = SnapshotId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let eff_retention = retention.unwrap_or(self.default_retention);
        let node = SnapshotNode {
            id,
            parent_id: Some(parent_id),
            branch_id: branch_id.into(),
            versions,
            message: message.into(),
            created_at_ms: now_epoch_ms(),
            retention: eff_retention,
            pinned: eff_retention == RetentionPolicy::Pinned,
            state: SnapshotStorageState::Resident,
            case: Some(case),
            solve_configs,
            field_buffers,
            last_result,
            other_result,
            tags: BTreeMap::new(),
            state_bag,
        };
        self.nodes.insert(id, node);
        self.insertion_order.push(id);
        Ok(id)
    }

    /// Inserts a typed domain-agnostic `StateArtifact` into `snapshot_id`'s `StateBag`.
    pub fn insert_state_artifact<T: StateArtifact + 'static>(
        &mut self,
        snapshot_id: SnapshotId,
        slot: impl Into<String>,
        artifact: Arc<T>,
    ) -> KernelResult<()> {
        let node = self.nodes.get_mut(&snapshot_id).ok_or_else(|| {
            control_error(
                control_error_code::SNAPSHOT_NOT_FOUND,
                format!("Snapshot {:?} not found", snapshot_id),
            )
        })?;
        if node.state != SnapshotStorageState::Resident {
            return Err(control_error(
                control_error_code::SNAPSHOT_EVICTED,
                format!(
                    "Cannot attach state artifact to non-resident snapshot {:?}",
                    snapshot_id
                ),
            ));
        }
        node.state_bag.insert(slot, artifact);
        Ok(())
    }

    /// Retrieves a typed `StateArtifact` from `snapshot_id`'s `StateBag`.
    pub fn get_state_artifact<T: StateArtifact + 'static>(
        &self,
        snapshot_id: SnapshotId,
        slot: &str,
    ) -> Option<&T> {
        self.nodes
            .get(&snapshot_id)
            .and_then(|n| n.state_bag.get::<T>(slot))
    }

    /// Attaches `FieldBuffer`s (e.g. via CoW update or solver output) to an existing resident snapshot.
    pub fn attach_buffers(
        &mut self,
        id: SnapshotId,
        buffers: Vec<FieldBuffer>,
    ) -> KernelResult<()> {
        let node = self.nodes.get_mut(&id).ok_or_else(|| {
            control_error(
                control_error_code::SNAPSHOT_NOT_FOUND,
                format!("Snapshot {:?} not found", id),
            )
        })?;
        if node.state != SnapshotStorageState::Resident {
            return Err(control_error(
                control_error_code::SNAPSHOT_EVICTED,
                format!("Cannot attach buffers to non-resident snapshot {:?}", id),
            ));
        }
        node.field_buffers = buffers;
        Ok(())
    }

    /// Computes deduplicated memory usage across all resident snapshots and rebuildable `SolverCache`.
    ///
    /// Shared `Arc` backing allocations (`Arc<MeshIR>`, `Arc<CaseIR>` metadata, `FieldBuffer`
    /// slices, and custom `StateBag` artifacts) are counted ONCE per unique pointer; CoW copies
    /// have distinct pointers and are counted separately (§3.4, §8.1 #1).
    pub fn memory_usage(&self, solver_cache: &SolverCache) -> MemoryUsageReport {
        let mut seen_mesh_ptrs: HashSet<usize> = HashSet::new();
        let mut seen_case_ptrs: HashSet<usize> = HashSet::new();
        let mut seen_buf_ptrs: HashSet<usize> = HashSet::new();
        let mut seen_artifact_ptrs: HashSet<usize> = HashSet::new();

        let mut snapshot_mesh_bytes = 0usize;
        let mut snapshot_case_bytes = 0usize;
        let mut snapshot_buffer_bytes = 0usize;
        let mut snapshot_artifact_bytes = 0usize;
        let mut resident_snapshots = 0usize;
        let mut spilled_snapshots = 0usize;
        let mut evicted_snapshots = 0usize;

        for node in self.nodes.values() {
            match node.state {
                SnapshotStorageState::Resident => {
                    resident_snapshots += 1;
                    if let Some(case_arc) = &node.case {
                        let mesh_ptr = Arc::as_ptr(&case_arc.mesh) as usize;
                        if seen_mesh_ptrs.insert(mesh_ptr) {
                            snapshot_mesh_bytes += case_arc.mesh.estimated_bytes();
                        }
                        let case_ptr = Arc::as_ptr(case_arc) as usize;
                        if seen_case_ptrs.insert(case_ptr) {
                            snapshot_case_bytes += estimate_case_metadata_bytes(case_arc);
                        }
                    }
                    for (_slot, art) in node.state_bag.iter() {
                        if let Some(ma) = art.as_any().downcast_ref::<MeshArtifact>() {
                            let mesh_ptr = ma.mesh_ptr_addr();
                            if seen_mesh_ptrs.insert(mesh_ptr) {
                                snapshot_mesh_bytes += ma.memory_bytes();
                            }
                        } else {
                            let art_ptr = Arc::as_ptr(art) as *const () as usize;
                            if seen_artifact_ptrs.insert(art_ptr) {
                                snapshot_artifact_bytes += art.memory_bytes();
                            }
                        }
                    }
                    for buf in &node.field_buffers {
                        if let Some((ptr, bytes)) = buffer_arc_identity_and_bytes(buf) {
                            if seen_buf_ptrs.insert(ptr) {
                                snapshot_buffer_bytes += bytes;
                            }
                        }
                    }
                    if let Some(res) = &node.last_result {
                        for sc in res.subcases.values() {
                            for buf in sc.field_buffers() {
                                if let Some((ptr, bytes)) = buffer_arc_identity_and_bytes(&buf) {
                                    if seen_buf_ptrs.insert(ptr) {
                                        snapshot_buffer_bytes += bytes;
                                    }
                                }
                            }
                        }
                    }
                }
                SnapshotStorageState::SpilledToDisk { .. } => {
                    spilled_snapshots += 1;
                }
                SnapshotStorageState::Evicted => {
                    evicted_snapshots += 1;
                }
            }
        }

        let rebuildable_cache_bytes = solver_cache.estimated_bytes();
        let total_bytes = snapshot_mesh_bytes
            + snapshot_case_bytes
            + snapshot_buffer_bytes
            + snapshot_artifact_bytes
            + rebuildable_cache_bytes;

        MemoryUsageReport {
            total_bytes,
            snapshot_mesh_bytes,
            snapshot_case_bytes,
            snapshot_buffer_bytes,
            snapshot_artifact_bytes,
            rebuildable_cache_bytes,
            unique_mesh_arcs: seen_mesh_ptrs.len(),
            unique_case_arcs: seen_case_ptrs.len(),
            unique_buffer_arcs: seen_buf_ptrs.len(),
            unique_artifact_arcs: seen_artifact_ptrs.len(),
            resident_snapshots,
            spilled_snapshots,
            evicted_snapshots,
        }
    }

    /// Ensures `id` is resident in RAM (reloading from `DirectoryCheckpointStore` if spilled).
    ///
    /// Returns an explicit `DiagnosticError` if `id` is missing, evicted, or its checkpoint is
    /// corrupt — NEVER silently falls back to another snapshot (§3.4)!
    pub fn ensure_resident(&mut self, id: SnapshotId) -> KernelResult<()> {
        let state = self
            .nodes
            .get(&id)
            .ok_or_else(|| {
                control_error(
                    control_error_code::SNAPSHOT_NOT_FOUND,
                    format!("Snapshot {:?} does not exist in SnapshotTree", id),
                )
            })?
            .state;

        match state {
            SnapshotStorageState::Resident => Ok(()),
            SnapshotStorageState::Evicted => Err(control_error(
                control_error_code::SNAPSHOT_EVICTED,
                format!(
                    "Snapshot {:?} was evicted from memory and has no persisted checkpoint; cannot recover",
                    id
                ),
            )
            .with_context_u64("snapshot_id", id.0)),
            SnapshotStorageState::SpilledToDisk { checkpoint_id } => {
                let store = self.checkpoint_store.as_ref().ok_or_else(|| {
                    control_error(
                        control_error_code::SNAPSHOT_EVICTED,
                        format!(
                            "Snapshot {:?} was spilled to disk but no DirectoryCheckpointStore is attached",
                            id
                        ),
                    )
                    .with_context_u64("snapshot_id", id.0)
                })?;

                let bundle = store.load(checkpoint_id)?;
                let case_json = bundle
                    .metadata
                    .tags
                    .get("case_ir_json")
                    .ok_or_else(|| {
                        control_error(
                            control_error_code::SNAPSHOT_CORRUPT,
                            format!(
                                "Checkpoint for snapshot {:?} is missing serialized case_ir_json",
                                id
                            ),
                        )
                    })?;
                let case: CaseIR = serde_json::from_str(case_json).map_err(|e| {
                    control_error(
                        control_error_code::SNAPSHOT_CORRUPT,
                        format!("Failed to deserialize CaseIR for snapshot {:?}: {e}", id),
                    )
                })?;
                let solve_configs: BTreeMap<u32, SubcaseSolveConfig> = bundle
                    .metadata
                    .tags
                    .get("solve_configs_json")
                    .map(|raw| serde_json::from_str(raw))
                    .transpose()
                    .map_err(|e| {
                        control_error(
                            control_error_code::SNAPSHOT_CORRUPT,
                            format!(
                                "Failed to deserialize solve_configs for snapshot {:?}: {e}",
                                id
                            ),
                        )
                    })?
                    .unwrap_or_default();

                let node = self.nodes.get_mut(&id).expect("node exists");
                let case_arc = Arc::new(case);
                node.state_bag.insert(
                    SLOT_MODEL_MESH,
                    Arc::new(MeshArtifact::new(Arc::clone(&case_arc.mesh))),
                );
                node.case = Some(case_arc);
                node.solve_configs = solve_configs;
                node.field_buffers = bundle.buffers;
                node.last_result = None;
                node.state = SnapshotStorageState::Resident;
                Ok(())
            }
        }
    }

    /// Spills or releases a single unpinned resident snapshot node.
    fn spill_or_evict_node(&mut self, id: SnapshotId) -> KernelResult<SnapshotStorageState> {
        let node = self.nodes.get_mut(&id).ok_or_else(|| {
            control_error(
                control_error_code::SNAPSHOT_NOT_FOUND,
                format!("Snapshot {:?} not found", id),
            )
        })?;

        if node.pinned || node.retention == RetentionPolicy::Pinned || id == self.current {
            return Ok(node.state);
        }
        if node.state != SnapshotStorageState::Resident {
            return Ok(node.state);
        }

        if let Some(store) = &self.checkpoint_store {
            let mut tags = node.tags.clone();
            if let Some(case) = &node.case {
                let case_json = serde_json::to_string(case.as_ref()).map_err(|e| {
                    control_error(
                        control_error_code::SNAPSHOT_CORRUPT,
                        format!("Failed to serialize CaseIR while spilling snapshot {:?}: {e}", id),
                    )
                })?;
                tags.insert("case_ir_json".to_string(), case_json);
            }
            let cfg_json = serde_json::to_string(&node.solve_configs).map_err(|e| {
                control_error(
                    control_error_code::SNAPSHOT_CORRUPT,
                    format!(
                        "Failed to serialize solve_configs while spilling snapshot {:?}: {e}",
                        id
                    ),
                )
            })?;
            tags.insert("solve_configs_json".to_string(), cfg_json);

            let bundle = CheckpointBundle {
                metadata: CheckpointMetadata {
                    snapshot_id: node.id,
                    parent_id: node.parent_id,
                    branch_id: node.branch_id.clone(),
                    label: node.message.clone(),
                    versions: Some(node.versions),
                    retention: node.retention,
                    created_at_ms: node.created_at_ms,
                    tags,
                    buffers: Vec::new(),
                },
                buffers: node.field_buffers.clone(),
            };
            store.save(&bundle)?;

            node.case = None;
            node.field_buffers.clear();
            node.last_result = None;
            node.other_result = None;
            node.state_bag.clear();
            node.state = SnapshotStorageState::SpilledToDisk {
                checkpoint_id: node.id,
            };
        } else {
            node.case = None;
            node.field_buffers.clear();
            node.last_result = None;
            node.other_result = None;
            node.state_bag.clear();
            node.state = SnapshotStorageState::Evicted;
        }

        Ok(node.state)
    }

    /// Enforces `RetentionPolicy::KeepLast(k)` and `Budget.max_memory_mb` (or byte override):
    /// 1. Enforces `KeepLast(k)` window on unpinned non-current snapshots.
    /// 2. If memory still exceeds budget, evicts rebuildable `SolverCache` entries FIRST.
    /// 3. If memory STILL exceeds budget, spills (via `DirectoryCheckpointStore`) or releases
    ///    oldest unpinned non-current snapshots until within budget.
    pub fn enforce_governance(
        &mut self,
        budget: &Budget,
        solver_cache: &SolverCache,
    ) -> KernelResult<MemoryUsageReport> {
        // Step 1: Enforce RetentionPolicy::KeepLast(k) window if active.
        if let RetentionPolicy::KeepLast(keep) = self.default_retention {
            let unpinned_resident: Vec<SnapshotId> = self
                .insertion_order
                .iter()
                .copied()
                .filter(|&sid| {
                    self.nodes.get(&sid).is_some_and(|n| {
                        n.state == SnapshotStorageState::Resident
                            && !n.pinned
                            && n.retention != RetentionPolicy::Pinned
                            && sid != self.current
                    })
                })
                .collect();
            if unpinned_resident.len() > keep {
                let to_drop = unpinned_resident.len() - keep;
                for &sid in &unpinned_resident[..to_drop] {
                    self.spill_or_evict_node(sid)?;
                }
            }
        }

        let limit_bytes = self.memory_limit_bytes_override.or_else(|| {
            budget
                .max_memory_mb
                .map(|mb| (mb as usize).saturating_mul(1024 * 1024))
        });

        let Some(limit) = limit_bytes else {
            return Ok(self.memory_usage(solver_cache));
        };

        let mut report = self.memory_usage(solver_cache);
        if report.total_bytes <= limit {
            return Ok(report);
        }

        // Step 2: Evict rebuildable SolverCache FIRST (§3.4).
        if report.rebuildable_cache_bytes > 0 {
            solver_cache.evict_all();
            report = self.memory_usage(solver_cache);
            if report.total_bytes <= limit {
                return Ok(report);
            }
        }

        // Step 3: Spill to disk or release oldest unpinned non-current snapshots.
        let candidates: Vec<SnapshotId> = self
            .insertion_order
            .iter()
            .copied()
            .filter(|&sid| {
                self.nodes.get(&sid).is_some_and(|n| {
                    n.state == SnapshotStorageState::Resident
                        && !n.pinned
                        && n.retention != RetentionPolicy::Pinned
                        && sid != self.current
                })
            })
            .collect();

        for sid in candidates {
            self.spill_or_evict_node(sid)?;
            report = self.memory_usage(solver_cache);
            if report.total_bytes <= limit {
                return Ok(report);
            }
        }

        // If memory still exceeds limit after evicting all caches and unpinned snapshots, report BudgetExhausted.
        if report.total_bytes > limit {
            return Err(DiagnosticError::new(
                ErrorDomain::BUDGET,
                ErrorCode::BUDGET_EXHAUSTED,
                format!(
                    "Memory usage {} bytes still exceeds limit {} bytes after evicting rebuildable caches and all unpinned snapshots",
                    report.total_bytes, limit
                ),
            )
            .with_context_usize("used_bytes", report.total_bytes)
            .with_context_usize("limit_bytes", limit));
        }

        Ok(report)
    }

    /// Forks a new child snapshot from `parent_id` and switches `current` to the fork.
    pub fn fork(
        &mut self,
        parent_id: SnapshotId,
        branch_id: impl Into<String>,
        message: impl Into<String>,
    ) -> KernelResult<SnapshotId> {
        self.ensure_resident(parent_id)?;
        let parent = self.nodes.get(&parent_id).expect("parent resident").clone();
        let case = parent.case.expect("resident node has CaseIR");
        let new_id = self.commit_child(
            parent_id,
            branch_id,
            parent.versions,
            message,
            case,
            parent.solve_configs,
            parent.field_buffers,
            parent.last_result,
            None,
        )?;
        self.current = new_id;
        Ok(new_id)
    }

    /// Rolls back `current` to `target_id` (reloading from disk if spilled; explicit error if
    /// evicted or missing — NEVER silently falling back to another snapshot!).
    pub fn rollback(&mut self, target_id: SnapshotId) -> KernelResult<SnapshotId> {
        self.ensure_resident(target_id)?;
        self.current = target_id;
        Ok(target_id)
    }
}

static SESSION_ID_SEQ: AtomicU64 = AtomicU64::new(1);

struct TeeEventSink {
    sinks: Vec<Arc<dyn EventSink>>,
}

impl EventSink for TeeEventSink {
    fn emit(&self, event: Event) {
        for sink in &self.sinks {
            sink.emit(event.clone());
        }
    }

    fn flush(&self) -> KernelResult<()> {
        for sink in &self.sinks {
            sink.flush()?;
        }
        Ok(())
    }
}

/// Summary of the most recent failed or rejected solve attempt on a `ControlSession`.
///
/// Stored for diagnostics without mutating the active snapshot's accepted `solve_configs` or
/// `last_result`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailedAttemptSummary {
    pub attempt_id: u64,
    pub snapshot_id: SnapshotId,
    pub subcases: Vec<u32>,
    pub attempted_configs: BTreeMap<u32, SubcaseSolveConfig>,
    pub error_code: String,
    pub error_message: String,
}

/// Unified stateful control-plane session owning `SnapshotTree`, `EntityRegistry`,
/// `SolverCache`, `Budget`, optional `EventSink`, and optional `SqliteSessionStore`.
pub struct ControlSession {
    session_id: String,
    tree: SnapshotTree,
    registry: EntityRegistry,
    solver_cache: Arc<SolverCache>,
    default_solve_config: SubcaseSolveConfig,
    budget: Budget,
    event_sink: Option<Arc<dyn EventSink>>,
    sqlite_store: Option<Arc<SqliteSessionStore>>,
    control_event_seq: AtomicU64,
    next_attempt_id: AtomicU64,
    last_failed_attempt: Option<FailedAttemptSummary>,
    pub(crate) recovery_anchor: Option<crate::fem_nonlinear::RecoveryAnchor>,
}

impl ControlSession {
    /// Creates a new `ControlSession` initialized with a pinned root snapshot of `base_case`.
    pub fn new(base_case: CaseIR) -> KernelResult<Self> {
        base_case.validate()?;
        let mut default_solve_config = SubcaseSolveConfig::default();
        if base_case.auto_spc == Some(true) {
            default_solve_config.enable_auto_spc = true;
            default_solve_config.auto_spc_tol = base_case.auto_spc_eps.unwrap_or(1e-8);
        }
        let registry = EntityRegistry::from_case(&base_case);
        let tree = SnapshotTree::new(base_case, "initial base model", RetentionPolicy::KeepAll);
        let seq = SESSION_ID_SEQ.fetch_add(1, Ordering::Relaxed);
        let session_id = format!("sess_{}_{}_{}", now_epoch_ms(), std::process::id(), seq);
        Ok(Self {
            session_id,
            tree,
            registry,
            solver_cache: Arc::new(SolverCache::new()),
            default_solve_config,
            budget: Budget::default(),
            event_sink: None,
            sqlite_store: None,
            control_event_seq: AtomicU64::new(1),
            next_attempt_id: AtomicU64::new(1),
            last_failed_attempt: None,
            recovery_anchor: None,
        })
    }

    /// Returns the most recent failed or rejected solve attempt, if any.
    pub fn last_failed_attempt(&self) -> Option<&FailedAttemptSummary> {
        self.last_failed_attempt.as_ref()
    }

    /// Allocates a new monotonic solve attempt identifier for transactional commit tracking.
    pub fn allocate_attempt_id(&self) -> u64 {
        self.next_attempt_id.fetch_add(1, Ordering::AcqRel)
    }

    /// Returns the default `SubcaseSolveConfig` configured on this session.
    pub fn default_solve_config(&self) -> &SubcaseSolveConfig {
        &self.default_solve_config
    }

    /// Returns the attached `EventSink`, if any.
    pub fn event_sink(&self) -> Option<&dyn EventSink> {
        self.event_sink.as_deref()
    }

    /// Records a failed or rejected solve attempt WITHOUT mutating active snapshot
    /// `solve_configs` or accepted `last_result` (P0-2 transactional isolation).
    pub fn record_failed_attempt(
        &mut self,
        attempt_id: u64,
        subcases: Vec<u32>,
        attempted_configs: BTreeMap<u32, SubcaseSolveConfig>,
        err: &DiagnosticError,
    ) {
        self.last_failed_attempt = Some(FailedAttemptSummary {
            attempt_id,
            snapshot_id: self.tree.current_id(),
            subcases,
            attempted_configs,
            error_code: err.code.as_str().to_string(),
            error_message: err.message.clone(),
        });
    }

    /// Validate and persist the candidate before changing any observable session state.
    #[allow(clippy::too_many_arguments)]
    fn publish_snapshot(
        &mut self,
        mut candidate: SnapshotTree,
        actor: &str,
        kind: &str,
        summary: &str,
        metrics: &serde_json::Value,
        payload: &serde_json::Value,
        mutation: Option<(&str, &serde_json::Value, &serde_json::Value)>,
    ) -> KernelResult<()> {
        candidate.enforce_governance(&self.budget, &self.solver_cache)?;
        if let Some(store) = &self.sqlite_store {
            let node = candidate.current();
            let key = self.db_snapshot_id(node.id);
            let parent = node.parent_id.map(|p| self.db_snapshot_id(p));
            store.transaction(|tx| {
                tx.record_snapshot(&self.session_id, &key, parent.as_deref(),
                    &node.message, &json!(node.versions), node.pinned, metrics)?;
                if let Some((target, change, preview)) = mutation {
                    tx.record_mutation(&self.session_id, target, change, preview,
                        parent.as_deref(), Some(&key))?;
                }
                tx.record_interaction(&self.session_id, actor, kind, summary, payload, Some(&key))?;
                Ok(())
            })?;
        }
        self.tree = candidate;
        Ok(())
    }

    fn execute_nonstatic_attempt(
        &mut self,
        spec: &crate::workflow::WorkflowSpec,
        mut state: StateBag,
        cancel: &CancellationToken,
        subcases: &[u32],
    ) -> KernelResult<crate::workflow::WorkflowRunReport> {
        let attempt_id = self.allocate_attempt_id();
        state.insert(crate::sol_ops::SLOT_NONSTATIC_ATTEMPT_ID, Arc::new(AttemptIdArtifact {
            attempt_id, start_instant: std::time::Instant::now(),
        }));
        PortableExecutor::new().execute_on_session_with_state(self, spec, state, None, Some(cancel))
            .inspect_err(|err| {
                self.record_failed_attempt(attempt_id, subcases.to_vec(), BTreeMap::new(), err);
            })
    }

    pub(crate) fn commit_artifact(
        &mut self, attempt_id: Option<u64>, slot: &'static str, artifact: Arc<dyn StateArtifact>, metrics: &mut serde_json::Value,
    ) -> KernelResult<()> {
        let id = attempt_id.unwrap_or_else(|| self.allocate_attempt_id());
        let mut staged = self.tree.staged();
        let node = staged.get_mut(staged.current_id()).expect("active snapshot");
        if let Some((_, previous)) = node.other_result {
            node.state_bag.remove(previous);
        }
        node.last_result = None;
        node.field_buffers.clear();
        node.other_result = Some((id, slot));
        node.state_bag.insert_dyn(slot, artifact);
        metrics["attempt_id"] = json!(id);
        self.publish_snapshot(staged, "solver", slot, &format!("Solved {slot} attempt #{id}"),
            metrics, metrics, None)
    }

    /// Atomically commits a verified `Sol101RunResult` onto the active snapshot with monotonic
    /// `attempt_id`, `effective_configs`, `field_buffers`, memory governance, telemetry, and SQLite.
    pub fn commit_sol101_attempt(
        &mut self,
        attempt_id: u64,
        mut result: Sol101RunResult,
    ) -> KernelResult<Arc<Sol101RunResult>> {
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;

        result.attempt_id = attempt_id;
        for sc in result.subcases.values_mut() {
            sc.attempt_id = attempt_id;
        }

        let mut all_bufs = Vec::new();
        for sc in result.subcases.values() {
            all_bufs.extend(sc.field_buffers());
        }
        let res_arc = Arc::new(result);
        let mut staged = self.tree.staged();
        let node = staged.get_mut(cur_id).expect("resident active snapshot");
        if let Some((_, slot)) = node.other_result.take() {
            node.state_bag.remove(slot);
        }
        node.solve_configs.extend(res_arc.effective_configs.clone());
        node.field_buffers = all_bufs;
        node.last_result = Some(Arc::clone(&res_arc));
        let metrics = summarize_sol101_metrics(&res_arc);
        self.publish_snapshot(staged, "solver", "solve_sol101", &format!(
            "Solved SOL 101 on snapshot #{} attempt #{} ({} subcase(s), {:.2} ms)",
            cur_id.0, attempt_id, res_arc.subcases.len(), res_arc.elapsed_ms,
        ), &metrics, &metrics, None)?;
        self.emit_control_event(
            "solve_sol101",
            json!({
                "node_id": format!("snap_{}", cur_id.0),
                "snapshot_id": cur_id.0,
                "attempt_id": attempt_id,
                "metrics": metrics,
            }),
        );
        Ok(res_arc)
    }

    /// Returns the accepted SOL 101 result on the active snapshot, if any.
    pub fn last_result(&self) -> Option<&Arc<Sol101RunResult>> {
        self.tree.current().last_result.as_ref()
    }

    /// Returns this session's unique identifier.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Returns the attached `SqliteSessionStore`, if any.
    pub fn sqlite_store(&self) -> Option<&Arc<SqliteSessionStore>> {
        self.sqlite_store.as_ref()
    }

    /// Opens (or creates) a local SQLite database at `path` and attaches it to this session.
    ///
    /// Once attached, the session automatically persists session creation, snapshots,
    /// mutations (with preview diffs and before/after snapshot IDs), forks, rollbacks,
    /// `solve_sol101` / `batch_evaluate` telemetry events, and `evaluate_target` reports.
    pub fn attach_sqlite_store(
        &mut self,
        path: impl AsRef<Path>,
    ) -> KernelResult<Arc<SqliteSessionStore>> {
        let store = Arc::new(SqliteSessionStore::open(path)?);
        self.attach_existing_sqlite_store(Arc::clone(&store))?;
        Ok(store)
    }

    /// Attaches an already-opened `SqliteSessionStore` (e.g. shared or in-memory) to this session.
    pub fn attach_existing_sqlite_store(
        &mut self,
        store: Arc<SqliteSessionStore>,
    ) -> KernelResult<()> {
        let (model_name, metadata) = match self.current_case() {
            Ok(case) => (
                case.name.clone(),
                json!({
                    "num_nodes": case.mesh.num_nodes(),
                    "num_elements": case.mesh.num_elements(),
                    "units_tag": case.mesh.units_tag,
                    "max_threads": self.budget.max_threads,
                }),
            ),
            Err(_) => (
                "unknown".to_string(),
                json!({ "max_threads": self.budget.max_threads }),
            ),
        };

        store.record_session(&self.session_id, &model_name, &metadata)?;

        // Backfill all snapshots currently present in the SnapshotTree (including root snapshot).
        for &sid in self.tree.snapshot_ids() {
            if let Some(node) = self.tree.get(sid) {
                let metrics = node
                    .last_result
                    .as_deref()
                    .map(summarize_sol101_metrics)
                    .unwrap_or_else(|| json!({}));
                let version_json = serde_json::to_value(node.versions).unwrap_or_else(|_| json!({}));
                let snap_key = self.db_snapshot_id(node.id);
                let parent_key = node.parent_id.map(|p| self.db_snapshot_id(p));
                store.record_snapshot(
                    &self.session_id,
                    &snap_key,
                    parent_key.as_deref(),
                    &node.message,
                    &version_json,
                    node.pinned,
                    &metrics,
                )?;
            }
        }

        let cur_snap_key = self.db_snapshot_id(self.tree.current_id());
        store.record_interaction(
            &self.session_id,
            "system",
            "session_created",
            &format!("Session {} attached for model '{}'", self.session_id, model_name),
            &metadata,
            Some(&cur_snap_key),
        )?;

        let sqlite_sink: Arc<dyn EventSink> =
            Arc::new(store.event_sink(self.session_id.clone())?);
        self.event_sink = match self.event_sink.take() {
            Some(existing) => Some(Arc::new(TeeEventSink {
                sinks: vec![existing, sqlite_sink],
            })),
            None => Some(sqlite_sink),
        };
        self.sqlite_store = Some(store);
        Ok(())
    }

    /// Records a structured interaction in the attached SQLite store (no-op returning `Ok(None)`
    /// if no SQLite store is attached).
    pub fn record_interaction(
        &self,
        actor: &str,
        kind: &str,
        summary: &str,
        payload: serde_json::Value,
    ) -> KernelResult<Option<i64>> {
        let Some(store) = &self.sqlite_store else {
            return Ok(None);
        };
        let cur_snap = self.db_snapshot_id(self.tree.current_id());
        let id = store.record_interaction(
            &self.session_id,
            actor,
            kind,
            summary,
            &payload,
            Some(&cur_snap),
        )?;
        Ok(Some(id))
    }

    fn db_snapshot_id(&self, id: SnapshotId) -> String {
        format!("{}:snap_{}", self.session_id, id.0)
    }

    fn record_snapshot_in_sqlite(
        &self,
        snapshot_id: SnapshotId,
        metrics: serde_json::Value,
    ) -> KernelResult<()> {
        let Some(store) = &self.sqlite_store else {
            return Ok(());
        };
        if let Some(node) = self.tree.get(snapshot_id) {
            let snap_key = self.db_snapshot_id(node.id);
            let parent_key = node.parent_id.map(|p| self.db_snapshot_id(p));
            let version_json = serde_json::to_value(node.versions).unwrap_or_else(|_| json!({}));
            store.record_snapshot(
                &self.session_id,
                &snap_key,
                parent_key.as_deref(),
                &node.message,
                &version_json,
                node.pinned,
                &metrics,
            )?;
        }
        Ok(())
    }

    fn emit_control_event(&self, kind: &str, payload: serde_json::Value) {
        if let Some(sink) = &self.event_sink {
            let seq = self.control_event_seq.fetch_add(1, Ordering::Relaxed);
            sink.emit(Event {
                seq,
                timestamp_ms: now_epoch_ms(),
                source: "control.session".to_string(),
                kind: EventKind::Custom {
                    kind: kind.to_string(),
                    payload,
                },
            });
        }
    }

    pub fn with_budget(mut self, budget: Budget) -> Self {
        self.budget = budget;
        self
    }

    pub fn with_retention(mut self, policy: RetentionPolicy) -> Self {
        self.tree.set_default_retention(policy);
        self
    }

    pub fn with_checkpoint_store(mut self, store: DirectoryCheckpointStore) -> Self {
        self.tree.set_checkpoint_store(store);
        self
    }

    pub fn with_default_solve_config(mut self, config: SubcaseSolveConfig) -> Self {
        self.default_solve_config = config;
        self
    }

    pub fn with_event_sink(mut self, sink: Arc<dyn EventSink>) -> Self {
        self.event_sink = Some(sink);
        self
    }

    pub fn set_budget(&mut self, budget: Budget) {
        self.budget = budget;
    }

    pub fn budget(&self) -> &Budget {
        &self.budget
    }

    pub fn set_memory_limit_bytes_override(&mut self, limit_bytes: Option<usize>) {
        self.tree.set_memory_limit_bytes_override(limit_bytes);
    }

    pub fn tree(&self) -> &SnapshotTree {
        &self.tree
    }

    pub fn tree_mut(&mut self) -> &mut SnapshotTree {
        &mut self.tree
    }

    pub fn registry(&self) -> &EntityRegistry {
        &self.registry
    }

    pub fn registry_mut(&mut self) -> &mut EntityRegistry {
        &mut self.registry
    }

    pub fn solver_cache(&self) -> &SolverCache {
        &self.solver_cache
    }

    pub fn current_snapshot_id(&self) -> SnapshotId {
        self.tree.current_id()
    }

    pub fn current_versions(&self) -> VersionChain {
        self.tree.current().versions
    }

    pub fn current_case(&self) -> KernelResult<&CaseIR> {
        self.tree
            .current()
            .case
            .as_deref()
            .ok_or_else(|| {
                control_error(
                    control_error_code::SNAPSHOT_EVICTED,
                    "Current snapshot CaseIR is not resident",
                )
            })
    }

    /// Registers a dynamic business alias (e.g. `"边界条件A"`) on an entity.
    pub fn register_alias(
        &mut self,
        kind: EntityKind,
        selector: &EntitySelector,
        alias: impl Into<String>,
    ) -> KernelResult<()> {
        self.registry.register_alias(kind, selector, alias)
    }

    /// Builds a compact low-token `ModelCatalog` for the active snapshot.
    pub fn catalog(&self) -> KernelResult<ModelCatalog> {
        let case = self.current_case()?;
        Ok(ModelCatalog::from_case(case, &self.registry))
    }

    /// Runs Auto-Solve preflight analysis on the active snapshot against `self.budget` (§8.3 #3).
    pub fn preflight(&self) -> KernelResult<PreflightReport> {
        let case = self.current_case()?;
        Ok(preflight_analyze(case, &self.budget))
    }

    /// Inserts a typed `StateArtifact` into the active snapshot's `StateBag`.
    pub fn insert_state_artifact<T: StateArtifact + 'static>(
        &mut self,
        slot: impl Into<String>,
        artifact: Arc<T>,
    ) -> KernelResult<()> {
        let cur = self.tree.current_id();
        self.tree.insert_state_artifact(cur, slot, artifact)
    }

    /// Retrieves a typed `StateArtifact` from the active snapshot's `StateBag`.
    pub fn get_state_artifact<T: StateArtifact + 'static>(&self, slot: &str) -> Option<&T> {
        self.tree.get_state_artifact::<T>(self.tree.current_id(), slot)
    }

    /// Returns deduplicated memory usage across `SnapshotTree` and `SolverCache`.
    pub fn memory_usage(&self) -> MemoryUsageReport {
        let mut report = self.tree.memory_usage(&self.solver_cache);
        if let Some(anchor) = &self.recovery_anchor {
            report.total_bytes = report.total_bytes.saturating_add(anchor.estimated_bytes);
        }
        report
    }

    /// Manually triggers memory governance enforcement.
    pub fn enforce_memory_budget(&mut self) -> KernelResult<MemoryUsageReport> {
        self.tree
            .enforce_governance(&self.budget, &self.solver_cache)
    }

    /// Commits a child snapshot with updated nodal temperatures (`ThermalLoadSet`) while keeping
    /// the underlying `Arc<MeshIR>` structurally shared and bumping `rhs_version` ONLY so direct
    /// stiffness symbolic/numeric factorizations remain reusable across coupled FVM->FEM steps!
    pub fn apply_nodal_temperatures(
        &mut self,
        thermal_set_id: u32,
        nodal_temps: BTreeMap<kits::variational::NodeId, f64>,
        default_temp: Option<f64>,
        bind_subcases: bool,
        message: impl Into<String>,
    ) -> KernelResult<SnapshotId> {
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;
        let cur_node = self.tree.get(cur_id).expect("resident").clone();
        let base_case = cur_node.case.as_deref().ok_or_else(|| {
            control_error(
                control_error_code::SNAPSHOT_EVICTED,
                "Current snapshot CaseIR is not resident",
            )
        })?;
        let mut next_case = base_case.clone();
        next_case.thermal_load_sets.insert(
            thermal_set_id,
            kits::variational::ThermalLoadSet {
                id: thermal_set_id,
                name: format!("coupled_temp_{thermal_set_id}"),
                default_temp,
                nodal_temps,
                shell_temp_gradients: BTreeMap::new(),
            },
        );
        if bind_subcases {
            if let kits::variational::AnalysisSequence::IndependentCases(ref mut cases) =
                next_case.analysis
            {
                for lc in cases.iter_mut() {
                    lc.temp_load_set_id = Some(thermal_set_id);
                }
            }
        }
        next_case.validate()?;
        let next_versions = cur_node.versions.bump_rhs_only();
        let msg = message.into();
        let mut staged = self.tree.staged();
        let next_id = staged.commit_child(
            cur_id,
            cur_node.branch_id.clone(),
            next_versions,
            msg.clone(),
            Arc::new(next_case),
            cur_node.solve_configs,
            Vec::new(),
            None,
            None,
        )?;
        staged.current = next_id;
        self.publish_snapshot(
            staged,
            "control",
            "apply_nodal_temperatures",
            &format!("Applied nodal temperature set #{thermal_set_id} -> snapshot #{}", next_id.0),
            &json!({ "thermal_set_id": thermal_set_id }),
            &json!({ "message": msg }),
            None,
        )?;
        Ok(next_id)
    }

    /// Commits an explicit child snapshot of the current HEAD with `message` and switches HEAD to it.
    pub fn snapshot(&mut self, message: impl Into<String>) -> KernelResult<SnapshotId> {
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;
        let cur_node = self.tree.get(cur_id).expect("resident").clone();
        let case = cur_node.case.expect("resident has CaseIR");
        let msg = message.into();
        let mut staged = self.tree.staged();
        let new_id = staged.commit_child(
            cur_id,
            cur_node.branch_id.clone(),
            cur_node.versions,
            msg.clone(),
            case,
            cur_node.solve_configs,
            cur_node.field_buffers,
            cur_node.last_result.clone(),
            None,
        )?;
        staged.current = new_id;
        let metrics = cur_node
            .last_result
            .as_deref()
            .map(summarize_sol101_metrics)
            .unwrap_or_else(|| json!({}));
        self.publish_snapshot(staged,
            "control",
            "snapshot",
            &format!("Committed snapshot #{}: {}", new_id.0, msg),
            &metrics, &json!({
                "parent_snapshot_id": cur_id.0,
                "snapshot_id": new_id.0,
                "branch_id": cur_node.branch_id,
                "message": msg,
            }), None,
        )?;
        Ok(new_id)
    }

    /// Forks a new child snapshot from `snapshot_id` and switches HEAD to the new child.
    pub fn fork(
        &mut self,
        snapshot_id: SnapshotId,
        branch_id: impl Into<String>,
        message: impl Into<String>,
    ) -> KernelResult<SnapshotId> {
        let branch = branch_id.into();
        let msg = message.into();
        let mut staged = self.tree.staged();
        let id = staged.fork(snapshot_id, branch.clone(), msg.clone())?;
        let metrics = staged
            .get(id)
            .and_then(|n| n.last_result.as_deref())
            .map(summarize_sol101_metrics)
            .unwrap_or_else(|| json!({}));
        self.publish_snapshot(staged,
            "control",
            "fork",
            &format!(
                "Forked snapshot #{} from #{} on branch '{}': {}",
                id.0, snapshot_id.0, branch, msg
            ),
            &metrics, &json!({
                "parent_snapshot_id": snapshot_id.0,
                "snapshot_id": id.0,
                "branch_id": branch,
                "message": msg,
            }), None,
        )?;
        if let Some(case) = self.tree.current().case.clone() {
            self.registry.sync_from_case(&case);
        }
        Ok(id)
    }

    /// Rolls back HEAD to `snapshot_id` (reloading from checkpoint store if spilled;
    /// explicit error if evicted or missing).
    pub fn rollback(&mut self, snapshot_id: SnapshotId) -> KernelResult<SnapshotId> {
        let prev_id = self.tree.current_id();
        let id = self.tree.rollback(snapshot_id)?;
        if let Some(case) = self.tree.current().case.clone() {
            self.registry.sync_from_case(&case);
        }
        self.record_interaction(
            "control",
            "rollback",
            &format!("Rolled back HEAD from snapshot #{} to #{}", prev_id.0, id.0),
            json!({
                "before_snapshot_id": prev_id.0,
                "after_snapshot_id": id.0,
            }),
        )?;
        Ok(id)
    }

    /// Read-only dry-run impact preview of `mutation` on the active snapshot.
    pub fn preview_mutation(&self, mutation: &ModelMutation) -> KernelResult<MutationPreview> {
        let node = self.tree.current();
        let case = node.case.as_deref().ok_or_else(|| {
            control_error(
                control_error_code::SNAPSHOT_EVICTED,
                "Active snapshot CaseIR is not resident",
            )
        })?;
        preview_case_mutation(
            case,
            &node.solve_configs,
            &self.default_solve_config,
            &self.registry,
            mutation,
        )
    }

    /// Transactionally applies `mutation` to the active snapshot, bumps `VersionChain`,
    /// commits a new child `SnapshotId`, and enforces memory governance.
    pub fn apply_mutation(
        &mut self,
        mutation: ModelMutation,
        message: impl Into<String>,
    ) -> KernelResult<(SnapshotId, MutationPreview)> {
        let cur_id = self.tree.current_id();
        self.apply_mutation_on(cur_id, None, mutation, message)
    }

    /// Transactionally applies `mutation` on an explicit `base_snapshot`, committing a child
    /// snapshot (optionally on a new `branch_id`) and switching HEAD to it.
    pub fn apply_mutation_on(
        &mut self,
        base_snapshot: SnapshotId,
        branch_override: Option<String>,
        mutation: ModelMutation,
        message: impl Into<String>,
    ) -> KernelResult<(SnapshotId, MutationPreview)> {
        self.tree.ensure_resident(base_snapshot)?;
        let base_node = self.tree.get(base_snapshot).expect("resident").clone();
        let base_case = base_node.case.as_deref().expect("resident has CaseIR");

        let (new_case, new_configs, new_versions, preview) = apply_case_mutation(
            base_case,
            &base_node.solve_configs,
            &self.default_solve_config,
            base_node.versions,
            &self.registry,
            &mutation,
        )?;

        let branch = branch_override.unwrap_or(base_node.branch_id);
        let msg = message.into();
        let new_case_arc = Arc::new(new_case);
        let mut staged = self.tree.staged();
        let new_id = staged.commit_child(
            base_snapshot, branch.clone(), new_versions, msg.clone(),
            Arc::clone(&new_case_arc), new_configs, Vec::new(), None, None,
        )?;
        staged.current = new_id;
        let target = format_mutation_target(&mutation);
        let change = json!(mutation);
        let diff = json!(preview);
        self.publish_snapshot(staged, "control", "apply_mutation",
            &format!("Applied mutation on '{target}' (#{} -> #{}): {msg}", base_snapshot.0, new_id.0),
            &json!({}), &json!({
                "target": target, "message": msg, "branch_id": branch,
                "before_snapshot_id": base_snapshot.0, "after_snapshot_id": new_id.0,
                "mutation": change, "preview": diff,
            }), Some((&target, &change, &diff)))?;
        self.registry.sync_from_case(&new_case_arc);

        Ok((new_id, preview))
    }

    /// Solves SOL 101 on the active snapshot (using `SolverCache` and cooperative cancellation),
    /// attaches resulting `FieldBuffer`s to the active snapshot, and enforces memory governance.
    pub fn solve_sol101(
        &mut self,
        subcase_ids: Option<&[u32]>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<Arc<Sol101RunResult>> {
        self.solve_sol101_with_configs(subcase_ids, None, cancel)
    }

    /// Executes `SOL 103` (Real Normal Modes) on the active snapshot via the canonical
    /// embedded `sol_103.workflow.json` executed on `PortableExecutor` (§8.5).
    pub fn solve_sol103(
        &mut self,
        subcase_ids: Option<&[u32]>,
        config: Option<&Sol103Config>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<Arc<Sol103RunResult>> {
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;
        let spec = builtin_sol_workflow_with_subcases(
            kits::variational::SolutionType::NormalModes103,
            subcase_ids.map(|s| s.to_vec()),
        );
        let mut state_bag = StateBag::new();
        if let Some(cfg) = config {
            state_bag.insert(
                SLOT_SOL103_CONFIG_OVERRIDE,
                Arc::new(Sol103ConfigArtifact(cfg.clone())),
            );
        }
        let default_cancel = CancellationToken::new();
        let cancel_ref = cancel.unwrap_or(&default_cancel);
        let report = self.execute_nonstatic_attempt(
            &spec, state_bag, cancel_ref, subcase_ids.unwrap_or_default(),
        )?;
        report.last_sol103.ok_or_else(|| {
            control_error(
                control_error_code::UNSOLVED_SNAPSHOT,
                "SOL 103 workflow did not produce a Sol103RunResult",
            )
        })
    }

    /// Executes `SOL 105` (Linear Buckling) on the active snapshot via the canonical
    /// embedded `sol_105.workflow.json` executed on `PortableExecutor` (§8.5).
    pub fn solve_sol105(
        &mut self,
        subcase_ids: Option<&[u32]>,
        config: Option<&Sol105Config>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<Arc<Sol105RunResult>> {
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;
        let spec = builtin_sol_workflow_with_subcases(
            kits::variational::SolutionType::LinearBuckling105,
            subcase_ids.map(|s| s.to_vec()),
        );
        let mut state_bag = StateBag::new();
        if let Some(cfg) = config {
            state_bag.insert(
                SLOT_SOL105_CONFIG_OVERRIDE,
                Arc::new(Sol105ConfigArtifact(cfg.clone())),
            );
        }
        let default_cancel = CancellationToken::new();
        let cancel_ref = cancel.unwrap_or(&default_cancel);
        let report = self.execute_nonstatic_attempt(
            &spec, state_bag, cancel_ref, subcase_ids.unwrap_or_default(),
        )?;
        report.last_sol105.ok_or_else(|| {
            control_error(
                control_error_code::UNSOLVED_SNAPSHOT,
                "SOL 105 workflow did not produce a Sol105RunResult",
            )
        })
    }

    /// Last retained converged state of a failed standard SOL 106 increment.
    pub fn last_sol106_recovery_anchor(&self) -> Option<&crate::fem_nonlinear::RecoveryAnchor> {
        self.recovery_anchor.as_ref()
    }

    pub(crate) fn anchor_budget(&self) -> usize {
        let limit = self.tree.memory_limit_bytes_override.or_else(|| {
            self.budget().max_memory_mb.map(|mb| (mb as usize).saturating_mul(1024 * 1024))
        });
        crate::fem_nonlinear::DEFAULT_ANCHOR_BYTES.min(
            limit.map_or(usize::MAX, |bytes| bytes.saturating_sub(self.memory_usage().total_bytes))
        )
    }

    /// Executes `SOL 106` (Material Nonlinear Static) on the active snapshot via the canonical
    /// embedded `sol_106.workflow.json` executed on `PortableExecutor` (§8.5).
    pub fn solve_sol106(
        &mut self,
        config: Option<&Sol106Config>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<Arc<Sol106RunResult>> {
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;
        let spec = builtin_sol_workflow_with_subcases(
            kits::variational::SolutionType::NonlinearStatic106,
            None,
        );
        let mut state_bag = StateBag::new();
        if let Some(cfg) = config {
            state_bag.insert(
                SLOT_SOL106_CONFIG_OVERRIDE,
                Arc::new(Sol106ConfigArtifact(cfg.clone())),
            );
        }
        let owned_token = CancellationToken::with_budget(&self.budget);
        let cancel_ref = cancel.unwrap_or(&owned_token);
        self.recovery_anchor = None;
        let selected = config.and_then(|cfg| cfg.subcase_id);
        let report = self.execute_nonstatic_attempt(&spec, state_bag, cancel_ref, selected.as_slice())?;
        report.last_sol106.ok_or_else(|| {
            control_error(
                control_error_code::UNSOLVED_SNAPSHOT,
                "SOL 106 workflow did not produce a Sol106RunResult",
            )
        })
    }

    /// Executes `SOL 108` (Direct Frequency Response) on the active snapshot via the canonical
    /// embedded `sol_108.workflow.json` executed on `PortableExecutor` (§8.5).
    pub fn solve_sol108(
        &mut self,
        subcase_ids: Option<&[u32]>,
        config: Option<&Sol108Config>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<Arc<Sol108RunResult>> {
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;
        let spec = builtin_sol_workflow_with_subcases(
            kits::variational::SolutionType::DirectFreqResponse108,
            subcase_ids.map(|s| s.to_vec()),
        );
        let mut state_bag = StateBag::new();
        if let Some(cfg) = config {
            state_bag.insert(
                SLOT_SOL108_CONFIG_OVERRIDE,
                Arc::new(Sol108ConfigArtifact(cfg.clone())),
            );
        }
        let default_cancel = CancellationToken::new();
        let cancel_ref = cancel.unwrap_or(&default_cancel);
        let report = self.execute_nonstatic_attempt(
            &spec, state_bag, cancel_ref, subcase_ids.unwrap_or_default(),
        )?;
        report.last_sol108.ok_or_else(|| {
            control_error(
                control_error_code::UNSOLVED_SNAPSHOT,
                "SOL 108 workflow did not produce a Sol108RunResult",
            )
        })
    }

    /// Executes `SOL 111` (Modal Frequency Response) on the active snapshot via the canonical
    /// embedded `sol_111.workflow.json` executed on `PortableExecutor` (§8.5).
    pub fn solve_sol111(
        &mut self,
        subcase_ids: Option<&[u32]>,
        config: Option<&Sol111Config>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<Arc<Sol111RunResult>> {
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;
        let spec = builtin_sol_workflow_with_subcases(
            kits::variational::SolutionType::ModalFreqResponse111,
            subcase_ids.map(|s| s.to_vec()),
        );
        let mut state_bag = StateBag::new();
        if let Some(cfg) = config {
            state_bag.insert(
                SLOT_SOL111_CONFIG_OVERRIDE,
                Arc::new(Sol111ConfigArtifact(cfg.clone())),
            );
        }
        let default_cancel = CancellationToken::new();
        let cancel_ref = cancel.unwrap_or(&default_cancel);
        let report = self.execute_nonstatic_attempt(
            &spec, state_bag, cancel_ref, subcase_ids.unwrap_or_default(),
        )?;
        report.last_sol111.ok_or_else(|| {
            control_error(
                control_error_code::UNSOLVED_SNAPSHOT,
                "SOL 111 workflow did not produce a Sol111RunResult",
            )
        })
    }

    /// Executes `SOL 109` (Direct Transient Response) on the active snapshot via the canonical
    /// embedded `sol_109.workflow.json` executed on `PortableExecutor` (§8.5).
    pub fn solve_sol109(
        &mut self,
        subcase_ids: Option<&[u32]>,
        config: Option<&Sol109Config>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<Arc<Sol109RunResult>> {
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;
        let spec = builtin_sol_workflow_with_subcases(
            kits::variational::SolutionType::DirectTransient109,
            subcase_ids.map(|s| s.to_vec()),
        );
        let mut state_bag = StateBag::new();
        if let Some(cfg) = config {
            state_bag.insert(
                SLOT_SOL109_CONFIG_OVERRIDE,
                Arc::new(Sol109ConfigArtifact(cfg.clone())),
            );
        }
        let default_cancel = CancellationToken::new();
        let cancel_ref = cancel.unwrap_or(&default_cancel);
        let report = self.execute_nonstatic_attempt(
            &spec, state_bag, cancel_ref, subcase_ids.unwrap_or_default(),
        )?;
        report.last_sol109.ok_or_else(|| {
            control_error(
                control_error_code::UNSOLVED_SNAPSHOT,
                "SOL 109 workflow did not produce a Sol109RunResult",
            )
        })
    }

    /// Executes `SOL 112` (Modal Transient Response) on the active snapshot via the canonical
    /// embedded `sol_112.workflow.json` executed on `PortableExecutor` (§8.5).
    pub fn solve_sol112(
        &mut self,
        subcase_ids: Option<&[u32]>,
        config: Option<&Sol112Config>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<Arc<Sol112RunResult>> {
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;
        let spec = builtin_sol_workflow_with_subcases(
            kits::variational::SolutionType::ModalTransient112,
            subcase_ids.map(|s| s.to_vec()),
        );
        let mut state_bag = StateBag::new();
        if let Some(cfg) = config {
            state_bag.insert(
                SLOT_SOL112_CONFIG_OVERRIDE,
                Arc::new(Sol112ConfigArtifact(cfg.clone())),
            );
        }
        let default_cancel = CancellationToken::new();
        let cancel_ref = cancel.unwrap_or(&default_cancel);
        let report = self.execute_nonstatic_attempt(
            &spec, state_bag, cancel_ref, subcase_ids.unwrap_or_default(),
        )?;
        report.last_sol112.ok_or_else(|| {
            control_error(
                control_error_code::UNSOLVED_SNAPSHOT,
                "SOL 112 workflow did not produce a Sol112RunResult",
            )
        })
    }

    /// Transactionally solves SOL 101 on the active snapshot via the canonical embedded
    /// `sol_101.workflow.json` executed on `PortableExecutor` with optional per-subcase candidate
    /// config overrides (`override_configs`) (§8.5).
    ///
    /// - Resolves effective configs WITHOUT mutating `node.solve_configs` beforehand.
    /// - Validates configuration, runs the fine-grained operator DAG, and enforces post-solve
    ///   physical verification.
    /// - ONLY on full success & verification pass: commits `node.solve_configs` (for solved
    ///   subcases), `node.field_buffers`, and `node.last_result` carrying monotonic `attempt_id`
    ///   and `effective_configs`.
    /// - On any failure or rejection: leaves `node.solve_configs` and previously accepted
    ///   `node.last_result` completely intact, recording `last_failed_attempt` for inspection.
    pub fn solve_sol101_with_configs(
        &mut self,
        subcase_ids: Option<&[u32]>,
        override_configs: Option<&BTreeMap<u32, SubcaseSolveConfig>>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<Arc<Sol101RunResult>> {
        let attempt_id = self.allocate_attempt_id();
        let cur_id = self.tree.current_id();
        self.tree.ensure_resident(cur_id)?;
        let node = self.tree.get(cur_id).expect("resident").clone();
        let case = node.case.as_deref().expect("resident CaseIR").clone();

        let mut candidate_configs = node.solve_configs.clone();
        if let Some(overrides) = override_configs {
            for (&sc_id, cfg) in overrides {
                candidate_configs.insert(sc_id, cfg.clone());
            }
        }

        let attempted_subcases: Vec<u32> = match subcase_ids {
            Some(ids) => ids.to_vec(),
            None => match &case.analysis {
                kits::variational::AnalysisSequence::IndependentCases(lcs) => {
                    lcs.iter().map(|c| c.id).collect()
                }
                kits::variational::AnalysisSequence::SequentialSteps(st) => {
                    st.iter().map(|s| s.id).collect()
                }
            },
        };
        let mut attempted_configs = BTreeMap::new();
        for &sc_id in &attempted_subcases {
            let mut cfg = candidate_configs
                .get(&sc_id)
                .cloned()
                .unwrap_or_else(|| self.default_solve_config.clone());
            if candidate_configs.get(&sc_id).is_none()
                && case.auto_spc == Some(true)
                && !cfg.enable_auto_spc
                && matches!(cfg.constraint_method, crate::solver_runner::ConstraintMethod::Elimination)
            {
                cfg.enable_auto_spc = true;
                if let Some(eps) = case.auto_spc_eps {
                    cfg.auto_spc_tol = eps;
                } else if (cfg.auto_spc_tol - 1e-12).abs() <= 1e-24 {
                    cfg.auto_spc_tol = 1e-8;
                }
            }
            if let Err(err) = validate_subcase_solve_config(&cfg) {
                attempted_configs.insert(sc_id, cfg);
                self.record_failed_attempt(attempt_id, attempted_subcases, attempted_configs, &err);
                return Err(err);
            }
            attempted_configs.insert(sc_id, cfg);
        }

        let spec = builtin_sol_workflow_with_subcases(
            kits::variational::SolutionType::Static101,
            subcase_ids.map(|s| s.to_vec()),
        );
        let mut state_bag = StateBag::new();
        state_bag.insert(
            SLOT_SOL101_ATTEMPT_ID,
            Arc::new(AttemptIdArtifact {
                attempt_id,
                start_instant: Instant::now(),
            }),
        );
        state_bag.insert(
            SLOT_SOL101_OVERRIDE_CONFIGS,
            Arc::new(Sol101OverrideConfigsArtifact {
                configs: attempted_configs.clone(),
                strict_override: true,
            }),
        );

        let owned_token = CancellationToken::with_budget(&self.budget);
        let tok = cancel.unwrap_or(&owned_token);

        let executor = PortableExecutor::new();
        match executor.execute_on_session_with_state(self, &spec, state_bag, None, Some(tok)) {
            Ok(report) => report.last_solve.ok_or_else(|| {
                control_error(
                    control_error_code::UNSOLVED_SNAPSHOT,
                    "SOL 101 workflow did not produce a committed Sol101RunResult",
                )
            }),
            Err(err) => {
                self.record_failed_attempt(attempt_id, attempted_subcases, attempted_configs, &err);
                Err(err)
            }
        }
    }

    /// Evaluates the active snapshot's solved subcase against a full-context `GoldenTarget`
    /// and logs the evaluation report to SQLite when attached.
    pub fn evaluate_target(
        &self,
        target: &GoldenTarget,
        subcase_id: Option<u32>,
    ) -> KernelResult<TargetEvalReport> {
        self.evaluate_target_for_step(target, subcase_id, 0)
    }

    /// Evaluates the active snapshot's solved subcase (at explicit `step_id`) against a
    /// full-context `GoldenTarget` and logs the evaluation report to SQLite when attached.
    pub fn evaluate_target_for_step(
        &self,
        target: &GoldenTarget,
        subcase_id: Option<u32>,
        step_id: u32,
    ) -> KernelResult<TargetEvalReport> {
        let cur_id = self.tree.current_id();
        let last = self
            .tree
            .current()
            .last_result
            .as_ref()
            .ok_or_else(|| {
                control_error(
                    control_error_code::UNSOLVED_SNAPSHOT,
                    format!(
                        "Active snapshot {:?} has no SOL 101 result; call solve_sol101 first",
                        cur_id
                    ),
                )
            })?;
        let target_sc_id = subcase_id
            .or_else(|| target.quantities.first().map(|q| q.context.subcase_id))
            .ok_or_else(|| {
                control_error(
                    control_error_code::INVALID_MUTATION,
                    format!(
                        "Cannot infer subcase_id from GoldenTarget '{}'",
                        target.name
                    ),
                )
            })?;
        let sc = last.subcases.get(&target_sc_id).ok_or_else(|| {
            control_error(
                control_error_code::ENTITY_NOT_FOUND,
                format!("Solved subcase {target_sc_id} not found on snapshot {:?}", cur_id),
            )
        })?;

        let report = evaluate_target_for_step(sc, step_id, target)?;
        self.record_evaluation_in_sqlite(Some(cur_id), &report)?;
        Ok(report)
    }

    fn record_evaluation_in_sqlite(
        &self,
        snapshot_id: Option<SnapshotId>,
        report: &TargetEvalReport,
    ) -> KernelResult<()> {
        let Some(store) = &self.sqlite_store else {
            return Ok(());
        };
        let snap_key = snapshot_id.map(|s| self.db_snapshot_id(s));
        let (rmse, max_rel_err) = summarize_target_eval_metrics(report);
        let report_json = serde_json::to_value(report).unwrap_or_else(|_| json!({}));
        store.record_evaluation(
            &self.session_id,
            snap_key.as_deref(),
            &report.target_name,
            report.passed,
            rmse,
            max_rel_err,
            &report_json,
        )?;
        store.record_interaction(
            &self.session_id,
            "evaluator",
            "evaluate_target",
            &format!(
                "Evaluated target '{}': {}",
                report.target_name,
                if report.passed { "PASS" } else { "FAIL" }
            ),
            &json!({
                "target_name": report.target_name,
                "passed": report.passed,
                "rmse": rmse,
                "max_rel_err": max_rel_err,
                "report": report_json,
            }),
            snap_key.as_deref(),
        )?;
        Ok(())
    }

    /// Computes quantitative differences between two solved snapshots for `subcase_id`.
    pub fn diff_snapshots(
        &self,
        snap_a: SnapshotId,
        snap_b: SnapshotId,
        subcase_id: u32,
    ) -> KernelResult<SnapshotDiff> {
        let res_a = self
            .tree
            .get(snap_a)
            .ok_or_else(|| {
                control_error(
                    control_error_code::SNAPSHOT_NOT_FOUND,
                    format!("Snapshot {:?} not found", snap_a),
                )
            })?
            .last_result
            .as_ref()
            .and_then(|r| r.subcases.get(&subcase_id))
            .ok_or_else(|| {
                control_error(
                    control_error_code::UNSOLVED_SNAPSHOT,
                    format!("Snapshot {:?} has no solved result for subcase {subcase_id}", snap_a),
                )
            })?;

        let res_b = self
            .tree
            .get(snap_b)
            .ok_or_else(|| {
                control_error(
                    control_error_code::SNAPSHOT_NOT_FOUND,
                    format!("Snapshot {:?} not found", snap_b),
                )
            })?
            .last_result
            .as_ref()
            .and_then(|r| r.subcases.get(&subcase_id))
            .ok_or_else(|| {
                control_error(
                    control_error_code::UNSOLVED_SNAPSHOT,
                    format!("Snapshot {:?} has no solved result for subcase {subcase_id}", snap_b),
                )
            })?;

        diff_subcase_results(snap_a, res_a, snap_b, res_b)
    }

    /// Executes `branches` in parallel forked from `base_snapshot`, strictly obeying thread budget
    /// `A = min(B, N)`, `threads_per_branch = max(1, N / A)`, and cooperative `CancellationToken` (§3.4).
    pub fn race_parallel(
        &mut self,
        base_snapshot: SnapshotId,
        branches: Vec<BranchSpec>,
        budget: &Budget,
        cancel: &CancellationToken,
    ) -> KernelResult<RaceParallelReport> {
        self.tree.ensure_resident(base_snapshot)?;
        let plan = compute_thread_budget(budget.max_threads, branches.len())?;

        if branches.is_empty() {
            return Ok(RaceParallelReport {
                base_snapshot,
                thread_plan: plan,
                max_observed_concurrent: 0,
                branches: Vec::new(),
            });
        }

        let base_node = self.tree.get(base_snapshot).expect("resident").clone();
        let base_case = base_node.case.expect("resident CaseIR");
        let base_configs = base_node.solve_configs;
        let base_versions = base_node.versions;
        let registry_snapshot = self.registry.clone();
        let default_cfg = self.default_solve_config.clone();
        let shared_cache = Arc::clone(&self.solver_cache);
        let event_sink = self.event_sink.clone();

        let next_idx = AtomicUsize::new(0);
        let active_now = AtomicUsize::new(0);
        let max_observed = AtomicUsize::new(0);

        struct WorkerResult {
            idx: usize,
            outcome: BranchOutcome,
            committed_case: Option<Arc<CaseIR>>,
            committed_configs: BTreeMap<u32, SubcaseSolveConfig>,
            committed_buffers: Vec<FieldBuffer>,
            message: String,
        }

        let collected: Mutex<Vec<WorkerResult>> = Mutex::new(Vec::with_capacity(branches.len()));
        let worker_count = plan.active_branches;
        let threads_per_branch = plan.threads_per_branch;

        std::thread::scope(|scope| {
            for _ in 0..worker_count {
                scope.spawn(|| loop {
                    let idx = next_idx.fetch_add(1, Ordering::AcqRel);
                    if idx >= branches.len() {
                        break;
                    }
                    let spec = &branches[idx];
                    let t0 = Instant::now();

                    if let Err(err) = cancel.check() {
                        collected.lock().unwrap().push(WorkerResult {
                            idx,
                            outcome: BranchOutcome {
                                branch_id: spec.branch_id.clone(),
                                status: TrialStatus::Cancelled,
                                snapshot_id: None,
                                versions: None,
                                result: None,
                                error: Some(err),
                                threads_allocated: threads_per_branch,
                                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            },
                            committed_case: None,
                            committed_configs: BTreeMap::new(),
                            committed_buffers: Vec::new(),
                            message: spec.message.clone(),
                        });
                        continue;
                    }

                    // Track active concurrent workers to guarantee <= plan.active_branches.
                    let prev_active = active_now.fetch_add(1, Ordering::AcqRel) + 1;
                    max_observed.fetch_max(prev_active, Ordering::AcqRel);

                    let run_res = (|| -> KernelResult<(
                        Arc<CaseIR>,
                        BTreeMap<u32, SubcaseSolveConfig>,
                        VersionChain,
                        Option<Arc<Sol101RunResult>>,
                        Vec<FieldBuffer>,
                    )> {
                        let mut cur_case = (*base_case).clone();
                        let mut cur_cfgs = base_configs.clone();
                        let mut cur_vers = base_versions;
                        let mut local_reg = registry_snapshot.clone();

                        for m in &spec.mutations {
                            cancel.check()?;
                            let (nc, ncfgs, nvers, _) = apply_case_mutation(
                                &cur_case,
                                &cur_cfgs,
                                &default_cfg,
                                cur_vers,
                                &local_reg,
                                m,
                            )?;
                            cur_case = nc;
                            cur_cfgs = ncfgs;
                            cur_vers = nvers;
                            local_reg.sync_from_case(&cur_case);
                        }

                        let mut buffers = Vec::new();
                        let res_opt = if spec.solve {
                            cancel.check()?;
                            let branch_attempt_id =
                                self.next_attempt_id.fetch_add(1, Ordering::AcqRel);
                            let mut solved = run_sol101(
                                &cur_case,
                                cur_vers,
                                spec.subcase_ids.as_deref(),
                                &cur_cfgs,
                                &default_cfg,
                                &shared_cache,
                                threads_per_branch,
                                cancel,
                                event_sink.as_deref(),
                            )?;
                            solved.attempt_id = branch_attempt_id;
                            for sc in solved.subcases.values_mut() {
                                sc.attempt_id = branch_attempt_id;
                                buffers.extend(sc.field_buffers());
                            }
                            Some(Arc::new(solved))
                        } else {
                            None
                        };

                        Ok((Arc::new(cur_case), cur_cfgs, cur_vers, res_opt, buffers))
                    })();

                    active_now.fetch_sub(1, Ordering::AcqRel);
                    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

                    match run_res {
                        Ok((case_arc, cfgs, vers, res_opt, bufs)) => {
                            collected.lock().unwrap().push(WorkerResult {
                                idx,
                                outcome: BranchOutcome {
                                    branch_id: spec.branch_id.clone(),
                                    status: TrialStatus::Succeeded,
                                    snapshot_id: None,
                                    versions: Some(vers),
                                    result: res_opt,
                                    error: None,
                                    threads_allocated: threads_per_branch,
                                    elapsed_ms,
                                },
                                committed_case: Some(case_arc),
                                committed_configs: cfgs,
                                committed_buffers: bufs,
                                message: spec.message.clone(),
                            });
                        }
                        Err(err) => {
                            let status = if err.code.as_str() == ErrorCode::BUDGET_EXHAUSTED {
                                TrialStatus::Cancelled
                            } else {
                                TrialStatus::Failed
                            };
                            collected.lock().unwrap().push(WorkerResult {
                                idx,
                                outcome: BranchOutcome {
                                    branch_id: spec.branch_id.clone(),
                                    status,
                                    snapshot_id: None,
                                    versions: None,
                                    result: None,
                                    error: Some(err),
                                    threads_allocated: threads_per_branch,
                                    elapsed_ms,
                                },
                                committed_case: None,
                                committed_configs: BTreeMap::new(),
                                committed_buffers: Vec::new(),
                                message: spec.message.clone(),
                            });
                        }
                    }
                });
            }
        });

        let mut results = collected.into_inner().unwrap();
        results.sort_by_key(|r| r.idx);

        let mut outcomes = Vec::with_capacity(results.len());
        for mut wr in results {
            if wr.outcome.status == TrialStatus::Succeeded {
                if let (Some(case_arc), Some(vers)) = (wr.committed_case, wr.outcome.versions) {
                    let sid = self.tree.commit_child(
                        base_snapshot,
                        wr.outcome.branch_id.clone(),
                        vers,
                        wr.message,
                        case_arc,
                        wr.committed_configs,
                        wr.committed_buffers,
                        wr.outcome.result.clone(),
                        None,
                    )?;
                    wr.outcome.snapshot_id = Some(sid);
                }
            }
            outcomes.push(wr.outcome);
        }

        self.tree
            .enforce_governance(&self.budget, &self.solver_cache)?;

        Ok(RaceParallelReport {
            base_snapshot,
            thread_plan: plan,
            max_observed_concurrent: max_observed.load(Ordering::Acquire),
            branches: outcomes,
        })
    }

    /// Runs K parameter-override candidates in parallel from `base_snapshot`, strictly obeying
    /// thread budget (`A = min(B, N)`, `max(1, N/A)` per candidate) and `CancellationToken`,
    /// reusing valid symbolic/numeric stages via `VersionChain` and capturing fields in
    /// `MemoryProbeSink` (zero disk I/O by default) (§6.2).
    pub fn batch_evaluate(
        &mut self,
        base_snapshot: SnapshotId,
        candidates: Vec<BatchCandidate>,
        target: Option<&GoldenTarget>,
        budget: &Budget,
        cancel: &CancellationToken,
    ) -> KernelResult<TrialTable> {
        self.tree.ensure_resident(base_snapshot)?;
        let ext_ids = self
            .tree
            .get(base_snapshot)
            .and_then(|n| n.case.as_ref())
            .map(|c| c.mesh.external_ids.clone())
            .unwrap_or_default();

        let branches: Vec<BranchSpec> = candidates
            .iter()
            .enumerate()
            .map(|(i, c)| BranchSpec {
                branch_id: format!("trial_{i}_{}", c.label),
                message: format!("batch_evaluate candidate '{}'", c.label),
                mutations: c.mutations.clone(),
                solve: true,
                subcase_ids: None,
            })
            .collect();

        let race = self.race_parallel(base_snapshot, branches, budget, cancel)?;
        let mut probe = MemoryProbeSink::with_external_ids(ext_ids);
        let mut rows = Vec::with_capacity(candidates.len());

        for (idx, (cand, outcome)) in candidates.into_iter().zip(race.branches.into_iter()).enumerate() {
            match outcome.status {
                TrialStatus::Succeeded => {
                    let sol_opt = outcome.result.as_deref();
                    let sc_opt = sol_opt.and_then(|r| {
                        target
                            .and_then(|t| t.quantities.first().map(|q| q.context.subcase_id))
                            .and_then(|sid| r.subcases.get(&sid))
                            .or_else(|| r.first_subcase())
                    });

                    if let Some(sc) = sc_opt {
                        sc.write_to_sink(&outcome.branch_id, 0, &mut probe)?;
                    }

                    let eval_res = match (target, sc_opt) {
                        (Some(gt), Some(sc)) => Some(evaluate_target(sc, gt)?),
                        _ => None,
                    };

                    rows.push(BatchTrialRow {
                        index: idx,
                        label: cand.label,
                        status: TrialStatus::Succeeded,
                        snapshot_id: outcome.snapshot_id,
                        versions: outcome.versions,
                        subcase_id: sc_opt.map(|s| s.subcase_id),
                        max_displacement: sc_opt.map(|s| s.max_displacement),
                        max_von_mises: sc_opt.map(|s| s.max_von_mises),
                        equilibrium_force_error: sc_opt.map(|s| s.equilibrium.force_error),
                        equilibrium_moment_error: sc_opt.map(|s| s.equilibrium.moment_error),
                        backward_error: sc_opt.map(|s| s.backward_error),
                        symbolic_reused: sc_opt.map(|s| s.symbolic_reused).unwrap_or(false),
                        factorization_reused: sc_opt
                            .map(|s| s.factorization_reused)
                            .unwrap_or(false),
                        target_eval: eval_res,
                        error: None,
                        elapsed_ms: outcome.elapsed_ms,
                    });
                }
                status => {
                    rows.push(BatchTrialRow {
                        index: idx,
                        label: cand.label,
                        status,
                        snapshot_id: outcome.snapshot_id,
                        versions: outcome.versions,
                        subcase_id: None,
                        max_displacement: None,
                        max_von_mises: None,
                        equilibrium_force_error: None,
                        equilibrium_moment_error: None,
                        backward_error: None,
                        symbolic_reused: false,
                        factorization_reused: false,
                        target_eval: None,
                        error: outcome.error,
                        elapsed_ms: outcome.elapsed_ms,
                    });
                }
            }
        }

        let succeeded_count = rows
            .iter()
            .filter(|r| r.status == TrialStatus::Succeeded)
            .count();
        for row in &rows {
            if let Some(sid) = row.snapshot_id {
                let metrics = json!({
                    "label": row.label,
                    "subcase_id": row.subcase_id,
                    "max_displacement": row.max_displacement,
                    "max_von_mises": row.max_von_mises,
                    "elapsed_ms": row.elapsed_ms,
                });
                self.record_snapshot_in_sqlite(sid, metrics)?;
            }
            if let Some(eval_rep) = &row.target_eval {
                self.record_evaluation_in_sqlite(row.snapshot_id, eval_rep)?;
            }
        }
        let batch_payload = json!({
            "node_id": format!("snap_{}", base_snapshot.0),
            "base_snapshot": base_snapshot.0,
            "total_candidates": rows.len(),
            "succeeded": succeeded_count,
            "active_branches": race.thread_plan.active_branches,
            "threads_per_branch": race.thread_plan.threads_per_branch,
            "max_observed_concurrent": race.max_observed_concurrent,
        });
        self.emit_control_event("batch_evaluate", batch_payload.clone());
        self.record_interaction(
            "control",
            "batch_evaluate",
            &format!(
                "Batch evaluated {} candidate(s) from snapshot #{} ({} succeeded)",
                rows.len(),
                base_snapshot.0,
                succeeded_count
            ),
            batch_payload,
        )?;

        Ok(TrialTable {
            base_snapshot,
            thread_plan: race.thread_plan,
            max_observed_concurrent: race.max_observed_concurrent,
            rows,
            probe,
        })
    }
}

/// Top-level free function helper matching §6.2 API surface: `preview_mutation(&session, &mutation)`.
pub fn preview_mutation(
    session: &ControlSession,
    mutation: &ModelMutation,
) -> KernelResult<MutationPreview> {
    session.preview_mutation(mutation)
}

/// Top-level free function helper matching §6.2 API surface: `diff_snapshots(&session, snap_a, snap_b, subcase_id)`.
pub fn diff_snapshots(
    session: &ControlSession,
    snap_a: SnapshotId,
    snap_b: SnapshotId,
    subcase_id: u32,
) -> KernelResult<SnapshotDiff> {
    session.diff_snapshots(snap_a, snap_b, subcase_id)
}

/// Top-level free function helper matching §6.2 API surface: `batch_evaluate(...)`.
pub fn batch_evaluate(
    session: &mut ControlSession,
    base_snapshot: SnapshotId,
    candidates: Vec<BatchCandidate>,
    target: Option<&GoldenTarget>,
    budget: &Budget,
    cancel: &CancellationToken,
) -> KernelResult<TrialTable> {
    session.batch_evaluate(base_snapshot, candidates, target, budget, cancel)
}

fn buffer_arc_identity_and_bytes(buf: &FieldBuffer) -> Option<(usize, usize)> {
    match buf.meta().dtype {
        DType::F64 => buf
            .as_f64_arc()
            .ok()
            .map(|a| (Arc::as_ptr(&a) as *const () as usize, a.len() * std::mem::size_of::<f64>())),
        DType::Usize => buf
            .as_usize_arc()
            .ok()
            .map(|a| (Arc::as_ptr(&a) as *const () as usize, a.len() * std::mem::size_of::<usize>())),
    }
}

fn estimate_case_metadata_bytes(case: &CaseIR) -> usize {
    let materials = case.materials.len() * 128;
    let properties = case.properties.len() * 128;
    let constraints: usize = case
        .constraint_sets
        .values()
        .map(|cs| cs.rows.len() * 64)
        .sum();
    let loads: usize = case
        .load_sets
        .values()
        .map(|ls| {
            (ls.nodal_loads.len()
                + ls.tractions.len()
                + ls.varying_tractions.len()
                + ls.body_forces.len()
                + ls.line_loads.len())
                * 48
        })
        .sum();
    let discrete = (case.springs.len()
        + case.bushings.len()
        + case.point_masses.len()
        + case.scalar_masses.len())
        * 96;
    materials + properties + constraints + loads + discrete + 256
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn summarize_sol101_metrics(result: &Sol101RunResult) -> serde_json::Value {
    let subcases: Vec<_> = result
        .subcases
        .values()
        .map(|sc| {
            json!({
                "subcase_id": sc.subcase_id,
                "attempt_id": sc.attempt_id,
                "max_displacement": sc.max_displacement,
                "max_displacement_ext_node": sc.max_displacement_ext_node,
                "max_von_mises": sc.max_von_mises,
                "max_von_mises_ext_elem": sc.max_von_mises_ext_elem,
                "equilibrium_force_error": sc.equilibrium.force_error,
                "equilibrium_moment_error": sc.equilibrium.moment_error,
                "max_constraint_residual": sc.max_constraint_residual,
                "backward_error": sc.backward_error,
                "symbolic_reused": sc.symbolic_reused,
                "factorization_reused": sc.factorization_reused,
            })
        })
        .collect();
    json!({
        "attempt_id": result.attempt_id,
        "elapsed_ms": result.elapsed_ms,
        "subcases": subcases,
    })
}

fn summarize_target_eval_metrics(report: &TargetEvalReport) -> (Option<f64>, Option<f64>) {
    if report.quantities.is_empty() {
        return (None, None);
    }
    let rmse_sum_sq: f64 = report.quantities.iter().map(|q| q.rmse * q.rmse).sum();
    let rmse = Some((rmse_sum_sq / report.quantities.len() as f64).sqrt());
    let max_rel_err = report
        .quantities
        .iter()
        .filter_map(|q| q.max_rel_err)
        .fold(None::<f64>, |acc, v| Some(acc.map_or(v, |a| a.max(v))));
    (rmse, max_rel_err)
}

fn format_selector(sel: &EntitySelector) -> String {
    match sel {
        EntitySelector::Name(s) => s.clone(),
        EntitySelector::ExternalId(id) => format!("ext:{id}"),
        EntitySelector::InternalId(id) => format!("int:{id}"),
    }
}

fn format_mutation_target(mutation: &ModelMutation) -> String {
    match mutation {
        ModelMutation::UpdateBc { target, .. } => format!("bc:{}", format_selector(target)),
        ModelMutation::RemoveBc { target, .. } => format!("bc:{}", format_selector(target)),
        ModelMutation::ScaleLoad { target, .. } => format!("load:{}", format_selector(target)),
        ModelMutation::SetNodalLoad { target, .. } => format!("load:{}", format_selector(target)),
        ModelMutation::UpdateMaterialParam { target, param, .. } => {
            format!("material:{}.{param}", format_selector(target))
        }
        ModelMutation::SwapRegionMaterial {
            region_or_property, ..
        } => format!("region_or_property:{}", format_selector(region_or_property)),
        ModelMutation::SetSubcaseConstraintMethod { subcase, .. }
        | ModelMutation::SetSubcaseSolver { subcase, .. }
        | ModelMutation::SetSubcaseSets { subcase, .. } => {
            format!("subcase:{}", format_selector(subcase))
        }
    }
}
