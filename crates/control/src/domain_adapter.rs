//! Domain-agnostic control-plane adapter protocol (`DomainAdapter`) (§8.1 #3).
//!
//! Decouples `control`'s catalog / preview / transactional apply / diff / rollback loop
//! from any specific numerical method:
//! - [`FemDomainAdapter`] wraps existing `CaseIR` / `EntityRegistry` / `ModelCatalog` /
//!   `ModelMutation` logic cleanly (100% backward-compatible with `ControlSession`)
//! - Non-FEM domains (FVM, FDM, MPM, multi-physics) implement [`DomainAdapter`] over
//!   [`StateBag`] artifacts and reuse the exact same transaction/preview/diff/rollback engine
//!   via [`DomainTransactionSession`] and [`DomainAdapterRegistry`].

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::pass::{VersionChain, VersionLayer};
use kernel::session::SnapshotId;
use kernel::telemetry::KernelResult;
use kits::variational::CaseIR;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::{control_error, control_error_code};
use crate::mutation::{
    apply_case_mutation, preview_case_mutation, ModelMutation, MutationDiffEntry, MutationWarning,
};
use crate::registry::{EntityRegistry, ModelCatalog};
use crate::solver_runner::SubcaseSolveConfig;
use crate::state_bag::{MeshArtifact, StateArtifact, StateBag, SLOT_MODEL_MESH};

/// Standard `StateBag` slot storing the immutable [`FemCaseArtifact`] managed by [`FemDomainAdapter`].
pub const SLOT_FEM_CASE: &str = "fem.case";

/// Domain-agnostic declarative mutation envelope consumed by [`DomainAdapter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenericMutation {
    /// Operation identifier (e.g. `"update_material_param"`, `"set_boundary_inlet_velocity"`).
    pub op: String,
    /// Optional target entity identifier / name.
    pub target: Option<String>,
    /// Domain-specific JSON parameters payload.
    pub params: Value,
}

impl GenericMutation {
    pub fn new(op: impl Into<String>, target: Option<String>, params: Value) -> Self {
        Self {
            op: op.into(),
            target,
            params,
        }
    }

    /// Wraps a strong-typed FEM [`ModelMutation`] into a [`GenericMutation`] losslessly.
    pub fn from_fem(mutation: &ModelMutation) -> KernelResult<Self> {
        let val = serde_json::to_value(mutation).map_err(|e| {
            control_error(
                control_error_code::INVALID_MUTATION,
                format!("Failed to encode FEM ModelMutation: {e}"),
            )
        })?;
        let op = val
            .get("op")
            .and_then(Value::as_str)
            .unwrap_or("fem_mutation")
            .to_string();
        Ok(Self {
            op,
            target: None,
            params: val,
        })
    }

    /// Attempts to decode a strong-typed FEM [`ModelMutation`] from `self`.
    pub fn to_fem(&self) -> KernelResult<ModelMutation> {
        if self.params.get("op").is_some() {
            return serde_json::from_value::<ModelMutation>(self.params.clone()).map_err(|e| {
                control_error(
                    control_error_code::INVALID_MUTATION,
                    format!("Invalid FEM ModelMutation payload: {e}"),
                )
            });
        }
        let mut obj = match &self.params {
            Value::Object(map) => map.clone(),
            _ => serde_json::Map::new(),
        };
        obj.insert("op".to_string(), Value::String(self.op.clone()));
        if let Some(target) = &self.target {
            obj.entry("target".to_string())
                .or_insert_with(|| json!({ "by": "name", "value": target }));
        }
        serde_json::from_value::<ModelMutation>(Value::Object(obj)).map_err(|e| {
            control_error(
                control_error_code::INVALID_MUTATION,
                format!("Invalid FEM ModelMutation payload: {e}"),
            )
        })
    }
}

/// Compact domain-agnostic catalog entity entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainEntityEntry {
    pub kind: String,
    pub id: String,
    pub name: String,
    pub metadata: Value,
}

/// Low-token domain-agnostic model catalog produced by [`DomainAdapter::catalog`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainCatalog {
    pub domain_id: String,
    pub summary: Value,
    pub entities: Vec<DomainEntityEntry>,
}

/// Read-only dry-run impact preview returned by [`DomainAdapter::preview_mutation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainMutationPreview {
    pub domain_id: String,
    pub op: String,
    pub valid: bool,
    pub diffs: Vec<MutationDiffEntry>,
    pub invalidates_topology: bool,
    pub invalidates_pattern: bool,
    pub warnings: Vec<MutationWarning>,
    pub details: Value,
}

/// Structured mutation diff returned alongside the new immutable [`StateBag`] by
/// [`DomainAdapter::apply_mutation`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MutationDiff {
    pub domain_id: String,
    pub op: String,
    pub entries: Vec<MutationDiffEntry>,
    pub invalidates_pattern: bool,
    pub summary: String,
}

/// Quantitative & structural diff between two [`StateBag`] snapshots produced by
/// [`DomainAdapter::diff_states`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateDiff {
    pub domain_id: String,
    pub changed_slots: Vec<String>,
    pub entries: Vec<MutationDiffEntry>,
    pub metrics: BTreeMap<String, f64>,
}

/// Domain-agnostic control-plane adapter trait (§8.1 #3).
///
/// Implemented once per numerical domain (`fem`, `fvm`, `fdm`, `mpm`, ...) so
/// `control`'s catalog, preview, transactional apply, state diffing, and snapshot
/// rollback machinery requires zero domain hardcoding.
pub trait DomainAdapter: Send + Sync {
    /// Unique stable domain identifier (e.g. `"fem"`, `"fvm"`, `"fdm"`, `"mpm"`).
    fn domain_id(&self) -> &str;

    /// Builds a compact structured catalog describing the entities inside `state`.
    fn catalog(&self, state: &StateBag) -> KernelResult<DomainCatalog>;

    /// Dry-run previews `mutation` against `state` without modifying `state`.
    fn preview_mutation(
        &self,
        state: &StateBag,
        mutation: &GenericMutation,
    ) -> KernelResult<DomainMutationPreview>;

    /// Transactionally applies `mutation` to `state`, returning a new immutable
    /// [`StateBag`] (sharing unchanged `Arc` artifacts zero-copy) and its [`MutationDiff`].
    fn apply_mutation(
        &self,
        state: &StateBag,
        mutation: &GenericMutation,
    ) -> KernelResult<(StateBag, MutationDiff)>;

    /// Computes a domain-specific diff between two [`StateBag`] snapshots.
    fn diff_states(&self, state_a: &StateBag, state_b: &StateBag) -> KernelResult<StateDiff>;
}

/// Registry of pluggable [`DomainAdapter`] implementations keyed by `domain_id`.
#[derive(Default)]
pub struct DomainAdapterRegistry {
    adapters: BTreeMap<String, Arc<dyn DomainAdapter>>,
}

impl DomainAdapterRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a registry pre-populated with the built-in [`FemDomainAdapter`].
    pub fn with_defaults() -> Self {
        let mut reg = Self::new();
        let _ = reg.register(Arc::new(FemDomainAdapter::new()));
        reg
    }

    pub fn register(&mut self, adapter: Arc<dyn DomainAdapter>) -> KernelResult<()> {
        let id = adapter.domain_id().to_string();
        if id.is_empty() {
            return Err(control_error(
                control_error_code::INVALID_MUTATION,
                "DomainAdapter domain_id must not be empty",
            ));
        }
        if self.adapters.contains_key(&id) {
            return Err(control_error(
                control_error_code::INVALID_MUTATION,
                format!("Duplicate DomainAdapter registration for domain '{id}'"),
            ));
        }
        self.adapters.insert(id, adapter);
        Ok(())
    }

    pub fn get(&self, domain_id: &str) -> KernelResult<&Arc<dyn DomainAdapter>> {
        self.adapters.get(domain_id).ok_or_else(|| {
            control_error(
                control_error_code::ENTITY_NOT_FOUND,
                format!("No DomainAdapter registered for domain '{domain_id}'"),
            )
        })
    }

    pub fn domain_ids(&self) -> Vec<&str> {
        self.adapters.keys().map(String::as_str).collect()
    }
}

/// Snapshot node inside [`DomainTransactionSession`].
#[derive(Debug, Clone)]
pub struct DomainSnapshotNode {
    pub id: SnapshotId,
    pub parent: Option<SnapshotId>,
    pub label: String,
    pub state: StateBag,
}

/// Domain-agnostic transactional session providing catalog / preview / apply / diff /
/// fork / rollback over any [`DomainAdapter`] and [`StateBag`].
pub struct DomainTransactionSession {
    adapter: Arc<dyn DomainAdapter>,
    snapshots: BTreeMap<SnapshotId, DomainSnapshotNode>,
    head: SnapshotId,
    next_id: u64,
}

impl DomainTransactionSession {
    pub fn new(adapter: Arc<dyn DomainAdapter>, initial_state: StateBag) -> Self {
        let root_id = SnapshotId(0);
        let mut snapshots = BTreeMap::new();
        snapshots.insert(
            root_id,
            DomainSnapshotNode {
                id: root_id,
                parent: None,
                label: "root".to_string(),
                state: initial_state,
            },
        );
        Self {
            adapter,
            snapshots,
            head: root_id,
            next_id: 1,
        }
    }

    pub fn domain_id(&self) -> &str {
        self.adapter.domain_id()
    }

    pub fn current_snapshot_id(&self) -> SnapshotId {
        self.head
    }

    pub fn current_state(&self) -> &StateBag {
        &self.snapshots[&self.head].state
    }

    pub fn state_of(&self, id: SnapshotId) -> KernelResult<&StateBag> {
        self.snapshots
            .get(&id)
            .map(|n| &n.state)
            .ok_or_else(|| {
                control_error(
                    control_error_code::SNAPSHOT_NOT_FOUND,
                    format!("Snapshot {:?} not found", id),
                )
            })
    }

    pub fn snapshot_count(&self) -> usize {
        self.snapshots.len()
    }

    pub fn catalog(&self) -> KernelResult<DomainCatalog> {
        self.adapter.catalog(self.current_state())
    }

    pub fn preview_mutation(
        &self,
        mutation: &GenericMutation,
    ) -> KernelResult<DomainMutationPreview> {
        self.adapter.preview_mutation(self.current_state(), mutation)
    }

    /// Transactionally applies `mutation` to the current head state; on error the head
    /// snapshot and tree remain completely untouched.
    pub fn apply_mutation(
        &mut self,
        mutation: &GenericMutation,
        label: impl Into<String>,
    ) -> KernelResult<(SnapshotId, MutationDiff)> {
        let (next_state, diff) = self
            .adapter
            .apply_mutation(self.current_state(), mutation)?;
        let new_id = SnapshotId(self.next_id);
        self.next_id += 1;
        self.snapshots.insert(
            new_id,
            DomainSnapshotNode {
                id: new_id,
                parent: Some(self.head),
                label: label.into(),
                state: next_state,
            },
        );
        self.head = new_id;
        Ok((new_id, diff))
    }

    pub fn diff_snapshots(&self, a: SnapshotId, b: SnapshotId) -> KernelResult<StateDiff> {
        let sa = self.state_of(a)?;
        let sb = self.state_of(b)?;
        self.adapter.diff_states(sa, sb)
    }

    pub fn rollback(&mut self, target: SnapshotId) -> KernelResult<()> {
        if !self.snapshots.contains_key(&target) {
            return Err(control_error(
                control_error_code::SNAPSHOT_NOT_FOUND,
                format!("Cannot rollback to unknown snapshot {:?}", target),
            ));
        }
        self.head = target;
        Ok(())
    }

    pub fn fork(&mut self, parent: SnapshotId, label: impl Into<String>) -> KernelResult<SnapshotId> {
        let state = self.state_of(parent)?.clone();
        let new_id = SnapshotId(self.next_id);
        self.next_id += 1;
        self.snapshots.insert(
            new_id,
            DomainSnapshotNode {
                id: new_id,
                parent: Some(parent),
                label: label.into(),
                state,
            },
        );
        self.head = new_id;
        Ok(new_id)
    }
}

// ============================================================================
// Built-in FEM DomainAdapter wrapping existing CaseIR / ModelCatalog / ModelMutation
// ============================================================================

/// Immutable FEM state artifact held inside `StateBag` at [`SLOT_FEM_CASE`].
///
/// Shares `case.mesh: Arc<MeshIR>` zero-copy across non-mesh mutations.
#[derive(Debug, Clone)]
pub struct FemCaseArtifact {
    pub case: Arc<CaseIR>,
    pub solve_configs: BTreeMap<u32, SubcaseSolveConfig>,
    pub default_config: SubcaseSolveConfig,
    pub versions: VersionChain,
    pub registry: EntityRegistry,
}

impl FemCaseArtifact {
    pub fn from_case(case: CaseIR) -> Self {
        let registry = EntityRegistry::from_case(&case);
        Self {
            case: Arc::new(case),
            solve_configs: BTreeMap::new(),
            default_config: SubcaseSolveConfig::default(),
            versions: VersionChain::new(),
            registry,
        }
    }

    /// Populates a fresh [`StateBag`] with both [`SLOT_FEM_CASE`] and [`SLOT_MODEL_MESH`]
    /// (structurally sharing the exact same `Arc<MeshIR>`).
    pub fn into_state_bag(self) -> StateBag {
        let mesh_art = Arc::new(MeshArtifact::new(Arc::clone(&self.case.mesh)));
        let mut bag = StateBag::new();
        bag.insert(SLOT_MODEL_MESH, mesh_art);
        bag.insert(SLOT_FEM_CASE, Arc::new(self));
        bag
    }
}

impl StateArtifact for FemCaseArtifact {
    fn type_tag(&self) -> &'static str {
        "fem.case_state"
    }

    fn memory_bytes(&self) -> usize {
        self.case.mesh.estimated_bytes()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Built-in FEM [`DomainAdapter`] wrapping the existing `CaseIR` catalog, preview,
/// transactional apply, and state-diff logic cleanly with 100% backward compatibility.
#[derive(Debug, Clone, Default)]
pub struct FemDomainAdapter;

impl FemDomainAdapter {
    pub fn new() -> Self {
        Self
    }

    fn require_fem_case<'a>(state: &'a StateBag) -> KernelResult<&'a FemCaseArtifact> {
        state.get::<FemCaseArtifact>(SLOT_FEM_CASE).ok_or_else(|| {
            control_error(
                control_error_code::ENTITY_NOT_FOUND,
                format!("StateBag does not contain FEM artifact at slot '{SLOT_FEM_CASE}'"),
            )
        })
    }
}

impl DomainAdapter for FemDomainAdapter {
    fn domain_id(&self) -> &str {
        "fem"
    }

    fn catalog(&self, state: &StateBag) -> KernelResult<DomainCatalog> {
        let art = Self::require_fem_case(state)?;
        let cat = ModelCatalog::from_case(&art.case, &art.registry);
        let summary = serde_json::to_value(&cat).map_err(|e| {
            control_error(
                control_error_code::INVALID_MUTATION,
                format!("Failed to serialize FEM ModelCatalog: {e}"),
            )
        })?;

        let mut entities = Vec::new();
        for m in &cat.materials {
            entities.push(DomainEntityEntry {
                kind: "material".to_string(),
                id: m.internal_id.to_string(),
                name: m.name.clone(),
                metadata: json!({
                    "external_id": m.external_id,
                    "model_plugin_id": m.model_plugin_id,
                    "params": m.params,
                }),
            });
        }
        for p in &cat.properties {
            entities.push(DomainEntityEntry {
                kind: "property".to_string(),
                id: p.internal_id.to_string(),
                name: p.name.clone(),
                metadata: json!({
                    "external_id": p.external_id,
                    "material_id": p.material_id,
                    "element_count": p.element_count,
                }),
            });
        }
        for bc in &cat.boundary_conditions {
            entities.push(DomainEntityEntry {
                kind: "boundary".to_string(),
                id: bc.internal_id.to_string(),
                name: bc.name.clone(),
                metadata: json!({
                    "support_row_count": bc.support_row_count,
                    "mpc_row_count": bc.mpc_row_count,
                    "affected_node_count": bc.affected_node_count,
                }),
            });
        }
        for ld in &cat.loads {
            entities.push(DomainEntityEntry {
                kind: "load_set".to_string(),
                id: ld.internal_id.to_string(),
                name: ld.name.clone(),
                metadata: json!({
                    "nodal_load_count": ld.nodal_load_count,
                    "traction_count": ld.traction_count,
                    "resultant_force": ld.resultant_force,
                }),
            });
        }
        for sc in &cat.subcases {
            entities.push(DomainEntityEntry {
                kind: "subcase".to_string(),
                id: sc.id.to_string(),
                name: sc.name.clone(),
                metadata: json!({
                    "load_set_id": sc.load_set_id,
                    "constraint_set_id": sc.constraint_set_id,
                }),
            });
        }

        Ok(DomainCatalog {
            domain_id: self.domain_id().to_string(),
            summary,
            entities,
        })
    }

    fn preview_mutation(
        &self,
        state: &StateBag,
        mutation: &GenericMutation,
    ) -> KernelResult<DomainMutationPreview> {
        let art = Self::require_fem_case(state)?;
        let fem_mut = mutation.to_fem()?;
        let preview = preview_case_mutation(
            &art.case,
            &art.solve_configs,
            &art.default_config,
            &art.registry,
            &fem_mut,
        )?;
        let invalidates_topology = matches!(
            preview.earliest_invalidated_layer,
            VersionLayer::Topology | VersionLayer::DofLayout
        );
        Ok(DomainMutationPreview {
            domain_id: self.domain_id().to_string(),
            op: mutation.op.clone(),
            valid: preview.valid,
            diffs: preview.diffs,
            invalidates_topology,
            invalidates_pattern: preview.invalidates_sparsity_pattern,
            warnings: preview.warnings,
            details: json!({
                "impacted_nodes": preview.impacted_nodes,
                "impacted_elements": preview.impacted_elements,
                "earliest_invalidated_layer": preview.earliest_invalidated_layer,
            }),
        })
    }

    fn apply_mutation(
        &self,
        state: &StateBag,
        mutation: &GenericMutation,
    ) -> KernelResult<(StateBag, MutationDiff)> {
        let art = Self::require_fem_case(state)?;
        let fem_mut = mutation.to_fem()?;
        let (new_case, new_configs, new_versions, preview) = apply_case_mutation(
            &art.case,
            &art.solve_configs,
            &art.default_config,
            art.versions,
            &art.registry,
            &fem_mut,
        )?;

        let mut new_registry = art.registry.clone();
        new_registry.sync_from_case(&new_case);
        let new_mesh_arc = Arc::clone(&new_case.mesh);

        let new_art = FemCaseArtifact {
            case: Arc::new(new_case),
            solve_configs: new_configs,
            default_config: art.default_config.clone(),
            versions: new_versions,
            registry: new_registry,
        };

        let mut new_bag = state.clone();
        new_bag.insert(SLOT_MODEL_MESH, Arc::new(MeshArtifact::new(new_mesh_arc)));
        new_bag.insert(SLOT_FEM_CASE, Arc::new(new_art));

        let diff = MutationDiff {
            domain_id: self.domain_id().to_string(),
            op: mutation.op.clone(),
            entries: preview.diffs,
            invalidates_pattern: preview.invalidates_sparsity_pattern,
            summary: format!(
                "FEM mutation '{}' impacted {} nodes and {} elements",
                mutation.op, preview.impacted_nodes, preview.impacted_elements
            ),
        };
        Ok((new_bag, diff))
    }

    fn diff_states(&self, state_a: &StateBag, state_b: &StateBag) -> KernelResult<StateDiff> {
        let a = Self::require_fem_case(state_a)?;
        let b = Self::require_fem_case(state_b)?;
        let mut entries = Vec::new();
        let mut metrics = BTreeMap::new();

        // Compare materials
        for (&mid, ma) in &a.case.materials {
            if let Some(mb) = b.case.materials.get(&mid) {
                for (param, &va) in &ma.params {
                    if let Some(&vb) = mb.params.get(param) {
                        if (va - vb).abs() > 0.0 {
                            entries.push(MutationDiffEntry {
                                field: format!("material.{}.{param}", ma.name),
                                before: json!(va),
                                after: json!(vb),
                            });
                            metrics.insert(format!("delta.material.{}.{param}", ma.name), vb - va);
                        }
                    }
                }
            }
        }

        // Compare load sets (nodal load totals)
        for (&lid, la) in &a.case.load_sets {
            if let Some(lb) = b.case.load_sets.get(&lid) {
                if la.nodal_loads != lb.nodal_loads || la.tractions != lb.tractions {
                    entries.push(MutationDiffEntry {
                        field: format!("load_set.{}", la.name),
                        before: json!({
                            "nodal_loads": la.nodal_loads.len(),
                            "tractions": la.tractions.len(),
                        }),
                        after: json!({
                            "nodal_loads": lb.nodal_loads.len(),
                            "tractions": lb.tractions.len(),
                        }),
                    });
                }
            }
        }

        // Compare constraint sets
        for (&cid, ca) in &a.case.constraint_sets {
            if let Some(cb) = b.case.constraint_sets.get(&cid) {
                if ca.rows != cb.rows {
                    entries.push(MutationDiffEntry {
                        field: format!("constraint_set.{}", ca.name),
                        before: json!({ "rows": ca.rows.len() }),
                        after: json!({ "rows": cb.rows.len() }),
                    });
                }
            }
        }

        let mut changed_slots = Vec::new();
        if !entries.is_empty() || a.versions != b.versions {
            changed_slots.push(SLOT_FEM_CASE.to_string());
        }
        if !Arc::ptr_eq(&a.case.mesh, &b.case.mesh) {
            changed_slots.push(SLOT_MODEL_MESH.to_string());
        }

        Ok(StateDiff {
            domain_id: self.domain_id().to_string(),
            changed_slots,
            entries,
            metrics,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mutation::WarningSeverity;
    use crate::registry::EntitySelector;
    use crate::workflow::{build_builtin_case, BuiltinModelSpec};

    // =========================================================================
    // Non-FEM mock FVM adapter proving domain-agnostic control transaction loop
    // =========================================================================

    const SLOT_FVM_CASE: &str = "fvm.case";

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct FvmBoundaryPatch {
        name: String,
        kind: String,
        inlet_velocity: [f64; 3],
        static_pressure: f64,
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct FvmCaseArtifact {
        num_cells: usize,
        turbulence_model: String,
        patches: BTreeMap<String, FvmBoundaryPatch>,
    }

    impl StateArtifact for FvmCaseArtifact {
        fn type_tag(&self) -> &'static str {
            "fvm.case_state"
        }

        fn memory_bytes(&self) -> usize {
            std::mem::size_of::<Self>() + self.patches.len() * std::mem::size_of::<FvmBoundaryPatch>()
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    struct MockFvmDomainAdapter;

    impl DomainAdapter for MockFvmDomainAdapter {
        fn domain_id(&self) -> &str {
            "fvm"
        }

        fn catalog(&self, state: &StateBag) -> KernelResult<DomainCatalog> {
            let fvm = state.get::<FvmCaseArtifact>(SLOT_FVM_CASE).ok_or_else(|| {
                control_error(control_error_code::ENTITY_NOT_FOUND, "missing fvm.case")
            })?;
            let entities = fvm
                .patches
                .values()
                .map(|p| DomainEntityEntry {
                    kind: "boundary_patch".to_string(),
                    id: p.name.clone(),
                    name: p.name.clone(),
                    metadata: json!({
                        "kind": p.kind,
                        "inlet_velocity": p.inlet_velocity,
                        "static_pressure": p.static_pressure,
                    }),
                })
                .collect();
            Ok(DomainCatalog {
                domain_id: "fvm".to_string(),
                summary: json!({
                    "num_cells": fvm.num_cells,
                    "turbulence_model": fvm.turbulence_model,
                    "num_patches": fvm.patches.len(),
                }),
                entities,
            })
        }

        fn preview_mutation(
            &self,
            state: &StateBag,
            mutation: &GenericMutation,
        ) -> KernelResult<DomainMutationPreview> {
            let fvm = state.get::<FvmCaseArtifact>(SLOT_FVM_CASE).ok_or_else(|| {
                control_error(control_error_code::ENTITY_NOT_FOUND, "missing fvm.case")
            })?;
            if mutation.op != "set_inlet_velocity" {
                return Err(control_error(
                    control_error_code::INVALID_MUTATION,
                    format!("Unsupported FVM op '{}'", mutation.op),
                ));
            }
            let patch_name = mutation.target.as_deref().ok_or_else(|| {
                control_error(control_error_code::INVALID_MUTATION, "Missing target patch")
            })?;
            let patch = fvm.patches.get(patch_name).ok_or_else(|| {
                control_error(
                    control_error_code::ENTITY_NOT_FOUND,
                    format!("Unknown FVM boundary patch '{patch_name}'"),
                )
            })?;
            let new_vel: [f64; 3] = serde_json::from_value(
                mutation
                    .params
                    .get("velocity")
                    .cloned()
                    .unwrap_or(Value::Null),
            )
            .map_err(|e| {
                control_error(
                    control_error_code::INVALID_MUTATION,
                    format!("Invalid velocity vector: {e}"),
                )
            })?;
            let valid = new_vel.iter().all(|v| v.is_finite());
            let mut warnings = Vec::new();
            if !valid {
                warnings.push(MutationWarning {
                    code: "NON_FINITE_VELOCITY".to_string(),
                    severity: WarningSeverity::Error,
                    message: "Inlet velocity must be finite".to_string(),
                });
            }
            Ok(DomainMutationPreview {
                domain_id: "fvm".to_string(),
                op: mutation.op.clone(),
                valid,
                diffs: vec![MutationDiffEntry {
                    field: format!("patch.{patch_name}.inlet_velocity"),
                    before: json!(patch.inlet_velocity),
                    after: json!(new_vel),
                }],
                invalidates_topology: false,
                invalidates_pattern: false,
                warnings,
                details: json!({ "patch": patch_name }),
            })
        }

        fn apply_mutation(
            &self,
            state: &StateBag,
            mutation: &GenericMutation,
        ) -> KernelResult<(StateBag, MutationDiff)> {
            let preview = self.preview_mutation(state, mutation)?;
            if !preview.valid {
                return Err(control_error(
                    control_error_code::INVALID_MUTATION,
                    "FVM mutation preview failed validation",
                ));
            }
            let fvm = state.get::<FvmCaseArtifact>(SLOT_FVM_CASE).unwrap();
            let mut updated = fvm.clone();
            let patch_name = mutation.target.as_deref().unwrap();
            let new_vel: [f64; 3] =
                serde_json::from_value(mutation.params["velocity"].clone()).unwrap();
            updated.patches.get_mut(patch_name).unwrap().inlet_velocity = new_vel;

            let mut next_bag = state.clone();
            next_bag.insert(SLOT_FVM_CASE, Arc::new(updated));
            Ok((
                next_bag,
                MutationDiff {
                    domain_id: "fvm".to_string(),
                    op: mutation.op.clone(),
                    entries: preview.diffs,
                    invalidates_pattern: false,
                    summary: format!("Updated FVM patch '{patch_name}' inlet velocity"),
                },
            ))
        }

        fn diff_states(&self, state_a: &StateBag, state_b: &StateBag) -> KernelResult<StateDiff> {
            let a = state_a.get::<FvmCaseArtifact>(SLOT_FVM_CASE).unwrap();
            let b = state_b.get::<FvmCaseArtifact>(SLOT_FVM_CASE).unwrap();
            let mut entries = Vec::new();
            let mut metrics = BTreeMap::new();
            for (name, pa) in &a.patches {
                if let Some(pb) = b.patches.get(name) {
                    if pa.inlet_velocity != pb.inlet_velocity {
                        let speed_a = (pa.inlet_velocity[0].powi(2)
                            + pa.inlet_velocity[1].powi(2)
                            + pa.inlet_velocity[2].powi(2))
                        .sqrt();
                        let speed_b = (pb.inlet_velocity[0].powi(2)
                            + pb.inlet_velocity[1].powi(2)
                            + pb.inlet_velocity[2].powi(2))
                        .sqrt();
                        entries.push(MutationDiffEntry {
                            field: format!("patch.{name}.inlet_velocity"),
                            before: json!(pa.inlet_velocity),
                            after: json!(pb.inlet_velocity),
                        });
                        metrics.insert(format!("delta_speed.{name}"), speed_b - speed_a);
                    }
                }
            }
            Ok(StateDiff {
                domain_id: "fvm".to_string(),
                changed_slots: if entries.is_empty() {
                    vec![]
                } else {
                    vec![SLOT_FVM_CASE.to_string()]
                },
                entries,
                metrics,
            })
        }
    }

    #[test]
    fn fvm_non_fem_domain_adapter_transaction_preview_diff_rollback() {
        let mut reg = DomainAdapterRegistry::with_defaults();
        reg.register(Arc::new(MockFvmDomainAdapter)).unwrap();
        assert_eq!(reg.domain_ids(), vec!["fem", "fvm"]);

        let mut patches = BTreeMap::new();
        patches.insert(
            "inlet_west".to_string(),
            FvmBoundaryPatch {
                name: "inlet_west".to_string(),
                kind: "velocity_inlet".to_string(),
                inlet_velocity: [10.0, 0.0, 0.0],
                static_pressure: 101_325.0,
            },
        );
        let mut bag = StateBag::new();
        bag.insert(
            SLOT_FVM_CASE,
            Arc::new(FvmCaseArtifact {
                num_cells: 64_000,
                turbulence_model: "k_omega_sst".to_string(),
                patches,
            }),
        );

        let fvm_adapter = Arc::clone(reg.get("fvm").unwrap());
        let mut sess = DomainTransactionSession::new(fvm_adapter, bag);
        let root_id = sess.current_snapshot_id();

        let cat = sess.catalog().unwrap();
        assert_eq!(cat.domain_id, "fvm");
        assert_eq!(cat.entities.len(), 1);
        assert_eq!(cat.entities[0].name, "inlet_west");

        let mut_vel = GenericMutation::new(
            "set_inlet_velocity",
            Some("inlet_west".to_string()),
            json!({ "velocity": [25.0, 0.0, 0.0] }),
        );
        let preview = sess.preview_mutation(&mut_vel).unwrap();
        assert!(preview.valid);
        assert!(!preview.invalidates_pattern);
        // Preview must be read-only!
        assert_eq!(
            sess.current_state()
                .get::<FvmCaseArtifact>(SLOT_FVM_CASE)
                .unwrap()
                .patches["inlet_west"]
                .inlet_velocity,
            [10.0, 0.0, 0.0]
        );

        let (s1, diff) = sess.apply_mutation(&mut_vel, "bump inlet to 25 m/s").unwrap();
        assert_eq!(diff.entries.len(), 1);
        assert_eq!(
            sess.current_state()
                .get::<FvmCaseArtifact>(SLOT_FVM_CASE)
                .unwrap()
                .patches["inlet_west"]
                .inlet_velocity,
            [25.0, 0.0, 0.0]
        );

        let state_diff = sess.diff_snapshots(root_id, s1).unwrap();
        assert_eq!(state_diff.changed_slots, vec![SLOT_FVM_CASE.to_string()]);
        assert!((state_diff.metrics["delta_speed.inlet_west"] - 15.0).abs() < 1e-12);

        // Rollback restores original velocity cleanly.
        sess.rollback(root_id).unwrap();
        assert_eq!(
            sess.current_state()
                .get::<FvmCaseArtifact>(SLOT_FVM_CASE)
                .unwrap()
                .patches["inlet_west"]
                .inlet_velocity,
            [10.0, 0.0, 0.0]
        );
    }

    #[test]
    fn fem_domain_adapter_wraps_case_ir_and_preserves_mesh_sharing() {
        let case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
            length: 1.0,
            nx: 2,
            ny: 2,
            e: 200_000.0,
            nu: 0.3,
            traction: 50.0,
            thickness: 1.0,
            units_tag: Some("MPa".to_string()),
        })
        .unwrap();

        let bag = FemCaseArtifact::from_case(case).into_state_bag();
        let adapter: Arc<dyn DomainAdapter> = Arc::new(FemDomainAdapter::new());
        let mut sess = DomainTransactionSession::new(adapter, bag);
        let root_id = sess.current_snapshot_id();

        let cat = sess.catalog().unwrap();
        assert_eq!(cat.domain_id, "fem");
        assert!(cat.entities.iter().any(|e| e.kind == "material" && e.name == "steel"));

        let gmut = GenericMutation::from_fem(&ModelMutation::UpdateMaterialParam {
            target: EntitySelector::name("steel"),
            param: "E".to_string(),
            value: 250_000.0,
        })
        .unwrap();
        let preview = sess.preview_mutation(&gmut).unwrap();
        assert!(preview.valid);
        assert!(!preview.invalidates_pattern);

        let (s1, diff) = sess.apply_mutation(&gmut, "stiffen steel").unwrap();
        assert_eq!(diff.domain_id, "fem");
        assert!(!diff.entries.is_empty());

        // Arc<MeshIR> must remain structurally shared across material mutation!
        let m0 = sess.state_of(root_id).unwrap().get::<MeshArtifact>(SLOT_MODEL_MESH).unwrap();
        let m1 = sess.state_of(s1).unwrap().get::<MeshArtifact>(SLOT_MODEL_MESH).unwrap();
        assert!(Arc::ptr_eq(m0.mesh(), m1.mesh()));

        let sdiff = sess.diff_snapshots(root_id, s1).unwrap();
        assert!((sdiff.metrics["delta.material.steel.E"] - 50_000.0).abs() < 1e-9);
    }
}
