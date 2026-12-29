//! Domain-agnostic transactional control-plane adapter protocol (`DomainAdapter`) (§8.1 #3).
//!
//! Lives in L1 `kernel` so independent numerical method plugins (`fem`, `fvm`, `fdm`, `mpm`, ...)
//! implement [`DomainAdapter`] over [`StateBag`] and share the exact same catalog, dry-run preview,
//! transactional apply, state diff, fork, and rollback engine via [`DomainTransactionSession`]
//! with ZERO cross-plugin or upward `control` dependency.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::session::SnapshotId;
use crate::state_bag::StateBag;
use crate::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

/// Error domain for L1 domain-adapter registry and transactional session operations.
pub const DOMAIN_ADAPTER_ERR: &str = "kernel.domain";

fn domain_err(code: impl Into<String>, msg: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(ErrorDomain::new(DOMAIN_ADAPTER_ERR).as_str(), code, msg)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WarningSeverity {
    Info,
    Warning,
    Error,
}

/// Structured warning emitted by dry-run mutation preview (e.g. invalid params or missing constraints).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationWarning {
    pub code: String,
    pub severity: WarningSeverity,
    pub message: String,
}

/// Exact before/after diff entry for one modified field.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MutationDiffEntry {
    pub field: String,
    pub before: Value,
    pub after: Value,
}

/// Domain-agnostic declarative mutation envelope consumed by [`DomainAdapter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenericMutation {
    /// Operation identifier (e.g. `"update_material_param"`, `"set_boundary_value"`).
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
/// catalog, preview, transactional apply, state diffing, and snapshot rollback
/// machinery requires zero domain hardcoding.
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

    pub fn register(&mut self, adapter: Arc<dyn DomainAdapter>) -> KernelResult<()> {
        let id = adapter.domain_id().to_string();
        if id.is_empty() {
            return Err(domain_err(
                ErrorCode::INVALID_ARGUMENT,
                "DomainAdapter domain_id must not be empty",
            ));
        }
        if self.adapters.contains_key(&id) {
            return Err(domain_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Duplicate DomainAdapter registration for domain '{id}'"),
            ));
        }
        self.adapters.insert(id, adapter);
        Ok(())
    }

    pub fn get(&self, domain_id: &str) -> KernelResult<&Arc<dyn DomainAdapter>> {
        self.adapters.get(domain_id).ok_or_else(|| {
            domain_err(
                ErrorCode::PLUGIN_NOT_FOUND,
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
        self.snapshots.get(&id).map(|n| &n.state).ok_or_else(|| {
            domain_err(
                ErrorCode::INVALID_ARGUMENT,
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
        self.adapter
            .preview_mutation(self.current_state(), mutation)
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
            return Err(domain_err(
                ErrorCode::INVALID_ARGUMENT,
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
