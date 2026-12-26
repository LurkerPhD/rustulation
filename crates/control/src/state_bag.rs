//! Generic extensible `StateArtifact` and `StateBag` (§8.1 #1).
//!
//! Allows `SnapshotNode` and `PortableExecutor` to store arbitrary immutable domain
//! artifacts (FEM `Arc<MeshIR>`, FDM/FVM structured grids, MPM particle clouds,
//! coupled field snapshots) indexed by slot name with pointer-deduplicated memory accounting.

use std::any::Any;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::Arc;

use kits::variational::MeshIR;

/// Standard `StateBag` slot storing the structurally shared FEM mesh (`Arc<MeshIR>`).
pub const SLOT_MODEL_MESH: &str = "model.mesh";

/// Domain-agnostic immutable artifact stored inside a `StateBag`.
pub trait StateArtifact: Send + Sync {
    /// Stable type tag identifying this artifact family (e.g. `"variational.mesh_ir"`, `"fdm.structured_grid"`).
    fn type_tag(&self) -> &'static str;

    /// Estimated heap + inline memory footprint in bytes for budget governance.
    fn memory_bytes(&self) -> usize;

    /// Downcast escape hatch for strongly typed retrieval via `StateBag::get::<T>()`.
    fn as_any(&self) -> &dyn Any;
}

/// Standard `StateArtifact` wrapper around a structurally shared `Arc<MeshIR>`.
#[derive(Debug, Clone)]
pub struct MeshArtifact(pub Arc<MeshIR>);

impl MeshArtifact {
    pub fn new(mesh: Arc<MeshIR>) -> Self {
        Self(mesh)
    }

    pub fn mesh(&self) -> &Arc<MeshIR> {
        &self.0
    }

    /// Raw pointer identity of the underlying `Arc<MeshIR>` allocation for deduplication.
    pub fn mesh_ptr_addr(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }
}

impl StateArtifact for MeshArtifact {
    fn type_tag(&self) -> &'static str {
        "variational.mesh_ir"
    }

    fn memory_bytes(&self) -> usize {
        self.0.estimated_bytes()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Immutable-handle slot map attached to `SnapshotNode` and `OperatorContext` (§8.1 #1).
///
/// Cloning a `StateBag` is O(num_slots) and shares all underlying `Arc<dyn StateArtifact>`
/// allocations zero-copy.
#[derive(Clone, Default)]
pub struct StateBag {
    slots: BTreeMap<String, Arc<dyn StateArtifact>>,
}

impl fmt::Debug for StateBag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut map = f.debug_map();
        for (k, v) in &self.slots {
            map.entry(
                k,
                &format!("{} ({} B)", v.type_tag(), v.memory_bytes()),
            );
        }
        map.finish()
    }
}

impl StateBag {
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a typed `Arc<T>` artifact under `slot`, returning any previous artifact.
    pub fn insert<T: StateArtifact + 'static>(
        &mut self,
        slot: impl Into<String>,
        artifact: Arc<T>,
    ) -> Option<Arc<dyn StateArtifact>> {
        self.slots.insert(slot.into(), artifact)
    }

    /// Inserts a type-erased `Arc<dyn StateArtifact>` under `slot`.
    pub fn insert_dyn(
        &mut self,
        slot: impl Into<String>,
        artifact: Arc<dyn StateArtifact>,
    ) -> Option<Arc<dyn StateArtifact>> {
        self.slots.insert(slot.into(), artifact)
    }

    /// Retrieves and downcasts an artifact stored at `slot` to `&T`.
    pub fn get<T: StateArtifact + 'static>(&self, slot: &str) -> Option<&T> {
        self.slots
            .get(slot)
            .and_then(|a| a.as_any().downcast_ref::<T>())
    }

    /// Retrieves the raw `Arc<dyn StateArtifact>` stored at `slot`.
    pub fn get_dyn(&self, slot: &str) -> Option<&Arc<dyn StateArtifact>> {
        self.slots.get(slot)
    }

    /// Removes and returns the artifact stored at `slot`, if present.
    pub fn remove(&mut self, slot: &str) -> Option<Arc<dyn StateArtifact>> {
        self.slots.remove(slot)
    }

    /// Returns `true` if `slot` is populated.
    pub fn contains(&self, slot: &str) -> bool {
        self.slots.contains_key(slot)
    }

    /// Number of populated slots.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Returns `true` when no slots are populated.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Removes all artifacts from this bag.
    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// Iterates over slot names in deterministic sorted order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.slots.keys().map(String::as_str)
    }

    /// Iterates over `(slot_name, artifact)` pairs in deterministic sorted order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Arc<dyn StateArtifact>)> {
        self.slots.iter().map(|(k, v)| (k.as_str(), v))
    }

    /// Computes deduplicated memory bytes across all artifacts in this bag, inserting
    /// each counted `Arc` data pointer into `seen_ptrs` so shared artifacts across multiple
    /// snapshots are counted only once.
    pub fn memory_bytes_dedup(&self, seen_ptrs: &mut HashSet<usize>) -> usize {
        let mut total = 0usize;
        for art in self.slots.values() {
            let ptr = Arc::as_ptr(art) as *const () as usize;
            if seen_ptrs.insert(ptr) {
                total += art.memory_bytes();
            }
        }
        total
    }

    /// Computes deduplicated memory bytes owned by artifacts in this single `StateBag`.
    pub fn memory_bytes(&self) -> usize {
        let mut seen = HashSet::new();
        self.memory_bytes_dedup(&mut seen)
    }
}
