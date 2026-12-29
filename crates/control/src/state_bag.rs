//! Extensible `StateArtifact` and `StateBag` re-exported from L1 `kernel::state_bag`,
//! plus the FEM-specific [`MeshArtifact`] wrapper around `Arc<MeshIR>`.

use std::any::Any;
use std::sync::Arc;

pub use kernel::state_bag::{StateArtifact, StateBag};
use kits::variational::MeshIR;

/// Standard `StateBag` slot storing the structurally shared FEM mesh (`Arc<MeshIR>`).
pub const SLOT_MODEL_MESH: &str = "model.mesh";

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
