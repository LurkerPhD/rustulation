//! Re-exports domain-agnostic algebraic solver protocols from `kits::algebra` alongside
//! variational/CAE `ResultSink` export protocols.

use kernel::data_plane::{FieldBuffer, LocationTag};
use kernel::telemetry::KernelResult;
use serde::{Deserialize, Serialize};

pub use crate::algebra::*;

/// Unified result export address `(branch_id, subcase_id, step_id, location)` per §5.2.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ResultKey {
    pub branch_id: String,
    pub subcase_id: u32,
    pub step_id: u32,
    pub location: LocationTag,
}

/// Pluggable field result sink (VTU/PVD, CSV, MemoryProbe, HDF5+XDMF).
pub trait ResultSink: Send + Sync {
    fn id(&self) -> &str;

    fn write_field(&mut self, key: &ResultKey, field: &FieldBuffer) -> KernelResult<()>;

    fn flush(&mut self) -> KernelResult<()> {
        Ok(())
    }
}
