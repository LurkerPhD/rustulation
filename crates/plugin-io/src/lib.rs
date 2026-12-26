//! Pluggable field result sinks (`VTU`/`PVD`, `CSV`, `MemoryProbe`), `JsonlEventSink`,
//! and checkpoint persistence plugin crate.

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
