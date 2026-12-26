//! Unified control-plane engine: fine-grained session API, `EntityRegistry`, `ModelCatalog`,
//! `ModelMutation`/`preview_mutation`, snapshot governance, target evaluation, and batch trials.

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
