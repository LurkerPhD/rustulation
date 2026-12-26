//! Detachable terminal live-monitoring dashboard plugin consuming `kernel::telemetry::EventSink`.

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
