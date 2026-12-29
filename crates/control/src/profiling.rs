//! Control-plane owned profiling facade decoupling higher layers (such as `crates/mcp`)
//! from direct or re-exported `plugin_io` types.

use std::path::Path;
use std::sync::Arc;

use kernel::profiler::ProfilerSessionGuard;
use kernel::telemetry::KernelResult;
use serde_json::Value;

/// Active RAII guard returned by [`ControlProfiler::activate`].
pub struct ControlProfileGuard {
    _inner: ProfilerSessionGuard,
}

/// Control-plane facade wrapping the opt-in self-profiler without leaking `plugin_io` types
/// across the `L5_mcp -> L4_control` architectural boundary.
pub struct ControlProfiler {
    inner: Arc<plugin_io::TraceProfilerPlugin>,
}

impl ControlProfiler {
    /// Creates a new opt-in profiler using default configuration.
    pub fn with_defaults() -> Self {
        Self {
            inner: plugin_io::TraceProfilerPlugin::with_defaults(),
        }
    }

    /// Activates the profiler on the kernel hook until the returned guard drops.
    pub fn activate(&self) -> ControlProfileGuard {
        ControlProfileGuard {
            _inner: self.inner.activate(),
        }
    }

    /// Writes a Chrome Trace / Perfetto JSON timeline to `path`.
    pub fn write_chrome_trace(&self, path: impl AsRef<Path>) -> KernelResult<()> {
        self.inner.write_chrome_trace(path)
    }

    /// Serializes the structured self-profile report into JSON.
    pub fn report_json(&self) -> Value {
        let rep = self.inner.report();
        serde_json::to_value(&rep).unwrap_or(Value::Null)
    }
}
