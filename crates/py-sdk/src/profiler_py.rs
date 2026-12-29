//! Opt-in Python context manager (`with rl.profile(...) as prof:`) backed by `profiler.trace`.
//!
//! Disabled by default; activates `TraceProfilerPlugin` only while entered and guarantees clean
//! deactivation (and optional Chrome Trace / Perfetto JSON flush) on `__exit__`.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use kernel::profiler::{is_profiler_enabled, ProfilerSessionGuard};
use plugin_io::{ProfilerConfig, TraceProfilerPlugin};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::diag_to_pyerr;

/// Returns `True` if any self-profiler plugin is currently active.
#[pyfunction]
pub fn profiler_enabled() -> bool {
    is_profiler_enabled()
}

/// Opt-in self-profiling session backed by `plugin_io::TraceProfilerPlugin`.
///
/// Usage:
/// ```python
/// with rustulation.profile(trace_path="run.trace.json") as prof:
///     res = session.solve_sol101()
/// print(prof.summary_table())
/// report = prof.report()
/// ```
#[pyclass(name = "Profiler")]
pub struct PyProfiler {
    plugin: Arc<TraceProfilerPlugin>,
    guard: Mutex<Option<ProfilerSessionGuard>>,
    trace_path: Option<PathBuf>,
}

#[pymethods]
impl PyProfiler {
    #[new]
    #[pyo3(signature = (trace_path=None, capture_rss=true, capture_cpu=true, max_spans=Some(200_000)))]
    fn new(
        trace_path: Option<String>,
        capture_rss: bool,
        capture_cpu: bool,
        max_spans: Option<usize>,
    ) -> Self {
        let cfg = ProfilerConfig {
            capture_rss,
            capture_cpu,
            max_spans,
        };
        Self {
            plugin: TraceProfilerPlugin::new(cfg),
            guard: Mutex::new(None),
            trace_path: trace_path.map(PathBuf::from),
        }
    }

    /// Manually activates profiling (also called automatically by `with rl.profile():`).
    fn start(&self) -> PyResult<()> {
        let mut g = self
            .guard
            .lock()
            .map_err(|_| PyValueError::new_err("Profiler lock poisoned"))?;
        if g.is_none() {
            *g = Some(self.plugin.activate());
        }
        Ok(())
    }

    /// Manually deactivates profiling and writes `trace_path` if configured.
    fn stop(&self) -> PyResult<()> {
        {
            let mut g = self
                .guard
                .lock()
                .map_err(|_| PyValueError::new_err("Profiler lock poisoned"))?;
            let _ = g.take();
        }
        if let Some(path) = &self.trace_path {
            self.plugin.write_chrome_trace(path).map_err(diag_to_pyerr)?;
        }
        Ok(())
    }

    fn clear(&self) {
        self.plugin.clear();
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.start()?;
        Ok(slf)
    }

    #[pyo3(signature = (_exc_type=None, _exc_value=None, _traceback=None))]
    fn __exit__(
        &self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.stop()?;
        Ok(false)
    }

    /// Returns the structured `ProfileReport` as a Python `dict`.
    fn report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let rep = self.plugin.report();
        let json_str = serde_json::to_string(&rep)
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize ProfileReport: {e}")))?;
        let json_mod = py.import("json")?;
        Ok(json_mod.call_method1("loads", (json_str,))?.unbind())
    }

    /// Renders an aligned ASCII Top-K hotspot table.
    #[pyo3(signature = (top_k=15))]
    fn summary_table(&self, top_k: usize) -> String {
        self.plugin.report().render_table(top_k)
    }

    /// Exports Chrome Trace / Perfetto JSON string.
    fn chrome_trace_json(&self) -> String {
        self.plugin.export_chrome_trace_json()
    }

    /// Writes Chrome Trace / Perfetto JSON to `path`.
    fn write_chrome_trace(&self, path: &str) -> PyResult<()> {
        self.plugin.write_chrome_trace(path).map_err(diag_to_pyerr)
    }

    /// Exports exact self-time folded stack lines for Flamegraph tools.
    fn folded_stacks(&self) -> String {
        self.plugin.export_folded_stacks()
    }

    #[getter]
    fn span_count(&self) -> usize {
        self.plugin.spans().len()
    }
}

/// Convenience factory: `with rustulation.profile(trace_path="run.trace.json") as prof:`.
#[pyfunction]
#[pyo3(signature = (trace_path=None, capture_rss=true, capture_cpu=true, max_spans=Some(200_000)))]
pub fn profile(
    trace_path: Option<String>,
    capture_rss: bool,
    capture_cpu: bool,
    max_spans: Option<usize>,
) -> PyProfiler {
    PyProfiler::new(trace_path, capture_rss, capture_cpu, max_spans)
}
