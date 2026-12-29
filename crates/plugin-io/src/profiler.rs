//! Opt-in self-profiling plugin (`profiler.trace`) implementing [`kernel::profiler::ProfilerSink`].
//!
//! Disabled by default (zero runtime cost when inactive). When activated via
//! [`TraceProfilerPlugin::activate`], records nested execution spans, wall/CPU durations,
//! resident memory (RSS) watermarks, and custom counters, then exports:
//! - Aggregated [`ProfileReport`] (exact self-time, total-time, parallel efficiency, peak RSS)
//! - Human-readable Top-K terminal summary table ([`ProfileReport::render_table`])
//! - Chrome Trace / Perfetto JSON (`.trace.json`) for interactive timeline & flamegraph viewing
//! - Brendan Gregg / `inferno` folded stack format (`.folded`)
//! - Optional live forwarding to any [`kernel::telemetry::EventSink`] (TUI / JSONL / SQLite).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use kernel::profiler::{
    activate_profiler, ProfilerSessionGuard, ProfilerSink, SpanRecord, PROFILER_SLOT,
};
use kernel::telemetry::{DiagnosticError, Event, EventKind, EventSink, KernelResult};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Canonical plugin ID for the built-in trace/summary self-profiler plugin.
pub const IO_PROFILER_TRACE_ID: &str = "profiler.trace";

/// Configuration for [`TraceProfilerPlugin`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfilerConfig {
    /// Sample process RSS (KiB) at span entry/exit (Linux `/proc/self/statm`).
    pub capture_rss: bool,
    /// Sample thread CPU time (Linux `/proc/thread-self/schedstat`).
    pub capture_cpu: bool,
    /// Optional cap on stored spans to bound memory during extremely long runs (`None` = unbounded).
    pub max_spans: Option<usize>,
}

impl Default for ProfilerConfig {
    fn default() -> Self {
        Self {
            capture_rss: true,
            capture_cpu: true,
            max_spans: Some(200_000),
        }
    }
}

/// Instantaneous scalar counter sample captured alongside spans.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CounterSample {
    pub name: String,
    pub value: f64,
    pub timestamp_us: u64,
}

/// Per-`(category, name)` aggregated profiling statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileEntry {
    pub category: String,
    pub name: String,
    pub calls: usize,
    pub total_wall_ms: f64,
    pub self_wall_ms: f64,
    pub self_pct: f64,
    pub avg_wall_ms: f64,
    pub max_wall_ms: f64,
    pub total_cpu_ms: Option<f64>,
    /// `total_cpu_ms / total_wall_ms` (>1.0 indicates multi-threaded work, <0.5 indicates wait/I/O).
    pub parallel_efficiency: Option<f64>,
    pub max_rss_delta_kb: i64,
    pub peak_rss_kb: Option<u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub counters_sum: BTreeMap<String, f64>,
}

/// Complete aggregated self-profiling report suitable for terminal display, JSON export, or AI Agents.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileReport {
    pub span_count: usize,
    pub thread_count: usize,
    pub total_wall_ms: f64,
    pub sum_self_wall_ms: f64,
    pub peak_rss_kb: Option<u64>,
    pub rss_delta_kb: Option<i64>,
    pub entries: Vec<ProfileEntry>,
}

impl ProfileReport {
    /// Renders an aligned ASCII summary table of the top `top_k` hotspots sorted by `self_wall_ms`.
    pub fn render_table(&self, top_k: usize) -> String {
        let mut out = String::new();
        let peak_mb = self
            .peak_rss_kb
            .map(|kb| format!("{:.1} MB", kb as f64 / 1024.0))
            .unwrap_or_else(|| "n/a".to_string());
        let delta_mb = self
            .rss_delta_kb
            .map(|kb| format!("{:+.1} MB", kb as f64 / 1024.0))
            .unwrap_or_else(|| "n/a".to_string());
        out.push_str(&format!(
            "Rustulation Self-Profile Report | wall={:.2} ms | spans={} | threads={} | peak_rss={} (delta={})\n",
            self.total_wall_ms, self.span_count, self.thread_count, peak_mb, delta_mb
        ));
        out.push_str(&format!(
            "{:<11} {:<32} {:>6} {:>10} {:>10} {:>6} {:>10} {:>6} {:>9}\n",
            "Category", "Scope", "Calls", "Total(ms)", "Self(ms)", "Self%", "CPU(ms)", "Eff", "dRSS(MB)"
        ));
        out.push_str(&"-".repeat(108));
        out.push('\n');

        let limit = if top_k == 0 { self.entries.len() } else { top_k.min(self.entries.len()) };
        for e in &self.entries[..limit] {
            let cpu_s = e
                .total_cpu_ms
                .map(|c| format!("{c:.2}"))
                .unwrap_or_else(|| "-".to_string());
            let eff_s = e
                .parallel_efficiency
                .map(|v| format!("{v:.2}x"))
                .unwrap_or_else(|| "-".to_string());
            let drss = format!("{:+.2}", e.max_rss_delta_kb as f64 / 1024.0);
            let name = if e.name.len() > 32 {
                format!("{}...", &e.name[..29])
            } else {
                e.name.clone()
            };
            out.push_str(&format!(
                "{:<11} {:<32} {:>6} {:>10.2} {:>10.2} {:>5.1}% {:>10} {:>6} {:>9}\n",
                e.category,
                name,
                e.calls,
                e.total_wall_ms,
                e.self_wall_ms,
                e.self_pct,
                cpu_s,
                eff_s,
                drss
            ));
        }
        out
    }
}

/// Opt-in in-memory trace & summary profiler plugin (`profiler.trace`).
pub struct TraceProfilerPlugin {
    config: ProfilerConfig,
    spans: Mutex<Vec<SpanRecord>>,
    counters: Mutex<Vec<CounterSample>>,
    event_sink: Option<Arc<dyn EventSink>>,
    event_seq: AtomicU64,
}

impl TraceProfilerPlugin {
    pub fn new(config: ProfilerConfig) -> Arc<Self> {
        Arc::new(Self {
            config,
            spans: Mutex::new(Vec::new()),
            counters: Mutex::new(Vec::new()),
            event_sink: None,
            event_seq: AtomicU64::new(1),
        })
    }

    pub fn with_defaults() -> Arc<Self> {
        Self::new(ProfilerConfig::default())
    }

    /// Creates a profiler plugin that also mirrors completed spans as `EventKind::Timing` into an
    /// `EventSink` (for live TUI / JSONL / SQLite streaming).
    pub fn with_event_sink(config: ProfilerConfig, event_sink: Arc<dyn EventSink>) -> Arc<Self> {
        Arc::new(Self {
            config,
            spans: Mutex::new(Vec::new()),
            counters: Mutex::new(Vec::new()),
            event_sink: Some(event_sink),
            event_seq: AtomicU64::new(1),
        })
    }

    /// Activates this profiler plugin in `kernel::profiler` until the returned guard is dropped.
    pub fn activate(self: &Arc<Self>) -> ProfilerSessionGuard {
        activate_profiler(self.clone())
    }

    /// Clears all recorded spans and counter samples.
    pub fn clear(&self) {
        if let Ok(mut s) = self.spans.lock() {
            s.clear();
        }
        if let Ok(mut c) = self.counters.lock() {
            c.clear();
        }
    }

    /// Returns a cloned snapshot of all captured [`SpanRecord`]s.
    pub fn spans(&self) -> Vec<SpanRecord> {
        self.spans
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Returns a cloned snapshot of all captured [`CounterSample`]s.
    pub fn counters(&self) -> Vec<CounterSample> {
        self.counters
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    /// Aggregates captured spans into a [`ProfileReport`] with exact nested self-time subtraction.
    pub fn report(&self) -> ProfileReport {
        let spans = self.spans();
        build_profile_report(&spans)
    }

    /// Exports captured spans & RSS timeline as Chrome Trace / Perfetto JSON (`ui.perfetto.dev`).
    pub fn export_chrome_trace_json(&self) -> String {
        let spans = self.spans();
        let counters = self.counters();
        build_chrome_trace_json(&spans, &counters)
    }

    /// Writes Chrome Trace / Perfetto JSON to `path` (creating parent directories if needed).
    pub fn write_chrome_trace(&self, path: impl AsRef<Path>) -> KernelResult<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent).map_err(|e| {
                DiagnosticError::new(
                    crate::DOMAIN_IO,
                    "IO_WRITE_FAILED",
                    format!("Failed to create directory '{}': {e}", parent.display()),
                )
            })?;
        }
        let payload = self.export_chrome_trace_json();
        fs::write(path, payload).map_err(|e| {
            DiagnosticError::new(
                crate::DOMAIN_IO,
                "IO_WRITE_FAILED",
                format!("Failed to write Chrome trace '{}': {e}", path.display()),
            )
        })
    }

    /// Exports exact self-time folded stacks (`parent;child <self_us>`) for Flamegraph tools.
    pub fn export_folded_stacks(&self) -> String {
        let spans = self.spans();
        build_folded_stacks(&spans)
    }
}

impl ProfilerSink for TraceProfilerPlugin {
    fn on_span(&self, record: SpanRecord) {
        if let Some(es) = &self.event_sink {
            let seq = self.event_seq.fetch_add(1, Ordering::Relaxed);
            es.emit(Event {
                seq,
                timestamp_ms: record.start_us / 1000,
                source: format!("{}:{}", record.category, record.name),
                kind: EventKind::Timing {
                    name: format!("{}.{}", record.category, record.name),
                    duration_ms: record.wall_us as f64 / 1000.0,
                },
            });
        }
        if let Ok(mut guard) = self.spans.lock() {
            if self.config.max_spans.is_none_or(|cap| guard.len() < cap) {
                guard.push(record);
            }
        }
    }

    fn on_counter(&self, name: &str, value: f64, timestamp_us: u64) {
        if let Ok(mut guard) = self.counters.lock() {
            if self.config.max_spans.is_none_or(|cap| guard.len() < cap) {
                guard.push(CounterSample {
                    name: name.to_string(),
                    value,
                    timestamp_us,
                });
            }
        }
    }

    fn capture_rss(&self) -> bool {
        self.config.capture_rss
    }

    fn capture_cpu(&self) -> bool {
        self.config.capture_cpu
    }
}

/// Computes exact child-subtracted self-times and aggregates spans into a [`ProfileReport`].
pub fn build_profile_report(spans: &[SpanRecord]) -> ProfileReport {
    if spans.is_empty() {
        return ProfileReport {
            span_count: 0,
            thread_count: 0,
            total_wall_ms: 0.0,
            sum_self_wall_ms: 0.0,
            peak_rss_kb: None,
            rss_delta_kb: None,
            entries: Vec::new(),
        };
    }

    // Sum direct children wall time per parent_id on the same thread for accurate self-time.
    let mut child_wall_us: BTreeMap<u64, u64> = BTreeMap::new();
    let mut threads = BTreeSet::new();
    let mut min_start = u64::MAX;
    let mut max_end = 0u64;
    let mut first_rss: Option<u64> = None;
    let mut last_rss: Option<u64> = None;
    let mut peak_rss: Option<u64> = None;

    for s in spans {
        threads.insert(s.thread_id);
        min_start = min_start.min(s.start_us);
        max_end = max_end.max(s.start_us.saturating_add(s.wall_us));
        if let Some(pid) = s.parent_id {
            *child_wall_us.entry(pid).or_insert(0) += s.wall_us;
        }
        if let Some(r) = s.rss_before_kb {
            if first_rss.is_none() {
                first_rss = Some(r);
            }
            peak_rss = Some(peak_rss.map_or(r, |p| p.max(r)));
        }
        if let Some(r) = s.rss_after_kb {
            last_rss = Some(r);
            peak_rss = Some(peak_rss.map_or(r, |p| p.max(r)));
        }
    }

    struct Acc {
        calls: usize,
        total_wall_us: u64,
        self_wall_us: u64,
        max_wall_us: u64,
        total_cpu_us: u64,
        has_cpu: bool,
        max_rss_delta_kb: i64,
        peak_rss_kb: Option<u64>,
        counters_sum: BTreeMap<String, f64>,
    }

    let mut grouped: BTreeMap<(String, String), Acc> = BTreeMap::new();
    let mut sum_self_us = 0u64;

    for s in spans {
        let children = child_wall_us.get(&s.span_id).copied().unwrap_or(0);
        let self_us = s.wall_us.saturating_sub(children);
        sum_self_us = sum_self_us.saturating_add(self_us);
        let rss_delta = match (s.rss_before_kb, s.rss_after_kb) {
            (Some(b), Some(a)) => a as i64 - b as i64,
            _ => 0,
        };
        let entry = grouped
            .entry((s.category.clone(), s.name.clone()))
            .or_insert_with(|| Acc {
                calls: 0,
                total_wall_us: 0,
                self_wall_us: 0,
                max_wall_us: 0,
                total_cpu_us: 0,
                has_cpu: false,
                max_rss_delta_kb: i64::MIN,
                peak_rss_kb: None,
                counters_sum: BTreeMap::new(),
            });
        entry.calls += 1;
        entry.total_wall_us = entry.total_wall_us.saturating_add(s.wall_us);
        entry.self_wall_us = entry.self_wall_us.saturating_add(self_us);
        entry.max_wall_us = entry.max_wall_us.max(s.wall_us);
        if let Some(c) = s.cpu_us {
            entry.total_cpu_us = entry.total_cpu_us.saturating_add(c);
            entry.has_cpu = true;
        }
        entry.max_rss_delta_kb = entry.max_rss_delta_kb.max(rss_delta);
        if let Some(r) = s.rss_after_kb {
            entry.peak_rss_kb = Some(entry.peak_rss_kb.map_or(r, |p| p.max(r)));
        }
        for (k, v) in &s.counters {
            *entry.counters_sum.entry(k.clone()).or_insert(0.0) += *v;
        }
    }

    let total_wall_ms = max_end.saturating_sub(min_start) as f64 / 1000.0;
    let sum_self_wall_ms = sum_self_us as f64 / 1000.0;
    let denom_ms = sum_self_wall_ms.max(total_wall_ms).max(1e-9);

    let mut entries: Vec<ProfileEntry> = grouped
        .into_iter()
        .map(|((category, name), acc)| {
            let total_ms = acc.total_wall_us as f64 / 1000.0;
            let self_ms = acc.self_wall_us as f64 / 1000.0;
            let total_cpu_ms = acc.has_cpu.then_some(acc.total_cpu_us as f64 / 1000.0);
            let parallel_efficiency = total_cpu_ms.and_then(|cpu| {
                if total_ms > 1e-6 {
                    Some(cpu / total_ms)
                } else {
                    None
                }
            });
            ProfileEntry {
                category,
                name,
                calls: acc.calls,
                total_wall_ms: total_ms,
                self_wall_ms: self_ms,
                self_pct: (self_ms / denom_ms * 100.0).clamp(0.0, 100.0),
                avg_wall_ms: total_ms / acc.calls.max(1) as f64,
                max_wall_ms: acc.max_wall_us as f64 / 1000.0,
                total_cpu_ms,
                parallel_efficiency,
                max_rss_delta_kb: if acc.max_rss_delta_kb == i64::MIN {
                    0
                } else {
                    acc.max_rss_delta_kb
                },
                peak_rss_kb: acc.peak_rss_kb,
                counters_sum: acc.counters_sum,
            }
        })
        .collect();

    entries.sort_by(|a, b| {
        b.self_wall_ms
            .total_cmp(&a.self_wall_ms)
            .then_with(|| b.total_wall_ms.total_cmp(&a.total_wall_ms))
    });

    let rss_delta_kb = match (first_rss, last_rss) {
        (Some(f), Some(l)) => Some(l as i64 - f as i64),
        _ => None,
    };

    ProfileReport {
        span_count: spans.len(),
        thread_count: threads.len(),
        total_wall_ms,
        sum_self_wall_ms,
        peak_rss_kb: peak_rss,
        rss_delta_kb,
        entries,
    }
}

/// Serializes captured spans and RSS/counter samples into Chrome Trace / Perfetto JSON.
pub fn build_chrome_trace_json(spans: &[SpanRecord], counters: &[CounterSample]) -> String {
    let base_us = spans
        .iter()
        .map(|s| s.start_us)
        .chain(counters.iter().map(|c| c.timestamp_us))
        .min()
        .unwrap_or(0);
    let pid = std::process::id();

    let mut events = Vec::with_capacity(spans.len() * 2 + counters.len());
    for s in spans {
        let mut args = serde_json::Map::new();
        args.insert("span_id".to_string(), json!(s.span_id));
        if let Some(p) = s.parent_id {
            args.insert("parent_id".to_string(), json!(p));
        }
        if let Some(cpu) = s.cpu_us {
            args.insert("cpu_us".to_string(), json!(cpu));
        }
        if let Some(r0) = s.rss_before_kb {
            args.insert("rss_before_kb".to_string(), json!(r0));
        }
        if let Some(r1) = s.rss_after_kb {
            args.insert("rss_after_kb".to_string(), json!(r1));
        }
        for (k, v) in &s.counters {
            args.insert(k.clone(), json!(v));
        }

        events.push(json!({
            "name": s.name,
            "cat": s.category,
            "ph": "X",
            "ts": s.start_us.saturating_sub(base_us),
            "dur": s.wall_us,
            "pid": pid,
            "tid": s.thread_id,
            "args": args,
        }));

        if let Some(rss_kb) = s.rss_after_kb {
            events.push(json!({
                "name": "process_rss_mb",
                "cat": "memory",
                "ph": "C",
                "ts": s.start_us.saturating_add(s.wall_us).saturating_sub(base_us),
                "pid": pid,
                "args": { "rss_mb": rss_kb as f64 / 1024.0 },
            }));
        }
    }

    for c in counters {
        events.push(json!({
            "name": c.name,
            "cat": "counter",
            "ph": "C",
            "ts": c.timestamp_us.saturating_sub(base_us),
            "pid": pid,
            "args": { "value": c.value },
        }));
    }

    serde_json::to_string_pretty(&json!({
        "displayTimeUnit": "ms",
        "traceEvents": events,
    }))
    .unwrap_or_else(|_| "{\"traceEvents\":[]}".to_string())
}

/// Exports exact self-time folded stacks (`cat:root;cat:child <self_us>`) compatible with Flamegraph.
pub fn build_folded_stacks(spans: &[SpanRecord]) -> String {
    let by_id: BTreeMap<u64, &SpanRecord> = spans.iter().map(|s| (s.span_id, s)).collect();
    let mut child_wall_us: BTreeMap<u64, u64> = BTreeMap::new();
    for s in spans {
        if let Some(pid) = s.parent_id {
            *child_wall_us.entry(pid).or_insert(0) += s.wall_us;
        }
    }

    let mut folded: BTreeMap<String, u64> = BTreeMap::new();
    for s in spans {
        let self_us = s
            .wall_us
            .saturating_sub(child_wall_us.get(&s.span_id).copied().unwrap_or(0));
        if self_us == 0 {
            continue;
        }
        let mut chain = Vec::new();
        let mut cur = Some(s);
        let mut guard = 0usize;
        while let Some(node) = cur {
            chain.push(format!("{}:{}", node.category, node.name));
            guard += 1;
            if guard > 64 {
                break;
            }
            cur = node.parent_id.and_then(|pid| by_id.get(&pid).copied());
        }
        chain.reverse();
        *folded.entry(chain.join(";")).or_insert(0) += self_us;
    }

    let mut out = String::new();
    for (stack, us) in folded {
        out.push_str(&format!("{stack} {us}\n"));
    }
    out
}

/// Static `PluginDescriptor` for `profiler.trace` (slot `"profiler"`).
pub fn profiler_trace_descriptor() -> kernel::plugin::PluginDescriptor {
    let mut desc = kernel::plugin::PluginDescriptor::new(
        IO_PROFILER_TRACE_ID,
        PROFILER_SLOT,
        crate::crate_version(),
        "Opt-in zero-cost-when-off self-profiling plugin exporting Perfetto/Chrome Trace JSON, Flamegraph folded stacks, and Top-K summary tables",
    );
    desc.provides = vec![
        PROFILER_SLOT.to_string(),
        IO_PROFILER_TRACE_ID.to_string(),
        "profiler.chrome_trace".to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "TraceProfilerPlugin Configuration",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "capture_rss": { "type": "boolean", "default": true },
            "capture_cpu": { "type": "boolean", "default": true },
            "max_spans": { "type": ["integer", "null"], "default": 200000 }
        }
    });
    desc.deterministic = false;
    desc.comm_side_effects = kernel::plugin::CommSideEffect::None;
    desc.thread_safety = kernel::plugin::ThreadSafety::SendSync;
    desc.lifecycle = kernel::plugin::PluginLifecycle::Session;
    desc
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernel::profiler::ProfileScope;

    #[test]
    fn trace_profiler_plugin_computes_self_time_and_exports_chrome_trace_and_folded_stacks() {
        let prof = TraceProfilerPlugin::with_defaults();
        {
            let _active = prof.activate();
            let mut root = ProfileScope::enter("workflow", "sol_101");
            root.set_counter("subcases", 2.0);
            {
                let mut asm = ProfileScope::enter("assembly", "fem.assemble_linear");
                asm.set_counter("dofs", 600.0);
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            {
                let mut slv = ProfileScope::enter("solver", "solver.factorize");
                slv.set_counter("nnz", 12000.0);
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
        }

        let rep = prof.report();
        assert!(rep.span_count >= 3);
        let root_e = rep.entries.iter().find(|e| e.name == "sol_101").unwrap();
        let slv_e = rep.entries.iter().find(|e| e.name == "solver.factorize").unwrap();
        // Root total includes children, but self_wall_ms subtracts children!
        assert!(root_e.total_wall_ms >= slv_e.total_wall_ms);
        assert!(root_e.self_wall_ms < root_e.total_wall_ms);

        let table = rep.render_table(10);
        assert!(table.contains("solver.factorize"));
        assert!(table.contains("fem.assemble_linear"));

        let trace_str = prof.export_chrome_trace_json();
        let trace_val: serde_json::Value = serde_json::from_str(&trace_str).unwrap();
        assert!(trace_val["traceEvents"].as_array().unwrap().len() >= 3);

        let folded = prof.export_folded_stacks();
        assert!(folded.contains("workflow:sol_101;solver:solver.factorize"));
    }
}
