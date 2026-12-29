//! Opt-in zero-cost microkernel profiling hook (`kernel::profiler`).
//!
//! Profiling is **disabled by default**: when no [`ProfilerSink`] plugin is active,
//! [`ProfileScope::enter`] performs a single relaxed atomic load (~1 ns) with zero heap
//! allocation, zero syscalls, and zero timing overhead.
//!
//! Concrete profilers (Chrome Trace / Perfetto, Flamegraph folded stacks, SQLite history,
//! Tracy, etc.) live outside `kernel` as removable plugins registered in slot
//! [`PROFILER_SLOT`] (`"profiler"`).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Canonical plugin slot for opt-in self-profiling plugins.
pub const PROFILER_SLOT: &str = "profiler";

static PROFILER_ENABLED: AtomicBool = AtomicBool::new(false);
static NEXT_SPAN_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_REG_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_THREAD_ID: AtomicU64 = AtomicU64::new(1);

fn process_epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

fn active_sinks() -> &'static RwLock<Vec<(u64, Arc<dyn ProfilerSink>)>> {
    static SINKS: OnceLock<RwLock<Vec<(u64, Arc<dyn ProfilerSink>)>>> = OnceLock::new();
    SINKS.get_or_init(|| RwLock::new(Vec::new()))
}

thread_local! {
    static THREAD_NUMERIC_ID: u64 = NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed);
    static SPAN_STACK: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

/// Completed execution span emitted to active [`ProfilerSink`] plugins.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpanRecord {
    pub span_id: u64,
    pub parent_id: Option<u64>,
    pub thread_id: u64,
    pub category: String,
    pub name: String,
    /// Microseconds elapsed since process profiler epoch when the span started.
    pub start_us: u64,
    /// Wall-clock duration in microseconds.
    pub wall_us: u64,
    /// Thread CPU execution time in microseconds (`None` if disabled or unsupported on OS).
    pub cpu_us: Option<u64>,
    /// Process resident set size (KiB) at span entry (`None` if disabled or unsupported).
    pub rss_before_kb: Option<u64>,
    /// Process resident set size (KiB) at span exit (`None` if disabled or unsupported).
    pub rss_after_kb: Option<u64>,
    /// Optional domain-agnostic numeric counters attached to this span (e.g. `dofs`, `nnz`, `iters`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub counters: BTreeMap<String, f64>,
}

/// Pluggable sink receiving profiling spans and instantaneous counters.
pub trait ProfilerSink: Send + Sync {
    /// Invoked when a [`ProfileScope`] exits.
    fn on_span(&self, record: SpanRecord);

    /// Invoked when [`record_profile_counter`] emits an instantaneous scalar sample.
    fn on_counter(&self, _name: &str, _value: f64, _timestamp_us: u64) {}

    /// Whether to sample process RSS (KiB) around spans.
    fn capture_rss(&self) -> bool {
        true
    }

    /// Whether to sample thread CPU execution time around spans.
    fn capture_cpu(&self) -> bool {
        true
    }
}

/// Fast-path check: returns `true` iff at least one profiler plugin is currently active.
#[inline]
pub fn is_profiler_enabled() -> bool {
    PROFILER_ENABLED.load(Ordering::Relaxed)
}

/// RAII guard that keeps a [`ProfilerSink`] plugin active until dropped.
///
/// Safe for nested or concurrent sessions: dropping removes only this guard's sink and resets
/// `is_profiler_enabled()` to `false` once the last active guard drops.
pub struct ProfilerSessionGuard {
    reg_id: u64,
}

impl Drop for ProfilerSessionGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = active_sinks().write() {
            guard.retain(|(id, _)| *id != self.reg_id);
            PROFILER_ENABLED.store(!guard.is_empty(), Ordering::Release);
        }
    }
}

/// Activates a [`ProfilerSink`] plugin and returns a [`ProfilerSessionGuard`] that automatically
/// uninstalls it on drop.
pub fn activate_profiler(sink: Arc<dyn ProfilerSink>) -> ProfilerSessionGuard {
    let _ = process_epoch();
    let reg_id = NEXT_REG_ID.fetch_add(1, Ordering::Relaxed);
    if let Ok(mut guard) = active_sinks().write() {
        guard.push((reg_id, sink));
        PROFILER_ENABLED.store(true, Ordering::Release);
    }
    ProfilerSessionGuard { reg_id }
}

/// Emits an instantaneous scalar counter sample to all active profiler plugins.
///
/// Zero-cost no-op when profiling is disabled.
#[inline]
pub fn record_profile_counter(name: &str, value: f64) {
    if !is_profiler_enabled() || !value.is_finite() {
        return;
    }
    let ts_us = process_epoch().elapsed().as_micros() as u64;
    if let Ok(guard) = active_sinks().read() {
        for (_, sink) in guard.iter() {
            sink.on_counter(name, value, ts_us);
        }
    }
}

struct ActiveSpanState {
    span_id: u64,
    parent_id: Option<u64>,
    thread_id: u64,
    category: &'static str,
    name: String,
    start_instant: Instant,
    start_us: u64,
    cpu_start_ns: Option<u64>,
    rss_before_kb: Option<u64>,
    capture_rss: bool,
    capture_cpu: bool,
    counters: BTreeMap<String, f64>,
}

/// RAII profiling scope guard.
///
/// When no profiler plugin is active, [`ProfileScope::enter`] constructs an empty `None` wrapper
/// with a single relaxed atomic check and zero heap allocations.
pub struct ProfileScope {
    active: Option<ActiveSpanState>,
}

impl ProfileScope {
    /// Enters a profiling span if a profiler plugin is currently active; otherwise zero-cost no-op.
    #[inline]
    pub fn enter(category: &'static str, name: &str) -> Self {
        if !is_profiler_enabled() {
            return Self { active: None };
        }
        Self::enter_slow(category, name)
    }

    #[cold]
    fn enter_slow(category: &'static str, name: &str) -> Self {
        let (capture_rss, capture_cpu) = match active_sinks().read() {
            Ok(guard) if !guard.is_empty() => (
                guard.iter().any(|(_, s)| s.capture_rss()),
                guard.iter().any(|(_, s)| s.capture_cpu()),
            ),
            _ => return Self { active: None },
        };

        let span_id = NEXT_SPAN_ID.fetch_add(1, Ordering::Relaxed);
        let thread_id = THREAD_NUMERIC_ID.with(|id| *id);
        let parent_id = SPAN_STACK.with(|stack| {
            let mut s = stack.borrow_mut();
            let p = s.last().copied();
            s.push(span_id);
            p
        });

        let start_instant = Instant::now();
        let start_us = start_instant.saturating_duration_since(process_epoch()).as_micros() as u64;
        let cpu_start_ns = if capture_cpu { read_thread_cpu_ns() } else { None };
        let rss_before_kb = if capture_rss { read_process_rss_kb() } else { None };

        Self {
            active: Some(ActiveSpanState {
                span_id,
                parent_id,
                thread_id,
                category,
                name: name.to_string(),
                start_instant,
                start_us,
                cpu_start_ns,
                rss_before_kb,
                capture_rss,
                capture_cpu,
                counters: BTreeMap::new(),
            }),
        }
    }

    /// Attaches a numeric counter to this span (zero-cost no-op when profiling is disabled).
    #[inline]
    pub fn set_counter(&mut self, key: &str, value: f64) {
        if let Some(state) = self.active.as_mut() {
            if value.is_finite() {
                state.counters.insert(key.to_string(), value);
            }
        }
    }
}

impl Drop for ProfileScope {
    fn drop(&mut self) {
        let Some(state) = self.active.take() else {
            return;
        };
        let wall_us = state.start_instant.elapsed().as_micros() as u64;
        let cpu_us = if state.capture_cpu {
            match (state.cpu_start_ns, read_thread_cpu_ns()) {
                (Some(s), Some(e)) => Some(e.saturating_sub(s) / 1000),
                _ => None,
            }
        } else {
            None
        };
        let rss_after_kb = if state.capture_rss {
            read_process_rss_kb()
        } else {
            None
        };

        SPAN_STACK.with(|stack| {
            let mut s = stack.borrow_mut();
            if s.last().copied() == Some(state.span_id) {
                s.pop();
            } else if let Some(pos) = s.iter().rposition(|&id| id == state.span_id) {
                s.remove(pos);
            }
        });

        let record = SpanRecord {
            span_id: state.span_id,
            parent_id: state.parent_id,
            thread_id: state.thread_id,
            category: state.category.to_string(),
            name: state.name,
            start_us: state.start_us,
            wall_us,
            cpu_us,
            rss_before_kb: state.rss_before_kb,
            rss_after_kb,
            counters: state.counters,
        };

        if let Ok(guard) = active_sinks().read() {
            for (_, sink) in guard.iter() {
                sink.on_span(record.clone());
            }
        }
    }
}

/// Pure safe Rust Linux procfs reader for process resident memory (KiB).
#[cfg(target_os = "linux")]
pub fn read_process_rss_kb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/statm").ok()?;
    let rss_pages: u64 = text.split_whitespace().nth(1)?.parse().ok()?;
    // Linux x86_64/arm64 standard page size is 4 KiB; fallback-safe without libc.
    Some(rss_pages.saturating_mul(4))
}

#[cfg(not(target_os = "linux"))]
pub fn read_process_rss_kb() -> Option<u64> {
    None
}

/// Pure safe Rust Linux procfs reader for thread CPU execution time (nanoseconds).
#[cfg(target_os = "linux")]
fn read_thread_cpu_ns() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    text.split_whitespace().next()?.parse().ok()
}

#[cfg(not(target_os = "linux"))]
fn read_thread_cpu_ns() -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    #[derive(Default)]
    struct VecSink {
        spans: Mutex<Vec<SpanRecord>>,
        counters: Mutex<Vec<(String, f64)>>,
    }

    impl ProfilerSink for VecSink {
        fn on_span(&self, record: SpanRecord) {
            self.spans.lock().unwrap().push(record);
        }
        fn on_counter(&self, name: &str, value: f64, _timestamp_us: u64) {
            self.counters.lock().unwrap().push((name.to_string(), value));
        }
    }

    #[test]
    fn profiler_is_disabled_by_default_and_captures_nested_spans_when_activated() {
        // Inactive scope creates no state.
        let idle = ProfileScope::enter("test", "idle_span");
        assert!(idle.active.is_none());
        drop(idle);

        let sink = Arc::new(VecSink::default());
        {
            let _guard = activate_profiler(sink.clone());
            assert!(is_profiler_enabled());
            {
                let mut outer = ProfileScope::enter("workflow", "outer");
                outer.set_counter("dofs", 1024.0);
                {
                    let mut inner = ProfileScope::enter("solver", "inner");
                    inner.set_counter("iters", 12.0);
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                record_profile_counter("rss_probe", 42.0);
            }
        }

        let spans = sink.spans.lock().unwrap();
        let inner = spans.iter().find(|s| s.name == "inner").expect("inner span");
        let outer = spans.iter().find(|s| s.name == "outer").expect("outer span");
        assert_eq!(inner.parent_id, Some(outer.span_id));
        assert!(inner.wall_us >= 1000);
        assert!(outer.wall_us >= inner.wall_us);
        assert_eq!(outer.counters.get("dofs"), Some(&1024.0));
        assert_eq!(inner.counters.get("iters"), Some(&12.0));
        let counters = sink.counters.lock().unwrap();
        assert!(counters.iter().any(|(k, v)| k == "rss_probe" && *v == 42.0));
    }
}
