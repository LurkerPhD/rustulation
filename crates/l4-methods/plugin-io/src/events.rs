//! Structured JSONL event sink (`io.jsonl_events`), `summary.json` aggregator, and
//! zero-dependency self-contained single-file HTML dashboard renderer.

use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use kernel::telemetry::{DiagnosticError, Event, EventKind, EventSink, KernelResult};
use serde::{Deserialize, Serialize};

use crate::error::{fs_err, IoPluginError};

/// Plugin identifier for the JSONL event + summary sink.
pub const IO_JSONL_EVENTS_ID: &str = "io.jsonl_events";

/// Aggregated static equilibrium self-check status extracted from telemetry events.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EquilibriumSummary {
    pub passed: Option<bool>,
    pub force_error: Option<f64>,
    pub moment_error: Option<f64>,
    pub tolerance: Option<f64>,
}

/// Peak/extrema summary for a named scalar telemetry metric.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeakMetric {
    pub name: String,
    pub unit: Option<String>,
    pub count: u64,
    pub min: f64,
    pub max: f64,
    pub last: f64,
}

/// Aggregated timing summary for a named pass or solver stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TimingSummary {
    pub name: String,
    pub calls: u64,
    pub total_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub last_ms: f64,
}

/// Snapshot branch state recorded from `EventKind::Branch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BranchSummary {
    pub branch_id: String,
    pub parent_id: Option<String>,
    pub status: String,
    pub last_seq: u64,
    pub updates: u64,
}

/// Latest progress indicator captured from `EventKind::Progress`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgressSummary {
    pub stage: String,
    pub current: u64,
    pub total: Option<u64>,
    pub message: Option<String>,
}

/// Single residual history point for log-residual convergence plotting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualPoint {
    pub seq: u64,
    pub index: usize,
    pub name: String,
    pub value: f64,
}

/// Structured run summary written to `summary.json`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunSummary {
    pub total_events: u64,
    pub progress: Option<ProgressSummary>,
    pub equilibrium: EquilibriumSummary,
    pub peak_metrics: BTreeMap<String, PeakMetric>,
    pub residual_history: Vec<ResidualPoint>,
    pub timings: BTreeMap<String, TimingSummary>,
    pub branches: BTreeMap<String, BranchSummary>,
    pub failures: Vec<DiagnosticError>,
}

impl RunSummary {
    /// Incorporates a single telemetry `Event` into the aggregated summary.
    pub fn record(&mut self, event: &Event) {
        self.total_events += 1;
        match &event.kind {
            EventKind::Progress {
                stage,
                current,
                total,
                message,
            } => {
                self.progress = Some(ProgressSummary {
                    stage: stage.clone(),
                    current: *current,
                    total: *total,
                    message: message.clone(),
                });
            }
            EventKind::Metric {
                name,
                value,
                unit,
                tags,
            } => {
                if value.is_finite() {
                    self.peak_metrics
                        .entry(name.clone())
                        .and_modify(|m| {
                            m.count += 1;
                            if *value < m.min {
                                m.min = *value;
                            }
                            if *value > m.max {
                                m.max = *value;
                            }
                            m.last = *value;
                            if m.unit.is_none() {
                                m.unit = unit.clone();
                            }
                        })
                        .or_insert_with(|| PeakMetric {
                            name: name.clone(),
                            unit: unit.clone(),
                            count: 1,
                            min: *value,
                            max: *value,
                            last: *value,
                        });

                    if is_residual_metric(name, tags) {
                        let idx = self.residual_history.len();
                        self.residual_history.push(ResidualPoint {
                            seq: event.seq,
                            index: idx,
                            name: name.clone(),
                            value: *value,
                        });
                    }
                    self.update_equilibrium_from_metric(name, *value);
                }
            }
            EventKind::Timing { name, duration_ms } => {
                if duration_ms.is_finite() {
                    self.timings
                        .entry(name.clone())
                        .and_modify(|t| {
                            t.calls += 1;
                            t.total_ms += *duration_ms;
                            if *duration_ms < t.min_ms {
                                t.min_ms = *duration_ms;
                            }
                            if *duration_ms > t.max_ms {
                                t.max_ms = *duration_ms;
                            }
                            t.last_ms = *duration_ms;
                        })
                        .or_insert_with(|| TimingSummary {
                            name: name.clone(),
                            calls: 1,
                            total_ms: *duration_ms,
                            min_ms: *duration_ms,
                            max_ms: *duration_ms,
                            last_ms: *duration_ms,
                        });
                }
            }
            EventKind::Branch {
                branch_id,
                parent_id,
                status,
            } => {
                self.branches
                    .entry(branch_id.clone())
                    .and_modify(|b| {
                        if parent_id.is_some() {
                            b.parent_id = parent_id.clone();
                        }
                        b.status = status.clone();
                        b.last_seq = event.seq;
                        b.updates += 1;
                    })
                    .or_insert_with(|| BranchSummary {
                        branch_id: branch_id.clone(),
                        parent_id: parent_id.clone(),
                        status: status.clone(),
                        last_seq: event.seq,
                        updates: 1,
                    });
            }
            EventKind::Failure { error } => {
                self.failures.push(error.clone());
            }
            EventKind::Custom { kind, payload } => {
                if kind == "equilibrium" || kind == "static_equilibrium" {
                    if let Some(p) = payload.get("passed").and_then(|v| v.as_bool()) {
                        self.equilibrium.passed = Some(p);
                    }
                    if let Some(fe) = payload.get("force_error").and_then(|v| v.as_f64()) {
                        self.equilibrium.force_error = Some(fe);
                    }
                    if let Some(me) = payload.get("moment_error").and_then(|v| v.as_f64()) {
                        self.equilibrium.moment_error = Some(me);
                    }
                    if let Some(tol) = payload.get("tolerance").and_then(|v| v.as_f64()) {
                        self.equilibrium.tolerance = Some(tol);
                    }
                }
            }
        }
    }

    fn update_equilibrium_from_metric(&mut self, name: &str, value: f64) {
        let lower = name.to_ascii_lowercase();
        if lower == "equilibrium.force_error" || lower == "equilibrium_force_error" {
            self.equilibrium.force_error = Some(value);
        } else if lower == "equilibrium.moment_error" || lower == "equilibrium_moment_error" {
            self.equilibrium.moment_error = Some(value);
        } else if lower == "equilibrium.tolerance" || lower == "equilibrium_tolerance" {
            self.equilibrium.tolerance = Some(value);
        } else if lower == "equilibrium.passed" || lower == "equilibrium_passed" {
            self.equilibrium.passed = Some(value != 0.0);
            return;
        } else {
            return;
        }
        if let (Some(fe), Some(me)) =
            (self.equilibrium.force_error, self.equilibrium.moment_error)
        {
            let tol = self.equilibrium.tolerance.unwrap_or(1e-11);
            self.equilibrium.passed = Some(fe <= tol && me <= tol);
        }
    }
}

fn is_residual_metric(name: &str, tags: &BTreeMap<String, String>) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("residual")
        || tags
            .get("kind")
            .map(|k| k.eq_ignore_ascii_case("residual"))
            .unwrap_or(false)
}

struct JsonlSinkInner {
    writer: BufWriter<File>,
    summary: RunSummary,
    last_io_error: Option<String>,
}

/// Thread-safe streaming `EventSink` writing `events.jsonl` and `summary.json` into a run directory.
pub struct JsonlEventSink {
    run_dir: PathBuf,
    events_path: PathBuf,
    summary_path: PathBuf,
    inner: Mutex<JsonlSinkInner>,
}

impl JsonlEventSink {
    /// Creates (or truncates) `events.jsonl` and prepares `summary.json` inside `run_dir`.
    pub fn new(run_dir: impl Into<PathBuf>) -> KernelResult<Self> {
        let run_dir = run_dir.into();
        fs::create_dir_all(&run_dir).map_err(|e| fs_err(run_dir.display().to_string(), e))?;
        let events_path = run_dir.join("events.jsonl");
        let summary_path = run_dir.join("summary.json");
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&events_path)
            .map_err(|e| fs_err(events_path.display().to_string(), e))?;
        Ok(Self {
            run_dir,
            events_path,
            summary_path,
            inner: Mutex::new(JsonlSinkInner {
                writer: BufWriter::new(file),
                summary: RunSummary::default(),
                last_io_error: None,
            }),
        })
    }

    pub fn run_dir(&self) -> &Path {
        &self.run_dir
    }

    pub fn events_path(&self) -> &Path {
        &self.events_path
    }

    pub fn summary_path(&self) -> &Path {
        &self.summary_path
    }

    /// Returns a snapshot of the current aggregated `RunSummary`.
    pub fn summary(&self) -> RunSummary {
        self.inner
            .lock()
            .expect("JsonlEventSink mutex poisoned")
            .summary
            .clone()
    }

    /// Flushes `events.jsonl` and writes `summary.json`, returning the persisted `RunSummary`.
    pub fn write_summary(&self) -> KernelResult<RunSummary> {
        let mut guard = self.inner.lock().expect("JsonlEventSink mutex poisoned");
        guard
            .writer
            .flush()
            .map_err(|e| fs_err(self.events_path.display().to_string(), e))?;
        if let Some(err_msg) = guard.last_io_error.take() {
            return Err(DiagnosticError::new(
                crate::error::DOMAIN_IO,
                "IO_ERROR",
                err_msg,
            ));
        }
        let summary = guard.summary.clone();
        drop(guard);

        let json = serde_json::to_string_pretty(&summary).map_err(IoPluginError::from)?;
        fs::write(&self.summary_path, json)
            .map_err(|e| fs_err(self.summary_path.display().to_string(), e))?;
        Ok(summary)
    }
}

impl EventSink for JsonlEventSink {
    fn emit(&self, event: Event) {
        let mut guard = self.inner.lock().expect("JsonlEventSink mutex poisoned");
        guard.summary.record(&event);
        match serde_json::to_string(&event) {
            Ok(line) => {
                if let Err(e) = writeln!(guard.writer, "{line}") {
                    guard.last_io_error = Some(format!(
                        "Failed writing to '{}': {e}",
                        self.events_path.display()
                    ));
                }
            }
            Err(e) => {
                guard.last_io_error = Some(format!("Failed serializing Event: {e}"));
            }
        }
    }

    fn flush(&self) -> KernelResult<()> {
        self.write_summary().map(|_| ())
    }
}

/// Reads all structured `Event`s from an `events.jsonl` file.
pub fn read_events_jsonl(path: &Path) -> KernelResult<Vec<Event>> {
    let file = File::open(path).map_err(|e| fs_err(path.display().to_string(), e))?;
    let reader = BufReader::new(file);
    let mut events = Vec::new();
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| fs_err(path.display().to_string(), e))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ev: Event = serde_json::from_str(trimmed).map_err(|e| {
            DiagnosticError::new(
                crate::error::DOMAIN_IO,
                "JSON_ERROR",
                format!("Failed parsing events.jsonl line {}: {e}", line_idx + 1),
            )
            .with_context_usize("line", line_idx + 1)
        })?;
        events.push(ev);
    }
    Ok(events)
}

/// Rebuilds a `RunSummary` from a slice of `Event`s.
pub fn summarize_events(events: &[Event]) -> RunSummary {
    let mut summary = RunSummary::default();
    for ev in events {
        summary.record(ev);
    }
    summary
}

/// Renders a zero-dependency, self-contained single-file HTML5 dashboard from `events` and `summary`.
///
/// Includes:
/// - Static equilibrium traffic light (PASS / FAIL / PENDING) with `e_F` and `e_M`
/// - Inline SVG log10-residual convergence curve
/// - Snapshot branch tree with parent/child hierarchy and status badges
/// - Pass timing horizontal bars and tabular breakdown
/// - Peak metrics table and diagnostic failures panel
pub fn render_static_dashboard_html(events: &[Event], summary: &RunSummary) -> String {
    let (eq_class, eq_label) = match summary.equilibrium.passed {
        Some(true) => ("eq-pass", "PASS"),
        Some(false) => ("eq-fail", "FAIL"),
        None => ("eq-pending", "PENDING"),
    };
    let eq_ef = summary
        .equilibrium
        .force_error
        .map(|v| format!("{v:.3e}"))
        .unwrap_or_else(|| "n/a".to_string());
    let eq_em = summary
        .equilibrium
        .moment_error
        .map(|v| format!("{v:.3e}"))
        .unwrap_or_else(|| "n/a".to_string());

    let residual_svg = render_residual_svg(&summary.residual_history);
    let branch_html = render_branch_tree_html(&summary.branches);
    let timings_html = render_timings_html(&summary.timings);
    let metrics_html = render_metrics_html(&summary.peak_metrics);
    let failures_html = render_failures_html(&summary.failures);
    let progress_text = summary
        .progress
        .as_ref()
        .map(|p| {
            let frac = p
                .total
                .map(|t| format!("{}/{}", p.current, t))
                .unwrap_or_else(|| format!("{}", p.current));
            let msg = p
                .message
                .as_deref()
                .map(|m| format!(" — {}", html_escape(m)))
                .unwrap_or_default();
            format!("{} ({frac}){msg}", html_escape(&p.stage))
        })
        .unwrap_or_else(|| "No progress events".to_string());

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Rustulation Run Dashboard</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --border:#334155; --fg:#e2e8f0; --muted:#94a3b8; --pass:#22c55e; --fail:#ef4444; --warn:#f59e0b; --accent:#38bdf8; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:13px; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:16px; padding:16px 20px; background:var(--card); border:1px solid var(--border); border-radius:10px; margin-bottom:20px; }}
  h1 {{ margin:0; font-size:18px; letter-spacing:0.4px; }}
  .meta {{ color:var(--muted); margin-top:4px; }}
  .traffic-light {{ display:flex; align-items:center; gap:10px; padding:10px 14px; border-radius:8px; border:1px solid var(--border); background:#0b1220; }}
  .lamp {{ width:14px; height:14px; border-radius:50%; display:inline-block; }}
  .eq-pass .lamp {{ background:var(--pass); box-shadow:0 0 10px var(--pass); }}
  .eq-fail .lamp {{ background:var(--fail); box-shadow:0 0 10px var(--fail); }}
  .eq-pending .lamp {{ background:var(--warn); box-shadow:0 0 8px var(--warn); }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:18px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
  .card h2 {{ margin:0 0 12px 0; font-size:14px; color:var(--accent); text-transform:uppercase; letter-spacing:0.6px; }}
  table {{ width:100%; border-collapse:collapse; }}
  th, td {{ text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); }}
  th {{ color:var(--muted); font-weight:600; }}
  .bar-wrap {{ background:#0b1220; border-radius:4px; height:10px; width:100%; overflow:hidden; }}
  .bar-fill {{ background:var(--accent); height:100%; }}
  .branch-tree {{ list-style:none; padding-left:0; margin:0; }}
  .branch-item {{ padding:6px 8px; margin:4px 0; background:#0b1220; border-left:3px solid var(--accent); border-radius:4px; }}
  .badge {{ display:inline-block; padding:2px 6px; border-radius:4px; font-size:11px; background:#334155; color:var(--fg); margin-left:8px; }}
  .diag-item {{ padding:8px 10px; margin-bottom:8px; background:#2b1215; border:1px solid var(--fail); border-radius:6px; }}
  svg {{ width:100%; height:auto; display:block; background:#0b1220; border-radius:6px; }}
</style>
</head>
<body>
<header>
  <div>
    <h1>Rustulation Telemetry Dashboard</h1>
    <div class="meta">Events: {events_len} (summary: {total_events}) | Progress: {progress_text}</div>
  </div>
  <div class="traffic-light {eq_class}" data-equilibrium="{eq_label}">
    <span class="lamp"></span>
    <div>
      <div><strong>Static Equilibrium: {eq_label}</strong></div>
      <div class="meta">e_F = {eq_ef} | e_M = {eq_em}</div>
    </div>
  </div>
</header>

<div class="grid">
  <section class="card" id="residual-panel">
    <h2>Log-Residual Convergence</h2>
    {residual_svg}
  </section>

  <section class="card" id="branch-panel">
    <h2>Snapshot Branch Tree</h2>
    {branch_html}
  </section>

  <section class="card" id="timing-panel">
    <h2>Pass Timings</h2>
    {timings_html}
  </section>

  <section class="card" id="metrics-panel">
    <h2>Peak Metrics &amp; Diagnostics</h2>
    {metrics_html}
    {failures_html}
  </section>
</div>
</body>
</html>
"#,
        events_len = events.len(),
        total_events = summary.total_events,
    )
}

/// Reads `events.jsonl` and `summary.json` from `run_dir` and renders the static HTML dashboard.
pub fn render_static_dashboard_from_dir(run_dir: &Path) -> KernelResult<String> {
    let events_path = run_dir.join("events.jsonl");
    let summary_path = run_dir.join("summary.json");
    let events = read_events_jsonl(&events_path)?;
    let summary: RunSummary = if summary_path.exists() {
        let raw = fs::read_to_string(&summary_path)
            .map_err(|e| fs_err(summary_path.display().to_string(), e))?;
        serde_json::from_str(&raw).map_err(IoPluginError::from)?
    } else {
        summarize_events(&events)
    };
    Ok(render_static_dashboard_html(&events, &summary))
}

/// Renders the static HTML dashboard from `run_dir` and writes it to `output_html`.
pub fn write_static_dashboard_html(run_dir: &Path, output_html: &Path) -> KernelResult<PathBuf> {
    let html = render_static_dashboard_from_dir(run_dir)?;
    if let Some(parent) = output_html.parent() {
        fs::create_dir_all(parent).map_err(|e| fs_err(parent.display().to_string(), e))?;
    }
    fs::write(output_html, html).map_err(|e| fs_err(output_html.display().to_string(), e))?;
    Ok(output_html.to_path_buf())
}

fn render_residual_svg(points: &[ResidualPoint]) -> String {
    let width = 520.0_f64;
    let height = 220.0_f64;
    let pad_l = 56.0_f64;
    let pad_r = 18.0_f64;
    let pad_t = 16.0_f64;
    let pad_b = 32.0_f64;
    let plot_w = width - pad_l - pad_r;
    let plot_h = height - pad_t - pad_b;

    if points.is_empty() {
        return format!(
            r##"<svg viewBox="0 0 {width} {height}" role="img" aria-label="Log-residual curve"><text x="260" y="110" text-anchor="middle" fill="#94a3b8" font-size="13">No residual metrics recorded</text></svg>"##
        );
    }

    let log_vals: Vec<f64> = points
        .iter()
        .map(|p| p.value.abs().max(1e-30).log10())
        .collect();
    let mut y_min = log_vals.iter().copied().fold(f64::INFINITY, f64::min).floor();
    let mut y_max = log_vals
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    if (y_max - y_min).abs() < 1.0 {
        y_min -= 1.0;
        y_max += 1.0;
    }

    let x_denom = (points.len().saturating_sub(1)).max(1) as f64;
    let mut polyline = String::new();
    let mut circles = String::new();

    for (i, &ly) in log_vals.iter().enumerate() {
        let x = pad_l + (i as f64 / x_denom) * plot_w;
        let y_frac = (ly - y_min) / (y_max - y_min);
        let y = pad_t + (1.0 - y_frac) * plot_h;
        if !polyline.is_empty() {
            polyline.push(' ');
        }
        let _ = write!(&mut polyline, "{x:.1},{y:.1}");
        let _ = write!(
            &mut circles,
            r##"<circle cx="{x:.1}" cy="{y:.1}" r="3.2" fill="#38bdf8"><title>#{i}: {:.3e}</title></circle>"##,
            points[i].value
        );
    }

    let mut grid = String::new();
    for tick in 0..=4 {
        let frac = (tick as f64) / 4.0;
        let y = pad_t + frac * plot_h;
        let val = y_max - frac * (y_max - y_min);
        let _ = write!(
            &mut grid,
            r##"<line x1="{pad_l:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="#1e293b" stroke-width="1"/><text x="{:.1}" y="{:.1}" text-anchor="end" fill="#94a3b8" font-size="10">1e{val:.0}</text>"##,
            width - pad_r,
            pad_l - 6.0,
            y + 3.0
        );
    }

    format!(
        r##"<svg viewBox="0 0 {width} {height}" role="img" aria-label="Log-residual curve">{grid}<polyline fill="none" stroke="#38bdf8" stroke-width="2" points="{polyline}"/>{circles}<text x="{:.1}" y="{:.1}" text-anchor="middle" fill="#94a3b8" font-size="10">Iteration / Sample (0..{})</text></svg>"##,
        pad_l + plot_w * 0.5,
        height - 8.0,
        points.len().saturating_sub(1)
    )
}

fn render_branch_tree_html(branches: &BTreeMap<String, BranchSummary>) -> String {
    if branches.is_empty() {
        return "<p class=\"meta\">No snapshot branches recorded.</p>".to_string();
    }

    let mut children: BTreeMap<Option<String>, Vec<&BranchSummary>> = BTreeMap::new();
    for b in branches.values() {
        let parent_key = b
            .parent_id
            .as_ref()
            .filter(|pid| branches.contains_key(*pid))
            .cloned();
        children.entry(parent_key).or_default().push(b);
    }

    let mut out = String::from("<ul class=\"branch-tree\">");
    let mut visited = std::collections::BTreeSet::new();
    fn emit_subtree(
        parent: &Option<String>,
        depth: usize,
        children: &BTreeMap<Option<String>, Vec<&BranchSummary>>,
        visited: &mut std::collections::BTreeSet<String>,
        out: &mut String,
    ) {
        if let Some(nodes) = children.get(parent) {
            for b in nodes {
                if !visited.insert(b.branch_id.clone()) {
                    continue;
                }
                let margin = depth * 18;
                let parent_note = b
                    .parent_id
                    .as_deref()
                    .map(|p| format!(" <span class=\"meta\">← {}</span>", html_escape(p)))
                    .unwrap_or_default();
                let _ = write!(
                    out,
                    "<li class=\"branch-item\" style=\"margin-left:{margin}px\"><strong>{}</strong>{}<span class=\"badge\">{}</span></li>",
                    html_escape(&b.branch_id),
                    parent_note,
                    html_escape(&b.status)
                );
                emit_subtree(&Some(b.branch_id.clone()), depth + 1, children, visited, out);
            }
        }
    }
    emit_subtree(&None, 0, &children, &mut visited, &mut out);
    // Emit any remaining branches (e.g. cyclic references) cleanly.
    for b in branches.values() {
        if visited.insert(b.branch_id.clone()) {
            let _ = write!(
                &mut out,
                "<li class=\"branch-item\"><strong>{}</strong><span class=\"badge\">{}</span></li>",
                html_escape(&b.branch_id),
                html_escape(&b.status)
            );
        }
    }
    out.push_str("</ul>");
    out
}

fn render_timings_html(timings: &BTreeMap<String, TimingSummary>) -> String {
    if timings.is_empty() {
        return "<p class=\"meta\">No pass timings recorded.</p>".to_string();
    }
    let mut rows: Vec<&TimingSummary> = timings.values().collect();
    rows.sort_by(|a, b| b.total_ms.total_cmp(&a.total_ms));
    let max_total = rows.first().map(|r| r.total_ms).unwrap_or(1.0).max(1e-9);

    let mut out = String::from(
        "<table><thead><tr><th>Pass</th><th>Calls</th><th>Total (ms)</th><th>Max (ms)</th><th style=\"width:30%\">Share</th></tr></thead><tbody>",
    );
    for t in rows {
        let pct = ((t.total_ms / max_total) * 100.0).clamp(0.0, 100.0);
        let _ = write!(
            &mut out,
            "<tr><td>{}</td><td>{}</td><td>{:.3}</td><td>{:.3}</td><td><div class=\"bar-wrap\"><div class=\"bar-fill\" style=\"width:{pct:.1}%\"></div></div></td></tr>",
            html_escape(&t.name),
            t.calls,
            t.total_ms,
            t.max_ms
        );
    }
    out.push_str("</tbody></table>");
    out
}

fn render_metrics_html(metrics: &BTreeMap<String, PeakMetric>) -> String {
    if metrics.is_empty() {
        return "<p class=\"meta\">No metrics recorded.</p>".to_string();
    }
    let mut out = String::from(
        "<table><thead><tr><th>Metric</th><th>Min</th><th>Max</th><th>Last</th><th>Unit</th></tr></thead><tbody>",
    );
    for m in metrics.values() {
        let unit = m.unit.as_deref().unwrap_or("-");
        let _ = write!(
            &mut out,
            "<tr><td>{}</td><td>{:.4e}</td><td>{:.4e}</td><td>{:.4e}</td><td>{}</td></tr>",
            html_escape(&m.name),
            m.min,
            m.max,
            m.last,
            html_escape(unit)
        );
    }
    out.push_str("</tbody></table>");
    out
}

fn render_failures_html(failures: &[DiagnosticError]) -> String {
    if failures.is_empty() {
        return "<p class=\"meta\" style=\"margin-top:12px\">Diagnostics: 0 failures.</p>"
            .to_string();
    }
    let mut out = String::from("<div style=\"margin-top:12px\">");
    for f in failures {
        let _ = write!(
            &mut out,
            "<div class=\"diag-item\"><strong>[{}::{}]</strong> {}</div>",
            html_escape(f.domain.as_str()),
            html_escape(f.code.as_str()),
            html_escape(&f.message)
        );
    }
    out.push_str("</div>");
    out
}

fn html_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}
