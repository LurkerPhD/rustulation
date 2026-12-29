//! Thread-safe live dashboard state model driven purely by `kernel::telemetry::Event`.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use kernel::telemetry::{Event, EventKind, EventSink};

/// Latest execution progress state shown in the dashboard progress gauge.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ProgressState {
    pub stage: String,
    pub current: u64,
    pub total: Option<u64>,
    pub message: Option<String>,
}

impl ProgressState {
    /// Returns progress ratio clamped to `[0.0, 1.0]`.
    pub fn ratio(&self) -> f64 {
        match self.total {
            Some(total) if total > 0 => (self.current as f64 / total as f64).clamp(0.0, 1.0),
            _ => 0.0,
        }
    }
}

/// Static equilibrium self-check traffic-light status.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum EquilibriumStatus {
    #[default]
    Unknown,
    Pass {
        force_error: Option<f64>,
        moment_error: Option<f64>,
    },
    Fail {
        force_error: Option<f64>,
        moment_error: Option<f64>,
    },
}

/// Snapshot branch node rendered in the branch tree panel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BranchNode {
    pub branch_id: String,
    pub parent_id: Option<String>,
    pub status: String,
    pub last_seq: u64,
}

/// Aggregated timing record for a single pass or solver stage.
#[derive(Debug, Clone, PartialEq)]
pub struct PassTiming {
    pub name: String,
    pub calls: u64,
    pub total_ms: f64,
    pub last_ms: f64,
    pub max_ms: f64,
}

/// Latest and extrema values for a tracked scalar metric.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricSample {
    pub name: String,
    pub last_value: f64,
    pub min_value: f64,
    pub max_value: f64,
    pub unit: Option<String>,
}

/// Active diagnostic entry extracted from `EventKind::Failure`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveDiagnostic {
    pub seq: u64,
    pub source: String,
    pub domain: String,
    pub code: String,
    pub message: String,
    pub suggestions: Vec<String>,
}

/// Complete live dashboard state consumed by `render_frame`.
#[derive(Debug, Clone, PartialEq)]
pub struct TuiState {
    pub title: String,
    pub events_received: u64,
    pub progress: ProgressState,
    /// `(sample_index, log10(max(|residual|, 1e-30)))` points for the convergence chart.
    pub residual_history: Vec<(f64, f64)>,
    /// Raw residual values aligned with `residual_history`.
    pub raw_residuals: Vec<f64>,
    /// Monotonic counter for x-axis sample indices (preserved across rolling-window eviction).
    pub residual_sample_counter: u64,
    pub branches: BTreeMap<String, BranchNode>,
    pub equilibrium: EquilibriumStatus,
    pub equilibrium_tolerance: f64,
    pub last_force_error: Option<f64>,
    pub last_moment_error: Option<f64>,
    pub pass_timings: BTreeMap<String, PassTiming>,
    pub metrics: BTreeMap<String, MetricSample>,
    pub diagnostics: Vec<ActiveDiagnostic>,
    pub max_residual_points: usize,
    pub max_diagnostics: usize,
}

impl Default for TuiState {
    fn default() -> Self {
        Self {
            title: "Rustulation Live Dashboard".to_string(),
            events_received: 0,
            progress: ProgressState::default(),
            residual_history: Vec::new(),
            raw_residuals: Vec::new(),
            residual_sample_counter: 0,
            branches: BTreeMap::new(),
            equilibrium: EquilibriumStatus::Unknown,
            equilibrium_tolerance: 1e-11,
            last_force_error: None,
            last_moment_error: None,
            pass_timings: BTreeMap::new(),
            metrics: BTreeMap::new(),
            diagnostics: Vec::new(),
            max_residual_points: 512,
            max_diagnostics: 64,
        }
    }
}

impl TuiState {
    pub fn with_title(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            ..Self::default()
        }
    }

    /// Applies one telemetry `Event` to update all live dashboard panels.
    pub fn apply_event(&mut self, event: &Event) {
        self.events_received += 1;
        match &event.kind {
            EventKind::Progress {
                stage,
                current,
                total,
                message,
            } => {
                self.progress = ProgressState {
                    stage: stage.clone(),
                    current: *current,
                    total: *total,
                    message: message.clone(),
                };
            }
            EventKind::Metric {
                name,
                value,
                unit,
                tags,
            } => {
                if !value.is_finite() {
                    return;
                }
                self.metrics
                    .entry(name.clone())
                    .and_modify(|m| {
                        m.last_value = *value;
                        if *value < m.min_value {
                            m.min_value = *value;
                        }
                        if *value > m.max_value {
                            m.max_value = *value;
                        }
                        if m.unit.is_none() {
                            m.unit = unit.clone();
                        }
                    })
                    .or_insert_with(|| MetricSample {
                        name: name.clone(),
                        last_value: *value,
                        min_value: *value,
                        max_value: *value,
                        unit: unit.clone(),
                    });

                let lower = name.to_ascii_lowercase();
                let is_residual = lower.contains("residual")
                    || tags
                        .get("kind")
                        .map(|k| k.eq_ignore_ascii_case("residual"))
                        .unwrap_or(false);
                if is_residual {
                    let idx = self.residual_sample_counter as f64;
                    self.residual_sample_counter += 1;
                    let log_val = value.abs().max(1e-30).log10();
                    self.raw_residuals.push(*value);
                    self.residual_history.push((idx, log_val));
                    if self.residual_history.len() > self.max_residual_points {
                        let excess = self.residual_history.len() - self.max_residual_points;
                        self.residual_history.drain(0..excess);
                        self.raw_residuals.drain(0..excess);
                    }
                }

                self.update_equilibrium_metric(&lower, *value);
            }
            EventKind::Timing { name, duration_ms } => {
                if !duration_ms.is_finite() {
                    return;
                }
                self.pass_timings
                    .entry(name.clone())
                    .and_modify(|t| {
                        t.calls += 1;
                        t.total_ms += *duration_ms;
                        t.last_ms = *duration_ms;
                        if *duration_ms > t.max_ms {
                            t.max_ms = *duration_ms;
                        }
                    })
                    .or_insert_with(|| PassTiming {
                        name: name.clone(),
                        calls: 1,
                        total_ms: *duration_ms,
                        last_ms: *duration_ms,
                        max_ms: *duration_ms,
                    });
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
                    })
                    .or_insert_with(|| BranchNode {
                        branch_id: branch_id.clone(),
                        parent_id: parent_id.clone(),
                        status: status.clone(),
                        last_seq: event.seq,
                    });
            }
            EventKind::Failure { error } => {
                self.diagnostics.push(ActiveDiagnostic {
                    seq: event.seq,
                    source: event.source.clone(),
                    domain: error.domain.as_str().to_string(),
                    code: error.code.as_str().to_string(),
                    message: error.message.clone(),
                    suggestions: error
                        .suggestions
                        .iter()
                        .map(|s| s.description.clone())
                        .collect(),
                });
                if self.diagnostics.len() > self.max_diagnostics {
                    let excess = self.diagnostics.len() - self.max_diagnostics;
                    self.diagnostics.drain(0..excess);
                }
            }
            EventKind::Custom { kind, payload } => {
                if kind == "equilibrium" || kind == "static_equilibrium" {
                    if let Some(fe) = payload.get("force_error").and_then(|v| v.as_f64()) {
                        self.last_force_error = Some(fe);
                    }
                    if let Some(me) = payload.get("moment_error").and_then(|v| v.as_f64()) {
                        self.last_moment_error = Some(me);
                    }
                    if let Some(tol) = payload.get("tolerance").and_then(|v| v.as_f64()) {
                        if tol.is_finite() && tol > 0.0 {
                            self.equilibrium_tolerance = tol;
                        }
                    }
                    if let Some(passed) = payload.get("passed").and_then(|v| v.as_bool()) {
                        self.equilibrium = if passed {
                            EquilibriumStatus::Pass {
                                force_error: self.last_force_error,
                                moment_error: self.last_moment_error,
                            }
                        } else {
                            EquilibriumStatus::Fail {
                                force_error: self.last_force_error,
                                moment_error: self.last_moment_error,
                            }
                        };
                    }
                }
            }
        }
    }

    fn update_equilibrium_metric(&mut self, lower_name: &str, value: f64) {
        if lower_name == "equilibrium.force_error" || lower_name == "equilibrium_force_error" {
            self.last_force_error = Some(value);
        } else if lower_name == "equilibrium.moment_error"
            || lower_name == "equilibrium_moment_error"
        {
            self.last_moment_error = Some(value);
        } else if lower_name == "equilibrium.tolerance" || lower_name == "equilibrium_tolerance" {
            if value > 0.0 {
                self.equilibrium_tolerance = value;
            }
        } else if lower_name == "equilibrium.passed" || lower_name == "equilibrium_passed" {
            self.equilibrium = if value != 0.0 {
                EquilibriumStatus::Pass {
                    force_error: self.last_force_error,
                    moment_error: self.last_moment_error,
                }
            } else {
                EquilibriumStatus::Fail {
                    force_error: self.last_force_error,
                    moment_error: self.last_moment_error,
                }
            };
            return;
        } else {
            return;
        }

        if let (Some(fe), Some(me)) = (self.last_force_error, self.last_moment_error) {
            let tol = self.equilibrium_tolerance;
            self.equilibrium = if fe <= tol && me <= tol {
                EquilibriumStatus::Pass {
                    force_error: Some(fe),
                    moment_error: Some(me),
                }
            } else {
                EquilibriumStatus::Fail {
                    force_error: Some(fe),
                    moment_error: Some(me),
                }
            };
        }
    }
}

/// Thread-safe `EventSink` plugin feeding a live `TuiState` dashboard model.
#[derive(Debug, Clone)]
pub struct TuiEventSink {
    state: Arc<RwLock<TuiState>>,
}

impl Default for TuiEventSink {
    fn default() -> Self {
        Self::new()
    }
}

impl TuiEventSink {
    pub fn new() -> Self {
        Self {
            state: Arc::new(RwLock::new(TuiState::default())),
        }
    }

    pub fn with_title(title: impl Into<String>) -> Self {
        Self {
            state: Arc::new(RwLock::new(TuiState::with_title(title))),
        }
    }

    /// Returns a cloned snapshot of the current `TuiState` for lock-free rendering.
    pub fn state_snapshot(&self) -> TuiState {
        self.state
            .read()
            .expect("TuiEventSink state lock poisoned")
            .clone()
    }

    /// Returns a shared handle to the underlying synchronized `TuiState`.
    pub fn state_handle(&self) -> Arc<RwLock<TuiState>> {
        Arc::clone(&self.state)
    }

    /// Resets all accumulated dashboard state.
    pub fn reset(&self) {
        let mut guard = self
            .state
            .write()
            .expect("TuiEventSink state lock poisoned");
        let title = guard.title.clone();
        *guard = TuiState::with_title(title);
    }
}

impl EventSink for TuiEventSink {
    fn emit(&self, event: Event) {
        let mut guard = self
            .state
            .write()
            .expect("TuiEventSink state lock poisoned");
        guard.apply_event(&event);
    }
}
