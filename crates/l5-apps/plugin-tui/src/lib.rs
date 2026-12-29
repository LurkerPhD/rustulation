//! Detachable terminal live-monitoring dashboard plugin (`ui.tui_dashboard`)
//! consuming `kernel::telemetry::EventSink` with ZERO physics, solver, or kits dependencies.

pub mod render;
pub mod state;

pub use render::{render_frame, LiveTuiTerminal};
pub use state::{
    ActiveDiagnostic, BranchNode, EquilibriumStatus, MetricSample, PassTiming, ProgressState,
    TuiEventSink, TuiState,
};

use std::collections::BTreeSet;

use kernel::plugin::{
    CommSideEffect, PluginDescriptor, PluginLifecycle, PluginRegistry, ThreadSafety,
};
use kernel::telemetry::{DiagnosticError, KernelResult};
use thiserror::Error;

/// Plugin identifier for the live TUI dashboard event sink.
pub const TUI_EVENT_SINK_ID: &str = "ui.tui_dashboard";

/// Plugin slot for telemetry event sinks.
pub const EVENT_SINK_SLOT: &str = "event_sink";

/// Error domain for `plugin-tui`.
pub const DOMAIN_TUI: &str = "plugin.tui";

/// Errors raised by interactive TTY terminal management in `plugin-tui`.
#[derive(Debug, Error)]
pub enum TuiPluginError {
    #[error("Terminal I/O error: {0}")]
    TerminalIo(#[from] std::io::Error),
}

impl From<TuiPluginError> for DiagnosticError {
    fn from(err: TuiPluginError) -> Self {
        DiagnosticError::new(DOMAIN_TUI, "TUI_IO_ERROR", err.to_string())
    }
}

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Static `PluginDescriptor` for `ui.tui_dashboard`.
pub fn tui_event_sink_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        TUI_EVENT_SINK_ID,
        EVENT_SINK_SLOT,
        crate_version(),
        "Detachable ratatui terminal live dashboard consuming kernel::telemetry::EventSink",
    );
    desc.provides = vec![EVENT_SINK_SLOT.to_string(), "ui.tui".to_string()];
    desc.write_slots = BTreeSet::from(["tui_state".to_string()]);
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Returns all static `PluginDescriptor`s exposed by `plugin-tui`.
pub fn plugin_descriptors() -> Vec<PluginDescriptor> {
    vec![tui_event_sink_descriptor()]
}

/// Registers all `plugin-tui` descriptors into a `PluginRegistry`.
pub fn register_plugins(registry: &mut PluginRegistry) -> KernelResult<()> {
    for desc in plugin_descriptors() {
        registry.register(desc)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::thread;

    use kernel::plugin::PluginRegistry;
    use kernel::telemetry::{DiagnosticError, Event, EventKind, EventSink, Suggestion};
    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    fn assert_send_sync<T: Send + Sync>() {}

    fn buffer_to_text(terminal: &Terminal<TestBackend>) -> String {
        let buf = terminal.backend().buffer();
        let mut lines = Vec::with_capacity(buf.area.height as usize);
        for y in 0..buf.area.height {
            let mut row = String::with_capacity(buf.area.width as usize);
            for x in 0..buf.area.width {
                row.push_str(buf[(x, y)].symbol());
            }
            lines.push(row);
        }
        lines.join("\n")
    }

    #[test]
    fn tui_sink_is_send_sync_and_registers_cleanly() {
        assert_send_sync::<TuiEventSink>();

        let mut reg = PluginRegistry::new();
        register_plugins(&mut reg).unwrap();
        let desc = reg.get(TUI_EVENT_SINK_ID).expect("ui.tui_dashboard registered");
        assert_eq!(desc.slot, EVENT_SINK_SLOT);
        assert_eq!(desc.thread_safety, ThreadSafety::SendSync);
    }

    #[test]
    fn headless_test_backend_renders_empty_and_small_terminals_without_panic() {
        let state = TuiState::default();
        for (w, h) in [(120, 40), (60, 20), (20, 8), (8, 4)] {
            let backend = TestBackend::new(w, h);
            let mut terminal = Terminal::new(backend).unwrap();
            terminal
                .draw(|frame| render_frame(frame, &state))
                .expect("headless render must succeed");
        }
    }

    #[test]
    fn headless_test_backend_renders_full_live_telemetry_dashboard_and_pass_fail_equilibrium() {
        let sink = Arc::new(TuiEventSink::with_title("SOL 106 Monitor"));

        // Emit events concurrently from multiple threads to verify thread-safe ingestion.
        let s1 = Arc::clone(&sink);
        let t1 = thread::spawn(move || {
            s1.emit(Event {
                seq: 1,
                timestamp_ms: 10,
                source: "session".into(),
                kind: EventKind::Branch {
                    branch_id: "base".into(),
                    parent_id: None,
                    status: "converged".into(),
                },
            });
            s1.emit(Event {
                seq: 2,
                timestamp_ms: 20,
                source: "session".into(),
                kind: EventKind::Branch {
                    branch_id: "trial_e200".into(),
                    parent_id: Some("base".into()),
                    status: "active".into(),
                },
            });
            s1.emit(Event {
                seq: 3,
                timestamp_ms: 30,
                source: "fem.assemble".into(),
                kind: EventKind::Timing {
                    name: "assemble_k".into(),
                    duration_ms: 12.5,
                },
            });
        });

        let s2 = Arc::clone(&sink);
        let t2 = thread::spawn(move || {
            for (i, res) in [1.0, 1e-3, 1e-6, 1e-12].iter().enumerate() {
                s2.emit(Event {
                    seq: 10 + i as u64,
                    timestamp_ms: 40 + (i as u64) * 5,
                    source: "solver.newton".into(),
                    kind: EventKind::Metric {
                        name: "newton.residual".into(),
                        value: *res,
                        unit: None,
                        tags: BTreeMap::new(),
                    },
                });
            }
            s2.emit(Event {
                seq: 15,
                timestamp_ms: 60,
                source: "solver.faer_llt".into(),
                kind: EventKind::Timing {
                    name: "factorize_llt".into(),
                    duration_ms: 4.75,
                },
            });
        });

        t1.join().unwrap();
        t2.join().unwrap();

        sink.emit(Event {
            seq: 20,
            timestamp_ms: 80,
            source: "driver".into(),
            kind: EventKind::Progress {
                stage: "Load Step 2".into(),
                current: 3,
                total: Some(4),
                message: Some("Newton iter 3".into()),
            },
        });
        sink.emit(Event {
            seq: 21,
            timestamp_ms: 90,
            source: "equilibrium".into(),
            kind: EventKind::Metric {
                name: "equilibrium.force_error".into(),
                value: 2.0e-14,
                unit: None,
                tags: BTreeMap::new(),
            },
        });
        sink.emit(Event {
            seq: 22,
            timestamp_ms: 91,
            source: "equilibrium".into(),
            kind: EventKind::Metric {
                name: "equilibrium.moment_error".into(),
                value: 3.0e-14,
                unit: None,
                tags: BTreeMap::new(),
            },
        });
        sink.emit(Event {
            seq: 23,
            timestamp_ms: 95,
            source: "solver".into(),
            kind: EventKind::Failure {
                error: DiagnosticError::new(
                    "kernel.plugin",
                    "CAPABILITY_MISMATCH",
                    "Saddle-point system requires LU",
                )
                .with_suggestion(Suggestion::new("use_plugin", "Switch to solver.faer_lu")),
            },
        });

        let state = sink.state_snapshot();
        assert_eq!(state.events_received, 12);
        assert_eq!(state.residual_history.len(), 4);
        assert!(matches!(state.equilibrium, EquilibriumStatus::Pass { .. }));

        let backend = TestBackend::new(120, 36);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal
            .draw(|frame| render_frame(frame, &state))
            .expect("render full state");

        let rendered = buffer_to_text(&terminal);
        assert!(rendered.contains("SOL 106 Monitor"), "missing title:\n{rendered}");
        assert!(rendered.contains("EQUILIBRIUM: PASS"), "missing PASS:\n{rendered}");
        assert!(rendered.contains("Load Step 2"), "missing progress stage:\n{rendered}");
        assert!(rendered.contains("75%"), "missing progress percentage:\n{rendered}");
        assert!(rendered.contains("Log10 Residual History"), "missing residual chart:\n{rendered}");
        assert!(rendered.contains("base"), "missing root branch:\n{rendered}");
        assert!(rendered.contains("trial_e200"), "missing child branch:\n{rendered}");
        assert!(rendered.contains("assemble_k"), "missing timing row:\n{rendered}");
        assert!(rendered.contains("factorize_llt"), "missing timing row:\n{rendered}");
        assert!(
            rendered.contains("CAPABILITY_MISMATCH"),
            "missing active diagnostic:\n{rendered}"
        );
        assert!(
            rendered.contains("Switch to solver.faer_lu"),
            "missing diagnostic suggestion:\n{rendered}"
        );

        // Emit failing equilibrium metrics and verify transition to EQUILIBRIUM: FAIL.
        sink.emit(Event {
            seq: 24,
            timestamp_ms: 100,
            source: "equilibrium".into(),
            kind: EventKind::Metric {
                name: "equilibrium.force_error".into(),
                value: 1.5e-2,
                unit: None,
                tags: BTreeMap::new(),
            },
        });
        let fail_state = sink.state_snapshot();
        assert!(matches!(fail_state.equilibrium, EquilibriumStatus::Fail { .. }));
        terminal
            .draw(|frame| render_frame(frame, &fail_state))
            .expect("render fail state");
        let fail_rendered = buffer_to_text(&terminal);
        assert!(
            fail_rendered.contains("EQUILIBRIUM: FAIL"),
            "missing FAIL badge:\n{fail_rendered}"
        );
    }

    #[test]
    fn residual_rolling_window_keeps_strictly_monotonic_x_indices() {
        let mut state = TuiState::default();
        state.max_residual_points = 4;
        for i in 0..7u64 {
            state.apply_event(&Event {
                seq: i + 1,
                timestamp_ms: i * 10,
                source: "newton".into(),
                kind: EventKind::Metric {
                    name: "residual".into(),
                    value: 10.0_f64.powi(-(i as i32)),
                    unit: None,
                    tags: BTreeMap::new(),
                },
            });
        }
        assert_eq!(state.residual_history.len(), 4);
        let xs: Vec<f64> = state.residual_history.iter().map(|(x, _)| *x).collect();
        assert_eq!(xs, vec![3.0, 4.0, 5.0, 6.0]);
    }
}
