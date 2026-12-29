//! Structured telemetry events and open diagnostic errors.
//!
//! `kernel::telemetry` intentionally defines only domain-agnostic primitives
//! (`ErrorDomain`, `ErrorCode`, `DiagnosticError`, `EventSink`, `Event`).
//! Higher-layer crates attach their own domain codes and entity context.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Open error domain identifier (e.g., `"kernel.plugin"`, `"kits.continuum"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ErrorDomain(pub String);

impl ErrorDomain {
    pub const KERNEL: &'static str = "kernel";
    pub const PLUGIN: &'static str = "kernel.plugin";
    pub const DATA_PLANE: &'static str = "kernel.data_plane";
    pub const PASS: &'static str = "kernel.pass";
    pub const DAG: &'static str = "kernel.dag";
    pub const COMM: &'static str = "kernel.comm";
    pub const BUDGET: &'static str = "kernel.budget";

    pub fn new(domain: impl Into<String>) -> Self {
        Self(domain.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ErrorDomain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Open machine-readable error code (e.g., `"CAPABILITY_MISMATCH"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ErrorCode(pub String);

impl ErrorCode {
    pub const CAPABILITY_MISMATCH: &'static str = "CAPABILITY_MISMATCH";
    pub const DUPLICATE_PLUGIN: &'static str = "DUPLICATE_PLUGIN";
    pub const PROTOCOL_VERSION_MISMATCH: &'static str = "PROTOCOL_VERSION_MISMATCH";
    pub const PLUGIN_NOT_FOUND: &'static str = "PLUGIN_NOT_FOUND";
    pub const INVALID_SPARSE_MATRIX: &'static str = "INVALID_SPARSE_MATRIX";
    pub const INDEX_OVERFLOW: &'static str = "INDEX_OVERFLOW";
    pub const DEVICE_MISMATCH: &'static str = "DEVICE_MISMATCH";
    pub const UNSUPPORTED_DEVICE: &'static str = "UNSUPPORTED_DEVICE";
    pub const VERSION_MISMATCH: &'static str = "VERSION_MISMATCH";
    pub const BUDGET_EXHAUSTED: &'static str = "BUDGET_EXHAUSTED";
    pub const DAG_CYCLE: &'static str = "DAG_CYCLE";
    pub const COMM_ORDER_VIOLATION: &'static str = "COMM_ORDER_VIOLATION";
    pub const COMM_ERROR: &'static str = "COMM_ERROR";
    pub const INVALID_ARGUMENT: &'static str = "INVALID_ARGUMENT";
    pub const NUMERICAL_FAILURE: &'static str = "NUMERICAL_FAILURE";

    pub fn new(code: impl Into<String>) -> Self {
        Self(code.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Machine-readable recovery or compatibility suggestion attached to a diagnostic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Suggestion {
    /// Action verb (e.g. `"use_plugin"`, `"insert_pass"`, `"use_identity_preconditioner"`).
    pub action: String,
    /// Optional target slot identifier.
    pub target_slot: Option<String>,
    /// Optional suggested plugin identifier.
    pub plugin_id: Option<String>,
    /// Human-readable explanation.
    pub description: String,
    /// Structured optional parameters for automated callers.
    pub params: Value,
}

impl Suggestion {
    pub fn new(action: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            target_slot: None,
            plugin_id: None,
            description: description.into(),
            params: Value::Null,
        }
    }

    pub fn with_slot(mut self, slot: impl Into<String>) -> Self {
        self.target_slot = Some(slot.into());
        self
    }

    pub fn with_plugin(mut self, plugin_id: impl Into<String>) -> Self {
        self.plugin_id = Some(plugin_id.into());
        self
    }

    pub fn with_params(mut self, params: Value) -> Self {
        self.params = params;
        self
    }
}

/// Domain-agnostic structured error carrying an open domain/code, context map,
/// causal chain, and machine-readable suggestions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, thiserror::Error)]
#[error("[{domain}::{code}] {message}")]
pub struct DiagnosticError {
    pub domain: ErrorDomain,
    pub code: ErrorCode,
    pub message: String,
    pub context: BTreeMap<String, Value>,
    pub cause: Option<Box<DiagnosticError>>,
    pub suggestions: Vec<Suggestion>,
}

impl DiagnosticError {
    pub fn new(
        domain: impl Into<String>,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            domain: ErrorDomain::new(domain),
            code: ErrorCode::new(code),
            message: message.into(),
            context: BTreeMap::new(),
            cause: None,
            suggestions: Vec::new(),
        }
    }

    pub fn with_context(mut self, key: impl Into<String>, value: Value) -> Self {
        self.context.insert(key.into(), value);
        self
    }

    pub fn with_context_str(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.context.insert(key.into(), Value::String(value.into()));
        self
    }

    pub fn with_context_usize(mut self, key: impl Into<String>, value: usize) -> Self {
        self.context.insert(key.into(), Value::from(value));
        self
    }

    pub fn with_context_i64(mut self, key: impl Into<String>, value: i64) -> Self {
        self.context.insert(key.into(), Value::from(value));
        self
    }

    pub fn with_context_u64(mut self, key: impl Into<String>, value: u64) -> Self {
        self.context.insert(key.into(), Value::from(value));
        self
    }

    pub fn with_context_f64(mut self, key: impl Into<String>, value: f64) -> Self {
        self.context.insert(
            key.into(),
            serde_json::Number::from_f64(value)
                .map(Value::Number)
                .unwrap_or_else(|| Value::String(value.to_string())),
        );
        self
    }

    pub fn with_context_bool(mut self, key: impl Into<String>, value: bool) -> Self {
        self.context.insert(key.into(), Value::Bool(value));
        self
    }

    pub fn with_cause(mut self, cause: DiagnosticError) -> Self {
        self.cause = Some(Box::new(cause));
        self
    }

    pub fn with_suggestion(mut self, suggestion: Suggestion) -> Self {
        self.suggestions.push(suggestion);
        self
    }

    pub fn with_suggestions(mut self, suggestions: impl IntoIterator<Item = Suggestion>) -> Self {
        self.suggestions.extend(suggestions);
        self
    }
}

/// Standard result alias used throughout the microkernel and protocol layers.
pub type KernelResult<T> = Result<T, DiagnosticError>;

/// Structured telemetry event payload variants.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EventKind {
    Progress {
        stage: String,
        current: u64,
        total: Option<u64>,
        message: Option<String>,
    },
    Metric {
        name: String,
        value: f64,
        unit: Option<String>,
        tags: BTreeMap<String, String>,
    },
    Timing {
        name: String,
        duration_ms: f64,
    },
    Branch {
        branch_id: String,
        parent_id: Option<String>,
        status: String,
    },
    Failure {
        error: DiagnosticError,
    },
    Custom {
        kind: String,
        payload: Value,
    },
}

/// Timestamped telemetry event emitted over an `EventSink`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Event {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub source: String,
    pub kind: EventKind,
}

/// Consumer interface for structured telemetry events.
pub trait EventSink: Send + Sync {
    fn emit(&self, event: Event);

    fn flush(&self) -> KernelResult<()> {
        Ok(())
    }
}

/// No-op event sink for headless or zero-overhead execution.
#[derive(Debug, Default)]
pub struct NullEventSink;

impl EventSink for NullEventSink {
    fn emit(&self, _event: Event) {}
}

/// Thread-safe in-memory event sink useful for tests and embedded consumers.
#[derive(Debug, Default)]
pub struct MemoryEventSink {
    events: Mutex<Vec<Event>>,
}

impl MemoryEventSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn snapshot(&self) -> Vec<Event> {
        self.events.lock().expect("event sink mutex poisoned").clone()
    }

    pub fn len(&self) -> usize {
        self.events.lock().expect("event sink mutex poisoned").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl EventSink for MemoryEventSink {
    fn emit(&self, event: Event) {
        self.events
            .lock()
            .expect("event sink mutex poisoned")
            .push(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_error_roundtrips_json_with_cause_and_suggestions() {
        let root = DiagnosticError::new(ErrorDomain::DATA_PLANE, ErrorCode::INDEX_OVERFLOW, "index exceeds i32")
            .with_context_usize("index", usize::MAX);
        let err = DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::CAPABILITY_MISMATCH, "incompatible backend")
            .with_context_str("slot", "linear_solver")
            .with_cause(root)
            .with_suggestion(
                Suggestion::new("use_plugin", "Switch to partial-pivoting LU")
                    .with_slot("linear_solver")
                    .with_plugin("solver.faer_lu"),
            );

        let json = serde_json::to_string(&err).expect("serialize diagnostic");
        let parsed: DiagnosticError = serde_json::from_str(&json).expect("deserialize diagnostic");
        assert_eq!(parsed, err);
        assert_eq!(parsed.cause.as_ref().unwrap().code.as_str(), ErrorCode::INDEX_OVERFLOW);
        assert_eq!(parsed.suggestions.len(), 1);
    }

    #[test]
    fn memory_event_sink_records_events() {
        let sink = MemoryEventSink::new();
        sink.emit(Event {
            seq: 1,
            timestamp_ms: 100,
            source: "kernel.test".to_string(),
            kind: EventKind::Timing {
                name: "step".to_string(),
                duration_ms: 1.5,
            },
        });
        assert_eq!(sink.len(), 1);
        assert_eq!(sink.snapshot()[0].seq, 1);
    }
}
