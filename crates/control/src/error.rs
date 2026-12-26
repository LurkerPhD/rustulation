//! Structured domain error codes and diagnostic helpers for `crates/control`.

use kernel::telemetry::{DiagnosticError, Suggestion};

/// Error domain identifier owned by `crates/control`.
pub const DOMAIN_CONTROL: &str = "control";

/// Machine-readable error codes emitted by the unified control-plane engine.
pub mod control_error_code {
    pub const ENTITY_NOT_FOUND: &str = "ENTITY_NOT_FOUND";
    pub const AMBIGUOUS_ENTITY: &str = "AMBIGUOUS_ENTITY";
    pub const SNAPSHOT_NOT_FOUND: &str = "SNAPSHOT_NOT_FOUND";
    pub const SNAPSHOT_EVICTED: &str = "SNAPSHOT_EVICTED";
    pub const SNAPSHOT_CORRUPT: &str = "SNAPSHOT_CORRUPT";
    pub const UNSOLVED_SNAPSHOT: &str = "UNSOLVED_SNAPSHOT";
    pub const EVALUATION_CONTEXT_MISMATCH: &str = "EVALUATION_CONTEXT_MISMATCH";
    pub const NON_PORTABLE_WORKFLOW: &str = "NON_PORTABLE_WORKFLOW";
    pub const NON_TRACEABLE_WORKFLOW: &str = "NON_TRACEABLE_WORKFLOW";
    pub const INVALID_WORKFLOW: &str = "INVALID_WORKFLOW";
    pub const INVALID_MUTATION: &str = "INVALID_MUTATION";
    pub const UNDER_CONSTRAINED: &str = "UNDER_CONSTRAINED";
    pub const DECK_IMPORT_ERROR: &str = "DECK_IMPORT_ERROR";
}

/// Constructs a `DiagnosticError` in the `control` domain.
pub fn control_error(code: &str, message: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(DOMAIN_CONTROL, code, message)
}

/// Constructs a `control::ENTITY_NOT_FOUND` diagnostic with optional available names.
pub fn entity_not_found(
    entity_kind: &str,
    selector_desc: &str,
    available: &[String],
) -> DiagnosticError {
    let mut err = control_error(
        control_error_code::ENTITY_NOT_FOUND,
        format!("{entity_kind} matching {selector_desc} was not found"),
    )
    .with_context_str("entity_kind", entity_kind)
    .with_context_str("selector", selector_desc)
    .with_context(
        "available",
        serde_json::Value::Array(
            available
                .iter()
                .map(|s| serde_json::Value::String(s.clone()))
                .collect(),
        ),
    );
    if !available.is_empty() {
        err = err.with_suggestion(Suggestion::new(
            "inspect_catalog",
            format!(
                "Query ModelCatalog or use one of the registered {entity_kind} names: {}",
                available.join(", ")
            ),
        ));
    }
    err
}

/// Constructs a `control::AMBIGUOUS_ENTITY` diagnostic listing all colliding candidates.
pub fn ambiguous_entity(
    entity_kind: &str,
    selector_desc: &str,
    candidates: &[String],
) -> DiagnosticError {
    control_error(
        control_error_code::AMBIGUOUS_ENTITY,
        format!(
            "Multiple {entity_kind} entities match {selector_desc}: {}",
            candidates.join(", ")
        ),
    )
    .with_context_str("entity_kind", entity_kind)
    .with_context_str("selector", selector_desc)
    .with_context(
        "candidates",
        serde_json::Value::Array(
            candidates
                .iter()
                .map(|s| serde_json::Value::String(s.clone()))
                .collect(),
        ),
    )
}
