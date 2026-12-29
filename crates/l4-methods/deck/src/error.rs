//! Error types for `crates/deck` with dedicated `UnsupportedAlterCard` and
//! Fail-Closed `UnsupportedPhysicsBlocked` variants.

use kernel::telemetry::{DiagnosticError, Suggestion};
use thiserror::Error;

use crate::report::ReportItem;

/// Diagnostic domain owned by `crates/deck`.
pub const DOMAIN_DECK: &str = "deck";

/// Dedicated machine-readable error codes emitted by `crates/deck`.
pub mod error_code {
    pub const UNSUPPORTED_ALTER_CARD: &str = "UNSUPPORTED_ALTER_CARD";
    pub const UNSUPPORTED_PHYSICS_BLOCKED: &str = "UNSUPPORTED_PHYSICS_BLOCKED";
    pub const PARSE_ERROR: &str = "DECK_PARSE_ERROR";
    pub const INCLUDE_ERROR: &str = "DECK_INCLUDE_ERROR";
    pub const INVALID_MODEL: &str = "DECK_INVALID_MODEL";
    pub const IO_ERROR: &str = "DECK_IO_ERROR";
    pub const JSON_ERROR: &str = "DECK_JSON_ERROR";
}

/// Top-level error type for deck import, export, and inspection operations.
#[derive(Debug, Error)]
pub enum DeckError {
    /// Dedicated hard error for NASTRAN DMAP `ALTER` cards.
    ///
    /// `ALTER` modifies solver execution logic arbitrarily and is NEVER silently
    /// ignored or permitted to be downgraded.
    #[error("Unsupported NASTRAN ALTER card at {location}: `{text}` — DMAP ALTER alters solver internals and cannot be silently ignored")]
    UnsupportedAlterCard {
        file: Option<String>,
        line: usize,
        location: String,
        text: String,
    },

    /// Fail-Closed error when one or more `UnsupportedPhysics` cards/features are
    /// encountered without explicit user downgrade confirmation.
    #[error("Import blocked (Fail-Closed) due to {count} unsupported physics item(s): {summary}")]
    UnsupportedPhysicsBlocked {
        count: usize,
        summary: String,
        items: Vec<ReportItem>,
    },

    /// Syntax or lexical error with source file, line number, and optional card name.
    #[error("Deck parse error at {location}: {message}")]
    ParseError {
        file: Option<String>,
        line: usize,
        card: Option<String>,
        location: String,
        message: String,
    },

    /// Recursive `INCLUDE` resolution failure (missing file, cycle, depth exceeded).
    #[error("Include error at {location} for `{include_path}`: {reason}")]
    IncludeError {
        file: Option<String>,
        line: usize,
        location: String,
        include_path: String,
        reason: String,
    },

    /// Semantic or topological invalidity in the source deck or `CaseIR`.
    #[error("Invalid deck model: {0}")]
    InvalidModel(String),

    /// Filesystem I/O failure.
    #[error("Deck I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// JSON serialization/deserialization failure.
    #[error("Deck JSON error: {0}")]
    Json(#[from] serde_json::Error),

    /// Underlying `kernel` / `kits` diagnostic error.
    #[error(transparent)]
    Kernel(#[from] DiagnosticError),
}

impl DeckError {
    pub fn unsupported_alter(file: Option<&str>, line: usize, text: impl Into<String>) -> Self {
        let text = text.into();
        let location = format_location(file, line);
        Self::UnsupportedAlterCard {
            file: file.map(str::to_string),
            line,
            location,
            text,
        }
    }

    pub fn parse_error(
        file: Option<&str>,
        line: usize,
        card: Option<&str>,
        message: impl Into<String>,
    ) -> Self {
        let location = format_location(file, line);
        Self::ParseError {
            file: file.map(str::to_string),
            line,
            card: card.map(str::to_string),
            location,
            message: message.into(),
        }
    }

    pub fn include_error(
        file: Option<&str>,
        line: usize,
        include_path: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        let location = format_location(file, line);
        Self::IncludeError {
            file: file.map(str::to_string),
            line,
            location,
            include_path: include_path.into(),
            reason: reason.into(),
        }
    }

    pub fn unsupported_physics_blocked(items: Vec<ReportItem>) -> Self {
        let count = items.len();
        let cards: Vec<String> = items
            .iter()
            .take(5)
            .map(|i| match i.line {
                Some(line) => format!("{} (line {})", i.card_name, line),
                None => i.card_name.clone(),
            })
            .collect();
        let mut summary = cards.join(", ");
        if count > 5 {
            summary.push_str(&format!(", ... (+{} more)", count - 5));
        }
        Self::UnsupportedPhysicsBlocked {
            count,
            summary,
            items,
        }
    }

    /// Converts this `DeckError` into a structured `kernel::telemetry::DiagnosticError`.
    pub fn to_diagnostic(&self) -> DiagnosticError {
        match self {
            Self::UnsupportedAlterCard {
                file, line, text, ..
            } => {
                let mut err = DiagnosticError::new(
                    DOMAIN_DECK,
                    error_code::UNSUPPORTED_ALTER_CARD,
                    self.to_string(),
                )
                .with_context_usize("line", *line)
                .with_context_str("card", "ALTER")
                .with_context_str("raw_line", text);
                if let Some(f) = file {
                    err = err.with_context_str("file", f);
                }
                err.with_suggestion(Suggestion::new(
                    "remove_or_port_dmap_alter",
                    "NASTRAN DMAP ALTER cards cannot be translated automatically; remove ALTER or port custom solver logic to a Rustulation pass/workflow.",
                ))
            }
            Self::UnsupportedPhysicsBlocked { items, .. } => {
                let cards: Vec<serde_json::Value> = items
                    .iter()
                    .map(|i| serde_json::Value::String(i.card_name.clone()))
                    .collect();
                DiagnosticError::new(
                    DOMAIN_DECK,
                    error_code::UNSUPPORTED_PHYSICS_BLOCKED,
                    self.to_string(),
                )
                .with_context("unsupported_cards", serde_json::Value::Array(cards))
                .with_context_usize("unsupported_count", items.len())
                .with_suggestion(Suggestion::new(
                    "confirm_lossy_downgrade",
                    "Inspect unsupported physics cards and supply explicit per-card LossyDowngradeConfirmation with rationale if solving a degraded model is intended.",
                ))
            }
            Self::ParseError {
                file,
                line,
                card,
                message,
                ..
            } => {
                let mut err =
                    DiagnosticError::new(DOMAIN_DECK, error_code::PARSE_ERROR, message)
                        .with_context_usize("line", *line);
                if let Some(f) = file {
                    err = err.with_context_str("file", f);
                }
                if let Some(c) = card {
                    err = err.with_context_str("card", c);
                }
                err
            }
            Self::IncludeError {
                file,
                line,
                include_path,
                reason,
                ..
            } => {
                let mut err =
                    DiagnosticError::new(DOMAIN_DECK, error_code::INCLUDE_ERROR, reason)
                        .with_context_usize("line", *line)
                        .with_context_str("include_path", include_path);
                if let Some(f) = file {
                    err = err.with_context_str("file", f);
                }
                err
            }
            Self::InvalidModel(msg) => {
                DiagnosticError::new(DOMAIN_DECK, error_code::INVALID_MODEL, msg)
            }
            Self::Io(e) => {
                DiagnosticError::new(DOMAIN_DECK, error_code::IO_ERROR, e.to_string())
            }
            Self::Json(e) => {
                DiagnosticError::new(DOMAIN_DECK, error_code::JSON_ERROR, e.to_string())
            }
            Self::Kernel(d) => d.clone(),
        }
    }
}

fn format_location(file: Option<&str>, line: usize) -> String {
    match file {
        Some(f) => format!("{f}:{line}"),
        None => format!("line {line}"),
    }
}
