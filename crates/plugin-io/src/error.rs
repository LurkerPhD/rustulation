//! Error domain and diagnostic constructors for `plugin-io`.

use kernel::telemetry::{DiagnosticError, ErrorCode};
use thiserror::Error;

/// Error domain identifier for all `plugin-io` diagnostics.
pub const DOMAIN_IO: &str = "plugin.io";

/// Internal structured error type for `plugin-io` operations, convertible into `DiagnosticError`.
#[derive(Debug, Error)]
pub enum IoPluginError {
    #[error("Filesystem I/O error at '{path}': {source}")]
    Fs {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("XML serialization/parsing error: {0}")]
    Xml(String),
    #[error("JSON serialization/deserialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Binary/Base64/zlib codec error: {0}")]
    Codec(String),
    #[error("Invalid field for sink: {0}")]
    InvalidField(String),
    #[error("Checkpoint '{snapshot_id}' not found")]
    CheckpointNotFound { snapshot_id: u64 },
    #[error("Checkpoint '{snapshot_id}' is corrupt: {reason}")]
    CheckpointCorrupt { snapshot_id: u64, reason: String },
    #[cfg(feature = "sqlite")]
    #[error("SQLite persistence error: {0}")]
    Sqlite(String),
}

impl From<IoPluginError> for DiagnosticError {
    fn from(err: IoPluginError) -> Self {
        match err {
            IoPluginError::Fs { path, source } => {
                DiagnosticError::new(DOMAIN_IO, "IO_ERROR", format!("I/O error at '{path}': {source}"))
                    .with_context_str("path", path)
            }
            IoPluginError::Xml(msg) => DiagnosticError::new(DOMAIN_IO, "XML_ERROR", msg),
            IoPluginError::Json(e) => {
                DiagnosticError::new(DOMAIN_IO, "JSON_ERROR", format!("JSON error: {e}"))
            }
            IoPluginError::Codec(msg) => DiagnosticError::new(DOMAIN_IO, "CODEC_ERROR", msg),
            IoPluginError::InvalidField(msg) => {
                DiagnosticError::new(DOMAIN_IO, ErrorCode::INVALID_ARGUMENT, msg)
            }
            IoPluginError::CheckpointNotFound { snapshot_id } => DiagnosticError::new(
                DOMAIN_IO,
                "CHECKPOINT_NOT_FOUND",
                format!("Checkpoint snapshot {snapshot_id} not found"),
            )
            .with_context_u64("snapshot_id", snapshot_id),
            IoPluginError::CheckpointCorrupt {
                snapshot_id,
                reason,
            } => DiagnosticError::new(
                DOMAIN_IO,
                "CHECKPOINT_CORRUPT",
                format!("Checkpoint snapshot {snapshot_id} is corrupt: {reason}"),
            )
            .with_context_u64("snapshot_id", snapshot_id)
            .with_context_str("reason", reason),
            #[cfg(feature = "sqlite")]
            IoPluginError::Sqlite(msg) => {
                DiagnosticError::new(DOMAIN_IO, "SQLITE_ERROR", msg)
            }
        }
    }
}

pub(crate) fn fs_err(path: impl Into<String>, source: std::io::Error) -> DiagnosticError {
    IoPluginError::Fs {
        path: path.into(),
        source,
    }
    .into()
}

pub(crate) fn xml_err(msg: impl Into<String>) -> DiagnosticError {
    IoPluginError::Xml(msg.into()).into()
}

pub(crate) fn codec_err(msg: impl Into<String>) -> DiagnosticError {
    IoPluginError::Codec(msg.into()).into()
}

pub(crate) fn invalid_field_err(msg: impl Into<String>) -> DiagnosticError {
    IoPluginError::InvalidField(msg.into()).into()
}

#[cfg(feature = "sqlite")]
pub(crate) fn sqlite_err(msg: impl Into<String>) -> DiagnosticError {
    IoPluginError::Sqlite(msg.into()).into()
}

/// Sanitizes an arbitrary identifier (such as a `branch_id` or field name) into a
/// portable filesystem-safe component.
pub(crate) fn sanitize_filename_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "default".to_string()
    } else {
        out
    }
}
