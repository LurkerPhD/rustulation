//! Custom Python exception hierarchy and JSON <-> Python object conversion helpers.

use control::control_error_code;
use deck::DeckError;
use kernel::telemetry::{DiagnosticError, ErrorCode};
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use serde::de::DeserializeOwned;
use serde::Serialize;
use serde_json::Value;

create_exception!(_rustulation, RustulationError, PyRuntimeError);
create_exception!(_rustulation, UnsupportedAlterCardError, RustulationError);
create_exception!(_rustulation, UnsupportedPhysicsError, RustulationError);
create_exception!(_rustulation, CapabilityMismatchError, RustulationError);
create_exception!(_rustulation, EvaluationContextMismatchError, RustulationError);
create_exception!(_rustulation, NonPortableWorkflowError, RustulationError);

pub fn register_exceptions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("RustulationError", m.py().get_type::<RustulationError>())?;
    m.add(
        "UnsupportedAlterCardError",
        m.py().get_type::<UnsupportedAlterCardError>(),
    )?;
    m.add(
        "UnsupportedPhysicsError",
        m.py().get_type::<UnsupportedPhysicsError>(),
    )?;
    m.add(
        "CapabilityMismatchError",
        m.py().get_type::<CapabilityMismatchError>(),
    )?;
    m.add(
        "EvaluationContextMismatchError",
        m.py().get_type::<EvaluationContextMismatchError>(),
    )?;
    m.add(
        "NonPortableWorkflowError",
        m.py().get_type::<NonPortableWorkflowError>(),
    )?;
    Ok(())
}

/// Formats a `DiagnosticError` with machine-readable code, message, and full structured context.
fn format_diagnostic(err: &DiagnosticError) -> String {
    let mut parts = vec![format!("[{}:{}] {}", err.domain.as_str(), err.code.as_str(), err.message)];
    if !err.context.is_empty() {
        if let Ok(ctx_json) = serde_json::to_string(&err.context) {
            parts.push(format!("context={ctx_json}"));
        }
    }
    if !err.suggestions.is_empty() {
        if let Ok(sug_json) = serde_json::to_string(&err.suggestions) {
            parts.push(format!("suggestions={sug_json}"));
        }
    }
    parts.join(" | ")
}

/// Maps a kernel/control `DiagnosticError` to the most specific Python exception subclass.
pub fn diag_to_pyerr(err: DiagnosticError) -> PyErr {
    let msg = format_diagnostic(&err);
    let code = err.code.as_str();
    if code == ErrorCode::CAPABILITY_MISMATCH {
        CapabilityMismatchError::new_err(msg)
    } else if code == control_error_code::EVALUATION_CONTEXT_MISMATCH {
        EvaluationContextMismatchError::new_err(msg)
    } else if code == control_error_code::NON_PORTABLE_WORKFLOW
        || code == control_error_code::NON_TRACEABLE_WORKFLOW
    {
        NonPortableWorkflowError::new_err(msg)
    } else if code == deck::error_code::UNSUPPORTED_ALTER_CARD {
        UnsupportedAlterCardError::new_err(msg)
    } else if code == deck::error_code::UNSUPPORTED_PHYSICS_BLOCKED {
        UnsupportedPhysicsError::new_err(msg)
    } else {
        RustulationError::new_err(msg)
    }
}

/// Maps a `DeckError` to the appropriate Python exception (propagating `ALTER` as hard error).
pub fn deck_to_pyerr(err: DeckError) -> PyErr {
    match &err {
        DeckError::UnsupportedAlterCard { .. } => {
            UnsupportedAlterCardError::new_err(format!(
                "[deck:{}] {}",
                deck::error_code::UNSUPPORTED_ALTER_CARD,
                err
            ))
        }
        DeckError::UnsupportedPhysicsBlocked { .. } => {
            UnsupportedPhysicsError::new_err(format!(
                "[deck:{}] {}",
                deck::error_code::UNSUPPORTED_PHYSICS_BLOCKED,
                err
            ))
        }
        DeckError::Kernel(diag) => diag_to_pyerr(diag.clone()),
        _ => RustulationError::new_err(err.to_string()),
    }
}

/// Converts a `serde::Serialize` value into a native Python object (`dict`, `list`, primitives)
/// using Python's built-in `json.loads` to ensure exact fidelity across nested structures.
pub fn serialize_to_py<T: Serialize>(py: Python<'_>, val: &T) -> PyResult<Py<PyAny>> {
    let json_str = serde_json::to_string(val)
        .map_err(|e| PyValueError::new_err(format!("JSON serialization error: {e}")))?;
    json_str_to_py(py, &json_str)
}

/// Parses a JSON string into a native Python object via Python's `json.loads`.
pub fn json_str_to_py(py: Python<'_>, json_str: &str) -> PyResult<Py<PyAny>> {
    let json_mod = py.import("json")?;
    let obj = json_mod.call_method1("loads", (json_str,))?;
    Ok(obj.unbind())
}

/// Converts a Python `dict`/`list`/primitive (or JSON `str`) into a deserialized Rust type `T`.
pub fn py_to_deserialize<T: DeserializeOwned>(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<T> {
    if let Ok(raw_str) = obj.extract::<String>() {
        return serde_json::from_str::<T>(&raw_str)
            .map_err(|e| PyValueError::new_err(format!("Invalid JSON payload: {e}")));
    }
    let json_mod = py.import("json")?;
    let dumped: String = json_mod.call_method1("dumps", (obj,))?.extract()?;
    serde_json::from_str::<T>(&dumped)
        .map_err(|e| PyValueError::new_err(format!("Failed to decode payload: {e}")))
}

/// Converts a `serde_json::Value` directly to a Python object without going through string encoding
/// for small helpers if desired, or falls back to `json.loads`.
#[allow(dead_code)]
pub fn value_to_py(py: Python<'_>, val: &Value) -> PyResult<Py<PyAny>> {
    match val {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any().unbind())
            } else {
                Ok(py.None())
            }
        }
        Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(value_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, value_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}
