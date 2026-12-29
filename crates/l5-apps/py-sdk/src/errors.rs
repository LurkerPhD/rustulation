//! Custom Python exception hierarchy and JSON <-> Python object conversion helpers.

use control::control_error_code;
use deck::DeckError;
use kernel::telemetry::{DiagnosticError, ErrorCode};
use kits::diagnostics::DomainErrorCode;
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
create_exception!(_rustulation, NumericalFailureError, RustulationError);
create_exception!(_rustulation, ConvergenceFailureError, NumericalFailureError);
create_exception!(_rustulation, BudgetExhaustedError, RustulationError);
create_exception!(_rustulation, VersionMismatchError, RustulationError);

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
    m.add(
        "NumericalFailureError",
        m.py().get_type::<NumericalFailureError>(),
    )?;
    m.add(
        "ConvergenceFailureError",
        m.py().get_type::<ConvergenceFailureError>(),
    )?;
    m.add(
        "BudgetExhaustedError",
        m.py().get_type::<BudgetExhaustedError>(),
    )?;
    m.add(
        "VersionMismatchError",
        m.py().get_type::<VersionMismatchError>(),
    )?;
    Ok(())
}

/// Formats a `DiagnosticError` with machine-readable code, message, and full structured context.
fn format_diagnostic(err: &DiagnosticError) -> String {
    let mut parts = vec![format!(
        "[{}:{}] {}",
        err.domain.as_str(),
        err.code.as_str(),
        err.message
    )];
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

fn find_context_value<'a>(err: &'a DiagnosticError, key: &str) -> Option<&'a Value> {
    let mut cur = Some(err);
    while let Some(e) = cur {
        if let Some(v) = e.context.get(key) {
            return Some(v);
        }
        cur = e.cause.as_deref();
    }
    None
}

fn diagnostic_to_py_dict(py: Python<'_>, err: &DiagnosticError) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    dict.set_item("domain", err.domain.as_str())?;
    dict.set_item("code", err.code.as_str())?;
    dict.set_item("message", err.message.as_str())?;

    let ctx_dict = PyDict::new(py);
    for (k, v) in &err.context {
        ctx_dict.set_item(k, value_to_py(py, v)?)?;
    }
    dict.set_item("context", ctx_dict)?;

    let sug_val = serde_json::to_value(&err.suggestions).unwrap_or(Value::Array(Vec::new()));
    dict.set_item("suggestions", value_to_py(py, &sug_val)?)?;

    Ok(dict.into_any().unbind())
}

fn attach_structured_attributes(py: Python<'_>, py_err: &PyErr, err: &DiagnosticError) {
    let exc_val = py_err.value(py);
    let _ = exc_val.setattr("code", err.code.as_str());
    let _ = exc_val.setattr("domain", err.domain.as_str());
    let _ = exc_val.setattr("message", err.message.as_str());

    let ctx_dict = PyDict::new(py);
    for (k, v) in &err.context {
        if let Ok(py_v) = value_to_py(py, v) {
            let _ = ctx_dict.set_item(k, py_v);
        }
    }
    let _ = exc_val.setattr("context", ctx_dict);

    let causes_list = PyList::empty(py);
    let mut cur = err.cause.as_deref();
    while let Some(c) = cur {
        if let Ok(c_dict) = diagnostic_to_py_dict(py, c) {
            let _ = causes_list.append(c_dict);
        }
        cur = c.cause.as_deref();
    }
    let _ = exc_val.setattr("causes", causes_list);

    let sug_val = serde_json::to_value(&err.suggestions).unwrap_or(Value::Array(Vec::new()));
    if let Ok(py_sugs) = value_to_py(py, &sug_val) {
        let _ = exc_val.setattr("suggestions", py_sugs);
    }

    let diag_source = find_context_value(err, "diagnostic_source")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let _ = exc_val.setattr("diagnostic_source", diag_source);

    let loc_conf = find_context_value(err, "localization_confidence")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let _ = exc_val.setattr("localization_confidence", loc_conf);

    let index_space = find_context_value(err, "index_space")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let _ = exc_val.setattr("index_space", index_space);

    let candidate_indices = find_context_value(err, "candidate_indices")
        .and_then(|v| value_to_py(py, v).ok());
    let _ = exc_val.setattr("candidate_indices", candidate_indices);
}

fn is_convergence_diagnostic(err: &DiagnosticError) -> bool {
    let code = err.code.as_str();
    if code == DomainErrorCode::ReturnMappingDiverged.as_str() || code == "CONVERGENCE_FAILURE" {
        return true;
    }
    if code == ErrorCode::NUMERICAL_FAILURE {
        if err.context.contains_key("total_cutbacks")
            || err.context.contains_key("max_iters")
            || err.message.contains("cutback")
            || err.message.contains("max_iters")
            || err.message.contains("LineSearch failed")
            || err.message.contains("diverged")
            || err.message.contains("stagnated")
        {
            return true;
        }
    }
    false
}

/// Maps a kernel/control `DiagnosticError` to the most specific Python exception subclass
/// with structured attributes (`.code`, `.domain`, `.message`, `.context`, `.causes`,
/// `.suggestions`, `.diagnostic_source`, `.localization_confidence`, `.index_space`,
/// `.candidate_indices`) attached directly to the Python exception instance.
pub fn diag_to_pyerr(err: DiagnosticError) -> PyErr {
    let msg = format_diagnostic(&err);
    let code = err.code.as_str();
    let py_err = if code == ErrorCode::CAPABILITY_MISMATCH {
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
    } else if code == ErrorCode::BUDGET_EXHAUSTED {
        BudgetExhaustedError::new_err(msg)
    } else if code == ErrorCode::VERSION_MISMATCH {
        VersionMismatchError::new_err(msg)
    } else if is_convergence_diagnostic(&err) {
        ConvergenceFailureError::new_err(msg)
    } else if code == ErrorCode::NUMERICAL_FAILURE
        || code == DomainErrorCode::SingularConstraint.as_str()
        || code == DomainErrorCode::NonFiniteValue.as_str()
        || code == DomainErrorCode::NegativeJacobian.as_str()
    {
        NumericalFailureError::new_err(msg)
    } else {
        RustulationError::new_err(msg)
    };

    Python::attach(|py| {
        attach_structured_attributes(py, &py_err, &err);
    });
    py_err
}

/// Maps a `DeckError` to the appropriate Python exception (propagating `ALTER` as hard error),
/// attaching structured attributes directly on the Python exception object.
pub fn deck_to_pyerr(err: DeckError) -> PyErr {
    match &err {
        DeckError::UnsupportedAlterCard { .. } => {
            let diag = DiagnosticError::new(
                "deck",
                deck::error_code::UNSUPPORTED_ALTER_CARD,
                err.to_string(),
            );
            diag_to_pyerr(diag)
        }
        DeckError::UnsupportedPhysicsBlocked { .. } => {
            let diag = DiagnosticError::new(
                "deck",
                deck::error_code::UNSUPPORTED_PHYSICS_BLOCKED,
                err.to_string(),
            );
            diag_to_pyerr(diag)
        }
        DeckError::Kernel(diag) => diag_to_pyerr(diag.clone()),
        _ => {
            let diag = DiagnosticError::new("deck", "DECK_ERROR", err.to_string());
            diag_to_pyerr(diag)
        }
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
