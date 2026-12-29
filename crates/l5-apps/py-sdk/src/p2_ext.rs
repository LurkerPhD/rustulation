//! Wave 9 (`P2`) Python SDK bindings:
//! - Ergonomic symbolic `Expr` builder (`X`, `Y`, `Z`, `T`, `Ux`, `Uy`, `Uz`, `+`, `-`, `*`,
//!   `/`, `**`, `sin`, `cos`, `tan`, `exp`, `ln`, `sqrt`, `abs`, `min`, `max`, `step`, `clamp`,
//!   `.to_json()`, `.from_json()`, `.content_hash()`, `.eval_batch(coords_np, t=0.0)` releasing GIL)
//! - `ExplicitStepper` & `run_explicit_chunk_demo` (`step_chunk` executing 10,000+ explicit steps
//!   in 1 Rust call while releasing GIL via `py.detach`).

use std::collections::BTreeMap;
use std::sync::OnceLock;
use std::time::Instant;

use kits::expr::{CompiledExpr, EvalContext, ExprIR};
use kits::time::{
    run_step_chunk, ChunkConfig, ExplicitCentralDiffStepper, StopCondition, TimeStepper,
};
use numpy::{PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::json;

use crate::errors::{diag_to_pyerr, py_to_deserialize, serialize_to_py};

// ============================================================================
// 1. Symbolic `rs.Expr` Builder + Zero-GIL Batch Evaluator
// ============================================================================

/// Extracts an `ExprIR` from either a `PyExpr` or a Python `float`/`int`.
fn coerce_expr(obj: &Bound<'_, PyAny>) -> PyResult<ExprIR> {
    if let Ok(e) = obj.extract::<PyRef<'_, PyExpr>>() {
        return Ok(e.ir.clone());
    }
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(ExprIR::constant(v));
    }
    Err(PyTypeError::new_err(
        "Expected an Expr, float, or int operand",
    ))
}

fn extract_coords_n3(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[f64; 3]>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let shape = arr.shape();
        if shape.len() != 2 || shape[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (N, 3), got {:?}",
                shape
            )));
        }
        let n = shape[0];
        let mut out = Vec::with_capacity(n);
        if let Ok(slice) = arr.as_slice() {
            for chunk in slice.chunks_exact(3) {
                out.push([chunk[0], chunk[1], chunk[2]]);
            }
        } else {
            let view = arr.as_array();
            for i in 0..n {
                out.push([view[[i, 0]], view[[i, 1]], view[[i, 2]]]);
            }
        }
        return Ok(out);
    }
    let py = obj.py();
    let np = py.import("numpy")?;
    let as_arr = np.call_method1("asarray", (obj, "float64"))?;
    let arr: PyReadonlyArray2<'_, f64> = as_arr.extract().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a 2D array-like of shape (N, 3)"))
    })?;
    let shape = arr.shape();
    if shape.len() != 2 || shape[1] != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (N, 3), got {:?}",
            shape
        )));
    }
    let n = shape[0];
    let mut out = Vec::with_capacity(n);
    if let Ok(slice) = arr.as_slice() {
        for chunk in slice.chunks_exact(3) {
            out.push([chunk[0], chunk[1], chunk[2]]);
        }
    } else {
        let view = arr.as_array();
        for i in 0..n {
            out.push([view[[i, 0]], view[[i, 1]], view[[i, 2]]]);
        }
    }
    Ok(out)
}

fn extract_named_map(named: Option<&Bound<'_, PyDict>>) -> PyResult<BTreeMap<String, f64>> {
    let mut out = BTreeMap::new();
    if let Some(dict) = named {
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            let val: f64 = v.extract()?;
            out.insert(key, val);
        }
    }
    Ok(out)
}

/// Symbolic AST builder & compiled zero-GIL bytecode evaluator (`rs.Expr`).
#[pyclass(name = "Expr", frozen)]
pub struct PyExpr {
    ir: ExprIR,
    compiled: OnceLock<CompiledExpr>,
}

impl PyExpr {
    fn from_ir(ir: ExprIR) -> Self {
        Self {
            ir,
            compiled: OnceLock::new(),
        }
    }

    fn get_compiled(&self) -> PyResult<&CompiledExpr> {
        if let Some(c) = self.compiled.get() {
            return Ok(c);
        }
        let c = self.ir.compile().map_err(diag_to_pyerr)?;
        let _ = self.compiled.set(c);
        Ok(self.compiled.get().expect("compiled initialized"))
    }
}

#[pymethods]
impl PyExpr {
    #[classattr]
    #[pyo3(name = "X")]
    fn attr_x() -> Self {
        Self::from_ir(ExprIR::x())
    }

    #[classattr]
    #[pyo3(name = "Y")]
    fn attr_y() -> Self {
        Self::from_ir(ExprIR::y())
    }

    #[classattr]
    #[pyo3(name = "Z")]
    fn attr_z() -> Self {
        Self::from_ir(ExprIR::z())
    }

    #[classattr]
    #[pyo3(name = "T")]
    fn attr_t() -> Self {
        Self::from_ir(ExprIR::t())
    }

    #[classattr]
    #[pyo3(name = "Ux")]
    fn attr_ux() -> Self {
        Self::from_ir(ExprIR::ux())
    }

    #[classattr]
    #[pyo3(name = "Uy")]
    fn attr_uy() -> Self {
        Self::from_ir(ExprIR::uy())
    }

    #[classattr]
    #[pyo3(name = "Uz")]
    fn attr_uz() -> Self {
        Self::from_ir(ExprIR::uz())
    }

    /// Constructs a numeric constant expression `Expr.const(value)`.
    #[staticmethod]
    #[pyo3(name = "const")]
    fn constant(value: f64) -> Self {
        Self::from_ir(ExprIR::constant(value))
    }

    /// Constructs a named parameter expression `Expr.var("k")`.
    #[staticmethod]
    fn var(name: String) -> Self {
        Self::from_ir(ExprIR::named(name))
    }

    /// Deserializes an `Expr` from a JSON string produced by `.to_json()`.
    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let ir: ExprIR = serde_json::from_str(json_str)
            .map_err(|e| PyValueError::new_err(format!("Invalid Expr JSON: {e}")))?;
        Ok(Self::from_ir(ir))
    }

    /// Serializes this `Expr` AST to canonical JSON.
    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.ir)
            .map_err(|e| PyValueError::new_err(format!("Failed to serialize Expr: {e}")))
    }

    /// Deterministic canonical 64-bit content hash for `SnapshotTree` & `WorkflowSpec` auditing.
    fn content_hash(&self) -> u64 {
        self.ir.content_hash()
    }

    // --- Arithmetic Python operators ---

    fn __add__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(self.ir.clone().add(coerce_expr(rhs)?)))
    }

    fn __radd__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(coerce_expr(lhs)?.add(self.ir.clone())))
    }

    fn __sub__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(self.ir.clone().sub(coerce_expr(rhs)?)))
    }

    fn __rsub__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(coerce_expr(lhs)?.sub(self.ir.clone())))
    }

    fn __mul__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(self.ir.clone().mul(coerce_expr(rhs)?)))
    }

    fn __rmul__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(coerce_expr(lhs)?.mul(self.ir.clone())))
    }

    fn __truediv__(&self, rhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(self.ir.clone().div(coerce_expr(rhs)?)))
    }

    fn __rtruediv__(&self, lhs: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(coerce_expr(lhs)?.div(self.ir.clone())))
    }

    fn __pow__(&self, rhs: &Bound<'_, PyAny>, modulo: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyNotImplementedError::new_err(
                "3-argument pow(expr, exp, mod) is not supported",
            ));
        }
        Ok(Self::from_ir(self.ir.clone().pow(coerce_expr(rhs)?)))
    }

    fn __rpow__(
        &self,
        lhs: &Bound<'_, PyAny>,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyNotImplementedError::new_err(
                "3-argument pow(base, expr, mod) is not supported",
            ));
        }
        Ok(Self::from_ir(coerce_expr(lhs)?.pow(self.ir.clone())))
    }

    fn __neg__(&self) -> Self {
        Self::from_ir(self.ir.clone().neg())
    }

    fn __abs__(&self) -> Self {
        Self::from_ir(self.ir.clone().abs())
    }

    fn __repr__(&self) -> String {
        format!("Expr(hash=0x{:016x})", self.ir.content_hash())
    }

    // --- Unary & multi-arg math methods (callable both as `e.sin()` and `Expr.sin(e)`) ---

    fn abs(&self) -> Self {
        Self::from_ir(self.ir.clone().abs())
    }

    fn sqrt(&self) -> Self {
        Self::from_ir(self.ir.clone().sqrt())
    }

    fn sin(&self) -> Self {
        Self::from_ir(self.ir.clone().sin())
    }

    fn cos(&self) -> Self {
        Self::from_ir(self.ir.clone().cos())
    }

    fn tan(&self) -> Self {
        Self::from_ir(self.ir.clone().tan())
    }

    fn exp(&self) -> Self {
        Self::from_ir(self.ir.clone().exp())
    }

    fn ln(&self) -> Self {
        Self::from_ir(self.ir.clone().ln())
    }

    fn step(&self) -> Self {
        Self::from_ir(self.ir.clone().step())
    }

    fn min(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(self.ir.clone().min(coerce_expr(other)?)))
    }

    fn max(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(self.ir.clone().max(coerce_expr(other)?)))
    }

    fn clamp(&self, lo: &Bound<'_, PyAny>, hi: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self::from_ir(
            self.ir.clone().clamp(coerce_expr(lo)?, coerce_expr(hi)?),
        ))
    }

    /// Evaluates this expression at a single `[x, y, z]` coordinate and time `t`.
    #[pyo3(signature = (coords, t = 0.0, u = None, named = None))]
    fn eval_scalar(
        &self,
        coords: [f64; 3],
        t: f64,
        u: Option<[f64; 3]>,
        named: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<f64> {
        let compiled = self.get_compiled()?;
        let named_map = extract_named_map(named)?;
        let ctx = EvalContext {
            coords,
            t,
            u,
            named: if named_map.is_empty() {
                None
            } else {
                Some(&named_map)
            },
        };
        compiled.eval_scalar(&ctx).map_err(diag_to_pyerr)
    }

    /// Vectorized SoA batch evaluation over `coords_np` of shape `(N, 3)`, releasing the GIL
    /// via `py.detach` during Rust bytecode execution.
    #[pyo3(signature = (coords, t = 0.0, u = None, named = None))]
    fn eval_batch<'py>(
        &self,
        py: Python<'py>,
        coords: &Bound<'py, PyAny>,
        t: f64,
        u: Option<&Bound<'py, PyAny>>,
        named: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let compiled = self.get_compiled()?.clone();
        let coords_vec = extract_coords_n3(coords, "coords")?;
        let u_vec = match u {
            Some(u_obj) => Some(extract_coords_n3(u_obj, "u")?),
            None => None,
        };
        let named_map = extract_named_map(named)?;
        let n = coords_vec.len();

        let out = py
            .detach(move || {
                let mut buf = vec![0.0_f64; n];
                compiled.eval_batch(&coords_vec, t, u_vec.as_deref(), &named_map, &mut buf)?;
                Ok::<Vec<f64>, kernel::telemetry::DiagnosticError>(buf)
            })
            .map_err(diag_to_pyerr)?;

        Ok(PyArray1::from_vec(py, out))
    }
}

// ============================================================================
// 2. `ExplicitStepper` & `run_explicit_chunk_demo` (Zero-GIL Chunk Stepping)
// ============================================================================

/// Multi-DOF symplectic explicit central-difference mechanical oscillator stepper
/// executing thousands of time steps per `step_chunk(...)` call with GIL released.
#[pyclass(name = "ExplicitStepper")]
pub struct PyExplicitStepper {
    inner: ExplicitCentralDiffStepper,
}

#[pymethods]
impl PyExplicitStepper {
    /// Creates an uncoupled multi-DOF harmonic oscillator bank.
    #[new]
    #[pyo3(signature = (masses, stiffnesses, u0, v0, enforce_stability = true))]
    fn new(
        masses: Vec<f64>,
        stiffnesses: Vec<f64>,
        u0: Vec<f64>,
        v0: Vec<f64>,
        enforce_stability: bool,
    ) -> PyResult<Self> {
        let stepper = ExplicitCentralDiffStepper::new_uncoupled(masses, stiffnesses, u0, v0)
            .map_err(diag_to_pyerr)?
            .with_stability_check(enforce_stability);
        Ok(Self { inner: stepper })
    }

    /// Creates a coupled 1D multi-DOF spring-mass chain fixed at the left end.
    #[staticmethod]
    #[pyo3(signature = (masses, spring_k, u0, v0, enforce_stability = true))]
    fn chain(
        masses: Vec<f64>,
        spring_k: Vec<f64>,
        u0: Vec<f64>,
        v0: Vec<f64>,
        enforce_stability: bool,
    ) -> PyResult<Self> {
        let stepper = ExplicitCentralDiffStepper::new_chain(masses, spring_k, u0, v0)
            .map_err(diag_to_pyerr)?
            .with_stability_check(enforce_stability);
        Ok(Self { inner: stepper })
    }

    #[getter]
    fn current_time(&self) -> f64 {
        self.inner.current_time()
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.inner.step_count()
    }

    #[getter]
    fn omega_max(&self) -> f64 {
        self.inner.omega_max()
    }

    #[getter]
    fn critical_dt(&self) -> f64 {
        self.inner.critical_dt()
    }

    #[getter]
    fn initial_energy(&self) -> f64 {
        self.inner.initial_energy()
    }

    #[getter]
    fn total_energy(&self) -> f64 {
        self.inner.total_energy()
    }

    #[getter]
    fn kinetic_energy(&self) -> f64 {
        self.inner.kinetic_energy()
    }

    #[getter]
    fn potential_energy(&self) -> f64 {
        self.inner.potential_energy()
    }

    fn displacements<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.displacements())
    }

    fn velocities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_slice(py, self.inner.velocities())
    }

    /// Advances up to `max_steps` entirely inside Rust (releasing the GIL via `py.detach`)
    /// until `max_steps`, `until_time`, `max_wall_ms`, or a `StopCondition` guard fires.
    #[pyo3(signature = (max_steps, dt, until_time = None, max_wall_ms = None, guards = None, include_summaries = false))]
    fn step_chunk(
        &mut self,
        py: Python<'_>,
        max_steps: usize,
        dt: f64,
        until_time: Option<f64>,
        max_wall_ms: Option<u64>,
        guards: Option<&Bound<'_, PyAny>>,
        include_summaries: bool,
    ) -> PyResult<Py<PyAny>> {
        let guards_vec: Vec<StopCondition> = match guards {
            Some(g) => py_to_deserialize(py, g)?,
            None => Vec::new(),
        };
        let cfg = ChunkConfig {
            max_steps,
            until_time,
            dt,
            max_wall_ms,
        };
        let t0 = Instant::now();
        let stepper_ref = &mut self.inner;
        let outcome = py
            .detach(|| run_step_chunk(stepper_ref, &cfg, &guards_vec, None))
            .map_err(diag_to_pyerr)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

        let last_summary = outcome.summaries.last().cloned();
        let summaries_val = if include_summaries {
            serde_json::to_value(&outcome.summaries).unwrap_or_default()
        } else {
            serde_json::Value::Null
        };

        let payload = json!({
            "steps_executed": outcome.steps_executed,
            "start_time": outcome.start_time,
            "end_time": outcome.end_time,
            "stop_reason": outcome.stop_reason,
            "initial_energy": self.inner.initial_energy(),
            "final_energy": self.inner.total_energy(),
            "wall_ms": wall_ms,
            "last_summary": last_summary,
            "summaries": summaries_val,
        });
        serialize_to_py(py, &payload)
    }
}

/// Runs a 1-DOF symplectic central-difference harmonic oscillator chunk completely inside
/// Rust (releasing GIL via `py.detach`), verifying 10,000+ steps in a single Python FFI call.
#[pyfunction]
#[pyo3(signature = (max_steps = 10_000, dt = 1e-3, omega = None, u0 = 1.0, v0 = 0.0, until_time = None, max_wall_ms = None))]
pub fn run_explicit_chunk_demo(
    py: Python<'_>,
    max_steps: usize,
    dt: f64,
    omega: Option<f64>,
    u0: f64,
    v0: f64,
    until_time: Option<f64>,
    max_wall_ms: Option<u64>,
) -> PyResult<Py<PyAny>> {
    let w = omega.unwrap_or(2.0 * std::f64::consts::PI);
    let cfg = ChunkConfig {
        max_steps,
        until_time,
        dt,
        max_wall_ms,
    };

    let t0 = Instant::now();
    let (stepper, outcome) = py
        .detach(move || {
            let mut stepper =
                ExplicitCentralDiffStepper::new_uncoupled(vec![1.0], vec![w * w], vec![u0], vec![v0])?;
            let outcome = run_step_chunk(&mut stepper, &cfg, &[], None)?;
            Ok::<_, kernel::telemetry::DiagnosticError>((stepper, outcome))
        })
        .map_err(diag_to_pyerr)?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;

    let e0 = stepper.initial_energy();
    let ef = stepper.total_energy();
    let energy_rel_drift = if e0.abs() > 0.0 {
        (ef - e0).abs() / e0.abs()
    } else {
        0.0
    };

    let payload = json!({
        "steps_executed": outcome.steps_executed,
        "start_time": outcome.start_time,
        "end_time": outcome.end_time,
        "stop_reason": outcome.stop_reason,
        "u_final": stepper.displacements()[0],
        "v_final": stepper.velocities()[0],
        "initial_energy": e0,
        "final_energy": ef,
        "energy_rel_drift": energy_rel_drift,
        "critical_dt": stepper.critical_dt(),
        "wall_ms": wall_ms,
    });
    serialize_to_py(py, &payload)
}
