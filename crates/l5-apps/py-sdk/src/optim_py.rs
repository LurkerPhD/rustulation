//! PyO3 bindings for L2 pure mathematical optimizers (`plugin_solvers::optim`):
//! - `optim_lbfgsb`: Bound-constrained L-BFGS-B (`LbfgsbOptimizer`)
//! - `PyMmaOptimizer`: Svanberg (1987) Method of Moving Asymptotes (`MmaOptimizer`)
//! - `optim_nelder_mead`: Box-constrained Gao-Han adaptive Nelder-Mead (`NelderMeadOptimizer`)
//! - `optim_powell`: Box-constrained Powell conjugate direction (`PowellOptimizer`)

use kernel::telemetry::{DiagnosticError, ErrorCode};
use numpy::PyArray1;
use plugin_solvers::optim::{
    LbfgsbConfig, LbfgsbOptimizer, MmaConfig, MmaOptimizer, MmaStepInput, NelderMeadConfig,
    NelderMeadOptimizer, PowellConfig, PowellOptimizer,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::{diag_to_pyerr, serialize_to_py};

fn extract_f64_vec(py: Python<'_>, obj: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<f64>> {
    if let Ok(v) = obj.extract::<Vec<f64>>() {
        return Ok(v);
    }
    let np = py.import("numpy")?;
    let arr = np.call_method1("ascontiguousarray", (obj, "float64"))?;
    let ndim: usize = arr.getattr("ndim")?.extract()?;
    if ndim != 1 {
        return Err(PyValueError::new_err(format!(
            "{label} must be a 1D array/sequence, got ndim={ndim}"
        )));
    }
    arr.call_method0("tolist")?.extract()
}

fn extract_f64_mat(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    rows: usize,
    cols: usize,
    label: &str,
) -> PyResult<Vec<Vec<f64>>> {
    if rows == 0 {
        return Ok(Vec::new());
    }
    let np = py.import("numpy")?;
    let arr = np.call_method1("ascontiguousarray", (obj, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape.len() != 2 || shape[0] != rows || shape[1] != cols {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape ({rows}, {cols}), got {shape:?}"
        )));
    }
    let flat: Vec<f64> = arr.call_method0("ravel")?.extract()?;
    let mut out = Vec::with_capacity(rows);
    for i in 0..rows {
        out.push(flat[i * cols..(i + 1) * cols].to_vec());
    }
    Ok(out)
}

fn resolve_bounds(
    py: Python<'_>,
    n: usize,
    lower: Option<&Bound<'_, PyAny>>,
    upper: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let lo = match lower {
        Some(obj) => {
            if let Ok(scalar) = obj.extract::<f64>() {
                vec![scalar; n]
            } else {
                extract_f64_vec(py, obj, "lower")?
            }
        }
        None => vec![f64::NEG_INFINITY; n],
    };
    let hi = match upper {
        Some(obj) => {
            if let Ok(scalar) = obj.extract::<f64>() {
                vec![scalar; n]
            } else {
                extract_f64_vec(py, obj, "upper")?
            }
        }
        None => vec![f64::INFINITY; n],
    };
    if lo.len() != n || hi.len() != n {
        return Err(PyValueError::new_err(format!(
            "Bounds length mismatch: x0 has len {n}, lower has len {}, upper has len {}",
            lo.len(),
            hi.len()
        )));
    }
    Ok((lo, hi))
}

/// Runs bound-constrained L-BFGS-B (`plugin_solvers::optim::LbfgsbOptimizer`).
#[pyfunction]
#[pyo3(signature = (
    fn_and_grad,
    x0,
    lower=None,
    upper=None,
    memory=10,
    max_iters=1000,
    grad_tol=1e-8,
    f_tol=0.0,
    c1=1e-4,
    c2=0.9,
    max_ls_evals=40,
    record_history=true
))]
#[allow(clippy::too_many_arguments)]
pub fn optim_lbfgsb(
    py: Python<'_>,
    fn_and_grad: &Bound<'_, PyAny>,
    x0: &Bound<'_, PyAny>,
    lower: Option<&Bound<'_, PyAny>>,
    upper: Option<&Bound<'_, PyAny>>,
    memory: usize,
    max_iters: usize,
    grad_tol: f64,
    f_tol: f64,
    c1: f64,
    c2: f64,
    max_ls_evals: usize,
    record_history: bool,
) -> PyResult<Py<PyAny>> {
    let x0_vec = extract_f64_vec(py, x0, "x0")?;
    let (lo, hi) = resolve_bounds(py, x0_vec.len(), lower, upper)?;

    let cfg = LbfgsbConfig {
        memory,
        max_iters,
        grad_tol,
        f_tol,
        c1,
        c2,
        max_ls_evals,
        record_history,
    };
    let opt = LbfgsbOptimizer::new(cfg).map_err(diag_to_pyerr)?;

    let mut cb_err: Option<PyErr> = None;
    let res = opt.minimize(&x0_vec, &lo, &hi, |x| {
        let x_arr = PyArray1::from_slice(py, x);
        let call_res = fn_and_grad.call1((x_arr,)).and_then(|pair| {
            let (f_obj, g_obj): (f64, Bound<'_, PyAny>) = pair.extract()?;
            let g_vec = extract_f64_vec(py, &g_obj, "grad")?;
            Ok((f_obj, g_vec))
        });
        match call_res {
            Ok(v) => Ok(v),
            Err(e) => {
                cb_err = Some(e);
                Err(DiagnosticError::new(
                    "py.optim",
                    ErrorCode::INVALID_ARGUMENT,
                    "Python callback raised an exception",
                ))
            }
        }
    });

    if let Some(err) = cb_err {
        return Err(err);
    }
    let res = res.map_err(diag_to_pyerr)?;
    let val = serde_json::to_value(&res).map_err(|e| PyValueError::new_err(e.to_string()))?;
    serialize_to_py(py, &val)
}

/// Runs box-constrained Gao-Han adaptive Nelder-Mead (`plugin_solvers::optim::NelderMeadOptimizer`).
#[pyfunction]
#[pyo3(signature = (
    func,
    x0,
    lower=None,
    upper=None,
    max_iters=2000,
    max_evals=10000,
    x_tol=1e-8,
    f_tol=1e-10,
    initial_step=0.05,
    adaptive=true,
    record_history=true
))]
#[allow(clippy::too_many_arguments)]
pub fn optim_nelder_mead(
    py: Python<'_>,
    func: &Bound<'_, PyAny>,
    x0: &Bound<'_, PyAny>,
    lower: Option<&Bound<'_, PyAny>>,
    upper: Option<&Bound<'_, PyAny>>,
    max_iters: usize,
    max_evals: usize,
    x_tol: f64,
    f_tol: f64,
    initial_step: f64,
    adaptive: bool,
    record_history: bool,
) -> PyResult<Py<PyAny>> {
    let x0_vec = extract_f64_vec(py, x0, "x0")?;
    let (lo, hi) = resolve_bounds(py, x0_vec.len(), lower, upper)?;

    let cfg = NelderMeadConfig {
        max_iters,
        max_evals,
        x_tol,
        f_tol,
        initial_step,
        adaptive,
        record_history,
        ..NelderMeadConfig::default()
    };
    let opt = NelderMeadOptimizer::new(cfg).map_err(diag_to_pyerr)?;

    let mut cb_err: Option<PyErr> = None;
    let res = opt.minimize(&x0_vec, &lo, &hi, |x| {
        let x_arr = PyArray1::from_slice(py, x);
        let call_res = func.call1((x_arr,)).and_then(|v| v.extract::<f64>());
        match call_res {
            Ok(v) => Ok(v),
            Err(e) => {
                cb_err = Some(e);
                Err(DiagnosticError::new(
                    "py.optim",
                    ErrorCode::INVALID_ARGUMENT,
                    "Python callback raised an exception",
                ))
            }
        }
    });

    if let Some(err) = cb_err {
        return Err(err);
    }
    let res = res.map_err(diag_to_pyerr)?;
    let val = serde_json::to_value(&res).map_err(|e| PyValueError::new_err(e.to_string()))?;
    serialize_to_py(py, &val)
}

/// Runs box-constrained Powell conjugate direction optimizer (`plugin_solvers::optim::PowellOptimizer`).
#[pyfunction]
#[pyo3(signature = (
    func,
    x0,
    lower=None,
    upper=None,
    max_iters=500,
    max_evals=20000,
    x_tol=1e-8,
    f_tol=1e-10,
    line_tol=1e-9,
    max_line_iters=80,
    record_history=true
))]
#[allow(clippy::too_many_arguments)]
pub fn optim_powell(
    py: Python<'_>,
    func: &Bound<'_, PyAny>,
    x0: &Bound<'_, PyAny>,
    lower: Option<&Bound<'_, PyAny>>,
    upper: Option<&Bound<'_, PyAny>>,
    max_iters: usize,
    max_evals: usize,
    x_tol: f64,
    f_tol: f64,
    line_tol: f64,
    max_line_iters: usize,
    record_history: bool,
) -> PyResult<Py<PyAny>> {
    let x0_vec = extract_f64_vec(py, x0, "x0")?;
    let (lo, hi) = resolve_bounds(py, x0_vec.len(), lower, upper)?;

    let cfg = PowellConfig {
        max_iters,
        max_evals,
        x_tol,
        f_tol,
        line_tol,
        max_line_iters,
        record_history,
    };
    let opt = PowellOptimizer::new(cfg).map_err(diag_to_pyerr)?;

    let mut cb_err: Option<PyErr> = None;
    let res = opt.minimize(&x0_vec, &lo, &hi, |x| {
        let x_arr = PyArray1::from_slice(py, x);
        let call_res = func.call1((x_arr,)).and_then(|v| v.extract::<f64>());
        match call_res {
            Ok(v) => Ok(v),
            Err(e) => {
                cb_err = Some(e);
                Err(DiagnosticError::new(
                    "py.optim",
                    ErrorCode::INVALID_ARGUMENT,
                    "Python callback raised an exception",
                ))
            }
        }
    });

    if let Some(err) = cb_err {
        return Err(err);
    }
    let res = res.map_err(diag_to_pyerr)?;
    let val = serde_json::to_value(&res).map_err(|e| PyValueError::new_err(e.to_string()))?;
    serialize_to_py(py, &val)
}

/// Stateful Svanberg (1987) Method of Moving Asymptotes optimizer (`plugin_solvers::optim::MmaOptimizer`).
#[pyclass(name = "MmaOptimizer")]
pub struct PyMmaOptimizer {
    inner: MmaOptimizer,
    n: usize,
    m: usize,
    default_lower: Option<Vec<f64>>,
    default_upper: Option<Vec<f64>>,
}

#[pymethods]
impl PyMmaOptimizer {
    #[new]
    #[pyo3(signature = (
        n,
        m,
        lower=None,
        upper=None,
        asy_init=0.5,
        asy_incr=1.2,
        asy_decr=0.7,
        asy_min_factor=0.01,
        asy_max_factor=10.0,
        move_limit=0.2,
        albefa=0.1,
        raa0=1e-5,
        c_penalty=1000.0,
        d_penalty=1.0,
        auto_scale_penalty=true,
        dual_tol=1e-10,
        dual_max_iters=200
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        n: usize,
        m: usize,
        lower: Option<&Bound<'_, PyAny>>,
        upper: Option<&Bound<'_, PyAny>>,
        asy_init: f64,
        asy_incr: f64,
        asy_decr: f64,
        asy_min_factor: f64,
        asy_max_factor: f64,
        move_limit: f64,
        albefa: f64,
        raa0: f64,
        c_penalty: f64,
        d_penalty: f64,
        auto_scale_penalty: bool,
        dual_tol: f64,
        dual_max_iters: usize,
    ) -> PyResult<Self> {
        let cfg = MmaConfig {
            asy_init,
            asy_incr,
            asy_decr,
            asy_min_factor,
            asy_max_factor,
            move_limit,
            albefa,
            raa0,
            c_penalty,
            d_penalty,
            auto_scale_penalty,
            dual_tol,
            dual_max_iters,
        };
        let inner = MmaOptimizer::new(n, m, cfg).map_err(diag_to_pyerr)?;
        let default_lower = match lower {
            Some(obj) => {
                let v = if let Ok(s) = obj.extract::<f64>() {
                    vec![s; n]
                } else {
                    extract_f64_vec(py, obj, "lower")?
                };
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "MMA lower bound length {} != n={n}",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        let default_upper = match upper {
            Some(obj) => {
                let v = if let Ok(s) = obj.extract::<f64>() {
                    vec![s; n]
                } else {
                    extract_f64_vec(py, obj, "upper")?
                };
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "MMA upper bound length {} != n={n}",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        Ok(Self {
            inner,
            n,
            m,
            default_lower,
            default_upper,
        })
    }

    #[getter]
    fn n(&self) -> usize {
        self.n
    }

    #[getter]
    fn m(&self) -> usize {
        self.m
    }

    #[getter]
    fn outer_iter(&self) -> usize {
        self.inner.outer_iter()
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Performs one outer MMA iteration given current design `x`, objective `(f0, df0_dx)`,
    /// and inequality constraints `(g, dg_dx)` (`g_i(x) <= 0`).
    #[pyo3(signature = (x, f0, df0_dx, g, dg_dx, lower=None, upper=None))]
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        f0: f64,
        df0_dx: &Bound<'_, PyAny>,
        g: &Bound<'_, PyAny>,
        dg_dx: &Bound<'_, PyAny>,
        lower: Option<&Bound<'_, PyAny>>,
        upper: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let x_vec = extract_f64_vec(py, x, "x")?;
        let df0_vec = extract_f64_vec(py, df0_dx, "df0_dx")?;
        let g_vec = extract_f64_vec(py, g, "g")?;
        let dg_mat = extract_f64_mat(py, dg_dx, self.m, self.n, "dg_dx")?;

        let x_min = match lower {
            Some(obj) => {
                if let Ok(s) = obj.extract::<f64>() {
                    vec![s; self.n]
                } else {
                    extract_f64_vec(py, obj, "lower")?
                }
            }
            None => self.default_lower.clone().ok_or_else(|| {
                PyValueError::new_err(
                    "MMA requires finite lower bounds (pass `lower` to MmaOptimizer(...) or step(...))",
                )
            })?,
        };
        let x_max = match upper {
            Some(obj) => {
                if let Ok(s) = obj.extract::<f64>() {
                    vec![s; self.n]
                } else {
                    extract_f64_vec(py, obj, "upper")?
                }
            }
            None => self.default_upper.clone().ok_or_else(|| {
                PyValueError::new_err(
                    "MMA requires finite upper bounds (pass `upper` to MmaOptimizer(...) or step(...))",
                )
            })?,
        };

        let input = MmaStepInput {
            x: x_vec,
            x_min,
            x_max,
            f0,
            df0_dx: df0_vec,
            g: g_vec,
            dg_dx: dg_mat,
        };
        let res = py.detach(|| self.inner.step(&input)).map_err(diag_to_pyerr)?;
        let val = serde_json::to_value(&res).map_err(|e| PyValueError::new_err(e.to_string()))?;
        serialize_to_py(py, &val)
    }

    /// Drives an outer MMA optimization loop calling `eval_fn(x) -> (f0, df0_dx, g, dg_dx)`.
    #[pyo3(signature = (eval_fn, x0, lower=None, upper=None, max_outer_iters=200, step_tol=1e-6, kkt_tol=1e-5))]
    #[allow(clippy::too_many_arguments)]
    fn optimize(
        &mut self,
        py: Python<'_>,
        eval_fn: &Bound<'_, PyAny>,
        x0: &Bound<'_, PyAny>,
        lower: Option<&Bound<'_, PyAny>>,
        upper: Option<&Bound<'_, PyAny>>,
        max_outer_iters: usize,
        step_tol: f64,
        kkt_tol: f64,
    ) -> PyResult<Py<PyAny>> {
        let x0_vec = extract_f64_vec(py, x0, "x0")?;
        let x_min = match lower {
            Some(obj) => {
                if let Ok(s) = obj.extract::<f64>() {
                    vec![s; self.n]
                } else {
                    extract_f64_vec(py, obj, "lower")?
                }
            }
            None => self.default_lower.clone().ok_or_else(|| {
                PyValueError::new_err(
                    "MMA optimize requires finite lower bounds (pass `lower` to MmaOptimizer(...) or optimize(...))",
                )
            })?,
        };
        let x_max = match upper {
            Some(obj) => {
                if let Ok(s) = obj.extract::<f64>() {
                    vec![s; self.n]
                } else {
                    extract_f64_vec(py, obj, "upper")?
                }
            }
            None => self.default_upper.clone().ok_or_else(|| {
                PyValueError::new_err(
                    "MMA optimize requires finite upper bounds (pass `upper` to MmaOptimizer(...) or optimize(...))",
                )
            })?,
        };

        let n = self.n;
        let m = self.m;
        let mut cb_err: Option<PyErr> = None;
        let res = self.inner.optimize(
            &x0_vec,
            &x_min,
            &x_max,
            max_outer_iters,
            step_tol,
            kkt_tol,
            |x| {
                let x_arr = PyArray1::from_slice(py, x);
                let call_res = eval_fn.call1((x_arr,)).and_then(|tup| {
                    let (f0, df0_obj, g_obj, dg_obj): (
                        f64,
                        Bound<'_, PyAny>,
                        Bound<'_, PyAny>,
                        Bound<'_, PyAny>,
                    ) = tup.extract()?;
                    let df0 = extract_f64_vec(py, &df0_obj, "df0_dx")?;
                    let g = extract_f64_vec(py, &g_obj, "g")?;
                    let dg = extract_f64_mat(py, &dg_obj, m, n, "dg_dx")?;
                    Ok((f0, df0, g, dg))
                });
                match call_res {
                    Ok(v) => Ok(v),
                    Err(e) => {
                        cb_err = Some(e);
                        Err(DiagnosticError::new(
                            "py.optim",
                            ErrorCode::INVALID_ARGUMENT,
                            "Python MMA eval_fn raised an exception",
                        ))
                    }
                }
            },
        );

        if let Some(err) = cb_err {
            return Err(err);
        }
        let res = res.map_err(diag_to_pyerr)?;
        let val = serde_json::to_value(&res).map_err(|e| PyValueError::new_err(e.to_string()))?;
        serialize_to_py(py, &val)
    }

    fn __repr__(&self) -> String {
        format!(
            "MmaOptimizer(n={}, m={}, outer_iter={})",
            self.n,
            self.m,
            self.inner.outer_iter()
        )
    }
}
