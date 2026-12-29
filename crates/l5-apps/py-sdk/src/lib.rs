//! PyO3 native extension module `_rustulation` exposing the Rustulation microkernel,
//! zero-copy read-only NumPy `FieldBuffer`, bidirectional deck I/O, unified `ControlSession`,
//! SOL 101 / SOL 106 (Drucker-Prager composite & single-step), and M6 Portable workflow freeze/replay.

mod deck_io;
mod eigen_py;
mod errors;
mod fem_nonlinear_py;
mod field_buffer;
mod freq_py;
mod multiphysics_py;
mod p2_ext;
mod profiler_py;
mod session;
mod state_bag_py;
mod transient_py;
mod whitebox;

use pyo3::prelude::*;

use crate::deck_io::{
    export_bdf, export_inp, import_bdf, import_bdf_str, import_inp, import_inp_str, PyCaseModel,
    PyExportReport, PyImportReport,
};
use crate::eigen_py::{
    PyEigenMode, PySol103Result, PySol103SubcaseResult, PySol105Result, PySol105SubcaseResult,
};
use crate::errors::register_exceptions;
use crate::field_buffer::PyFieldBuffer;
use crate::freq_py::{
    PyFreqResponsePoint, PyFreqResponseSubcaseResult, PySol108Result, PySol111Result,
};
use crate::multiphysics_py::{map_field, PyFvMesh};
use crate::p2_ext::{run_explicit_chunk_demo, PyExplicitStepper, PyExpr};
use crate::profiler_py::{profile, profiler_enabled, PyProfiler};
use crate::session::{
    freeze_portable_workflow_fn, replay_portable_workflow_fn, validate_workflow_fn, PySession,
    PySol101Result, PySubcaseResult,
};
use crate::fem_nonlinear_py::{PyNonlinearTrial, PySol106Anchor, PySol106Result, PySol106Stepper};
use crate::state_bag_py::PyStateBag;
use crate::transient_py::{
    PySol109Result, PySol112Result, PyTransientStepPoint, PyTransientSubcaseResult,
};
use crate::whitebox::{
    auto_solve, eval_constitutive_batch_with_python, select_solver, PyAlgebraicSystem, PyCscMatrix,
    PyLinearSolver, PyNumericFactor, PyPhysicalSystem, PyPythonBatchConstitutive, PyRecoveryStack,
    PySymbolicFactor, PyWhiteboxSubcaseResult,
};

/// Returns the Rustulation `py-sdk` version string.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// PyO3 native extension entrypoint (`import _rustulation`).
#[pymodule]
fn _rustulation(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_exceptions(m)?;

    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(import_bdf, m)?)?;
    m.add_function(wrap_pyfunction!(import_bdf_str, m)?)?;
    m.add_function(wrap_pyfunction!(import_inp, m)?)?;
    m.add_function(wrap_pyfunction!(import_inp_str, m)?)?;
    m.add_function(wrap_pyfunction!(export_bdf, m)?)?;
    m.add_function(wrap_pyfunction!(export_inp, m)?)?;
    m.add_function(wrap_pyfunction!(validate_workflow_fn, m)?)?;
    m.add_function(wrap_pyfunction!(freeze_portable_workflow_fn, m)?)?;
    m.add_function(wrap_pyfunction!(replay_portable_workflow_fn, m)?)?;
    m.add_function(wrap_pyfunction!(eval_constitutive_batch_with_python, m)?)?;
    m.add_function(wrap_pyfunction!(select_solver, m)?)?;
    m.add_function(wrap_pyfunction!(auto_solve, m)?)?;
    m.add_function(wrap_pyfunction!(run_explicit_chunk_demo, m)?)?;
    m.add_function(wrap_pyfunction!(profile, m)?)?;
    m.add_function(wrap_pyfunction!(profiler_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(map_field, m)?)?;

    m.add_class::<PyProfiler>()?;
    m.add_class::<PyFvMesh>()?;

    m.add_class::<PyFieldBuffer>()?;
    m.add_class::<PyCscMatrix>()?;
    m.add_class::<PyPhysicalSystem>()?;
    m.add_class::<PyAlgebraicSystem>()?;
    m.add_class::<PyRecoveryStack>()?;
    m.add_class::<PyLinearSolver>()?;
    m.add_class::<PySymbolicFactor>()?;
    m.add_class::<PyNumericFactor>()?;
    m.add_class::<PyWhiteboxSubcaseResult>()?;
    m.add_class::<PyPythonBatchConstitutive>()?;
    m.add_class::<PyCaseModel>()?;
    m.add_class::<PyImportReport>()?;
    m.add_class::<PyExportReport>()?;
    m.add_class::<PySession>()?;
    m.add_class::<PySol101Result>()?;
    m.add_class::<PySubcaseResult>()?;
    m.add_class::<PyEigenMode>()?;
    m.add_class::<PySol103SubcaseResult>()?;
    m.add_class::<PySol103Result>()?;
    m.add_class::<PySol105SubcaseResult>()?;
    m.add_class::<PySol105Result>()?;
    m.add_class::<PySol106Result>()?;
    m.add_class::<PySol106Stepper>()?;
    m.add_class::<PySol106Anchor>()?;
    m.add_class::<PyNonlinearTrial>()?;
    m.add_class::<PyFreqResponsePoint>()?;
    m.add_class::<PyFreqResponseSubcaseResult>()?;
    m.add_class::<PySol108Result>()?;
    m.add_class::<PySol111Result>()?;
    m.add_class::<PyTransientStepPoint>()?;
    m.add_class::<PyTransientSubcaseResult>()?;
    m.add_class::<PySol109Result>()?;
    m.add_class::<PySol112Result>()?;
    m.add_class::<PyStateBag>()?;
    m.add_class::<PyExpr>()?;
    m.add_class::<PyExplicitStepper>()?;

    Ok(())
}
