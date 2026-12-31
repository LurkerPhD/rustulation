//! Bidirectional CAE deck import/export bindings (`import_bdf`, `import_inp`, `export_bdf`,
//! `export_inp`) with structured `ImportReport` / `ExportReport` and hard `ALTER` error propagation.

use std::path::Path;

use deck::{
    export_deck_path, export_deck_string, import_deck_path, import_deck_str, DeckFormat,
    ExportOptions, ExportReport, ImportOptions, ImportReport, LossyDowngradeConfirmation,
};
use fem_ir::CaseIR;
use pyo3::prelude::*;

use crate::errors::{deck_to_pyerr, py_to_deserialize, serialize_to_py};

/// Canonical format-independent CAE model (`CaseIR`) returned by deck importers.
#[pyclass(name = "CaseModel")]
#[derive(Clone)]
pub struct PyCaseModel {
    pub(crate) inner: CaseIR,
}

impl PyCaseModel {
    pub fn from_case(inner: CaseIR) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyCaseModel {
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        self.inner.mesh.num_nodes()
    }

    #[getter]
    fn num_elements(&self) -> usize {
        self.inner.mesh.num_elements()
    }

    #[getter]
    fn units_tag(&self) -> Option<String> {
        self.inner.mesh.units_tag.clone()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn sol_type(&self) -> String {
        format!("{:?}", self.inner.sol_type)
    }

    fn __repr__(&self) -> String {
        format!(
            "CaseModel(name={:?}, nodes={}, elements={})",
            self.inner.name,
            self.inner.mesh.num_nodes(),
            self.inner.mesh.num_elements()
        )
    }
}

/// Structured deck import report (`Exact | Equivalent | Approximate | Unsupported`).
#[pyclass(name = "ImportReport")]
#[derive(Clone)]
pub struct PyImportReport {
    pub(crate) inner: ImportReport,
}

#[pymethods]
impl PyImportReport {
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serialize_to_py(py, &self.inner)
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn is_lossless(&self) -> bool {
        self.inner.lossless
    }

    #[getter]
    fn exact_count(&self) -> usize {
        self.inner.exact_count
    }

    #[getter]
    fn equivalent_count(&self) -> usize {
        self.inner.equivalent_count
    }

    #[getter]
    fn approximate_count(&self) -> usize {
        self.inner.approximate_count
    }

    #[getter]
    fn unsupported_physics_count(&self) -> usize {
        self.inner.unsupported_physics_count
    }

    #[getter]
    fn ignored_non_physical_count(&self) -> usize {
        self.inner.ignored_non_physical_count
    }

    #[getter]
    fn item_count(&self) -> usize {
        self.inner.items.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "ImportReport(lossless={}, items={}, ignored_non_physical={})",
            self.inner.lossless,
            self.inner.items.len(),
            self.inner.ignored_non_physical_count
        )
    }
}

/// Structured deck export report (`Exact | Equivalent | Approximate | Unsupported`).
#[pyclass(name = "ExportReport")]
#[derive(Clone)]
pub struct PyExportReport {
    pub(crate) inner: ExportReport,
}

#[pymethods]
impl PyExportReport {
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        serialize_to_py(py, &self.inner)
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string_pretty(&self.inner)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn is_lossless(&self) -> bool {
        self.inner.lossless
    }

    #[getter]
    fn item_count(&self) -> usize {
        self.inner.items.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "ExportReport(lossless={}, items={})",
            self.inner.lossless,
            self.inner.items.len()
        )
    }
}

fn build_import_options(
    py: Python<'_>,
    downgrade_confirmations: Option<&Bound<'_, PyAny>>,
) -> PyResult<ImportOptions> {
    let mut opts = ImportOptions::default();
    if let Some(confs) = downgrade_confirmations {
        let parsed: Vec<LossyDowngradeConfirmation> = py_to_deserialize(py, confs)?;
        opts.downgrade_confirmations = parsed;
    }
    Ok(opts)
}

/// Imports a NASTRAN `.bdf`/`.dat` file from disk into `(CaseModel, ImportReport)`.
///
/// Hard-rejects NASTRAN `ALTER` cards with `UnsupportedAlterCardError` and Fail-Closes
/// unsupported physics cards with `UnsupportedPhysicsError`.
#[pyfunction]
#[pyo3(signature = (path, downgrade_confirmations=None, units_tag=None))]
pub fn import_bdf(
    py: Python<'_>,
    path: &str,
    downgrade_confirmations: Option<&Bound<'_, PyAny>>,
    units_tag: Option<String>,
) -> PyResult<(PyCaseModel, PyImportReport)> {
    let opts = build_import_options(py, downgrade_confirmations)?;
    let (mut case, report) = import_deck_path(Path::new(path), Some(DeckFormat::NastranBdf), &opts)
        .map_err(deck_to_pyerr)?;
    if let Some(u) = units_tag {
        case.mesh_mut().units_tag = Some(u);
    }
    Ok((
        PyCaseModel::from_case(case),
        PyImportReport { inner: report },
    ))
}

/// Imports a NASTRAN `.bdf` string directly into `(CaseModel, ImportReport)`.
#[pyfunction]
#[pyo3(signature = (text, downgrade_confirmations=None, units_tag=None))]
pub fn import_bdf_str(
    py: Python<'_>,
    text: &str,
    downgrade_confirmations: Option<&Bound<'_, PyAny>>,
    units_tag: Option<String>,
) -> PyResult<(PyCaseModel, PyImportReport)> {
    let opts = build_import_options(py, downgrade_confirmations)?;
    let (mut case, report) =
        import_deck_str(DeckFormat::NastranBdf, text, &opts).map_err(deck_to_pyerr)?;
    if let Some(u) = units_tag {
        case.mesh_mut().units_tag = Some(u);
    }
    Ok((
        PyCaseModel::from_case(case),
        PyImportReport { inner: report },
    ))
}

/// Imports an Abaqus `.inp` file from disk into `(CaseModel, ImportReport)`.
#[pyfunction]
#[pyo3(signature = (path, downgrade_confirmations=None, units_tag=None))]
pub fn import_inp(
    py: Python<'_>,
    path: &str,
    downgrade_confirmations: Option<&Bound<'_, PyAny>>,
    units_tag: Option<String>,
) -> PyResult<(PyCaseModel, PyImportReport)> {
    let opts = build_import_options(py, downgrade_confirmations)?;
    let (mut case, report) = import_deck_path(Path::new(path), Some(DeckFormat::AbaqusInp), &opts)
        .map_err(deck_to_pyerr)?;
    if let Some(u) = units_tag {
        case.mesh_mut().units_tag = Some(u);
    }
    Ok((
        PyCaseModel::from_case(case),
        PyImportReport { inner: report },
    ))
}

/// Imports an Abaqus `.inp` string directly into `(CaseModel, ImportReport)`.
#[pyfunction]
#[pyo3(signature = (text, downgrade_confirmations=None, units_tag=None))]
pub fn import_inp_str(
    py: Python<'_>,
    text: &str,
    downgrade_confirmations: Option<&Bound<'_, PyAny>>,
    units_tag: Option<String>,
) -> PyResult<(PyCaseModel, PyImportReport)> {
    let opts = build_import_options(py, downgrade_confirmations)?;
    let (mut case, report) =
        import_deck_str(DeckFormat::AbaqusInp, text, &opts).map_err(deck_to_pyerr)?;
    if let Some(u) = units_tag {
        case.mesh_mut().units_tag = Some(u);
    }
    Ok((
        PyCaseModel::from_case(case),
        PyImportReport { inner: report },
    ))
}

/// Exports a `CaseModel` to NASTRAN `.bdf`.
///
/// If `path` is provided, writes to disk and returns `(bdf_text, ExportReport)`;
/// if `path` is `None`, returns `(bdf_text, ExportReport)` without writing to disk.
#[pyfunction]
#[pyo3(signature = (case_model, path=None))]
pub fn export_bdf(
    case_model: &PyCaseModel,
    path: Option<&str>,
) -> PyResult<(String, PyExportReport)> {
    let opts = ExportOptions::default();
    let (text, report) =
        export_deck_string(DeckFormat::NastranBdf, &case_model.inner, &opts).map_err(deck_to_pyerr)?;
    if let Some(p) = path {
        export_deck_path(&case_model.inner, Path::new(p), Some(DeckFormat::NastranBdf), &opts)
            .map_err(deck_to_pyerr)?;
    }
    Ok((text, PyExportReport { inner: report }))
}

/// Exports a `CaseModel` to Abaqus `.inp`.
///
/// If `path` is provided, writes to disk and returns `(inp_text, ExportReport)`;
/// if `path` is `None`, returns `(inp_text, ExportReport)` without writing to disk.
#[pyfunction]
#[pyo3(signature = (case_model, path=None))]
pub fn export_inp(
    case_model: &PyCaseModel,
    path: Option<&str>,
) -> PyResult<(String, PyExportReport)> {
    let opts = ExportOptions::default();
    let (text, report) =
        export_deck_string(DeckFormat::AbaqusInp, &case_model.inner, &opts).map_err(deck_to_pyerr)?;
    if let Some(p) = path {
        export_deck_path(&case_model.inner, Path::new(p), Some(DeckFormat::AbaqusInp), &opts)
            .map_err(deck_to_pyerr)?;
    }
    Ok((text, PyExportReport { inner: report }))
}
