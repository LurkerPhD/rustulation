//! Standalone bidirectional CAE deck conversion and mesh inspection subsystem (`rdeck`).
//!
//! Strictly depends only on `kernel`, `kits`, `serde`, `serde_json`, and `thiserror`
//! (zero solver, constitutive, or FEM plugin dependencies).

pub mod abaqus;
pub mod error;
pub mod nastran;
pub mod protocol;
pub mod quality;
pub mod report;
pub mod topology;

use std::path::Path;

use kits::variational::CaseIR;

pub use abaqus::{AbaqusExporter, AbaqusImporter};
pub use error::{error_code, DeckError, DOMAIN_DECK};
pub use nastran::{parse_nastran_f64, NastranExporter, NastranImporter};
pub use protocol::{
    DeckExporter, DeckFormat, DeckImporter, ExportOptions, ImportOptions, JsonCaseIrExporter,
    JsonCaseIrImporter, NastranFieldFormat,
};
pub use quality::inspect_mesh_quality;
pub use report::{
    ExportReport, FidelityLevel, ImportReport, LossyDowngradeConfirmation, MeshQualitySummary,
    ReportItem, UnsupportedKind,
};

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Imports a deck string in the specified format into canonical `CaseIR` with an `ImportReport`.
pub fn import_deck_str(
    format: DeckFormat,
    input: &str,
    options: &ImportOptions,
) -> Result<(CaseIR, ImportReport), DeckError> {
    match format {
        DeckFormat::NastranBdf => NastranImporter.import_str(input, options),
        DeckFormat::AbaqusInp => AbaqusImporter.import_str(input, options),
        DeckFormat::CaseIrJson => JsonCaseIrImporter.import_str(input, options),
    }
}

/// Imports a deck file, auto-detecting format from extension when `format_override` is `None`.
pub fn import_deck_path(
    path: &Path,
    format_override: Option<DeckFormat>,
    options: &ImportOptions,
) -> Result<(CaseIR, ImportReport), DeckError> {
    let format = format_override
        .or_else(|| DeckFormat::from_path(path))
        .ok_or_else(|| {
            DeckError::InvalidModel(format!(
                "Cannot detect deck format from path `{}`; specify --format explicitly",
                path.display()
            ))
        })?;
    match format {
        DeckFormat::NastranBdf => NastranImporter.import_path(path, options),
        DeckFormat::AbaqusInp => AbaqusImporter.import_path(path, options),
        DeckFormat::CaseIrJson => JsonCaseIrImporter.import_path(path, options),
    }
}

/// Exports canonical `CaseIR` to a deck string in the target format with an `ExportReport`.
pub fn export_deck_string(
    format: DeckFormat,
    case: &CaseIR,
    options: &ExportOptions,
) -> Result<(String, ExportReport), DeckError> {
    match format {
        DeckFormat::NastranBdf => NastranExporter.export_string(case, options),
        DeckFormat::AbaqusInp => AbaqusExporter.export_string(case, options),
        DeckFormat::CaseIrJson => JsonCaseIrExporter.export_string(case, options),
    }
}

/// Exports canonical `CaseIR` to a file, auto-detecting target format from extension when `format_override` is `None`.
pub fn export_deck_path(
    case: &CaseIR,
    path: &Path,
    format_override: Option<DeckFormat>,
    options: &ExportOptions,
) -> Result<ExportReport, DeckError> {
    let format = format_override
        .or_else(|| DeckFormat::from_path(path))
        .ok_or_else(|| {
            DeckError::InvalidModel(format!(
                "Cannot detect target deck format from path `{}`; specify --to explicitly",
                path.display()
            ))
        })?;
    match format {
        DeckFormat::NastranBdf => NastranExporter.export_path(case, path, options),
        DeckFormat::AbaqusInp => AbaqusExporter.export_path(case, path, options),
        DeckFormat::CaseIrJson => JsonCaseIrExporter.export_path(case, path, options),
    }
}

/// High-level conversion helper: imports `input_path` -> canonical `CaseIR` -> exports `output_path`.
pub fn convert_deck_file(
    input_path: &Path,
    output_path: &Path,
    from_format: Option<DeckFormat>,
    to_format: Option<DeckFormat>,
    import_options: &ImportOptions,
    export_options: &ExportOptions,
) -> Result<(ImportReport, ExportReport), DeckError> {
    let (case, import_report) = import_deck_path(input_path, from_format, import_options)?;
    let export_report = export_deck_path(&case, output_path, to_format, export_options)?;
    Ok((import_report, export_report))
}
