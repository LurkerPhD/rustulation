//! Symmetric `DeckImporter` and `DeckExporter` protocols plus JSON `CaseIR` codec.

use std::path::{Path, PathBuf};

use kits::variational::CaseIR;
use serde::{Deserialize, Serialize};

use crate::error::DeckError;
use crate::quality::inspect_mesh_quality;
use crate::report::{ExportReport, ImportReport, LossyDowngradeConfirmation, ReportItem};

/// Supported deck serialization formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeckFormat {
    NastranBdf,
    AbaqusInp,
    CaseIrJson,
}

impl DeckFormat {
    /// Detects a format from a file extension (`.bdf`, `.dat`, `.nas`, `.inp`, `.json`).
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        Self::from_str_name(&ext)
    }

    /// Parses a format alias string (`bdf`, `dat`, `nastran`, `inp`, `abaqus`, `json`, `caseir`).
    pub fn from_str_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "bdf" | "dat" | "nas" | "nastran" | "nastran_bdf" => Some(Self::NastranBdf),
            "inp" | "abaqus" | "abaqus_inp" => Some(Self::AbaqusInp),
            "json" | "caseir" | "case_ir" | "case_ir_json" => Some(Self::CaseIrJson),
            _ => None,
        }
    }

    pub fn canonical_extension(&self) -> &'static str {
        match self {
            Self::NastranBdf => "bdf",
            Self::AbaqusInp => "inp",
            Self::CaseIrJson => "json",
        }
    }
}

/// Output column layout for NASTRAN `.bdf` export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NastranFieldFormat {
    /// Standard 8-character fixed columns.
    Small,
    /// High-precision 16-character fixed columns (`*` continuation).
    #[default]
    Large,
    /// Comma-separated free field.
    Free,
}

/// Options governing `DeckImporter` behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportOptions {
    /// Base directory for resolving relative `INCLUDE` directives.
    pub base_dir: Option<PathBuf>,
    /// Maximum nested `INCLUDE` recursion depth (guards against accidental cycles).
    pub max_include_depth: usize,
    /// Fail-Closed gate for `UnsupportedPhysics` cards (default `true`).
    ///
    /// Note: NASTRAN `ALTER` is ALWAYS a hard error regardless of this setting.
    pub fail_on_unsupported_physics: bool,
    /// Explicit per-card confirmations permitting lossy downgrade with recorded rationale.
    pub downgrade_confirmations: Vec<LossyDowngradeConfirmation>,
    /// Whether to compute full isoparametric Jacobian mesh quality summary.
    pub check_mesh_quality: bool,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            base_dir: None,
            max_include_depth: 16,
            fail_on_unsupported_physics: true,
            downgrade_confirmations: Vec::new(),
            check_mesh_quality: true,
        }
    }
}

/// Options governing `DeckExporter` behavior.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportOptions {
    /// Optional title emitted into `TITLE` / `*HEADING`.
    pub title: Option<String>,
    /// Field layout used by `NastranExporter`.
    pub nastran_field_format: NastranFieldFormat,
    /// Preserve `ExternalIdMap` IDs when writing target cards (default `true`).
    pub preserve_external_ids: bool,
    /// Pretty-print JSON output for `CaseIrJson` (default `true`).
    pub pretty_json: bool,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            title: None,
            nastran_field_format: NastranFieldFormat::Large,
            preserve_external_ids: true,
            pretty_json: true,
        }
    }
}

/// Reads a CAE deck file tolerating non-UTF-8 bytes in comments/headers (e.g., Windows-1252/1255
/// file paths or degree symbols in `$` comment lines from Femap/Patran/Simcenter Nastran).
/// All NASTRAN/Abaqus keywords and numeric tokens are pure 7-bit ASCII, so lossy UTF-8 decoding
/// is lossless on every structural card while preventing spurious `InvalidData` read failures.
pub(crate) fn read_deck_text(path: &Path) -> Result<String, DeckError> {
    let bytes = std::fs::read(path)?;
    Ok(match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
    })
}

/// Symmetric importer protocol mapping an external CAE deck into canonical `CaseIR`.
pub trait DeckImporter {
    fn format(&self) -> DeckFormat;

    fn import_str(
        &self,
        input: &str,
        options: &ImportOptions,
    ) -> Result<(CaseIR, ImportReport), DeckError>;

    fn import_path(
        &self,
        path: &Path,
        options: &ImportOptions,
    ) -> Result<(CaseIR, ImportReport), DeckError> {
        let content = read_deck_text(path)?;
        let mut opts = options.clone();
        if opts.base_dir.is_none() {
            opts.base_dir = path.parent().map(Path::to_path_buf);
        }
        let (case, mut report) = self.import_str(&content, &opts)?;
        report.source_path = Some(path.display().to_string());
        Ok((case, report))
    }
}

/// Symmetric exporter protocol mapping canonical `CaseIR` to a target CAE deck format.
pub trait DeckExporter {
    fn format(&self) -> DeckFormat;

    fn export_string(
        &self,
        case: &CaseIR,
        options: &ExportOptions,
    ) -> Result<(String, ExportReport), DeckError>;

    fn export_path(
        &self,
        case: &CaseIR,
        path: &Path,
        options: &ExportOptions,
    ) -> Result<ExportReport, DeckError> {
        let (text, report) = self.export_string(case, options)?;
        std::fs::write(path, text)?;
        Ok(report)
    }
}

/// Lossless JSON importer for canonical `CaseIR`.
#[derive(Debug, Default, Clone, Copy)]
pub struct JsonCaseIrImporter;

impl DeckImporter for JsonCaseIrImporter {
    fn format(&self) -> DeckFormat {
        DeckFormat::CaseIrJson
    }

    fn import_str(
        &self,
        input: &str,
        options: &ImportOptions,
    ) -> Result<(CaseIR, ImportReport), DeckError> {
        let case: CaseIR = serde_json::from_str(input)?;
        case.validate()?;
        let mut report = ImportReport::new(DeckFormat::CaseIrJson, None);
        report.record(ReportItem::exact(
            "CASE_IR_JSON",
            Some(case.name.clone()),
            "Deserialized canonical CaseIR JSON",
        ));
        if options.check_mesh_quality {
            report.mesh_quality = inspect_mesh_quality(&case.mesh);
        }
        Ok((case, report))
    }
}

/// Lossless JSON exporter for canonical `CaseIR`.
#[derive(Debug, Default, Clone, Copy)]
pub struct JsonCaseIrExporter;

impl DeckExporter for JsonCaseIrExporter {
    fn format(&self) -> DeckFormat {
        DeckFormat::CaseIrJson
    }

    fn export_string(
        &self,
        case: &CaseIR,
        options: &ExportOptions,
    ) -> Result<(String, ExportReport), DeckError> {
        case.validate()?;
        let text = if options.pretty_json {
            serde_json::to_string_pretty(case)?
        } else {
            serde_json::to_string(case)?
        };
        let mut report = ExportReport::new(DeckFormat::CaseIrJson);
        report.record(ReportItem::exact(
            "CASE_IR_JSON",
            Some(case.name.clone()),
            "Serialized canonical CaseIR JSON",
        ));
        Ok((text, report))
    }
}


/// Neither BDF nor INP identifies the planar MITC8 implementation unambiguously.
pub(crate) fn check_quad8_export(case: &CaseIR) -> Result<(), DeckError> {
    if case.mesh.blocks.iter().any(|b| !b.quad8_formulation.is_default()) {
        return Err(DeckError::unsupported_physics_blocked(vec![
            crate::report::ReportItem::unsupported_physics(
                "MITC8", "Use CaseIR JSON to preserve the planar MITC8 interpolation",
            ),
        ]));
    }
    Ok(())
}
