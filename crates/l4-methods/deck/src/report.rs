//! Bidirectional `ImportReport` and `ExportReport` structures classifying every
//! card/entity into `Exact | Equivalent | Approximate | Unsupported`, splitting
//! `Unsupported` into `UnsupportedPhysics` (Fail-Closed) and `IgnoredNonPhysical`.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::protocol::DeckFormat;

/// Semantic classification of unsupported cards/features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnsupportedKind {
    /// Affects stiffness, mass, loads, constraints, constitutive model, analysis
    /// history, or cannot be proven physics-neutral. Default Fail-Closed.
    UnsupportedPhysics,
    /// Verified pure display, output request, print control, or comment card
    /// (e.g., `TITLE`, `SUBTITLE`, `ECHO`, `PLOTEL`, `PARAM,POST`, `DISPLACEMENT=...`).
    /// Emits a warning only and passes cleanly.
    IgnoredNonPhysical,
}

/// Per-card / per-entity translation fidelity classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "level", content = "kind", rename_all = "snake_case")]
pub enum FidelityLevel {
    /// One-to-one lossless semantic mapping.
    Exact,
    /// Semantically equivalent representation under the target schema.
    Equivalent,
    /// Lossy or model-assuming mapping; `assumption` and `impact` MUST be documented.
    Approximate,
    /// Not supported; explicitly partitioned into physical vs non-physical.
    Unsupported(UnsupportedKind),
}

impl FidelityLevel {
    pub fn is_unsupported_physics(&self) -> bool {
        matches!(self, Self::Unsupported(UnsupportedKind::UnsupportedPhysics))
    }

    pub fn is_ignored_non_physical(&self) -> bool {
        matches!(self, Self::Unsupported(UnsupportedKind::IgnoredNonPhysical))
    }
}

/// Explicit user confirmation allowing a specific `UnsupportedPhysics` card/feature
/// to be downgraded with an audited rationale (never marks the result as lossless,
/// and never permits bypassing `ALTER`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LossyDowngradeConfirmation {
    /// Upper-case card or keyword name (e.g. `"CONM2"`, `"*PLASTIC"`), or `"*"` to confirm all non-ALTER items.
    pub card_or_feature: String,
    /// Mandatory human-readable engineering rationale for accepting the downgrade.
    pub rationale: String,
    /// Optional reviewer/operator identifier.
    pub confirmed_by: Option<String>,
}

impl LossyDowngradeConfirmation {
    pub fn new(card_or_feature: impl Into<String>, rationale: impl Into<String>) -> Self {
        Self {
            card_or_feature: card_or_feature.into(),
            rationale: rationale.into(),
            confirmed_by: None,
        }
    }

    pub fn with_confirmed_by(mut self, actor: impl Into<String>) -> Self {
        self.confirmed_by = Some(actor.into());
        self
    }

    /// Returns true if this confirmation covers the given card/feature name (case-insensitive).
    pub fn matches_card(&self, card_name: &str) -> bool {
        let pat = self.card_or_feature.trim();
        if pat == "*" {
            return true;
        }
        pat.eq_ignore_ascii_case(card_name.trim())
    }
}

/// Individual card/entity diagnostic entry inside `ImportReport` or `ExportReport`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportItem {
    pub source_file: Option<String>,
    pub line: Option<usize>,
    pub card_name: String,
    pub target_entity: Option<String>,
    pub fidelity: FidelityLevel,
    pub message: String,
    pub assumption: Option<String>,
    pub impact: Option<String>,
}

impl ReportItem {
    pub fn exact(
        card_name: impl Into<String>,
        target_entity: Option<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            source_file: None,
            line: None,
            card_name: card_name.into(),
            target_entity,
            fidelity: FidelityLevel::Exact,
            message: message.into(),
            assumption: None,
            impact: None,
        }
    }

    pub fn equivalent(
        card_name: impl Into<String>,
        target_entity: Option<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            source_file: None,
            line: None,
            card_name: card_name.into(),
            target_entity,
            fidelity: FidelityLevel::Equivalent,
            message: message.into(),
            assumption: None,
            impact: None,
        }
    }

    pub fn approximate(
        card_name: impl Into<String>,
        target_entity: Option<String>,
        message: impl Into<String>,
        assumption: impl Into<String>,
        impact: impl Into<String>,
    ) -> Self {
        Self {
            source_file: None,
            line: None,
            card_name: card_name.into(),
            target_entity,
            fidelity: FidelityLevel::Approximate,
            message: message.into(),
            assumption: Some(assumption.into()),
            impact: Some(impact.into()),
        }
    }

    pub fn unsupported_physics(
        card_name: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            source_file: None,
            line: None,
            card_name: card_name.into(),
            target_entity: None,
            fidelity: FidelityLevel::Unsupported(UnsupportedKind::UnsupportedPhysics),
            message: message.into(),
            assumption: None,
            impact: Some("Physics contribution omitted or altered; Fail-Closed by default.".to_string()),
        }
    }

    pub fn ignored_non_physical(
        card_name: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            source_file: None,
            line: None,
            card_name: card_name.into(),
            target_entity: None,
            fidelity: FidelityLevel::Unsupported(UnsupportedKind::IgnoredNonPhysical),
            message: message.into(),
            assumption: None,
            impact: None,
        }
    }

    pub fn with_source(mut self, file: Option<String>, line: Option<usize>) -> Self {
        self.source_file = file;
        self.line = line;
        self
    }
}

/// Mesh geometry and Jacobian quality summary computed during import/inspection.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeshQualitySummary {
    pub num_nodes: usize,
    pub num_elements: usize,
    pub elements_by_type: BTreeMap<String, usize>,
    pub min_jacobian: Option<f64>,
    pub max_jacobian: Option<f64>,
    /// Original external element IDs with strictly negative Jacobian determinant.
    pub negative_jacobian_elements: Vec<i64>,
    /// Original external element IDs with zero or near-zero degenerate Jacobian determinant.
    pub zero_or_degenerate_elements: Vec<i64>,
    pub bbox_min: Option<[f64; 3]>,
    pub bbox_max: Option<[f64; 3]>,
    pub valid: bool,
}

/// Structured audit report produced by `DeckImporter`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportReport {
    pub source_format: DeckFormat,
    pub source_path: Option<String>,
    /// True iff no `Approximate`, no `UnsupportedPhysics`, and no accepted lossy downgrades occurred.
    pub lossless: bool,
    /// True if unconfirmed `UnsupportedPhysics` items exist (blocks solving).
    pub blocked_by_unsupported_physics: bool,
    pub card_counts: BTreeMap<String, usize>,
    pub exact_count: usize,
    pub equivalent_count: usize,
    pub approximate_count: usize,
    pub unsupported_physics_count: usize,
    pub ignored_non_physical_count: usize,
    pub items: Vec<ReportItem>,
    pub accepted_downgrades: Vec<LossyDowngradeConfirmation>,
    pub mesh_quality: MeshQualitySummary,
    pub warnings: Vec<String>,
}

impl ImportReport {
    pub fn new(source_format: DeckFormat, source_path: Option<String>) -> Self {
        Self {
            source_format,
            source_path,
            lossless: true,
            blocked_by_unsupported_physics: false,
            card_counts: BTreeMap::new(),
            exact_count: 0,
            equivalent_count: 0,
            approximate_count: 0,
            unsupported_physics_count: 0,
            ignored_non_physical_count: 0,
            items: Vec::new(),
            accepted_downgrades: Vec::new(),
            mesh_quality: MeshQualitySummary::default(),
            warnings: Vec::new(),
        }
    }

    pub fn record(&mut self, item: ReportItem) {
        *self.card_counts.entry(item.card_name.clone()).or_insert(0) += 1;
        match item.fidelity {
            FidelityLevel::Exact => self.exact_count += 1,
            FidelityLevel::Equivalent => self.equivalent_count += 1,
            FidelityLevel::Approximate => {
                self.approximate_count += 1;
                self.lossless = false;
            }
            FidelityLevel::Unsupported(UnsupportedKind::UnsupportedPhysics) => {
                self.unsupported_physics_count += 1;
                self.lossless = false;
            }
            FidelityLevel::Unsupported(UnsupportedKind::IgnoredNonPhysical) => {
                self.ignored_non_physical_count += 1;
                self.warnings.push(format!(
                    "Ignored non-physical {}: {}",
                    item.card_name, item.message
                ));
            }
        }
        self.items.push(item);
    }

    pub fn unsupported_physics_items(&self) -> Vec<ReportItem> {
        self.items
            .iter()
            .filter(|i| i.fidelity.is_unsupported_physics())
            .cloned()
            .collect()
    }

    pub fn ignored_non_physical_items(&self) -> Vec<ReportItem> {
        self.items
            .iter()
            .filter(|i| i.fidelity.is_ignored_non_physical())
            .cloned()
            .collect()
    }

    /// Evaluates Fail-Closed policy against supplied downgrade confirmations.
    ///
    /// Returns any unconfirmed `UnsupportedPhysics` items. If all items are
    /// explicitly confirmed with non-empty rationales, records them in
    /// `accepted_downgrades` and sets `lossless = false`, `blocked_by_unsupported_physics = false`.
    pub fn evaluate_unsupported_physics(
        &mut self,
        confirmations: &[LossyDowngradeConfirmation],
    ) -> Vec<ReportItem> {
        let mut unconfirmed = Vec::new();
        let mut matched_confirmations: Vec<LossyDowngradeConfirmation> = Vec::new();

        for item in self
            .items
            .iter()
            .filter(|i| i.fidelity.is_unsupported_physics())
        {
            let found = confirmations
                .iter()
                .find(|c| !c.rationale.trim().is_empty() && c.matches_card(&item.card_name));
            if let Some(conf) = found {
                if !matched_confirmations
                    .iter()
                    .any(|m| m.card_or_feature.eq_ignore_ascii_case(&conf.card_or_feature))
                {
                    matched_confirmations.push(conf.clone());
                }
            } else {
                unconfirmed.push(item.clone());
            }
        }

        if !matched_confirmations.is_empty() {
            self.lossless = false;
            self.accepted_downgrades = matched_confirmations;
        }
        self.blocked_by_unsupported_physics = !unconfirmed.is_empty();
        unconfirmed
    }

    /// True if solving is permitted (no unconfirmed `UnsupportedPhysics` items).
    pub fn can_solve(&self) -> bool {
        !self.blocked_by_unsupported_physics
    }
}

impl fmt::Display for ImportReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "ImportReport [format={:?}, lossless={}, can_solve={}]",
            self.source_format,
            self.lossless,
            self.can_solve()
        )?;
        writeln!(
            f,
            "  Fidelity: Exact={}, Equivalent={}, Approximate={}, UnsupportedPhysics={}, IgnoredNonPhysical={}",
            self.exact_count,
            self.equivalent_count,
            self.approximate_count,
            self.unsupported_physics_count,
            self.ignored_non_physical_count
        )?;
        writeln!(
            f,
            "  Mesh: nodes={}, elements={}, valid={}, neg_jac={}, min_jac={:?}, max_jac={:?}",
            self.mesh_quality.num_nodes,
            self.mesh_quality.num_elements,
            self.mesh_quality.valid,
            self.mesh_quality.negative_jacobian_elements.len(),
            self.mesh_quality.min_jacobian,
            self.mesh_quality.max_jacobian
        )?;
        if !self.accepted_downgrades.is_empty() {
            writeln!(f, "  Accepted lossy downgrades:")?;
            for d in &self.accepted_downgrades {
                writeln!(f, "    - {}: {}", d.card_or_feature, d.rationale)?;
            }
        }
        Ok(())
    }
}

/// Structured audit report produced by `DeckExporter`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExportReport {
    pub target_format: DeckFormat,
    pub lossless: bool,
    pub entity_counts: BTreeMap<String, usize>,
    pub exact_count: usize,
    pub equivalent_count: usize,
    pub approximate_count: usize,
    pub unsupported_physics_count: usize,
    pub ignored_non_physical_count: usize,
    pub items: Vec<ReportItem>,
    pub warnings: Vec<String>,
}

impl ExportReport {
    pub fn new(target_format: DeckFormat) -> Self {
        Self {
            target_format,
            lossless: true,
            entity_counts: BTreeMap::new(),
            exact_count: 0,
            equivalent_count: 0,
            approximate_count: 0,
            unsupported_physics_count: 0,
            ignored_non_physical_count: 0,
            items: Vec::new(),
            warnings: Vec::new(),
        }
    }

    pub fn record(&mut self, item: ReportItem) {
        *self.entity_counts.entry(item.card_name.clone()).or_insert(0) += 1;
        match item.fidelity {
            FidelityLevel::Exact => self.exact_count += 1,
            FidelityLevel::Equivalent => self.equivalent_count += 1,
            FidelityLevel::Approximate => {
                self.approximate_count += 1;
                self.lossless = false;
                if let Some(assump) = &item.assumption {
                    self.warnings
                        .push(format!("Approximate {}: {}", item.card_name, assump));
                }
            }
            FidelityLevel::Unsupported(UnsupportedKind::UnsupportedPhysics) => {
                self.unsupported_physics_count += 1;
                self.lossless = false;
                self.warnings.push(format!(
                    "UnsupportedPhysics on export ({}): {}",
                    item.card_name, item.message
                ));
            }
            FidelityLevel::Unsupported(UnsupportedKind::IgnoredNonPhysical) => {
                self.ignored_non_physical_count += 1;
                self.warnings.push(format!(
                    "IgnoredNonPhysical on export ({}): {}",
                    item.card_name, item.message
                ));
            }
        }
        self.items.push(item);
    }
}

impl fmt::Display for ExportReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "ExportReport [target={:?}, lossless={}]",
            self.target_format, self.lossless
        )?;
        writeln!(
            f,
            "  Fidelity: Exact={}, Equivalent={}, Approximate={}, UnsupportedPhysics={}, IgnoredNonPhysical={}",
            self.exact_count,
            self.equivalent_count,
            self.approximate_count,
            self.unsupported_physics_count,
            self.ignored_non_physical_count
        )?;
        Ok(())
    }
}
