//! Domain location tags, domain error codes, and external entity location helpers.

use kernel::data_plane::LocationTag;
use kernel::telemetry::DiagnosticError;
use serde::{Deserialize, Serialize};

pub const DOMAIN_ALGEBRA: &str = "kits.algebra";
pub const DOMAIN_CONTINUUM: &str = "kits.continuum";
pub const DOMAIN_VARIATIONAL: &str = "kits.variational";
pub const DOMAIN_FEM: &str = "kits.fem";

pub const LOC_NODE: &str = "Node";
pub const LOC_ELEMENT_CENTER: &str = "ElementCenter";
pub const LOC_ELEMENT_CORNER: &str = "ElementCorner";
pub const LOC_GAUSS_POINT: &str = "GaussPoint";
pub const LOC_GLOBAL: &str = "Global";

/// Standard CAE field carrier locations converted to open `kernel::data_plane::LocationTag`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LocationKind {
    Node,
    ElementCenter,
    ElementCorner,
    GaussPoint,
    Global,
}

impl LocationKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Node => LOC_NODE,
            Self::ElementCenter => LOC_ELEMENT_CENTER,
            Self::ElementCorner => LOC_ELEMENT_CORNER,
            Self::GaussPoint => LOC_GAUSS_POINT,
            Self::Global => LOC_GLOBAL,
        }
    }

    pub fn to_tag(&self) -> LocationTag {
        LocationTag::new(self.as_str())
    }
}

/// Domain-specific machine-readable error codes owned by `kits`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DomainErrorCode {
    NegativeJacobian,
    ReturnMappingDiverged,
    SingularConstraint,
    AmbiguousReactionDistribution,
    InvalidTopology,
    UnsupportedElement,
    UndoTokenMismatch,
    InvalidMaterialParams,
    NonFiniteValue,
}

impl DomainErrorCode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::NegativeJacobian => "NEGATIVE_JACOBIAN",
            Self::ReturnMappingDiverged => "RETURN_MAPPING_DIVERGED",
            Self::SingularConstraint => "SINGULAR_CONSTRAINT",
            Self::AmbiguousReactionDistribution => "AMBIGUOUS_REACTION_DISTRIBUTION",
            Self::InvalidTopology => "INVALID_TOPOLOGY",
            Self::UnsupportedElement => "UNSUPPORTED_ELEMENT",
            Self::UndoTokenMismatch => "UNDO_TOKEN_MISMATCH",
            Self::InvalidMaterialParams => "INVALID_MATERIAL_PARAMS",
            Self::NonFiniteValue => "NON_FINITE_VALUE",
        }
    }
}

/// External CAE entity locator attached to `DiagnosticError` context.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntityLocation {
    pub external_node_id: Option<i64>,
    pub external_elem_id: Option<i64>,
    pub dof: Option<String>,
    pub property_group: Option<u32>,
}

impl EntityLocation {
    pub fn attach_to(&self, mut err: DiagnosticError) -> DiagnosticError {
        if let Some(nid) = self.external_node_id {
            err = err.with_context_i64("external_node_id", nid);
        }
        if let Some(eid) = self.external_elem_id {
            err = err.with_context_i64("external_elem_id", eid);
        }
        if let Some(dof) = &self.dof {
            err = err.with_context_str("dof", dof);
        }
        if let Some(pg) = self.property_group {
            err = err.with_context_u64("property_group", u64::from(pg));
        }
        err
    }
}

/// Convenience helper for constructing domain-scoped diagnostics.
pub fn domain_error(
    domain: &str,
    code: DomainErrorCode,
    message: impl Into<String>,
) -> DiagnosticError {
    DiagnosticError::new(domain, code.as_str(), message)
}
