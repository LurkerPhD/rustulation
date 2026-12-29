//! Static plugin registry and three-stage capability negotiation protocol.
//!
//! Stage 1: Static structural premises (`Symmetry`, `ExpectedDefiniteness`, `NeedsPivoting`,
//! `PrecondRequirement`) — all allow `Unknown`, and no static algebraic rank field exists.
//! Stage 2: Pre-run compatibility validation checking actual dimensions, device, storage,
//! preconditioner, and backend capabilities; rejects conflicts with `CAPABILITY_MISMATCH`
//! and machine-readable compatible suggestions.
//! Stage 3: Runtime numerical diagnostics reported by backends during factorization or iteration.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::data_plane::{DeviceKind, MatrixStorage};
use crate::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult, Suggestion};

/// Current kernel plugin ABI/protocol version.
pub const KERNEL_PROTOCOL_VERSION: ProtocolVersion = ProtocolVersion { major: 1, minor: 0 };

/// Semantic protocol version checked during plugin registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ProtocolVersion {
    pub major: u32,
    pub minor: u32,
}

impl ProtocolVersion {
    pub fn is_compatible_with(&self, host: ProtocolVersion) -> bool {
        self.major == host.major && self.minor <= host.minor
    }
}

/// Thread-safety level declared by a plugin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ThreadSafety {
    SingleThread,
    SendOnly,
    SendSync,
    DeterministicSingleThread,
}

/// Lifetime scope of plugin state. Mutable session state must never be shared across branches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PluginLifecycle {
    Process,
    Session,
    Invocation,
}

/// Communication side-effect classification used by DAG scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum CommSideEffect {
    #[default]
    None,
    PointToPoint,
    Collective,
}

/// Stage 1 static structural symmetry premise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum Symmetry {
    #[default]
    Unknown,
    Unsymmetric,
    Symmetric,
}

/// Stage 1 static expected definiteness premise (expresses algorithmic premise only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ExpectedDefiniteness {
    #[default]
    Unknown,
    PositiveDefinite,
    PositiveSemiDefinite,
    Indefinite,
}

/// Stage 1 static pivoting premise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum NeedsPivoting {
    #[default]
    Unknown,
    No,
    Partial,
    SymmetricBlock2x2,
}

/// Stage 1 preconditioner requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum PrecondRequirement {
    #[default]
    Unknown,
    None,
    Any,
    SymmetricPositiveDefinite,
}

/// Structural description of an algebraic system entering Stage 2 pre-run validation.
///
/// Intentionally carries NO static rank field; numerical singularity is diagnosed at runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemProperties {
    pub symmetry: Symmetry,
    pub expected_definiteness: ExpectedDefiniteness,
    pub needs_pivoting: NeedsPivoting,
    pub precond_requirement: PrecondRequirement,
    pub storage: MatrixStorage,
    pub device: DeviceKind,
    pub dim: Option<(usize, usize)>,
    pub is_saddle_point: bool,
}

impl Default for SystemProperties {
    fn default() -> Self {
        Self {
            symmetry: Symmetry::Unknown,
            expected_definiteness: ExpectedDefiniteness::Unknown,
            needs_pivoting: NeedsPivoting::Unknown,
            precond_requirement: PrecondRequirement::Unknown,
            storage: MatrixStorage::General,
            device: DeviceKind::Cpu,
            dim: None,
            is_saddle_point: false,
        }
    }
}

/// Capability profile declared by a linear solver plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SolverCapability {
    pub supported_symmetries: Vec<Symmetry>,
    pub supported_definiteness: Vec<ExpectedDefiniteness>,
    pub supports_partial_pivoting: bool,
    /// Only backends explicitly verified to support 2x2 block pivoting may set this `true`.
    pub supports_block_2x2_pivoting: bool,
    pub required_precond: PrecondRequirement,
    pub supported_storages: Vec<MatrixStorage>,
    pub supported_devices: Vec<DeviceKind>,
    pub is_iterative: bool,
}

/// Capability profile declared by a preconditioner plugin.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrecondCapability {
    /// Must be explicitly verified `true` to satisfy `PrecondRequirement::SymmetricPositiveDefinite`.
    pub guaranteed_spd: bool,
    pub supported_devices: Vec<DeviceKind>,
    pub supported_storages: Vec<MatrixStorage>,
}

/// Complete static descriptor registered for every plugin at startup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginDescriptor {
    pub id: String,
    pub slot: String,
    pub version: String,
    pub protocol_version: ProtocolVersion,
    pub param_schema: Value,
    pub provides: Vec<String>,
    pub requires: Vec<String>,
    pub description: String,
    pub deterministic: bool,
    pub read_slots: BTreeSet<String>,
    pub write_slots: BTreeSet<String>,
    pub comm_side_effects: CommSideEffect,
    pub thread_safety: ThreadSafety,
    pub lifecycle: PluginLifecycle,
    pub solver_capability: Option<SolverCapability>,
    pub precond_capability: Option<PrecondCapability>,
}

impl PluginDescriptor {
    /// Creates a descriptor with sensible defaults and an empty JSON object parameter schema.
    pub fn new(
        id: impl Into<String>,
        slot: impl Into<String>,
        version: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        let slot_s = slot.into();
        Self {
            id: id.into(),
            slot: slot_s.clone(),
            version: version.into(),
            protocol_version: KERNEL_PROTOCOL_VERSION,
            param_schema: Value::Object(serde_json::Map::new()),
            provides: vec![slot_s],
            requires: Vec::new(),
            description: description.into(),
            deterministic: true,
            read_slots: BTreeSet::new(),
            write_slots: BTreeSet::new(),
            comm_side_effects: CommSideEffect::None,
            thread_safety: ThreadSafety::SendSync,
            lifecycle: PluginLifecycle::Invocation,
            solver_capability: None,
            precond_capability: None,
        }
    }
}

/// Result of Stage 2 pre-run validation when a combination is accepted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompatibilityDecision {
    pub solver_id: String,
    pub precond_id: Option<String>,
    pub uses_identity_precond: bool,
}

/// Stage 3 runtime numerical diagnostic emitted during factorization or iteration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RuntimeNumericalDiagnostic {
    /// Zero pivot encountered; note that a zero pivot alone does not prove matrix singularity.
    ZeroPivot {
        backend: String,
        pivot_index: usize,
        value: f64,
        entity_context: BTreeMap<String, Value>,
    },
    NotPositiveDefinite {
        backend: String,
        index: usize,
        value: f64,
        entity_context: BTreeMap<String, Value>,
    },
    SingularFactorSuspected {
        backend: String,
        index: usize,
        details: String,
        entity_context: BTreeMap<String, Value>,
    },
    IterativeBreakdown {
        backend: String,
        iteration: usize,
        residual: f64,
        entity_context: BTreeMap<String, Value>,
    },
    IterativeStagnation {
        backend: String,
        iteration: usize,
        residual: f64,
        entity_context: BTreeMap<String, Value>,
    },
}

impl RuntimeNumericalDiagnostic {
    pub fn into_diagnostic_error(&self) -> DiagnosticError {
        let (msg, backend, ctx) = match self {
            Self::ZeroPivot {
                backend,
                pivot_index,
                value,
                entity_context,
            } => (
                format!(
                    "Zero pivot ({}) at index {} in backend '{}' (zero pivot alone does not prove original matrix singularity)",
                    value, pivot_index, backend
                ),
                backend.clone(),
                entity_context.clone(),
            ),
            Self::NotPositiveDefinite {
                backend,
                index,
                value,
                entity_context,
            } => (
                format!(
                    "Matrix failed positive-definiteness check ({}) at index {} in backend '{}'",
                    value, index, backend
                ),
                backend.clone(),
                entity_context.clone(),
            ),
            Self::SingularFactorSuspected {
                backend,
                index,
                details,
                entity_context,
            } => (
                format!(
                    "Suspected singular factor at index {} in backend '{}': {}",
                    index, backend, details
                ),
                backend.clone(),
                entity_context.clone(),
            ),
            Self::IterativeBreakdown {
                backend,
                iteration,
                residual,
                entity_context,
            } => (
                format!(
                    "Iterative solver '{}' broke down at iteration {} (residual = {})",
                    backend, iteration, residual
                ),
                backend.clone(),
                entity_context.clone(),
            ),
            Self::IterativeStagnation {
                backend,
                iteration,
                residual,
                entity_context,
            } => (
                format!(
                    "Iterative solver '{}' stagnated at iteration {} (residual = {})",
                    backend, iteration, residual
                ),
                backend.clone(),
                entity_context.clone(),
            ),
        };
        let mut err = DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::NUMERICAL_FAILURE, msg)
            .with_context_str("backend", backend);
        for (k, v) in ctx {
            err = err.with_context(k, v);
        }
        err
    }
}

/// Startup static registry holding all linked plugin descriptors.
#[derive(Debug)]
pub struct PluginRegistry {
    host_protocol: ProtocolVersion,
    plugins: BTreeMap<String, PluginDescriptor>,
}

impl Default for PluginRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl PluginRegistry {
    pub fn new() -> Self {
        Self {
            host_protocol: KERNEL_PROTOCOL_VERSION,
            plugins: BTreeMap::new(),
        }
    }

    pub fn with_protocol_version(protocol_version: ProtocolVersion) -> Self {
        Self {
            host_protocol: protocol_version,
            plugins: BTreeMap::new(),
        }
    }

    pub fn protocol_version(&self) -> ProtocolVersion {
        self.host_protocol
    }

    /// Registers a plugin descriptor after enforcing protocol version and duplicate-ID checks.
    pub fn register(&mut self, descriptor: PluginDescriptor) -> KernelResult<()> {
        if descriptor.id.trim().is_empty() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "Plugin id must not be empty",
            ));
        }
        if !descriptor
            .protocol_version
            .is_compatible_with(self.host_protocol)
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::PROTOCOL_VERSION_MISMATCH,
                format!(
                    "Plugin '{}' targets protocol {}.{}, incompatible with host {}.{}",
                    descriptor.id,
                    descriptor.protocol_version.major,
                    descriptor.protocol_version.minor,
                    self.host_protocol.major,
                    self.host_protocol.minor
                ),
            )
            .with_context_str("plugin_id", descriptor.id));
        }
        if self.plugins.contains_key(&descriptor.id) {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::DUPLICATE_PLUGIN,
                format!("Duplicate plugin id '{}'", descriptor.id),
            )
            .with_context_str("plugin_id", descriptor.id));
        }
        self.plugins.insert(descriptor.id.clone(), descriptor);
        Ok(())
    }

    pub fn get(&self, id: &str) -> Option<&PluginDescriptor> {
        self.plugins.get(id)
    }

    pub fn by_slot(&self, slot: &str) -> Vec<&PluginDescriptor> {
        self.plugins
            .values()
            .filter(|d| d.slot == slot)
            .collect()
    }

    pub fn list(&self) -> Vec<&PluginDescriptor> {
        self.plugins.values().collect()
    }

    /// Stage 2 pre-run compatibility validation.
    ///
    /// Rejects known conflicts and unknown properties where a guarantee is required, returning
    /// `CAPABILITY_MISMATCH` together with machine-readable suggestions for compatible plugins
    /// or explicit transform passes (such as `ExpandSymmetryPass`).
    pub fn validate_solver_compatibility(
        &self,
        system: &SystemProperties,
        solver_id: &str,
        precond_id: Option<&str>,
    ) -> KernelResult<CompatibilityDecision> {
        let solver_desc = self.plugins.get(solver_id).ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::PLUGIN_NOT_FOUND,
                format!("Solver plugin '{}' is not registered", solver_id),
            )
            .with_context_str("solver_id", solver_id)
        })?;
        let solver_cap = solver_desc.solver_capability.as_ref().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("Plugin '{}' does not declare solver_capability", solver_id),
            )
        })?;

        let precond_cap = match precond_id {
            Some(pid) => {
                let pdesc = self.plugins.get(pid).ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::PLUGIN_NOT_FOUND,
                        format!("Preconditioner plugin '{}' is not registered", pid),
                    )
                    .with_context_str("precond_id", pid)
                })?;
                let pcap = pdesc.precond_capability.as_ref().ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Plugin '{}' does not declare precond_capability", pid),
                    )
                })?;
                Some((pid, pcap))
            }
            None => None,
        };

        let reasons = check_pair_reasons(system, solver_cap, precond_cap.map(|(_, c)| c));
        if reasons.is_empty() {
            let needs_spd_precond = solver_cap.required_precond
                == PrecondRequirement::SymmetricPositiveDefinite
                || (solver_cap.is_iterative
                    && system.precond_requirement == PrecondRequirement::SymmetricPositiveDefinite);
            return Ok(CompatibilityDecision {
                solver_id: solver_id.to_string(),
                precond_id: precond_id.map(str::to_string),
                uses_identity_precond: precond_id.is_none() && needs_spd_precond,
            });
        }

        let suggestions = self.build_suggestions(system, solver_id, solver_cap, precond_id);
        let mut err = DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::CAPABILITY_MISMATCH,
            format!(
                "Solver '{}'{} is incompatible with system: {}",
                solver_id,
                precond_id
                    .map(|p| format!(" + preconditioner '{}'", p))
                    .unwrap_or_default(),
                reasons.join("; ")
            ),
        )
        .with_context_str("solver_id", solver_id)
        .with_context("reasons", serde_json::json!(reasons))
        .with_suggestions(suggestions);
        if let Some(pid) = precond_id {
            err = err.with_context_str("precond_id", pid);
        }
        Err(err)
    }

    fn build_suggestions(
        &self,
        system: &SystemProperties,
        requested_solver_id: &str,
        requested_solver_cap: &SolverCapability,
        requested_precond_id: Option<&str>,
    ) -> Vec<Suggestion> {
        let mut out = Vec::new();

        // Check if expanding symmetric half-storage to General unlocks the requested solver.
        if system.storage != MatrixStorage::General
            && !requested_solver_cap.supported_storages.contains(&system.storage)
            && requested_solver_cap
                .supported_storages
                .contains(&MatrixStorage::General)
        {
            let mut expanded = system.clone();
            expanded.storage = MatrixStorage::General;
            let precond_cap = requested_precond_id
                .and_then(|pid| self.plugins.get(pid))
                .and_then(|d| d.precond_capability.as_ref());
            if check_pair_reasons(&expanded, requested_solver_cap, precond_cap).is_empty() {
                out.push(
                    Suggestion::new(
                        "insert_pass",
                        format!(
                            "Insert ExpandSymmetryPass to convert {:?} storage to General for '{}'",
                            system.storage, requested_solver_id
                        ),
                    )
                    .with_plugin("pass.expand_symmetry"),
                );
            }
        }

        // If SPD preconditioner requirement failed on the requested solver/system, suggest identity or SPD preconditioners.
        let needs_spd_precond = requested_solver_cap.required_precond
            == PrecondRequirement::SymmetricPositiveDefinite
            || (requested_solver_cap.is_iterative
                && system.precond_requirement == PrecondRequirement::SymmetricPositiveDefinite);
        if needs_spd_precond {
            if requested_precond_id.is_some()
                && check_pair_reasons(system, requested_solver_cap, None).is_empty()
            {
                out.push(
                    Suggestion::new(
                        "use_identity_preconditioner",
                        format!(
                            "Use identity preconditioner (None) with '{}'",
                            requested_solver_id
                        ),
                    )
                    .with_slot("preconditioner"),
                );
            }
            for desc in self.plugins.values() {
                if let Some(pcap) = &desc.precond_capability {
                    if pcap.guaranteed_spd
                        && check_pair_reasons(system, requested_solver_cap, Some(pcap)).is_empty()
                    {
                        out.push(
                            Suggestion::new(
                                "use_preconditioner",
                                format!("Use SPD preconditioner '{}'", desc.id),
                            )
                            .with_slot(&desc.slot)
                            .with_plugin(&desc.id),
                        );
                    }
                }
            }
        }

        // Suggest all registered compatible solvers (directly or with ExpandSymmetryPass).
        let mut compatible_solvers: Vec<(&PluginDescriptor, bool)> = Vec::new();
        for desc in self.plugins.values() {
            if desc.id == requested_solver_id {
                continue;
            }
            let Some(cap) = &desc.solver_capability else {
                continue;
            };
            if check_pair_reasons(system, cap, None).is_empty() {
                compatible_solvers.push((desc, false));
            } else if system.storage != MatrixStorage::General
                && cap.supported_storages.contains(&MatrixStorage::General)
            {
                let mut expanded = system.clone();
                expanded.storage = MatrixStorage::General;
                if check_pair_reasons(&expanded, cap, None).is_empty() {
                    compatible_solvers.push((desc, true));
                }
            }
        }

        // Prioritize solver.faer_lu for saddle-point / symmetric indefinite systems.
        compatible_solvers.sort_by_key(|(desc, needs_expand)| {
            let priority = if (system.is_saddle_point
                || system.expected_definiteness == ExpectedDefiniteness::Indefinite)
                && desc.id == "solver.faer_lu"
            {
                0
            } else if !*needs_expand {
                1
            } else {
                2
            };
            (priority, desc.id.clone())
        });

        for (desc, needs_expand) in compatible_solvers {
            let msg = if needs_expand {
                format!(
                    "Switch to compatible solver '{}' (after ExpandSymmetryPass to General)",
                    desc.id
                )
            } else {
                format!("Switch to compatible solver '{}'", desc.id)
            };
            let mut sugg = Suggestion::new("use_plugin", msg)
                .with_slot(&desc.slot)
                .with_plugin(&desc.id);
            if needs_expand {
                sugg = sugg.with_params(serde_json::json!({ "requires_pass": "pass.expand_symmetry" }));
            }
            out.push(sugg);
        }

        out
    }
}

fn check_pair_reasons(
    system: &SystemProperties,
    solver: &SolverCapability,
    precond: Option<&PrecondCapability>,
) -> Vec<String> {
    let mut reasons = Vec::new();

    if let Some((nrows, ncols)) = system.dim {
        if nrows == 0 || ncols == 0 {
            reasons.push(format!("system dimension {}x{} must be non-zero", nrows, ncols));
        }
        if nrows != ncols {
            reasons.push(format!("linear solver requires square matrix, got {}x{}", nrows, ncols));
        }
    }

    if !solver.supported_devices.contains(&system.device) {
        reasons.push(format!(
            "device {:?} is not supported by solver (supported: {:?})",
            system.device, solver.supported_devices
        ));
    }

    if !solver.supported_storages.contains(&system.storage) {
        reasons.push(format!(
            "storage {:?} is not accepted directly by solver (supported: {:?}); explicit ExpandSymmetryPass required if expanding half-triangle storage",
            system.storage, solver.supported_storages
        ));
    }

    // Symmetry check: Unknown cannot act as a verified guarantee of Symmetry::Symmetric.
    let requires_verified_symmetry = solver.supported_symmetries.len() == 1
        && solver.supported_symmetries[0] == Symmetry::Symmetric;
    if requires_verified_symmetry {
        if system.symmetry != Symmetry::Symmetric {
            reasons.push(format!(
                "solver requires verified Symmetric operator, got {:?}",
                system.symmetry
            ));
        }
    } else if !solver.supported_symmetries.contains(&system.symmetry)
        && !(system.symmetry == Symmetry::Unknown
            && solver.supported_symmetries.contains(&Symmetry::Unsymmetric))
    {
        reasons.push(format!(
            "symmetry {:?} is not supported by solver",
            system.symmetry
        ));
    }

    // Definiteness & saddle-point checks: Unknown cannot act as a verified PD guarantee.
    let effective_def = if system.is_saddle_point {
        ExpectedDefiniteness::Indefinite
    } else {
        system.expected_definiteness
    };

    if !solver.supported_definiteness.contains(&effective_def) {
        reasons.push(format!(
            "expected definiteness {:?} (saddle_point={}) is not supported by solver (supported: {:?})",
            effective_def, system.is_saddle_point, solver.supported_definiteness
        ));
    }

    // Direct solver pivoting requirements for indefinite / saddle-point systems.
    if !solver.is_iterative {
        let is_sym_indefinite = (system.is_saddle_point
            || effective_def == ExpectedDefiniteness::Indefinite)
            && system.symmetry == Symmetry::Symmetric;
        if is_sym_indefinite
            && !solver.supports_partial_pivoting
            && !solver.supports_block_2x2_pivoting
        {
            reasons.push(
                "symmetric indefinite / saddle-point direct factorization requires partial pivoting (e.g. solver.faer_lu) or explicitly verified 2x2 block pivoting"
                    .to_string(),
            );
        }
        match system.needs_pivoting {
            NeedsPivoting::Partial => {
                if !solver.supports_partial_pivoting && !solver.supports_block_2x2_pivoting {
                    reasons.push("system requires partial pivoting".to_string());
                }
            }
            NeedsPivoting::SymmetricBlock2x2 => {
                if !solver.supports_block_2x2_pivoting && !solver.supports_partial_pivoting {
                    reasons.push(
                        "system requires 2x2 block pivoting or partial pivoting".to_string(),
                    );
                }
            }
            NeedsPivoting::No | NeedsPivoting::Unknown => {}
        }
    }

    // Preconditioner compatibility checks enforcing BOTH solver.required_precond AND
    // system.precond_requirement. Unknown cannot act as a verified compatibility guarantee.
    match solver.required_precond {
        PrecondRequirement::SymmetricPositiveDefinite => {
            if let Some(pcap) = precond {
                if !pcap.guaranteed_spd {
                    reasons.push(
                        "solver requires an SPD preconditioner (or None for identity), but supplied preconditioner is not guaranteed SPD"
                            .to_string(),
                    );
                }
            }
        }
        PrecondRequirement::None => {
            if precond.is_some() {
                reasons.push("direct solver does not accept a preconditioner".to_string());
            }
        }
        PrecondRequirement::Any => {}
        PrecondRequirement::Unknown => {
            if precond.is_some() {
                reasons.push(
                    "solver declares PrecondRequirement::Unknown; unknown preconditioner contract cannot verify supplied preconditioner"
                        .to_string(),
                );
            }
        }
    }

    match system.precond_requirement {
        PrecondRequirement::SymmetricPositiveDefinite => {
            if let Some(pcap) = precond {
                if !pcap.guaranteed_spd {
                    reasons.push(
                        "system requires an SPD preconditioner (or None for identity), but supplied preconditioner is not guaranteed SPD"
                            .to_string(),
                    );
                }
            }
        }
        PrecondRequirement::None => {
            if precond.is_some() {
                reasons.push(
                    "system declares PrecondRequirement::None; no preconditioner is allowed"
                        .to_string(),
                );
            }
        }
        PrecondRequirement::Any | PrecondRequirement::Unknown => {}
    }

    if let Some(pcap) = precond {
        if !pcap.supported_devices.contains(&system.device) {
            reasons.push(format!(
                "preconditioner does not support device {:?}",
                system.device
            ));
        }
        if !pcap.supported_storages.contains(&system.storage) {
            reasons.push(format!(
                "preconditioner does not support storage {:?}",
                system.storage
            ));
        }
    }

    reasons
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_solver_desc(id: &str, cap: SolverCapability) -> PluginDescriptor {
        PluginDescriptor {
            id: id.to_string(),
            slot: "linear_solver".to_string(),
            version: "0.1.0".to_string(),
            protocol_version: KERNEL_PROTOCOL_VERSION,
            param_schema: serde_json::json!({}),
            provides: vec!["linear_solver".to_string()],
            requires: vec![],
            description: format!("test solver {id}"),
            deterministic: true,
            read_slots: BTreeSet::new(),
            write_slots: BTreeSet::new(),
            comm_side_effects: CommSideEffect::None,
            thread_safety: ThreadSafety::SendSync,
            lifecycle: PluginLifecycle::Invocation,
            solver_capability: Some(cap),
            precond_capability: None,
        }
    }

    fn make_precond_desc(id: &str, guaranteed_spd: bool) -> PluginDescriptor {
        PluginDescriptor {
            id: id.to_string(),
            slot: "preconditioner".to_string(),
            version: "0.1.0".to_string(),
            protocol_version: KERNEL_PROTOCOL_VERSION,
            param_schema: serde_json::json!({}),
            provides: vec!["preconditioner".to_string()],
            requires: vec![],
            description: format!("test precond {id}"),
            deterministic: true,
            read_slots: BTreeSet::new(),
            write_slots: BTreeSet::new(),
            comm_side_effects: CommSideEffect::None,
            thread_safety: ThreadSafety::SendSync,
            lifecycle: PluginLifecycle::Invocation,
            solver_capability: None,
            precond_capability: Some(PrecondCapability {
                guaranteed_spd,
                supported_devices: vec![DeviceKind::Cpu],
                supported_storages: vec![
                    MatrixStorage::General,
                    MatrixStorage::SymmetricUpper,
                    MatrixStorage::SymmetricLower,
                ],
            }),
        }
    }

    fn sample_registry() -> PluginRegistry {
        let mut reg = PluginRegistry::new();
        reg.register(make_solver_desc(
            "solver.faer_llt",
            SolverCapability {
                supported_symmetries: vec![Symmetry::Symmetric],
                supported_definiteness: vec![ExpectedDefiniteness::PositiveDefinite],
                supports_partial_pivoting: false,
                supports_block_2x2_pivoting: false,
                required_precond: PrecondRequirement::None,
                supported_storages: vec![
                    MatrixStorage::SymmetricUpper,
                    MatrixStorage::SymmetricLower,
                    MatrixStorage::General,
                ],
                supported_devices: vec![DeviceKind::Cpu],
                is_iterative: false,
            },
        ))
        .unwrap();
        reg.register(make_solver_desc(
            "solver.faer_lu",
            SolverCapability {
                supported_symmetries: vec![Symmetry::Unsymmetric, Symmetry::Symmetric],
                supported_definiteness: vec![
                    ExpectedDefiniteness::PositiveDefinite,
                    ExpectedDefiniteness::PositiveSemiDefinite,
                    ExpectedDefiniteness::Indefinite,
                    ExpectedDefiniteness::Unknown,
                ],
                supports_partial_pivoting: true,
                supports_block_2x2_pivoting: false,
                required_precond: PrecondRequirement::None,
                supported_storages: vec![MatrixStorage::General],
                supported_devices: vec![DeviceKind::Cpu],
                is_iterative: false,
            },
        ))
        .unwrap();
        reg.register(make_solver_desc(
            "solver.pcg",
            SolverCapability {
                supported_symmetries: vec![Symmetry::Symmetric],
                supported_definiteness: vec![ExpectedDefiniteness::PositiveDefinite],
                supports_partial_pivoting: false,
                supports_block_2x2_pivoting: false,
                required_precond: PrecondRequirement::SymmetricPositiveDefinite,
                supported_storages: vec![
                    MatrixStorage::SymmetricUpper,
                    MatrixStorage::SymmetricLower,
                    MatrixStorage::General,
                ],
                supported_devices: vec![DeviceKind::Cpu],
                is_iterative: true,
            },
        ))
        .unwrap();
        reg.register(make_solver_desc(
            "solver.minres",
            SolverCapability {
                supported_symmetries: vec![Symmetry::Symmetric],
                supported_definiteness: vec![
                    ExpectedDefiniteness::PositiveDefinite,
                    ExpectedDefiniteness::PositiveSemiDefinite,
                    ExpectedDefiniteness::Indefinite,
                ],
                supports_partial_pivoting: false,
                supports_block_2x2_pivoting: false,
                required_precond: PrecondRequirement::SymmetricPositiveDefinite,
                supported_storages: vec![
                    MatrixStorage::SymmetricUpper,
                    MatrixStorage::SymmetricLower,
                    MatrixStorage::General,
                ],
                supported_devices: vec![DeviceKind::Cpu],
                is_iterative: true,
            },
        ))
        .unwrap();
        reg.register(make_precond_desc("precond.jacobi_spd", true)).unwrap();
        reg.register(make_precond_desc("precond.ilu0_non_spd", false)).unwrap();
        reg
    }

    #[test]
    fn duplicate_and_protocol_version_checks() {
        let mut reg = sample_registry();
        let dup = reg.get("solver.faer_llt").unwrap().clone();
        assert_eq!(
            reg.register(dup).unwrap_err().code.as_str(),
            ErrorCode::DUPLICATE_PLUGIN
        );

        let mut bad_proto = reg.get("solver.faer_llt").unwrap().clone();
        bad_proto.id = "solver.future".to_string();
        bad_proto.protocol_version = ProtocolVersion { major: 2, minor: 0 };
        assert_eq!(
            reg.register(bad_proto).unwrap_err().code.as_str(),
            ErrorCode::PROTOCOL_VERSION_MISMATCH
        );
    }

    #[test]
    fn saddle_point_rejects_llt_and_pcg_and_suggests_faer_lu() {
        let reg = sample_registry();
        let saddle = SystemProperties {
            symmetry: Symmetry::Symmetric,
            expected_definiteness: ExpectedDefiniteness::Indefinite,
            needs_pivoting: NeedsPivoting::Partial,
            precond_requirement: PrecondRequirement::SymmetricPositiveDefinite,
            storage: MatrixStorage::General,
            device: DeviceKind::Cpu,
            dim: Some((10, 10)),
            is_saddle_point: true,
        };

        let err_llt = reg
            .validate_solver_compatibility(&saddle, "solver.faer_llt", None)
            .unwrap_err();
        assert_eq!(err_llt.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
        assert_eq!(
            err_llt.suggestions[0].plugin_id.as_deref(),
            Some("solver.faer_lu")
        );

        let err_pcg = reg
            .validate_solver_compatibility(&saddle, "solver.pcg", Some("precond.jacobi_spd"))
            .unwrap_err();
        assert_eq!(err_pcg.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);

        assert!(reg
            .validate_solver_compatibility(&saddle, "solver.faer_lu", None)
            .is_ok());
    }

    #[test]
    fn unknown_properties_never_act_as_verified_guarantees() {
        let reg = sample_registry();
        let unknown_sys = SystemProperties {
            symmetry: Symmetry::Unknown,
            expected_definiteness: ExpectedDefiniteness::Unknown,
            storage: MatrixStorage::General,
            dim: Some((5, 5)),
            ..Default::default()
        };
        assert_eq!(
            reg.validate_solver_compatibility(&unknown_sys, "solver.faer_llt", None)
                .unwrap_err()
                .code
                .as_str(),
            ErrorCode::CAPABILITY_MISMATCH
        );
        // faer_lu accepts unknown symmetry/definiteness on General storage.
        assert!(reg
            .validate_solver_compatibility(&unknown_sys, "solver.faer_lu", None)
            .is_ok());
    }

    #[test]
    fn minres_requires_spd_or_identity_preconditioner() {
        let reg = sample_registry();
        let sym_indef = SystemProperties {
            symmetry: Symmetry::Symmetric,
            expected_definiteness: ExpectedDefiniteness::Indefinite,
            storage: MatrixStorage::SymmetricUpper,
            dim: Some((8, 8)),
            is_saddle_point: true,
            ..Default::default()
        };
        // Identity (None) is allowed.
        let ok_id = reg
            .validate_solver_compatibility(&sym_indef, "solver.minres", None)
            .unwrap();
        assert!(ok_id.uses_identity_precond);

        // Verified SPD preconditioner is allowed.
        assert!(reg
            .validate_solver_compatibility(&sym_indef, "solver.minres", Some("precond.jacobi_spd"))
            .is_ok());

        // Non-SPD preconditioner is rejected with suggestions.
        let err = reg
            .validate_solver_compatibility(
                &sym_indef,
                "solver.minres",
                Some("precond.ilu0_non_spd"),
            )
            .unwrap_err();
        assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
        assert!(err
            .suggestions
            .iter()
            .any(|s| s.plugin_id.as_deref() == Some("precond.jacobi_spd")));
    }

    #[test]
    fn symmetric_half_storage_into_general_solver_suggests_expand_pass() {
        let reg = sample_registry();
        let sym_upper = SystemProperties {
            symmetry: Symmetry::Symmetric,
            expected_definiteness: ExpectedDefiniteness::Indefinite,
            storage: MatrixStorage::SymmetricUpper,
            dim: Some((6, 6)),
            is_saddle_point: true,
            ..Default::default()
        };
        let err = reg
            .validate_solver_compatibility(&sym_upper, "solver.faer_lu", None)
            .unwrap_err();
        assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
        assert!(err
            .suggestions
            .iter()
            .any(|s| s.action == "insert_pass" && s.plugin_id.as_deref() == Some("pass.expand_symmetry")));
    }

    #[test]
    fn symmetric_indefinite_direct_solver_requires_verified_2x2_or_partial_pivoting() {
        let mut reg = sample_registry();
        reg.register(make_solver_desc(
            "solver.naive_ldlt",
            SolverCapability {
                supported_symmetries: vec![Symmetry::Symmetric],
                supported_definiteness: vec![
                    ExpectedDefiniteness::PositiveDefinite,
                    ExpectedDefiniteness::Indefinite,
                ],
                supports_partial_pivoting: false,
                supports_block_2x2_pivoting: false,
                required_precond: PrecondRequirement::None,
                supported_storages: vec![MatrixStorage::General, MatrixStorage::SymmetricUpper],
                supported_devices: vec![DeviceKind::Cpu],
                is_iterative: false,
            },
        ))
        .unwrap();

        let sym_indef = SystemProperties {
            symmetry: Symmetry::Symmetric,
            expected_definiteness: ExpectedDefiniteness::Indefinite,
            storage: MatrixStorage::General,
            dim: Some((6, 6)),
            is_saddle_point: true,
            ..Default::default()
        };
        assert_eq!(
            reg.validate_solver_compatibility(&sym_indef, "solver.naive_ldlt", None)
                .unwrap_err()
                .code
                .as_str(),
            ErrorCode::CAPABILITY_MISMATCH
        );

        // MINRES rejects unsymmetric operators.
        let unsym = SystemProperties {
            symmetry: Symmetry::Unsymmetric,
            expected_definiteness: ExpectedDefiniteness::Indefinite,
            storage: MatrixStorage::General,
            dim: Some((6, 6)),
            ..Default::default()
        };
        assert_eq!(
            reg.validate_solver_compatibility(&unsym, "solver.minres", None)
                .unwrap_err()
                .code
                .as_str(),
            ErrorCode::CAPABILITY_MISMATCH
        );
    }

    #[test]
    fn system_precond_requirement_and_unknown_solver_precond_enforced() {
        let mut reg = sample_registry();
        reg.register(make_solver_desc(
            "solver.gmres_any",
            SolverCapability {
                supported_symmetries: vec![Symmetry::Unsymmetric, Symmetry::Symmetric],
                supported_definiteness: vec![
                    ExpectedDefiniteness::PositiveDefinite,
                    ExpectedDefiniteness::Indefinite,
                    ExpectedDefiniteness::Unknown,
                ],
                supports_partial_pivoting: false,
                supports_block_2x2_pivoting: false,
                required_precond: PrecondRequirement::Any,
                supported_storages: vec![MatrixStorage::General],
                supported_devices: vec![DeviceKind::Cpu],
                is_iterative: true,
            },
        ))
        .unwrap();
        reg.register(make_solver_desc(
            "solver.iter_unknown_pc",
            SolverCapability {
                supported_symmetries: vec![Symmetry::Symmetric],
                supported_definiteness: vec![ExpectedDefiniteness::PositiveDefinite],
                supports_partial_pivoting: false,
                supports_block_2x2_pivoting: false,
                required_precond: PrecondRequirement::Unknown,
                supported_storages: vec![MatrixStorage::General],
                supported_devices: vec![DeviceKind::Cpu],
                is_iterative: true,
            },
        ))
        .unwrap();

        let sys_spd_pc = SystemProperties {
            symmetry: Symmetry::Symmetric,
            expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
            precond_requirement: PrecondRequirement::SymmetricPositiveDefinite,
            storage: MatrixStorage::General,
            dim: Some((4, 4)),
            ..Default::default()
        };

        // System requires SPD preconditioner: non-SPD preconditioner MUST be rejected even for solver with Any!
        let err = reg
            .validate_solver_compatibility(
                &sys_spd_pc,
                "solver.gmres_any",
                Some("precond.ilu0_non_spd"),
            )
            .unwrap_err();
        assert_eq!(err.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
        assert!(err
            .suggestions
            .iter()
            .any(|s| s.plugin_id.as_deref() == Some("precond.jacobi_spd")));

        // Identity (None) on iterative solver with system SPD requirement sets uses_identity_precond.
        let decision = reg
            .validate_solver_compatibility(&sys_spd_pc, "solver.gmres_any", None)
            .unwrap();
        assert!(decision.uses_identity_precond);

        // Solver declaring Unknown precond requirement rejects arbitrary preconditioner.
        let err_unk = reg
            .validate_solver_compatibility(
                &sys_spd_pc,
                "solver.iter_unknown_pc",
                Some("precond.jacobi_spd"),
            )
            .unwrap_err();
        assert_eq!(err_unk.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    }
}
