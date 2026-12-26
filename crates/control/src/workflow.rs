//! M6 `ExecutionTier` (`Eager`, `Traceable`, `Portable`), JSON-serializable `WorkflowSpec`,
//! `WorkflowValidator` (rejecting non-portable Python callbacks & dynamic control flow with
//! exact node ID and source location), and pure-Rust `PortableExecutor` for Python-free replay (§6.1).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use deck::{import_deck_path, DeckFormat, ImportOptions};
use kernel::dag::{DagGraph, DagNodeId, DagNodeSpec};
use kernel::data_plane::DeviceKind;
use kernel::session::{Budget, CancellationToken, SnapshotId};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::variational::{
    AnalysisSequence, CaseIR, ConstraintId, ConstraintSet, DofKind, ElemId, IndependentLoadCase,
    LoadSet, MaterialId, MaterialSpec, NodeId, PropertyId, PropertySpec, ResultSink, SectionSpec,
    SurfaceTraction,
};
use plugin_io::{CsvSink, MemoryProbeSink, VtuPvdConfig, VtuPvdSink};
use plugin_materials::ELASTIC_PLUGIN_ID;
use serde::{Deserialize, Serialize};

use crate::error::{control_error, control_error_code};
use crate::evaluation::{evaluate_target, GoldenTarget, TargetEvalReport};
use crate::mutation::ModelMutation;
use crate::registry::{EntityKind, EntitySelector, ModelCatalog};
use crate::snapshot::ControlSession;
use crate::solver_runner::{Sol101RunResult, SubcaseSolveConfig};
use crate::state_bag::StateBag;

/// Workflow execution tier separating Eager Python scripting from Traceable DAGs and
/// pure-Rust Portable replay (§6.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionTier {
    /// Arbitrary Python control flow, callbacks, and step-by-step execution (not offline-portable).
    Eager,
    /// Static acyclic DAG + registered composite operators (no runtime-value-dependent Python branches).
    Traceable,
    /// Fully validated, version-checked pure-Rust DAG frozen into `workflow.json` for Python-free replay.
    Portable,
}

/// Exact source location attached to traced/workflow nodes for precise diagnostics (§6.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceLocation {
    pub file: String,
    pub line: usize,
    pub column: Option<usize>,
    pub symbol: Option<String>,
}

/// Built-in parametric model specification allowing self-contained portable `workflow.json` files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "preset", rename_all = "snake_case")]
pub enum BuiltinModelSpec {
    UniaxialQuad4 {
        length: f64,
        nx: usize,
        ny: usize,
        e: f64,
        nu: f64,
        traction: f64,
        thickness: f64,
        units_tag: Option<String>,
    },
}

/// Export format selectable from a `Portable` workflow node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkflowExportFormat {
    VtuPvd,
    Csv,
    MemoryProbe,
}

/// Declarative operator payload for a `WorkflowNode`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorkflowNodeKind {
    /// Imports a `.bdf`, `.inp`, or `.json` CaseIR deck from disk via `crates/deck`.
    LoadDeck {
        path: String,
        format: Option<DeckFormat>,
    },
    /// Generates a built-in parametric model directly in Rust (zero external files needed).
    BuildBuiltinModel { spec: BuiltinModelSpec },
    /// Registers a dynamic business alias on a model entity.
    RegisterAlias {
        entity_kind: EntityKind,
        target: EntitySelector,
        alias: String,
    },
    /// Applies a strong-typed declarative `ModelMutation` transactionally.
    ApplyMutation {
        mutation: ModelMutation,
        message: String,
    },
    /// Solves SOL 101 across the specified subcases (or all subcases if `None`).
    SolveSol101 {
        subcases: Option<Vec<u32>>,
        default_config: Option<SubcaseSolveConfig>,
    },
    /// Evaluates solved subcase results against a full-context `GoldenTarget`.
    EvaluateTarget {
        subcase_id: u32,
        target: GoldenTarget,
    },
    /// Exports solved fields to VTU/PVD, CSV, or in-memory `MemoryProbe`.
    ExportResults {
        output_dir: Option<String>,
        format: WorkflowExportFormat,
    },
    /// Captures a compact low-token `ModelCatalog` snapshot.
    GenerateCatalog,
    /// Open extensible operator invocation dispatched dynamically via `OperatorRegistry` (§8.1 #2).
    OpInvocation {
        op_id: String,
        #[serde(default)]
        inputs: BTreeMap<String, String>,
        #[serde(default)]
        params: serde_json::Value,
        #[serde(default)]
        outputs: BTreeMap<String, String>,
    },
    /// Non-portable Python callback node (allowed in `Eager` only; strictly rejected on `Portable` freeze!).
    PythonCallback {
        callable_name: String,
        reason: Option<String>,
    },
    /// Data-dependent Python control flow (branch/loop on runtime value; rejected in `Traceable` & `Portable`!).
    DynamicControlFlow { construct: String },
}

impl WorkflowNodeKind {
    /// Canonical pure-Rust operator ID for portable nodes (or Python placeholder ID).
    pub fn canonical_op_id(&self) -> &str {
        match self {
            Self::LoadDeck { .. } => "control.load_deck",
            Self::BuildBuiltinModel { .. } => "control.build_builtin_model",
            Self::RegisterAlias { .. } => "control.register_alias",
            Self::ApplyMutation { .. } => "control.apply_mutation",
            Self::SolveSol101 { .. } => "control.solve_sol101",
            Self::EvaluateTarget { .. } => "control.evaluate_target",
            Self::ExportResults { .. } => "control.export_results",
            Self::GenerateCatalog => "control.generate_catalog",
            Self::OpInvocation { op_id, .. } => op_id.as_str(),
            Self::PythonCallback { .. } => "python.callback",
            Self::DynamicControlFlow { .. } => "python.dynamic_control_flow",
        }
    }
}

/// Runtime execution context passed to dynamically registered `WorkflowOperator`s.
pub struct OperatorContext<'a> {
    pub session: Option<&'a mut ControlSession>,
    pub state_bag: &'a mut StateBag,
    pub inputs: &'a BTreeMap<String, String>,
    pub params: &'a serde_json::Value,
    pub outputs: &'a BTreeMap<String, String>,
    pub cancel: &'a CancellationToken,
}

/// Extensible pure-Rust workflow operator interface (§8.1 #2).
///
/// Allows non-FEM domains (FDM/FVM/MPM) and custom control operators to plug into
/// `WorkflowValidator` and `PortableExecutor` without editing closed enums.
pub trait WorkflowOperator: Send + Sync {
    fn op_id(&self) -> &str;

    fn version(&self) -> &str {
        crate::crate_version()
    }

    /// Returns `true` if this operator requires a prior `LoadDeck`/`BuildBuiltinModel`
    /// FEM session; `false` allows standalone or non-FEM workflows.
    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value>;
}

/// Built-in generic domain-agnostic echo/parameter operator (`"core.echo"`).
#[derive(Debug, Default)]
pub struct BuiltinEchoOperator;

impl WorkflowOperator for BuiltinEchoOperator {
    fn op_id(&self) -> &str {
        "core.echo"
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        Ok(serde_json::json!({
            "op_id": self.op_id(),
            "inputs": ctx.inputs,
            "params": ctx.params,
            "outputs": ctx.outputs,
        }))
    }
}

/// Built-in Auto-Solve preflight operator (`"control.preflight"`).
#[derive(Debug, Default)]
pub struct BuiltinPreflightOperator;

impl WorkflowOperator for BuiltinPreflightOperator {
    fn op_id(&self) -> &str {
        "control.preflight"
    }

    fn requires_session(&self) -> bool {
        true
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<serde_json::Value> {
        ctx.cancel.check()?;
        let session = ctx.session.as_deref().ok_or_else(|| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                "Operator 'control.preflight' requires an active ControlSession",
            )
        })?;
        let report = session.preflight()?;
        serde_json::to_value(&report).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to serialize PreflightReport: {e}"),
            )
        })
    }
}

/// Dynamic registry mapping `op_id -> Arc<dyn WorkflowOperator>` consulted by
/// `WorkflowValidator` and `PortableExecutor` for `WorkflowNodeKind::OpInvocation` nodes.
#[derive(Clone)]
pub struct OperatorRegistry {
    operators: BTreeMap<String, Arc<dyn WorkflowOperator>>,
}

impl Default for OperatorRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl OperatorRegistry {
    /// Creates an `OperatorRegistry` pre-populated with built-in generic operators
    /// (`"core.echo"`, `"control.preflight"`).
    pub fn new() -> Self {
        let mut reg = Self {
            operators: BTreeMap::new(),
        };
        let _ = reg.register(Arc::new(BuiltinEchoOperator));
        let _ = reg.register(Arc::new(BuiltinPreflightOperator));
        reg
    }

    /// Creates an empty `OperatorRegistry` with no built-in operators.
    pub fn empty() -> Self {
        Self {
            operators: BTreeMap::new(),
        }
    }

    /// Registers a `WorkflowOperator` under its `op_id()`.
    pub fn register(&mut self, op: Arc<dyn WorkflowOperator>) -> KernelResult<()> {
        let id = op.op_id().trim();
        if id.is_empty() {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                "WorkflowOperator op_id cannot be empty",
            ));
        }
        self.operators.insert(id.to_string(), op);
        Ok(())
    }

    pub fn get(&self, op_id: &str) -> Option<&Arc<dyn WorkflowOperator>> {
        self.operators.get(op_id)
    }

    pub fn contains(&self, op_id: &str) -> bool {
        self.operators.contains_key(op_id)
    }

    pub fn op_ids(&self) -> Vec<String> {
        self.operators.keys().cloned().collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Arc<dyn WorkflowOperator>)> {
        self.operators.iter().map(|(k, v)| (k.as_str(), v))
    }
}

/// Single node inside a `WorkflowSpec` DAG.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkflowNode {
    pub id: String,
    pub op_id: String,
    pub plugin_version: String,
    pub device: DeviceKind,
    pub kind: WorkflowNodeKind,
    #[serde(default)]
    pub depends_on: Vec<String>,
    pub source_location: Option<SourceLocation>,
}

impl WorkflowNode {
    pub fn new(id: impl Into<String>, kind: WorkflowNodeKind) -> Self {
        let op_id = kind.canonical_op_id().to_string();
        Self {
            id: id.into(),
            op_id,
            plugin_version: crate::crate_version().to_string(),
            device: DeviceKind::Cpu,
            kind,
            depends_on: Vec::new(),
            source_location: None,
        }
    }

    pub fn depends_on(mut self, dep: impl Into<String>) -> Self {
        self.depends_on.push(dep.into());
        self
    }

    pub fn with_source(mut self, loc: SourceLocation) -> Self {
        self.source_location = Some(loc);
        self
    }

    pub fn with_device(mut self, device: DeviceKind) -> Self {
        self.device = device;
        self
    }

    pub fn with_plugin_version(mut self, version: impl Into<String>) -> Self {
        self.plugin_version = version.into();
        self
    }
}

/// JSON-serializable workflow specification supporting `Eager`, `Traceable`, and frozen `Portable` tiers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkflowSpec {
    pub schema_version: String,
    pub name: String,
    pub tier: ExecutionTier,
    pub budget: Budget,
    pub nodes: Vec<WorkflowNode>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

impl WorkflowSpec {
    pub const CURRENT_SCHEMA_VERSION: &'static str = "1.0";

    pub fn new(name: impl Into<String>, tier: ExecutionTier) -> Self {
        Self {
            schema_version: Self::CURRENT_SCHEMA_VERSION.to_string(),
            name: name.into(),
            tier,
            budget: Budget::default(),
            nodes: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }

    pub fn push_node(&mut self, node: WorkflowNode) -> &mut Self {
        self.nodes.push(node);
        self
    }

    pub fn to_json_pretty(&self) -> KernelResult<String> {
        serde_json::to_string_pretty(self).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to serialize WorkflowSpec to JSON: {e}"),
            )
        })
    }

    pub fn from_json(raw: &str) -> KernelResult<Self> {
        serde_json::from_str(raw).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to parse WorkflowSpec JSON: {e}"),
            )
        })
    }

    pub fn save_path(&self, path: &Path) -> KernelResult<()> {
        let json = self.to_json_pretty()?;
        std::fs::write(path, json).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to write workflow file '{}': {e}", path.display()),
            )
        })
    }

    pub fn load_path(path: &Path) -> KernelResult<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Failed to read workflow file '{}': {e}", path.display()),
            )
        })?;
        Self::from_json(&raw)
    }
}

/// Validation report returned by `WorkflowValidator`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkflowValidationReport {
    pub workflow_name: String,
    pub tier: ExecutionTier,
    pub node_count: usize,
    pub topological_order: Vec<String>,
    pub portable_ready: bool,
}

/// Validates `WorkflowSpec` structure, DAG acyclicity, device compatibility, plugin versions,
/// and enforces strict `Traceable` / `Portable` freeze gates (§6.1).
pub struct WorkflowValidator {
    supported_ops: BTreeMap<String, String>,
    session_required_ops: std::collections::BTreeSet<String>,
}

impl Default for WorkflowValidator {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkflowValidator {
    /// Creates a validator registered with all pure-Rust built-in control-plane operators
    /// and default `OperatorRegistry` built-ins (`core.echo`, `control.preflight`).
    pub fn new() -> Self {
        let ver = crate::crate_version().to_string();
        let mut ops = BTreeMap::new();
        let mut session_required_ops = std::collections::BTreeSet::new();
        for op in [
            "control.load_deck",
            "control.build_builtin_model",
            "control.register_alias",
            "control.apply_mutation",
            "control.solve_sol101",
            "control.evaluate_target",
            "control.export_results",
            "control.generate_catalog",
        ] {
            ops.insert(op.to_string(), ver.clone());
            if op != "control.load_deck" && op != "control.build_builtin_model" {
                session_required_ops.insert(op.to_string());
            }
        }
        let mut validator = Self {
            supported_ops: ops,
            session_required_ops,
        };
        validator.register_from_operator_registry(&OperatorRegistry::new());
        validator
    }

    /// Creates a validator synchronized with a custom `OperatorRegistry`.
    pub fn with_operator_registry(mut self, registry: &OperatorRegistry) -> Self {
        self.register_from_operator_registry(registry);
        self
    }

    /// Registers all operators from `registry` into this validator.
    pub fn register_from_operator_registry(&mut self, registry: &OperatorRegistry) {
        for (id, op) in registry.iter() {
            self.supported_ops
                .insert(id.to_string(), op.version().to_string());
            if op.requires_session() {
                self.session_required_ops.insert(id.to_string());
            } else {
                self.session_required_ops.remove(id);
            }
        }
    }

    /// Registers an additional pure-Rust operator ID and its supported version string.
    pub fn register_rust_op(&mut self, op_id: impl Into<String>, version: impl Into<String>) {
        self.supported_ops.insert(op_id.into(), version.into());
    }

    /// Validates `spec` according to its declared `spec.tier`.
    pub fn validate(&self, spec: &WorkflowSpec) -> KernelResult<WorkflowValidationReport> {
        self.validate_for_tier(spec, spec.tier)
    }

    /// Freezes a `WorkflowSpec` into `ExecutionTier::Portable`, strictly rejecting any
    /// non-portable Python callbacks or dynamic control flow with exact `node_id` and
    /// `source_location` diagnostics (§6.1).
    pub fn freeze_to_portable(&self, spec: &WorkflowSpec) -> KernelResult<WorkflowSpec> {
        self.validate_for_tier(spec, ExecutionTier::Portable)?;
        let mut frozen = spec.clone();
        frozen.tier = ExecutionTier::Portable;
        frozen
            .metadata
            .insert("frozen_by".to_string(), format!("rustulation-control {}", crate::crate_version()));
        Ok(frozen)
    }

    /// Validates `spec` against a target `ExecutionTier`.
    pub fn validate_for_tier(
        &self,
        spec: &WorkflowSpec,
        target_tier: ExecutionTier,
    ) -> KernelResult<WorkflowValidationReport> {
        if spec.schema_version != WorkflowSpec::CURRENT_SCHEMA_VERSION {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!(
                    "Unsupported WorkflowSpec schema_version '{}' (expected '{}')",
                    spec.schema_version,
                    WorkflowSpec::CURRENT_SCHEMA_VERSION
                ),
            ));
        }
        if spec.nodes.is_empty() {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Workflow '{}' contains no nodes", spec.name),
            ));
        }

        // 1. Check unique node IDs and build index map.
        let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(spec.nodes.len());
        for (i, node) in spec.nodes.iter().enumerate() {
            if node.id.trim().is_empty() {
                return Err(control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Workflow node at index {i} has an empty id"),
                ));
            }
            if id_to_idx.insert(node.id.as_str(), i).is_some() {
                return Err(control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Duplicate workflow node id '{}'", node.id),
                )
                .with_context_str("node_id", &node.id));
            }
        }

        // 2. Build kernel::dag::DagGraph to verify acyclicity & dependency validity.
        let mut dag = DagGraph::new();
        let mut dag_ids = Vec::with_capacity(spec.nodes.len());
        for node in &spec.nodes {
            let did = dag.add_node(DagNodeSpec::new(node.id.clone()))?;
            dag_ids.push(did);
        }
        for (i, node) in spec.nodes.iter().enumerate() {
            for dep in &node.depends_on {
                let &dep_idx = id_to_idx.get(dep.as_str()).ok_or_else(|| {
                    attach_node_context(
                        control_error(
                            control_error_code::INVALID_WORKFLOW,
                            format!(
                                "Workflow node '{}' depends on unknown node '{}'",
                                node.id, dep
                            ),
                        ),
                        node,
                    )
                })?;
                dag.add_edge(
                    dag_ids[dep_idx],
                    dag_ids[i],
                    kernel::dag::DagEdgeKind::Explicit,
                )?;
            }
        }
        let topo_dag_ids: Vec<DagNodeId> = dag.topological_order()?;
        let topo_names: Vec<String> = topo_dag_ids
            .iter()
            .map(|id| spec.nodes[id.0].id.clone())
            .collect();

        // 3. Validate each node's device, tier constraints, and Rust operator registration.
        let mut portable_ready = true;
        for node in &spec.nodes {
            if node.device != DeviceKind::Cpu {
                return Err(attach_node_context(
                    DiagnosticError::new(
                        ErrorDomain::DATA_PLANE,
                        ErrorCode::UNSUPPORTED_DEVICE,
                        format!(
                            "Workflow node '{}' targets unsupported device {:?} (v0.1 supports Cpu only)",
                            node.id, node.device
                        ),
                    ),
                    node,
                ));
            }

            match &node.kind {
                WorkflowNodeKind::PythonCallback { callable_name, .. } => {
                    portable_ready = false;
                    if target_tier == ExecutionTier::Portable {
                        return Err(attach_node_context(
                            control_error(
                                control_error_code::NON_PORTABLE_WORKFLOW,
                                format!(
                                    "Cannot freeze/execute non-portable Python callback '{}' at node '{}'",
                                    callable_name, node.id
                                ),
                            )
                            .with_context_str("callable_name", callable_name),
                            node,
                        ));
                    }
                }
                WorkflowNodeKind::DynamicControlFlow { construct } => {
                    portable_ready = false;
                    if matches!(
                        target_tier,
                        ExecutionTier::Traceable | ExecutionTier::Portable
                    ) {
                        return Err(attach_node_context(
                            control_error(
                                control_error_code::NON_TRACEABLE_WORKFLOW,
                                format!(
                                    "Cannot trace/freeze runtime-value-dependent control flow '{}' at node '{}'",
                                    construct, node.id
                                ),
                            )
                            .with_context_str("construct", construct),
                            node,
                        ));
                    }
                }
                WorkflowNodeKind::OpInvocation { op_id, .. } => {
                    if op_id.trim().is_empty() {
                        return Err(attach_node_context(
                            control_error(
                                control_error_code::INVALID_WORKFLOW,
                                format!("OpInvocation node '{}' has an empty op_id", node.id),
                            ),
                            node,
                        ));
                    }
                    let expected_ver = self.supported_ops.get(op_id).ok_or_else(|| {
                        attach_node_context(
                            control_error(
                                control_error_code::NON_PORTABLE_WORKFLOW,
                                format!(
                                    "Node '{}' references unregistered dynamic operator '{}'",
                                    node.id, op_id
                                ),
                            )
                            .with_context_str("op_id", op_id),
                            node,
                        )
                    })?;
                    if target_tier == ExecutionTier::Portable
                        && !versions_compatible(expected_ver, &node.plugin_version)
                    {
                        return Err(attach_node_context(
                            DiagnosticError::new(
                                ErrorDomain::PLUGIN,
                                ErrorCode::PROTOCOL_VERSION_MISMATCH,
                                format!(
                                    "Node '{}' operator '{}' version '{}' is incompatible with runtime version '{}'",
                                    node.id, op_id, node.plugin_version, expected_ver
                                ),
                            )
                            .with_context_str("op_id", op_id)
                            .with_context_str("requested_version", &node.plugin_version)
                            .with_context_str("runtime_version", expected_ver),
                            node,
                        ));
                    }
                }
                _ => {
                    if target_tier == ExecutionTier::Portable {
                        let expected_ver =
                            self.supported_ops.get(&node.op_id).ok_or_else(|| {
                                attach_node_context(
                                    control_error(
                                        control_error_code::NON_PORTABLE_WORKFLOW,
                                        format!(
                                            "Node '{}' references unregistered Rust operator '{}'",
                                            node.id, node.op_id
                                        ),
                                    )
                                    .with_context_str("op_id", &node.op_id),
                                    node,
                                )
                            })?;
                        if !versions_compatible(expected_ver, &node.plugin_version) {
                            return Err(attach_node_context(
                                DiagnosticError::new(
                                    ErrorDomain::PLUGIN,
                                    ErrorCode::PROTOCOL_VERSION_MISMATCH,
                                    format!(
                                        "Node '{}' operator '{}' version '{}' is incompatible with runtime version '{}'",
                                        node.id, node.op_id, node.plugin_version, expected_ver
                                    ),
                                )
                                .with_context_str("op_id", &node.op_id)
                                .with_context_str("requested_version", &node.plugin_version)
                                .with_context_str("runtime_version", expected_ver),
                                node,
                            ));
                        }
                    }
                }
            }
        }

        // Verify at least one model loader appears before any session-operating node in Portable tier.
        if target_tier == ExecutionTier::Portable {
            let mut has_model = false;
            for did in &topo_dag_ids {
                let node = &spec.nodes[did.0];
                match &node.kind {
                    WorkflowNodeKind::LoadDeck { .. } | WorkflowNodeKind::BuildBuiltinModel { .. } => {
                        has_model = true;
                    }
                    WorkflowNodeKind::OpInvocation { op_id, .. } => {
                        if self.session_required_ops.contains(op_id) && !has_model {
                            return Err(attach_node_context(
                                control_error(
                                    control_error_code::INVALID_WORKFLOW,
                                    format!(
                                        "Node '{}' (op '{}') requires a session but executes before any LoadDeck or BuildBuiltinModel node in topological order",
                                        node.id, op_id
                                    ),
                                ),
                                node,
                            ));
                        }
                    }
                    _ => {
                        if !has_model {
                            return Err(attach_node_context(
                                control_error(
                                    control_error_code::INVALID_WORKFLOW,
                                    format!(
                                        "Node '{}' executes before any LoadDeck or BuildBuiltinModel node in topological order",
                                        node.id
                                    ),
                                ),
                                node,
                            ));
                        }
                    }
                }
            }
        }

        Ok(WorkflowValidationReport {
            workflow_name: spec.name.clone(),
            tier: target_tier,
            node_count: spec.nodes.len(),
            topological_order: topo_names,
            portable_ready,
        })
    }
}

/// Complete outcome produced by `PortableExecutor::execute`.
#[derive(Debug, Clone)]
pub struct WorkflowRunReport {
    pub workflow_name: String,
    pub executed_nodes: Vec<String>,
    pub final_snapshot: SnapshotId,
    pub catalog: Option<ModelCatalog>,
    pub last_solve: Option<Arc<Sol101RunResult>>,
    pub target_evaluations: Vec<TargetEvalReport>,
    pub probe: MemoryProbeSink,
    /// Structured JSON outputs produced by dynamic `WorkflowNodeKind::OpInvocation` nodes, keyed by `node.id`.
    pub op_outputs: BTreeMap<String, serde_json::Value>,
    /// Final workflow `StateBag` carrying any domain artifacts written by `OpInvocation` nodes.
    pub state_bag: StateBag,
}

/// Pure-Rust workflow replay engine executing frozen `ExecutionTier::Portable` `WorkflowSpec`
/// JSON files with ZERO Python dependency (§6.1, §8.1 #2).
pub struct PortableExecutor {
    validator: WorkflowValidator,
    operators: OperatorRegistry,
}

impl Default for PortableExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl PortableExecutor {
    pub fn new() -> Self {
        let operators = OperatorRegistry::new();
        let validator = WorkflowValidator::new().with_operator_registry(&operators);
        Self {
            validator,
            operators,
        }
    }

    /// Creates a `PortableExecutor` backed by a custom `OperatorRegistry`.
    pub fn with_operator_registry(operators: OperatorRegistry) -> Self {
        let validator = WorkflowValidator::new().with_operator_registry(&operators);
        Self {
            validator,
            operators,
        }
    }

    /// Registers a dynamic `WorkflowOperator` on both the executor and its `WorkflowValidator`.
    pub fn register_operator(&mut self, op: Arc<dyn WorkflowOperator>) -> KernelResult<()> {
        self.operators.register(op)?;
        self.validator.register_from_operator_registry(&self.operators);
        Ok(())
    }

    pub fn operator_registry(&self) -> &OperatorRegistry {
        &self.operators
    }

    pub fn validator(&self) -> &WorkflowValidator {
        &self.validator
    }

    /// Replays a frozen `WorkflowSpec` completely in pure Rust (honoring `Budget` & `CancellationToken`).
    pub fn execute(
        &self,
        spec: &WorkflowSpec,
        base_dir: Option<&Path>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<WorkflowRunReport> {
        let validation = self
            .validator
            .validate_for_tier(spec, ExecutionTier::Portable)?;

        let owned_token = CancellationToken::with_budget(&spec.budget);
        let tok = cancel.unwrap_or(&owned_token);

        let node_map: HashMap<&str, &WorkflowNode> =
            spec.nodes.iter().map(|n| (n.id.as_str(), n)).collect();

        let mut session: Option<ControlSession> = None;
        let mut catalog: Option<ModelCatalog> = None;
        let mut last_solve: Option<Arc<Sol101RunResult>> = None;
        let mut target_evaluations = Vec::new();
        let mut probe = MemoryProbeSink::new();
        let mut op_outputs: BTreeMap<String, serde_json::Value> = BTreeMap::new();
        let mut state_bag = StateBag::new();
        let mut executed_nodes = Vec::with_capacity(validation.topological_order.len());

        for node_id in &validation.topological_order {
            tok.check()?;
            let node = node_map[node_id.as_str()];

            match &node.kind {
                WorkflowNodeKind::LoadDeck { path, format } => {
                    let full_path = match base_dir {
                        Some(dir) if !Path::new(path).is_absolute() => dir.join(path),
                        _ => Path::new(path).to_path_buf(),
                    };
                    let (case, _report) =
                        import_deck_path(&full_path, *format, &ImportOptions::default()).map_err(
                            |e| {
                                attach_node_context(
                                    control_error(
                                        control_error_code::DECK_IMPORT_ERROR,
                                        format!("Failed to import deck '{}': {e}", full_path.display()),
                                    ),
                                    node,
                                )
                            },
                        )?;
                    probe.set_external_ids(case.mesh.external_ids.clone());
                    session = Some(ControlSession::new(case)?.with_budget(spec.budget.clone()));
                }
                WorkflowNodeKind::BuildBuiltinModel { spec: model_spec } => {
                    let case = build_builtin_case(model_spec)?;
                    probe.set_external_ids(case.mesh.external_ids.clone());
                    session = Some(ControlSession::new(case)?.with_budget(spec.budget.clone()));
                }
                WorkflowNodeKind::RegisterAlias {
                    entity_kind,
                    target,
                    alias,
                } => {
                    let s = session.as_mut().expect("validated model loaded first");
                    s.register_alias(*entity_kind, target, alias.clone())?;
                }
                WorkflowNodeKind::ApplyMutation { mutation, message } => {
                    let s = session.as_mut().expect("validated model loaded first");
                    s.apply_mutation(mutation.clone(), message.clone())?;
                }
                WorkflowNodeKind::SolveSol101 {
                    subcases,
                    default_config,
                } => {
                    let s = session.as_mut().expect("validated model loaded first");
                    let overrides = default_config.as_ref().map(|cfg| {
                        let target_scs: Vec<u32> = match subcases {
                            Some(ids) => ids.clone(),
                            None => s
                                .current_case()
                                .ok()
                                .map(|c| match &c.analysis {
                                    AnalysisSequence::IndependentCases(lcs) => {
                                        lcs.iter().map(|lc| lc.id).collect()
                                    }
                                    AnalysisSequence::SequentialSteps(st) => {
                                        st.iter().map(|x| x.id).collect()
                                    }
                                })
                                .unwrap_or_default(),
                        };
                        target_scs
                            .into_iter()
                            .map(|sc_id| (sc_id, cfg.clone()))
                            .collect::<BTreeMap<u32, SubcaseSolveConfig>>()
                    });
                    let res = s.solve_sol101_with_configs(
                        subcases.as_deref(),
                        overrides.as_ref(),
                        Some(tok),
                    )?;
                    for sc in res.subcases.values() {
                        sc.write_to_sink("portable", 0, &mut probe)?;
                    }
                    last_solve = Some(res);
                }
                WorkflowNodeKind::EvaluateTarget { subcase_id, target } => {
                    let res = last_solve.as_ref().ok_or_else(|| {
                        attach_node_context(
                            control_error(
                                control_error_code::UNSOLVED_SNAPSHOT,
                                "EvaluateTarget requires a prior SolveSol101 node",
                            ),
                            node,
                        )
                    })?;
                    let sc = res.subcases.get(subcase_id).ok_or_else(|| {
                        attach_node_context(
                            control_error(
                                control_error_code::ENTITY_NOT_FOUND,
                                format!("Solved subcase {subcase_id} not found for EvaluateTarget"),
                            ),
                            node,
                        )
                    })?;
                    let eval = evaluate_target(sc, target)?;
                    target_evaluations.push(eval);
                }
                WorkflowNodeKind::ExportResults { output_dir, format } => {
                    let s = session.as_ref().expect("validated model loaded first");
                    let res = last_solve.as_ref().ok_or_else(|| {
                        attach_node_context(
                            control_error(
                                control_error_code::UNSOLVED_SNAPSHOT,
                                "ExportResults requires a prior SolveSol101 node",
                            ),
                            node,
                        )
                    })?;
                    let mesh = (*s.current_case()?.mesh).clone();
                    match format {
                        WorkflowExportFormat::MemoryProbe => {
                            for sc in res.subcases.values() {
                                sc.write_to_sink("portable", 0, &mut probe)?;
                            }
                        }
                        WorkflowExportFormat::VtuPvd => {
                            let dir = output_dir.as_deref().ok_or_else(|| {
                                attach_node_context(
                                    control_error(
                                        control_error_code::INVALID_WORKFLOW,
                                        "ExportResults(VtuPvd) requires output_dir",
                                    ),
                                    node,
                                )
                            })?;
                            let full_dir = match base_dir {
                                Some(bd) if !Path::new(dir).is_absolute() => bd.join(dir),
                                _ => Path::new(dir).to_path_buf(),
                            };
                            let mut sink = VtuPvdSink::new(mesh, VtuPvdConfig::new(&full_dir))?;
                            for sc in res.subcases.values() {
                                sc.write_to_sink("portable", 0, &mut sink)?;
                            }
                            sink.flush()?;
                        }
                        WorkflowExportFormat::Csv => {
                            let dir = output_dir.as_deref().ok_or_else(|| {
                                attach_node_context(
                                    control_error(
                                        control_error_code::INVALID_WORKFLOW,
                                        "ExportResults(Csv) requires output_dir",
                                    ),
                                    node,
                                )
                            })?;
                            let full_dir = match base_dir {
                                Some(bd) if !Path::new(dir).is_absolute() => bd.join(dir),
                                _ => Path::new(dir).to_path_buf(),
                            };
                            let mut sink = CsvSink::new(mesh, &full_dir)?;
                            for sc in res.subcases.values() {
                                sc.write_to_sink("portable", 0, &mut sink)?;
                            }
                            sink.flush()?;
                        }
                    }
                }
                WorkflowNodeKind::GenerateCatalog => {
                    let s = session.as_ref().expect("validated model loaded first");
                    catalog = Some(s.catalog()?);
                }
                WorkflowNodeKind::OpInvocation {
                    op_id,
                    inputs,
                    params,
                    outputs,
                } => {
                    let op = self.operators.get(op_id).ok_or_else(|| {
                        attach_node_context(
                            control_error(
                                control_error_code::NON_PORTABLE_WORKFLOW,
                                format!(
                                    "Dynamic operator '{}' for node '{}' is not registered in OperatorRegistry",
                                    op_id, node.id
                                ),
                            )
                            .with_context_str("op_id", op_id),
                            node,
                        )
                    })?;
                    let mut ctx = OperatorContext {
                        session: session.as_mut(),
                        state_bag: &mut state_bag,
                        inputs,
                        params,
                        outputs,
                        cancel: tok,
                    };
                    let val = op.execute(&mut ctx).map_err(|e| attach_node_context(e, node))?;
                    op_outputs.insert(node.id.clone(), val);
                }
                WorkflowNodeKind::PythonCallback { .. }
                | WorkflowNodeKind::DynamicControlFlow { .. } => {
                    unreachable!("rejected by WorkflowValidator::validate_for_tier(Portable)")
                }
            }

            executed_nodes.push(node.id.clone());
        }

        let final_snapshot = session
            .as_ref()
            .map(|s| s.current_snapshot_id())
            .unwrap_or(SnapshotId(0));
        if catalog.is_none() {
            if let Some(s) = session.as_ref() {
                catalog = Some(s.catalog()?);
            }
        }

        Ok(WorkflowRunReport {
            workflow_name: spec.name.clone(),
            executed_nodes,
            final_snapshot,
            catalog,
            last_solve,
            target_evaluations,
            probe,
            op_outputs,
            state_bag,
        })
    }
}

fn attach_node_context(mut err: DiagnosticError, node: &WorkflowNode) -> DiagnosticError {
    err = err.with_context_str("node_id", &node.id);
    if let Some(loc) = &node.source_location {
        err = err
            .with_context_str("source_file", &loc.file)
            .with_context_usize("source_line", loc.line);
        if let Some(col) = loc.column {
            err = err.with_context_usize("source_column", col);
        }
        if let Some(sym) = &loc.symbol {
            err = err.with_context_str("source_symbol", sym);
        }
    }
    err
}

fn versions_compatible(runtime_ver: &str, requested_ver: &str) -> bool {
    let parse_major_minor = |v: &str| -> Option<(u64, u64)> {
        let mut parts = v.split('.');
        let maj = parts.next()?.parse::<u64>().ok()?;
        let min = parts.next()?.parse::<u64>().ok()?;
        Some((maj, min))
    };
    match (parse_major_minor(runtime_ver), parse_major_minor(requested_ver)) {
        (Some((rmaj, rmin)), Some((qmaj, qmin))) => {
            if rmaj == 0 {
                rmaj == qmaj && rmin == qmin
            } else {
                rmaj == qmaj && qmin <= rmin
            }
        }
        _ => runtime_ver == requested_ver,
    }
}

/// Constructs a canonical `CaseIR` from a `BuiltinModelSpec`.
pub fn build_builtin_case(spec: &BuiltinModelSpec) -> KernelResult<CaseIR> {
    match spec {
        BuiltinModelSpec::UniaxialQuad4 {
            length,
            nx,
            ny,
            e,
            nu,
            traction,
            thickness,
            units_tag,
        } => {
            let mut mesh =
                kits::variational::builtin::generate_quad4_grid(*length, *length, *nx, *ny, PropertyId(1))?;
            mesh.units_tag = units_tag.clone();

            let mut cset = ConstraintSet::new(1, "left_support");
            let mut cid = 1u32;
            for &nid in &mesh.group_by_name("left").unwrap().nodes {
                cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
                cid += 1;
            }
            cset.add_spc(ConstraintId(cid), NodeId(0), DofKind::Ty, 0.0);

            let mut tractions = Vec::with_capacity(*ny);
            for j in 0..*ny {
                let elem = ElemId(j * *nx + (*nx - 1));
                tractions.push(SurfaceTraction {
                    elem,
                    face_idx: 1,
                    traction: [*traction, 0.0, 0.0],
                });
            }
            let lset = LoadSet {
                id: 1,
                name: "right_tension".to_string(),
                nodal_loads: Vec::new(),
                tractions,
                varying_tractions: Vec::new(),
                body_forces: Vec::new(),
                line_loads: Vec::new(),
                mass_gravity_accelerations: Vec::new(),
                rotational_loads: Vec::new(),
            };

            let case = CaseIR {
                name: "uniaxial_quad4".to_string(),
                mesh: Arc::new(mesh),
                materials: BTreeMap::from([(
                    MaterialId(1),
                    MaterialSpec {
                        id: MaterialId(1),
                        name: "steel".to_string(),
                        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
                        params: BTreeMap::from([("E".to_string(), *e), ("nu".to_string(), *nu)]),
                        aliases: Vec::new(),
                    },
                )]),
                properties: BTreeMap::from([(
                    PropertyId(1),
                    PropertySpec {
                        id: PropertyId(1),
                        name: "plate".to_string(),
                        material_id: MaterialId(1),
                        section: SectionSpec::Solid2DPlaneStress {
                            thickness: *thickness,
                        },
                        aliases: Vec::new(),
                    },
                )]),
                load_sets: BTreeMap::from([(1, lset)]),
                thermal_load_sets: BTreeMap::new(),
                constraint_sets: BTreeMap::from([(1, cset)]),
                analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                    id: 1,
                    name: "SOL101_LC1".to_string(),
                    load_set_id: Some(1),
                    constraint_set_id: Some(1),
                    temp_load_set_id: None,
                    temp_init_set_id: None,
                    method_id: None,
                    statsub_id: None,
                }]),
                metadata: BTreeMap::new(),
                auto_spc: None,
                auto_spc_eps: None,
                springs: Vec::new(),
                bushings: Vec::new(),
                point_masses: Vec::new(),
                scalar_masses: Vec::new(),
                scalar_points: Vec::new(),
                wtmass: 1.0,
                sol_type: kits::variational::SolutionType::Static101,
                eigen_methods: BTreeMap::new(),
                coupled_mass: false,
            };
            case.validate()?;
            Ok(case)
        }
    }
}
