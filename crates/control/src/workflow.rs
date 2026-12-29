//! M6 `ExecutionTier` (`Eager`, `Traceable`, `Portable`), JSON-serializable `WorkflowSpec`,
//! `WorkflowValidator` (rejecting non-portable Python callbacks & dynamic control flow with
//! exact node ID and source location), and pure-Rust `PortableExecutor` for Python-free replay (§6.1).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use deck::{import_deck_path, DeckFormat, ImportOptions};
use kernel::dag::{DagGraph, DagNodeId, DagNodeSpec};
use kernel::data_plane::DeviceKind;
use kernel::session::{Budget, CancellationToken, SnapshotId};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::variational::{
    AnalysisSequence, CaseIR, ConstraintId, ConstraintSet, DofKind, ElemId, IndependentLoadCase,
    LoadSet, MaterialId, MaterialSpec, NodeId, PropertyId, PropertySpec, ResultSink, SectionSpec,
    SolutionType, SurfaceTraction,
};
use plugin_io::{CsvSink, MemoryProbeSink, VtuPvdConfig, VtuPvdSink};
use plugin_materials::ELASTIC_PLUGIN_ID;
use serde::{Deserialize, Serialize};

use crate::error::{control_error, control_error_code};
use crate::evaluation::{evaluate_target, GoldenTarget, TargetEvalReport};
use crate::mutation::ModelMutation;
use crate::registry::{EntityKind, EntitySelector, ModelCatalog};
use crate::snapshot::ControlSession;
use crate::fem_nonlinear::{build_builtin_drucker_prager_case, Sol106RunResult};
use crate::sol_ops::{
    register_builtin_sol_operators, resolve_subcase_iterations, ActiveSubcaseArtifact,
    AttemptIdArtifact, BaseDirArtifact, Sol101ResultArtifact, Sol103ResultArtifact,
    Sol105ResultArtifact, Sol106ResultArtifact, Sol108ResultArtifact, Sol109ResultArtifact,
    Sol111ResultArtifact, Sol112ResultArtifact, SLOT_ACTIVE_SUBCASE, SLOT_SOL101_ATTEMPT_ID,
    SLOT_SOL101_RESULT, SLOT_SOL103_RESULT, SLOT_SOL105_RESULT, SLOT_SOL106_RESULT,
    SLOT_SOL108_RESULT, SLOT_SOL109_RESULT, SLOT_SOL111_RESULT, SLOT_SOL112_RESULT,
    SLOT_WORKFLOW_BASE_DIR,
};
use crate::solver_runner::{
    Sol101RunResult, Sol103RunResult, Sol105RunResult, Sol108RunResult, Sol109RunResult,
    Sol111RunResult, Sol112RunResult, SubcaseSolveConfig,
};
use crate::state_bag::StateBag;

/// Canonical frozen workflow JSON for `SOL 101` (Linear Static) embedded via `include_str!` (§8.5).
pub const SOL_101_WORKFLOW_JSON: &str = include_str!("../workflows/sol_101.workflow.json");
/// Canonical frozen workflow JSON for `SOL 103` (Real Normal Modes) embedded via `include_str!` (§8.5).
pub const SOL_103_WORKFLOW_JSON: &str = include_str!("../workflows/sol_103.workflow.json");
/// Canonical frozen workflow JSON for `SOL 105` (Linear Buckling) embedded via `include_str!` (§8.5).
pub const SOL_105_WORKFLOW_JSON: &str = include_str!("../workflows/sol_105.workflow.json");
/// Canonical frozen workflow JSON for `SOL 106` (Material Nonlinear Static) embedded via `include_str!` (§8.5).
pub const SOL_106_WORKFLOW_JSON: &str = include_str!("../workflows/sol_106.workflow.json");
/// Canonical frozen workflow JSON for `SOL 108` (Direct Frequency Response) embedded via `include_str!` (§8.5).
pub const SOL_108_WORKFLOW_JSON: &str = include_str!("../workflows/sol_108.workflow.json");
/// Canonical frozen workflow JSON for `SOL 111` (Modal Frequency Response) embedded via `include_str!` (§8.5).
pub const SOL_111_WORKFLOW_JSON: &str = include_str!("../workflows/sol_111.workflow.json");
/// Canonical frozen workflow JSON for `SOL 109` (Direct Transient Response) embedded via `include_str!` (§8.5).
pub const SOL_109_WORKFLOW_JSON: &str = include_str!("../workflows/sol_109.workflow.json");
/// Canonical frozen workflow JSON for `SOL 112` (Modal Transient Response) embedded via `include_str!` (§8.5).
pub const SOL_112_WORKFLOW_JSON: &str = include_str!("../workflows/sol_112.workflow.json");

/// Returns the frozen canonical `WorkflowSpec` for any implemented `SolutionType` (§8.5).
pub fn builtin_sol_workflow(sol: SolutionType) -> WorkflowSpec {
    static W101: OnceLock<WorkflowSpec> = OnceLock::new();
    static W103: OnceLock<WorkflowSpec> = OnceLock::new();
    static W105: OnceLock<WorkflowSpec> = OnceLock::new();
    static W106: OnceLock<WorkflowSpec> = OnceLock::new();
    static W108: OnceLock<WorkflowSpec> = OnceLock::new();
    static W109: OnceLock<WorkflowSpec> = OnceLock::new();
    static W111: OnceLock<WorkflowSpec> = OnceLock::new();
    static W112: OnceLock<WorkflowSpec> = OnceLock::new();

    match sol {
        SolutionType::Static101 => W101
            .get_or_init(|| {
                WorkflowSpec::from_json(SOL_101_WORKFLOW_JSON)
                    .expect("embedded sol_101.workflow.json must be valid")
            })
            .clone(),
        SolutionType::NormalModes103 => W103
            .get_or_init(|| {
                WorkflowSpec::from_json(SOL_103_WORKFLOW_JSON)
                    .expect("embedded sol_103.workflow.json must be valid")
            })
            .clone(),
        SolutionType::LinearBuckling105 => W105
            .get_or_init(|| {
                WorkflowSpec::from_json(SOL_105_WORKFLOW_JSON)
                    .expect("embedded sol_105.workflow.json must be valid")
            })
            .clone(),
        SolutionType::NonlinearStatic106 => W106
            .get_or_init(|| {
                WorkflowSpec::from_json(SOL_106_WORKFLOW_JSON)
                    .expect("embedded sol_106.workflow.json must be valid")
            })
            .clone(),
        SolutionType::DirectFreqResponse108 => W108
            .get_or_init(|| {
                WorkflowSpec::from_json(SOL_108_WORKFLOW_JSON)
                    .expect("embedded sol_108.workflow.json must be valid")
            })
            .clone(),
        SolutionType::ModalFreqResponse111 => W111
            .get_or_init(|| {
                WorkflowSpec::from_json(SOL_111_WORKFLOW_JSON)
                    .expect("embedded sol_111.workflow.json must be valid")
            })
            .clone(),
        SolutionType::DirectTransient109 => W109
            .get_or_init(|| {
                WorkflowSpec::from_json(SOL_109_WORKFLOW_JSON)
                    .expect("embedded sol_109.workflow.json must be valid")
            })
            .clone(),
        SolutionType::ModalTransient112 => W112
            .get_or_init(|| {
                WorkflowSpec::from_json(SOL_112_WORKFLOW_JSON)
                    .expect("embedded sol_112.workflow.json must be valid")
            })
            .clone(),
    }
}

/// Returns the canonical `WorkflowSpec` for `sol` with an optional subcase filter applied.
pub fn builtin_sol_workflow_with_subcases(
    sol: SolutionType,
    subcases: Option<Vec<u32>>,
) -> WorkflowSpec {
    let mut spec = builtin_sol_workflow(sol);
    if let Some(ids) = subcases {
        for node in &mut spec.nodes {
            match &mut node.kind {
                WorkflowNodeKind::ForEachSubcase {
                    subcases: ref mut sc_slot,
                    ..
                } => {
                    *sc_slot = Some(ids.clone());
                }
                WorkflowNodeKind::OpInvocation { op_id, params, .. }
                    if op_id == "solver.nonlinear_loop" =>
                {
                    if let Some(obj) = params.as_object_mut() {
                        obj.insert("subcases".to_string(), serde_json::json!(ids));
                    }
                }
                _ => {}
            }
        }
    }
    spec
}

fn default_subcase_selection() -> String {
    "all".to_string()
}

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
    DruckerPragerQuad4 {
        length: f64,
        nx: usize,
        ny: usize,
        e: f64,
        nu: f64,
        cohesion: f64,
        phi_deg: f64,
        psi_deg: f64,
        hardening: f64,
        traction: f64,
        plane_strain: bool,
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
    /// Iterates over resolved subcases of `CaseIR` (filtered by `subcases` and `selection`),
    /// executing the inner DAG of `body` nodes per subcase while preserving shared `SolverCache`
    /// and `StateBag` outputs across iterations (§8.5).
    ForEachSubcase {
        #[serde(default)]
        subcases: Option<Vec<u32>>,
        #[serde(default = "default_subcase_selection")]
        selection: String,
        body: Vec<WorkflowNode>,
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
            Self::ForEachSubcase { .. } => "control.for_each_subcase",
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
    /// Creates an `OperatorRegistry` pre-populated with ALL built-in generic and fine-grained
    /// SOL operators (`core.echo`, `control.preflight`, `fem.*`, `pass.*`, `solver.*`, `io.*`,
    /// `control.commit_attempt`) (§8.5).
    pub fn with_builtins() -> Self {
        let mut reg = Self {
            operators: BTreeMap::new(),
        };
        let _ = reg.register(Arc::new(BuiltinEchoOperator));
        let _ = reg.register(Arc::new(BuiltinPreflightOperator));
        register_builtin_sol_operators(&mut reg);
        reg
    }

    /// Creates an `OperatorRegistry` pre-populated with all built-in operators.
    pub fn new() -> Self {
        Self::with_builtins()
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
            "control.for_each_subcase",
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
        let expects_external_session = spec
            .metadata
            .get("expects_external_session")
            .map(|v| v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        self.validate_for_tier_with_session(spec, target_tier, expects_external_session)
    }

    /// Validates `spec` against `target_tier`, optionally allowing an externally provided `ControlSession`.
    pub fn validate_for_tier_with_session(
        &self,
        spec: &WorkflowSpec,
        target_tier: ExecutionTier,
        has_initial_session: bool,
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

        let (topo_names, portable_ready) = self.validate_node_list(
            &spec.name,
            &spec.nodes,
            target_tier,
            has_initial_session,
        )?;

        Ok(WorkflowValidationReport {
            workflow_name: spec.name.clone(),
            tier: target_tier,
            node_count: spec.nodes.len(),
            topological_order: topo_names,
            portable_ready,
        })
    }

    fn validate_node_list(
        &self,
        scope_name: &str,
        nodes: &[WorkflowNode],
        target_tier: ExecutionTier,
        has_initial_session: bool,
    ) -> KernelResult<(Vec<String>, bool)> {
        if nodes.is_empty() {
            return Err(control_error(
                control_error_code::INVALID_WORKFLOW,
                format!("Workflow scope '{scope_name}' contains no nodes"),
            ));
        }

        // 1. Check unique node IDs and build index map.
        let mut id_to_idx: HashMap<&str, usize> = HashMap::with_capacity(nodes.len());
        for (i, node) in nodes.iter().enumerate() {
            if node.id.trim().is_empty() {
                return Err(control_error(
                    control_error_code::INVALID_WORKFLOW,
                    format!("Workflow node at index {i} in '{scope_name}' has an empty id"),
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
        let mut dag_ids = Vec::with_capacity(nodes.len());
        for node in nodes {
            let did = dag.add_node(DagNodeSpec::new(node.id.clone()))?;
            dag_ids.push(did);
        }
        for (i, node) in nodes.iter().enumerate() {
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
            .map(|id| nodes[id.0].id.clone())
            .collect();

        // 3. Validate each node's device, tier constraints, and Rust operator registration.
        let mut portable_ready = true;
        for node in nodes {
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
                WorkflowNodeKind::ForEachSubcase { body, .. } => {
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
                    let (_, body_portable) = self.validate_node_list(
                        &format!("{scope_name}::{}", node.id),
                        body,
                        target_tier,
                        true,
                    )?;
                    if !body_portable {
                        portable_ready = false;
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

        // Verify at least one model loader (or external session) appears before any session-operating node in Portable tier.
        if target_tier == ExecutionTier::Portable {
            let mut has_model = has_initial_session;
            for did in &topo_dag_ids {
                let node = &nodes[did.0];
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

        Ok((topo_names, portable_ready))
    }
}

/// Complete outcome produced by `PortableExecutor::execute` or `PortableExecutor::execute_on_session`.
#[derive(Debug, Clone)]
pub struct WorkflowRunReport {
    pub workflow_name: String,
    pub executed_nodes: Vec<String>,
    pub final_snapshot: SnapshotId,
    pub catalog: Option<ModelCatalog>,
    pub last_solve: Option<Arc<Sol101RunResult>>,
    pub last_sol103: Option<Arc<Sol103RunResult>>,
    pub last_sol105: Option<Arc<Sol105RunResult>>,
    pub last_sol106: Option<Arc<Sol106RunResult>>,
    pub last_sol108: Option<Arc<Sol108RunResult>>,
    pub last_sol109: Option<Arc<Sol109RunResult>>,
    pub last_sol111: Option<Arc<Sol111RunResult>>,
    pub last_sol112: Option<Arc<Sol112RunResult>>,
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

    /// Replays a frozen standalone `WorkflowSpec` completely in pure Rust (honoring `Budget` & `CancellationToken`).
    pub fn execute(
        &self,
        spec: &WorkflowSpec,
        base_dir: Option<&Path>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<WorkflowRunReport> {
        let validation = self
            .validator
            .validate_for_tier_with_session(spec, ExecutionTier::Portable, false)?;
        let mut owned_session: Option<ControlSession> = None;
        self.execute_impl(
            spec,
            &validation.topological_order,
            &mut owned_session,
            StateBag::new(),
            base_dir,
            cancel,
        )
    }

    /// Executes a frozen `WorkflowSpec` (such as an embedded canonical `sol_{101,103,105,106}.workflow.json`
    /// or user-frozen custom workflow) directly against a pre-loaded `ControlSession` (§8.5).
    pub fn execute_on_session(
        &self,
        session: &mut ControlSession,
        spec: &WorkflowSpec,
        base_dir: Option<&Path>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<WorkflowRunReport> {
        self.execute_on_session_with_state(session, spec, StateBag::new(), base_dir, cancel)
    }

    /// Executes a frozen `WorkflowSpec` directly against a pre-loaded `ControlSession` with
    /// pre-populated `StateBag` inputs (e.g., per-subcase candidate overrides or attempt ID).
    pub fn execute_on_session_with_state(
        &self,
        session: &mut ControlSession,
        spec: &WorkflowSpec,
        state_bag: StateBag,
        base_dir: Option<&Path>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<WorkflowRunReport> {
        let validation = self
            .validator
            .validate_for_tier_with_session(spec, ExecutionTier::Portable, true)?;

        let mut external_session = ExternalSessionRef::Borrowed(session);
        self.execute_impl_ref(
            spec,
            &validation.topological_order,
            &mut external_session,
            state_bag,
            base_dir,
            cancel,
            false,
        )
    }

    fn execute_impl(
        &self,
        spec: &WorkflowSpec,
        topological_order: &[String],
        owned_session: &mut Option<ControlSession>,
        state_bag: StateBag,
        base_dir: Option<&Path>,
        cancel: Option<&CancellationToken>,
    ) -> KernelResult<WorkflowRunReport> {
        let mut session_ref = ExternalSessionRef::Owned(owned_session.take());
        let report = self.execute_impl_ref(
            spec,
            topological_order,
            &mut session_ref,
            state_bag,
            base_dir,
            cancel,
            true,
        );
        if let ExternalSessionRef::Owned(s) = session_ref {
            *owned_session = s;
        }
        report
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_impl_ref(
        &self,
        spec: &WorkflowSpec,
        topological_order: &[String],
        session_ref: &mut ExternalSessionRef<'_>,
        mut state_bag: StateBag,
        base_dir: Option<&Path>,
        cancel: Option<&CancellationToken>,
        populate_standalone_report: bool,
    ) -> KernelResult<WorkflowRunReport> {
        let owned_token = CancellationToken::with_budget(&spec.budget);
        let tok = cancel.unwrap_or(&owned_token);

        if let Some(dir) = base_dir {
            state_bag.insert(
                SLOT_WORKFLOW_BASE_DIR,
                Arc::new(BaseDirArtifact(dir.to_path_buf())),
            );
        }

        let mut catalog: Option<ModelCatalog> = None;
        let mut last_solve: Option<Arc<Sol101RunResult>> = None;
        let mut target_evaluations = Vec::new();
        let mut probe = MemoryProbeSink::new();
        if populate_standalone_report {
            if let Some(s) = session_ref.as_ref() {
                if let Ok(c) = s.current_case() {
                    probe.set_external_ids(c.mesh.external_ids.clone());
                }
            }
        }
        let mut op_outputs: BTreeMap<String, serde_json::Value> = BTreeMap::new();
        let mut executed_nodes = Vec::with_capacity(topological_order.len());

        self.execute_nodes(
            &spec.nodes,
            topological_order,
            &spec.budget,
            session_ref,
            &mut state_bag,
            &mut catalog,
            &mut last_solve,
            &mut target_evaluations,
            &mut probe,
            &mut op_outputs,
            &mut executed_nodes,
            base_dir,
            tok,
            populate_standalone_report,
        )?;

        if last_solve.is_none() {
            if let Some(art) = state_bag.get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT) {
                last_solve = Some(Arc::clone(&art.0));
            }
        }
        let last_sol103 = state_bag
            .get::<Sol103ResultArtifact>(SLOT_SOL103_RESULT)
            .map(|a| Arc::clone(&a.0));
        let last_sol105 = state_bag
            .get::<Sol105ResultArtifact>(SLOT_SOL105_RESULT)
            .map(|a| Arc::clone(&a.0));
        let last_sol106 = state_bag
            .get::<Sol106ResultArtifact>(SLOT_SOL106_RESULT)
            .map(|a| Arc::clone(&a.0));
        let last_sol108 = state_bag
            .get::<Sol108ResultArtifact>(SLOT_SOL108_RESULT)
            .map(|a| Arc::clone(&a.0));
        let last_sol109 = state_bag
            .get::<Sol109ResultArtifact>(SLOT_SOL109_RESULT)
            .map(|a| Arc::clone(&a.0));
        let last_sol111 = state_bag
            .get::<Sol111ResultArtifact>(SLOT_SOL111_RESULT)
            .map(|a| Arc::clone(&a.0));
        let last_sol112 = state_bag
            .get::<Sol112ResultArtifact>(SLOT_SOL112_RESULT)
            .map(|a| Arc::clone(&a.0));

        let final_snapshot = session_ref
            .as_ref()
            .map(|s| s.current_snapshot_id())
            .unwrap_or(SnapshotId(0));
        if populate_standalone_report && catalog.is_none() {
            if let Some(s) = session_ref.as_ref() {
                catalog = Some(s.catalog()?);
            }
        }

        Ok(WorkflowRunReport {
            workflow_name: spec.name.clone(),
            executed_nodes,
            final_snapshot,
            catalog,
            last_solve,
            last_sol103,
            last_sol105,
            last_sol106,
            last_sol108,
            last_sol109,
            last_sol111,
            last_sol112,
            target_evaluations,
            probe,
            op_outputs,
            state_bag,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_nodes(
        &self,
        nodes: &[WorkflowNode],
        topological_order: &[String],
        budget: &Budget,
        session_ref: &mut ExternalSessionRef<'_>,
        state_bag: &mut StateBag,
        catalog: &mut Option<ModelCatalog>,
        last_solve: &mut Option<Arc<Sol101RunResult>>,
        target_evaluations: &mut Vec<TargetEvalReport>,
        probe: &mut MemoryProbeSink,
        op_outputs: &mut BTreeMap<String, serde_json::Value>,
        executed_nodes: &mut Vec<String>,
        base_dir: Option<&Path>,
        tok: &CancellationToken,
        populate_standalone_report: bool,
    ) -> KernelResult<()> {
        let node_map: HashMap<&str, &WorkflowNode> =
            nodes.iter().map(|n| (n.id.as_str(), n)).collect();

        for node_id in topological_order {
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
                    session_ref.set_owned(ControlSession::new(case)?.with_budget(budget.clone()));
                }
                WorkflowNodeKind::BuildBuiltinModel { spec: model_spec } => {
                    let case = build_builtin_case(model_spec)?;
                    probe.set_external_ids(case.mesh.external_ids.clone());
                    session_ref.set_owned(ControlSession::new(case)?.with_budget(budget.clone()));
                }
                WorkflowNodeKind::RegisterAlias {
                    entity_kind,
                    target,
                    alias,
                } => {
                    let s = session_ref.as_mut().expect("validated model loaded first");
                    s.register_alias(*entity_kind, target, alias.clone())?;
                }
                WorkflowNodeKind::ApplyMutation { mutation, message } => {
                    let s = session_ref.as_mut().expect("validated model loaded first");
                    s.apply_mutation(mutation.clone(), message.clone())?;
                }
                WorkflowNodeKind::SolveSol101 {
                    subcases,
                    default_config,
                } => {
                    let s = session_ref.as_mut().expect("validated model loaded first");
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
                        sc.write_to_sink("portable", 0, probe)?;
                    }
                    *last_solve = Some(res);
                }
                WorkflowNodeKind::EvaluateTarget { subcase_id, target } => {
                    let res = last_solve
                        .as_ref()
                        .or_else(|| {
                            state_bag
                                .get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
                                .map(|a| &a.0)
                        })
                        .ok_or_else(|| {
                            attach_node_context(
                                control_error(
                                    control_error_code::UNSOLVED_SNAPSHOT,
                                    "EvaluateTarget requires a prior SOL 101 solve",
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
                    let s = session_ref.as_ref().expect("validated model loaded first");
                    let res = last_solve
                        .as_ref()
                        .or_else(|| {
                            state_bag
                                .get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
                                .map(|a| &a.0)
                        })
                        .ok_or_else(|| {
                            attach_node_context(
                                control_error(
                                    control_error_code::UNSOLVED_SNAPSHOT,
                                    "ExportResults requires a prior SOL 101 solve",
                                ),
                                node,
                            )
                        })?;
                    let mesh = (*s.current_case()?.mesh).clone();
                    match format {
                        WorkflowExportFormat::MemoryProbe => {
                            for sc in res.subcases.values() {
                                sc.write_to_sink("portable", 0, probe)?;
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
                    let s = session_ref.as_ref().expect("validated model loaded first");
                    *catalog = Some(s.catalog()?);
                }
                WorkflowNodeKind::ForEachSubcase {
                    subcases,
                    selection,
                    body,
                } => {
                    let s = session_ref.as_ref().expect("validated model loaded first");
                    let case = s.current_case()?.clone();
                    let iterations =
                        resolve_subcase_iterations(&case, subcases.as_deref(), selection)
                            .map_err(|e| attach_node_context(e, node))?;

                    // Ensure a monotonic attempt_id is allocated if not already present.
                    let attempt_id = if let Some(existing) =
                        state_bag.get::<AttemptIdArtifact>(SLOT_SOL101_ATTEMPT_ID)
                    {
                        existing.attempt_id
                    } else {
                        let aid = s.allocate_attempt_id();
                        state_bag.insert(
                            SLOT_SOL101_ATTEMPT_ID,
                            Arc::new(AttemptIdArtifact {
                                attempt_id: aid,
                                start_instant: Instant::now(),
                            }),
                        );
                        aid
                    };

                    let (body_topo, _) = self.validator.validate_node_list(
                        &node.id,
                        body,
                        ExecutionTier::Portable,
                        true,
                    )?;

                    let mut _prof_loop =
                        kernel::profiler::ProfileScope::enter("workflow", "ForEachSubcase");
                    _prof_loop.set_counter("subcase_count", iterations.len() as f64);
                    let mut iter_summaries = Vec::with_capacity(iterations.len());
                    for (lc, preload_lc) in iterations {
                        tok.check()?;
                        state_bag.insert(
                            SLOT_ACTIVE_SUBCASE,
                            Arc::new(ActiveSubcaseArtifact {
                                subcase_id: lc.id,
                                load_case: lc.clone(),
                                preload_load_case: preload_lc,
                                attempt_id,
                                start_instant: Instant::now(),
                            }),
                        );
                        let mut iter_outputs = BTreeMap::new();
                        let mut iter_executed = Vec::new();
                        self.execute_nodes(
                            body,
                            &body_topo,
                            budget,
                            session_ref,
                            state_bag,
                            catalog,
                            last_solve,
                            target_evaluations,
                            probe,
                            &mut iter_outputs,
                            &mut iter_executed,
                            base_dir,
                            tok,
                            populate_standalone_report,
                        )?;
                        iter_summaries.push(serde_json::json!({
                            "subcase_id": lc.id,
                            "executed_nodes": iter_executed,
                            "outputs": iter_outputs,
                        }));
                    }
                    op_outputs.insert(
                        node.id.clone(),
                        serde_json::json!({
                            "selection": selection,
                            "iterations": iter_summaries,
                        }),
                    );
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
                        session: session_ref.as_mut(),
                        state_bag,
                        inputs,
                        params,
                        outputs,
                        cancel: tok,
                    };
                    let _prof_op = kernel::profiler::ProfileScope::enter("operator", op_id);
                    let val = op.execute(&mut ctx).map_err(|e| attach_node_context(e, node))?;
                    if op_id == "control.commit_attempt" {
                        if let Some(res_art) =
                            state_bag.get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
                        {
                            if populate_standalone_report {
                                for sc in res_art.0.subcases.values() {
                                    sc.write_to_sink("portable", 0, probe)?;
                                }
                            }
                            *last_solve = Some(Arc::clone(&res_art.0));
                        }
                    }
                    op_outputs.insert(node.id.clone(), val);
                }
                WorkflowNodeKind::PythonCallback { .. }
                | WorkflowNodeKind::DynamicControlFlow { .. } => {
                    unreachable!("rejected by WorkflowValidator::validate_for_tier(Portable)")
                }
            }

            executed_nodes.push(node.id.clone());
        }

        Ok(())
    }
}

enum ExternalSessionRef<'a> {
    Owned(Option<ControlSession>),
    Borrowed(&'a mut ControlSession),
}

impl<'a> ExternalSessionRef<'a> {
    fn as_ref(&self) -> Option<&ControlSession> {
        match self {
            Self::Owned(opt) => opt.as_ref(),
            Self::Borrowed(s) => Some(*s),
        }
    }

    fn as_mut(&mut self) -> Option<&mut ControlSession> {
        match self {
            Self::Owned(opt) => opt.as_mut(),
            Self::Borrowed(s) => Some(*s),
        }
    }

    fn set_owned(&mut self, session: ControlSession) {
        match self {
            Self::Owned(opt) => *opt = Some(session),
            Self::Borrowed(slot) => **slot = session,
        }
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
                    frequency_set_id: None,
                    dload_set_id: None,
                    sdamping_set_id: None,
                    loadset_id: None,
                    tstep_set_id: None,
                    nlparm_set_id: None,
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
                frequency_tables: BTreeMap::new(),
                table_d1s: BTreeMap::new(),
                darea_loads: Vec::new(),
                rload1s: Vec::new(),
                rload2s: Vec::new(),
                dload_combos: BTreeMap::new(),
                lseqs: Vec::new(),
                tabdmp1s: BTreeMap::new(),
                param_g: 0.0,
                param_w3: 0.0,
                param_w4: 0.0,
                tsteps: BTreeMap::new(),
                tload1s: Vec::new(),
                tload2s: Vec::new(),
                nlparms: BTreeMap::new(),
                nlgeom: false,
                contact_pairs: Vec::new(),
            };
            case.validate()?;
            Ok(case)
        }
        BuiltinModelSpec::DruckerPragerQuad4 {
            length,
            nx,
            ny,
            e,
            nu,
            cohesion,
            phi_deg,
            psi_deg,
            hardening,
            traction,
            plane_strain,
            thickness,
            units_tag,
        } => build_builtin_drucker_prager_case(
            *length,
            *nx,
            *ny,
            *e,
            *nu,
            *cohesion,
            *phi_deg,
            *psi_deg,
            *hardening,
            *traction,
            *plane_strain,
            *thickness,
            units_tag.clone(),
        ),
    }
}
