//! Thin Model Context Protocol (MCP) JSON-RPC 2.0 server over `crates/control`
//! (`docs/architecture.md` §2 & §8.3).
//!
//! Enforces single-line sequential execution (§8.3 #1) across an in-memory session
//! registry (`session_id -> ControlSession`), reserving multi-core Rayon parallelism
//! exclusively for individual solves under each session's `Budget`.

use std::collections::BTreeMap;
use std::io::{BufRead, Read, Write};
use std::path::Path;

use crate::diagnosis::{diagnose_tool_failure, AgentRecovery};
use control::{
    build_builtin_case, BuiltinModelSpec, ConstraintMethod, ControlProfiler, ControlSession,
    ExecutionTier, FreqResponseSubcaseResult, GoldenTarget, LinearSolverChoice, ModelMutation,
    PortableExecutor, PrecondChoice, Sol101ResultArtifact, Sol101RunResult, Sol103Config,
    Sol103RunResult, Sol105Config, Sol105RunResult, Sol106Config, Sol106RunResult, Sol108Config,
    Sol108RunResult, Sol109Config, Sol109RunResult, Sol111Config, Sol111RunResult, Sol112Config,
    Sol112RunResult, SolverPlanArtifact, StateBag, SubcaseSolveConfig, TransientSubcaseResult,
    WorkflowNode, WorkflowNodeKind, WorkflowSpec, SLOT_SOL101_RESULT,
};
use deck::{import_deck_path, DeckFormat, ImportOptions, ImportReport};
use kernel::session::{Budget, CancellationToken, SnapshotId};
use kernel::telemetry::{DiagnosticError, KernelResult, Suggestion};
use fem_ir::{AnalysisSequence, EquilibriumMetrics, SolutionType};
use serde_json::{json, Map, Value};

/// MCP protocol version advertised during `initialize`.
pub const MCP_PROTOCOL_VERSION: &str = "2024-11-05";

/// MCP server name advertised in `serverInfo`.
pub const MCP_SERVER_NAME: &str = "rustulation-mcp";

/// Error domain owned by `crates/mcp`.
pub const DOMAIN_MCP: &str = "mcp";

/// Maximum byte length allowed for a single JSON-RPC stdio request line (16 MiB).
pub const MAX_STDIO_LINE_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of concurrent active sessions held in RAM by one `McpServer`.
pub const MAX_CONCURRENT_SESSIONS: usize = 64;

/// Canonical list of all tools exposed by `rustulation-mcp`.
pub const TOOL_NAMES: &[&str] = &[
    "load_deck",
    "preflight",
    "catalog",
    "solve",
    "last_failed_attempt",
    "preview_mutation",
    "apply_mutation",
    "rollback",
    "snapshot_list",
    "evaluate_target",
    "query_history",
    "search_history",
    "close_session",
];

const JSONRPC_PARSE_ERROR: i64 = -32700;
const JSONRPC_INVALID_REQUEST: i64 = -32600;
const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
const JSONRPC_INVALID_PARAMS: i64 = -32602;

/// Sequential in-memory MCP JSON-RPC 2.0 server wrapping `control::ControlSession`s.
#[derive(Default)]
pub struct McpServer {
    sessions: BTreeMap<String, ControlSession>,
    initialized: bool,
}

impl McpServer {
    /// Creates an empty `McpServer` with no active sessions.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of currently active sessions in RAM.
    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Returns the active session IDs in sorted order.
    pub fn session_ids(&self) -> Vec<String> {
        self.sessions.keys().cloned().collect()
    }

    /// Returns whether the MCP `initialize` handshake has completed.
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Runs a blocking newline-delimited JSON-RPC 2.0 stdio loop.
    ///
    /// Reads one JSON-RPC message per line from `reader` (capped at
    /// `MAX_STDIO_LINE_BYTES` = 16 MiB per line to prevent unbounded memory growth),
    /// executes it sequentially, and writes JSON-RPC responses (newline-delimited)
    /// to `writer`. Notifications and blank lines emit no output. Never writes
    /// non-JSON-RPC output to `writer`.
    pub fn serve_stdio<R: BufRead, W: Write>(
        &mut self,
        mut reader: R,
        mut writer: W,
    ) -> std::io::Result<()> {
        let mut buf = Vec::new();
        loop {
            buf.clear();
            let limit = (MAX_STDIO_LINE_BYTES + 1) as u64;
            let bytes = reader.by_ref().take(limit).read_until(b'\n', &mut buf)?;
            if bytes == 0 {
                break;
            }
            if buf.len() > MAX_STDIO_LINE_BYTES {
                // Drain remaining bytes of this oversized line until '\n' or EOF without buffering.
                if !buf.ends_with(b"\n") {
                    loop {
                        let avail = reader.fill_buf()?;
                        if avail.is_empty() {
                            break;
                        }
                        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
                            reader.consume(pos + 1);
                            break;
                        }
                        let n = avail.len();
                        reader.consume(n);
                    }
                }
                let resp = jsonrpc_error(
                    Value::Null,
                    JSONRPC_INVALID_REQUEST,
                    format!(
                        "JSON-RPC request line exceeds maximum allowed size of {} bytes",
                        MAX_STDIO_LINE_BYTES
                    ),
                    None,
                )
                .to_string();
                writer.write_all(resp.as_bytes())?;
                writer.write_all(b"\n")?;
                writer.flush()?;
                continue;
            }
            let line = match String::from_utf8(std::mem::take(&mut buf)) {
                Ok(s) => s,
                Err(err) => {
                    let resp = jsonrpc_error(
                        Value::Null,
                        JSONRPC_PARSE_ERROR,
                        format!("Invalid UTF-8 in JSON-RPC request line: {err}"),
                        None,
                    )
                    .to_string();
                    writer.write_all(resp.as_bytes())?;
                    writer.write_all(b"\n")?;
                    writer.flush()?;
                    continue;
                }
            };
            if let Some(response) = self.handle_line(&line) {
                writer.write_all(response.as_bytes())?;
                writer.write_all(b"\n")?;
                writer.flush()?;
            }
        }
        Ok(())
    }

    /// Handles a single newline-delimited JSON-RPC 2.0 request line.
    ///
    /// Returns `None` for blank lines and JSON-RPC notifications (messages without `id`).
    pub fn handle_line(&mut self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let parsed: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(err) => {
                let resp = jsonrpc_error(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    format!("JSON parse error: {err}"),
                    None,
                );
                return Some(resp.to_string());
            }
        };
        self.handle_value(parsed).map(|v| v.to_string())
    }

    /// Handles a parsed JSON-RPC 2.0 request `Value`.
    pub fn handle_value(&mut self, req: Value) -> Option<Value> {
        let obj = match req.as_object() {
            Some(o) => o,
            None => {
                return Some(jsonrpc_error(
                    Value::Null,
                    JSONRPC_INVALID_REQUEST,
                    "JSON-RPC request must be a JSON object",
                    None,
                ));
            }
        };

        let id = obj.get("id").cloned();
        let is_notification = id.is_none();

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(jsonrpc_error(
                id.unwrap_or(Value::Null),
                JSONRPC_INVALID_REQUEST,
                "Invalid JSON-RPC version: expected \"2.0\"",
                None,
            ));
        }

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return Some(jsonrpc_error(
                id.unwrap_or(Value::Null),
                JSONRPC_INVALID_REQUEST,
                "Missing or non-string JSON-RPC \"method\"",
                None,
            ));
        };

        let params = obj.get("params").cloned().unwrap_or(Value::Null);

        // Notifications produce no JSON-RPC response per spec.
        if is_notification {
            if method == "notifications/initialized" {
                self.initialized = true;
            }
            return None;
        }

        let req_id = id.expect("checked is_some above");
        let resp = match method {
            "initialize" => {
                self.initialized = true;
                jsonrpc_result(
                    req_id,
                    json!({
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {
                            "tools": {
                                "listChanged": false
                            }
                        },
                        "serverInfo": {
                            "name": MCP_SERVER_NAME,
                            "version": env!("CARGO_PKG_VERSION")
                        }
                    }),
                )
            }
            "notifications/initialized" => {
                // Defensive: if a client erroneously sends an `id`, reply with empty object.
                self.initialized = true;
                jsonrpc_result(req_id, json!({}))
            }
            "ping" => jsonrpc_result(req_id, json!({})),
            "tools/list" => jsonrpc_result(req_id, json!({ "tools": tool_definitions() })),
            "tools/call" => self.handle_tools_call(req_id, params),
            other => jsonrpc_error(
                req_id,
                JSONRPC_METHOD_NOT_FOUND,
                format!("Method not found: '{other}'"),
                None,
            ),
        };
        Some(resp)
    }

    fn handle_tools_call(&mut self, req_id: Value, params: Value) -> Value {
        let Some(params_obj) = params.as_object() else {
            return jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "tools/call params must be an object containing 'name'",
                None,
            );
        };

        let Some(tool_name) = params_obj.get("name").and_then(Value::as_str) else {
            return jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                "tools/call params missing string field 'name'",
                None,
            );
        };

        if !TOOL_NAMES.contains(&tool_name) {
            return jsonrpc_error(
                req_id,
                JSONRPC_INVALID_PARAMS,
                format!("Unknown tool: '{tool_name}'"),
                Some(json!({ "available_tools": TOOL_NAMES })),
            );
        }

        let args_map = match params_obj.get("arguments") {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(m)) => m.clone(),
            Some(_) => {
                return jsonrpc_error(
                    req_id,
                    JSONRPC_INVALID_PARAMS,
                    "tools/call 'arguments' must be a JSON object when provided",
                    None,
                );
            }
        };

        let outcome = match tool_name {
            "load_deck" => self.tool_load_deck(&args_map),
            "preflight" => self.tool_preflight(&args_map),
            "catalog" => self.tool_catalog(&args_map),
            "solve" => self.tool_solve(&args_map),
            "last_failed_attempt" => self.tool_last_failed_attempt(&args_map),
            "preview_mutation" => self.tool_preview_mutation(&args_map),
            "apply_mutation" => self.tool_apply_mutation(&args_map),
            "rollback" => self.tool_rollback(&args_map),
            "snapshot_list" => self.tool_snapshot_list(&args_map),
            "evaluate_target" => self.tool_evaluate_target(&args_map),
            "query_history" => self.tool_query_history(&args_map),
            "search_history" => self.tool_search_history(&args_map),
            "close_session" => self.tool_close_session(&args_map),
            _ => unreachable!("tool_name verified against TOOL_NAMES"),
        };

        match outcome {
            Ok(payload) => jsonrpc_result(req_id, mcp_tool_ok(payload)),
            Err(diag) => {
                let sess_ref = args_map
                    .get("session_id")
                    .and_then(Value::as_str)
                    .and_then(|sid| self.sessions.get(sid));
                let active = self.session_ids();
                let recovery = diagnose_tool_failure(tool_name, &args_map, &diag, sess_ref, &active);
                jsonrpc_result(req_id, mcp_tool_err_with_recovery(diag, recovery))
            }
        }
    }

    fn get_session<'a, 'b>(
        &'a self,
        args: &'b Map<String, Value>,
    ) -> KernelResult<(&'b str, &'a ControlSession)> {
        let sid = require_str(args, "session_id")?;
        let sess = self.sessions.get(sid).ok_or_else(|| {
            mcp_error(
                "SESSION_NOT_FOUND",
                format!("Session '{sid}' does not exist"),
            )
            .with_context_str("session_id", sid)
            .with_context("active_sessions", json!(self.session_ids()))
            .with_suggestion(Suggestion::new(
                "load_deck",
                "Call load_deck first or use an active session_id",
            ))
        })?;
        Ok((sid, sess))
    }

    fn get_session_mut(
        &mut self,
        args: &Map<String, Value>,
    ) -> KernelResult<(String, &mut ControlSession)> {
        let sid = require_str(args, "session_id")?.to_string();
        if !self.sessions.contains_key(&sid) {
            return Err(mcp_error(
                "SESSION_NOT_FOUND",
                format!("Session '{sid}' does not exist"),
            )
            .with_context_str("session_id", &sid)
            .with_context("active_sessions", json!(self.session_ids()))
            .with_suggestion(Suggestion::new(
                "load_deck",
                "Call load_deck first or use an active session_id",
            )));
        }
        let sess = self.sessions.get_mut(&sid).expect("checked contains_key");
        Ok((sid, sess))
    }

    // ------------------------------------------------------------------------
    // Tool 1: load_deck
    // ------------------------------------------------------------------------
    fn tool_load_deck(&mut self, args: &Map<String, Value>) -> KernelResult<Value> {
        if self.sessions.len() >= MAX_CONCURRENT_SESSIONS {
            return Err(mcp_error(
                "SESSION_LIMIT_EXCEEDED",
                format!(
                    "Maximum concurrent session limit ({MAX_CONCURRENT_SESSIONS}) reached; close an existing session before loading a new deck"
                ),
            )
            .with_context("max_sessions", json!(MAX_CONCURRENT_SESSIONS))
            .with_context("active_session_count", json!(self.sessions.len()))
            .with_suggestion(Suggestion::new(
                "close_session",
                "Call close_session on an unused session_id to free a slot",
            )));
        }

        let path_opt = optional_str(args, "path")?;
        let preset_opt = args.get("preset").filter(|v| !v.is_null());
        let builtin_opt = args.get("builtin").filter(|v| !v.is_null());

        let source_count = usize::from(path_opt.is_some())
            + usize::from(preset_opt.is_some())
            + usize::from(builtin_opt.is_some());
        if source_count == 0 {
            return Err(mcp_error(
                "INVALID_ARGUMENT",
                "load_deck requires one of 'path', 'preset', or 'builtin'",
            )
            .with_suggestion(Suggestion::new(
                "provide_model_source",
                "Pass 'path' (e.g. model.bdf/.inp) or 'preset' ('uniaxial_quad4' | 'drucker_prager_quad4')",
            )));
        }
        if source_count > 1 {
            return Err(mcp_error(
                "INVALID_ARGUMENT",
                "load_deck accepts only one of 'path', 'preset', or 'builtin' at a time",
            ));
        }

        let (mut case, import_report_summary) = if let Some(path_str) = path_opt {
            let format_override = match optional_str(args, "format")? {
                Some(fmt) => Some(parse_deck_format(fmt)?),
                None => None,
            };
            let (case, report) = import_deck_path(
                Path::new(path_str),
                format_override,
                &ImportOptions::default(),
            )
            .map_err(|e| e.to_diagnostic())?;
            (case, summarize_import_report(&report))
        } else if let Some(builtin_val) = builtin_opt {
            let spec: BuiltinModelSpec = serde_json::from_value(builtin_val.clone()).map_err(|e| {
                mcp_error(
                    "INVALID_ARGUMENT",
                    format!("Invalid 'builtin' BuiltinModelSpec: {e}"),
                )
            })?;
            let case = build_builtin_case(&spec)?;
            let summary = json!({
                "source_format": "builtin_preset",
                "spec": spec,
                "lossless": true,
                "can_solve": true,
                "warnings": [],
            });
            (case, summary)
        } else {
            let preset_val = preset_opt.expect("checked source_count == 1");
            let spec = parse_builtin_preset(preset_val, args.get("preset_params"))?;
            let case = build_builtin_case(&spec)?;
            let summary = json!({
                "source_format": "builtin_preset",
                "spec": spec,
                "lossless": true,
                "can_solve": true,
                "warnings": [],
            });
            (case, summary)
        };

        if let Some(units) = optional_str(args, "units_tag")? {
            case.mesh_mut().units_tag = Some(units.to_string());
        }

        let max_threads = optional_usize(args, "max_threads")?.unwrap_or(2).max(1);
        let max_memory_mb = optional_u64(args, "max_memory_mb")?;
        let max_wall_ms = optional_u64(args, "max_wall_ms")?;
        let budget = Budget {
            max_threads,
            max_memory_mb,
            max_wall_ms,
            ..Budget::default()
        };

        let mut session = ControlSession::new(case)?.with_budget(budget);
        let mut sqlite_attached = false;
        if let Some(db_path) = optional_str(args, "sqlite_path")? {
            session.attach_sqlite_store(Path::new(db_path))?;
            sqlite_attached = true;
        }

        let session_id = match optional_str(args, "session_id")? {
            Some(custom) => {
                if custom.trim().is_empty() {
                    return Err(mcp_error(
                        "INVALID_ARGUMENT",
                        "'session_id' must be non-empty when provided",
                    ));
                }
                if self.sessions.contains_key(custom) {
                    return Err(mcp_error(
                        "DUPLICATE_SESSION_ID",
                        format!("Session '{custom}' already exists"),
                    )
                    .with_context_str("session_id", custom));
                }
                custom.to_string()
            }
            None => session.session_id().to_string(),
        };

        let internal_session_id = session.session_id().to_string();
        let snapshot_id = session.current_snapshot_id().0;
        let sol_type = session.current_case()?.sol_type;
        let catalog = session.catalog()?;

        self.sessions.insert(session_id.clone(), session);

        Ok(json!({
            "session_id": session_id,
            "internal_session_id": internal_session_id,
            "snapshot_id": snapshot_id,
            "sol_type": sol_type,
            "sqlite_attached": sqlite_attached,
            "import_report": import_report_summary,
            "catalog": catalog,
        }))
    }

    // ------------------------------------------------------------------------
    // Tool 2: preflight
    // ------------------------------------------------------------------------
    fn tool_preflight(&self, args: &Map<String, Value>) -> KernelResult<Value> {
        let (_sid, session) = self.get_session(args)?;
        let report = session.preflight()?;
        serde_json::to_value(&report).map_err(|e| {
            mcp_error(
                "SERIALIZATION_ERROR",
                format!("Failed to serialize PreflightReport: {e}"),
            )
        })
    }

    // ------------------------------------------------------------------------
    // Tool 3: catalog
    // ------------------------------------------------------------------------
    fn tool_catalog(&self, args: &Map<String, Value>) -> KernelResult<Value> {
        let (_sid, session) = self.get_session(args)?;
        let catalog = session.catalog()?;
        serde_json::to_value(&catalog).map_err(|e| {
            mcp_error(
                "SERIALIZATION_ERROR",
                format!("Failed to serialize ModelCatalog: {e}"),
            )
        })
    }

    // ------------------------------------------------------------------------
    // Tool 4: solve (SOL 101 / 103 / 105 / 106 / 108 / 111 / 109 / 112 + solver="auto" + opt-in profile)
    // ------------------------------------------------------------------------
    fn tool_solve(&mut self, args: &Map<String, Value>) -> KernelResult<Value> {
        let enable_profile = optional_bool(args, "profile")?.unwrap_or(false);
        let trace_path = optional_str(args, "trace_path")?.map(str::to_string);
        let profiler = enable_profile.then(ControlProfiler::with_defaults);
        let _prof_guard = profiler.as_ref().map(|p| p.activate());

        let (sid, session) = self.get_session_mut(args)?;
        let sol_type = match args.get("sol").filter(|v| !v.is_null()) {
            Some(v) => parse_solution_type(v)?,
            None => session.current_case()?.sol_type,
        };
        let subcases = optional_u32_vec(args, "subcases")?;
        let cancel = CancellationToken::with_budget(session.budget());

        let is_auto_solver = args
            .get("solver")
            .and_then(Value::as_str)
            .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "auto" | "solver.auto"));

        let mut out = match sol_type {
            SolutionType::Static101 if is_auto_solver => {
                let prefer_iter = optional_bool(args, "prefer_iterative")?.unwrap_or(false);
                let det = optional_bool(args, "deterministic")?.unwrap_or(false);
                let tol = optional_f64(args, "tol")?.unwrap_or(1e-10);
                let max_iters = optional_usize(args, "max_iters")?.unwrap_or(2000);
                let allow_ooc = optional_bool(args, "allow_ooc")?.unwrap_or(false);
                let auto_spec = WorkflowSpec {
                    schema_version: "1.0".to_string(),
                    name: "mcp_sol101_auto".to_string(),
                    tier: ExecutionTier::Portable,
                    budget: session.budget().clone(),
                    nodes: vec![
                        WorkflowNode::new(
                            "for_each_subcase",
                            WorkflowNodeKind::ForEachSubcase {
                                subcases: subcases.clone(),
                                selection: "static".to_string(),
                                body: vec![
                                    WorkflowNode::new(
                                        "assemble",
                                        WorkflowNodeKind::OpInvocation {
                                            op_id: "fem.assemble_linear".to_string(),
                                            inputs: BTreeMap::new(),
                                            outputs: BTreeMap::from([(
                                                "physical".to_string(),
                                                "sol.physical".to_string(),
                                            )]),
                                            params: json!({}),
                                        },
                                    ),
                                    WorkflowNode::new(
                                        "pass_apply",
                                        WorkflowNodeKind::OpInvocation {
                                            op_id: "pass.apply".to_string(),
                                            inputs: BTreeMap::from([(
                                                "physical".to_string(),
                                                "sol.physical".to_string(),
                                            )]),
                                            outputs: BTreeMap::from([(
                                                "algebraic".to_string(),
                                                "sol.algebraic".to_string(),
                                            )]),
                                            params: json!({ "pass": "elimination" }),
                                        },
                                    )
                                    .depends_on("assemble"),
                                    WorkflowNode::new(
                                        "auto_solve",
                                        WorkflowNodeKind::OpInvocation {
                                            op_id: "solver.auto".to_string(),
                                            inputs: BTreeMap::from([
                                                ("physical".to_string(), "sol.physical".to_string()),
                                                ("algebraic".to_string(), "sol.algebraic".to_string()),
                                            ]),
                                            outputs: BTreeMap::from([
                                                ("plan".to_string(), "solver.plan".to_string()),
                                                ("solution".to_string(), "sol.solution".to_string()),
                                            ]),
                                            params: json!({
                                                "tol": tol,
                                                "max_iters": max_iters,
                                                "deterministic": det,
                                                "prefer_iterative": prefer_iter,
                                                "allow_ooc": allow_ooc,
                                            }),
                                        },
                                    )
                                    .depends_on("pass_apply"),
                                    WorkflowNode::new(
                                        "pass_recover",
                                        WorkflowNodeKind::OpInvocation {
                                            op_id: "pass.recover".to_string(),
                                            inputs: BTreeMap::from([
                                                ("physical".to_string(), "sol.physical".to_string()),
                                                ("algebraic".to_string(), "sol.algebraic".to_string()),
                                                ("solution".to_string(), "sol.solution".to_string()),
                                            ]),
                                            outputs: BTreeMap::from([(
                                                "displacement".to_string(),
                                                "sol.displacement".to_string(),
                                            )]),
                                            params: json!({ "mode": "displacement" }),
                                        },
                                    )
                                    .depends_on("auto_solve"),
                                    WorkflowNode::new(
                                        "recover_fields",
                                        WorkflowNodeKind::OpInvocation {
                                            op_id: "fem.recover_fields".to_string(),
                                            inputs: BTreeMap::from([
                                                ("physical".to_string(), "sol.physical".to_string()),
                                                ("algebraic".to_string(), "sol.algebraic".to_string()),
                                                ("displacement".to_string(), "sol.displacement".to_string()),
                                            ]),
                                            outputs: BTreeMap::from([(
                                                "subcase_result".to_string(),
                                                "sol.subcase_result".to_string(),
                                            )]),
                                            params: json!({}),
                                        },
                                    )
                                    .depends_on("pass_recover"),
                                ],
                            },
                        ),
                        WorkflowNode::new(
                            "commit",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "control.commit_attempt".to_string(),
                                inputs: BTreeMap::new(),
                                outputs: BTreeMap::from([(
                                    "result".to_string(),
                                    SLOT_SOL101_RESULT.to_string(),
                                )]),
                                params: json!({ "sol_type": "sol_101" }),
                            },
                        )
                        .depends_on("for_each_subcase"),
                    ],
                    metadata: BTreeMap::new(),
                };
                let executor = PortableExecutor::new();
                let wf_rep = executor.execute_on_session_with_state(
                    session,
                    &auto_spec,
                    StateBag::new(),
                    None,
                    Some(&cancel),
                )?;
                let res = wf_rep
                    .state_bag
                    .get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
                    .ok_or_else(|| mcp_error("SOLVE_FAILED", "Auto SOL 101 did not commit result"))?
                    .0
                    .clone();
                let mut summary = summarize_sol101_result(&sid, session.current_snapshot_id(), &res);
                if let Some(plan) = wf_rep.state_bag.get::<SolverPlanArtifact>("solver.plan") {
                    if let Some(obj) = summary.as_object_mut() {
                        obj.insert(
                            "auto_solver_plan".to_string(),
                            serde_json::to_value(&plan.0).unwrap_or(Value::Null),
                        );
                    }
                }
                summary
            }
            SolutionType::Static101 => {
                let overrides = build_sol101_override_configs(session, args, subcases.as_deref())?;
                let res = session.solve_sol101_with_configs(
                    subcases.as_deref(),
                    overrides.as_ref(),
                    Some(&cancel),
                )?;
                summarize_sol101_result(&sid, session.current_snapshot_id(), &res)
            }
            SolutionType::NormalModes103 => {
                let cfg = build_sol103_config(args)?;
                let res = session.solve_sol103(subcases.as_deref(), cfg.as_ref(), Some(&cancel))?;
                summarize_sol103_result(&sid, session.current_snapshot_id(), &res)
            }
            SolutionType::LinearBuckling105 => {
                let cfg = build_sol105_config(args)?;
                let res = session.solve_sol105(subcases.as_deref(), cfg.as_ref(), Some(&cancel))?;
                summarize_sol105_result(&sid, session.current_snapshot_id(), &res)
            }
            SolutionType::NonlinearStatic106 => {
                let mut cfg = build_sol106_config(args)?;
                if let Some(ids) = subcases.as_deref() {
                    let [id] = ids else {
                        return Err(mcp_error("INVALID_ARGUMENT", "SOL 106 requires one terminal step or independent subcase"));
                    };
                    let config = cfg.get_or_insert_with(Sol106Config::default);
                    if config.subcase_id.is_some_and(|other| other != *id) {
                        return Err(mcp_error("INVALID_ARGUMENT", "Conflicting SOL 106 subcase selections"));
                    }
                    config.subcase_id = Some(*id);
                }
                let res = session.solve_sol106(cfg.as_ref(), Some(&cancel))?;
                summarize_sol106_result(&sid, session.current_snapshot_id(), &res)
            }
            SolutionType::DirectFreqResponse108 => {
                let cfg = build_sol108_config(args)?;
                let res = session.solve_sol108(subcases.as_deref(), cfg.as_ref(), Some(&cancel))?;
                summarize_sol108_result(&sid, session.current_snapshot_id(), &res)
            }
            SolutionType::ModalFreqResponse111 => {
                let cfg = build_sol111_config(args)?;
                let res = session.solve_sol111(subcases.as_deref(), cfg.as_ref(), Some(&cancel))?;
                summarize_sol111_result(&sid, session.current_snapshot_id(), &res)
            }
            SolutionType::DirectTransient109 => {
                let cfg = build_sol109_config(args)?;
                let res = session.solve_sol109(subcases.as_deref(), cfg.as_ref(), Some(&cancel))?;
                summarize_sol109_result(&sid, session.current_snapshot_id(), &res)
            }
            SolutionType::ModalTransient112 => {
                let cfg = build_sol112_config(args)?;
                let res = session.solve_sol112(subcases.as_deref(), cfg.as_ref(), Some(&cancel))?;
                summarize_sol112_result(&sid, session.current_snapshot_id(), &res)
            }
        };

        drop(_prof_guard);
        if let Some(prof) = profiler {
            if let Some(path) = &trace_path {
                prof.write_chrome_trace(path)?;
            }
            let rep = prof.report_json();
            if let Some(obj) = out.as_object_mut() {
                obj.insert("profile_report".to_string(), rep);
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------
    // Tool 5: last_failed_attempt
    // ------------------------------------------------------------------------
    fn tool_last_failed_attempt(&self, args: &Map<String, Value>) -> KernelResult<Value> {
        let (sid, session) = self.get_session(args)?;
        let failed = session.last_failed_attempt();
        Ok(json!({
            "session_id": sid,
            "has_failed_attempt": failed.is_some(),
            "last_failed_attempt": failed,
        }))
    }

    // ------------------------------------------------------------------------
    // Tool 6: preview_mutation
    // ------------------------------------------------------------------------
    fn tool_preview_mutation(&self, args: &Map<String, Value>) -> KernelResult<Value> {
        let (_sid, session) = self.get_session(args)?;
        let mutation = parse_required_json::<ModelMutation>(args, "mutation")?;
        let preview = session.preview_mutation(&mutation)?;
        serde_json::to_value(&preview).map_err(|e| {
            mcp_error(
                "SERIALIZATION_ERROR",
                format!("Failed to serialize MutationPreview: {e}"),
            )
        })
    }

    // ------------------------------------------------------------------------
    // Tool 7: apply_mutation
    // ------------------------------------------------------------------------
    fn tool_apply_mutation(&mut self, args: &Map<String, Value>) -> KernelResult<Value> {
        let (sid, session) = self.get_session_mut(args)?;
        let mutation = parse_required_json::<ModelMutation>(args, "mutation")?;
        let message = optional_str(args, "message")?.unwrap_or("MCP apply_mutation");
        let base_snapshot_id = optional_u64(args, "base_snapshot_id")?;
        let branch_id = optional_str(args, "branch_id")?.map(str::to_string);

        let (new_snap, preview) = match base_snapshot_id {
            Some(base_id) => {
                session.apply_mutation_on(SnapshotId(base_id), branch_id, mutation, message)?
            }
            None => session.apply_mutation(mutation, message)?,
        };

        Ok(json!({
            "session_id": sid,
            "snapshot_id": new_snap.0,
            "versions": session.current_versions(),
            "preview": preview,
            "memory_usage": session.memory_usage(),
        }))
    }

    // ------------------------------------------------------------------------
    // Tool 8: rollback
    // ------------------------------------------------------------------------
    fn tool_rollback(&mut self, args: &Map<String, Value>) -> KernelResult<Value> {
        let (sid, session) = self.get_session_mut(args)?;
        let snap_id = require_u64(args, "snapshot_id")?;
        let restored = session.rollback(SnapshotId(snap_id))?;
        Ok(json!({
            "session_id": sid,
            "snapshot_id": restored.0,
            "versions": session.current_versions(),
            "memory_usage": session.memory_usage(),
        }))
    }

    // ------------------------------------------------------------------------
    // Tool 9: snapshot_list
    // ------------------------------------------------------------------------
    fn tool_snapshot_list(&self, args: &Map<String, Value>) -> KernelResult<Value> {
        let (sid, session) = self.get_session(args)?;
        let tree = session.tree();
        let current_id = tree.current_id();
        let lineage: Vec<u64> = tree
            .lineage(current_id)?
            .into_iter()
            .map(|id| id.0)
            .collect();

        let snapshots: Vec<Value> = tree
            .snapshot_ids()
            .iter()
            .filter_map(|&id| tree.get(id))
            .map(|node| {
                json!({
                    "snapshot_id": node.id.0,
                    "parent_id": node.parent_id.map(|p| p.0),
                    "branch_id": node.branch_id,
                    "message": node.message,
                    "created_at_ms": node.created_at_ms,
                    "pinned": node.pinned,
                    "retention": node.retention,
                    "state": node.state,
                    "is_current": node.id == current_id,
                    "has_result": node.last_result.is_some(),
                    "versions": node.versions,
                    "tags": node.tags,
                })
            })
            .collect();

        Ok(json!({
            "session_id": sid,
            "current_snapshot_id": current_id.0,
            "lineage": lineage,
            "memory_usage": session.memory_usage(),
            "snapshots": snapshots,
        }))
    }

    // ------------------------------------------------------------------------
    // Tool 10: evaluate_target
    // ------------------------------------------------------------------------
    fn tool_evaluate_target(&self, args: &Map<String, Value>) -> KernelResult<Value> {
        let (_sid, session) = self.get_session(args)?;
        let target = parse_required_json::<GoldenTarget>(args, "target")?;
        let subcase_id = optional_u32(args, "subcase_id")?;
        let step_id = optional_u32(args, "step_id")?.unwrap_or(0);
        let report = session.evaluate_target_for_step(&target, subcase_id, step_id)?;
        serde_json::to_value(&report).map_err(|e| {
            mcp_error(
                "SERIALIZATION_ERROR",
                format!("Failed to serialize TargetEvalReport: {e}"),
            )
        })
    }

    // ------------------------------------------------------------------------
    // Tool 11: query_history
    // ------------------------------------------------------------------------
    fn tool_query_history(&self, args: &Map<String, Value>) -> KernelResult<Value> {
        let (sid, session) = self.get_session(args)?;
        let Some(store) = session.sqlite_store() else {
            return Err(sqlite_not_attached_error(sid));
        };

        let table = optional_str(args, "table")?.unwrap_or("all");
        let kind_filter = optional_str(args, "kind")?;
        let limit = optional_usize(args, "limit")?;
        let db_sid = session.session_id();

        let mut out = Map::new();
        out.insert("session_id".to_string(), json!(sid));
        out.insert("internal_session_id".to_string(), json!(db_sid));
        out.insert("table".to_string(), json!(table));

        match table {
            "all" => {
                let interactions = cap_tail(store.query_interactions(db_sid, kind_filter)?, limit);
                let snapshots = cap_tail(store.query_snapshots(db_sid)?, limit);
                let mutations = cap_tail(store.query_mutations(db_sid)?, limit);
                let evaluations = cap_tail(store.query_evaluations(db_sid)?, limit);
                let events = cap_tail(store.query_events(db_sid, kind_filter)?, limit);
                out.insert("interactions".to_string(), json!(interactions));
                out.insert("snapshots".to_string(), json!(snapshots));
                out.insert("mutations".to_string(), json!(mutations));
                out.insert("evaluations".to_string(), json!(evaluations));
                out.insert("events".to_string(), json!(events));
            }
            "interactions" => {
                let rows = cap_tail(store.query_interactions(db_sid, kind_filter)?, limit);
                out.insert("interactions".to_string(), json!(rows));
            }
            "snapshots" => {
                let rows = cap_tail(store.query_snapshots(db_sid)?, limit);
                out.insert("snapshots".to_string(), json!(rows));
            }
            "mutations" => {
                let rows = cap_tail(store.query_mutations(db_sid)?, limit);
                out.insert("mutations".to_string(), json!(rows));
            }
            "evaluations" => {
                let rows = cap_tail(store.query_evaluations(db_sid)?, limit);
                out.insert("evaluations".to_string(), json!(rows));
            }
            "events" => {
                let rows = cap_tail(store.query_events(db_sid, kind_filter)?, limit);
                out.insert("events".to_string(), json!(rows));
            }
            "sessions" => {
                let rows = cap_tail(store.list_sessions()?, limit);
                out.insert("sessions".to_string(), json!(rows));
            }
            other => {
                return Err(mcp_error(
                    "INVALID_ARGUMENT",
                    format!(
                        "Unknown history table '{other}' (expected one of: all, interactions, snapshots, mutations, evaluations, events, sessions)"
                    ),
                ));
            }
        }

        Ok(Value::Object(out))
    }

    // ------------------------------------------------------------------------
    // Tool 12: search_history (FTS5)
    // ------------------------------------------------------------------------
    fn tool_search_history(&self, args: &Map<String, Value>) -> KernelResult<Value> {
        let (sid, session) = self.get_session(args)?;
        let Some(store) = session.sqlite_store() else {
            return Err(sqlite_not_attached_error(sid));
        };

        let query = require_str(args, "query")?;
        let all_sessions = optional_bool(args, "all_sessions")?.unwrap_or(false);
        let limit = optional_usize(args, "limit")?;
        let db_sid = session.session_id();

        let mut hits = if all_sessions {
            store.search_interactions(query)?
        } else {
            store.search_interactions_for_session(db_sid, query)?
        };
        if let Some(max_hits) = limit {
            hits.truncate(max_hits);
        }

        Ok(json!({
            "session_id": sid,
            "internal_session_id": db_sid,
            "query": query,
            "all_sessions": all_sessions,
            "count": hits.len(),
            "hits": hits,
        }))
    }

    // ------------------------------------------------------------------------
    // Tool 13: close_session
    // ------------------------------------------------------------------------
    fn tool_close_session(&mut self, args: &Map<String, Value>) -> KernelResult<Value> {
        let sid = require_str(args, "session_id")?.to_string();
        if self.sessions.remove(&sid).is_none() {
            return Err(mcp_error(
                "SESSION_NOT_FOUND",
                format!("Session '{sid}' does not exist"),
            )
            .with_context_str("session_id", &sid)
            .with_context("active_sessions", json!(self.session_ids())));
        }
        Ok(json!({
            "session_id": sid,
            "closed": true,
            "remaining_sessions": self.sessions.len(),
        }))
    }
}

// ============================================================================
// JSON-RPC 2.0 & MCP Envelope Helpers
// ============================================================================

fn jsonrpc_result(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    })
}

fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>, data: Option<Value>) -> Value {
    let mut err_obj = Map::new();
    err_obj.insert("code".to_string(), json!(code));
    err_obj.insert("message".to_string(), json!(message.into()));
    if let Some(d) = data {
        err_obj.insert("data".to_string(), d);
    }
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": Value::Object(err_obj),
    })
}

fn mcp_tool_ok(payload: Value) -> Value {
    let text = serde_json::to_string_pretty(&payload).unwrap_or_else(|_| payload.to_string());
    json!({
        "content": [
            {
                "type": "text",
                "text": text,
            }
        ],
        "structuredContent": payload,
        "isError": false,
    })
}

fn mcp_tool_err_with_recovery(diag: DiagnosticError, recovery: Option<AgentRecovery>) -> Value {
    let mut diag_val = serde_json::to_value(&diag).unwrap_or_else(|_| {
        json!({
            "domain": diag.domain.as_str(),
            "code": diag.code.as_str(),
            "message": diag.message,
            "context": {},
            "cause": null,
            "suggestions": [],
        })
    });
    if let Some(rec) = recovery {
        if let Some(obj) = diag_val.as_object_mut() {
            obj.insert(
                "agent_recovery".to_string(),
                serde_json::to_value(&rec).unwrap_or(Value::Null),
            );
        }
    }
    let text = serde_json::to_string_pretty(&diag_val).unwrap_or_else(|_| diag_val.to_string());
    json!({
        "content": [
            {
                "type": "text",
                "text": text,
            }
        ],
        "structuredContent": diag_val,
        "isError": true,
    })
}

fn mcp_error(code: &str, message: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(DOMAIN_MCP, code, message)
}

fn sqlite_not_attached_error(session_id: &str) -> DiagnosticError {
    mcp_error(
        "SQLITE_NOT_ATTACHED",
        format!("Session '{session_id}' does not have an attached SQLite session store"),
    )
    .with_context_str("session_id", session_id)
    .with_suggestion(Suggestion::new(
        "attach_sqlite_store",
        "Pass 'sqlite_path' when calling load_deck to enable persistent SQLite history & FTS5 search",
    ))
}

// ============================================================================
// Argument Parsing & Config Builders
// ============================================================================

fn require_str<'a>(args: &'a Map<String, Value>, key: &str) -> KernelResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| mcp_error("INVALID_ARGUMENT", format!("Missing required string parameter '{key}'")))
}

fn optional_str<'a>(args: &'a Map<String, Value>, key: &str) -> KernelResult<Option<&'a str>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(mcp_error(
            "INVALID_ARGUMENT",
            format!("Parameter '{key}' must be a string"),
        )),
    }
}

fn optional_bool(args: &Map<String, Value>, key: &str) -> KernelResult<Option<bool>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(mcp_error(
            "INVALID_ARGUMENT",
            format!("Parameter '{key}' must be a boolean"),
        )),
    }
}

fn optional_f64(args: &Map<String, Value>, key: &str) -> KernelResult<Option<f64>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| mcp_error("INVALID_ARGUMENT", format!("Parameter '{key}' must be a number")))
            .map(Some),
    }
}

fn optional_u64(args: &Map<String, Value>, key: &str) -> KernelResult<Option<u64>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .ok_or_else(|| {
                mcp_error(
                    "INVALID_ARGUMENT",
                    format!("Parameter '{key}' must be a non-negative integer"),
                )
            })
            .map(Some),
    }
}

fn require_u64(args: &Map<String, Value>, key: &str) -> KernelResult<u64> {
    optional_u64(args, key)?.ok_or_else(|| {
        mcp_error(
            "INVALID_ARGUMENT",
            format!("Missing required non-negative integer parameter '{key}'"),
        )
    })
}

fn optional_u32(args: &Map<String, Value>, key: &str) -> KernelResult<Option<u32>> {
    match optional_u64(args, key)? {
        None => Ok(None),
        Some(v) => u32::try_from(v)
            .map(Some)
            .map_err(|_| mcp_error("INVALID_ARGUMENT", format!("Parameter '{key}' overflows u32"))),
    }
}

fn optional_usize(args: &Map<String, Value>, key: &str) -> KernelResult<Option<usize>> {
    match optional_u64(args, key)? {
        None => Ok(None),
        Some(v) => usize::try_from(v)
            .map(Some)
            .map_err(|_| mcp_error("INVALID_ARGUMENT", format!("Parameter '{key}' overflows usize"))),
    }
}

fn optional_u32_vec(args: &Map<String, Value>, key: &str) -> KernelResult<Option<Vec<u32>>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let raw = item.as_u64().ok_or_else(|| {
                    mcp_error(
                        "INVALID_ARGUMENT",
                        format!("Parameter '{key}' must be an array of non-negative integers"),
                    )
                })?;
                let id = u32::try_from(raw).map_err(|_| {
                    mcp_error("INVALID_ARGUMENT", format!("Element in '{key}' overflows u32"))
                })?;
                out.push(id);
            }
            Ok(Some(out))
        }
        Some(_) => Err(mcp_error(
            "INVALID_ARGUMENT",
            format!("Parameter '{key}' must be an array of integers"),
        )),
    }
}

fn optional_f64_vec(args: &Map<String, Value>, key: &str) -> KernelResult<Option<Vec<f64>>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let val = item.as_f64().ok_or_else(|| {
                    mcp_error(
                        "INVALID_ARGUMENT",
                        format!("Parameter '{key}' must be an array of numbers"),
                    )
                })?;
                out.push(val);
            }
            Ok(Some(out))
        }
        Some(_) => Err(mcp_error(
            "INVALID_ARGUMENT",
            format!("Parameter '{key}' must be an array of numbers"),
        )),
    }
}

fn parse_required_json<T: serde::de::DeserializeOwned>(
    args: &Map<String, Value>,
    key: &str,
) -> KernelResult<T> {
    let val = args
        .get(key)
        .filter(|v| !v.is_null())
        .ok_or_else(|| mcp_error("INVALID_ARGUMENT", format!("Missing required parameter '{key}'")))?;
    serde_json::from_value(val.clone()).map_err(|e| {
        mcp_error(
            "INVALID_ARGUMENT",
            format!("Invalid '{key}' payload: {e}"),
        )
    })
}

fn parse_deck_format(fmt: &str) -> KernelResult<DeckFormat> {
    match fmt.trim().to_ascii_lowercase().as_str() {
        "nastran_bdf" | "bdf" | "nastran" | "dat" => Ok(DeckFormat::NastranBdf),
        "abaqus_inp" | "inp" | "abaqus" => Ok(DeckFormat::AbaqusInp),
        "case_ir_json" | "json" | "caseir" => Ok(DeckFormat::CaseIrJson),
        other => Err(mcp_error(
            "INVALID_ARGUMENT",
            format!("Unknown deck format '{other}' (expected 'bdf', 'inp', or 'json')"),
        )),
    }
}

fn parse_builtin_preset(
    preset_val: &Value,
    preset_params: Option<&Value>,
) -> KernelResult<BuiltinModelSpec> {
    if preset_val.is_object() {
        return serde_json::from_value(preset_val.clone()).map_err(|e| {
            mcp_error("INVALID_ARGUMENT", format!("Invalid preset object: {e}"))
        });
    }
    let name = preset_val.as_str().ok_or_else(|| {
        mcp_error(
            "INVALID_ARGUMENT",
            "'preset' must be a preset name string or a BuiltinModelSpec object",
        )
    })?;
    let p = match preset_params {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => {
            return Err(mcp_error(
                "INVALID_ARGUMENT",
                "'preset_params' must be a JSON object when provided",
            ));
        }
    };

    match name.trim().to_ascii_lowercase().as_str() {
        "uniaxial_quad4" | "uniaxial" => Ok(BuiltinModelSpec::UniaxialQuad4 {
            length: optional_f64(&p, "length")?.unwrap_or(1.0),
            nx: optional_usize(&p, "nx")?.unwrap_or(4),
            ny: optional_usize(&p, "ny")?.unwrap_or(4),
            e: optional_f64(&p, "e")?.unwrap_or(210e9),
            nu: optional_f64(&p, "nu")?.unwrap_or(0.3),
            traction: optional_f64(&p, "traction")?.unwrap_or(1e6),
            thickness: optional_f64(&p, "thickness")?.unwrap_or(1.0),
            units_tag: optional_str(&p, "units_tag")?
                .map(str::to_string)
                .or_else(|| Some("SI".to_string())),
        }),
        "drucker_prager_quad4" | "drucker_prager" => Ok(BuiltinModelSpec::DruckerPragerQuad4 {
            length: optional_f64(&p, "length")?.unwrap_or(1.0),
            nx: optional_usize(&p, "nx")?.unwrap_or(2),
            ny: optional_usize(&p, "ny")?.unwrap_or(2),
            e: optional_f64(&p, "e")?.unwrap_or(1e4),
            nu: optional_f64(&p, "nu")?.unwrap_or(0.3),
            cohesion: optional_f64(&p, "cohesion")?.unwrap_or(10.0),
            phi_deg: optional_f64(&p, "phi_deg")?.unwrap_or(20.0),
            psi_deg: optional_f64(&p, "psi_deg")?.unwrap_or(10.0),
            hardening: optional_f64(&p, "hardening")?.unwrap_or(100.0),
            traction: optional_f64(&p, "traction")?.unwrap_or(20.0),
            plane_strain: optional_bool(&p, "plane_strain")?.unwrap_or(true),
            thickness: optional_f64(&p, "thickness")?.unwrap_or(1.0),
            units_tag: optional_str(&p, "units_tag")?
                .map(str::to_string)
                .or_else(|| Some("SI".to_string())),
        }),
        other => Err(mcp_error(
            "INVALID_ARGUMENT",
            format!(
                "Unknown builtin preset '{other}' (expected 'uniaxial_quad4' or 'drucker_prager_quad4')"
            ),
        )),
    }
}

fn parse_solution_type(val: &Value) -> KernelResult<SolutionType> {
    if let Some(num) = val.as_u64() {
        return match num {
            101 => Ok(SolutionType::Static101),
            103 => Ok(SolutionType::NormalModes103),
            105 => Ok(SolutionType::LinearBuckling105),
            106 => Ok(SolutionType::NonlinearStatic106),
            108 => Ok(SolutionType::DirectFreqResponse108),
            109 => Ok(SolutionType::DirectTransient109),
            111 => Ok(SolutionType::ModalFreqResponse111),
            112 => Ok(SolutionType::ModalTransient112),
            other => Err(mcp_error(
                "INVALID_ARGUMENT",
                format!("Unsupported SOL number {other} (expected 101, 103, 105, 106, 108, 109, 111, or 112)"),
            )),
        };
    }
    let s = val.as_str().ok_or_else(|| {
        mcp_error(
            "INVALID_ARGUMENT",
            "Parameter 'sol' must be a string or integer (101, 103, 105, 106, 108, 109, 111, 112)",
        )
    })?;
    match s.trim().to_ascii_lowercase().replace([' ', '-'], "_").as_str() {
        "101" | "sol101" | "sol_101" | "static101" | "static" => Ok(SolutionType::Static101),
        "103" | "sol103" | "sol_103" | "normalmodes103" | "normal_modes" | "modal" => {
            Ok(SolutionType::NormalModes103)
        }
        "105" | "sol105" | "sol_105" | "linearbuckling105" | "buckling" => {
            Ok(SolutionType::LinearBuckling105)
        }
        "106" | "sol106" | "sol_106" | "nonlinearstatic106" | "nonlinear" => {
            Ok(SolutionType::NonlinearStatic106)
        }
        "108" | "sol108" | "sol_108" | "directfreqresponse108" | "direct_freq_response"
        | "direct_freq" | "freq_direct" => Ok(SolutionType::DirectFreqResponse108),
        "109" | "sol109" | "sol_109" | "directtransient109" | "direct_transient"
        | "transient_direct" => Ok(SolutionType::DirectTransient109),
        "111" | "sol111" | "sol_111" | "modalfreqresponse111" | "modal_freq_response"
        | "modal_freq" | "freq_modal" => Ok(SolutionType::ModalFreqResponse111),
        "112" | "sol112" | "sol_112" | "modaltransient112" | "modal_transient"
        | "transient_modal" => Ok(SolutionType::ModalTransient112),
        other => Err(mcp_error(
            "INVALID_ARGUMENT",
            format!("Unsupported SOL '{other}' (expected 101, 103, 105, 106, 108, 109, 111, or 112)"),
        )),
    }
}

fn parse_precond_choice(s: &str) -> KernelResult<PrecondChoice> {
    match s.trim().to_ascii_lowercase().as_str() {
        "identity" | "none" | "precond.identity" => Ok(PrecondChoice::Identity),
        "jacobi" | "diag" | "precond.jacobi" => Ok(PrecondChoice::Jacobi),
        "ic0" | "precond.ic0" => Ok(PrecondChoice::Ic0),
        "ilu0" | "precond.ilu0" => Ok(PrecondChoice::Ilu0),
        "amg" | "sa_amg" | "precond.amg" => Ok(PrecondChoice::Amg),
        other => Err(mcp_error(
            "INVALID_ARGUMENT",
            format!("Unknown preconditioner '{other}' (expected identity, jacobi, ic0, ilu0, or amg)"),
        )),
    }
}

fn parse_constraint_method(
    val: &Value,
    penalty_alpha: Option<f64>,
    penalty_cond_warn_threshold: Option<f64>,
) -> KernelResult<ConstraintMethod> {
    if val.is_object() {
        return serde_json::from_value(val.clone()).map_err(|e| {
            mcp_error("INVALID_ARGUMENT", format!("Invalid 'constraint' object: {e}"))
        });
    }
    let s = val.as_str().ok_or_else(|| {
        mcp_error(
            "INVALID_ARGUMENT",
            "Parameter 'constraint' must be a string ('elimination' | 'penalty' | 'lagrange') or ConstraintMethod object",
        )
    })?;
    match s.trim().to_ascii_lowercase().as_str() {
        "elimination" | "elim" => Ok(ConstraintMethod::Elimination),
        "lagrange" | "lagrange_multiplier" => Ok(ConstraintMethod::Lagrange),
        "penalty" => Ok(ConstraintMethod::Penalty {
            alpha: penalty_alpha.unwrap_or(1e8),
            cond_warn_threshold: penalty_cond_warn_threshold.unwrap_or(1e10),
        }),
        other => Err(mcp_error(
            "INVALID_ARGUMENT",
            format!("Unknown constraint method '{other}' (expected elimination, penalty, or lagrange)"),
        )),
    }
}

fn parse_linear_solver_choice(
    val: &Value,
    tol: Option<f64>,
    max_iters: Option<usize>,
    restart: Option<usize>,
    precond: Option<PrecondChoice>,
) -> KernelResult<LinearSolverChoice> {
    if val.is_object() {
        return serde_json::from_value(val.clone()).map_err(|e| {
            mcp_error("INVALID_ARGUMENT", format!("Invalid 'solver' object: {e}"))
        });
    }
    let s = val.as_str().ok_or_else(|| {
        mcp_error(
            "INVALID_ARGUMENT",
            "Parameter 'solver' must be a string ('faer_llt' | 'faer_lu' | 'pcg' | 'minres' | 'gmres') or LinearSolverChoice object",
        )
    })?;
    LinearSolverChoice::from_plugin_id(
        s, tol.unwrap_or(1e-10), max_iters.unwrap_or(2000), restart.unwrap_or(50),
        precond.unwrap_or(PrecondChoice::Identity),
    ).map_err(|err| mcp_error("INVALID_ARGUMENT", err.to_string()))
}

fn build_sol101_override_configs(
    session: &ControlSession,
    args: &Map<String, Value>,
    subcases: Option<&[u32]>,
) -> KernelResult<Option<BTreeMap<u32, SubcaseSolveConfig>>> {
    let config_keys = [
        "recipe_id",
        "config",
        "constraint",
        "solver",
        "precond",
        "tol",
        "max_iters",
        "restart",
        "penalty_alpha",
        "penalty_cond_warn_threshold",
        "enable_auto_spc",
        "auto_spc_tol",
        "enable_local_rotation",
        "enable_scaling",
        "enable_reordering",
        "deterministic",
    ];
    let has_any_override = config_keys
        .iter()
        .any(|k| args.get(*k).is_some_and(|v| !v.is_null()));
    if !has_any_override {
        return Ok(None);
    }

    let mut cfg = if let Some(recipe_id) = optional_str(args, "recipe_id")? {
        let preflight = session.preflight()?;
        preflight
            .compatible_recipes
            .into_iter()
            .find(|r| r.recipe_id == recipe_id)
            .map(|r| r.config)
            .ok_or_else(|| {
                mcp_error(
                    "UNKNOWN_RECIPE",
                    format!("Unknown or incompatible preflight recipe_id '{recipe_id}'"),
                )
                .with_context_str("recipe_id", recipe_id)
                .with_suggestion(Suggestion::new(
                    "run_preflight",
                    "Call preflight to inspect validated compatible_recipes",
                ))
            })?
    } else if let Some(cfg_val) = args.get("config").filter(|v| !v.is_null()) {
        serde_json::from_value(cfg_val.clone()).map_err(|e| {
            mcp_error("INVALID_ARGUMENT", format!("Invalid 'config' SubcaseSolveConfig: {e}"))
        })?
    } else {
        session.default_solve_config().clone()
    };

    let penalty_alpha = optional_f64(args, "penalty_alpha")?;
    let penalty_cond_warn_threshold = optional_f64(args, "penalty_cond_warn_threshold")?;
    if let Some(cval) = args.get("constraint").filter(|v| !v.is_null()) {
        cfg.constraint_method =
            parse_constraint_method(cval, penalty_alpha, penalty_cond_warn_threshold)?;
    } else if let ConstraintMethod::Penalty {
        alpha,
        cond_warn_threshold,
    } = &mut cfg.constraint_method
    {
        if let Some(a) = penalty_alpha {
            *alpha = a;
        }
        if let Some(th) = penalty_cond_warn_threshold {
            *cond_warn_threshold = th;
        }
    }

    let precond = match optional_str(args, "precond")? {
        Some(p) => Some(parse_precond_choice(p)?),
        None => None,
    };
    let tol = optional_f64(args, "tol")?;
    let max_iters = optional_usize(args, "max_iters")?;
    let restart = optional_usize(args, "restart")?;

    if let Some(sval) = args.get("solver").filter(|v| !v.is_null()) {
        cfg.solver = parse_linear_solver_choice(sval, tol, max_iters, restart, precond)?;
    } else {
        // Apply iterative sub-options if base solver is already iterative.
        match &mut cfg.solver {
            LinearSolverChoice::Pcg {
                tol: t,
                max_iters: m,
                precond: p,
            }
            | LinearSolverChoice::Minres {
                tol: t,
                max_iters: m,
                precond: p,
            } => {
                if let Some(v) = tol {
                    *t = v;
                }
                if let Some(v) = max_iters {
                    *m = v;
                }
                if let Some(v) = precond {
                    *p = v;
                }
            }
            LinearSolverChoice::RegisteredIterative { tol: t, max_iters: m, restart: r, precond: p, .. }
            | LinearSolverChoice::Gmres {
                tol: t,
                max_iters: m,
                restart: r,
                precond: p,
            } => {
                if let Some(v) = tol {
                    *t = v;
                }
                if let Some(v) = max_iters {
                    *m = v;
                }
                if let Some(v) = restart {
                    *r = v;
                }
                if let Some(v) = precond {
                    *p = v;
                }
            }
            LinearSolverChoice::FaerLlt | LinearSolverChoice::FaerLu | LinearSolverChoice::RegisteredDirect { .. } => {}
        }
    }

    if let Some(v) = optional_bool(args, "enable_auto_spc")? {
        cfg.enable_auto_spc = v;
    }
    if let Some(v) = optional_f64(args, "auto_spc_tol")? {
        cfg.auto_spc_tol = v;
    }
    if let Some(v) = optional_bool(args, "enable_local_rotation")? {
        cfg.enable_local_rotation = v;
    }
    if let Some(v) = optional_bool(args, "enable_scaling")? {
        cfg.enable_scaling = v;
    }
    if let Some(v) = optional_bool(args, "enable_reordering")? {
        cfg.enable_reordering = v;
    }
    if let Some(v) = optional_bool(args, "deterministic")? {
        cfg.deterministic = v;
    }

    let case = session.current_case()?;
    let target_subcases: Vec<u32> = match subcases {
        Some(ids) => ids.to_vec(),
        None => match &case.analysis {
            AnalysisSequence::IndependentCases(lcs) => lcs.iter().map(|c| c.id).collect(),
            AnalysisSequence::SequentialSteps(st) => st.iter().map(|s| s.id).collect(),
        },
    };
    let mut map = BTreeMap::new();
    for sc_id in target_subcases {
        map.insert(sc_id, cfg.clone());
    }
    Ok(Some(map))
}

fn build_sol103_config(args: &Map<String, Value>) -> KernelResult<Option<Sol103Config>> {
    let keys = [
        "num_modes",
        "v1_hz",
        "v2_hz",
        "shift",
        "coupled_mass",
        "tol",
        "enable_local_rotation",
        "enable_auto_spc",
        "auto_spc_tol",
        "deterministic",
    ];
    if !keys.iter().any(|k| args.get(*k).is_some_and(|v| !v.is_null())) {
        return Ok(None);
    }
    let mut cfg = Sol103Config::default();
    if let Some(v) = optional_usize(args, "num_modes")? {
        cfg.num_modes = Some(v);
    }
    if let Some(v) = optional_f64(args, "v1_hz")? {
        cfg.v1_hz = Some(v);
    }
    if let Some(v) = optional_f64(args, "v2_hz")? {
        cfg.v2_hz = Some(v);
    }
    if let Some(v) = optional_f64(args, "shift")? {
        cfg.shift = Some(v);
    }
    if let Some(v) = optional_bool(args, "coupled_mass")? {
        cfg.coupled_mass = Some(v);
    }
    if let Some(v) = optional_f64(args, "tol")? {
        cfg.tol = v;
    }
    if let Some(v) = optional_bool(args, "enable_local_rotation")? {
        cfg.enable_local_rotation = v;
    }
    if let Some(v) = optional_bool(args, "enable_auto_spc")? {
        cfg.enable_auto_spc = Some(v);
    }
    if let Some(v) = optional_f64(args, "auto_spc_tol")? {
        cfg.auto_spc_tol = v;
    }
    if let Some(v) = optional_bool(args, "deterministic")? {
        cfg.deterministic = v;
    }
    Ok(Some(cfg))
}

fn build_sol105_config(args: &Map<String, Value>) -> KernelResult<Option<Sol105Config>> {
    let keys = [
        "num_modes",
        "v1",
        "v2",
        "shift",
        "tol",
        "enable_local_rotation",
        "enable_auto_spc",
        "auto_spc_tol",
        "deterministic",
    ];
    if !keys.iter().any(|k| args.get(*k).is_some_and(|v| !v.is_null())) {
        return Ok(None);
    }
    let mut cfg = Sol105Config::default();
    if let Some(v) = optional_usize(args, "num_modes")? {
        cfg.num_modes = Some(v);
    }
    if let Some(v) = optional_f64(args, "v1")? {
        cfg.v1 = Some(v);
    }
    if let Some(v) = optional_f64(args, "v2")? {
        cfg.v2 = Some(v);
    }
    if let Some(v) = optional_f64(args, "shift")? {
        cfg.shift = Some(v);
    }
    if let Some(v) = optional_f64(args, "tol")? {
        cfg.tol = v;
    }
    if let Some(v) = optional_bool(args, "enable_local_rotation")? {
        cfg.enable_local_rotation = v;
    }
    if let Some(v) = optional_bool(args, "enable_auto_spc")? {
        cfg.enable_auto_spc = Some(v);
    }
    if let Some(v) = optional_f64(args, "auto_spc_tol")? {
        cfg.auto_spc_tol = v;
    }
    if let Some(v) = optional_bool(args, "deterministic")? {
        cfg.deterministic = v;
    }
    Ok(Some(cfg))
}

fn build_sol106_config(args: &Map<String, Value>) -> KernelResult<Option<Sol106Config>> {
    let keys = [
        "load_targets",
        "method",
        "solver",
        "tol",
        "rel_tol",
        "abs_tol",
        "max_iters",
        "line_search",
        "initial_step_size",
        "min_step_size",
        "max_step_size",
        "cutback_factor",
        "growth_factor",
        "max_cutbacks",
        "subcase_id",
        "deterministic",
        "use_bbar",
        "max_anchors",
    ];
    if !keys.iter().any(|k| args.get(*k).is_some_and(|v| !v.is_null())) {
        return Ok(None);
    }
    let mut cfg = Sol106Config::default();
    if let Some(v) = optional_f64_vec(args, "load_targets")? {
        cfg.load_targets = v;
    }
    if let Some(v) = optional_str(args, "method")? {
        cfg.method = v.to_string();
    }
    if let Some(v) = optional_str(args, "solver")? {
        cfg.solver = v.to_string();
    }
    if let Some(v) = optional_f64(args, "rel_tol")?.or(optional_f64(args, "tol")?) {
        cfg.rel_tol = v;
    }
    if let Some(v) = optional_f64(args, "abs_tol")? {
        cfg.abs_tol = v;
    }
    if let Some(v) = optional_usize(args, "max_iters")? {
        cfg.max_iters = v;
    }
    if let Some(v) = optional_bool(args, "line_search")? {
        cfg.line_search = v;
    }
    if let Some(v) = optional_f64(args, "initial_step_size")? {
        cfg.initial_step_size = v;
    }
    if let Some(v) = optional_f64(args, "min_step_size")? {
        cfg.min_step_size = v;
    }
    if let Some(v) = optional_f64(args, "max_step_size")? {
        cfg.max_step_size = v;
    }
    if let Some(v) = optional_f64(args, "cutback_factor")? {
        cfg.cutback_factor = v;
    }
    if let Some(v) = optional_f64(args, "growth_factor")? {
        cfg.growth_factor = v;
    }
    if let Some(v) = optional_usize(args, "max_cutbacks")? {
        cfg.max_cutbacks = v;
    }
    if let Some(v) = optional_u32(args, "subcase_id")? {
        cfg.subcase_id = Some(v);
    }
    if let Some(v) = optional_bool(args, "deterministic")? {
        cfg.deterministic = v;
    }
    if let Some(v) = optional_bool(args, "use_bbar")? {
        cfg.use_bbar = v;
    }
    if let Some(v) = optional_usize(args, "max_anchors")? {
        cfg.max_anchors = v;
    }
    Ok(Some(cfg))
}

fn build_sol108_config(args: &Map<String, Value>) -> KernelResult<Option<Sol108Config>> {
    let keys = [
        "coupled_mass",
        "structural_damping_g",
        "rayleigh_alpha",
        "rayleigh_beta",
        "enable_local_rotation",
        "enable_auto_spc",
        "auto_spc_tol",
        "deterministic",
    ];
    if !keys.iter().any(|k| args.get(*k).is_some_and(|v| !v.is_null())) {
        return Ok(None);
    }
    let mut cfg = Sol108Config::default();
    if let Some(v) = optional_bool(args, "coupled_mass")? {
        cfg.coupled_mass = Some(v);
    }
    if let Some(v) = optional_f64(args, "structural_damping_g")? {
        cfg.structural_damping_g = Some(v);
    }
    if let Some(v) = optional_f64(args, "rayleigh_alpha")? {
        cfg.rayleigh_alpha = v;
    }
    if let Some(v) = optional_f64(args, "rayleigh_beta")? {
        cfg.rayleigh_beta = v;
    }
    if let Some(v) = optional_bool(args, "enable_local_rotation")? {
        cfg.enable_local_rotation = v;
    }
    if let Some(v) = optional_bool(args, "enable_auto_spc")? {
        cfg.enable_auto_spc = Some(v);
    }
    if let Some(v) = optional_f64(args, "auto_spc_tol")? {
        cfg.auto_spc_tol = v;
    }
    if let Some(v) = optional_bool(args, "deterministic")? {
        cfg.deterministic = v;
    }
    Ok(Some(cfg))
}

fn build_sol111_config(args: &Map<String, Value>) -> KernelResult<Option<Sol111Config>> {
    let keys = [
        "num_modes",
        "v1_hz",
        "v2_hz",
        "shift",
        "coupled_mass",
        "eigen_tol",
        "tol",
        "structural_damping_g",
        "rayleigh_alpha",
        "rayleigh_beta",
        "enable_local_rotation",
        "enable_auto_spc",
        "auto_spc_tol",
        "deterministic",
    ];
    if !keys.iter().any(|k| args.get(*k).is_some_and(|v| !v.is_null())) {
        return Ok(None);
    }
    let mut cfg = Sol111Config::default();
    if let Some(v) = optional_usize(args, "num_modes")? {
        cfg.num_modes = Some(v);
    }
    if let Some(v) = optional_f64(args, "v1_hz")? {
        cfg.v1_hz = Some(v);
    }
    if let Some(v) = optional_f64(args, "v2_hz")? {
        cfg.v2_hz = Some(v);
    }
    if let Some(v) = optional_f64(args, "shift")? {
        cfg.shift = Some(v);
    }
    if let Some(v) = optional_bool(args, "coupled_mass")? {
        cfg.coupled_mass = Some(v);
    }
    if let Some(v) = optional_f64(args, "eigen_tol")?.or(optional_f64(args, "tol")?) {
        cfg.eigen_tol = v;
    }
    if let Some(v) = optional_f64(args, "structural_damping_g")? {
        cfg.structural_damping_g = Some(v);
    }
    if let Some(v) = optional_f64(args, "rayleigh_alpha")? {
        cfg.rayleigh_alpha = v;
    }
    if let Some(v) = optional_f64(args, "rayleigh_beta")? {
        cfg.rayleigh_beta = v;
    }
    if let Some(v) = optional_bool(args, "enable_local_rotation")? {
        cfg.enable_local_rotation = v;
    }
    if let Some(v) = optional_bool(args, "enable_auto_spc")? {
        cfg.enable_auto_spc = Some(v);
    }
    if let Some(v) = optional_f64(args, "auto_spc_tol")? {
        cfg.auto_spc_tol = v;
    }
    if let Some(v) = optional_bool(args, "deterministic")? {
        cfg.deterministic = v;
    }
    Ok(Some(cfg))
}

fn build_sol109_config(args: &Map<String, Value>) -> KernelResult<Option<Sol109Config>> {
    let keys = [
        "coupled_mass",
        "structural_damping_g",
        "rayleigh_alpha",
        "rayleigh_beta",
        "newmark_beta",
        "newmark_gamma",
        "enable_local_rotation",
        "enable_auto_spc",
        "auto_spc_tol",
        "deterministic",
    ];
    if !keys.iter().any(|k| args.get(*k).is_some_and(|v| !v.is_null())) {
        return Ok(None);
    }
    let mut cfg = Sol109Config::default();
    if let Some(v) = optional_bool(args, "coupled_mass")? {
        cfg.coupled_mass = Some(v);
    }
    if let Some(v) = optional_f64(args, "structural_damping_g")? {
        cfg.structural_damping_g = Some(v);
    }
    if let Some(v) = optional_f64(args, "rayleigh_alpha")? {
        cfg.rayleigh_alpha = v;
    }
    if let Some(v) = optional_f64(args, "rayleigh_beta")? {
        cfg.rayleigh_beta = v;
    }
    if let Some(v) = optional_f64(args, "newmark_beta")? {
        cfg.newmark_beta = v;
    }
    if let Some(v) = optional_f64(args, "newmark_gamma")? {
        cfg.newmark_gamma = v;
    }
    if let Some(v) = optional_bool(args, "enable_local_rotation")? {
        cfg.enable_local_rotation = v;
    }
    if let Some(v) = optional_bool(args, "enable_auto_spc")? {
        cfg.enable_auto_spc = Some(v);
    }
    if let Some(v) = optional_f64(args, "auto_spc_tol")? {
        cfg.auto_spc_tol = v;
    }
    if let Some(v) = optional_bool(args, "deterministic")? {
        cfg.deterministic = v;
    }
    Ok(Some(cfg))
}

fn build_sol112_config(args: &Map<String, Value>) -> KernelResult<Option<Sol112Config>> {
    let keys = [
        "num_modes",
        "v1_hz",
        "v2_hz",
        "shift",
        "coupled_mass",
        "eigen_tol",
        "tol",
        "structural_damping_g",
        "rayleigh_alpha",
        "rayleigh_beta",
        "newmark_beta",
        "newmark_gamma",
        "enable_local_rotation",
        "enable_auto_spc",
        "auto_spc_tol",
        "deterministic",
    ];
    if !keys.iter().any(|k| args.get(*k).is_some_and(|v| !v.is_null())) {
        return Ok(None);
    }
    let mut cfg = Sol112Config::default();
    if let Some(v) = optional_usize(args, "num_modes")? {
        cfg.num_modes = Some(v);
    }
    if let Some(v) = optional_f64(args, "v1_hz")? {
        cfg.v1_hz = Some(v);
    }
    if let Some(v) = optional_f64(args, "v2_hz")? {
        cfg.v2_hz = Some(v);
    }
    if let Some(v) = optional_f64(args, "shift")? {
        cfg.shift = Some(v);
    }
    if let Some(v) = optional_bool(args, "coupled_mass")? {
        cfg.coupled_mass = Some(v);
    }
    if let Some(v) = optional_f64(args, "eigen_tol")?.or(optional_f64(args, "tol")?) {
        cfg.eigen_tol = v;
    }
    if let Some(v) = optional_f64(args, "structural_damping_g")? {
        cfg.structural_damping_g = Some(v);
    }
    if let Some(v) = optional_f64(args, "rayleigh_alpha")? {
        cfg.rayleigh_alpha = v;
    }
    if let Some(v) = optional_f64(args, "rayleigh_beta")? {
        cfg.rayleigh_beta = v;
    }
    if let Some(v) = optional_f64(args, "newmark_beta")? {
        cfg.newmark_beta = v;
    }
    if let Some(v) = optional_f64(args, "newmark_gamma")? {
        cfg.newmark_gamma = v;
    }
    if let Some(v) = optional_bool(args, "enable_local_rotation")? {
        cfg.enable_local_rotation = v;
    }
    if let Some(v) = optional_bool(args, "enable_auto_spc")? {
        cfg.enable_auto_spc = Some(v);
    }
    if let Some(v) = optional_f64(args, "auto_spc_tol")? {
        cfg.auto_spc_tol = v;
    }
    if let Some(v) = optional_bool(args, "deterministic")? {
        cfg.deterministic = v;
    }
    Ok(Some(cfg))
}
// ============================================================================

fn summarize_import_report(report: &ImportReport) -> Value {
    json!({
        "source_format": report.source_format,
        "source_path": report.source_path,
        "lossless": report.lossless,
        "can_solve": report.can_solve(),
        "blocked_by_unsupported_physics": report.blocked_by_unsupported_physics,
        "card_counts": report.card_counts,
        "exact_count": report.exact_count,
        "equivalent_count": report.equivalent_count,
        "approximate_count": report.approximate_count,
        "unsupported_physics_count": report.unsupported_physics_count,
        "ignored_non_physical_count": report.ignored_non_physical_count,
        "mesh_quality": report.mesh_quality,
        "warnings": report.warnings,
    })
}

fn equilibrium_json(eq: &EquilibriumMetrics) -> Value {
    json!({
        "force_error": eq.force_error,
        "moment_error": eq.moment_error,
        "force_sum": eq.force_sum,
        "moment_sum": eq.moment_sum,
    })
}

fn summarize_sol101_result(
    session_id: &str,
    snapshot_id: SnapshotId,
    res: &Sol101RunResult,
) -> Value {
    let subcases: Vec<Value> = res
        .subcases
        .values()
        .map(|sc| {
            json!({
                "subcase_id": sc.subcase_id,
                "attempt_id": sc.attempt_id,
                "max_displacement": sc.max_displacement,
                "max_displacement_ext_node": sc.max_displacement_ext_node,
                "max_von_mises": sc.max_von_mises,
                "max_von_mises_ext_elem": sc.max_von_mises_ext_elem,
                "backward_error": sc.backward_error,
                "max_constraint_residual": sc.max_constraint_residual,
                "equilibrium": equilibrium_json(&sc.equilibrium),
                "symbolic_reused": sc.symbolic_reused,
                "factorization_reused": sc.factorization_reused,
                "effective_config": sc.effective_config,
            })
        })
        .collect();

    let first = res.first_subcase();
    json!({
        "sol": "SOL 101",
        "session_id": session_id,
        "snapshot_id": snapshot_id.0,
        "attempt_id": res.attempt_id,
        "elapsed_ms": res.elapsed_ms,
        "max_displacement": first.map(|s| s.max_displacement),
        "max_von_mises": first.map(|s| s.max_von_mises),
        "backward_error": first.map(|s| s.backward_error),
        "max_constraint_residual": first.map(|s| s.max_constraint_residual),
        "equilibrium": first.map(|s| equilibrium_json(&s.equilibrium)),
        "effective_config": first.map(|s| &s.effective_config),
        "effective_configs": res.effective_configs,
        "subcases": subcases,
    })
}

fn summarize_sol103_result(
    session_id: &str,
    snapshot_id: SnapshotId,
    res: &Sol103RunResult,
) -> Value {
    let subcases: Vec<Value> = res
        .subcases
        .values()
        .map(|sc| {
            let modes: Vec<Value> = sc
                .modes
                .iter()
                .map(|m| {
                    json!({
                        "mode_number": m.mode_number,
                        "eigenvalue": m.eigenvalue,
                        "frequency_hz": m.frequency_hz,
                        "generalized_mass": m.generalized_mass,
                        "residual": m.residual,
                        "backward_error": m.backward_error,
                    })
                })
                .collect();
            json!({
                "subcase_id": sc.subcase_id,
                "coupled_mass": sc.coupled_mass,
                "frequencies_hz": sc.frequencies_hz(),
                "eigenvalues": sc.eigenvalues(),
                "max_eigen_residual": sc.max_eigen_residual,
                "modes": modes,
            })
        })
        .collect();

    let first = res.first_subcase();
    json!({
        "sol": "SOL 103",
        "session_id": session_id,
        "snapshot_id": snapshot_id.0,
        "elapsed_ms": res.elapsed_ms,
        "frequencies_hz": first.map(|s| s.frequencies_hz()).unwrap_or_default(),
        "eigenvalues": first.map(|s| s.eigenvalues()).unwrap_or_default(),
        "max_eigen_residual": first.map(|s| s.max_eigen_residual),
        "subcases": subcases,
    })
}

fn summarize_sol105_result(
    session_id: &str,
    snapshot_id: SnapshotId,
    res: &Sol105RunResult,
) -> Value {
    let subcases: Vec<Value> = res
        .subcases
        .values()
        .map(|sc| {
            let modes: Vec<Value> = sc
                .modes
                .iter()
                .map(|m| {
                    json!({
                        "mode_number": m.mode_number,
                        "buckling_factor": m.eigenvalue,
                        "eigenvalue": m.eigenvalue,
                        "generalized_stiffness": m.generalized_mass,
                        "residual": m.residual,
                        "backward_error": m.backward_error,
                    })
                })
                .collect();
            json!({
                "subcase_id": sc.subcase_id,
                "preload_subcase_id": sc.preload_subcase_id,
                "buckling_factors": sc.buckling_factors(),
                "max_eigen_residual": sc.max_eigen_residual,
                "preload_max_displacement": sc.preload_result.max_displacement,
                "preload_equilibrium": equilibrium_json(&sc.preload_result.equilibrium),
                "modes": modes,
            })
        })
        .collect();

    let first = res.first_subcase();
    json!({
        "sol": "SOL 105",
        "session_id": session_id,
        "snapshot_id": snapshot_id.0,
        "elapsed_ms": res.elapsed_ms,
        "buckling_factors": first.map(|s| s.buckling_factors()).unwrap_or_default(),
        "max_eigen_residual": first.map(|s| s.max_eigen_residual),
        "subcases": subcases,
    })
}

fn summarize_sol106_result(
    session_id: &str,
    snapshot_id: SnapshotId,
    res: &Sol106RunResult,
) -> Value {
    json!({
        "sol": "SOL 106",
        "session_id": session_id,
        "snapshot_id": snapshot_id.0,
        "final_load_factor": res.final_load_factor,
        "total_iterations": res.total_iterations,
        "total_cutbacks": res.total_cutbacks,
        "total_factorizations": res.total_factorizations,
        "elapsed_ms": res.total_duration_ms,
        "thread_budget": res.thread_budget,
        "max_displacement": res.fields.max_displacement,
        "max_kappa": res.fields.max_kappa,
        "mean_stress": res.fields.mean_stress,
        "equilibrium": equilibrium_json(&res.fields.equilibrium),
        "increments": res.increments,
        "anchor_count": res.anchors.len(),
        "path_cursor": res.path_cursor,
    })
}

fn summarize_freq_response_subcase(sc: &FreqResponseSubcaseResult) -> Value {
    let responses: Vec<Value> = sc
        .responses
        .iter()
        .map(|pt| {
            json!({
                "frequency_hz": pt.frequency_hz,
                "omega_rad_s": pt.omega_rad_s,
                "max_displacement_mag": pt.max_displacement_mag,
                "max_displacement_ext_node": pt.max_displacement_ext_node,
                "backward_error": pt.backward_error,
            })
        })
        .collect();
    json!({
        "subcase_id": sc.subcase_id,
        "method": sc.method,
        "coupled_mass": sc.coupled_mass,
        "num_modes_used": sc.num_modes_used,
        "modal_frequencies_hz": sc.modal_frequencies_hz,
        "num_frequencies": sc.responses.len(),
        "frequencies_hz": sc.frequencies_hz(),
        "peak_displacement_mag": sc.peak_displacement_mag,
        "peak_frequency_hz": sc.peak_frequency_hz,
        "max_backward_error": sc.max_backward_error,
        "responses": responses,
    })
}

fn summarize_sol108_result(
    session_id: &str,
    snapshot_id: SnapshotId,
    res: &Sol108RunResult,
) -> Value {
    let subcases: Vec<Value> = res
        .subcases
        .values()
        .map(summarize_freq_response_subcase)
        .collect();
    let first = res.first_subcase();
    json!({
        "sol": "SOL 108",
        "session_id": session_id,
        "snapshot_id": snapshot_id.0,
        "elapsed_ms": res.elapsed_ms,
        "frequencies_hz": first.map(|s| s.frequencies_hz()).unwrap_or_default(),
        "peak_displacement_mag": first.map(|s| s.peak_displacement_mag),
        "peak_frequency_hz": first.map(|s| s.peak_frequency_hz),
        "max_backward_error": first.map(|s| s.max_backward_error),
        "subcases": subcases,
    })
}

fn summarize_sol111_result(
    session_id: &str,
    snapshot_id: SnapshotId,
    res: &Sol111RunResult,
) -> Value {
    let subcases: Vec<Value> = res
        .subcases
        .values()
        .map(summarize_freq_response_subcase)
        .collect();
    let first = res.first_subcase();
    json!({
        "sol": "SOL 111",
        "session_id": session_id,
        "snapshot_id": snapshot_id.0,
        "elapsed_ms": res.elapsed_ms,
        "num_modes_used": first.and_then(|s| s.num_modes_used),
        "modal_frequencies_hz": first.map(|s| &s.modal_frequencies_hz),
        "frequencies_hz": first.map(|s| s.frequencies_hz()).unwrap_or_default(),
        "peak_displacement_mag": first.map(|s| s.peak_displacement_mag),
        "peak_frequency_hz": first.map(|s| s.peak_frequency_hz),
        "max_backward_error": first.map(|s| s.max_backward_error),
        "subcases": subcases,
    })
}

fn summarize_transient_subcase(sc: &TransientSubcaseResult) -> Value {
    json!({
        "subcase_id": sc.subcase_id,
        "method": sc.method,
        "coupled_mass": sc.coupled_mass,
        "num_modes_used": sc.num_modes_used,
        "modal_frequencies_hz": sc.modal_frequencies_hz,
        "total_steps_executed": sc.total_steps_executed,
        "num_recorded_steps": sc.steps.len(),
        "factorizations": sc.factorizations,
        "peak_displacement": sc.peak_displacement,
        "peak_time": sc.peak_time,
        "peak_displacement_ext_node": sc.peak_displacement_ext_node,
    })
}

fn summarize_sol109_result(
    session_id: &str,
    snapshot_id: SnapshotId,
    res: &Sol109RunResult,
) -> Value {
    let subcases: Vec<Value> = res
        .subcases
        .values()
        .map(summarize_transient_subcase)
        .collect();
    let first = res.first_subcase();
    json!({
        "sol": "SOL 109",
        "session_id": session_id,
        "snapshot_id": snapshot_id.0,
        "elapsed_ms": res.elapsed_ms,
        "peak_displacement": first.map(|s| s.peak_displacement),
        "peak_time": first.map(|s| s.peak_time),
        "total_steps_executed": first.map(|s| s.total_steps_executed),
        "subcases": subcases,
    })
}

fn summarize_sol112_result(
    session_id: &str,
    snapshot_id: SnapshotId,
    res: &Sol112RunResult,
) -> Value {
    let subcases: Vec<Value> = res
        .subcases
        .values()
        .map(summarize_transient_subcase)
        .collect();
    let first = res.first_subcase();
    json!({
        "sol": "SOL 112",
        "session_id": session_id,
        "snapshot_id": snapshot_id.0,
        "elapsed_ms": res.elapsed_ms,
        "num_modes_used": first.and_then(|s| s.num_modes_used),
        "modal_frequencies_hz": first.map(|s| &s.modal_frequencies_hz),
        "peak_displacement": first.map(|s| s.peak_displacement),
        "peak_time": first.map(|s| s.peak_time),
        "total_steps_executed": first.map(|s| s.total_steps_executed),
        "subcases": subcases,
    })
}

fn cap_tail<T>(mut rows: Vec<T>, limit: Option<usize>) -> Vec<T> {
    if let Some(max_len) = limit {
        if rows.len() > max_len {
            let drop_count = rows.len() - max_len;
            rows.drain(..drop_count);
        }
    }
    rows
}

// ============================================================================
// MCP Tool Definitions (Complete JSON Schema for tools/list)
// ============================================================================

fn tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "load_deck",
            "description": "Load a NASTRAN .bdf, Abaqus .inp, CaseIR .json deck file, or a builtin parametric preset ('uniaxial_quad4' or 'drucker_prager_quad4') into a new isolated ControlSession. Optionally configure thread/memory/wall budgets and attach a local SQLite session history store.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to a .bdf/.dat, .inp, or CaseIR .json file on disk."
                    },
                    "format": {
                        "type": "string",
                        "enum": ["nastran_bdf", "bdf", "abaqus_inp", "inp", "case_ir_json", "json"],
                        "description": "Optional explicit deck format override (auto-detected from file extension if omitted)."
                    },
                    "preset": {
                        "type": "string",
                        "enum": ["uniaxial_quad4", "drucker_prager_quad4"],
                        "description": "Builtin parametric model preset name (alternative to 'path')."
                    },
                    "preset_params": {
                        "type": "object",
                        "description": "Optional parameter overrides for the chosen builtin preset (e.g. length, nx, ny, e, nu, traction, thickness, cohesion, phi_deg, psi_deg, hardening, plane_strain, units_tag)."
                    },
                    "builtin": {
                        "type": "object",
                        "description": "Optional full BuiltinModelSpec object (alternative to 'path' and 'preset')."
                    },
                    "units_tag": {
                        "type": "string",
                        "description": "Optional units metadata tag attached to the model mesh (e.g. 'SI', 'N-mm-tonne')."
                    },
                    "session_id": {
                        "type": "string",
                        "description": "Optional custom session identifier (auto-generated if omitted)."
                    },
                    "max_threads": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Cooperative thread budget for internal Rayon solver parallelism (default: 2)."
                    },
                    "max_memory_mb": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional memory budget limit in MiB for preflight and snapshot governance."
                    },
                    "max_wall_ms": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional cooperative wall-clock timeout per solve in milliseconds."
                    },
                    "sqlite_path": {
                        "type": "string",
                        "description": "Optional path to a SQLite database file for persistent session history, telemetry events, mutations, evaluations, and FTS5 search."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "preflight",
            "description": "Run pre-assembly Auto-Solve preflight analysis on the active snapshot. Returns model scale, symbolic-graph memory estimate band against Budget, recommended recipe, and the full validator-certified compatible knob menu (using the single shared P0-1 validator).",
            "inputSchema": {
                "type": "object",
                "required": ["session_id"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier returned by load_deck."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "catalog",
            "description": "Return the compact, low-token ModelCatalog summary (materials, properties, regions, boundary conditions, loads, subcases, bounding boxes, and aliases) for the active snapshot.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier."
                    }
                },
                "additionalProperties": false
            }
        }),
        solve_tool_definition(),
        json!({
            "name": "last_failed_attempt",
            "description": "Return the structured FailedAttemptSummary from the most recent failed or rejected SOL 101 solve attempt on the session without disturbing accepted snapshot results.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "preview_mutation",
            "description": "Perform a read-only dry-run impact preview of a declarative ModelMutation (diff entries, impacted nodes/elements, earliest invalidated VersionLayer, sparsity invalidation flag, and warnings).",
            "inputSchema": {
                "type": "object",
                "required": ["session_id", "mutation"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier."
                    },
                    "mutation": {
                        "type": "object",
                        "required": ["op"],
                        "description": "Tagged ModelMutation object with 'op' in {update_bc, remove_bc, scale_load, set_nodal_load, update_material_param, swap_region_material, set_subcase_constraint_method, set_subcase_solver, set_subcase_sets}. EntitySelector fields use {\"by\": \"name\"|\"external_id\"|\"internal_id\", \"value\": ...}."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "apply_mutation",
            "description": "Transactionally apply a declarative ModelMutation, commit a new child SnapshotId preserving Arc<MeshIR> structural sharing, advance VersionChain, and return the new snapshot ID, preview diff, and deduplicated memory usage.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id", "mutation"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier."
                    },
                    "mutation": {
                        "type": "object",
                        "required": ["op"],
                        "description": "Tagged ModelMutation object; EntitySelector fields use {\"by\": \"name\"|\"external_id\"|\"internal_id\", \"value\": ...}."
                    },
                    "message": {
                        "type": "string",
                        "description": "Optional commit message describing the mutation."
                    },
                    "base_snapshot_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional base snapshot ID to fork/apply from instead of HEAD."
                    },
                    "branch_id": {
                        "type": "string",
                        "description": "Optional branch name when applying on an explicit base_snapshot_id."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "rollback",
            "description": "Roll back the session HEAD to an existing SnapshotId (reloading from checkpoint store if spilled; returning an explicit diagnostic error if evicted or missing).",
            "inputSchema": {
                "type": "object",
                "required": ["session_id", "snapshot_id"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier."
                    },
                    "snapshot_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Target SnapshotId to restore as HEAD."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "snapshot_list",
            "description": "Inspect the session's Git-style snapshot lineage, all snapshot nodes, current HEAD, and deduplicated Arc memory usage report (including unique_mesh_arcs).",
            "inputSchema": {
                "type": "object",
                "required": ["session_id"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "evaluate_target",
            "description": "Evaluate the active snapshot's solved results against a full-context GoldenTarget (strictly validating units_tag, coord_frame, subcase/step, location, component_order, smoothing_mode, and property_group).",
            "inputSchema": {
                "type": "object",
                "required": ["session_id", "target"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier."
                    },
                    "target": {
                        "type": "object",
                        "required": ["name", "quantities"],
                        "description": "Full-context GoldenTarget JSON object (context requires units_tag, coord_frame e.g. 'Global', subcase_id, step_id, location, component_order e.g. ['Tx','Ty'], smoothing_mode)."
                    },
                    "subcase_id": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional explicit subcase_id override (inferred from target if omitted)."
                    },
                    "step_id": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Optional step_id (default: 0 for linear SOL 101)."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "query_history",
            "description": "Query the session's attached SQLite persistence store for interactions, snapshots, mutations, evaluations, telemetry events, or session records.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier with an attached SQLite store."
                    },
                    "table": {
                        "type": "string",
                        "enum": ["all", "interactions", "snapshots", "mutations", "evaluations", "events", "sessions"],
                        "description": "History table to query (default: 'all')."
                    },
                    "kind": {
                        "type": "string",
                        "description": "Optional kind filter applied to 'interactions' and 'events'."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional maximum number of most recent rows to return per table."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "search_history",
            "description": "Perform full-text FTS5 search over recorded session interactions in the attached SQLite store.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id", "query"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier with an attached SQLite store."
                    },
                    "query": {
                        "type": "string",
                        "description": "FTS5 keyword or phrase query."
                    },
                    "all_sessions": {
                        "type": "boolean",
                        "description": "Search across all sessions in the attached SQLite database (default: false, scoped to current session)."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional maximum number of ranked hits to return."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "close_session",
            "description": "Close an active session, dropping its SnapshotTree, SolverCache, and Arc<MeshIR> buffers to free RAM immediately.",
            "inputSchema": {
                "type": "object",
                "required": ["session_id"],
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Active session identifier to close."
                    }
                },
                "additionalProperties": false
            }
        }),
    ]
}

fn solve_tool_definition() -> Value {
    let mut props = Map::new();
    props.insert(
        "session_id".to_string(),
        json!({ "type": "string", "description": "Active session identifier." }),
    );
    props.insert(
        "sol".to_string(),
        json!({
            "oneOf": [
                { "type": "integer", "enum": [101, 103, 105, 106, 108, 109, 111, 112] },
                { "type": "string", "enum": ["101", "103", "105", "106", "108", "109", "111", "112", "sol101", "sol103", "sol105", "sol106", "sol108", "sol109", "sol111", "sol112", "static", "modal", "buckling", "nonlinear", "direct_freq", "modal_freq", "direct_transient", "modal_transient"] }
            ],
            "description": "Optional SOL sequence override (auto-dispatched from model sol_type when omitted)."
        }),
    );
    props.insert(
        "subcases".to_string(),
        json!({
            "type": "array",
            "items": { "type": "integer", "minimum": 1 },
            "description": "Optional list of subcase IDs to solve (solves all subcases if omitted)."
        }),
    );
    props.insert(
        "recipe_id".to_string(),
        json!({ "type": "string", "description": "Optional validated recipe_id copied from preflight.compatible_recipes (SOL 101)." }),
    );
    props.insert(
        "config".to_string(),
        json!({ "type": "object", "description": "Optional full SubcaseSolveConfig object copied from preflight (SOL 101)." }),
    );
    props.insert(
        "constraint".to_string(),
        json!({
            "oneOf": [
                { "type": "string", "enum": ["elimination", "penalty", "lagrange"] },
                { "type": "object" }
            ],
            "description": "Constraint enforcement method for SOL 101."
        }),
    );
    props.insert(
        "solver".to_string(),
        json!({
            "oneOf": [
                { "type": "string", "enum": ["auto", "faer_llt", "faer_lu", "pcg", "minres", "gmres"] },
                { "type": "object" }
            ],
            "description": "Linear solver choice (SOL 101: auto/faer_llt/faer_lu/pcg/minres/gmres; SOL 106: faer_lu/faer_llt)."
        }),
    );
    props.insert(
        "precond".to_string(),
        json!({
            "type": "string",
            "enum": ["identity", "jacobi", "ic0", "ilu0", "amg"],
            "description": "Preconditioner for iterative Krylov solvers (pcg/minres/gmres)."
        }),
    );
    props.insert(
        "profile".to_string(),
        json!({
            "type": "boolean",
            "default": false,
            "description": "Opt-in self-profiling for this solve call; returns profile_report with top hotspots and RSS."
        }),
    );
    props.insert(
        "trace_path".to_string(),
        json!({
            "type": "string",
            "description": "Optional Chrome Trace / Perfetto JSON path written when profile=true."
        }),
    );
    props.insert(
        "enable_auto_spc".to_string(),
        json!({ "type": "boolean", "description": "Enable AutoSPC singularity suppression (strictly incompatible with constraint='lagrange')." }),
    );
    props.insert(
        "auto_spc_tol".to_string(),
        json!({ "type": "number", "description": "AutoSPC pivot tolerance." }),
    );
    props.insert(
        "enable_local_rotation".to_string(),
        json!({ "type": "boolean", "description": "Enable nodal local coordinate frame rotation pass." }),
    );
    props.insert(
        "enable_scaling".to_string(),
        json!({ "type": "boolean", "description": "Enable equilibration matrix scaling pass (SOL 101)." }),
    );
    props.insert(
        "enable_reordering".to_string(),
        json!({ "type": "boolean", "description": "Enable fill-reducing matrix reordering pass (SOL 101)." }),
    );
    props.insert(
        "tol".to_string(),
        json!({ "type": "number", "description": "Solver convergence tolerance (iterative SOL 101, eigen SOL 103/105, or rel_tol for SOL 106)." }),
    );
    props.insert(
        "max_iters".to_string(),
        json!({ "type": "integer", "minimum": 1, "description": "Maximum solver iterations (iterative SOL 101 or Newton iterations for SOL 106)." }),
    );
    props.insert(
        "restart".to_string(),
        json!({ "type": "integer", "minimum": 1, "description": "GMRES restart dimension (SOL 101)." }),
    );
    props.insert(
        "penalty_alpha".to_string(),
        json!({ "type": "number", "description": "Penalty stiffness factor alpha when constraint='penalty'." }),
    );
    props.insert(
        "penalty_cond_warn_threshold".to_string(),
        json!({ "type": "number", "description": "Condition number warning threshold when constraint='penalty'." }),
    );
    props.insert(
        "deterministic".to_string(),
        json!({ "type": "boolean", "description": "Force deterministic single-thread execution." }),
    );
    props.insert(
        "num_modes".to_string(),
        json!({ "type": "integer", "minimum": 1, "description": "Number of eigenmodes to extract (SOL 103 / SOL 105)." }),
    );
    props.insert(
        "v1_hz".to_string(),
        json!({ "type": "number", "description": "Lower frequency bound in Hz (SOL 103)." }),
    );
    props.insert(
        "v2_hz".to_string(),
        json!({ "type": "number", "description": "Upper frequency bound in Hz (SOL 103)." }),
    );
    props.insert(
        "v1".to_string(),
        json!({ "type": "number", "description": "Lower buckling load factor bound (SOL 105)." }),
    );
    props.insert(
        "v2".to_string(),
        json!({ "type": "number", "description": "Upper buckling load factor bound (SOL 105)." }),
    );
    props.insert(
        "shift".to_string(),
        json!({ "type": "number", "description": "Explicit spectral shift sigma (SOL 103 / SOL 105)." }),
    );
    props.insert(
        "coupled_mass".to_string(),
        json!({ "type": "boolean", "description": "Use consistent/coupled mass matrix (SOL 103)." }),
    );
    props.insert(
        "load_targets".to_string(),
        json!({
            "type": "array",
            "items": { "type": "number" },
            "description": "Incremental load factor targets for SOL 106 (e.g. [0.5, 1.0])."
        }),
    );
    props.insert(
        "method".to_string(),
        json!({ "type": "string", "enum": ["full_newton", "modified_newton"], "description": "Nonlinear Newton method for SOL 106." }),
    );
    props.insert(
        "rel_tol".to_string(),
        json!({ "type": "number", "description": "Relative residual convergence tolerance for SOL 106." }),
    );
    props.insert(
        "abs_tol".to_string(),
        json!({ "type": "number", "description": "Absolute residual convergence tolerance for SOL 106." }),
    );
    props.insert(
        "line_search".to_string(),
        json!({ "type": "boolean", "description": "Enable backtracking line search in SOL 106." }),
    );
    props.insert(
        "initial_step_size".to_string(),
        json!({ "type": "number", "description": "Initial load step increment for SOL 106." }),
    );
    props.insert(
        "min_step_size".to_string(),
        json!({ "type": "number", "description": "Minimum adaptive cutback step size for SOL 106." }),
    );
    props.insert(
        "max_step_size".to_string(),
        json!({ "type": "number", "description": "Maximum adaptive step size for SOL 106." }),
    );
    props.insert(
        "cutback_factor".to_string(),
        json!({ "type": "number", "description": "Step cutback multiplier on Newton failure (SOL 106)." }),
    );
    props.insert(
        "growth_factor".to_string(),
        json!({ "type": "number", "description": "Step growth multiplier on fast convergence (SOL 106)." }),
    );
    props.insert(
        "max_cutbacks".to_string(),
        json!({ "type": "integer", "minimum": 0, "description": "Maximum allowed adaptive cutbacks (SOL 106)." }),
    );
    props.insert(
        "subcase_id".to_string(),
        json!({ "type": "integer", "minimum": 1, "description": "Target subcase ID for SOL 106." }),
    );
    props.insert(
        "use_bbar".to_string(),
        json!({ "type": "boolean", "description": "Enable B-bar volumetric locking alleviation (SOL 106)." }),
    );
    props.insert(
        "max_anchors".to_string(),
        json!({ "type": "integer", "minimum": 0, "description": "Maximum retained converged path anchors (SOL 106)." }),
    );
    props.insert(
        "eigen_tol".to_string(),
        json!({ "type": "number", "description": "Per-mode eigenvalue residual convergence tolerance (SOL 111)." }),
    );
    props.insert(
        "structural_damping_g".to_string(),
        json!({ "type": "number", "description": "Uniform structural damping coefficient g override (SOL 108 / SOL 111)." }),
    );
    props.insert(
        "rayleigh_alpha".to_string(),
        json!({ "type": "number", "description": "Rayleigh mass-proportional viscous damping alpha (SOL 108 / SOL 111)." }),
    );
    props.insert(
        "auto_diagnose".to_string(),
        json!({
            "type": "boolean",
            "description": "When true (default), run a strictly read-only, budget-bounded diagnostic trial probe on solve failure to return verified executable `next_tools` inside `agent_recovery`."
        }),
    );
    props.insert(
        "rayleigh_beta".to_string(),
        json!({ "type": "number", "description": "Rayleigh stiffness-proportional viscous damping beta (SOL 108 / SOL 111)." }),
    );

    json!({
        "name": "solve",
        "description": "Execute SOL 101 (linear static), SOL 103 (normal modes), SOL 105 (linear buckling), SOL 106 (material nonlinear static), SOL 108 (direct frequency response), SOL 109 (direct transient), SOL 111 (modal frequency response), or SOL 112 (modal transient), auto-dispatched by model sol_type or explicit 'sol'. SOL 101 records rejected configurations in last_failed_attempt.",
        "inputSchema": {
            "type": "object",
            "required": ["session_id"],
            "properties": Value::Object(props),
            "additionalProperties": false
        }
    })
}

#[cfg(test)]
mod bounds_tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn serve_stdio_rejects_oversized_line_and_recovers() {
        let mut server = McpServer::new();
        let mut input = vec![b'a'; MAX_STDIO_LINE_BYTES + 128];
        input.push(b'\n');
        input.extend_from_slice(br#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#);
        input.push(b'\n');

        let mut out = Vec::new();
        server
            .serve_stdio(Cursor::new(input), &mut out)
            .expect("serve_stdio should handle oversized line cleanly");

        let text = String::from_utf8(out).expect("valid utf8");
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "expected error response + ping response");

        let err_resp: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(err_resp["error"]["code"], JSONRPC_INVALID_REQUEST);

        let ping_resp: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(ping_resp["id"], 7);
        assert!(ping_resp.get("result").is_some());
    }

    #[test]
    fn load_deck_enforces_max_concurrent_sessions_cap() {
        let mut server = McpServer::new();
        for i in 0..MAX_CONCURRENT_SESSIONS {
            let resp = server
                .handle_value(json!({
                    "jsonrpc": "2.0",
                    "id": i + 1,
                    "method": "tools/call",
                    "params": {
                        "name": "load_deck",
                        "arguments": {
                            "preset": "uniaxial_quad4",
                            "session_id": format!("s_{i}")
                        }
                    }
                }))
                .unwrap();
            assert_eq!(resp["result"]["isError"], false, "session {i} should succeed");
        }
        assert_eq!(server.session_count(), MAX_CONCURRENT_SESSIONS);

        // 65th session must be rejected cleanly with SESSION_LIMIT_EXCEEDED
        let overflow = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 999,
                "method": "tools/call",
                "params": {
                    "name": "load_deck",
                    "arguments": {
                        "preset": "uniaxial_quad4",
                        "session_id": "s_overflow"
                    }
                }
            }))
            .unwrap();
        assert_eq!(overflow["result"]["isError"], true);
        let text = overflow["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("SESSION_LIMIT_EXCEEDED"), "got: {text}");
        assert_eq!(server.session_count(), MAX_CONCURRENT_SESSIONS);

        // Closing one session frees a slot
        let close_resp = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 1000,
                "method": "tools/call",
                "params": {
                    "name": "close_session",
                    "arguments": { "session_id": "s_0" }
                }
            }))
            .unwrap();
        assert_eq!(close_resp["result"]["isError"], false);
        assert_eq!(server.session_count(), MAX_CONCURRENT_SESSIONS - 1);

        let retry = server
            .handle_value(json!({
                "jsonrpc": "2.0",
                "id": 1001,
                "method": "tools/call",
                "params": {
                    "name": "load_deck",
                    "arguments": {
                        "preset": "uniaxial_quad4",
                        "session_id": "s_after_close"
                    }
                }
            }))
            .unwrap();
        assert_eq!(retry["result"]["isError"], false);
        assert_eq!(server.session_count(), MAX_CONCURRENT_SESSIONS);
    }
}
