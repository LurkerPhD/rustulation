//! End-to-end MCP JSON-RPC 2.0 protocol, dependency firewall, Auto-Solve error recovery,
//! mutation/rollback structural sharing, SQLite history/FTS5, multi-SOL dispatch, and
//! real `rustulation-mcp` stdio binary integration tests.

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use mcp::{McpServer, MCP_PROTOCOL_VERSION, MCP_SERVER_NAME, TOOL_NAMES};
use serde_json::{json, Value};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustulation_mcp_test_{tag}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn parse_dependencies_section(toml_text: &str) -> BTreeSet<String> {
    let mut in_deps = false;
    let mut deps = BTreeSet::new();
    for raw in toml_text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_deps = line == "[dependencies]";
            continue;
        }
        if in_deps {
            if let Some((name, _)) = line.split_once('=') {
                deps.insert(name.trim().to_string());
            }
        }
    }
    deps
}

fn rpc_call(server: &mut McpServer, id: u64, method: &str, params: Value) -> Value {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": method,
        "params": params,
    });
    let line = server
        .handle_line(&req.to_string())
        .expect("request must yield JSON-RPC response");
    let resp: Value = serde_json::from_str(&line).expect("valid JSON-RPC response");
    assert_eq!(resp["jsonrpc"], "2.0");
    assert_eq!(resp["id"], id);
    resp
}

fn tool_call(server: &mut McpServer, id: u64, name: &str, arguments: Value) -> (bool, Value) {
    let resp = rpc_call(
        server,
        id,
        "tools/call",
        json!({
            "name": name,
            "arguments": arguments,
        }),
    );
    assert!(
        resp.get("error").is_none(),
        "unexpected JSON-RPC protocol error on tool '{name}': {resp}"
    );
    let result = &resp["result"];
    let is_error = result["isError"].as_bool().unwrap_or(false);
    let content = result["content"]
        .as_array()
        .expect("content must be array");
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["type"], "text");
    let text = content[0]["text"].as_str().expect("text must be string");
    let payload: Value =
        serde_json::from_str(text).expect("tool content text must be structured JSON");
    assert_eq!(
        result["structuredContent"], payload,
        "structuredContent must match parsed text payload"
    );
    (is_error, payload)
}

fn uniaxial_golden_target(subcase_id: u32, ext_node_id: i64, expected_ux: f64) -> Value {
    json!({
        "name": "uniaxial_tip_displacement",
        "quantities": [
            {
                "quantity_name": "displacement",
                "context": {
                    "units_tag": "SI",
                    "coord_frame": "Global",
                    "subcase_id": subcase_id,
                    "step_id": 0,
                    "location": "Node",
                    "component_order": ["Tx", "Ty"],
                    "smoothing_mode": "raw",
                    "property_group": null
                },
                "tolerance": {
                    "abs_tol": 1e-12,
                    "rel_tol": 1e-9,
                    "ref_floor": 1e-12,
                    "tier": "L1"
                },
                "samples": [
                    {
                        "external_id": ext_node_id,
                        "gp_index": null,
                        "values": [expected_ux, 0.0]
                    }
                ],
                "top_k": 3
            }
        ]
    })
}

fn minimal_uniaxial_quad4_bdf() -> String {
    // 1m x 1m single CQUAD4 plane-stress unit square, E = 200e9, nu = 0.3, t = 1.0,
    // left edge (GRID 1,4) Tx=0, bottom-left (GRID 1) Ty=0, right edge (GRID 2,3) Fx = 5e5 each
    // => total traction = 1e6 Pa => exact ux(right) = t*L/E = 5e-6 m, uy(top-left) = -nu*t*L/E = -1.5e-6 m.
    // Note: CQUAD4 uses shell section (6 DOFs/node), so we also clamp Tz,Rx,Ry,Rz on all nodes for clean membrane test,
    // or use PSHELL? Let's use a 1x1 CQUAD4 with SPC1 on 3456 so it's well-posed in 3D without rigid-body modes.
    [
        "SOL 101",
        "CEND",
        "SPC = 1",
        "SUBCASE 1",
        "  LOAD = 1",
        "BEGIN BULK",
        "GRID, 1, , 0.0, 0.0, 0.0",
        "GRID, 2, , 1.0, 0.0, 0.0",
        "GRID, 3, , 1.0, 1.0, 0.0",
        "GRID, 4, , 0.0, 1.0, 0.0",
        "CQUAD4, 1, 1, 1, 2, 3, 4",
        "PSHELL, 1, 1, 1.0, 1",
        "MAT1, 1, 2.0E+11, , 0.3",
        "SPC1, 1, 123456, 1",
        "SPC1, 1, 13456, 4",
        "SPC1, 1, 3456, 2, 3",
        "FORCE, 1, 2, 0, 5.0E+5, 1.0, 0.0, 0.0",
        "FORCE, 1, 3, 0, 5.0E+5, 1.0, 0.0, 0.0",
        "ENDDATA",
    ]
    .join("\n")
        + "\n"
}

// ============================================================================
// 1. Dependency Firewall Gate
// ============================================================================

#[test]
fn mcp_dependency_firewall_is_razor_thin() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let toml_text = fs::read_to_string(manifest_dir.join("Cargo.toml"))
        .expect("read crates/mcp/Cargo.toml");
    let deps = parse_dependencies_section(&toml_text);
    let allowed: BTreeSet<String> = [
        "control",
        "kernel",
        "kits",
        "fem-ir",
        "deck",
        "serde",
        "serde_json",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    assert_eq!(
        deps, allowed,
        "crates/mcp must depend ONLY on {allowed:?}, found {deps:?}"
    );
}

// ============================================================================
// 2. Full In-Process MCP Handshake + SQLite History/FTS5 + Evaluate Target
// ============================================================================

#[test]
fn mcp_in_process_full_handshake_sqlite_history_and_target_eval() {
    let dir = temp_dir("in_process");
    let db_path = dir.join("mcp_history.sqlite");
    let mut server = McpServer::new();

    // 1. initialize
    let init_resp = rpc_call(
        &mut server,
        1,
        "initialize",
        json!({
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "test-agent", "version": "0.1.0" }
        }),
    );
    assert_eq!(init_resp["result"]["protocolVersion"], MCP_PROTOCOL_VERSION);
    assert_eq!(init_resp["result"]["serverInfo"]["name"], MCP_SERVER_NAME);
    assert!(init_resp["result"]["capabilities"]["tools"].is_object());
    assert!(server.is_initialized());

    // 2. notifications/initialized -> no response (None)
    let notif = server.handle_line(
        &json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        })
        .to_string(),
    );
    assert!(notif.is_none(), "notification must not emit any response");

    // 3. ping
    let ping_resp = rpc_call(&mut server, 2, "ping", json!({}));
    assert_eq!(ping_resp["result"], json!({}));

    // 4. tools/list -> all 13 tools with complete JSON Schema
    let list_resp = rpc_call(&mut server, 3, "tools/list", json!({}));
    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), TOOL_NAMES.len());
    let listed_names: BTreeSet<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    let expected_names: BTreeSet<&str> = TOOL_NAMES.iter().copied().collect();
    assert_eq!(listed_names, expected_names);
    for tool in tools {
        assert!(tool["description"].as_str().is_some_and(|s| !s.is_empty()));
        assert_eq!(tool["inputSchema"]["type"], "object");
        assert!(tool["inputSchema"]["properties"].is_object());
    }

    // 5. load_deck (builtin uniaxial preset + SQLite attached)
    let (is_err, loaded) = tool_call(
        &mut server,
        4,
        "load_deck",
        json!({
            "preset": "uniaxial_quad4",
            "preset_params": {
                "length": 1.0,
                "nx": 2,
                "ny": 2,
                "e": 200e9,
                "nu": 0.3,
                "traction": 1e6,
                "thickness": 1.0,
                "units_tag": "SI"
            },
            "max_threads": 2,
            "max_memory_mb": 256,
            "sqlite_path": db_path.to_str().unwrap(),
            "session_id": "uniaxial_sess"
        }),
    );
    assert!(!is_err, "load_deck failed: {loaded}");
    assert_eq!(loaded["session_id"], "uniaxial_sess");
    assert_eq!(loaded["snapshot_id"], 1);
    assert_eq!(loaded["sqlite_attached"], true);
    assert_eq!(loaded["import_report"]["lossless"], true);
    assert!(loaded["catalog"]["num_nodes"].as_u64().unwrap() == 9);
    assert_eq!(server.session_count(), 1);

    // 6. catalog
    let (is_err, cat) = tool_call(&mut server, 5, "catalog", json!({ "session_id": "uniaxial_sess" }));
    assert!(!is_err);
    assert_eq!(cat["num_elements"], 4);

    // 7. preflight
    let (is_err, pre) = tool_call(
        &mut server,
        6,
        "preflight",
        json!({ "session_id": "uniaxial_sess" }),
    );
    assert!(!is_err);
    assert_eq!(pre["summary"]["num_nodes"], 9);
    assert_eq!(pre["memory_estimate"]["fits_budget"], true);
    assert!(pre["recommended_recipe"]["recipe_id"].as_str().is_some());
    assert!(pre["compatible_recipes"].as_array().unwrap().len() >= 10);

    // 8. solve (auto-dispatched SOL 101)
    let (is_err, solved) = tool_call(
        &mut server,
        7,
        "solve",
        json!({ "session_id": "uniaxial_sess" }),
    );
    assert!(!is_err, "solve failed: {solved}");
    assert_eq!(solved["sol"], "SOL 101");
    assert_eq!(solved["attempt_id"], 1);
    let eq_f = solved["equilibrium"]["force_error"].as_f64().unwrap();
    let eq_m = solved["equilibrium"]["moment_error"].as_f64().unwrap();
    let berr = solved["backward_error"].as_f64().unwrap();
    let cres = solved["max_constraint_residual"].as_f64().unwrap();
    assert!(eq_f < 1e-12, "eq_F = {eq_f}");
    assert!(eq_m < 1e-12, "eq_M = {eq_m}");
    assert!(berr < 1e-12, "berr = {berr}");
    assert!(cres < 1e-12, "cres = {cres}");

    // 9. evaluate_target against exact analytical ux(x=1) = t*L/E = 5e-6 m at bottom-right node (ext ID 3 in 2x2 grid)
    let target = uniaxial_golden_target(1, 3, 1e6 / 200e9);
    let (is_err, eval_rep) = tool_call(
        &mut server,
        8,
        "evaluate_target",
        json!({
            "session_id": "uniaxial_sess",
            "target": target
        }),
    );
    assert!(!is_err, "evaluate_target failed: {eval_rep}");
    assert_eq!(eval_rep["passed"], true);
    let rmse = eval_rep["quantities"][0]["rmse"].as_f64().unwrap();
    assert!(rmse < 1e-14, "rmse = {rmse}");

    // 10. query_history (SQLite attached!)
    let (is_err, hist) = tool_call(
        &mut server,
        9,
        "query_history",
        json!({
            "session_id": "uniaxial_sess",
            "table": "all"
        }),
    );
    assert!(!is_err, "query_history failed: {hist}");
    assert!(
        hist["interactions"].as_array().unwrap().len() >= 3,
        "expected session_created + solve_sol101 + evaluate_target interactions: {hist}"
    );
    assert!(!hist["snapshots"].as_array().unwrap().is_empty());
    assert_eq!(hist["evaluations"].as_array().unwrap().len(), 1);
    assert!(!hist["events"].as_array().unwrap().is_empty());

    // 11. search_history (FTS5)
    let (is_err, search_hits) = tool_call(
        &mut server,
        10,
        "search_history",
        json!({
            "session_id": "uniaxial_sess",
            "query": "uniaxial_tip_displacement"
        }),
    );
    assert!(!is_err, "search_history failed: {search_hits}");
    assert!(
        search_hits["count"].as_u64().unwrap() >= 1,
        "expected FTS5 hit for target name: {search_hits}"
    );

    // 12. close_session
    let (is_err, closed) = tool_call(
        &mut server,
        11,
        "close_session",
        json!({ "session_id": "uniaxial_sess" }),
    );
    assert!(!is_err);
    assert_eq!(closed["closed"], true);
    assert_eq!(closed["remaining_sessions"], 0);
    assert_eq!(server.session_count(), 0);

    // Accessing closed session returns structured SESSION_NOT_FOUND
    let (is_err, missing) = tool_call(
        &mut server,
        12,
        "catalog",
        json!({ "session_id": "uniaxial_sess" }),
    );
    assert!(is_err);
    assert_eq!(missing["domain"], "mcp");
    assert_eq!(missing["code"], "SESSION_NOT_FOUND");

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 3. Real `rustulation-mcp` Binary End-to-End Over Stdin/Stdout Pipes
// ============================================================================

#[test]
fn mcp_stdio_binary_end_to_end_handshake() {
    let bin = env!("CARGO_BIN_EXE_rustulation-mcp");
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn rustulation-mcp binary");

    let mut stdin = child.stdin.take().expect("take child stdin");
    let stdout = child.stdout.take().expect("take child stdout");
    let stderr = child.stderr.take().expect("take child stderr");
    let mut reader = BufReader::new(stdout);

    let send_and_read = |stdin: &mut std::process::ChildStdin,
                         reader: &mut BufReader<std::process::ChildStdout>,
                         msg: Value|
     -> Value {
        writeln!(stdin, "{msg}").expect("write request line");
        stdin.flush().expect("flush stdin");
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read response line");
        assert!(n > 0, "unexpected EOF from rustulation-mcp stdout");
        serde_json::from_str(line.trim()).expect("stdout line must be clean JSON-RPC 2.0")
    };

    // initialize
    let init = send_and_read(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        }),
    );
    assert_eq!(init["id"], 1);
    assert_eq!(init["result"]["serverInfo"]["name"], MCP_SERVER_NAME);

    // notifications/initialized (must NOT produce stdout output!)
    writeln!(
        stdin,
        "{}",
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" })
    )
    .expect("write notification");
    stdin.flush().expect("flush notification");

    // tools/list (id=2 must be the very next line on stdout!)
    let list = send_and_read(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }),
    );
    assert_eq!(list["id"], 2);
    assert_eq!(
        list["result"]["tools"].as_array().unwrap().len(),
        TOOL_NAMES.len()
    );

    // load_deck
    let load = send_and_read(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "load_deck",
                "arguments": {
                    "preset": "uniaxial_quad4",
                    "preset_params": { "nx": 2, "ny": 2, "e": 200e9, "traction": 1e6, "units_tag": "SI" },
                    "max_threads": 1
                }
            }
        }),
    );
    assert_eq!(load["result"]["isError"], false);
    let sid = load["result"]["structuredContent"]["session_id"]
        .as_str()
        .expect("session_id")
        .to_string();

    // preflight
    let pre = send_and_read(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "preflight",
                "arguments": { "session_id": sid }
            }
        }),
    );
    assert_eq!(pre["result"]["isError"], false);
    let rec_id = pre["result"]["structuredContent"]["recommended_recipe"]["recipe_id"]
        .as_str()
        .expect("recommended recipe_id")
        .to_string();

    // solve
    let solve = send_and_read(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "solve",
                "arguments": { "session_id": sid, "recipe_id": rec_id }
            }
        }),
    );
    assert_eq!(solve["result"]["isError"], false);
    assert!(
        solve["result"]["structuredContent"]["equilibrium"]["force_error"]
            .as_f64()
            .unwrap()
            < 1e-12
    );

    // evaluate_target
    let eval = send_and_read(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "evaluate_target",
                "arguments": {
                    "session_id": sid,
                    "target": uniaxial_golden_target(1, 3, 1e6 / 200e9)
                }
            }
        }),
    );
    assert_eq!(eval["result"]["isError"], false);
    assert_eq!(eval["result"]["structuredContent"]["passed"], true);

    // close_session
    let close = send_and_read(
        &mut stdin,
        &mut reader,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "close_session",
                "arguments": { "session_id": sid }
            }
        }),
    );
    assert_eq!(close["result"]["isError"], false);
    assert_eq!(close["result"]["structuredContent"]["closed"], true);

    // Close stdin so server terminates cleanly.
    drop(stdin);
    let status = child.wait().expect("wait for rustulation-mcp");
    assert!(status.success(), "rustulation-mcp exited with {status}");

    // Ensure no trailing garbage on stdout and no fatal errors on stderr.
    let mut extra_stdout = String::new();
    let extra_bytes = reader.read_line(&mut extra_stdout).unwrap();
    assert_eq!(extra_bytes, 0, "unexpected extra stdout: {extra_stdout:?}");
    let stderr_text: String = BufReader::new(stderr)
        .lines()
        .map(|l| l.unwrap_or_default())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        stderr_text.is_empty(),
        "unexpected stderr on clean run: {stderr_text}"
    );
}

// ============================================================================
// 4. Auto-Solve Error Recovery (Lagrange + AutoSPC -> Preflight -> Retry)
// ============================================================================

#[test]
fn mcp_auto_solve_error_recovery_lagrange_autospc_to_preflight_recipe() {
    let dir = temp_dir("auto_solve_recovery");
    let bdf_path = dir.join("uniaxial_shell.bdf");
    fs::write(&bdf_path, minimal_uniaxial_quad4_bdf()).expect("write bdf");

    let mut server = McpServer::new();

    // Load real .bdf deck
    let (is_err, loaded) = tool_call(
        &mut server,
        1,
        "load_deck",
        json!({
            "path": bdf_path.to_str().unwrap(),
            "units_tag": "SI",
            "max_threads": 2
        }),
    );
    assert!(!is_err, "load_deck .bdf failed: {loaded}");
    let sid = loaded["session_id"].as_str().unwrap().to_string();
    assert_eq!(loaded["import_report"]["lossless"], true);

    // Attempt forbidden combination: Lagrange + AutoSPC
    let (is_err, err_diag) = tool_call(
        &mut server,
        2,
        "solve",
        json!({
            "session_id": sid,
            "constraint": "lagrange",
            "solver": "faer_lu",
            "enable_auto_spc": true
        }),
    );
    assert!(is_err, "Lagrange + AutoSPC must fail with isError=true");
    assert_eq!(err_diag["code"], "CAPABILITY_MISMATCH");
    assert_eq!(err_diag["domain"], "kernel.plugin");
    assert_eq!(err_diag["context"]["constraint_method"], "lagrange");
    assert_eq!(err_diag["context"]["enable_auto_spc"], true);
    assert!(
        !err_diag["suggestions"].as_array().unwrap().is_empty(),
        "expected actionable suggestions in diagnostic: {err_diag}"
    );

    // Inspect last_failed_attempt -> populated!
    let (is_err, failed_info) = tool_call(
        &mut server,
        3,
        "last_failed_attempt",
        json!({ "session_id": sid }),
    );
    assert!(!is_err);
    assert_eq!(failed_info["has_failed_attempt"], true);
    assert_eq!(
        failed_info["last_failed_attempt"]["error_code"],
        "CAPABILITY_MISMATCH"
    );
    assert_eq!(failed_info["last_failed_attempt"]["attempt_id"], 1);

    // Run preflight to get a validator-certified recommended recipe
    let (is_err, pre) = tool_call(&mut server, 4, "preflight", json!({ "session_id": sid }));
    assert!(!is_err);
    for recipe in pre["compatible_recipes"].as_array().unwrap() {
        let is_lagrange = recipe["constraint_method"]["method"] == "lagrange";
        let auto_spc = recipe["enable_auto_spc"].as_bool().unwrap();
        assert!(
            !(is_lagrange && auto_spc),
            "preflight menu must never emit Lagrange + AutoSPC: {recipe}"
        );
    }
    let rec_recipe_id = pre["recommended_recipe"]["recipe_id"]
        .as_str()
        .unwrap()
        .to_string();

    // Retry with preflight's recommended recipe -> succeeds cleanly!
    let (is_err, solved) = tool_call(
        &mut server,
        5,
        "solve",
        json!({
            "session_id": sid,
            "recipe_id": rec_recipe_id
        }),
    );
    assert!(!is_err, "recommended recipe solve failed: {solved}");
    assert_eq!(solved["attempt_id"], 2);
    assert!(solved["equilibrium"]["force_error"].as_f64().unwrap() < 1e-12);
    assert!(solved["equilibrium"]["moment_error"].as_f64().unwrap() < 1e-12);
    assert!(solved["max_constraint_residual"].as_f64().unwrap() < 1e-12);
    assert!(solved["backward_error"].as_f64().unwrap() < 1e-12);

    // P0-2 transactional isolation: a subsequent failing attempt leaves accepted snapshot intact!
    let (is_err, err_diag2) = tool_call(
        &mut server,
        6,
        "solve",
        json!({
            "session_id": sid,
            "constraint": "lagrange",
            "solver": "faer_lu",
            "enable_auto_spc": true
        }),
    );
    assert!(is_err);
    assert_eq!(err_diag2["code"], "CAPABILITY_MISMATCH");

    let (is_err, failed_info2) = tool_call(
        &mut server,
        7,
        "last_failed_attempt",
        json!({ "session_id": sid }),
    );
    assert!(!is_err);
    assert_eq!(failed_info2["last_failed_attempt"]["attempt_id"], 3);

    // Accepted result from attempt 2 is STILL intact and passes evaluate_target!
    let (is_err, eval_after_fail) = tool_call(
        &mut server,
        8,
        "evaluate_target",
        json!({
            "session_id": sid,
            "target": uniaxial_golden_target(1, 2, 1e6 / 200e9)
        }),
    );
    assert!(!is_err, "accepted snapshot was corrupted by failed attempt: {eval_after_fail}");
    assert_eq!(eval_after_fail["passed"], true);

    let _ = fs::remove_dir_all(&dir);
}

// ============================================================================
// 5. Mutation + Rollback + Deduplicated `unique_mesh_arcs == 1`
// ============================================================================

#[test]
fn mcp_mutation_preview_apply_rollback_and_mesh_structural_sharing() {
    let mut server = McpServer::new();

    let (is_err, loaded) = tool_call(
        &mut server,
        1,
        "load_deck",
        json!({
            "preset": "uniaxial_quad4",
            "preset_params": { "nx": 2, "ny": 2, "e": 200e9, "traction": 1e6, "units_tag": "SI" }
        }),
    );
    assert!(!is_err);
    let sid = loaded["session_id"].as_str().unwrap().to_string();

    // Solve snapshot 1
    let (is_err, s1) = tool_call(&mut server, 2, "solve", json!({ "session_id": sid }));
    assert!(!is_err);
    let u1 = s1["max_displacement"].as_f64().unwrap();

    // Preview doubling Young's modulus E: 200e9 -> 400e9
    let mut_double_e = json!({
        "op": "update_material_param",
        "target": { "by": "external_id", "value": 1 },
        "param": "E",
        "value": 400e9
    });
    let (is_err, prev) = tool_call(
        &mut server,
        3,
        "preview_mutation",
        json!({ "session_id": sid, "mutation": mut_double_e }),
    );
    assert!(!is_err, "preview_mutation failed: {prev}");
    assert_eq!(prev["valid"], true);
    assert_eq!(prev["invalidates_sparsity_pattern"], false);
    assert!(!prev["diffs"].as_array().unwrap().is_empty());

    // Apply mutation -> snapshot 2
    let (is_err, app2) = tool_call(
        &mut server,
        4,
        "apply_mutation",
        json!({
            "session_id": sid,
            "mutation": mut_double_e,
            "message": "Double E to 400 GPa"
        }),
    );
    assert!(!is_err, "apply_mutation failed: {app2}");
    assert_eq!(app2["snapshot_id"], 2);
    assert_eq!(app2["memory_usage"]["unique_mesh_arcs"], 1);

    // Solve snapshot 2 -> displacement halves exactly
    let (is_err, s2) = tool_call(&mut server, 5, "solve", json!({ "session_id": sid }));
    assert!(!is_err);
    let u2 = s2["max_displacement"].as_f64().unwrap();
    assert!(
        ((u2 - u1 * 0.5).abs() / u1) < 1e-12,
        "expected u2 = 0.5 * u1, got u1={u1}, u2={u2}"
    );

    // Apply second mutation (ScaleLoad x2) -> snapshot 3
    let (is_err, app3) = tool_call(
        &mut server,
        6,
        "apply_mutation",
        json!({
            "session_id": sid,
            "mutation": {
                "op": "scale_load",
                "target": { "by": "external_id", "value": 1 },
                "factor": 2.0
            },
            "message": "Double traction"
        }),
    );
    assert!(!is_err, "second apply_mutation failed: {app3}");
    assert_eq!(app3["snapshot_id"], 3);

    // Inspect snapshot_list: 3 snapshots, lineage [1, 2, 3], unique_mesh_arcs == 1!
    let (is_err, snaps) = tool_call(
        &mut server,
        7,
        "snapshot_list",
        json!({ "session_id": sid }),
    );
    assert!(!is_err);
    assert_eq!(snaps["current_snapshot_id"], 3);
    assert_eq!(snaps["lineage"], json!([1, 2, 3]));
    assert_eq!(snaps["snapshots"].as_array().unwrap().len(), 3);
    assert_eq!(
        snaps["memory_usage"]["unique_mesh_arcs"], 1,
        "Arc<MeshIR> structural sharing broken across snapshots: {snaps}"
    );

    // Roll back to snapshot 1
    let (is_err, rb) = tool_call(
        &mut server,
        8,
        "rollback",
        json!({ "session_id": sid, "snapshot_id": 1 }),
    );
    assert!(!is_err, "rollback failed: {rb}");
    assert_eq!(rb["snapshot_id"], 1);
    assert_eq!(rb["memory_usage"]["unique_mesh_arcs"], 1);

    let (is_err, snaps_after) = tool_call(
        &mut server,
        9,
        "snapshot_list",
        json!({ "session_id": sid }),
    );
    assert!(!is_err);
    assert_eq!(snaps_after["current_snapshot_id"], 1);
    assert_eq!(snaps_after["lineage"], json!([1]));
    assert_eq!(snaps_after["memory_usage"]["unique_mesh_arcs"], 1);

    // Re-solve after rollback matches original u1
    let (is_err, s_restored) = tool_call(&mut server, 10, "solve", json!({ "session_id": sid }));
    assert!(!is_err);
    let u_restored = s_restored["max_displacement"].as_f64().unwrap();
    assert!(((u_restored - u1).abs() / u1) < 1e-12);
}

// ============================================================================
// 6. Multi-SOL Dispatch (SOL 103 / 105 / 106) & JSON-RPC Edge Cases
// ============================================================================

#[test]
fn mcp_sol103_sol105_sol106_auto_dispatch_and_protocol_edge_cases() {
    let dir = temp_dir("multi_sol");
    let mut server = McpServer::new();

    // --- SOL 106 (Drucker-Prager builtin preset) ---
    let (is_err, dp_load) = tool_call(
        &mut server,
        1,
        "load_deck",
        json!({
            "preset": "drucker_prager_quad4",
            "max_threads": 2
        }),
    );
    assert!(!is_err, "drucker_prager load failed: {dp_load}");
    let dp_sid = dp_load["session_id"].as_str().unwrap().to_string();

    let (is_err, dp_solve) = tool_call(
        &mut server,
        2,
        "solve",
        json!({
            "session_id": dp_sid,
            "load_targets": [0.5, 1.0],
            "method": "full_newton"
        }),
    );
    assert!(!is_err, "SOL 106 solve failed: {dp_solve}");
    assert_eq!(dp_solve["sol"], "SOL 106");
    assert!((dp_solve["final_load_factor"].as_f64().unwrap() - 1.0).abs() < 1e-12);
    assert!(dp_solve["equilibrium"]["force_error"].as_f64().unwrap() < 1e-9);
    assert!(!dp_solve["increments"].as_array().unwrap().is_empty());

    // --- SOL 103 (Normal Modes BDF) ---
    let l = 2.0_f64;
    let e_mod = 2.1e11_f64;
    let rho = 7850.0_f64;
    let area = 2.5e-3_f64;
    let i_val = 0.05_f64.powi(4) / 12.0;
    let n_elem = 8usize;
    let dx = l / (n_elem as f64);
    let mut bdf103 = vec![
        "SOL 103".to_string(),
        "CEND".to_string(),
        "SPC = 1".to_string(),
        "METHOD = 1".to_string(),
        "BEGIN BULK".to_string(),
        "PARAM,COUPMASS,1".to_string(),
        "EIGRL, 1, , , 3".to_string(),
        format!("MAT1, 1, {e_mod:.6E}, , 0.3, {rho:.6E}"),
        format!(
            "PBAR, 1, 1, {area:.8E}, {i_val:.8E}, {i_val:.8E}, {:.8E}",
            1.5 * i_val
        ),
        "SPC1, 1, 123456, 1".to_string(),
    ];
    for idx in 0..=n_elem {
        let gid = idx + 1;
        bdf103.push(format!("GRID, {gid}, , {:.8}, 0.0, 0.0", (idx as f64) * dx));
        if idx > 0 {
            bdf103.push(format!("CBAR, {idx}, 1, {idx}, {gid}, 0.0, 1.0, 0.0"));
        }
    }
    bdf103.push("ENDDATA".to_string());
    let bdf103_path = dir.join("cantilever_103.bdf");
    fs::write(&bdf103_path, bdf103.join("\n") + "\n").expect("write sol103 bdf");

    let (is_err, load103) = tool_call(
        &mut server,
        3,
        "load_deck",
        json!({ "path": bdf103_path.to_str().unwrap() }),
    );
    assert!(!is_err, "load sol103 failed: {load103}");
    let sid103 = load103["session_id"].as_str().unwrap().to_string();

    let (is_err, res103) = tool_call(&mut server, 4, "solve", json!({ "session_id": sid103 }));
    assert!(!is_err, "SOL 103 solve failed: {res103}");
    assert_eq!(res103["sol"], "SOL 103");
    let freqs = res103["frequencies_hz"].as_array().unwrap();
    assert_eq!(freqs.len(), 3);
    assert!(freqs[0].as_f64().unwrap() > 1.0);

    // --- SOL 105 (Linear Buckling BDF) ---
    let l_b = 4.0_f64;
    let e_b = 2.0e11_f64;
    let area_b = 1.0e-3_f64;
    let i1_b = 1.0e-6_f64;
    let i2_b = 4.0e-6_f64;
    let p_ref = 1000.0_f64;
    let n_b = 8usize;
    let dx_b = l_b / (n_b as f64);
    let mut bdf105 = vec![
        "SOL 105".to_string(),
        "CEND".to_string(),
        "SPC = 1".to_string(),
        "SUBCASE 1".to_string(),
        "  LOAD = 1".to_string(),
        "SUBCASE 2".to_string(),
        "  STATSUB = 1".to_string(),
        "  METHOD = 1".to_string(),
        "BEGIN BULK".to_string(),
        "EIGRL, 1, , , 2".to_string(),
        format!("MAT1, 1, {e_b:.6E}, , 0.3"),
        format!("PBAR, 1, 1, {area_b:.6E}, {i1_b:.6E}, {i2_b:.6E}, 2.0E-6"),
        "SPC1, 1, 123456, 1".to_string(),
        format!("FORCE, 1, {}, 0, 1.0, -{p_ref:.4}, 0.0, 0.0", n_b + 1),
    ];
    for idx in 0..=n_b {
        let gid = idx + 1;
        bdf105.push(format!("GRID, {gid}, , {:.6}, 0.0, 0.0", (idx as f64) * dx_b));
        if idx > 0 {
            bdf105.push(format!("CBAR, {idx}, 1, {idx}, {gid}, 0.0, 1.0, 0.0"));
        }
    }
    bdf105.push("ENDDATA".to_string());
    let bdf105_path = dir.join("column_105.bdf");
    fs::write(&bdf105_path, bdf105.join("\n") + "\n").expect("write sol105 bdf");

    let (is_err, load105) = tool_call(
        &mut server,
        5,
        "load_deck",
        json!({ "path": bdf105_path.to_str().unwrap() }),
    );
    assert!(!is_err, "load sol105 failed: {load105}");
    let sid105 = load105["session_id"].as_str().unwrap().to_string();

    let (is_err, res105) = tool_call(&mut server, 6, "solve", json!({ "session_id": sid105 }));
    assert!(!is_err, "SOL 105 solve failed: {res105}");
    assert_eq!(res105["sol"], "SOL 105");
    let factors = res105["buckling_factors"].as_array().unwrap();
    assert_eq!(factors.len(), 2);
    assert!(factors[0].as_f64().unwrap() > 1.0);

    // --- SQLite not attached error on query_history ---
    let (is_err, no_sql) = tool_call(
        &mut server,
        7,
        "query_history",
        json!({ "session_id": dp_sid }),
    );
    assert!(is_err);
    assert_eq!(no_sql["code"], "SQLITE_NOT_ATTACHED");

    // --- JSON-RPC protocol error codes ---
    let parse_err: Value =
        serde_json::from_str(&server.handle_line("{bad json").unwrap()).unwrap();
    assert_eq!(parse_err["error"]["code"], -32700);

    let invalid_req: Value = serde_json::from_str(
        &server
            .handle_line(&json!({ "jsonrpc": "1.0", "id": 99, "method": "ping" }).to_string())
            .unwrap(),
    )
    .unwrap();
    assert_eq!(invalid_req["error"]["code"], -32600);

    let method_nf = rpc_call(&mut server, 100, "unknown/method", json!({}));
    assert_eq!(method_nf["error"]["code"], -32601);

    let tool_nf = rpc_call(
        &mut server,
        101,
        "tools/call",
        json!({ "name": "nonexistent_tool", "arguments": {} }),
    );
    assert_eq!(tool_nf["error"]["code"], -32602);

    assert!(server.handle_line("   \n").is_none());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mcp_sol108_sol111_frequency_response_dispatch_and_schema() {
    let dir = temp_dir("freq_sol108_111");
    let mut server = McpServer::new();

    // Verify solve tool schema advertises 108 and 111 (integer & string forms)
    let list_resp = rpc_call(&mut server, 1, "tools/list", json!({}));
    let tools = list_resp["result"]["tools"].as_array().unwrap();
    let solve_tool = tools.iter().find(|t| t["name"] == "solve").unwrap();
    let sol_one_of = solve_tool["inputSchema"]["properties"]["sol"]["oneOf"]
        .as_array()
        .unwrap();
    let int_enum = sol_one_of[0]["enum"].as_array().unwrap();
    let str_enum = sol_one_of[1]["enum"].as_array().unwrap();
    assert!(int_enum.contains(&json!(108)));
    assert!(int_enum.contains(&json!(111)));
    assert!(str_enum.contains(&json!("108")));
    assert!(str_enum.contains(&json!("111")));

    // SDOF harmonic oscillator: k = 4000 N/m, m = 1.0 kg, g = 0.04, F0 = 25.0 N
    let k = 4000.0_f64;
    let m = 1.0_f64;
    let g = 0.04_f64;
    let f0 = 25.0_f64;
    let f_n = (k / m).sqrt() / (2.0 * std::f64::consts::PI);
    let expected_peak = f0 / (g * k);

    let bdf_108 = format!(
        "\
SOL 108
CEND
SPC = 1
FREQUENCY = 10
DLOAD = 50
BEGIN BULK
PARAM,G,{g}
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
SPC1, 1, 123456, 1
SPC1, 1, 23456, 2
CELAS2, 1, {k}, 1, 1, 2, 1
CONM2, 2, 2, 0, {m}
DAREA, 30, 2, 1, {f0}
TABLED1, 40
, 0.0, 1.0, 100.0, 1.0, ENDT
RLOAD1, 20, 30, , , 40
DLOAD, 50, 1.0, 1.0, 20
FREQ, 10, 0.0, {f_n:.12}, 25.0
ENDDATA
"
    );
    let bdf_111 = format!(
        "\
SOL 111
CEND
SPC = 1
METHOD = 1
FREQUENCY = 10
DLOAD = 50
BEGIN BULK
PARAM,G,{g}
EIGRL, 1, , , 1
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
SPC1, 1, 123456, 1
SPC1, 1, 23456, 2
CELAS2, 1, {k}, 1, 1, 2, 1
CONM2, 2, 2, 0, {m}
DAREA, 30, 2, 1, {f0}
TABLED1, 40
, 0.0, 1.0, 100.0, 1.0, ENDT
RLOAD1, 20, 30, , , 40
DLOAD, 50, 1.0, 1.0, 20
FREQ, 10, 0.0, {f_n:.12}, 25.0
ENDDATA
"
    );

    let path_108 = dir.join("sdof_108.bdf");
    let path_111 = dir.join("sdof_111.bdf");
    fs::write(&path_108, bdf_108).expect("write sol108 bdf");
    fs::write(&path_111, bdf_111).expect("write sol111 bdf");

    // SOL 108 auto-dispatch
    let (is_err, load108) = tool_call(
        &mut server,
        2,
        "load_deck",
        json!({ "path": path_108.to_str().unwrap() }),
    );
    assert!(!is_err, "load sol108 failed: {load108}");
    let sid108 = load108["session_id"].as_str().unwrap().to_string();

    let (is_err, res108) = tool_call(&mut server, 3, "solve", json!({ "session_id": sid108 }));
    assert!(!is_err, "SOL 108 solve failed: {res108}");
    assert_eq!(res108["sol"], "SOL 108");
    assert_eq!(res108["frequencies_hz"].as_array().unwrap().len(), 3);
    let peak108 = res108["peak_displacement_mag"].as_f64().unwrap();
    assert!(
        (peak108 - expected_peak).abs() / expected_peak < 1e-11,
        "SOL 108 peak mismatch: got {peak108}, expected {expected_peak}"
    );
    assert!(res108["max_backward_error"].as_f64().unwrap() < 1e-12);

    // SOL 111 auto-dispatch + explicit sol="111" override
    let (is_err, load111) = tool_call(
        &mut server,
        4,
        "load_deck",
        json!({ "path": path_111.to_str().unwrap() }),
    );
    assert!(!is_err, "load sol111 failed: {load111}");
    let sid111 = load111["session_id"].as_str().unwrap().to_string();

    let (is_err, res111) = tool_call(
        &mut server,
        5,
        "solve",
        json!({ "session_id": sid111, "sol": "111", "num_modes": 1 }),
    );
    assert!(!is_err, "SOL 111 solve failed: {res111}");
    assert_eq!(res111["sol"], "SOL 111");
    assert_eq!(res111["num_modes_used"], 1);
    assert_eq!(res111["frequencies_hz"].as_array().unwrap().len(), 3);
    let peak111 = res111["peak_displacement_mag"].as_f64().unwrap();
    assert!(
        (peak111 - expected_peak).abs() / expected_peak < 1e-11,
        "SOL 111 peak mismatch: got {peak111}, expected {expected_peak}"
    );
    assert!((peak111 - peak108).abs() / peak108 < 1e-11);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mcp_solve_supports_adaptive_auto_solver_amg_and_opt_in_profiling() {
    let dir = temp_dir("mcp_auto_profile");
    let trace_path = dir.join("mcp_auto.trace.json");
    let mut server = McpServer::new();

    let (is_err, load) = tool_call(
        &mut server,
        1,
        "load_deck",
        json!({ "preset": "uniaxial_quad4", "nx": 8, "ny": 4 }),
    );
    assert!(!is_err, "load failed: {load}");
    let sid = load["session_id"].as_str().unwrap().to_string();

    // 1. Default solve (profile omitted -> no profile_report overhead)
    let (is_err, ref_solve) = tool_call(&mut server, 2, "solve", json!({ "session_id": sid }));
    assert!(!is_err, "ref solve failed: {ref_solve}");
    assert!(ref_solve.get("profile_report").is_none());
    let u_ref = ref_solve["max_displacement"].as_f64().unwrap();

    // 2. Adaptive solver="auto" with opt-in profile=true + trace_path
    let (is_err, auto_solve) = tool_call(
        &mut server,
        3,
        "solve",
        json!({
            "session_id": sid,
            "solver": "auto",
            "profile": true,
            "trace_path": trace_path.to_str().unwrap()
        }),
    );
    assert!(!is_err, "auto solve failed: {auto_solve}");
    let u_auto = auto_solve["max_displacement"].as_f64().unwrap();
    assert!((u_auto - u_ref).abs() <= 1e-11 * (1.0 + u_ref.abs()));
    assert!(auto_solve.get("auto_solver_plan").is_some());
    assert!(auto_solve["profile_report"]["span_count"].as_u64().unwrap() >= 5);
    assert!(trace_path.is_file());

    // 3. Explicit PCG + AMG preconditioner through MCP
    let (is_err, amg_solve) = tool_call(
        &mut server,
        4,
        "solve",
        json!({
            "session_id": sid,
            "solver": "pcg",
            "precond": "amg",
            "tol": 1e-11,
            "max_iters": 500
        }),
    );
    assert!(!is_err, "amg solve failed: {amg_solve}");
    let u_amg = amg_solve["max_displacement"].as_f64().unwrap();
    assert!((u_amg - u_ref).abs() <= 1e-9 * (1.0 + u_ref.abs()));

    let _ = fs::remove_dir_all(&dir);
}
