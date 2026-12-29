#!/usr/bin/env python3
"""Showcase 06: AI-Native Autonomous Loop via MCP
(13 Tools + Failure Trial-Probe Self-Healing + Preflight + Tree Rollback + SQLite).

Highlights vs Traditional CAE ("edit card -> crash -> grep 100k-line .f06 -> re-run from scratch"):
  - Speaks real JSON-RPC 2.0 over stdio to `rustulation-mcp`.
  - Part 1 (Probe-Driven Self-Healing):
      (a) Starved PCG (`precond="identity", max_iters=3`) fails -> MCP runs a strictly read-only
          trial probe and returns `verified_by_trial=True` `next_tools[0]` (`precond="amg"`).
          Agent executes `next_tools[0]` verbatim -> converges in 1 follow-up call!
      (b) Unconstrained rigid-body model (`remove_bc` strips all supports) fails -> MCP detects
          `underconstrained_rigid_body_mode` (`missing_rigid_body_dofs=["Tx","Ty"]`), runs a
          read-only trial `update_bc` + solve (zero mutation to live snapshots), and returns
          executable `next_tools[0..1]`. Agent executes them verbatim -> self-heals & converges!
  - Part 2 (Branching Exploration & Sub-ms Rollback):
      Preflight -> Branch A (`solver="auto"`, opt-in profile) -> Branch B (Steel 3x E) ->
      sub-millisecond `rollback` to root -> Branch C (2x load + SA-AMG), verifying all branches
      share 1 deduplicated `Arc<MeshIR>` + persistent SQLite audit trail.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "demos" / "out"


class McpClient:
    def __init__(self, bin_path: Path):
        self._proc = subprocess.Popen(
            [str(bin_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=REPO_ROOT,
        )
        self._next_id = 1

    def rpc(self, method: str, params: dict | None = None) -> dict:
        req_id = self._next_id
        self._next_id += 1
        req = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            req["params"] = params
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"MCP server exited early: {err}")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"MCP JSON-RPC error on {method}: {resp['error']}")
        return resp["result"]

    def call_tool_raw(self, name: str, arguments: dict) -> tuple[bool, dict]:
        res = self.rpc("tools/call", {"name": name, "arguments": arguments})
        is_err = bool(res.get("isError"))
        payload = res.get("structuredContent") or json.loads(res["content"][0]["text"])
        return is_err, payload

    def call_tool(self, name: str, arguments: dict) -> dict:
        is_err, payload = self.call_tool_raw(name, arguments)
        if is_err:
            raise RuntimeError(f"MCP tool '{name}' failed: {payload}")
        return payload

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        self._proc.wait(timeout=5)


def run_showcase() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sqlite_path = OUT_DIR / "showcase_06_mcp.sqlite"
    trace_path = OUT_DIR / "showcase_06_mcp_branch_a.trace.json"
    for p in (sqlite_path, trace_path):
        if p.exists():
            p.unlink()

    subprocess.run(
        ["cargo", "build", "--release", "--locked", "-p", "mcp", "--bin", "rustulation-mcp"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    bin_path = REPO_ROOT / "target" / "release" / "rustulation-mcp"
    client = McpClient(bin_path)
    try:
        client.rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "rustulation-showcase", "version": "1.0"},
            },
        )
        tools = client.rpc("tools/list")["tools"]
        tool_count = len(tools)

        # ====================================================================
        # PART 1A: Self-Healing Iterative Non-Convergence (Read-Only AMG Trial)
        # ====================================================================
        loaded = client.call_tool(
            "load_deck",
            {
                "preset": "uniaxial_quad4",
                "preset_params": {
                    "length": 2.0,
                    "nx": 40,
                    "ny": 10,
                    "e": 70000.0,
                    "nu": 0.33,
                    "traction": 100.0,
                    "thickness": 1.0,
                    "units_tag": "SI",
                },
                "session_id": "ai_demo",
                "sqlite_path": str(sqlite_path),
            },
        )
        root_snap = loaded["snapshot_id"]
        mat_ext_id = loaded["catalog"]["materials"][0]["external_id"]
        load_name = loaded["catalog"]["loads"][0]["name"]

        # Deliberately starve PCG (identity precond, max_iters=3)
        is_err, err_iter = client.call_tool_raw(
            "solve",
            {
                "session_id": "ai_demo",
                "solver": "pcg",
                "precond": "identity",
                "max_iters": 3,
                "tol": 1e-10,
            },
        )
        assert is_err, "Expected starved PCG to fail"
        rec_iter = err_iter["agent_recovery"]
        assert rec_iter["root_cause"] == "iterative_solver_nonconvergence"
        assert rec_iter["probe_evidence"]["trial_amg_verified"] is True
        iter_next0 = rec_iter["next_tools"][0]
        assert iter_next0["tool"] == "solve" and iter_next0["arguments"]["precond"] == "amg"
        # Agent executes next_tools[0] verbatim!
        healed_iter = client.call_tool(iter_next0["tool"], iter_next0["arguments"])
        assert healed_iter["subcases"][0]["max_displacement"] > 0.0

        # ====================================================================
        # PART 1B: Self-Healing Unconstrained Rigid-Body Mode (Read-Only BC Trial)
        # ====================================================================
        rbm_loaded = client.call_tool(
            "load_deck",
            {"preset": "uniaxial_quad4", "session_id": "ai_faulty_rbm"},
        )
        bc_id = rbm_loaded["catalog"]["boundary_conditions"][0]["internal_id"]
        client.call_tool(
            "apply_mutation",
            {
                "session_id": "ai_faulty_rbm",
                "mutation": {"op": "remove_bc", "target": {"by": "internal_id", "value": bc_id}},
                "message": "Simulate user/agent forgetting all supports",
            },
        )
        snaps_before_probe = len(
            client.call_tool("snapshot_list", {"session_id": "ai_faulty_rbm"})["snapshots"]
        )
        is_err_rbm, err_rbm = client.call_tool_raw(
            "solve", {"session_id": "ai_faulty_rbm", "solver": "faer_llt"}
        )
        assert is_err_rbm, "Expected unrestrained model to fail"
        snaps_after_probe = len(
            client.call_tool("snapshot_list", {"session_id": "ai_faulty_rbm"})["snapshots"]
        )
        assert snaps_before_probe == snaps_after_probe, "Diagnostic probe must be strictly read-only"

        rec_rbm = err_rbm["agent_recovery"]
        assert rec_rbm["root_cause"] == "underconstrained_rigid_body_mode"
        assert rec_rbm["probe_evidence"]["trial_solve_verified"] is True
        rbm_next0 = rec_rbm["next_tools"][0]
        rbm_next1 = rec_rbm["next_tools"][1]
        # Agent blindly executes next_tools[0] (update_bc) then next_tools[1] (solve) verbatim!
        client.call_tool(rbm_next0["tool"], rbm_next0["arguments"])
        healed_rbm = client.call_tool(rbm_next1["tool"], rbm_next1["arguments"])
        assert healed_rbm["subcases"][0]["backward_error"] < 1e-10
        client.call_tool("close_session", {"session_id": "ai_faulty_rbm"})

        # ====================================================================
        # PART 2: Preflight + Multi-Branch Exploration + Sub-ms Rollback
        # ====================================================================
        pf = client.call_tool("preflight", {"session_id": "ai_demo"})
        sol_a = client.call_tool(
            "solve",
            {
                "session_id": "ai_demo",
                "solver": "auto",
                "profile": True,
                "trace_path": str(trace_path),
            },
        )
        disp_a = sol_a["subcases"][0]["max_displacement"]

        client.call_tool(
            "apply_mutation",
            {
                "session_id": "ai_demo",
                "mutation": {
                    "op": "update_material_param",
                    "target": {"by": "external_id", "value": mat_ext_id},
                    "param": "E",
                    "value": 210000.0,
                },
                "message": "Branch B: switch aluminum -> steel (E=210 GPa)",
            },
        )
        sol_b = client.call_tool("solve", {"session_id": "ai_demo", "solver": "auto"})
        disp_b = sol_b["subcases"][0]["max_displacement"]

        t_rb = time.perf_counter()
        client.call_tool("rollback", {"session_id": "ai_demo", "snapshot_id": root_snap})
        rollback_ms = (time.perf_counter() - t_rb) * 1e3

        client.call_tool(
            "apply_mutation",
            {
                "session_id": "ai_demo",
                "mutation": {
                    "op": "scale_load",
                    "target": {"by": "name", "value": load_name},
                    "factor": 2.0,
                },
                "base_snapshot_id": root_snap,
                "branch_id": "overload_2x",
                "message": "Branch C: 2x overload from root with SA-AMG PCG",
            },
        )
        sol_c = client.call_tool(
            "solve",
            {"session_id": "ai_demo", "solver": "pcg", "precond": "amg", "tol": 1e-10},
        )
        disp_c = sol_c["subcases"][0]["max_displacement"]

        snaps = client.call_tool("snapshot_list", {"session_id": "ai_demo"})
        history = client.call_tool("query_history", {"session_id": "ai_demo", "limit": 20})
        client.call_tool("close_session", {"session_id": "ai_demo"})
    finally:
        client.close()

    with sqlite3.connect(sqlite_path) as conn:
        bench_rows = conn.execute("SELECT COUNT(*) FROM solver_benchmarks").fetchone()[0]

    ratio_b = disp_a / disp_b
    ratio_c = disp_c / disp_a
    assert abs(ratio_b - 3.0) < 1e-3, f"expected 3x stiffer, got {ratio_b}"
    assert abs(ratio_c - 2.0) < 1e-3, f"expected 2x disp, got {ratio_c}"

    unique_mesh_arcs = snaps["memory_usage"]["unique_mesh_arcs"]
    assert unique_mesh_arcs == 1, f"expected 1 shared Arc<MeshIR>, got {unique_mesh_arcs}"
    pf_summary = pf["summary"]
    preflight_dofs = pf_summary.get("num_dofs", loaded["catalog"]["num_nodes"] * 2)

    result = {
        "showcase": "06_ai_mcp_loop",
        "mcp_tool_count": tool_count,
        "preflight_dofs": preflight_dofs,
        "self_heal_iter_probe_ms": rec_iter["probe_elapsed_ms"],
        "self_heal_iter_verified_tool": f"{iter_next0['tool']}(precond={iter_next0['arguments']['precond']})",
        "self_heal_rbm_probe_ms": rec_rbm["probe_elapsed_ms"],
        "self_heal_rbm_missing_dofs": rec_rbm["probe_evidence"]["missing_rigid_body_dofs"],
        "self_heal_rbm_verified_by_trial": rec_rbm["probe_evidence"]["trial_solve_verified"],
        "self_heal_rbm_readonly_preserved": snaps_before_probe == snaps_after_probe,
        "branch_a_disp": round(disp_a, 6),
        "branch_b_steel_disp": round(disp_b, 6),
        "branch_c_2x_amg_disp": round(disp_c, 6),
        "stiffness_ratio_a_over_b": round(ratio_b, 4),
        "load_ratio_c_over_a": round(ratio_c, 4),
        "rollback_ms": round(rollback_ms, 3),
        "snapshot_count": len(snaps["snapshots"]),
        "unique_mesh_arcs": unique_mesh_arcs,
        "sqlite_history_events": len(history.get("events", history.get("items", []))),
        "sqlite_calibration_rows": bench_rows,
        "mcp_trace_exists": trace_path.is_file(),
    }

    print("=== Showcase 06: AI-Native MCP Loop (Trial-Probe Self-Healing + Rollback + SQLite) ===")
    print(f"  MCP JSON-RPC tools discovered   : {tool_count}")
    print(
        f"  [Self-Heal 1] Starved PCG       : probe={rec_iter['probe_elapsed_ms']:.2f} ms -> "
        f"verified next_tools[0]={result['self_heal_iter_verified_tool']} -> CONVERGED"
    )
    print(
        f"  [Self-Heal 2] Rigid-Body Mode   : probe={rec_rbm['probe_elapsed_ms']:.2f} ms, "
        f"detected missing {result['self_heal_rbm_missing_dofs']}, trial_verified=True (0 snapshot mutation) -> "
        f"verbatim update_bc + solve -> CONVERGED (bwe={healed_rbm['subcases'][0]['backward_error']:.2e})"
    )
    print(f"  Branch A (Al, solver=auto)      : max_disp={disp_a:.6f}")
    print(f"  Branch B (Steel 3x E, auto)     : max_disp={disp_b:.6f} (ratio={ratio_b:.3f}x)")
    print(f"  Rollback to root snapshot       : {rollback_ms:.3f} ms (zero mesh re-parse)")
    print(f"  Branch C (2x Load, PCG+SA-AMG)  : max_disp={disp_c:.6f} (ratio={ratio_c:.3f}x)")
    print(f"  SnapshotTree deduplication      : {result['snapshot_count']} snapshots, {unique_mesh_arcs} unique Arc<MeshIR>")
    print(f"  SQLite persistent history       : {result['sqlite_history_events']} audit events (trace saved: {trace_path.name})")
    print("SHOWCASE_JSON:" + json.dumps(result))
    return result


if __name__ == "__main__":
    run_showcase()
