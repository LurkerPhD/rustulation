# L5 Apps & Interaction (`crates/l5-apps/`)

## Scope
User-facing and AI-facing application surfaces built strictly atop L1–L4:
- `py-sdk`: PyTorch-style Python API (`rl.F`, `rl.fem`, `rl.fvm`, `rl.fdm`, unified `sol_101`..`sol_112`) and PyO3 native extension.
- `mcp`: thin AI-native JSON-RPC 2.0 server with read-only diagnostic trial probes (`diagnosis.rs`).
- `plugin-tui`: terminal telemetry dashboard (`kernel` only).

## Hard Rules (Mechanically Enforced)
1. `mcp` MUST depend ONLY on `{kernel, kits, fem-ir, deck, control}` — **ZERO direct or re-exported `plugin_*` symbols** in `mcp/src/`.
2. `mcp/src/diagnosis.rs` failure probes MUST remain strictly read-only (0 snapshot mutation) and budget-bounded.
3. `plugin-tui` depends ONLY on `kernel` (L1 telemetry events).
4. `py-sdk/python/rustulation/` MUST maintain an acyclic import DAG (`_native` leaf ← `trace` ← `ops` ← `sol_*` ← `__init__`). Sibling modules import native symbols from `._native`, never from `.`.

## Layer Hard Gate
- Run before any commit touching L5: `python3 crates/l5-apps/gate.py`
