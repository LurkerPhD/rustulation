# AGENTS.md — Rustulation (仿真锈) Architecture & Verification Constitution

Rustulation is a white-box, microkernel-layered Rust/Python numerical simulation framework (`crates/kernel`, `crates/kits`, `crates/plugin-*`, `crates/control`, `crates/mcp`, `crates/py-sdk`).

## Mandatory Verification Commands

- Fast architecture gate (<0.2s): `python3 scripts/check_arch_invariants.py`
- Compile-time firewall & M0 gates: `RUSTFLAGS="-D warnings" cargo test --locked -p benchmarks --test m0_gates`
- MCP protocol & probe recovery tests: `RUSTFLAGS="-D warnings" cargo test --locked -p mcp`
- Zero-third-party-solver cleanliness: `RUSTFLAGS="-D warnings" cargo check --locked -p plugin-solvers --no-default-features`
- Python SDK regression tests: `pytest -q crates/py-sdk/tests`
- Full workspace regression: `RUSTFLAGS="-D warnings" cargo test --locked --workspace`
- Live 7-advantage showcase verification: `python3 demos/run_all.py`

## Irreducible Architecture Rules

1. **Strict Unidirectional Layer Firewall (`L1 → L5`)**:
   - `L1 kernel`: depends ONLY on `{serde, serde_json, rayon, thiserror}`. Zero physics/FEM/FVM/MPM terms and zero static `Rank` fields.
   - `L2 kits`: depends ONLY on `kernel`. `L2 deck`: depends ONLY on `kernel`, `kits`.
   - `L3 plugin-fem`, `plugin-materials`, `plugin-solvers`, `plugin-io`: depend ONLY on `kernel`, `kits` (`plugin-tui`: `kernel` only). Never cross-import sibling method plugins.
   - `L4 control`: orchestrates `L1–L3` crates; NEVER depends on `mcp`, `plugin-fvm`, or `plugin-mpm`, and NEVER `pub use plugin_*::` directly in `crates/control/src/lib.rs` (wrap behind a `control`-owned facade such as `ControlProfiler`).
   - `L4 plugin-fvm` / `plugin-mpm`: NEVER directly depend on `plugin-fem`, each other, or `mcp`. Cross-method coupling happens strictly in-process through `kits::transfer` + `StateBag` `Arc` handles.
   - `L5 mcp`: depends ONLY on `kernel`, `kits`, `deck`, `control` — zero direct or re-exported `plugin_*` symbols in `crates/mcp/src/`.
2. **Single Unified White-Box SOL Pipeline & Layer Naming**:
   - All SOL sequences (`101/103/105/106/108/109/111/112` and any future SOL) are upper-layer orchestration sequences authored in Python (`crates/py-sdk/python/rustulation/`) and frozen to `crates/control/workflows/`, flowing through registered fine-grained `OperatorRegistry` micro-operators + `StateBag` + `PortableExecutor`. Never add a parallel black-box solver path, and never create SOL-numbered Rust engine modules (`sol10*.rs` / `sol11*.rs`) under `crates/*/src/`.
3. **Zero-Copy & Read-Only Safety Invariants**:
   - Direct 3-stage factors (`analyze`/`factorize`/`solve`) and iterative preconditioners (`precond.setup`) share immutable `Arc` handles in `StateBag` keyed by `VersionChain`.
   - `SnapshotTree` shares `Arc<MeshIR>` across branches; MCP failure diagnostic probes (`crates/mcp/src/diagnosis.rs`) MUST remain strictly read-only (zero mutation to active session snapshots) and budget-bounded.
   - Self-profiling (`kernel::profiler`) MUST remain opt-in and default-OFF (single relaxed `AtomicBool` load when disabled).
4. **Python SDK Acyclic Module DAG**:
   - `crates/py-sdk/python/rustulation/` MUST maintain a strict cycle-free import DAG: `_native` (pure leaf) ← `trace` ← `ops` ← `sol_*` ← `__init__`. Sibling modules MUST import PyO3 symbols from `._native`, never from `.`.
5. **Apache-2.0 & Hardware Neutrality**:
   - Core workspace MUST stay Apache-2.0 clean and compile with `--no-default-features` on `plugin-solvers`. Optional GPU/MPI/commercial backends (`backend-vulkan`, `mpi`, `backend-mkl-pardiso`, `backend-mumps`, `backend-superlu`, `backend-umfpack`) remain cleanly isolated behind features or runtime `dlopen`.
6. **Git Hooks & Visualization Tooling**:
   - Never bypass `.githooks/pre-commit` or `.githooks/pre-push` (`--no-verify` is forbidden).
   - `archify` is used solely for architecture visualization and presentation artifacts (`docs/*.html`), NOT as a commit gate. Never commit generated runtime outputs (`demos/out/*`, `.sqlite`, `.perfetto.json`, `.folded`, `*.visual-check.*`, `*.delivery.json`).
