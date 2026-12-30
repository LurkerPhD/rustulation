# AGENTS.md — Rustulation (仿真锈) Architecture & Verification Constitution

Rustulation is a white-box, 5-layer micro-operator numerical simulation framework physically organized by architectural layer under `crates/l1-foundation/` .. `crates/l5-apps/`. Each layer directory contains its own scoped `AGENTS.md` constitution.

## Physical 5-Layer Directory Map

- `crates/l1-foundation/` ([AGENTS.md](crates/l1-foundation/AGENTS.md)): `kernel`
- `crates/l2-math/` ([AGENTS.md](crates/l2-math/AGENTS.md)): `kits`, `plugin-solvers`
- `crates/l3-physics/` ([AGENTS.md](crates/l3-physics/AGENTS.md)): `continuum` (tensors, `MaterialSpec`, `interface` contact/friction/CZM laws), `plugin-materials`
- `crates/l4-methods/` ([AGENTS.md](crates/l4-methods/AGENTS.md)): `fem-ir`, `plugin-fem`, `plugin-fvm`, `plugin-fdm`, `plugin-mpm`, `plugin-xfem`, `plugin-io`, `deck`, `control`
- `crates/l5-apps/` ([AGENTS.md](crates/l5-apps/AGENTS.md)): `py-sdk`, `mcp`, `plugin-tui`, `plugin-viz`
- `crates/benchmarks/`: cross-layer verification, golden parity, and architecture gates
- **Auto-generated Plugin & Micro-Operator Index**: [docs/PLUGIN_INDEX.md](docs/PLUGIN_INDEX.md) (kept in zero-drift sync by `scripts/gen_plugin_index.py --check` inside `scripts/check_arch_invariants.py`)

## Mandatory Verification Commands

- Fast directory-topology architecture gate (<0.2s): `python3 scripts/check_arch_invariants.py`
- Compile-time firewall & M0 gates: `RUSTFLAGS="-D warnings" cargo test --locked -p benchmarks --test m0_gates`
- MCP protocol & probe recovery tests: `RUSTFLAGS="-D warnings" cargo test --locked -p mcp`
- Zero-third-party-solver cleanliness: `RUSTFLAGS="-D warnings" cargo check --locked -p plugin-solvers --no-default-features`
- Python SDK regression tests: `pytest -q crates/l5-apps/py-sdk/tests`
- Full workspace regression: `RUSTFLAGS="-D warnings" cargo test --locked --workspace`
- Live 7-advantage showcase verification: `python3 demos/run_all.py`

## Irreducible Architecture Rules

1. **Strict Directory-Enforced 5-Layer Firewall (`L1 → L5`)**:
   - Every crate under `crates/l{k}-*/` may depend ONLY on `crates/l1-*/` .. `crates/l{k}-*/` (`layer(dep) <= layer(crate)`), enforced automatically by `scripts/check_arch_invariants.py` and `m0_gates`.
   - **L1 (`l1-foundation`)**: zero workspace deps; `kernel` external deps capped at `{serde, serde_json, rayon, thiserror}`; zero physics/mesh/FEM/domain-IO concepts.
   - **L2 (`l2-math`)**: pure sparse algebra, `PrecondChoice`, `ReducedSystem`/`SystemPass`/`RecoveryStack`, direct/Krylov/AMG/GPU/MPI solvers, eigen, nonlinear Newton (`plugin-solvers::nonlinear`), `ExprIR`, `TimeStepper`, spatial transfer — **ZERO `continuum` and ZERO `fem-ir`!**
   - **L3 (`l3-physics`)**: mesh-free pointwise/batch continuum tensors, `MaterialSpec`, bulk constitutive models (`plugin-materials`), and pointwise contact/friction/CZM interface laws (`continuum::interface`) — **ZERO `fem-ir`!**
   - **L4 (`l4-methods`)**: `plugin-fem`, `plugin-fvm`, `plugin-fdm`, `plugin-mpm`, `plugin-xfem` are strictly horizontally isolated (zero direct or transitive cross-dependency); non-FEM methods never depend on `fem-ir`, `deck`, `plugin-io`, or `control`. `control/src/lib.rs` never `pub use plugin_*::` directly.
   - **L5 (`l5-apps`)**: `mcp` depends ONLY on `{kernel, kits, fem-ir, deck, control}` (zero `plugin_*` symbols); `plugin-tui` and `plugin-viz` depend ONLY on `kernel`.
2. **Reuse Before Building (Plugin Index First)**:
   - Before implementing any new solver, constitutive law, contact/interface law, spatial transfer, micro-operator, or numerical method, read [docs/PLUGIN_INDEX.md](docs/PLUGIN_INDEX.md) first and reuse the lowest valid layer (`L1 → L4`).
   - Whenever adding/removing crates, `pub mod` modules, materials, or `WorkflowOperator`s, run `python3 scripts/gen_plugin_index.py` (enforced mechanically by `scripts/check_arch_invariants.py`).
3. **Single Unified White-Box SOL Pipeline & Layer Naming**:
   - All SOL sequences (`101/103/105/106/108/109/111/112`) are upper-layer Python workflows in `crates/l5-apps/py-sdk/python/rustulation/` frozen to `crates/l4-methods/control/workflows/`, running through `OperatorRegistry` micro-operators + `StateBag` + `PortableExecutor`. Never create SOL-numbered Rust engine modules (`sol10*.rs` / `sol11*.rs`).
3. **Zero-Copy & Read-Only Safety Invariants**:
   - Direct 3-stage factors and iterative preconditioners share immutable `Arc` handles in `StateBag` keyed by `VersionChain`.
   - `SnapshotTree` shares `Arc<MeshIR>` across branches; MCP failure probes (`crates/l5-apps/mcp/src/diagnosis.rs`) remain strictly read-only and budget-bounded.
   - Self-profiling (`kernel::profiler`) remains opt-in and default-OFF.
4. **Python SDK Acyclic Module DAG**:
   - `crates/l5-apps/py-sdk/python/rustulation/` maintains a strict cycle-free import DAG (`_native` leaf ← `trace` ← `ops` ← `sol_*` ← `__init__`).
5. **Apache-2.0 & Hardware Neutrality**:
   - Core workspace stays Apache-2.0 clean and compiles with `--no-default-features` on `plugin-solvers`.
6. **Git Hooks & Generated Outputs**:
   - Never bypass `.githooks/pre-commit` or `.githooks/pre-push` (`--no-verify` is forbidden).
   - Never commit generated runtime outputs (`demos/out/*`, `.sqlite`, `.perfetto.json`, `.folded`, `*.visual-check.*`, `*.delivery.json`).
