# L4 Numerical Methods & Domain IO (`crates/l4-methods/`)

## Scope
Method-specific discretization, assembly, domain IR, domain-specific IO, and method orchestration:
- FEM family: `fem-ir` (`MeshIR`, `CaseIR`, `DofLayout`, `PhysicalSystem`), `plugin-fem` (element kernels, assembly, contact, smoothing), `deck` (`.bdf`/`.inp`), `plugin-io` (VTU/XDMF/CSV/SQLite), `control` (FEM session, snapshots, SOL operators).
- Independent method peers: `plugin-fvm` (cell-centered FVM), `plugin-fdm` (structured FDM / WENO5), `plugin-mpm` (explicit APIC/MLS-MPM), `plugin-xfem` (2D/3D XFEM fracture & crack-face contact).

## Hard Rules (Mechanically Enforced)
1. Allowed workspace dependencies: **`l1-foundation`, `l2-math`, `l3-physics`, and strictly scoped `l4-methods`** (NEVER `l5-apps`).
2. **Strict Horizontal Method Isolation**:
   - `plugin-fem`, `plugin-fvm`, `plugin-fdm`, `plugin-mpm`, `plugin-xfem` MUST NEVER depend on each other (directly or transitively).
   - Non-FEM methods (`plugin-fvm`, `plugin-fdm`, `plugin-mpm`, `plugin-xfem`) MUST NEVER depend on `fem-ir`, `deck`, `plugin-io`, or `control`.
   - Cross-method coupling flows strictly in-process through `kits::transfer` + L1 `StateBag` `Arc` handles.
3. `control/src/lib.rs` MUST NEVER `pub use plugin_*::` directly across the L4 → L5 boundary (wrap behind a `control`-owned facade).
4. **No SOL-numbered Rust engine modules** (`sol10*.rs` / `sol11*.rs`): NASTRAN SOL sequences are upper-layer Python workflows in `l5-apps/py-sdk` frozen to `control/workflows/`.

## Layer Hard Gate
- Run before any commit touching L4: `python3 crates/l4-methods/gate.py`
