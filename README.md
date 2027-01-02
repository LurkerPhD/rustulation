<div align="center">

# Rustulation (仿真锈)

**A White-Box, 5-Layer Physically Isolated, Micro-Operator Multi-Method CAE Framework**

*18 Layered Rust Crates · PyTorch-Style Python SDK · AI-Agent Native MCP Server · Zero-Backend 2D/3D WebGL Viewer*

<p>
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-2021%20Edition-orange.svg" alt="Rust 2021"></a>
  <a href="docs/PLUGIN_INDEX.md"><img src="https://img.shields.io/badge/Architecture-5--Layer%20Firewall%20(18%20Crates)-2ea44f.svg" alt="5-Layer Firewall"></a>
  <a href="https://lurker.pages.lurker.cn/rustulation/viz/"><img src="https://img.shields.io/badge/Live%20WebGL-37%20Interactive%20Scenes-7952b3.svg" alt="Live WebGL"></a>
  <a href="docs/benchmarks/VERIFICATION_MATRIX.md"><img src="https://img.shields.io/badge/Verification-33%20Analytical%2FGolden%20%C2%B7%2042%2F42%20Feature%20Points-0969da.svg" alt="33 Analytical/Golden Suites · 42/42 Feature Points"></a>
  <a href="crates/l5-apps/mcp"><img src="https://img.shields.io/badge/AI%20Agent-MCP%20JSON--RPC%202.0-111827.svg" alt="MCP Server"></a>
</p>

<p>
  <a href="https://lurker.pages.lurker.cn/rustulation/viz/"><strong>2D/3D WebGL Showcase (37 Scenes)</strong></a> ·
  <a href="docs/benchmarks/VERIFICATION_MATRIX.md"><strong>42-Feature Master Verification Matrix</strong></a> ·
  <a href="#large-scale-industrial-showcase-capability--scale"><strong>Industrial Models</strong></a> ·
  <a href="#correctness-verification--analytical-benchmarks-ex01ex34"><strong>Verification Benchmarks</strong></a> ·
  <a href="docs/PLUGIN_INDEX.md"><strong>Plugin &amp; Operator Index</strong></a> ·
  <a href="https://lurker.pages.lurker.cn/rustulation/architecture-diagram.html"><strong>Architecture Blueprint</strong></a> ·
  <a href="#quick-start"><strong>Quick Start</strong></a>
</p>

</div>

---

**Rustulation** is an open-source, white-box numerical simulation framework written in Rust with a PyTorch-style Python frontend and an AI-Agent native MCP server. Unlike legacy monolithic black-box CAE solvers, Rustulation decomposes every numerical workflow — **FEM, FVM, FDM, MLS-MPM, and 2D/3D XFEM** — into composable micro-operators enforced by a strict **5-layer physical dependency firewall (`L1 → L5`)**.

---

## Large-Scale Industrial Showcase (Capability & Scale)

> **Capability & Scale Showcase (Not Calibration):** Every model below is a real, publicly available, **100% permissive-licensed** (Apache-2.0 / BSD-3-Clause / MIT) aerospace or industrial structure solved end-to-end by Rustulation's native Rust solvers. Raw upstream meshes are fetched on demand via [`scripts/fetch_external_models.py`](scripts/fetch_external_models.py) and automatically re-verified once daily by [`.github/workflows/nightly-showcase.yml`](.github/workflows/nightly-showcase.yml). For analytical and golden-reference accuracy verification across all 10 disciplines (**42/42 feature points**), see the **[42-Feature Master Verification Matrix](docs/benchmarks/VERIFICATION_MATRIX.md)** and [Correctness Verification & Analytical Benchmarks](#correctness-verification--analytical-benchmarks-ex01ex34) below.

![Rustulation Large-Scale Open-Source Industrial Showcase](docs/benchmarks/figures/27_open_source_industrial_showcase.png)

👉 **Launch Interactive 3D WebGL Showcase (37 Total Scenes · 7 Flagship Industrial First):** **[https://lurker.pages.lurker.cn/rustulation/viz/](https://lurker.pages.lurker.cn/rustulation/viz/)** *(portal: [https://lurker.pages.lurker.cn/rustulation/](https://lurker.pages.lurker.cn/rustulation/) · local: [`docs/viz/index.html`](docs/viz/index.html))*

| # | Real Open-Source Model (Upstream License) | Scale & Engineering Features | Rustulation Native Solve | Live 3D WebGL |
| :--- | :--- | :--- | :--- | :--- |
| **01** | **NASA uCRM-9 Airliner Wingbox** (`smdogroup/tacs`, **Apache-2.0**) | **23,738 nodes · 25,055 `CQUADR` · 142,428 DOFs** (242 wing panels/spars/ribs) | `SOL 101` **1.69 s** (`berr 1.2e-16`) · `SOL 103` **14.84 s** (`f1 = 1.68 Hz`) | [**Interactive 3D**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_01_nasa_ucrm9_wingbox) |
| **02** | **NASA N2A Blended Wing Body Aircraft** (`pyNastran`, **BSD-3-Clause**) | **10,135 nodes · 9,424 elems · 53,696 DOFs** (`63 PCOMP` composites, `153 RBE2`, `CBAR`, `CONM2`) | `SOL 103` **2.33 s** (`f = 2.62, 5.18, 11.65, 15.77 Hz`) | [**Modal Animation**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_02_nasa_bwb_aircraft) |
| **03** | **NASA iSat Deployed Spacecraft** (`pyNastran`, **BSD-3-Clause**) | **5,367 nodes · 5,427 elems · 32,202 DOFs** (`73 CORD2R`, `790 CBAR`, `96 CBUSH`, `43 RBE2`, `CHEXA`) | Free-Free `SOL 103` **4.04 s** (6 rigid + `0.92, 1.59, 2.46 Hz`) | [**Orbital Modal 3D**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_03_nasa_isat_spacecraft) |
| **04** | **MIT/GE SimJEB Jet Engine Bracket** (`simjeb`, **MIT**) | **31,236-tri real CAD `.obj`** → **9,104 Ti-6Al-4V J2 particles** (`260 m/s` impact) | 3D MLS-MPM **2.09 s** (487 steps, `κ_max = 1.23`) | [**Impact Animation**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_04_simjeb_bracket_mpm) |
| **05** | **Industrial Oxygen-Bottle Support (`W1000BOstat`)** (`pyNastran`, **BSD-3-Clause**) | **6,375 nodes · 38,167 DOFs** (`5,740 shells`, `508 CELAS2`, `RBE2`/`RBE3`, 3-axis `GRAV`) | `SOL 101` (3 subcases) **0.68 s** (`berr 1.9e-18`) | [**Interactive 3D**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_05_industrial_support) |
| **06** | **Stitched 3D Aircraft Wingbox** (`pyNastran`, **BSD-3-Clause**) | **2,675 nodes · 16,050 DOFs** (`2,464 CQUAD4`, `193 CBUSH` fasteners, `1,632 PLOAD4`, `CORD2C/S`) | `SOL 101` **0.14 s** (`berr 1.5e-17`) | [**Interactive 3D**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_06_stitched_wingbox) |
| **07** | **3D CAD Unstructured `Tet4` XFEM & Glued Contact (`contact.bdf`)** (`pyNastran`, **BSD-3-Clause**) | **1,137 real CAD `Tet4` + 414 `CQUAD4`** (`BCTABLE IGLUE=1 → *TIE` + 3D XFEM fracture) | Glued `SOL 101` **0.03 s** (`berr 1.0e-18`) · 3D XFEM **0.03 s** | [**CAD XFEM X-Ray**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_07_cad_tet4_xfem) |

<details>
<summary><strong>More Live WebGL Scenes (30 Analytical, Multi-Method &amp; Nonlinear Verification Scenes — Highlights)</strong></summary>

| Category | Live Interactive Scenes |
| :--- | :--- |
| **Unstructured 2D/3D XFEM** | [**2D Unstructured `Tri3` Holed Plate (7 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_unstructured_holed_plate) · [**3D Curved `Tet4` Cylinder Contact (X-Ray)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_unstructured_tet4_cylinder) · [**3D Curved Holed `Hex8` Solid (6 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_unstructured_holed_solid) |
| **XFEM Fracture & Contact** | [**2D Compressive Wing Crack (Frictional Contact, 8 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_wing_crack_contact) · [**3D Compressive Wing Crack (X-Ray, 6 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_wing_crack_contact) · [**3D Incremental $K_{Ic}$ Softening (12 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_incremental_kic) · [**3D Non-Planar I+II+III Twist (7 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_twisting_mixed_mode) · [**3D Semi-Elliptical Growth (7 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_semi_elliptical_growth) · [**2D Zero-Remesh Propagation (10 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_crack_propagation) |
| **3D FEM & Nonlinear** | [**3D Transient Cantilever (`SOL 109`, 41 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_3d_transient_beam) · [**3D Scordelis-Lo Curved Shell**](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_3d_scordelis_shell) · [**Riks Arc-Length Snap-Through**](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_2d_riks_snapthrough) |
| **3D FVM / FDM / MPM** | [**3D Cubic Cavity Flow + Vectors**](https://lurker.pages.lurker.cn/rustulation/viz/?case=fvm_3d_cubic_cavity) · [**3D Transient Heat Diffusion (25 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=fdm_3d_transient_heat) · [**3D MLS-MPM Granular Collapse (25 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=mpm_3d_granular_collapse) · [**3D Taylor Anvil Impact (25 frames)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=mpm_3d_taylor_anvil) |
| **L2 Topology Optimization** | [**2D MBB Beam SIMP Topology Optimization (MMA)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=l2_2d_mbb_simp_topology) |

</details>

---

## Why Rustulation?

| Capability | Legacy Monolithic CAE | Rustulation |
| :--- | :--- | :--- |
| **Solution Sequences (`SOL 101–112`)** | Opaque compiled black-box routines | **White-box Python micro-operator pipelines** (`sol_101.py` .. `sol_112.py`), traceable and frozen to zero-Python portable Rust workflows |
| **Architecture Enforcement** | Ad-hoc cross-module coupling over time | **Mechanically enforced 5-layer physical firewall** (`crates/l1-foundation/` .. `crates/l5-apps/`) + per-layer `gate.py` + auto-verified [`docs/PLUGIN_INDEX.md`](docs/PLUGIN_INDEX.md) |
| **Multi-Method Extensibility** | Separate siloed tools per physics | **FEM, FVM, FDM, MLS-MPM, and 2D/3D XFEM** horizontally isolated in L4, sharing mesh-free L3 physics (`continuum::interface`, `plugin-materials`) and L2 solvers (`plugin-solvers`) |
| **State & Branching** | Copy entire model files per design variant | **Git-style `SnapshotTree`** with zero-copy `Arc<MeshIR>` sharing and 3-stage symbolic/numeric factorization reuse (`8.2×` speedup) |
| **AI-Agent Integration** | Raw text deck errors requiring manual debugging | **Native MCP JSON-RPC 2.0 server (`rustulation-mcp`)** with read-only failure probes that run bounded trial solves and return verified recovery recipes |
| **Licensing & Hardware** | Proprietary licenses, vendor lock-in | **Apache-2.0 clean**, `--no-default-features` zero-third-party-solver build, optional Vulkan GPU (`9.4×` speedup), MPI, MKL PARDISO, and MUMPS backends |

---

## 5-Layer Physical Architecture

![Rustulation 5-Layer Micro-Operator Architecture & Hard Gates](docs/architecture-diagram.png)

Every crate lives inside its physical layer directory and may depend **only** on the same or lower layers (`layer(dep) <= layer(crate)`). Sibling L4 numerical methods are strictly horizontally isolated (zero direct or transitive cross-dependency).

| Layer | Directory | Crates (18 Layered) | Enforced Hard Gate |
| :--- | :--- | :--- | :--- |
| **L5 · Applications & UI** | `crates/l5-apps/` | `py-sdk`, `mcp`, `plugin-tui`, `plugin-viz` | [`crates/l5-apps/gate.py`](crates/l5-apps/gate.py) (`mcp` forbids `plugin_*`; `tui`/`viz` depend only on `kernel`; acyclic Python DAG) |
| **L4 · Numerical Methods & IO** | `crates/l4-methods/` | `fem-ir`, `plugin-fem`, `plugin-fvm`, `plugin-fdm`, `plugin-mpm`, `plugin-xfem`, `deck`, `plugin-io`, `control` | [`crates/l4-methods/gate.py`](crates/l4-methods/gate.py) (**FEM / FVM / FDM / MPM / XFEM strictly zero cross-dependency**) |
| **L3 · Mesh-Free Physics** | `crates/l3-physics/` | `continuum` *(tensors + `interface` Signorini/Coulomb/CZM laws)*, `plugin-materials` | [`crates/l3-physics/gate.py`](crates/l3-physics/gate.py) (zero mesh, element, DOF, or `fem-ir` concepts) |
| **L2 · Pure Math & Solvers** | `crates/l2-math/` | `kits` *(CSC, `ExprIR`, `TimeStepper`, `transfer`)*, `plugin-solvers` *(direct, Krylov, AMG, eigen, nonlinear, L-BFGS-B/MMA, GPU, MPI)* | [`crates/l2-math/gate.py`](crates/l2-math/gate.py) (zero `continuum`/`fem-ir`; `--no-default-features` clean) |
| **L1 · Microkernel** | `crates/l1-foundation/` | `kernel` | [`crates/l1-foundation/gate.py`](crates/l1-foundation/gate.py) (0 workspace deps, ≤4 external deps, zero domain terms) |

**Key Architecture Docs:**
- **[Auto-Generated Plugin & Micro-Operator Index (`docs/PLUGIN_INDEX.md`)](docs/PLUGIN_INDEX.md)** — all 18 crates, public modules, bulk/interface constitutive laws, and 49 registered `WorkflowOperator`s (drift-checked in pre-commit/pre-push).
- **[Architecture Design Document (`docs/architecture.md`)](docs/architecture.md)** · **[Interactive Blueprint](https://lurker.pages.lurker.cn/rustulation/architecture-diagram.html)** · **[Solver Plugins Guide (`docs/solver-plugins.md`)](docs/solver-plugins.md)**

---

## Quick Start

### Prerequisites
- **Rust** stable toolchain (`cargo`, `rustc` — Edition 2021)
- **Python 3.10+** with `numpy` and `pytest` *(optional, for the Python SDK & showcase scripts)*

### 1. Clone & Verify Architecture + Core Tests

```bash
git clone <repo-url> rustulation
cd rustulation

# Fast 5-layer firewall + Python DAG + PLUGIN_INDEX drift check (<0.2s)
python3 scripts/check_arch_invariants.py

# Compile-time firewall & full Rust workspace test suite
RUSTFLAGS="-D warnings" cargo test --locked --workspace
```

### 2. Run Standalone Input Decks Directly (`examples/cases/`)

Standard CAE models live as **standalone `.bdf` / `.inp` / OpenFOAM input files** in [`examples/cases/`](examples/cases/) — run them directly via the zero-Python `rustulation` CLI:

```bash
# 3D C3D8 static cantilever (.inp)
cargo run --release -p control --bin rustulation -- run examples/cases/01_cantilever_solid_static.inp

# 3D NASTRAN CQUAD4 shell plate bending (.bdf, SOL 101)
cargo run --release -p control --bin rustulation -- run examples/cases/02_plate_shell_bending.bdf

# 3D Prestressed Ti-6Al-4V shaft (*INITIAL CONDITIONS, TYPE=STRESS + DCOUP3D torque)
cargo run --release -p control --bin rustulation -- run examples/cases/05_prestressed_dcoup3d_shaft.inp
```

### 3. PyTorch-Style Python SDK & Custom Scripts (`examples/python/`)

Build the PyO3 extension (`_rustulation.so`) once, then drive standard decks or write custom white-box solvers in 15–30 lines of Python (native `K @ u`, `2.0 * K - K`, `np.asarray(fb)`, `with model.branch(...)`, `res.save(".op2" | ".json" | ".vtu")`, `rl.xfem`):

```bash
PYO3_PYTHON=$(which python3) cargo build --release --manifest-path crates/l5-apps/py-sdk/Cargo.toml
cp crates/l5-apps/py-sdk/target/release/lib_rustulation.so \
   crates/l5-apps/py-sdk/python/rustulation/_rustulation.so

PYTHONPATH=crates/l5-apps/py-sdk/python python3 -c "
import numpy as np, rustulation as rl

# 1. Load any standalone deck (.inp / .bdf / OpenFOAM dir) & solve in 2 lines
model = rl.load('examples/cases/01_cantilever_solid_static.inp')
res = model.solve()
res.save('demos/out/cantilever.op2')       # binary NASTRAN .op2 (or .vtu / .json WebGL)

# 2. White-box custom solver with native sparse matrix/vector math
K, f, rec = model.assemble()
u = rl.F.solve(K, f, solver='auto')
print('Relative residual:', float(np.linalg.norm(f - K @ u) / np.linalg.norm(f)))

# 3. Zero-copy transactional design branch (auto-rollback on exit)
with model.branch('titanium') as m:
    m.set_material('MAT1', E=114e9)
    print('Titanium max|u| (mm):', m.solve().max_disp * 1e3)
"
```

Concise PyTorch-style Python customization scripts in [`examples/python/`](examples/python/) (all tested in CI):
- [`01_whitebox_custom_solver.py`](examples/python/01_whitebox_custom_solver.py) — `K, f, rec = model.assemble()`, `K @ u`, `.op2` & WebGL export
- [`02_branch_design_sweep.py`](examples/python/02_branch_design_sweep.py) — `with model.branch(...) as m:` zero-copy material sweep
- [`03_custom_newton_nonlinear.py`](examples/python/03_custom_newton_nonlinear.py) — 10-line custom Python Newton-Raphson over a J2 plastic `.inp` deck
- [`04_explicit_forming_implicit_springback.py`](examples/python/04_explicit_forming_implicit_springback.py) — Explicit dynamic forming → lossless implicit plastic springback
- [`05_xfem_fracture_and_propagation.py`](examples/python/05_xfem_fracture_and_propagation.py) — 2D/3D XFEM SIF extraction & zero-remeshing crack growth (`rl.xfem`)
- [`06_openfoam_fvm_fem_coupling.py`](examples/python/06_openfoam_fvm_fem_coupling.py) — OpenFOAM FVM → zero-IPC `rl.F.map_field` → FEM + `rl.geo` selection
- [`07_sol400_dynamics_thermo_and_km.py`](examples/python/07_sol400_dynamics_thermo_and_km.py) — Reduced `(K, M)` algebra, `SOL 400` NLGEOM dynamics + lossless restart, coupled thermo-plasticity & 3D XFEM contact/propagation

Run the full Python SDK & examples regression suite (93 tests) and the 7-advantage live showcase:

```bash
pytest -q crates/l5-apps/py-sdk/tests
python3 demos/run_all.py
```

*(Rust core verification & performance benchmarks live separately in `crates/benchmarks/examples/ex01..ex34` and run via `cargo run --release -p benchmarks --example <name>`.)*

### 4. AI-Agent Native MCP Server (`rustulation-mcp`)

Launch the newline-delimited JSON-RPC 2.0 stdio MCP server for Claude, Codex, Antigravity, or custom agent harnesses:

```bash
cargo run --release -p mcp --bin rustulation-mcp
```

When a solve fails (e.g., unconstrained rigid-body mode or divergent iterative preconditioner), `rustulation-mcp` runs strictly **read-only, budget-bounded trial probes** on a forked state and returns verified next-step recovery tool calls automatically.

---

## Visual Highlights

> Every figure below is generated directly from real Rust/Python solver JSON outputs in a standardized **3-panel layout (Model · Computed Field · Analytical / Industry Benchmark)**. Browse all 33 verification suites & 42/42 feature points in the **[42-Feature Master Verification Matrix](docs/benchmarks/VERIFICATION_MATRIX.md)**, **[Full Markdown Gallery](docs/benchmarks/README.md)**, or **[Online HTML Gallery](https://lurker.pages.lurker.cn/rustulation/benchmarks/index.html)**.

### 1. Unstructured 2D (`Tri3`/Holed) & 3D (`Tet4` Cylinder / Holed `Hex8`) XFEM (`ex26`)
![Ex26 Unstructured 2D/3D XFEM](docs/benchmarks/figures/26_xfem_unstructured_meshes.png)

### 2. 2D/3D Frictional-Contact XFEM & Compressive Wing Crack (`ex25`)
![Ex25 2D/3D Compressive Wing Crack Contact](docs/benchmarks/figures/25_xfem_wing_crack_contact.png)

### 3. 3D Explicit-Surface XFEM: $K_{Ic}$ Softening, I+II+III Twist & Semi-Elliptical Growth (`ex24`)
![Ex24 3D XFEM Crack Propagation](docs/benchmarks/figures/24_xfem_3d_crack_propagation.png)

### 4. 2D/3D XFEM Zero-Remesh Propagation & 3D Hex8 Edge Crack (`ex23`)
![Ex23 2D/3D XFEM](docs/benchmarks/figures/23_xfem_fracture_propagation.png)

### 5. FEM Nonlinear Snap-Through: Crisfield Riks Arc-Length Method (`ex08`)
![Ex08 Riks](docs/benchmarks/figures/08_fem_riks_arc_length.png)

### 6. FEM Curved Shells: CQUAD8 Scordelis-Lo Barrel Vault & CTRIA6 (`ex02`)
![Ex02 Curved Shells](docs/benchmarks/figures/02_fem_curved_shells.png)

### 7. FVM vs OpenFOAM: Ghia (1982) Re=100 Lid-Driven Cavity (`ex12`)
![Ex12 FVM Ghia](docs/benchmarks/figures/12_fvm_openfoam_cavity_poiseuille.png)

### 8. FDM vs Clawpack: 1D Sod Shock Tube (WENO5-JS + HLL) & 4th-Order Poisson (`ex13`)
![Ex13 FDM Sod](docs/benchmarks/figures/13_fdm_sod_poisson_heat.png)

### 9. MLS-MPM vs Anura3D: Bui (2008) Granular Collapse & J2 Taylor Anvil (`ex14`)
![Ex14 MPM Bui](docs/benchmarks/figures/14_mpm_bui_disks_taylor.png)

### 10. L2 Optimization & L3 Constitutive Library: SIMP MMA (`ex15`) & Hyperelastic/Viscoelastic/Creep (`ex16`)
![Ex15 L2 Optim SIMP](docs/benchmarks/figures/15_l2_optim_simp_mma.png)
![Ex16 L3 Constitutive](docs/benchmarks/figures/16_l3_constitutive_curves.png)

### 11. 103k-DOF RX 9070 Vulkan GPU & 3-Stage Factor Reuse Scaling (`ex17`)
![Ex17 GPU Scaling](docs/benchmarks/figures/17_gpu_mpi_solver_scaling.png)

---

## Correctness Verification & Analytical Benchmarks (`EX01`–`EX34`)

> 👉 **[42-Feature Master Verification Matrix (`docs/benchmarks/VERIFICATION_MATRIX.md`)](docs/benchmarks/VERIFICATION_MATRIX.md)** — **10 Disciplines · 33 Analytical/Golden Suites · 42/42 Core Feature Points (100% covered across all 18 Rust crates)**

While the [Large-Scale Industrial Showcase](#large-scale-industrial-showcase-capability--scale) (`EX27`, 7 real industrial models) above demonstrates engineering scale and real-CAD capability, the **33 analytical & commercial-golden verification suites** (`EX01`–`EX26`, `EX28`–`EX34`) below serve as Rustulation's **mathematical correctness verification suite** (comparing against closed-form elasticity/fracture/fluid solutions, NAFEMS, MSC/Simcenter NASTRAN, Abaqus, OpenFOAM, Clawpack, and Anura3D):

| ID | Domain / Standard | Benchmark & Thematic Report | Standalone Example | Measured Accuracy / Speedup | Figure & Live 3D/2D |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **EX01** | FEM Statics & Shells | [Lamé Thick Cylinder & Kirsch Plate (`SOL 101`)](docs/benchmarks/fem-statics-shells.md) | [`ex01_fem_lame_kirsch.rs`](crates/benchmarks/examples/ex01_fem_lame_kirsch.rs) | **Kt err 0.164%** | [Figure](docs/benchmarks/figures/01_fem_lame_kirsch.png) |
| **EX02** | FEM Statics & Shells | [CQUAD8 Scordelis-Lo Roof & CTRIA6 Plate](docs/benchmarks/fem-statics-shells.md) | [`ex02_fem_curved_shells.rs`](crates/benchmarks/examples/ex02_fem_curved_shells.rs) | **Shell err 0.293%** | [Figure](docs/benchmarks/figures/02_fem_curved_shells.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_3d_scordelis_shell) |
| **EX03** | FEM Statics & Shells | [CBEAM/PBEAM Offset Neutral Axis & Shear Center](docs/benchmarks/fem-statics-shells.md) | [`ex03_fem_offset_beam.rs`](crates/benchmarks/examples/ex03_fem_offset_beam.rs) | **Exact err 4.6e-12** | [Figure](docs/benchmarks/figures/03_fem_offset_beam.png) |
| **EX04** | FEM Statics & Shells | [SUPORT / SUPORT1 Free-Body Inertia Relief](docs/benchmarks/fem-statics-shells.md) | [`ex04_fem_inertia_relief.rs`](crates/benchmarks/examples/ex04_fem_inertia_relief.rs) | **Moment err 1.6e-13** | [Figure](docs/benchmarks/figures/04_fem_inertia_relief.png) |
| **EX05** | FEM Statics & Shells | [Non-Matching `*TIE` (Wohlmuth Dual Mortar) & `*COUPLING`](docs/benchmarks/fem-statics-shells.md) | [`ex05_fem_tie_coupling.rs`](crates/benchmarks/examples/ex05_fem_tie_coupling.rs) | **Patch test 3.4e-15** | [Figure](docs/benchmarks/figures/05_fem_tie_coupling.png) |
| **EX06** | FEM Dynamics & Nonlinear | [SOL 103 Modal, SOL 105 Buckling & Craig-Bampton CMS](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex06_fem_modal_buckling_cms.rs`](crates/benchmarks/examples/ex06_fem_modal_buckling_cms.rs) | **DOF -94.0% / err 0.10%** | [Figure](docs/benchmarks/figures/06_fem_modal_buckling_cms.png) |
| **EX07** | FEM Dynamics & Nonlinear | [SOL 108/111 FRF & SOL 109/112 Transient Dynamics](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex07_fem_dynamics_frf_transient.rs`](crates/benchmarks/examples/ex07_fem_dynamics_frf_transient.rs) | **FRF err 3.0e-16** | [Figure](docs/benchmarks/figures/07_fem_dynamics_frf_transient.png) |
| **EX08** | FEM Dynamics & Nonlinear | [Crisfield Riks Arc-Length (Von Mises Truss Snap-Through)](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex08_fem_riks_arc_length.rs`](crates/benchmarks/examples/ex08_fem_riks_arc_length.rs) | **Path err 2.7e-11** | [Figure](docs/benchmarks/figures/08_fem_riks_arc_length.png) · [2D](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_2d_riks_snapthrough) |
| **EX09** | FEM Dynamics & Nonlinear | [Surface Mortar Contact, Bolt Pretension & `*MODEL CHANGE`](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex09_fem_mortar_pretension_birthdeath.rs`](crates/benchmarks/examples/ex09_fem_mortar_pretension_birthdeath.rs) | **Mortar err 2.3e-14** | [Figure](docs/benchmarks/figures/09_fem_mortar_pretension_birthdeath.png) |
| **EX10** | FEM Dynamics & Nonlinear | [SOL 153/159 Thermal Conduction & Thermo-Mechanical Coupling](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex10_fem_thermal_coupled.rs`](crates/benchmarks/examples/ex10_fem_thermal_coupled.rs) | **Thermal stress 1.2e-16** | [Figure](docs/benchmarks/figures/10_fem_thermal_coupled.png) |
| **EX11** | FEM Dynamics & Nonlinear | [External Rust `ElementKernel` + `ElementRegistry` Plugin](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex11_custom_element_kernel.rs`](crates/benchmarks/examples/ex11_custom_element_kernel.rs) | **Exact root 3.6e-14** | [Figure](docs/benchmarks/figures/11_custom_element_kernel.png) |
| **EX12** | FVM (OpenFOAM Std) | [Ghia Re=100 Cavity, Poiseuille, TVD & OpenFOAM Dicts](docs/benchmarks/fvm-openfoam.md) | [`ex12_fvm_openfoam_cavity_poiseuille.rs`](crates/benchmarks/examples/ex12_fvm_openfoam_cavity_poiseuille.rs) | **Ghia u L2 = 0.35%** | [Figure](docs/benchmarks/figures/12_fvm_openfoam_cavity_poiseuille.png) |
| **EX13** | FDM (Clawpack / DMDA) | [1D Sod Shock Tube (WENO5-JS+HLL), 4th-Order Poisson, CN Heat](docs/benchmarks/fdm-clawpack.md) | [`ex13_fdm_sod_poisson_heat.rs`](crates/benchmarks/examples/ex13_fdm_sod_poisson_heat.rs) | **Sod 0.50% / Order 3.90** | [Figure](docs/benchmarks/figures/13_fdm_sod_poisson_heat.png) |
| **EX14** | MPM (Anura3D / Taichi) | [Bui (2008) Granular Collapse, Disk Impact & J2 Taylor Anvil](docs/benchmarks/mpm-anura.md) | [`ex14_mpm_bui_disks_taylor.rs`](crates/benchmarks/examples/ex14_mpm_bui_disks_taylor.rs) | **Bui L∞/L0 = 2.16** | [Figure](docs/benchmarks/figures/14_mpm_bui_disks_taylor.png) |
| **EX15** | L2 Optimization | [MBB SIMP Topology Opt (MMA), Svanberg 5-Bar & 100D L-BFGS-B](docs/benchmarks/l2-optim-l3-constitutive.md) | [`ex15_l2_optim_simp_mma.rs`](crates/benchmarks/examples/ex15_l2_optim_simp_mma.rs) | **Compliance -74.7%** | [Figure](docs/benchmarks/figures/15_l2_optim_simp_mma.png) · [2D](https://lurker.pages.lurker.cn/rustulation/viz/?case=l2_2d_mbb_simp_topology) |
| **EX16** | L3 Constitutive Laws | [Mooney-Rivlin, Yeoh, Ogden, Prony Viscoelastic & Norton-Bailey Creep](docs/benchmarks/l2-optim-l3-constitutive.md) | [`ex16_l3_constitutive_curves.rs`](crates/benchmarks/examples/ex16_l3_constitutive_curves.rs) | **Exact err 1e-15** | [Figure](docs/benchmarks/figures/16_l3_constitutive_curves.png) |
| **EX17** | GPU / MPI / Caching | [103k-DOF RX 9070 Vulkan GPU & 3-Stage Cache & `solver.auto`](docs/benchmarks/gpu-mpi-multiphysics.md) | [`ex17_gpu_mpi_solver_scaling.rs`](crates/benchmarks/examples/ex17_gpu_mpi_solver_scaling.rs) | **GPU 9.4× / Reuse 8.2×** | [Figure](docs/benchmarks/figures/17_gpu_mpi_solver_scaling.png) |
| **EX18** | Multi-Physics Python SDK | [FVM×FEM Coupling, `rl.geo` Subdomain Integration, `rl.optim/mpm/fdm`](docs/benchmarks/gpu-mpi-multiphysics.md) | [`ex18_multimethod_geo_mcp.py`](examples/python/ex18_multimethod_geo_mcp.py) | **Coupling 0.93%** | [Figure](docs/benchmarks/figures/18_multiphysics_geo_mcp_profiler.png) |
| **EX19** | 3D & Transient · FEM | [3D Hex8 Transient Beam (`SOL 109/112`), 3D Modal & 3D Thermal](docs/benchmarks/3d-transient-showcase.md) | [`ex19_fem_3d_solid_transient_modal.rs`](crates/benchmarks/examples/ex19_fem_3d_solid_transient_modal.rs) | **109/112 0.0024% · Heat 0.65%** | [Figure](docs/benchmarks/figures/19_fem_3d_transient_modal.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_3d_transient_beam) |
| **EX20** | 3D & Transient · FVM | [3D Lid-Driven Cubic Cavity (`SIMPLE`), 3D Pipe & Transient `PISO`](docs/benchmarks/3d-transient-showcase.md) | [`ex20_fvm_3d_cavity_pipe.rs`](crates/benchmarks/examples/ex20_fvm_3d_cavity_pipe.rs) | **Div 8.6e-9 · PISO 0.22%** | [Figure](docs/benchmarks/figures/20_fvm_3d_cavity_piso.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=fvm_3d_cubic_cavity) |
| **EX21** | 3D & Transient · FDM | [3D Transient Heat (`Crank-Nicolson`, 25 frames) & 3D Poisson](docs/benchmarks/3d-transient-showcase.md) | [`ex21_fdm_3d_heat_poisson.rs`](crates/benchmarks/examples/ex21_fdm_3d_heat_poisson.rs) | **CN 0.28% · Order 2.01** | [Figure](docs/benchmarks/figures/21_fdm_3d_heat_poisson.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=fdm_3d_transient_heat) |
| **EX22** | 3D & Transient · MPM | [3D MLS-MPM Granular Cylinder Collapse, Taylor Anvil & Elastic Spheres](docs/benchmarks/3d-transient-showcase.md) | [`ex22_mpm_3d_spheres_collapse.rs`](crates/benchmarks/examples/ex22_mpm_3d_spheres_collapse.rs) | **R/R0=1.78 (sym 4.4e-15)** | [Figure](docs/benchmarks/figures/22_mpm_3d_collapse_taylor.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=mpm_3d_granular_collapse) |
| **EX23** | 2D/3D · XFEM Fracture | [2D SENT, 45° Mixed-Mode, 9-Step Zero-Remesh & 3D Hex8 Edge Crack](docs/benchmarks/xfem-fracture.md) | [`ex23_xfem_fracture_propagation.rs`](crates/benchmarks/examples/ex23_xfem_fracture_propagation.rs) | **Tada 1.48% · 3D 0.62% · 0.34°** | [Figure](docs/benchmarks/figures/23_xfem_fracture_propagation.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_edge_crack) · [2D](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_crack_propagation) |
| **EX24** | 3D · XFEM Propagation | [3D Explicit-Surface Growth: $K_{Ic}$ Softening, I+II+III Twist, Semi-Elliptical & Sneddon](docs/benchmarks/xfem-fracture.md) | [`ex24_xfem_3d_crack_propagation.rs`](crates/benchmarks/examples/ex24_xfem_3d_crack_propagation.rs) | **NR 0.92% · Sneddon 5.9% · Softening -56%** | [Figure](docs/benchmarks/figures/24_xfem_3d_crack_propagation.png) · [3D Softening](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_incremental_kic) · [3D Twist](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_twisting_mixed_mode) |
| **EX25** | 2D/3D · XFEM Contact | [Compressive Frictional-Contact XFEM: Coulomb Slip/Lock & 2D/3D Wing Crack](docs/benchmarks/xfem-fracture.md) | [`ex25_xfem_wing_crack_contact.rs`](crates/benchmarks/examples/ex25_xfem_wing_crack_contact.rs) | **μ=0.3 err 1.86% · Kink 70.5°** | [Figure](docs/benchmarks/figures/25_xfem_wing_crack_contact.png) · [2D](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_wing_crack_contact) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_wing_crack_contact) |
| **EX26** | 2D/3D · Unstructured XFEM | [Arbitrary Unstructured `Tri3`/`Quad4`/`Tet4`/`Hex8`: Holed Plate, Curved `Tet4` Cylinder Contact & Holed 3D Solid](docs/benchmarks/xfem-fracture.md) | [`ex26_xfem_unstructured_meshes.rs`](crates/benchmarks/examples/ex26_xfem_unstructured_meshes.rs) | **Mixed 1.72% · Tet4 5.83% · Pen 4.8e-10** | [Figure](docs/benchmarks/figures/26_xfem_unstructured_meshes.png) · [2D Hole](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_unstructured_holed_plate) · [3D Cylinder](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_unstructured_tet4_cylinder) · [3D Hole](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_unstructured_holed_solid) |
| **EX28** | 3D · `NLGEOM` Large Deformation | **3-Pillar `NLGEOM`**: `SO(3)` Co-Rotational 360° Shell/Beam Roll-Up (Euler Elastica), Cylindrical Roof Riks Snap-Through (Sabir–Lock) & 3D Multiplicative J2 (`F = Fᵉ·Fᵖ`, Simo 1992) + Complete `Wedge6`/`Wedge15`/`Pyramid5` Solids | [`ex28_large_deformation_nlgeom.rs`](crates/benchmarks/examples/ex28_large_deformation_nlgeom.rs) | **360° Closure 0.000% · P_crit 2.23 kN · det(Fᵖ)=1.000** | [Figure](docs/benchmarks/figures/28_large_deformation_nlgeom.png) · [360° Roll-Up](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex28_shell_rollup_360) · [Riks Snap-Through](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex28_shell_snap_through_riks) · [3D J2 Necking](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex28_finite_j2_necking_bar) |
| **EX29** | 3D · `SOL 400` Dynamics & Coupled Thermo-J2 | **Nonlinear Implicit Dynamics (`Generalized-α`)**, Bit-Exact Lossless Restart Checkpointing, Two-Way Coupled Thermo-Plasticity (Taylor–Quinney Heating) & Binary NASTRAN `.op2` Export | [`ex29_nonlinear_dynamics_coupled_thermo.rs`](crates/benchmarks/examples/ex29_nonlinear_dynamics_coupled_thermo.rs) | **Swing 34% L · Restart 8.1e-14 · ΔT +20.3 K · OP2 PASS** | [Figure](docs/benchmarks/figures/29_nonlinear_dynamics_thermo_op2.png) · [SOL 400 Whip](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex29_nonlinear_dynamic_shell_swing) · [Thermo-J2 Necking](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex29_coupled_thermo_plastic_bar) |
| **EX30** | 3D · Explicit↔Implicit Springback & Prestress | **Explicit Central-Difference Forming → Lossless Implicit Plastic Springback**, `*INITIAL CONDITIONS, TYPE=STRESS` Residual Stress Geometric Stiffening & Abaqus `DCOUP3D` Torsion Coupling | [`ex30_prestress_explicit_springback.rs`](crates/benchmarks/examples/ex30_prestress_explicit_springback.rs) | **Rebound 55.4% (res 2.3e-12) · Torque 3.0e-14 · Modal 0.0003%** | [Figure](docs/benchmarks/figures/30_prestress_explicit_springback.png) · [Explicit→Implicit Springback](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex30_explicit_forming_implicit_springback) · [Prestressed DCOUP3D Shaft](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex30_prestressed_dcoup3d_torsion) |
| **EX31** | FEM · Cyclic Symmetry & Aeroelasticity (`SOL 114/115/144/145`) | [6-Sector vs Full 360° Ring, Blevins Thin Ring, `SOL 144` Divergence/Trim, Goland (1945) `SOL 145` `p-k` Flutter & `SPLINE1` IPS](docs/benchmarks/VERIFICATION_MATRIX.md#2-结构动力学屈曲循环对称与气动弹性fem-sol-1031051081121141151441456-项) | [`ex31_cyclic_aeroelastic_golden.rs`](crates/benchmarks/examples/ex31_cyclic_aeroelastic_golden.rs) | **Cyclic 2.8e-15 · Blevins 0.20% · Goland V_f 0.11%** | [Figure](docs/benchmarks/figures/31_cyclic_aeroelastic.png) |
| **EX32** | FEM · Hertz Contact & Simcenter Cards | [2D Hertz (1882) Elastic Cylinder Contact (Abaqus 1.1.10) & Simcenter NX `BGSET`/`BGADD`/`BGPARM`/`BCTADD`/`BCTPARM`/`BLSEG`](docs/benchmarks/VERIFICATION_MATRIX.md#3-非线性固体力学接触大变形显隐式与热-力耦合fem-sol-106153159400--explicit9-项) | [`ex32_hertz_contact_simcenter_golden.rs`](crates/benchmarks/examples/ex32_hertz_contact_simcenter_golden.rs) | **p0 0.17% · a 0.03% · L2 0.39% · BGSET 1.3e-15** | [Figure](docs/benchmarks/figures/32_hertz_contact_simcenter.png) |
| **EX33** | FVM · RANS Turbulence & VOF Two-Phase (OpenFOAM Std) | [Standard `k-ε` / Menter `k-ω SST` + Wall Law (`simpleFoam`) & VOF Young–Laplace CSF + Vortex Rotation (`interFoam`)](docs/benchmarks/VERIFICATION_MATRIX.md#5-计算流体力学fvm--对标-openfoam4-项) | [`ex33_fvm_rans_vof_golden.rs`](crates/benchmarks/examples/ex33_fvm_rans_vof_golden.rs) | **Wall Law 0.0 · Δp ≤0.10% · VOF Vol 4.9e-16** | [Figure](docs/benchmarks/figures/33_fvm_rans_vof.png) |
| **EX34** | Multi-Physics · `SOL 400`, Thermo-J2, DP, CLT, CZM & C99 JIT | [Duffing `Generalized-α`, Taylor–Quinney Thermo-J2, Drucker–Prager Triaxial, Pagano `[0/90/0]` `PCOMP`, Bilinear CZM/DCB & C99 Quasi-JIT `Hex8`](docs/benchmarks/VERIFICATION_MATRIX.md) | [`ex34_sol400_materials_jit_golden.rs`](crates/benchmarks/examples/ex34_sol400_materials_jit_golden.rs) | **Order 2.00 · TQ 0.17% · DP 8e-16 · CLT 0.43% · DCB 0.67% · JIT 2.5e-13** | [Figure](docs/benchmarks/figures/34_sol400_materials_jit.png) |

### Thematic Benchmark Reports
0. **[42-Feature Master Verification Matrix across All 10 Disciplines (`VERIFICATION_MATRIX.md`)](docs/benchmarks/VERIFICATION_MATRIX.md)** · **[Full 33-Suite Markdown Gallery](docs/benchmarks/README.md)**
1. [2D/3D XFEM Fracture, Propagation & Contact (`ex23`–`ex25`)](docs/benchmarks/xfem-fracture.md)
2. [3D & Transient Multi-Method Showcase (`ex19`–`ex22`)](docs/benchmarks/3d-transient-showcase.md)
3. [FEM Statics, Curved Shells, Offset Beams, Inertia Relief & Mortar `*TIE` (`ex01`–`ex05`)](docs/benchmarks/fem-statics-shells.md)
4. [FEM Modal/Buckling/CMS, FRF/Transient, Riks, Contact, Thermal & Custom Kernels (`ex06`–`ex11`)](docs/benchmarks/fem-dynamics-nonlinear.md)
5. [FVM Incompressible Flow vs OpenFOAM (`ex12`)](docs/benchmarks/fvm-openfoam.md)
6. [FDM Shocks & High-Order Stencils vs Clawpack / PETSc DMDA (`ex13`)](docs/benchmarks/fdm-clawpack.md)
7. [MLS-MPM Large Deformation vs Anura3D / Taichi (`ex14`)](docs/benchmarks/mpm-anura.md)
8. [L2 Optimization (L-BFGS-B / MMA / SIMP) & L3 Constitutive Models (`ex15`–`ex16`)](docs/benchmarks/l2-optim-l3-constitutive.md)
9. [GPU / MPI / Multi-Physics Python SDK & 7 Differentiator Demos (`ex17`–`ex18`)](docs/benchmarks/gpu-mpi-multiphysics.md)

---

## Verification & Development Workflow

```bash
# 1. Fast 5-layer firewall + Python DAG + PLUGIN_INDEX.md drift check (<0.2s)
python3 scripts/check_arch_invariants.py

# 2. Compile-time firewall, M0 gates & zero-third-party-solver cleanliness
RUSTFLAGS="-D warnings" cargo test --locked -p benchmarks --test m0_gates
RUSTFLAGS="-D warnings" cargo check --locked -p plugin-solvers --no-default-features

# 3. Full Rust workspace test suite + MCP protocol & failure-probe tests
RUSTFLAGS="-D warnings" cargo test --locked --workspace

# 4. Python SDK regression tests (93 passed) & 7-advantage showcase
pytest -q crates/l5-apps/py-sdk/tests
python3 demos/run_all.py

# 5. 4-rank persistent MPI verification
bash scripts/run_mpi_verify.sh

# 6. Regenerate plugin index / benchmark gallery / interactive WebGL site
python3 scripts/gen_plugin_index.py
python3 scripts/generate_benchmark_gallery.py --run-examples
python3 scripts/build_viz_site.py
```

### Contributing & AI-Agent Guidelines
- Read **[`AGENTS.md`](AGENTS.md)** and **[`docs/PLUGIN_INDEX.md`](docs/PLUGIN_INDEX.md)** before adding new modules — always reuse existing L1–L4 primitives (`continuum::interface`, `plugin-solvers`, `kits::transfer`, etc.) rather than duplicating them.
- Never bypass `.githooks/pre-commit` or `.githooks/pre-push` (`--no-verify` is forbidden).
- Whenever adding or modifying crates, `pub mod` modules, constitutive models, or `WorkflowOperator`s, run `python3 scripts/gen_plugin_index.py` to keep `docs/PLUGIN_INDEX.md` in sync.

---

## Live Portal, Archive & License

- **Live Portal & 3D WebGL Showcase:** [https://lurker.pages.lurker.cn/rustulation/](https://lurker.pages.lurker.cn/rustulation/) *(local preview: `python3 -m http.server -d docs 8080`)*
- **Legacy 2020 Archive:** Preserved under git tag `legacy-2020` and branch `archive/legacy-2020`.
- **License:** Licensed under the **[Apache License, Version 2.0](LICENSE)**.
