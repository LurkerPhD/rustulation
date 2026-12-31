# Rustulation Plugin & Capability Index (`docs/PLUGIN_INDEX.md`)

> **AUTO-GENERATED — DO NOT EDIT BY HAND.**
> Regenerate with `python3 scripts/gen_plugin_index.py`. Checked for zero drift by `scripts/check_arch_invariants.py` (`.githooks/pre-commit` & `.githooks/pre-push`).
>
> **Rule for Agents & Contributors:** Before implementing any solver, constitutive law, contact/interface law, spatial transfer, micro-operator, or numerical method, check this index first and reuse the lowest valid layer (`L1 → L4`) instead of duplicating logic.

## Quick Reuse Guide (Before Writing New Code, Check Here)

| Need | Reuse Here (Layer / Crate) | Key Entry Points |
| :--- | :--- | :--- |
| Micro-operator pipeline, `StateBag`, `VersionChain`, cancellation, opt-in profiler | **L1** [`kernel`](../crates/l1-foundation/kernel/src/lib.rs) | `OperatorRegistry`, `MicroPipeline`, `StateBag`, `profiler` |
| Sparse CSC algebra, `ReducedSystem`/`SystemPass`, `ExprIR`, `TimeStepper`, spatial field transfer | **L2** [`kits`](../crates/l2-math/kits/src/lib.rs) | `CscMatrix`, `ReducedSystem`, `expr`, `time`, `transfer` |
| Direct/Krylov/AMG/GPU/MPI linear solvers, eigensolvers, nonlinear Newton, optimization (`L-BFGS-B`/`MMA`) | **L2** [`plugin-solvers`](../crates/l2-math/plugin-solvers/src/lib.rs) | `faer_llt`, `faer_lu`, `krylov`, `amg`, `eigen`, `nonlinear`, `optim`, `vulkan_gpu`, `mpi_comm` |
| Stress/strain Voigt tensors, `MaterialSpec`, **mesh-free Contact/Friction/CZM interface laws** | **L3** [`continuum`](../crates/l3-physics/continuum/src/lib.rs) | `Stress`, `EngineeringStrain`, `interface` (`Signorini`, `Coulomb`, `Uzawa`, `BilinearCohesiveLaw`) |
| Bulk constitutive models (Elastic, Anisotropic, J2, Drucker–Prager, Hyperelastic, Viscoelastic, Creep, C-ABI `.so`) | **L3** [`plugin-materials`](../crates/l3-physics/plugin-materials/src/lib.rs) | `mat.anisotropic2d`, `mat.anisotropic3d`, `mat.drucker_prager`, `mat.elastic`, `mat.j2_plastic`, `mat.jit_c99`, `mat.jit_custom_neo`, `mat.mooney_rivlin`, `mat.neo_hookean`, `mat.norton_bailey_creep`, `mat.ogden`, `mat.orthotropic2d`, `mat.prony_viscoelastic`, `mat.svk`, `mat.yeoh` |
| FEM assembly, element kernels, NTS & Dual-Mortar contact kinematics, `*TIE` | **L4** [`plugin-fem`](../crates/l4-methods/plugin-fem/src/lib.rs) | `assembly`, `contact`, `mortar_contact`, `tie`, `elements`, `thermal` |
| 2D/3D XFEM fracture, Level-Set, M-integral SIFs, crack-face contact & Wing Crack growth | **L4** [`plugin-xfem`](../crates/l4-methods/plugin-xfem/src/lib.rs) | `solver`, `xfem3d`, `solver3d_general`, `propagation3d`, `contact2d`, `contact3d` |
| Standalone non-FEM PDE/particle methods (strictly horizontally isolated from FEM) | **L4** `plugin-fvm` / `plugin-fdm` / `plugin-mpm` | Cell-centered FVM, Finite-Difference PDEs, Explicit APIC-MPM (2D/3D) |
| Mesh/Case IR, `.bdf`/`.inp` deck parsers, VTU/XDMF/SQLite IO, `SnapshotTree` session | **L4** `fem-ir` / `deck` / `plugin-io` / `control` | `MeshIR`, `CaseIR`, `ControlSession`, `SnapshotTree` |
| Interactive WebGL / VTU / VTP visualization, PyTorch-style Python SDK (`sol101..112`), MCP server | **L5** `plugin-viz` / `py-sdk` / `mcp` / `plugin-tui` | `rustulation` Python package, MCP read-only failure diagnosis, WebGL scene exporter |

## 5-Layer Crate & Module Inventory

### L1 · Foundation Protocol (`crates/l1-foundation/`)

| Crate | Path | Workspace Deps | Public Modules (`pub mod`) | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **`kernel`** | [`crates/l1-foundation/kernel`](../crates/l1-foundation/kernel) | _none_ | `abi`, `comm`, `dag`, `data_plane`, `domain`, `operator`, `pass`, `plugin`, `profiler`, `selection`, `session`, `state_bag`, `telemetry` | L1 Pure Microkernel for Rustulation. |

### L2 · Pure Math, Solvers & Spatial Transfer (`crates/l2-math/`)

| Crate | Path | Workspace Deps | Public Modules (`pub mod`) | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **`kits`** | [`crates/l2-math/kits`](../crates/l2-math/kits) | `kernel` | `algebra`, `diagnostics`, `expr`, `spatial`, `time`, `transfer` | L2 Pure Math Protocol Kits (`algebra` + `diagnostics` + `expr` + `time` + `transfer`). |
| **`plugin-solvers`** | [`crates/l2-math/plugin-solvers`](../crates/l2-math/plugin-solvers) | `kernel`, `kits` | `amg`, `catalog`, `complex_solver`, `eigen`, `faer_llt`, `faer_lu`, `krylov`, `mkl_pardiso`, `mpi_comm`, `mumps`, `nonlinear`, `ooc`, `ops`, `optim`, `partition`, `passes`, `precond`, `selector`, `spc`, `superlu`, `umfpack`, `vulkan_gpu` | Constraint passes, algebraic `SystemPass` transforms, orthogonal preconditioners, and third-party linear solver adapters plugin crate. |

### L3 · Mesh-Free Physics, Materials & Interface Laws (`crates/l3-physics/`)

| Crate | Path | Workspace Deps | Public Modules (`pub mod`) | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **`continuum`** | [`crates/l3-physics/continuum`](../crates/l3-physics/continuum) | `kernel`, `kits` | `interface` | Continuum mechanics protocol: tension-positive symmetric tensors, robust 3x3 eigendecomposition, stress invariants and analytical derivatives, and SoA bucketed constitutive model t… |
| **`plugin-materials`** | [`crates/l3-physics/plugin-materials`](../crates/l3-physics/plugin-materials) | `continuum`, `kernel`, `kits` | `anisotropic`, `c_abi`, `creep`, `drucker_prager`, `dynamic_loader`, `elastic`, `hyperelastic`, `j2_plastic`, `jit_c99`, `viscoelastic` | Solid and geotechnical constitutive models plugin crate. |

### L4 · Numerical Methods, Domain IR & IO (`crates/l4-methods/`)

| Crate | Path | Workspace Deps | Public Modules (`pub mod`) | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **`control`** | [`crates/l4-methods/control`](../crates/l4-methods/control) | `continuum`, `deck`, `fem-ir`, `kernel`, `kits`, `plugin-fem`, `plugin-io`, `plugin-materials`, `plugin-solvers` | `domain_adapter`, `error`, `evaluation`, `fem_nonlinear`, `mutation`, `preflight`, `profiling`, `registry`, `snapshot`, `sol_ops`, `solver_runner`, `state_bag`, `workflow` | Unified control-plane engine (M4 + M6): - Git-style `SnapshotTree` & `ControlSession` with deduplicated memory governance, rebuildable-cache-first eviction, and lossless disk spill… |
| **`deck`** | [`crates/l4-methods/deck`](../crates/l4-methods/deck) | `fem-ir`, `kernel`, `kits` | `abaqus`, `error`, `nastran`, `protocol`, `quality`, `report`, `topology` | Standalone bidirectional CAE deck conversion and mesh inspection subsystem (`rdeck`). |
| **`fem-ir`** | [`crates/l4-methods/fem-ir`](../crates/l4-methods/fem-ir) | `continuum`, `kernel`, `kits` | `builtin`, `case`, `dof`, `mesh`, `solver`, `system` | Variational and CAE core protocols: `MeshIR`, `CaseIR`, heterogeneous `DofLayout`, `PhysicalSystem`/`ReducedSystem`/`RecoveryStack`, three-stage solvers, and builtin meshes. |
| **`plugin-fdm`** | [`crates/l4-methods/plugin-fdm`](../crates/l4-methods/plugin-fdm) | `kernel`, `kits`, `plugin-solvers` | `euler`, `grid`, `implicit`, `ops`, `stencil`, `weno` | Structured Finite Difference Method (FDM) engine plugin (`plugin-fdm`, PETSc DMDA / Clawpack standards). |
| **`plugin-fem`** | [`crates/l4-methods/plugin-fem`](../crates/l4-methods/plugin-fem) | `continuum`, `fem-ir`, `kernel`, `kits` | `aeroelastic`, `arc_length`, `assembly`, `beam`, `cms`, `constraints`, `contact`, `corotational`, `cyclic_symmetry`, `discrete`, `element_kernel`, `explicit_dynamics`, `geom_stiff`, `hex20`, `hex8`, `inertia_relief`, `mass`, `mortar_contact`, `nlgeom`, `nonlinear_dynamics`, `postprocess`, `prestressed`, `pyramid5`, `quad4`, `quad8`, `shell`, `smoothing`, `tet10`, `tet4`, `thermal`, `tie`, `tri3`, `tri6`, `wedge15`, `wedge6` | Finite Element Method numerical plugin crate (`method.fem`, `fem.assemble_linear`). |
| **`plugin-fvm`** | [`crates/l4-methods/plugin-fvm`](../crates/l4-methods/plugin-fvm) | `kernel`, `kits`, `plugin-solvers` | `discretize`, `mesh`, `navier_stokes`, `openfoam_case`, `solver`, `turbulence`, `vof` | Cell-Centered Finite Volume Method (FVM) vertical physical closure plugin (`plugin-fvm`). |
| **`plugin-io`** | [`crates/l4-methods/plugin-io`](../crates/l4-methods/plugin-io) | `fem-ir`, `kernel`, `kits` | `archive`, `checkpoint`, `csv`, `error`, `events`, `f06`, `memory_probe`, `op2`, `profiler`, `sqlite`, `vtu`, `xdmf` | Pluggable field result sinks (`VTU`/`PVD`, `XDMF 3.0 + Binary`, `CSV`, `MemoryProbe`), `JsonlEventSink` + static HTML dashboard renderer, and lossless `DirectoryCheckpointStore`. |
| **`plugin-mpm`** | [`crates/l4-methods/plugin-mpm`](../crates/l4-methods/plugin-mpm) | `continuum`, `kernel`, `kits`, `plugin-materials` | `apic`, `constitutive`, `grid`, `mpm3d`, `particles`, `stepper` | Explicit MLS-MPM (Hu et al. 2018) / APIC Material Point Method vertical physical closure plugin (`plugin-mpm`) targeting Anura3D / Taichi MLS-MPM standards. |
| **`plugin-xfem`** | [`crates/l4-methods/plugin-xfem`](../crates/l4-methods/plugin-xfem) | `continuum`, `kernel`, `kits`, `plugin-materials`, `plugin-solvers` | `contact2d`, `contact3d`, `enrichment`, `level_set`, `mesh2d`, `mesh3d`, `ops`, `propagation`, `propagation3d`, `quadrature`, `sif`, `sif3d`, `solver`, `solver3d_general`, `surface3d`, `xfem3d` | Extended Finite Element Method (XFEM) fracture mechanics plugin crate (`plugin-xfem`, Moës-Dolbow-Belytschko 1999): - 2D piecewise-linear & 3D planar signed-distance level sets (`p… |

### L5 · Applications, SDK, MCP & Visualization (`crates/l5-apps/`)

| Crate | Path | Workspace Deps | Public Modules (`pub mod`) | Summary |
| :--- | :--- | :--- | :--- | :--- |
| **`mcp`** | [`crates/l5-apps/mcp`](../crates/l5-apps/mcp) | `control`, `deck`, `fem-ir`, `kernel`, `kits` | `diagnosis`, `server` | Thin Model Context Protocol (MCP) JSON-RPC 2.0 stdio server shell over `crates/control` (`docs/architecture.md` §2 & §8.3). |
| **`plugin-tui`** | [`crates/l5-apps/plugin-tui`](../crates/l5-apps/plugin-tui) | `kernel` | `render`, `state` | Detachable terminal live-monitoring dashboard plugin (`ui.tui_dashboard`) consuming `kernel::telemetry::EventSink` with ZERO physics, solver, or kits dependencies. |
| **`plugin-viz`** | [`crates/l5-apps/plugin-viz`](../crates/l5-apps/plugin-viz) | `kernel` | `html`, `scene`, `vtk` | Domain-agnostic 2D/3D WebGL & VTK/ParaView visualization plugin (`viz.webgl_vtk_exporter`). |
| **`py-sdk`** | [`crates/l5-apps/py-sdk`](../crates/l5-apps/py-sdk) | `continuum`, `control`, `deck`, `fem-ir`, `kernel`, `kits`, `plugin-fdm`, `plugin-fem`, `plugin-fvm`, `plugin-io`, `plugin-materials`, `plugin-mpm`, `plugin-solvers`, `plugin-viz`, `plugin-xfem` | _single-file / binary_ | PyO3 native extension module `_rustulation` exposing the Rustulation microkernel, zero-copy read-only NumPy `FieldBuffer`, bidirectional deck I/O, unified `ControlSession`, SOL 101… |

## Registered Micro-Operators (`WorkflowOperator` across L1–L5)

Total discovered registered micro-operators: **49**.

| Operator ID | Implementation | Layer / Crate | Source |
| :--- | :--- | :--- | :--- |
| `core.echo` | `BuiltinEchoOperator` | L1 `kernel` | [`crates/l1-foundation/kernel/src/operator.rs`](../crates/l1-foundation/kernel/src/operator.rs) |
| `optim.lbfgsb` | `MathOptimLbfgsbOperator` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/ops.rs`](../crates/l2-math/plugin-solvers/src/ops.rs) |
| `optim.mma` | `MathOptimMmaOperator` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/ops.rs`](../crates/l2-math/plugin-solvers/src/ops.rs) |
| `optim.nelder_mead` | `OPTIM_NELDER_MEAD_ID` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/optim.rs`](../crates/l2-math/plugin-solvers/src/optim.rs) |
| `optim.powell` | `OPTIM_POWELL_ID` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/optim.rs`](../crates/l2-math/plugin-solvers/src/optim.rs) |
| `precond.setup` | `MathPrecondSetupOperator` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/ops.rs`](../crates/l2-math/plugin-solvers/src/ops.rs) |
| `solver.analyze` | `MathSolverAnalyzeOperator` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/ops.rs`](../crates/l2-math/plugin-solvers/src/ops.rs) |
| `solver.auto` | `MathSolverAutoOperator` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/ops.rs`](../crates/l2-math/plugin-solvers/src/ops.rs) |
| `solver.factorize` | `MathSolverFactorizeOperator` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/ops.rs`](../crates/l2-math/plugin-solvers/src/ops.rs) |
| `solver.iterative` | `MathSolverIterativeOperator` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/ops.rs`](../crates/l2-math/plugin-solvers/src/ops.rs) |
| `solver.select` | `MathSolverSelectOperator` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/ops.rs`](../crates/l2-math/plugin-solvers/src/ops.rs) |
| `solver.solve` | `MathSolverSolveOperator` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/ops.rs`](../crates/l2-math/plugin-solvers/src/ops.rs) |
| `transfer.map_field` | `MathTransferMapFieldOperator` | L2 `plugin-solvers` | [`crates/l2-math/plugin-solvers/src/ops.rs`](../crates/l2-math/plugin-solvers/src/ops.rs) |
| `control.commit_attempt` | `CommitAttemptOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/linear.rs`](../crates/l4-methods/control/src/sol_ops/linear.rs) |
| `control.preflight` | `BuiltinPreflightOperator` | L4 `control` | [`crates/l4-methods/control/src/workflow.rs`](../crates/l4-methods/control/src/workflow.rs) |
| `fem.apply_nodal_temperature` | `FemApplyNodalTemperatureOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/passes.rs`](../crates/l4-methods/control/src/sol_ops/passes.rs) |
| `fem.assemble_dynamic_load` | `AssembleDynamicLoadOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/dynamics.rs`](../crates/l4-methods/control/src/sol_ops/dynamics.rs) |
| `fem.assemble_geometric_stiffness` | `AssembleGeometricStiffnessOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/linear.rs`](../crates/l4-methods/control/src/sol_ops/linear.rs) |
| `fem.assemble_linear` | `AssembleLinearOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/linear.rs`](../crates/l4-methods/control/src/sol_ops/linear.rs) |
| `fem.assemble_mass` | `AssembleMassOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/linear.rs`](../crates/l4-methods/control/src/sol_ops/linear.rs) |
| `fem.assemble_transient_load` | `AssembleTransientLoadOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/dynamics.rs`](../crates/l4-methods/control/src/sol_ops/dynamics.rs) |
| `fem.recover_fields` | `RecoverFieldsOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/linear.rs`](../crates/l4-methods/control/src/sol_ops/linear.rs) |
| `io.export_vtu` | `ExportVtuOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/linear.rs`](../crates/l4-methods/control/src/sol_ops/linear.rs) |
| `io.smooth_stresses` | `SmoothStressesOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/linear.rs`](../crates/l4-methods/control/src/sol_ops/linear.rs) |
| `pass.apply` | `PassApplyOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/passes.rs`](../crates/l4-methods/control/src/sol_ops/passes.rs) |
| `pass.recover` | `PassRecoverOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/passes.rs`](../crates/l4-methods/control/src/sol_ops/passes.rs) |
| `precond.setup` | `PrecondSetupOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/solvers.rs`](../crates/l4-methods/control/src/sol_ops/solvers.rs) |
| `solver.analyze` | `SolverAnalyzeOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/solvers.rs`](../crates/l4-methods/control/src/sol_ops/solvers.rs) |
| `solver.auto` | `SolverAutoOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/solvers.rs`](../crates/l4-methods/control/src/sol_ops/solvers.rs) |
| `solver.eigen` | `SolverEigenOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/solvers.rs`](../crates/l4-methods/control/src/sol_ops/solvers.rs) |
| `solver.factorize` | `SolverFactorizeOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/solvers.rs`](../crates/l4-methods/control/src/sol_ops/solvers.rs) |
| `solver.freq_direct` | `SolverFreqDirectOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/dynamics.rs`](../crates/l4-methods/control/src/sol_ops/dynamics.rs) |
| `solver.freq_modal` | `SolverFreqModalOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/dynamics.rs`](../crates/l4-methods/control/src/sol_ops/dynamics.rs) |
| `solver.iterative` | `SolverIterativeOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/solvers.rs`](../crates/l4-methods/control/src/sol_ops/solvers.rs) |
| `solver.linear` | `SolverLinearOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/solvers.rs`](../crates/l4-methods/control/src/sol_ops/solvers.rs) |
| `solver.nonlinear_loop` | `SolverNonlinearLoopOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/solvers.rs`](../crates/l4-methods/control/src/sol_ops/solvers.rs) |
| `solver.select` | `SolverSelectOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/solvers.rs`](../crates/l4-methods/control/src/sol_ops/solvers.rs) |
| `solver.solve` | `SolverSolveOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/solvers.rs`](../crates/l4-methods/control/src/sol_ops/solvers.rs) |
| `solver.transient_direct` | `SolverTransientDirectOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/dynamics.rs`](../crates/l4-methods/control/src/sol_ops/dynamics.rs) |
| `solver.transient_modal` | `SolverTransientModalOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/dynamics.rs`](../crates/l4-methods/control/src/sol_ops/dynamics.rs) |
| `transfer.map_field` | `TransferMapFieldOperator` | L4 `control` | [`crates/l4-methods/control/src/sol_ops/passes.rs`](../crates/l4-methods/control/src/sol_ops/passes.rs) |
| `fdm.euler_weno5` | `FdmEulerWeno5Operator` | L4 `plugin-fdm` | [`crates/l4-methods/plugin-fdm/src/ops.rs`](../crates/l4-methods/plugin-fdm/src/ops.rs) |
| `fdm.heat_crank_nicolson` | `FdmHeatCrankNicolsonOperator` | L4 `plugin-fdm` | [`crates/l4-methods/plugin-fdm/src/ops.rs`](../crates/l4-methods/plugin-fdm/src/ops.rs) |
| `fdm.poisson` | `FdmPoissonOperator` | L4 `plugin-fdm` | [`crates/l4-methods/plugin-fdm/src/ops.rs`](../crates/l4-methods/plugin-fdm/src/ops.rs) |
| `fvm.solve_navier_stokes` | `FvmSolveNavierStokesOperator` | L4 `plugin-fvm` | [`crates/l4-methods/plugin-fvm/src/navier_stokes.rs`](../crates/l4-methods/plugin-fvm/src/navier_stokes.rs) |
| `fvm.solve_scalar_transport` | `FvmSolveScalarTransportOperator` | L4 `plugin-fvm` | [`crates/l4-methods/plugin-fvm/src/solver.rs`](../crates/l4-methods/plugin-fvm/src/solver.rs) |
| `mpm.step_chunk` | `MpmStepChunkOperator` | L4 `plugin-mpm` | [`crates/l4-methods/plugin-mpm/src/stepper.rs`](../crates/l4-methods/plugin-mpm/src/stepper.rs) |
| `xfem.propagate_crack` | `XfemPropagateCrackOperator` | L4 `plugin-xfem` | [`crates/l4-methods/plugin-xfem/src/ops.rs`](../crates/l4-methods/plugin-xfem/src/ops.rs) |
| `xfem.solve_crack` | `XfemSolveCrackOperator` | L4 `plugin-xfem` | [`crates/l4-methods/plugin-xfem/src/ops.rs`](../crates/l4-methods/plugin-xfem/src/ops.rs) |
