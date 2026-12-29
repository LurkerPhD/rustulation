# L2 Pure Math (`crates/l2-math/`)

## Scope
Method-agnostic & physics-agnostic mathematics shared by FEM, FVM, FDM, MPM, and optimization:
- `kits`: sparse algebra protocols (`LinearOperator`, `LinearSolver`, `Preconditioner`, `PrecondChoice`, `ReducedSystem`, `SystemPass`, `RecoveryStack`), symbolic expression bytecode (`ExprIR`), time-stepping (`TimeStepper`), spatial point-cloud transfer (`kits::transfer`), and spatial predicates/BVH.
- `plugin-solvers`: direct solvers (Faer, MUMPS, MKL PARDISO, SuperLU, UMFPACK), Krylov/AMG/GPU/MPI iterative solvers, Lanczos eigen, adaptive `solver.auto`, algebraic `SystemPass`es, and method-agnostic nonlinear Newton/line-search/cutback (`plugin_solvers::nonlinear`).

## Hard Rules (Mechanically Enforced)
1. Allowed workspace dependencies: **`l1-foundation` and `l2-math` ONLY**.
2. **FORBIDDEN**: any dependency on `l3-physics` (`continuum`, `plugin-materials`), `l4-methods` (`fem-ir`, `plugin-fem`, `plugin-fvm`, `plugin-mpm`, `control`), or `l5-apps`.
3. **Zero `MeshIR` / `CaseIR` / `DofLayout` / `PhysicalSystem` / `ConstitutiveModel`** concepts.
4. `plugin-solvers` MUST keep compiling cleanly with `--no-default-features` and stay Apache-2.0 clean.

## Layer Hard Gate
- Run before any commit touching L2: `python3 crates/l2-math/gate.py`
