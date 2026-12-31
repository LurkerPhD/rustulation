"""Native PyO3 extension loader and leaf re-exports (zero sibling imports).

Keeping native symbols in this leaf module breaks the package-level eager import
cycle between ``rustulation.__init__`` and ``trace`` / ``ops`` / ``sol_*``.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType


def _load_native_extension() -> ModuleType:
    if "_rustulation" in sys.modules:
        return sys.modules["_rustulation"]
    try:
        return importlib.import_module("_rustulation")
    except ImportError:
        pass

    pkg_dir = Path(__file__).resolve().parent
    pkg_root = pkg_dir.parents[1]
    candidates = [
        p
        for p in (
            pkg_root / "target" / "release" / "lib_rustulation.so",
            pkg_dir / "_rustulation.so",
            pkg_root / "target" / "release" / "_rustulation.so",
            pkg_root / "target" / "debug" / "lib_rustulation.so",
            pkg_root / "target" / "debug" / "_rustulation.so",
            *sorted(pkg_dir.glob("_rustulation*.so")),
        )
        if p.is_file()
    ]
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for so_path in candidates:
        spec = importlib.util.spec_from_file_location("_rustulation", so_path)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_rustulation"] = mod
        spec.loader.exec_module(mod)
        return mod

    searched = ", ".join(str(p) for p in candidates)
    raise ImportError(
        f"Could not locate compiled Rustulation extension `_rustulation`. "
        f"Build it with `PYO3_PYTHON=$(which python3) cargo build --manifest-path "
        f"crates/py-sdk/Cargo.toml`. Searched: {searched}"
    )


_ext = _load_native_extension()

# Native classes
FieldBuffer = _ext.FieldBuffer
CscMatrix = _ext.CscMatrix
PhysicalSystem = _ext.PhysicalSystem
AlgebraicSystem = _ext.AlgebraicSystem
RecoveryStack = _ext.RecoveryStack
LinearSolver = _ext.LinearSolver
SymbolicFactor = _ext.SymbolicFactor
NumericFactor = _ext.NumericFactor
WhiteboxSubcaseResult = _ext.WhiteboxSubcaseResult
PythonBatchConstitutive = _ext.PythonBatchConstitutive
CaseModel = _ext.CaseModel
ImportReport = _ext.ImportReport
ExportReport = _ext.ExportReport
Session = _ext.Session
Sol101Result = _ext.Sol101Result
SubcaseResult = _ext.SubcaseResult
EigenMode = _ext.EigenMode
Sol103SubcaseResult = _ext.Sol103SubcaseResult
Sol103Result = _ext.Sol103Result
Sol105SubcaseResult = _ext.Sol105SubcaseResult
Sol105Result = _ext.Sol105Result
Sol106Result = _ext.Sol106Result
Sol106Stepper = _ext.Sol106Stepper
Sol106Anchor = _ext.Sol106Anchor
NonlinearTrial = _ext.NonlinearTrial
FreqResponsePoint = _ext.FreqResponsePoint
FreqResponseSubcaseResult = _ext.FreqResponseSubcaseResult
Sol108Result = _ext.Sol108Result
Sol111Result = _ext.Sol111Result
TransientStepPoint = _ext.TransientStepPoint
TransientSubcaseResult = _ext.TransientSubcaseResult
Sol109Result = _ext.Sol109Result
Sol112Result = _ext.Sol112Result
StateBag = _ext.StateBag
Expr = _ext.Expr
ExplicitStepper = _ext.ExplicitStepper
Profiler = _ext.Profiler
FvMesh = _ext.FvMesh
OpenFoamCase = _ext.OpenFoamCase
MmaOptimizer = _ext.MmaOptimizer
MpmMaterial = _ext.MpmMaterial
RigidObstacle = _ext.RigidObstacle
ParticleCloud = _ext.ParticleCloud
MpmStepper = _ext.MpmStepper
profile = _ext.profile
profiler_enabled = _ext.profiler_enabled
map_field = _ext.map_field
load_openfoam_case = _ext.load_openfoam_case
optim_lbfgsb = _ext.optim_lbfgsb
optim_nelder_mead = _ext.optim_nelder_mead
optim_powell = _ext.optim_powell
fdm_solve_sod_shock_tube = _ext.fdm_solve_sod_shock_tube
fdm_solve_euler_1d = _ext.fdm_solve_euler_1d
fdm_exact_riemann_1d = _ext.fdm_exact_riemann_1d
fdm_solve_poisson_2d = _ext.fdm_solve_poisson_2d
fdm_solve_heat_2d = _ext.fdm_solve_heat_2d
fdm_solve_burgers_1d = _ext.fdm_solve_burgers_1d
xfem_solve_2d = _ext.xfem_solve_2d
xfem_propagate_2d = _ext.xfem_propagate_2d
xfem_solve_3d_block = _ext.xfem_solve_3d_block
xfem_solve_3d_contact = _ext.xfem_solve_3d_contact
xfem_propagate_3d = _ext.xfem_propagate_3d

# Symbolic expression convenience handles (`rs.X`, `rs.Y`, `rs.Z`, `rs.T`, ...)
X = Expr.X
Y = Expr.Y
Z = Expr.Z
T = Expr.T
Ux = Expr.Ux
Uy = Expr.Uy
Uz = Expr.Uz

# Native functions
version = _ext.version
import_bdf = _ext.import_bdf
import_bdf_str = _ext.import_bdf_str
import_inp = _ext.import_inp
import_inp_str = _ext.import_inp_str
export_bdf = _ext.export_bdf
export_inp = _ext.export_inp
validate_workflow = _ext.validate_workflow
freeze_portable_workflow = _ext.freeze_portable_workflow
replay_portable_workflow = _ext.replay_portable_workflow
eval_constitutive_batch_with_python = _ext.eval_constitutive_batch_with_python
select_solver = _ext.select_solver
auto_solve = _ext.auto_solve
run_explicit_chunk_demo = _ext.run_explicit_chunk_demo

# Native exceptions
RustulationError = _ext.RustulationError
UnsupportedAlterCardError = _ext.UnsupportedAlterCardError
UnsupportedPhysicsError = _ext.UnsupportedPhysicsError
CapabilityMismatchError = _ext.CapabilityMismatchError
EvaluationContextMismatchError = _ext.EvaluationContextMismatchError
NonPortableWorkflowError = _ext.NonPortableWorkflowError
NumericalFailureError = _ext.NumericalFailureError
ConvergenceFailureError = _ext.ConvergenceFailureError
BudgetExhaustedError = _ext.BudgetExhaustedError
VersionMismatchError = _ext.VersionMismatchError
