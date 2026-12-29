"""Rustulation Python SDK (M3 + M5 + M6).

Exposes:
- Zero-copy read-only NumPy `FieldBuffer` with controlled CoW (`with_updated_values`)
- Bidirectional deck import/export (`import_bdf`, `import_inp`, `export_bdf`, `export_inp`)
- Unified stateful control-plane `Session` (`catalog`, `register_alias`, `preview_mutation`,
  `apply_mutation`, `solve_sol101`, `solve_sol106`, `create_sol106_stepper`, `snapshot`,
  `snapshot_list`, `fork`, `rollback`, `diff_snapshots`, `evaluate_target`, `batch_evaluate`,
  `export_vtu`, `attach_sqlite`, `record_interaction`, `query_history`, `search_history`,
  `list_sessions`, `validate_workflow`, `freeze_portable_workflow`, `replay_portable_workflow`)
- `ExecutionTier` (`EAGER`, `TRACEABLE`, `PORTABLE`) workflow tracing & pure-Rust freeze/replay
- White-box human-readable `sol_101` and `sol_106` solution sequences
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

    pkg_root = Path(__file__).resolve().parents[2]
    candidates = [
        pkg_root / "target" / "debug" / "lib_rustulation.so",
        pkg_root / "target" / "release" / "lib_rustulation.so",
        pkg_root / "target" / "debug" / "_rustulation.so",
        pkg_root / "target" / "release" / "_rustulation.so",
    ]
    for so_path in candidates:
        if so_path.is_file():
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
profile = _ext.profile
profiler_enabled = _ext.profiler_enabled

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

# Python white-box modules & tracer
from . import ops, sol_101, sol_103, sol_105, sol_106, sol_108, sol_109, sol_111, sol_112, trace  # noqa: E402
from .sol_101 import Sol101Output, run_sol_101, trace_canonical_sol_101  # noqa: E402
from .sol_103 import Sol103Output, run_sol_103, trace_canonical_sol_103  # noqa: E402
from .sol_105 import Sol105Output, run_sol_105, trace_canonical_sol_105  # noqa: E402
from .sol_106 import Sol106StepOutput, run_sol_106, trace_canonical_sol_106  # noqa: E402
from .sol_108 import Sol108Output, run_sol_108, trace_canonical_sol_108  # noqa: E402
from .sol_109 import Sol109Output, run_sol_109, trace_canonical_sol_109  # noqa: E402
from .sol_111 import Sol111Output, run_sol_111, trace_canonical_sol_111  # noqa: E402
from .sol_112 import Sol112Output, run_sol_112, trace_canonical_sol_112  # noqa: E402
from .trace import (  # noqa: E402
    ExecutionTier,
    SourceLocation,
    TracedCondition,
    TracedValue,
    WorkflowTracer,
    get_active_tracer,
    trace_workflow,
)

__all__ = [
    "FieldBuffer",
    "CscMatrix",
    "PhysicalSystem",
    "AlgebraicSystem",
    "RecoveryStack",
    "LinearSolver",
    "SymbolicFactor",
    "NumericFactor",
    "WhiteboxSubcaseResult",
    "PythonBatchConstitutive",
    "CaseModel",
    "ImportReport",
    "ExportReport",
    "Session",
    "Sol101Result",
    "SubcaseResult",
    "EigenMode",
    "Sol103SubcaseResult",
    "Sol103Result",
    "Sol105SubcaseResult",
    "Sol105Result",
    "Sol106Result",
    "Sol106Stepper",
    "Sol106Anchor",
    "FreqResponsePoint",
    "FreqResponseSubcaseResult",
    "Sol108Result",
    "Sol109Result",
    "Sol111Result",
    "Sol112Result",
    "TransientStepPoint",
    "TransientSubcaseResult",
    "StateBag",
    "Expr",
    "ExplicitStepper",
    "Profiler",
    "profile",
    "profiler_enabled",
    "X",
    "Y",
    "Z",
    "T",
    "Ux",
    "Uy",
    "Uz",
    "Sol101Output",
    "Sol103Output",
    "Sol105Output",
    "Sol106StepOutput",
    "Sol108Output",
    "Sol109Output",
    "Sol111Output",
    "Sol112Output",
    "version",
    "import_bdf",
    "import_bdf_str",
    "import_inp",
    "import_inp_str",
    "export_bdf",
    "export_inp",
    "validate_workflow",
    "freeze_portable_workflow",
    "replay_portable_workflow",
    "eval_constitutive_batch_with_python",
    "select_solver",
    "auto_solve",
    "run_explicit_chunk_demo",
    "RustulationError",
    "UnsupportedAlterCardError",
    "UnsupportedPhysicsError",
    "CapabilityMismatchError",
    "EvaluationContextMismatchError",
    "NonPortableWorkflowError",
    "NumericalFailureError",
    "ConvergenceFailureError",
    "BudgetExhaustedError",
    "VersionMismatchError",
    "ExecutionTier",
    "SourceLocation",
    "TracedValue",
    "TracedCondition",
    "WorkflowTracer",
    "trace_workflow",
    "get_active_tracer",
    "ops",
    "trace",
    "sol_101",
    "sol_103",
    "sol_105",
    "sol_106",
    "sol_108",
    "sol_109",
    "sol_111",
    "sol_112",
    "run_sol_101",
    "run_sol_103",
    "run_sol_105",
    "run_sol_106",
    "run_sol_108",
    "run_sol_109",
    "run_sol_111",
    "run_sol_112",
    "trace_canonical_sol_101",
    "trace_canonical_sol_103",
    "trace_canonical_sol_105",
    "trace_canonical_sol_106",
    "trace_canonical_sol_108",
    "trace_canonical_sol_109",
    "trace_canonical_sol_111",
    "trace_canonical_sol_112",
]
