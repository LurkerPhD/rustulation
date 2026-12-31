"""Rustulation (仿真锈) — PyTorch-Style White-Box Multi-Method CAE Python SDK.

Clean top-level namespace:
- Entrypoints: `rl.load`, `rl.from_inp`, `rl.from_bdf`, `rl.Model`, `rl.Result`
- Functional & domain APIs: `rl.F` (`functional`), `rl.fem`, `rl.xfem`, `rl.fvm`, `rl.fdm`,
  `rl.mpm`, `rl.geo`, `rl.optim`, `rl.trace`, `rl.ops`
- Core value & expression types: `FieldBuffer`, `CscMatrix`, `Expr`, `X..Uz`, `Session`, `StateBag`
- Low-level PyO3 primitives & canonical SOL sequences live in `rustulation._native` and
  `rustulation.sol_101` .. `rustulation.sol_112`.
"""

from __future__ import annotations

from . import (
    fdm,
    fem,
    functional,
    functional as F,
    fvm,
    geo,
    model,
    mpm,
    ops,
    optim,
    sol_101,
    sol_103,
    sol_105,
    sol_106,
    sol_108,
    sol_109,
    sol_111,
    sol_112,
    trace,
    xfem,
)
from ._native import (
    BudgetExhaustedError,
    CapabilityMismatchError,
    ConvergenceFailureError,
    CscMatrix,
    EvaluationContextMismatchError,
    Expr,
    FieldBuffer,
    NonPortableWorkflowError,
    NumericalFailureError,
    RustulationError,
    Session,
    StateBag,
    T,
    UnsupportedAlterCardError,
    UnsupportedPhysicsError,
    Ux,
    Uy,
    Uz,
    VersionMismatchError,
    X,
    Y,
    Z,
    profile,
    profiler_enabled,
    version,
)
from .model import AssembledKMSystem, AssembledSystem, Model, Result, from_bdf, from_inp, load
from .trace import ExecutionTier, trace_workflow

__all__ = [
    # Primary PyTorch-style entrypoints
    "load",
    "from_inp",
    "from_bdf",
    "Model",
    "Result",
    "AssembledSystem",
    "AssembledKMSystem",
    # Domain & functional namespaces
    "F",
    "functional",
    "fem",
    "xfem",
    "fvm",
    "fdm",
    "mpm",
    "geo",
    "optim",
    "trace",
    "ops",
    # Core data, expression & session primitives
    "FieldBuffer",
    "CscMatrix",
    "Expr",
    "X",
    "Y",
    "Z",
    "T",
    "Ux",
    "Uy",
    "Uz",
    "Session",
    "StateBag",
    "ExecutionTier",
    "trace_workflow",
    "profile",
    "profiler_enabled",
    "version",
    # Exceptions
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
]
