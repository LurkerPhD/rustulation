"""PyTorch-style unified entrypoints: `rl.load`, `rl.from_inp`, `rl.from_bdf`, `Model`, `Result`.

Design philosophy:
- Zero ceremony for standard decks: `res = rl.load("model.inp").solve()`
- 3-line white-box algebra for custom solvers: `K, f, rec = model.assemble(); u = rl.F.solve(K, f); res = rec(u)`
- Context-manager transactional branching (`with model.branch("v2") as m:`) with zero-copy `Arc<MeshIR>` sharing
- Unified result export: `res.save("out.vtu" | "out.op2" | "out.json")`
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping

import numpy as np

from . import fem
from . import functional as F
from . import fvm
from . import geo
from ._native import (
    CaseModel,
    CscMatrix,
    ImportReport,
    OpenFoamCase,
    PhysicalSystem,
    RecoveryStack,
    Session,
    export_bdf,
    export_inp,
    import_bdf,
    import_bdf_str,
    import_inp,
    import_inp_str,
    load_openfoam_case,
)


def _selector(target: str | int) -> dict[str, Any]:
    if isinstance(target, int):
        return {"by": "internal_id", "value": int(target)}
    return {"by": "name", "value": str(target)}


def _to_numpy(obj: Any) -> np.ndarray:
    val = obj() if callable(obj) else obj
    if hasattr(val, "as_numpy"):
        return val.as_numpy()
    return np.asarray(val, dtype=np.float64)


@dataclass
class Result:
    """Unified, PyTorch-ergonomic result container returned by `model.solve()` and `rec(u)`."""

    mode: str
    raw: Any
    _session: Session | None = None
    _subcase_id: int | None = None

    @property
    def u(self) -> np.ndarray:
        """Full physical nodal displacement vector/array (zero-copy NumPy view)."""
        r = self.raw
        if isinstance(r, dict):
            if "u_springback" in r:
                return np.asarray(r["u_springback"], dtype=np.float64)
            if "u" in r:
                return np.asarray(r["u"], dtype=np.float64)
        for attr in ("u_full", "displacement", "final_u"):
            if hasattr(r, attr):
                return _to_numpy(getattr(r, attr))
        if hasattr(r, "first_subcase"):
            sc = r.first_subcase()
            if sc is not None:
                for attr in ("u_full", "displacement"):
                    if hasattr(sc, attr):
                        return _to_numpy(getattr(sc, attr))
        raise AttributeError(f"Result(mode={self.mode!r}) does not carry a displacement vector")

    @property
    def reactions(self) -> np.ndarray:
        """Nodal support reaction vector."""
        r = self.raw
        if hasattr(r, "reactions"):
            return _to_numpy(r.reactions)
        if hasattr(r, "first_subcase"):
            sc = r.first_subcase()
            if sc is not None and hasattr(sc, "reactions"):
                return _to_numpy(sc.reactions)
        raise AttributeError(f"Result(mode={self.mode!r}) does not carry support reactions")

    @property
    def stress(self) -> np.ndarray:
        """Gauss-point Cauchy stress array `[n_gp, 6]`."""
        r = self.raw
        if hasattr(r, "stress_gp"):
            return _to_numpy(r.stress_gp)
        if hasattr(r, "first_subcase"):
            sc = r.first_subcase()
            if sc is not None and hasattr(sc, "stress_gp"):
                return _to_numpy(sc.stress_gp)
        raise AttributeError(f"Result(mode={self.mode!r}) does not carry Gauss stresses")

    @property
    def max_disp(self) -> float:
        r = self.raw
        if isinstance(r, dict):
            if "max_disp_permanent" in r:
                return float(r["max_disp_permanent"])
            if "max_disp_formed" in r:
                return float(r["max_disp_formed"])
            if "max_disp" in r:
                return float(r["max_disp"])
        if hasattr(r, "max_displacement"):
            return float(r.max_displacement)
        if hasattr(r, "peak_displacement"):
            return float(r.peak_displacement)
        if hasattr(r, "first_subcase"):
            sc = r.first_subcase()
            if sc is not None and hasattr(sc, "max_displacement"):
                return float(sc.max_displacement)
            if sc is not None and hasattr(sc, "peak_displacement"):
                return float(sc.peak_displacement)
        return float(np.max(np.abs(self.u)))

    @property
    def max_stress(self) -> float:
        r = self.raw
        if hasattr(r, "max_von_mises"):
            return float(r.max_von_mises)
        if hasattr(r, "first_subcase"):
            sc = r.first_subcase()
            if sc is not None and hasattr(sc, "max_von_mises"):
                return float(sc.max_von_mises)
        s = self.stress
        sxx, syy, szz = s[..., 0], s[..., 1], s[..., 2]
        txy, tyz, tzx = s[..., 3], s[..., 4], s[..., 5]
        vm = np.sqrt(
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (txy**2 + tyz**2 + tzx**2)
        )
        return float(np.max(vm))

    @property
    def freqs(self) -> list[float]:
        """Natural frequencies in Hz (for modal `SOL 103` results)."""
        r = self.raw
        if hasattr(r, "first_subcase"):
            sc = r.first_subcase()
            if sc is not None and hasattr(sc, "frequencies_hz"):
                return list(sc.frequencies_hz())
        raise AttributeError(f"Result(mode={self.mode!r}) has no modal frequencies")

    @property
    def buckling_factors(self) -> list[float]:
        """Critical buckling load factors `lambda` (for `SOL 105` results)."""
        r = self.raw
        if hasattr(r, "first_subcase"):
            sc = r.first_subcase()
            if sc is not None:
                if hasattr(sc, "load_factors"):
                    return list(sc.load_factors())
                if hasattr(sc, "eigenvalues"):
                    return list(sc.eigenvalues())
                if hasattr(sc, "modes"):
                    return [float(m.eigenvalue) for m in sc.modes()]
        raise AttributeError(f"Result(mode={self.mode!r}) has no buckling eigenvalues")

    @property
    def temperatures(self) -> np.ndarray:
        """Nodal temperature array (for coupled thermo-mechanical/plastic results)."""
        r = self.raw
        if isinstance(r, dict) and "temperatures" in r:
            return np.asarray(r["temperatures"], dtype=np.float64)
        raise AttributeError(f"Result(mode={self.mode!r}) does not carry a temperature field")

    @property
    def delta_temp(self) -> float:
        r = self.raw
        if isinstance(r, dict) and "delta_temp" in r:
            return float(r["delta_temp"])
        return 0.0

    @property
    def max_kappa(self) -> float:
        r = self.raw
        if isinstance(r, dict) and "max_kappa" in r:
            return float(r["max_kappa"])
        if hasattr(r, "max_kappa"):
            return float(r.max_kappa)
        return 0.0

    def save(self, path: str | Path, *, disp_scale: float = 1.0, title: str | None = None) -> dict[str, Any]:
        """Exports THIS result's own field data automatically by extension: `.op2`, `.json` (3D WebGL), or VTU dir/file."""
        p = Path(path)
        if self._session is None:
            raise RuntimeError("Result is detached from a Model session; cannot export directly")
        ext = p.suffix.lower()

        # Always extract THIS Result's own displacement vector so we NEVER silently write a stale
        # SOL 101 snapshot result when saving whitebox `rec(u)`, SOL 106, SOL 400, thermo-plastic,
        # explicit-springback, or any other mode!
        try:
            u_vec = np.asarray(self.u, dtype=np.float64)
        except AttributeError as exc:
            raise ValueError(
                f"Result(mode={self.mode!r}) does not carry a nodal displacement vector to export to {p.name}"
            ) from exc

        try:
            rx_vec: np.ndarray | None = np.asarray(self.reactions, dtype=np.float64)
        except AttributeError:
            rx_vec = None

        if ext == ".op2":
            return self._session.export_op2(
                str(p),
                subcase_id=self._subcase_id,
                u_full=u_vec,
                reactions=rx_vec,
            )
        if ext == ".json":
            return self._session.export_webgl(
                str(p),
                subcase_id=self._subcase_id,
                title=title,
                disp_scale=disp_scale,
                u_full=u_vec,
            )
        out_dir = str(p.parent if ext in (".vtu", ".pvd") else p)
        # Only use the full SOL 101 stress+smoothed VTU path when this Result IS a Sol101Result
        # produced by session.solve_sol101 (NOT a whitebox rec(u) or other mode).
        is_sol101_run = (
            self.mode == "static"
            and hasattr(self.raw, "first_subcase")
            and hasattr(self.raw, "attempt_id")
        )
        if is_sol101_run:
            return self._session.export_vtu(out_dir, subcase_id=self._subcase_id)
        return self._session.export_vtu(
            out_dir,
            subcase_id=self._subcase_id,
            u_full=u_vec,
            reactions=rx_vec,
        )


@dataclass
class AssembledSystem:
    """Unpackable white-box FEM system: `K, f, rec = model.assemble()` with callable `rec(u)`."""

    K: CscMatrix
    f: np.ndarray
    physical: PhysicalSystem
    recovery: RecoveryStack
    _session: Session

    def __call__(self, u_red: np.ndarray | Any, *, backward_error: float = 0.0) -> Result:
        raw = fem.recover(self.physical, self.recovery, u_red, backward_error=backward_error)
        return Result(mode="static", raw=raw, _session=self._session)

    def __iter__(self) -> Iterator[Any]:
        yield self.K
        yield self.f
        yield self


@dataclass
class AssembledKMSystem:
    """Unpackable white-box `(K, M, f, rec) = model.assemble_km()` for modal/dynamics algebra."""

    K: CscMatrix
    M: CscMatrix
    f: np.ndarray
    physical: PhysicalSystem
    recovery: RecoveryStack
    _session: Session

    def __call__(self, u_red: np.ndarray | Any, *, backward_error: float = 0.0) -> Result:
        raw = fem.recover(self.physical, self.recovery, u_red, backward_error=backward_error)
        return Result(mode="static", raw=raw, _session=self._session)

    def __iter__(self) -> Iterator[Any]:
        yield self.K
        yield self.M
        yield self.f
        yield self


class Model:
    """PyTorch-style unified FEM model wrapping `CaseModel` + `Session` with zero boilerplate."""

    def __init__(
        self,
        case: CaseModel,
        *,
        report: ImportReport | None = None,
        source: Path | None = None,
    ) -> None:
        self._case = case
        self._report = report
        self._source = source
        self._session = Session.from_case(case)

    @property
    def session(self) -> Session:
        return self._session

    @property
    def case(self) -> CaseModel:
        return self._case

    @property
    def report(self) -> ImportReport | None:
        return self._report

    @property
    def source(self) -> Path | None:
        return self._source

    @property
    def catalog(self) -> dict[str, Any]:
        return self._session.catalog()

    @property
    def num_nodes(self) -> int:
        return int(self._case.num_nodes)

    @property
    def num_elements(self) -> int:
        return int(self._case.num_elements)

    def solve(
        self,
        mode: str = "auto",
        *,
        solver: str = "faer_llt",
        num_modes: int = 6,
        num_steps: int = 10,
        nlgeom: bool | None = None,
        subcases: list[int] | None = None,
        **kwargs: Any,
    ) -> Result:
        """One-line solve auto-dispatching static/modal/buckling/nonlinear/explicit_springback."""
        m = mode.strip().lower()
        if m == "auto":
            sol = str(self._case.sol_type).lower()
            if "103" in sol or "modal" in sol:
                m = "modal"
            elif "105" in sol or "buckl" in sol:
                m = "buckling"
            elif "106" in sol or "nonlinear" in sol:
                m = "nonlinear"
            elif "108" in sol:
                m = "freq_direct"
            elif "111" in sol:
                m = "freq_modal"
            elif "109" in sol:
                m = "transient_direct"
            elif "112" in sol:
                m = "transient_modal"
            else:
                m = "static"

        if m in ("static", "sol101", "101"):
            raw = self._session.solve_sol101(subcases=subcases, solver=solver, **kwargs)
            sc = raw.first_subcase()
            return Result(mode="static", raw=raw, _session=self._session, _subcase_id=sc.subcase_id if sc else None)
        if m in ("modal", "sol103", "103"):
            raw = self._session.solve_sol103(subcases=subcases, num_modes=num_modes, **kwargs)
            return Result(mode="modal", raw=raw, _session=self._session)
        if m in ("buckling", "sol105", "105"):
            raw = self._session.solve_sol105(subcases=subcases, num_modes=num_modes, **kwargs)
            return Result(mode="buckling", raw=raw, _session=self._session)
        if m in ("nonlinear", "sol106", "106"):
            kw = dict(kwargs)
            if nlgeom is not None:
                kw["nlgeom"] = nlgeom
            kw.setdefault("line_search", False)
            n_st = max(1, int(num_steps))
            load_targets = kw.pop("load_targets", [i / n_st for i in range(1, n_st + 1)])
            raw = self._session.solve_sol106(load_targets=load_targets, **kw)
            return Result(mode="nonlinear", raw=raw, _session=self._session)
        if m in ("explicit_springback", "springback"):
            raw = self._session.run_explicit_springback(**kwargs)
            return Result(mode="explicit_springback", raw=raw, _session=self._session)
        if m in ("dynamic", "nonlinear_dynamic", "sol400", "400"):
            kw = dict(kwargs)
            if nlgeom is not None:
                kw["nlgeom"] = nlgeom
            kw.setdefault("num_steps", num_steps)
            raw = self._session.solve_nonlinear_dynamic(**kw)
            return Result(mode="dynamic", raw=raw, _session=self._session)
        if m in ("thermo_plastic", "thermo_mechanical", "coupled_thermal"):
            kw = dict(kwargs)
            if nlgeom is not None:
                kw["nlgeom"] = nlgeom
            kw.setdefault("num_steps", num_steps)
            raw = self._session.solve_coupled_thermo_plastic(**kw)
            return Result(mode="thermo_plastic", raw=raw, _session=self._session)
        if m in ("freq_direct", "sol108", "108"):
            raw = self._session.solve_sol108(subcases=subcases, **kwargs)
            return Result(mode="freq_direct", raw=raw, _session=self._session)
        if m in ("freq_modal", "sol111", "111"):
            raw = self._session.solve_sol111(subcases=subcases, num_modes=num_modes, **kwargs)
            return Result(mode="freq_modal", raw=raw, _session=self._session)
        if m in ("transient", "transient_direct", "sol109", "109"):
            raw = self._session.solve_sol109(subcases=subcases, **kwargs)
            return Result(mode="transient_direct", raw=raw, _session=self._session)
        if m in ("transient_modal", "sol112", "112"):
            raw = self._session.solve_sol112(subcases=subcases, num_modes=num_modes, **kwargs)
            return Result(mode="transient_modal", raw=raw, _session=self._session)
        raise ValueError(f"Unknown solve mode {mode!r}")

    def assemble(
        self,
        *,
        subcase_id: int | None = None,
        method: str = "elimination",
        enable_local_rotation: bool = True,
        enable_auto_spc: bool = False,
        deterministic: bool = False,
    ) -> AssembledSystem:
        """Assembles reduced `(K, f, rec)` for 3-line white-box solvers (`K, f, rec = model.assemble()`)."""
        phys = fem.assemble(self._session, subcase_id=subcase_id, deterministic=deterministic)
        red = fem.apply_bc(
            phys,
            method=method,
            enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc,
        )
        return AssembledSystem(
            K=red.K,
            f=red.f,
            physical=phys,
            recovery=red.recovery,
            _session=self._session,
        )

    def assemble_km(
        self,
        *,
        coupled: bool | None = None,
        subcase_id: int | None = None,
        method: str = "elimination",
        enable_local_rotation: bool = True,
        enable_auto_spc: bool = False,
        deterministic: bool = False,
    ) -> AssembledKMSystem:
        """Assembles reduced `(K, M, f, rec)` with matching constrained dimensions for white-box
        modal / dynamic algebra such as `(K - omega**2 * M) @ phi`."""
        phys = fem.assemble(self._session, subcase_id=subcase_id, deterministic=deterministic)
        red = fem.apply_bc(
            phys,
            method=method,
            enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc,
        )
        m_phys = phys.mass_matrix(coupled=coupled)
        m_red = red.recovery.transform_matrix(m_phys)
        return AssembledKMSystem(
            K=red.K,
            M=m_red,
            f=red.f,
            physical=phys,
            recovery=red.recovery,
            _session=self._session,
        )

    def nonlinear(
        self,
        *,
        materials: Mapping[int, Any] | None = None,
        use_bbar: bool = False,
        nlgeom: bool = False,
        subcase_id: int | None = None,
    ) -> fem.NonlinearProblem:
        """Returns a white-box `NonlinearProblem` for custom Python Newton / Riks loops."""
        return fem.nonlinear(
            self._session,
            materials=materials,
            use_bbar=use_bbar,
            nlgeom=nlgeom,
            subcase_id=subcase_id,
        )

    def set_material(self, material: str | int, **params: float) -> Model:
        """Updates one or more constitutive parameters (e.g. `model.set_material('STEEL', E=220e9)`)."""
        for param, val in params.items():
            self._session.apply_mutation(
                {
                    "op": "update_material_param",
                    "target": _selector(material),
                    "param": str(param),
                    "value": float(val),
                },
                f"set {material}.{param}={val}",
            )
        return self

    def scale_load(self, factor: float, *, load_set: str | int | None = None) -> Model:
        """Scales loads in `load_set` (defaults to the first load set in catalog)."""
        if load_set is None:
            lsets = self.catalog.get("load_sets", [])
            if not lsets:
                raise ValueError("Model has no load sets to scale")
            load_set = int(lsets[0]["id"])
        self._session.apply_mutation(
            {
                "op": "scale_load",
                "target": _selector(load_set),
                "factor": float(factor),
            },
            f"scale load {load_set} by {factor}",
        )
        return self

    def select_elements(self, selector: geo.GeoSelector | dict[str, Any]) -> list[int]:
        """Selects element IDs inside a composable `rl.geo` geometric region."""
        return list(self._session.select_elements(geo.to_predicate_dict(selector)))

    def select_nodes(self, selector: geo.GeoSelector | dict[str, Any]) -> list[int]:
        """Selects node IDs inside a composable `rl.geo` geometric region."""
        return list(self._session.select_nodes(geo.to_predicate_dict(selector)))

    @contextmanager
    def branch(self, name: str = "branch", *, keep: bool = False) -> Iterator[Model]:
        """PyTorch-style transactional design branch context manager (zero-copy `Arc<MeshIR>`).

        Any `set_material` / `scale_load` mutations inside `with model.branch("v2") as m:`
        are automatically rolled back on exit unless `keep=True`.
        """
        base_id = int(self._session.current_snapshot_id())
        self._session.fork(base_id, name)
        try:
            yield self
        finally:
            if not keep:
                self._session.rollback(base_id)

    def export(self, path: str | Path) -> Any:
        """Exports the active model to `.bdf` or `.inp` by file extension."""
        p = Path(path)
        ext = p.suffix.lower()
        if ext in (".bdf", ".nas", ".dat"):
            return export_bdf(self._case, str(p))
        if ext == ".inp":
            return export_inp(self._case, str(p))
        raise ValueError(f"Unsupported deck export extension {ext!r} (expected .bdf or .inp)")

    def __repr__(self) -> str:
        src = f", source={self._source.name!r}" if self._source else ""
        return f"Model(nodes={self.num_nodes}, elements={self.num_elements}{src})"


def load(path: str | Path, *, units_tag: str | None = None) -> Model | OpenFoamCase:
    """Unified auto-detecting loader for `.bdf`, `.inp`, and OpenFOAM case directories."""
    p = Path(path)
    if p.is_dir():
        if (p / "system" / "controlDict").is_file() or (p / "constant").is_dir():
            return load_openfoam_case(str(p))
        raise ValueError(f"Directory {p} is not a recognized OpenFOAM case (missing system/controlDict)")
    if not p.is_file():
        raise FileNotFoundError(f"Input file not found: {p}")
    ext = p.suffix.lower()
    if ext in (".bdf", ".nas", ".dat"):
        case, rep = import_bdf(str(p), units_tag=units_tag)
        return Model(case, report=rep, source=p)
    if ext == ".inp":
        case, rep = import_inp(str(p), units_tag=units_tag)
        return Model(case, report=rep, source=p)
    raise ValueError(f"Unsupported input file extension {ext!r} (expected .bdf, .inp, or OpenFOAM dir)")


def from_inp(text: str, *, units_tag: str | None = None) -> Model:
    """Creates a `Model` directly from an Abaqus `.inp` string."""
    case, rep = import_inp_str(text, units_tag=units_tag)
    return Model(case, report=rep)


def from_bdf(text: str, *, units_tag: str | None = None) -> Model:
    """Creates a `Model` directly from an MSC NASTRAN `.bdf` string."""
    case, rep = import_bdf_str(text, units_tag=units_tag)
    return Model(case, report=rep)


__all__ = [
    "Model",
    "Result",
    "AssembledSystem",
    "load",
    "from_inp",
    "from_bdf",
]
