"""Regression tests closing all P0/P1 audit findings in Python SDK & L4 solver integration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rustulation as rl

REPO_ROOT = Path(__file__).resolve().parents[4]
CASES_DIR = REPO_ROOT / "examples" / "cases"

TWO_BLOCK_TIE_INP = """\
*HEADING
Two-block C3D8 *TIE patch test
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 0.0, 0.0, 1.0
6, 1.0, 0.0, 1.0
7, 1.0, 1.0, 1.0
8, 0.0, 1.0, 1.0
9, 0.0, 0.0, 1.0
10, 1.0, 0.0, 1.0
11, 1.0, 1.0, 1.0
12, 0.0, 1.0, 1.0
13, 0.0, 0.0, 2.0
14, 1.0, 0.0, 2.0
15, 1.0, 1.0, 2.0
16, 0.0, 1.0, 2.0
*ELEMENT, TYPE=C3D8, ELSET=LOWER
1, 1, 2, 3, 4, 5, 6, 7, 8
*ELEMENT, TYPE=C3D8, ELSET=UPPER
2, 9, 10, 11, 12, 13, 14, 15, 16
*MATERIAL, NAME=STEEL
*ELASTIC
2.0e11, 0.0
*DENSITY
7850.0
*SOLID SECTION, ELSET=LOWER, MATERIAL=STEEL
*SOLID SECTION, ELSET=UPPER, MATERIAL=STEEL
*SURFACE, NAME=SURF_BOT
1, S2
*SURFACE, NAME=SURF_TOP
2, S1
*TIE, NAME=T1
SURF_TOP, SURF_BOT
*BOUNDARY
1, 1, 3, 0.0
2, 1, 3, 0.0
3, 1, 3, 0.0
4, 1, 3, 0.0
*STEP
*STATIC
*CLOAD
13, 3, 2.5e7
14, 3, 2.5e7
15, 3, 2.5e7
16, 3, 2.5e7
*END STEP
"""


def test_p0_1_result_save_exports_own_field_never_stale_sol101(tmp_path: Path) -> None:
    """P0-1: Whitebox rec(2*u).save() and non-SOL101 results MUST export their own fields."""
    m = rl.load(CASES_DIR / "01_cantilever_solid_static.inp")
    r1 = m.solve("static")
    u1_max = r1.max_disp

    # Solve 2x load via whitebox assembly; do NOT call m.solve() again
    K, f, rec = m.assemble()
    u2 = rl.F.solve(K, f * 2.0, solver="auto")
    r2 = rec(u2)
    assert abs(r2.max_disp - 2.0 * u1_max) / u1_max < 1e-10

    # Save whitebox 2x result to WebGL JSON, binary OP2, and VTU
    j_path = tmp_path / "whitebox_2x.json"
    op2_path = tmp_path / "whitebox_2x.op2"
    vtu_dir = tmp_path / "whitebox_2x_vtu"

    j_rep = r2.save(j_path)
    expected_inf = float(np.max(np.abs(r2.u)))
    assert abs(j_rep["max_displacement"] - expected_inf) / expected_inf < 1e-12
    scene = json.loads(j_path.read_text(encoding="utf-8"))
    # Confirm scene JSON actually stores the 2x nodal magnitude, NOT stale 1x!
    sf_max = float(scene["mesh"]["scalar_fields"][0]["max"])
    assert abs(sf_max - 2.0 * u1_max) / (2.0 * u1_max) < 1e-5, (
        f"Stale SOL 101 written! sf_max={sf_max}, expected 2x={2.0 * u1_max}"
    )

    op2_rep = r2.save(op2_path)
    assert op2_path.is_file() and op2_rep["bytes"] > 0

    vtu_rep = r2.save(vtu_dir)
    assert vtu_rep["entry_count"] >= 1


def test_p0_1_non_sol101_results_save_without_sol101_and_transient_max_disp(tmp_path: Path) -> None:
    """P0-1: Nonlinear/dynamic/thermo_plastic results save directly without calling solve_sol101."""
    # 1. SOL 109 transient beam Result.max_disp must not raise AttributeError
    m_tr = rl.load(CASES_DIR / "10_transient_beam.bdf")
    r_tr = m_tr.solve("transient")
    assert r_tr.max_disp > 0.0

    # 2. SOL 400 dynamic result saves directly to WebGL JSON & OP2 without any prior SOL 101
    m_dyn = rl.load(CASES_DIR / "01_cantilever_solid_static.inp")
    r_dyn = m_dyn.solve("dynamic", dt=1e-3, num_steps=4, nlgeom=False)
    assert r_dyn.max_disp > 0.0
    rep_j = r_dyn.save(tmp_path / "dyn.json")
    assert abs(rep_j["max_displacement"] - r_dyn.max_disp) / r_dyn.max_disp < 1e-9
    rep_op2 = r_dyn.save(tmp_path / "dyn.op2")
    assert rep_op2["bytes"] > 0

    # 3. Coupled thermo-plastic result saves directly without prior SOL 101
    m_tp = rl.load(CASES_DIR / "08_thermo_plastic_bar.inp")
    r_tp = m_tp.solve("thermo_plastic", num_steps=3, dt=0.1)
    rep_tp = r_tp.save(tmp_path / "thermo.json")
    assert rep_tp["num_nodes"] > 0


def test_p0_2_tie_expanded_identically_in_sol101_whitebox_sol106_and_sol400(tmp_path: Path) -> None:
    """P0-2 & P0-4: *TIE must be expanded in whitebox assemble(), SOL 106, and SOL 400."""
    inp_path = tmp_path / "tie_blocks.inp"
    inp_path.write_text(TWO_BLOCK_TIE_INP, encoding="utf-8")
    m = rl.load(inp_path)

    # Exact uniaxial extension: sigma = 1e8 Pa, E = 2e11 Pa, L = 2.0 m => uz = 1e-3 m
    exact_uz = 1.0e-3

    # 1. SOL 101
    r101 = m.solve("static")
    assert abs(r101.max_disp - exact_uz) / exact_uz < 1e-10

    # 2. Whitebox model.assemble()
    K, f, rec = m.assemble()
    r_wb = rec(rl.F.solve(K, f, solver="auto"))
    assert abs(r_wb.max_disp - exact_uz) / exact_uz < 1e-10

    # 3. SOL 106 nonlinear
    r106 = m.solve("nonlinear", load_targets=[0.5, 1.0])
    assert abs(r106.max_disp - exact_uz) / exact_uz < 1e-9

    # 4. SOL 400 nonlinear dynamics with *TIE
    r400 = m.solve("dynamic", dt=5e-4, num_steps=4, nlgeom=False)
    assert np.isfinite(r400.max_disp) and r400.max_disp > 0.0
    # Interface continuity: node 5 (idx 4) and node 9 (idx 8) share z=1.0 interface
    u = r400.u
    assert abs(u[4 * 3 + 2] - u[8 * 3 + 2]) < 1e-12


def test_p0_4_explicit_springback_fails_closed_on_nonzero_bc(tmp_path: Path) -> None:
    """P0-4: L4 advanced solvers must fail closed on unsupported non-zero BCs, never silently drop."""
    inp_path = tmp_path / "nonzero_bc.inp"
    inp_path.write_text(
        """\
*NODE
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
5, 0, 0, 1
6, 1, 0, 1
7, 1, 1, 1
8, 0, 1, 1
*ELEMENT, TYPE=C3D8, ELSET=ALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*MATERIAL, NAME=M
*ELASTIC
2.0e11, 0.3
*DENSITY
7850.0
*SOLID SECTION, ELSET=ALL, MATERIAL=M
*BOUNDARY
1, 1, 3, 0.0
2, 1, 3, 0.0
3, 1, 3, 0.0
4, 1, 3, 0.0
5, 3, 3, 0.01
*STEP
*STATIC
*CLOAD
8, 3, 100.0
*END STEP
""",
        encoding="utf-8",
    )
    m = rl.load(inp_path)
    with pytest.raises(Exception, match="non-zero|CAPABILITY_MISMATCH|prescribed"):
        m.solve("explicit_springback", num_explicit_steps=10)


def test_sol_common_and_trace_are_strictly_sol_agnostic():
    """Shared workflow runtime (`_sol_common.py`, `trace.py`) must never reference any specific SOL sequence."""
    import re

    pkg_dir = Path(__file__).resolve().parents[1] / "python" / "rustulation"
    pattern = re.compile(r"sol_?1(0[135689]|1[12])", re.IGNORECASE)
    for filename in ("_sol_common.py", "trace.py"):
        text = (pkg_dir / filename).read_text(encoding="utf-8")
        matches = pattern.findall(text)
        assert not matches, f"{filename} leaked SOL-specific symbol(s): {matches}"


def test_stale_algebraic_handle_reuse_raises():
    """Reusing an AlgebraicHandle after an in-place pass overwrote its slot must fail loudly."""
    from rustulation._sol_common import WorkflowFlow
    from rustulation.trace import ExecutionTier, trace_workflow

    with trace_workflow("stale_handle_guard", tier=ExecutionTier.TRACEABLE) as wf:
        flow = WorkflowFlow(wf.external_session(), slot_prefix="custom")

        def bad_branching_subcase(subcase):
            physical = subcase.assemble_stiffness(include_loads=True)
            sys_rotated = physical.rotate_local_frame(enabled=True)
            _sys_elim = sys_rotated.apply_constraints("elimination")
            # Reusing `sys_rotated` after `_sys_elim` mutated the underlying slot in-place must raise!
            return sys_rotated.apply_constraints("penalty")

        with pytest.raises(RuntimeError, match="过期句柄|version"):
            flow.run_subcases(bad_branching_subcase, sol_type="custom", value_kind="custom_result")

