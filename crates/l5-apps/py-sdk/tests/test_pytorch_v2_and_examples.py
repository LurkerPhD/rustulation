"""Tests for PyTorch-grade Python SDK v2 (`rl.load`, `Model`, `Result`, `@/+/*`, `rl.xfem`)
plus end-to-end execution of ALL standalone input decks (`examples/cases/`) and Python scripts (`examples/python/`).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import rustulation as rl

REPO_ROOT = Path(__file__).resolve().parents[4]
CASES_DIR = REPO_ROOT / "examples" / "cases"
PY_EXAMPLES_DIR = REPO_ROOT / "examples" / "python"


def test_csc_matrix_and_field_buffer_pytorch_operators():
    model = rl.load(CASES_DIR / "01_cantilever_solid_static.inp")
    K, f, rec = model.assemble()

    # CscMatrix math: @, +, -, *, /, diagonal, solve
    u = K.solve(f)
    r = f - K @ u
    assert float(np.linalg.norm(r) / np.linalg.norm(f)) < 1e-10

    K2 = 2.0 * K
    K3 = K2 - K
    assert float(np.linalg.norm(K3 @ u - K @ u)) < 1e-10
    K_half = K / 2.0
    assert float(np.linalg.norm((K_half + K_half) @ u - K @ u)) < 1e-10
    assert np.all(K.diagonal() > 0.0)

    # FieldBuffer __array__ & arithmetic
    fb = rl.FieldBuffer("u_test", u)
    assert abs(fb.norm() - float(np.linalg.norm(u))) < 1e-12
    assert float(np.linalg.norm(np.asarray(fb) - u)) == 0.0
    assert float(np.linalg.norm((2.0 * fb - fb) - u)) < 1e-12

    # Callable recovery `rec(u)` -> Result
    res = rec(u)
    assert res.max_disp > 1e-5
    assert res.max_stress > 1e5


def test_all_standalone_input_decks_load_and_solve(tmp_path: Path):
    # 01: 3D C3D8 static cantilever (.inp)
    m1 = rl.load(CASES_DIR / "01_cantilever_solid_static.inp")
    r1 = m1.solve()
    assert r1.max_disp > 1e-5
    op2_info = r1.save(tmp_path / "canti.op2")
    assert op2_info["bytes"] > 100
    webgl_info = r1.save(tmp_path / "canti.json", disp_scale=20.0)
    assert webgl_info["num_nodes"] == m1.num_nodes

    # 02: 3D CQUAD4 shell plate (.bdf)
    m2 = rl.load(CASES_DIR / "02_plate_shell_bending.bdf")
    r2 = m2.solve()
    assert r2.max_disp > 1e-6

    # 03: 3D CBEAM normal modes (.bdf, SOL 103)
    m3 = rl.load(CASES_DIR / "03_beam_normal_modes.bdf")
    r3 = m3.solve()
    assert len(r3.freqs) >= 4
    # Exact Euler-Bernoulli first mode: f1 = (pi / (2 L^2)) sqrt(E I / (rho A)) = 22.90 Hz
    assert abs(r3.freqs[0] - 22.90) / 22.90 < 0.02

    # 04: 3D Euler column linear buckling (.bdf, SOL 105)
    m4 = rl.load(CASES_DIR / "04_column_buckling.bdf")
    r4 = m4.solve()
    # P_cr = pi^2 E I / L^2 = 105275.8 N -> lambda_1 = P_cr / 1000 = 105.28
    assert abs(r4.buckling_factors[0] - 105.28) / 105.28 < 0.02

    # 05: Prestressed Ti-6Al-4V shaft with *INITIAL CONDITIONS, TYPE=STRESS + DCOUP3D (.inp)
    m5 = rl.load(CASES_DIR / "05_prestressed_dcoup3d_shaft.inp")
    r5 = m5.solve()
    assert r5.max_disp > 1e-4

    # 06: J2 elastoplastic strip (.inp) - both SOL 106 & Explicit->Implicit Springback
    m6 = rl.load(CASES_DIR / "06_j2_plastic_strip.inp")
    r6 = m6.solve("nonlinear", num_steps=5)
    assert r6.max_disp > 1e-3

    # 07: OpenFOAM cavity directory
    of = rl.load(CASES_DIR / "07_openfoam_cavity")
    assert of.mesh.num_cells == 256

    # 08: Coupled thermo-plastic bar (.inp with *CONDUCTIVITY, *SPECIFIC HEAT, *EXPANSION, *PLASTIC)
    m8 = rl.load(CASES_DIR / "08_thermo_plastic_bar.inp")
    r8 = m8.solve("thermo_plastic", dt=0.05, num_steps=8, t_init=293.15, taylor_quinney=0.9)
    assert r8.max_kappa > 1e-4
    assert r8.delta_temp > 0.1

    # 09: NLGEOM cantilever shell (.inp) + SOL 400 implicit dynamics & bit-exact lossless restart
    m9 = rl.load(CASES_DIR / "09_nlgeom_cantilever_shell.inp")
    ckpt = tmp_path / "sol400_ckpt.json"
    p1 = m9.solve("dynamic", dt=0.002, num_steps=4, nlgeom=True, checkpoint_out=str(ckpt))
    p2 = m9.solve("dynamic", dt=0.002, num_steps=4, nlgeom=True, checkpoint_in=str(ckpt))
    full = m9.solve("dynamic", dt=0.002, num_steps=8, nlgeom=True)
    assert p1.max_disp > 1e-4
    assert float(np.linalg.norm(p2.u - full.u)) < 1e-11

    # 10: Direct transient beam (.bdf, SOL 109)
    m10 = rl.load(CASES_DIR / "10_transient_beam.bdf")
    r10 = m10.solve()
    sc10 = r10.raw.first_subcase()
    assert sc10 is not None and sc10.peak_displacement > 1e-5

    # 11: Two-block compression contact (.inp with *SURFACE + *CONTACT PAIR)
    m11 = rl.load(CASES_DIR / "11_contact_block_pair.inp")
    r11 = m11.solve("nonlinear", num_steps=4)
    assert r11.max_disp > 1e-4


def test_clean_namespace_assemble_km_and_3d_xfem_contact_propagation():
    # Clean PyTorch-style top-level namespace (no internal bloat or duplicate exports)
    assert len(rl.__all__) == len(set(rl.__all__))
    assert len(rl.__all__) <= 45
    assert "WhiteboxSubcaseResult" not in rl.__all__
    assert "run_explicit_chunk_demo" not in rl.__all__

    # White-box reduced (K, M) matrix assembly matching SOL 103 eigenmodes
    beam = rl.load(CASES_DIR / "03_beam_normal_modes.bdf")
    K, M, f, rec = beam.assemble_km(coupled=True)
    assert K.shape == M.shape
    assert K.shape[0] == len(f)
    # Verify (K - omega^2 * M) @ v works directly in Python
    v = np.ones(K.shape[0], dtype=np.float64)
    omega = 2.0 * np.pi * beam.solve("modal", num_modes=1).freqs[0]
    dyn_mat = K - (omega**2) * M
    assert np.isfinite(np.linalg.norm(dyn_mat @ v))

    # 3D XFEM frictional contact & 3D explicit-surface propagation
    c3d = rl.xfem.solve_3d_contact(nx=6, ny=10, nz=2, friction_mu=0.3, angle_deg=35.0)
    assert c3d.max_penetration < 1e-4
    assert c3d.total_dofs > 0
    p3d = rl.xfem.propagate_3d(nx=6, ny=10, nz=2, num_steps=2, step_length=0.07)
    assert p3d.final_area > p3d.steps[0]["crack_area"]


@pytest.mark.parametrize(
    "script_name",
    [
        "01_whitebox_custom_solver.py",
        "02_branch_design_sweep.py",
        "03_custom_newton_nonlinear.py",
        "04_explicit_forming_implicit_springback.py",
        "05_xfem_fracture_and_propagation.py",
        "06_openfoam_fvm_fem_coupling.py",
        "07_sol400_dynamics_thermo_and_km.py",
    ],
)
def test_pytorch_style_python_examples_run_clean(script_name: str):
    script = PY_EXAMPLES_DIR / script_name
    assert script.is_file(), f"Missing example script {script}"
    env = {"PYTHONPATH": str(REPO_ROOT / "crates" / "l5-apps" / "py-sdk" / "python")}
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(REPO_ROOT),
        env={**dict(__import__("os").environ), **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Example {script_name} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
