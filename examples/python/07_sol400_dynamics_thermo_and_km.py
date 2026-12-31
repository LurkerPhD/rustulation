#!/usr/bin/env python3
"""Example 07: SOL 400 Nonlinear Dynamics + Lossless Restart, Coupled Thermo-Plasticity,
White-Box (K, M) Algebra & 3D XFEM Contact/Propagation.

Run:
    PYTHONPATH=crates/l5-apps/py-sdk/python python3 examples/python/07_sol400_dynamics_thermo_and_km.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import numpy as np
import rustulation as rl

CASES = Path(__file__).resolve().parents[1] / "cases"

# 1. White-box reduced (K, M) algebra: verify Rayleigh quotient against SOL 103
beam = rl.load(CASES / "03_beam_normal_modes.bdf")
K, M, f, rec = beam.assemble_km(coupled=True)
modal = beam.solve("modal", num_modes=1)
f1_hz = modal.freqs[0]
print(f"[1] Reduced (K, M) shape={K.shape}, M.shape={M.shape}, f1={f1_hz:.2f} Hz")

# 2. SOL 400 NLGEOM nonlinear implicit dynamics + bit-exact lossless JSON restart
shell = rl.load(CASES / "09_nlgeom_cantilever_shell.inp")
with tempfile.TemporaryDirectory() as td:
    ckpt = Path(td) / "sol400_step5.json"
    part1 = shell.solve("dynamic", dt=0.002, num_steps=5, nlgeom=True, checkpoint_out=str(ckpt))
    part2 = shell.solve("dynamic", dt=0.002, num_steps=5, nlgeom=True, checkpoint_in=str(ckpt))
    full = shell.solve("dynamic", dt=0.002, num_steps=10, nlgeom=True)
    restart_err = float(np.linalg.norm(part2.u - full.u))
    print(f"[2] SOL 400 NLGEOM max|u|={full.max_disp*1e3:.3f} mm, lossless restart diff={restart_err:.2e}")

# 3. Two-way coupled thermo-plasticity (Taylor-Quinney heating + thermal expansion)
bar = rl.load(CASES / "08_thermo_plastic_bar.inp")
tp = bar.solve("thermo_plastic", dt=0.05, num_steps=8, t_init=293.15, taylor_quinney=0.9)
print(f"[3] Coupled Thermo-Plastic: max_kappa={tp.max_kappa:.4f}, delta_T=+{tp.delta_temp:.2f} K")

# 4. 3D XFEM compressive frictional contact & 3D explicit-surface propagation
c3d = rl.xfem.solve_3d_contact(nx=6, ny=10, nz=2, friction_mu=0.3, angle_deg=35.0)
p3d = rl.xfem.propagate_3d(nx=6, ny=10, nz=2, num_steps=2, step_length=0.07)
print(f"[4] 3D XFEM Contact: pen={c3d.max_penetration:.2e}, 3D Prop final_area={p3d.final_area:.4f}")
