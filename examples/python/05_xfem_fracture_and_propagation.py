"""EX-PY-05: 2D & 3D XFEM fracture SIFs and zero-remeshing crack propagation (`rl.xfem`).

Demonstrates:
- 2D SENT M-integral stress intensity factor `K_I` vs Tada closed-form solution
- 2D zero-remeshing multi-step inclined crack propagation (Erdogan-Sih criterion)
- 3D Hex8 non-conforming through-crack `K_I(z)` extraction
"""

import rustulation as rl

# 1. 2D Single-Edge Notched Tension (SENT) vs Tada analytical reference
r2 = rl.xfem.solve_2d(width=1.0, height=2.0, nx=20, ny=40, crack_length=0.35, sigma=1e6)
assert r2.rel_err_pct is not None and r2.rel_err_pct < 3.0
print(f"[EX-PY-05] 2D XFEM SENT: K_I={r2.ki/1e6:.4f} vs Tada {r2.ki_tada_ref/1e6:.4f} MPa√m (err={r2.rel_err_pct:.2f}%)")

# 2. 2D multi-step inclined crack growth on a fixed background mesh (0 remeshing)
prop = rl.xfem.propagate_2d(mouth=(0.0, 1.0), tip=(0.30, 1.06), num_steps=3, step_length=0.07)
assert len(prop.steps) == 4 and prop.final_length > 0.45
print(f"[EX-PY-05] 2D Propagation: {len(prop.steps)} states, final crack length={prop.final_length:.3f} m")

# 3. 3D Hex8 non-conforming through-crack
r3 = rl.xfem.solve_3d(lx=1.0, ly=2.0, lz=0.4, nx=10, ny=16, nz=4, crack_length=0.35, sigma=1e6)
assert r3.rel_err_pct < 5.0
print(f"[EX-PY-05] 3D XFEM Block: K_I_avg={r3.ki_avg/1e6:.4f} MPa√m (err={r3.rel_err_pct:.2f}%)")
