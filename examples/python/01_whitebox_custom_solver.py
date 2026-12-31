"""EX-PY-01: White-box linear static solver in 15 lines (PyTorch-style matrix/vector math).

Demonstrates:
- Unified `rl.load(...)` on a real standalone `.inp` input deck
- Unpacking `K, f, rec = model.assemble()` with native `@` / `+` / `*` sparse algebra
- Adaptive `rl.F.solve(K, f)` + machine-precision residual verification `f - K @ u`
- One-line binary NASTRAN `.op2` & 3D WebGL `.json` export
"""

from pathlib import Path
import numpy as np
import rustulation as rl

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "demos" / "out"
OUT.mkdir(parents=True, exist_ok=True)

model = rl.load(ROOT / "examples/cases/01_cantilever_solid_static.inp")
K, f, rec = model.assemble()

# True PyTorch/NumPy sparse algebra on Rust CSC matrices & zero-copy FieldBuffers
u = rl.F.solve(K, f, solver="auto")
rel_res = float(np.linalg.norm(f - K @ u) / np.linalg.norm(f))
assert rel_res < 1e-10, f"Residual too large: {rel_res}"

# Scale & combine sparse matrices directly (e.g. regularized tangent K_reg = 1.0 * K + 0.0 * K)
K_scaled = 2.0 * K - K
assert float(np.linalg.norm(K_scaled @ u - K @ u)) < 1e-10

res = rec(u)
res_std = model.solve()
res_std.save(OUT / "ex_py_01_cantilever.op2")
res_std.save(OUT / "ex_py_01_cantilever_webgl.json", disp_scale=50.0)
print(f"[EX-PY-01] max|u|={res.max_disp*1e3:.3f} mm, max_vm={res.max_stress*1e-6:.2f} MPa, rel_res={rel_res:.2e}")
