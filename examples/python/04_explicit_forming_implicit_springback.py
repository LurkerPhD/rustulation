"""EX-PY-04: Two-stage Explicit Dynamic Forming → Lossless Implicit Plastic Springback.

Demonstrates:
- Loading a standalone J2 elastoplastic `.inp` deck (`examples/cases/06_j2_plastic_strip.inp`)
- Running Stage 1 Explicit Central-Difference Forming (0 matrix solves) + Stage 2 Implicit
  consistent-tangent springback unloading in a single `model.solve("explicit_springback")` call
"""

from pathlib import Path
import rustulation as rl

ROOT = Path(__file__).resolve().parents[2]
model = rl.load(ROOT / "examples/cases/06_j2_plastic_strip.inp")

res = model.solve(
    "explicit_springback",
    num_explicit_steps=1400,
    mass_scale=25.0,
    rayleigh_alpha=150.0,
    springback_steps=10,
)
d = res.raw
assert d["max_kappa"] > 1e-3
assert d["max_rebound"] > 1e-3
assert d["rel_residual"] < 1e-10
print(
    f"[EX-PY-04] Explicit->Implicit Springback: formed={d['max_disp_formed']*1e3:.2f} mm -> "
    f"rebound={d['max_rebound']*1e3:.2f} mm -> permanent={d['max_disp_permanent']*1e3:.2f} mm "
    f"(kappa={d['max_kappa']:.4f}, rel_res={d['rel_residual']:.2e})"
)
