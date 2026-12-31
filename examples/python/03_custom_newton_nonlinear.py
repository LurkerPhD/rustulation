"""EX-PY-03: Custom Python Newton-Raphson & Riks loop over a real `.inp` elastoplastic deck.

Demonstrates:
- Loading a standalone J2 elastoplastic `.inp` file (`examples/cases/06_j2_plastic_strip.inp`)
- Writing a custom 10-line Full Newton-Raphson loop in Python using `prob.eval(u, lam)` & `K.solve(r)`
- Zero `StateBag` strings, zero boilerplate
"""

from pathlib import Path
import numpy as np
import rustulation as rl

ROOT = Path(__file__).resolve().parents[2]
model = rl.load(ROOT / "examples/cases/06_j2_plastic_strip.inp")
prob = model.nonlinear()

for lam in [0.25, 0.50, 0.75, 1.0]:
    u = prob.u
    for it in range(1, 20):
        trial = prob.eval(u, lam, need_tangent=True)
        if trial.rel_residual < 1e-9 or trial.residual_norm < 1e-11:
            info = prob.commit(trial)
            print(f"  lam={lam:.2f} converged in {it} iters: max|u|={prob.max_displacement*1e3:.3f} mm, kappa={prob.max_kappa:.5f}")
            break
        du = trial.tangent().solve(trial.residual())
        u = u + du
    else:
        raise RuntimeError(f"Newton failed at lam={lam}")

assert prob.max_kappa > 0.0, "Expected plastic yielding at full load"
print(f"[EX-PY-03] Custom Python Newton complete: max|u|={prob.max_displacement*1e3:.3f} mm, kappa_max={prob.max_kappa:.5f}")
