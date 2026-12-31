"""EX-PY-02: Zero-copy transactional design-branch parameter sweep (`with model.branch(...)`).

Demonstrates:
- Loading a real NASTRAN `.bdf` shell deck via `rl.load(...)`
- PyTorch `with torch.no_grad():`-style `with model.branch(name) as m:` zero-copy branching
- Automatic rollback on context exit so baseline state stays untouched
"""

from pathlib import Path
import rustulation as rl

ROOT = Path(__file__).resolve().parents[2]
model = rl.load(ROOT / "examples/cases/02_plate_shell_bending.bdf")

base = model.solve()
print(f"[EX-PY-02] Baseline (E=200 GPa): max|w| = {base.max_disp*1e3:.4f} mm")

for name, e_gpa in [("Aluminum_70GPa", 70.0), ("Titanium_114GPa", 114.0), ("CFRP_300GPa", 300.0)]:
    e_val = e_gpa * 1e9
    with model.branch(name) as m:
        m.set_material(1, E=e_val, G=e_val / (2.0 * 1.3))
        r = m.solve()
        ratio = r.max_disp / base.max_disp
        expected = 200.0 / e_gpa
        assert abs(ratio - expected) / expected < 1e-6
        print(f"  Branch {name:16s}: max|w| = {r.max_disp*1e3:.4f} mm (ratio={ratio:.4f}, exact={expected:.4f})")

# Baseline model is automatically rolled back and unmutated
after = model.solve()
assert abs(after.max_disp - base.max_disp) < 1e-12
print("[EX-PY-02] Verified exact automatic rollback to baseline.")
