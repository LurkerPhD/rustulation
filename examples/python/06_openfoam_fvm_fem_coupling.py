"""EX-PY-06: OpenFOAM FVM -> Zero-IPC Cross-Mesh Transfer -> FEM & Geometric Selection.

Demonstrates:
- Loading a genuine OpenFOAM case directory (`examples/cases/07_openfoam_cavity`) via `rl.load(...)`
- Solving incompressible Navier-Stokes (`SIMPLE`) in FVM and mapping pressure zero-IPC onto a
  3D FEM mesh via `rl.F.map_field(...)`
- Composable geometric region selection (`rl.geo.box(...) & ~rl.geo.sphere(...)`)
"""

from pathlib import Path
import numpy as np
import rustulation as rl

ROOT = Path(__file__).resolve().parents[2]

# 1. Load real OpenFOAM case directory & solve incompressible cavity flow in 2 lines!
of_case = rl.load(ROOT / "examples/cases/07_openfoam_cavity")
u_fluid, p_fluid, info = of_case.solve()
print(f"[EX-PY-06] OpenFOAM cavity solved: {of_case.mesh.num_cells} cells, u_max={float(np.max(np.abs(u_fluid))):.3f} m/s")

# 2. Zero-IPC cross-mesh field transfer (FVM cell centers -> FEM target points)
fem_model = rl.load(ROOT / "examples/cases/02_plate_shell_bending.bdf")
centers = of_case.mesh.cell_centers().as_numpy()
dst_pts = np.column_stack([np.linspace(0.1, 0.9, 10), np.linspace(0.1, 0.9, 10), np.full(10, 0.05)])
p_mapped = rl.F.map_field(centers, p_fluid, dst_pts, method="idw", k=4)
assert np.all(np.isfinite(p_mapped))

# 3. Composable geometric domain selection on FEM model
region = rl.geo.box([0.2, 0.2, -0.1], [0.8, 0.8, 0.1]) & ~rl.geo.sphere([0.5, 0.5, 0.0], 0.15)
selected_elems = fem_model.select_elements(region)
assert len(selected_elems) > 0
print(f"[EX-PY-06] Mapped {len(p_mapped)} fluid pressure samples & selected {len(selected_elems)} ring FEM elements.")
