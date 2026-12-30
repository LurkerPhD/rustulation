# L3 Pointwise & Batch Physics (`crates/l3-physics/`)

## Scope
Mesh-free, element-free constitutive laws and continuum mechanics shared across FEM, MPM, and FVM:
- `continuum`: symmetric 3D `Stress` / `EngineeringStrain` Voigt conventions, 3x3 eigendecomposition & analytical invariant derivatives, `MaterialId`, `MaterialSpec`, `ConstitutiveModel` SoA batch trait, and `interface` (mesh-free Signorini / Coulomb / Simo–Laursen Uzawa / Bilinear CZM pointwise interface laws shared by FEM, XFEM, and MPM).
- `plugin-materials`: `Elastic`, `Anisotropic`, `J2Plastic`, `DruckerPrager`, `NeoHookean`, `CAbiConstitutiveAdapter`, dynamic `.so` loader.

## Hard Rules (Mechanically Enforced)
1. Allowed workspace dependencies: **`l1-foundation`, `l2-math`, and `l3-physics` ONLY**.
2. **FORBIDDEN**: any dependency on `l4-methods` (`fem-ir`, `plugin-fem`, `plugin-fvm`, `plugin-mpm`, `control`) or `l5-apps`.
3. Every constitutive model operates strictly on pointwise/batch strain/stress/state arrays — zero mesh, element topology, or DOF concepts.

## Layer Hard Gate
- Run before any commit touching L3: `python3 crates/l3-physics/gate.py`
