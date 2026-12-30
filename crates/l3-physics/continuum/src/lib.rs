//! Continuum mechanics protocol: tension-positive symmetric tensors, robust 3x3
//! eigendecomposition, stress invariants and analytical derivatives, and SoA
//! bucketed constitutive model traits.
//!
//! ## Sign & Voigt Convention (framework-wide)
//! - Stress and strain follow continuum mechanics tension-positive convention
//!   (tension > 0, compression < 0). Pore water pressure is compression-positive.
//! - Symmetric 3D tensors use 6-component Voigt order `[xx, yy, zz, xy, yz, zx]`.
//! - `Stress([f64; 6])` stores `[σ_xx, σ_yy, σ_zz, τ_xy, τ_yz, τ_zx]`.
//! - `EngineeringStrain([f64; 6])` stores `[ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_zx]`
//!   where `γ_ij = 2 * ε_ij` for `i != j`.
//! - Scalar invariant derivatives `∂f/∂σ` are returned in work-conjugate Voigt
//!   coordinates `[∂f/∂σ_xx, ∂f/∂σ_yy, ∂f/∂σ_zz, ∂f/∂τ_xy, ∂f/∂τ_yz, ∂f/∂τ_zx]`
//!   so `df = Σ (∂f/∂σ)_k dσ_k`.

use std::collections::BTreeMap;

use kernel::telemetry::KernelResult;
use serde::{Deserialize, Serialize};

use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_CONTINUUM};

pub mod interface;
pub use interface::{
    eval_signorini_coulomb_3d, eval_signorini_tresca_2d, eval_signorini_tresca_3d,
    uzawa_normal_pressure_update, uzawa_update_coulomb_2d, uzawa_update_coulomb_3d,
    BilinearCohesiveLaw, CohesiveEvalOutput, ContactRegime, FrozenTresca2DOutput,
    FrozenTresca3DOutput, SignoriniCoulombInput, SignoriniCoulombOutput,
};

/// Stable identifier for a constitutive material definition (shared by FEM, MPM, FVM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct MaterialId(pub u32);

/// Declarative pointwise/batch constitutive material definition (mesh-agnostic L3 physics).
///
/// Thermal expansion coefficients and reference temperature are stored in `params` using
/// canonical keys:
/// - Isotropic (`MAT1`): `"alpha"`, `"tref"`
/// - 2D Orthotropic (`MAT8`): `"a1"`, `"a2"`, `"tref"`
/// - 2D General Anisotropic (`MAT2`): `"a1"`, `"a2"`, `"a3"`, `"tref"`
/// - 3D General Anisotropic (`MAT9`): `"a1"`..`"a6"`, `"tref"`
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialSpec {
    pub id: MaterialId,
    pub name: String,
    pub model_plugin_id: String,
    pub params: BTreeMap<String, f64>,
    pub aliases: Vec<String>,
}

impl MaterialSpec {
    /// Returns the material reference temperature `TREF` (default `0.0`).
    pub fn tref(&self) -> f64 {
        self.params.get("tref").copied().unwrap_or(0.0)
    }

    /// Returns the material mass density `rho` (default `0.0`).
    pub fn density(&self) -> f64 {
        self.params.get("rho").copied().unwrap_or(0.0)
    }

    /// Returns the 3D Voigt thermal expansion vector `[α_11, α_22, α_33, α_12, α_23, α_31]`
    /// in engineering shear strain convention (in material local coordinates).
    pub fn thermal_expansion_voigt(&self) -> [f64; 6] {
        let has_aniso = self.params.contains_key("a1")
            || self.params.contains_key("a2")
            || self.params.contains_key("a3")
            || self.params.contains_key("a4")
            || self.params.contains_key("a5")
            || self.params.contains_key("a6");
        if has_aniso {
            if self.model_plugin_id == "mat.anisotropic3d" {
                [
                    self.params.get("a1").copied().unwrap_or(0.0),
                    self.params.get("a2").copied().unwrap_or(0.0),
                    self.params.get("a3").copied().unwrap_or(0.0),
                    self.params.get("a4").copied().unwrap_or(0.0),
                    self.params.get("a5").copied().unwrap_or(0.0),
                    self.params.get("a6").copied().unwrap_or(0.0),
                ]
            } else {
                [
                    self.params.get("a1").copied().unwrap_or(0.0),
                    self.params.get("a2").copied().unwrap_or(0.0),
                    0.0,
                    self.params.get("a3").copied().unwrap_or(0.0),
                    0.0,
                    0.0,
                ]
            }
        } else {
            let a = self.params.get("alpha").copied().unwrap_or(0.0);
            [a, a, a, 0.0, 0.0, 0.0]
        }
    }

    /// Returns the 2D in-plane thermal expansion vector `[α_11, α_22, α_12]` in material coordinates.
    pub fn thermal_expansion_2d(&self) -> [f64; 3] {
        let has_2d = self.params.contains_key("a1")
            || self.params.contains_key("a2")
            || self.params.contains_key("a3");
        if has_2d {
            if self.model_plugin_id == "mat.anisotropic3d" {
                [
                    self.params.get("a1").copied().unwrap_or(0.0),
                    self.params.get("a2").copied().unwrap_or(0.0),
                    self.params.get("a4").copied().unwrap_or(0.0),
                ]
            } else {
                [
                    self.params.get("a1").copied().unwrap_or(0.0),
                    self.params.get("a2").copied().unwrap_or(0.0),
                    self.params.get("a3").copied().unwrap_or(0.0),
                ]
            }
        } else {
            let a = self.params.get("alpha").copied().unwrap_or(0.0);
            [a, a, 0.0]
        }
    }

    /// Returns the axial thermal expansion coefficient for 1D rods/beams.
    pub fn thermal_expansion_axial(&self) -> f64 {
        self.params
            .get("alpha")
            .or_else(|| self.params.get("a1"))
            .copied()
            .unwrap_or(0.0)
    }

    /// Sets isotropic thermal expansion coefficient `alpha` and reference temperature `tref`.
    pub fn with_thermal_isotropic(mut self, alpha: f64, tref: f64) -> Self {
        self.params.insert("alpha".to_string(), alpha);
        self.params.insert("tref".to_string(), tref);
        self
    }

    /// Sets 2D orthotropic thermal expansion `[a1, a2]` and reference temperature `tref`.
    pub fn with_thermal_orthotropic_2d(mut self, a1: f64, a2: f64, tref: f64) -> Self {
        self.params.insert("a1".to_string(), a1);
        self.params.insert("a2".to_string(), a2);
        self.params.insert("tref".to_string(), tref);
        self
    }

    /// Sets 2D general anisotropic thermal expansion `[a1, a2, a3]` and reference temperature `tref`.
    pub fn with_thermal_anisotropic_2d(mut self, a1: f64, a2: f64, a3: f64, tref: f64) -> Self {
        self.params.insert("a1".to_string(), a1);
        self.params.insert("a2".to_string(), a2);
        self.params.insert("a3".to_string(), a3);
        self.params.insert("tref".to_string(), tref);
        self
    }

    /// Sets 3D general anisotropic thermal expansion `[a1..a6]` and reference temperature `tref`.
    pub fn with_thermal_anisotropic_3d(mut self, a: [f64; 6], tref: f64) -> Self {
        for (i, &val) in a.iter().enumerate() {
            self.params.insert(format!("a{}", i + 1), val);
        }
        self.params.insert("tref".to_string(), tref);
        self
    }
}

/// Symmetric 3D Cauchy stress tensor in Voigt order `[xx, yy, zz, xy, yz, zx]` (tension-positive).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Stress(pub [f64; 6]);

/// Symmetric 3D engineering strain tensor in Voigt order `[xx, yy, zz, γ_xy, γ_yz, γ_zx]`
/// where `γ_ij = 2 * ε_ij` (tension-positive).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct EngineeringStrain(pub [f64; 6]);

/// Result of a 3x3 symmetric eigendecomposition `A = V * diag(values) * V^T`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EigenDecomposition3 {
    /// Principal values sorted descending: `values[0] >= values[1] >= values[2]`.
    pub values: [f64; 3],
    /// Orthonormal right-handed eigenvectors stored as columns `vectors[row][col]` (`det(V) = +1`).
    pub vectors: [[f64; 3]; 3],
}

impl EigenDecomposition3 {
    /// Returns the `k`-th unit eigenvector (`k in 0..3`).
    pub fn eigenvector(&self, k: usize) -> [f64; 3] {
        [self.vectors[0][k], self.vectors[1][k], self.vectors[2][k]]
    }

    /// Work-conjugate Voigt eigenprojection `n_k ⊗ n_k` = `[nx^2, ny^2, nz^2, 2 nx ny, 2 ny nz, 2 nz nx]`.
    ///
    /// For a simple (distinct) eigenvalue `λ_k`, this equals `∂λ_k / ∂σ` in Voigt coordinates.
    pub fn eigenprojection_voigt(&self, k: usize) -> [f64; 6] {
        let n = self.eigenvector(k);
        [
            n[0] * n[0],
            n[1] * n[1],
            n[2] * n[2],
            2.0 * n[0] * n[1],
            2.0 * n[1] * n[2],
            2.0 * n[2] * n[0],
        ]
    }

    /// Reconstructs the 3x3 symmetric matrix `V * diag(values) * V^T`.
    pub fn reconstruct(&self) -> [[f64; 3]; 3] {
        let mut out = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += self.vectors[i][k] * self.values[k] * self.vectors[j][k];
                }
                out[i][j] = sum;
            }
        }
        out
    }
}

/// Robust, NaN-safe 3x3 symmetric eigendecomposition using scaled cyclic Jacobi rotations.
///
/// Converges to full `f64` precision for distinct, nearly repeated, and exactly repeated
/// eigenvalues without singular cross-product branches.
pub fn symmetric_eigen_3x3(sym: [f64; 6]) -> KernelResult<EigenDecomposition3> {
    if sym.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_CONTINUUM,
            DomainErrorCode::NonFiniteValue,
            "Non-finite component passed to symmetric_eigen_3x3",
        ));
    }

    let scale = sym.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(EigenDecomposition3 {
            values: [0.0, 0.0, 0.0],
            vectors: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        });
    }

    let inv_scale = 1.0 / scale;
    let mut a = [
        [sym[0] * inv_scale, sym[3] * inv_scale, sym[5] * inv_scale],
        [sym[3] * inv_scale, sym[1] * inv_scale, sym[4] * inv_scale],
        [sym[5] * inv_scale, sym[4] * inv_scale, sym[2] * inv_scale],
    ];
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    for _sweep in 0..50 {
        let off = a[0][1].abs().max(a[0][2].abs()).max(a[1][2].abs());
        if off <= 1e-16 {
            break;
        }
        for &(p, q) in &PAIRS {
            let apq = a[p][q];
            if apq.abs() <= 1e-30 {
                continue;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            // Update matrix A <- J^T A J
            let r = 3 - p - q;
            let apr = a[p][r];
            let aqr = a[q][r];
            a[p][r] = c * apr - s * aqr;
            a[r][p] = a[p][r];
            a[q][r] = s * apr + c * aqr;
            a[r][q] = a[q][r];

            a[p][p] = app - t * apq;
            a[q][q] = aqq + t * apq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;

            // Accumulate eigenvectors V <- V J
            for row in &mut v {
                let vp = row[p];
                let vq = row[q];
                row[p] = c * vp - s * vq;
                row[q] = s * vp + c * vq;
            }
        }
    }

    let mut vals = [a[0][0] * scale, a[1][1] * scale, a[2][2] * scale];
    let mut order = [0usize, 1, 2];
    if vals[order[0]] < vals[order[1]] {
        order.swap(0, 1);
    }
    if vals[order[1]] < vals[order[2]] {
        order.swap(1, 2);
    }
    if vals[order[0]] < vals[order[1]] {
        order.swap(0, 1);
    }

    let sorted_vals = [vals[order[0]], vals[order[1]], vals[order[2]]];
    let mut sorted_vecs = [[0.0; 3]; 3];
    for col in 0..3 {
        let src = order[col];
        for row in 0..3 {
            sorted_vecs[row][col] = v[row][src];
        }
    }

    // Ensure right-handed basis (det(V) = +1).
    let det = sorted_vecs[0][0]
        * (sorted_vecs[1][1] * sorted_vecs[2][2] - sorted_vecs[1][2] * sorted_vecs[2][1])
        - sorted_vecs[0][1]
            * (sorted_vecs[1][0] * sorted_vecs[2][2] - sorted_vecs[1][2] * sorted_vecs[2][0])
        + sorted_vecs[0][2]
            * (sorted_vecs[1][0] * sorted_vecs[2][1] - sorted_vecs[1][1] * sorted_vecs[2][0]);
    if det < 0.0 {
        for row in &mut sorted_vecs {
            row[2] = -row[2];
        }
    }

    vals = sorted_vals;
    Ok(EigenDecomposition3 {
        values: vals,
        vectors: sorted_vecs,
    })
}

impl Stress {
    pub const ZERO: Self = Self([0.0; 6]);

    pub fn from_components(xx: f64, yy: f64, zz: f64, xy: f64, yz: f64, zx: f64) -> Self {
        Self([xx, yy, zz, xy, yz, zx])
    }

    pub fn to_matrix(&self) -> [[f64; 3]; 3] {
        let s = self.0;
        [
            [s[0], s[3], s[5]],
            [s[3], s[1], s[4]],
            [s[5], s[4], s[2]],
        ]
    }

    /// Work-conjugate double contraction `σ : ε = Σ σ_k ε^eng_k`.
    pub fn contract_engineering_strain(&self, strain: &EngineeringStrain) -> f64 {
        self.0
            .iter()
            .zip(strain.0.iter())
            .map(|(a, b)| a * b)
            .sum()
    }

    /// First stress invariant `I1 = tr(σ) = σ_xx + σ_yy + σ_zz`.
    pub fn i1(&self) -> f64 {
        self.0[0] + self.0[1] + self.0[2]
    }

    /// Second stress invariant `I2 = σ_xx σ_yy + σ_yy σ_zz + σ_zz σ_xx - τ_xy^2 - τ_yz^2 - τ_zx^2`.
    pub fn i2(&self) -> f64 {
        let [sxx, syy, szz, sxy, syz, szx] = self.0;
        sxx * syy + syy * szz + szz * sxx - sxy * sxy - syz * syz - szx * szx
    }

    /// Third stress invariant `I3 = det(σ)`.
    pub fn i3(&self) -> f64 {
        let [sxx, syy, szz, sxy, syz, szx] = self.0;
        sxx * syy * szz + 2.0 * sxy * syz * szx
            - sxx * syz * syz
            - syy * szx * szx
            - szz * sxy * sxy
    }

    /// Tension-positive mean stress `p = I1 / 3`.
    pub fn p(&self) -> f64 {
        self.i1() / 3.0
    }

    /// Deviatoric stress tensor `s = σ - p I`.
    pub fn deviatoric(&self) -> Stress {
        let p = self.p();
        Stress([
            self.0[0] - p,
            self.0[1] - p,
            self.0[2] - p,
            self.0[3],
            self.0[4],
            self.0[5],
        ])
    }

    /// Second deviatoric invariant `J2 = 1/2 (s : s) >= 0`.
    pub fn j2(&self) -> f64 {
        let [sxx, syy, szz, sxy, syz, szx] = self.deviatoric().0;
        let val = 0.5 * (sxx * sxx + syy * syy + szz * szz) + sxy * sxy + syz * syz + szx * szx;
        val.max(0.0)
    }

    /// Third deviatoric invariant `J3 = det(s)`.
    pub fn j3(&self) -> f64 {
        self.deviatoric().i3()
    }

    /// Von Mises equivalent stress `q = sqrt(3 * J2) >= 0`.
    pub fn q(&self) -> f64 {
        (3.0 * self.j2()).sqrt()
    }

    /// Clamped `cos(3θ) = (3*sqrt(3)/2) * J3 / J2^(3/2) ∈ [-1, 1]`.
    /// Returns `0.0` when `J2 == 0` (hydrostatic state) to remain NaN-safe.
    pub fn cos_3lode(&self) -> f64 {
        let j2 = self.j2();
        if j2 <= 0.0 {
            return 0.0;
        }
        let denom = j2 * j2.sqrt();
        if denom == 0.0 {
            return 0.0;
        }
        let raw = (1.5 * 3.0_f64.sqrt()) * self.j3() / denom;
        raw.clamp(-1.0, 1.0)
    }

    /// Lode angle `θ = (1/3) * acos(clamp(cos(3θ), -1, 1)) ∈ [0, π/3]`.
    pub fn lode_angle(&self) -> f64 {
        self.cos_3lode().acos() / 3.0
    }

    /// Analytical derivative `∂I1/∂σ` in work-conjugate Voigt form.
    pub fn di1_dstress(&self) -> [f64; 6] {
        [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
    }

    /// Analytical derivative `∂p/∂σ` in work-conjugate Voigt form.
    pub fn dp_dstress(&self) -> [f64; 6] {
        let third = 1.0 / 3.0;
        [third, third, third, 0.0, 0.0, 0.0]
    }

    /// Analytical derivative `∂I2/∂σ` in work-conjugate Voigt form.
    pub fn di2_dstress(&self) -> [f64; 6] {
        let [sxx, syy, szz, sxy, syz, szx] = self.0;
        [
            syy + szz,
            szz + sxx,
            sxx + syy,
            -2.0 * sxy,
            -2.0 * syz,
            -2.0 * szx,
        ]
    }

    /// Analytical derivative `∂I3/∂σ = cof(σ)` in work-conjugate Voigt form.
    pub fn di3_dstress(&self) -> [f64; 6] {
        let [sxx, syy, szz, sxy, syz, szx] = self.0;
        [
            syy * szz - syz * syz,
            szz * sxx - szx * szx,
            sxx * syy - sxy * sxy,
            2.0 * (syz * szx - szz * sxy),
            2.0 * (szx * sxy - sxx * syz),
            2.0 * (sxy * syz - syy * szx),
        ]
    }

    /// Analytical derivative `∂J2/∂σ = s` in work-conjugate Voigt form.
    pub fn dj2_dstress(&self) -> [f64; 6] {
        let [sxx, syy, szz, sxy, syz, szx] = self.deviatoric().0;
        [sxx, syy, szz, 2.0 * sxy, 2.0 * syz, 2.0 * szx]
    }

    /// Analytical derivative `∂J3/∂σ = s^2 - (2/3) J2 I` in work-conjugate Voigt form.
    pub fn dj3_dstress(&self) -> [f64; 6] {
        let [sxx, syy, szz, sxy, syz, szx] = self.deviatoric().0;
        let j2 = self.j2();
        let shift = (2.0 / 3.0) * j2;
        let s2_xx = sxx * sxx + sxy * sxy + szx * szx;
        let s2_yy = sxy * sxy + syy * syy + syz * syz;
        let s2_zz = szx * szx + syz * syz + szz * szz;
        let s2_xy = sxx * sxy + sxy * syy + szx * syz;
        let s2_yz = sxy * szx + syy * syz + syz * szz;
        let s2_zx = szx * sxx + syz * sxy + szz * szx;
        [
            s2_xx - shift,
            s2_yy - shift,
            s2_zz - shift,
            2.0 * s2_xy,
            2.0 * s2_yz,
            2.0 * s2_zx,
        ]
    }

    /// Analytical derivative `∂q/∂σ = (3 / (2q)) ∂J2/∂σ`. Returns `None` at hydrostatic apex (`q == 0`).
    pub fn dq_dstress(&self) -> Option<[f64; 6]> {
        let q = self.q();
        if q <= 1e-15 {
            return None;
        }
        let dj2 = self.dj2_dstress();
        let factor = 1.5 / q;
        Some([
            dj2[0] * factor,
            dj2[1] * factor,
            dj2[2] * factor,
            dj2[3] * factor,
            dj2[4] * factor,
            dj2[5] * factor,
        ])
    }

    /// Analytical derivative `∂cos(3θ)/∂σ`. Smooth wherever `J2 > 0`.
    pub fn dcos_3lode_dstress(&self) -> Option<[f64; 6]> {
        let j2 = self.j2();
        if j2 <= 1e-30 {
            return None;
        }
        let j3 = self.j3();
        let dj2 = self.dj2_dstress();
        let dj3 = self.dj3_dstress();
        let coeff = (1.5 * 3.0_f64.sqrt()) / (j2 * j2.sqrt());
        let ratio = 1.5 * j3 / j2;
        let mut out = [0.0; 6];
        for k in 0..6 {
            out[k] = coeff * (dj3[k] - ratio * dj2[k]);
        }
        Some(out)
    }

    /// Analytical derivative `∂θ/∂σ` for Lode angle `θ ∈ (0, π/3)`.
    /// Returns `None` at hydrostatic axis (`J2 ≈ 0`) or triaxial corners (`|cos(3θ)| ≈ 1`).
    pub fn dlode_angle_dstress(&self) -> Option<[f64; 6]> {
        let c = self.cos_3lode();
        let sin_sq = 1.0 - c * c;
        if sin_sq <= 1e-24 {
            return None;
        }
        let dc = self.dcos_3lode_dstress()?;
        let factor = -1.0 / (3.0 * sin_sq.sqrt());
        let mut out = [0.0; 6];
        for k in 0..6 {
            out[k] = factor * dc[k];
        }
        Some(out)
    }

    /// Robust 3x3 symmetric eigendecomposition of this stress tensor.
    pub fn eigendecomposition(&self) -> KernelResult<EigenDecomposition3> {
        symmetric_eigen_3x3(self.0)
    }
}

impl EngineeringStrain {
    pub const ZERO: Self = Self([0.0; 6]);

    pub fn from_components(xx: f64, yy: f64, zz: f64, gxy: f64, gyz: f64, gzx: f64) -> Self {
        Self([xx, yy, zz, gxy, gyz, gzx])
    }

    /// Converts engineering strain `[xx, yy, zz, γ_xy, γ_yz, γ_zx]` to tensor components
    /// `[xx, yy, zz, ε_xy, ε_yz, ε_zx]` where `ε_ij = γ_ij / 2`.
    pub fn to_tensor_components(&self) -> [f64; 6] {
        [
            self.0[0],
            self.0[1],
            self.0[2],
            0.5 * self.0[3],
            0.5 * self.0[4],
            0.5 * self.0[5],
        ]
    }

    /// Constructs engineering strain from symmetric tensor components `[xx, yy, zz, ε_xy, ε_yz, ε_zx]`.
    pub fn from_tensor_components(t: [f64; 6]) -> Self {
        Self([t[0], t[1], t[2], 2.0 * t[3], 2.0 * t[4], 2.0 * t[5]])
    }

    /// Volumetric strain `ε_v = ε_xx + ε_yy + ε_zz`.
    pub fn volumetric(&self) -> f64 {
        self.0[0] + self.0[1] + self.0[2]
    }

    /// Eigendecomposition of the symmetric strain tensor `ε` (using `ε_ij = γ_ij / 2`).
    pub fn eigendecomposition(&self) -> KernelResult<EigenDecomposition3> {
        symmetric_eigen_3x3(self.to_tensor_components())
    }
}

// ============================================================================
// Exact 2D & 3D Voigt Rotation Primitives (Tension-Positive, [xx, yy, zz, xy, yz, zx])
// ============================================================================

/// 2D engineering-strain transformation matrix `T_ε(θ)` mapping element-local
/// `[ε_xx, ε_yy, γ_xy]` to material-frame `[ε_11, ε_22, γ_12]` where material 1-axis
/// is rotated counter-clockwise by `theta_rad` about `+e3` from element local x-axis:
/// `ε_mat = T_ε(θ) * ε_elem`.
#[inline]
pub fn strain_transform_2d(theta_rad: f64) -> [[f64; 3]; 3] {
    let (s, c) = theta_rad.sin_cos();
    let c2 = c * c;
    let s2 = s * s;
    let cs = c * s;
    [
        [c2, s2, cs],
        [s2, c2, -cs],
        [-2.0 * cs, 2.0 * cs, c2 - s2],
    ]
}

/// Rotates a symmetric 3×3 in-plane stiffness matrix from material axes (at angle `theta_rad`
/// CCW from element x-axis) into element local coordinates: `Q_bar = T_ε(θ)^T Q_mat T_ε(θ)`.
#[inline]
pub fn rotate_stiffness_2d(q_mat: &[[f64; 3]; 3], theta_rad: f64) -> [[f64; 3]; 3] {
    if theta_rad == 0.0 {
        return *q_mat;
    }
    let t = strain_transform_2d(theta_rad);
    let mut tmp = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tmp[i][j] = q_mat[i][0] * t[0][j] + q_mat[i][1] * t[1][j] + q_mat[i][2] * t[2][j];
        }
    }
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in i..3 {
            let v = t[0][i] * tmp[0][j] + t[1][i] * tmp[1][j] + t[2][i] * tmp[2][j];
            out[i][j] = v;
            out[j][i] = v;
        }
    }
    out
}

/// Rotates a 2×2 transverse shear stiffness matrix `[γ_1z, γ_2z]` from material axes
/// (at angle `theta_rad` CCW from element x-axis) into element local `[γ_xz, γ_yz]`:
/// `G_s_bar = R^T G_s R`, where `R = [[c, s], [-s, c]]`.
#[inline]
pub fn rotate_shear_2x2(gs_mat: &[[f64; 2]; 2], theta_rad: f64) -> [[f64; 2]; 2] {
    if theta_rad == 0.0 {
        return *gs_mat;
    }
    let (s, c) = theta_rad.sin_cos();
    let r = [[c, s], [-s, c]];
    let mut tmp = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            tmp[i][j] = gs_mat[i][0] * r[0][j] + gs_mat[i][1] * r[1][j];
        }
    }
    let mut out = [[0.0; 2]; 2];
    for i in 0..2 {
        for j in i..2 {
            let v = r[0][i] * tmp[0][j] + r[1][i] * tmp[1][j];
            out[i][j] = v;
            out[j][i] = v;
        }
    }
    out
}

/// Rotates a 2D in-plane stress / stress-resultant vector `[σ_11, σ_22, τ_12]` from material axes
/// (at angle `theta_rad` CCW from element x-axis) into element local coordinates:
/// `σ_elem = T_ε(θ)^T * σ_mat`.
#[inline]
pub fn rotate_stress_vec_2d(s_mat: [f64; 3], theta_rad: f64) -> [f64; 3] {
    if theta_rad == 0.0 {
        return s_mat;
    }
    let t = strain_transform_2d(theta_rad);
    [
        t[0][0] * s_mat[0] + t[1][0] * s_mat[1] + t[2][0] * s_mat[2],
        t[0][1] * s_mat[0] + t[1][1] * s_mat[1] + t[2][1] * s_mat[2],
        t[0][2] * s_mat[0] + t[1][2] * s_mat[1] + t[2][2] * s_mat[2],
    ]
}

/// Rotates a 2D engineering strain / CTE vector `[ε_11, ε_22, γ_12]` from material axes
/// (at angle `theta_rad` CCW from element x-axis) into element local coordinates:
/// `ε_elem = T_ε(-θ) * ε_mat`.
#[inline]
pub fn rotate_strain_vec_2d_mat_to_elem(e_mat: [f64; 3], theta_rad: f64) -> [f64; 3] {
    if theta_rad == 0.0 {
        return e_mat;
    }
    let t_inv = strain_transform_2d(-theta_rad);
    [
        t_inv[0][0] * e_mat[0] + t_inv[0][1] * e_mat[1] + t_inv[0][2] * e_mat[2],
        t_inv[1][0] * e_mat[0] + t_inv[1][1] * e_mat[1] + t_inv[1][2] * e_mat[2],
        t_inv[2][0] * e_mat[0] + t_inv[2][1] * e_mat[1] + t_inv[2][2] * e_mat[2],
    ]
}

/// Builds the 6×6 3D engineering-strain transformation matrix `T_ε(R)` for any 3×3 orthogonal
/// matrix `R` (rows `r[a]`), mapping engineering strains `[xx, yy, zz, γ_xy, γ_yz, γ_zx]` via
/// `ε_target = T_ε(R) * ε_source` where tensor components transform as `E_target = R * E_source * R^T`.
#[inline]
pub fn strain_transform_3d_from_matrix(r: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    const PAIRS: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0)];
    let mut t = [[0.0; 6]; 6];
    for p in 0..6 {
        let (a, b) = PAIRS[p];
        for q in 0..6 {
            let (i, j) = PAIRS[q];
            t[p][q] = match (p < 3, q < 3) {
                (true, true) => r[a][i] * r[a][i],
                (true, false) => r[a][i] * r[a][j],
                (false, true) => 2.0 * r[a][i] * r[b][i],
                (false, false) => r[a][i] * r[b][j] + r[a][j] * r[b][i],
            };
        }
    }
    t
}

/// Builds the 6×6 engineering-strain transformation matrix `T_ε` mapping global Cartesian
/// engineering strain into local material frame `basis = [e1, e2, e3]`: `ε_local = T_ε * ε_global`.
#[inline]
pub fn strain_transform_3d_global_to_local(basis: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    strain_transform_3d_from_matrix(basis)
}

/// Builds the 6×6 engineering-strain transformation matrix `T_ε^{-1} = T_ε(Q)` mapping
/// local material engineering strain into global Cartesian coordinates: `ε_global = T_ε(Q) * ε_local`.
#[inline]
pub fn strain_transform_3d_local_to_global(basis: &[[f64; 3]; 3]) -> [[f64; 6]; 6] {
    let q = [
        [basis[0][0], basis[1][0], basis[2][0]],
        [basis[0][1], basis[1][1], basis[2][1]],
        [basis[0][2], basis[1][2], basis[2][2]],
    ];
    strain_transform_3d_from_matrix(&q)
}

/// Rotates a 6×6 row-major 3D constitutive matrix from local material frame `basis = [e1, e2, e3]`
/// into global Cartesian coordinates: `D_global = T_ε^T * D_local * T_ε`.
pub fn rotate_stiffness_3d(d_local: &[f64; 36], basis: &[[f64; 3]; 3]) -> [f64; 36] {
    let t = strain_transform_3d_global_to_local(basis);
    let mut tmp = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += d_local[6 * i + k] * t[k][j];
            }
            tmp[i][j] = sum;
        }
    }
    let mut out = [0.0; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut sum = 0.0;
            for k in 0..6 {
                sum += t[k][i] * tmp[k][j];
            }
            out[6 * i + j] = sum;
        }
    }
    out
}

/// Rotates a 3D Cauchy stress vector from local material frame `basis = [e1, e2, e3]` into
/// global Cartesian coordinates: `σ_global = T_ε^T * σ_local`.
#[inline]
pub fn rotate_stress_3d_local_to_global(sig_local: Stress, basis: &[[f64; 3]; 3]) -> Stress {
    let t = strain_transform_3d_global_to_local(basis);
    let mut out = [0.0; 6];
    for i in 0..6 {
        let mut sum = 0.0;
        for k in 0..6 {
            sum += t[k][i] * sig_local.0[k];
        }
        out[i] = sum;
    }
    Stress(out)
}

/// Rotates a 3D engineering strain vector from global Cartesian coordinates into local material
/// frame `basis = [e1, e2, e3]`: `ε_local = T_ε * ε_global`.
#[inline]
pub fn rotate_strain_3d_global_to_local(
    eps_global: EngineeringStrain,
    basis: &[[f64; 3]; 3],
) -> EngineeringStrain {
    let t = strain_transform_3d_global_to_local(basis);
    let mut out = [0.0; 6];
    for i in 0..6 {
        let mut sum = 0.0;
        for k in 0..6 {
            sum += t[i][k] * eps_global.0[k];
        }
        out[i] = sum;
    }
    EngineeringStrain(out)
}

/// Rotates a 3D engineering strain (or CTE) vector from local material frame `basis = [e1, e2, e3]`
/// into global Cartesian coordinates: `ε_global = T_ε(Q) * ε_local`.
#[inline]
pub fn rotate_strain_3d_local_to_global(
    eps_local: [f64; 6],
    basis: &[[f64; 3]; 3],
) -> [f64; 6] {
    let t_inv = strain_transform_3d_local_to_global(basis);
    let mut out = [0.0; 6];
    for i in 0..6 {
        let mut sum = 0.0;
        for k in 0..6 {
            sum += t_inv[i][k] * eps_local[k];
        }
        out[i] = sum;
    }
    out
}

/// Continuum analysis mode controlling plane stress condensation, plane strain `σ_zz`
/// retention, and 3D constitutive evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AnalysisMode {
    PlaneStress { thickness: f64 },
    PlaneStrain,
    Solid3D,
}

/// Describes the per-material-point SoA history state layout for a constitutive model.
///
/// For elastic models (M1), `num_vars() == 0`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaterialStateLayout {
    pub var_names: Vec<String>,
}

impl MaterialStateLayout {
    pub fn stateless() -> Self {
        Self {
            var_names: Vec::new(),
        }
    }

    pub fn num_vars(&self) -> usize {
        self.var_names.len()
    }
}

/// SoA bucketed batch input passed to `ConstitutiveModel::evaluate_batch`.
///
/// `committed_state` is strictly read-only from the increment start; trial updates must
/// always compute fresh outputs into `ConstitutiveBatchOutput::trial_state`.
pub struct ConstitutiveBatchInput<'a> {
    pub mode: AnalysisMode,
    pub strains: &'a [EngineeringStrain],
    /// SoA layout: `[var0_pt0..var0_ptN, var1_pt0..var1_ptN, ...]`.
    pub committed_state: Option<&'a [f64]>,
}

/// SoA bucketed batch output populated by `ConstitutiveModel::evaluate_batch`.
pub struct ConstitutiveBatchOutput<'a> {
    pub stresses: &'a mut [Stress],
    /// Optional 6x6 consistent tangents `∂σ/∂ε^eng` (row-major `[f64; 36]`) per point.
    pub tangents: Option<&'a mut [[f64; 36]]>,
    /// Optional trial state buffer with identical SoA layout as `committed_state`.
    pub trial_state: Option<&'a mut [f64]>,
}

/// Constitutive model protocol operating on contiguous `(CellType, MatId)` buckets.
pub trait ConstitutiveModel: Send + Sync {
    fn id(&self) -> &str;

    fn state_layout(&self) -> MaterialStateLayout;

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()>;
}

// ============================================================================
// Finite-Strain Kinematics & Constitutive Protocol (Total Lagrangian NLGEOM)
// ============================================================================

/// 3×3 deformation gradient tensor `F = I + ∇_X u` stored in row-major order:
/// `[F_00, F_01, F_02, F_10, F_11, F_12, F_20, F_21, F_22]`.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeformationGradient(pub [f64; 9]);

impl Default for DeformationGradient {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl DeformationGradient {
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);

    #[inline]
    pub fn from_rows(rows: [[f64; 3]; 3]) -> Self {
        Self([
            rows[0][0], rows[0][1], rows[0][2], rows[1][0], rows[1][1], rows[1][2], rows[2][0],
            rows[2][1], rows[2][2],
        ])
    }

    #[inline]
    pub fn to_matrix(&self) -> [[f64; 3]; 3] {
        let f = &self.0;
        [
            [f[0], f[1], f[2]],
            [f[3], f[4], f[5]],
            [f[6], f[7], f[8]],
        ]
    }

    #[inline]
    pub fn at(&self, r: usize, c: usize) -> f64 {
        self.0[3 * r + c]
    }

    /// Volume ratio Jacobian `J = det(F)`.
    #[inline]
    pub fn det(&self) -> f64 {
        let f = &self.0;
        f[0] * (f[4] * f[8] - f[5] * f[7])
            - f[1] * (f[3] * f[8] - f[5] * f[6])
            + f[2] * (f[3] * f[7] - f[4] * f[6])
    }

    /// Matrix transpose `F^T`.
    #[inline]
    pub fn transpose(&self) -> Self {
        let f = &self.0;
        Self([f[0], f[3], f[6], f[1], f[4], f[7], f[2], f[5], f[8]])
    }

    /// Matrix multiplication `self * rhs`.
    #[inline]
    pub fn mul(&self, rhs: &Self) -> Self {
        let a = &self.0;
        let b = &rhs.0;
        let mut out = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                out[3 * i + j] =
                    a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
            }
        }
        Self(out)
    }

    /// Matrix inverse `F^{-1}`. Rejects non-finite entries or singular `|det(F)| <= 1e-30`.
    pub fn inv(&self) -> KernelResult<Self> {
        if self.0.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_CONTINUUM,
                DomainErrorCode::NonFiniteValue,
                "Non-finite component in DeformationGradient::inv",
            ));
        }
        let f = &self.0;
        let c00 = f[4] * f[8] - f[5] * f[7];
        let c01 = -(f[3] * f[8] - f[5] * f[6]);
        let c02 = f[3] * f[7] - f[4] * f[6];
        let det = f[0] * c00 + f[1] * c01 + f[2] * c02;
        if !det.is_finite() || det.abs() <= 1e-30 {
            return Err(domain_error(
                DOMAIN_CONTINUUM,
                DomainErrorCode::NegativeJacobian,
                format!("Singular DeformationGradient in inv(): det(F) = {det}"),
            ));
        }
        let inv_det = 1.0 / det;
        let c10 = -(f[1] * f[8] - f[2] * f[7]);
        let c11 = f[0] * f[8] - f[2] * f[6];
        let c12 = -(f[0] * f[7] - f[1] * f[6]);
        let c20 = f[1] * f[5] - f[2] * f[4];
        let c21 = -(f[0] * f[5] - f[2] * f[3]);
        let c22 = f[0] * f[4] - f[1] * f[3];
        Ok(Self([
            c00 * inv_det,
            c10 * inv_det,
            c20 * inv_det,
            c01 * inv_det,
            c11 * inv_det,
            c21 * inv_det,
            c02 * inv_det,
            c12 * inv_det,
            c22 * inv_det,
        ]))
    }

    /// Symmetric right Cauchy-Green deformation tensor `C = F^T F` in Voigt tensor order
    /// `[C_xx, C_yy, C_zz, C_xy, C_yz, C_zx]` (off-diagonals are true tensor components `C_ij`, NOT doubled).
    #[inline]
    pub fn right_cauchy_green(&self) -> [f64; 6] {
        let f = &self.0;
        let c00 = f[0] * f[0] + f[3] * f[3] + f[6] * f[6];
        let c11 = f[1] * f[1] + f[4] * f[4] + f[7] * f[7];
        let c22 = f[2] * f[2] + f[5] * f[5] + f[8] * f[8];
        let c01 = f[0] * f[1] + f[3] * f[4] + f[6] * f[7];
        let c12 = f[1] * f[2] + f[4] * f[5] + f[7] * f[8];
        let c20 = f[2] * f[0] + f[5] * f[3] + f[8] * f[6];
        [c00, c11, c22, c01, c12, c20]
    }

    /// Symmetric right Cauchy-Green deformation tensor `C = F^T F` as a 3×3 matrix.
    #[inline]
    pub fn right_cauchy_green_matrix(&self) -> [[f64; 3]; 3] {
        let [c00, c11, c22, c01, c12, c20] = self.right_cauchy_green();
        [[c00, c01, c20], [c01, c11, c12], [c20, c12, c22]]
    }

    /// Green-Lagrange finite strain tensor `E = 1/2 (F^T F - I)` in work-conjugate engineering
    /// Voigt order `[E_xx, E_yy, E_zz, 2*E_xy, 2*E_yz, 2*E_zx]` matching `EngineeringStrain`.
    #[inline]
    pub fn green_lagrange_strain(&self) -> EngineeringStrain {
        let [c00, c11, c22, c01, c12, c20] = self.right_cauchy_green();
        EngineeringStrain([
            0.5 * (c00 - 1.0),
            0.5 * (c11 - 1.0),
            0.5 * (c22 - 1.0),
            c01,
            c12,
            c20,
        ])
    }

    /// Pushes 2nd Piola-Kirchhoff stress `S` forward to Cauchy stress `σ = (1/J) F S F^T`.
    pub fn push_forward_pk2_to_cauchy(&self, pk2: Stress) -> KernelResult<Stress> {
        let j = self.det();
        if !j.is_finite() || j <= 1e-30 {
            return Err(domain_error(
                DOMAIN_CONTINUUM,
                DomainErrorCode::NegativeJacobian,
                format!("Invalid Jacobian det(F) = {j} in push_forward_pk2_to_cauchy"),
            ));
        }
        let f = self.to_matrix();
        let s = pk2.to_matrix();
        let mut fs = [[0.0; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                fs[i][k] = f[i][0] * s[0][k] + f[i][1] * s[1][k] + f[i][2] * s[2][k];
            }
        }
        let inv_j = 1.0 / j;
        let mut sig = [[0.0; 3]; 3];
        for i in 0..3 {
            for m in 0..3 {
                sig[i][m] =
                    inv_j * (fs[i][0] * f[m][0] + fs[i][1] * f[m][1] + fs[i][2] * f[m][2]);
            }
        }
        Ok(Stress([
            sig[0][0],
            sig[1][1],
            sig[2][2],
            0.5 * (sig[0][1] + sig[1][0]),
            0.5 * (sig[1][2] + sig[2][1]),
            0.5 * (sig[2][0] + sig[0][2]),
        ]))
    }

    /// Computes the 1st Piola-Kirchhoff (nominal) stress tensor `P = F S` in row-major 3×3 order.
    #[inline]
    pub fn first_piola_kirchhoff_from_pk2(&self, pk2: Stress) -> [f64; 9] {
        let f = self.to_matrix();
        let s = pk2.to_matrix();
        let mut p = [0.0; 9];
        for i in 0..3 {
            for j in 0..3 {
                p[3 * i + j] = f[i][0] * s[0][j] + f[i][1] * s[1][j] + f[i][2] * s[2][j];
            }
        }
        p
    }

    /// Computes `(J, I1_bar, I2_bar)` where `J = det(F) > 0`, `C_bar = J^(-2/3) C`,
    /// `I1_bar = tr(C_bar)`, and `I2_bar = 0.5 * (I1_bar^2 - tr(C_bar^2))`.
    pub fn isochoric_invariants(&self) -> KernelResult<(f64, f64, f64)> {
        if self.0.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_CONTINUUM,
                DomainErrorCode::NonFiniteValue,
                "Non-finite component in DeformationGradient::isochoric_invariants",
            ));
        }
        let j = self.det();
        if !j.is_finite() || j <= 0.0 {
            return Err(domain_error(
                DOMAIN_CONTINUUM,
                DomainErrorCode::NegativeJacobian,
                format!("Non-positive Jacobian det(F) = {j} in isochoric_invariants"),
            ));
        }
        let [c00, c11, c22, c01, c12, c20] = self.right_cauchy_green();
        let i1 = c00 + c11 + c22;
        let tr_c2 = c00 * c00 + c11 * c11 + c22 * c22 + 2.0 * (c01 * c01 + c12 * c12 + c20 * c20);
        let i2 = 0.5 * (i1 * i1 - tr_c2);
        let jm23 = j.powf(-2.0 / 3.0);
        let i1_bar = jm23 * i1;
        let i2_bar = jm23 * jm23 * i2;
        Ok((j, i1_bar, i2_bar))
    }
}

/// Finite-strain constitutive model protocol operating on contiguous SoA batches of
/// deformation gradients `F = I + ∇_X u`.
pub trait FiniteStrainConstitutiveModel: Send + Sync {
    fn id(&self) -> &str;

    /// Evaluates a contiguous SoA batch of deformation gradients `f_batch`, returning
    /// `(S_voigt_batch, D_material_6x6_batch)` where `S` is 2nd Piola-Kirchhoff stress in
    /// Voigt order `[xx, yy, zz, xy, yz, zx]` and `D = ∂S / ∂E^eng` is the exact symmetric
    /// 6×6 material tangent (row-major `[f64; 36]`).
    fn evaluate_finite_batch(
        &self,
        f_batch: &[DeformationGradient],
        mode: AnalysisMode,
    ) -> KernelResult<(Vec<Stress>, Vec<[f64; 36]>)>;

    /// Returns the per-material-point SoA history state layout for stateful finite-strain
    /// constitutive models (e.g. multiplicative finite-strain J2 plasticity).
    /// Stateless hyperelastic models return `MaterialStateLayout::stateless()`.
    fn finite_state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout::stateless()
    }

    /// Evaluates a contiguous SoA batch of deformation gradients `f_batch` starting strictly
    /// from read-only `committed_state` and writing fresh updated history into `trial_state`
    /// without mutating `committed_state`.
    ///
    /// Default implementation ignores state buffers and delegates to `evaluate_finite_batch`.
    fn evaluate_finite_batch_stateful(
        &self,
        f_batch: &[DeformationGradient],
        mode: AnalysisMode,
        _committed_state: Option<&[f64]>,
        _trial_state: Option<&mut [f64]>,
    ) -> KernelResult<(Vec<Stress>, Vec<[f64; 36]>)> {
        self.evaluate_finite_batch(f_batch, mode)
    }

    /// Returns the out-of-plane stretch `F_33` satisfying `S_33 = 0` under `AnalysisMode::PlaneStress`
    /// so Cauchy stress push-forward uses the true deformed thickness ratio.
    fn plane_stress_f33(&self, f: DeformationGradient) -> KernelResult<f64> {
        Ok(f.0[8])
    }

    /// Stateful counterpart to `plane_stress_f33` receiving the committed state variables
    /// for a single Gauss point (length `finite_state_layout().num_vars()`).
    fn plane_stress_f33_stateful(
        &self,
        f: DeformationGradient,
        _committed_pt_state: Option<&[f64]>,
    ) -> KernelResult<f64> {
        self.plane_stress_f33(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn central_fd_grad<F>(s: Stress, f: F) -> [f64; 6]
    where
        F: Fn(Stress) -> f64,
    {
        let h_base = f64::EPSILON.cbrt();
        let mut grad = [0.0; 6];
        for i in 0..6 {
            let h = h_base * 1.0_f64.max(s.0[i].abs());
            let mut sp = s.0;
            let mut sm = s.0;
            sp[i] += h;
            sm[i] -= h;
            grad[i] = (f(Stress(sp)) - f(Stress(sm))) / (2.0 * h);
        }
        grad
    }

    fn rel_frobenius_err(analytic: [f64; 6], fd: [f64; 6]) -> f64 {
        let diff_norm = analytic
            .iter()
            .zip(fd.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt();
        let fd_norm = fd.iter().map(|b| b * b).sum::<f64>().sqrt();
        diff_norm / fd_norm.max(1.0)
    }

    #[test]
    fn invariant_derivatives_match_central_fd_below_1e_8() {
        let states = [
            Stress::from_components(12.5, -4.2, 3.7, 2.8, -1.9, 5.1),
            Stress::from_components(-30.0, -10.0, -5.0, 4.0, 2.5, -3.5),
            Stress::from_components(1.2e3, 0.4e3, -0.8e3, 0.3e3, -0.5e3, 0.2e3),
        ];

        for s in states {
            let e_i1 = rel_frobenius_err(s.di1_dstress(), central_fd_grad(s, |x| x.i1()));
            let e_i2 = rel_frobenius_err(s.di2_dstress(), central_fd_grad(s, |x| x.i2()));
            let e_i3 = rel_frobenius_err(s.di3_dstress(), central_fd_grad(s, |x| x.i3()));
            let e_p = rel_frobenius_err(s.dp_dstress(), central_fd_grad(s, |x| x.p()));
            let e_j2 = rel_frobenius_err(s.dj2_dstress(), central_fd_grad(s, |x| x.j2()));
            let e_j3 = rel_frobenius_err(s.dj3_dstress(), central_fd_grad(s, |x| x.j3()));
            let e_q = rel_frobenius_err(s.dq_dstress().unwrap(), central_fd_grad(s, |x| x.q()));
            let e_c3 = rel_frobenius_err(
                s.dcos_3lode_dstress().unwrap(),
                central_fd_grad(s, |x| x.cos_3lode()),
            );
            let e_lode = rel_frobenius_err(
                s.dlode_angle_dstress().unwrap(),
                central_fd_grad(s, |x| x.lode_angle()),
            );

            assert!(e_i1 < 1e-8, "I1 err = {e_i1}");
            assert!(e_i2 < 1e-8, "I2 err = {e_i2}");
            assert!(e_i3 < 1e-8, "I3 err = {e_i3}");
            assert!(e_p < 1e-8, "p err = {e_p}");
            assert!(e_j2 < 1e-8, "J2 err = {e_j2}");
            assert!(e_j3 < 1e-8, "J3 err = {e_j3}");
            assert!(e_q < 1e-8, "q err = {e_q}");
            assert!(e_c3 < 1e-8, "cos(3theta) err = {e_c3}");
            assert!(e_lode < 1e-8, "lode err = {e_lode}");
        }
    }

    #[test]
    fn eigen_distinct_and_derivatives_match_fd_below_1e_8() {
        let s = Stress::from_components(15.0, -3.0, 4.0, 6.0, -2.5, 3.5);
        let eig = s.eigendecomposition().unwrap();
        assert!(eig.values[0] > eig.values[1] && eig.values[1] > eig.values[2]);

        // Verify reconstruction V * diag(λ) * V^T == A and orthonormality V^T V == I.
        let orig = s.to_matrix();
        let rec = eig.reconstruct();
        for i in 0..3 {
            for j in 0..3 {
                assert!((orig[i][j] - rec[i][j]).abs() < 1e-12);
                let dot: f64 = (0..3).map(|r| eig.vectors[r][i] * eig.vectors[r][j]).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-12);
            }
        }

        // Verify ∂λ_k/∂σ == n_k ⊗ n_k (work-conjugate Voigt) against central FD.
        for k in 0..3 {
            let analytic = eig.eigenprojection_voigt(k);
            let fd = central_fd_grad(s, |x| x.eigendecomposition().unwrap().values[k]);
            let err = rel_frobenius_err(analytic, fd);
            assert!(err < 1e-8, "eigenvalue {k} derivative err = {err}");
        }
    }

    #[test]
    fn repeated_eigenvalues_handled_safely_with_subspace_and_invariants() {
        // Case 1: triple-repeated (hydrostatic)
        let hydro = Stress::from_components(-10.0, -10.0, -10.0, 0.0, 0.0, 0.0);
        let eig_h = hydro.eigendecomposition().unwrap();
        assert!((eig_h.values[0] + 10.0).abs() < 1e-13);
        assert!((eig_h.values[1] + 10.0).abs() < 1e-13);
        assert!((eig_h.values[2] + 10.0).abs() < 1e-13);
        assert!(hydro.dq_dstress().is_none());
        assert!(hydro.dlode_angle_dstress().is_none());
        assert!(hydro.lode_angle().is_finite());

        // Case 2: double-repeated eigenvalue in a rotated basis (axisymmetric triaxial state).
        // σ = λ_axial * (u ⊗ u) + λ_lat * (I - u ⊗ u), u = (1, 1, 1)/sqrt(3), λ_axial = 20, λ_lat = 5.
        let lam1 = 20.0;
        let lam2 = 5.0;
        let d = (lam1 - lam2) / 3.0;
        let diag = lam2 + d;
        let triaxial = Stress::from_components(diag, diag, diag, d, d, d);
        let eig_t = triaxial.eigendecomposition().unwrap();
        assert!((eig_t.values[0] - 20.0).abs() < 1e-12);
        assert!((eig_t.values[1] - 5.0).abs() < 1e-12);
        assert!((eig_t.values[2] - 5.0).abs() < 1e-12);

        // Simple eigenvalue λ_0 derivative is smooth.
        let fd_0 = central_fd_grad(triaxial, |x| x.eigendecomposition().unwrap().values[0]);
        assert!(rel_frobenius_err(eig_t.eigenprojection_voigt(0), fd_0) < 1e-8);

        // For the double eigenvalue (λ_1 == λ_2), individual eigenvectors rotate arbitrarily,
        // so verify the invariant subspace sum ∂(λ_1 + λ_2)/∂σ = P_1 + P_2 = I - P_0!
        let p1 = eig_t.eigenprojection_voigt(1);
        let p2 = eig_t.eigenprojection_voigt(2);
        let sum_proj = [
            p1[0] + p2[0],
            p1[1] + p2[1],
            p1[2] + p2[2],
            p1[3] + p2[3],
            p1[4] + p2[4],
            p1[5] + p2[5],
        ];
        let fd_sum = central_fd_grad(triaxial, |x| {
            let e = x.eigendecomposition().unwrap();
            e.values[1] + e.values[2]
        });
        assert!(rel_frobenius_err(sum_proj, fd_sum) < 1e-8);

        // Smooth invariants I1, I2, I3, J2, J3 still match central FD at repeated eigenvalues!
        assert!(
            rel_frobenius_err(triaxial.di2_dstress(), central_fd_grad(triaxial, |x| x.i2()))
                < 1e-8
        );
        assert!(
            rel_frobenius_err(triaxial.dj3_dstress(), central_fd_grad(triaxial, |x| x.j3()))
                < 1e-8
        );

        // Non-finite inputs return error instead of NaN.
        assert!(symmetric_eigen_3x3([f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0]).is_err());
    }

    #[test]
    fn engineering_strain_energy_contraction_equals_full_tensor_double_dot() {
        let s = Stress::from_components(10.0, -5.0, 3.0, 4.0, -2.0, 7.0);
        let e_eng = EngineeringStrain::from_components(0.01, -0.02, 0.005, 0.04, -0.06, 0.02);
        let e_ten = e_eng.to_tensor_components();
        assert_eq!(EngineeringStrain::from_tensor_components(e_ten), e_eng);

        let s_mat = s.to_matrix();
        let e_mat = [
            [e_ten[0], e_ten[3], e_ten[5]],
            [e_ten[3], e_ten[1], e_ten[4]],
            [e_ten[5], e_ten[4], e_ten[2]],
        ];
        let mut full_dot = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                full_dot += s_mat[i][j] * e_mat[i][j];
            }
        }
        assert!((s.contract_engineering_strain(&e_eng) - full_dot).abs() < 1e-15);
    }

    #[test]
    fn deformation_gradient_pk1_and_isochoric_invariants_are_exact() {
        let f = DeformationGradient::from_rows([[1.5, 0.2, 0.0], [0.0, 0.8, 0.1], [0.0, 0.0, 1.1]]);
        let (j, i1_bar, i2_bar) = f.isochoric_invariants().unwrap();
        assert!((j - 1.5 * 0.8 * 1.1).abs() < 1e-14);
        // Isochoric invariants are strictly invariant under uniform scaling F -> alpha * F
        let scale = 2.3_f64;
        let f_scaled = DeformationGradient(f.0.map(|v| v * scale));
        let (j_s, i1_s, i2_s) = f_scaled.isochoric_invariants().unwrap();
        assert!((j_s - j * scale.powi(3)).abs() < 1e-12);
        assert!((i1_bar - i1_s).abs() < 1e-13);
        assert!((i2_bar - i2_s).abs() < 1e-13);

        // Verify relation P = F S and Cauchy = (1/J) P F^T
        let pk2 = Stress::from_components(12.0, -4.0, 7.5, 3.2, -1.5, 2.1);
        let pk1 = f.first_piola_kirchhoff_from_pk2(pk2);
        let cauchy = f.push_forward_pk2_to_cauchy(pk2).unwrap().to_matrix();
        let fm = f.to_matrix();
        for i in 0..3 {
            for k in 0..3 {
                let pf_t =
                    (pk1[3 * i] * fm[k][0] + pk1[3 * i + 1] * fm[k][1] + pk1[3 * i + 2] * fm[k][2])
                        / j;
                assert!((pf_t - cauchy[i][k]).abs() < 1e-13);
            }
        }
    }
}
