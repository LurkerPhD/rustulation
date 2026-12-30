//! Element-Independent Co-Rotational (EICR) Large-Rotation Formulation on `SO(3)` for
//! 3D Beams (`Line2`: `CBAR`/`CBEAM`) and 3D Shells (`Tri3`, `Quad4`, `Tri6`, `Quad8`).
//!
//! ## Architecture & Reuse (Rankin & Brogan 1986; Crisfield 1990; Felippa & Haugen 2005)
//! Rather than duplicating element physics per finite-rotation element, this module wraps the
//! existing small-strain local elastic kernels in `beam.rs` and `shell.rs` (including MITC4,
//! QM6, DKT/DST, curved `Tri6`/`Quad8`, `PCOMP` composite laminates, `ZOFFS`, Timoshenko shear,
//! coupled `I12`, rigid-link offsets, and pin-flag static condensation) with an exact `SO(3)`
//! co-rotational kinematic filter:
//! - Current nodal rotation matrices: $\mathbf{R}_a^{\text{tot}} = \exp(\mathbf{S}(\boldsymbol{\psi}_a)) \mathbf{R}_0$
//! - Current element co-rotational frame $\mathbf{R}_r(\mathbf{u}) \in SO(3)$
//!   - Beams (`Line2`): Crisfield (1990) / Battini & Pacoste (2002) chord + average cross-section frame
//!   - Shells (`Tri3`/`Quad4`/`Tri6`/`Quad8`): exact corner mean-plane frame matching `ShellFrame`
//! - Local deformational displacements & rotations (strictly invariant under arbitrary 3D finite
//!   rigid-body translations and rotations):
//!   $$\bar{\mathbf{u}}_a = \mathbf{R}_r^T (\mathbf{x}_a - \mathbf{x}_c) - \bar{\mathbf{X}}_a, \qquad
//!     \bar{\boldsymbol{\theta}}_a = \log(\mathbf{R}_r^T \mathbf{R}_a^{\text{tot}})$$
//! - Local elastic internal force: $\mathbf{f}_l = \mathbf{K}_l \, \mathbf{d}_l$
//! - Exact variationally consistent global internal force (gradient of $\Pi = \frac{1}{2} \mathbf{d}_l^T \mathbf{K}_l \mathbf{d}_l$):
//!   $$\mathbf{f}_{\text{int}}(\mathbf{u}) = \mathbf{J}_d(\mathbf{u})^T \mathbf{f}_l$$
//! - Exact symmetric consistent tangent $\mathbf{K}_T = \mathbf{K}_M + \mathbf{K}_G$:
//!   - Material tangent $\mathbf{K}_M = \mathbf{J}_d^T \mathbf{K}_l \mathbf{J}_d$
//!   - Geometric tangent $\mathbf{K}_G = \frac{\partial (\mathbf{J}_d(\mathbf{u})^T \mathbf{f}_l)}{\partial \mathbf{u}}\big|_{\mathbf{f}_l\text{ const}}$
//!     computed to full `f64` machine precision via branch-safe forward-mode dual numbers!

use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};

// ============================================================================
// Exact Forward-Mode Dual Number (`Dual(val, dot)`) for Machine-Exact `K_G`
// ============================================================================

#[derive(Debug, Clone, Copy, Default)]
struct Dual {
    re: f64,
    du: f64,
}

impl Dual {
    #[inline]
    const fn c(re: f64) -> Self {
        Self { re, du: 0.0 }
    }

    #[inline]
    const fn new(re: f64, du: f64) -> Self {
        Self { re, du }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.du + o.du)
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.du - o.du)
    }

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.du)
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(self.re * o.re, self.re * o.du + self.du * o.re)
    }

    #[inline]
    fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.du * s)
    }

    #[inline]
    fn div(self, o: Self) -> Self {
        let inv = 1.0 / o.re;
        Self::new(self.re * inv, (self.du * o.re - self.re * o.du) * inv * inv)
    }

    #[inline]
    fn sqrt(self) -> Self {
        let r = self.re.sqrt();
        let d = if r > 0.0 { self.du / (2.0 * r) } else { 0.0 };
        Self::new(r, d)
    }

    #[inline]
    fn sin(self) -> Self {
        Self::new(self.re.sin(), self.re.cos() * self.du)
    }

    #[inline]
    fn cos(self) -> Self {
        Self::new(self.re.cos(), -self.re.sin() * self.du)
    }

    #[inline]
    fn atan2(self, x: Self) -> Self {
        let denom = self.re * self.re + x.re * x.re;
        let val = self.re.atan2(x.re);
        let d = if denom > 0.0 {
            (x.re * self.du - self.re * x.du) / denom
        } else {
            0.0
        };
        Self::new(val, d)
    }
}

type DVec3 = [Dual; 3];
type DMat3 = [[Dual; 3]; 3];

#[inline]
fn dv_c(v: [f64; 3]) -> DVec3 {
    [Dual::c(v[0]), Dual::c(v[1]), Dual::c(v[2])]
}

#[inline]
fn dm_c(m: [[f64; 3]; 3]) -> DMat3 {
    [dv_c(m[0]), dv_c(m[1]), dv_c(m[2])]
}

#[inline]
fn dv_add(a: DVec3, b: DVec3) -> DVec3 {
    [a[0].add(b[0]), a[1].add(b[1]), a[2].add(b[2])]
}

#[inline]
fn dv_sub(a: DVec3, b: DVec3) -> DVec3 {
    [a[0].sub(b[0]), a[1].sub(b[1]), a[2].sub(b[2])]
}

#[inline]
fn dv_scale(a: DVec3, s: Dual) -> DVec3 {
    [a[0].mul(s), a[1].mul(s), a[2].mul(s)]
}

#[inline]
fn dv_dot(a: DVec3, b: DVec3) -> Dual {
    a[0].mul(b[0]).add(a[1].mul(b[1])).add(a[2].mul(b[2]))
}

#[inline]
fn dv_cross(a: DVec3, b: DVec3) -> DVec3 {
    [
        a[1].mul(b[2]).sub(a[2].mul(b[1])),
        a[2].mul(b[0]).sub(a[0].mul(b[2])),
        a[0].mul(b[1]).sub(a[1].mul(b[0])),
    ]
}

#[inline]
fn dv_norm(a: DVec3) -> Dual {
    dv_dot(a, a).sqrt()
}

#[inline]
fn dv_normalize(a: DVec3) -> KernelResult<(DVec3, Dual)> {
    let n = dv_norm(a);
    if !n.re.is_finite() || n.re <= 1e-15 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::NegativeJacobian,
            format!("Degenerate co-rotational frame vector length ({:.3e})", n.re),
        ));
    }
    let inv = Dual::c(1.0).div(n);
    Ok((dv_scale(a, inv), n))
}

#[inline]
fn dm_mul(a: DMat3, b: DMat3) -> DMat3 {
    let mut out = [[Dual::c(0.0); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0]
                .mul(b[0][j])
                .add(a[i][1].mul(b[1][j]))
                .add(a[i][2].mul(b[2][j]));
        }
    }
    out
}

#[inline]
fn dm_transpose(a: DMat3) -> DMat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

#[inline]
fn dm_mul_vec(a: DMat3, v: DVec3) -> DVec3 {
    [
        a[0][0].mul(v[0]).add(a[0][1].mul(v[1])).add(a[0][2].mul(v[2])),
        a[1][0].mul(v[0]).add(a[1][1].mul(v[1])).add(a[1][2].mul(v[2])),
        a[2][0].mul(v[0]).add(a[2][1].mul(v[1])).add(a[2][2].mul(v[2])),
    ]
}

#[inline]
fn dm_transpose_mul_vec(a: DMat3, v: DVec3) -> DVec3 {
    [
        a[0][0].mul(v[0]).add(a[1][0].mul(v[1])).add(a[2][0].mul(v[2])),
        a[0][1].mul(v[0]).add(a[1][1].mul(v[1])).add(a[2][1].mul(v[2])),
        a[0][2].mul(v[0]).add(a[1][2].mul(v[1])).add(a[2][2].mul(v[2])),
    ]
}

#[inline]
fn dm_spin(v: DVec3) -> DMat3 {
    [
        [Dual::c(0.0), v[2].neg(), v[1]],
        [v[2], Dual::c(0.0), v[0].neg()],
        [v[1].neg(), v[0], Dual::c(0.0)],
    ]
}

#[inline]
fn dm_from_cols(c0: DVec3, c1: DVec3, c2: DVec3) -> DMat3 {
    [
        [c0[0], c1[0], c2[0]],
        [c0[1], c1[1], c2[1]],
        [c0[2], c1[2], c2[2]],
    ]
}

// ============================================================================
// Exact Branch-Safe `SO(3)` Lie Group Primitives (Dual + f64)
// ============================================================================

/// Exact Rodrigues exponential map `R = exp(S(theta))` on `SO(3)`, branch-safe near `theta = 0`
/// so forward-mode dual derivatives remain exact to `1e-15` everywhere.
fn d_so3_exp(theta: DVec3) -> DMat3 {
    let th2 = dv_dot(theta, theta);
    let (c1, c2) = if th2.re < 1e-8 {
        // sin(t)/t = 1 - t^2/6 + t^4/120, (1 - cos(t))/t^2 = 1/2 - t^2/24 + t^4/720
        let th4 = th2.mul(th2);
        let c1 = Dual::c(1.0)
            .sub(th2.scale(1.0 / 6.0))
            .add(th4.scale(1.0 / 120.0));
        let c2 = Dual::c(0.5)
            .sub(th2.scale(1.0 / 24.0))
            .add(th4.scale(1.0 / 720.0));
        (c1, c2)
    } else {
        let th = th2.sqrt();
        let c1 = th.sin().div(th);
        let c2 = Dual::c(1.0).sub(th.cos()).div(th2);
        (c1, c2)
    };
    let s = dm_spin(theta);
    let s2 = dm_mul(s, s);
    let mut r = [[Dual::c(0.0); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let id = if i == j { Dual::c(1.0) } else { Dual::c(0.0) };
            r[i][j] = id.add(c1.mul(s[i][j])).add(c2.mul(s2[i][j]));
        }
    }
    r
}

/// Exact `SO(3)` logarithm `theta = log(R)` via branch-safe small-angle Taylor series near `R = I`
/// and Shepperd unit-quaternion extraction for finite angles up to `pi`.
fn d_so3_log(r: DMat3) -> DVec3 {
    // Axial vector a = 0.5 * [R21 - R12, R02 - R20, R10 - R01] = sin(theta) * n
    let a = [
        r[2][1].sub(r[1][2]).scale(0.5),
        r[0][2].sub(r[2][0]).scale(0.5),
        r[1][0].sub(r[0][1]).scale(0.5),
    ];
    let tr = r[0][0].add(r[1][1]).add(r[2][2]);
    let sin2 = dv_dot(a, a);
    // Smooth, zero-sqrt Taylor branch for small angles (theta < 1e-3, cos(theta) > 0)
    if tr.re > 2.999_999 && sin2.re < 1e-6 {
        // theta / sin(theta) = 1 + sin^2(theta)/6 + 3*sin^4(theta)/40
        let sin4 = sin2.mul(sin2);
        let factor = Dual::c(1.0)
            .add(sin2.scale(1.0 / 6.0))
            .add(sin4.scale(3.0 / 40.0));
        return dv_scale(a, factor);
    }

    // Shepperd's maximum-diagonal unit quaternion extraction (exact and non-singular up to pi)
    let (mut w, mut qx, mut qy, mut qz) =
        if tr.re >= r[0][0].re && tr.re >= r[1][1].re && tr.re >= r[2][2].re {
            let s = Dual::c(1.0).add(tr).sqrt().scale(2.0);
            let inv_s = Dual::c(1.0).div(s);
            (
                s.scale(0.25),
                r[2][1].sub(r[1][2]).mul(inv_s),
                r[0][2].sub(r[2][0]).mul(inv_s),
                r[1][0].sub(r[0][1]).mul(inv_s),
            )
        } else if r[0][0].re >= r[1][1].re && r[0][0].re >= r[2][2].re {
            let s = Dual::c(1.0)
                .add(r[0][0])
                .sub(r[1][1])
                .sub(r[2][2])
                .sqrt()
                .scale(2.0);
            let inv_s = Dual::c(1.0).div(s);
            (
                r[2][1].sub(r[1][2]).mul(inv_s),
                s.scale(0.25),
                r[0][1].add(r[1][0]).mul(inv_s),
                r[0][2].add(r[2][0]).mul(inv_s),
            )
        } else if r[1][1].re >= r[2][2].re {
            let s = Dual::c(1.0)
                .add(r[1][1])
                .sub(r[0][0])
                .sub(r[2][2])
                .sqrt()
                .scale(2.0);
            let inv_s = Dual::c(1.0).div(s);
            (
                r[0][2].sub(r[2][0]).mul(inv_s),
                r[0][1].add(r[1][0]).mul(inv_s),
                s.scale(0.25),
                r[1][2].add(r[2][1]).mul(inv_s),
            )
        } else {
            let s = Dual::c(1.0)
                .add(r[2][2])
                .sub(r[0][0])
                .sub(r[1][1])
                .sqrt()
                .scale(2.0);
            let inv_s = Dual::c(1.0).div(s);
            (
                r[1][0].sub(r[0][1]).mul(inv_s),
                r[0][2].add(r[2][0]).mul(inv_s),
                r[1][2].add(r[2][1]).mul(inv_s),
                s.scale(0.25),
            )
        };

    // Enforce shortest geodesic w >= 0 (theta in [0, pi])
    if w.re < 0.0 {
        w = w.neg();
        qx = qx.neg();
        qy = qy.neg();
        qz = qz.neg();
    }
    let qv = [qx, qy, qz];
    let vnorm = dv_norm(qv);
    if vnorm.re < 1e-12 {
        return dv_scale(qv, Dual::c(2.0));
    }
    let half_th = vnorm.atan2(w);
    let factor = half_th.scale(2.0).div(vnorm);
    dv_scale(qv, factor)
}

/// Left tangent operator `T_left(psi)` on `SO(3)` such that spatial spin satisfies
/// `S(delta_omega) = (delta R) R^T => delta_omega = T_left(psi) * delta_psi`.
fn d_so3_tangent_left(psi: DVec3) -> DMat3 {
    let p2 = dv_dot(psi, psi);
    let (c1, c2) = if p2.re < 1e-8 {
        let p4 = p2.mul(p2);
        let c1 = Dual::c(0.5)
            .sub(p2.scale(1.0 / 24.0))
            .add(p4.scale(1.0 / 720.0));
        let c2 = Dual::c(1.0 / 6.0)
            .sub(p2.scale(1.0 / 120.0))
            .add(p4.scale(1.0 / 5040.0));
        (c1, c2)
    } else {
        let p = p2.sqrt();
        let p3 = p2.mul(p);
        let c1 = Dual::c(1.0).sub(p.cos()).div(p2);
        let c2 = p.sub(p.sin()).div(p3);
        (c1, c2)
    };
    let s = dm_spin(psi);
    let s2 = dm_mul(s, s);
    let mut t = [[Dual::c(0.0); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let id = if i == j { Dual::c(1.0) } else { Dual::c(0.0) };
            t[i][j] = id.add(c1.mul(s[i][j])).add(c2.mul(s2[i][j]));
        }
    }
    t
}

/// Inverse left tangent operator `T_left^{-1}(theta)` on `SO(3)` mapping spatial spin
/// `delta_omega` to rotation-vector variation `delta_theta = T_left^{-1}(theta) * delta_omega`.
fn d_so3_inv_tangent_left(theta: DVec3) -> DMat3 {
    let th2 = dv_dot(theta, theta);
    let eta = if th2.re < 1e-8 {
        let th4 = th2.mul(th2);
        Dual::c(1.0 / 12.0)
            .add(th2.scale(1.0 / 720.0))
            .add(th4.scale(1.0 / 30240.0))
    } else {
        let th = th2.sqrt();
        let half = th.scale(0.5);
        // (1 - (th/2) * cos(th/2) / sin(th/2)) / th^2
        let cot_half = half.cos().div(half.sin());
        Dual::c(1.0).sub(half.mul(cot_half)).div(th2)
    };
    let s = dm_spin(theta);
    let s2 = dm_mul(s, s);
    let mut tinv = [[Dual::c(0.0); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let id = if i == j { Dual::c(1.0) } else { Dual::c(0.0) };
            tinv[i][j] = id.sub(s[i][j].scale(0.5)).add(eta.mul(s2[i][j]));
        }
    }
    tinv
}

/// Public `f64` Rodrigues exponential map `R = exp(S(theta))` on `SO(3)`.
pub fn so3_exp(theta: [f64; 3]) -> [[f64; 3]; 3] {
    let r = d_so3_exp(dv_c(theta));
    [
        [r[0][0].re, r[0][1].re, r[0][2].re],
        [r[1][0].re, r[1][1].re, r[1][2].re],
        [r[2][0].re, r[2][1].re, r[2][2].re],
    ]
}

/// Public `f64` `SO(3)` logarithm `theta = log(R)`.
pub fn so3_log(r: [[f64; 3]; 3]) -> [f64; 3] {
    let v = d_so3_log(dm_c(r));
    [v[0].re, v[1].re, v[2].re]
}

/// Rotates a `6N x 6N` global stiffness matrix `K_glob_0` into an element's initial orthonormal
/// frame `R_0` (columns `[e1, e2, e3]`): `K_loc = E_0^T * K_glob_0 * E_0`.
pub fn rotate_global_stiffness_to_local(
    k_glob: &[f64],
    n_nodes: usize,
    r0_cols: [[f64; 3]; 3],
) -> Vec<f64> {
    let ndof = 6 * n_nodes;
    debug_assert_eq!(k_glob.len(), ndof * ndof);
    let mut tmp = vec![0.0; ndof * ndof];
    // tmp = K_glob * E_0 (each 3-block column multiplied by R_0)
    for row in 0..ndof {
        let r_off = row * ndof;
        for blk in 0..(2 * n_nodes) {
            let c0 = 3 * blk;
            let k0 = k_glob[r_off + c0];
            let k1 = k_glob[r_off + c0 + 1];
            let k2 = k_glob[r_off + c0 + 2];
            for j in 0..3 {
                tmp[r_off + c0 + j] = k0 * r0_cols[0][j] + k1 * r0_cols[1][j] + k2 * r0_cols[2][j];
            }
        }
    }
    // out = E_0^T * tmp (each 3-block row multiplied by R_0^T)
    let mut out = vec![0.0; ndof * ndof];
    for blk in 0..(2 * n_nodes) {
        let r0_idx = 3 * blk;
        for col in 0..ndof {
            let t0 = tmp[r0_idx * ndof + col];
            let t1 = tmp[(r0_idx + 1) * ndof + col];
            let t2 = tmp[(r0_idx + 2) * ndof + col];
            for i in 0..3 {
                out[(r0_idx + i) * ndof + col] =
                    r0_cols[0][i] * t0 + r0_cols[1][i] * t1 + r0_cols[2][i] * t2;
            }
        }
    }
    // Enforce exact bitwise symmetry
    for i in 0..ndof {
        for j in (i + 1)..ndof {
            let avg = 0.5 * (out[i * ndof + j] + out[j * ndof + i]);
            out[i * ndof + j] = avg;
            out[j * ndof + i] = avg;
        }
    }
    out
}

/// Converts basis row-array `[e1, e2, e3]` (as stored in `ShellFrame.basis` or `BeamGeometry`)
/// into standard rotation matrix `R` whose columns are `[e1, e2, e3]`.
#[inline]
pub fn basis_rows_to_rotation_matrix(basis: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    [
        [basis[0][0], basis[1][0], basis[2][0]],
        [basis[0][1], basis[1][1], basis[2][1]],
        [basis[0][2], basis[1][2], basis[2][2]],
    ]
}

// ============================================================================
// Co-Rotational Frame Kinds & Unified Kinematics Engine
// ============================================================================

/// Specifies how the current element co-rotational frame `R_r(u)` and centroid `x_c` are
/// extracted from deformed nodal positions and rotations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CorotationalFrameKind {
    /// 2-node 3D Beam (`Line2`): Crisfield (1990) / Battini & Pacoste (2002) chord + mean
    /// cross-section `e2` axis (depends on both nodal translations and nodal rotations).
    BeamLine2,
    /// 3-node or 6-node triangular shell (`Tri3` / `Tri6`): corner triangle `(0, 1, 2)` frame
    /// matching `tri3_shell_geometry`.
    ShellTri,
    /// 4-node or 8-node quadrilateral shell (`Quad4` / `Quad8`): corner mean-plane `(0, 1, 2, 3)`
    /// frame matching `quad4_shell_geometry` / `quad8_shell_geometry`.
    ShellQuad,
}

/// Result of evaluating an Element-Independent Co-Rotational (EICR) beam or shell element.
#[derive(Debug, Clone)]
pub struct CorotationalEvalResult {
    /// Local deformational displacement/rotation vector `d_l` (`6 * n_nodes`).
    pub d_local: Vec<f64>,
    /// Local elastic internal force `f_l = K_l * d_l` (`6 * n_nodes`).
    pub f_local: Vec<f64>,
    /// Global variationally consistent internal force `f_int = J_d^T * f_l` (`6 * n_nodes`).
    pub f_int: Vec<f64>,
    /// Exact symmetric global consistent tangent `K_T = K_M + K_G` (`(6*n_nodes)^2`, row-major).
    pub k_tangent: Vec<f64>,
    /// Current co-rotational frame `R_r` (columns `[r1, r2, r3]`).
    pub r_current: [[f64; 3]; 3],
}

/// Helper: computes current co-rotational frame `R_r`, centroid `x_c`, and spin-fitter rows
/// `G` (`3 x 6n`) such that `delta_omega_r_loc = G * delta_u_glob` in dual arithmetic!
fn compute_corotational_frame_and_g(
    kind: CorotationalFrameKind,
    n_nodes: usize,
    x_ref: &[[f64; 3]],
    r0: [[f64; 3]; 3],
    u_dual: &[Dual],
) -> KernelResult<(DMat3, DVec3, Vec<[Dual; 3]>)> {
    let ndof = 6 * n_nodes;
    let mut x_cur = Vec::with_capacity(n_nodes);
    for a in 0..n_nodes {
        x_cur.push([
            Dual::c(x_ref[a][0]).add(u_dual[6 * a]),
            Dual::c(x_ref[a][1]).add(u_dual[6 * a + 1]),
            Dual::c(x_ref[a][2]).add(u_dual[6 * a + 2]),
        ]);
    }

    // g_cols[col] = [d(omega_r1)/du_col, d(omega_r2)/du_col, d(omega_r3)/du_col]
    let mut g_cols = vec![[Dual::c(0.0); 3]; ndof];

    match kind {
        CorotationalFrameKind::BeamLine2 => {
            debug_assert_eq!(n_nodes, 2);
            let dx = dv_sub(x_cur[1], x_cur[0]);
            let (r1, len) = dv_normalize(dx)?;
            let inv_len = Dual::c(1.0).div(len);

            let psi_a = [u_dual[3], u_dual[4], u_dual[5]];
            let psi_b = [u_dual[9], u_dual[10], u_dual[11]];
            let ra = d_so3_exp(psi_a);
            let rb = d_so3_exp(psi_b);
            let e2_0 = dv_c([r0[0][1], r0[1][1], r0[2][1]]);
            let qa = dm_mul_vec(ra, e2_0);
            let qb = dm_mul_vec(rb, e2_0);
            let q = dv_scale(dv_add(qa, qb), Dual::c(0.5));

            let (r3, _) = dv_normalize(dv_cross(r1, q))?;
            let r2 = dv_cross(r3, r1);
            let r_r = dm_from_cols(r1, r2, r3);

            // Local components of q, q_a, q_b in R_r
            let q1 = dv_dot(r1, q);
            let q2 = dv_dot(r2, q);
            if !q2.re.is_finite() || q2.re.abs() <= 1e-12 {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NegativeJacobian,
                    "Co-rotational beam cross-section axis became collinear with deformed chord",
                ));
            }
            let inv_q2 = Dual::c(1.0).div(q2);
            let q1a = dv_dot(r1, qa);
            let q2a = dv_dot(r2, qa);
            let q1b = dv_dot(r1, qb);
            let q2b = dv_dot(r2, qb);

            // Spin-fitter G wrt global translational variations delta_x_A, delta_x_B:
            //   delta_omega_r3 =  (1/L) * r2 · (dx_B - dx_A)
            //   delta_omega_r2 = -(1/L) * r3 · (dx_B - dx_A)
            //   delta_omega_r1 = (q1/q2) * delta_omega_r2
            //                  + (1/(2*q2)) * [q2a * dw_A1 - q1a * dw_A2 + q2b * dw_B1 - q1b * dw_B2]
            let eta = q1.mul(inv_q2);
            for k in 0..3 {
                let g3_b = r2[k].mul(inv_len);
                let g2_b = r3[k].mul(inv_len).neg();
                let g1_b = eta.mul(g2_b);
                g_cols[k] = [g1_b.neg(), g2_b.neg(), g3_b.neg()];
                g_cols[6 + k] = [g1_b, g2_b, g3_b];
            }

            // Rotational contributions to delta_omega_r1 via dw_loc = R_r^T * T_left(psi) * dpsi
            let t_a = dm_mul(dm_transpose(r_r), d_so3_tangent_left(psi_a));
            let t_b = dm_mul(dm_transpose(r_r), d_so3_tangent_left(psi_b));
            let half_inv_q2 = inv_q2.scale(0.5);
            for k in 0..3 {
                let ga1 = half_inv_q2.mul(q2a.mul(t_a[0][k]).sub(q1a.mul(t_a[1][k])));
                let gb1 = half_inv_q2.mul(q2b.mul(t_b[0][k]).sub(q1b.mul(t_b[1][k])));
                g_cols[3 + k][0] = ga1;
                g_cols[9 + k][0] = gb1;
            }

            let xc = dv_scale(dv_add(x_cur[0], x_cur[1]), Dual::c(0.5));
            Ok((r_r, xc, g_cols))
        }
        CorotationalFrameKind::ShellTri => {
            debug_assert!(n_nodes == 3 || n_nodes == 6);
            let v1 = dv_sub(x_cur[1], x_cur[0]);
            let v2 = dv_sub(x_cur[2], x_cur[0]);
            let (r3, _) = dv_normalize(dv_cross(v1, v2))?;
            let (r1, l1) = dv_normalize(v1)?;
            let r2 = dv_cross(r3, r1);
            let r_r = dm_from_cols(r1, r2, r3);

            let v2_1 = dv_dot(r1, v2);
            let v2_2 = dv_dot(r2, v2);
            if !v2_2.re.is_finite() || v2_2.re.abs() <= 1e-14 {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NegativeJacobian,
                    "Degenerate co-rotational Tri shell frame height",
                ));
            }
            let inv_l1 = Dual::c(1.0).div(l1);
            let inv_h2 = Dual::c(1.0).div(v2_2);

            // dv1 = dx1 - dx0, dv2 = dx2 - dx0
            // omega_r3 =  (1/l1) r2 · dv1
            // omega_r2 = -(1/l1) r3 · dv1
            // omega_r1 =  (1/v2_2) (r3 · dv2 + v2_1 * omega_r2)
            for k in 0..3 {
                // Node 1 contribution (from dv1 = +dx1)
                let w3_1 = r2[k].mul(inv_l1);
                let w2_1 = r3[k].mul(inv_l1).neg();
                let w1_1 = v2_1.mul(w2_1).mul(inv_h2);
                g_cols[6 + k] = [w1_1, w2_1, w3_1];

                // Node 2 contribution (from dv2 = +dx2)
                let w1_2 = r3[k].mul(inv_h2);
                g_cols[12 + k] = [w1_2, Dual::c(0.0), Dual::c(0.0)];

                // Node 0 contribution (from dv1 = -dx0, dv2 = -dx0)
                g_cols[k] = [w1_1.add(w1_2).neg(), w2_1.neg(), w3_1.neg()];
            }

            let xc = dv_scale(dv_add(dv_add(x_cur[0], x_cur[1]), x_cur[2]), Dual::c(1.0 / 3.0));
            Ok((r_r, xc, g_cols))
        }
        CorotationalFrameKind::ShellQuad => {
            debug_assert!(n_nodes == 4 || n_nodes == 8);
            // Exact match to `quad4_shell_geometry` / `quad8_shell_geometry`:
            // v1 = 0.5 * ((x1 + x2) - (x0 + x3))
            // v2 = 0.5 * ((x2 + x3) - (x0 + x1))
            let v1 = dv_scale(
                dv_sub(dv_add(x_cur[1], x_cur[2]), dv_add(x_cur[0], x_cur[3])),
                Dual::c(0.5),
            );
            let v2 = dv_scale(
                dv_sub(dv_add(x_cur[2], x_cur[3]), dv_add(x_cur[0], x_cur[1])),
                Dual::c(0.5),
            );
            let (r3, _) = dv_normalize(dv_cross(v1, v2))?;
            // Note: r3 is strictly orthogonal to both v1 and v2!
            let (r1, v1_1) = dv_normalize(v1)?;
            let r2 = dv_cross(r3, r1);
            let r_r = dm_from_cols(r1, r2, r3);

            let v2_1 = dv_dot(r1, v2);
            let v2_2 = dv_dot(r2, v2);
            if !v2_2.re.is_finite() || v2_2.re.abs() <= 1e-14 {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NegativeJacobian,
                    "Degenerate co-rotational Quad shell frame height",
                ));
            }
            let inv_v11 = Dual::c(1.0).div(v1_1);
            let inv_v22 = Dual::c(1.0).div(v2_2);

            // Coefficients of dx_a in v1 and v2 for corners a in 0..4:
            const C1: [f64; 4] = [-0.5, 0.5, 0.5, -0.5];
            const C2: [f64; 4] = [-0.5, -0.5, 0.5, 0.5];
            for a in 0..4 {
                for k in 0..3 {
                    let w3 = r2[k].scale(C1[a]).mul(inv_v11);
                    let w2 = r3[k].scale(C1[a]).mul(inv_v11).neg();
                    let w1 = r3[k].scale(C2[a]).add(v2_1.mul(w2)).mul(inv_v22);
                    g_cols[6 * a + k] = [w1, w2, w3];
                }
            }

            let xc = dv_scale(
                dv_add(dv_add(x_cur[0], x_cur[1]), dv_add(x_cur[2], x_cur[3])),
                Dual::c(0.25),
            );
            Ok((r_r, xc, g_cols))
        }
    }
}

/// Evaluates `g(u) = J_d(u)^T * f_l` for a fixed local force vector `f_l` in dual arithmetic.
///
/// Used both at `du = 0` to compute exact `f_int = J_d^T * f_l` AND with unit dual seeds to
/// extract exact machine-precision columns of the geometric stiffness `K_G = ∂(J_d^T f_l)/∂u`!
fn eval_j_transpose_fl_dual(
    kind: CorotationalFrameKind,
    n_nodes: usize,
    x_ref: &[[f64; 3]],
    r0: [[f64; 3]; 3],
    u_dual: &[Dual],
    f_l: &[f64],
) -> KernelResult<Vec<Dual>> {
    let ndof = 6 * n_nodes;
    let (r_r, xc, g_cols) = compute_corotational_frame_and_g(kind, n_nodes, x_ref, r0, u_dual)?;
    let r0_d = dm_c(r0);
    let r_rt = dm_transpose(r_r);

    // Centroid weights for x_c = sum_a w_a x_a
    let mut xc_weights = vec![0.0; n_nodes];
    match kind {
        CorotationalFrameKind::BeamLine2 => {
            xc_weights[0] = 0.5;
            xc_weights[1] = 0.5;
        }
        CorotationalFrameKind::ShellTri => {
            xc_weights[0] = 1.0 / 3.0;
            xc_weights[1] = 1.0 / 3.0;
            xc_weights[2] = 1.0 / 3.0;
        }
        CorotationalFrameKind::ShellQuad => {
            xc_weights[0] = 0.25;
            xc_weights[1] = 0.25;
            xc_weights[2] = 0.25;
            xc_weights[3] = 0.25;
        }
    }

    let mut out = vec![Dual::c(0.0); ndof];
    // Accumulator for moment conjugate to local frame spin delta_omega_r_loc:
    //   m_r = Σ_a [ (S(x_bar_a))^T f_la - m_tilde_a ] = Σ_a [ -x_bar_a × f_la - m_tilde_a ]
    let mut m_r = [Dual::c(0.0); 3];
    // Accumulator for translational resultant conjugate to delta_x_c:
    //   f_c_glob = Σ_a (R_r * f_la)
    let mut f_c_glob = [Dual::c(0.0); 3];

    for a in 0..n_nodes {
        let xa = [
            Dual::c(x_ref[a][0]).add(u_dual[6 * a]),
            Dual::c(x_ref[a][1]).add(u_dual[6 * a + 1]),
            Dual::c(x_ref[a][2]).add(u_dual[6 * a + 2]),
        ];
        let x_bar_a = dm_mul_vec(r_rt, dv_sub(xa, xc));

        let f_la = dv_c([f_l[6 * a], f_l[6 * a + 1], f_l[6 * a + 2]]);
        let m_la = dv_c([f_l[6 * a + 3], f_l[6 * a + 4], f_l[6 * a + 5]]);

        // 1. Direct translation contribution: f_glob_a = R_r * f_la
        let f_glob_a = dm_mul_vec(r_r, f_la);
        for k in 0..3 {
            out[6 * a + k] = out[6 * a + k].add(f_glob_a[k]);
            f_c_glob[k] = f_c_glob[k].add(f_glob_a[k]);
        }

        // Frame-spin translation torque: S(x_bar_a)^T * f_la = -x_bar_a × f_la = f_la × x_bar_a
        let torque_a = dv_cross(f_la, x_bar_a);
        m_r = dv_add(m_r, torque_a);

        // 2. Rotational contribution:
        //    delta_theta_bar_a = T_left^{-1}(theta_bar_a) * (R_r^T T_left(psi_a) dpsi_a - dw_r_loc)
        //    m_tilde_a = (T_left^{-1}(theta_bar_a))^T * m_la
        //    m_psi_a   = T_left(psi_a)^T * R_r * m_tilde_a
        let psi_a = [u_dual[6 * a + 3], u_dual[6 * a + 4], u_dual[6 * a + 5]];
        let r_tot_a = dm_mul(d_so3_exp(psi_a), r0_d);
        let r_bar_a = dm_mul(r_rt, r_tot_a);
        let th_bar_a = d_so3_log(r_bar_a);

        let tinv_a = d_so3_inv_tangent_left(th_bar_a);
        let m_tilde_a = dm_transpose_mul_vec(tinv_a, m_la);

        let t_psi_a = d_so3_tangent_left(psi_a);
        let m_spin_glob_a = dm_mul_vec(r_r, m_tilde_a);
        let m_psi_a = dm_transpose_mul_vec(t_psi_a, m_spin_glob_a);
        for k in 0..3 {
            out[6 * a + 3 + k] = out[6 * a + 3 + k].add(m_psi_a[k]);
        }
        m_r = dv_sub(m_r, m_tilde_a);
    }

    // Subtract centroid translation coupling: -w_a * f_c_glob
    for a in 0..n_nodes {
        let w = xc_weights[a];
        if w != 0.0 {
            for k in 0..3 {
                out[6 * a + k] = out[6 * a + k].sub(f_c_glob[k].scale(w));
            }
        }
    }

    // Add frame-spin projector contribution: G^T * m_r
    for col in 0..ndof {
        let g = g_cols[col];
        let contrib = g[0].mul(m_r[0]).add(g[1].mul(m_r[1])).add(g[2].mul(m_r[2]));
        out[col] = out[col].add(contrib);
    }

    Ok(out)
}

/// Evaluates an Element-Independent Co-Rotational (EICR) beam or shell element with `n_nodes`
/// nodes (`6 * n_nodes` DOFs), reference coordinates `x_ref`, initial frame `r0` (columns
/// `[e1, e2, e3]`), precomputed local small-strain stiffness `k_local` (`(6n)^2` row-major),
/// and current global displacement/rotation vector `u_elem` (`6n`).
pub fn eval_corotational_element(
    kind: CorotationalFrameKind,
    x_ref: &[[f64; 3]],
    r0: [[f64; 3]; 3],
    k_local: &[f64],
    u_elem: &[f64],
) -> KernelResult<CorotationalEvalResult> {
    let n_nodes = x_ref.len();
    let ndof = 6 * n_nodes;
    debug_assert_eq!(u_elem.len(), ndof);
    debug_assert_eq!(k_local.len(), ndof * ndof);

    let u_c: Vec<Dual> = u_elem.iter().map(|&v| Dual::c(v)).collect();
    let (r_r_d, xc_d, g_cols_d) = compute_corotational_frame_and_g(kind, n_nodes, x_ref, r0, &u_c)?;
    let r_r = [
        [r_r_d[0][0].re, r_r_d[0][1].re, r_r_d[0][2].re],
        [r_r_d[1][0].re, r_r_d[1][1].re, r_r_d[1][2].re],
        [r_r_d[2][0].re, r_r_d[2][1].re, r_r_d[2][2].re],
    ];
    let r_rt_d = dm_transpose(r_r_d);
    let r0_d = dm_c(r0);

    // Reference centroid X_c and local reference coordinates X_bar_a = R_0^T (X_a - X_c)
    let mut xc_weights = vec![0.0; n_nodes];
    match kind {
        CorotationalFrameKind::BeamLine2 => {
            xc_weights[0] = 0.5;
            xc_weights[1] = 0.5;
        }
        CorotationalFrameKind::ShellTri => {
            xc_weights[0] = 1.0 / 3.0;
            xc_weights[1] = 1.0 / 3.0;
            xc_weights[2] = 1.0 / 3.0;
        }
        CorotationalFrameKind::ShellQuad => {
            xc_weights[0] = 0.25;
            xc_weights[1] = 0.25;
            xc_weights[2] = 0.25;
            xc_weights[3] = 0.25;
        }
    }
    let mut x_ref_c = [0.0; 3];
    for a in 0..n_nodes {
        for k in 0..3 {
            x_ref_c[k] += xc_weights[a] * x_ref[a][k];
        }
    }

    // 1. Compute local deformational vector d_l and analytical Jacobian J_d = ∂d_l / ∂u_glob
    let mut d_local = vec![0.0; ndof];
    let mut j_d = vec![0.0; ndof * ndof]; // row-major (ndof x ndof)

    for a in 0..n_nodes {
        // Local reference coords X_bar_a = R_0^T (X_a - X_ref_c)
        let dx_ref = [
            x_ref[a][0] - x_ref_c[0],
            x_ref[a][1] - x_ref_c[1],
            x_ref[a][2] - x_ref_c[2],
        ];
        let x_bar_ref = [
            r0[0][0] * dx_ref[0] + r0[1][0] * dx_ref[1] + r0[2][0] * dx_ref[2],
            r0[0][1] * dx_ref[0] + r0[1][1] * dx_ref[1] + r0[2][1] * dx_ref[2],
            r0[0][2] * dx_ref[0] + r0[1][2] * dx_ref[1] + r0[2][2] * dx_ref[2],
        ];

        // Current local coords x_bar_a = R_r^T (x_a - x_c)
        let xa = [
            x_ref[a][0] + u_elem[6 * a],
            x_ref[a][1] + u_elem[6 * a + 1],
            x_ref[a][2] + u_elem[6 * a + 2],
        ];
        let dx_cur = [xa[0] - xc_d[0].re, xa[1] - xc_d[1].re, xa[2] - xc_d[2].re];
        let x_bar_cur = [
            r_r[0][0] * dx_cur[0] + r_r[1][0] * dx_cur[1] + r_r[2][0] * dx_cur[2],
            r_r[0][1] * dx_cur[0] + r_r[1][1] * dx_cur[1] + r_r[2][1] * dx_cur[2],
            r_r[0][2] * dx_cur[0] + r_r[1][2] * dx_cur[1] + r_r[2][2] * dx_cur[2],
        ];
        for k in 0..3 {
            d_local[6 * a + k] = x_bar_cur[k] - x_bar_ref[k];
        }

        // Local deformational rotation theta_bar_a = log(R_r^T exp(S(psi_a)) R_0)
        let psi_a = dv_c([u_elem[6 * a + 3], u_elem[6 * a + 4], u_elem[6 * a + 5]]);
        let r_tot_a = dm_mul(d_so3_exp(psi_a), r0_d);
        let r_bar_a = dm_mul(r_rt_d, r_tot_a);
        let th_bar_a = d_so3_log(r_bar_a);
        for k in 0..3 {
            d_local[6 * a + 3 + k] = th_bar_a[k].re;
        }

        // Fill rows [6*a .. 6*a+3] of J_d:
        //   δu_bar_a = R_r^T (δx_a - Σ_b w_b δx_b) + S(x_bar_cur) G δu
        for i in 0..3 {
            let row = (6 * a + i) * ndof;
            // Direct δx_a
            for k in 0..3 {
                j_d[row + 6 * a + k] += r_r[k][i];
            }
            // Centroid -Σ_b w_b δx_b
            for b in 0..n_nodes {
                let wb = xc_weights[b];
                if wb != 0.0 {
                    for k in 0..3 {
                        j_d[row + 6 * b + k] -= wb * r_r[k][i];
                    }
                }
            }
        }
        // S(x_bar_cur) * G:
        let sx = [
            [0.0, -x_bar_cur[2], x_bar_cur[1]],
            [x_bar_cur[2], 0.0, -x_bar_cur[0]],
            [-x_bar_cur[1], x_bar_cur[0], 0.0],
        ];
        for col in 0..ndof {
            let g = [g_cols_d[col][0].re, g_cols_d[col][1].re, g_cols_d[col][2].re];
            for i in 0..3 {
                j_d[(6 * a + i) * ndof + col] +=
                    sx[i][0] * g[0] + sx[i][1] * g[1] + sx[i][2] * g[2];
            }
        }

        // Fill rows [6*a+3 .. 6*a+6] of J_d:
        //   δtheta_bar_a = T_left^{-1}(theta_bar_a) * (R_r^T T_left(psi_a) δpsi_a - G δu)
        let tinv_d = d_so3_inv_tangent_left(th_bar_a);
        let t_psi_d = d_so3_tangent_left(psi_a);
        let m_rot_d = dm_mul(tinv_d, dm_mul(r_rt_d, t_psi_d));
        for i in 0..3 {
            let row = (6 * a + 3 + i) * ndof;
            for k in 0..3 {
                j_d[row + 6 * a + 3 + k] += m_rot_d[i][k].re;
            }
            for col in 0..ndof {
                let g = [g_cols_d[col][0].re, g_cols_d[col][1].re, g_cols_d[col][2].re];
                j_d[row + col] -=
                    tinv_d[i][0].re * g[0] + tinv_d[i][1].re * g[1] + tinv_d[i][2].re * g[2];
            }
        }
    }

    // 2. Local elastic internal force f_l = K_l * d_l
    let mut f_local = vec![0.0; ndof];
    for i in 0..ndof {
        let mut s = 0.0;
        let row = i * ndof;
        for j in 0..ndof {
            s += k_local[row + j] * d_local[j];
        }
        f_local[i] = s;
    }

    // 3. Global internal force f_int = J_d^T * f_l
    let mut f_int = vec![0.0; ndof];
    for j in 0..ndof {
        let mut s = 0.0;
        for i in 0..ndof {
            s += j_d[i * ndof + j] * f_local[i];
        }
        f_int[j] = s;
    }

    // 4. Material consistent tangent K_M = J_d^T * K_l * J_d
    let mut tmp = vec![0.0; ndof * ndof];
    for i in 0..ndof {
        let k_row = i * ndof;
        let t_row = i * ndof;
        for j in 0..ndof {
            let mut s = 0.0;
            for m in 0..ndof {
                s += k_local[k_row + m] * j_d[m * ndof + j];
            }
            tmp[t_row + j] = s;
        }
    }
    let mut k_tangent = vec![0.0; ndof * ndof];
    for i in 0..ndof {
        for j in 0..ndof {
            let mut s = 0.0;
            for m in 0..ndof {
                s += j_d[m * ndof + i] * tmp[m * ndof + j];
            }
            k_tangent[i * ndof + j] = s;
        }
    }

    // 5. Exact machine-precision geometric tangent K_G = ∂(J_d(u)^T * f_l_const) / ∂u
    //    via branch-safe forward-mode dual numbers (zero FD cancellation, zero step tuning!).
    let mut u_seed = u_c;
    for col in 0..ndof {
        u_seed[col].du = 1.0;
        let dg = eval_j_transpose_fl_dual(kind, n_nodes, x_ref, r0, &u_seed, &f_local)?;
        u_seed[col].du = 0.0;
        for row in 0..ndof {
            k_tangent[row * ndof + col] += dg[row].du;
        }
    }

    // Symmetrize bitwise (conservative gradient Hessian is symmetric to machine precision)
    for i in 0..ndof {
        for j in (i + 1)..ndof {
            let avg = 0.5 * (k_tangent[i * ndof + j] + k_tangent[j * ndof + i]);
            k_tangent[i * ndof + j] = avg;
            k_tangent[j * ndof + i] = avg;
        }
    }

    Ok(CorotationalEvalResult {
        d_local,
        f_local,
        f_int,
        k_tangent,
        r_current: r_r,
    })
}

/// Rotates a local deformational vector `d_local` (`6n`) back into the element's initial global
/// coordinate system (`u_eff = E_0 * d_local`) so existing small-strain stress recovery routines
/// (`beam_recover_with_thermal`, `*_shell_recover_with_thermal`) recover exact co-rotational
/// local stresses with zero rigid-body contamination.
pub fn local_deformation_to_initial_global(
    d_local: &[f64],
    n_nodes: usize,
    r0_cols: [[f64; 3]; 3],
) -> Vec<f64> {
    let mut out = vec![0.0; 6 * n_nodes];
    for blk in 0..(2 * n_nodes) {
        let base = 3 * blk;
        let v0 = d_local[base];
        let v1 = d_local[base + 1];
        let v2 = d_local[base + 2];
        for i in 0..3 {
            out[base + i] = r0_cols[i][0] * v0 + r0_cols[i][1] * v1 + r0_cols[i][2] * v2;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::beam::{beam_geometry, beam_global_stiffness, BeamMaterial, BeamProperties};
    use crate::shell::{
        quad4_shell_geometry, quad4_shell_stiffness, quad8_shell_geometry, quad8_shell_stiffness,
        tri3_shell_geometry, tri3_shell_stiffness, tri6_shell_geometry, tri6_shell_stiffness,
        ShellConstitutive,
    };

    fn test_shell_mat() -> ShellConstitutive {
        let e = 210e9;
        let nu = 0.3;
        let t = 0.02;
        let c = e / (1.0 - nu * nu);
        let g = e / (2.0 * (1.0 + nu));
        let cm = [[c, c * nu, 0.0], [c * nu, c, 0.0], [0.0, 0.0, g]];
        let dm = cm.map(|r| r.map(|v| v * t));
        let db = cm.map(|r| r.map(|v| v * t * t * t / 12.0));
        let ds = [[(5.0 / 6.0) * g * t, 0.0], [0.0, (5.0 / 6.0) * g * t]];
        ShellConstitutive {
            thickness: t,
            has_membrane: true,
            has_bending: true,
            has_coupling: false,
            is_composite: false,
            c_m: cm,
            d_m: dm,
            c_b: cm,
            d_b: db,
            d_mb: [[0.0; 3]; 3],
            d_s: Some(ds),
            a_alpha: [0.0; 3],
            b_alpha: [0.0; 3],
            d_alpha: [0.0; 3],
            n_th_tref_offset: [0.0; 3],
            m_th_tref_offset: [0.0; 3],
            alpha_m: [0.0; 3],
            alpha_b: [0.0; 3],
            tref_m: 0.0,
            tref_b: 0.0,
            g_ref: g,
            k6rot: 100.0,
            z1: -0.5 * t,
            z2: 0.5 * t,
            z_offset: 0.0,
            quad4_formulation: Default::default(),
        }
    }

    fn verify_corotational_element(
        name: &str,
        kind: CorotationalFrameKind,
        x_ref: &[[f64; 3]],
        r0: [[f64; 3]; 3],
        k_loc: &[f64],
        u_large: &[f64],
    ) {
        let n_nodes = x_ref.len();
        let ndof = 6 * n_nodes;

        // 1. Exact zero straining under arbitrary 3D finite rigid-body motion (135° rotation + shift)
        let axis: [f64; 3] = [1.0, 2.0, -3.0];
        let an = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let ang = 2.356_194_490_192_345; // 135 degrees
        let psi_rbm = [ang * axis[0] / an, ang * axis[1] / an, ang * axis[2] / an];
        let q = so3_exp(psi_rbm);
        let shift = [3.7, -2.4, 5.1];
        let mut u_rbm = vec![0.0; ndof];
        for a in 0..n_nodes {
            let xr = x_ref[a];
            for i in 0..3 {
                let qx = q[i][0] * xr[0] + q[i][1] * xr[1] + q[i][2] * xr[2];
                u_rbm[6 * a + i] = qx + shift[i] - xr[i];
                u_rbm[6 * a + 3 + i] = psi_rbm[i];
            }
        }
        let res_rbm = eval_corotational_element(kind, x_ref, r0, k_loc, &u_rbm).unwrap();
        let f_rbm_norm = res_rbm.f_int.iter().map(|v| v * v).sum::<f64>().sqrt();
        let d_rbm_norm = res_rbm.d_local.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            d_rbm_norm < 1e-12,
            "{name}: non-zero local deformation under 135° rigid rotation: {d_rbm_norm:.3e}"
        );
        assert!(
            f_rbm_norm < 1e-4,
            "{name}: non-zero internal force under 135° rigid rotation: {f_rbm_norm:.3e}"
        );

        // 2. Exact tangent verification vs central FD at BOTH u = 0 and large 3D deformed u_large
        for (label, u_vec) in [("u=0", vec![0.0; ndof]), ("u_large", u_large.to_vec())] {
            let res = eval_corotational_element(kind, x_ref, r0, k_loc, &u_vec).unwrap();
            let h = 1e-7;
            let mut k_fd = vec![0.0; ndof * ndof];
            let mut u_p = u_vec.clone();
            let mut u_m = u_vec.clone();
            for col in 0..ndof {
                u_p[col] = u_vec[col] + h;
                u_m[col] = u_vec[col] - h;
                let fp = eval_corotational_element(kind, x_ref, r0, k_loc, &u_p)
                    .unwrap()
                    .f_int;
                let fm = eval_corotational_element(kind, x_ref, r0, k_loc, &u_m)
                    .unwrap()
                    .f_int;
                u_p[col] = u_vec[col];
                u_m[col] = u_vec[col];
                for row in 0..ndof {
                    k_fd[row * ndof + col] = (fp[row] - fm[row]) / (2.0 * h);
                }
            }
            let diff = res
                .k_tangent
                .iter()
                .zip(k_fd.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let norm = k_fd.iter().map(|b| b * b).sum::<f64>().sqrt().max(1.0);
            let rel = diff / norm;
            assert!(
                rel < 1e-6,
                "{name} ({label}): consistent tangent FD mismatch rel = {rel:.3e}"
            );

            // Also verify FD tangent itself is symmetric (confirms f_int is conservative gradient!)
            let mut asym = 0.0;
            for i in 0..ndof {
                for j in (i + 1)..ndof {
                    asym += (k_fd[i * ndof + j] - k_fd[j * ndof + i]).powi(2);
                }
            }
            let asym_rel = asym.sqrt() / norm;
            assert!(
                asym_rel < 1e-6,
                "{name} ({label}): f_int Jacobian asymmetry = {asym_rel:.3e}"
            );
        }
    }

    #[test]
    fn so3_exp_log_roundtrip_across_full_range() {
        let angles = [0.0, 1e-10, 1e-5, 0.3, 1.57, 3.05, 3.14159];
        let axis = [0.2672612419124244, -0.5345224838248488, 0.8017837257372732];
        for &ang in &angles {
            let th = [ang * axis[0], ang * axis[1], ang * axis[2]];
            let r = so3_exp(th);
            let th_back = so3_log(r);
            let r_back = so3_exp(th_back);
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (r[i][j] - r_back[i][j]).abs() < 1e-12,
                        "SO(3) roundtrip failed at ang={ang}"
                    );
                }
            }
        }
    }

    #[test]
    fn corotational_beam_and_all_shells_pass_rbm_and_exact_tangent_fd() {
        // 1. 3D Beam (`Line2`) at large 3D bend + twist + 120° rotation
        let x_beam = [[0.0, 0.0, 0.0], [1.2, 0.3, -0.2]];
        let bgeom = beam_geometry(&x_beam, [0.0, 1.0, 0.0], [0.0; 3], [0.0; 3], 0, 0, None, None)
            .unwrap();
        let bmat = BeamMaterial { e: 210e9, g: 80.77e9 };
        let bprop = BeamProperties {
            area: 0.01,
            i1: 1e-5,
            i2: 2e-5,
            j: 1.5e-5,
            i12: 2e-6,
            k1: Some(0.833),
            k2: Some(0.833),
            nsm: 0.0,
            neutral_axis_offset_a: [0.0; 2],
            neutral_axis_offset_b: [0.0; 2],
        };
        let kg_beam = beam_global_stiffness(&bgeom, bmat, bprop);
        let kg_flat: Vec<f64> = kg_beam.iter().flat_map(|r| r.iter().copied()).collect();
        let r0_beam = basis_rows_to_rotation_matrix([bgeom.e1, bgeom.e2, bgeom.e3]);
        let kl_beam = rotate_global_stiffness_to_local(&kg_flat, 2, r0_beam);
        let u_beam = [
            0.05, -0.02, 0.03, 0.4, -0.8, 1.5, -0.35, 0.72, 0.18, 0.65, -0.6, 2.25,
        ];
        verify_corotational_element(
            "Line2-Beam",
            CorotationalFrameKind::BeamLine2,
            &x_beam,
            r0_beam,
            &kl_beam,
            &u_beam,
        );

        let smat = test_shell_mat();

        // 2. Tri3 shell
        let x_tri3 = [[0.0, 0.0, 0.0], [1.0, 0.1, 0.0], [0.2, 0.9, 0.1]];
        let g_tri3 = tri3_shell_geometry(&x_tri3, None, None).unwrap();
        let k_tri3: Vec<f64> = tri3_shell_stiffness(&g_tri3, &smat)
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let r0_tri3 = basis_rows_to_rotation_matrix(g_tri3.frame.basis);
        let kl_tri3 = rotate_global_stiffness_to_local(&k_tri3, 3, r0_tri3);
        let u_tri3 = [
            0.02, -0.01, 0.03, 0.3, -0.6, 0.9, -0.25, 0.55, 0.41, 0.38, -0.52, 1.05, -0.45, 0.20,
            0.62, 0.22, -0.71, 0.98,
        ];
        verify_corotational_element(
            "Tri3-Shell",
            CorotationalFrameKind::ShellTri,
            &x_tri3,
            r0_tri3,
            &kl_tri3,
            &u_tri3,
        );

        // 3. Quad4 shell
        let x_q4 = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.1, 0.95, 0.02],
            [0.05, 1.0, 0.0],
        ];
        let g_q4 = quad4_shell_geometry(&x_q4, None, None).unwrap();
        let k_q4: Vec<f64> = quad4_shell_stiffness(&g_q4, &smat)
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let r0_q4 = basis_rows_to_rotation_matrix(g_q4.frame.basis);
        let kl_q4 = rotate_global_stiffness_to_local(&k_q4, 4, r0_q4);
        let u_q4 = [
            0.01, 0.02, -0.01, 0.25, -0.8, 0.4, -0.30, 0.45, 0.55, 0.32, -0.75, 0.48, -0.42, 0.38,
            0.65, 0.28, -0.85, 0.52, -0.15, 0.05, 0.12, 0.20, -0.82, 0.44,
        ];
        verify_corotational_element(
            "Quad4-Shell",
            CorotationalFrameKind::ShellQuad,
            &x_q4,
            r0_q4,
            &kl_q4,
            &u_q4,
        );

        // 4. Tri6 shell
        let x_t6 = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.0, 0.02],
            [0.5, 0.5, 0.03],
            [0.0, 0.5, 0.01],
        ];
        let g_t6 = tri6_shell_geometry(&x_t6, None, None).unwrap();
        let k_t6: Vec<f64> = tri6_shell_stiffness(&g_t6, &smat)
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let r0_t6 = basis_rows_to_rotation_matrix(g_t6.frame.basis);
        let kl_t6 = rotate_global_stiffness_to_local(&k_t6, 6, r0_t6);
        let mut u_t6 = vec![0.0; 36];
        for a in 0..6 {
            u_t6[6 * a] = -0.15 * x_t6[a][0] + 0.03 * (a as f64);
            u_t6[6 * a + 1] = 0.22 * x_t6[a][0] - 0.10 * x_t6[a][1];
            u_t6[6 * a + 2] = 0.35 * x_t6[a][0] + 0.25 * x_t6[a][1];
            u_t6[6 * a + 3] = 0.25 + 0.02 * (a as f64);
            u_t6[6 * a + 4] = -0.45 + 0.03 * (a as f64);
            u_t6[6 * a + 5] = 0.30 - 0.01 * (a as f64);
        }
        verify_corotational_element(
            "Tri6-Shell",
            CorotationalFrameKind::ShellTri,
            &x_t6,
            r0_t6,
            &kl_t6,
            &u_t6,
        );

        // 5. Quad8 shell
        let x_q8 = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 0.5, 0.0],
        ];
        let g_q8 = quad8_shell_geometry(&x_q8, None, None).unwrap();
        let k_q8: Vec<f64> = quad8_shell_stiffness(&g_q8, &smat)
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let r0_q8 = basis_rows_to_rotation_matrix(g_q8.frame.basis);
        let kl_q8 = rotate_global_stiffness_to_local(&k_q8, 8, r0_q8);
        let mut u_q8 = vec![0.0; 48];
        for a in 0..8 {
            u_q8[6 * a] = -0.20 * x_q8[a][0] + 0.01 * (a as f64);
            u_q8[6 * a + 1] = 0.15 * x_q8[a][0] - 0.12 * x_q8[a][1];
            u_q8[6 * a + 2] = 0.42 * x_q8[a][0] + 0.18 * x_q8[a][1];
            u_q8[6 * a + 3] = 0.18 + 0.02 * (a as f64);
            u_q8[6 * a + 4] = -0.52 + 0.02 * (a as f64);
            u_q8[6 * a + 5] = 0.24 - 0.01 * (a as f64);
        }
        verify_corotational_element(
            "Quad8-Shell",
            CorotationalFrameKind::ShellQuad,
            &x_q8,
            r0_q8,
            &kl_q8,
            &u_q8,
        );
    }
}
