//! 3D 6-DOF linear & quadratic bending shell element formulations:
//! - `Quad4`: MITC4 (Bathe & Dvorkin 1985) Mindlin-Reissner / Kirchhoff shell with Hughes-Brezzi
//!   relative drilling stabilization (`PARAM,K6ROT`) and exact rigid-link warping & `ZOFFS` projection.
//! - `Tri3`: DKT (Batoz, Bathe & Ho 1980) Kirchhoff / DST (Batoz & Lardeur 1989) Mindlin-Reissner
//!   shell with CST membrane, exact 3-point relative drilling stabilization, and `ZOFFS` projection.
//! - `Quad8`: 8-node Mindlin-Reissner serendipity shell (3×3 membrane/bending/drilling + 2×2
//!   reduced transverse shear) with rigid-link warping & `ZOFFS` projection.
//!
//! ## Right-Hand Rule Rotation & Strain Convention
//! In each element's local orthonormal right-handed frame `(e1, e2, e3)` (`e1 × e2 = e3`):
//! - Nodal DOFs: `[u, v, w, θ_x, θ_y, θ_z]` (local `[Tx, Ty, Tz, Rx, Ry, Rz]`).
//! - Kinematics: `u(z) = u_0 + z θ_y`, `v(z) = v_0 - z θ_x`, `w(z) = w_0`.
//! - Membrane strain: `ε_m = [u_0,x, v_0,y, u_0,y + v_0,x]^T`.
//! - Curvature: `κ = [θ_y,x, -θ_x,y, θ_y,y - θ_x,x]^T` so `ε(z) = ε_m + z κ`.
//! - Transverse shear: `γ = [w,x + θ_y, w,y - θ_x]^T`.
//! - Relative drilling rotation: `ω_drill = θ_z - 0.5 * (v_0,x - u_0,y)`.

mod curved;
mod mitc8;
pub(crate) use mitc8::Mitc8;
pub use curved::{
    tri6_shell_body_forces, tri6_shell_geometry, tri6_shell_recover,
    tri6_shell_recover_with_thermal, tri6_shell_stiffness, tri6_shell_surface_traction,
    tri6_shell_thermal_loads, Tri6ShellGeometry,
};

use std::collections::BTreeMap;

use kernel::telemetry::KernelResult;
use continuum::{
    rotate_shear_2x2, rotate_stiffness_2d, rotate_strain_vec_2d_mat_to_elem, rotate_stress_vec_2d,
    EngineeringStrain, Stress,
};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use fem_ir::{
    ElemId, FrameId, LocalFrame, Quad4Formulation, ShellMaterialOrientation, ShellThermalLoad,
};

use crate::quad4::{quad4_shape, QUAD4_GAUSS_POINTS, QUAD4_GAUSS_WEIGHTS};
use crate::quad8::{quad8_shape, QUAD8_GAUSS_POINTS, QUAD8_GAUSS_WEIGHTS};

const DEGENERATE_SHELL_TOL: f64 = 1e-15;

/// 3-point symmetric Gauss quadrature on the reference triangle `(L1, L2)` with `L0 = 1 - L1 - L2`.
/// Weights sum to `1.0` (multiply by element area `A` when integrating).
const TRI_GAUSS_3PT: [(f64, f64, f64); 3] = [
    (1.0 / 6.0, 1.0 / 6.0, 1.0 / 3.0),
    (2.0 / 3.0, 1.0 / 6.0, 1.0 / 3.0),
    (1.0 / 6.0, 2.0 / 3.0, 1.0 / 3.0),
];

/// Orthonormal local coordinate frame `(e1, e2, e3)` of a 3D shell element.
#[derive(Debug, Clone, Copy)]
pub struct ShellFrame {
    pub origin: [f64; 3],
    /// Local basis vectors `[e1, e2, e3]` expressed in global Cartesian coordinates.
    pub basis: [[f64; 3]; 3],
}

impl ShellFrame {
    /// Projects a global 3D point into local `(x, y, z)` coordinates relative to `origin`.
    #[inline]
    pub fn project_point(&self, p: [f64; 3]) -> [f64; 3] {
        let d = [
            p[0] - self.origin[0],
            p[1] - self.origin[1],
            p[2] - self.origin[2],
        ];
        [
            dot3(d, self.basis[0]),
            dot3(d, self.basis[1]),
            dot3(d, self.basis[2]),
        ]
    }

    /// Transforms a 3D vector from local `(e1, e2, e3)` to global Cartesian (`v_glob = Q * v_loc`).
    #[inline]
    pub fn local_to_global_vec(&self, v_loc: [f64; 3]) -> [f64; 3] {
        [
            self.basis[0][0] * v_loc[0]
                + self.basis[1][0] * v_loc[1]
                + self.basis[2][0] * v_loc[2],
            self.basis[0][1] * v_loc[0]
                + self.basis[1][1] * v_loc[1]
                + self.basis[2][1] * v_loc[2],
            self.basis[0][2] * v_loc[0]
                + self.basis[1][2] * v_loc[1]
                + self.basis[2][2] * v_loc[2],
        ]
    }

    /// Transforms a 3D vector from global Cartesian to local `(e1, e2, e3)` (`v_loc = Q^T * v_glob`).
    #[inline]
    pub fn global_to_local_vec(&self, v_glob: [f64; 3]) -> [f64; 3] {
        [
            dot3(self.basis[0], v_glob),
            dot3(self.basis[1], v_glob),
            dot3(self.basis[2], v_glob),
        ]
    }

    /// Rotates a symmetric 3×3 tensor from local `(e1, e2, e3)` to global Cartesian (`Q * S_loc * Q^T`).
    pub fn rotate_sym_tensor_to_global(&self, s_loc: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
        // Q[i][a] = basis[a][i]
        let mut tmp = [[0.0; 3]; 3];
        for i in 0..3 {
            for b in 0..3 {
                let mut acc = 0.0;
                for a in 0..3 {
                    acc += self.basis[a][i] * s_loc[a][b];
                }
                tmp[i][b] = acc;
            }
        }
        let mut out = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for b in 0..3 {
                    acc += tmp[i][b] * self.basis[b][j];
                }
                out[i][j] = acc;
            }
        }
        out
    }
}

/// Precomputed section constitutive matrices and parameters for a `SectionSpec::Shell` or
/// `SectionSpec::CompositeShell` block in the element's local material frame (`theta = 0`).
#[derive(Debug, Clone, Copy)]
pub struct ShellConstitutive {
    pub thickness: f64,
    pub has_membrane: bool,
    pub has_bending: bool,
    /// True when membrane-bending coupling matrix `d_mb` (`B`) is non-zero (`PCOMP` unsymmetric / `Z0 != -T/2` or `PSHELL` `MID4`).
    pub has_coupling: bool,
    /// True for `SectionSpec::CompositeShell` (`PCOMP`/`PCOMPG`).
    pub is_composite: bool,
    /// Plane-stress 3×3 material matrix for membrane (`MID1`), or `A / T` for composites.
    pub c_m: [[f64; 3]; 3],
    /// Integrated membrane stiffness `A = D_m` (`T * C_m` or `Σ Q_bar_k (z_k - z_{k-1})`).
    pub d_m: [[f64; 3]; 3],
    /// Plane-stress 3×3 material matrix for bending (`MID2`), or `12 D / T^3` for composites.
    pub c_b: [[f64; 3]; 3],
    /// Integrated bending stiffness `D = D_b` (`(12I/T^3)*(T^3/12)*C_b` or `1/3 Σ Q_bar_k (z_k^3 - z_{k-1}^3)`).
    pub d_b: [[f64; 3]; 3],
    /// Integrated symmetric 3×3 membrane-bending coupling stiffness `B`
    /// (`1/2 Σ Q_bar_k (z_k^2 - z_{k-1}^2)` for `PCOMP`, `-T^2 * G4` for `PSHELL` `MID4`).
    pub d_mb: [[f64; 3]; 3],
    /// Mindlin-Reissner integrated transverse shear stiffness `A_s = D_s` (2×2 in `[γ_xz, γ_yz]`).
    /// `None` indicates Kirchhoff thin-plate limit (`MID3` blank).
    pub d_s: Option<[[f64; 2]; 2]>,
    /// Thermal membrane force resultant per unit `ΔT`: `Σ Q_bar_k α_bar_k (z_k - z_{k-1})` (or `D_m α_m`).
    pub a_alpha: [f64; 3],
    /// Thermal coupling resultant per unit `ΔT` (or membrane force per unit `T'`): `1/2 Σ Q_bar_k α_bar_k (z_k^2 - z_{k-1}^2)` (or `B α_4`).
    pub b_alpha: [f64; 3],
    /// Thermal bending moment resultant per unit `T'`: `1/3 Σ Q_bar_k α_bar_k (z_k^3 - z_{k-1}^3)` (or `D_b α_b`).
    pub d_alpha: [f64; 3],
    /// Reference-temperature membrane offset `Σ Q_bar_k α_bar_k T_ref_k (z_k - z_{k-1})` (used when `TEMPERATURE(INITIAL)` is absent).
    pub n_th_tref_offset: [f64; 3],
    /// Reference-temperature bending offset `1/2 Σ Q_bar_k α_bar_k T_ref_k (z_k^2 - z_{k-1}^2)` (used when `TEMPERATURE(INITIAL)` is absent).
    pub m_th_tref_offset: [f64; 3],
    /// Membrane thermal expansion vector `[α_11, α_22, α_12]` in element local axes (for single-layer fiber stress recovery).
    pub alpha_m: [f64; 3],
    /// Bending thermal expansion vector `[α_11, α_22, α_12]` in element local axes (for single-layer fiber stress recovery).
    pub alpha_b: [f64; 3],
    /// Reference temperature for membrane fiber stress recovery.
    pub tref_m: f64,
    /// Reference temperature for bending fiber stress recovery.
    pub tref_b: f64,
    /// Reference shear modulus `G` (from `MID1`, else `MID2`) for drilling / Kirchhoff scaling.
    pub g_ref: f64,
    /// Drilling penalty scale factor (`PARAM,K6ROT`, default `100.0`).
    pub k6rot: f64,
    /// Bottom fiber coordinate `z1` (default `-T/2`).
    pub z1: f64,
    /// Top fiber coordinate `z2` (default `+T/2`).
    pub z2: f64,
    /// Mid-surface normal offset `ZOFFS` along `+e3` (default `0.0`).
    pub z_offset: f64,
    /// 4-node quadrilateral shell formulation (`PARAM,QUAD4TYP`, ignored by `Tri3`/`Quad8`).
    pub quad4_formulation: Quad4Formulation,
}

impl ShellConstitutive {
    /// Returns a rotated copy of this `ShellConstitutive` for an element whose material 1-axis
    /// is rotated counter-clockwise by `theta_rad` about `+e3` from the element local x-axis `e1`.
    pub fn rotated(&self, theta_rad: f64) -> Self {
        if theta_rad.abs() <= 1e-15 {
            return *self;
        }
        let rot3 = |q: &[[f64; 3]; 3]| -> [[f64; 3]; 3] {
            let scale = q[0][0].abs().max(q[1][1].abs()).max(q[2][2].abs());
            if scale == 0.0
                || ((q[0][0] - q[1][1]).abs() <= 1e-14 * scale
                    && q[0][2].abs() <= 1e-14 * scale
                    && q[1][2].abs() <= 1e-14 * scale
                    && (q[2][2] - 0.5 * (q[0][0] - q[0][1])).abs() <= 1e-14 * scale)
            {
                *q
            } else {
                rotate_stiffness_2d(q, theta_rad)
            }
        };
        let rot2 = |ds: &[[f64; 2]; 2]| -> [[f64; 2]; 2] {
            let scale = ds[0][0].abs().max(ds[1][1].abs());
            if scale == 0.0
                || ((ds[0][0] - ds[1][1]).abs() <= 1e-14 * scale
                    && ds[0][1].abs() <= 1e-14 * scale)
            {
                *ds
            } else {
                rotate_shear_2x2(ds, theta_rad)
            }
        };
        let rot_vec = |v: [f64; 3]| -> [f64; 3] {
            let scale = v[0].abs().max(v[1].abs()).max(v[2].abs());
            if scale == 0.0 || ((v[0] - v[1]).abs() <= 1e-14 * scale && v[2].abs() <= 1e-14 * scale)
            {
                v
            } else {
                rotate_stress_vec_2d(v, theta_rad)
            }
        };
        let rot_alpha = |v: [f64; 3]| -> [f64; 3] {
            let scale = v[0].abs().max(v[1].abs()).max(v[2].abs());
            if scale == 0.0 || ((v[0] - v[1]).abs() <= 1e-14 * scale && v[2].abs() <= 1e-14 * scale)
            {
                v
            } else {
                rotate_strain_vec_2d_mat_to_elem(v, theta_rad)
            }
        };
        Self {
            thickness: self.thickness,
            has_membrane: self.has_membrane,
            has_bending: self.has_bending,
            has_coupling: self.has_coupling,
            is_composite: self.is_composite,
            c_m: rot3(&self.c_m),
            d_m: rot3(&self.d_m),
            c_b: rot3(&self.c_b),
            d_b: rot3(&self.d_b),
            d_mb: if self.has_coupling {
                rot3(&self.d_mb)
            } else {
                self.d_mb
            },
            d_s: self.d_s.map(|ds| rot2(&ds)),
            a_alpha: rot_vec(self.a_alpha),
            b_alpha: rot_vec(self.b_alpha),
            d_alpha: rot_vec(self.d_alpha),
            n_th_tref_offset: rot_vec(self.n_th_tref_offset),
            m_th_tref_offset: rot_vec(self.m_th_tref_offset),
            alpha_m: rot_alpha(self.alpha_m),
            alpha_b: rot_alpha(self.alpha_b),
            tref_m: self.tref_m,
            tref_b: self.tref_b,
            g_ref: self.g_ref,
            k6rot: self.k6rot,
            z1: self.z1,
            z2: self.z2,
            z_offset: self.z_offset,
            quad4_formulation: self.quad4_formulation,
        }
    }

    /// Evaluates thermal membrane force resultant `N_th` and thermal moment resultant `M_th`
    /// at a point with temperature `t_val`, optional initial/reference temperature `t_init`
    /// (overrides material/PCOMP `TREF` when `Some`), and through-thickness gradient `t_prime = dT/dz`.
    #[inline]
    pub fn thermal_resultants(
        &self,
        t_val: f64,
        t_init: Option<f64>,
        t_prime: f64,
    ) -> ([f64; 3], [f64; 3]) {
        let mut n_th = [0.0; 3];
        let mut m_th = [0.0; 3];
        if let Some(ti) = t_init {
            let dt = t_val - ti;
            for k in 0..3 {
                n_th[k] = dt * self.a_alpha[k] + t_prime * self.b_alpha[k];
                m_th[k] = dt * self.b_alpha[k] + t_prime * self.d_alpha[k];
            }
        } else {
            for k in 0..3 {
                n_th[k] = t_val * self.a_alpha[k] - self.n_th_tref_offset[k] + t_prime * self.b_alpha[k];
                m_th[k] = t_val * self.b_alpha[k] - self.m_th_tref_offset[k] + t_prime * self.d_alpha[k];
            }
        }
        (n_th, m_th)
    }

    /// Returns `true` if any thermal expansion coefficient is non-zero.
    #[inline]
    pub fn has_thermal_expansion(&self) -> bool {
        self.a_alpha.iter().any(|&v| v != 0.0)
            || self.b_alpha.iter().any(|&v| v != 0.0)
            || self.d_alpha.iter().any(|&v| v != 0.0)
    }
    /// Drilling penalty coefficient `α_d` (energy per unit area per rad^2).
    ///
    /// Uses Hughes-Brezzi scaling `k6rot * 1e-4 * G_ref * T` when membrane stiffness
    /// and `k6rot > 0` are active (`0.01 * G_ref * T` at default `K6ROT=100`); zero when
    /// `k6rot == 0` or membrane is disabled.
    #[inline]
    pub fn drilling_alpha(&self) -> f64 {
        if self.has_membrane && self.k6rot > 0.0 && self.g_ref > 0.0 {
            self.k6rot * 1e-4 * self.g_ref * self.thickness
        } else {
            0.0
        }
    }

    /// Effective 2×2 transverse shear stiffness for MITC4 / Quad8 Mindlin elements.
    ///
    /// When `MID3` is specified (`d_s: Some(ds)`), returns `ds` directly.
    /// When `MID3` is blank (`d_s: None`, Kirchhoff thin-plate limit), uses aspect-ratio-adaptive
    /// shear stiffness `G_eff * T * I_2` with `G_eff = (5/6) * G_ref * (1 + 1000 * (T / h)^2)`:
    /// - Thin plates (`T / h << 1`): `G_eff ≈ (5/6) G_ref` (zero locking, zero ill-conditioning,
    ///   and shear deflection is already `O((T/L)^2) < 1e-4`).
    /// - Thick plates (`T / h ~ 0.2..1.0`): suppresses transverse shear deformation to the
    ///   Kirchhoff limit while keeping `K_s / K_b` well-conditioned.
    #[inline]
    pub fn effective_mindlin_ds(&self, area: f64) -> [[f64; 2]; 2] {
        if let Some(ds) = self.d_s {
            return ds;
        }
        if !self.has_bending {
            return [[0.0; 2]; 2];
        }
        let h2 = area.max(1e-30);
        let t_over_h_sq = (self.thickness * self.thickness) / h2;
        let factor = (1.0 + 1000.0 * t_over_h_sq).min(1e4);
        let ks = (5.0 / 6.0) * self.g_ref * self.thickness * factor;
        [[ks, 0.0], [0.0, ks]]
    }
}

/// Per-element shell thermal load input (nodal temperatures and/or `TEMPP1` override).
#[derive(Debug, Clone, Copy)]
pub struct ShellElemThermal<const N: usize> {
    /// Nodal load temperatures at each element node (used when `tempp1` is `None`).
    pub t_nodes: Option<[f64; N]>,
    /// Optional nodal initial/reference temperatures from `TEMPERATURE(INITIAL)`.
    pub t_init_nodes: Option<[f64; N]>,
    /// Optional `TEMPP1` element-level `(T_avg, T_prime)` override.
    pub tempp1: Option<ShellThermalLoad>,
}

impl<const N: usize> ShellElemThermal<N> {
    /// Resolves NASTRAN element-average temperature `(T_avg, T_init_avg, T_prime)` for shell
    /// elements: uses `TEMPP1` when provided, otherwise averages corner/nodal `TEMP` cards
    /// `(1/N) Σ T_a` per the MSC NASTRAN / MYSTRAN shell thermal load specification.
    #[inline]
    pub(crate) fn element_thermal(&self) -> Option<(f64, Option<f64>, f64)> {
        let inv_n = 1.0 / (N as f64);
        let (t_val, t_prime) = if let Some(tp1) = self.tempp1 {
            (tp1.t_avg, tp1.t_prime)
        } else if let Some(tn) = self.t_nodes {
            let mut sum = 0.0;
            for a in 0..N {
                sum += tn[a];
            }
            (sum * inv_n, 0.0)
        } else {
            return None;
        };
        let t_init = self.t_init_nodes.map(|tin| {
            let mut sum = 0.0;
            for a in 0..N {
                sum += tin[a];
            }
            sum * inv_n
        });
        Some((t_val, t_init, t_prime))
    }
}

/// Computes the angle `theta_rad` (CCW about element `+e3` from element local x-axis `e1` to
/// the element's material 1-axis) for a shell element with `ShellMaterialOrientation`:
/// - `ThetaDeg(deg)`: measured CCW from projected edge `G1 -> G2` (`edge01_xy`) per NASTRAN QRG.
/// - `Frame(mcid)`: projects the `mcid` coordinate frame's local x-axis at `frame.origin` onto
///   the shell plane (falling back to local z-axis if x-axis is nearly normal to the shell).
pub fn shell_element_theta_rad(
    frame: &ShellFrame,
    edge01_xy: [f64; 2],
    orient: ShellMaterialOrientation,
    frames: &BTreeMap<FrameId, LocalFrame>,
) -> KernelResult<f64> {
    match orient {
        ShellMaterialOrientation::ThetaDeg(deg) => {
            let phi_12 = edge01_xy[1].atan2(edge01_xy[0]);
            Ok(phi_12 + deg.to_radians())
        }
        ShellMaterialOrientation::Frame(fid) => {
            let coord_frame = if fid == FrameId(0) {
                LocalFrame::global()
            } else {
                *frames.get(&fid).ok_or_else(|| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!("Shell MCID references missing {:?}", fid),
                    )
                })?
            };
            let b = coord_frame.basis_at(frame.origin);
            let x_e1 = dot3(b[0], frame.basis[0]);
            let x_e2 = dot3(b[0], frame.basis[1]);
            if x_e1 * x_e1 + x_e2 * x_e2 > 1e-12 {
                Ok(x_e2.atan2(x_e1))
            } else {
                // NASTRAN QRG fallback when MCID x-axis is normal to element plane: project z-axis.
                let z_e1 = dot3(b[2], frame.basis[0]);
                let z_e2 = dot3(b[2], frame.basis[1]);
                Ok(z_e2.atan2(z_e1))
            }
        }
    }
}

/// Geometry of a `Tri3` shell element in its local orthonormal frame.
#[derive(Debug, Clone, Copy)]
pub struct Tri3ShellGeometry {
    pub frame: ShellFrame,
    pub local_xy: [[f64; 2]; 3],
    pub area: f64,
    pub elem_id: Option<ElemId>,
    pub external_elem_id: Option<i64>,
}

/// Geometry of a `Quad4` shell element in its local orthonormal mean-plane frame.
#[derive(Debug, Clone, Copy)]
pub struct Quad4ShellGeometry {
    pub frame: ShellFrame,
    pub local_xy: [[f64; 2]; 4],
    /// Out-of-plane warping offsets `z_loc_a = (x_a - x_c) · e3` for rigid-link projection.
    pub local_z: [f64; 4],
    pub area: f64,
    pub elem_id: Option<ElemId>,
    pub external_elem_id: Option<i64>,
}

/// Geometry of a `Quad8` shell element (3D curved surface with nodal directors + mean-plane frame).
#[derive(Debug, Clone, Copy)]
pub struct Quad8ShellGeometry {
    pub(crate) formulation: fem_ir::Quad8Formulation,
    pub frame: ShellFrame,
    pub coords_3d: [[f64; 3]; 8],
    /// Unit nodal directors `n_a` computed from exact curved surface tangents at each node.
    pub directors: [[f64; 3]; 8],
    pub local_xy: [[f64; 2]; 8],
    /// Out-of-plane warping offsets `z_loc_a = (x_a - x_c) · e3` for planar MITC8 check.
    pub local_z: [f64; 8],
    pub area: f64,
    pub elem_id: Option<ElemId>,
    pub external_elem_id: Option<i64>,
}

/// Builds the local orthonormal shell frame and planar coordinates for a `Tri3` element.
pub fn tri3_shell_geometry(
    coords: &[[f64; 3]; 3],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<Tri3ShellGeometry> {
    let origin = [
        (coords[0][0] + coords[1][0] + coords[2][0]) / 3.0,
        (coords[0][1] + coords[1][1] + coords[2][1]) / 3.0,
        (coords[0][2] + coords[1][2] + coords[2][2]) / 3.0,
    ];
    let v1 = sub3(coords[1], coords[0]);
    let v2 = sub3(coords[2], coords[0]);
    let normal_raw = cross3(v1, v2);
    let two_area = norm3(normal_raw);
    if !two_area.is_finite() || two_area <= DEGENERATE_SHELL_TOL {
        return Err(shell_geom_error(
            "Degenerate Tri3 shell element (zero area or collinear nodes)",
            elem_id,
            external_elem_id,
        ));
    }
    let e3 = scale3(normal_raw, 1.0 / two_area);
    let len1 = norm3(v1);
    if !len1.is_finite() || len1 <= DEGENERATE_SHELL_TOL {
        return Err(shell_geom_error(
            "Degenerate Tri3 shell element (zero-length edge 0-1)",
            elem_id,
            external_elem_id,
        ));
    }
    let e1 = scale3(v1, 1.0 / len1);
    let e2 = cross3(e3, e1);
    let frame = ShellFrame {
        origin,
        basis: [e1, e2, e3],
    };
    let mut local_xy = [[0.0; 2]; 3];
    for a in 0..3 {
        let p = frame.project_point(coords[a]);
        local_xy[a] = [p[0], p[1]];
    }
    Ok(Tri3ShellGeometry {
        frame,
        local_xy,
        area: 0.5 * two_area,
        elem_id,
        external_elem_id,
    })
}

/// Builds the local orthonormal mean-plane shell frame and projected coordinates for a `Quad4` element.
pub fn quad4_shell_geometry(
    coords: &[[f64; 3]; 4],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<Quad4ShellGeometry> {
    let origin = [
        0.25 * (coords[0][0] + coords[1][0] + coords[2][0] + coords[3][0]),
        0.25 * (coords[0][1] + coords[1][1] + coords[2][1] + coords[3][1]),
        0.25 * (coords[0][2] + coords[1][2] + coords[2][2] + coords[3][2]),
    ];
    let v1 = [
        0.5 * ((coords[1][0] + coords[2][0]) - (coords[0][0] + coords[3][0])),
        0.5 * ((coords[1][1] + coords[2][1]) - (coords[0][1] + coords[3][1])),
        0.5 * ((coords[1][2] + coords[2][2]) - (coords[0][2] + coords[3][2])),
    ];
    let v2 = [
        0.5 * ((coords[2][0] + coords[3][0]) - (coords[0][0] + coords[1][0])),
        0.5 * ((coords[2][1] + coords[3][1]) - (coords[0][1] + coords[1][1])),
        0.5 * ((coords[2][2] + coords[3][2]) - (coords[0][2] + coords[1][2])),
    ];
    let normal_raw = cross3(v1, v2);
    let n_len = norm3(normal_raw);
    if !n_len.is_finite() || n_len <= DEGENERATE_SHELL_TOL {
        return Err(shell_geom_error(
            "Degenerate Quad4 shell element (zero area or collapsed diagonals)",
            elem_id,
            external_elem_id,
        ));
    }
    let e3 = scale3(normal_raw, 1.0 / n_len);
    let v1_proj = sub3(v1, scale3(e3, dot3(v1, e3)));
    let v1_len = norm3(v1_proj);
    if !v1_len.is_finite() || v1_len <= DEGENERATE_SHELL_TOL {
        return Err(shell_geom_error(
            "Degenerate Quad4 shell element (zero mid-edge tangent vector)",
            elem_id,
            external_elem_id,
        ));
    }
    let e1 = scale3(v1_proj, 1.0 / v1_len);
    let e2 = cross3(e3, e1);
    let frame = ShellFrame {
        origin,
        basis: [e1, e2, e3],
    };

    let mut local_xy = [[0.0; 2]; 4];
    let mut local_z = [0.0; 4];
    for a in 0..4 {
        let p = frame.project_point(coords[a]);
        local_xy[a] = [p[0], p[1]];
        local_z[a] = p[2];
    }

    // The bilinear projected map has affine determinant. Corner positivity
    // ensures the map is invertible throughout, including all tying points.
    for (xi, eta) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let s = quad4_shape(xi, eta);
        let (det, _) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &local_xy);
        if !det.is_finite() || det <= DEGENERATE_SHELL_TOL {
            return Err(shell_geom_error(
                format!("Non-positive or degenerate Quad4 shell corner Jacobian ({det:.3e}) at ({xi}, {eta})"),
                elem_id,
                external_elem_id,
            ));
        }
    }
    // Validate positive planar Jacobian at all 2×2 Gauss points and compute projected area.
    let mut area = 0.0;
    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad4_shape(xi, eta);
        let (det_j, _) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &local_xy);
        if !det_j.is_finite() || det_j <= DEGENERATE_SHELL_TOL {
            return Err(shell_geom_error(
                format!(
                    "Negative or degenerate local Jacobian ({det_j:.3e}) at Quad4 shell Gauss point {gp}"
                ),
                elem_id,
                external_elem_id,
            ));
        }
        area += det_j * QUAD4_GAUSS_WEIGHTS[gp];
    }

    Ok(Quad4ShellGeometry {
        frame,
        local_xy,
        local_z,
        area,
        elem_id,
        external_elem_id,
    })
}

/// Builds the local orthonormal mean-plane shell frame and projected coordinates for a `Quad8` element.
pub fn quad8_shell_geometry(
    coords: &[[f64; 3]; 8],
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> KernelResult<Quad8ShellGeometry> {
    let origin = [
        0.25 * (coords[0][0] + coords[1][0] + coords[2][0] + coords[3][0]),
        0.25 * (coords[0][1] + coords[1][1] + coords[2][1] + coords[3][1]),
        0.25 * (coords[0][2] + coords[1][2] + coords[2][2] + coords[3][2]),
    ];
    let v1 = [
        0.5 * ((coords[1][0] + coords[2][0]) - (coords[0][0] + coords[3][0])),
        0.5 * ((coords[1][1] + coords[2][1]) - (coords[0][1] + coords[3][1])),
        0.5 * ((coords[1][2] + coords[2][2]) - (coords[0][2] + coords[3][2])),
    ];
    let v2 = [
        0.5 * ((coords[2][0] + coords[3][0]) - (coords[0][0] + coords[1][0])),
        0.5 * ((coords[2][1] + coords[3][1]) - (coords[0][1] + coords[1][1])),
        0.5 * ((coords[2][2] + coords[3][2]) - (coords[0][2] + coords[1][2])),
    ];
    let normal_raw = cross3(v1, v2);
    let n_len = norm3(normal_raw);
    if !n_len.is_finite() || n_len <= DEGENERATE_SHELL_TOL {
        return Err(shell_geom_error(
            "Degenerate Quad8 shell element (zero area or collapsed corners)",
            elem_id,
            external_elem_id,
        ));
    }
    let e3 = scale3(normal_raw, 1.0 / n_len);
    let v1_proj = sub3(v1, scale3(e3, dot3(v1, e3)));
    let v1_len = norm3(v1_proj);
    if !v1_len.is_finite() || v1_len <= DEGENERATE_SHELL_TOL {
        return Err(shell_geom_error(
            "Degenerate Quad8 shell element (zero tangent vector)",
            elem_id,
            external_elem_id,
        ));
    }
    let e1 = scale3(v1_proj, 1.0 / v1_len);
    let e2 = cross3(e3, e1);
    let frame = ShellFrame {
        origin,
        basis: [e1, e2, e3],
    };

    let mut local_xy = [[0.0; 2]; 8];
    let mut local_z = [0.0; 8];
    for a in 0..8 {
        let p = frame.project_point(coords[a]);
        local_xy[a] = [p[0], p[1]];
        local_z[a] = p[2];
    }

    let directors = curved::compute_quad8_directors(coords, e3);

    let mut area = 0.0;
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let mut g_xi = [0.0; 3];
        let mut g_eta = [0.0; 3];
        for a in 0..8 {
            for k in 0..3 {
                g_xi[k] += s.dn_dxi[a] * coords[a][k];
                g_eta[k] += s.dn_deta[a] * coords[a][k];
            }
        }
        let n_gp = cross3(g_xi, g_eta);
        let da = norm3(n_gp);
        if !da.is_finite() || da <= DEGENERATE_SHELL_TOL || dot3(n_gp, e3) <= 0.0 {
            return Err(shell_geom_error(
                format!(
                    "Negative or degenerate curved Quad8 shell Jacobian ({da:.3e}) at Gauss point {gp}"
                ),
                elem_id,
                external_elem_id,
            ));
        }
        area += da * QUAD8_GAUSS_WEIGHTS[gp];
    }

    Ok(Quad8ShellGeometry {
        formulation: Default::default(),
        frame,
        coords_3d: *coords,
        directors,
        local_xy,
        local_z,
        area,
        elem_id,
        external_elem_id,
    })
}

// ============================================================================
// Quad4 MITC4 Shell (24 × 24 global stiffness, recovery, loads)
// ============================================================================

/// Builds the 4 covariant MITC4 midside tying strain-displacement rows `(A, B, C, D)`
/// acting on the 24 local DOFs `[u0, v0, w0, rx0, ry0, rz0, ...]`:
/// - `A(0, -1)`: `γ_ξz` on edge 0–1
/// - `C(0, +1)`: `γ_ξz` on edge 3–2
/// - `B(+1, 0)`: `γ_ηz` on edge 1–2
/// - `D(-1, 0)`: `γ_ηz` on edge 0–3
fn mitc4_tying_rows(xy: &[[f64; 2]; 4]) -> [[f64; 24]; 4] {
    let mut rows = [[0.0; 24]; 4];
    // (row_idx, node_start, node_end) along positive parametric direction (+ξ or +η)
    let edges = [(0, 0, 1), (1, 1, 2), (2, 3, 2), (3, 0, 3)];
    for (r, i, j) in edges {
        let dx = xy[j][0] - xy[i][0];
        let dy = xy[j][1] - xy[i][1];
        // γ_s = 0.5*(w_j - w_i) + 0.25*dx*(θy_i + θy_j) - 0.25*dy*(θx_i + θx_j)
        rows[r][6 * i + 2] -= 0.5;
        rows[r][6 * j + 2] += 0.5;
        rows[r][6 * i + 3] -= 0.25 * dy;
        rows[r][6 * j + 3] -= 0.25 * dy;
        rows[r][6 * i + 4] += 0.25 * dx;
        rows[r][6 * j + 4] += 0.25 * dx;
    }
    rows
}

/// Taylor-corrected 4-DOF QM6 incompatible membrane modes (`1 - ξ²`, `1 - η²` for local `u, v`)
/// evaluated at all 4 Gauss points using center Jacobian `J_0` scaled by `det(J_0)/det(J(ξ,η))`
/// so `∫ B_α^T σ_const dA = 0` identically on arbitrarily distorted quadrilaterals.
struct Quad4Qm6Data {
    /// `B_α` at each of the 4 Gauss points (`3 × 4` strain-displacement for `[α_u1, α_u2, α_v1, α_v2]`).
    ba: [[[f64; 4]; 3]; 4],
    /// Coupling matrix `K_{uα} = ∫ (B_m^T D_m + B_b^T D_{mb}^T) B_α dA` (`24 × 4`).
    k_ua: [[f64; 4]; 24],
    /// Symmetric positive-definite internal stiffness `K_{αα} = ∫ B_α^T D_m B_α dA` (`4 × 4`).
    k_aa: [[f64; 4]; 4],
}

/// Builds QM6 incompatible membrane matrices `(B_α, K_{uα}, K_{αα})` for a `Quad4` shell element.
/// Returns `None` when QM6 is disabled by `Quad4Formulation`, membrane stiffness is inactive,
/// or `J_0` is degenerate.
fn quad4_qm6_data(geom: &Quad4ShellGeometry, mat: &ShellConstitutive) -> Option<Quad4Qm6Data> {
    if !mat.has_membrane || !mat.quad4_formulation.uses_qm6() {
        return None;
    }
    let s0 = quad4_shape(0.0, 0.0);
    let (det_j0, inv_j0) = jacobian_2d(&s0.dn_dxi, &s0.dn_deta, &geom.local_xy);
    if !det_j0.is_finite() || det_j0 <= DEGENERATE_SHELL_TOL {
        return None;
    }

    let mut ba = [[[0.0; 4]; 3]; 4];
    let mut k_ua = [[0.0; 4]; 24];
    let mut k_aa = [[0.0; 4]; 4];

    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad4_shape(xi, eta);
        let (det_j, inv_j) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD4_GAUSS_WEIGHTS[gp];
        let scale = det_j0 / det_j;

        // Taylor patch-test consistent derivatives of M_1 = 1 - ξ² (d/dξ = -2ξ), M_2 = 1 - η² (d/dη = -2η)
        let dm1_dx = scale * (inv_j0[0][0] * (-2.0 * xi));
        let dm1_dy = scale * (inv_j0[1][0] * (-2.0 * xi));
        let dm2_dx = scale * (inv_j0[0][1] * (-2.0 * eta));
        let dm2_dy = scale * (inv_j0[1][1] * (-2.0 * eta));

        // Columns: [α_u1, α_u2, α_v1, α_v2]
        let b_a = [
            [dm1_dx, dm2_dx, 0.0, 0.0],
            [0.0, 0.0, dm1_dy, dm2_dy],
            [dm1_dy, dm2_dy, dm1_dx, dm2_dx],
        ];
        ba[gp] = b_a;

        // D_m * B_α (3×4)
        let mut dm_ba = [[0.0; 4]; 3];
        for r in 0..3 {
            for m in 0..4 {
                dm_ba[r][m] = w
                    * (mat.d_m[r][0] * b_a[0][m]
                        + mat.d_m[r][1] * b_a[1][m]
                        + mat.d_m[r][2] * b_a[2][m]);
            }
        }
        // D_{mb}^T * B_α (3×4) when membrane-bending coupling is present
        let mut dmb_ba = [[0.0; 4]; 3];
        if mat.has_coupling {
            for r in 0..3 {
                for m in 0..4 {
                    dmb_ba[r][m] = w
                        * (mat.d_mb[0][r] * b_a[0][m]
                            + mat.d_mb[1][r] * b_a[1][m]
                            + mat.d_mb[2][r] * b_a[2][m]);
                }
            }
        }

        // Accumulate K_{αα} = Σ w B_α^T D_m B_α
        for i in 0..4 {
            for j in 0..4 {
                k_aa[i][j] += b_a[0][i] * dm_ba[0][j]
                    + b_a[1][i] * dm_ba[1][j]
                    + b_a[2][i] * dm_ba[2][j];
            }
        }

        // Accumulate K_{uα} = Σ w (B_m^T D_m B_α + B_b^T D_{mb}^T B_α)
        for a in 0..4 {
            let dn_dx = inv_j[0][0] * s.dn_dxi[a] + inv_j[0][1] * s.dn_deta[a];
            let dn_dy = inv_j[1][0] * s.dn_dxi[a] + inv_j[1][1] * s.dn_deta[a];
            let c = 6 * a;
            for m in 0..4 {
                k_ua[c][m] += dn_dx * dm_ba[0][m] + dn_dy * dm_ba[2][m];
                k_ua[c + 1][m] += dn_dy * dm_ba[1][m] + dn_dx * dm_ba[2][m];
                if mat.has_coupling {
                    k_ua[c + 3][m] += -dn_dy * dmb_ba[1][m] - dn_dx * dmb_ba[2][m];
                    k_ua[c + 4][m] += dn_dx * dmb_ba[0][m] + dn_dy * dmb_ba[2][m];
                }
            }
        }
    }

    // Symmetrize K_{αα}
    for i in 0..4 {
        for j in (i + 1)..4 {
            let avg = 0.5 * (k_aa[i][j] + k_aa[j][i]);
            k_aa[i][j] = avg;
            k_aa[j][i] = avg;
        }
    }

    Some(Quad4Qm6Data { ba, k_ua, k_aa })
}

/// Solves a small symmetric/general `N × N` system `A X = B` with diagonal equilibration
/// (`D^{-1/2} A D^{-1/2}`) and partial pivoting so extreme orthotropy (`E/G = 1e12`) retains
/// full floating-point precision. Returns `None` if `A` is singular.
fn solve_equilibrated_small<const N: usize, const NRHS: usize>(
    a_in: &[[f64; N]; N],
    b_in: &[[f64; NRHS]; N],
) -> Option<[[f64; NRHS]; N]> {
    let mut scale = [1.0; N];
    for i in 0..N {
        let d = a_in[i][i].abs();
        if !d.is_finite() || d <= 0.0 {
            let row_max = a_in[i].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            if !row_max.is_finite() || row_max <= 1e-30 {
                return None;
            }
            scale[i] = 1.0 / row_max.sqrt();
        } else {
            scale[i] = 1.0 / d.sqrt();
        }
    }

    let mut a = [[0.0; N]; N];
    let mut b = [[0.0; NRHS]; N];
    let mut max_a = 0.0_f64;
    for i in 0..N {
        for j in 0..N {
            let v = a_in[i][j] * scale[i] * scale[j];
            if !v.is_finite() {
                return None;
            }
            a[i][j] = v;
            max_a = max_a.max(v.abs());
        }
        for c in 0..NRHS {
            b[i][c] = b_in[i][c] * scale[i];
        }
    }
    let piv_tol = 1e-13 * max_a.max(1.0);

    for k in 0..N {
        let mut piv_row = k;
        let mut piv_abs = a[k][k].abs();
        for i in (k + 1)..N {
            let v = a[i][k].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = i;
            }
        }
        if !piv_abs.is_finite() || piv_abs <= piv_tol {
            return None;
        }
        if piv_row != k {
            a.swap(k, piv_row);
            b.swap(k, piv_row);
        }
        let inv_piv = 1.0 / a[k][k];
        for i in (k + 1)..N {
            let factor = a[i][k] * inv_piv;
            if factor == 0.0 {
                continue;
            }
            a[i][k] = 0.0;
            for j in (k + 1)..N {
                a[i][j] -= factor * a[k][j];
            }
            for c in 0..NRHS {
                b[i][c] -= factor * b[k][c];
            }
        }
    }

    let mut x = [[0.0; NRHS]; N];
    for i in (0..N).rev() {
        let inv_diag = 1.0 / a[i][i];
        for c in 0..NRHS {
            let mut sum = b[i][c];
            for j in (i + 1)..N {
                sum -= a[i][j] * x[j][c];
            }
            let val = sum * inv_diag;
            if !val.is_finite() {
                return None;
            }
            x[i][c] = val;
        }
    }

    for i in 0..N {
        for c in 0..NRHS {
            x[i][c] *= scale[i];
        }
    }
    Some(x)
}

/// Evaluates the 4 QM6 incompatible membrane strain additions `B_α(gp) * α` at all 4 Gauss points
/// for a `Quad4` shell element given local reference-plane displacements `u_loc` (after rigid-link
/// offset projection) and optional thermal load. Used by stress recovery and geometric stiffness.
pub(crate) fn quad4_qm6_gauss_strain_additions(
    geom: &Quad4ShellGeometry,
    mat: &ShellConstitutive,
    u_loc: &[f64; 24],
    thermal: Option<&ShellElemThermal<4>>,
) -> [[f64; 3]; 4] {
    let Some(qm6) = quad4_qm6_data(geom, mat) else {
        return [[0.0; 3]; 4];
    };

    // rhs = f_th_α - K_{uα}^T u_loc
    let mut rhs = [[0.0; 1]; 4];
    for m in 0..4 {
        let mut ku_u = 0.0;
        for i in 0..24 {
            ku_u += qm6.k_ua[i][m] * u_loc[i];
        }
        rhs[m][0] = -ku_u;
    }

    if let Some(th) = thermal {
        if mat.has_thermal_expansion() {
            if let Some((t_val, t_init, t_prime)) = th.element_thermal() {
                let (n_th, _) = mat.thermal_resultants(t_val, t_init, t_prime);
                for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
                    let s = quad4_shape(xi, eta);
                    let (det_j, _) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
                    let w = det_j * QUAD4_GAUSS_WEIGHTS[gp];
                    let b_a = &qm6.ba[gp];
                    for m in 0..4 {
                        rhs[m][0] += w
                            * (b_a[0][m] * n_th[0]
                                + b_a[1][m] * n_th[1]
                                + b_a[2][m] * n_th[2]);
                    }
                }
            }
        }
    }

    let Some(alpha_col) = solve_equilibrated_small::<4, 1>(&qm6.k_aa, &rhs) else {
        return [[0.0; 3]; 4];
    };
    let alpha = [
        alpha_col[0][0],
        alpha_col[1][0],
        alpha_col[2][0],
        alpha_col[3][0],
    ];

    let mut out = [[0.0; 3]; 4];
    for gp in 0..4 {
        let b_a = &qm6.ba[gp];
        for r in 0..3 {
            out[gp][r] = b_a[r][0] * alpha[0]
                + b_a[r][1] * alpha[1]
                + b_a[r][2] * alpha[2]
                + b_a[r][3] * alpha[3];
        }
    }
    out
}

/// Area-averaged in-plane shear strain-displacement row `\bar{B}_{m,2} = (1/A) ∫ B_{m,2} dA`
/// for `Quad4Formulation::Min4` / `Min4T` (`QMEM1` selective reduced membrane shear).
/// Preserves exact constant-strain patch test and 6 zero-energy rigid-body modes on distorted quads.
pub(crate) fn quad4_sri_shear_row(geom: &Quad4ShellGeometry) -> [f64; 24] {
    let mut row = [0.0; 24];
    let inv_area = 1.0 / geom.area;
    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad4_shape(xi, eta);
        let (det_j, inv_j) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD4_GAUSS_WEIGHTS[gp] * inv_area;
        for a in 0..4 {
            let dn_dx = inv_j[0][0] * s.dn_dxi[a] + inv_j[0][1] * s.dn_deta[a];
            let dn_dy = inv_j[1][0] * s.dn_dxi[a] + inv_j[1][1] * s.dn_deta[a];
            let c = 6 * a;
            row[c] += w * dn_dy;
            row[c + 1] += w * dn_dx;
        }
    }
    row
}

/// Original and improved MITC4+ membrane operators on the mean-plane shell frame.
/// Ko, Lee & Bathe (2017), Eqs. 11–13, 24–25. The covariant field is tied
/// before transforming to Cartesian engineering strains. The same rows
/// drive stiffness, thermal loads, stress recovery and prestress evaluation.
pub(crate) fn mitc4_plus_membrane(
    geom: &Quad4ShellGeometry,
    mat: &ShellConstitutive,
) -> Option<[[[f64; 24]; 3]; 4]> {
    let improved = match mat.quad4_formulation {
        Quad4Formulation::Mitc4Plus => false,
        Quad4Formulation::Mitc4Plus2017 => true,
        _ => return None,
    };
    // X(r,s) = X0 + a*r + b*s + d*r*s. a and b span the mean plane.
    let center = quad4_shape(0.0, 0.0);
    let mixed = [0.25, -0.25, 0.25, -0.25];
    let (_, dual) = jacobian_2d(&center.dn_dxi, &center.dn_deta, &geom.local_xy);
    let tangent = |coeff: [f64; 4]| {
        let mut v = [0.0; 3];
        for (i, weight) in coeff.iter().enumerate() {
            v[0] += weight * geom.local_xy[i][0];
            v[1] += weight * geom.local_xy[i][1];
            v[2] += weight * geom.local_z[i];
        }
        v
    };
    let a = tangent(center.dn_dxi);
    let b = tangent(center.dn_deta);
    let d = tangent(mixed);
    let [ar, bs] = [0, 1].map(|i| dual[0][i] * d[0] + dual[1][i] * d[1]);
    let local_dual = QUAD4_GAUSS_POINTS.map(|(xi, eta)| {
        let shape = quad4_shape(xi, eta);
        jacobian_2d(&shape.dn_dxi, &shape.dn_deta, &geom.local_xy).1
    });
    let mut rows = [[[0.0; 24]; 3]; 4];
    for (i, &rs) in mixed.iter().enumerate() {
        let r = center.dn_dxi[i];
        let s = center.dn_deta[i];
        for k in 0..3 {
            // Eliminating the four edge strains and the centre shear in
            // the tying equations gives a common correction proportional
            // to the out-of-plane distortion. It vanishes on flat elements.
            let warp = if k == 2 {
                d[2] * (rs - ar * r - bs * s) / (1.0 - ar * ar - bs * bs)
            } else {
                0.0
            };
            let rr = a[k] * r + warp;
            let ss = b[k] * s + warp;
            let shear = a[k] * s + b[k] * r;
            let lr = a[k] * rs + d[k] * r;
            let ls = b[k] * rs + d[k] * s;
            let bil = d[k] * rs - warp;
            // Project each axial strain at the two tying points onto the
            // centre basis. Constant shear removes the parasitic linear mode.
            let slope = |u: f64, v: f64, du: f64, dv: f64, p: f64, q: f64| {
                let axial = |t: f64| {
                    (u + t * (du - q * shear) + t * t * (bil - q * dv + q * q * v))
                        / (1.0 + p * t).powi(2)
                };
                let g = crate::quad4::GAUSS_1D_2PT;
                (axial(g) - axial(-g)) / (2.0 * g)
            };
            let slopes = improved.then(|| {
                (slope(rr, ss, lr, ls, ar, bs), slope(ss, rr, ls, lr, bs, ar))
            });
            for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
                let (er, es, shear, [[x, y], [z, w]]) = if let Some((dr, ds)) = slopes {
                    let scale = 1.0 / (1.0 + ar * eta + bs * xi);
                    (rr + scale * eta * dr, ss + scale * xi * ds, shear, dual)
                } else {
                    // 2016 interpolation retains the full local covariant shear.
                    (
                        rr + eta * (lr + eta * bil),
                        ss + xi * (ls + xi * bil),
                        shear + xi * lr + eta * ls + 2.0 * xi * eta * bil,
                        local_dual[gp],
                    )
                };
                let values = [
                    x * x * er + y * y * es + x * y * shear,
                    z * z * er + w * w * es + z * w * shear,
                    2.0 * (x * z * er + y * w * es) + (x * w + y * z) * shear,
                ];
                for (row, value) in rows[gp].iter_mut().zip(values) {
                    row[6 * i + k] = value;
                }
            }
        }
    }
    // The caller uses rigid links from grid points to the mean plane.
    // Undo just the warp offset here, retaining the physical ZOFFS.
    for row in rows.iter_mut().flatten() {
        for (i, z) in geom.local_z.iter().enumerate() {
            row[6 * i + 3] = -z * row[6 * i + 1];
            row[6 * i + 4] = z * row[6 * i];
        }
    }
    Some(rows)
}

/// Effective 2×2 transverse shear stiffness for a `Quad4` shell element, optionally augmented
/// with frame-invariant MacNeal (1978) residual bending flexibility (RBF) when enabled by
/// `mat.quad4_formulation`.
///
/// `C_{s,eff} = D_s^{-1} + (L_ξ^2 / (12 D_{b,ξ})) t_ξ t_ξ^T + (L_η^2 / (12 D_{b,η})) t_η t_η^T`,
/// `D_{s,eff} = C_{s,eff}^{-1}`.
/// Preserves exact constant-curvature Kirchhoff patch test (`γ ≡ 0`), 6 zero-energy rigid-body
/// modes, and `O(h^2)` convergence to Mindlin-Reissner theory while eliminating 1-element
/// clamped-guided / cantilever bending locking.
fn effective_quad4_ds(geom: &Quad4ShellGeometry, mat: &ShellConstitutive) -> [[f64; 2]; 2] {
    let ds = mat.effective_mindlin_ds(geom.area);
    if !mat.has_bending || !mat.quad4_formulation.uses_rbf() {
        return ds;
    }
    let det_ds = ds[0][0] * ds[1][1] - ds[0][1] * ds[1][0];
    if !det_ds.is_finite() || det_ds <= 1e-30 {
        return ds;
    }
    let mut cs = [
        [ds[1][1] / det_ds, -ds[0][1] / det_ds],
        [-ds[1][0] / det_ds, ds[0][0] / det_ds],
    ];
    let xy = &geom.local_xy;
    let a_xi = [
        0.5 * ((xy[1][0] + xy[2][0]) - (xy[0][0] + xy[3][0])),
        0.5 * ((xy[1][1] + xy[2][1]) - (xy[0][1] + xy[3][1])),
    ];
    let a_eta = [
        0.5 * ((xy[2][0] + xy[3][0]) - (xy[0][0] + xy[1][0])),
        0.5 * ((xy[2][1] + xy[3][1]) - (xy[0][1] + xy[1][1])),
    ];
    for span in [a_xi, a_eta] {
        let l2 = span[0] * span[0] + span[1] * span[1];
        if l2 <= 1e-30 {
            continue;
        }
        let l = l2.sqrt();
        let c = span[0] / l;
        let s = span[1] / l;
        let q = [c * c, s * s, 2.0 * c * s];
        let mut db_dir = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                db_dir += q[i] * mat.d_b[i][j] * q[j];
            }
        }
        if db_dir > 1e-30 {
            let f_rbf = l2 / (12.0 * db_dir);
            cs[0][0] += f_rbf * c * c;
            cs[0][1] += f_rbf * c * s;
            cs[1][0] += f_rbf * c * s;
            cs[1][1] += f_rbf * s * s;
        }
    }
    let det_cs = cs[0][0] * cs[1][1] - cs[0][1] * cs[1][0];
    if !det_cs.is_finite() || det_cs <= 1e-30 {
        return ds;
    }
    [
        [cs[1][1] / det_cs, -cs[0][1] / det_cs],
        [-cs[1][0] / det_cs, cs[0][0] / det_cs],
    ]
}

/// Computes the symmetric 24×24 global stiffness matrix for a 3D `Quad4` shell element.
pub fn quad4_shell_stiffness(
    geom: &Quad4ShellGeometry,
    mat: &ShellConstitutive,
) -> [[f64; 24]; 24] {
    let mut k_loc = [[0.0; 24]; 24];
    let tying = mitc4_tying_rows(&geom.local_xy);
    let ds = effective_quad4_ds(geom, mat);
    let alpha_d = mat.drilling_alpha();
    let assumed = mitc4_plus_membrane(geom, mat);
    let sri_shear = mat
        .quad4_formulation
        .uses_sri_shear()
        .then(|| quad4_sri_shear_row(geom));

    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad4_shape(xi, eta);
        let (det_j, inv_j) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD4_GAUSS_WEIGHTS[gp];

        let mut dn_dx = [0.0; 4];
        let mut dn_dy = [0.0; 4];
        for a in 0..4 {
            dn_dx[a] = inv_j[0][0] * s.dn_dxi[a] + inv_j[0][1] * s.dn_deta[a];
            dn_dy[a] = inv_j[1][0] * s.dn_dxi[a] + inv_j[1][1] * s.dn_deta[a];
        }

        // 1. Membrane (2×2 plane stress, with optional B-bar selective reduced shear for MIN4)
        let mut bm = [[0.0; 24]; 3];
        if mat.has_membrane || mat.has_coupling {
            for a in 0..4 {
                let c = 6 * a;
                bm[0][c] = dn_dx[a];
                bm[1][c + 1] = dn_dy[a];
                bm[2][c] = dn_dy[a];
                bm[2][c + 1] = dn_dx[a];
            }
            if let Some(ref rows) = assumed {
                bm = rows[gp];
            } else if let Some(ref bar_xy) = sri_shear {
                bm[2] = *bar_xy;
            }
            if mat.has_membrane {
                add_bt_d_b_3x3(&mut k_loc, &bm, &mat.d_m, w);
            }
        }

        // 2. Bending (2×2 Mindlin curvature) & Membrane-Bending Coupling B
        if mat.has_bending || mat.has_coupling {
            let mut bb = [[0.0; 24]; 3];
            for a in 0..4 {
                let c = 6 * a;
                // κ_xx = ∂θ_y/∂x, κ_yy = -∂θ_x/∂y, κ_xy = ∂θ_y/∂y - ∂θ_x/∂x
                bb[0][c + 4] = dn_dx[a];
                bb[1][c + 3] = -dn_dy[a];
                bb[2][c + 3] = -dn_dx[a];
                bb[2][c + 4] = dn_dy[a];
            }
            if mat.has_bending {
                add_bt_d_b_3x3(&mut k_loc, &bb, &mat.d_b, w);
            }
            if mat.has_coupling {
                add_bt_d_c_sym_3x3(&mut k_loc, &bm, &bb, &mat.d_mb, w);
            }

            // 3. MITC4 assumed covariant transverse shear mapped via J^{-1}
            if mat.has_bending {
                let mut bs = [[0.0; 24]; 2];
                let c_a = 0.5 * (1.0 - eta);
                let c_c = 0.5 * (1.0 + eta);
                let c_b = 0.5 * (1.0 + xi);
                let c_d = 0.5 * (1.0 - xi);
                for col in 0..24 {
                    let g_xi = c_a * tying[0][col] + c_c * tying[2][col];
                    let g_eta = c_b * tying[1][col] + c_d * tying[3][col];
                    bs[0][col] = inv_j[0][0] * g_xi + inv_j[0][1] * g_eta;
                    bs[1][col] = inv_j[1][0] * g_xi + inv_j[1][1] * g_eta;
                }
                add_bt_d_b_2x2(&mut k_loc, &bs, &ds, w);
            }
        }

        // 4. Hourglass drilling stabilization for non-constant θ_z modes (exact 0 on constant θ_z)
        if alpha_d > 0.0 {
            let alpha_h = 1e-3 * alpha_d;
            let mut bh = [0.0; 24];
            for a in 0..4 {
                bh[6 * a + 5] = s.n[a] - 0.25;
            }
            add_rank1_sym(&mut k_loc, &bh, alpha_h * w);
        }
    }

    // 1b. Static condensation of Taylor-corrected 4-DOF QM6 incompatible membrane modes:
    // K_loc <- K_loc - K_{uα} K_{αα}^{-1} K_{uα}^T
    if let Some(qm6) = quad4_qm6_data(geom, mat) {
        let mut k_au = [[0.0; 24]; 4];
        for m in 0..4 {
            for i in 0..24 {
                k_au[m][i] = qm6.k_ua[i][m];
            }
        }
        if let Some(x) = solve_equilibrated_small::<4, 24>(&qm6.k_aa, &k_au) {
            for i in 0..24 {
                for j in i..24 {
                    let sub = qm6.k_ua[i][0] * x[0][j]
                        + qm6.k_ua[i][1] * x[1][j]
                        + qm6.k_ua[i][2] * x[2][j]
                        + qm6.k_ua[i][3] * x[3][j];
                    k_loc[i][j] -= sub;
                    if i != j {
                        k_loc[j][i] = k_loc[i][j];
                    }
                }
            }
        }
    }

    // 4b. Hughes-Brezzi 1-point reduced relative drilling penalty at element center (0, 0):
    // α_d * A * (θ_z_avg - ω_z(0, 0))^2 — zero membrane locking, exact 6 RBMs, prevents curved-shell hinges.
    if alpha_d > 0.0 {
        let s0 = quad4_shape(0.0, 0.0);
        let (_, inv_j0) = jacobian_2d(&s0.dn_dxi, &s0.dn_deta, &geom.local_xy);
        let mut bd0 = [0.0; 24];
        for a in 0..4 {
            let dn0_dx = inv_j0[0][0] * s0.dn_dxi[a] + inv_j0[0][1] * s0.dn_deta[a];
            let dn0_dy = inv_j0[1][0] * s0.dn_dxi[a] + inv_j0[1][1] * s0.dn_deta[a];
            let c = 6 * a;
            bd0[c] = 0.5 * dn0_dy;
            bd0[c + 1] = -0.5 * dn0_dx;
            bd0[c + 5] = 0.25;
        }
        add_rank1_sym(&mut k_loc, &bd0, alpha_d * geom.area);
    }

    // Apply exact rigid-link warping & ZOFFS offset projection H^T K_loc H
    let mut dz = [0.0; 4];
    for a in 0..4 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_stiffness::<4, 24>(&mut k_loc, &dz);

    // Transform local 24×24 to global 24×24: K_glob = T^T K_loc T
    transform_stiffness_local_to_global::<4, 24>(&geom.frame, &k_loc)
}

/// Consistent 24-DOF global thermal load vector `f_th = ∫ (B_m^T N_th + B_b^T M_th) dA`
/// statically condensed with QM6 incompatible membrane modes (`f_th - K_{uα} K_{αα}^{-1} f_{th,α}`)
/// for a `Quad4` shell element.
pub fn quad4_shell_thermal_loads(
    geom: &Quad4ShellGeometry,
    mat: &ShellConstitutive,
    thermal: &ShellElemThermal<4>,
) -> [f64; 24] {
    if !mat.has_thermal_expansion() {
        return [0.0; 24];
    }
    let Some((t_val, t_init, t_prime)) = thermal.element_thermal() else {
        return [0.0; 24];
    };
    let (n_th, m_th) = mat.thermal_resultants(t_val, t_init, t_prime);
    let qm6 = quad4_qm6_data(geom, mat);
    let assumed = mitc4_plus_membrane(geom, mat);
    let sri_shear = mat
        .quad4_formulation
        .uses_sri_shear()
        .then(|| quad4_sri_shear_row(geom));
    let mut f_loc = [0.0; 24];
    let mut f_a = [[0.0; 1]; 4];
    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad4_shape(xi, eta);
        let (det_j, inv_j) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD4_GAUSS_WEIGHTS[gp];

        if let Some(ref rows) = assumed {
            for (row, n) in rows[gp].iter().zip(n_th) {
                for (f, coefficient) in f_loc.iter_mut().zip(row) {
                    *f += w * coefficient * n;
                }
            }
        }
        for a in 0..4 {
            let dn_dx = inv_j[0][0] * s.dn_dxi[a] + inv_j[0][1] * s.dn_deta[a];
            let dn_dy = inv_j[1][0] * s.dn_dxi[a] + inv_j[1][1] * s.dn_deta[a];
            let c = 6 * a;
            if assumed.is_none() && (mat.has_membrane || mat.has_coupling) {
                if let Some(ref bar_xy) = sri_shear {
                    f_loc[c] += w * (dn_dx * n_th[0] + bar_xy[c] * n_th[2]);
                    f_loc[c + 1] += w * (dn_dy * n_th[1] + bar_xy[c + 1] * n_th[2]);
                } else {
                    f_loc[c] += w * (dn_dx * n_th[0] + dn_dy * n_th[2]);
                    f_loc[c + 1] += w * (dn_dy * n_th[1] + dn_dx * n_th[2]);
                }
            }
            if mat.has_bending || mat.has_coupling {
                f_loc[c + 3] += w * (-dn_dy * m_th[1] - dn_dx * m_th[2]);
                f_loc[c + 4] += w * (dn_dx * m_th[0] + dn_dy * m_th[2]);
            }
        }
        if let Some(ref q) = qm6 {
            let b_a = &q.ba[gp];
            for m in 0..4 {
                f_a[m][0] += w * (b_a[0][m] * n_th[0] + b_a[1][m] * n_th[1] + b_a[2][m] * n_th[2]);
            }
        }
    }

    if let Some(ref q) = qm6 {
        if let Some(alpha_th) = solve_equilibrated_small::<4, 1>(&q.k_aa, &f_a) {
            for i in 0..24 {
                f_loc[i] -= q.k_ua[i][0] * alpha_th[0][0]
                    + q.k_ua[i][1] * alpha_th[1][0]
                    + q.k_ua[i][2] * alpha_th[2][0]
                    + q.k_ua[i][3] * alpha_th[3][0];
            }
        }
    }

    let mut dz = [0.0; 4];
    for a in 0..4 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_force::<4, 24>(&mut f_loc, &dz);
    transform_vec_local_to_global::<4, 24>(&geom.frame, &f_loc)
}

/// Recovers variationally exact internal forces `f_int = K_glob * u_e` and 4 Gauss-point
/// global-frame Cauchy stresses & engineering strains (at peak-von-Mises fiber `z1`/`z2`)
/// for a `Quad4` MITC4 shell element.
pub fn quad4_shell_recover(
    geom: &Quad4ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 24],
) -> ([f64; 24], [[f64; 3]; 4], [EngineeringStrain; 4], [Stress; 4]) {
    quad4_shell_recover_with_thermal(geom, mat, u_glob, None)
}

/// Thermal-aware recovery for a `Quad4` shell element: `f_int = K_glob * u_e - f_th` and
/// stresses with thermal strain subtracted (`σ = 0` for free thermal expansion!).
pub fn quad4_shell_recover_with_thermal(
    geom: &Quad4ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 24],
    thermal: Option<&ShellElemThermal<4>>,
) -> ([f64; 24], [[f64; 3]; 4], [EngineeringStrain; 4], [Stress; 4]) {
    let ke = quad4_shell_stiffness(geom, mat);
    let mut f_int = matvec_sym(&ke, u_glob);
    if let Some(th) = thermal {
        let f_th = quad4_shell_thermal_loads(geom, mat, th);
        for i in 0..24 {
            f_int[i] -= f_th[i];
        }
    }

    let mut u_loc = transform_vec_global_to_local::<4, 24>(&geom.frame, u_glob);
    let mut dz = [0.0; 4];
    for a in 0..4 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_disp::<4, 24>(&mut u_loc, &dz);

    let mut gp_coords = [[0.0; 3]; 4];
    let mut strains = [EngineeringStrain::ZERO; 4];
    let mut stresses = [Stress::ZERO; 4];
    let qm6_eps = quad4_qm6_gauss_strain_additions(geom, mat, &u_loc, thermal);
    let assumed = mitc4_plus_membrane(geom, mat);
    let sri_gamma_xy = mat.quad4_formulation.uses_sri_shear().then(|| {
        let row = quad4_sri_shear_row(geom);
        let mut g = 0.0;
        for i in 0..24 {
            g += row[i] * u_loc[i];
        }
        g
    });
    let pt_thermal = thermal.and_then(|th| th.element_thermal());

    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad4_shape(xi, eta);
        let (_, inv_j) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);

        let mut x_loc = 0.0;
        let mut y_loc = 0.0;
        let mut eps_m = qm6_eps[gp];
        let mut kappa = [0.0; 3];

        for a in 0..4 {
            x_loc += s.n[a] * geom.local_xy[a][0];
            y_loc += s.n[a] * geom.local_xy[a][1];
            let dn_dx = inv_j[0][0] * s.dn_dxi[a] + inv_j[0][1] * s.dn_deta[a];
            let dn_dy = inv_j[1][0] * s.dn_dxi[a] + inv_j[1][1] * s.dn_deta[a];
            let c = 6 * a;
            let u = u_loc[c];
            let v = u_loc[c + 1];
            let rx = u_loc[c + 3];
            let ry = u_loc[c + 4];
            eps_m[0] += dn_dx * u;
            eps_m[1] += dn_dy * v;
            eps_m[2] += dn_dy * u + dn_dx * v;
            kappa[0] += dn_dx * ry;
            kappa[1] -= dn_dy * rx;
            kappa[2] += dn_dy * ry - dn_dx * rx;
        }
        if let Some(ref rows) = assumed {
            eps_m = rows[gp].map(|row| row.iter().zip(&u_loc).map(|(b, u)| b * u).sum());
        } else if let Some(g_bar) = sri_gamma_xy {
            eps_m[2] = g_bar;
        }

        let g_pt = geom.frame.local_to_global_vec([x_loc, y_loc, mat.z_offset]);
        gp_coords[gp] = [
            geom.frame.origin[0] + g_pt[0],
            geom.frame.origin[1] + g_pt[1],
            geom.frame.origin[2] + g_pt[2],
        ];
        let (eps_g, sig_g) =
            recover_shell_fiber_stress(&geom.frame, mat, eps_m, kappa, pt_thermal);
        strains[gp] = eps_g;
        stresses[gp] = sig_g;
    }

    (f_int, gp_coords, strains, stresses)
}

/// Consistent 24-DOF global body force vector for a `Quad4` shell under body force per unit volume `b`.
pub fn quad4_shell_body_forces(
    geom: &Quad4ShellGeometry,
    mat: &ShellConstitutive,
    body_force_per_vol: [f64; 3],
) -> [f64; 24] {
    let b_loc = geom.frame.global_to_local_vec(body_force_per_vol);
    let t_surf = [
        b_loc[0] * mat.thickness,
        b_loc[1] * mat.thickness,
        b_loc[2] * mat.thickness,
    ];
    let mut f_loc = [0.0; 24];
    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad4_shape(xi, eta);
        let (det_j, _) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD4_GAUSS_WEIGHTS[gp];
        for a in 0..4 {
            let na_w = s.n[a] * w;
            f_loc[6 * a] += na_w * t_surf[0];
            f_loc[6 * a + 1] += na_w * t_surf[1];
            f_loc[6 * a + 2] += na_w * t_surf[2];
        }
    }
    let mut dz = [0.0; 4];
    for a in 0..4 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_force::<4, 24>(&mut f_loc, &dz);
    transform_vec_local_to_global::<4, 24>(&geom.frame, &f_loc)
}

/// Consistent 24-DOF global nodal load vector for a `Quad4` shell under bilinear corner surface
/// tractions `[t0, t1, t2, t3]` (force per unit area in global coordinates) integrated over the
/// exact 3D element surface.
pub fn quad4_shell_surface_traction(
    coords_3d: &[[f64; 3]; 4],
    geom: &Quad4ShellGeometry,
    mat: &ShellConstitutive,
    corner_tractions: &[[f64; 3]; 4],
) -> [f64; 24] {
    let mut f_glob = [0.0; 24];
    for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
        let s = quad4_shape(xi, eta);
        let mut dx_dxi = [0.0; 3];
        let mut dx_deta = [0.0; 3];
        let mut t_gp = [0.0; 3];
        for a in 0..4 {
            for k in 0..3 {
                dx_dxi[k] += s.dn_dxi[a] * coords_3d[a][k];
                dx_deta[k] += s.dn_deta[a] * coords_3d[a][k];
                t_gp[k] += s.n[a] * corner_tractions[a][k];
            }
        }
        let da = norm3(cross3(dx_dxi, dx_deta)) * QUAD4_GAUSS_WEIGHTS[gp];
        for a in 0..4 {
            let w = s.n[a] * da;
            f_glob[6 * a] += w * t_gp[0];
            f_glob[6 * a + 1] += w * t_gp[1];
            f_glob[6 * a + 2] += w * t_gp[2];
        }
    }
    if mat.z_offset != 0.0 {
        let mut f_loc = transform_vec_global_to_local::<4, 24>(&geom.frame, &f_glob);
        let dz = [mat.z_offset; 4];
        apply_rigid_link_force::<4, 24>(&mut f_loc, &dz);
        return transform_vec_local_to_global::<4, 24>(&geom.frame, &f_loc);
    }
    f_glob
}

// ============================================================================
// Tri3 DKT / DST Shell (18 × 18 global stiffness, recovery, loads)
// ============================================================================

/// Builds the 6-node quadratic rotation interpolation coefficients `(bx_coeff, by_coeff)`
/// for DKT (Batoz, Bathe & Ho 1980) / directional anisotropic DST (Batoz & Lardeur 1989).
///
/// The 9 bending DOFs are ordered `[w0, rx0, ry0, w1, rx1, ry1, w2, rx2, ry2]`, where
/// `β_x = +θ_y` and `β_y = -θ_x`.
/// Indices `0..3` are vertices `0, 1, 2`; indices `3, 4, 5` are edge midpoints `0-1, 1-2, 2-0`.
///
/// Along each edge `k` with unit tangent `t = (c, s)`, the directional shear parameter
/// `φ_k = 12 * D_{b,s} * (t^T D_s^{-1} t) / L_k^2` depends strictly on the shared edge
/// `(L_k, ±t)` and material `(D_b, D_s)`. Consequently:
/// - Adjacent triangles sharing an edge have identical `φ_k`, preserving the exact constant-
///   curvature patch test (`< 1e-13`) on arbitrarily distorted 3D meshes.
/// - Strongly orthotropic/composite laminates (`G_1z != G_2z`, `E / G_12 >> 1`) resolve their
///   directional transverse shear stiffness along every edge accurately without isotropic averaging.
fn tri3_dkt_dst_beta_coeffs(
    xy: &[[f64; 2]; 3],
    d_b: &[[f64; 3]; 3],
    d_s: Option<&[[f64; 2]; 2]>,
) -> ([[f64; 9]; 6], [[f64; 9]; 6]) {
    let mut bx = [[0.0; 9]; 6];
    let mut by = [[0.0; 9]; 6];

    // Vertex values: β_x(a) = +θ_y(a), β_y(a) = -θ_x(a)
    for a in 0..3 {
        bx[a][3 * a + 2] = 1.0;
        by[a][3 * a + 1] = -1.0;
    }

    let inv_ds = d_s.and_then(|ds| {
        let det = ds[0][0] * ds[1][1] - ds[0][1] * ds[1][0];
        if det > 1e-30 {
            Some([
                [ds[1][1] / det, -ds[0][1] / det],
                [-ds[1][0] / det, ds[0][0] / det],
            ])
        } else {
            None
        }
    });

    // Midpoints on edges: 3 -> (0,1), 4 -> (1,2), 5 -> (2,0)
    let edges = [(3usize, 0usize, 1usize), (4, 1, 2), (5, 2, 0)];
    for (m, i, j) in edges {
        let dx = xy[j][0] - xy[i][0];
        let dy = xy[j][1] - xy[i][1];
        let l2 = dx * dx + dy * dy;
        let l = l2.sqrt();
        let c = dx / l;
        let s = dy / l;

        let phi = if let Some(ids) = inv_ds {
            if l2 > 0.0 {
                // Directional bending rigidity D_{b,s} = v^T D_b v for curvature along t = (c, s)
                let v = [c * c, s * s, 2.0 * c * s];
                let mut db_s = 0.0;
                for r in 0..3 {
                    db_s += v[r] * (d_b[r][0] * v[0] + d_b[r][1] * v[1] + d_b[r][2] * v[2]);
                }
                // Directional transverse shear compliance t^T D_s^{-1} t along t = (c, s)
                let inv_ds_s =
                    c * (ids[0][0] * c + ids[0][1] * s) + s * (ids[1][0] * c + ids[1][1] * s);
                (12.0 * db_s * inv_ds_s / l2).max(0.0)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let r1 = 1.0 / (1.0 + phi);
        let r2 = (1.0 - 2.0 * phi) / (4.0 * (1.0 + phi));

        let mut bs = [0.0; 9];
        let mut bn = [0.0; 9];
        // β_s(m) = r1 * (-1.5/l * (w_j - w_i)) - r2 * (β_s(i) + β_s(j))
        // where β_s(a) = c*θ_y(a) - s*θ_x(a)
        bs[3 * i] = 1.5 * r1 / l;
        bs[3 * j] = -1.5 * r1 / l;
        for a in [i, j] {
            bs[3 * a + 1] += r2 * s;
            bs[3 * a + 2] -= r2 * c;
            // β_n(m) = 0.5 * (β_n(i) + β_n(j)), where β_n(a) = s*θ_y(a) + c*θ_x(a)
            bn[3 * a + 1] += 0.5 * c;
            bn[3 * a + 2] += 0.5 * s;
        }

        for d in 0..9 {
            bx[m][d] = c * bs[d] + s * bn[d];
            by[m][d] = s * bs[d] - c * bn[d];
        }
    }

    (bx, by)
}

/// Evaluates 6-node quadratic triangle shape function derivatives `(dN_dxi, dN_deta)` at `(xi, eta)`.
/// Nodes: 0:(0,0), 1:(1,0), 2:(0,1), 3:(0.5,0), 4:(0.5,0.5), 5:(0,0.5).
#[inline]
fn tri6_shape_derivs(xi: f64, eta: f64) -> ([f64; 6], [f64; 6]) {
    let l0 = 1.0 - xi - eta;
    let dl0 = 1.0 - 4.0 * l0; // d/dxi [L0*(2*L0-1)] = -(4*L0 - 1)
    let dn_dxi = [
        dl0,
        4.0 * xi - 1.0,
        0.0,
        4.0 * (l0 - xi),
        4.0 * eta,
        -4.0 * eta,
    ];
    let dn_deta = [
        dl0,
        0.0,
        4.0 * eta - 1.0,
        -4.0 * xi,
        4.0 * xi,
        4.0 * (l0 - eta),
    ];
    (dn_dxi, dn_deta)
}

/// Computes the symmetric 18×18 global stiffness matrix for a 3D `Tri3` DKT/DST shell element.
pub fn tri3_shell_stiffness(
    geom: &Tri3ShellGeometry,
    mat: &ShellConstitutive,
) -> [[f64; 18]; 18] {
    let mut k_loc = [[0.0; 18]; 18];
    let xy = &geom.local_xy;
    let two_a = 2.0 * geom.area;

    // Affine Jacobian inverse:
    // d/dx = xi_x * d/dxi + eta_x * d/deta
    // d/dy = xi_y * d/dxi + eta_y * d/deta
    let xi_x = (xy[2][1] - xy[0][1]) / two_a;
    let eta_x = (xy[0][1] - xy[1][1]) / two_a;
    let xi_y = (xy[0][0] - xy[2][0]) / two_a;
    let eta_y = (xy[1][0] - xy[0][0]) / two_a;

    // Linear shape function gradients for CST membrane & drilling spin ω_z
    let dn1_dx = [-(xi_x + eta_x), xi_x, eta_x];
    let dn1_dy = [-(xi_y + eta_y), xi_y, eta_y];

    // 1. CST Membrane (exact 1-point integration)
    let mut bm = [[0.0; 18]; 3];
    if mat.has_membrane || mat.has_coupling {
        for a in 0..3 {
            let c = 6 * a;
            bm[0][c] = dn1_dx[a];
            bm[1][c + 1] = dn1_dy[a];
            bm[2][c] = dn1_dy[a];
            bm[2][c + 1] = dn1_dx[a];
        }
        if mat.has_membrane {
            add_bt_d_b_3x3(&mut k_loc, &bm, &mat.d_m, geom.area);
        }
    }

    // 2. DKT / DST Bending (+ DST transverse shear when MID3 present) & Coupling B
    if mat.has_bending || mat.has_coupling {
        let (bx_c, by_c) = tri3_dkt_dst_beta_coeffs(xy, &mat.d_b, mat.d_s.as_ref());
        let bend_map: [usize; 9] = [2, 3, 4, 8, 9, 10, 14, 15, 16];
        let mut k_bend = [[0.0; 9]; 9];

        // Exact 3-point triangle Gauss integration of ∫ B_b^T D_b B_b dA and coupling ∫ (B_m^T B B_b + B_b^T B B_m) dA
        for &(xi, eta, w_tri) in &TRI_GAUSS_3PT {
            let (dn_dxi, dn_deta) = tri6_shape_derivs(xi, eta);
            let mut dn_dx = [0.0; 6];
            let mut dn_dy = [0.0; 6];
            for m in 0..6 {
                dn_dx[m] = xi_x * dn_dxi[m] + eta_x * dn_deta[m];
                dn_dy[m] = xi_y * dn_dxi[m] + eta_y * dn_deta[m];
            }

            let mut bb = [[0.0; 9]; 3];
            for d in 0..9 {
                let mut bx_x = 0.0;
                let mut bx_y = 0.0;
                let mut by_x = 0.0;
                let mut by_y = 0.0;
                for m in 0..6 {
                    bx_x += dn_dx[m] * bx_c[m][d];
                    bx_y += dn_dy[m] * bx_c[m][d];
                    by_x += dn_dx[m] * by_c[m][d];
                    by_y += dn_dy[m] * by_c[m][d];
                }
                bb[0][d] = bx_x;
                bb[1][d] = by_y;
                bb[2][d] = bx_y + by_x;
            }
            if mat.has_bending {
                add_bt_d_b_3x3(&mut k_bend, &bb, &mat.d_b, geom.area * w_tri);
            }
            if mat.has_coupling {
                let mut bb18 = [[0.0; 18]; 3];
                for r in 0..3 {
                    for d in 0..9 {
                        bb18[r][bend_map[d]] = bb[r][d];
                    }
                }
                add_bt_d_c_sym_3x3(&mut k_loc, &bm, &bb18, &mat.d_mb, geom.area * w_tri);
            }
        }

        // DST transverse shear compliance term: A * B_q^T * D_s^{-1} * B_q
        if let Some(ds) = mat.d_s {
            let det_ds = ds[0][0] * ds[1][1] - ds[0][1] * ds[1][0];
            if det_ds > 0.0 {
                let inv_ds = [
                    [ds[1][1] / det_ds, -ds[0][1] / det_ds],
                    [-ds[1][0] / det_ds, ds[0][0] / det_ds],
                ];
                // Constant second derivatives of 6-node quadratic triangle shape functions
                const D2_XIXI: [f64; 6] = [4.0, 4.0, 0.0, -8.0, 0.0, 0.0];
                const D2_ETAETA: [f64; 6] = [4.0, 0.0, 4.0, 0.0, 0.0, -8.0];
                const D2_XIETA: [f64; 6] = [4.0, 0.0, 0.0, -4.0, 4.0, -4.0];

                let mut d2_xx = [0.0; 6];
                let mut d2_yy = [0.0; 6];
                let mut d2_xy = [0.0; 6];
                for m in 0..6 {
                    d2_xx[m] = xi_x * xi_x * D2_XIXI[m]
                        + 2.0 * xi_x * eta_x * D2_XIETA[m]
                        + eta_x * eta_x * D2_ETAETA[m];
                    d2_yy[m] = xi_y * xi_y * D2_XIXI[m]
                        + 2.0 * xi_y * eta_y * D2_XIETA[m]
                        + eta_y * eta_y * D2_ETAETA[m];
                    d2_xy[m] = xi_x * xi_y * D2_XIXI[m]
                        + (xi_x * eta_y + xi_y * eta_x) * D2_XIETA[m]
                        + eta_x * eta_y * D2_ETAETA[m];
                }

                // q = [∂M_xx/∂x + ∂M_xy/∂y, ∂M_xy/∂x + ∂M_yy/∂y]^T
                let mut bq = [[0.0; 9]; 2];
                for d in 0..9 {
                    let mut bx_xx = 0.0;
                    let mut bx_yy = 0.0;
                    let mut bx_xy = 0.0;
                    let mut by_xx = 0.0;
                    let mut by_yy = 0.0;
                    let mut by_xy = 0.0;
                    for m in 0..6 {
                        bx_xx += d2_xx[m] * bx_c[m][d];
                        bx_yy += d2_yy[m] * bx_c[m][d];
                        bx_xy += d2_xy[m] * bx_c[m][d];
                        by_xx += d2_xx[m] * by_c[m][d];
                        by_yy += d2_yy[m] * by_c[m][d];
                        by_xy += d2_xy[m] * by_c[m][d];
                    }
                    // κ_xx,x = bx_xx; κ_yy,x = by_xy; κ_xy,x = bx_xy + by_xx
                    // κ_xx,y = bx_xy; κ_yy,y = by_yy; κ_xy,y = bx_yy + by_xy
                    let dk_dx = [bx_xx, by_xy, bx_xy + by_xx];
                    let dk_dy = [bx_xy, by_yy, bx_yy + by_xy];
                    let dm_xx_dx = mat.d_b[0][0] * dk_dx[0]
                        + mat.d_b[0][1] * dk_dx[1]
                        + mat.d_b[0][2] * dk_dx[2];
                    let dm_xy_dy = mat.d_b[2][0] * dk_dy[0]
                        + mat.d_b[2][1] * dk_dy[1]
                        + mat.d_b[2][2] * dk_dy[2];
                    let dm_xy_dx = mat.d_b[2][0] * dk_dx[0]
                        + mat.d_b[2][1] * dk_dx[1]
                        + mat.d_b[2][2] * dk_dx[2];
                    let dm_yy_dy = mat.d_b[1][0] * dk_dy[0]
                        + mat.d_b[1][1] * dk_dy[1]
                        + mat.d_b[1][2] * dk_dy[2];
                    bq[0][d] = dm_xx_dx + dm_xy_dy;
                    bq[1][d] = dm_xy_dx + dm_yy_dy;
                }
                add_bt_d_b_2x2(&mut k_bend, &bq, &inv_ds, geom.area);
            }
        }

        // Scatter 9×9 bending+shear stiffness into 18×18 local stiffness
        for i in 0..9 {
            for j in 0..9 {
                k_loc[bend_map[i]][bend_map[j]] += k_bend[i][j];
            }
        }
    }

    // 3. Exact 3-point Hughes-Brezzi relative drilling stabilization (rank 3 on θ_z, exact 0 on RBM)
    let alpha_d = mat.drilling_alpha();
    if alpha_d > 0.0 {
        for &(xi, eta, w_tri) in &TRI_GAUSS_3PT {
            let n = [1.0 - xi - eta, xi, eta];
            let mut bd = [0.0; 18];
            for a in 0..3 {
                let c = 6 * a;
                bd[c] = 0.5 * dn1_dy[a];
                bd[c + 1] = -0.5 * dn1_dx[a];
                bd[c + 5] = n[a];
            }
            add_rank1_sym(&mut k_loc, &bd, alpha_d * geom.area * w_tri);
        }
    }

    // Apply ZOFFS offset projection if non-zero (Tri3 is flat, local_z = 0)
    if mat.z_offset != 0.0 {
        let dz = [mat.z_offset; 3];
        apply_rigid_link_stiffness::<3, 18>(&mut k_loc, &dz);
    }

    transform_stiffness_local_to_global::<3, 18>(&geom.frame, &k_loc)
}

/// Consistent 18-DOF global thermal load vector `f_th = ∫ (B_m^T N_th + B_b^T M_th) dA`
/// for a `Tri3` DKT/DST shell element.
pub fn tri3_shell_thermal_loads(
    geom: &Tri3ShellGeometry,
    mat: &ShellConstitutive,
    thermal: &ShellElemThermal<3>,
) -> [f64; 18] {
    if !mat.has_thermal_expansion() {
        return [0.0; 18];
    }
    let xy = &geom.local_xy;
    let two_a = 2.0 * geom.area;
    let xi_x = (xy[2][1] - xy[0][1]) / two_a;
    let eta_x = (xy[0][1] - xy[1][1]) / two_a;
    let xi_y = (xy[0][0] - xy[2][0]) / two_a;
    let eta_y = (xy[1][0] - xy[0][0]) / two_a;
    let dn1_dx = [-(xi_x + eta_x), xi_x, eta_x];
    let dn1_dy = [-(xi_y + eta_y), xi_y, eta_y];

    let bend_map: [usize; 9] = [2, 3, 4, 8, 9, 10, 14, 15, 16];
    let beta_coeffs = if mat.has_bending || mat.has_coupling {
        Some(tri3_dkt_dst_beta_coeffs(xy, &mat.d_b, mat.d_s.as_ref()))
    } else {
        None
    };

    let Some((t_val, t_init, t_prime)) = thermal.element_thermal() else {
        return [0.0; 18];
    };
    let (n_th, m_th) = mat.thermal_resultants(t_val, t_init, t_prime);
    let mut f_loc = [0.0; 18];
    for &(xi, eta, w_tri) in &TRI_GAUSS_3PT {
        let w = geom.area * w_tri;

        if mat.has_membrane || mat.has_coupling {
            for a in 0..3 {
                let c = 6 * a;
                f_loc[c] += w * (dn1_dx[a] * n_th[0] + dn1_dy[a] * n_th[2]);
                f_loc[c + 1] += w * (dn1_dy[a] * n_th[1] + dn1_dx[a] * n_th[2]);
            }
        }
        if let Some((ref bx_c, ref by_c)) = beta_coeffs {
            let (dn_dxi, dn_deta) = tri6_shape_derivs(xi, eta);
            let mut dn_dx = [0.0; 6];
            let mut dn_dy = [0.0; 6];
            for m in 0..6 {
                dn_dx[m] = xi_x * dn_dxi[m] + eta_x * dn_deta[m];
                dn_dy[m] = xi_y * dn_dxi[m] + eta_y * dn_deta[m];
            }
            for d in 0..9 {
                let mut bx_x = 0.0;
                let mut bx_y = 0.0;
                let mut by_x = 0.0;
                let mut by_y = 0.0;
                for m in 0..6 {
                    bx_x += dn_dx[m] * bx_c[m][d];
                    bx_y += dn_dy[m] * bx_c[m][d];
                    by_x += dn_dx[m] * by_c[m][d];
                    by_y += dn_dy[m] * by_c[m][d];
                }
                f_loc[bend_map[d]] +=
                    w * (bx_x * m_th[0] + by_y * m_th[1] + (bx_y + by_x) * m_th[2]);
            }
        }
    }

    if mat.z_offset != 0.0 {
        let dz = [mat.z_offset; 3];
        apply_rigid_link_force::<3, 18>(&mut f_loc, &dz);
    }
    transform_vec_local_to_global::<3, 18>(&geom.frame, &f_loc)
}

/// Recovers variationally exact internal forces `f_int = K_glob * u_e` and centroid global-frame
/// Cauchy stress & engineering strain for a `Tri3` DKT/DST shell element.
pub fn tri3_shell_recover(
    geom: &Tri3ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 18],
) -> ([f64; 18], [f64; 3], EngineeringStrain, Stress) {
    tri3_shell_recover_with_thermal(geom, mat, u_glob, None)
}

/// Thermal-aware recovery for a `Tri3` DKT/DST shell element.
pub fn tri3_shell_recover_with_thermal(
    geom: &Tri3ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 18],
    thermal: Option<&ShellElemThermal<3>>,
) -> ([f64; 18], [f64; 3], EngineeringStrain, Stress) {
    let ke = tri3_shell_stiffness(geom, mat);
    let mut f_int = matvec_sym(&ke, u_glob);
    if let Some(th) = thermal {
        let f_th = tri3_shell_thermal_loads(geom, mat, th);
        for i in 0..18 {
            f_int[i] -= f_th[i];
        }
    }

    let mut u_loc = transform_vec_global_to_local::<3, 18>(&geom.frame, u_glob);
    if mat.z_offset != 0.0 {
        let dz = [mat.z_offset; 3];
        apply_rigid_link_disp::<3, 18>(&mut u_loc, &dz);
    }

    let xy = &geom.local_xy;
    let two_a = 2.0 * geom.area;
    let xi_x = (xy[2][1] - xy[0][1]) / two_a;
    let eta_x = (xy[0][1] - xy[1][1]) / two_a;
    let xi_y = (xy[0][0] - xy[2][0]) / two_a;
    let eta_y = (xy[1][0] - xy[0][0]) / two_a;
    let dn1_dx = [-(xi_x + eta_x), xi_x, eta_x];
    let dn1_dy = [-(xi_y + eta_y), xi_y, eta_y];

    let mut eps_m = [0.0; 3];
    for a in 0..3 {
        let c = 6 * a;
        eps_m[0] += dn1_dx[a] * u_loc[c];
        eps_m[1] += dn1_dy[a] * u_loc[c + 1];
        eps_m[2] += dn1_dy[a] * u_loc[c] + dn1_dx[a] * u_loc[c + 1];
    }

    let mut kappa = [0.0; 3];
    if mat.has_bending || mat.has_coupling {
        let (bx_c, by_c) = tri3_dkt_dst_beta_coeffs(xy, &mat.d_b, mat.d_s.as_ref());
        let bend_map: [usize; 9] = [2, 3, 4, 8, 9, 10, 14, 15, 16];
        let u_b = [
            u_loc[bend_map[0]],
            u_loc[bend_map[1]],
            u_loc[bend_map[2]],
            u_loc[bend_map[3]],
            u_loc[bend_map[4]],
            u_loc[bend_map[5]],
            u_loc[bend_map[6]],
            u_loc[bend_map[7]],
            u_loc[bend_map[8]],
        ];
        // Evaluate curvature at triangle centroid (1/3, 1/3)
        let (dn_dxi, dn_deta) = tri6_shape_derivs(1.0 / 3.0, 1.0 / 3.0);
        let mut bx_m = [0.0; 6];
        let mut by_m = [0.0; 6];
        for m in 0..6 {
            for d in 0..9 {
                bx_m[m] += bx_c[m][d] * u_b[d];
                by_m[m] += by_c[m][d] * u_b[d];
            }
        }
        for m in 0..6 {
            let dnx = xi_x * dn_dxi[m] + eta_x * dn_deta[m];
            let dny = xi_y * dn_dxi[m] + eta_y * dn_deta[m];
            kappa[0] += dnx * bx_m[m];
            kappa[1] += dny * by_m[m];
            kappa[2] += dny * bx_m[m] + dnx * by_m[m];
        }
    }

    let g_off = geom.frame.local_to_global_vec([0.0, 0.0, mat.z_offset]);
    let gp_coord = [
        geom.frame.origin[0] + g_off[0],
        geom.frame.origin[1] + g_off[1],
        geom.frame.origin[2] + g_off[2],
    ];
    let pt_thermal = thermal.and_then(|th| {
        let (tv, tp) = if let Some(tp1) = th.tempp1 {
            (tp1.t_avg, tp1.t_prime)
        } else if let Some(tn) = th.t_nodes {
            ((tn[0] + tn[1] + tn[2]) / 3.0, 0.0)
        } else {
            return None;
        };
        let ti = th.t_init_nodes.map(|tin| (tin[0] + tin[1] + tin[2]) / 3.0);
        Some((tv, ti, tp))
    });
    let (eps_g, sig_g) =
        recover_shell_fiber_stress(&geom.frame, mat, eps_m, kappa, pt_thermal);
    (f_int, gp_coord, eps_g, sig_g)
}

/// Consistent 18-DOF global body force vector for a `Tri3` shell under body force per unit volume `b`.
pub fn tri3_shell_body_forces(
    geom: &Tri3ShellGeometry,
    mat: &ShellConstitutive,
    body_force_per_vol: [f64; 3],
) -> [f64; 18] {
    let b_loc = geom.frame.global_to_local_vec(body_force_per_vol);
    let share = geom.area * mat.thickness / 3.0;
    let mut f_loc = [0.0; 18];
    for a in 0..3 {
        f_loc[6 * a] = share * b_loc[0];
        f_loc[6 * a + 1] = share * b_loc[1];
        f_loc[6 * a + 2] = share * b_loc[2];
    }
    if mat.z_offset != 0.0 {
        let dz = [mat.z_offset; 3];
        apply_rigid_link_force::<3, 18>(&mut f_loc, &dz);
    }
    transform_vec_local_to_global::<3, 18>(&geom.frame, &f_loc)
}

/// Consistent 18-DOF global nodal load vector for a `Tri3` shell under linearly varying surface
/// tractions `[t0, t1, t2]` (force per unit area in global coordinates).
pub fn tri3_shell_surface_traction(
    geom: &Tri3ShellGeometry,
    mat: &ShellConstitutive,
    corner_tractions: &[[f64; 3]; 3],
) -> [f64; 18] {
    let mut f_glob = [0.0; 18];
    // Exact integral: ∫ L_a (Σ L_b t_b) dA = (A / 12) * (2 t_a + Σ_{b≠a} t_b)
    let c = geom.area / 12.0;
    for a in 0..3 {
        let b1 = (a + 1) % 3;
        let b2 = (a + 2) % 3;
        for k in 0..3 {
            f_glob[6 * a + k] =
                c * (2.0 * corner_tractions[a][k] + corner_tractions[b1][k] + corner_tractions[b2][k]);
        }
    }
    if mat.z_offset != 0.0 {
        let mut f_loc = transform_vec_global_to_local::<3, 18>(&geom.frame, &f_glob);
        let dz = [mat.z_offset; 3];
        apply_rigid_link_force::<3, 18>(&mut f_loc, &dz);
        return transform_vec_local_to_global::<3, 18>(&geom.frame, &f_loc);
    }
    f_glob
}

// ============================================================================
// Quad8 Mindlin-Reissner Shell (48 × 48 global stiffness, recovery, loads)
// ============================================================================

/// Computes the symmetric 48×48 global stiffness matrix for a 3D `Quad8` Mindlin-Reissner shell:
/// - `Quad8Formulation::ReducedShear` (default): 3D degenerated curved continuum Mindlin-Reissner
///   shell with nodal directors, 2×2 reduced integration (shear & membrane locking free) + tiny
///   3×3 rank stabilization + curved relative drilling stabilization.
/// - `Quad8Formulation::Mitc8`: planar MITC8 mixed-interpolated shell.
pub fn quad8_shell_stiffness(
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
) -> [[f64; 48]; 48] {
    if geom.formulation != fem_ir::Quad8Formulation::Mitc8 {
        return curved::curved_quad8_shell_stiffness(geom, mat);
    }
    let mitc = Mitc8::new(geom);
    let mut k_loc = [[0.0; 48]; 48];
    let ds = mat.effective_mindlin_ds(geom.area);
    let alpha_d = mat.drilling_alpha();

    // 1. 3×3 Gauss integration for membrane and bending (+ area-averaged N_bar for drilling stabilization)
    let mut n_bar = [0.0; 8];
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let (det_j, inv_j) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD8_GAUSS_WEIGHTS[gp];
        for a in 0..8 {
            n_bar[a] += s.n[a] * w / geom.area;
        }

        let (bm, bb) = if let Some(ref field) = mitc {
            if mat.has_bending {
                let bs = field.shear(xi, eta);
                add_bt_d_b_2x2(&mut k_loc, &bs, &ds, w);
            }
            field.in_layer(xi, eta)
        } else {
            let mut bm = [[0.0; 48]; 3];
            let mut bb = [[0.0; 48]; 3];
            for a in 0..8 {
                let dx = inv_j[0][0] * s.dn_dxi[a] + inv_j[0][1] * s.dn_deta[a];
                let dy = inv_j[1][0] * s.dn_dxi[a] + inv_j[1][1] * s.dn_deta[a];
                let c = 6 * a;
                bm[0][c] = dx;
                bm[1][c + 1] = dy;
                bm[2][c] = dy;
                bm[2][c + 1] = dx;
                bb[0][c + 4] = dx;
                bb[1][c + 3] = -dy;
                bb[2][c + 3] = -dx;
                bb[2][c + 4] = dy;
            }
            (bm, bb)
        };
        if mat.has_membrane {
            add_bt_d_b_3x3(&mut k_loc, &bm, &mat.d_m, w);
        }
        if mat.has_bending || mat.has_coupling {
            if mat.has_bending {
                add_bt_d_b_3x3(&mut k_loc, &bb, &mat.d_b, w);
            }
            if mat.has_coupling {
                add_bt_d_c_sym_3x3(&mut k_loc, &bm, &bb, &mat.d_mb, w);
            }
        }
    }

    // 2. Reduced shear is used only by the original serendipity element.
    if mat.has_bending && mitc.is_none() {
        for (gp, &(xi, eta)) in QUAD4_GAUSS_POINTS.iter().enumerate() {
            let s = quad8_shape(xi, eta);
            let (det_j, inv_j) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
            let w = det_j * QUAD4_GAUSS_WEIGHTS[gp];
            let mut bs = [[0.0; 48]; 2];
            for a in 0..8 {
                let dn_dx = inv_j[0][0] * s.dn_dxi[a] + inv_j[0][1] * s.dn_deta[a];
                let dn_dy = inv_j[1][0] * s.dn_dxi[a] + inv_j[1][1] * s.dn_deta[a];
                let c = 6 * a;
                // γ_xz = w,x + θ_y, γ_yz = w,y - θ_x
                bs[0][c + 2] = dn_dx;
                bs[0][c + 4] = s.n[a];
                bs[1][c + 2] = dn_dy;
                bs[1][c + 3] = -s.n[a];
            }
            add_bt_d_b_2x2(&mut k_loc, &bs, &ds, w);
        }
    }

    // 2b. 1-point reduced Hughes-Brezzi relative drilling penalty at (0, 0) + 3×3 hourglass stabilization
    if alpha_d > 0.0 {
        let s0 = quad8_shape(0.0, 0.0);
        let (_, inv_j0) = jacobian_2d(&s0.dn_dxi, &s0.dn_deta, &geom.local_xy);
        let mut bd0 = [0.0; 48];
        for a in 0..8 {
            let dn0_dx = inv_j0[0][0] * s0.dn_dxi[a] + inv_j0[0][1] * s0.dn_deta[a];
            let dn0_dy = inv_j0[1][0] * s0.dn_dxi[a] + inv_j0[1][1] * s0.dn_deta[a];
            let c = 6 * a;
            bd0[c] = 0.5 * dn0_dy;
            bd0[c + 1] = -0.5 * dn0_dx;
            bd0[c + 5] = n_bar[a];
        }
        add_rank1_sym(&mut k_loc, &bd0, alpha_d * geom.area);

        let alpha_h = 1e-3 * alpha_d;
        for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
            let s = quad8_shape(xi, eta);
            let (det_j, _) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
            let w = det_j * QUAD8_GAUSS_WEIGHTS[gp];
            let mut bh = [0.0; 48];
            for a in 0..8 {
                bh[6 * a + 5] = s.n[a] - n_bar[a];
            }
            add_rank1_sym(&mut k_loc, &bh, alpha_h * w);
        }
    }

    let mut dz = [0.0; 8];
    for a in 0..8 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_stiffness::<8, 48>(&mut k_loc, &dz);

    transform_stiffness_local_to_global::<8, 48>(&geom.frame, &k_loc)
}

/// Consistent 48-DOF global thermal load vector `f_th = ∫ (B_m^T N_th + B_b^T M_th) dA`
/// for a `Quad8` Mindlin-Reissner shell element.
pub fn quad8_shell_thermal_loads(
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
    thermal: &ShellElemThermal<8>,
) -> [f64; 48] {
    if geom.formulation != fem_ir::Quad8Formulation::Mitc8 {
        return curved::curved_quad8_shell_thermal_loads(geom, mat, thermal);
    }
    if !mat.has_thermal_expansion() {
        return [0.0; 48];
    }
    let Some((t_val, t_init, t_prime)) = thermal.element_thermal() else {
        return [0.0; 48];
    };
    let (n_th, m_th) = mat.thermal_resultants(t_val, t_init, t_prime);
    let mitc = Mitc8::new(geom);
    let mut f_loc = [0.0; 48];
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let (det_j, inv_j) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD8_GAUSS_WEIGHTS[gp];

        if let Some(ref field) = mitc {
            let (bm, bb) = field.in_layer(xi, eta);
            for i in 0..48 {
                for k in 0..3 {
                    if mat.has_membrane || mat.has_coupling {
                        f_loc[i] += w * bm[k][i] * n_th[k];
                    }
                    if mat.has_bending || mat.has_coupling {
                        f_loc[i] += w * bb[k][i] * m_th[k];
                    }
                }
            }
            continue;
        }
        for a in 0..8 {
            let dn_dx = inv_j[0][0] * s.dn_dxi[a] + inv_j[0][1] * s.dn_deta[a];
            let dn_dy = inv_j[1][0] * s.dn_dxi[a] + inv_j[1][1] * s.dn_deta[a];
            let c = 6 * a;
            if mat.has_membrane || mat.has_coupling {
                f_loc[c] += w * (dn_dx * n_th[0] + dn_dy * n_th[2]);
                f_loc[c + 1] += w * (dn_dy * n_th[1] + dn_dx * n_th[2]);
            }
            if mat.has_bending || mat.has_coupling {
                f_loc[c + 3] += w * (-dn_dy * m_th[1] - dn_dx * m_th[2]);
                f_loc[c + 4] += w * (dn_dx * m_th[0] + dn_dy * m_th[2]);
            }
        }
    }

    let mut dz = [0.0; 8];
    for a in 0..8 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_force::<8, 48>(&mut f_loc, &dz);
    transform_vec_local_to_global::<8, 48>(&geom.frame, &f_loc)
}

/// Recovers variationally exact internal forces `f_int = K_glob * u_e` and 9 Gauss-point
/// global-frame Cauchy stresses & engineering strains for a `Quad8` shell element.
pub fn quad8_shell_recover(
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 48],
) -> ([f64; 48], [[f64; 3]; 9], [EngineeringStrain; 9], [Stress; 9]) {
    quad8_shell_recover_with_thermal(geom, mat, u_glob, None)
}

/// Thermal-aware recovery for a `Quad8` shell element.
pub fn quad8_shell_recover_with_thermal(
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
    u_glob: &[f64; 48],
    thermal: Option<&ShellElemThermal<8>>,
) -> ([f64; 48], [[f64; 3]; 9], [EngineeringStrain; 9], [Stress; 9]) {
    if geom.formulation != fem_ir::Quad8Formulation::Mitc8 {
        return curved::curved_quad8_shell_recover_with_thermal(geom, mat, u_glob, thermal);
    }
    let ke = quad8_shell_stiffness(geom, mat);
    let mut f_int = matvec_sym(&ke, u_glob);
    if let Some(th) = thermal {
        let f_th = quad8_shell_thermal_loads(geom, mat, th);
        for i in 0..48 {
            f_int[i] -= f_th[i];
        }
    }

    let mut u_loc = transform_vec_global_to_local::<8, 48>(&geom.frame, u_glob);
    let mut dz = [0.0; 8];
    for a in 0..8 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_disp::<8, 48>(&mut u_loc, &dz);

    let mitc = Mitc8::new(geom);
    let mut gp_coords = [[0.0; 3]; 9];
    let mut strains = [EngineeringStrain::ZERO; 9];
    let mut stresses = [Stress::ZERO; 9];

    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let (_, inv_j) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);

        let mut x_loc = 0.0;
        let mut y_loc = 0.0;
        let mut eps_m = [0.0; 3];
        let mut kappa = [0.0; 3];

        for a in 0..8 {
            x_loc += s.n[a] * geom.local_xy[a][0];
            y_loc += s.n[a] * geom.local_xy[a][1];
            let dn_dx = inv_j[0][0] * s.dn_dxi[a] + inv_j[0][1] * s.dn_deta[a];
            let dn_dy = inv_j[1][0] * s.dn_dxi[a] + inv_j[1][1] * s.dn_deta[a];
            let c = 6 * a;
            let u = u_loc[c];
            let v = u_loc[c + 1];
            let rx = u_loc[c + 3];
            let ry = u_loc[c + 4];
            eps_m[0] += dn_dx * u;
            eps_m[1] += dn_dy * v;
            eps_m[2] += dn_dy * u + dn_dx * v;
            kappa[0] += dn_dx * ry;
            kappa[1] -= dn_dy * rx;
            kappa[2] += dn_dy * ry - dn_dx * rx;
        }

        if let Some(ref field) = mitc {
            (eps_m, kappa) = field.strains(xi, eta, &u_loc);
        }
        let g_pt = geom.frame.local_to_global_vec([x_loc, y_loc, mat.z_offset]);
        gp_coords[gp] = [
            geom.frame.origin[0] + g_pt[0],
            geom.frame.origin[1] + g_pt[1],
            geom.frame.origin[2] + g_pt[2],
        ];
        let pt_thermal = thermal.and_then(|th| th.element_thermal());
        let (eps_g, sig_g) =
            recover_shell_fiber_stress(&geom.frame, mat, eps_m, kappa, pt_thermal);
        strains[gp] = eps_g;
        stresses[gp] = sig_g;
    }

    (f_int, gp_coords, strains, stresses)
}

/// Consistent 48-DOF global body force vector for a `Quad8` shell under body force per unit volume `b`.
pub fn quad8_shell_body_forces(
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
    body_force_per_vol: [f64; 3],
) -> [f64; 48] {
    if geom.formulation != fem_ir::Quad8Formulation::Mitc8 {
        return curved::curved_quad8_shell_body_forces(geom, mat, body_force_per_vol);
    }
    let b_loc = geom.frame.global_to_local_vec(body_force_per_vol);
    let t_surf = [
        b_loc[0] * mat.thickness,
        b_loc[1] * mat.thickness,
        b_loc[2] * mat.thickness,
    ];
    let mut f_loc = [0.0; 48];
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s = quad8_shape(xi, eta);
        let (det_j, _) = jacobian_2d(&s.dn_dxi, &s.dn_deta, &geom.local_xy);
        let w = det_j * QUAD8_GAUSS_WEIGHTS[gp];
        for a in 0..8 {
            let na_w = s.n[a] * w;
            f_loc[6 * a] += na_w * t_surf[0];
            f_loc[6 * a + 1] += na_w * t_surf[1];
            f_loc[6 * a + 2] += na_w * t_surf[2];
        }
    }
    let mut dz = [0.0; 8];
    for a in 0..8 {
        dz[a] = mat.z_offset - geom.local_z[a];
    }
    apply_rigid_link_force::<8, 48>(&mut f_loc, &dz);
    transform_vec_local_to_global::<8, 48>(&geom.frame, &f_loc)
}

/// Consistent 48-DOF global nodal load vector for a `Quad8` shell under bilinear corner tractions
/// (`corner_tractions.len() == 4`) or quadratic 8-node tractions (`corner_tractions.len() == 8`).
pub fn quad8_shell_surface_traction(
    coords_3d: &[[f64; 3]; 8],
    geom: &Quad8ShellGeometry,
    mat: &ShellConstitutive,
    tractions: &[[f64; 3]],
) -> [f64; 48] {
    let mut f_glob = [0.0; 48];
    let is_corner_only = tractions.len() == 4;
    for (gp, &(xi, eta)) in QUAD8_GAUSS_POINTS.iter().enumerate() {
        let s8 = quad8_shape(xi, eta);
        let mut dx_dxi = [0.0; 3];
        let mut dx_deta = [0.0; 3];
        for a in 0..8 {
            for k in 0..3 {
                dx_dxi[k] += s8.dn_dxi[a] * coords_3d[a][k];
                dx_deta[k] += s8.dn_deta[a] * coords_3d[a][k];
            }
        }
        let mut t_gp = [0.0; 3];
        if is_corner_only {
            let s4 = quad4_shape(xi, eta);
            for a in 0..4 {
                for k in 0..3 {
                    t_gp[k] += s4.n[a] * tractions[a][k];
                }
            }
        } else {
            for a in 0..8 {
                for k in 0..3 {
                    t_gp[k] += s8.n[a] * tractions[a][k];
                }
            }
        }
        let da = norm3(cross3(dx_dxi, dx_deta)) * QUAD8_GAUSS_WEIGHTS[gp];
        for a in 0..8 {
            let w = s8.n[a] * da;
            f_glob[6 * a] += w * t_gp[0];
            f_glob[6 * a + 1] += w * t_gp[1];
            f_glob[6 * a + 2] += w * t_gp[2];
            if mat.z_offset != 0.0 && geom.formulation != fem_ir::Quad8Formulation::Mitc8 {
                let m = cross3(geom.directors[a], scale3(t_gp, w * mat.z_offset));
                f_glob[6 * a + 3] += m[0];
                f_glob[6 * a + 4] += m[1];
                f_glob[6 * a + 5] += m[2];
            }
        }
    }
    if mat.z_offset != 0.0 && geom.formulation == fem_ir::Quad8Formulation::Mitc8 {
        let mut f_loc = transform_vec_global_to_local::<8, 48>(&geom.frame, &f_glob);
        let dz = [mat.z_offset; 8];
        apply_rigid_link_force::<8, 48>(&mut f_loc, &dz);
        return transform_vec_local_to_global::<8, 48>(&geom.frame, &f_loc);
    }
    f_glob
}

// ============================================================================
// Internal linear-algebra & coordinate transform helpers
// ============================================================================

fn recover_shell_fiber_stress(
    frame: &ShellFrame,
    mat: &ShellConstitutive,
    eps_m: [f64; 3],
    kappa: [f64; 3],
    pt_thermal: Option<(f64, Option<f64>, f64)>,
) -> (EngineeringStrain, Stress) {
    let (n_th, m_th) = match pt_thermal {
        Some((tv, ti, tp)) if mat.has_thermal_expansion() => mat.thermal_resultants(tv, ti, tp),
        _ => ([0.0; 3], [0.0; 3]),
    };

    let eval_at_z = |z: f64| -> ([f64; 3], [f64; 3], f64) {
        let eps = [
            eps_m[0] + z * kappa[0],
            eps_m[1] + z * kappa[1],
            eps_m[2] + z * kappa[2],
        ];
        let mut sig = [0.0; 3];
        if mat.is_composite || mat.has_coupling {
            let mut n_mech = [0.0; 3];
            let mut m_mech = [0.0; 3];
            for i in 0..3 {
                n_mech[i] = -n_th[i];
                m_mech[i] = -m_th[i];
                for j in 0..3 {
                    n_mech[i] += mat.d_m[i][j] * eps_m[j] + mat.d_mb[i][j] * kappa[j];
                    m_mech[i] += mat.d_mb[i][j] * eps_m[j] + mat.d_b[i][j] * kappa[j];
                }
            }
            let inv_t = 1.0 / mat.thickness;
            let z_factor = 12.0 * z / (mat.thickness * mat.thickness * mat.thickness);
            for i in 0..3 {
                sig[i] = n_mech[i] * inv_t + m_mech[i] * z_factor;
            }
        } else {
            let (dt_m, t_prime) = match pt_thermal {
                Some((tv, ti, tp)) => (tv - ti.unwrap_or(mat.tref_m), tp),
                None => (0.0, 0.0),
            };
            let eps_m_el = [
                eps_m[0] - mat.alpha_m[0] * dt_m,
                eps_m[1] - mat.alpha_m[1] * dt_m,
                eps_m[2] - mat.alpha_m[2] * dt_m,
            ];
            let kappa_el = [
                kappa[0] - mat.alpha_b[0] * t_prime,
                kappa[1] - mat.alpha_b[1] * t_prime,
                kappa[2] - mat.alpha_b[2] * t_prime,
            ];
            if mat.has_membrane {
                for i in 0..3 {
                    for j in 0..3 {
                        sig[i] += mat.c_m[i][j] * eps_m_el[j];
                    }
                }
            }
            if mat.has_bending {
                for i in 0..3 {
                    for j in 0..3 {
                        sig[i] += z * mat.c_b[i][j] * kappa_el[j];
                    }
                }
            }
        }
        let vm = (sig[0] * sig[0] - sig[0] * sig[1] + sig[1] * sig[1] + 3.0 * sig[2] * sig[2])
            .max(0.0)
            .sqrt();
        (eps, sig, vm)
    };

    let (e2, s2, vm2) = eval_at_z(mat.z2);
    let (e1, s1, vm1) = eval_at_z(mat.z1);
    let (eps_loc, sig_loc) = if vm1 > vm2 { (e1, s1) } else { (e2, s2) };

    let s_mat = [
        [sig_loc[0], sig_loc[2], 0.0],
        [sig_loc[2], sig_loc[1], 0.0],
        [0.0, 0.0, 0.0],
    ];
    let sg = frame.rotate_sym_tensor_to_global(s_mat);
    let stress = Stress([sg[0][0], sg[1][1], sg[2][2], sg[0][1], sg[1][2], sg[2][0]]);

    let e_mat = [
        [eps_loc[0], 0.5 * eps_loc[2], 0.0],
        [0.5 * eps_loc[2], eps_loc[1], 0.0],
        [0.0, 0.0, 0.0],
    ];
    let eg = frame.rotate_sym_tensor_to_global(e_mat);
    let strain = EngineeringStrain([
        eg[0][0],
        eg[1][1],
        eg[2][2],
        2.0 * eg[0][1],
        2.0 * eg[1][2],
        2.0 * eg[2][0],
    ]);

    (strain, stress)
}

#[inline]
pub(crate) fn jacobian_2d<const N: usize>(
    dn_dxi: &[f64; N],
    dn_deta: &[f64; N],
    xy: &[[f64; 2]; N],
) -> (f64, [[f64; 2]; 2]) {
    let mut j00 = 0.0;
    let mut j01 = 0.0;
    let mut j10 = 0.0;
    let mut j11 = 0.0;
    for a in 0..N {
        j00 += dn_dxi[a] * xy[a][0];
        j01 += dn_dxi[a] * xy[a][1];
        j10 += dn_deta[a] * xy[a][0];
        j11 += dn_deta[a] * xy[a][1];
    }
    let det = j00 * j11 - j01 * j10;
    if det.abs() <= 1e-30 {
        return (det, [[0.0; 2]; 2]);
    }
    let inv_det = 1.0 / det;
    (det, [[j11 * inv_det, -j01 * inv_det], [-j10 * inv_det, j00 * inv_det]])
}

#[inline]
fn add_bt_d_b_3x3<const N: usize>(
    k: &mut [[f64; N]; N],
    b: &[[f64; N]; 3],
    d: &[[f64; 3]; 3],
    w: f64,
) {
    let mut db = [[0.0; N]; 3];
    for r in 0..3 {
        for col in 0..N {
            db[r][col] = w * (d[r][0] * b[0][col] + d[r][1] * b[1][col] + d[r][2] * b[2][col]);
        }
    }
    for i in 0..N {
        let bi0 = b[0][i];
        let bi1 = b[1][i];
        let bi2 = b[2][i];
        if bi0 == 0.0 && bi1 == 0.0 && bi2 == 0.0 {
            continue;
        }
        for j in i..N {
            let v = bi0 * db[0][j] + bi1 * db[1][j] + bi2 * db[2][j];
            k[i][j] += v;
            if i != j {
                k[j][i] += v;
            }
        }
    }
}

/// Accumulates symmetric membrane-bending coupling `w * (B_m^T D_{mb} B_b + B_b^T D_{mb}^T B_m)` into `k`.
#[inline]
fn add_bt_d_c_sym_3x3<const N: usize>(
    k: &mut [[f64; N]; N],
    bm: &[[f64; N]; 3],
    bb: &[[f64; N]; 3],
    d: &[[f64; 3]; 3],
    w: f64,
) {
    let mut d_bb = [[0.0; N]; 3];
    let mut d_bm = [[0.0; N]; 3];
    for r in 0..3 {
        for col in 0..N {
            d_bb[r][col] = w * (d[r][0] * bb[0][col] + d[r][1] * bb[1][col] + d[r][2] * bb[2][col]);
            d_bm[r][col] = w * (d[0][r] * bm[0][col] + d[1][r] * bm[1][col] + d[2][r] * bm[2][col]);
        }
    }
    for i in 0..N {
        let mi0 = bm[0][i];
        let mi1 = bm[1][i];
        let mi2 = bm[2][i];
        let bi0 = bb[0][i];
        let bi1 = bb[1][i];
        let bi2 = bb[2][i];
        if mi0 == 0.0 && mi1 == 0.0 && mi2 == 0.0 && bi0 == 0.0 && bi1 == 0.0 && bi2 == 0.0 {
            continue;
        }
        for j in i..N {
            let v = (mi0 * d_bb[0][j] + mi1 * d_bb[1][j] + mi2 * d_bb[2][j])
                + (bi0 * d_bm[0][j] + bi1 * d_bm[1][j] + bi2 * d_bm[2][j]);
            k[i][j] += v;
            if i != j {
                k[j][i] += v;
            }
        }
    }
}

#[inline]
fn add_bt_d_b_2x2<const N: usize>(
    k: &mut [[f64; N]; N],
    b: &[[f64; N]; 2],
    d: &[[f64; 2]; 2],
    w: f64,
) {
    let mut db = [[0.0; N]; 2];
    for r in 0..2 {
        for col in 0..N {
            db[r][col] = w * (d[r][0] * b[0][col] + d[r][1] * b[1][col]);
        }
    }
    for i in 0..N {
        let bi0 = b[0][i];
        let bi1 = b[1][i];
        if bi0 == 0.0 && bi1 == 0.0 {
            continue;
        }
        for j in i..N {
            let v = bi0 * db[0][j] + bi1 * db[1][j];
            k[i][j] += v;
            if i != j {
                k[j][i] += v;
            }
        }
    }
}

#[inline]
fn add_rank1_sym<const N: usize>(k: &mut [[f64; N]; N], v: &[f64; N], scale: f64) {
    for i in 0..N {
        let vi = v[i] * scale;
        if vi == 0.0 {
            continue;
        }
        for j in i..N {
            let val = vi * v[j];
            k[i][j] += val;
            if i != j {
                k[j][i] += val;
            }
        }
    }
}

/// Applies the rigid-link offset transformation `K <- H^T K H` where at each node `a`:
/// `u_ref = u_grid + dz[a] * θ_y`, `v_ref = v_grid - dz[a] * θ_x`.
pub(crate) fn apply_rigid_link_stiffness<const NODES: usize, const DOFS: usize>(
    k: &mut [[f64; DOFS]; DOFS],
    dz: &[f64; NODES],
) {
    debug_assert_eq!(NODES * 6, DOFS);
    if dz.iter().all(|&z| z == 0.0) {
        return;
    }
    // Step 1: M = K * H (modify columns 6b+3 and 6b+4)
    for r in 0..DOFS {
        for b in 0..NODES {
            let z = dz[b];
            if z == 0.0 {
                continue;
            }
            let c = 6 * b;
            let k_ru = k[r][c];
            let k_rv = k[r][c + 1];
            k[r][c + 3] -= z * k_rv;
            k[r][c + 4] += z * k_ru;
        }
    }
    // Step 2: K_new = H^T * M (modify rows 6a+3 and 6a+4)
    for a in 0..NODES {
        let z = dz[a];
        if z == 0.0 {
            continue;
        }
        let r = 6 * a;
        for c in 0..DOFS {
            let m_uc = k[r][c];
            let m_vc = k[r + 1][c];
            k[r + 3][c] -= z * m_vc;
            k[r + 4][c] += z * m_uc;
        }
    }
    // Enforce exact floating-point symmetry
    for i in 0..DOFS {
        for j in (i + 1)..DOFS {
            let avg = 0.5 * (k[i][j] + k[j][i]);
            k[i][j] = avg;
            k[j][i] = avg;
        }
    }
}

/// Transforms local grid displacements `d_grid` to reference-plane displacements `d_ref = H * d_grid`.
pub(crate) fn apply_rigid_link_disp<const NODES: usize, const DOFS: usize>(
    u_loc: &mut [f64; DOFS],
    dz: &[f64; NODES],
) {
    debug_assert_eq!(NODES * 6, DOFS);
    for a in 0..NODES {
        let z = dz[a];
        if z == 0.0 {
            continue;
        }
        let c = 6 * a;
        let rx = u_loc[c + 3];
        let ry = u_loc[c + 4];
        u_loc[c] += z * ry;
        u_loc[c + 1] -= z * rx;
    }
}

/// Transforms local reference-plane forces `f_ref` to grid forces `f_grid = H^T * f_ref`.
fn apply_rigid_link_force<const NODES: usize, const DOFS: usize>(
    f_loc: &mut [f64; DOFS],
    dz: &[f64; NODES],
) {
    debug_assert_eq!(NODES * 6, DOFS);
    for a in 0..NODES {
        let z = dz[a];
        if z == 0.0 {
            continue;
        }
        let c = 6 * a;
        let fx = f_loc[c];
        let fy = f_loc[c + 1];
        f_loc[c + 3] -= z * fy;
        f_loc[c + 4] += z * fx;
    }
}

/// Transforms a local `DOFS × DOFS` stiffness matrix into global coordinates via block-orthogonal
/// `K_glob = T^T K_loc T`, where each 3×3 block transforms as `Q * K_loc_block * Q^T`.
pub(crate) fn transform_stiffness_local_to_global<const NODES: usize, const DOFS: usize>(
    frame: &ShellFrame,
    k_loc: &[[f64; DOFS]; DOFS],
) -> [[f64; DOFS]; DOFS] {
    debug_assert_eq!(NODES * 6, DOFS);
    let n_blocks = NODES * 2; // 2 blocks of 3 DOFs per node (translations, rotations)
    let mut k_glob = [[0.0; DOFS]; DOFS];

    for bi in 0..n_blocks {
        let r0 = 3 * bi;
        for bj in bi..n_blocks {
            let c0 = 3 * bj;
            // tmp = Q * K_loc_block (Q[p][a] = basis[a][p])
            let mut tmp = [[0.0; 3]; 3];
            for p in 0..3 {
                for b in 0..3 {
                    let mut acc = 0.0;
                    for a in 0..3 {
                        acc += frame.basis[a][p] * k_loc[r0 + a][c0 + b];
                    }
                    tmp[p][b] = acc;
                }
            }
            // res = tmp * Q^T
            for p in 0..3 {
                for q in 0..3 {
                    let mut acc = 0.0;
                    for b in 0..3 {
                        acc += tmp[p][b] * frame.basis[b][q];
                    }
                    k_glob[r0 + p][c0 + q] = acc;
                    if bi != bj {
                        k_glob[c0 + q][r0 + p] = acc;
                    }
                }
            }
        }
    }

    // Symmetrize diagonal 3×3 blocks exactly
    for bi in 0..n_blocks {
        let r0 = 3 * bi;
        for p in 0..3 {
            for q in (p + 1)..3 {
                let avg = 0.5 * (k_glob[r0 + p][r0 + q] + k_glob[r0 + q][r0 + p]);
                k_glob[r0 + p][r0 + q] = avg;
                k_glob[r0 + q][r0 + p] = avg;
            }
        }
    }

    k_glob
}

pub(crate) fn transform_vec_global_to_local<const NODES: usize, const DOFS: usize>(
    frame: &ShellFrame,
    v_glob: &[f64; DOFS],
) -> [f64; DOFS] {
    debug_assert_eq!(NODES * 6, DOFS);
    let mut out = [0.0; DOFS];
    for b in 0..(NODES * 2) {
        let i = 3 * b;
        let loc = frame.global_to_local_vec([v_glob[i], v_glob[i + 1], v_glob[i + 2]]);
        out[i] = loc[0];
        out[i + 1] = loc[1];
        out[i + 2] = loc[2];
    }
    out
}

fn transform_vec_local_to_global<const NODES: usize, const DOFS: usize>(
    frame: &ShellFrame,
    v_loc: &[f64; DOFS],
) -> [f64; DOFS] {
    debug_assert_eq!(NODES * 6, DOFS);
    let mut out = [0.0; DOFS];
    for b in 0..(NODES * 2) {
        let i = 3 * b;
        let glob = frame.local_to_global_vec([v_loc[i], v_loc[i + 1], v_loc[i + 2]]);
        out[i] = glob[0];
        out[i + 1] = glob[1];
        out[i + 2] = glob[2];
    }
    out
}

#[inline]
fn matvec_sym<const N: usize>(a: &[[f64; N]; N], x: &[f64; N]) -> [f64; N] {
    let mut y = [0.0; N];
    for i in 0..N {
        let mut acc = 0.0;
        for j in 0..N {
            acc += a[i][j] * x[j];
        }
        y[i] = acc;
    }
    y
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn shell_geom_error(
    msg: impl Into<String>,
    elem_id: Option<ElemId>,
    external_elem_id: Option<i64>,
) -> kernel::telemetry::DiagnosticError {
    let mut err = domain_error(DOMAIN_FEM, DomainErrorCode::NegativeJacobian, msg);
    if let Some(eid) = elem_id {
        err = err.with_context_usize("elem_id", eid.0);
    }
    if let Some(ext) = external_elem_id {
        err = err.with_context_i64("external_elem_id", ext);
    }
    err
}
