//! Hyperbolic conservation-law solvers built on WENO5-JS + Rusanov/HLL + SSPRK3:
//! - 1D Compressible Euler equations (`rho, rho*u, E`, ideal gas `gamma`) with
//!   characteristic-wise (Roe-eigenvector) or primitive-variable WENO5-JS reconstruction
//!   and exact analytical Toro 1D Riemann reference solver
//! - 1D and 2D Viscous Burgers equations (`du/dt + div(0.5 * u^2) = nu * Delta u`)

use kernel::data_plane::FieldBuffer;
use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::fdm_error;
use crate::grid::{
    fill_ghosts_1d_slice, AxisBoundary, BoundaryCondition, StructuredGrid1D, StructuredGrid2D,
};
use crate::stencil::{laplacian_1d, laplacian_2d, StencilOrder};
use crate::weno::{
    compute_cfl_dt, hll_flux_sys, rusanov_flux_scalar, rusanov_flux_sys, ssprk3_step_scalar,
    ssprk3_step_sys, weno5_js_left, weno5_js_right, weno5_reconstruct_interfaces,
};

/// Numerical Riemann flux scheme for hyperbolic solvers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FluxScheme {
    /// Local Lax-Friedrichs (Rusanov) flux.
    Rusanov,
    /// Harten-Lax-van Leer (HLL) Riemann flux with Einfeldt Roe-averaged signal speeds.
    #[default]
    Hll,
}

/// WENO5 variable projection mode for 1D compressible Euler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EulerReconstruction {
    /// Characteristic-wise WENO5-JS via local Roe-averaged eigenvectors (Jiang & Shu 1996).
    #[default]
    CharacteristicWeno5,
    /// Component-wise WENO5-JS on primitive variables `(rho, u, p)`.
    PrimitiveWeno5,
}

/// Primitive 1D Euler state `(rho, u, p)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Euler1DPrimitive {
    pub rho: f64,
    pub u: f64,
    pub p: f64,
}

impl Euler1DPrimitive {
    pub const fn new(rho: f64, u: f64, p: f64) -> Self {
        Self { rho, u, p }
    }

    #[inline]
    pub fn to_conservative(self, gamma: f64) -> [f64; 3] {
        let e = self.p / (gamma - 1.0) + 0.5 * self.rho * self.u * self.u;
        [self.rho, self.rho * self.u, e]
    }

    #[inline]
    pub fn from_conservative(cons: [f64; 3], gamma: f64) -> KernelResult<Self> {
        let rho = cons[0];
        if !rho.is_finite() || rho <= 0.0 {
            return Err(fdm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!("Non-positive or non-finite density encountered: rho={rho}"),
            ));
        }
        let u = cons[1] / rho;
        let p = (gamma - 1.0) * (cons[2] - 0.5 * rho * u * u);
        if !p.is_finite() || p <= 0.0 {
            return Err(fdm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!("Non-positive or non-finite pressure encountered: p={p}, rho={rho}, u={u}"),
            ));
        }
        Ok(Self { rho, u, p })
    }

    #[inline]
    pub fn sound_speed(self, gamma: f64) -> f64 {
        (gamma * self.p / self.rho).sqrt()
    }
}

#[inline]
fn euler_flux_from_cons(cons: [f64; 3], gamma: f64) -> ([f64; 3], f64, f64) {
    let rho = cons[0];
    let u = cons[1] / rho;
    let p = ((gamma - 1.0) * (cons[2] - 0.5 * rho * u * u)).max(1e-15);
    let c = (gamma * p / rho).sqrt();
    let f = [cons[1], cons[1] * u + p, u * (cons[2] + p)];
    (f, u, c)
}

#[inline]
fn is_positive_cons(cons: [f64; 3], gamma: f64) -> bool {
    let rho = cons[0];
    if !rho.is_finite() || rho <= 1e-14 {
        return false;
    }
    let u = cons[1] / rho;
    let p = (gamma - 1.0) * (cons[2] - 0.5 * rho * u * u);
    p.is_finite() && p > 1e-14
}

/// Configuration for the 1D Compressible Euler WENO5-JS + SSPRK3 solver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Euler1DConfig {
    pub gamma: f64,
    pub cfl: f64,
    pub t_end: f64,
    pub flux: FluxScheme,
    pub reconstruction: EulerReconstruction,
    pub max_steps: usize,
}

impl Default for Euler1DConfig {
    fn default() -> Self {
        Self {
            gamma: 1.4,
            cfl: 0.45,
            t_end: 0.2,
            flux: FluxScheme::Hll,
            reconstruction: EulerReconstruction::CharacteristicWeno5,
            max_steps: 200_000,
        }
    }
}

/// Result of a 1D Compressible Euler simulation with L1 `FieldBuffer` outputs.
#[derive(Debug, Clone)]
pub struct Euler1DResult {
    pub rho: FieldBuffer,
    pub velocity: FieldBuffer,
    pub pressure: FieldBuffer,
    pub energy: FieldBuffer,
    pub final_time: f64,
    pub steps: usize,
}

impl Euler1DResult {
    pub fn rho_slice(&self) -> &[f64] {
        self.rho.as_f64_slice().expect("rho has F64 dtype")
    }
    pub fn velocity_slice(&self) -> &[f64] {
        self.velocity.as_f64_slice().expect("velocity has F64 dtype")
    }
    pub fn pressure_slice(&self) -> &[f64] {
        self.pressure.as_f64_slice().expect("pressure has F64 dtype")
    }
    pub fn energy_slice(&self) -> &[f64] {
        self.energy.as_f64_slice().expect("energy has F64 dtype")
    }
}

/// Generates standard Sod shock tube initial condition (`x < x0`: `(1.0, 0.0, 1.0)`,
/// `x >= x0`: `(0.125, 0.0, 0.1)`).
pub fn sod_shock_tube_ic(grid: &StructuredGrid1D, diaphragm_x: f64) -> Vec<Euler1DPrimitive> {
    (0..grid.nx)
        .map(|i| {
            if grid.x(i) < diaphragm_x {
                Euler1DPrimitive::new(1.0, 0.0, 1.0)
            } else {
                Euler1DPrimitive::new(0.125, 0.0, 0.1)
            }
        })
        .collect()
}

fn pad_euler_cons(
    grid: &StructuredGrid1D,
    u: &[[f64; 3]],
    bc: AxisBoundary,
) -> KernelResult<Vec<[f64; 3]>> {
    let n = grid.nx;
    let ng = grid.ghost_width;
    let mut padded = vec![[0.0; 3]; n + 2 * ng];
    padded[ng..ng + n].copy_from_slice(u);

    if bc.is_periodic() {
        for g in 0..ng {
            padded[ng - 1 - g] = padded[ng + (n - 1 - (g % n))];
            padded[ng + n + g] = padded[ng + (g % n)];
        }
        return Ok(padded);
    }

    // Low boundary
    match bc.low {
        BoundaryCondition::ZeroGradient | BoundaryCondition::Neumann(_) => {
            let edge = padded[ng];
            for g in 0..ng {
                padded[ng - 1 - g] = edge;
            }
        }
        BoundaryCondition::Dirichlet(_) => {
            // Reflective solid wall (flip normal momentum)
            for g in 0..ng {
                let mut m = padded[ng + g.min(n - 1)];
                m[1] = -m[1];
                padded[ng - 1 - g] = m;
            }
        }
        BoundaryCondition::Periodic => unreachable!(),
    }

    // High boundary
    match bc.high {
        BoundaryCondition::ZeroGradient | BoundaryCondition::Neumann(_) => {
            let edge = padded[ng + n - 1];
            for g in 0..ng {
                padded[ng + n + g] = edge;
            }
        }
        BoundaryCondition::Dirichlet(_) => {
            for g in 0..ng {
                let mut m = padded[ng + n - 1 - g.min(n - 1)];
                m[1] = -m[1];
                padded[ng + n + g] = m;
            }
        }
        BoundaryCondition::Periodic => unreachable!(),
    }

    Ok(padded)
}

/// Computes Roe-averaged left and right eigenvector matrices `L` and `R` at an interface
/// between conservative states `u_l` and `u_r`.
#[inline]
fn roe_eigenvectors(u_l: [f64; 3], u_r: [f64; 3], gamma: f64) -> ([[f64; 3]; 3], [[f64; 3]; 3]) {
    let rho_l = u_l[0].max(1e-14);
    let vel_l = u_l[1] / rho_l;
    let p_l = ((gamma - 1.0) * (u_l[2] - 0.5 * rho_l * vel_l * vel_l)).max(1e-14);
    let h_l = (u_l[2] + p_l) / rho_l;

    let rho_r = u_r[0].max(1e-14);
    let vel_r = u_r[1] / rho_r;
    let p_r = ((gamma - 1.0) * (u_r[2] - 0.5 * rho_r * vel_r * vel_r)).max(1e-14);
    let h_r = (u_r[2] + p_r) / rho_r;

    let sl = rho_l.sqrt();
    let sr = rho_r.sqrt();
    let inv_s = 1.0 / (sl + sr);

    let u_roe = (sl * vel_l + sr * vel_r) * inv_s;
    let h_roe = (sl * h_l + sr * h_r) * inv_s;
    let c2 = ((gamma - 1.0) * (h_roe - 0.5 * u_roe * u_roe)).max(1e-14);
    let c_roe = c2.sqrt();

    let b1 = (gamma - 1.0) / c2;
    let b2 = 0.5 * u_roe * u_roe * b1;

    let l_mat = [
        [
            0.5 * (b2 + u_roe / c_roe),
            -0.5 * (b1 * u_roe + 1.0 / c_roe),
            0.5 * b1,
        ],
        [1.0 - b2, b1 * u_roe, -b1],
        [
            0.5 * (b2 - u_roe / c_roe),
            -0.5 * (b1 * u_roe - 1.0 / c_roe),
            0.5 * b1,
        ],
    ];

    let r_mat = [
        [1.0, 1.0, 1.0],
        [u_roe - c_roe, u_roe, u_roe + c_roe],
        [h_roe - u_roe * c_roe, 0.5 * u_roe * u_roe, h_roe + u_roe * c_roe],
    ];

    (l_mat, r_mat)
}

#[inline]
fn mat3_vec3(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn euler_interface_flux(u_l: [f64; 3], u_r: [f64; 3], gamma: f64, scheme: FluxScheme) -> [f64; 3] {
    let (f_l, vel_l, c_l) = euler_flux_from_cons(u_l, gamma);
    let (f_r, vel_r, c_r) = euler_flux_from_cons(u_r, gamma);

    match scheme {
        FluxScheme::Rusanov => {
            let smax = (vel_l.abs() + c_l).max(vel_r.abs() + c_r);
            rusanov_flux_sys(u_l, u_r, f_l, f_r, smax)
        }
        FluxScheme::Hll => {
            // Einfeldt wave speed estimates combining direct and Roe-averaged characteristics
            let rho_l = u_l[0].max(1e-14);
            let rho_r = u_r[0].max(1e-14);
            let p_l = ((gamma - 1.0) * (u_l[2] - 0.5 * rho_l * vel_l * vel_l)).max(1e-14);
            let p_r = ((gamma - 1.0) * (u_r[2] - 0.5 * rho_r * vel_r * vel_r)).max(1e-14);
            let h_l = (u_l[2] + p_l) / rho_l;
            let h_r = (u_r[2] + p_r) / rho_r;
            let sl_rt = rho_l.sqrt();
            let sr_rt = rho_r.sqrt();
            let inv_s = 1.0 / (sl_rt + sr_rt);
            let u_roe = (sl_rt * vel_l + sr_rt * vel_r) * inv_s;
            let h_roe = (sl_rt * h_l + sr_rt * h_r) * inv_s;
            let c_roe = ((gamma - 1.0) * (h_roe - 0.5 * u_roe * u_roe))
                .max(1e-14)
                .sqrt();

            let s_l = (vel_l - c_l).min(u_roe - c_roe);
            let s_r = (vel_r + c_r).max(u_roe + c_roe);
            hll_flux_sys(u_l, u_r, f_l, f_r, s_l, s_r)
        }
    }
}

/// Solves the 1D Compressible Euler equations using 5th-order WENO5-JS reconstruction,
/// HLL or Rusanov numerical flux, and 3rd-order TVD SSPRK3 time integration with
/// automatic CFL step-size control.
pub fn solve_euler_1d(
    grid: &StructuredGrid1D,
    initial: &[Euler1DPrimitive],
    config: &Euler1DConfig,
) -> KernelResult<Euler1DResult> {
    if grid.ghost_width < 3 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Euler WENO5 requires ghost_width >= 3, got {}", grid.ghost_width),
        ));
    }
    if initial.len() != grid.nx {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Initial Euler state length {} != grid.nx {}", initial.len(), grid.nx),
        ));
    }
    if !config.gamma.is_finite() || config.gamma <= 1.0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Ideal gas gamma must be finite and > 1.0, got {}", config.gamma),
        ));
    }
    if !config.t_end.is_finite() || config.t_end < 0.0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("t_end must be finite and >= 0, got {}", config.t_end),
        ));
    }

    let n = grid.nx;
    let ng = grid.ghost_width;
    let dx = grid.dx();
    let inv_dx = 1.0 / dx;
    let gamma = config.gamma;

    let mut cons: Vec<[f64; 3]> = initial.iter().map(|w| w.to_conservative(gamma)).collect();
    for &c in &cons {
        let _ = Euler1DPrimitive::from_conservative(c, gamma)?;
    }

    let mut t = 0.0;
    let mut steps = 0usize;
    let mut fluxes = vec![[0.0; 3]; n + 1];

    while t < config.t_end - 1e-14 {
        if steps >= config.max_steps {
            return Err(fdm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!("Euler 1D solver exceeded max_steps ({})", config.max_steps),
            ));
        }

        // Compute maximum characteristic wave speed |u| + c
        let mut max_speed = 0.0_f64;
        for &cell in &cons {
            let w = Euler1DPrimitive::from_conservative(cell, gamma)?;
            max_speed = max_speed.max(w.u.abs() + w.sound_speed(gamma));
        }
        let dt = compute_cfl_dt(config.cfl, dx, max_speed, config.t_end - t)?;

        ssprk3_step_sys(&mut cons, t, dt, |state, _time, rhs| {
            let padded = pad_euler_cons(grid, state, grid.bc_x)?;
            for f in 0..=n {
                let i = f + ng - 1; // left cell of interface f
                let (mut ul, mut ur) = match config.reconstruction {
                    EulerReconstruction::CharacteristicWeno5 => {
                        let (l_mat, r_mat) = roe_eigenvectors(padded[i], padded[i + 1], gamma);
                        let mut char_l = [[0.0; 5]; 3];
                        let mut char_r = [[0.0; 5]; 3];
                        for s in 0..5 {
                            let wl = mat3_vec3(&l_mat, padded[i - 2 + s]);
                            let wr = mat3_vec3(&l_mat, padded[i - 1 + s]);
                            for c in 0..3 {
                                char_l[c][s] = wl[c];
                                char_r[c][s] = wr[c];
                            }
                        }
                        let mut ql_char = [0.0; 3];
                        let mut qr_char = [0.0; 3];
                        for c in 0..3 {
                            ql_char[c] = weno5_js_left(
                                char_l[c][0],
                                char_l[c][1],
                                char_l[c][2],
                                char_l[c][3],
                                char_l[c][4],
                            );
                            qr_char[c] = weno5_js_right(
                                char_r[c][0],
                                char_r[c][1],
                                char_r[c][2],
                                char_r[c][3],
                                char_r[c][4],
                            );
                        }
                        (mat3_vec3(&r_mat, ql_char), mat3_vec3(&r_mat, qr_char))
                    }
                    EulerReconstruction::PrimitiveWeno5 => {
                        let mut pl_s = [[0.0; 5]; 3];
                        let mut pr_s = [[0.0; 5]; 3];
                        for s in 0..5 {
                            let wl = Euler1DPrimitive::from_conservative(padded[i - 2 + s], gamma)?;
                            let wr = Euler1DPrimitive::from_conservative(padded[i - 1 + s], gamma)?;
                            pl_s[0][s] = wl.rho;
                            pl_s[1][s] = wl.u;
                            pl_s[2][s] = wl.p;
                            pr_s[0][s] = wr.rho;
                            pr_s[1][s] = wr.u;
                            pr_s[2][s] = wr.p;
                        }
                        let wl_rec = Euler1DPrimitive::new(
                            weno5_js_left(pl_s[0][0], pl_s[0][1], pl_s[0][2], pl_s[0][3], pl_s[0][4]),
                            weno5_js_left(pl_s[1][0], pl_s[1][1], pl_s[1][2], pl_s[1][3], pl_s[1][4]),
                            weno5_js_left(pl_s[2][0], pl_s[2][1], pl_s[2][2], pl_s[2][3], pl_s[2][4]),
                        );
                        let wr_rec = Euler1DPrimitive::new(
                            weno5_js_right(pr_s[0][0], pr_s[0][1], pr_s[0][2], pr_s[0][3], pr_s[0][4]),
                            weno5_js_right(pr_s[1][0], pr_s[1][1], pr_s[1][2], pr_s[1][3], pr_s[1][4]),
                            weno5_js_right(pr_s[2][0], pr_s[2][1], pr_s[2][2], pr_s[2][3], pr_s[2][4]),
                        );
                        (
                            wl_rec.to_conservative(gamma),
                            wr_rec.to_conservative(gamma),
                        )
                    }
                };

                // Positivity-preserving local 1st-order fallback if high-order state overshoots vacuum
                if !is_positive_cons(ul, gamma) {
                    ul = padded[i];
                }
                if !is_positive_cons(ur, gamma) {
                    ur = padded[i + 1];
                }

                fluxes[f] = euler_interface_flux(ul, ur, gamma, config.flux);
            }

            for i in 0..n {
                for c in 0..3 {
                    rhs[i][c] = -(fluxes[i + 1][c] - fluxes[i][c]) * inv_dx;
                }
            }
            Ok(())
        })?;

        // Validate positivity & finiteness after every step
        for &cell in &cons {
            let _ = Euler1DPrimitive::from_conservative(cell, gamma)?;
        }

        t += dt;
        steps += 1;
    }

    let mut rho_vec = Vec::with_capacity(n);
    let mut u_vec = Vec::with_capacity(n);
    let mut p_vec = Vec::with_capacity(n);
    let mut e_vec = Vec::with_capacity(n);
    for &cell in &cons {
        let w = Euler1DPrimitive::from_conservative(cell, gamma)?;
        rho_vec.push(w.rho);
        u_vec.push(w.u);
        p_vec.push(w.p);
        e_vec.push(cell[2]);
    }

    Ok(Euler1DResult {
        rho: grid.to_field_buffer("rho", Some("kg/m^3".to_string()), rho_vec)?,
        velocity: grid.to_field_buffer("u", Some("m/s".to_string()), u_vec)?,
        pressure: grid.to_field_buffer("p", Some("Pa".to_string()), p_vec)?,
        energy: grid.to_field_buffer("E", Some("J/m^3".to_string()), e_vec)?,
        final_time: t,
        steps,
    })
}

// ============================================================================
// Exact Analytical 1D Riemann Solver (Toro Ch. 4)
// ============================================================================

fn riemann_pressure_fn(p: f64, state: Euler1DPrimitive, gamma: f64) -> (f64, f64) {
    let c = state.sound_speed(gamma);
    if p > state.p {
        // Shock wave
        let a = 2.0 / ((gamma + 1.0) * state.rho);
        let b = (gamma - 1.0) / (gamma + 1.0) * state.p;
        let qrt = (a / (p + b)).sqrt();
        let f = (p - state.p) * qrt;
        let df = qrt * (1.0 - 0.5 * (p - state.p) / (p + b));
        (f, df)
    } else {
        // Rarefaction wave
        let pr = p / state.p;
        let exp1 = (gamma - 1.0) / (2.0 * gamma);
        let exp2 = -(gamma + 1.0) / (2.0 * gamma);
        let f = (2.0 * c / (gamma - 1.0)) * (pr.powf(exp1) - 1.0);
        let df = (1.0 / (state.rho * c)) * pr.powf(exp2);
        (f, df)
    }
}

/// Evaluates the exact analytical solution of the 1D ideal-gas Riemann problem `(left, right)`
/// with diaphragm at `x0`, evaluated at coordinate `x` and time `t > 0` (Toro Ch. 4).
pub fn exact_riemann_1d(
    left: Euler1DPrimitive,
    right: Euler1DPrimitive,
    gamma: f64,
    x0: f64,
    x: f64,
    t: f64,
) -> Euler1DPrimitive {
    if t <= 0.0 {
        return if x < x0 { left } else { right };
    }
    let c_l = left.sound_speed(gamma);
    let c_r = right.sound_speed(gamma);
    let du = right.u - left.u;

    // Two-rarefaction initial guess for p*
    let exp_tr = (gamma - 1.0) / (2.0 * gamma);
    let p_tr = ((c_l + c_r - 0.5 * (gamma - 1.0) * du)
        / (c_l / left.p.powf(exp_tr) + c_r / right.p.powf(exp_tr)))
    .max(1e-8)
    .powf(1.0 / exp_tr);

    let mut p_star = p_tr.max(1e-8);
    for _ in 0..100 {
        let (fl, dfl) = riemann_pressure_fn(p_star, left, gamma);
        let (fr, dfr) = riemann_pressure_fn(p_star, right, gamma);
        let f = fl + fr + du;
        let df = dfl + dfr;
        let p_new = (p_star - f / df).max(1e-12);
        if (p_new - p_star).abs() / (0.5 * (p_new + p_star)) < 1e-12 {
            p_star = p_new;
            break;
        }
        p_star = p_new;
    }

    let (fl, _) = riemann_pressure_fn(p_star, left, gamma);
    let (fr, _) = riemann_pressure_fn(p_star, right, gamma);
    let u_star = 0.5 * (left.u + right.u) + 0.5 * (fr - fl);

    let s = (x - x0) / t;
    let gm1 = gamma - 1.0;
    let gp1 = gamma + 1.0;
    let g_ratio = gm1 / gp1;

    if s <= u_star {
        // Left of contact discontinuity
        if p_star > left.p {
            // Left shock
            let pml = p_star / left.p;
            let s_l = left.u - c_l * ((gp1 / (2.0 * gamma)) * pml + gm1 / (2.0 * gamma)).sqrt();
            if s <= s_l {
                left
            } else {
                let rho_star = left.rho * ((pml + g_ratio) / (g_ratio * pml + 1.0));
                Euler1DPrimitive::new(rho_star, u_star, p_star)
            }
        } else {
            // Left rarefaction
            let s_hl = left.u - c_l;
            if s <= s_hl {
                left
            } else {
                let c_ml = c_l * (p_star / left.p).powf(gm1 / (2.0 * gamma));
                let s_tl = u_star - c_ml;
                if s > s_tl {
                    let rho_star = left.rho * (p_star / left.p).powf(1.0 / gamma);
                    Euler1DPrimitive::new(rho_star, u_star, p_star)
                } else {
                    let c_fan = (2.0 / gp1) * (c_l + 0.5 * gm1 * (left.u - s));
                    let u_fan = (2.0 / gp1) * (c_l + 0.5 * gm1 * left.u + s);
                    let base = c_fan / c_l;
                    let rho_fan = left.rho * base.powf(2.0 / gm1);
                    let p_fan = left.p * base.powf(2.0 * gamma / gm1);
                    Euler1DPrimitive::new(rho_fan, u_fan, p_fan)
                }
            }
        }
    } else {
        // Right of contact discontinuity
        if p_star > right.p {
            // Right shock
            let pmr = p_star / right.p;
            let s_r = right.u + c_r * ((gp1 / (2.0 * gamma)) * pmr + gm1 / (2.0 * gamma)).sqrt();
            if s >= s_r {
                right
            } else {
                let rho_star = right.rho * ((pmr + g_ratio) / (g_ratio * pmr + 1.0));
                Euler1DPrimitive::new(rho_star, u_star, p_star)
            }
        } else {
            // Right rarefaction
            let s_hr = right.u + c_r;
            if s >= s_hr {
                right
            } else {
                let c_mr = c_r * (p_star / right.p).powf(gm1 / (2.0 * gamma));
                let s_tr = u_star + c_mr;
                if s < s_tr {
                    let rho_star = right.rho * (p_star / right.p).powf(1.0 / gamma);
                    Euler1DPrimitive::new(rho_star, u_star, p_star)
                } else {
                    let c_fan = (2.0 / gp1) * (c_r - 0.5 * gm1 * (right.u - s));
                    let u_fan = (2.0 / gp1) * (-c_r + 0.5 * gm1 * right.u + s);
                    let base = c_fan / c_r;
                    let rho_fan = right.rho * base.powf(2.0 / gm1);
                    let p_fan = right.p * base.powf(2.0 * gamma / gm1);
                    Euler1DPrimitive::new(rho_fan, u_fan, p_fan)
                }
            }
        }
    }
}

// ============================================================================
// 1D & 2D Viscous Burgers Solvers (`du/dt + div(0.5 * u^2) = nu * Delta u`)
// ============================================================================

/// Exact analytical viscous Burgers traveling-wave shock solution:
/// `u(x, t) = u_mean - u_jump * tanh(u_jump * (x - x0 - u_mean * t) / (2 * nu))`.
#[inline]
pub fn burgers_traveling_wave_exact(
    x: f64,
    t: f64,
    u_mean: f64,
    u_jump: f64,
    x0: f64,
    nu: f64,
) -> f64 {
    let arg = u_jump * (x - x0 - u_mean * t) / (2.0 * nu);
    u_mean - u_jump * arg.tanh()
}

/// Configuration for the 1D Viscous Burgers solver (`du/dt + d(0.5 u^2)/dx = nu * d^2 u/dx^2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Burgers1DConfig {
    pub nu: f64,
    pub cfl: f64,
    pub t_end: f64,
    pub viscous_order: StencilOrder,
    pub max_steps: usize,
}

impl Default for Burgers1DConfig {
    fn default() -> Self {
        Self {
            nu: 0.02,
            cfl: 0.4,
            t_end: 0.5,
            viscous_order: StencilOrder::Fourth,
            max_steps: 200_000,
        }
    }
}

/// Result of a 1D Viscous Burgers solve.
#[derive(Debug, Clone)]
pub struct Burgers1DResult {
    pub field: FieldBuffer,
    pub final_time: f64,
    pub steps: usize,
}

impl Burgers1DResult {
    pub fn values(&self) -> &[f64] {
        self.field.as_f64_slice().expect("Burgers1D field has F64 dtype")
    }
}

/// Solves 1D Viscous Burgers `du/dt + d(0.5 u^2)/dx = nu * d^2 u / dx^2` using
/// WENO5-JS + Rusanov convective flux, 2nd/4th-order central viscous diffusion, and SSPRK3.
pub fn solve_burgers_1d(
    grid: &StructuredGrid1D,
    u0: &[f64],
    config: &Burgers1DConfig,
) -> KernelResult<Burgers1DResult> {
    if grid.ghost_width < 3 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Burgers 1D WENO5 requires ghost_width >= 3, got {}", grid.ghost_width),
        ));
    }
    if u0.len() != grid.nx {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Initial field length {} != grid.nx {}", u0.len(), grid.nx),
        ));
    }
    if !config.nu.is_finite() || config.nu < 0.0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Viscosity nu must be finite and >= 0, got {}", config.nu),
        ));
    }

    let n = grid.nx;
    let ng = grid.ghost_width;
    let dx = grid.dx();
    let inv_dx = 1.0 / dx;

    let mut u = u0.to_vec();
    let mut t = 0.0;
    let mut steps = 0usize;

    while t < config.t_end - 1e-14 {
        if steps >= config.max_steps {
            return Err(fdm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!("Burgers 1D solver exceeded max_steps ({})", config.max_steps),
            ));
        }

        let max_u = u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let dt_adv = compute_cfl_dt(config.cfl, dx, max_u, config.t_end - t)?;
        let dt_diff = if config.nu > 0.0 {
            // 4th-order central 1D stencil spectral radius is 16/(3 h^2); 0.25*cfl is strictly stable
            0.25 * config.cfl * dx * dx / config.nu
        } else {
            config.t_end - t
        };
        let dt = dt_adv.min(dt_diff).min(config.t_end - t);

        ssprk3_step_scalar(&mut u, t, dt, |state, _time, rhs| {
            let padded = grid.pad_with_ghosts(state)?;
            let (ql, qr) = weno5_reconstruct_interfaces(&padded, n, ng)?;
            let mut flux = vec![0.0; n + 1];
            for f in 0..=n {
                let fl = 0.5 * ql[f] * ql[f];
                let fr = 0.5 * qr[f] * qr[f];
                let smax = ql[f].abs().max(qr[f].abs());
                flux[f] = rusanov_flux_scalar(ql[f], qr[f], fl, fr, smax);
            }
            for i in 0..n {
                rhs[i] = -(flux[i + 1] - flux[i]) * inv_dx;
            }
            if config.nu > 0.0 {
                let lap = laplacian_1d(grid, state, config.viscous_order)?;
                for i in 0..n {
                    rhs[i] += config.nu * lap[i];
                }
            }
            Ok(())
        })?;

        if !u.iter().all(|v| v.is_finite()) {
            return Err(fdm_error(
                ErrorCode::NUMERICAL_FAILURE,
                "Non-finite value encountered in Burgers 1D solver",
            ));
        }
        t += dt;
        steps += 1;
    }

    let field = grid.to_field_buffer("u", None, u)?;
    Ok(Burgers1DResult {
        field,
        final_time: t,
        steps,
    })
}

/// Configuration for the 2D scalar Viscous Burgers solver:
/// `du/dt + d(0.5 u^2)/dx + d(0.5 u^2)/dy = nu * (d^2 u/dx^2 + d^2 u/dy^2)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Burgers2DConfig {
    pub nu: f64,
    pub cfl: f64,
    pub t_end: f64,
    pub viscous_order: StencilOrder,
    pub max_steps: usize,
}

impl Default for Burgers2DConfig {
    fn default() -> Self {
        Self {
            nu: 0.05,
            cfl: 0.35,
            t_end: 0.2,
            viscous_order: StencilOrder::Second,
            max_steps: 100_000,
        }
    }
}

/// Result of a 2D Viscous Burgers solve.
#[derive(Debug, Clone)]
pub struct Burgers2DResult {
    pub field: FieldBuffer,
    pub final_time: f64,
    pub steps: usize,
}

impl Burgers2DResult {
    pub fn values(&self) -> &[f64] {
        self.field.as_f64_slice().expect("Burgers2D field has F64 dtype")
    }
}

/// Solves 2D scalar Viscous Burgers `du/dt + d(0.5 u^2)/dx + d(0.5 u^2)/dy = nu * Delta u`
/// using dimension-by-dimension WENO5-JS + Rusanov fluxes, central viscous Laplacian, and SSPRK3.
pub fn solve_burgers_2d(
    grid: &StructuredGrid2D,
    u0: &[f64],
    config: &Burgers2DConfig,
) -> KernelResult<Burgers2DResult> {
    if grid.ghost_width < 3 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Burgers 2D WENO5 requires ghost_width >= 3, got {}", grid.ghost_width),
        ));
    }
    if u0.len() != grid.len() {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Initial field length {} != grid.len() {}", u0.len(), grid.len()),
        ));
    }
    if !config.nu.is_finite() || config.nu < 0.0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Viscosity nu must be finite and >= 0, got {}", config.nu),
        ));
    }

    let nx = grid.nx;
    let ny = grid.ny;
    let ng = grid.ghost_width;
    let dx = grid.dx();
    let dy = grid.dy();
    let inv_dx = 1.0 / dx;
    let inv_dy = 1.0 / dy;
    let h_min = dx.min(dy);

    let mut u = u0.to_vec();
    let mut t = 0.0;
    let mut steps = 0usize;

    while t < config.t_end - 1e-14 {
        if steps >= config.max_steps {
            return Err(fdm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!("Burgers 2D solver exceeded max_steps ({})", config.max_steps),
            ));
        }

        let max_u = u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let dt_adv = if max_u > 1e-14 {
            config.cfl * h_min / (2.0 * max_u)
        } else {
            config.t_end - t
        };
        let dt_diff = if config.nu > 0.0 {
            0.15 * config.cfl * h_min * h_min / config.nu
        } else {
            config.t_end - t
        };
        let dt = dt_adv.min(dt_diff).min(config.t_end - t);

        ssprk3_step_scalar(&mut u, t, dt, |state, _time, rhs| {
            rhs.fill(0.0);

            // X-direction WENO5-JS convective flux divergence
            let mut row_pad = vec![0.0; nx + 2 * ng];
            for j in 0..ny {
                row_pad[ng..ng + nx].copy_from_slice(&state[j * nx..(j + 1) * nx]);
                fill_ghosts_1d_slice(&mut row_pad, nx, ng, dx, grid.layout, grid.bc_x)?;
                let (ql, qr) = weno5_reconstruct_interfaces(&row_pad, nx, ng)?;
                let mut fx = vec![0.0; nx + 1];
                for f in 0..=nx {
                    let smax = ql[f].abs().max(qr[f].abs());
                    fx[f] = rusanov_flux_scalar(ql[f], qr[f], 0.5 * ql[f] * ql[f], 0.5 * qr[f] * qr[f], smax);
                }
                for i in 0..nx {
                    rhs[j * nx + i] -= (fx[i + 1] - fx[i]) * inv_dx;
                }
            }

            // Y-direction WENO5-JS convective flux divergence
            let mut col_pad = vec![0.0; ny + 2 * ng];
            for i in 0..nx {
                for j in 0..ny {
                    col_pad[ng + j] = state[j * nx + i];
                }
                fill_ghosts_1d_slice(&mut col_pad, ny, ng, dy, grid.layout, grid.bc_y)?;
                let (ql, qr) = weno5_reconstruct_interfaces(&col_pad, ny, ng)?;
                let mut fy = vec![0.0; ny + 1];
                for f in 0..=ny {
                    let smax = ql[f].abs().max(qr[f].abs());
                    fy[f] = rusanov_flux_scalar(ql[f], qr[f], 0.5 * ql[f] * ql[f], 0.5 * qr[f] * qr[f], smax);
                }
                for j in 0..ny {
                    rhs[j * nx + i] -= (fy[j + 1] - fy[j]) * inv_dy;
                }
            }

            // Viscous diffusion
            if config.nu > 0.0 {
                let lap = laplacian_2d(grid, state, config.viscous_order)?;
                for k in 0..state.len() {
                    rhs[k] += config.nu * lap[k];
                }
            }
            Ok(())
        })?;

        if !u.iter().all(|v| v.is_finite()) {
            return Err(fdm_error(
                ErrorCode::NUMERICAL_FAILURE,
                "Non-finite value encountered in Burgers 2D solver",
            ));
        }
        t += dt;
        steps += 1;
    }

    let field = grid.to_field_buffer("u", None, u)?;
    Ok(Burgers2DResult {
        field,
        final_time: t,
        steps,
    })
}
