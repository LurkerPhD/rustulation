//! 2D regular Cartesian background Eulerian grid for explicit MLS-MPM / APIC-MPM
//! with Sticky, Slip, Coulomb Friction wall boundaries, analytical rigid-body obstacles,
//! and CFL acoustic wave-speed timestep estimation.

use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::mpm_error;

/// Parallel chunking threshold for deterministic `std::thread::scope` grid node updates.
const PARALLEL_GRID_THRESHOLD: usize = 8192;

/// Wall or rigid-obstacle boundary condition enforced on Eulerian grid nodes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallBoundary {
    /// No velocity constraint on the wall.
    Free,
    /// Zero normal velocity (`v · n = 0`), free tangential sliding (bilateral roller wall).
    Slip,
    /// Alias variant for free-slip boundary (`v · n = 0`, free tangential sliding).
    FreeSlip,
    /// Zero normal and tangential velocity (`v = v_wall`, no-slip fixed wall).
    Sticky,
    /// Separating Coulomb friction boundary (Stomakhin et al. 2013 / Klár et al. 2016 / Anura3D):
    /// blocks inward normal velocity (`v_rel · n < 0`), applies Coulomb tangential friction
    /// with coefficient `mu >= 0` (`mu == 0.0` is separating frictionless contact), and allows
    /// clean separation when `v_rel · n >= 0`.
    Friction { mu: f64 },
}

impl WallBoundary {
    pub fn validate(&self) -> KernelResult<()> {
        if let Self::Friction { mu } = *self {
            if !mu.is_finite() || mu < 0.0 {
                return Err(mpm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Coulomb friction coefficient mu must be finite and >= 0, got {mu}"),
                ));
            }
        }
        Ok(())
    }
}

/// Analytical 2D rigid-body obstacle / plane enforced during the grid velocity update.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum RigidObstacle {
    /// Rigid half-space `{ x : (x - point) · normal <= 0 }`, where `normal` is the unit
    /// outward normal pointing INTO the free material domain.
    HalfSpace {
        point: [f64; 2],
        normal: [f64; 2],
        velocity: [f64; 2],
        boundary: WallBoundary,
    },
    /// Rigid circular disk `{ x : ||x - center|| <= radius }`.
    Disk {
        center: [f64; 2],
        radius: f64,
        velocity: [f64; 2],
        boundary: WallBoundary,
    },
    /// Axis-aligned rigid box `[min_x, max_x] × [min_y, max_y]`.
    Box2D {
        min: [f64; 2],
        max: [f64; 2],
        velocity: [f64; 2],
        boundary: WallBoundary,
    },
}

impl RigidObstacle {
    /// Constructs a validated analytical rigid plane / half-space, normalizing `normal`.
    pub fn half_space(
        point: [f64; 2],
        normal: [f64; 2],
        velocity: [f64; 2],
        boundary: WallBoundary,
    ) -> KernelResult<Self> {
        boundary.validate()?;
        if !point.iter().chain(&normal).chain(&velocity).all(|v| v.is_finite()) {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "RigidObstacle::HalfSpace parameters must be finite",
            ));
        }
        let nrm = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
        if nrm <= 1e-15 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "RigidObstacle::HalfSpace normal must be non-zero",
            ));
        }
        Ok(Self::HalfSpace {
            point,
            normal: [normal[0] / nrm, normal[1] / nrm],
            velocity,
            boundary,
        })
    }

    /// Constructs a validated analytical rigid disk obstacle.
    pub fn disk(
        center: [f64; 2],
        radius: f64,
        velocity: [f64; 2],
        boundary: WallBoundary,
    ) -> KernelResult<Self> {
        boundary.validate()?;
        if !center.iter().chain(&velocity).all(|v| v.is_finite())
            || !radius.is_finite()
            || radius <= 0.0
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "RigidObstacle::Disk parameters must be finite with radius > 0",
            ));
        }
        Ok(Self::Disk {
            center,
            radius,
            velocity,
            boundary,
        })
    }

    /// Constructs a validated axis-aligned rigid box obstacle.
    pub fn box_2d(
        min: [f64; 2],
        max: [f64; 2],
        velocity: [f64; 2],
        boundary: WallBoundary,
    ) -> KernelResult<Self> {
        boundary.validate()?;
        if !min.iter().chain(&max).chain(&velocity).all(|v| v.is_finite())
            || max[0] <= min[0]
            || max[1] <= min[1]
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "RigidObstacle::Box2D requires finite min < max",
            ));
        }
        Ok(Self::Box2D {
            min,
            max,
            velocity,
            boundary,
        })
    }

    pub fn validate(&self) -> KernelResult<()> {
        match *self {
            Self::HalfSpace {
                point,
                normal,
                velocity,
                boundary,
            } => {
                Self::half_space(point, normal, velocity, boundary)?;
                Ok(())
            }
            Self::Disk {
                center,
                radius,
                velocity,
                boundary,
            } => {
                Self::disk(center, radius, velocity, boundary)?;
                Ok(())
            }
            Self::Box2D {
                min,
                max,
                velocity,
                boundary,
            } => {
                Self::box_2d(min, max, velocity, boundary)?;
                Ok(())
            }
        }
    }

    /// Evaluates signed distance `phi(x)` (`<= 0` inside obstacle) and unit outward normal
    /// pointing INTO the free domain.
    #[inline]
    pub fn signed_distance_and_normal(&self, x: [f64; 2]) -> (f64, [f64; 2]) {
        match *self {
            Self::HalfSpace { point, normal, .. } => {
                let nrm = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
                let n = if nrm > 1e-15 {
                    [normal[0] / nrm, normal[1] / nrm]
                } else {
                    [0.0, 1.0]
                };
                let phi = (x[0] - point[0]) * n[0] + (x[1] - point[1]) * n[1];
                (phi, n)
            }
            Self::Disk { center, radius, .. } => {
                let dx = x[0] - center[0];
                let dy = x[1] - center[1];
                let dist = (dx * dx + dy * dy).sqrt();
                if dist > 1e-15 {
                    (dist - radius, [dx / dist, dy / dist])
                } else {
                    (-radius, [0.0, 1.0])
                }
            }
            Self::Box2D { min, max, .. } => {
                let cx = 0.5 * (min[0] + max[0]);
                let cy = 0.5 * (min[1] + max[1]);
                let hx = 0.5 * (max[0] - min[0]);
                let hy = 0.5 * (max[1] - min[1]);
                let rx = x[0] - cx;
                let ry = x[1] - cy;
                let qx = rx.abs() - hx;
                let qy = ry.abs() - hy;
                if qx <= 0.0 && qy <= 0.0 {
                    // Inside box: closest face determines signed distance and outward normal
                    if qx > qy {
                        (qx, [if rx >= 0.0 { 1.0 } else { -1.0 }, 0.0])
                    } else {
                        (qy, [0.0, if ry >= 0.0 { 1.0 } else { -1.0 }])
                    }
                } else {
                    let ox = qx.max(0.0);
                    let oy = qy.max(0.0);
                    let dist = (ox * ox + oy * oy).sqrt();
                    let nx = if ox > 0.0 {
                        (ox / dist) * rx.signum()
                    } else {
                        0.0
                    };
                    let ny = if oy > 0.0 {
                        (oy / dist) * ry.signum()
                    } else {
                        0.0
                    };
                    (dist, [nx, ny])
                }
            }
        }
    }

    #[inline]
    pub fn boundary(&self) -> WallBoundary {
        match *self {
            Self::HalfSpace { boundary, .. }
            | Self::Disk { boundary, .. }
            | Self::Box2D { boundary, .. } => boundary,
        }
    }

    #[inline]
    pub fn velocity(&self) -> [f64; 2] {
        match *self {
            Self::HalfSpace { velocity, .. }
            | Self::Disk { velocity, .. }
            | Self::Box2D { velocity, .. } => velocity,
        }
    }
}

/// Projects grid node velocity `(vx, vy)` against a rigid boundary with unit outward normal `normal`
/// (pointing into the free material domain) and rigid velocity `v_obj`.
///
/// For `WallBoundary::Friction { mu }`:
/// - If `v_rel · n >= 0`: separating -> velocity unchanged.
/// - If `v_rel · n < 0`: colliding -> normal component removed, tangential speed reduced by
///   `mu * |v_n|` (or zeroed if `||v_t|| <= mu * |v_n|`, i.e., Coulomb stick).
///
/// When `v_obj == [0, 0]`, `||v'||^2 <= ||v||^2` strictly (energy non-increasing).
#[inline]
pub fn project_boundary_velocity(
    vx: f64,
    vy: f64,
    normal: [f64; 2],
    v_obj: [f64; 2],
    boundary: WallBoundary,
    bilateral_slip: bool,
) -> [f64; 2] {
    let rvx = vx - v_obj[0];
    let rvy = vy - v_obj[1];
    match boundary {
        WallBoundary::Free => [vx, vy],
        WallBoundary::Sticky => v_obj,
        WallBoundary::Slip | WallBoundary::FreeSlip => {
            let vn = rvx * normal[0] + rvy * normal[1];
            if bilateral_slip || vn < 0.0 {
                [v_obj[0] + rvx - vn * normal[0], v_obj[1] + rvy - vn * normal[1]]
            } else {
                [vx, vy]
            }
        }
        WallBoundary::Friction { mu } => {
            let vn = rvx * normal[0] + rvy * normal[1];
            if vn >= 0.0 {
                // Separating from rigid boundary: no contact impulse
                return [vx, vy];
            }
            let tvx = rvx - vn * normal[0];
            let tvy = rvy - vn * normal[1];
            let vt_norm = (tvx * tvx + tvy * tvy).sqrt();
            let friction_limit = mu * (-vn);
            if vt_norm <= friction_limit || vt_norm <= 1e-30 {
                // Coulomb stick
                v_obj
            } else {
                // Coulomb kinetic sliding: v_t' = (1 - mu * |v_n| / ||v_t||) * v_t
                let scale = 1.0 - friction_limit / vt_norm;
                [v_obj[0] + scale * tvx, v_obj[1] + scale * tvy]
            }
        }
    }
}

/// Computes an explicit CFL-stable timestep from Lamé constants `(lambda, mu)`, density `rho`,
/// grid spacing `dx`, maximum particle speed `max_speed`, and safety factor `cfl_factor` (typically `0.2..0.5`):
///
/// $$c = \sqrt{\frac{\lambda + 2\mu}{\rho}}, \qquad \Delta t = \text{CFL} \cdot \frac{\Delta x}{c + v_{\max}}$$
pub fn suggest_dt(
    dx: f64,
    lambda: f64,
    mu: f64,
    rho: f64,
    max_speed: f64,
    cfl_factor: f64,
) -> KernelResult<f64> {
    if !dx.is_finite()
        || dx <= 0.0
        || !lambda.is_finite()
        || !mu.is_finite()
        || !rho.is_finite()
        || rho <= 0.0
        || !max_speed.is_finite()
        || max_speed < 0.0
        || !cfl_factor.is_finite()
        || cfl_factor <= 0.0
    {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            "Invalid parameters passed to suggest_dt",
        ));
    }
    let p_mod = lambda + 2.0 * mu;
    if p_mod <= 0.0 {
        return Err(mpm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("P-wave modulus (lambda + 2*mu = {p_mod}) must be > 0"),
        ));
    }
    let c_wave = (p_mod / rho).sqrt();
    Ok(cfl_factor * dx / (c_wave + max_speed).max(1e-30))
}

/// Boundary condition configuration for the four walls of the 2D Cartesian grid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WallConditions {
    pub left: WallBoundary,
    pub right: WallBoundary,
    pub bottom: WallBoundary,
    pub top: WallBoundary,
    /// Number of node layers from each grid edge subject to wall BCs.
    ///
    /// For quadratic B-splines with 1 ghost cell outside the physical domain,
    /// `pad = 2` enforces BCs on the ghost layer (`0`) and physical wall layer (`1`).
    pub pad: usize,
}

impl Default for WallConditions {
    fn default() -> Self {
        Self {
            left: WallBoundary::Slip,
            right: WallBoundary::Slip,
            bottom: WallBoundary::Sticky,
            top: WallBoundary::Free,
            pad: 2,
        }
    }
}

impl WallConditions {
    pub fn all_free() -> Self {
        Self {
            left: WallBoundary::Free,
            right: WallBoundary::Free,
            bottom: WallBoundary::Free,
            top: WallBoundary::Free,
            pad: 2,
        }
    }

    pub fn all_slip() -> Self {
        Self {
            left: WallBoundary::Slip,
            right: WallBoundary::Slip,
            bottom: WallBoundary::Slip,
            top: WallBoundary::Slip,
            pad: 2,
        }
    }

    pub fn validate(&self) -> KernelResult<()> {
        self.left.validate()?;
        self.right.validate()?;
        self.bottom.validate()?;
        self.top.validate()?;
        Ok(())
    }
}

/// 2D uniform Cartesian Eulerian background grid (`nx × ny` nodes, cell spacing `dx`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackgroundGrid {
    pub nx: usize,
    pub ny: usize,
    pub dx: f64,
    pub origin: [f64; 2],
    pub walls: WallConditions,
    #[serde(default)]
    pub obstacles: Vec<RigidObstacle>,
    pub gravity: [f64; 2],
    pub mass_tol: f64,
    pub mass: Vec<f64>,
    pub momentum_x: Vec<f64>,
    pub momentum_y: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub fx: Vec<f64>,
    pub fy: Vec<f64>,
}

impl BackgroundGrid {
    /// Creates a validated 2D background grid with `nx × ny` nodes and spacing `dx`.
    pub fn try_new(
        nx: usize,
        ny: usize,
        dx: f64,
        origin: [f64; 2],
        walls: WallConditions,
        gravity: [f64; 2],
    ) -> KernelResult<Self> {
        if nx < 4 || ny < 4 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("BackgroundGrid requires at least 4x4 nodes for quadratic B-splines, got {nx}x{ny}"),
            ));
        }
        if !dx.is_finite() || dx <= 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("BackgroundGrid dx must be finite and > 0, got {dx}"),
            ));
        }
        walls.validate()?;
        if !origin[0].is_finite()
            || !origin[1].is_finite()
            || !gravity[0].is_finite()
            || !gravity[1].is_finite()
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "BackgroundGrid origin and gravity must be finite",
            ));
        }
        let n = nx.checked_mul(ny)
            .filter(|&n| n <= isize::MAX as usize / std::mem::size_of::<f64>())
            .ok_or_else(|| mpm_error(ErrorCode::INVALID_ARGUMENT, "Grid dimensions overflow"))?;
        Ok(Self {
            nx,
            ny,
            dx,
            origin,
            walls,
            obstacles: Vec::new(),
            gravity,
            mass_tol: 1e-14,
            mass: vec![0.0; n],
            momentum_x: vec![0.0; n],
            momentum_y: vec![0.0; n],
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            fx: vec![0.0; n],
            fy: vec![0.0; n],
        })
    }

    /// Convenience builder for a physical domain `[0, lx] × [0, ly]` padded by 1 ghost cell
    /// on every side so quadratic B-spline stencils of particles near walls stay strictly in bounds.
    ///
    /// Physical walls sit at `ix = 1` (`x = 0`), `ix = nx - 2` (`x = lx`),
    /// `iy = 1` (`y = 0`), `iy = ny - 2` (`y = ly`).
    pub fn for_physical_domain(
        lx: f64,
        ly: f64,
        dx: f64,
        mut walls: WallConditions,
        gravity: [f64; 2],
    ) -> KernelResult<Self> {
        if !lx.is_finite() || lx <= 0.0 || !ly.is_finite() || ly <= 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Physical domain dimensions must be finite and > 0, got ({lx}, {ly})"),
            ));
        }
        if !dx.is_finite() || dx <= 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Grid spacing dx must be finite and > 0, got {dx}"),
            ));
        }
        let nx_cells = (lx / dx).round().max(2.0) as usize;
        let ny_cells = (ly / dx).round().max(2.0) as usize;
        let padded = |cells: usize| {
            cells
                .checked_add(3)
                .ok_or_else(|| mpm_error(ErrorCode::INVALID_ARGUMENT, "Padded grid dimension overflow"))
        };
        let nx = padded(nx_cells)?;
        let ny = padded(ny_cells)?;
        walls.pad = 2;
        Self::try_new(nx, ny, dx, [-dx, -dx], walls, gravity)
    }

    /// Registers a validated analytical rigid obstacle on the background grid.
    pub fn add_obstacle(&mut self, obstacle: RigidObstacle) -> KernelResult<()> {
        obstacle.validate()?;
        self.obstacles.push(obstacle);
        Ok(())
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nx * self.ny
    }

    #[inline]
    pub fn node_index(&self, ix: usize, iy: usize) -> usize {
        iy * self.nx + ix
    }

    #[inline]
    pub fn node_pos(&self, ix: usize, iy: usize) -> [f64; 2] {
        [
            self.origin[0] + (ix as f64) * self.dx,
            self.origin[1] + (iy as f64) * self.dx,
        ]
    }

    /// Physical domain extents `[x_min, x_max, y_min, y_max]` inside the ghost pad.
    pub fn physical_bounds(&self) -> [f64; 4] {
        let pad_cells = self.walls.pad.saturating_sub(1) as f64;
        let x_min = self.origin[0] + pad_cells * self.dx;
        let x_max = self.origin[0] + ((self.nx - 1) as f64 - pad_cells) * self.dx;
        let y_min = self.origin[1] + pad_cells * self.dx;
        let y_max = self.origin[1] + ((self.ny - 1) as f64 - pad_cells) * self.dx;
        [x_min, x_max, y_min, y_max]
    }

    /// Grid accumulators are overwritten by P2G. Carry only configuration, never
    /// copy the previous step's nodal data into the trial grid.
    pub(crate) fn prepare_trial(&self, trial: &mut Option<Self>) -> KernelResult<()> {
        let n = self.nx.checked_mul(self.ny);
        self.walls.validate()?;
        for obs in &self.obstacles {
            obs.validate()?;
        }
        if self.nx < 4
            || self.ny < 4
            || [
                &self.mass,
                &self.momentum_x,
                &self.momentum_y,
                &self.vx,
                &self.vy,
                &self.fx,
                &self.fy,
            ]
            .iter()
            .any(|v| Some(v.len()) != n)
            || !self.dx.is_finite()
            || self.dx <= 0.0
            || !self.mass_tol.is_finite()
            || self.mass_tol < 0.0
            || !self.origin.iter().chain(&self.gravity).all(|v| v.is_finite())
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Invalid MPM grid configuration or buffers",
            ));
        }
        if trial.as_ref().is_none_or(|g| g.nx != self.nx || g.ny != self.ny) {
            *trial = Some(Self::try_new(
                self.nx,
                self.ny,
                self.dx,
                self.origin,
                self.walls,
                self.gravity,
            )?);
        }
        let target = trial.as_mut().expect("trial grid allocated above");
        target.dx = self.dx;
        target.origin = self.origin;
        target.walls = self.walls;
        target.obstacles.clone_from(&self.obstacles);
        target.gravity = self.gravity;
        target.mass_tol = self.mass_tol;
        Ok(())
    }

    /// Resets nodal mass, momentum, velocity, and force buffers to zero for the next step.
    pub fn clear(&mut self) {
        self.mass.fill(0.0);
        self.momentum_x.fill(0.0);
        self.momentum_y.fill(0.0);
        self.vx.fill(0.0);
        self.vy.fill(0.0);
        self.fx.fill(0.0);
        self.fy.fill(0.0);
    }

    /// Explicit symplectic nodal momentum/velocity update followed by wall & obstacle BCs.
    pub fn update_velocities(&mut self, dt: f64) {
        let gx = self.gravity[0];
        let gy = self.gravity[1];
        let m_tol = self.mass_tol;
        let n = self.num_nodes();

        if n < PARALLEL_GRID_THRESHOLD {
            for idx in 0..n {
                let m = self.mass[idx];
                if m > m_tol {
                    let inv_m = 1.0 / m;
                    self.vx[idx] =
                        self.momentum_x[idx] * inv_m + dt * (self.fx[idx] * inv_m + gx);
                    self.vy[idx] =
                        self.momentum_y[idx] * inv_m + dt * (self.fy[idx] * inv_m + gy);
                } else {
                    self.vx[idx] = 0.0;
                    self.vy[idx] = 0.0;
                }
            }
        } else {
            let threads = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(1)
                .min(8);
            let chunk = n.div_ceil(threads);
            let mass = &self.mass;
            let mx = &self.momentum_x;
            let my = &self.momentum_y;
            let fx = &self.fx;
            let fy = &self.fy;
            let vx = &mut self.vx;
            let vy = &mut self.vy;

            std::thread::scope(|s| {
                let mut m_it = mass.chunks(chunk);
                let mut mx_it = mx.chunks(chunk);
                let mut my_it = my.chunks(chunk);
                let mut fx_it = fx.chunks(chunk);
                let mut fy_it = fy.chunks(chunk);
                let mut vx_it = vx.chunks_mut(chunk);
                let mut vy_it = vy.chunks_mut(chunk);

                while let (
                    Some(mc),
                    Some(mxc),
                    Some(myc),
                    Some(fxc),
                    Some(fyc),
                    Some(vxc),
                    Some(vyc),
                ) = (
                    m_it.next(),
                    mx_it.next(),
                    my_it.next(),
                    fx_it.next(),
                    fy_it.next(),
                    vx_it.next(),
                    vy_it.next(),
                ) {
                    s.spawn(move || {
                        for k in 0..mc.len() {
                            let m = mc[k];
                            if m > m_tol {
                                let inv_m = 1.0 / m;
                                vxc[k] = mxc[k] * inv_m + dt * (fxc[k] * inv_m + gx);
                                vyc[k] = myc[k] * inv_m + dt * (fyc[k] * inv_m + gy);
                            } else {
                                vxc[k] = 0.0;
                                vyc[k] = 0.0;
                            }
                        }
                    });
                }
            });
        }

        self.apply_boundary_conditions();
    }

    /// Enforces wall (`Free`, `Slip`, `Sticky`, `Friction`) and analytical `RigidObstacle`
    /// boundary constraints on nodal velocities.
    pub fn apply_boundary_conditions(&mut self) {
        let pad = self.walls.pad.min(self.nx / 2).min(self.ny / 2);
        let nx = self.nx;
        let ny = self.ny;
        let has_obstacles = !self.obstacles.is_empty();
        let m_tol = self.mass_tol;

        for iy in 0..ny {
            let row_off = iy * nx;
            let py = self.origin[1] + (iy as f64) * self.dx;
            for ix in 0..nx {
                let idx = row_off + ix;
                let mut vx = self.vx[idx];
                let mut vy = self.vy[idx];

                if ix < pad {
                    [vx, vy] = project_boundary_velocity(
                        vx,
                        vy,
                        [1.0, 0.0],
                        [0.0, 0.0],
                        self.walls.left,
                        true,
                    );
                }
                if ix >= nx - pad {
                    [vx, vy] = project_boundary_velocity(
                        vx,
                        vy,
                        [-1.0, 0.0],
                        [0.0, 0.0],
                        self.walls.right,
                        true,
                    );
                }
                if iy < pad {
                    [vx, vy] = project_boundary_velocity(
                        vx,
                        vy,
                        [0.0, 1.0],
                        [0.0, 0.0],
                        self.walls.bottom,
                        true,
                    );
                }
                if iy >= ny - pad {
                    [vx, vy] = project_boundary_velocity(
                        vx,
                        vy,
                        [0.0, -1.0],
                        [0.0, 0.0],
                        self.walls.top,
                        true,
                    );
                }

                if has_obstacles && self.mass[idx] > m_tol {
                    let pos = [self.origin[0] + (ix as f64) * self.dx, py];
                    for obs in &self.obstacles {
                        let (phi, normal) = obs.signed_distance_and_normal(pos);
                        if phi <= 0.0 {
                            [vx, vy] = project_boundary_velocity(
                                vx,
                                vy,
                                normal,
                                obs.velocity(),
                                obs.boundary(),
                                false,
                            );
                        }
                    }
                }

                self.vx[idx] = vx;
                self.vy[idx] = vy;
            }
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + 7 * self.num_nodes() * std::mem::size_of::<f64>()
            + self.obstacles.len() * std::mem::size_of::<RigidObstacle>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coulomb_friction_stick_slip_and_separation_are_exact() {
        let normal = [0.0, 1.0];
        let zero = [0.0, 0.0];

        // 1. Separation (vn > 0): untouched
        let sep = project_boundary_velocity(3.0, 2.0, normal, zero, WallBoundary::Friction { mu: 0.5 }, true);
        assert_eq!(sep, [3.0, 2.0]);

        // 2. Stick (|vt| <= mu * |vn|): zero velocity
        let stick = project_boundary_velocity(0.4, -1.0, normal, zero, WallBoundary::Friction { mu: 0.5 }, true);
        assert_eq!(stick, [0.0, 0.0]);

        // 3. Kinetic sliding (|vt| > mu * |vn|): vt reduced by mu * |vn|, vn zeroed
        let slide = project_boundary_velocity(2.0, -1.0, normal, zero, WallBoundary::Friction { mu: 0.5 }, true);
        assert!((slide[0] - 1.5).abs() < 1e-14);
        assert!(slide[1].abs() < 1e-14);

        // 4. Frictionless separating contact (mu = 0): normal removed, tangential preserved
        let slip = project_boundary_velocity(-3.5, -2.0, normal, zero, WallBoundary::Friction { mu: 0.0 }, true);
        assert!((slip[0] - (-3.5)).abs() < 1e-14);
        assert!(slip[1].abs() < 1e-14);

        // 5. Energy non-increasing for arbitrary inclined normal
        let n_inc = [0.6, 0.8];
        let v_in = [1.2, -2.5];
        let v_out = project_boundary_velocity(
            v_in[0],
            v_in[1],
            n_inc,
            zero,
            WallBoundary::Friction { mu: 0.3 },
            false,
        );
        assert!(v_out[0] * v_out[0] + v_out[1] * v_out[1] <= v_in[0] * v_in[0] + v_in[1] * v_in[1] + 1e-15);
    }

    #[test]
    fn suggest_dt_matches_p_wave_cfl_formula() {
        let e = 1.0e6_f64;
        let nu = 0.25_f64;
        let mu = e / (2.0 * (1.0 + nu));
        let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let rho = 2000.0;
        let dx = 0.02;
        let vmax = 2.0;
        let dt = suggest_dt(dx, lam, mu, rho, vmax, 0.3).unwrap();
        let c = ((lam + 2.0 * mu) / rho).sqrt();
        let expected = 0.3 * dx / (c + vmax);
        assert!((dt - expected).abs() < 1e-15);
    }
}
