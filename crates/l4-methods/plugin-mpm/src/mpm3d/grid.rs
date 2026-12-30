//! 3D uniform Cartesian Eulerian background grid for explicit Hu et al. (2018) MLS-MPM
//! with 6-face `WallBoundary` conditions (`Free`, `Slip`/`FreeSlip`, `Sticky`, `Friction { mu }`),
//! analytical 3D rigid obstacles (`HalfSpace`, `Sphere`, `Box3D`) with exact Coulomb stick/slip/separation,
//! and CFL wave-speed timestep estimation.

use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::grid::{suggest_dt, WallBoundary};
use crate::mpm_error;

/// Parallel chunking threshold for deterministic `std::thread::scope` 3D grid updates.
const PARALLEL_GRID_3D_THRESHOLD: usize = 16384;

/// Boundary condition configuration for the six faces of the 3D Cartesian grid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WallConditions3D {
    pub x_min: WallBoundary,
    pub x_max: WallBoundary,
    pub y_min: WallBoundary,
    pub y_max: WallBoundary,
    pub z_min: WallBoundary,
    pub z_max: WallBoundary,
    /// Number of node layers from each grid face subject to wall BCs.
    ///
    /// For quadratic B-splines with 1 ghost cell outside the physical domain,
    /// `pad = 2` enforces BCs on the ghost layer (`0`) and physical wall layer (`1`).
    pub pad: usize,
}

impl Default for WallConditions3D {
    fn default() -> Self {
        Self {
            x_min: WallBoundary::Slip,
            x_max: WallBoundary::Slip,
            y_min: WallBoundary::Sticky,
            y_max: WallBoundary::Free,
            z_min: WallBoundary::Slip,
            z_max: WallBoundary::Slip,
            pad: 2,
        }
    }
}

impl WallConditions3D {
    pub fn all_free() -> Self {
        Self {
            x_min: WallBoundary::Free,
            x_max: WallBoundary::Free,
            y_min: WallBoundary::Free,
            y_max: WallBoundary::Free,
            z_min: WallBoundary::Free,
            z_max: WallBoundary::Free,
            pad: 2,
        }
    }

    pub fn all_slip() -> Self {
        Self {
            x_min: WallBoundary::Slip,
            x_max: WallBoundary::Slip,
            y_min: WallBoundary::Slip,
            y_max: WallBoundary::Slip,
            z_min: WallBoundary::Slip,
            z_max: WallBoundary::Slip,
            pad: 2,
        }
    }

    pub fn validate(&self) -> KernelResult<()> {
        self.x_min.validate()?;
        self.x_max.validate()?;
        self.y_min.validate()?;
        self.y_max.validate()?;
        self.z_min.validate()?;
        self.z_max.validate()?;
        Ok(())
    }
}

/// Analytical 3D rigid-body obstacle enforced during the grid velocity update.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum RigidObstacle3D {
    /// Rigid half-space `{ x : (x - point) · normal <= 0 }`, where `normal` is the unit
    /// outward normal pointing INTO the free material domain.
    HalfSpace {
        point: [f64; 3],
        normal: [f64; 3],
        velocity: [f64; 3],
        boundary: WallBoundary,
    },
    /// Rigid sphere `{ x : ||x - center|| <= radius }`.
    Sphere {
        center: [f64; 3],
        radius: f64,
        velocity: [f64; 3],
        boundary: WallBoundary,
    },
    /// Axis-aligned 3D rigid box `[min[0], max[0]] × [min[1], max[1]] × [min[2], max[2]]`.
    Box3D {
        min: [f64; 3],
        max: [f64; 3],
        velocity: [f64; 3],
        boundary: WallBoundary,
    },
}

impl RigidObstacle3D {
    /// Constructs a validated analytical 3D rigid half-space, normalizing `normal`.
    pub fn half_space(
        point: [f64; 3],
        normal: [f64; 3],
        velocity: [f64; 3],
        boundary: WallBoundary,
    ) -> KernelResult<Self> {
        boundary.validate()?;
        if !point.iter().chain(&normal).chain(&velocity).all(|v| v.is_finite()) {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "RigidObstacle3D::HalfSpace parameters must be finite",
            ));
        }
        let nrm = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if nrm <= 1e-15 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "RigidObstacle3D::HalfSpace normal must be non-zero",
            ));
        }
        Ok(Self::HalfSpace {
            point,
            normal: [normal[0] / nrm, normal[1] / nrm, normal[2] / nrm],
            velocity,
            boundary,
        })
    }

    /// Constructs a validated analytical 3D rigid sphere obstacle.
    pub fn sphere(
        center: [f64; 3],
        radius: f64,
        velocity: [f64; 3],
        boundary: WallBoundary,
    ) -> KernelResult<Self> {
        boundary.validate()?;
        if !center.iter().chain(&velocity).all(|v| v.is_finite())
            || !radius.is_finite()
            || radius <= 0.0
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "RigidObstacle3D::Sphere parameters must be finite with radius > 0",
            ));
        }
        Ok(Self::Sphere {
            center,
            radius,
            velocity,
            boundary,
        })
    }

    /// Constructs a validated axis-aligned 3D rigid box obstacle.
    pub fn box_3d(
        min: [f64; 3],
        max: [f64; 3],
        velocity: [f64; 3],
        boundary: WallBoundary,
    ) -> KernelResult<Self> {
        boundary.validate()?;
        if !min.iter().chain(&max).chain(&velocity).all(|v| v.is_finite())
            || max[0] <= min[0]
            || max[1] <= min[1]
            || max[2] <= min[2]
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "RigidObstacle3D::Box3D requires finite min < max",
            ));
        }
        Ok(Self::Box3D {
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
            Self::Sphere {
                center,
                radius,
                velocity,
                boundary,
            } => {
                Self::sphere(center, radius, velocity, boundary)?;
                Ok(())
            }
            Self::Box3D {
                min,
                max,
                velocity,
                boundary,
            } => {
                Self::box_3d(min, max, velocity, boundary)?;
                Ok(())
            }
        }
    }

    /// Evaluates signed distance `phi(x)` (`<= 0` inside obstacle) and unit outward normal
    /// pointing INTO the free material domain.
    #[inline]
    pub fn signed_distance_and_normal(&self, x: [f64; 3]) -> (f64, [f64; 3]) {
        match *self {
            Self::HalfSpace { point, normal, .. } => {
                let nrm =
                    (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
                let n = if nrm > 1e-15 {
                    [normal[0] / nrm, normal[1] / nrm, normal[2] / nrm]
                } else {
                    [0.0, 1.0, 0.0]
                };
                let phi = (x[0] - point[0]) * n[0]
                    + (x[1] - point[1]) * n[1]
                    + (x[2] - point[2]) * n[2];
                (phi, n)
            }
            Self::Sphere { center, radius, .. } => {
                let dx = x[0] - center[0];
                let dy = x[1] - center[1];
                let dz = x[2] - center[2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist > 1e-15 {
                    (dist - radius, [dx / dist, dy / dist, dz / dist])
                } else {
                    (-radius, [0.0, 1.0, 0.0])
                }
            }
            Self::Box3D { min, max, .. } => {
                let cx = 0.5 * (min[0] + max[0]);
                let cy = 0.5 * (min[1] + max[1]);
                let cz = 0.5 * (min[2] + max[2]);
                let hx = 0.5 * (max[0] - min[0]);
                let hy = 0.5 * (max[1] - min[1]);
                let hz = 0.5 * (max[2] - min[2]);
                let rx = x[0] - cx;
                let ry = x[1] - cy;
                let rz = x[2] - cz;
                let qx = rx.abs() - hx;
                let qy = ry.abs() - hy;
                let qz = rz.abs() - hz;
                if qx <= 0.0 && qy <= 0.0 && qz <= 0.0 {
                    // Inside box: closest face determines signed distance and outward normal
                    if qx >= qy && qx >= qz {
                        (qx, [if rx >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0])
                    } else if qy >= qx && qy >= qz {
                        (qy, [0.0, if ry >= 0.0 { 1.0 } else { -1.0 }, 0.0])
                    } else {
                        (qz, [0.0, 0.0, if rz >= 0.0 { 1.0 } else { -1.0 }])
                    }
                } else {
                    let ox = qx.max(0.0);
                    let oy = qy.max(0.0);
                    let oz = qz.max(0.0);
                    let dist = (ox * ox + oy * oy + oz * oz).sqrt();
                    let inv_d = if dist > 1e-30 { 1.0 / dist } else { 0.0 };
                    let nx = if ox > 0.0 { ox * inv_d * rx.signum() } else { 0.0 };
                    let ny = if oy > 0.0 { oy * inv_d * ry.signum() } else { 0.0 };
                    let nz = if oz > 0.0 { oz * inv_d * rz.signum() } else { 0.0 };
                    (dist, [nx, ny, nz])
                }
            }
        }
    }

    #[inline]
    pub fn boundary(&self) -> WallBoundary {
        match *self {
            Self::HalfSpace { boundary, .. }
            | Self::Sphere { boundary, .. }
            | Self::Box3D { boundary, .. } => boundary,
        }
    }

    #[inline]
    pub fn velocity(&self) -> [f64; 3] {
        match *self {
            Self::HalfSpace { velocity, .. }
            | Self::Sphere { velocity, .. }
            | Self::Box3D { velocity, .. } => velocity,
        }
    }
}

/// Projects 3D grid node velocity `v` against a rigid boundary with unit outward normal `normal`
/// (pointing into the free material domain) and rigid velocity `v_obj`.
///
/// For `WallBoundary::Friction { mu }`:
/// - `v_rel · n >= 0`: separating -> velocity unchanged
/// - `v_rel · n < 0` and `||v_t|| <= mu * |v_n|`: Coulomb stick -> `v_obj`
/// - `v_rel · n < 0` and `||v_t|| > mu * |v_n|`: Coulomb sliding ->
///   `v_obj + (1 - mu * |v_n| / ||v_t||) * v_t`
///
/// When `v_obj == [0, 0, 0]`, `||v'||^2 <= ||v||^2` strictly (energy non-increasing).
#[inline]
pub fn project_boundary_velocity_3d(
    v: [f64; 3],
    normal: [f64; 3],
    v_obj: [f64; 3],
    boundary: WallBoundary,
    bilateral_slip: bool,
) -> [f64; 3] {
    let rvx = v[0] - v_obj[0];
    let rvy = v[1] - v_obj[1];
    let rvz = v[2] - v_obj[2];
    match boundary {
        WallBoundary::Free => v,
        WallBoundary::Sticky => v_obj,
        WallBoundary::Slip | WallBoundary::FreeSlip => {
            let vn = rvx * normal[0] + rvy * normal[1] + rvz * normal[2];
            if bilateral_slip || vn < 0.0 {
                [
                    v_obj[0] + rvx - vn * normal[0],
                    v_obj[1] + rvy - vn * normal[1],
                    v_obj[2] + rvz - vn * normal[2],
                ]
            } else {
                v
            }
        }
        WallBoundary::Friction { mu } => {
            let vn = rvx * normal[0] + rvy * normal[1] + rvz * normal[2];
            if vn >= 0.0 {
                return v;
            }
            let tvx = rvx - vn * normal[0];
            let tvy = rvy - vn * normal[1];
            let tvz = rvz - vn * normal[2];
            let vt_norm = (tvx * tvx + tvy * tvy + tvz * tvz).sqrt();
            let friction_limit = mu * (-vn);
            if vt_norm <= friction_limit || vt_norm <= 1e-30 {
                v_obj
            } else {
                let scale = 1.0 - friction_limit / vt_norm;
                [
                    v_obj[0] + scale * tvx,
                    v_obj[1] + scale * tvy,
                    v_obj[2] + scale * tvz,
                ]
            }
        }
    }
}

/// Computes a CFL-stable explicit 3D MLS-MPM timestep:
///
/// $$c_p = \sqrt{\frac{\lambda + 2\mu}{\rho}}, \qquad \Delta t = \text{CFL} \cdot \frac{\Delta x}{c_p + v_{\max}}$$
pub fn suggest_dt_3d(
    dx: f64,
    lambda: f64,
    mu: f64,
    rho: f64,
    max_speed: f64,
    cfl_factor: f64,
) -> KernelResult<f64> {
    suggest_dt(dx, lambda, mu, rho, max_speed, cfl_factor)
}

/// 3D uniform Cartesian Eulerian background grid (`nx × ny × nz` nodes, uniform spacing `dx`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackgroundGrid3D {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub dx: f64,
    pub origin: [f64; 3],
    pub walls: WallConditions3D,
    #[serde(default)]
    pub obstacles: Vec<RigidObstacle3D>,
    pub gravity: [f64; 3],
    pub mass_tol: f64,
    pub mass: Vec<f64>,
    pub momentum_x: Vec<f64>,
    pub momentum_y: Vec<f64>,
    pub momentum_z: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub vz: Vec<f64>,
}

impl BackgroundGrid3D {
    /// Creates a validated 3D background grid with `nx × ny × nz` nodes and spacing `dx`.
    pub fn try_new(
        nx: usize,
        ny: usize,
        nz: usize,
        dx: f64,
        origin: [f64; 3],
        walls: WallConditions3D,
        gravity: [f64; 3],
    ) -> KernelResult<Self> {
        if nx < 4 || ny < 4 || nz < 4 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "BackgroundGrid3D requires at least 4x4x4 nodes for 3D quadratic B-splines, got {nx}x{ny}x{nz}"
                ),
            ));
        }
        if !dx.is_finite() || dx <= 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("BackgroundGrid3D dx must be finite and > 0, got {dx}"),
            ));
        }
        walls.validate()?;
        if !origin.iter().chain(&gravity).all(|v| v.is_finite()) {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "BackgroundGrid3D origin and gravity must be finite",
            ));
        }
        let n = nx
            .checked_mul(ny)
            .and_then(|xy| xy.checked_mul(nz))
            .filter(|&n| n <= isize::MAX as usize / std::mem::size_of::<f64>())
            .ok_or_else(|| mpm_error(ErrorCode::INVALID_ARGUMENT, "3D grid dimensions overflow"))?;
        Ok(Self {
            nx,
            ny,
            nz,
            dx,
            origin,
            walls,
            obstacles: Vec::new(),
            gravity,
            mass_tol: 1e-14,
            mass: vec![0.0; n],
            momentum_x: vec![0.0; n],
            momentum_y: vec![0.0; n],
            momentum_z: vec![0.0; n],
            vx: vec![0.0; n],
            vy: vec![0.0; n],
            vz: vec![0.0; n],
        })
    }

    /// Convenience builder for a physical domain `[0, lx] × [0, ly] × [0, lz]` padded by 1 ghost cell
    /// on all 6 faces so 27-node quadratic B-spline stencils stay strictly in bounds.
    ///
    /// Physical faces sit at `i = 1` (`0`) and `i = n - 2` (`L`), with `walls.pad = 2`.
    pub fn for_physical_domain(
        lx: f64,
        ly: f64,
        lz: f64,
        dx: f64,
        walls: WallConditions3D,
        gravity: [f64; 3],
    ) -> KernelResult<Self> {
        Self::for_physical_box([0.0, 0.0, 0.0], [lx, ly, lz], dx, walls, gravity)
    }

    /// Convenience builder for an arbitrary physical box `[min[0], max[0]] × [min[1], max[1]] × [min[2], max[2]]`
    /// padded by 1 ghost cell on all 6 faces.
    pub fn for_physical_box(
        min: [f64; 3],
        max: [f64; 3],
        dx: f64,
        mut walls: WallConditions3D,
        gravity: [f64; 3],
    ) -> KernelResult<Self> {
        if !min.iter().chain(&max).all(|v| v.is_finite())
            || max[0] <= min[0]
            || max[1] <= min[1]
            || max[2] <= min[2]
            || !dx.is_finite()
            || dx <= 0.0
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Physical 3D domain requires finite min < max and dx > 0",
            ));
        }
        let nx_cells = ((max[0] - min[0]) / dx).round().max(2.0) as usize;
        let ny_cells = ((max[1] - min[1]) / dx).round().max(2.0) as usize;
        let nz_cells = ((max[2] - min[2]) / dx).round().max(2.0) as usize;
        let padded = |cells: usize| {
            cells.checked_add(3).ok_or_else(|| {
                mpm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "Padded 3D grid dimension overflow",
                )
            })
        };
        let nx = padded(nx_cells)?;
        let ny = padded(ny_cells)?;
        let nz = padded(nz_cells)?;
        walls.pad = 2;
        Self::try_new(
            nx,
            ny,
            nz,
            dx,
            [min[0] - dx, min[1] - dx, min[2] - dx],
            walls,
            gravity,
        )
    }

    /// Registers a validated analytical 3D rigid obstacle on the background grid.
    pub fn add_obstacle(&mut self, obstacle: RigidObstacle3D) -> KernelResult<()> {
        obstacle.validate()?;
        self.obstacles.push(obstacle);
        Ok(())
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    #[inline]
    pub fn node_index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.ny + iy) * self.nx + ix
    }

    #[inline]
    pub fn node_pos(&self, ix: usize, iy: usize, iz: usize) -> [f64; 3] {
        [
            self.origin[0] + (ix as f64) * self.dx,
            self.origin[1] + (iy as f64) * self.dx,
            self.origin[2] + (iz as f64) * self.dx,
        ]
    }

    /// Physical domain extents `[x_min, x_max, y_min, y_max, z_min, z_max]` inside the ghost pad.
    pub fn physical_bounds(&self) -> [f64; 6] {
        let pad_cells = self.walls.pad.saturating_sub(1) as f64;
        [
            self.origin[0] + pad_cells * self.dx,
            self.origin[0] + ((self.nx - 1) as f64 - pad_cells) * self.dx,
            self.origin[1] + pad_cells * self.dx,
            self.origin[1] + ((self.ny - 1) as f64 - pad_cells) * self.dx,
            self.origin[2] + pad_cells * self.dx,
            self.origin[2] + ((self.nz - 1) as f64 - pad_cells) * self.dx,
        ]
    }

    /// Prepares a transactional trial 3D grid carrying only configuration, never stale nodal data.
    pub(crate) fn prepare_trial(&self, trial: &mut Option<Self>) -> KernelResult<()> {
        let n = self.nx.checked_mul(self.ny).and_then(|xy| xy.checked_mul(self.nz));
        self.walls.validate()?;
        for obs in &self.obstacles {
            obs.validate()?;
        }
        if self.nx < 4
            || self.ny < 4
            || self.nz < 4
            || [
                &self.mass,
                &self.momentum_x,
                &self.momentum_y,
                &self.momentum_z,
                &self.vx,
                &self.vy,
                &self.vz,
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
                "Invalid 3D MPM grid configuration or buffers",
            ));
        }
        if trial
            .as_ref()
            .is_none_or(|g| g.nx != self.nx || g.ny != self.ny || g.nz != self.nz)
        {
            *trial = Some(Self::try_new(
                self.nx,
                self.ny,
                self.nz,
                self.dx,
                self.origin,
                self.walls,
                self.gravity,
            )?);
        }
        let target = trial.as_mut().expect("trial 3D grid allocated above");
        target.dx = self.dx;
        target.origin = self.origin;
        target.walls = self.walls;
        target.obstacles.clone_from(&self.obstacles);
        target.gravity = self.gravity;
        target.mass_tol = self.mass_tol;
        Ok(())
    }

    /// Resets all nodal mass, momentum, and velocity buffers to zero.
    pub fn clear(&mut self) {
        self.mass.fill(0.0);
        self.momentum_x.fill(0.0);
        self.momentum_y.fill(0.0);
        self.momentum_z.fill(0.0);
        self.vx.fill(0.0);
        self.vy.fill(0.0);
        self.vz.fill(0.0);
    }

    /// Explicit symplectic nodal velocity update (`v_i = p_i / m_i + dt * g`) followed by
    /// 6-face wall and analytical 3D rigid-obstacle boundary conditions.
    pub fn update_velocities(&mut self, dt: f64) {
        let gx = dt * self.gravity[0];
        let gy = dt * self.gravity[1];
        let gz = dt * self.gravity[2];
        let m_tol = self.mass_tol;
        let n = self.num_nodes();

        if n < PARALLEL_GRID_3D_THRESHOLD {
            for idx in 0..n {
                let m = self.mass[idx];
                if m > m_tol {
                    let inv_m = 1.0 / m;
                    self.vx[idx] = self.momentum_x[idx] * inv_m + gx;
                    self.vy[idx] = self.momentum_y[idx] * inv_m + gy;
                    self.vz[idx] = self.momentum_z[idx] * inv_m + gz;
                } else {
                    self.vx[idx] = 0.0;
                    self.vy[idx] = 0.0;
                    self.vz[idx] = 0.0;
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
            let mz = &self.momentum_z;
            let vx = &mut self.vx;
            let vy = &mut self.vy;
            let vz = &mut self.vz;

            std::thread::scope(|s| {
                let mut m_it = mass.chunks(chunk);
                let mut mx_it = mx.chunks(chunk);
                let mut my_it = my.chunks(chunk);
                let mut mz_it = mz.chunks(chunk);
                let mut vx_it = vx.chunks_mut(chunk);
                let mut vy_it = vy.chunks_mut(chunk);
                let mut vz_it = vz.chunks_mut(chunk);

                while let (
                    Some(mc),
                    Some(mxc),
                    Some(myc),
                    Some(mzc),
                    Some(vxc),
                    Some(vyc),
                    Some(vzc),
                ) = (
                    m_it.next(),
                    mx_it.next(),
                    my_it.next(),
                    mz_it.next(),
                    vx_it.next(),
                    vy_it.next(),
                    vz_it.next(),
                ) {
                    s.spawn(move || {
                        for k in 0..mc.len() {
                            let m = mc[k];
                            if m > m_tol {
                                let inv_m = 1.0 / m;
                                vxc[k] = mxc[k] * inv_m + gx;
                                vyc[k] = myc[k] * inv_m + gy;
                                vzc[k] = mzc[k] * inv_m + gz;
                            } else {
                                vxc[k] = 0.0;
                                vyc[k] = 0.0;
                                vzc[k] = 0.0;
                            }
                        }
                    });
                }
            });
        }

        self.apply_boundary_conditions();
    }

    /// Enforces 6-face wall (`Free`, `Slip`/`FreeSlip`, `Sticky`, `Friction`) and analytical
    /// 3D `RigidObstacle3D` constraints on nodal velocities.
    pub fn apply_boundary_conditions(&mut self) {
        let nx = self.nx;
        let ny = self.ny;
        let nz = self.nz;
        let pad = self.walls.pad.min(nx / 2).min(ny / 2).min(nz / 2);
        let walls = self.walls;
        let has_walls = walls.x_min != WallBoundary::Free
            || walls.x_max != WallBoundary::Free
            || walls.y_min != WallBoundary::Free
            || walls.y_max != WallBoundary::Free
            || walls.z_min != WallBoundary::Free
            || walls.z_max != WallBoundary::Free;
        let has_obstacles = !self.obstacles.is_empty();

        if !has_walls && !has_obstacles {
            return;
        }

        let zero = [0.0, 0.0, 0.0];
        let m_tol = self.mass_tol;
        let dx = self.dx;
        let ox = self.origin[0];
        let oy = self.origin[1];
        let oz = self.origin[2];

        for iz in 0..nz {
            let z_lo = iz < pad;
            let z_hi = iz >= nz - pad;
            let pz = oz + (iz as f64) * dx;
            let z_off = iz * ny * nx;

            for iy in 0..ny {
                let y_lo = iy < pad;
                let y_hi = iy >= ny - pad;
                let py = oy + (iy as f64) * dx;
                let row_off = z_off + iy * nx;
                let on_yz_wall = has_walls && (y_lo || y_hi || z_lo || z_hi);

                if !on_yz_wall && !has_obstacles {
                    // Only check the x_min and x_max pads on interior rows
                    if walls.x_min != WallBoundary::Free {
                        for ix in 0..pad {
                            let idx = row_off + ix;
                            let v = project_boundary_velocity_3d(
                                [self.vx[idx], self.vy[idx], self.vz[idx]],
                                [1.0, 0.0, 0.0],
                                zero,
                                walls.x_min,
                                true,
                            );
                            self.vx[idx] = v[0];
                            self.vy[idx] = v[1];
                            self.vz[idx] = v[2];
                        }
                    }
                    if walls.x_max != WallBoundary::Free {
                        for ix in (nx - pad)..nx {
                            let idx = row_off + ix;
                            let v = project_boundary_velocity_3d(
                                [self.vx[idx], self.vy[idx], self.vz[idx]],
                                [-1.0, 0.0, 0.0],
                                zero,
                                walls.x_max,
                                true,
                            );
                            self.vx[idx] = v[0];
                            self.vy[idx] = v[1];
                            self.vz[idx] = v[2];
                        }
                    }
                    continue;
                }

                for ix in 0..nx {
                    let idx = row_off + ix;
                    let mut v = [self.vx[idx], self.vy[idx], self.vz[idx]];

                    if has_walls {
                        if ix < pad && walls.x_min != WallBoundary::Free {
                            v = project_boundary_velocity_3d(
                                v,
                                [1.0, 0.0, 0.0],
                                zero,
                                walls.x_min,
                                true,
                            );
                        }
                        if ix >= nx - pad && walls.x_max != WallBoundary::Free {
                            v = project_boundary_velocity_3d(
                                v,
                                [-1.0, 0.0, 0.0],
                                zero,
                                walls.x_max,
                                true,
                            );
                        }
                        if y_lo && walls.y_min != WallBoundary::Free {
                            v = project_boundary_velocity_3d(
                                v,
                                [0.0, 1.0, 0.0],
                                zero,
                                walls.y_min,
                                true,
                            );
                        }
                        if y_hi && walls.y_max != WallBoundary::Free {
                            v = project_boundary_velocity_3d(
                                v,
                                [0.0, -1.0, 0.0],
                                zero,
                                walls.y_max,
                                true,
                            );
                        }
                        if z_lo && walls.z_min != WallBoundary::Free {
                            v = project_boundary_velocity_3d(
                                v,
                                [0.0, 0.0, 1.0],
                                zero,
                                walls.z_min,
                                true,
                            );
                        }
                        if z_hi && walls.z_max != WallBoundary::Free {
                            v = project_boundary_velocity_3d(
                                v,
                                [0.0, 0.0, -1.0],
                                zero,
                                walls.z_max,
                                true,
                            );
                        }
                    }

                    if has_obstacles && self.mass[idx] > m_tol {
                        let pos = [ox + (ix as f64) * dx, py, pz];
                        for obs in &self.obstacles {
                            let (phi, normal) = obs.signed_distance_and_normal(pos);
                            if phi <= 0.0 {
                                v = project_boundary_velocity_3d(
                                    v,
                                    normal,
                                    obs.velocity(),
                                    obs.boundary(),
                                    false,
                                );
                            }
                        }
                    }

                    self.vx[idx] = v[0];
                    self.vy[idx] = v[1];
                    self.vz[idx] = v[2];
                }
            }
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + 7 * self.num_nodes() * std::mem::size_of::<f64>()
            + self.obstacles.len() * std::mem::size_of::<RigidObstacle3D>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coulomb_friction_3d_stick_slip_and_separation_are_exact() {
        let normal = [0.0, 1.0, 0.0];
        let zero = [0.0, 0.0, 0.0];

        // Separating (vn > 0): untouched
        let sep = project_boundary_velocity_3d(
            [3.0, 2.0, -1.5],
            normal,
            zero,
            WallBoundary::Friction { mu: 0.5 },
            true,
        );
        assert_eq!(sep, [3.0, 2.0, -1.5]);

        // Stick: ||vt|| = 0.5 <= mu * |vn| = 0.5 * 1.2 = 0.6 -> zeroed
        let stick = project_boundary_velocity_3d(
            [0.3, -1.2, 0.4],
            normal,
            zero,
            WallBoundary::Friction { mu: 0.5 },
            true,
        );
        assert_eq!(stick, [0.0, 0.0, 0.0]);

        // Sliding: vt = (3, 0, 4), ||vt|| = 5, vn = -2, mu = 0.5 -> limit = 1.0 -> scale = 4/5 = 0.8
        let slide = project_boundary_velocity_3d(
            [3.0, -2.0, 4.0],
            normal,
            zero,
            WallBoundary::Friction { mu: 0.5 },
            true,
        );
        assert!((slide[0] - 2.4).abs() < 1e-14);
        assert!(slide[1].abs() < 1e-14);
        assert!((slide[2] - 3.2).abs() < 1e-14);

        // FreeSlip wall removes normal component bilaterally
        let fs = project_boundary_velocity_3d(
            [1.0, 2.5, -3.0],
            normal,
            zero,
            WallBoundary::FreeSlip,
            true,
        );
        assert_eq!(fs, [1.0, 0.0, -3.0]);
    }

    #[test]
    fn rigid_obstacles_3d_signed_distance_and_normal_are_exact() {
        let hs = RigidObstacle3D::half_space(
            [0.0, 0.1, 0.0],
            [0.0, 2.0, 0.0],
            [0.0; 3],
            WallBoundary::Sticky,
        )
        .unwrap();
        let (phi, n) = hs.signed_distance_and_normal([1.0, 0.05, -2.0]);
        assert!((phi + 0.05).abs() < 1e-14);
        assert_eq!(n, [0.0, 1.0, 0.0]);

        let sph = RigidObstacle3D::sphere(
            [1.0, 2.0, 3.0],
            0.5,
            [0.0; 3],
            WallBoundary::Friction { mu: 0.3 },
        )
        .unwrap();
        let (phi_s, n_s) = sph.signed_distance_and_normal([1.0, 2.0, 3.4]);
        assert!((phi_s + 0.1).abs() < 1e-14);
        assert!((n_s[2] - 1.0).abs() < 1e-14);

        let bx = RigidObstacle3D::box_3d(
            [0.0, 0.0, 0.0],
            [2.0, 2.0, 2.0],
            [0.0; 3],
            WallBoundary::Slip,
        )
        .unwrap();
        let (phi_in, n_in) = bx.signed_distance_and_normal([1.9, 1.0, 1.0]);
        assert!((phi_in + 0.1).abs() < 1e-14);
        assert_eq!(n_in, [1.0, 0.0, 0.0]);
        let (phi_out, n_out) = bx.signed_distance_and_normal([2.3, 2.4, 1.0]);
        assert!((phi_out - 0.5).abs() < 1e-14);
        assert!((n_out[0] - 0.6).abs() < 1e-14 && (n_out[1] - 0.8).abs() < 1e-14);
    }
}
