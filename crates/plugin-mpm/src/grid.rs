//! 2D regular Cartesian background Eulerian grid for explicit APIC-MPM.

use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::mpm_error;

/// Wall boundary condition enforced on grid boundary layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WallBoundary {
    /// No velocity constraint on the wall.
    Free,
    /// Zero normal velocity (`v · n = 0`), free tangential sliding (roller wall).
    Slip,
    /// Zero normal and tangential velocity (`v = 0`, no-slip fixed wall).
    Sticky,
}

/// Boundary condition configuration for the four walls of the 2D Cartesian grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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
}

/// 2D uniform Cartesian Eulerian background grid (`nx × ny` nodes, cell spacing `dx`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BackgroundGrid {
    pub nx: usize,
    pub ny: usize,
    pub dx: f64,
    pub origin: [f64; 2],
    pub walls: WallConditions,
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
        // 1 ghost cell on each side => (nx_cells + 2) cells => nx_cells + 3 nodes.
        let padded = |cells: usize| cells.checked_add(3)
            .ok_or_else(|| mpm_error(ErrorCode::INVALID_ARGUMENT, "Padded grid dimension overflow"));
        let nx = padded(nx_cells)?;
        let ny = padded(ny_cells)?;
        walls.pad = 2;
        Self::try_new(nx, ny, dx, [-dx, -dx], walls, gravity)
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
        if self.nx < 4 || self.ny < 4
            || [&self.mass, &self.momentum_x, &self.momentum_y, &self.vx, &self.vy, &self.fx, &self.fy]
                .iter().any(|v| Some(v.len()) != n)
            || !self.dx.is_finite() || self.dx <= 0.0
            || !self.mass_tol.is_finite() || self.mass_tol < 0.0
            || !self.origin.iter().chain(&self.gravity).all(|v| v.is_finite())
        {
            return Err(mpm_error(ErrorCode::INVALID_ARGUMENT, "Invalid MPM grid configuration or buffers"));
        }
        if trial.as_ref().is_none_or(|g| g.nx != self.nx || g.ny != self.ny) {
            *trial = Some(Self::try_new(self.nx, self.ny, self.dx, self.origin, self.walls, self.gravity)?);
        }
        let target = trial.as_mut().expect("trial grid allocated above");
        target.dx = self.dx;
        target.origin = self.origin;
        target.walls = self.walls;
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

    /// Explicit symplectic nodal momentum/velocity update followed by wall BCs.
    pub fn update_velocities(&mut self, dt: f64) {
        let gx = self.gravity[0];
        let gy = self.gravity[1];
        let m_tol = self.mass_tol;
        let n = self.num_nodes();

        for idx in 0..n {
            let m = self.mass[idx];
            if m > m_tol {
                let inv_m = 1.0 / m;
                self.vx[idx] = self.momentum_x[idx] * inv_m + dt * (self.fx[idx] * inv_m + gx);
                self.vy[idx] = self.momentum_y[idx] * inv_m + dt * (self.fy[idx] * inv_m + gy);
            } else {
                self.vx[idx] = 0.0;
                self.vy[idx] = 0.0;
            }
        }

        self.apply_boundary_conditions();
    }

    /// Enforces sticky/slip wall constraints on nodal velocities.
    pub fn apply_boundary_conditions(&mut self) {
        let pad = self.walls.pad.min(self.nx / 2).min(self.ny / 2);
        let nx = self.nx;
        let ny = self.ny;

        for iy in 0..ny {
            for ix in 0..nx {
                let idx = iy * nx + ix;
                if ix < pad {
                    match self.walls.left {
                        WallBoundary::Free => {}
                        WallBoundary::Slip => {
                            self.vx[idx] = 0.0;
                        }
                        WallBoundary::Sticky => {
                            self.vx[idx] = 0.0;
                            self.vy[idx] = 0.0;
                        }
                    }
                }
                if ix >= nx - pad {
                    match self.walls.right {
                        WallBoundary::Free => {}
                        WallBoundary::Slip => {
                            self.vx[idx] = 0.0;
                        }
                        WallBoundary::Sticky => {
                            self.vx[idx] = 0.0;
                            self.vy[idx] = 0.0;
                        }
                    }
                }
                if iy < pad {
                    match self.walls.bottom {
                        WallBoundary::Free => {}
                        WallBoundary::Slip => {
                            self.vy[idx] = 0.0;
                        }
                        WallBoundary::Sticky => {
                            self.vx[idx] = 0.0;
                            self.vy[idx] = 0.0;
                        }
                    }
                }
                if iy >= ny - pad {
                    match self.walls.top {
                        WallBoundary::Free => {}
                        WallBoundary::Slip => {
                            self.vy[idx] = 0.0;
                        }
                        WallBoundary::Sticky => {
                            self.vx[idx] = 0.0;
                            self.vy[idx] = 0.0;
                        }
                    }
                }
            }
        }
    }

    pub fn estimated_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + 7 * self.num_nodes() * std::mem::size_of::<f64>()
    }
}
