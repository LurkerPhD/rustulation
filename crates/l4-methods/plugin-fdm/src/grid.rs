//! Structured multi-dimensional Cartesian grids (PETSc DMDA / Clawpack style) with
//! configurable ghost layers (width 1–3), standard boundary conditions, and zero-copy
//! L1 `kernel::data_plane::FieldBuffer` interoperability.

use kernel::data_plane::{FieldBuffer, LocationTag};
use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::fdm_error;

/// Minimum allowed ghost layer width (supports 2nd-order central stencils).
pub const MIN_GHOST_WIDTH: usize = 1;
/// Maximum allowed ghost layer width (supports 4th-order central & 5th-order WENO5).
pub const MAX_GHOST_WIDTH: usize = 3;

/// Grid point placement relative to the physical domain `[min, max]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GridLayout {
    /// Cell-centered layout (Clawpack convention): `dx = (max - min) / n`,
    /// `x_i = min + (i + 0.5) * dx` for `i = 0..n`. Boundaries lie halfway between
    /// ghost cell `-1` and cell `0`, and between cell `n-1` and ghost cell `n`.
    #[default]
    CellCentered,
    /// Interior-node layout (PETSc DMDA Dirichlet convention): `dx = (max - min) / (n + 1)`,
    /// `x_i = min + (i + 1) * dx` for `i = 0..n`. Domain boundaries coincide with
    /// ghost indices `-1` (`x = min`) and `n` (`x = max`).
    NodeInterior,
}

impl GridLayout {
    pub fn location_tag(self) -> LocationTag {
        match self {
            Self::CellCentered => LocationTag::new("GridCell"),
            Self::NodeInterior => LocationTag::new("GridNode"),
        }
    }
}

/// Scalar boundary condition at a structured grid face.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BoundaryCondition {
    /// Fixed boundary value `u = value`.
    Dirichlet(f64),
    /// Fixed outward normal derivative `du/dn = flux` (`-du/dx = flux` on low face,
    /// `+du/dx = flux` on high face).
    Neumann(f64),
    /// Periodic wrap-around paired with the opposite boundary on the same axis.
    Periodic,
    /// Zero-gradient outflow extrapolation (`u_ghost = u_boundary_interior`).
    ZeroGradient,
}

/// Pair of boundary conditions on the low (`min`) and high (`max`) faces of one axis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AxisBoundary {
    pub low: BoundaryCondition,
    pub high: BoundaryCondition,
}

impl AxisBoundary {
    pub const fn new(low: BoundaryCondition, high: BoundaryCondition) -> Self {
        Self { low, high }
    }

    pub const fn dirichlet(low: f64, high: f64) -> Self {
        Self {
            low: BoundaryCondition::Dirichlet(low),
            high: BoundaryCondition::Dirichlet(high),
        }
    }

    pub const fn neumann(low: f64, high: f64) -> Self {
        Self {
            low: BoundaryCondition::Neumann(low),
            high: BoundaryCondition::Neumann(high),
        }
    }

    pub const fn periodic() -> Self {
        Self {
            low: BoundaryCondition::Periodic,
            high: BoundaryCondition::Periodic,
        }
    }

    pub const fn zero_gradient() -> Self {
        Self {
            low: BoundaryCondition::ZeroGradient,
            high: BoundaryCondition::ZeroGradient,
        }
    }

    pub fn is_periodic(&self) -> bool {
        matches!(self.low, BoundaryCondition::Periodic)
            && matches!(self.high, BoundaryCondition::Periodic)
    }

    pub fn validate(&self) -> KernelResult<()> {
        let low_p = matches!(self.low, BoundaryCondition::Periodic);
        let high_p = matches!(self.high, BoundaryCondition::Periodic);
        if low_p != high_p {
            return Err(fdm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Periodic boundary condition must be set on both low and high faces of an axis",
            ));
        }
        for bc in [self.low, self.high] {
            match bc {
                BoundaryCondition::Dirichlet(v) | BoundaryCondition::Neumann(v) => {
                    if !v.is_finite() {
                        return Err(fdm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            "Boundary condition value must be finite",
                        ));
                    }
                }
                BoundaryCondition::Periodic | BoundaryCondition::ZeroGradient => {}
            }
        }
        Ok(())
    }
}

fn validate_axis(name: &str, n: usize, min: f64, max: f64) -> KernelResult<()> {
    if n == 0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Grid axis {name} must have n >= 1"),
        ));
    }
    if !min.is_finite() || !max.is_finite() || max <= min {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Grid axis {name} requires finite bounds with max > min, got [{min}, {max}]"),
        ));
    }
    Ok(())
}

fn validate_ghost_width(ghost_width: usize) -> KernelResult<()> {
    if !(MIN_GHOST_WIDTH..=MAX_GHOST_WIDTH).contains(&ghost_width) {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "Ghost layer width must be in {MIN_GHOST_WIDTH}..={MAX_GHOST_WIDTH}, got {ghost_width}"
            ),
        ));
    }
    Ok(())
}

fn axis_spacing(n: usize, min: f64, max: f64, layout: GridLayout) -> f64 {
    let len = max - min;
    match layout {
        GridLayout::CellCentered => len / (n as f64),
        GridLayout::NodeInterior => len / ((n + 1) as f64),
    }
}

fn axis_coord(i: usize, min: f64, h: f64, layout: GridLayout) -> f64 {
    match layout {
        GridLayout::CellCentered => min + (i as f64 + 0.5) * h,
        GridLayout::NodeInterior => min + (i as f64 + 1.0) * h,
    }
}

/// Fills ghost entries of a 1D slice `buf` of length `n + 2 * ng` whose interior occupies
/// `buf[ng .. ng + n]`.
pub fn fill_ghosts_1d_slice(
    buf: &mut [f64],
    n: usize,
    ng: usize,
    h: f64,
    layout: GridLayout,
    bc: AxisBoundary,
) -> KernelResult<()> {
    if buf.len() != n + 2 * ng {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "1D ghost buffer length {} does not match n + 2*ng = {}",
                buf.len(),
                n + 2 * ng
            ),
        ));
    }
    bc.validate()?;
    if bc.is_periodic() {
        for g in 0..ng {
            // Left ghost index (ng - 1 - g) maps to interior index (n - 1 - (g % n))
            let src_left = ng + (n - 1 - (g % n));
            buf[ng - 1 - g] = buf[src_left];
            // Right ghost index (ng + n + g) maps to interior index (g % n)
            let src_right = ng + (g % n);
            buf[ng + n + g] = buf[src_right];
        }
        return Ok(());
    }

    // Low boundary
    match bc.low {
        BoundaryCondition::Dirichlet(val) => match layout {
            GridLayout::CellCentered => {
                // Boundary sits halfway between ghost -1 and cell 0:
                // odd reflection around boundary value `val` gives 2nd-order accuracy.
                for g in 0..ng {
                    let mirror_idx = ng + g.min(n - 1);
                    buf[ng - 1 - g] = 2.0 * val - buf[mirror_idx];
                }
            }
            GridLayout::NodeInterior => {
                // Ghost index ng - 1 sits directly on the physical boundary x = x_min.
                buf[ng - 1] = val;
                for g in 1..ng {
                    let mirror_idx = ng + (g - 1).min(n - 1);
                    buf[ng - 1 - g] = 2.0 * val - buf[mirror_idx];
                }
            }
        },
        BoundaryCondition::Neumann(flux) => {
            // Outward normal is -e_x, so du/dn = -du/dx = flux => u_ghost - u_mirror = dist * flux
            for g in 0..ng {
                let mirror_idx = ng + g.min(n - 1);
                let dist = match layout {
                    GridLayout::CellCentered => (2 * g + 1) as f64 * h,
                    GridLayout::NodeInterior => (2 * g + 2) as f64 * h,
                };
                buf[ng - 1 - g] = buf[mirror_idx] + dist * flux;
            }
        }
        BoundaryCondition::ZeroGradient => {
            let edge = buf[ng];
            for g in 0..ng {
                buf[ng - 1 - g] = edge;
            }
        }
        BoundaryCondition::Periodic => unreachable!("handled above"),
    }

    // High boundary
    match bc.high {
        BoundaryCondition::Dirichlet(val) => match layout {
            GridLayout::CellCentered => {
                for g in 0..ng {
                    let mirror_idx = ng + n - 1 - g.min(n - 1);
                    buf[ng + n + g] = 2.0 * val - buf[mirror_idx];
                }
            }
            GridLayout::NodeInterior => {
                buf[ng + n] = val;
                for g in 1..ng {
                    let mirror_idx = ng + n - 1 - (g - 1).min(n - 1);
                    buf[ng + n + g] = 2.0 * val - buf[mirror_idx];
                }
            }
        },
        BoundaryCondition::Neumann(flux) => {
            // Outward normal is +e_x, so du/dn = +du/dx = flux
            for g in 0..ng {
                let mirror_idx = ng + n - 1 - g.min(n - 1);
                let dist = match layout {
                    GridLayout::CellCentered => (2 * g + 1) as f64 * h,
                    GridLayout::NodeInterior => (2 * g + 2) as f64 * h,
                };
                buf[ng + n + g] = buf[mirror_idx] + dist * flux;
            }
        }
        BoundaryCondition::ZeroGradient => {
            let edge = buf[ng + n - 1];
            for g in 0..ng {
                buf[ng + n + g] = edge;
            }
        }
        BoundaryCondition::Periodic => unreachable!("handled above"),
    }

    Ok(())
}

/// 1D structured Cartesian grid with ghost layers and `FieldBuffer` zero-copy interoperability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuredGrid1D {
    pub nx: usize,
    pub x_min: f64,
    pub x_max: f64,
    pub ghost_width: usize,
    pub layout: GridLayout,
    pub bc_x: AxisBoundary,
}

impl StructuredGrid1D {
    pub fn try_new(
        nx: usize,
        x_min: f64,
        x_max: f64,
        ghost_width: usize,
        layout: GridLayout,
        bc_x: AxisBoundary,
    ) -> KernelResult<Self> {
        validate_axis("x", nx, x_min, x_max)?;
        validate_ghost_width(ghost_width)?;
        bc_x.validate()?;
        Ok(Self {
            nx,
            x_min,
            x_max,
            ghost_width,
            layout,
            bc_x,
        })
    }

    pub fn dx(&self) -> f64 {
        axis_spacing(self.nx, self.x_min, self.x_max, self.layout)
    }

    pub fn x(&self, i: usize) -> f64 {
        axis_coord(i, self.x_min, self.dx(), self.layout)
    }

    pub fn len(&self) -> usize {
        self.nx
    }

    pub fn is_empty(&self) -> bool {
        self.nx == 0
    }

    pub fn padded_len(&self) -> usize {
        self.nx + 2 * self.ghost_width
    }

    pub fn padded_index(&self, i: usize) -> usize {
        i + self.ghost_width
    }

    /// Allocates a ghost-padded buffer, copies interior values, and applies boundary conditions.
    pub fn pad_with_ghosts(&self, interior: &[f64]) -> KernelResult<Vec<f64>> {
        if interior.len() != self.nx {
            return Err(fdm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Expected {} interior values, got {}", self.nx, interior.len()),
            ));
        }
        let mut padded = vec![0.0; self.padded_len()];
        let ng = self.ghost_width;
        padded[ng..ng + self.nx].copy_from_slice(interior);
        fill_ghosts_1d_slice(&mut padded, self.nx, ng, self.dx(), self.layout, self.bc_x)?;
        Ok(padded)
    }

    /// Wraps interior scalar data into a self-describing L1 `FieldBuffer`.
    pub fn to_field_buffer(
        &self,
        name: impl Into<String>,
        units: Option<String>,
        data: Vec<f64>,
    ) -> KernelResult<FieldBuffer> {
        FieldBuffer::new_f64(name, vec![self.nx], self.layout.location_tag(), units, data)
    }

    /// Zero-copy read-only slice view into a `FieldBuffer` validated against this 1D grid's shape.
    pub fn view_field_buffer<'a>(&self, buf: &'a FieldBuffer) -> KernelResult<&'a [f64]> {
        if buf.meta().shape != [self.nx] {
            return Err(fdm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "FieldBuffer '{}' shape {:?} does not match 1D grid [{}]",
                    buf.meta().name,
                    buf.meta().shape,
                    self.nx
                ),
            ));
        }
        buf.as_f64_slice()
    }
}

/// 2D structured Cartesian grid (row-major `idx = j * nx + i`, `i` fastest along `x`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuredGrid2D {
    pub nx: usize,
    pub ny: usize,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub ghost_width: usize,
    pub layout: GridLayout,
    pub bc_x: AxisBoundary,
    pub bc_y: AxisBoundary,
}

impl StructuredGrid2D {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        nx: usize,
        ny: usize,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        ghost_width: usize,
        layout: GridLayout,
        bc_x: AxisBoundary,
        bc_y: AxisBoundary,
    ) -> KernelResult<Self> {
        validate_axis("x", nx, x_min, x_max)?;
        validate_axis("y", ny, y_min, y_max)?;
        validate_ghost_width(ghost_width)?;
        bc_x.validate()?;
        bc_y.validate()?;
        Ok(Self {
            nx,
            ny,
            x_min,
            x_max,
            y_min,
            y_max,
            ghost_width,
            layout,
            bc_x,
            bc_y,
        })
    }

    pub fn dx(&self) -> f64 {
        axis_spacing(self.nx, self.x_min, self.x_max, self.layout)
    }

    pub fn dy(&self) -> f64 {
        axis_spacing(self.ny, self.y_min, self.y_max, self.layout)
    }

    pub fn x(&self, i: usize) -> f64 {
        axis_coord(i, self.x_min, self.dx(), self.layout)
    }

    pub fn y(&self, j: usize) -> f64 {
        axis_coord(j, self.y_min, self.dy(), self.layout)
    }

    pub fn len(&self) -> usize {
        self.nx * self.ny
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn idx(&self, i: usize, j: usize) -> usize {
        j * self.nx + i
    }

    pub fn padded_nx(&self) -> usize {
        self.nx + 2 * self.ghost_width
    }

    pub fn padded_ny(&self) -> usize {
        self.ny + 2 * self.ghost_width
    }

    pub fn padded_len(&self) -> usize {
        self.padded_nx() * self.padded_ny()
    }

    #[inline]
    pub fn padded_idx(&self, pi: usize, pj: usize) -> usize {
        pj * self.padded_nx() + pi
    }

    /// Allocates a ghost-padded 2D buffer, copies interior values, and applies x then y BCs.
    pub fn pad_with_ghosts(&self, interior: &[f64]) -> KernelResult<Vec<f64>> {
        if interior.len() != self.len() {
            return Err(fdm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Expected {} interior 2D values, got {}",
                    self.len(),
                    interior.len()
                ),
            ));
        }
        let ng = self.ghost_width;
        let pnx = self.padded_nx();
        let pny = self.padded_ny();
        let mut padded = vec![0.0; pnx * pny];

        // Copy interior rows and fill x-ghosts along each interior row
        for j in 0..self.ny {
            let row_start = (j + ng) * pnx;
            let row = &mut padded[row_start..row_start + pnx];
            row[ng..ng + self.nx].copy_from_slice(&interior[j * self.nx..(j + 1) * self.nx]);
            fill_ghosts_1d_slice(row, self.nx, ng, self.dx(), self.layout, self.bc_x)?;
        }

        // Fill y-ghosts along every column (including x-ghost columns so corners are populated)
        let mut col_buf = vec![0.0; pny];
        for pi in 0..pnx {
            for j in 0..self.ny {
                col_buf[j + ng] = padded[(j + ng) * pnx + pi];
            }
            fill_ghosts_1d_slice(&mut col_buf, self.ny, ng, self.dy(), self.layout, self.bc_y)?;
            for pj in 0..pny {
                padded[pj * pnx + pi] = col_buf[pj];
            }
        }
        Ok(padded)
    }

    /// Wraps interior scalar data into a self-describing L1 `FieldBuffer` with shape `[ny, nx]`.
    pub fn to_field_buffer(
        &self,
        name: impl Into<String>,
        units: Option<String>,
        data: Vec<f64>,
    ) -> KernelResult<FieldBuffer> {
        FieldBuffer::new_f64(
            name,
            vec![self.ny, self.nx],
            self.layout.location_tag(),
            units,
            data,
        )
    }

    /// Zero-copy read-only slice view into a `FieldBuffer` validated against `[ny, nx]`.
    pub fn view_field_buffer<'a>(&self, buf: &'a FieldBuffer) -> KernelResult<&'a [f64]> {
        if buf.meta().shape != [self.ny, self.nx] {
            return Err(fdm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "FieldBuffer '{}' shape {:?} does not match 2D grid [{}, {}]",
                    buf.meta().name,
                    buf.meta().shape,
                    self.ny,
                    self.nx
                ),
            ));
        }
        buf.as_f64_slice()
    }
}

/// 3D structured Cartesian grid (`idx = (k * ny + j) * nx + i`, `i` fastest along `x`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuredGrid3D {
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub z_min: f64,
    pub z_max: f64,
    pub ghost_width: usize,
    pub layout: GridLayout,
    pub bc_x: AxisBoundary,
    pub bc_y: AxisBoundary,
    pub bc_z: AxisBoundary,
}

impl StructuredGrid3D {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        nx: usize,
        ny: usize,
        nz: usize,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        z_min: f64,
        z_max: f64,
        ghost_width: usize,
        layout: GridLayout,
        bc_x: AxisBoundary,
        bc_y: AxisBoundary,
        bc_z: AxisBoundary,
    ) -> KernelResult<Self> {
        validate_axis("x", nx, x_min, x_max)?;
        validate_axis("y", ny, y_min, y_max)?;
        validate_axis("z", nz, z_min, z_max)?;
        validate_ghost_width(ghost_width)?;
        bc_x.validate()?;
        bc_y.validate()?;
        bc_z.validate()?;
        Ok(Self {
            nx,
            ny,
            nz,
            x_min,
            x_max,
            y_min,
            y_max,
            z_min,
            z_max,
            ghost_width,
            layout,
            bc_x,
            bc_y,
            bc_z,
        })
    }

    pub fn dx(&self) -> f64 {
        axis_spacing(self.nx, self.x_min, self.x_max, self.layout)
    }

    pub fn dy(&self) -> f64 {
        axis_spacing(self.ny, self.y_min, self.y_max, self.layout)
    }

    pub fn dz(&self) -> f64 {
        axis_spacing(self.nz, self.z_min, self.z_max, self.layout)
    }

    pub fn x(&self, i: usize) -> f64 {
        axis_coord(i, self.x_min, self.dx(), self.layout)
    }

    pub fn y(&self, j: usize) -> f64 {
        axis_coord(j, self.y_min, self.dy(), self.layout)
    }

    pub fn z(&self, k: usize) -> f64 {
        axis_coord(k, self.z_min, self.dz(), self.layout)
    }

    pub fn len(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.ny + j) * self.nx + i
    }

    pub fn padded_nx(&self) -> usize {
        self.nx + 2 * self.ghost_width
    }

    pub fn padded_ny(&self) -> usize {
        self.ny + 2 * self.ghost_width
    }

    pub fn padded_nz(&self) -> usize {
        self.nz + 2 * self.ghost_width
    }

    #[inline]
    pub fn padded_idx(&self, pi: usize, pj: usize, pk: usize) -> usize {
        (pk * self.padded_ny() + pj) * self.padded_nx() + pi
    }

    /// Allocates a ghost-padded 3D buffer, copies interior values, and applies x, y, z BCs.
    pub fn pad_with_ghosts(&self, interior: &[f64]) -> KernelResult<Vec<f64>> {
        if interior.len() != self.len() {
            return Err(fdm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Expected {} interior 3D values, got {}",
                    self.len(),
                    interior.len()
                ),
            ));
        }
        let ng = self.ghost_width;
        let pnx = self.padded_nx();
        let pny = self.padded_ny();
        let pnz = self.padded_nz();
        let mut padded = vec![0.0; pnx * pny * pnz];

        // Fill x-lines in interior (j, k)
        for k in 0..self.nz {
            for j in 0..self.ny {
                let dst = ((k + ng) * pny + (j + ng)) * pnx;
                let src = (k * self.ny + j) * self.nx;
                let row = &mut padded[dst..dst + pnx];
                row[ng..ng + self.nx].copy_from_slice(&interior[src..src + self.nx]);
                fill_ghosts_1d_slice(row, self.nx, ng, self.dx(), self.layout, self.bc_x)?;
            }
        }

        // Fill y-lines for all padded pi and interior k
        let mut y_buf = vec![0.0; pny];
        for k in 0..self.nz {
            let pk = k + ng;
            for pi in 0..pnx {
                for j in 0..self.ny {
                    y_buf[j + ng] = padded[(pk * pny + (j + ng)) * pnx + pi];
                }
                fill_ghosts_1d_slice(&mut y_buf, self.ny, ng, self.dy(), self.layout, self.bc_y)?;
                for pj in 0..pny {
                    padded[(pk * pny + pj) * pnx + pi] = y_buf[pj];
                }
            }
        }

        // Fill z-lines for all padded (pi, pj)
        let mut z_buf = vec![0.0; pnz];
        for pj in 0..pny {
            for pi in 0..pnx {
                for k in 0..self.nz {
                    z_buf[k + ng] = padded[((k + ng) * pny + pj) * pnx + pi];
                }
                fill_ghosts_1d_slice(&mut z_buf, self.nz, ng, self.dz(), self.layout, self.bc_z)?;
                for pk in 0..pnz {
                    padded[(pk * pny + pj) * pnx + pi] = z_buf[pk];
                }
            }
        }

        Ok(padded)
    }

    /// Wraps interior scalar data into a self-describing L1 `FieldBuffer` with shape `[nz, ny, nx]`.
    pub fn to_field_buffer(
        &self,
        name: impl Into<String>,
        units: Option<String>,
        data: Vec<f64>,
    ) -> KernelResult<FieldBuffer> {
        FieldBuffer::new_f64(
            name,
            vec![self.nz, self.ny, self.nx],
            self.layout.location_tag(),
            units,
            data,
        )
    }

    /// Zero-copy read-only slice view into a `FieldBuffer` validated against `[nz, ny, nx]`.
    pub fn view_field_buffer<'a>(&self, buf: &'a FieldBuffer) -> KernelResult<&'a [f64]> {
        if buf.meta().shape != [self.nz, self.ny, self.nx] {
            return Err(fdm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "FieldBuffer '{}' shape {:?} does not match 3D grid [{}, {}, {}]",
                    buf.meta().name,
                    buf.meta().shape,
                    self.nz,
                    self.ny,
                    self.nx
                ),
            ));
        }
        buf.as_f64_slice()
    }
}
