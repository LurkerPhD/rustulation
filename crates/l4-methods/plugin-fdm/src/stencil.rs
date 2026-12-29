//! 2nd-order and 4th-order central finite-difference stencils (Laplacian, gradient, divergence)
//! in 1D/2D/3D plus sparse `CscMatrix` assembly for elliptic and parabolic PDEs.

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::fdm_error;
use crate::grid::{
    AxisBoundary, BoundaryCondition, GridLayout, StructuredGrid1D, StructuredGrid2D,
    StructuredGrid3D,
};

/// Finite-difference spatial accuracy order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StencilOrder {
    /// Standard 3-point 1D / 5-point 2D / 7-point 3D central stencil (`O(h^2)`).
    #[default]
    Second,
    /// High-order 5-point 1D / 9-point 2D / 13-point 3D central stencil (`O(h^4)`).
    Fourth,
}

impl StencilOrder {
    pub const fn required_ghost_width(self) -> usize {
        match self {
            Self::Second => 1,
            Self::Fourth => 2,
        }
    }
}

fn check_ghost_for_order(ghost_width: usize, order: StencilOrder) -> KernelResult<()> {
    let req = order.required_ghost_width();
    if ghost_width < req {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("StencilOrder::{order:?} requires ghost_width >= {req}, got {ghost_width}"),
        ));
    }
    Ok(())
}

// ============================================================================
// Explicit Central Stencil Application (Laplacian, Gradient, Divergence)
// ============================================================================

#[inline]
fn diff1_center(padded: &[f64], center: usize, stride: usize, h: f64, order: StencilOrder) -> f64 {
    match order {
        StencilOrder::Second => (padded[center + stride] - padded[center - stride]) / (2.0 * h),
        StencilOrder::Fourth => {
            (-padded[center + 2 * stride] + 8.0 * padded[center + stride]
                - 8.0 * padded[center - stride]
                + padded[center - 2 * stride])
                / (12.0 * h)
        }
    }
}

#[inline]
fn diff2_center(padded: &[f64], center: usize, stride: usize, h: f64, order: StencilOrder) -> f64 {
    let h2 = h * h;
    match order {
        StencilOrder::Second => {
            (padded[center - stride] - 2.0 * padded[center] + padded[center + stride]) / h2
        }
        StencilOrder::Fourth => {
            (-padded[center - 2 * stride] + 16.0 * padded[center - stride]
                - 30.0 * padded[center]
                + 16.0 * padded[center + stride]
                - padded[center + 2 * stride])
                / (12.0 * h2)
        }
    }
}

/// Applies the 1D central Laplacian `d^2 u / dx^2` (`Second` or `Fourth` order).
pub fn laplacian_1d(
    grid: &StructuredGrid1D,
    u: &[f64],
    order: StencilOrder,
) -> KernelResult<Vec<f64>> {
    check_ghost_for_order(grid.ghost_width, order)?;
    let padded = grid.pad_with_ghosts(u)?;
    let dx = grid.dx();
    let ng = grid.ghost_width;
    let mut out = vec![0.0; grid.nx];
    for i in 0..grid.nx {
        out[i] = diff2_center(&padded, i + ng, 1, dx, order);
    }
    Ok(out)
}

/// Applies the 1D central gradient `du / dx` (`Second` or `Fourth` order).
pub fn gradient_1d(
    grid: &StructuredGrid1D,
    u: &[f64],
    order: StencilOrder,
) -> KernelResult<Vec<f64>> {
    check_ghost_for_order(grid.ghost_width, order)?;
    let padded = grid.pad_with_ghosts(u)?;
    let dx = grid.dx();
    let ng = grid.ghost_width;
    let mut out = vec![0.0; grid.nx];
    for i in 0..grid.nx {
        out[i] = diff1_center(&padded, i + ng, 1, dx, order);
    }
    Ok(out)
}

/// Applies the 2D central Laplacian `d^2 u / dx^2 + d^2 u / dy^2`.
pub fn laplacian_2d(
    grid: &StructuredGrid2D,
    u: &[f64],
    order: StencilOrder,
) -> KernelResult<Vec<f64>> {
    check_ghost_for_order(grid.ghost_width, order)?;
    let padded = grid.pad_with_ghosts(u)?;
    let dx = grid.dx();
    let dy = grid.dy();
    let ng = grid.ghost_width;
    let pnx = grid.padded_nx();
    let mut out = vec![0.0; grid.len()];
    for j in 0..grid.ny {
        let pj = j + ng;
        for i in 0..grid.nx {
            let c = pj * pnx + (i + ng);
            out[grid.idx(i, j)] =
                diff2_center(&padded, c, 1, dx, order) + diff2_center(&padded, c, pnx, dy, order);
        }
    }
    Ok(out)
}

/// Applies the 2D central gradient `(du/dx, du/dy)`.
pub fn gradient_2d(
    grid: &StructuredGrid2D,
    u: &[f64],
    order: StencilOrder,
) -> KernelResult<(Vec<f64>, Vec<f64>)> {
    check_ghost_for_order(grid.ghost_width, order)?;
    let padded = grid.pad_with_ghosts(u)?;
    let dx = grid.dx();
    let dy = grid.dy();
    let ng = grid.ghost_width;
    let pnx = grid.padded_nx();
    let mut gx = vec![0.0; grid.len()];
    let mut gy = vec![0.0; grid.len()];
    for j in 0..grid.ny {
        let pj = j + ng;
        for i in 0..grid.nx {
            let c = pj * pnx + (i + ng);
            let idx = grid.idx(i, j);
            gx[idx] = diff1_center(&padded, c, 1, dx, order);
            gy[idx] = diff1_center(&padded, c, pnx, dy, order);
        }
    }
    Ok((gx, gy))
}

/// Applies the 2D central divergence `dv_x/dx + dv_y/dy`.
pub fn divergence_2d(
    grid: &StructuredGrid2D,
    vx: &[f64],
    vy: &[f64],
    order: StencilOrder,
) -> KernelResult<Vec<f64>> {
    check_ghost_for_order(grid.ghost_width, order)?;
    let px = grid.pad_with_ghosts(vx)?;
    let py = grid.pad_with_ghosts(vy)?;
    let dx = grid.dx();
    let dy = grid.dy();
    let ng = grid.ghost_width;
    let pnx = grid.padded_nx();
    let mut out = vec![0.0; grid.len()];
    for j in 0..grid.ny {
        let pj = j + ng;
        for i in 0..grid.nx {
            let c = pj * pnx + (i + ng);
            out[grid.idx(i, j)] =
                diff1_center(&px, c, 1, dx, order) + diff1_center(&py, c, pnx, dy, order);
        }
    }
    Ok(out)
}

/// Applies the 3D central Laplacian `d^2 u / dx^2 + d^2 u / dy^2 + d^2 u / dz^2`.
pub fn laplacian_3d(
    grid: &StructuredGrid3D,
    u: &[f64],
    order: StencilOrder,
) -> KernelResult<Vec<f64>> {
    check_ghost_for_order(grid.ghost_width, order)?;
    let padded = grid.pad_with_ghosts(u)?;
    let dx = grid.dx();
    let dy = grid.dy();
    let dz = grid.dz();
    let ng = grid.ghost_width;
    let pnx = grid.padded_nx();
    let pxy = pnx * grid.padded_ny();
    let mut out = vec![0.0; grid.len()];
    for k in 0..grid.nz {
        let pk = k + ng;
        for j in 0..grid.ny {
            let pj = j + ng;
            for i in 0..grid.nx {
                let c = (pk * grid.padded_ny() + pj) * pnx + (i + ng);
                out[grid.idx(i, j, k)] = diff2_center(&padded, c, 1, dx, order)
                    + diff2_center(&padded, c, pnx, dy, order)
                    + diff2_center(&padded, c, pxy, dz, order);
            }
        }
    }
    Ok(out)
}

/// Applies the 3D central gradient `(du/dx, du/dy, du/dz)`.
pub fn gradient_3d(
    grid: &StructuredGrid3D,
    u: &[f64],
    order: StencilOrder,
) -> KernelResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    check_ghost_for_order(grid.ghost_width, order)?;
    let padded = grid.pad_with_ghosts(u)?;
    let dx = grid.dx();
    let dy = grid.dy();
    let dz = grid.dz();
    let ng = grid.ghost_width;
    let pnx = grid.padded_nx();
    let pxy = pnx * grid.padded_ny();
    let mut gx = vec![0.0; grid.len()];
    let mut gy = vec![0.0; grid.len()];
    let mut gz = vec![0.0; grid.len()];
    for k in 0..grid.nz {
        let pk = k + ng;
        for j in 0..grid.ny {
            let pj = j + ng;
            for i in 0..grid.nx {
                let c = (pk * grid.padded_ny() + pj) * pnx + (i + ng);
                let idx = grid.idx(i, j, k);
                gx[idx] = diff1_center(&padded, c, 1, dx, order);
                gy[idx] = diff1_center(&padded, c, pnx, dy, order);
                gz[idx] = diff1_center(&padded, c, pxy, dz, order);
            }
        }
    }
    Ok((gx, gy, gz))
}

/// Applies the 3D central divergence `dv_x/dx + dv_y/dy + dv_z/dz`.
pub fn divergence_3d(
    grid: &StructuredGrid3D,
    vx: &[f64],
    vy: &[f64],
    vz: &[f64],
    order: StencilOrder,
) -> KernelResult<Vec<f64>> {
    check_ghost_for_order(grid.ghost_width, order)?;
    let px = grid.pad_with_ghosts(vx)?;
    let py = grid.pad_with_ghosts(vy)?;
    let pz = grid.pad_with_ghosts(vz)?;
    let dx = grid.dx();
    let dy = grid.dy();
    let dz = grid.dz();
    let ng = grid.ghost_width;
    let pnx = grid.padded_nx();
    let pxy = pnx * grid.padded_ny();
    let mut out = vec![0.0; grid.len()];
    for k in 0..grid.nz {
        let pk = k + ng;
        for j in 0..grid.ny {
            let pj = j + ng;
            for i in 0..grid.nx {
                let c = (pk * grid.padded_ny() + pj) * pnx + (i + ng);
                out[grid.idx(i, j, k)] = diff1_center(&px, c, 1, dx, order)
                    + diff1_center(&py, c, pnx, dy, order)
                    + diff1_center(&pz, c, pxy, dz, order);
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Sparse CSC Assembly for Negative Laplacian / Helmholtz `(alpha * I - beta * Delta)`
// ============================================================================

/// Assembled sparse linear system `(A, b)` from an FDM discretization.
#[derive(Debug, Clone)]
pub struct AssembledFdmSystem {
    pub matrix: CscMatrix,
    pub rhs_bc: Vec<f64>,
    pub is_symmetric: bool,
    pub is_spd: bool,
}

/// Contributes the 1D negative second derivative `-beta * d^2/ds^2` along one axis
/// for a single row `i` in `0..n`, writing `(col_local, coeff)` entries and returning
/// the boundary-condition RHS contribution `rhs_delta`.
///
/// For `StencilOrder::Fourth` with Dirichlet boundaries on `GridLayout::NodeInterior`,
/// uses the exact 6-point `O(h^4)` Fornberg off-centered stencil at `i = 0` and `i = n - 1`
/// and the central 5-point `O(h^4)` stencil on `1 <= i <= n - 2`, preserving strict
/// global `O(h^4)` convergence everywhere.
fn neg_d2_axis_row(
    i: usize,
    n: usize,
    h: f64,
    beta: f64,
    layout: GridLayout,
    bc: AxisBoundary,
    low_val_override: Option<f64>,
    high_val_override: Option<f64>,
    order: StencilOrder,
    entries: &mut Vec<(usize, f64)>,
) -> KernelResult<f64> {
    entries.clear();
    let mut rhs_bc = 0.0;

    let low_bc = match (bc.low, low_val_override) {
        (BoundaryCondition::Dirichlet(_), Some(v)) => BoundaryCondition::Dirichlet(v),
        (other, _) => other,
    };
    let high_bc = match (bc.high, high_val_override) {
        (BoundaryCondition::Dirichlet(_), Some(v)) => BoundaryCondition::Dirichlet(v),
        (other, _) => other,
    };

    match order {
        StencilOrder::Second => {
            let scale = beta / (h * h);
            let mut diag = 2.0 * scale;

            // Left neighbor (i - 1)
            if i > 0 {
                entries.push((i - 1, -scale));
            } else {
                match low_bc {
                    BoundaryCondition::Periodic => {
                        if n > 1 {
                            entries.push((n - 1, -scale));
                        } else {
                            diag -= scale;
                        }
                    }
                    BoundaryCondition::Dirichlet(g) => match layout {
                        GridLayout::NodeInterior => {
                            // u_{-1} = g -> moves to RHS as +scale * g
                            rhs_bc += scale * g;
                        }
                        GridLayout::CellCentered => {
                            // u_{-1} = 2g - u_0 -> diagonal increases by +scale, RHS += 2*scale*g
                            diag += scale;
                            rhs_bc += 2.0 * scale * g;
                        }
                    },
                    BoundaryCondition::Neumann(flux) => {
                        // u_{-1} = u_0 + h * flux -> diagonal decreases by scale, RHS += scale * h * flux
                        diag -= scale;
                        rhs_bc += scale * h * flux;
                    }
                    BoundaryCondition::ZeroGradient => {
                        diag -= scale;
                    }
                }
            }

            // Right neighbor (i + 1)
            if i + 1 < n {
                entries.push((i + 1, -scale));
            } else {
                match high_bc {
                    BoundaryCondition::Periodic => {
                        if n > 1 {
                            entries.push((0, -scale));
                        } else {
                            diag -= scale;
                        }
                    }
                    BoundaryCondition::Dirichlet(g) => match layout {
                        GridLayout::NodeInterior => {
                            rhs_bc += scale * g;
                        }
                        GridLayout::CellCentered => {
                            diag += scale;
                            rhs_bc += 2.0 * scale * g;
                        }
                    },
                    BoundaryCondition::Neumann(flux) => {
                        diag -= scale;
                        rhs_bc += scale * h * flux;
                    }
                    BoundaryCondition::ZeroGradient => {
                        diag -= scale;
                    }
                }
            }

            entries.push((i, diag));
            Ok(rhs_bc)
        }
        StencilOrder::Fourth => {
            if n < 5 {
                return Err(fdm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("4th-order Laplacian assembly requires n >= 5 along each axis, got {n}"),
                ));
            }
            let scale = beta / (12.0 * h * h);

            if bc.is_periodic() {
                let im2 = (i + n - 2) % n;
                let im1 = (i + n - 1) % n;
                let ip1 = (i + 1) % n;
                let ip2 = (i + 2) % n;
                entries.push((im2, 1.0 * scale));
                entries.push((im1, -16.0 * scale));
                entries.push((i, 30.0 * scale));
                entries.push((ip1, -16.0 * scale));
                entries.push((ip2, 1.0 * scale));
                return Ok(0.0);
            }

            // Non-periodic 4th-order: interior uses central 5-point stencil; boundary-adjacent
            // i=0 and i=n-1 use exact 6-point O(h^4) Fornberg stencils for Dirichlet NodeInterior.
            if i >= 2 && i + 2 < n {
                entries.push((i - 2, 1.0 * scale));
                entries.push((i - 1, -16.0 * scale));
                entries.push((i, 30.0 * scale));
                entries.push((i + 1, -16.0 * scale));
                entries.push((i + 2, 1.0 * scale));
                return Ok(0.0);
            }

            if i == 1 {
                // Central 5-point stencil at i=1 uses u_{-1} (known boundary for NodeInterior)
                match (low_bc, layout) {
                    (BoundaryCondition::Dirichlet(g), GridLayout::NodeInterior) => {
                        // (1*g - 16*u0 + 30*u1 - 16*u2 + 1*u3) * scale = f1
                        entries.push((0, -16.0 * scale));
                        entries.push((1, 30.0 * scale));
                        entries.push((2, -16.0 * scale));
                        entries.push((3, 1.0 * scale));
                        rhs_bc -= 1.0 * scale * g;
                        return Ok(rhs_bc);
                    }
                    (BoundaryCondition::Dirichlet(g), GridLayout::CellCentered) => {
                        // u_{-1} = 2*g - u_0
                        entries.push((0, -17.0 * scale));
                        entries.push((1, 30.0 * scale));
                        entries.push((2, -16.0 * scale));
                        entries.push((3, 1.0 * scale));
                        rhs_bc -= 2.0 * scale * g;
                        return Ok(rhs_bc);
                    }
                    (BoundaryCondition::Neumann(flux), _) => {
                        // u_{-1} = u_0 + h * flux
                        entries.push((0, -15.0 * scale));
                        entries.push((1, 30.0 * scale));
                        entries.push((2, -16.0 * scale));
                        entries.push((3, 1.0 * scale));
                        rhs_bc -= 1.0 * scale * h * flux;
                        return Ok(rhs_bc);
                    }
                    (BoundaryCondition::ZeroGradient, _) => {
                        entries.push((0, -15.0 * scale));
                        entries.push((1, 30.0 * scale));
                        entries.push((2, -16.0 * scale));
                        entries.push((3, 1.0 * scale));
                        return Ok(0.0);
                    }
                    (BoundaryCondition::Periodic, _) => unreachable!(),
                }
            }

            if i == n - 2 {
                match (high_bc, layout) {
                    (BoundaryCondition::Dirichlet(g), GridLayout::NodeInterior) => {
                        entries.push((n - 4, 1.0 * scale));
                        entries.push((n - 3, -16.0 * scale));
                        entries.push((n - 2, 30.0 * scale));
                        entries.push((n - 1, -16.0 * scale));
                        rhs_bc -= 1.0 * scale * g;
                        return Ok(rhs_bc);
                    }
                    (BoundaryCondition::Dirichlet(g), GridLayout::CellCentered) => {
                        entries.push((n - 4, 1.0 * scale));
                        entries.push((n - 3, -16.0 * scale));
                        entries.push((n - 2, 30.0 * scale));
                        entries.push((n - 1, -17.0 * scale));
                        rhs_bc -= 2.0 * scale * g;
                        return Ok(rhs_bc);
                    }
                    (BoundaryCondition::Neumann(flux), _) => {
                        entries.push((n - 4, 1.0 * scale));
                        entries.push((n - 3, -16.0 * scale));
                        entries.push((n - 2, 30.0 * scale));
                        entries.push((n - 1, -15.0 * scale));
                        rhs_bc -= 1.0 * scale * h * flux;
                        return Ok(rhs_bc);
                    }
                    (BoundaryCondition::ZeroGradient, _) => {
                        entries.push((n - 4, 1.0 * scale));
                        entries.push((n - 3, -16.0 * scale));
                        entries.push((n - 2, 30.0 * scale));
                        entries.push((n - 1, -15.0 * scale));
                        return Ok(0.0);
                    }
                    (BoundaryCondition::Periodic, _) => unreachable!(),
                }
            }

            if i == 0 {
                // Exact 6-point O(h^4) Fornberg stencil for -u''(x_0) using {-1, 0, 1, 2, 3, 4}:
                // (-10*u_{-1} + 15*u_0 + 4*u_1 - 14*u_2 + 6*u_3 - 1*u_4) / (12 h^2)
                match (low_bc, layout) {
                    (BoundaryCondition::Dirichlet(g), GridLayout::NodeInterior) => {
                        entries.push((0, 15.0 * scale));
                        entries.push((1, 4.0 * scale));
                        entries.push((2, -14.0 * scale));
                        entries.push((3, 6.0 * scale));
                        entries.push((4, -1.0 * scale));
                        rhs_bc += 10.0 * scale * g;
                        return Ok(rhs_bc);
                    }
                    (BoundaryCondition::Dirichlet(g), GridLayout::CellCentered) => {
                        // u_{-1} = 2*g - u_0, u_{-2} = 2*g - u_1 in central 5-pt stencil:
                        // (1*(2g - u1) - 16*(2g - u0) + 30*u0 - 16*u1 + 1*u2) * scale
                        entries.push((0, 46.0 * scale));
                        entries.push((1, -17.0 * scale));
                        entries.push((2, 1.0 * scale));
                        rhs_bc += 30.0 * scale * g;
                        return Ok(rhs_bc);
                    }
                    (BoundaryCondition::Neumann(flux), _) => {
                        // Mirror reflection u_{-1} = u_0 + h*flux, u_{-2} = u_1 + 3*h*flux
                        entries.push((0, 14.0 * scale));
                        entries.push((1, -15.0 * scale));
                        entries.push((2, 1.0 * scale));
                        rhs_bc += 13.0 * scale * h * flux;
                        return Ok(rhs_bc);
                    }
                    (BoundaryCondition::ZeroGradient, _) => {
                        entries.push((0, 14.0 * scale));
                        entries.push((1, -15.0 * scale));
                        entries.push((2, 1.0 * scale));
                        return Ok(0.0);
                    }
                    (BoundaryCondition::Periodic, _) => unreachable!(),
                }
            }

            // i == n - 1
            match (high_bc, layout) {
                (BoundaryCondition::Dirichlet(g), GridLayout::NodeInterior) => {
                    entries.push((n - 5, -1.0 * scale));
                    entries.push((n - 4, 6.0 * scale));
                    entries.push((n - 3, -14.0 * scale));
                    entries.push((n - 2, 4.0 * scale));
                    entries.push((n - 1, 15.0 * scale));
                    rhs_bc += 10.0 * scale * g;
                    Ok(rhs_bc)
                }
                (BoundaryCondition::Dirichlet(g), GridLayout::CellCentered) => {
                    entries.push((n - 3, 1.0 * scale));
                    entries.push((n - 2, -17.0 * scale));
                    entries.push((n - 1, 46.0 * scale));
                    rhs_bc += 30.0 * scale * g;
                    Ok(rhs_bc)
                }
                (BoundaryCondition::Neumann(flux), _) => {
                    entries.push((n - 3, 1.0 * scale));
                    entries.push((n - 2, -15.0 * scale));
                    entries.push((n - 1, 14.0 * scale));
                    rhs_bc += 13.0 * scale * h * flux;
                    Ok(rhs_bc)
                }
                (BoundaryCondition::ZeroGradient, _) => {
                    entries.push((n - 3, 1.0 * scale));
                    entries.push((n - 2, -15.0 * scale));
                    entries.push((n - 1, 14.0 * scale));
                    Ok(0.0)
                }
                (BoundaryCondition::Periodic, _) => unreachable!(),
            }
        }
    }
}

fn axis_is_symmetric(bc: AxisBoundary, order: StencilOrder) -> bool {
    match order {
        StencilOrder::Second => true,
        StencilOrder::Fourth => bc.is_periodic(),
    }
}

fn axis_has_dirichlet(bc: AxisBoundary) -> bool {
    matches!(bc.low, BoundaryCondition::Dirichlet(_))
        || matches!(bc.high, BoundaryCondition::Dirichlet(_))
}

/// Assembles the 1D Helmholtz sparse matrix `A = alpha * I - beta * d^2/dx^2` in CSC format
/// together with boundary-condition RHS contributions `rhs_bc`.
pub fn assemble_helmholtz_1d(
    grid: &StructuredGrid1D,
    alpha: f64,
    beta: f64,
    order: StencilOrder,
    low_bc_override: Option<f64>,
    high_bc_override: Option<f64>,
    storage: MatrixStorage,
) -> KernelResult<AssembledFdmSystem> {
    if !alpha.is_finite() || !beta.is_finite() || alpha < 0.0 || beta < 0.0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Helmholtz coefficients must be finite and >= 0, got alpha={alpha}, beta={beta}"),
        ));
    }
    let is_sym = axis_is_symmetric(grid.bc_x, order);
    if storage != MatrixStorage::General && !is_sym {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            "Symmetric storage requires a symmetric discretization (2nd-order or periodic 4th-order)",
        ));
    }
    let is_spd = is_sym && (alpha > 0.0 || (beta > 0.0 && axis_has_dirichlet(grid.bc_x)));

    let n = grid.nx;
    let dx = grid.dx();
    let mut triplets = Vec::with_capacity(n * 5);
    let mut rhs_bc = vec![0.0; n];
    let mut row_entries = Vec::with_capacity(6);

    for i in 0..n {
        if alpha != 0.0 {
            triplets.push((i, i, alpha));
        }
        let rb = neg_d2_axis_row(
            i,
            n,
            dx,
            beta,
            grid.layout,
            grid.bc_x,
            low_bc_override,
            high_bc_override,
            order,
            &mut row_entries,
        )?;
        rhs_bc[i] += rb;
        for &(col, val) in &row_entries {
            push_triplet_for_storage(&mut triplets, storage, i, col, val);
        }
    }

    let matrix = CscMatrix::from_triplets(n, n, storage, &triplets)?;
    Ok(AssembledFdmSystem {
        matrix,
        rhs_bc,
        is_symmetric: is_sym,
        is_spd,
    })
}

/// Assembles the 2D Helmholtz sparse matrix `A = alpha * I - beta * Delta` in CSC format.
///
/// Optional `dirichlet_fn(x, y)` evaluates spatially-varying Dirichlet boundary values on
/// any face configured with `BoundaryCondition::Dirichlet(_)`.
#[allow(clippy::too_many_arguments)]
pub fn assemble_helmholtz_2d<F>(
    grid: &StructuredGrid2D,
    alpha: f64,
    beta: f64,
    order: StencilOrder,
    dirichlet_fn: Option<&F>,
    storage: MatrixStorage,
) -> KernelResult<AssembledFdmSystem>
where
    F: Fn(f64, f64) -> f64 + ?Sized,
{
    if !alpha.is_finite() || !beta.is_finite() || alpha < 0.0 || beta < 0.0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Helmholtz coefficients must be finite and >= 0, got alpha={alpha}, beta={beta}"),
        ));
    }
    let is_sym = axis_is_symmetric(grid.bc_x, order) && axis_is_symmetric(grid.bc_y, order);
    if storage != MatrixStorage::General && !is_sym {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            "Symmetric storage requires a symmetric discretization (2nd-order or periodic 4th-order)",
        ));
    }
    let has_dirichlet = axis_has_dirichlet(grid.bc_x) || axis_has_dirichlet(grid.bc_y);
    let is_spd = is_sym && (alpha > 0.0 || (beta > 0.0 && has_dirichlet));

    let n = grid.len();
    let dx = grid.dx();
    let dy = grid.dy();
    let mut triplets = Vec::with_capacity(n * 9);
    let mut rhs_bc = vec![0.0; n];
    let mut row_entries = Vec::with_capacity(6);

    for j in 0..grid.ny {
        let yj = grid.y(j);
        let x_low = dirichlet_fn.map(|f| f(grid.x_min, yj));
        let x_high = dirichlet_fn.map(|f| f(grid.x_max, yj));
        for i in 0..grid.nx {
            let xi = grid.x(i);
            let y_low = dirichlet_fn.map(|f| f(xi, grid.y_min));
            let y_high = dirichlet_fn.map(|f| f(xi, grid.y_max));
            let row = grid.idx(i, j);

            if alpha != 0.0 {
                triplets.push((row, row, alpha));
            }

            let rbx = neg_d2_axis_row(
                i,
                grid.nx,
                dx,
                beta,
                grid.layout,
                grid.bc_x,
                x_low,
                x_high,
                order,
                &mut row_entries,
            )?;
            rhs_bc[row] += rbx;
            for &(ci, val) in &row_entries {
                let col = grid.idx(ci, j);
                push_triplet_for_storage(&mut triplets, storage, row, col, val);
            }

            let rby = neg_d2_axis_row(
                j,
                grid.ny,
                dy,
                beta,
                grid.layout,
                grid.bc_y,
                y_low,
                y_high,
                order,
                &mut row_entries,
            )?;
            rhs_bc[row] += rby;
            for &(cj, val) in &row_entries {
                let col = grid.idx(i, cj);
                push_triplet_for_storage(&mut triplets, storage, row, col, val);
            }
        }
    }

    let matrix = CscMatrix::from_triplets(n, n, storage, &triplets)?;
    Ok(AssembledFdmSystem {
        matrix,
        rhs_bc,
        is_symmetric: is_sym,
        is_spd,
    })
}

/// Assembles the 3D Helmholtz sparse matrix `A = alpha * I - beta * Delta` in CSC format.
#[allow(clippy::too_many_arguments)]
pub fn assemble_helmholtz_3d<F>(
    grid: &StructuredGrid3D,
    alpha: f64,
    beta: f64,
    order: StencilOrder,
    dirichlet_fn: Option<&F>,
    storage: MatrixStorage,
) -> KernelResult<AssembledFdmSystem>
where
    F: Fn(f64, f64, f64) -> f64 + ?Sized,
{
    if !alpha.is_finite() || !beta.is_finite() || alpha < 0.0 || beta < 0.0 {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            format!("Helmholtz coefficients must be finite and >= 0, got alpha={alpha}, beta={beta}"),
        ));
    }
    let is_sym = axis_is_symmetric(grid.bc_x, order)
        && axis_is_symmetric(grid.bc_y, order)
        && axis_is_symmetric(grid.bc_z, order);
    if storage != MatrixStorage::General && !is_sym {
        return Err(fdm_error(
            ErrorCode::INVALID_ARGUMENT,
            "Symmetric storage requires a symmetric discretization (2nd-order or periodic 4th-order)",
        ));
    }
    let has_dirichlet = axis_has_dirichlet(grid.bc_x)
        || axis_has_dirichlet(grid.bc_y)
        || axis_has_dirichlet(grid.bc_z);
    let is_spd = is_sym && (alpha > 0.0 || (beta > 0.0 && has_dirichlet));

    let n = grid.len();
    let dx = grid.dx();
    let dy = grid.dy();
    let dz = grid.dz();
    let mut triplets = Vec::with_capacity(n * 13);
    let mut rhs_bc = vec![0.0; n];
    let mut row_entries = Vec::with_capacity(6);

    for k in 0..grid.nz {
        let zk = grid.z(k);
        for j in 0..grid.ny {
            let yj = grid.y(j);
            let x_low = dirichlet_fn.map(|f| f(grid.x_min, yj, zk));
            let x_high = dirichlet_fn.map(|f| f(grid.x_max, yj, zk));
            for i in 0..grid.nx {
                let xi = grid.x(i);
                let y_low = dirichlet_fn.map(|f| f(xi, grid.y_min, zk));
                let y_high = dirichlet_fn.map(|f| f(xi, grid.y_max, zk));
                let z_low = dirichlet_fn.map(|f| f(xi, yj, grid.z_min));
                let z_high = dirichlet_fn.map(|f| f(xi, yj, grid.z_max));
                let row = grid.idx(i, j, k);

                if alpha != 0.0 {
                    triplets.push((row, row, alpha));
                }

                let rbx = neg_d2_axis_row(
                    i,
                    grid.nx,
                    dx,
                    beta,
                    grid.layout,
                    grid.bc_x,
                    x_low,
                    x_high,
                    order,
                    &mut row_entries,
                )?;
                rhs_bc[row] += rbx;
                for &(ci, val) in &row_entries {
                    push_triplet_for_storage(&mut triplets, storage, row, grid.idx(ci, j, k), val);
                }

                let rby = neg_d2_axis_row(
                    j,
                    grid.ny,
                    dy,
                    beta,
                    grid.layout,
                    grid.bc_y,
                    y_low,
                    y_high,
                    order,
                    &mut row_entries,
                )?;
                rhs_bc[row] += rby;
                for &(cj, val) in &row_entries {
                    push_triplet_for_storage(&mut triplets, storage, row, grid.idx(i, cj, k), val);
                }

                let rbz = neg_d2_axis_row(
                    k,
                    grid.nz,
                    dz,
                    beta,
                    grid.layout,
                    grid.bc_z,
                    z_low,
                    z_high,
                    order,
                    &mut row_entries,
                )?;
                rhs_bc[row] += rbz;
                for &(ck, val) in &row_entries {
                    push_triplet_for_storage(&mut triplets, storage, row, grid.idx(i, j, ck), val);
                }
            }
        }
    }

    let matrix = CscMatrix::from_triplets(n, n, storage, &triplets)?;
    Ok(AssembledFdmSystem {
        matrix,
        rhs_bc,
        is_symmetric: is_sym,
        is_spd,
    })
}

/// Convenience wrapper assembling the 1D negative Laplacian `-d^2/dx^2`.
pub fn assemble_laplacian_1d(
    grid: &StructuredGrid1D,
    order: StencilOrder,
    storage: MatrixStorage,
) -> KernelResult<AssembledFdmSystem> {
    assemble_helmholtz_1d(grid, 0.0, 1.0, order, None, None, storage)
}

/// Convenience wrapper assembling the 2D negative Laplacian `-Delta`.
pub fn assemble_laplacian_2d(
    grid: &StructuredGrid2D,
    order: StencilOrder,
    storage: MatrixStorage,
) -> KernelResult<AssembledFdmSystem> {
    let no_fn: Option<&fn(f64, f64) -> f64> = None;
    assemble_helmholtz_2d(grid, 0.0, 1.0, order, no_fn, storage)
}

/// Convenience wrapper assembling the 3D negative Laplacian `-Delta`.
pub fn assemble_laplacian_3d(
    grid: &StructuredGrid3D,
    order: StencilOrder,
    storage: MatrixStorage,
) -> KernelResult<AssembledFdmSystem> {
    let no_fn: Option<&fn(f64, f64, f64) -> f64> = None;
    assemble_helmholtz_3d(grid, 0.0, 1.0, order, no_fn, storage)
}

#[inline]
fn push_triplet_for_storage(
    triplets: &mut Vec<(usize, usize, f64)>,
    storage: MatrixStorage,
    row: usize,
    col: usize,
    val: f64,
) {
    match storage {
        MatrixStorage::General => triplets.push((row, col, val)),
        MatrixStorage::SymmetricLower => {
            if row >= col {
                triplets.push((row, col, val));
            }
        }
        MatrixStorage::SymmetricUpper => {
            if row <= col {
                triplets.push((row, col, val));
            }
        }
    }
}
