//! Pure-Rust Smoothed Aggregation Algebraic Multigrid (SA-AMG) V-cycle preconditioner
//! (`PRECOND_AMG_ID = "precond.amg"`).
//!
//! Zero external numerical dependencies — compiles and runs even under `--no-default-features`.
//!
//! ## Mathematical Algorithm
//! 1. **Strength of Connection**: off-diagonal entry `(i, j)` is strong iff
//!    `|a_ij| >= theta * sqrt(|a_ii * a_jj|)` (default `theta = 0.08`).
//! 2. **Greedy Uncoupled Aggregation** (Vanek-Mandel-Brezina 3-phase):
//!    - Phase 1: seed aggregates from unaggregated nodes whose entire strong neighborhood is free.
//!    - Phase 2: attach remaining unaggregated nodes to their strongest already-aggregated neighbor.
//!    - Phase 3: form aggregates from leftover unaggregated clusters / isolated DOFs.
//! 3. **Smoothed Prolongator**: build normalized piecewise-constant tentative prolongator `P_0`
//!    (`P_0^T P_0 = I`), estimate `rho(D^{-1} A)` via deterministic power iteration, and smooth
//!    `P = (I - omega D^{-1} A) P_0` with `omega = 4 / (3 * rho)`.
//! 4. **Galerkin Coarse Operator**: exact sparse triple product `A_c = P^T A P`, symmetrized to
//!    eliminate floating-point asymmetry, recursing until `n <= max_coarse_size` (default `64`).
//! 5. **Symmetric V-Cycle**: pre-smooth (forward Gauss-Seidel / SSOR / damped Jacobi), restrict
//!    `r_c = P^T r`, coarse solve (dense Cholesky with partial-pivoting LU fallback), prolongate
//!    `e += P e_c`, and adjoint post-smooth (backward Gauss-Seidel / SSOR / damped Jacobi),
//!    guaranteeing a strictly SPD preconditioner for PCG / MINRES.

use std::collections::{BTreeMap, BTreeSet};

use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::plugin::{
    CommSideEffect, PluginDescriptor, PluginLifecycle, PrecondCapability,
    RuntimeNumericalDiagnostic, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::algebra::{LinearOperator, Preconditioner};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use serde::{Deserialize, Serialize};

use crate::PRECOND_SLOT;

/// Canonical plugin identifier for the pure-Rust SA-AMG preconditioner.
pub const PRECOND_AMG_ID: &str = "precond.amg";

/// Maximum dimension allowed for matrix-free column probing inside `Preconditioner::setup`.
const MAX_AMG_PROBE_DIM: usize = 2048;

/// Maximum coarse dimension solved by dense Cholesky/LU if coarsening stalls early.
const MAX_DENSE_COARSE_DIM: usize = 512;

/// Smoother choice for the symmetric AMG V-cycle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum AmgSmoother {
    /// Forward Gauss-Seidel pre-smoothing paired with backward Gauss-Seidel post-smoothing.
    /// Unconditionally SPD for every SPD matrix `A`.
    SymmetricGaussSeidel,
    /// Damped Jacobi smoother (`x <- x + omega * D^{-1} (b - A x)`).
    DampedJacobi,
    /// Symmetric SOR (`forward SOR(omega)` pre + `backward SOR(omega)` post, `0 < omega < 2`).
    Ssor { omega: f64 },
}

impl Default for AmgSmoother {
    fn default() -> Self {
        Self::SymmetricGaussSeidel
    }
}

fn default_block_size() -> usize {
    1
}

/// Configuration for [`AmgPrecondPlugin`] (Smoothed Aggregation AMG).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmgConfig {
    /// Classical symmetric strength-of-connection threshold `theta` in
    /// `|a_ij| >= theta * sqrt(|a_ii * a_jj|)`. Default: `0.08`.
    pub strength_threshold: f64,
    /// Stop coarsening and solve directly once `n <= max_coarse_size`. Default: `64`.
    pub max_coarse_size: usize,
    /// Maximum number of multigrid hierarchy levels (including finest level 0). Default: `20`.
    pub max_levels: usize,
    /// Number of pre-smoothing sweeps (and equal number of adjoint post-smoothing sweeps).
    /// Default: `1`.
    pub smooth_sweeps: usize,
    /// Smoother variant used in the symmetric V-cycle. Default: `SymmetricGaussSeidel`.
    pub smoother: AmgSmoother,
    /// Explicit prolongator smoothing weight `omega` in `P = (I - omega D^{-1} A) P_0`.
    /// When `None`, computed automatically as `4.0 / (3.0 * rho(D^{-1} A))`.
    pub prolongator_damping: Option<f64>,
    /// Damping weight for `AmgSmoother::DampedJacobi`. Default: `2.0 / 3.0`.
    pub jacobi_weight: f64,
    /// Number of deterministic power iterations used to estimate `rho(D^{-1} A)`. Default: `20`.
    pub power_iter_steps: usize,
    /// DOFs per nodal block (`1` for scalar Poisson/thermal, `3` for 3D elasticity nodal blocks).
    /// When `block_size > 1` and `n % block_size == 0`, aggregation operates on nodal blocks while
    /// keeping displacement components decoupled in the tentative prolongator `P_0`. Default: `1`.
    #[serde(default = "default_block_size")]
    pub block_size: usize,
}

impl Default for AmgConfig {
    fn default() -> Self {
        Self {
            strength_threshold: 0.08,
            max_coarse_size: 64,
            max_levels: 20,
            smooth_sweeps: 1,
            smoother: AmgSmoother::SymmetricGaussSeidel,
            prolongator_damping: None,
            jacobi_weight: 2.0 / 3.0,
            power_iter_steps: 20,
            block_size: 1,
        }
    }
}

impl AmgConfig {
    pub fn validate(&self) -> KernelResult<()> {
        if !self.strength_threshold.is_finite() || !(0.0..=1.0).contains(&self.strength_threshold) {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "AmgConfig strength_threshold must be finite in [0, 1], got {}",
                    self.strength_threshold
                ),
            ));
        }
        if self.max_coarse_size == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "AmgConfig max_coarse_size must be >= 1",
            ));
        }
        if self.max_levels == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "AmgConfig max_levels must be >= 1",
            ));
        }
        if self.smooth_sweeps == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "AmgConfig smooth_sweeps must be >= 1",
            ));
        }
        if let AmgSmoother::Ssor { omega } = self.smoother {
            if !omega.is_finite() || omega <= 0.0 || omega >= 2.0 {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "AmgSmoother::Ssor omega must be finite in (0, 2), got {}",
                        omega
                    ),
                ));
            }
        }
        if let Some(w) = self.prolongator_damping {
            if !w.is_finite() || w < 0.0 {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "AmgConfig prolongator_damping must be finite and >= 0, got {}",
                        w
                    ),
                ));
            }
        }
        if !self.jacobi_weight.is_finite() || self.jacobi_weight <= 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "AmgConfig jacobi_weight must be finite and > 0, got {}",
                    self.jacobi_weight
                ),
            ));
        }
        if self.power_iter_steps == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "AmgConfig power_iter_steps must be >= 1",
            ));
        }
        if self.block_size == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "AmgConfig block_size must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Static plugin descriptor for `precond.amg` (pure-Rust SA-AMG, guaranteed SPD).
pub fn amg_precond_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        PRECOND_AMG_ID,
        PRECOND_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Pure-Rust Smoothed Aggregation Algebraic Multigrid (SA-AMG) symmetric V-cycle SPD preconditioner",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "strength_threshold": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.08 },
            "max_coarse_size": { "type": "integer", "minimum": 1, "default": 64 },
            "max_levels": { "type": "integer", "minimum": 1, "default": 20 },
            "smooth_sweeps": { "type": "integer", "minimum": 1, "default": 1 },
            "jacobi_weight": { "type": "number", "exclusiveMinimum": 0.0, "default": 0.6666666666666666 },
            "power_iter_steps": { "type": "integer", "minimum": 1, "default": 20 }
        },
        "additionalProperties": true
    });
    desc.provides = vec![PRECOND_SLOT.to_string(), PRECOND_AMG_ID.to_string()];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::new();
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc.precond_capability = Some(PrecondCapability {
        guaranteed_spd: true,
        supported_devices: vec![DeviceKind::Cpu],
        supported_storages: vec![
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ],
    });
    desc
}

// ============================================================================
// Internal sparse CSR representation and kernels (pure Rust)
// ============================================================================

#[derive(Debug, Clone)]
struct CsrMat {
    nrows: usize,
    ncols: usize,
    row_ptrs: Vec<usize>,
    col_indices: Vec<usize>,
    values: Vec<f64>,
    /// Diagonal entries for square matrices (`len == nrows`).
    diag: Vec<f64>,
}

impl CsrMat {
    fn nnz(&self) -> usize {
        self.values.len()
    }

    fn from_csc_expanded(matrix: &CscMatrix) -> KernelResult<Self> {
        if matrix.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!(
                    "{} supports CPU only, got {:?}",
                    PRECOND_AMG_ID,
                    matrix.device()
                ),
            ));
        }
        let n = matrix.nrows();
        if n != matrix.ncols() {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_SPARSE_MATRIX,
                format!(
                    "{} requires square matrix, got {}x{}",
                    PRECOND_AMG_ID,
                    n,
                    matrix.ncols()
                ),
            ));
        }
        if let Some((idx, &v)) = matrix
            .values()
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
        {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!(
                    "{}: non-finite matrix entry ({}) at index {}",
                    PRECOND_AMG_ID, v, idx
                ),
            ));
        }
        if n == 0 {
            return Ok(Self {
                nrows: 0,
                ncols: 0,
                row_ptrs: vec![0],
                col_indices: Vec::new(),
                values: Vec::new(),
                diag: Vec::new(),
            });
        }

        // Expand SymmetricLower / SymmetricUpper once to General, then convert to CSR.
        let expanded;
        let full = if matrix.storage() == MatrixStorage::General {
            matrix
        } else {
            expanded = matrix.expand_to_general()?;
            &expanded
        };

        let csr = full.to_csr()?;
        let mut diag = vec![0.0_f64; n];
        for i in 0..n {
            let start = csr.row_ptrs()[i];
            let end = csr.row_ptrs()[i + 1];
            let cols = &csr.col_indices()[start..end];
            if let Ok(off) = cols.binary_search(&i) {
                diag[i] = csr.values()[start + off];
            }
        }

        for (i, &d) in diag.iter().enumerate() {
            if !d.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("{}: non-finite diagonal at index {}", PRECOND_AMG_ID, i),
                ));
            }
            if d <= 0.0 {
                return Err(RuntimeNumericalDiagnostic::NotPositiveDefinite {
                    backend: PRECOND_AMG_ID.to_string(),
                    index: i,
                    value: d,
                    entity_context: BTreeMap::from([(
                        "reason".to_string(),
                        serde_json::Value::String(
                            "SA-AMG preconditioner requires strictly positive diagonal entries"
                                .to_string(),
                        ),
                    )]),
                }
                .into_diagnostic_error());
            }
        }

        Ok(Self {
            nrows: n,
            ncols: n,
            row_ptrs: csr.row_ptrs().to_vec(),
            col_indices: csr.col_indices().to_vec(),
            values: csr.values().to_vec(),
            diag,
        })
    }

    fn spmv(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(y.len(), self.nrows);
        for (i, yi) in y.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for idx in self.row_ptrs[i]..self.row_ptrs[i + 1] {
                acc += self.values[idx] * x[self.col_indices[idx]];
            }
            *yi = acc;
        }
    }

    fn spmv_add(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(y.len(), self.nrows);
        for (i, yi) in y.iter_mut().enumerate() {
            let mut acc = 0.0_f64;
            for idx in self.row_ptrs[i]..self.row_ptrs[i + 1] {
                acc += self.values[idx] * x[self.col_indices[idx]];
            }
            *yi += acc;
        }
    }

    fn transpose(&self) -> Self {
        let mut counts = vec![0usize; self.ncols];
        for &c in &self.col_indices {
            counts[c] += 1;
        }
        let mut row_ptrs = vec![0usize; self.ncols + 1];
        for c in 0..self.ncols {
            row_ptrs[c + 1] = row_ptrs[c] + counts[c];
        }
        let nnz = self.values.len();
        let mut col_indices = vec![0usize; nnz];
        let mut values = vec![0.0_f64; nnz];
        let mut cursor = row_ptrs[..self.ncols].to_vec();

        // Visiting rows i in ascending order guarantees sorted column indices in the transpose!
        for i in 0..self.nrows {
            for idx in self.row_ptrs[i]..self.row_ptrs[i + 1] {
                let c = self.col_indices[idx];
                let dst = cursor[c];
                col_indices[dst] = i;
                values[dst] = self.values[idx];
                cursor[c] += 1;
            }
        }

        let diag = if self.nrows == self.ncols {
            self.diag.clone()
        } else {
            Vec::new()
        };

        Self {
            nrows: self.ncols,
            ncols: self.nrows,
            row_ptrs,
            col_indices,
            values,
            diag,
        }
    }

    /// Sparse matrix-matrix product `C = A * B` using Gustavson's row-by-row sparse accumulator.
    fn spgemm(a: &Self, b: &Self) -> Self {
        debug_assert_eq!(a.ncols, b.nrows);
        let m = a.nrows;
        let n = b.ncols;

        let mut row_ptrs = Vec::with_capacity(m + 1);
        row_ptrs.push(0usize);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();

        let mut marker = vec![usize::MAX; n];
        let mut acc = vec![0.0_f64; n];
        let mut active_cols = Vec::<usize>::new();

        for i in 0..m {
            active_cols.clear();
            for a_idx in a.row_ptrs[i]..a.row_ptrs[i + 1] {
                let k = a.col_indices[a_idx];
                let a_ik = a.values[a_idx];
                if a_ik == 0.0 {
                    continue;
                }
                for b_idx in b.row_ptrs[k]..b.row_ptrs[k + 1] {
                    let j = b.col_indices[b_idx];
                    let prod = a_ik * b.values[b_idx];
                    if marker[j] != i {
                        marker[j] = i;
                        acc[j] = prod;
                        active_cols.push(j);
                    } else {
                        acc[j] += prod;
                    }
                }
            }
            active_cols.sort_unstable();
            for &j in &active_cols {
                let v = acc[j];
                if v != 0.0 {
                    col_indices.push(j);
                    values.push(v);
                }
            }
            row_ptrs.push(col_indices.len());
        }

        let mut diag = Vec::new();
        if m == n {
            diag.resize(m, 0.0);
            for i in 0..m {
                let start = row_ptrs[i];
                let end = row_ptrs[i + 1];
                if let Ok(off) = col_indices[start..end].binary_search(&i) {
                    diag[i] = values[start + off];
                }
            }
        }

        Self {
            nrows: m,
            ncols: n,
            row_ptrs,
            col_indices,
            values,
            diag,
        }
    }

    /// Computes exact symmetric part `0.5 * (self + self^T)` to remove tiny Galerkin roundoff.
    fn symmetrize(&self) -> Self {
        debug_assert_eq!(self.nrows, self.ncols);
        let n = self.nrows;
        let t = self.transpose();
        let mut row_ptrs = Vec::with_capacity(n + 1);
        row_ptrs.push(0usize);
        let mut col_indices = Vec::with_capacity(self.nnz());
        let mut values = Vec::with_capacity(self.nnz());
        let mut diag = vec![0.0_f64; n];

        for i in 0..n {
            let mut p1 = self.row_ptrs[i];
            let e1 = self.row_ptrs[i + 1];
            let mut p2 = t.row_ptrs[i];
            let e2 = t.row_ptrs[i + 1];

            while p1 < e1 || p2 < e2 {
                let (c, v) = if p2 >= e2 || (p1 < e1 && self.col_indices[p1] < t.col_indices[p2]) {
                    let c = self.col_indices[p1];
                    let v = 0.5 * self.values[p1];
                    p1 += 1;
                    (c, v)
                } else if p1 >= e1 || t.col_indices[p2] < self.col_indices[p1] {
                    let c = t.col_indices[p2];
                    let v = 0.5 * t.values[p2];
                    p2 += 1;
                    (c, v)
                } else {
                    let c = self.col_indices[p1];
                    let v = 0.5 * (self.values[p1] + t.values[p2]);
                    p1 += 1;
                    p2 += 1;
                    (c, v)
                };
                if v != 0.0 || c == i {
                    if c == i {
                        diag[i] = v;
                    }
                    col_indices.push(c);
                    values.push(v);
                }
            }
            row_ptrs.push(col_indices.len());
        }

        Self {
            nrows: n,
            ncols: n,
            row_ptrs,
            col_indices,
            values,
            diag,
        }
    }

    /// Estimates `rho(D^{-1} A)` via deterministic power iteration with Gershgorin cap.
    fn estimate_spectral_radius_dinv_a(&self, steps: usize) -> f64 {
        let n = self.nrows;
        if n == 0 {
            return 1.0;
        }
        // Compute Gershgorin upper bound on D^{-1} A.
        let mut gersh_max = 0.0_f64;
        for i in 0..n {
            let d = self.diag[i].abs();
            if d > 0.0 {
                let row_abs_sum: f64 = (self.row_ptrs[i]..self.row_ptrs[i + 1])
                    .map(|idx| self.values[idx].abs())
                    .sum();
                let bound = row_abs_sum / d;
                if bound > gersh_max {
                    gersh_max = bound;
                }
            }
        }
        if gersh_max <= 0.0 || !gersh_max.is_finite() {
            return 1.0;
        }

        // Deterministic pseudo-random zero-mean initial vector to excite top high-frequency modes.
        let mut v = vec![0.0_f64; n];
        for (i, vi) in v.iter_mut().enumerate() {
            let h = ((i as u64).wrapping_mul(2654435761) ^ 0x9E37_79B9) % 2001;
            *vi = (h as f64 / 1000.0) - 1.0;
            if *vi == 0.0 {
                *vi = 0.37;
            }
        }
        let norm0 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm0 > 0.0 {
            for x in &mut v {
                *x /= norm0;
            }
        }

        let mut w = vec![0.0_f64; n];
        let mut rho = gersh_max;
        for _ in 0..steps {
            // w = D^{-1} A v
            for i in 0..n {
                let mut acc = 0.0_f64;
                for idx in self.row_ptrs[i]..self.row_ptrs[i + 1] {
                    acc += self.values[idx] * v[self.col_indices[idx]];
                }
                w[i] = if self.diag[i] != 0.0 {
                    acc / self.diag[i]
                } else {
                    0.0
                };
            }
            let w_norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if w_norm <= 1e-30 || !w_norm.is_finite() {
                break;
            }
            // Rayleigh quotient v^T (D^{-1} A v) / (v^T v) (v is unit norm).
            let rq: f64 = v.iter().zip(w.iter()).map(|(a, b)| a * b).sum::<f64>().abs();
            rho = rq.max(w_norm * 0.5);
            for i in 0..n {
                v[i] = w[i] / w_norm;
            }
        }

        // Slight safety margin (1.05x) capped by exact Gershgorin bound so damped Jacobi
        // smoothing of prolongator never overshoots spectral radius.
        (rho * 1.05).min(gersh_max).max(1e-12)
    }

    /// Forward SOR / Gauss-Seidel sweep (`omega = 1.0` => forward Gauss-Seidel).
    fn smooth_forward_sor(&self, b: &[f64], x: &mut [f64], omega: f64) {
        let n = self.nrows;
        for i in 0..n {
            let d = self.diag[i];
            if d == 0.0 {
                continue;
            }
            let mut sum = 0.0_f64;
            for idx in self.row_ptrs[i]..self.row_ptrs[i + 1] {
                let j = self.col_indices[idx];
                if j != i {
                    sum += self.values[idx] * x[j];
                }
            }
            let gs = (b[i] - sum) / d;
            x[i] += omega * (gs - x[i]);
        }
    }

    /// Backward SOR / Gauss-Seidel sweep (`omega = 1.0` => exact adjoint of forward GS).
    fn smooth_backward_sor(&self, b: &[f64], x: &mut [f64], omega: f64) {
        let n = self.nrows;
        for i in (0..n).rev() {
            let d = self.diag[i];
            if d == 0.0 {
                continue;
            }
            let mut sum = 0.0_f64;
            for idx in self.row_ptrs[i]..self.row_ptrs[i + 1] {
                let j = self.col_indices[idx];
                if j != i {
                    sum += self.values[idx] * x[j];
                }
            }
            let gs = (b[i] - sum) / d;
            x[i] += omega * (gs - x[i]);
        }
    }

    /// Damped Jacobi sweep: `x <- x + omega * D^{-1} (b - A x)`.
    fn smooth_damped_jacobi(&self, b: &[f64], x: &mut [f64], omega: f64, scratch: &mut [f64]) {
        self.spmv(x, scratch);
        for i in 0..self.nrows {
            let d = self.diag[i];
            if d != 0.0 {
                x[i] += omega * (b[i] - scratch[i]) / d;
            }
        }
    }
}

/// Strength-of-connection graph: `|a_ij| >= theta * sqrt(|a_ii * a_jj|)`.
fn build_strength_graph(a: &CsrMat, theta: f64) -> Vec<Vec<(usize, f64)>> {
    let n = a.nrows;
    let mut strong = vec![Vec::<(usize, f64)>::new(); n];
    for i in 0..n {
        let di = a.diag[i].abs();
        if di == 0.0 {
            continue;
        }
        for idx in a.row_ptrs[i]..a.row_ptrs[i + 1] {
            let j = a.col_indices[idx];
            if j == i {
                continue;
            }
            let dj = a.diag[j].abs();
            let aij = a.values[idx].abs();
            if dj > 0.0 && aij >= theta * (di * dj).sqrt() {
                strong[i].push((j, aij));
            }
        }
    }
    strong
}

/// Vanek-Mandel-Brezina 3-phase greedy uncoupled aggregation on a generic strength graph.
fn greedy_aggregate_graph(
    n: usize,
    strong: &[Vec<(usize, f64)>],
    is_dirichlet: &[bool],
    weak_fallback: impl Fn(usize, &[Option<usize>]) -> Option<usize>,
) -> (Vec<Option<usize>>, usize) {
    let mut agg_of: Vec<Option<usize>> = vec![None; n];
    let mut agg_sizes: Vec<usize> = Vec::new();

    // Phase 1: Seed aggregates when node i and ALL its strong neighbors are unaggregated.
    for i in 0..n {
        if is_dirichlet[i] || agg_of[i].is_some() || strong[i].is_empty() {
            continue;
        }
        let all_free = strong[i]
            .iter()
            .all(|&(j, _)| !is_dirichlet[j] && agg_of[j].is_none());
        if all_free {
            let agg_id = agg_sizes.len();
            agg_of[i] = Some(agg_id);
            let mut sz = 1usize;
            for &(j, _) in &strong[i] {
                if agg_of[j].is_none() {
                    agg_of[j] = Some(agg_id);
                    sz += 1;
                }
            }
            agg_sizes.push(sz);
        }
    }

    // Snapshot Phase-1 assignments so Phase 2 attaches only to Phase-1 core aggregates
    // (avoiding long 1D chain growth).
    let phase1_agg = agg_of.clone();

    // Phase 2: Attach remaining unaggregated nodes to strongest Phase-1 neighbor aggregate
    // (tie-breaking by smallest aggregate size, then lowest aggregate id for determinism).
    for i in 0..n {
        if is_dirichlet[i] || agg_of[i].is_some() {
            continue;
        }
        let mut best: Option<(usize, f64, usize)> = None; // (agg_id, strength, size)
        for &(j, strength) in &strong[i] {
            if let Some(aid) = phase1_agg[j] {
                let sz = agg_sizes[aid];
                let replace = match best {
                    None => true,
                    Some((b_id, b_str, b_sz)) => {
                        strength > b_str * (1.0 + 1e-12)
                            || ((strength - b_str).abs() <= b_str * 1e-12
                                && (sz < b_sz || (sz == b_sz && aid < b_id)))
                    }
                };
                if replace {
                    best = Some((aid, strength, sz));
                }
            }
        }
        if let Some((aid, _, _)) = best {
            agg_of[i] = Some(aid);
            agg_sizes[aid] += 1;
        }
    }

    // Phase 3: Group leftover unaggregated nodes with their unaggregated strong neighbors,
    // or attach to any existing neighbor aggregate, or create a singleton aggregate.
    for i in 0..n {
        if is_dirichlet[i] || agg_of[i].is_some() {
            continue;
        }
        let free_neighbors: Vec<usize> = strong[i]
            .iter()
            .filter_map(|&(j, _)| {
                if !is_dirichlet[j] && agg_of[j].is_none() {
                    Some(j)
                } else {
                    None
                }
            })
            .collect();

        if !free_neighbors.is_empty() {
            let agg_id = agg_sizes.len();
            agg_of[i] = Some(agg_id);
            let mut sz = 1usize;
            for j in free_neighbors {
                if agg_of[j].is_none() {
                    agg_of[j] = Some(agg_id);
                    sz += 1;
                }
            }
            agg_sizes.push(sz);
        } else {
            let mut attached = None;
            for &(j, _) in &strong[i] {
                if let Some(aid) = agg_of[j] {
                    attached = Some(aid);
                    break;
                }
            }
            if attached.is_none() {
                attached = weak_fallback(i, &agg_of);
            }
            if let Some(aid) = attached {
                agg_of[i] = Some(aid);
                agg_sizes[aid] += 1;
            } else {
                let agg_id = agg_sizes.len();
                agg_of[i] = Some(agg_id);
                agg_sizes.push(1);
            }
        }
    }

    (agg_of, agg_sizes.len())
}

/// Scalar or nodal-block greedy uncoupled aggregation.
///
/// For `block_size == 1` (or when `n % block_size != 0`), performs standard scalar SA-AMG
/// aggregation. For `block_size > 1` with `n % block_size == 0` (e.g., `block_size = 3` for
/// 3D linear elasticity), aggregates nodes using Frobenius block strength `||A_IJ||_F` and
/// emits `block_size` decoupled coarse DOFs per nodal aggregate to preserve rigid-body translations.
fn greedy_uncoupled_aggregation(
    a: &CsrMat,
    theta: f64,
    block_size: usize,
) -> (Vec<Option<usize>>, usize) {
    let n = a.nrows;
    if block_size <= 1 || !n.is_multiple_of(block_size) {
        let strong = build_strength_graph(a, theta);
        let mut is_dirichlet = vec![false; n];
        for i in 0..n {
            let mut has_off_diag = false;
            for idx in a.row_ptrs[i]..a.row_ptrs[i + 1] {
                if a.col_indices[idx] != i && a.values[idx] != 0.0 {
                    has_off_diag = true;
                    break;
                }
            }
            is_dirichlet[i] = !has_off_diag;
        }
        return greedy_aggregate_graph(n, &strong, &is_dirichlet, |i, agg_of| {
            let mut best_w = 0.0_f64;
            let mut attached = None;
            for idx in a.row_ptrs[i]..a.row_ptrs[i + 1] {
                let j = a.col_indices[idx];
                if j != i {
                    if let Some(aid) = agg_of[j] {
                        let w = a.values[idx].abs();
                        if w > best_w {
                            best_w = w;
                            attached = Some(aid);
                        }
                    }
                }
            }
            attached
        });
    }

    // Nodal block aggregation (b DOFs per node).
    let b = block_size;
    let num_nodes = n / b;
    let mut diag_frob = vec![0.0_f64; num_nodes];
    let mut node_blocks: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); num_nodes];

    for i in 0..n {
        let ni = i / b;
        for idx in a.row_ptrs[i]..a.row_ptrs[i + 1] {
            let j = a.col_indices[idx];
            let nj = j / b;
            let v2 = a.values[idx] * a.values[idx];
            if ni == nj {
                diag_frob[ni] += v2;
            } else if v2 > 0.0 {
                *node_blocks[ni].entry(nj).or_insert(0.0) += v2;
            }
        }
    }
    for d in &mut diag_frob {
        *d = d.sqrt();
    }

    let mut strong = vec![Vec::<(usize, f64)>::new(); num_nodes];
    let mut is_dirichlet = vec![false; num_nodes];
    for ni in 0..num_nodes {
        is_dirichlet[ni] = node_blocks[ni].is_empty();
        let di = diag_frob[ni];
        if di == 0.0 {
            continue;
        }
        for (&nj, &sum_sq) in &node_blocks[ni] {
            let dj = diag_frob[nj];
            let norm_ij = sum_sq.sqrt();
            if dj > 0.0 && norm_ij >= theta * (di * dj).sqrt() {
                strong[ni].push((nj, norm_ij));
            }
        }
    }

    let (node_agg, n_node_agg) =
        greedy_aggregate_graph(num_nodes, &strong, &is_dirichlet, |ni, agg_of| {
            let mut best_w = 0.0_f64;
            let mut attached = None;
            for (&nj, &sum_sq) in &node_blocks[ni] {
                if let Some(aid) = agg_of[nj] {
                    if sum_sq > best_w {
                        best_w = sum_sq;
                        attached = Some(aid);
                    }
                }
            }
            attached
        });

    let mut dof_agg = Vec::with_capacity(n);
    for i in 0..n {
        let ni = i / b;
        let comp = i % b;
        dof_agg.push(node_agg[ni].map(|k| k * b + comp));
    }
    (dof_agg, n_node_agg * b)
}

/// Builds smoothed prolongator `P = (I - omega D^{-1} A) P_0` where `P_0` is piecewise-constant
/// and column-orthonormal (`P_0^T P_0 = I`).
fn build_smoothed_prolongator(
    a: &CsrMat,
    agg_of: &[Option<usize>],
    n_coarse: usize,
    omega: f64,
) -> CsrMat {
    let n = a.nrows;
    let mut agg_counts = vec![0usize; n_coarse];
    for &opt in agg_of {
        if let Some(k) = opt {
            agg_counts[k] += 1;
        }
    }
    let inv_sqrt: Vec<f64> = agg_counts
        .iter()
        .map(|&c| if c > 0 { 1.0 / (c as f64).sqrt() } else { 0.0 })
        .collect();

    let mut row_ptrs = Vec::with_capacity(n + 1);
    row_ptrs.push(0usize);
    let mut col_indices = Vec::new();
    let mut values = Vec::new();

    let mut marker = vec![usize::MAX; n_coarse];
    let mut acc = vec![0.0_f64; n_coarse];
    let mut active = Vec::<usize>::new();

    for i in 0..n {
        active.clear();
        // Term 1: P_0[i, k_i]
        if let Some(ki) = agg_of[i] {
            marker[ki] = i;
            acc[ki] = inv_sqrt[ki];
            active.push(ki);
        }
        // Term 2: -omega * D^{-1}[i,i] * sum_j A[i,j] * P_0[j, k_j]
        let di = a.diag[i];
        if omega != 0.0 && di != 0.0 {
            let scale = -omega / di;
            for idx in a.row_ptrs[i]..a.row_ptrs[i + 1] {
                let j = a.col_indices[idx];
                if let Some(kj) = agg_of[j] {
                    let contrib = scale * a.values[idx] * inv_sqrt[kj];
                    if marker[kj] != i {
                        marker[kj] = i;
                        acc[kj] = contrib;
                        active.push(kj);
                    } else {
                        acc[kj] += contrib;
                    }
                }
            }
        }
        active.sort_unstable();
        for &k in &active {
            let v = acc[k];
            if v.abs() > 0.0 {
                col_indices.push(k);
                values.push(v);
            }
        }
        row_ptrs.push(col_indices.len());
    }

    CsrMat {
        nrows: n,
        ncols: n_coarse,
        row_ptrs,
        col_indices,
        values,
        diag: Vec::new(),
    }
}

// ============================================================================
// Pure-Rust dense coarse-level direct solver (Cholesky LL^T + LU fallback)
// ============================================================================

#[derive(Debug, Clone)]
enum CoarseSolver {
    Empty,
    /// Dense lower-triangular Cholesky factor `L` (`A_c = L L^T`), row-major `n x n`.
    Cholesky { n: usize, l: Vec<f64> },
    /// Dense LU with partial pivoting fallback (`P A_c = L U`), row-major `n x n`.
    Lu {
        n: usize,
        lu: Vec<f64>,
        piv: Vec<usize>,
    },
    /// Symmetric SSOR fallback if coarsening ever stalled above `MAX_DENSE_COARSE_DIM`.
    IterativeSsor { a: CsrMat, sweeps: usize },
}

impl CoarseSolver {
    fn build(a: &CsrMat) -> KernelResult<Self> {
        let n = a.nrows;
        if n == 0 {
            return Ok(Self::Empty);
        }
        if n > MAX_DENSE_COARSE_DIM {
            return Ok(Self::IterativeSsor {
                a: a.clone(),
                sweeps: 20,
            });
        }

        let mut dense = vec![0.0_f64; n * n];
        for i in 0..n {
            for idx in a.row_ptrs[i]..a.row_ptrs[i + 1] {
                dense[i * n + a.col_indices[idx]] = a.values[idx];
            }
        }

        // Try dense Cholesky LL^T first (guarantees exact symmetry for SPD coarse operator).
        if let Some(l) = dense_cholesky(&dense, n) {
            return Ok(Self::Cholesky { n, l });
        }

        // Fallback to partial-pivoting LU for near-semidefinite / general coarse blocks.
        if let Some((lu, piv)) = dense_lu(&dense, n) {
            return Ok(Self::Lu { n, lu, piv });
        }

        // Last resort: diagonal regularization + Cholesky so V-cycle remains well-defined & SPD.
        let mut reg = dense;
        let mut max_diag = 0.0_f64;
        for i in 0..n {
            max_diag = max_diag.max(reg[i * n + i].abs());
        }
        let shift = (max_diag * 1e-12).max(1e-14);
        for i in 0..n {
            reg[i * n + i] += shift;
        }
        if let Some(l) = dense_cholesky(&reg, n) {
            return Ok(Self::Cholesky { n, l });
        }

        Ok(Self::IterativeSsor {
            a: a.clone(),
            sweeps: 20,
        })
    }

    fn solve(&self, rhs: &[f64], out: &mut [f64]) {
        match self {
            Self::Empty => {}
            Self::Cholesky { n, l } => {
                let n = *n;
                // Forward substitution: L y = rhs
                for i in 0..n {
                    let mut sum = rhs[i];
                    let row = i * n;
                    for j in 0..i {
                        sum -= l[row + j] * out[j];
                    }
                    out[i] = sum / l[row + i];
                }
                // Backward substitution: L^T x = y
                for i in (0..n).rev() {
                    let mut sum = out[i];
                    for j in (i + 1)..n {
                        sum -= l[j * n + i] * out[j];
                    }
                    out[i] = sum / l[i * n + i];
                }
            }
            Self::Lu { n, lu, piv } => {
                let n = *n;
                for i in 0..n {
                    out[i] = rhs[piv[i]];
                }
                for i in 0..n {
                    let mut sum = out[i];
                    let row = i * n;
                    for j in 0..i {
                        sum -= lu[row + j] * out[j];
                    }
                    out[i] = sum;
                }
                for i in (0..n).rev() {
                    let mut sum = out[i];
                    let row = i * n;
                    for j in (i + 1)..n {
                        sum -= lu[row + j] * out[j];
                    }
                    out[i] = sum / lu[row + i];
                }
            }
            Self::IterativeSsor { a, sweeps } => {
                out.fill(0.0);
                for _ in 0..*sweeps {
                    a.smooth_forward_sor(rhs, out, 1.0);
                    a.smooth_backward_sor(rhs, out, 1.0);
                }
            }
        }
    }
}

fn dense_cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return None;
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

fn dense_lu(a: &[f64], n: usize) -> Option<(Vec<f64>, Vec<usize>)> {
    let mut lu = a.to_vec();
    let mut piv: Vec<usize> = (0..n).collect();
    for k in 0..n {
        let mut best_row = k;
        let mut best_val = lu[k * n + k].abs();
        for r in (k + 1)..n {
            let v = lu[r * n + k].abs();
            if v > best_val {
                best_val = v;
                best_row = r;
            }
        }
        if !best_val.is_finite() || best_val <= 1e-30 {
            return None;
        }
        if best_row != k {
            piv.swap(k, best_row);
            for j in 0..n {
                lu.swap(k * n + j, best_row * n + j);
            }
        }
        let pivot = lu[k * n + k];
        for i in (k + 1)..n {
            let factor = lu[i * n + k] / pivot;
            lu[i * n + k] = factor;
            for j in (k + 1)..n {
                lu[i * n + j] -= factor * lu[k * n + j];
            }
        }
    }
    Some((lu, piv))
}

// ============================================================================
// Multigrid hierarchy & AmgPrecondPlugin
// ============================================================================

#[derive(Debug, Clone)]
struct AmgLevel {
    a: CsrMat,
    /// Prolongator `P` (`n_fine x n_coarse`), present on all levels except coarsest.
    p: Option<CsrMat>,
    /// Restrictor `R = P^T` (`n_coarse x n_fine`), present on all levels except coarsest.
    r: Option<CsrMat>,
    /// Effective damped Jacobi weight on this level (`jacobi_weight` scaled by `1/rho` if needed).
    jacobi_omega: f64,
}

#[derive(Debug, Clone)]
struct AmgHierarchy {
    levels: Vec<AmgLevel>,
    coarse_solver: CoarseSolver,
}

/// Pure-Rust Smoothed Aggregation Algebraic Multigrid (SA-AMG) V-cycle preconditioner.
///
/// Implements [`kits::algebra::Preconditioner`] with `is_spd() == true` (symmetric V-cycle),
/// suitable as a drop-in preconditioner for `solver.pcg`, `solver.minres`, `solver.gmres`,
/// and `distributed_pcg`.
#[derive(Debug, Clone)]
pub struct AmgPrecondPlugin {
    config: AmgConfig,
    hierarchy: Option<AmgHierarchy>,
    dim: usize,
}

impl Default for AmgPrecondPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl AmgPrecondPlugin {
    /// Creates an uninitialized SA-AMG preconditioner with default [`AmgConfig`].
    pub fn new() -> Self {
        Self {
            config: AmgConfig::default(),
            hierarchy: None,
            dim: 0,
        }
    }

    /// Creates an uninitialized SA-AMG preconditioner with custom [`AmgConfig`].
    pub fn with_config(config: AmgConfig) -> KernelResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            hierarchy: None,
            dim: 0,
        })
    }

    /// Zero-probe O(nnz) constructor directly from a `CscMatrix`.
    pub fn try_from_csc(matrix: &CscMatrix, config: AmgConfig) -> KernelResult<Self> {
        let mut pc = Self::with_config(config)?;
        pc.setup_from_csc(matrix)?;
        Ok(pc)
    }

    /// Zero-probe O(nnz) setup directly from a `CscMatrix`
    /// (`SymmetricLower`, `SymmetricUpper`, or `General`).
    pub fn setup_from_csc(&mut self, matrix: &CscMatrix) -> KernelResult<()> {
        self.config.validate()?;
        let a0 = CsrMat::from_csc_expanded(matrix)?;
        let n0 = a0.nrows;
        self.dim = n0;

        if n0 == 0 {
            self.hierarchy = Some(AmgHierarchy {
                levels: Vec::new(),
                coarse_solver: CoarseSolver::Empty,
            });
            return Ok(());
        }

        let mut levels = Vec::new();
        let mut current = a0;

        loop {
            let n = current.nrows;
            let rho = current.estimate_spectral_radius_dinv_a(self.config.power_iter_steps);
            let jacobi_omega = (self.config.jacobi_weight / (rho * 0.5).max(1.0)).min(1.8 / rho);

            let at_bottom =
                n <= self.config.max_coarse_size || levels.len() + 1 >= self.config.max_levels;
            if at_bottom {
                let coarse_solver = CoarseSolver::build(&current)?;
                levels.push(AmgLevel {
                    a: current,
                    p: None,
                    r: None,
                    jacobi_omega,
                });
                self.hierarchy = Some(AmgHierarchy {
                    levels,
                    coarse_solver,
                });
                return Ok(());
            }

            let (agg_of, n_coarse) = greedy_uncoupled_aggregation(
                &current,
                self.config.strength_threshold,
                self.config.block_size,
            );

            // Guard against coarsening stall (e.g., nearly diagonal matrix).
            if n_coarse == 0 || n_coarse >= n || (n > 8 && n_coarse * 10 >= n * 9) {
                let coarse_solver = CoarseSolver::build(&current)?;
                levels.push(AmgLevel {
                    a: current,
                    p: None,
                    r: None,
                    jacobi_omega,
                });
                self.hierarchy = Some(AmgHierarchy {
                    levels,
                    coarse_solver,
                });
                return Ok(());
            }

            let omega = self
                .config
                .prolongator_damping
                .unwrap_or_else(|| 4.0 / (3.0 * rho));

            let p = build_smoothed_prolongator(&current, &agg_of, n_coarse, omega);
            let r = p.transpose();
            let ap = CsrMat::spgemm(&current, &p);
            let ac = CsrMat::spgemm(&r, &ap).symmetrize();

            // Verify coarse operator retains strictly positive diagonals; otherwise stop here.
            if ac.diag.iter().any(|&d| !d.is_finite() || d <= 0.0) {
                let coarse_solver = CoarseSolver::build(&current)?;
                levels.push(AmgLevel {
                    a: current,
                    p: None,
                    r: None,
                    jacobi_omega,
                });
                self.hierarchy = Some(AmgHierarchy {
                    levels,
                    coarse_solver,
                });
                return Ok(());
            }

            levels.push(AmgLevel {
                a: current,
                p: Some(p),
                r: Some(r),
                jacobi_omega,
            });
            current = ac;
        }
    }

    pub fn config(&self) -> &AmgConfig {
        &self.config
    }

    pub fn dim(&self) -> Option<usize> {
        self.hierarchy.as_ref().map(|_| self.dim)
    }

    pub fn num_levels(&self) -> usize {
        self.hierarchy.as_ref().map_or(0, |h| h.levels.len())
    }

    pub fn level_dims(&self) -> Vec<usize> {
        self.hierarchy
            .as_ref()
            .map_or_else(Vec::new, |h| h.levels.iter().map(|l| l.a.nrows).collect())
    }

    /// Operator complexity: `sum_l nnz(A_l) / nnz(A_0)`.
    pub fn operator_complexity(&self) -> f64 {
        let Some(h) = &self.hierarchy else {
            return 0.0;
        };
        if h.levels.is_empty() || h.levels[0].a.nnz() == 0 {
            return 0.0;
        }
        let total: usize = h.levels.iter().map(|l| l.a.nnz()).sum();
        total as f64 / h.levels[0].a.nnz() as f64
    }

    /// Grid complexity: `sum_l n_l / n_0`.
    pub fn grid_complexity(&self) -> f64 {
        let Some(h) = &self.hierarchy else {
            return 0.0;
        };
        if h.levels.is_empty() || h.levels[0].a.nrows == 0 {
            return 0.0;
        }
        let total: usize = h.levels.iter().map(|l| l.a.nrows).sum();
        total as f64 / h.levels[0].a.nrows as f64
    }

    fn v_cycle(&self, hierarchy: &AmgHierarchy, level_idx: usize, rhs: &[f64], x: &mut [f64]) {
        let level = &hierarchy.levels[level_idx];
        let n = level.a.nrows;

        // Base case: coarsest level direct solve.
        let (Some(p), Some(r_op)) = (&level.p, &level.r) else {
            hierarchy.coarse_solver.solve(rhs, x);
            return;
        };

        x.fill(0.0);

        // 1. Pre-smoothing (forward sweep).
        let mut scratch = vec![0.0_f64; n];
        for _ in 0..self.config.smooth_sweeps {
            match self.config.smoother {
                AmgSmoother::SymmetricGaussSeidel => level.a.smooth_forward_sor(rhs, x, 1.0),
                AmgSmoother::Ssor { omega } => level.a.smooth_forward_sor(rhs, x, omega),
                AmgSmoother::DampedJacobi => {
                    level
                        .a
                        .smooth_damped_jacobi(rhs, x, level.jacobi_omega, &mut scratch)
                }
            }
        }

        // 2. Compute residual: res = rhs - A * x.
        level.a.spmv(x, &mut scratch);
        for i in 0..n {
            scratch[i] = rhs[i] - scratch[i];
        }

        // 3. Restrict: r_c = P^T * res.
        let n_coarse = r_op.nrows;
        let mut r_c = vec![0.0_f64; n_coarse];
        r_op.spmv(&scratch, &mut r_c);

        // 4. Coarse-grid correction: recurse.
        let mut e_c = vec![0.0_f64; n_coarse];
        self.v_cycle(hierarchy, level_idx + 1, &r_c, &mut e_c);

        // 5. Prolongate: x += P * e_c.
        p.spmv_add(&e_c, x);

        // 6. Post-smoothing (exact adjoint sweep for strict V-cycle symmetry).
        for _ in 0..self.config.smooth_sweeps {
            match self.config.smoother {
                AmgSmoother::SymmetricGaussSeidel => level.a.smooth_backward_sor(rhs, x, 1.0),
                AmgSmoother::Ssor { omega } => level.a.smooth_backward_sor(rhs, x, omega),
                AmgSmoother::DampedJacobi => {
                    level
                        .a
                        .smooth_damped_jacobi(rhs, x, level.jacobi_omega, &mut scratch)
                }
            }
        }
    }
}

fn probe_linear_op_to_csc(op: &dyn LinearOperator) -> KernelResult<CscMatrix> {
    if op.device() != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!("{} supports CPU only, got {:?}", PRECOND_AMG_ID, op.device()),
        ));
    }
    let n = op.nrows();
    if n != op.ncols() {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_SPARSE_MATRIX,
            format!(
                "{} requires square operator, got {}x{}",
                PRECOND_AMG_ID,
                n,
                op.ncols()
            ),
        ));
    }
    if n > MAX_AMG_PROBE_DIM {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "{} matrix-free probe limit ({}) exceeded for dim {}; call setup_from_csc(&CscMatrix) directly",
                PRECOND_AMG_ID, MAX_AMG_PROBE_DIM, n
            ),
        ));
    }

    let mut col_ptrs = Vec::with_capacity(n + 1);
    col_ptrs.push(0usize);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    let mut e_j = vec![0.0_f64; n];
    let mut col = vec![0.0_f64; n];

    for j in 0..n {
        e_j[j] = 1.0;
        op.apply(&e_j, &mut col)?;
        e_j[j] = 0.0;
        for (r, &v) in col.iter().enumerate() {
            if !v.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("{}: non-finite operator entry at ({}, {})", PRECOND_AMG_ID, r, j),
                ));
            }
            if v != 0.0 {
                row_indices.push(r);
                values.push(v);
            }
        }
        col_ptrs.push(row_indices.len());
    }

    CscMatrix::try_new(
        n,
        n,
        MatrixStorage::General,
        DeviceKind::Cpu,
        col_ptrs,
        row_indices,
        values,
    )
}

impl Preconditioner for AmgPrecondPlugin {
    fn descriptor(&self) -> PluginDescriptor {
        amg_precond_descriptor()
    }

    fn is_spd(&self) -> bool {
        true
    }

    fn setup(&mut self, op: &dyn LinearOperator) -> KernelResult<()> {
        let csc = probe_linear_op_to_csc(op)?;
        self.setup_from_csc(&csc)
    }

    fn apply(&self, r: &[f64], z: &mut [f64]) -> KernelResult<()> {
        let hierarchy = self.hierarchy.as_ref().ok_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "precond.amg must be set up before apply",
            )
        })?;
        let n = self.dim;
        if r.len() != n || z.len() != n {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "precond.amg apply dimension mismatch: dim {}, r {}, z {}",
                    n,
                    r.len(),
                    z.len()
                ),
            ));
        }
        if r.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite input vector in precond.amg::apply",
            ));
        }
        if n == 0 {
            return Ok(());
        }
        self.v_cycle(hierarchy, 0, r, z);
        if z.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite output vector produced by precond.amg::apply",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poisson_2d_csc(nx: usize, ny: usize, storage: MatrixStorage) -> CscMatrix {
        let n = nx * ny;
        let mut triplets = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let id = iy * nx + ix;
                triplets.push((id, id, 4.0));
                if ix + 1 < nx {
                    let nb = iy * nx + (ix + 1);
                    match storage {
                        MatrixStorage::General => {
                            triplets.push((id, nb, -1.0));
                            triplets.push((nb, id, -1.0));
                        }
                        MatrixStorage::SymmetricLower => triplets.push((nb, id, -1.0)),
                        MatrixStorage::SymmetricUpper => triplets.push((id, nb, -1.0)),
                    }
                }
                if iy + 1 < ny {
                    let nb = (iy + 1) * nx + ix;
                    match storage {
                        MatrixStorage::General => {
                            triplets.push((id, nb, -1.0));
                            triplets.push((nb, id, -1.0));
                        }
                        MatrixStorage::SymmetricLower => triplets.push((nb, id, -1.0)),
                        MatrixStorage::SymmetricUpper => triplets.push((id, nb, -1.0)),
                    }
                }
            }
        }
        CscMatrix::from_triplets(n, n, storage, &triplets).unwrap()
    }

    /// Minimal pure-Rust PCG used only inside unit tests so tests work under `--no-default-features`.
    fn unit_pcg(
        a: &CscMatrix,
        pc: &dyn Preconditioner,
        b: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> (Vec<f64>, usize, f64) {
        let n = a.nrows();
        let mut x = vec![0.0_f64; n];
        let mut r = b.to_vec();
        let mut z = vec![0.0_f64; n];
        let mut p = vec![0.0_f64; n];
        let mut ap = vec![0.0_f64; n];

        let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
        if b_norm == 0.0 {
            return (x, 0, 0.0);
        }

        pc.apply(&r, &mut z).unwrap();
        p.copy_from_slice(&z);
        let mut rz: f64 = r.iter().zip(z.iter()).map(|(ri, zi)| ri * zi).sum();

        for iter in 1..=max_iters {
            a.spmv(&p, &mut ap).unwrap();
            let pap: f64 = p.iter().zip(ap.iter()).map(|(pi, api)| pi * api).sum();
            let alpha = rz / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }
            let r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
            if r_norm / b_norm <= tol {
                return (x, iter, r_norm / b_norm);
            }
            pc.apply(&r, &mut z).unwrap();
            let rz_new: f64 = r.iter().zip(z.iter()).map(|(ri, zi)| ri * zi).sum();
            let beta = rz_new / rz;
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }
        let r_norm = r.iter().map(|v| v * v).sum::<f64>().sqrt();
        (x, max_iters, r_norm / b_norm)
    }

    #[test]
    fn amg_v_cycle_is_strictly_symmetric_and_spd() {
        let a = poisson_2d_csc(16, 16, MatrixStorage::SymmetricLower);
        let amg = AmgPrecondPlugin::try_from_csc(&a, AmgConfig::default()).unwrap();
        assert!(amg.is_spd());
        assert!(amg.num_levels() >= 2);

        let n = a.nrows();
        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
        let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.73 + 0.5).cos()).collect();
        let mut bu = vec![0.0; n];
        let mut bv = vec![0.0; n];
        amg.apply(&u, &mut bu).unwrap();
        amg.apply(&v, &mut bv).unwrap();

        let lhs: f64 = bu.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = u.iter().zip(bv.iter()).map(|(a, b)| a * b).sum();
        let sym_err = (lhs - rhs).abs() / lhs.abs().max(rhs.abs()).max(1.0);
        assert!(
            sym_err < 1e-13,
            "AMG V-cycle must be strictly symmetric: lhs={}, rhs={}, rel_err={}",
            lhs,
            rhs,
            sym_err
        );

        let energy: f64 = u.iter().zip(bu.iter()).map(|(a, b)| a * b).sum();
        assert!(energy > 0.0, "AMG V-cycle must be SPD, got u^T B u = {}", energy);
    }

    #[test]
    fn amg_handles_symmetric_lower_upper_and_general_identically() {
        let a_low = poisson_2d_csc(12, 12, MatrixStorage::SymmetricLower);
        let a_upp = poisson_2d_csc(12, 12, MatrixStorage::SymmetricUpper);
        let a_gen = poisson_2d_csc(12, 12, MatrixStorage::General);

        let pc_low = AmgPrecondPlugin::try_from_csc(&a_low, AmgConfig::default()).unwrap();
        let pc_upp = AmgPrecondPlugin::try_from_csc(&a_upp, AmgConfig::default()).unwrap();
        let pc_gen = AmgPrecondPlugin::try_from_csc(&a_gen, AmgConfig::default()).unwrap();

        let r: Vec<f64> = (0..a_low.nrows()).map(|i| (i as f64 + 1.0).sin()).collect();
        let mut z_low = vec![0.0; r.len()];
        let mut z_upp = vec![0.0; r.len()];
        let mut z_gen = vec![0.0; r.len()];
        pc_low.apply(&r, &mut z_low).unwrap();
        pc_upp.apply(&r, &mut z_upp).unwrap();
        pc_gen.apply(&r, &mut z_gen).unwrap();

        for i in 0..r.len() {
            assert!((z_low[i] - z_gen[i]).abs() < 1e-14);
            assert!((z_upp[i] - z_gen[i]).abs() < 1e-14);
        }
    }

    #[test]
    fn amg_mesh_independent_pcg_convergence_on_2d_poisson() {
        for &(nx, ny) in &[(16, 16), (32, 32)] {
            let a = poisson_2d_csc(nx, ny, MatrixStorage::SymmetricLower);
            let amg = AmgPrecondPlugin::try_from_csc(&a, AmgConfig::default()).unwrap();
            let b = vec![1.0_f64; nx * ny];
            let (_x, iters, rel_res) = unit_pcg(&a, &amg, &b, 1e-11, 100);
            assert!(
                rel_res <= 1e-11 && iters <= 18,
                "{}x{} Poisson AMG-PCG expected <= 18 iters, got {} (res={:.3e}, levels={:?})",
                nx,
                ny,
                iters,
                rel_res,
                amg.level_dims()
            );
        }
    }

    #[test]
    fn amg_setup_via_linear_operator_trait_works() {
        let a = poisson_2d_csc(8, 8, MatrixStorage::General);
        let mut amg = AmgPrecondPlugin::new();
        amg.setup(&a).unwrap();
        let b = vec![1.0_f64; 64];
        let (_x, iters, rel_res) = unit_pcg(&a, &amg, &b, 1e-11, 50);
        assert!(rel_res <= 1e-11 && iters <= 15);
    }
}
