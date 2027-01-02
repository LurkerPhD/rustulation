//! Matrix-driven adaptive linear solver selector (`solver.select`) and automatic fallback
//! execution engine (`solver.auto`).
//!
//! ## Design (Polyalgorithm: Inspect -> Plan -> Execute with Safe Fallback)
//! 1. **Stage 1 (`MatrixProfile::extract`)**: $O(\text{nnz})$ purely algebraic feature extraction
//!    from a bare [`CscMatrix`] with zero physics coupling:
//!    - Size, sparsity, row/col degree, bandwidth, diagonal/triangular detection
//!    - Structural & numerical symmetry error (zero-cost when stored as `SymmetricLower`/`Upper`)
//!    - Diagonal sign profile (positive / zero / negative / missing) & diagonal dominance fraction
//!    - Value & diagonal magnitude spread (ill-conditioning heuristic)
//!    - Fast bounded 3-hop BFS graph dimension heuristic ($d \in [1, 3.5]$) distinguishing 1D/2D/3D
//!      connectivity to estimate direct-factor fill-in memory `[low, high]`
//! 2. **Stage 2 (`select_solver_plan`)**: Catalog-aware rule router combining `MatrixProfile` with
//!    optional [`SelectionHints`] (all defaulted so a bare matrix works out-of-the-box) to emit a
//!    ranked primary + fallback chain of registered backends from [`crate::solvers`].
//! 3. **Stage 3 (`auto_solve_csc`)**: Executes the ranked plan with automatic storage promotion
//!    (e.g. `SymmetricLower -> General` when an optimistic SPD Cholesky hits a non-positive pivot
//!    and falls back to partial-pivoting LU) and independent backward-error verification.
//!
//! Compiles with zero external linear algebra dependencies (`--no-default-features`).

use std::collections::{BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::{
    CommSideEffect, PluginDescriptor, PluginLifecycle, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::algebra::{IdentityPreconditioner, Preconditioner};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use serde::{Deserialize, Serialize};

use crate::amg::{AmgConfig, AmgPrecondPlugin, PRECOND_AMG_ID};
use crate::catalog::{solvers, SolverFactory, SolverOptions};
use crate::ooc::SolverResourceConfig;

/// Canonical plugin slot for matrix-driven solver selection & adaptive routing.
pub const SOLVER_SELECTOR_SLOT: &str = "solver_selector";
/// Canonical plugin ID for matrix profiling & ranked solver planning.
pub const SOLVER_SELECT_ID: &str = "solver.select";
/// Canonical plugin ID for adaptive solve with automatic fallback.
pub const SOLVER_AUTO_ID: &str = "solver.auto";

const SYMMETRY_REL_TOL: f64 = 1e-10;
const LARGE_DIRECT_THRESHOLD: usize = 50_000;
const AMG_MIN_DIM: usize = 64;

/// Returns the static `PluginDescriptor` for `solver.select`.
pub fn solver_select_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_SELECT_ID,
        SOLVER_SELECTOR_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Physics-agnostic O(nnz) matrix profiler and catalog-aware linear solver planner",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.provides = vec![
        SOLVER_SELECTOR_SLOT.to_string(),
        SOLVER_SELECT_ID.to_string(),
    ];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::from(["solver.plan".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Returns the static `PluginDescriptor` for `solver.auto`.
pub fn solver_auto_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_AUTO_ID,
        SOLVER_SELECTOR_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Adaptive linear solver polyalgorithm: O(nnz) matrix profiling, ranked routing, and verified automatic fallback",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.provides = vec![
        SOLVER_SELECTOR_SLOT.to_string(),
        SOLVER_AUTO_ID.to_string(),
    ];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::from(["system_solution".to_string(), "solver.plan".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Coarse algebraic classification inferred purely from a [`CscMatrix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatrixClass {
    Empty,
    Diagonal,
    SymmetricPositiveCandidate,
    SymmetricIndefinite,
    Unsymmetric,
}

/// Purely algebraic $O(\text{nnz})$ feature summary extracted from a [`CscMatrix`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatrixProfile {
    pub dim: usize,
    pub nnz: usize,
    pub storage: MatrixStorage,
    pub avg_degree: f64,
    pub max_degree: usize,
    pub density: f64,
    pub half_bandwidth: usize,
    pub rms_bandwidth: f64,
    pub is_diagonal: bool,
    pub is_triangular: bool,
    pub is_structurally_symmetric: bool,
    pub is_numerically_symmetric: bool,
    pub symmetry_error: f64,
    pub positive_diag_count: usize,
    pub zero_diag_count: usize,
    pub negative_diag_count: usize,
    pub missing_diag_count: usize,
    pub all_diagonals_positive: bool,
    pub has_zero_or_missing_diagonal: bool,
    pub has_negative_diagonal: bool,
    pub diag_dominant_fraction: f64,
    pub min_abs_diag: f64,
    pub max_abs_diag: f64,
    pub diag_spread: f64,
    pub min_abs_nonzero: f64,
    pub max_abs_nonzero: f64,
    pub value_spread: f64,
    pub estimated_graph_dim: f64,
    pub estimated_direct_factor_bytes_low: usize,
    pub estimated_direct_factor_bytes_high: usize,
    pub inferred_class: MatrixClass,
}

impl MatrixProfile {
    /// Extracts an $O(\text{nnz})$ algebraic feature profile from a bare [`CscMatrix`].
    pub fn extract(matrix: &CscMatrix) -> KernelResult<Self> {
        let mut _prof = kernel::profiler::ProfileScope::enter("solver", "matrix.profile");
        _prof.set_counter("dofs", matrix.nrows() as f64);
        _prof.set_counter("nnz", matrix.nnz() as f64);
        if matrix.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!(
                    "{}: CPU matrix required, got {:?}",
                    SOLVER_SELECT_ID,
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
                    "{}: square matrix required, got {}x{}",
                    SOLVER_SELECT_ID,
                    matrix.nrows(),
                    matrix.ncols()
                ),
            ));
        }
        let nnz = matrix.nnz();
        let storage = matrix.storage();
        if n == 0 {
            return Ok(Self {
                dim: 0,
                nnz: 0,
                storage,
                avg_degree: 0.0,
                max_degree: 0,
                density: 0.0,
                half_bandwidth: 0,
                rms_bandwidth: 0.0,
                is_diagonal: true,
                is_triangular: true,
                is_structurally_symmetric: true,
                is_numerically_symmetric: true,
                symmetry_error: 0.0,
                positive_diag_count: 0,
                zero_diag_count: 0,
                negative_diag_count: 0,
                missing_diag_count: 0,
                all_diagonals_positive: true,
                has_zero_or_missing_diagonal: false,
                has_negative_diagonal: false,
                diag_dominant_fraction: 1.0,
                min_abs_diag: 0.0,
                max_abs_diag: 0.0,
                diag_spread: 1.0,
                min_abs_nonzero: 0.0,
                max_abs_nonzero: 0.0,
                value_spread: 1.0,
                estimated_graph_dim: 1.0,
                estimated_direct_factor_bytes_low: 0,
                estimated_direct_factor_bytes_high: 0,
                inferred_class: MatrixClass::Empty,
            });
        }

        let col_ptrs = matrix.col_ptrs();
        let row_indices = matrix.row_indices();
        let values = matrix.values();

        let mut diag_present = vec![false; n];
        let mut diag_vals = vec![0.0_f64; n];
        let mut off_diag_row_abs_sum = vec![0.0_f64; n];
        let mut sym_degrees = vec![0usize; n];

        let mut has_upper = false;
        let mut has_lower = false;
        let mut half_bandwidth = 0usize;
        let mut bw_sq_sum = 0.0_f64;
        let mut bw_count = 0usize;
        let mut min_abs_nz = f64::INFINITY;
        let mut max_abs_nz = 0.0_f64;

        let is_sym_stored = matches!(
            storage,
            MatrixStorage::SymmetricLower | MatrixStorage::SymmetricUpper
        );

        for j in 0..n {
            for idx in col_ptrs[j]..col_ptrs[j + 1] {
                let i = row_indices[idx];
                let v = values[idx];
                if !v.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!(
                            "{}: non-finite matrix entry ({}) at ({}, {})",
                            SOLVER_SELECT_ID, v, i, j
                        ),
                    ));
                }
                let av = v.abs();
                if av > 0.0 {
                    if av < min_abs_nz {
                        min_abs_nz = av;
                    }
                    if av > max_abs_nz {
                        max_abs_nz = av;
                    }
                }
                let dist = i.abs_diff(j);
                if dist > half_bandwidth {
                    half_bandwidth = dist;
                }
                bw_sq_sum += (dist as f64) * (dist as f64);
                bw_count += 1;

                if i == j {
                    diag_present[i] = true;
                    diag_vals[i] = v;
                    sym_degrees[i] += 1;
                } else {
                    if i < j {
                        has_upper = true;
                    } else {
                        has_lower = true;
                    }
                    off_diag_row_abs_sum[i] += av;
                    sym_degrees[i] += 1;
                    if is_sym_stored {
                        off_diag_row_abs_sum[j] += av;
                        sym_degrees[j] += 1;
                    }
                }
            }
        }

        // Exact symmetry scan for General storage via O(nnz log deg) binary search on sorted CSC columns.
        let (is_structurally_symmetric, symmetry_error) = if is_sym_stored {
            (true, 0.0)
        } else {
            let mut struct_sym = true;
            let mut max_rel_diff = 0.0_f64;
            for j in 0..n {
                for idx in col_ptrs[j]..col_ptrs[j + 1] {
                    let i = row_indices[idx];
                    if i == j {
                        continue;
                    }
                    let v_ij = values[idx];
                    let col_i_rows = &row_indices[col_ptrs[i]..col_ptrs[i + 1]];
                    match col_i_rows.binary_search(&j) {
                        Ok(pos) => {
                            let v_ji = values[col_ptrs[i] + pos];
                            let scale = v_ij.abs().max(v_ji.abs()).max(1e-30);
                            let rel = (v_ij - v_ji).abs() / scale;
                            if rel > max_rel_diff {
                                max_rel_diff = rel;
                            }
                        }
                        Err(_) => {
                            if v_ij != 0.0 {
                                struct_sym = false;
                                max_rel_diff = max_rel_diff.max(1.0);
                            }
                        }
                    }
                }
            }
            (struct_sym, max_rel_diff)
        };
        let is_numerically_symmetric = is_sym_stored || symmetry_error <= SYMMETRY_REL_TOL;

        let mut positive_diag_count = 0usize;
        let mut zero_diag_count = 0usize;
        let mut negative_diag_count = 0usize;
        let mut missing_diag_count = 0usize;
        let mut diag_dom_count = 0usize;
        let mut min_abs_diag = f64::INFINITY;
        let mut max_abs_diag = 0.0_f64;

        for i in 0..n {
            if !diag_present[i] {
                missing_diag_count += 1;
                if off_diag_row_abs_sum[i] == 0.0 {
                    diag_dom_count += 1;
                }
                continue;
            }
            let d = diag_vals[i];
            let ad = d.abs();
            if d > 0.0 {
                positive_diag_count += 1;
            } else if d < 0.0 {
                negative_diag_count += 1;
            } else {
                zero_diag_count += 1;
            }
            if ad > 0.0 {
                if ad < min_abs_diag {
                    min_abs_diag = ad;
                }
                if ad > max_abs_diag {
                    max_abs_diag = ad;
                }
            }
            if ad + 1e-12 * max_abs_nz.max(1.0) >= off_diag_row_abs_sum[i] {
                diag_dom_count += 1;
            }
        }

        let all_diagonals_positive = positive_diag_count == n;
        let has_zero_or_missing_diagonal = zero_diag_count > 0 || missing_diag_count > 0;
        let has_negative_diagonal = negative_diag_count > 0;

        let is_diagonal = !has_upper && !has_lower;
        let is_triangular = !is_sym_stored && (!has_upper || !has_lower);

        let full_nnz_est = if is_sym_stored {
            nnz.saturating_mul(2).saturating_sub(n - missing_diag_count)
        } else {
            nnz
        };
        let avg_degree = full_nnz_est as f64 / n as f64;
        let max_degree = sym_degrees.iter().copied().max().unwrap_or(0);
        let density = (full_nnz_est as f64) / ((n as f64) * (n as f64));
        let rms_bandwidth = if bw_count > 0 {
            (bw_sq_sum / bw_count as f64).sqrt()
        } else {
            0.0
        };

        let min_abs_diag_clean = if min_abs_diag.is_finite() { min_abs_diag } else { 0.0 };
        let diag_spread = if min_abs_diag_clean > 0.0 {
            max_abs_diag / min_abs_diag_clean
        } else if max_abs_diag > 0.0 {
            f64::INFINITY
        } else {
            1.0
        };
        let min_abs_nz_clean = if min_abs_nz.is_finite() { min_abs_nz } else { 0.0 };
        let value_spread = if min_abs_nz_clean > 0.0 {
            max_abs_nz / min_abs_nz_clean
        } else {
            1.0
        };

        let estimated_graph_dim = if is_diagonal || n < 16 {
            1.0
        } else {
            estimate_graph_dimension(matrix, is_sym_stored)
        };
        let (est_low, est_high) =
            estimate_direct_factor_bytes(n, full_nnz_est, estimated_graph_dim, is_numerically_symmetric);

        let inferred_class = if is_diagonal {
            MatrixClass::Diagonal
        } else if is_numerically_symmetric {
            if all_diagonals_positive {
                MatrixClass::SymmetricPositiveCandidate
            } else {
                MatrixClass::SymmetricIndefinite
            }
        } else {
            MatrixClass::Unsymmetric
        };

        Ok(Self {
            dim: n,
            nnz,
            storage,
            avg_degree,
            max_degree,
            density,
            half_bandwidth,
            rms_bandwidth,
            is_diagonal,
            is_triangular,
            is_structurally_symmetric,
            is_numerically_symmetric,
            symmetry_error,
            positive_diag_count,
            zero_diag_count,
            negative_diag_count,
            missing_diag_count,
            all_diagonals_positive,
            has_zero_or_missing_diagonal,
            has_negative_diagonal,
            diag_dominant_fraction: diag_dom_count as f64 / n as f64,
            min_abs_diag: min_abs_diag_clean,
            max_abs_diag,
            diag_spread: if diag_spread.is_finite() { diag_spread } else { 1e300 },
            min_abs_nonzero: min_abs_nz_clean,
            max_abs_nonzero: max_abs_nz,
            value_spread: if value_spread.is_finite() { value_spread } else { 1e300 },
            estimated_graph_dim,
            estimated_direct_factor_bytes_low: est_low,
            estimated_direct_factor_bytes_high: est_high,
            inferred_class,
        })
    }
}

/// Fast bounded BFS ball-growth heuristic (`N(r) ~ r^d`) on symmetrized adjacency graph to
/// distinguish 1D chains (~1.0), 2D shells/surfaces (~2.0), and 3D volumetric meshes (~3.0).
fn estimate_graph_dimension(matrix: &CscMatrix, is_sym_stored: bool) -> f64 {
    let n = matrix.nrows();
    let col_ptrs = matrix.col_ptrs();
    let row_indices = matrix.row_indices();

    // Build compact undirected adjacency list (only for BFS probes; O(nnz)).
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for j in 0..n {
        for &i in &row_indices[col_ptrs[j]..col_ptrs[j + 1]] {
            if i == j {
                continue;
            }
            adj[j].push(i);
            if is_sym_stored {
                adj[i].push(j);
            } else {
                adj[i].push(j);
            }
        }
    }

    let seeds = [n / 4, n / 2, (3 * n) / 4];
    let mut visited = vec![0u8; n];
    let mut dim_samples = Vec::new();
    let max_visit = n.min(8192);

    for (tag_idx, &seed) in seeds.iter().enumerate() {
        let tag = (tag_idx + 1) as u8;
        let mut q = VecDeque::new();
        visited[seed] = tag;
        q.push_back((seed, 0usize));
        let mut shells = [0usize; 5]; // node count at exact hop radius r = 0..=4
        let mut total = 0usize;

        while let Some((u, dist)) = q.pop_front() {
            total += 1;
            shells[dist] += 1;
            if total >= max_visit || dist >= 4 {
                continue;
            }
            for &v in &adj[u] {
                if visited[v] != tag {
                    visited[v] = tag;
                    q.push_back((v, dist + 1));
                }
            }
        }

        // On a d-dimensional mesh, shell size scales as S(r) ~ r^(d-1), so
        // d ≈ 1 + log2(S(4) / S(2)) gives exact 1.0 (1D), 2.0 (2D), ~2.9 (3D)!
        if shells[2] >= 2 && shells[4] >= shells[2] && total < (n * 3) / 4 {
            let ratio = shells[4] as f64 / shells[2] as f64;
            let d = (1.0 + ratio.log2()).clamp(1.0, 3.5);
            dim_samples.push(d);
        } else if shells[1] >= 2 && shells[2] >= shells[1] && total < (n * 3) / 4 {
            let ratio = shells[2] as f64 / shells[1] as f64;
            let d = (1.0 + ratio.log2()).clamp(1.0, 3.5);
            dim_samples.push(d);
        }
    }

    if dim_samples.is_empty() {
        // Fall back to degree-based heuristic for tiny or dense graphs.
        let avg_deg = (matrix.nnz() as f64 / n as f64).max(1.0);
        if avg_deg <= 4.0 {
            1.0
        } else if avg_deg <= 12.0 {
            2.0
        } else {
            3.0
        }
    } else {
        dim_samples.sort_by(|a, b| a.total_cmp(b));
        dim_samples[dim_samples.len() / 2]
    }
}

/// Estimates sparse direct-factor storage bytes `[low, high]` using graph dimension `d`.
fn estimate_direct_factor_bytes(
    n: usize,
    full_nnz: usize,
    graph_dim: f64,
    symmetric: bool,
) -> (usize, usize) {
    if n == 0 {
        return (0, 0);
    }
    let nf = n as f64;
    let base_nnz = if symmetric {
        (full_nnz / 2).max(n) as f64
    } else {
        full_nnz.max(n) as f64
    };
    let (low_nnz, high_nnz) = if graph_dim <= 1.35 {
        // 1D / banded-like: minimal fill-in.
        (base_nnz * 1.5, base_nnz * 4.0)
    } else if graph_dim <= 2.35 {
        // 2D shell / planar mesh: O(n log n) nested dissection fill-in.
        let log_n = nf.ln().max(2.0);
        ((base_nnz * 2.5).max(nf * log_n * 2.0), (base_nnz * 6.0).max(nf * log_n * 6.0))
    } else {
        // 3D solid mesh: O(n^(4/3)) nested dissection fill-in.
        let n43 = nf.powf(4.0 / 3.0);
        ((base_nnz * 4.0).max(n43 * 2.5), (base_nnz * 12.0).max(n43 * 8.0))
    };
    let lu_factor = if symmetric { 1.0 } else { 1.85 };
    // ~12 bytes per nonzero (8B f64 + 4B index/overhead).
    let low_bytes = (low_nnz * lu_factor * 12.0).min((usize::MAX / 4) as f64) as usize;
    let high_bytes = (high_nnz * lu_factor * 16.0).min((usize::MAX / 4) as f64) as usize;
    (low_bytes, high_bytes.max(low_bytes))
}

/// Optional contextual hints that refine matrix-only routing.
///
/// Every field has a sensible default so callers can pass `SelectionHints::default()` with a bare
/// [`CscMatrix`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelectionHints {
    /// Expected number of RHS vectors / subcases / time steps sharing this matrix factorization.
    pub expected_rhs_count: usize,
    /// Convergence tolerance for iterative solvers and residual verification.
    pub tol: f64,
    /// Maximum Krylov iteration cap.
    pub max_iters: usize,
    /// GMRES restart dimension.
    pub restart: usize,
    /// Optional memory budget for direct factorization in bytes.
    pub memory_budget_bytes: Option<usize>,
    /// Whether out-of-core disk factorization is permitted when available & over memory budget.
    pub allow_ooc: bool,
    /// Enforce deterministic single-threaded execution.
    pub deterministic: bool,
    /// Thread budget for direct backends.
    pub thread_budget: usize,
    /// Caller preference to prioritize iterative Krylov methods when mathematically valid.
    pub prefer_iterative: bool,
    /// Optional explicit OOC scratch directory passed to OOC-capable direct backends.
    pub ooc_scratch_dir: Option<std::path::PathBuf>,
    /// Optional historically calibrated preferred solver ID (e.g. from SQLite telemetry).
    /// When set and compatible with the matrix class, promotes that candidate to primary while
    /// preserving the heuristic primary as the first fallback.
    #[serde(default)]
    pub calibrated_solver_id: Option<String>,
    /// Optional historically calibrated preconditioner ID for iterative calibrated solvers.
    #[serde(default)]
    pub calibrated_precond_id: Option<String>,
}

impl Default for SelectionHints {
    fn default() -> Self {
        Self {
            expected_rhs_count: 1,
            tol: 1e-10,
            max_iters: 2000,
            restart: 50,
            memory_budget_bytes: None,
            allow_ooc: false,
            deterministic: false,
            thread_budget: 1,
            prefer_iterative: false,
            ooc_scratch_dir: None,
            calibrated_solver_id: None,
            calibrated_precond_id: None,
        }
    }
}

/// A single concrete executable solver recipe inside a [`SolverPlan`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SolverCandidate {
    Direct {
        solver_id: String,
        requires_general_storage: bool,
        use_ooc: bool,
    },
    Iterative {
        solver_id: String,
        precond_id: String,
        tol: f64,
        max_iters: usize,
        restart: usize,
        requires_general_storage: bool,
    },
}

impl SolverCandidate {
    pub fn solver_id(&self) -> &str {
        match self {
            Self::Direct { solver_id, .. } | Self::Iterative { solver_id, .. } => solver_id,
        }
    }

    pub fn precond_id(&self) -> Option<&str> {
        match self {
            Self::Direct { .. } => None,
            Self::Iterative { precond_id, .. } => Some(precond_id),
        }
    }

    pub fn is_direct(&self) -> bool {
        matches!(self, Self::Direct { .. })
    }
}

/// Complete explainable selection plan emitted by `solver.select`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverPlan {
    pub profile: MatrixProfile,
    pub primary: SolverCandidate,
    pub fallbacks: Vec<SolverCandidate>,
    pub rationale: Vec<String>,
    pub warnings: Vec<String>,
}

impl SolverPlan {
    /// Returns `[primary, fallbacks...]` in execution order.
    pub fn ordered_candidates(&self) -> Vec<&SolverCandidate> {
        let mut out = Vec::with_capacity(1 + self.fallbacks.len());
        out.push(&self.primary);
        out.extend(self.fallbacks.iter());
        out
    }
}

/// Per-candidate execution trace recorded by [`auto_solve_csc`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolverAttemptRecord {
    pub solver_id: String,
    pub precond_id: Option<String>,
    pub is_direct: bool,
    pub succeeded: bool,
    pub iterations: Option<usize>,
    pub backward_error: Option<f64>,
    pub elapsed_ms: f64,
    pub failure_reason: Option<String>,
}

/// Complete verified outcome returned by [`auto_solve_csc`] / `solver.auto`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoSolveReport {
    pub plan: SolverPlan,
    pub selected_solver_id: String,
    pub selected_precond_id: Option<String>,
    pub used_fallback: bool,
    pub iterations: Option<usize>,
    pub backward_error: f64,
    pub attempts: Vec<SolverAttemptRecord>,
}

fn has_direct(id: &str) -> bool {
    matches!(solvers().factory(id), Ok(SolverFactory::Direct(_)))
}

fn has_iterative(id: &str) -> bool {
    matches!(solvers().factory(id), Ok(SolverFactory::Iterative(_)))
}

fn direct_requires_general(id: &str) -> bool {
    solvers()
        .descriptor(id)
        .ok()
        .and_then(|d| d.solver_capability.as_ref())
        .is_some_and(|cap| {
            cap.supported_storages.contains(&MatrixStorage::General)
                && !cap.supported_storages.contains(&MatrixStorage::SymmetricLower)
        })
}

fn push_unique_candidate(list: &mut Vec<SolverCandidate>, cand: SolverCandidate) {
    if !list.contains(&cand) {
        list.push(cand);
    }
}

fn push_direct_if_registered(list: &mut Vec<SolverCandidate>, id: &str, use_ooc: bool) {
    if has_direct(id) {
        push_unique_candidate(
            list,
            SolverCandidate::Direct {
                solver_id: id.to_string(),
                requires_general_storage: direct_requires_general(id),
                use_ooc,
            },
        );
    }
}

fn push_iterative_if_registered(
    list: &mut Vec<SolverCandidate>,
    id: &str,
    precond_id: &str,
    hints: &SelectionHints,
) {
    if has_iterative(id) {
        let req_gen = direct_requires_general(id);
        push_unique_candidate(
            list,
            SolverCandidate::Iterative {
                solver_id: id.to_string(),
                precond_id: precond_id.to_string(),
                tol: hints.tol,
                max_iters: hints.max_iters,
                restart: hints.restart,
                requires_general_storage: req_gen,
            },
        );
    }
}

/// Generates a catalog-aware ranked [`SolverPlan`] from a [`MatrixProfile`] and optional [`SelectionHints`].
pub fn select_solver_plan(
    profile: &MatrixProfile,
    hints: &SelectionHints,
) -> KernelResult<SolverPlan> {
    let mut rationale = Vec::new();
    let mut warnings = Vec::new();
    let mut candidates: Vec<SolverCandidate> = Vec::new();

    let over_budget = hints
        .memory_budget_bytes
        .is_some_and(|b| profile.estimated_direct_factor_bytes_high > b);
    let ill_conditioned = profile.diag_spread > 1e10 || profile.value_spread > 1e12;
    let multi_rhs = hints.expected_rhs_count > 1;
    let large_problem = profile.dim >= LARGE_DIRECT_THRESHOLD;

    if ill_conditioned {
        warnings.push(format!(
            "High numerical spread detected (diag_spread={:.2e}, value_spread={:.2e}); direct pivoting solvers are strongly preferred over iterative Krylov.",
            profile.diag_spread, profile.value_spread
        ));
    }
    if over_budget {
        warnings.push(format!(
            "Estimated direct factor memory ({}–{} bytes, graph_dim≈{:.2}) exceeds memory budget ({} bytes).",
            profile.estimated_direct_factor_bytes_low,
            profile.estimated_direct_factor_bytes_high,
            profile.estimated_graph_dim,
            hints.memory_budget_bytes.unwrap_or(0)
        ));
    }

    match profile.inferred_class {
        MatrixClass::Empty => {
            rationale.push("Empty 0x0 matrix: trivial solve.".to_string());
            push_direct_if_registered(&mut candidates, "solver.faer_llt", false);
            push_direct_if_registered(&mut candidates, "solver.faer_lu", false);
        }
        MatrixClass::Diagonal => {
            rationale.push(format!(
                "Pure diagonal {}x{} matrix: trivial SPD/LU direct or Jacobi-PCG solve.",
                profile.dim, profile.dim
            ));
            if profile.all_diagonals_positive {
                push_direct_if_registered(&mut candidates, "solver.faer_llt", false);
                push_iterative_if_registered(&mut candidates, "solver.pcg", "precond.jacobi", hints);
            }
            push_direct_if_registered(&mut candidates, "solver.faer_lu", false);
            push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", false);
            push_direct_if_registered(&mut candidates, "solver.umfpack", false);
            push_direct_if_registered(&mut candidates, "solver.superlu", false);
            push_direct_if_registered(&mut candidates, "solver.mumps", false);
        }
        MatrixClass::SymmetricPositiveCandidate => {
            rationale.push(format!(
                "Symmetric {}x{} matrix (nnz={}, graph_dim≈{:.2}) with all positive diagonals: SPD candidate.",
                profile.dim, profile.dim, profile.nnz, profile.estimated_graph_dim
            ));
            let favor_iterative = (hints.prefer_iterative || (over_budget && !hints.allow_ooc))
                && !ill_conditioned
                && (!multi_rhs || over_budget);

            if favor_iterative {
                rationale.push(
                    "Routing to preconditioned PCG first (memory pressure or iterative preference)."
                        .to_string(),
                );
                if profile.dim >= AMG_MIN_DIM {
                    push_iterative_if_registered(
                        &mut candidates,
                        "solver.pcg",
                        PRECOND_AMG_ID,
                        hints,
                    );
                }
                #[cfg(feature = "backend-faer")]
                {
                    push_iterative_if_registered(&mut candidates, "solver.pcg", "precond.ic0", hints);
                    push_iterative_if_registered(&mut candidates, "solver.pcg", "precond.jacobi", hints);
                }
                push_iterative_if_registered(&mut candidates, "solver.pcg", PRECOND_AMG_ID, hints);
                push_iterative_if_registered(&mut candidates, "solver.pcg", "precond.identity", hints);
            } else if over_budget && hints.allow_ooc {
                rationale.push(
                    "Direct factor exceeds RAM budget and OOC is permitted: prioritizing OOC direct backends before iterative/in-core fallbacks."
                        .to_string(),
                );
                push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", true);
                push_direct_if_registered(&mut candidates, "solver.mumps", true);
                if profile.dim >= AMG_MIN_DIM && !ill_conditioned {
                    push_iterative_if_registered(&mut candidates, "solver.pcg", PRECOND_AMG_ID, hints);
                }
            } else {
                if multi_rhs {
                    rationale.push(format!(
                        "Expected {} RHS solves: amortizing direct factorization across RHS vectors.",
                        hints.expected_rhs_count
                    ));
                }
                if large_problem {
                    push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", false);
                    push_direct_if_registered(&mut candidates, "solver.mumps", false);
                }
                push_direct_if_registered(&mut candidates, "solver.faer_llt", false);
                if large_problem {
                    push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", false);
                    push_direct_if_registered(&mut candidates, "solver.mumps", false);
                }
            }

            // Always attach SPD direct + indefinite LU fallbacks (critical if Cholesky discovers
            // a non-positive pivot on a positive-diagonal but indefinite matrix!).
            push_direct_if_registered(&mut candidates, "solver.faer_llt", false);
            push_direct_if_registered(&mut candidates, "solver.faer_lu", false);
            push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", hints.allow_ooc && over_budget);
            push_direct_if_registered(&mut candidates, "solver.umfpack", false);
            push_direct_if_registered(&mut candidates, "solver.superlu", false);
            push_direct_if_registered(&mut candidates, "solver.mumps", hints.allow_ooc && over_budget);
            push_iterative_if_registered(&mut candidates, "solver.pcg", PRECOND_AMG_ID, hints);
            #[cfg(feature = "backend-faer")]
            push_iterative_if_registered(&mut candidates, "solver.minres", "precond.jacobi", hints);
            push_iterative_if_registered(&mut candidates, "solver.gmres", "precond.identity", hints);
        }
        MatrixClass::SymmetricIndefinite => {
            rationale.push(format!(
                "Symmetric indefinite {}x{} matrix (zero/missing_diag={}, neg_diag={}): skipping Cholesky/PCG and routing to pivoting direct / MINRES.",
                profile.dim,
                profile.dim,
                profile.zero_diag_count + profile.missing_diag_count,
                profile.negative_diag_count
            ));
            if over_budget && hints.allow_ooc {
                push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", true);
                push_direct_if_registered(&mut candidates, "solver.mumps", true);
            } else if hints.prefer_iterative && !ill_conditioned {
                if !profile.has_zero_or_missing_diagonal {
                    #[cfg(feature = "backend-faer")]
                    push_iterative_if_registered(&mut candidates, "solver.gmres", "precond.ilu0", hints);
                }
                push_iterative_if_registered(&mut candidates, "solver.minres", "precond.identity", hints);
            }
            if large_problem {
                push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", false);
                push_direct_if_registered(&mut candidates, "solver.mumps", false);
            }
            push_direct_if_registered(&mut candidates, "solver.faer_lu", false);
            push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", false);
            push_direct_if_registered(&mut candidates, "solver.umfpack", false);
            push_direct_if_registered(&mut candidates, "solver.superlu", false);
            push_direct_if_registered(&mut candidates, "solver.mumps", false);
            push_iterative_if_registered(&mut candidates, "solver.minres", "precond.identity", hints);
            push_iterative_if_registered(&mut candidates, "solver.gmres", "precond.identity", hints);
        }
        MatrixClass::Unsymmetric => {
            rationale.push(format!(
                "Unsymmetric {}x{} matrix (sym_err={:.2e}, graph_dim≈{:.2}): routing to general LU / GMRES.",
                profile.dim, profile.dim, profile.symmetry_error, profile.estimated_graph_dim
            ));
            let favor_iterative = (hints.prefer_iterative || (over_budget && !hints.allow_ooc))
                && !ill_conditioned
                && (!multi_rhs || over_budget);
            if favor_iterative {
                if !profile.has_zero_or_missing_diagonal {
                    #[cfg(feature = "backend-faer")]
                    push_iterative_if_registered(&mut candidates, "solver.gmres", "precond.ilu0", hints);
                }
                if profile.all_diagonals_positive {
                    #[cfg(feature = "backend-faer")]
                    push_iterative_if_registered(&mut candidates, "solver.gmres", "precond.jacobi", hints);
                }
                push_iterative_if_registered(&mut candidates, "solver.gmres", "precond.identity", hints);
            } else if over_budget && hints.allow_ooc {
                push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", true);
                push_direct_if_registered(&mut candidates, "solver.mumps", true);
            }
            if large_problem {
                push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", false);
                push_direct_if_registered(&mut candidates, "solver.mumps", false);
            }
            push_direct_if_registered(&mut candidates, "solver.faer_lu", false);
            push_direct_if_registered(&mut candidates, "solver.umfpack", false);
            push_direct_if_registered(&mut candidates, "solver.superlu", false);
            push_direct_if_registered(&mut candidates, "solver.mkl_pardiso", false);
            push_direct_if_registered(&mut candidates, "solver.mumps", false);
            #[cfg(feature = "backend-faer")]
            if !profile.has_zero_or_missing_diagonal {
                push_iterative_if_registered(&mut candidates, "solver.gmres", "precond.ilu0", hints);
            }
            push_iterative_if_registered(&mut candidates, "solver.gmres", "precond.identity", hints);
        }
    }

    // Include any other custom user-registered linear solvers from SolverCatalog as final fallbacks.
    for desc in solvers().descriptors() {
        let id = desc.id.as_str();
        match solvers().factory(id) {
            Ok(SolverFactory::Direct(_)) => {
                // Avoid putting SPD-only custom solvers on indefinite/unsymmetric matrices.
                let spd_only = desc
                    .solver_capability
                    .as_ref()
                    .is_some_and(|cap| {
                        cap.supported_definiteness.len() == 1
                            && cap.supported_definiteness[0]
                                == kernel::plugin::ExpectedDefiniteness::PositiveDefinite
                    });
                if !spd_only || profile.inferred_class == MatrixClass::SymmetricPositiveCandidate {
                    push_direct_if_registered(&mut candidates, id, false);
                }
            }
            Ok(SolverFactory::Iterative(_)) => {
                if profile.inferred_class == MatrixClass::SymmetricPositiveCandidate {
                    push_iterative_if_registered(&mut candidates, id, "precond.identity", hints);
                }
            }
            _ => {}
        }
    }

    if let Some(cal_solver) = hints.calibrated_solver_id.as_deref() {
        let cal_precond = hints.calibrated_precond_id.as_deref();
        if let Some(pos) = candidates.iter().position(|c| {
            c.solver_id() == cal_solver
                && (cal_precond.is_none() || c.precond_id() == cal_precond)
        }) {
            if pos > 0 {
                let promoted = candidates.remove(pos);
                candidates.insert(0, promoted);
            }
            rationale.push(format!(
                "Historical SQLite calibration promoted '{}' (precond={:?}) to primary (heuristic primary retained as fallback).",
                cal_solver, cal_precond
            ));
        }
    }

    if candidates.is_empty() {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::CAPABILITY_MISMATCH,
            format!(
                "{}: no compatible linear solver backends registered in SolverCatalog for matrix class {:?}",
                SOLVER_SELECT_ID, profile.inferred_class
            ),
        ));
    }

    let primary = candidates.remove(0);
    Ok(SolverPlan {
        profile: profile.clone(),
        primary,
        fallbacks: candidates,
        rationale,
        warnings,
    })
}

/// Convenience helper: profiles a bare [`CscMatrix`] and returns a ranked [`SolverPlan`].
pub fn select_solver_for_matrix(
    matrix: &CscMatrix,
    hints: &SelectionHints,
) -> KernelResult<SolverPlan> {
    let profile = MatrixProfile::extract(matrix)?;
    select_solver_plan(&profile, hints)
}

fn build_precond_by_id(
    precond_id: &str,
    matrix: &CscMatrix,
) -> KernelResult<Option<Arc<dyn Preconditioner>>> {
    match precond_id {
        "precond.identity" => Ok(Some(Arc::new(IdentityPreconditioner))),
        PRECOND_AMG_ID => Ok(Some(Arc::new(AmgPrecondPlugin::try_from_csc(
            matrix,
            AmgConfig::default(),
        )?))),
        #[cfg(feature = "backend-faer")]
        crate::PRECOND_JACOBI_ID => Ok(Some(Arc::new(crate::JacobiPrecondPlugin::try_from_csc(
            matrix,
        )?))),
        #[cfg(feature = "backend-faer")]
        crate::PRECOND_IC0_ID => Ok(Some(Arc::new(crate::Ic0PrecondPlugin::try_from_csc(
            matrix,
        )?))),
        #[cfg(feature = "backend-faer")]
        crate::PRECOND_ILU0_ID => Ok(Some(Arc::new(crate::Ilu0PrecondPlugin::try_from_csc(
            matrix,
        )?))),
        other => Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::CAPABILITY_MISMATCH,
            format!("Preconditioner '{other}' is not compiled or registered"),
        )),
    }
}

/// Executes the adaptive polyalgorithm on a bare `(matrix, rhs)` system with verified automatic
/// fallback across the ranked [`SolverPlan`].
pub fn auto_solve_csc(
    matrix: &CscMatrix,
    rhs: &[f64],
    u_out: &mut [f64],
    hints: &SelectionHints,
) -> KernelResult<AutoSolveReport> {
    let mut _prof = kernel::profiler::ProfileScope::enter("solver", "solver.auto");
    _prof.set_counter("dofs", matrix.nrows() as f64);
    _prof.set_counter("nnz", matrix.nnz() as f64);
    let n = matrix.nrows();
    if rhs.len() != n || u_out.len() != n {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "{}: dimension mismatch for {}x{} matrix (rhs={}, u_out={})",
                SOLVER_AUTO_ID,
                n,
                matrix.ncols(),
                rhs.len(),
                u_out.len()
            ),
        ));
    }
    if rhs.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("{}: non-finite entry in RHS vector", SOLVER_AUTO_ID),
        ));
    }

    let plan = select_solver_for_matrix(matrix, hints)?;
    if n == 0 {
        return Ok(AutoSolveReport {
            selected_solver_id: plan.primary.solver_id().to_string(),
            selected_precond_id: plan.primary.precond_id().map(str::to_string),
            used_fallback: false,
            iterations: None,
            backward_error: 0.0,
            attempts: Vec::new(),
            plan,
        });
    }

    let mut general_cache: Option<CscMatrix> = None;
    let mut attempts = Vec::new();
    let ordered = plan.ordered_candidates();

    for (idx, cand) in ordered.iter().enumerate() {
        let t0 = Instant::now();
        let mut trial_u = vec![0.0_f64; n];

        let target_mat: &CscMatrix = match cand {
            SolverCandidate::Direct {
                requires_general_storage: true,
                ..
            }
            | SolverCandidate::Iterative {
                requires_general_storage: true,
                ..
            } if matrix.storage() != MatrixStorage::General => {
                if general_cache.is_none() {
                    match matrix.expand_to_general() {
                        Ok(g) => general_cache = Some(g),
                        Err(err) => {
                            attempts.push(SolverAttemptRecord {
                                solver_id: cand.solver_id().to_string(),
                                precond_id: cand.precond_id().map(str::to_string),
                                is_direct: cand.is_direct(),
                                succeeded: false,
                                iterations: None,
                                backward_error: None,
                                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                                failure_reason: Some(err.to_string()),
                            });
                            continue;
                        }
                    }
                }
                general_cache.as_ref().expect("populated above")
            }
            _ => matrix,
        };

        let result: KernelResult<(Option<usize>, f64)> = match cand {
            SolverCandidate::Direct {
                solver_id,
                use_ooc,
                ..
            } => {
                let mut opts = SolverOptions::new(hints.deterministic, hints.thread_budget);
                if *use_ooc {
                    let scratch = hints
                        .ooc_scratch_dir
                        .clone()
                        .unwrap_or_else(std::env::temp_dir);
                    let ooc_mb = hints
                        .memory_budget_bytes
                        .map(|b| (b / (1024 * 1024)).max(1));
                    opts.resources = SolverResourceConfig {
                        allow_ooc: true,
                        scratch_dir: Some(scratch),
                        ooc_memory_mb: ooc_mb,
                    };
                }
                solvers().direct(solver_id, opts).and_then(|solver| {
                    let versions = VersionChain::new();
                    let sym = solver.analyze(&target_mat.pattern(), versions.pattern)?;
                    let fac = solver.factorize(sym.as_ref(), target_mat, versions.numeric)?;
                    fac.solve(rhs, &mut trial_u)?;
                    let berr = kits::algebra::linear_backward_error(target_mat, &trial_u, rhs)?;
                    kits::algebra::verify_linear_backward_error(berr)?;
                    Ok((None, berr))
                })
            }
            SolverCandidate::Iterative {
                solver_id,
                precond_id,
                tol,
                max_iters,
                restart,
                ..
            } => {
                let mut opts = SolverOptions::new(hints.deterministic, hints.thread_budget);
                opts.restart = *restart;
                solvers().iterative(solver_id, opts).and_then(|solver| {
                    let pc = build_precond_by_id(precond_id, target_mat)?;
                    let stats = solver.solve_assembled(
                        target_mat,
                        pc,
                        rhs,
                        &mut trial_u,
                        *tol,
                        *max_iters,
                    )?;
                    stats.require_convergence(*tol)?;
                    let berr = kits::algebra::linear_backward_error(target_mat, &trial_u, rhs)?;
                    let berr_limit = (1e3 * (*tol)).max(1e-3);
                    if !berr.is_finite() || berr > berr_limit {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::NUMERICAL_FAILURE,
                            format!(
                                "{}: backward error {:.3e} exceeds limit {:.3e}",
                                solver_id, berr, berr_limit
                            ),
                        ));
                    }
                    Ok((Some(stats.iterations), berr))
                })
            }
        };

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        match result {
            Ok((iters, berr)) => {
                u_out.copy_from_slice(&trial_u);
                attempts.push(SolverAttemptRecord {
                    solver_id: cand.solver_id().to_string(),
                    precond_id: cand.precond_id().map(str::to_string),
                    is_direct: cand.is_direct(),
                    succeeded: true,
                    iterations: iters,
                    backward_error: Some(berr),
                    elapsed_ms,
                    failure_reason: None,
                });
                return Ok(AutoSolveReport {
                    selected_solver_id: cand.solver_id().to_string(),
                    selected_precond_id: cand.precond_id().map(str::to_string),
                    used_fallback: idx > 0,
                    iterations: iters,
                    backward_error: berr,
                    attempts,
                    plan,
                });
            }
            Err(err) => {
                attempts.push(SolverAttemptRecord {
                    solver_id: cand.solver_id().to_string(),
                    precond_id: cand.precond_id().map(str::to_string),
                    is_direct: cand.is_direct(),
                    succeeded: false,
                    iterations: None,
                    backward_error: None,
                    elapsed_ms,
                    failure_reason: Some(err.to_string()),
                });
            }
        }
    }

    let summary = attempts
        .iter()
        .map(|a| {
            format!(
                "{}({}): {}",
                a.solver_id,
                a.precond_id.as_deref().unwrap_or("direct"),
                a.failure_reason.as_deref().unwrap_or("failed")
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    Err(DiagnosticError::new(
        ErrorDomain::PLUGIN,
        ErrorCode::NUMERICAL_FAILURE,
        format!(
            "{}: all {} candidate solver(s) failed: {}",
            SOLVER_AUTO_ID,
            attempts.len(),
            summary
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn poisson_2d_spd(nx: usize, ny: usize, storage: MatrixStorage) -> CscMatrix {
        let n = nx * ny;
        let mut triplets = Vec::new();
        for iy in 0..ny {
            for ix in 0..nx {
                let idx = iy * nx + ix;
                triplets.push((idx, idx, 4.0));
                if ix + 1 < nx {
                    let nb = idx + 1;
                    match storage {
                        MatrixStorage::SymmetricLower => triplets.push((nb, idx, -1.0)),
                        MatrixStorage::SymmetricUpper => triplets.push((idx, nb, -1.0)),
                        MatrixStorage::General => {
                            triplets.push((idx, nb, -1.0));
                            triplets.push((nb, idx, -1.0));
                        }
                    }
                }
                if iy + 1 < ny {
                    let nb = idx + nx;
                    match storage {
                        MatrixStorage::SymmetricLower => triplets.push((nb, idx, -1.0)),
                        MatrixStorage::SymmetricUpper => triplets.push((idx, nb, -1.0)),
                        MatrixStorage::General => {
                            triplets.push((idx, nb, -1.0));
                            triplets.push((nb, idx, -1.0));
                        }
                    }
                }
            }
        }
        CscMatrix::from_triplets(n, n, storage, &triplets).unwrap()
    }

    #[test]
    fn profile_classifies_spd_indefinite_unsymmetric_and_diagonal() {
        let spd = poisson_2d_spd(16, 16, MatrixStorage::SymmetricLower);
        let p_spd = MatrixProfile::extract(&spd).unwrap();
        assert_eq!(p_spd.inferred_class, MatrixClass::SymmetricPositiveCandidate);
        assert!(p_spd.is_numerically_symmetric);
        assert!(p_spd.all_diagonals_positive);
        assert!(
            p_spd.estimated_graph_dim >= 1.7 && p_spd.estimated_graph_dim <= 2.3,
            "2D grid graph dim = {}",
            p_spd.estimated_graph_dim
        );

        // 1D tridiagonal chain -> estimated_graph_dim ~= 1.0
        let mut t1 = Vec::new();
        for i in 0..64usize {
            t1.push((i, i, 2.0));
            if i > 0 {
                t1.push((i, i - 1, -1.0));
            }
        }
        let chain = CscMatrix::from_triplets(64, 64, MatrixStorage::SymmetricLower, &t1).unwrap();
        let p_1d = MatrixProfile::extract(&chain).unwrap();
        assert!(
            (p_1d.estimated_graph_dim - 1.0).abs() < 0.2,
            "1D chain graph dim = {}",
            p_1d.estimated_graph_dim
        );

        // 3D 10x10x10 grid -> estimated_graph_dim ~= 2.8..3.1
        let m = 10usize;
        let mut t3 = Vec::new();
        for z in 0..m {
            for y in 0..m {
                for x in 0..m {
                    let id = (z * m + y) * m + x;
                    t3.push((id, id, 6.0));
                    if x + 1 < m {
                        t3.push((id + 1, id, -1.0));
                    }
                    if y + 1 < m {
                        t3.push((id + m, id, -1.0));
                    }
                    if z + 1 < m {
                        t3.push((id + m * m, id, -1.0));
                    }
                }
            }
        }
        let cube = CscMatrix::from_triplets(m * m * m, m * m * m, MatrixStorage::SymmetricLower, &t3).unwrap();
        let p_3d = MatrixProfile::extract(&cube).unwrap();
        assert!(
            p_3d.estimated_graph_dim >= 2.5,
            "3D cube graph dim = {}",
            p_3d.estimated_graph_dim
        );

        // Saddle-point symmetric indefinite matrix (zero diagonal on constraint row 2).
        let saddle = CscMatrix::from_triplets(
            3,
            3,
            MatrixStorage::SymmetricLower,
            &[(0, 0, 4.0), (1, 0, -1.0), (1, 1, 4.0), (2, 0, 1.0), (2, 1, -1.0)],
        )
        .unwrap();
        let p_sad = MatrixProfile::extract(&saddle).unwrap();
        assert_eq!(p_sad.inferred_class, MatrixClass::SymmetricIndefinite);
        assert!(p_sad.has_zero_or_missing_diagonal);

        // Unsymmetric convection-diffusion matrix.
        let unsym = CscMatrix::from_triplets(
            3,
            3,
            MatrixStorage::General,
            &[
                (0, 0, 4.0),
                (0, 1, -2.0),
                (1, 0, -0.5),
                (1, 1, 4.0),
                (1, 2, -2.0),
                (2, 1, -0.5),
                (2, 2, 4.0),
            ],
        )
        .unwrap();
        let p_uns = MatrixProfile::extract(&unsym).unwrap();
        assert_eq!(p_uns.inferred_class, MatrixClass::Unsymmetric);
        assert!(!p_uns.is_numerically_symmetric);
        assert!(p_uns.symmetry_error > 0.5);

        // Diagonal matrix.
        let diag = CscMatrix::from_triplets(
            3,
            3,
            MatrixStorage::SymmetricLower,
            &[(0, 0, 2.0), (1, 1, 5.0), (2, 2, 10.0)],
        )
        .unwrap();
        let p_diag = MatrixProfile::extract(&diag).unwrap();
        assert_eq!(p_diag.inferred_class, MatrixClass::Diagonal);
        assert!(p_diag.is_diagonal);
    }

    #[cfg(all(feature = "backend-faer", feature = "backend-krylov"))]
    #[test]
    fn auto_solve_handles_spd_budget_iterative_indefinite_fallback_and_unsymmetric() {
        // 1. Standard SPD -> direct faer_llt, no fallback.
        let spd = poisson_2d_spd(10, 10, MatrixStorage::SymmetricLower);
        let rhs = vec![1.0; spd.nrows()];
        let mut u = vec![0.0; spd.nrows()];
        let rep = auto_solve_csc(&spd, &rhs, &mut u, &SelectionHints::default()).unwrap();
        assert_eq!(rep.selected_solver_id, "solver.faer_llt");
        assert!(!rep.used_fallback);
        assert!(rep.backward_error < 1e-13);

        // 2. Tight memory budget -> routes directly to PCG + AMG!
        let mut u_amg = vec![0.0; spd.nrows()];
        let tight = SelectionHints {
            memory_budget_bytes: Some(128),
            ..SelectionHints::default()
        };
        let rep_amg = auto_solve_csc(&spd, &rhs, &mut u_amg, &tight).unwrap();
        assert_eq!(rep_amg.selected_solver_id, "solver.pcg");
        assert_eq!(rep_amg.selected_precond_id.as_deref(), Some(PRECOND_AMG_ID));
        assert!(!rep_amg.used_fallback);
        assert!(rep_amg.backward_error < 1e-8);
        for (a, b) in u.iter().zip(&u_amg) {
            assert!((a - b).abs() < 1e-7);
        }

        // 3. Deceptive positive-diagonal but numerically INDEFINITE matrix:
        //    A = [[1, 3], [3, 1]] has all diagonals > 0 (so classified as SymmetricPositiveCandidate),
        //    Cholesky fails on pivot 1 - 9 = -8 < 0, and auto_solve MUST automatically promote
        //    SymmetricLower -> General and fall back to faer_lu!
        let deceptive = CscMatrix::from_triplets(
            2,
            2,
            MatrixStorage::SymmetricLower,
            &[(0, 0, 1.0), (1, 0, 3.0), (1, 1, 1.0)],
        )
        .unwrap();
        let rhs_d = vec![4.0, 4.0]; // exact solution x = [1, 1]
        let mut u_d = vec![0.0; 2];
        let rep_d = auto_solve_csc(&deceptive, &rhs_d, &mut u_d, &SelectionHints::default()).unwrap();
        assert!(rep_d.used_fallback, "must fall back from Cholesky to LU");
        assert_eq!(rep_d.selected_solver_id, "solver.faer_lu");
        assert!(rep_d.attempts.len() >= 2);
        assert!(!rep_d.attempts[0].succeeded);
        assert!(rep_d.attempts.last().unwrap().succeeded);
        assert!((u_d[0] - 1.0).abs() < 1e-13);
        assert!((u_d[1] - 1.0).abs() < 1e-13);

        // 4. Saddle-point symmetric indefinite -> skips Cholesky, goes straight to faer_lu.
        let saddle = CscMatrix::from_triplets(
            3,
            3,
            MatrixStorage::SymmetricLower,
            &[(0, 0, 4.0), (1, 0, -1.0), (1, 1, 4.0), (2, 0, 1.0), (2, 1, -1.0)],
        )
        .unwrap();
        let rhs_s = vec![3.0, 3.0, 0.0];
        let mut u_s = vec![0.0; 3];
        let rep_s = auto_solve_csc(&saddle, &rhs_s, &mut u_s, &SelectionHints::default()).unwrap();
        assert_eq!(rep_s.selected_solver_id, "solver.faer_lu");
        assert!(!rep_s.used_fallback);
        assert!(rep_s.backward_error < 1e-13);

        // 5. Unsymmetric matrix -> routes straight to faer_lu (or GMRES when prefer_iterative=true).
        let unsym = CscMatrix::from_triplets(
            3,
            3,
            MatrixStorage::General,
            &[
                (0, 0, 4.0),
                (0, 1, -2.0),
                (1, 0, -0.5),
                (1, 1, 4.0),
                (1, 2, -2.0),
                (2, 1, -0.5),
                (2, 2, 4.0),
            ],
        )
        .unwrap();
        let rhs_u = vec![2.0, 1.5, 3.5];
        let mut u_u = vec![0.0; 3];
        let rep_u = auto_solve_csc(&unsym, &rhs_u, &mut u_u, &SelectionHints::default()).unwrap();
        assert_eq!(rep_u.selected_solver_id, "solver.faer_lu");
        assert!(!rep_u.used_fallback);

        let mut u_gmres = vec![0.0; 3];
        let rep_g = auto_solve_csc(
            &unsym,
            &rhs_u,
            &mut u_gmres,
            &SelectionHints {
                prefer_iterative: true,
                ..SelectionHints::default()
            },
        )
        .unwrap();
        assert_eq!(rep_g.selected_solver_id, "solver.gmres");
        assert!(!rep_g.used_fallback);
        for (a, b) in u_u.iter().zip(&u_gmres) {
            assert!((a - b).abs() < 1e-8);
        }
    }
}
