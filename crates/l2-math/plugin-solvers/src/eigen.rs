//! Generalized real symmetric eigensolvers (`solver.eigen.lanczos`, `solver.eigen.subspace`).
//!
//! Strictly quarantined behind Cargo feature `backend-faer`.
//!
//! ## Supported Generalized Eigenproblems
//! 1. **Normal Modes (`SOL 103`):**
//!    $$K \phi = \lambda M \phi, \qquad \lambda = \omega^2 = (2\pi f)^2$$
//!    where $K$ is symmetric positive semi-definite (may have up to 6 rigid-body zero modes)
//!    and $M$ is symmetric positive semi-definite (consistent or lumped, including zero-mass
//!    rotational DOFs).
//! 2. **Linear Buckling (`SOL 105`):**
//!    $$(K + \lambda K_g)\phi = 0 \iff K \phi = \lambda (-K_g) \phi$$
//!    where $K$ is symmetric positive definite (SPD) and $K_g$ is symmetric indefinite
//!    (supporting both positive compressive and negative tensile critical buckling loads).
//!
//! ## Core Numerical Design
//! - **Exact Shift-Invert Symmetry for Both Problems:**
//!   - `NormalModes`: $A_\sigma = K - \sigma M$, $T = A_\sigma^{-1} M$ is strictly
//!     $M$-self-adjoint ($\langle T x, y \rangle_M = \langle x, T y \rangle_M$). Starting and
//!     restart vectors are projected through $T$ into $\text{Range}(T) = A_\sigma^{-1}(\text{Range}(M))$,
//!     automatically performing exact Guyan/static condensation on zero-mass DOFs so $M$ is
//!     strictly positive definite on the entire Krylov subspace and infinite-frequency modes
//!     never pollute the basis.
//!   - `LinearBuckling`: $B = -K_g$, $A_\sigma = K - \sigma B = K + \sigma K_g$,
//!     $T = A_\sigma^{-1} B$ is strictly $K$-self-adjoint in the SPD $K$-inner product
//!     $\langle x, y \rangle_K = x^T K y$ for **every** real shift $\sigma$ (even when $A_\sigma$
//!     is indefinite!), because
//!     $$K (K - \sigma B)^{-1} B = B + \sigma B (K - \sigma B)^{-1} B$$
//!     is identically symmetric. This avoids all indefinite inner-product breakdowns and yields
//!     a 100% real symmetric projection for mixed-sign buckling spectra.
//! - **Full-Reorthogonalized Block Shift-Invert Lanczos with Thick Restart:**
//!   Uses default block size $b = 7$ (capturing all 6 rigid-body zero modes and repeated
//!   multiplicities up to 7 in a single Krylov sweep), double Modified Gram-Schmidt (DGKS)
//!   reorthogonalization against all basis vectors (eliminating ghost eigenvalues), automatic
//!   invariant-subspace deflation & fresh-direction injection, and dense symmetric EVD via
//!   `faer::linalg::evd::self_adjoint_evd`.
//! - **Bathe Shift-Invert Subspace Iteration (`SubspaceIterationSolver`):**
//!   Shares the same factorized shift-invert operator and $W$-orthonormalization primitives,
//!   providing an independent secondary algorithm for cross-verification.

use std::collections::BTreeSet;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};

use faer::diag::DiagMut;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{
    self_adjoint_evd, self_adjoint_evd_scratch, ComputeEigenvectors, SelfAdjointEvdParams,
};
use faer::{MatMut, MatRef, Par, Spec};
use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::{
    CommSideEffect, ExpectedDefiniteness, PluginDescriptor, PluginLifecycle, PrecondRequirement,
    SolverCapability, Symmetry, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult, Suggestion};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use kits::algebra::NumericFactor;
use serde::{Deserialize, Serialize};

use crate::faer_llt::{
    FaerLltConfig, FaerLltSolver, FaerNumericFactor, SupernodalMode, SOLVER_FAER_LLT_ID,
};
use crate::faer_lu::{FaerLuConfig, FaerLuNumericFactor, FaerLuSolver, SOLVER_FAER_LU_ID};

/// Canonical plugin slot name for generalized eigensolvers.
pub const EIGEN_SOLVER_SLOT: &str = "eigen_solver";

/// Canonical plugin identifier for the Block Shift-Invert Lanczos eigensolver.
pub const SOLVER_EIGEN_LANCZOS_ID: &str = "solver.eigen.lanczos";

/// Canonical plugin identifier for the Shift-Invert Subspace Iteration eigensolver.
pub const SOLVER_EIGEN_SUBSPACE_ID: &str = "solver.eigen.subspace";

/// Generalized real symmetric eigenproblem formulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EigenProblemKind {
    /// Normal modes (`SOL 103`): `K φ = λ M φ` (`λ = ω² = (2πf)²`), `K` symmetric PSD, `M` symmetric PSD.
    NormalModes,
    /// Linear buckling (`SOL 105`): `(K + λ K_g) φ = 0` (`K φ = -λ K_g φ`), `K` SPD, `K_g` symmetric indefinite.
    LinearBuckling,
}

/// Ordering / selection target for extracted eigenpairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EigenTarget {
    /// Smallest algebraic eigenvalue `λ` (default for `NormalModes` / NASTRAN `EIGRL`).
    SmallestAlgebraic,
    /// Smallest magnitude `|λ|` (default for `LinearBuckling` / NASTRAN `EIGB`).
    SmallestMagnitude,
    /// Closest to the shift `|λ - σ|`.
    ClosestToShift,
    /// Smallest strictly positive eigenvalue `λ > 0` (useful for compressive buckling loads).
    SmallestPositive,
}

/// Optional spectral search window (`[V1, V2]` in NASTRAN `EIGRL`/`EIGR`/`EIGB`).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum EigenWindow {
    /// No spectral bounds.
    #[default]
    Unbounded,
    /// Bounds directly on generalized eigenvalue `λ` (inclusive `[min, max]`).
    Eigenvalue { min: Option<f64>, max: Option<f64> },
    /// Bounds on natural frequency `f = sqrt(max(0, λ)) / (2π)` in Hz (`NormalModes`).
    FrequencyHz {
        min_hz: Option<f64>,
        max_hz: Option<f64>,
    },
}

impl EigenWindow {
    fn validate(&self, problem: EigenProblemKind) -> KernelResult<()> {
        match *self {
            Self::Unbounded => Ok(()),
            Self::Eigenvalue { min, max } => {
                if let Some(v) = min {
                    if !v.is_finite() {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::INVALID_ARGUMENT,
                            format!("EigenWindow::Eigenvalue min must be finite, got {v}"),
                        ));
                    }
                }
                if let Some(v) = max {
                    if !v.is_finite() {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::INVALID_ARGUMENT,
                            format!("EigenWindow::Eigenvalue max must be finite, got {v}"),
                        ));
                    }
                }
                if let (Some(lo), Some(hi)) = (min, max) {
                    if lo > hi {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::INVALID_ARGUMENT,
                            format!("EigenWindow::Eigenvalue min ({lo}) > max ({hi})"),
                        ));
                    }
                }
                Ok(())
            }
            Self::FrequencyHz { min_hz, max_hz } => {
                if problem != EigenProblemKind::NormalModes {
                    return Err(DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::INVALID_ARGUMENT,
                        "EigenWindow::FrequencyHz is only valid for EigenProblemKind::NormalModes",
                    ));
                }
                if let Some(v) = min_hz {
                    if !v.is_finite() || v < 0.0 {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::INVALID_ARGUMENT,
                            format!("EigenWindow::FrequencyHz min_hz must be finite and >= 0, got {v}"),
                        ));
                    }
                }
                if let Some(v) = max_hz {
                    if !v.is_finite() || v < 0.0 {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::INVALID_ARGUMENT,
                            format!("EigenWindow::FrequencyHz max_hz must be finite and >= 0, got {v}"),
                        ));
                    }
                }
                if let (Some(lo), Some(hi)) = (min_hz, max_hz) {
                    if lo > hi {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::INVALID_ARGUMENT,
                            format!("EigenWindow::FrequencyHz min_hz ({lo}) > max_hz ({hi})"),
                        ));
                    }
                }
                Ok(())
            }
        }
    }

    /// Converts window bounds to eigenvalue bounds `(min_lambda, max_lambda)`.
    fn eigenvalue_bounds(&self) -> (Option<f64>, Option<f64>) {
        match *self {
            Self::Unbounded => (None, None),
            Self::Eigenvalue { min, max } => (min, max),
            Self::FrequencyHz { min_hz, max_hz } => {
                let two_pi = 2.0 * PI;
                let lo = min_hz.map(|f| (two_pi * f).powi(2));
                let hi = max_hz.map(|f| (two_pi * f).powi(2));
                (lo, hi)
            }
        }
    }

    /// Returns `true` if `lambda` lies inside the configured window (accounting for tiny
    /// negative rounding noise on rigid-body zero modes when `min_hz == Some(0.0)`).
    fn contains(&self, lambda: f64, zero_mode_tol: f64) -> bool {
        match *self {
            Self::Unbounded => true,
            Self::Eigenvalue { min, max } => {
                let ge_min = match min {
                    Some(lo) => lambda >= lo - if lo == 0.0 { zero_mode_tol } else { 0.0 },
                    None => true,
                };
                let le_max = match max {
                    Some(hi) => lambda <= hi + if hi == 0.0 { zero_mode_tol } else { 0.0 },
                    None => true,
                };
                ge_min && le_max
            }
            Self::FrequencyHz { min_hz, max_hz } => {
                // Reject genuinely negative eigenvalues (non-physical/unstable) from frequency windows,
                // while mapping tiny numerical rigid-body zero noise (-zero_mode_tol..0) to 0.0 Hz.
                if lambda < -zero_mode_tol {
                    return false;
                }
                let f = lambda.max(0.0).sqrt() / (2.0 * PI);
                let ge_min = min_hz.is_none_or(|lo| f >= lo);
                let le_max = max_hz.is_none_or(|hi| f <= hi);
                ge_min && le_max
            }
        }
    }

    fn has_upper_bound(&self) -> bool {
        match *self {
            Self::Unbounded => false,
            Self::Eigenvalue { max, .. } => max.is_some(),
            Self::FrequencyHz { max_hz, .. } => max_hz.is_some(),
        }
    }
}

/// Eigenvector normalization convention (`NORM` in NASTRAN `EIGRL`/`EIGR`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum EigenNormalization {
    /// `φ^T M φ = 1` for `NormalModes`; `φ^T K φ = 1` for `LinearBuckling`.
    #[default]
    MassNormalized,
    /// `max_i |φ_i| = 1`, with deterministic positive sign on the first max-magnitude entry.
    MaxNormalized,
    /// `||φ||_2 = 1`, with deterministic positive sign on the first max-magnitude entry.
    UnitEuclidean,
}

/// Configuration for `ShiftInvertLanczosSolver` and `SubspaceIterationSolver`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EigenConfig {
    /// Generalized eigenproblem formulation (`NormalModes` or `LinearBuckling`).
    pub problem: EigenProblemKind,
    /// Number of eigenmodes requested (`ND`). If `None`, extracts all modes inside a bounded `window`.
    pub num_modes: Option<usize>,
    /// Optional explicit spectral shift `σ`. When `None`, selects a scale-aware automatic shift
    /// (`σ < 0` for `NormalModes` to handle singular/free-free `K`; `σ = 0` for `LinearBuckling`).
    pub shift: Option<f64>,
    /// Ordering / selection target (`None` defaults to `SmallestAlgebraic` for `NormalModes` and
    /// `SmallestMagnitude` for `LinearBuckling`).
    pub target: Option<EigenTarget>,
    /// Optional eigenvalue or frequency search window (`[V1, V2]`).
    pub window: EigenWindow,
    /// Eigenvector normalization mode (`MassNormalized`, `MaxNormalized`, or `UnitEuclidean`).
    pub normalization: EigenNormalization,
    /// Convergence tolerance on per-mode normalized residual (default `1e-10`).
    pub tol: f64,
    /// Block size for Block Shift-Invert Lanczos (`None` defaults to `7`, safeguarding 6 rigid-body modes).
    pub block_size: Option<usize>,
    /// Maximum Krylov subspace dimension before Thick Restart (`None` = automatic).
    pub subspace_dim: Option<usize>,
    /// Maximum number of Thick Restarts (Lanczos) or sweeps (Subspace Iteration).
    pub max_restarts: usize,
    /// Symmetry check tolerance for `MatrixStorage::General` inputs.
    pub symmetry_tol: f64,
    /// Forces deterministic `Par::Seq` execution across sparse solves and dense EVD.
    pub deterministic: bool,
    /// Thread budget (`>= 1`).
    pub thread_budget: usize,
    /// When `true` (default), fails with `ErrorCode::NUMERICAL_FAILURE` if any requested mode
    /// does not reach `tol` within `max_restarts`.
    pub require_convergence: bool,
}

impl Default for EigenConfig {
    fn default() -> Self {
        Self::normal_modes(10)
    }
}

impl EigenConfig {
    /// Convenience constructor for `SOL 103` Normal Modes (`K φ = λ M φ`).
    pub fn normal_modes(num_modes: usize) -> Self {
        Self {
            problem: EigenProblemKind::NormalModes,
            num_modes: Some(num_modes),
            shift: None,
            target: None,
            window: EigenWindow::Unbounded,
            normalization: EigenNormalization::MassNormalized,
            tol: 1e-10,
            block_size: None,
            subspace_dim: None,
            max_restarts: 60,
            symmetry_tol: 1e-12,
            deterministic: true,
            thread_budget: 1,
            require_convergence: true,
        }
    }

    /// Convenience constructor for `SOL 105` Linear Buckling (`(K + λ K_g) φ = 0`).
    pub fn linear_buckling(num_modes: usize) -> Self {
        Self {
            problem: EigenProblemKind::LinearBuckling,
            num_modes: Some(num_modes),
            shift: None,
            target: None,
            window: EigenWindow::Unbounded,
            normalization: EigenNormalization::MaxNormalized,
            tol: 1e-10,
            block_size: None,
            subspace_dim: None,
            max_restarts: 60,
            symmetry_tol: 1e-12,
            deterministic: true,
            thread_budget: 1,
            require_convergence: true,
        }
    }

    pub fn with_shift(mut self, shift: f64) -> Self {
        self.shift = Some(shift);
        self
    }

    pub fn with_window(mut self, window: EigenWindow) -> Self {
        self.window = window;
        self
    }

    pub fn with_num_modes(mut self, num_modes: Option<usize>) -> Self {
        self.num_modes = num_modes;
        self
    }

    pub fn with_target(mut self, target: EigenTarget) -> Self {
        self.target = Some(target);
        self
    }

    pub fn with_normalization(mut self, normalization: EigenNormalization) -> Self {
        self.normalization = normalization;
        self
    }

    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    pub fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = Some(block_size);
        self
    }

    pub fn with_subspace_dim(mut self, subspace_dim: usize) -> Self {
        self.subspace_dim = Some(subspace_dim);
        self
    }

    pub fn with_max_restarts(mut self, max_restarts: usize) -> Self {
        self.max_restarts = max_restarts;
        self
    }

    pub fn with_require_convergence(mut self, require_convergence: bool) -> Self {
        self.require_convergence = require_convergence;
        self
    }

    pub fn effective_target(&self) -> EigenTarget {
        self.target.unwrap_or(match self.problem {
            EigenProblemKind::NormalModes => EigenTarget::SmallestAlgebraic,
            EigenProblemKind::LinearBuckling => EigenTarget::SmallestMagnitude,
        })
    }

    pub fn effective_par(&self) -> Par {
        if self.deterministic || self.thread_budget <= 1 {
            Par::Seq
        } else {
            Par::rayon(self.thread_budget)
        }
    }

    pub fn validate(&self) -> KernelResult<()> {
        self.window.validate(self.problem)?;
        if self.num_modes.is_none() && !self.window.has_upper_bound() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "EigenConfig requires either num_modes = Some(k) or an upper-bounded EigenWindow",
            ));
        }
        if let Some(s) = self.shift {
            if !s.is_finite() {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("EigenConfig shift must be finite, got {s}"),
                ));
            }
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("EigenConfig tol must be finite and > 0, got {}", self.tol),
            ));
        }
        if let Some(b) = self.block_size {
            if b == 0 {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    "EigenConfig block_size must be >= 1",
                ));
            }
        }
        if let Some(m) = self.subspace_dim {
            if m == 0 {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    "EigenConfig subspace_dim must be >= 1",
                ));
            }
        }
        if self.max_restarts == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "EigenConfig max_restarts must be >= 1",
            ));
        }
        if !self.symmetry_tol.is_finite() || self.symmetry_tol < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "EigenConfig symmetry_tol must be finite and >= 0, got {}",
                    self.symmetry_tol
                ),
            ));
        }
        if self.thread_budget == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::BUDGET,
                ErrorCode::INVALID_ARGUMENT,
                "EigenConfig thread_budget must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Single extracted generalized eigenmode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EigenMode {
    /// Generalized eigenvalue `λ` (`ω²` for `NormalModes`; critical load factor for `LinearBuckling`).
    pub eigenvalue: f64,
    /// Natural frequency `f = sqrt(max(0, λ)) / (2π)` in Hz (`0.0` for `LinearBuckling`).
    pub frequency_hz: f64,
    /// Normalized eigenvector `φ` of length `n`.
    pub eigenvector: Vec<f64>,
    /// Per-mode normalized residual `||K φ - λ B φ||_2 / (||K φ||_2 + |λ| ||B φ||_2 + 1e-30)`
    /// (falling back to scale-normalized backward error on exact rigid-body zero modes to avoid `0/0`).
    pub residual: f64,
    /// Wilkinson/Tisseur generalized backward error `||K φ - λ B φ||_2 / ((||K||_inf + |λ| ||B||_inf) ||φ||_2 + 1e-30)`.
    pub backward_error: f64,
    /// Inner-product norm `φ^T M φ` (`NormalModes`) or `φ^T K φ` (`LinearBuckling`) of the returned eigenvector.
    pub generalized_norm: f64,
}

/// Numerical telemetry returned alongside an `EigenSolution`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EigenStats {
    pub problem: EigenProblemKind,
    pub dim: usize,
    pub shift_used: f64,
    pub factorization_backend: String,
    pub converged: bool,
    pub restarts: usize,
    pub matvecs: usize,
    pub linear_solves: usize,
    pub max_subspace_reached: usize,
    pub max_residual: f64,
    /// `max_{i, j} |φ_i^T W φ_j - δ_ij|` measured on the converged `W`-orthonormal modal basis
    /// (`W = M` for `NormalModes`, `W = K` for `LinearBuckling`).
    pub max_orthogonality_error: f64,
}

/// Complete output of a generalized eigensolve.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EigenSolution {
    pub modes: Vec<EigenMode>,
    pub stats: EigenStats,
}

/// Unified generalized real symmetric eigensolver trait.
pub trait EigenSolver: Send + Sync {
    fn descriptor(&self) -> PluginDescriptor;

    /// Solves the generalized eigenproblem `(K, B)` according to `config`:
    /// - For `EigenProblemKind::NormalModes`: `b` is the mass matrix `M` (`K φ = λ M φ`).
    /// - For `EigenProblemKind::LinearBuckling`: `b` is the geometric stiffness matrix `K_g` (`(K + λ K_g) φ = 0`).
    fn solve(&self, k: &CscMatrix, b: &CscMatrix, config: &EigenConfig) -> KernelResult<EigenSolution>;
}

fn make_eigen_descriptor(id: &str, description: &str) -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        id,
        EIGEN_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        description,
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "problem": { "type": "string", "enum": ["NormalModes", "LinearBuckling"], "default": "NormalModes" },
            "num_modes": { "type": ["integer", "null"], "minimum": 0, "default": 10 },
            "shift": { "type": ["number", "null"], "default": null },
            "tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-10 },
            "block_size": { "type": ["integer", "null"], "minimum": 1, "default": 7 },
            "subspace_dim": { "type": ["integer", "null"], "minimum": 1, "default": null },
            "max_restarts": { "type": "integer", "minimum": 1, "default": 60 },
            "deterministic": { "type": "boolean", "default": true },
            "thread_budget": { "type": "integer", "minimum": 1, "default": 1 }
        },
        "additionalProperties": false
    });
    desc.provides = vec![EIGEN_SOLVER_SLOT.to_string(), id.to_string()];
    desc.requires = vec![SOLVER_FAER_LU_ID.to_string()];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::from(["eigen_solution".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc.solver_capability = Some(SolverCapability {
        supported_symmetries: vec![Symmetry::Symmetric],
        supported_definiteness: vec![
            ExpectedDefiniteness::PositiveDefinite,
            ExpectedDefiniteness::PositiveSemiDefinite,
            ExpectedDefiniteness::Indefinite,
        ],
        supports_partial_pivoting: true,
        supports_block_2x2_pivoting: false,
        required_precond: PrecondRequirement::None,
        supported_storages: vec![
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ],
        supported_devices: vec![DeviceKind::Cpu],
        is_iterative: true,
    });
    desc
}

/// Static `PluginDescriptor` for `solver.eigen.lanczos`.
pub fn eigen_lanczos_descriptor() -> PluginDescriptor {
    make_eigen_descriptor(
        SOLVER_EIGEN_LANCZOS_ID,
        "Full-reorthogonalized Block Shift-Invert Lanczos generalized real symmetric eigensolver (SOL 103 normal modes & SOL 105 linear buckling)",
    )
}

/// Static `PluginDescriptor` for `solver.eigen.subspace`.
pub fn eigen_subspace_descriptor() -> PluginDescriptor {
    make_eigen_descriptor(
        SOLVER_EIGEN_SUBSPACE_ID,
        "Bathe Shift-Invert Subspace Iteration generalized real symmetric eigensolver (SOL 103 normal modes & SOL 105 linear buckling)",
    )
}

/// Full-reorthogonalized Block Shift-Invert Lanczos eigensolver with Thick Restart.
#[derive(Debug, Default, Clone, Copy)]
pub struct ShiftInvertLanczosSolver;

impl ShiftInvertLanczosSolver {
    pub fn new() -> Self {
        Self
    }

    /// Solves the generalized symmetric eigenproblem `(K, B)` using Block Shift-Invert Lanczos.
    pub fn solve(
        &self,
        k: &CscMatrix,
        b: &CscMatrix,
        config: &EigenConfig,
    ) -> KernelResult<EigenSolution> {
        solve_block_lanczos(k, b, config)
    }

    /// Convenience entry point for `SOL 103` Normal Modes (`K φ = λ M φ`).
    pub fn solve_modes(
        &self,
        k: &CscMatrix,
        m: &CscMatrix,
        config: &EigenConfig,
    ) -> KernelResult<EigenSolution> {
        let mut cfg = config.clone();
        cfg.problem = EigenProblemKind::NormalModes;
        solve_block_lanczos(k, m, &cfg)
    }

    /// Convenience entry point for `SOL 105` Linear Buckling (`(K + λ K_g) φ = 0`).
    pub fn solve_buckling(
        &self,
        k: &CscMatrix,
        k_g: &CscMatrix,
        config: &EigenConfig,
    ) -> KernelResult<EigenSolution> {
        let mut cfg = config.clone();
        cfg.problem = EigenProblemKind::LinearBuckling;
        solve_block_lanczos(k, k_g, &cfg)
    }
}

impl EigenSolver for ShiftInvertLanczosSolver {
    fn descriptor(&self) -> PluginDescriptor {
        eigen_lanczos_descriptor()
    }

    fn solve(
        &self,
        k: &CscMatrix,
        b: &CscMatrix,
        config: &EigenConfig,
    ) -> KernelResult<EigenSolution> {
        ShiftInvertLanczosSolver::solve(self, k, b, config)
    }
}

/// Bathe Shift-Invert Subspace Iteration generalized real symmetric eigensolver.
#[derive(Debug, Default, Clone, Copy)]
pub struct SubspaceIterationSolver;

impl SubspaceIterationSolver {
    pub fn new() -> Self {
        Self
    }

    /// Solves the generalized symmetric eigenproblem `(K, B)` using Shift-Invert Subspace Iteration.
    pub fn solve(
        &self,
        k: &CscMatrix,
        b: &CscMatrix,
        config: &EigenConfig,
    ) -> KernelResult<EigenSolution> {
        solve_subspace_iteration(k, b, config)
    }
}

impl EigenSolver for SubspaceIterationSolver {
    fn descriptor(&self) -> PluginDescriptor {
        eigen_subspace_descriptor()
    }

    fn solve(
        &self,
        k: &CscMatrix,
        b: &CscMatrix,
        config: &EigenConfig,
    ) -> KernelResult<EigenSolution> {
        SubspaceIterationSolver::solve(self, k, b, config)
    }
}

// ============================================================================
// Internal linear algebra & shift-invert operator primitives
// ============================================================================

/// Deterministic SplitMix64 PRNG for repeatable, non-symmetric starting vectors.
struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1.0, 1.0]`.
    fn next_f64_signed(&mut self) -> f64 {
        // Top 53 bits mapped to [0, 1), then to [-1, 1).
        let bits = self.next_u64() >> 11;
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    fn random_vec(&mut self, n: usize) -> Vec<f64> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(self.next_f64_signed());
        }
        v
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

#[inline]
fn norm2(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

#[inline]
fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    debug_assert_eq!(y.len(), x.len());
    if alpha == 0.0 {
        return;
    }
    for i in 0..y.len() {
        y[i] += alpha * x[i];
    }
}

#[inline]
fn scale_in_place(x: &mut [f64], s: f64) {
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// Validates square CPU CSC matrix, finiteness, and symmetry (when `General`).
fn validate_symmetric_matrix(
    mat: &CscMatrix,
    name: &str,
    symmetry_tol: f64,
) -> KernelResult<()> {
    if mat.device() != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!("EigenSolver requires CPU storage for {name}, got {:?}", mat.device()),
        ));
    }
    if mat.nrows() != mat.ncols() {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "EigenSolver requires square {name}, got {}x{}",
                mat.nrows(),
                mat.ncols()
            ),
        ));
    }
    if let Some((idx, &val)) = mat.values().iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("Non-finite entry ({val}) in {name} at value index {idx}"),
        )
        .with_context_usize("value_index", idx));
    }
    if mat.storage() == MatrixStorage::General && mat.nrows() > 0 {
        let csr = mat.to_csr()?;
        let n = mat.nrows();
        let csc_ptrs = mat.col_ptrs();
        let csc_rows = mat.row_indices();
        let csc_vals = mat.values();
        let csr_ptrs = csr.row_ptrs();
        let csr_cols = csr.col_indices();
        let csr_vals = csr.values();

        for i in 0..n {
            let mut p = csc_ptrs[i];
            let p_end = csc_ptrs[i + 1];
            let mut q = csr_ptrs[i];
            let q_end = csr_ptrs[i + 1];
            while p < p_end || q < q_end {
                let (j, a_ji, a_ij) = if p < p_end && (q >= q_end || csc_rows[p] < csr_cols[q]) {
                    let row = csc_rows[p];
                    let val = csc_vals[p];
                    p += 1;
                    (row, val, 0.0)
                } else if q < q_end && (p >= p_end || csr_cols[q] < csc_rows[p]) {
                    let col = csr_cols[q];
                    let val = csr_vals[q];
                    q += 1;
                    (col, 0.0, val)
                } else {
                    let idx = csc_rows[p];
                    let v1 = csc_vals[p];
                    let v2 = csr_vals[q];
                    p += 1;
                    q += 1;
                    (idx, v1, v2)
                };
                let diff = (a_ji - a_ij).abs();
                let limit = symmetry_tol * (1.0 + a_ji.abs().max(a_ij.abs()));
                if diff > limit {
                    return Err(DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::CAPABILITY_MISMATCH,
                        format!(
                            "EigenSolver requires symmetric {name}: entry ({j}, {i}) = {a_ji} != ({i}, {j}) = {a_ij} (diff {diff:.3e} > tol {limit:.3e})"
                        ),
                    )
                    .with_context_usize("row", j)
                    .with_context_usize("col", i));
                }
            }
        }
    }
    Ok(())
}

/// Forms `alpha * A + beta * B` as a sorted `MatrixStorage::General` `CscMatrix` in `O(nnz(A) + nnz(B))`.
fn linear_combine_general(
    a: &CscMatrix,
    alpha: f64,
    b: &CscMatrix,
    beta: f64,
) -> KernelResult<CscMatrix> {
    let n = a.nrows();
    debug_assert_eq!(n, b.nrows());
    let a_gen = a.expand_to_general()?;
    let b_gen = b.expand_to_general()?;

    let mut col_ptrs = Vec::with_capacity(n + 1);
    let mut row_indices = Vec::with_capacity(a_gen.nnz().max(b_gen.nnz()));
    let mut values = Vec::with_capacity(a_gen.nnz().max(b_gen.nnz()));
    col_ptrs.push(0);

    let ap = a_gen.col_ptrs();
    let ar = a_gen.row_indices();
    let av = a_gen.values();
    let bp = b_gen.col_ptrs();
    let br = b_gen.row_indices();
    let bv = b_gen.values();

    for col in 0..n {
        let mut i = ap[col];
        let i_end = ap[col + 1];
        let mut j = bp[col];
        let j_end = bp[col + 1];

        while i < i_end || j < j_end {
            let (row, val) = if i < i_end && (j >= j_end || ar[i] < br[j]) {
                let r = ar[i];
                let v = alpha * av[i];
                i += 1;
                (r, v)
            } else if j < j_end && (i >= i_end || br[j] < ar[i]) {
                let r = br[j];
                let v = beta * bv[j];
                j += 1;
                (r, v)
            } else {
                let r = ar[i];
                let v = alpha * av[i] + beta * bv[j];
                i += 1;
                j += 1;
                (r, v)
            };
            if val != 0.0 || row == col {
                row_indices.push(row);
                values.push(val);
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

/// Active sparse direct factorization holding either `FaerLlt` (SPD) or `FaerLu` (general/indefinite).
enum ShiftedFactor {
    Llt(FaerNumericFactor),
    Lu(FaerLuNumericFactor),
}

impl ShiftedFactor {
    fn backend_id(&self) -> &'static str {
        match self {
            Self::Llt(_) => SOLVER_FAER_LLT_ID,
            Self::Lu(_) => SOLVER_FAER_LU_ID,
        }
    }

    fn solve_multi(&self, rhs_cols: &[&[f64]], out_cols: &mut [&mut [f64]]) -> KernelResult<()> {
        match self {
            Self::Llt(f) => f.solve_multi(rhs_cols, out_cols),
            Self::Lu(f) => f.solve_multi(rhs_cols, out_cols),
        }
    }
}

/// Factorizes `A_sigma` once, trying Cholesky (`FaerLlt`) when `try_llt` is `true` and
/// falling back cleanly to partial-pivoting LU (`FaerLu`) when indefinite.
fn factorize_shifted_matrix(
    a_sigma_general: &CscMatrix,
    try_llt: bool,
    config: &EigenConfig,
) -> KernelResult<ShiftedFactor> {
    let pat = a_sigma_general.pattern();
    let vc = VersionChain::new();
    let pv = vc.pattern;
    let nv = vc.numeric;

    if try_llt {
        let llt = FaerLltSolver::new(FaerLltConfig {
            deterministic: config.deterministic,
            thread_budget: config.thread_budget,
            supernodal_mode: SupernodalMode::Auto,
            symmetry_tol: config.symmetry_tol,
            ..FaerLltConfig::default()
        })?;
        if let Ok(sym) = llt.analyze_typed(&pat, pv) {
            if let Ok(num) = llt.factorize_typed(&sym, a_sigma_general, nv) {
                return Ok(ShiftedFactor::Llt(num));
            }
        }
    }

    let lu = FaerLuSolver::new(FaerLuConfig {
        deterministic: config.deterministic,
        thread_budget: config.thread_budget,
        supernodal_mode: SupernodalMode::Auto,
        singularity_residual_tol: 1e-6,
        ..FaerLuConfig::default()
    })?;
    let sym = lu.analyze_typed(&pat, pv)?;
    let num = lu.factorize_typed(&sym, a_sigma_general, nv)?;
    Ok(ShiftedFactor::Lu(num))
}

/// Shift-invert operator `T = A_sigma^{-1} B_eff` with inner-product matrix `W`.
///
/// - `NormalModes`: `B_eff = M`, `A_sigma = K - σ M`, `W = M` (PSD; strictly SPD on `Range(T)`).
/// - `LinearBuckling`: `B_eff = -K_g`, `A_sigma = K + σ K_g`, `W = K` (SPD).
struct ShiftInvertOperator<'a> {
    k: &'a CscMatrix,
    b_raw: &'a CscMatrix,
    problem: EigenProblemKind,
    sigma: f64,
    factor: ShiftedFactor,
    k_norm_inf: f64,
    b_norm_inf: f64,
    w_norm_inf: f64,
    matvecs: AtomicUsize,
    linear_solves: AtomicUsize,
}

impl<'a> ShiftInvertOperator<'a> {
    fn build(
        k: &'a CscMatrix,
        b_raw: &'a CscMatrix,
        config: &EigenConfig,
    ) -> KernelResult<Self> {
        let k_norm_inf = k.norm_inf();
        let b_norm_inf = b_raw.norm_inf();

        if b_norm_inf == 0.0 {
            let label = match config.problem {
                EigenProblemKind::NormalModes => "mass matrix M",
                EigenProblemKind::LinearBuckling => "geometric stiffness matrix K_g",
            };
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!("EigenSolver: {label} is identically zero; no finite eigenvalues exist"),
            ));
        }

        // For LinearBuckling at sigma == 0, K must be SPD (verify directly via LLT).
        // For LinearBuckling at sigma != 0, K must still be SPD for the K-inner product;
        // we enforce positivity during K-orthonormalization.
        let (initial_sigma, auto_shift) = match config.shift {
            Some(s) => (s, false),
            None => (choose_automatic_shift(k_norm_inf, b_norm_inf, config), true),
        };

        let mut sigma = initial_sigma;
        let max_attempts = if auto_shift { 4 } else { 1 };
        let mut last_err: Option<DiagnosticError> = None;

        for attempt in 0..max_attempts {
            let a_sigma = match config.problem {
                EigenProblemKind::NormalModes => {
                    if sigma == 0.0 {
                        k.expand_to_general()?
                    } else {
                        linear_combine_general(k, 1.0, b_raw, -sigma)?
                    }
                }
                EigenProblemKind::LinearBuckling => {
                    if sigma == 0.0 {
                        k.expand_to_general()?
                    } else {
                        // A_sigma = K - sigma * (-K_g) = K + sigma * K_g
                        linear_combine_general(k, 1.0, b_raw, sigma)?
                    }
                }
            };

            let try_llt = match config.problem {
                EigenProblemKind::NormalModes => sigma <= 0.0,
                EigenProblemKind::LinearBuckling => sigma == 0.0,
            };

            // For LinearBuckling with sigma == 0, enforce strict SPD on K via FaerLlt first.
            if config.problem == EigenProblemKind::LinearBuckling && sigma == 0.0 {
                let llt = FaerLltSolver::new(FaerLltConfig {
                    deterministic: config.deterministic,
                    thread_budget: config.thread_budget,
                    supernodal_mode: SupernodalMode::Auto,
                    symmetry_tol: config.symmetry_tol,
                    ..FaerLltConfig::default()
                })?;
                let pat = a_sigma.pattern();
                let vc = VersionChain::new();
                let pv = vc.pattern;
                let nv = vc.numeric;
                let sym = llt.analyze_typed(&pat, pv)?;
                match llt.factorize_typed(&sym, &a_sigma, nv) {
                    Ok(num) => {
                        return Ok(Self {
                            k,
                            b_raw,
                            problem: config.problem,
                            sigma,
                            factor: ShiftedFactor::Llt(num),
                            k_norm_inf,
                            b_norm_inf,
                            w_norm_inf: k_norm_inf,
                            matvecs: AtomicUsize::new(0),
                            linear_solves: AtomicUsize::new(0),
                        });
                    }
                    Err(e) => {
                        return Err(e.with_suggestion(Suggestion::new(
                            "verify_stiffness_spd",
                            "Linear buckling (SOL 105) requires an SPD stiffness matrix K; ensure rigid-body modes are constrained by SPCs",
                        )));
                    }
                }
            }

            match factorize_shifted_matrix(&a_sigma, try_llt, config) {
                Ok(factor) => {
                    let w_norm_inf = match config.problem {
                        EigenProblemKind::NormalModes => b_norm_inf,
                        EigenProblemKind::LinearBuckling => k_norm_inf,
                    };
                    return Ok(Self {
                        k,
                        b_raw,
                        problem: config.problem,
                        sigma,
                        factor,
                        k_norm_inf,
                        b_norm_inf,
                        w_norm_inf,
                        matvecs: AtomicUsize::new(0),
                        linear_solves: AtomicUsize::new(0),
                    });
                }
                Err(e) => {
                    last_err = Some(e);
                    if attempt + 1 < max_attempts {
                        // Perturb automatic shift away from an exact eigenvalue / singularity.
                        let scale = if b_norm_inf > 0.0 && k_norm_inf > 0.0 {
                            (k_norm_inf / b_norm_inf).max(1.0)
                        } else {
                            1.0
                        };
                        let delta =
                            (1e-3 * scale.min(1.0)).max(1e-5 * scale) * ((attempt + 2) as f64);
                        sigma = if sigma <= 0.0 {
                            sigma - delta
                        } else {
                            sigma + delta
                        };
                    }
                }
            }
        }

        let err = last_err.unwrap_or_else(|| {
            DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                "Failed to factorize shifted matrix A_sigma",
            )
        });
        Err(err.with_suggestion(Suggestion::new(
            "adjust_shift",
            "Shifted matrix A_sigma = K - sigma * B is singular (shift may equal an eigenvalue or K has rigid-body modes); use a negative shift or shift: None",
        )))
    }

    #[inline]
    fn dim(&self) -> usize {
        self.k.nrows()
    }

    /// Computes `y = B_eff * x`, where `B_eff = M` (`NormalModes`) or `B_eff = -K_g` (`LinearBuckling`).
    fn apply_b_eff(&self, x: &[f64], y: &mut [f64]) -> KernelResult<()> {
        self.b_raw.spmv(x, y)?;
        self.matvecs.fetch_add(1, Ordering::Relaxed);
        if self.problem == EigenProblemKind::LinearBuckling {
            for v in y.iter_mut() {
                *v = -*v;
            }
        }
        Ok(())
    }

    /// Computes `y = K * x`.
    fn apply_k(&self, x: &[f64], y: &mut [f64]) -> KernelResult<()> {
        self.k.spmv(x, y)?;
        self.matvecs.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Computes `y = W * x`, where `W = M` (`NormalModes`) or `W = K` (`LinearBuckling`).
    fn apply_w(&self, x: &[f64], y: &mut [f64]) -> KernelResult<()> {
        match self.problem {
            EigenProblemKind::NormalModes => self.b_raw.spmv(x, y)?,
            EigenProblemKind::LinearBuckling => self.k.spmv(x, y)?,
        }
        self.matvecs.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Applies the shift-invert operator `T V = A_sigma^{-1} (B_eff V)` to a block of vectors.
    fn apply_t_multi(&self, inputs: &[Vec<f64>]) -> KernelResult<Vec<Vec<f64>>> {
        let n = self.dim();
        let ncols = inputs.len();
        if ncols == 0 {
            return Ok(Vec::new());
        }

        let mut rhs_storage: Vec<Vec<f64>> = Vec::with_capacity(ncols);
        for x in inputs {
            let mut y = vec![0.0; n];
            self.apply_b_eff(x, &mut y)?;
            rhs_storage.push(y);
        }

        let mut out_storage: Vec<Vec<f64>> = (0..ncols).map(|_| vec![0.0; n]).collect();
        let rhs_refs: Vec<&[f64]> = rhs_storage.iter().map(|v| v.as_slice()).collect();
        let mut out_refs: Vec<&mut [f64]> =
            out_storage.iter_mut().map(|v| v.as_mut_slice()).collect();

        self.factor.solve_multi(&rhs_refs, &mut out_refs)?;
        self.linear_solves.fetch_add(ncols, Ordering::Relaxed);
        Ok(out_storage)
    }

    /// Characteristic zero-mode eigenvalue tolerance used for window checks and rigid-body guards.
    fn zero_mode_tol(&self) -> f64 {
        let scale = if self.b_norm_inf > 0.0 && self.k_norm_inf > 0.0 {
            self.k_norm_inf / self.b_norm_inf
        } else {
            1.0
        };
        1e-9 * scale.max(1.0)
    }
}

fn choose_automatic_shift(k_norm: f64, b_norm: f64, config: &EigenConfig) -> f64 {
    match config.problem {
        EigenProblemKind::LinearBuckling => {
            let (lo, hi) = config.window.eigenvalue_bounds();
            match (lo, hi) {
                (Some(a), Some(b)) if a > 0.0 && b > a => 0.5 * (a + b),
                (Some(a), Some(b)) if b < 0.0 && b > a => 0.5 * (a + b),
                _ => 0.0,
            }
        }
        EigenProblemKind::NormalModes => {
            let lambda_scale = if k_norm > 0.0 && b_norm > 0.0 {
                k_norm / b_norm
            } else {
                1.0
            };
            let (lo, hi) = config.window.eigenvalue_bounds();
            match (lo, hi) {
                (Some(a), Some(b)) if a > 0.0 && b > a => {
                    // Interior frequency/eigenvalue band: shift to band midpoint so all band modes
                    // have the largest |theta|.
                    0.5 * (a + b)
                }
                (Some(a), None) if a > 0.0 => {
                    // Lower-bounded open search above a > 0: shift slightly below a.
                    a * (1.0 - 1e-3)
                }
                _ => {
                    // Default lowest-mode / free-free search: scale-aware small negative shift so
                    // K - sigma*M is strictly SPD even with 6 rigid-body zero modes, while keeping
                    // sharp shift-invert separation on slender structures (Krylov-Schur locking
                    // deflates rigid-body modes out of the active EVD subblock).
                    if k_norm == 0.0 {
                        -1.0
                    } else {
                        -(1e-3 * lambda_scale.min(1.0)).max(1e-5 * lambda_scale)
                    }
                }
            }
        }
    }
}

/// Solves an `m x m` dense real symmetric eigenproblem `H Y = Y diag(theta)` via `faer`.
/// Returns `(eigenvalues_ascending, eigenvectors_col_major)`.
fn dense_symmetric_evd(h_col_major: &[f64], m: usize, par: Par) -> KernelResult<(Vec<f64>, Vec<f64>)> {
    if m == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let a_ref = MatRef::from_column_major_slice(h_col_major, m, m);
    let mut eigvals = vec![0.0_f64; m];
    let mut eigvecs = vec![0.0_f64; m * m];
    let s_mut = DiagMut::from_slice_mut(&mut eigvals);
    let u_mut = MatMut::from_column_major_slice_mut(&mut eigvecs, m, m);
    let params: Spec<SelfAdjointEvdParams, f64> = Spec::new(faer::auto!(f64));
    let req = self_adjoint_evd_scratch::<f64>(m, ComputeEigenvectors::Yes, par, params);
    let mut mem = MemBuffer::new(req);
    let stack = MemStack::new(&mut mem);
    self_adjoint_evd(a_ref, s_mut, Some(u_mut), par, stack, params).map_err(|e| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!("faer dense self_adjoint_evd failed on {m}x{m} projected matrix: {e:?}"),
        )
    })?;
    Ok((eigvals, eigvecs))
}

/// Checks that `W` is not genuinely indefinite on vector `v` and returns its `W`-norm squared.
fn check_w_norm_sq(
    op: &ShiftInvertOperator<'_>,
    v: &[f64],
    wv: &[f64],
) -> KernelResult<f64> {
    let norm_sq = dot(v, wv);
    let v_n2 = norm2(v);
    let neg_tol = 1e-10 * op.w_norm_inf * v_n2 * v_n2;
    if norm_sq < -neg_tol {
        let msg = match op.problem {
            EigenProblemKind::NormalModes => format!(
                "Mass matrix M is indefinite (v^T M v = {norm_sq:.3e} < 0); NormalModes requires symmetric PSD M"
            ),
            EigenProblemKind::LinearBuckling => format!(
                "Stiffness matrix K is not positive definite (v^T K v = {norm_sq:.3e} < 0); LinearBuckling requires SPD K"
            ),
        };
        let mut err = DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::NUMERICAL_FAILURE, msg);
        if op.problem == EigenProblemKind::NormalModes {
            err = err.with_suggestion(Suggestion::new(
                "use_linear_buckling",
                "If the RHS matrix is symmetric indefinite (e.g. geometric stiffness K_g), use EigenProblemKind::LinearBuckling",
            ));
        }
        return Err(err);
    }
    Ok(norm_sq)
}

/// Projects fresh random vectors through `T` and `W`-orthonormalizes them against `q_vecs`/`wq_vecs`
/// to produce up to `count` new `W`-orthonormal basis vectors.
fn generate_fresh_w_orthonormal_block(
    op: &ShiftInvertOperator<'_>,
    rng: &mut DeterministicRng,
    q_vecs: &[Vec<f64>],
    wq_vecs: &[Vec<f64>],
    count: usize,
) -> KernelResult<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
    let n = op.dim();
    let mut out_q: Vec<Vec<f64>> = Vec::with_capacity(count);
    let mut out_wq: Vec<Vec<f64>> = Vec::with_capacity(count);
    if count == 0 {
        return Ok((out_q, out_wq));
    }

    // Try up to 2 batches so we robustly discover any remaining directions in Range(T)
    // while terminating quickly once full rank(W) is spanned.
    for batch in 0..2 {
        let remaining = count - out_q.len();
        if remaining == 0 {
            break;
        }
        let trial_count = if batch == 0 {
            remaining
        } else {
            remaining.min(4)
        };
        let seeds: Vec<Vec<f64>> = (0..trial_count).map(|_| rng.random_vec(n)).collect();
        let projected = op.apply_t_multi(&seeds)?;

        let mut added_in_batch = 0usize;
        for mut v in projected {
            if out_q.len() == count {
                break;
            }
            // Pre-normalize v to unit Euclidean norm so W-norm checks are 100% scale-invariant
            // across arbitrary physical unit systems (e.g. micron-scale masses ~1e-18 kg).
            let v_n2 = norm2(&v);
            if v_n2 == 0.0 || !v_n2.is_finite() {
                continue;
            }
            scale_in_place(&mut v, 1.0 / v_n2);
            let mut wv_orig = vec![0.0; n];
            op.apply_w(&v, &mut wv_orig)?;
            let orig_norm_sq = check_w_norm_sq(op, &v, &wv_orig)?;
            if orig_norm_sq <= 1e-28 * op.w_norm_inf {
                continue;
            }
            let orig_norm = orig_norm_sq.sqrt();

            // Double Modified Gram-Schmidt (DGKS) against existing basis + newly accepted vectors.
            for _pass in 0..2 {
                for (q, wq) in q_vecs.iter().zip(wq_vecs.iter()) {
                    let c = dot(wq, &v);
                    axpy(&mut v, -c, q);
                }
                for (q, wq) in out_q.iter().zip(out_wq.iter()) {
                    let c = dot(wq, &v);
                    axpy(&mut v, -c, q);
                }
            }

            let mut wv = vec![0.0; n];
            op.apply_w(&v, &mut wv)?;
            let mut norm_sq = check_w_norm_sq(op, &v, &wv)?;

            // Extra DGKS safety pass when heavy cancellation occurred.
            if norm_sq > 0.0 && norm_sq < 0.25 * orig_norm_sq {
                for (q, wq) in q_vecs.iter().zip(wq_vecs.iter()) {
                    let c = dot(wq, &v);
                    axpy(&mut v, -c, q);
                }
                for (q, wq) in out_q.iter().zip(out_wq.iter()) {
                    let c = dot(wq, &v);
                    axpy(&mut v, -c, q);
                }
                op.apply_w(&v, &mut wv)?;
                norm_sq = check_w_norm_sq(op, &v, &wv)?;
            }

            let tol_norm = 1e-12 * orig_norm;
            if norm_sq > tol_norm * tol_norm {
                let inv_n = 1.0 / norm_sq.sqrt();
                scale_in_place(&mut v, inv_n);
                scale_in_place(&mut wv, inv_n);
                out_q.push(v);
                out_wq.push(wv);
                added_in_batch += 1;
            }
        }
        if added_in_batch == 0 {
            break;
        }
    }

    Ok((out_q, out_wq))
}

/// Candidate Ritz pair extracted from the projected symmetric matrix `H`.
#[derive(Debug, Clone)]
struct RitzCandidate {
    /// Index into `thetas` / columns of `Y`.
    evd_idx: usize,
    /// Unshifted eigenvalue estimate `λ = σ + 1 / θ`.
    lambda: f64,
    /// Relative operator residual `||T x - θ x||_W / |θ|`.
    rel_op_residual: f64,
    /// Whether `lambda` lies inside the requested `EigenWindow`.
    in_window: bool,
}

/// Compares two candidates by the configured `EigenTarget`.
fn cmp_by_target(a: &RitzCandidate, b: &RitzCandidate, target: EigenTarget, sigma: f64) -> std::cmp::Ordering {
    match target {
        EigenTarget::SmallestAlgebraic => a.lambda.total_cmp(&b.lambda),
        EigenTarget::SmallestMagnitude => a
            .lambda
            .abs()
            .total_cmp(&b.lambda.abs())
            .then_with(|| a.lambda.total_cmp(&b.lambda)),
        EigenTarget::ClosestToShift => (a.lambda - sigma)
            .abs()
            .total_cmp(&(b.lambda - sigma).abs())
            .then_with(|| a.lambda.total_cmp(&b.lambda)),
        EigenTarget::SmallestPositive => {
            let a_pos = a.lambda > 0.0;
            let b_pos = b.lambda > 0.0;
            match (a_pos, b_pos) {
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (true, true) => a.lambda.total_cmp(&b.lambda),
                (false, false) => b.lambda.total_cmp(&a.lambda),
            }
        }
    }
}

/// Reconstructs Ritz vector `x = Q * y_col` and evaluates Rayleigh-polished eigenvalue and exact
/// physical normalized residual + Wilkinson backward error.
struct EvaluatedMode {
    eigenvalue: f64,
    eigenvector_w_unit: Vec<f64>,
    residual: f64,
    backward_error: f64,
}

fn evaluate_physical_mode(
    op: &ShiftInvertOperator<'_>,
    q_vecs: &[Vec<f64>],
    y_col: &[f64],
    lambda_si: f64,
) -> KernelResult<EvaluatedMode> {
    let n = op.dim();
    let m = q_vecs.len();
    debug_assert_eq!(m, y_col.len());

    let mut phi = vec![0.0; n];
    for j in 0..m {
        axpy(&mut phi, y_col[j], &q_vecs[j]);
    }

    // Re-normalize phi in the W-inner product to keep machine-precision W-unit norm.
    let mut w_phi = vec![0.0; n];
    op.apply_w(&phi, &mut w_phi)?;
    let w_norm_sq = dot(&phi, &w_phi);
    if w_norm_sq > 0.0 {
        let inv = 1.0 / w_norm_sq.sqrt();
        scale_in_place(&mut phi, inv);
    }

    let mut k_phi = vec![0.0; n];
    op.apply_k(&phi, &mut k_phi)?;
    let mut b_phi = vec![0.0; n];
    op.apply_b_eff(&phi, &mut b_phi)?;

    // Rayleigh quotient polishing: eliminates shift cancellation (crucial for rigid-body zero modes!).
    let phi_k_phi = dot(&phi, &k_phi);
    let phi_b_phi = dot(&phi, &b_phi);
    let phi_norm_rq = norm2(&phi);
    let lambda_rq = if phi_b_phi.abs() > 1e-28 * op.b_norm_inf * phi_norm_rq * phi_norm_rq {
        let candidate = phi_k_phi / phi_b_phi;
        if candidate.is_finite() {
            Some(candidate)
        } else {
            None
        }
    } else {
        None
    };

    let compute_res = |lam: f64| -> (f64, f64, f64) {
        let mut r_sq = 0.0;
        let mut k_sq = 0.0;
        let mut b_sq = 0.0;
        for i in 0..n {
            let kv = k_phi[i];
            let bv = b_phi[i];
            let rv = kv - lam * bv;
            r_sq += rv * rv;
            k_sq += kv * kv;
            b_sq += bv * bv;
        }
        let r_norm = r_sq.sqrt();
        let k_norm = k_sq.sqrt();
        let b_norm = b_sq.sqrt();
        let phi_norm = norm2(&phi);
        let backward_err =
            r_norm / ((op.k_norm_inf + lam.abs() * op.b_norm_inf) * phi_norm + f64::MIN_POSITIVE);
        let local_denom = k_norm + lam.abs() * b_norm;
        let residual = if local_denom > 1e-11 * op.k_norm_inf * phi_norm {
            r_norm / (local_denom + f64::MIN_POSITIVE)
        } else {
            backward_err
        };
        (r_norm, residual, backward_err)
    };

    let (r_si, res_si, be_si) = compute_res(lambda_si);
    let (lambda_best, residual, backward_error) = match lambda_rq {
        Some(lam_rq) => {
            let (r_rq, res_rq, be_rq) = compute_res(lam_rq);
            if r_rq <= r_si {
                (lam_rq, res_rq, be_rq)
            } else {
                (lambda_si, res_si, be_si)
            }
        }
        None => (lambda_si, res_si, be_si),
    };

    Ok(EvaluatedMode {
        eigenvalue: lambda_best,
        eigenvector_w_unit: phi,
        residual,
        backward_error,
    })
}

/// Recomputes `(residual, backward_error)` for a given `(lambda, phi)` strictly from sparse `spmv`.
fn compute_mode_residuals(
    op: &ShiftInvertOperator<'_>,
    phi: &[f64],
    lambda: f64,
) -> KernelResult<(f64, f64)> {
    let n = op.dim();
    let mut k_phi = vec![0.0; n];
    op.apply_k(phi, &mut k_phi)?;
    let mut b_phi = vec![0.0; n];
    op.apply_b_eff(phi, &mut b_phi)?;

    let mut r_sq = 0.0;
    let mut k_sq = 0.0;
    let mut b_sq = 0.0;
    for i in 0..n {
        let kv = k_phi[i];
        let bv = b_phi[i];
        let rv = kv - lambda * bv;
        r_sq += rv * rv;
        k_sq += kv * kv;
        b_sq += bv * bv;
    }
    let r_norm = r_sq.sqrt();
    let k_norm = k_sq.sqrt();
    let b_norm = b_sq.sqrt();
    let phi_norm = norm2(phi);
    let backward_err =
        r_norm / ((op.k_norm_inf + lambda.abs() * op.b_norm_inf) * phi_norm + f64::MIN_POSITIVE);
    let local_denom = k_norm + lambda.abs() * b_norm;
    let residual = if local_denom > 1e-11 * op.k_norm_inf * phi_norm {
        r_norm / (local_denom + f64::MIN_POSITIVE)
    } else {
        backward_err
    };
    Ok((residual, backward_err))
}

/// Applies deterministic sign convention + requested `EigenNormalization` to converged modes,
/// polishes tiny `W`-orthogonality drift across the extracted modal basis, and computes exact
/// `W`-orthogonality error on the raw `W`-unit modal basis.
fn finalize_modes(
    op: &ShiftInvertOperator<'_>,
    mut evaluated: Vec<EvaluatedMode>,
    config: &EigenConfig,
) -> KernelResult<(Vec<EigenMode>, f64, f64)> {
    let target = config.effective_target();
    let sigma = op.sigma;
    evaluated.sort_by(|a, b| match target {
        EigenTarget::SmallestAlgebraic => a.eigenvalue.total_cmp(&b.eigenvalue),
        EigenTarget::SmallestMagnitude => a
            .eigenvalue
            .abs()
            .total_cmp(&b.eigenvalue.abs())
            .then_with(|| a.eigenvalue.total_cmp(&b.eigenvalue)),
        EigenTarget::ClosestToShift => (a.eigenvalue - sigma)
            .abs()
            .total_cmp(&(b.eigenvalue - sigma).abs())
            .then_with(|| a.eigenvalue.total_cmp(&b.eigenvalue)),
        EigenTarget::SmallestPositive => a.eigenvalue.total_cmp(&b.eigenvalue),
    });

    if let Some(limit) = config.num_modes {
        evaluated.truncate(limit);
    }

    let k_out = evaluated.len();
    let n = op.dim();

    // Polish tiny W-orthogonality roundoff drift (e.g. from summing m Lanczos vectors in an
    // ill-conditioned K-inner product) via 1 guarded DGKS pass over the k_out extracted modes,
    // and keep reported residuals strictly synchronized with the polished eigenvectors.
    let mut w_cols: Vec<Vec<f64>> = Vec::with_capacity(k_out);
    for i in 0..k_out {
        let mut adjusted = false;
        for j in 0..i {
            let ip = dot(&w_cols[j], &evaluated[i].eigenvector_w_unit);
            if ip.abs() > 1e-15 && ip.abs() <= 1e-8 {
                let qj = evaluated[j].eigenvector_w_unit.clone();
                axpy(&mut evaluated[i].eigenvector_w_unit, -ip, &qj);
                adjusted = true;
            }
        }
        let mut wv = vec![0.0; n];
        op.apply_w(&evaluated[i].eigenvector_w_unit, &mut wv)?;
        let n2 = dot(&evaluated[i].eigenvector_w_unit, &wv);
        if n2 > 0.0 && (adjusted || (n2 - 1.0).abs() > 1e-14) {
            let inv = 1.0 / n2.sqrt();
            scale_in_place(&mut evaluated[i].eigenvector_w_unit, inv);
            scale_in_place(&mut wv, inv);
            if adjusted {
                let (res, be) =
                    compute_mode_residuals(op, &evaluated[i].eigenvector_w_unit, evaluated[i].eigenvalue)?;
                evaluated[i].residual = res;
                evaluated[i].backward_error = be;
            }
        }
        w_cols.push(wv);
    }

    // Measure exact W-orthogonality error `|Φ^T W Φ - I|_inf` on the polished W-unit modal basis.
    let mut max_orth_err = 0.0_f64;
    for i in 0..k_out {
        for j in 0..k_out {
            let ip = dot(&evaluated[i].eigenvector_w_unit, &w_cols[j]);
            let expected = if i == j { 1.0 } else { 0.0 };
            max_orth_err = max_orth_err.max((ip - expected).abs());
        }
    }

    let mut modes = Vec::with_capacity(k_out);
    let mut max_residual = 0.0_f64;
    for (idx, m) in evaluated.into_iter().enumerate() {
        max_residual = max_residual.max(m.residual);

        // Deterministic sign: make the first maximum-magnitude entry positive.
        let mut max_abs = 0.0_f64;
        let mut max_pos = 0usize;
        for (i, &val) in m.eigenvector_w_unit.iter().enumerate() {
            if val.abs() > max_abs {
                max_abs = val.abs();
                max_pos = i;
            }
        }
        let sign = if max_abs > 0.0 && m.eigenvector_w_unit[max_pos] < 0.0 {
            -1.0
        } else {
            1.0
        };

        let scale = match config.normalization {
            EigenNormalization::MassNormalized => sign,
            EigenNormalization::MaxNormalized => {
                if max_abs > 0.0 {
                    sign / max_abs
                } else {
                    sign
                }
            }
            EigenNormalization::UnitEuclidean => {
                let n2 = norm2(&m.eigenvector_w_unit);
                if n2 > 0.0 {
                    sign / n2
                } else {
                    sign
                }
            }
        };

        let mut vec_out = m.eigenvector_w_unit;
        scale_in_place(&mut vec_out, scale);
        // Generalized norm `φ^T W φ` of the returned vector scales as `scale^2` times the unit norm.
        let unit_w_norm = dot(&vec_out, &w_cols[idx]) / scale;
        let generalized_norm = unit_w_norm * scale * scale;

        let frequency_hz = match op.problem {
            EigenProblemKind::NormalModes => m.eigenvalue.max(0.0).sqrt() / (2.0 * PI),
            EigenProblemKind::LinearBuckling => 0.0,
        };

        modes.push(EigenMode {
            eigenvalue: m.eigenvalue,
            frequency_hz,
            eigenvector: vec_out,
            residual: m.residual,
            backward_error: m.backward_error,
            generalized_norm,
        });
    }

    Ok((modes, max_residual, max_orth_err))
}

/// Checks if a bounded-window search (`num_modes == None`, or fewer than `num_modes` modes exist in window)
/// has already converged modes bracketing all finite bounds of the window, proving no more modes
/// can exist inside the window.
fn window_exhausted_by_converged_brackets(
    candidates: &[RitzCandidate],
    window: EigenWindow,
    tol: f64,
    sigma: f64,
    problem: EigenProblemKind,
) -> bool {
    let (lo, hi) = window.eigenvalue_bounds();
    if lo.is_none() && hi.is_none() {
        return false;
    }

    let upper_bracketed = match hi {
        Some(h) => candidates
            .iter()
            .any(|c| c.lambda > h && c.rel_op_residual <= tol * 10.0),
        None => true,
    };
    let lower_bracketed = match lo {
        Some(l) if problem == EigenProblemKind::NormalModes && l <= 0.0 && sigma < 0.0 => true,
        Some(l) => candidates
            .iter()
            .any(|c| c.lambda < l && c.rel_op_residual <= tol * 10.0),
        None => true,
    };
    upper_bracketed && lower_bracketed
}

// ============================================================================
// Block Shift-Invert Lanczos with Full Reorthogonalization & Thick Restart
// ============================================================================

fn solve_block_lanczos(
    k: &CscMatrix,
    b: &CscMatrix,
    config: &EigenConfig,
) -> KernelResult<EigenSolution> {
    config.validate()?;
    validate_symmetric_matrix(k, "K", config.symmetry_tol)?;
    let b_name = match config.problem {
        EigenProblemKind::NormalModes => "M",
        EigenProblemKind::LinearBuckling => "K_g",
    };
    validate_symmetric_matrix(b, b_name, config.symmetry_tol)?;

    let n = k.nrows();
    if b.nrows() != n {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "EigenSolver matrix dimension mismatch: K is {n}x{n}, {b_name} is {}x{}",
                b.nrows(),
                b.ncols()
            ),
        ));
    }

    if n == 0 || config.num_modes == Some(0) {
        return Ok(EigenSolution {
            modes: Vec::new(),
            stats: EigenStats {
                problem: config.problem,
                dim: n,
                shift_used: config.shift.unwrap_or(0.0),
                factorization_backend: "none".to_string(),
                converged: true,
                restarts: 0,
                matvecs: 0,
                linear_solves: 0,
                max_subspace_reached: 0,
                max_residual: 0.0,
                max_orthogonality_error: 0.0,
            },
        });
    }

    let op = ShiftInvertOperator::build(k, b, config)?;
    let par = config.effective_par();
    let target = config.effective_target();
    let zero_mode_tol = op.zero_mode_tol();

    let requested_k = config.num_modes.unwrap_or_else(|| 16.min(n));
    let block_size = config.block_size.unwrap_or(7).min(n).max(1);
    let mut max_subspace = config
        .subspace_dim
        .unwrap_or_else(|| (2 * requested_k + 2 * block_size).max(4 * block_size + 14).max(36))
        .min(n);
    if max_subspace < n {
        // Guarantee room for retained thick-restart vectors + at least 2 expansion blocks.
        let min_viable = (requested_k + 3 * block_size).min(n);
        max_subspace = max_subspace.max(min_viable);
    }

    let h_cap = max_subspace + block_size;
    let mut h_mat = vec![0.0_f64; h_cap * h_cap];
    let mut q_vecs: Vec<Vec<f64>> = Vec::with_capacity(h_cap);
    let mut wq_vecs: Vec<Vec<f64>> = Vec::with_capacity(h_cap);

    let mut rng = DeterministicRng::new(0x5EED_E16E_4501_C0DE);
    let (init_q, init_wq) =
        generate_fresh_w_orthonormal_block(&op, &mut rng, &q_vecs, &wq_vecs, block_size)?;
    if init_q.is_empty() {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            "Shift-invert operator T = A_sigma^{-1} B has empty range (zero rank)",
        ));
    }

    q_vecs.extend(init_q);
    wq_vecs.extend(init_wq);

    let mut block_start = 0usize;
    let mut block_end = q_vecs.len();
    let mut n_locked = 0usize;
    let mut locked_thetas: Vec<f64> = Vec::new();
    let mut restarts = 0usize;
    let mut steps_in_cycle = 0usize;
    let mut max_subspace_reached = q_vecs.len();

    let mut final_evaluated: Vec<EvaluatedMode> = Vec::new();
    let mut all_converged = false;

    loop {
        let m_cur = q_vecs.len();
        max_subspace_reached = max_subspace_reached.max(m_cur);
        let blen = block_end - block_start;
        debug_assert_eq!(block_end, m_cur);

        // 1. Apply T to the active frontier block Q[block_start..block_end].
        let mut u_cols = op.apply_t_multi(&q_vecs[block_start..block_end])?;

        // 2. Full DGKS W-reorthogonalization against ALL m_cur existing basis vectors
        //    (including all n_locked converged modes so they can never re-enter the Krylov space).
        //    Accumulate exact Rayleigh-Ritz projections into the diagonal block of H.
        let mut diag_block = vec![0.0_f64; blen * blen];
        for c in 0..blen {
            let mut proj = vec![0.0_f64; m_cur];
            for _pass in 0..2 {
                for i in 0..m_cur {
                    let alpha = dot(&wq_vecs[i], &u_cols[c]);
                    proj[i] += alpha;
                    axpy(&mut u_cols[c], -alpha, &q_vecs[i]);
                }
            }
            for r in 0..blen {
                diag_block[r + c * blen] = proj[block_start + r];
            }
        }
        // Explicitly symmetrize the diagonal block of H.
        for r in 0..blen {
            for c in r..blen {
                let sym_val = 0.5 * (diag_block[r + c * blen] + diag_block[c + r * blen]);
                h_mat[(block_start + r) + (block_start + c) * h_cap] = sym_val;
                h_mat[(block_start + c) + (block_start + r) * h_cap] = sym_val;
            }
        }

        // 3. W-QR factorize the residual block u_cols = Q_next * B_next.
        let mut q_next: Vec<Vec<f64>> = Vec::with_capacity(blen);
        let mut wq_next: Vec<Vec<f64>> = Vec::with_capacity(blen);
        // b_rows[r][c] stores B_next[r, c]
        let mut b_rows: Vec<Vec<f64>> = Vec::with_capacity(blen);

        for c in 0..blen {
            let mut v = std::mem::take(&mut u_cols[c]);
            let v_n2 = norm2(&v);
            if v_n2 == 0.0 || !v_n2.is_finite() {
                continue;
            }
            let mut wv_orig = vec![0.0; n];
            op.apply_w(&v, &mut wv_orig)?;
            let orig_norm_sq = check_w_norm_sq(&op, &v, &wv_orig)?;
            if orig_norm_sq <= 1e-28 * op.w_norm_inf * v_n2 * v_n2 {
                continue;
            }
            let orig_norm = orig_norm_sq.sqrt();

            // Orthogonalize against previously accepted columns in q_next (DGKS twice).
            for _pass in 0..2 {
                for r in 0..q_next.len() {
                    let coeff = dot(&wq_next[r], &v);
                    b_rows[r][c] += coeff;
                    axpy(&mut v, -coeff, &q_next[r]);
                }
            }

            // Iterated DGKS safety reorthogonalization against ALL q_vecs[0..m_cur] and q_next:
            // Essential when residual norm << ||T q_c||_W in an ill-conditioned W-inner product
            // (e.g., Euler-Bernoulli buckling where W = K has cond(K) ~ 1e6..1e8).
            let mut wv = vec![0.0; n];
            let mut norm_sq = orig_norm_sq;
            for _dgks_round in 0..2 {
                for i in 0..m_cur {
                    let coeff = dot(&wq_vecs[i], &v);
                    axpy(&mut v, -coeff, &q_vecs[i]);
                }
                for r in 0..q_next.len() {
                    let coeff = dot(&wq_next[r], &v);
                    b_rows[r][c] += coeff;
                    axpy(&mut v, -coeff, &q_next[r]);
                }
                op.apply_w(&v, &mut wv)?;
                let new_sq = check_w_norm_sq(&op, &v, &wv)?;
                let shrunk = new_sq > 0.0 && new_sq < 0.5 * norm_sq;
                norm_sq = new_sq;
                if !shrunk {
                    break;
                }
            }

            let tol_norm = 1e-12 * orig_norm;
            if norm_sq > tol_norm * tol_norm {
                let norm = norm_sq.sqrt();
                let inv_n = 1.0 / norm;
                scale_in_place(&mut v, inv_n);
                scale_in_place(&mut wv, inv_n);
                let mut new_row = vec![0.0_f64; blen];
                new_row[c] = norm;
                b_rows.push(new_row);
                q_next.push(v);
                wq_next.push(wv);
            }
        }

        steps_in_cycle += 1;

        // 4. Handle exact invariant subspace closure (q_next is empty).
        let mut full_range_exhausted = false;
        let mut injected_fresh = false;
        if q_next.is_empty() {
            if m_cur < max_subspace && m_cur < n {
                let want = block_size.min(max_subspace - m_cur);
                let (fq, fwq) =
                    generate_fresh_w_orthonormal_block(&op, &mut rng, &q_vecs, &wq_vecs, want)?;
                if fq.is_empty() {
                    full_range_exhausted = true;
                } else {
                    q_next = fq;
                    wq_next = fwq;
                    // Fresh decoupled block has zero coupling B_next = 0 into the previous block.
                    b_rows.clear();
                    injected_fresh = true;
                }
            } else {
                full_range_exhausted = m_cur >= n;
            }
        }

        let need_restart = !full_range_exhausted
            && (m_cur >= max_subspace || m_cur + q_next.len() > h_cap);
        let min_check_dim = (requested_k + block_size).min(n);
        let should_check = full_range_exhausted
            || need_restart
            || (m_cur >= min_check_dim && steps_in_cycle % 2 == 0);

        if should_check {
            // Krylov-Schur deflated EVD: locked modes 0..n_locked are strictly decoupled from the
            // active subblock n_locked..m_cur, so solving EVD ONLY on H[n_locked..m_cur, n_locked..m_cur]
            // eliminates dynamic-range pollution from huge rigid-body |theta| onto smaller elastic |theta|!
            let m_active = m_cur - n_locked;
            let mut h_active = vec![0.0_f64; m_active * m_active];
            for col in 0..m_active {
                for row in 0..m_active {
                    h_active[row + col * m_active] =
                        h_mat[(n_locked + row) + (n_locked + col) * h_cap];
                }
            }
            let (active_thetas, y_active) = dense_symmetric_evd(&h_active, m_active, par)?;

            // Assemble full m_cur-vector thetas and block-diagonal eigenvector matrix Y = diag(I_locked, Y_active).
            let mut thetas = Vec::with_capacity(m_cur);
            thetas.extend_from_slice(&locked_thetas);
            thetas.extend_from_slice(&active_thetas);

            let mut y_mat = vec![0.0_f64; m_cur * m_cur];
            for i in 0..n_locked {
                y_mat[i + i * m_cur] = 1.0;
            }
            for col in 0..m_active {
                for row in 0..m_active {
                    y_mat[(n_locked + row) + (n_locked + col) * m_cur] =
                        y_active[row + col * m_active];
                }
            }

            let max_abs_theta = thetas
                .iter()
                .map(|t| t.abs())
                .fold(0.0_f64, f64::max)
                .max(f64::MIN_POSITIVE);

            // Build Ritz candidates with exact Lanczos operator residual `||B_next * Y[bs..be, j]||_2`.
            let b_next_len = b_rows.len();
            let mut candidates: Vec<RitzCandidate> = Vec::with_capacity(m_cur);
            for (j, &theta) in thetas.iter().enumerate() {
                if theta.abs() <= 1e-14 * max_abs_theta {
                    continue;
                }
                let lambda = op.sigma + 1.0 / theta;
                if !lambda.is_finite() {
                    continue;
                }
                let op_residual = if j < n_locked {
                    0.0
                } else {
                    let mut op_res_sq = 0.0_f64;
                    for r in 0..b_next_len {
                        let mut sum = 0.0;
                        for c in 0..blen {
                            sum += b_rows[r][c] * y_mat[(block_start + c) + j * m_cur];
                        }
                        op_res_sq += sum * sum;
                    }
                    op_res_sq.sqrt()
                };
                let rel_op_residual = op_residual / theta.abs();
                let in_window = config.window.contains(lambda, zero_mode_tol);
                candidates.push(RitzCandidate {
                    evd_idx: j,
                    lambda,
                    rel_op_residual,
                    in_window,
                });
            }

            // Select wanted candidates according to window & target.
            let mut wanted: Vec<RitzCandidate> = candidates
                .iter()
                .filter(|c| c.in_window)
                .filter(|c| target != EigenTarget::SmallestPositive || c.lambda > 0.0)
                .cloned()
                .collect();
            wanted.sort_by(|a, b| cmp_by_target(a, b, target, op.sigma));

            let target_count = match config.num_modes {
                Some(k_req) => k_req.min(wanted.len()),
                None => wanted.len(),
            };

            let enough_candidates = match config.num_modes {
                Some(k_req) => {
                    wanted.len() >= k_req
                        || full_range_exhausted
                        || window_exhausted_by_converged_brackets(
                            &candidates,
                            config.window,
                            config.tol,
                            op.sigma,
                            config.problem,
                        )
                }
                None => {
                    full_range_exhausted
                        || window_exhausted_by_converged_brackets(
                            &candidates,
                            config.window,
                            config.tol,
                            op.sigma,
                            config.problem,
                        )
                }
            };

            // Quick screening: check physical residuals only when operator residuals are promising
            // (or when full invariant subspace is exhausted or final restart reached).
            let force_eval = full_range_exhausted || (need_restart && restarts >= config.max_restarts);
            let fast_ready = enough_candidates
                && wanted[..target_count]
                    .iter()
                    .all(|c| c.rel_op_residual <= (config.tol * 1e2).min(1e-4));

            if fast_ready || force_eval {
                let mut evaluated = Vec::with_capacity(target_count);
                let mut modes_ok = enough_candidates;
                for cand in &wanted[..target_count] {
                    let y_col = &y_mat[cand.evd_idx * m_cur..(cand.evd_idx + 1) * m_cur];
                    let ev = evaluate_physical_mode(&op, &q_vecs, y_col, cand.lambda)?;
                    if ev.residual > config.tol {
                        modes_ok = false;
                    }
                    evaluated.push(ev);
                }

                if modes_ok || force_eval {
                    final_evaluated = evaluated;
                    all_converged = modes_ok;
                    break;
                }
            }

            // If a restart is required (subspace limit reached without convergence), perform
            // Krylov-Schur Thick Restart with explicit locking of converged modes.
            if need_restart {
                restarts += 1;
                if restarts > config.max_restarts {
                    break;
                }

                let keep_p = (requested_k + block_size)
                    .max(n_locked + 1)
                    .min(max_subspace.saturating_sub(2 * block_size).max(n_locked + 1))
                    .min(m_cur.saturating_sub(1).max(1));

                // Identify which active Ritz indices are eligible for Krylov-Schur locking:
                // strictly converged operator residual AND verified physical residual <= tol!
                let mut newly_locked_indices: Vec<usize> = Vec::new();
                let mut unlocked_sel_indices: Vec<usize> = Vec::new();
                let mut chosen_set = vec![false; m_cur];
                for i in 0..n_locked {
                    chosen_set[i] = true;
                }

                let lock_budget = requested_k.min(keep_p);
                for cand in wanted.iter().take(keep_p) {
                    if chosen_set[cand.evd_idx] {
                        continue;
                    }
                    chosen_set[cand.evd_idx] = true;
                    if n_locked + newly_locked_indices.len() < lock_budget
                        && cand.rel_op_residual <= 1e-13
                    {
                        let y_col = &y_mat[cand.evd_idx * m_cur..(cand.evd_idx + 1) * m_cur];
                        let ev = evaluate_physical_mode(&op, &q_vecs, y_col, cand.lambda)?;
                        if ev.residual <= config.tol {
                            newly_locked_indices.push(cand.evd_idx);
                            continue;
                        }
                    }
                    unlocked_sel_indices.push(cand.evd_idx);
                }

                let mut by_abs_theta: Vec<usize> = (n_locked..m_cur).collect();
                by_abs_theta.sort_by(|&a, &b| thetas[b].abs().total_cmp(&thetas[a].abs()));
                for idx in by_abs_theta {
                    if n_locked + newly_locked_indices.len() + unlocked_sel_indices.len() >= keep_p {
                        break;
                    }
                    if !chosen_set[idx] {
                        chosen_set[idx] = true;
                        unlocked_sel_indices.push(idx);
                    }
                }

                // Order kept Ritz vectors as: [existing locked (0..n_locked), newly locked, unlocked active].
                let new_n_locked = n_locked + newly_locked_indices.len();
                let mut sel_indices: Vec<usize> =
                    Vec::with_capacity(new_n_locked + unlocked_sel_indices.len());
                sel_indices.extend(0..n_locked);
                sel_indices.extend_from_slice(&newly_locked_indices);
                sel_indices.extend_from_slice(&unlocked_sel_indices);
                let p = sel_indices.len();

                // Build Q_hat = [Q[0..n_locked], Q * Y[:, newly_locked], Q * Y[:, unlocked]].
                let mut q_hat: Vec<Vec<f64>> = Vec::with_capacity(p + block_size);
                let mut wq_hat: Vec<Vec<f64>> = Vec::with_capacity(p + block_size);
                for i in 0..n_locked {
                    q_hat.push(q_vecs[i].clone());
                    wq_hat.push(wq_vecs[i].clone());
                }
                for &evd_idx in sel_indices.iter().skip(n_locked) {
                    let y_col = &y_mat[evd_idx * m_cur..(evd_idx + 1) * m_cur];
                    let mut v = vec![0.0; n];
                    for j in n_locked..m_cur {
                        axpy(&mut v, y_col[j], &q_vecs[j]);
                    }
                    let mut wv = vec![0.0; n];
                    op.apply_w(&v, &mut wv)?;
                    let n2 = dot(&v, &wv);
                    if n2 > 0.0 {
                        let inv = 1.0 / n2.sqrt();
                        scale_in_place(&mut v, inv);
                        scale_in_place(&mut wv, inv);
                    }
                    q_hat.push(v);
                    wq_hat.push(wv);
                }

                // Compute exact Thick-Restart coupling block F = B_next * Y[bs..be, sel] (b_next_len x p).
                // Locked columns (0..new_n_locked) have strictly zero coupling into Q_front.
                let mut f_block = vec![0.0_f64; b_next_len * p];
                for (col_j, &evd_idx) in sel_indices.iter().enumerate().skip(new_n_locked) {
                    for r in 0..b_next_len {
                        let mut sum = 0.0;
                        for c in 0..blen {
                            sum += b_rows[r][c] * y_mat[(block_start + c) + evd_idx * m_cur];
                        }
                        f_block[r + col_j * b_next_len] = sum;
                    }
                }

                // Assemble active frontier block Q_front = [Q_next, Q_extra] (topped up to block_size).
                let q_next_kept = q_next.len();
                let mut front_q = q_next;
                let mut front_wq = wq_next;

                // Ensure Q_front is strictly W-orthogonal to Q_hat before topping up.
                for idx in 0..front_q.len() {
                    let mut v = std::mem::take(&mut front_q[idx]);
                    for _pass in 0..2 {
                        for j in 0..p {
                            let c = dot(&wq_hat[j], &v);
                            axpy(&mut v, -c, &q_hat[j]);
                        }
                    }
                    let mut wv = vec![0.0; n];
                    op.apply_w(&v, &mut wv)?;
                    let n2 = dot(&v, &wv);
                    if n2 > 0.0 {
                        let inv = 1.0 / n2.sqrt();
                        scale_in_place(&mut v, inv);
                        scale_in_place(&mut wv, inv);
                    }
                    front_q[idx] = v;
                    front_wq[idx] = wv;
                }

                if front_q.len() < block_size {
                    let mut combined_q = q_hat.clone();
                    combined_q.extend(front_q.iter().cloned());
                    let mut combined_wq = wq_hat.clone();
                    combined_wq.extend(front_wq.iter().cloned());
                    let extra_need = (block_size - front_q.len()).min(h_cap - p - front_q.len());
                    let (eq, ewq) = generate_fresh_w_orthonormal_block(
                        &op,
                        &mut rng,
                        &combined_q,
                        &combined_wq,
                        extra_need,
                    )?;
                    front_q.extend(eq);
                    front_wq.extend(ewq);
                }

                if front_q.is_empty() {
                    // Entire Range(T) is spanned by Q_hat!
                    let mut evaluated = Vec::with_capacity(target_count);
                    let mut modes_ok = enough_candidates;
                    for cand in &wanted[..target_count] {
                        let y_col = &y_mat[cand.evd_idx * m_cur..(cand.evd_idx + 1) * m_cur];
                        let ev = evaluate_physical_mode(&op, &q_vecs, y_col, cand.lambda)?;
                        if ev.residual > config.tol {
                            modes_ok = false;
                        }
                        evaluated.push(ev);
                    }
                    final_evaluated = evaluated;
                    all_converged = modes_ok;
                    break;
                }

                // Reset H to exact Krylov-Schur deflated arrow form.
                h_mat.fill(0.0);
                locked_thetas.clear();
                for (j, &evd_idx) in sel_indices.iter().enumerate() {
                    h_mat[j + j * h_cap] = thetas[evd_idx];
                    if j < new_n_locked {
                        locked_thetas.push(thetas[evd_idx]);
                    }
                }
                for j in new_n_locked..p {
                    for r in 0..b_next_len.min(q_next_kept) {
                        let val = f_block[r + j * b_next_len];
                        h_mat[(p + r) + j * h_cap] = val;
                        h_mat[j + (p + r) * h_cap] = val;
                    }
                }
                n_locked = new_n_locked;

                let front_len = front_q.len();
                q_hat.extend(front_q);
                wq_hat.extend(front_wq);
                q_vecs = q_hat;
                wq_vecs = wq_hat;
                block_start = p;
                block_end = p + front_len;
                steps_in_cycle = 0;
                continue;
            }
        }

        if full_range_exhausted {
            break;
        }

        // 5. Append Q_next to Q and write coupling block B_next into H.
        let next_start = m_cur;
        let next_len = q_next.len();
        if !injected_fresh {
            for r in 0..b_rows.len() {
                for c in 0..blen {
                    let val = b_rows[r][c];
                    h_mat[(next_start + r) + (block_start + c) * h_cap] = val;
                    h_mat[(block_start + c) + (next_start + r) * h_cap] = val;
                }
            }
        }
        q_vecs.extend(q_next);
        wq_vecs.extend(wq_next);
        block_start = next_start;
        block_end = next_start + next_len;
    }

    let (modes, max_residual, max_orth_err) = finalize_modes(&op, final_evaluated, config)?;
    let stats = EigenStats {
        problem: config.problem,
        dim: n,
        shift_used: op.sigma,
        factorization_backend: op.factor.backend_id().to_string(),
        converged: all_converged,
        restarts,
        matvecs: op.matvecs.load(Ordering::Relaxed),
        linear_solves: op.linear_solves.load(Ordering::Relaxed),
        max_subspace_reached,
        max_residual,
        max_orthogonality_error: max_orth_err,
    };

    if !all_converged && config.require_convergence {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!(
                "ShiftInvertLanczosSolver did not converge within {} restarts (max_residual = {:.3e} > tol {:.3e}, extracted {} modes)",
                config.max_restarts,
                max_residual,
                config.tol,
                modes.len()
            ),
        )
        .with_context_usize("restarts", restarts)
        .with_context_f64("max_residual", max_residual)
        .with_context_f64("tol", config.tol));
    }

    Ok(EigenSolution { modes, stats })
}

// ============================================================================
// Bathe Shift-Invert Subspace Iteration
// ============================================================================

fn solve_subspace_iteration(
    k: &CscMatrix,
    b: &CscMatrix,
    config: &EigenConfig,
) -> KernelResult<EigenSolution> {
    config.validate()?;
    validate_symmetric_matrix(k, "K", config.symmetry_tol)?;
    let b_name = match config.problem {
        EigenProblemKind::NormalModes => "M",
        EigenProblemKind::LinearBuckling => "K_g",
    };
    validate_symmetric_matrix(b, b_name, config.symmetry_tol)?;

    let n = k.nrows();
    if b.nrows() != n {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "EigenSolver matrix dimension mismatch: K is {n}x{n}, {b_name} is {}x{}",
                b.nrows(),
                b.ncols()
            ),
        ));
    }

    if n == 0 || config.num_modes == Some(0) {
        return Ok(EigenSolution {
            modes: Vec::new(),
            stats: EigenStats {
                problem: config.problem,
                dim: n,
                shift_used: config.shift.unwrap_or(0.0),
                factorization_backend: "none".to_string(),
                converged: true,
                restarts: 0,
                matvecs: 0,
                linear_solves: 0,
                max_subspace_reached: 0,
                max_residual: 0.0,
                max_orthogonality_error: 0.0,
            },
        });
    }

    let op = ShiftInvertOperator::build(k, b, config)?;
    let par = config.effective_par();
    let target = config.effective_target();
    let zero_mode_tol = op.zero_mode_tol();

    let requested_k = config.num_modes.unwrap_or_else(|| 16.min(n));
    let q_dim = config
        .subspace_dim
        .unwrap_or_else(|| (2 * requested_k).max(requested_k + 8))
        .min(n)
        .max(1);

    let mut rng = DeterministicRng::new(0x50B5_FACE_17E8_A7E0);
    let (mut q_vecs, mut wq_vecs) =
        generate_fresh_w_orthonormal_block(&op, &mut rng, &[], &[], q_dim)?;
    if q_vecs.is_empty() {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            "Shift-invert operator T = A_sigma^{-1} B has empty range (zero rank)",
        ));
    }

    let max_sweeps = config.max_restarts.max(1);
    let mut sweeps = 0usize;
    let mut all_converged = false;
    let mut final_evaluated: Vec<EvaluatedMode> = Vec::new();
    let max_subspace_reached = q_vecs.len();

    for sweep in 1..=max_sweeps {
        sweeps = sweep;
        let q = q_vecs.len();

        // 1. Power-iterate the subspace: U = T Q.
        let u_cols = op.apply_t_multi(&q_vecs)?;

        // 2. Form symmetric Rayleigh-Ritz matrix H = Q^T W U.
        let mut h_mat = vec![0.0_f64; q * q];
        for col in 0..q {
            for row in 0..q {
                h_mat[row + col * q] = dot(&wq_vecs[row], &u_cols[col]);
            }
        }
        for row in 0..q {
            for col in row..q {
                let s = 0.5 * (h_mat[row + col * q] + h_mat[col + row * q]);
                h_mat[row + col * q] = s;
                h_mat[col + row * q] = s;
            }
        }

        // 3. Dense symmetric EVD of H = Y diag(theta) Y^T.
        let (thetas, y_mat) = dense_symmetric_evd(&h_mat, q, par)?;
        let max_abs_theta = thetas
            .iter()
            .map(|t| t.abs())
            .fold(0.0_f64, f64::max)
            .max(f64::MIN_POSITIVE);

        // 4. Evaluate candidates and check convergence.
        let mut candidates: Vec<RitzCandidate> = Vec::with_capacity(q);
        for (j, &theta) in thetas.iter().enumerate() {
            if theta.abs() <= 1e-14 * max_abs_theta {
                continue;
            }
            let lambda = op.sigma + 1.0 / theta;
            if !lambda.is_finite() {
                continue;
            }
            let in_window = config.window.contains(lambda, zero_mode_tol);
            candidates.push(RitzCandidate {
                evd_idx: j,
                lambda,
                rel_op_residual: 0.0,
                in_window,
            });
        }

        let mut wanted: Vec<RitzCandidate> = candidates
            .iter()
            .filter(|c| c.in_window)
            .filter(|c| target != EigenTarget::SmallestPositive || c.lambda > 0.0)
            .cloned()
            .collect();
        wanted.sort_by(|a, b| cmp_by_target(a, b, target, op.sigma));

        let target_count = match config.num_modes {
            Some(k_req) => k_req.min(wanted.len()),
            None => wanted.len(),
        };

        // Evaluate physical residuals of the Ritz vectors x_j = U * y_j / theta_j (which have 1 extra
        // shift-invert power step already applied!).
        let mut evaluated = Vec::with_capacity(target_count);
        let mut modes_ok = match config.num_modes {
            Some(k_req) => wanted.len() >= k_req || q < q_dim,
            None => true,
        };
        for cand in &wanted[..target_count] {
            let y_col = &y_mat[cand.evd_idx * q..(cand.evd_idx + 1) * q];
            let ev = evaluate_physical_mode(&op, &u_cols, y_col, cand.lambda)?;
            if ev.residual > config.tol {
                modes_ok = false;
            }
            evaluated.push(ev);
        }

        if modes_ok || sweep == max_sweeps {
            final_evaluated = evaluated;
            all_converged = modes_ok;
            break;
        }

        // 5. Form next subspace from power-iterated Ritz vectors X = U * Y (ordered by descending |theta|)
        //    and W-orthonormalize via DGKS.
        let mut order: Vec<usize> = (0..q).collect();
        order.sort_by(|&a, &b| thetas[b].abs().total_cmp(&thetas[a].abs()));

        let mut next_q: Vec<Vec<f64>> = Vec::with_capacity(q);
        let mut next_wq: Vec<Vec<f64>> = Vec::with_capacity(q);

        for &j in &order {
            let y_col = &y_mat[j * q..(j + 1) * q];
            let mut v = vec![0.0; n];
            for col in 0..q {
                axpy(&mut v, y_col[col], &u_cols[col]);
            }
            let v_n2 = norm2(&v);
            if v_n2 == 0.0 || !v_n2.is_finite() {
                continue;
            }
            let mut wv_orig = vec![0.0; n];
            op.apply_w(&v, &mut wv_orig)?;
            let orig_sq = check_w_norm_sq(&op, &v, &wv_orig)?;
            if orig_sq <= 1e-28 * op.w_norm_inf * v_n2 * v_n2 {
                continue;
            }
            let orig_norm = orig_sq.sqrt();

            for _pass in 0..2 {
                for r in 0..next_q.len() {
                    let c = dot(&next_wq[r], &v);
                    axpy(&mut v, -c, &next_q[r]);
                }
            }
            let mut wv = vec![0.0; n];
            op.apply_w(&v, &mut wv)?;
            let norm_sq = check_w_norm_sq(&op, &v, &wv)?;
            let tol_norm = 1e-12 * orig_norm;
            if norm_sq > tol_norm * tol_norm {
                let inv = 1.0 / norm_sq.sqrt();
                scale_in_place(&mut v, inv);
                scale_in_place(&mut wv, inv);
                next_q.push(v);
                next_wq.push(wv);
            }
        }

        if next_q.len() < q {
            let (eq, ewq) = generate_fresh_w_orthonormal_block(
                &op,
                &mut rng,
                &next_q,
                &next_wq,
                q - next_q.len(),
            )?;
            next_q.extend(eq);
            next_wq.extend(ewq);
        }

        q_vecs = next_q;
        wq_vecs = next_wq;
    }

    let (modes, max_residual, max_orth_err) = finalize_modes(&op, final_evaluated, config)?;
    let stats = EigenStats {
        problem: config.problem,
        dim: n,
        shift_used: op.sigma,
        factorization_backend: op.factor.backend_id().to_string(),
        converged: all_converged,
        restarts: sweeps,
        matvecs: op.matvecs.load(Ordering::Relaxed),
        linear_solves: op.linear_solves.load(Ordering::Relaxed),
        max_subspace_reached,
        max_residual,
        max_orthogonality_error: max_orth_err,
    };

    if !all_converged && config.require_convergence {
        return Err(DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!(
                "SubspaceIterationSolver did not converge within {} sweeps (max_residual = {:.3e} > tol {:.3e})",
                max_sweeps, max_residual, config.tol
            ),
        )
        .with_context_usize("sweeps", sweeps)
        .with_context_f64("max_residual", max_residual)
        .with_context_f64("tol", config.tol));
    }

    Ok(EigenSolution { modes, stats })
}
