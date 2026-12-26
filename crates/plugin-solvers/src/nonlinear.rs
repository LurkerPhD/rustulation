//! M5 Nonlinear Solver Engine (`nonlinear.newton`, `nonlinear.modified_newton`).
//!
//! Pure-Rust, firewall-compliant nonlinear solver module (zero dependency on `plugin-fem`,
//! `plugin-materials`, or any third-party solver crate; plugs into any `kits::variational::solver::LinearSolver`).
//!
//! ## Core Invariants
//! - **M5 State Transaction (§4.1):** Every Newton iteration and every LineSearch trial
//!   evaluates strictly from the fixed, immutable step-start `&CommittedState`. Rejected
//!   trials and cutbacks are discarded without ever mutating committed state; `commit_trial`
//!   is called atomically ONLY once an entire increment converges.
//! - **Cooperative Cancellation & Budgets (§3.4):** Checks `CancellationToken` and `Budget`
//!   (`max_wall_ms`, `max_iters`, `max_cutbacks`, `divergence_streak_limit`) at every
//!   iteration and increment boundary.
//! - **Multi-level Control (§6.1):** Exposes single-iteration (`step_iteration`), single-increment
//!   (`step_increment`), and composite adaptive load-stepping (`IncrementalNonlinearDriver` /
//!   `run_incremental`) supporting multi-segment loading-unloading paths and automatic cutback.
//! - **Telemetry & Convergence Order (§3.5, §7.2):** Emits structured `EventSink` events
//!   (`IterResidual`, `StepConverged`, `CutbackTriggered`, `StepFailed`) and provides
//!   `estimate_convergence_orders` implementing $p_k = \log(r_{k+1}/r_k) / \log(r_k/r_{k-1})$.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use kernel::data_plane::{CscMatrix, SparsityPattern};
use kernel::pass::VersionChain;
use kernel::plugin::{
    CommSideEffect, PluginDescriptor, PluginLifecycle, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::session::{Budget, CancellationToken};
use kernel::telemetry::{
    DiagnosticError, ErrorCode, ErrorDomain, Event, EventKind, EventSink, KernelResult,
};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use kits::variational::solver::{LinearSolver, NumericFactor, SymbolicFactor};
use kits::variational::system::PhysicalSystem;
use serde::{Deserialize, Serialize};

/// Canonical plugin slot for nonlinear solvers.
pub const NONLINEAR_SOLVER_SLOT: &str = "nonlinear_solver";

/// Canonical plugin ID for Full Newton-Raphson solver.
pub const NONLINEAR_NEWTON_ID: &str = "nonlinear.newton";

/// Canonical plugin ID for Modified Newton-Raphson solver (constant tangent per step).
pub const NONLINEAR_MODIFIED_NEWTON_ID: &str = "nonlinear.modified_newton";

fn make_nonlinear_descriptor(id: &str, description: &str) -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        id,
        NONLINEAR_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        description,
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "rel_tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-8 },
            "abs_tol": { "type": "number", "minimum": 0.0, "default": 1e-12 },
            "max_iters": { "type": "integer", "minimum": 1, "default": 25 },
            "divergence_factor": { "type": "number", "exclusiveMinimum": 1.0, "default": 1e6 }
        },
        "additionalProperties": false
    });
    desc.provides = vec![NONLINEAR_SOLVER_SLOT.to_string(), id.to_string()];
    desc.requires = vec!["linear_solver".to_string()];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["committed_state".to_string(), "physical_system".to_string()]);
    desc.write_slots = BTreeSet::from([
        "committed_state".to_string(),
        "system_solution".to_string(),
    ]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `nonlinear.newton` (§3.1).
pub fn newton_solver_descriptor() -> PluginDescriptor {
    make_nonlinear_descriptor(
        NONLINEAR_NEWTON_ID,
        "Full Newton-Raphson nonlinear solver with optional backtracking line search, adaptive cutback, and M5 transactional state commit",
    )
}

/// Static `PluginDescriptor` for `nonlinear.modified_newton` (§3.1).
pub fn modified_newton_solver_descriptor() -> PluginDescriptor {
    make_nonlinear_descriptor(
        NONLINEAR_MODIFIED_NEWTON_ID,
        "Modified Newton-Raphson nonlinear solver reusing step-start tangent factorization across iterations with M5 transactional state commit",
    )
}

/// Output of evaluating a candidate total displacement `u_trial` at `load_factor` strictly
/// from the fixed step-start `committed` state (§4.1 M5).
pub struct TrialEvaluation<T> {
    /// Tangent stiffness matrix `K_t` in the active solve space (required when `need_tangent == true`).
    pub tangent: Option<CscMatrix>,
    /// Internal force vector `f_int(u_trial)` evaluated from `committed`.
    pub f_int: Vec<f64>,
    /// External load vector `f_ext(load_factor)`.
    pub f_ext: Vec<f64>,
    /// Out-of-balance residual `r = f_ext(load_factor) - f_int(u_trial)` in active solve space.
    pub residual: Vec<f64>,
    /// Optional physical-space system snapshot retained untouched for reaction recovery.
    pub physical_system: Option<PhysicalSystem>,
    /// Opaque trial handle (e.g. trial Gauss-point material state) committed atomically ONLY on convergence.
    pub trial: T,
}

/// Firewall-compliant nonlinear assembly/constitutive callback trait.
///
/// Rust's borrow checker enforces the §4.1 M5 state transaction rule: `evaluate_trial`
/// receives an immutable `&Self::CommittedState` and MUST never mutate committed state or
/// accumulate onto prior unconverged trial states.
pub trait NonlinearEvaluator: Send + Sync {
    /// Immutable committed state at step start (e.g. committed Gauss-point history + displacements).
    type CommittedState: Clone + Send + Sync;
    /// Opaque trial state discarded on rejection/cutback or atomically committed on step convergence.
    type TrialHandle: Send + Sync;

    /// Number of active unknowns in `u_trial` and `residual`.
    fn num_dofs(&self) -> usize;

    /// Evaluates candidate displacement `u_trial` at `load_factor` strictly from `committed`.
    ///
    /// When `need_tangent == false` (line-search probes and Modified Newton iterations `> 0`),
    /// the evaluator may omit tangent assembly (`tangent: None`).
    fn evaluate_trial(
        &self,
        committed: &Self::CommittedState,
        u_trial: &[f64],
        load_factor: f64,
        need_tangent: bool,
    ) -> KernelResult<TrialEvaluation<Self::TrialHandle>>;

    /// Atomically commits a converged trial handle, returning the next `CommittedState`.
    fn commit_trial(
        &self,
        committed: &Self::CommittedState,
        u_converged: &[f64],
        load_factor: f64,
        trial: Self::TrialHandle,
    ) -> KernelResult<Self::CommittedState>;

    /// Estimates heap bytes owned by `committed` for bounded anchor memory accounting.
    fn estimate_state_bytes(&self, _committed: &Self::CommittedState) -> usize {
        std::mem::size_of::<Self::CommittedState>()
    }
}

/// Newton tangent update strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NewtonMethod {
    /// Re-assembles and re-factorizes `K_t` on every iteration (quadratic local convergence).
    FullNewton,
    /// Assembles and factorizes `K_t` once per load increment and reuses the numeric factor.
    ModifiedNewton,
}

/// Backtracking Armijo / directional-energy line-search configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LineSearchConfig {
    /// Maximum backtracking halvings per Newton iteration (default `8`).
    pub max_backtracks: usize,
    /// Step contraction factor in `(0, 1)` (default `0.5`).
    pub shrink_factor: f64,
    /// Minimum accepted step length `alpha` (default `1e-4`).
    pub min_alpha: f64,
    /// Armijo sufficient-decrease slope constant `c1` in `(0, 0.5)` (default `1e-4`).
    pub armijo_c1: f64,
    /// Optional directional energy decrease ratio tolerance `|g(alpha)| <= energy_tol * |g(0)|`.
    pub energy_tol: Option<f64>,
}

impl Default for LineSearchConfig {
    fn default() -> Self {
        Self {
            max_backtracks: 8,
            shrink_factor: 0.5,
            min_alpha: 1e-4,
            armijo_c1: 1e-4,
            energy_tol: None,
        }
    }
}

impl LineSearchConfig {
    pub fn validate(&self) -> KernelResult<()> {
        if !self.shrink_factor.is_finite()
            || self.shrink_factor <= 0.0
            || self.shrink_factor >= 1.0
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "LineSearch shrink_factor must be in (0, 1), got {}",
                    self.shrink_factor
                ),
            ));
        }
        if !self.min_alpha.is_finite() || self.min_alpha <= 0.0 || self.min_alpha > 1.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("LineSearch min_alpha must be in (0, 1], got {}", self.min_alpha),
            ));
        }
        if !self.armijo_c1.is_finite() || self.armijo_c1 <= 0.0 || self.armijo_c1 >= 0.5 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("LineSearch armijo_c1 must be in (0, 0.5), got {}", self.armijo_c1),
            ));
        }
        if let Some(et) = self.energy_tol {
            if !et.is_finite() || et <= 0.0 {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("LineSearch energy_tol must be finite and > 0, got {}", et),
                ));
            }
        }
        Ok(())
    }
}

/// Configuration for `FullNewtonSolver` and `ModifiedNewtonSolver`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NewtonConfig {
    pub method: NewtonMethod,
    /// Relative residual convergence tolerance `||r||_2 <= rel_tol * ref_norm`.
    pub rel_tol: f64,
    /// Absolute residual convergence tolerance `||r||_2 <= abs_tol`.
    pub abs_tol: f64,
    /// Maximum Newton iterations per load increment.
    pub max_iters: usize,
    /// Residual growth ratio (`r_k > divergence_factor * r_0`) triggering immediate divergence.
    pub divergence_factor: f64,
    /// Optional Armijo / energy backtracking line search.
    pub line_search: Option<LineSearchConfig>,
    /// Cooperative execution budget (`max_wall_ms`, `max_iters`, `max_cutbacks`, `divergence_streak_limit`).
    pub budget: Budget,
}

impl Default for NewtonConfig {
    fn default() -> Self {
        Self {
            method: NewtonMethod::FullNewton,
            rel_tol: 1e-8,
            abs_tol: 1e-12,
            max_iters: 25,
            divergence_factor: 1e6,
            line_search: None,
            budget: Budget::default(),
        }
    }
}

impl NewtonConfig {
    pub fn full_newton() -> Self {
        Self::default()
    }

    pub fn modified_newton() -> Self {
        Self {
            method: NewtonMethod::ModifiedNewton,
            max_iters: 60,
            ..Self::default()
        }
    }

    pub fn validate(&self) -> KernelResult<()> {
        if !self.rel_tol.is_finite() || self.rel_tol <= 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("NewtonConfig rel_tol must be finite and > 0, got {}", self.rel_tol),
            ));
        }
        if !self.abs_tol.is_finite() || self.abs_tol < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("NewtonConfig abs_tol must be finite and >= 0, got {}", self.abs_tol),
            ));
        }
        if self.max_iters == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "NewtonConfig max_iters must be >= 1",
            ));
        }
        if !self.divergence_factor.is_finite() || self.divergence_factor <= 1.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "NewtonConfig divergence_factor must be finite and > 1.0, got {}",
                    self.divergence_factor
                ),
            ));
        }
        if let Some(ls) = &self.line_search {
            ls.validate()?;
        }
        Ok(())
    }

    pub fn solver_id(&self) -> &'static str {
        match self.method {
            NewtonMethod::FullNewton => NONLINEAR_NEWTON_ID,
            NewtonMethod::ModifiedNewton => NONLINEAR_MODIFIED_NEWTON_ID,
        }
    }
}

/// Adaptive load-increment and cutback configuration for `IncrementalNonlinearDriver`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CutbackConfig {
    /// Initial increment size along each path segment (in load-factor units, `> 0`).
    pub initial_step_size: f64,
    /// Minimum allowed step size before aborting with cutback failure (`> 0`).
    pub min_step_size: f64,
    /// Maximum allowed step size (`>= initial_step_size`).
    pub max_step_size: f64,
    /// Step-size multiplier on cutback in `(0, 1)` (default `0.5`).
    pub cutback_factor: f64,
    /// Step-size growth multiplier after fast convergence (`>= 1.0`, default `1.5`).
    pub growth_factor: f64,
    /// Grow step size when a step converges in `<= growth_iter_threshold` iterations.
    pub growth_iter_threshold: usize,
    /// Maximum total cutbacks permitted across the incremental run.
    pub max_cutbacks: usize,
}

impl Default for CutbackConfig {
    fn default() -> Self {
        Self {
            initial_step_size: 0.25,
            min_step_size: 1e-4,
            max_step_size: 1.0,
            cutback_factor: 0.5,
            growth_factor: 1.5,
            growth_iter_threshold: 5,
            max_cutbacks: 12,
        }
    }
}

impl CutbackConfig {
    pub fn validate(&self) -> KernelResult<()> {
        if !self.initial_step_size.is_finite() || self.initial_step_size <= 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "CutbackConfig initial_step_size must be finite and > 0",
            ));
        }
        if !self.min_step_size.is_finite()
            || self.min_step_size <= 0.0
            || self.min_step_size > self.initial_step_size
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "CutbackConfig min_step_size must be in (0, initial_step_size]",
            ));
        }
        if !self.max_step_size.is_finite() || self.max_step_size < self.initial_step_size {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "CutbackConfig max_step_size must be >= initial_step_size",
            ));
        }
        if !self.cutback_factor.is_finite()
            || self.cutback_factor <= 0.0
            || self.cutback_factor >= 1.0
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "CutbackConfig cutback_factor must be in (0, 1)",
            ));
        }
        if !self.growth_factor.is_finite() || self.growth_factor < 1.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "CutbackConfig growth_factor must be finite and >= 1.0",
            ));
        }
        Ok(())
    }
}

/// Statistics for a single nonlinear load increment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepStats {
    pub load_factor: f64,
    pub iterations: usize,
    pub factorizations: usize,
    pub line_search_backtracks: usize,
    pub initial_residual: f64,
    pub final_residual: f64,
    pub final_rel_residual: f64,
    /// Dimensionless residual history `r_k / ref_norm` at each iteration (for §7.2 order check).
    pub rel_residual_history: Vec<f64>,
    /// Raw L2 residual history `||r_k||_2` at each iteration.
    pub residual_history: Vec<f64>,
    pub duration_ms: f64,
}

/// Status returned by a single Newton iteration (`step_iteration`).
#[derive(Debug, Clone, PartialEq)]
pub enum IterationOutcome {
    /// Increment converged within tolerance; `IterationState::take_converged_trial` extracts the handle.
    Converged {
        iteration: usize,
        residual_norm: f64,
        rel_residual: f64,
        alpha: f64,
    },
    /// Iteration made progress; continue stepping.
    Continue {
        iteration: usize,
        residual_norm: f64,
        rel_residual: f64,
        alpha: f64,
    },
    /// Increment failed to converge (max iterations, divergence, line-search failure, or recoverable numerical failure).
    Failed {
        iteration: usize,
        reason: DiagnosticError,
    },
}

/// Outcome of a single load increment (`step_increment`).
pub enum StepOutcome<T> {
    Converged {
        u_converged: Vec<f64>,
        trial: T,
        physical_system: Option<PhysicalSystem>,
        stats: StepStats,
    },
    NotConverged {
        reason: DiagnosticError,
        stats: StepStats,
    },
}

/// Live single-increment Newton state supporting interactive / Agent single-iteration stepping (§6.1).
pub struct IterationState<T> {
    pub config: NewtonConfig,
    pub load_factor: f64,
    pub step_id: usize,
    pub u_current: Vec<f64>,
    pub iteration: usize,
    pub factorizations: usize,
    pub line_search_backtracks: usize,
    pub divergence_streak: usize,
    pub ref_norm: f64,
    pub initial_residual: f64,
    pub prev_residual: f64,
    pub residual_history: Vec<f64>,
    pub rel_residual_history: Vec<f64>,
    pub converged: bool,
    started_at: Instant,
    versions: VersionChain,
    cached_pattern: Option<SparsityPattern>,
    cached_symbolic: Option<Box<dyn SymbolicFactor>>,
    cached_numeric: Option<Box<dyn NumericFactor>>,
    latest_eval: Option<TrialEvaluation<T>>,
    event_seq: u64,
}

impl<T> IterationState<T> {
    /// Initializes a single-increment Newton state at `load_factor` starting from `u_start`.
    pub fn new(config: NewtonConfig, step_id: usize, load_factor: f64, u_start: Vec<f64>) -> KernelResult<Self> {
        config.validate()?;
        if !load_factor.is_finite() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite target load_factor ({})", load_factor),
            ));
        }
        if u_start.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite initial displacement vector u_start",
            ));
        }
        Ok(Self {
            config,
            load_factor,
            step_id,
            u_current: u_start,
            iteration: 0,
            factorizations: 0,
            line_search_backtracks: 0,
            divergence_streak: 0,
            ref_norm: 1.0,
            initial_residual: 0.0,
            prev_residual: f64::INFINITY,
            residual_history: Vec::new(),
            rel_residual_history: Vec::new(),
            converged: false,
            started_at: Instant::now(),
            versions: VersionChain::new(),
            cached_pattern: None,
            cached_symbolic: None,
            cached_numeric: None,
            latest_eval: None,
            event_seq: 0,
        })
    }

    /// Reuses an existing symbolic factorization across consecutive increments when the
    /// tangent sparsity pattern is unchanged.
    fn with_reused_symbolic(
        mut self,
        versions: VersionChain,
        pattern: Option<SparsityPattern>,
        symbolic: Option<Box<dyn SymbolicFactor>>,
    ) -> Self {
        self.versions = versions;
        self.cached_pattern = pattern;
        self.cached_symbolic = symbolic;
        self
    }

    fn take_symbolic_cache(
        &mut self,
    ) -> (VersionChain, Option<SparsityPattern>, Option<Box<dyn SymbolicFactor>>) {
        (
            self.versions,
            self.cached_pattern.take(),
            self.cached_symbolic.take(),
        )
    }

    /// Consumes the converged trial handle after `IterationOutcome::Converged`.
    pub fn take_converged_trial(&mut self) -> Option<(Vec<f64>, T, Option<PhysicalSystem>)> {
        if !self.converged {
            return None;
        }
        let eval = self.latest_eval.take()?;
        Some((self.u_current.clone(), eval.trial, eval.physical_system))
    }

    pub fn stats(&self) -> StepStats {
        let final_residual = self.residual_history.last().copied().unwrap_or(0.0);
        let final_rel_residual = self.rel_residual_history.last().copied().unwrap_or(0.0);
        StepStats {
            load_factor: self.load_factor,
            iterations: self.iteration,
            factorizations: self.factorizations,
            line_search_backtracks: self.line_search_backtracks,
            initial_residual: self.initial_residual,
            final_residual,
            final_rel_residual,
            rel_residual_history: self.rel_residual_history.clone(),
            residual_history: self.residual_history.clone(),
            duration_ms: self.started_at.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn next_seq(&mut self) -> u64 {
        self.event_seq += 1;
        self.event_seq
    }
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

fn emit_event(sink: Option<&dyn EventSink>, seq: u64, source: &str, kind: EventKind) {
    if let Some(s) = sink {
        s.emit(Event {
            seq,
            timestamp_ms: 0,
            source: source.to_string(),
            kind,
        });
    }
}

fn validate_eval<T>(eval: &TrialEvaluation<T>, n: usize) -> KernelResult<()> {
    if eval.residual.len() != n || eval.f_int.len() != n || eval.f_ext.len() != n {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            format!(
                "NonlinearEvaluator length mismatch: expected {}, got residual {}, f_int {}, f_ext {}",
                n,
                eval.residual.len(),
                eval.f_int.len(),
                eval.f_ext.len()
            ),
        ));
    }
    if eval.residual.iter().any(|v| !v.is_finite())
        || eval.f_int.iter().any(|v| !v.is_finite())
        || eval.f_ext.iter().any(|v| !v.is_finite())
    {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            "Non-finite residual, f_int, or f_ext returned by NonlinearEvaluator",
        ));
    }
    Ok(())
}

/// Estimates local convergence orders $p_k = \log(r_{k+1}/r_k) / \log(r_k/r_{k-1})$ per §7.2.
///
/// Only consecutive triples satisfying strict decrease above the noise floor
/// (`r_{k-1} > r_k > r_{k+1} > noise_floor`) are included.
pub fn estimate_convergence_orders(residuals: &[f64], noise_floor: f64) -> Vec<f64> {
    if residuals.len() < 3 || !noise_floor.is_finite() || noise_floor < 0.0 {
        return Vec::new();
    }
    let mut orders = Vec::new();
    for w in residuals.windows(3) {
        let (r_prev, r_curr, r_next) = (w[0], w[1], w[2]);
        if !r_prev.is_finite() || !r_curr.is_finite() || !r_next.is_finite() {
            continue;
        }
        if r_prev > r_curr && r_curr > r_next && r_next > noise_floor {
            let denom = (r_curr / r_prev).ln();
            let numer = (r_next / r_curr).ln();
            if denom.is_finite() && numer.is_finite() && denom.abs() > 1e-15 {
                let p = numer / denom;
                if p.is_finite() {
                    orders.push(p);
                }
            }
        }
    }
    orders
}

/// Executes a single Newton iteration on `state`, strictly evaluating from immutable `committed`.
///
/// Cooperative budget/cancellation failures (`ErrorCode::BUDGET_EXHAUSTED`) propagate as `Err`;
/// recoverable numerical/constitutive failures return `Ok(IterationOutcome::Failed { .. })`
/// so callers or `IncrementalNonlinearDriver` can cut back cleanly.
pub fn step_iteration<E: NonlinearEvaluator>(
    state: &mut IterationState<E::TrialHandle>,
    evaluator: &E,
    committed: &E::CommittedState,
    linear_solver: &dyn LinearSolver,
    cancel: Option<&CancellationToken>,
    event_sink: Option<&dyn EventSink>,
) -> KernelResult<IterationOutcome> {
    if let Some(tok) = cancel {
        tok.check()?;
    }
    let elapsed_ms = state.started_at.elapsed().as_millis() as u64;
    state.config.budget.check_wall_ms(elapsed_ms)?;

    let n = evaluator.num_dofs();
    if state.u_current.len() != n {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            format!(
                "u_current length {} != evaluator.num_dofs() {}",
                state.u_current.len(),
                n
            ),
        ));
    }

    if state.converged {
        let res = state.residual_history.last().copied().unwrap_or(0.0);
        let rel = state.rel_residual_history.last().copied().unwrap_or(0.0);
        return Ok(IterationOutcome::Converged {
            iteration: state.iteration,
            residual_norm: res,
            rel_residual: rel,
            alpha: 1.0,
        });
    }

    let solver_id = state.config.solver_id();

    // Initial evaluation at iteration 0 before taking the first Newton step.
    if state.latest_eval.is_none() {
        let need_tangent = true;
        let eval0 = match evaluator.evaluate_trial(
            committed,
            &state.u_current,
            state.load_factor,
            need_tangent,
        ) {
            Ok(ev) => ev,
            Err(err) => {
                if err.code.as_str() == ErrorCode::BUDGET_EXHAUSTED {
                    return Err(err);
                }
                return Ok(IterationOutcome::Failed {
                    iteration: 0,
                    reason: err,
                });
            }
        };
        if let Err(err) = validate_eval(&eval0, n) {
            return Ok(IterationOutcome::Failed {
                iteration: 0,
                reason: err,
            });
        }
        let r0 = l2_norm(&eval0.residual);
        let f_ext_norm = l2_norm(&eval0.f_ext);
        state.ref_norm = f_ext_norm.max(r0).max(1.0);
        state.initial_residual = r0;
        state.prev_residual = r0;
        let rel0 = r0 / state.ref_norm;
        state.residual_history.push(r0);
        state.rel_residual_history.push(rel0);

        let seq = state.next_seq();
        emit_event(
            event_sink,
            seq,
            solver_id,
            EventKind::Custom {
                kind: "IterResidual".to_string(),
                payload: serde_json::json!({
                    "step_id": state.step_id,
                    "load_factor": state.load_factor,
                    "iteration": 0,
                    "residual": r0,
                    "rel_residual": rel0,
                    "alpha": 0.0,
                }),
            },
        );

        state.latest_eval = Some(eval0);
        if r0 <= state.config.abs_tol || rel0 <= state.config.rel_tol {
            state.converged = true;
            return Ok(IterationOutcome::Converged {
                iteration: 0,
                residual_norm: r0,
                rel_residual: rel0,
                alpha: 0.0,
            });
        }
    }

    // Check iteration budget before taking next Newton step.
    let next_iter = state.iteration + 1;
    if next_iter > state.config.max_iters {
        let err = DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::NUMERICAL_FAILURE,
            format!(
                "{} reached max_iters ({}) at load_factor {:.6} (rel_res = {:.3e})",
                solver_id,
                state.config.max_iters,
                state.load_factor,
                state.rel_residual_history.last().copied().unwrap_or(f64::NAN)
            ),
        )
        .with_context_usize("max_iters", state.config.max_iters)
        .with_context_f64("load_factor", state.load_factor);
        return Ok(IterationOutcome::Failed {
            iteration: state.iteration,
            reason: err,
        });
    }
    state.config.budget.check_iter(next_iter)?;

    let need_factorize = match state.config.method {
        NewtonMethod::FullNewton => true,
        NewtonMethod::ModifiedNewton => state.cached_numeric.is_none(),
    };

    if need_factorize {
        // Ensure we have a tangent at the current iterate (e.g. if previous iteration used
        // line search with `need_tangent = false`, evaluate tangent now strictly from `committed`).
        let has_tangent = state
            .latest_eval
            .as_ref()
            .and_then(|e| e.tangent.as_ref())
            .is_some();
        if !has_tangent {
            let eval_t = match evaluator.evaluate_trial(
                committed,
                &state.u_current,
                state.load_factor,
                true,
            ) {
                Ok(ev) => ev,
                Err(err) => {
                    if err.code.as_str() == ErrorCode::BUDGET_EXHAUSTED {
                        return Err(err);
                    }
                    return Ok(IterationOutcome::Failed {
                        iteration: state.iteration,
                        reason: err,
                    });
                }
            };
            if let Err(err) = validate_eval(&eval_t, n) {
                return Ok(IterationOutcome::Failed {
                    iteration: state.iteration,
                    reason: err,
                });
            }
            state.latest_eval = Some(eval_t);
        }

        let tangent = match state.latest_eval.as_ref().and_then(|e| e.tangent.as_ref()) {
            Some(k) => k,
            None => {
                return Ok(IterationOutcome::Failed {
                    iteration: state.iteration,
                    reason: DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::INVALID_ARGUMENT,
                        "NonlinearEvaluator returned tangent=None when need_tangent=true",
                    ),
                });
            }
        };

        let pat = tangent.pattern();
        let pattern_changed = state
            .cached_pattern
            .as_ref()
            .map(|p| *p != pat)
            .unwrap_or(true);
        if pattern_changed || state.cached_symbolic.is_none() {
            state.versions = state.versions.bump_pattern();
            let sym = match linear_solver.analyze(&pat, state.versions.pattern) {
                Ok(s) => s,
                Err(err) => {
                    return Ok(IterationOutcome::Failed {
                        iteration: state.iteration,
                        reason: err,
                    });
                }
            };
            state.cached_pattern = Some(pat);
            state.cached_symbolic = Some(sym);
        } else {
            state.versions = state.versions.bump_numeric();
        }

        let sym_ref = match state.cached_symbolic.as_deref() {
            Some(s) => s,
            None => {
                return Ok(IterationOutcome::Failed {
                    iteration: state.iteration,
                    reason: DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::NUMERICAL_FAILURE,
                        "Missing symbolic factor during Newton factorization",
                    ),
                });
            }
        };

        let num = match linear_solver.factorize(sym_ref, tangent, state.versions.numeric) {
            Ok(f) => f,
            Err(err) => {
                return Ok(IterationOutcome::Failed {
                    iteration: state.iteration,
                    reason: err,
                });
            }
        };
        state.cached_numeric = Some(num);
        state.factorizations += 1;
    }

    let residual_curr = match state.latest_eval.as_ref() {
        Some(ev) => ev.residual.clone(),
        None => {
            return Ok(IterationOutcome::Failed {
                iteration: state.iteration,
                reason: DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    "Missing current residual evaluation",
                ),
            });
        }
    };
    let r_curr_norm = l2_norm(&residual_curr);

    let mut du = vec![0.0_f64; n];
    if let Some(num) = state.cached_numeric.as_deref() {
        if let Err(err) = num.solve(&residual_curr, &mut du) {
            return Ok(IterationOutcome::Failed {
                iteration: state.iteration,
                reason: err,
            });
        }
    }
    if du.iter().any(|v| !v.is_finite()) {
        return Ok(IterationOutcome::Failed {
            iteration: state.iteration,
            reason: domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite Newton increment du",
            ),
        });
    }

    // Apply full step `alpha = 1.0` or backtracking LineSearch (strictly evaluating from `&committed`!).
    let (alpha_used, u_next, eval_next, r_next_norm) = if let Some(ls) = state.config.line_search {
        let g0 = -dot(&residual_curr, &du);
        let mut alpha = 1.0_f64;
        let mut accepted = None;
        let mut best_reduction: Option<(f64, Vec<f64>, TrialEvaluation<E::TrialHandle>, f64)> = None;

        for bt in 0..=ls.max_backtracks {
            if let Some(tok) = cancel {
                tok.check()?;
            }
            if bt > 0 {
                state.line_search_backtracks += 1;
            }
            let u_cand: Vec<f64> = state
                .u_current
                .iter()
                .zip(du.iter())
                .map(|(&u, &d)| u + alpha * d)
                .collect();

            let need_t = bt == 0 && state.config.method == NewtonMethod::FullNewton;
            match evaluator.evaluate_trial(committed, &u_cand, state.load_factor, need_t) {
                Ok(ev) if validate_eval(&ev, n).is_ok() => {
                    let r_cand = l2_norm(&ev.residual);
                    let rel_cand = r_cand / state.ref_norm;
                    let armijo_ok = r_cand <= (1.0 - ls.armijo_c1 * alpha) * r_curr_norm
                        || r_cand <= state.config.abs_tol
                        || rel_cand <= state.config.rel_tol;
                    let energy_ok = match ls.energy_tol {
                        Some(et) if g0.abs() > 1e-15 => {
                            let ga = -dot(&ev.residual, &du);
                            ga.abs() <= et * g0.abs()
                        }
                        _ => true,
                    };
                    if armijo_ok && energy_ok {
                        accepted = Some((alpha, u_cand, ev, r_cand));
                        break;
                    }
                    if r_cand < r_curr_norm {
                        let better = best_reduction
                            .as_ref()
                            .map(|(_, _, _, best_r)| r_cand < *best_r)
                            .unwrap_or(true);
                        if better {
                            best_reduction = Some((alpha, u_cand, ev, r_cand));
                        }
                    }
                }
                Ok(_) | Err(_) => {}
            }

            let next_alpha = alpha * ls.shrink_factor;
            if next_alpha < ls.min_alpha {
                break;
            }
            alpha = next_alpha;
        }

        match accepted.or(best_reduction) {
            Some(res) => res,
            None => {
                return Ok(IterationOutcome::Failed {
                    iteration: next_iter,
                    reason: DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::NUMERICAL_FAILURE,
                        format!(
                            "LineSearch failed to find a valid decreasing step at iteration {} (r_curr = {:.3e})",
                            next_iter, r_curr_norm
                        ),
                    )
                    .with_context_usize("iteration", next_iter)
                    .with_context_f64("residual", r_curr_norm),
                });
            }
        }
    } else {
        let u_cand: Vec<f64> = state
            .u_current
            .iter()
            .zip(du.iter())
            .map(|(&u, &d)| u + d)
            .collect();
        let need_t = state.config.method == NewtonMethod::FullNewton;
        let ev = match evaluator.evaluate_trial(committed, &u_cand, state.load_factor, need_t) {
            Ok(e) => e,
            Err(err) => {
                if err.code.as_str() == ErrorCode::BUDGET_EXHAUSTED {
                    return Err(err);
                }
                return Ok(IterationOutcome::Failed {
                    iteration: next_iter,
                    reason: err,
                });
            }
        };
        if let Err(err) = validate_eval(&ev, n) {
            return Ok(IterationOutcome::Failed {
                iteration: next_iter,
                reason: err,
            });
        }
        let r_cand = l2_norm(&ev.residual);
        (1.0, u_cand, ev, r_cand)
    };

    state.iteration = next_iter;
    state.u_current = u_next;
    state.latest_eval = Some(eval_next);

    let rel_next = r_next_norm / state.ref_norm;
    state.residual_history.push(r_next_norm);
    state.rel_residual_history.push(rel_next);

    // Emit IterResidual telemetry event.
    let seq = state.next_seq();
    emit_event(
        event_sink,
        seq,
        solver_id,
        EventKind::Custom {
            kind: "IterResidual".to_string(),
            payload: serde_json::json!({
                "step_id": state.step_id,
                "load_factor": state.load_factor,
                "iteration": next_iter,
                "residual": r_next_norm,
                "rel_residual": rel_next,
                "alpha": alpha_used,
            }),
        },
    );
    let seq_m = state.next_seq();
    emit_event(
        event_sink,
        seq_m,
        solver_id,
        EventKind::Metric {
            name: "residual".to_string(),
            value: rel_next,
            unit: None,
            tags: BTreeMap::from([
                ("step_id".to_string(), state.step_id.to_string()),
                ("iter".to_string(), next_iter.to_string()),
            ]),
        },
    );

    // Track divergence streak & check cooperative budget limit (§3.4).
    if r_next_norm > state.prev_residual * 1.0001 {
        state.divergence_streak += 1;
    } else {
        state.divergence_streak = 0;
    }
    state.prev_residual = r_next_norm;

    // Convergence check.
    if r_next_norm <= state.config.abs_tol || rel_next <= state.config.rel_tol {
        state.converged = true;
        return Ok(IterationOutcome::Converged {
            iteration: next_iter,
            residual_norm: r_next_norm,
            rel_residual: rel_next,
            alpha: alpha_used,
        });
    }

    // Check cooperative divergence_streak_limit (returns BudgetExhausted Err to abort cleanly!).
    state
        .config
        .budget
        .check_divergence_streak(state.divergence_streak)?;

    // Catastrophic blow-up check (allows cutback).
    if state.initial_residual > 0.0
        && r_next_norm > state.config.divergence_factor * state.initial_residual
    {
        return Ok(IterationOutcome::Failed {
            iteration: next_iter,
            reason: DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "{} diverged at iteration {}: residual {:.3e} > {:.1e} * initial {:.3e}",
                    solver_id,
                    next_iter,
                    r_next_norm,
                    state.config.divergence_factor,
                    state.initial_residual
                ),
            )
            .with_context_usize("iteration", next_iter)
            .with_context_f64("residual", r_next_norm),
        });
    }

    Ok(IterationOutcome::Continue {
        iteration: next_iter,
        residual_norm: r_next_norm,
        rel_residual: rel_next,
        alpha: alpha_used,
    })
}

/// Runs a single load increment to convergence (or recoverable failure) without committing `committed`.
///
/// The caller commits the returned `trial` atomically via `evaluator.commit_trial` ONLY
/// upon `StepOutcome::Converged`.
pub fn step_increment<E: NonlinearEvaluator>(
    config: &NewtonConfig,
    step_id: usize,
    committed: &E::CommittedState,
    u_start: &[f64],
    load_factor: f64,
    evaluator: &E,
    linear_solver: &dyn LinearSolver,
    cancel: Option<&CancellationToken>,
    event_sink: Option<&dyn EventSink>,
) -> KernelResult<StepOutcome<E::TrialHandle>> {
    let mut state = IterationState::new(config.clone(), step_id, load_factor, u_start.to_vec())?;
    loop {
        match step_iteration(
            &mut state,
            evaluator,
            committed,
            linear_solver,
            cancel,
            event_sink,
        )? {
            IterationOutcome::Converged { .. } => {
                let stats = state.stats();
                let (u_converged, trial, physical_system) =
                    state.take_converged_trial().ok_or_else(|| {
                        DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::NUMERICAL_FAILURE,
                            "Missing converged trial handle",
                        )
                    })?;
                return Ok(StepOutcome::Converged {
                    u_converged,
                    trial,
                    physical_system,
                    stats,
                });
            }
            IterationOutcome::Continue { .. } => {}
            IterationOutcome::Failed { reason, .. } => {
                return Ok(StepOutcome::NotConverged {
                    reason,
                    stats: state.stats(),
                });
            }
        }
    }
}

static NEXT_ANCHOR_ID: AtomicU64 = AtomicU64::new(1);

/// Lightweight streaming summary emitted at commit time for each converged load increment (P1-5).
///
/// Unlike storing full `converged_u` per step, this stays O(1) per increment regardless of DOF count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IncrementSummary {
    pub step_index: usize,
    pub load_factor: f64,
    pub step_size: f64,
    pub iterations: usize,
    pub factorizations: usize,
    pub line_search_backtracks: usize,
    pub residual_norm: f64,
    pub rel_residual: f64,
    pub max_abs_u: f64,
    pub converged: bool,
    pub cutbacks: usize,
}

/// Bounded memory retention policy for `IncrementalNonlinearDriver` (P1-5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnchorRetentionPolicy {
    /// Maximum number of recent converged anchors retained (default `3`).
    pub max_anchors: usize,
    /// Optional total byte budget across retained anchors (oldest anchors evicted when exceeded).
    pub max_anchor_bytes: Option<usize>,
    /// Whether `IncrementRecord::converged_u` retains full displacement vectors for every step.
    /// Defaults to `false` to prevent O(N_steps * N_dofs) memory growth on large models.
    pub retain_all_step_displacements: bool,
}

impl Default for AnchorRetentionPolicy {
    fn default() -> Self {
        Self {
            max_anchors: 3,
            max_anchor_bytes: None,
            retain_all_step_displacements: false,
        }
    }
}

/// Model & material version fingerprints governing nonlinear anchor compatibility (P1-5).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnchorCompatibility {
    pub model_version_hash: String,
    pub material_version: String,
}

/// Path-aware converged nonlinear state anchor (P1-5).
///
/// Retains the full `path_cursor` (all committed load factors up to `step_index`) alongside
/// `model_version_hash` and `material_version` so resuming a path-dependent elastoplastic
/// analysis rejects incompatible model/material edits or divergent loading histories
/// (e.g. monotonic `[0.5]` vs load-unload `[0.5, 1.0, 0.5]`).
#[derive(Debug, Clone)]
pub struct NonlinearAnchor<C> {
    pub anchor_id: u64,
    pub model_version_hash: String,
    pub material_version: String,
    pub step_index: usize,
    pub path_cursor: Vec<f64>,
    pub load_factor: f64,
    pub displacement: Vec<f64>,
    pub committed_state: C,
    pub estimated_bytes: usize,
}

impl<C> NonlinearAnchor<C> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_version_hash: impl Into<String>,
        material_version: impl Into<String>,
        step_index: usize,
        path_cursor: Vec<f64>,
        load_factor: f64,
        displacement: Vec<f64>,
        committed_state: C,
        state_bytes: usize,
    ) -> Self {
        let model_version_hash = model_version_hash.into();
        let material_version = material_version.into();
        let estimated_bytes = displacement.len() * std::mem::size_of::<f64>()
            + path_cursor.len() * std::mem::size_of::<f64>()
            + model_version_hash.len()
            + material_version.len()
            + state_bytes;
        Self {
            anchor_id: NEXT_ANCHOR_ID.fetch_add(1, Ordering::Relaxed),
            model_version_hash,
            material_version,
            step_index,
            path_cursor,
            load_factor,
            displacement,
            committed_state,
            estimated_bytes,
        }
    }

    /// Returns `true` iff model hash, material version, and committed `path_cursor` match
    /// the expected values (using default path tolerance `1e-12`).
    pub fn is_compatible_with(
        &self,
        expected_model_version_hash: &str,
        expected_material_version: &str,
        expected_path_prefix: &[f64],
    ) -> bool {
        self.is_compatible_with_tol(
            expected_model_version_hash,
            expected_material_version,
            expected_path_prefix,
            1e-12,
        )
    }

    /// Returns `true` iff model hash, material version, and committed `path_cursor` match
    /// within `path_tol`.
    pub fn is_compatible_with_tol(
        &self,
        expected_model_version_hash: &str,
        expected_material_version: &str,
        expected_path_prefix: &[f64],
        path_tol: f64,
    ) -> bool {
        if self.model_version_hash != expected_model_version_hash {
            return false;
        }
        if self.material_version != expected_material_version {
            return false;
        }
        if self.path_cursor.len() != expected_path_prefix.len() {
            return false;
        }
        self.path_cursor
            .iter()
            .zip(expected_path_prefix.iter())
            .all(|(a, b)| (a - b).abs() <= path_tol)
    }

    /// Validates compatibility and returns a structured `VERSION_MISMATCH` diagnostic on failure.
    pub fn verify_compatible(
        &self,
        expected_model_version_hash: &str,
        expected_material_version: &str,
        expected_path_prefix: &[f64],
    ) -> KernelResult<()> {
        if self.material_version != expected_material_version {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::VERSION_MISMATCH,
                format!(
                    "Incompatible nonlinear anchor #{}: material_version '{}' != expected '{}'",
                    self.anchor_id, self.material_version, expected_material_version
                ),
            )
            .with_context_str("mismatch_kind", "material_version")
            .with_context_u64("anchor_id", self.anchor_id)
            .with_context_str("anchor_material_version", &self.material_version)
            .with_context_str("expected_material_version", expected_material_version));
        }
        if self.model_version_hash != expected_model_version_hash {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::VERSION_MISMATCH,
                format!(
                    "Incompatible nonlinear anchor #{}: model_version_hash '{}' != expected '{}'",
                    self.anchor_id, self.model_version_hash, expected_model_version_hash
                ),
            )
            .with_context_str("mismatch_kind", "model_version_hash")
            .with_context_u64("anchor_id", self.anchor_id)
            .with_context_str("anchor_model_version_hash", &self.model_version_hash)
            .with_context_str("expected_model_version_hash", expected_model_version_hash));
        }
        if self.path_cursor.len() != expected_path_prefix.len()
            || !self
                .path_cursor
                .iter()
                .zip(expected_path_prefix.iter())
                .all(|(a, b)| (a - b).abs() <= 1e-12)
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::VERSION_MISMATCH,
                format!(
                    "Incompatible nonlinear anchor #{}: path_cursor {:?} != expected {:?}",
                    self.anchor_id, self.path_cursor, expected_path_prefix
                ),
            )
            .with_context_str("mismatch_kind", "path_cursor")
            .with_context_u64("anchor_id", self.anchor_id)
            .with_context("anchor_path_cursor", serde_json::json!(self.path_cursor))
            .with_context(
                "expected_path_prefix",
                serde_json::json!(expected_path_prefix),
            ));
        }
        Ok(())
    }
}

/// Bounded ring buffer of converged nonlinear anchors enforcing count and optional byte caps.
#[derive(Debug, Clone)]
struct AnchorRing<C> {
    policy: AnchorRetentionPolicy,
    entries: VecDeque<NonlinearAnchor<C>>,
    total_bytes: usize,
}

impl<C> AnchorRing<C> {
    fn new(policy: AnchorRetentionPolicy) -> Self {
        Self {
            policy,
            entries: VecDeque::with_capacity(policy.max_anchors.min(16)),
            total_bytes: 0,
        }
    }

    fn push(&mut self, anchor: NonlinearAnchor<C>) {
        if self.policy.max_anchors == 0 {
            return;
        }
        if let Some(max_bytes) = self.policy.max_anchor_bytes {
            if anchor.estimated_bytes > max_bytes {
                // Single anchor exceeds configured byte budget; evict stale anchors and do not overflow.
                self.entries.clear();
                self.total_bytes = 0;
                return;
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(anchor.estimated_bytes);
        self.entries.push_back(anchor);

        while self.entries.len() > self.policy.max_anchors {
            if let Some(evicted) = self.entries.pop_front() {
                self.total_bytes = self.total_bytes.saturating_sub(evicted.estimated_bytes);
            }
        }
        if let Some(max_bytes) = self.policy.max_anchor_bytes {
            while self.total_bytes > max_bytes && !self.entries.is_empty() {
                if let Some(evicted) = self.entries.pop_front() {
                    self.total_bytes = self.total_bytes.saturating_sub(evicted.estimated_bytes);
                }
            }
        }
    }

    fn latest(&self) -> Option<&NonlinearAnchor<C>> {
        self.entries.back()
    }

    fn into_vec(self) -> Vec<NonlinearAnchor<C>> {
        self.entries.into_iter().collect()
    }
}

/// Failure outcome returned by `run_incremental_with_anchors` / `resume_from_anchor`,
/// preserving streaming summaries and the bounded retained anchors (including the last
/// valid converged anchor before failure) for inspection and safe solver resume.
#[derive(Debug, Clone)]
pub struct IncrementalFailure<C> {
    pub error: DiagnosticError,
    pub summaries: Vec<IncrementSummary>,
    pub anchors: Vec<NonlinearAnchor<C>>,
    pub last_valid_anchor: Option<NonlinearAnchor<C>>,
    pub path_cursor: Vec<f64>,
    pub total_cutbacks: usize,
    pub total_iterations: usize,
    pub total_factorizations: usize,
    pub total_duration_ms: f64,
}

/// Record of a single committed increment in `IncrementalResult`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IncrementRecord {
    pub step_id: usize,
    pub load_factor: f64,
    pub step_size: f64,
    /// Populated only when `AnchorRetentionPolicy::retain_all_step_displacements == true`;
    /// empty by default to keep memory bounded on large models.
    pub converged_u: Vec<f64>,
    pub stats: StepStats,
}

/// Complete output of `IncrementalNonlinearDriver::run_incremental`.
#[derive(Debug, Clone)]
pub struct IncrementalResult<C> {
    pub committed_state: C,
    pub final_u: Vec<f64>,
    pub final_load_factor: f64,
    pub increments: Vec<IncrementRecord>,
    /// Lightweight streaming summaries computed at commit time for every converged increment.
    pub summaries: Vec<IncrementSummary>,
    /// Bounded recent converged state anchors retained per `AnchorRetentionPolicy`.
    pub anchors: Vec<NonlinearAnchor<C>>,
    /// Ordered sequence of all committed load factors reached across the run.
    pub path_cursor: Vec<f64>,
    pub total_cutbacks: usize,
    pub total_iterations: usize,
    pub total_factorizations: usize,
    pub total_duration_ms: f64,
}

impl<C> IncrementalResult<C> {
    /// Returns the most recently retained converged anchor, if any.
    pub fn last_anchor(&self) -> Option<&NonlinearAnchor<C>> {
        self.anchors.last()
    }
}

/// Composite adaptive incremental load-stepping & cutback driver for SOL 106 (M5/M6).
///
/// Supports monotonic (`&[1.0]`) and arbitrary multi-segment loading-unloading-reloading
/// paths (e.g. `&[1.0, 0.0, 1.2]`), automatically halving step size on non-convergence or
/// constitutive failure (`ReturnMappingDiverged`) while keeping `committed` state untouched.
///
/// Emits lightweight streaming `IncrementSummary` records at commit time and retains a
/// memory-bounded ring of path-aware `NonlinearAnchor`s for failure inspection and resume.
#[derive(Debug, Clone, Default)]
pub struct IncrementalNonlinearDriver {
    pub newton: NewtonConfig,
    pub cutback: CutbackConfig,
    pub retention: AnchorRetentionPolicy,
    pub compatibility: AnchorCompatibility,
}

impl IncrementalNonlinearDriver {
    pub fn new(newton: NewtonConfig, cutback: CutbackConfig) -> KernelResult<Self> {
        newton.validate()?;
        cutback.validate()?;
        Ok(Self {
            newton,
            cutback,
            retention: AnchorRetentionPolicy::default(),
            compatibility: AnchorCompatibility::default(),
        })
    }

    pub fn with_retention(mut self, retention: AnchorRetentionPolicy) -> Self {
        self.retention = retention;
        self
    }

    pub fn with_compatibility(
        mut self,
        model_version_hash: impl Into<String>,
        material_version: impl Into<String>,
    ) -> Self {
        self.compatibility = AnchorCompatibility {
            model_version_hash: model_version_hash.into(),
            material_version: material_version.into(),
        };
        self
    }

    /// Runs the full incremental nonlinear analysis along `load_targets` starting from
    /// `(initial_committed, initial_u, initial_load_factor)`.
    ///
    /// On error or cooperative cancellation, `initial_committed` is untouched and the
    /// returned error includes structured context (step, load_factor, cutbacks).
    #[allow(clippy::too_many_arguments)]
    pub fn run_incremental<E: NonlinearEvaluator>(
        &self,
        initial_committed: E::CommittedState,
        initial_u: &[f64],
        initial_load_factor: f64,
        load_targets: &[f64],
        evaluator: &E,
        linear_solver: &dyn LinearSolver,
        cancel: Option<&CancellationToken>,
        event_sink: Option<&dyn EventSink>,
    ) -> KernelResult<IncrementalResult<E::CommittedState>> {
        self.run_incremental_with_anchors(
            initial_committed,
            initial_u,
            initial_load_factor,
            load_targets,
            evaluator,
            linear_solver,
            cancel,
            event_sink,
            None,
        )
        .map_err(|failure| failure.error)
    }

    /// Runs the incremental nonlinear analysis with optional streaming commit observer,
    /// returning `Err(IncrementalFailure)` with the last valid converged anchor on failure.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn run_incremental_with_anchors<E: NonlinearEvaluator>(
        &self,
        initial_committed: E::CommittedState,
        initial_u: &[f64],
        initial_load_factor: f64,
        load_targets: &[f64],
        evaluator: &E,
        linear_solver: &dyn LinearSolver,
        cancel: Option<&CancellationToken>,
        event_sink: Option<&dyn EventSink>,
        on_commit: Option<
            &mut dyn FnMut(&IncrementSummary, &[f64], &E::CommittedState) -> KernelResult<()>,
        >,
    ) -> Result<IncrementalResult<E::CommittedState>, IncrementalFailure<E::CommittedState>> {
        self.run_incremental_inner(
            initial_committed,
            initial_u,
            initial_load_factor,
            0,
            Vec::new(),
            None,
            load_targets,
            evaluator,
            linear_solver,
            cancel,
            event_sink,
            on_commit,
        )
    }

    /// Validates `anchor` against `(expected_model_version_hash, expected_material_version, expected_path_prefix)`
    /// and resumes stepping along `remaining_load_targets` using this driver's solver/method/cutback settings.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn resume_from_anchor<E: NonlinearEvaluator>(
        &self,
        anchor: &NonlinearAnchor<E::CommittedState>,
        expected_model_version_hash: &str,
        expected_material_version: &str,
        expected_path_prefix: &[f64],
        remaining_load_targets: &[f64],
        evaluator: &E,
        linear_solver: &dyn LinearSolver,
        cancel: Option<&CancellationToken>,
        event_sink: Option<&dyn EventSink>,
        on_commit: Option<
            &mut dyn FnMut(&IncrementSummary, &[f64], &E::CommittedState) -> KernelResult<()>,
        >,
    ) -> Result<IncrementalResult<E::CommittedState>, IncrementalFailure<E::CommittedState>> {
        if let Err(err) = anchor.verify_compatible(
            expected_model_version_hash,
            expected_material_version,
            expected_path_prefix,
        ) {
            return Err(IncrementalFailure {
                error: err,
                summaries: Vec::new(),
                anchors: Vec::new(),
                last_valid_anchor: Some(anchor.clone()),
                path_cursor: anchor.path_cursor.clone(),
                total_cutbacks: 0,
                total_iterations: 0,
                total_factorizations: 0,
                total_duration_ms: 0.0,
            });
        }

        self.run_incremental_inner(
            anchor.committed_state.clone(),
            &anchor.displacement,
            anchor.load_factor,
            anchor.step_index,
            anchor.path_cursor.clone(),
            Some(anchor.clone()),
            remaining_load_targets,
            evaluator,
            linear_solver,
            cancel,
            event_sink,
            on_commit,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_incremental_inner<E: NonlinearEvaluator>(
        &self,
        initial_committed: E::CommittedState,
        initial_u: &[f64],
        initial_load_factor: f64,
        initial_step_index: usize,
        initial_path_cursor: Vec<f64>,
        seed_anchor: Option<NonlinearAnchor<E::CommittedState>>,
        load_targets: &[f64],
        evaluator: &E,
        linear_solver: &dyn LinearSolver,
        cancel: Option<&CancellationToken>,
        event_sink: Option<&dyn EventSink>,
        mut on_commit: Option<
            &mut dyn FnMut(&IncrementSummary, &[f64], &E::CommittedState) -> KernelResult<()>,
        >,
    ) -> Result<IncrementalResult<E::CommittedState>, IncrementalFailure<E::CommittedState>> {
        let run_start = Instant::now();
        let make_early_failure = |error: DiagnosticError| IncrementalFailure {
            error,
            summaries: Vec::new(),
            anchors: seed_anchor.iter().cloned().collect(),
            last_valid_anchor: seed_anchor.clone(),
            path_cursor: initial_path_cursor.clone(),
            total_cutbacks: 0,
            total_iterations: 0,
            total_factorizations: 0,
            total_duration_ms: run_start.elapsed().as_secs_f64() * 1000.0,
        };

        if let Err(e) = self.newton.validate() {
            return Err(make_early_failure(e));
        }
        if let Err(e) = self.cutback.validate() {
            return Err(make_early_failure(e));
        }
        if !initial_load_factor.is_finite()
            || load_targets.iter().any(|v| !v.is_finite())
            || initial_u.iter().any(|v| !v.is_finite())
        {
            return Err(make_early_failure(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite initial load factor, target load factor, or displacement",
            )));
        }
        if initial_u.len() != evaluator.num_dofs() {
            return Err(make_early_failure(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "initial_u length {} != evaluator.num_dofs() {}",
                    initial_u.len(),
                    evaluator.num_dofs()
                ),
            )));
        }

        let solver_id = self.newton.solver_id();

        let mut committed = initial_committed;
        let mut u_committed = initial_u.to_vec();
        let mut current_lambda = initial_load_factor;

        let mut increments = Vec::new();
        let mut summaries = Vec::new();
        let mut path_cursor = initial_path_cursor;
        let mut anchor_ring = AnchorRing::new(self.retention);
        let mut last_valid_anchor: Option<NonlinearAnchor<E::CommittedState>> = seed_anchor.clone();
        if let Some(seed) = seed_anchor {
            anchor_ring.push(seed);
        }

        let mut total_cutbacks = 0usize;
        let mut step_cutbacks = 0usize;
        let mut total_iterations = 0usize;
        let mut total_factorizations = 0usize;
        let mut step_id = initial_step_index;
        let mut seq = 0u64;

        // Reuse symbolic factorization across increments whenever tangent sparsity pattern is unchanged.
        let mut sym_versions = VersionChain::new();
        let mut cached_pattern: Option<SparsityPattern> = None;
        let mut cached_symbolic: Option<Box<dyn SymbolicFactor>> = None;

        macro_rules! abort_with_failure {
            ($err:expr) => {{
                let mut err_with_anchor = $err;
                if let Some(ref anc) = last_valid_anchor {
                    err_with_anchor = err_with_anchor
                        .with_context_u64("last_valid_anchor_id", anc.anchor_id)
                        .with_context_usize("last_valid_anchor_step_index", anc.step_index)
                        .with_context_f64("last_valid_anchor_load_factor", anc.load_factor);
                }
                let anchors_vec = anchor_ring.into_vec();
                return Err(IncrementalFailure {
                    error: err_with_anchor,
                    summaries,
                    anchors: anchors_vec,
                    last_valid_anchor,
                    path_cursor,
                    total_cutbacks,
                    total_iterations,
                    total_factorizations,
                    total_duration_ms: run_start.elapsed().as_secs_f64() * 1000.0,
                });
            }};
        }

        for &target in load_targets {
            let mut dt = self.cutback.initial_step_size;

            while (target - current_lambda).abs() > 1e-12 {
                if let Some(tok) = cancel {
                    if let Err(err) = tok.check() {
                        seq += 1;
                        emit_event(
                            event_sink,
                            seq,
                            solver_id,
                            EventKind::Failure { error: err.clone() },
                        );
                        abort_with_failure!(err);
                    }
                }
                let elapsed_ms = run_start.elapsed().as_millis() as u64;
                if let Err(err) = self.newton.budget.check_wall_ms(elapsed_ms) {
                    seq += 1;
                    emit_event(
                        event_sink,
                        seq,
                        solver_id,
                        EventKind::Failure { error: err.clone() },
                    );
                    abort_with_failure!(err);
                }

                let remaining = target - current_lambda;
                let dir = remaining.signum();
                let step_mag = dt.min(remaining.abs());
                let next_lambda = if (remaining.abs() - step_mag).abs() <= 1e-12 {
                    target
                } else {
                    current_lambda + dir * step_mag
                };

                let attempt_step_id = step_id + 1;
                let iter_state_res = IterationState::new(
                    self.newton.clone(),
                    attempt_step_id,
                    next_lambda,
                    u_committed.clone(),
                );
                let mut iter_state = match iter_state_res {
                    Ok(st) => st.with_reused_symbolic(
                        sym_versions,
                        cached_pattern.take(),
                        cached_symbolic.take(),
                    ),
                    Err(e) => abort_with_failure!(e),
                };

                let attempt_outcome: StepOutcome<E::TrialHandle> = loop {
                    match step_iteration(
                        &mut iter_state,
                        evaluator,
                        &committed,
                        linear_solver,
                        cancel,
                        event_sink,
                    ) {
                        Ok(IterationOutcome::Converged { .. }) => {
                            let stats = iter_state.stats();
                            let Some((u_conv, trial, physical_system)) =
                                iter_state.take_converged_trial()
                            else {
                                abort_with_failure!(DiagnosticError::new(
                                    ErrorDomain::PLUGIN,
                                    ErrorCode::NUMERICAL_FAILURE,
                                    "Missing converged trial handle",
                                ));
                            };
                            break StepOutcome::Converged {
                                u_converged: u_conv,
                                trial,
                                physical_system,
                                stats,
                            };
                        }
                        Ok(IterationOutcome::Continue { .. }) => {}
                        Ok(IterationOutcome::Failed { reason, .. }) => {
                            break StepOutcome::NotConverged {
                                reason,
                                stats: iter_state.stats(),
                            };
                        }
                        Err(hard_err) => {
                            seq += 1;
                            emit_event(
                                event_sink,
                                seq,
                                solver_id,
                                EventKind::Failure {
                                    error: hard_err.clone(),
                                },
                            );
                            abort_with_failure!(hard_err);
                        }
                    }
                };

                let (v_back, pat_back, sym_back) = iter_state.take_symbolic_cache();
                sym_versions = v_back;
                cached_pattern = pat_back;
                cached_symbolic = sym_back;

                match attempt_outcome {
                    StepOutcome::Converged {
                        u_converged,
                        trial,
                        stats,
                        ..
                    } => {
                        // Atomic M5 commit ONLY after full step convergence (§4.1)!
                        committed = match evaluator.commit_trial(
                            &committed,
                            &u_converged,
                            next_lambda,
                            trial,
                        ) {
                            Ok(c) => c,
                            Err(e) => abort_with_failure!(e),
                        };
                        u_committed = u_converged.clone();
                        current_lambda = next_lambda;
                        step_id = attempt_step_id;
                        path_cursor.push(current_lambda);

                        total_iterations += stats.iterations;
                        total_factorizations += stats.factorizations;

                        let max_abs_u = u_committed
                            .iter()
                            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                        let summary = IncrementSummary {
                            step_index: step_id,
                            load_factor: current_lambda,
                            step_size: step_mag,
                            iterations: stats.iterations,
                            factorizations: stats.factorizations,
                            line_search_backtracks: stats.line_search_backtracks,
                            residual_norm: stats.final_residual,
                            rel_residual: stats.final_rel_residual,
                            max_abs_u,
                            converged: true,
                            cutbacks: step_cutbacks,
                        };
                        step_cutbacks = 0;

                        if let Some(cb) = on_commit.as_deref_mut() {
                            if let Err(cb_err) = cb(&summary, &u_committed, &committed) {
                                abort_with_failure!(cb_err);
                            }
                        }

                        // Capture bounded path-aware anchor for this committed step.
                        let state_bytes = evaluator.estimate_state_bytes(&committed);
                        let anchor = NonlinearAnchor::new(
                            &self.compatibility.model_version_hash,
                            &self.compatibility.material_version,
                            step_id,
                            path_cursor.clone(),
                            current_lambda,
                            u_committed.clone(),
                            committed.clone(),
                            state_bytes,
                        );
                        last_valid_anchor = Some(anchor.clone());
                        anchor_ring.push(anchor);

                        seq += 1;
                        emit_event(
                            event_sink,
                            seq,
                            solver_id,
                            EventKind::Custom {
                                kind: "StepConverged".to_string(),
                                payload: serde_json::json!({
                                    "step_id": step_id,
                                    "load_factor": current_lambda,
                                    "step_size": step_mag,
                                    "iterations": stats.iterations,
                                    "factorizations": stats.factorizations,
                                    "final_rel_residual": stats.final_rel_residual,
                                    "max_abs_u": max_abs_u,
                                }),
                            },
                        );
                        seq += 1;
                        emit_event(
                            event_sink,
                            seq,
                            solver_id,
                            EventKind::Timing {
                                name: format!("step_{}", step_id),
                                duration_ms: stats.duration_ms,
                            },
                        );

                        if stats.iterations <= self.cutback.growth_iter_threshold {
                            dt = (step_mag * self.cutback.growth_factor)
                                .min(self.cutback.max_step_size);
                        }

                        summaries.push(summary);
                        increments.push(IncrementRecord {
                            step_id,
                            load_factor: current_lambda,
                            step_size: step_mag,
                            converged_u: if self.retention.retain_all_step_displacements {
                                u_converged
                            } else {
                                Vec::new()
                            },
                            stats,
                        });
                    }
                    StepOutcome::NotConverged { reason, stats } => {
                        // Trial is dropped automatically; `committed` and `u_committed` are UNTOUCHED!
                        total_iterations += stats.iterations;
                        total_factorizations += stats.factorizations;
                        total_cutbacks += 1;
                        step_cutbacks += 1;

                        let next_dt = step_mag * self.cutback.cutback_factor;
                        seq += 1;
                        emit_event(
                            event_sink,
                            seq,
                            solver_id,
                            EventKind::Custom {
                                kind: "CutbackTriggered".to_string(),
                                payload: serde_json::json!({
                                    "step_id": attempt_step_id,
                                    "from_load_factor": current_lambda,
                                    "failed_load_factor": next_lambda,
                                    "old_step_size": step_mag,
                                    "new_step_size": next_dt,
                                    "total_cutbacks": total_cutbacks,
                                    "reason": reason.message,
                                }),
                            },
                        );

                        if let Err(budget_err) = self.newton.budget.check_cutbacks(total_cutbacks) {
                            abort_with_failure!(budget_err);
                        }
                        if total_cutbacks > self.cutback.max_cutbacks
                            || next_dt < self.cutback.min_step_size
                        {
                            let fail_err = DiagnosticError::new(
                                ErrorDomain::PLUGIN,
                                ErrorCode::NUMERICAL_FAILURE,
                                format!(
                                    "Incremental nonlinear step failed after {} cutback(s) at load_factor {:.6} (next_dt {:.3e} < min {:.3e}): {}",
                                    total_cutbacks,
                                    next_lambda,
                                    next_dt,
                                    self.cutback.min_step_size,
                                    reason.message
                                ),
                            )
                            .with_context_usize("total_cutbacks", total_cutbacks)
                            .with_context_f64("load_factor", next_lambda)
                            .with_cause(reason);
                            seq += 1;
                            emit_event(
                                event_sink,
                                seq,
                                solver_id,
                                EventKind::Custom {
                                    kind: "StepFailed".to_string(),
                                    payload: serde_json::json!({
                                        "step_id": attempt_step_id,
                                        "load_factor": next_lambda,
                                        "total_cutbacks": total_cutbacks,
                                    }),
                                },
                            );
                            seq += 1;
                            emit_event(
                                event_sink,
                                seq,
                                solver_id,
                                EventKind::Failure {
                                    error: fail_err.clone(),
                                },
                            );
                            abort_with_failure!(fail_err);
                        }

                        dt = next_dt;
                    }
                }
            }
        }

        let _ = anchor_ring.latest();
        Ok(IncrementalResult {
            committed_state: committed,
            final_u: u_committed,
            final_load_factor: current_lambda,
            increments,
            summaries,
            anchors: anchor_ring.into_vec(),
            path_cursor,
            total_cutbacks,
            total_iterations,
            total_factorizations,
            total_duration_ms: run_start.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

/// Full Newton-Raphson nonlinear solver plugin (`nonlinear.newton`).
#[derive(Debug, Clone)]
pub struct FullNewtonSolver {
    config: NewtonConfig,
}

impl Default for FullNewtonSolver {
    fn default() -> Self {
        Self {
            config: NewtonConfig::full_newton(),
        }
    }
}

impl FullNewtonSolver {
    pub fn new(mut config: NewtonConfig) -> KernelResult<Self> {
        config.method = NewtonMethod::FullNewton;
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> &NewtonConfig {
        &self.config
    }

    pub fn descriptor(&self) -> PluginDescriptor {
        newton_solver_descriptor()
    }

    pub fn step_iteration<E: NonlinearEvaluator>(
        &self,
        state: &mut IterationState<E::TrialHandle>,
        evaluator: &E,
        committed: &E::CommittedState,
        linear_solver: &dyn LinearSolver,
        cancel: Option<&CancellationToken>,
        event_sink: Option<&dyn EventSink>,
    ) -> KernelResult<IterationOutcome> {
        step_iteration(state, evaluator, committed, linear_solver, cancel, event_sink)
    }

    pub fn step_increment<E: NonlinearEvaluator>(
        &self,
        step_id: usize,
        committed: &E::CommittedState,
        u_start: &[f64],
        load_factor: f64,
        evaluator: &E,
        linear_solver: &dyn LinearSolver,
        cancel: Option<&CancellationToken>,
        event_sink: Option<&dyn EventSink>,
    ) -> KernelResult<StepOutcome<E::TrialHandle>> {
        step_increment(
            &self.config,
            step_id,
            committed,
            u_start,
            load_factor,
            evaluator,
            linear_solver,
            cancel,
            event_sink,
        )
    }

    pub fn run_incremental<E: NonlinearEvaluator>(
        &self,
        cutback: CutbackConfig,
        initial_committed: E::CommittedState,
        initial_u: &[f64],
        initial_load_factor: f64,
        load_targets: &[f64],
        evaluator: &E,
        linear_solver: &dyn LinearSolver,
        cancel: Option<&CancellationToken>,
        event_sink: Option<&dyn EventSink>,
    ) -> KernelResult<IncrementalResult<E::CommittedState>> {
        let driver = IncrementalNonlinearDriver::new(self.config.clone(), cutback)?;
        driver.run_incremental(
            initial_committed,
            initial_u,
            initial_load_factor,
            load_targets,
            evaluator,
            linear_solver,
            cancel,
            event_sink,
        )
    }
}

/// Modified Newton-Raphson nonlinear solver plugin (`nonlinear.modified_newton`).
#[derive(Debug, Clone)]
pub struct ModifiedNewtonSolver {
    config: NewtonConfig,
}

impl Default for ModifiedNewtonSolver {
    fn default() -> Self {
        Self {
            config: NewtonConfig::modified_newton(),
        }
    }
}

impl ModifiedNewtonSolver {
    pub fn new(mut config: NewtonConfig) -> KernelResult<Self> {
        config.method = NewtonMethod::ModifiedNewton;
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> &NewtonConfig {
        &self.config
    }

    pub fn descriptor(&self) -> PluginDescriptor {
        modified_newton_solver_descriptor()
    }

    pub fn step_iteration<E: NonlinearEvaluator>(
        &self,
        state: &mut IterationState<E::TrialHandle>,
        evaluator: &E,
        committed: &E::CommittedState,
        linear_solver: &dyn LinearSolver,
        cancel: Option<&CancellationToken>,
        event_sink: Option<&dyn EventSink>,
    ) -> KernelResult<IterationOutcome> {
        step_iteration(state, evaluator, committed, linear_solver, cancel, event_sink)
    }

    pub fn step_increment<E: NonlinearEvaluator>(
        &self,
        step_id: usize,
        committed: &E::CommittedState,
        u_start: &[f64],
        load_factor: f64,
        evaluator: &E,
        linear_solver: &dyn LinearSolver,
        cancel: Option<&CancellationToken>,
        event_sink: Option<&dyn EventSink>,
    ) -> KernelResult<StepOutcome<E::TrialHandle>> {
        step_increment(
            &self.config,
            step_id,
            committed,
            u_start,
            load_factor,
            evaluator,
            linear_solver,
            cancel,
            event_sink,
        )
    }

    pub fn run_incremental<E: NonlinearEvaluator>(
        &self,
        cutback: CutbackConfig,
        initial_committed: E::CommittedState,
        initial_u: &[f64],
        initial_load_factor: f64,
        load_targets: &[f64],
        evaluator: &E,
        linear_solver: &dyn LinearSolver,
        cancel: Option<&CancellationToken>,
        event_sink: Option<&dyn EventSink>,
    ) -> KernelResult<IncrementalResult<E::CommittedState>> {
        let driver = IncrementalNonlinearDriver::new(self.config.clone(), cutback)?;
        driver.run_incremental(
            initial_committed,
            initial_u,
            initial_load_factor,
            load_targets,
            evaluator,
            linear_solver,
            cancel,
            event_sink,
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use kernel::data_plane::MatrixStorage;
    use kernel::pass::{NumericVersion, PatternVersion};
    use kernel::telemetry::MemoryEventSink;

    use super::*;

    /// Tiny pure-Rust dense `LinearSolver` so ALL nonlinear solver tests execute even under
    /// `--no-default-features` (zero third-party solver crate dependencies).
    struct PureRustTestSolver;

    struct DummySym(PatternVersion);
    impl SymbolicFactor for DummySym {
        fn pattern_version(&self) -> PatternVersion {
            self.0
        }
        fn backend_id(&self) -> &str {
            "test.dense"
        }
    }

    struct DenseFac {
        ver: NumericVersion,
        a: CscMatrix,
    }
    impl NumericFactor for DenseFac {
        fn numeric_version(&self) -> NumericVersion {
            self.ver
        }
        fn backend_id(&self) -> &str {
            "test.dense"
        }
        fn solve(&self, rhs: &[f64], out: &mut [f64]) -> KernelResult<()> {
            let n = self.a.nrows();
            let gen = self.a.expand_to_general()?;
            let mut m = vec![vec![0.0; n + 1]; n];
            for col in 0..n {
                for idx in gen.col_ptrs()[col]..gen.col_ptrs()[col + 1] {
                    m[gen.row_indices()[idx]][col] = gen.values()[idx];
                }
            }
            for i in 0..n {
                m[i][n] = rhs[i];
            }
            for k in 0..n {
                let mut piv = k;
                for r in (k + 1)..n {
                    if m[r][k].abs() > m[piv][k].abs() {
                        piv = r;
                    }
                }
                if m[piv][k].abs() < 1e-15 {
                    return Err(DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::NUMERICAL_FAILURE,
                        "Singular tangent in PureRustTestSolver",
                    ));
                }
                m.swap(k, piv);
                let pv = m[k][k];
                for j in k..=n {
                    m[k][j] /= pv;
                }
                for r in 0..n {
                    if r != k && m[r][k] != 0.0 {
                        let f = m[r][k];
                        for j in k..=n {
                            m[r][j] -= f * m[k][j];
                        }
                    }
                }
            }
            for i in 0..n {
                out[i] = m[i][n];
            }
            Ok(())
        }
    }

    impl LinearSolver for PureRustTestSolver {
        fn descriptor(&self) -> PluginDescriptor {
            PluginDescriptor::new("test.dense", "linear_solver", "0.1.0", "test dense solver")
        }
        fn analyze(
            &self,
            _pattern: &SparsityPattern,
            pattern_version: PatternVersion,
        ) -> KernelResult<Box<dyn SymbolicFactor>> {
            Ok(Box::new(DummySym(pattern_version)))
        }
        fn factorize(
            &self,
            _symbolic: &dyn SymbolicFactor,
            matrix: &CscMatrix,
            numeric_version: NumericVersion,
        ) -> KernelResult<Box<dyn NumericFactor>> {
            Ok(Box::new(DenseFac {
                ver: numeric_version,
                a: matrix.clone(),
            }))
        }
    }

    /// Smooth coupled 2-DOF cubic-spring nonlinear system:
    ///   f_int_0(u) = 2 u_0 + 0.5 u_0^3 - u_1
    ///   f_int_1(u) = -u_0 + 3 u_1 + 0.4 u_1^3
    ///   f_ext(lambda) = lambda * [10.0, 6.0]
    struct SmoothCubic2D {
        tangent_evals: AtomicUsize,
    }

    impl NonlinearEvaluator for SmoothCubic2D {
        type CommittedState = Vec<f64>;
        type TrialHandle = Vec<f64>;

        fn num_dofs(&self) -> usize {
            2
        }

        fn evaluate_trial(
            &self,
            _committed: &Self::CommittedState,
            u: &[f64],
            load_factor: f64,
            need_tangent: bool,
        ) -> KernelResult<TrialEvaluation<Self::TrialHandle>> {
            let f_int = vec![
                2.0 * u[0] + 0.5 * u[0].powi(3) - u[1],
                -u[0] + 3.0 * u[1] + 0.4 * u[1].powi(3),
            ];
            let f_ext = vec![10.0 * load_factor, 6.0 * load_factor];
            let residual = vec![f_ext[0] - f_int[0], f_ext[1] - f_int[1]];
            let tangent = if need_tangent {
                self.tangent_evals.fetch_add(1, Ordering::Relaxed);
                let k00 = 2.0 + 1.5 * u[0] * u[0];
                let k11 = 3.0 + 1.2 * u[1] * u[1];
                Some(CscMatrix::from_triplets(
                    2,
                    2,
                    MatrixStorage::SymmetricLower,
                    &[(0, 0, k00), (1, 0, -1.0), (1, 1, k11)],
                )?)
            } else {
                None
            };
            Ok(TrialEvaluation {
                tangent,
                f_int,
                f_ext,
                residual,
                physical_system: None,
                trial: u.to_vec(),
            })
        }

        fn commit_trial(
            &self,
            _committed: &Self::CommittedState,
            u_converged: &[f64],
            _load_factor: f64,
            _trial: Self::TrialHandle,
        ) -> KernelResult<Self::CommittedState> {
            Ok(u_converged.to_vec())
        }
    }

    #[test]
    fn full_newton_achieves_quadratic_convergence_order_ge_1_8() {
        let eval = SmoothCubic2D {
            tangent_evals: AtomicUsize::new(0),
        };
        let solver = FullNewtonSolver::new(NewtonConfig {
            rel_tol: 1e-13,
            abs_tol: 1e-13,
            max_iters: 20,
            ..Default::default()
        })
        .unwrap();
        let sink = MemoryEventSink::new();
        let lin = PureRustTestSolver;

        let out = solver
            .step_increment(1, &vec![0.0, 0.0], &[0.0, 0.0], 1.0, &eval, &lin, None, Some(&sink))
            .unwrap();
        let (u_conv, stats) = match out {
            StepOutcome::Converged {
                u_converged, stats, ..
            } => (u_converged, stats),
            StepOutcome::NotConverged { reason, .. } => panic!("Newton failed: {}", reason),
        };

        assert!(stats.final_rel_residual < 1e-13);
        let orders = estimate_convergence_orders(&stats.rel_residual_history, 1e-12);
        assert!(
            !orders.is_empty(),
            "Expected >= 1 order sample from {:?}",
            stats.rel_residual_history
        );
        let max_order = orders.iter().copied().fold(0.0_f64, f64::max);
        assert!(
            max_order >= 1.8,
            "Full Newton must achieve local quadratic order >= 1.8, got {:?} from {:?}",
            orders,
            stats.rel_residual_history
        );

        // Verify equilibrium directly.
        let check = eval.evaluate_trial(&u_conv, &u_conv, 1.0, false).unwrap();
        assert!(l2_norm(&check.residual) < 1e-12);
        assert!(!sink.is_empty());
    }

    #[test]
    fn modified_newton_converges_without_refactorizing_within_step() {
        let eval = SmoothCubic2D {
            tangent_evals: AtomicUsize::new(0),
        };
        let solver = ModifiedNewtonSolver::new(NewtonConfig {
            rel_tol: 1e-10,
            abs_tol: 1e-12,
            max_iters: 80,
            ..NewtonConfig::modified_newton()
        })
        .unwrap();
        let lin = PureRustTestSolver;

        // Load factor where ||I - K_0^{-1} K(u*)|| < 1 so constant-tangent Modified Newton is contractive.
        let out = solver
            .step_increment(1, &vec![0.0, 0.0], &[0.0, 0.0], 0.08, &eval, &lin, None, None)
            .unwrap();
        let stats = match out {
            StepOutcome::Converged { stats, .. } => stats,
            StepOutcome::NotConverged { reason, .. } => {
                panic!("Modified Newton failed: {}", reason)
            }
        };
        assert_eq!(stats.factorizations, 1, "Modified Newton MUST factorize only once per step");
        assert_eq!(eval.tangent_evals.load(Ordering::Relaxed), 1);
        assert!(stats.iterations >= 2);
        assert!(stats.final_rel_residual <= 1e-10);
    }

    /// 1D arctan nonlinear equation `f_int(u) = atan(u) + 0.05 * u`, `f_ext = 1.4`:
    /// Starting from `u_0 = 0`, undamped Full Newton takes `du = 1.4 / 1.05 = 1.333`,
    /// then overshoots dramatically because `atan'(u)` flattens rapidly (`u_0 = 2.5` diverges
    /// without line search, whereas backtracking Armijo line search rescues convergence!).
    struct ArctanOvershoot1D;

    impl NonlinearEvaluator for ArctanOvershoot1D {
        type CommittedState = f64;
        type TrialHandle = f64;

        fn num_dofs(&self) -> usize {
            1
        }

        fn evaluate_trial(
            &self,
            _committed: &Self::CommittedState,
            u: &[f64],
            load_factor: f64,
            need_tangent: bool,
        ) -> KernelResult<TrialEvaluation<Self::TrialHandle>> {
            let x = u[0];
            let f_int = vec![x.atan() + 0.02 * x];
            let f_ext = vec![1.5 * load_factor];
            let residual = vec![f_ext[0] - f_int[0]];
            let tangent = if need_tangent {
                let k = 1.0 / (1.0 + x * x) + 0.02;
                Some(CscMatrix::from_triplets(
                    1,
                    1,
                    MatrixStorage::SymmetricLower,
                    &[(0, 0, k)],
                )?)
            } else {
                None
            };
            Ok(TrialEvaluation {
                tangent,
                f_int,
                f_ext,
                residual,
                physical_system: None,
                trial: x,
            })
        }

        fn commit_trial(
            &self,
            _committed: &Self::CommittedState,
            u_converged: &[f64],
            _load_factor: f64,
            _trial: Self::TrialHandle,
        ) -> KernelResult<Self::CommittedState> {
            Ok(u_converged[0])
        }
    }

    #[test]
    fn line_search_rescues_overshooting_newton_step() {
        let eval = ArctanOvershoot1D;
        let lin = PureRustTestSolver;

        // Without line search from u_start = 4.0 toward f_ext = 0.0 (root at u = 0):
        // At u = 4: atan(4) + 0.08 = 1.4058, k = 1/17 + 0.02 = 0.07882 => du = -17.83 -> u1 = -13.83 (huge overshoot/oscillation!).
        let no_ls = FullNewtonSolver::new(NewtonConfig {
            rel_tol: 1e-10,
            abs_tol: 1e-12,
            max_iters: 10,
            line_search: None,
            ..Default::default()
        })
        .unwrap();
        let raw_out = no_ls
            .step_increment(1, &4.0, &[4.0], 0.0, &eval, &lin, None, None)
            .unwrap();
        assert!(
            matches!(raw_out, StepOutcome::NotConverged { .. }),
            "Undamped Newton should fail to converge in 10 iters from u=4.0"
        );

        // With backtracking Armijo LineSearch, Newton converges cleanly to u = 0!
        let with_ls = FullNewtonSolver::new(NewtonConfig {
            rel_tol: 1e-10,
            abs_tol: 1e-12,
            max_iters: 25,
            line_search: Some(LineSearchConfig::default()),
            ..Default::default()
        })
        .unwrap();
        let ls_out = with_ls
            .step_increment(1, &4.0, &[4.0], 0.0, &eval, &lin, None, None)
            .unwrap();
        match ls_out {
            StepOutcome::Converged {
                u_converged, stats, ..
            } => {
                assert!(u_converged[0].abs() < 1e-10, "u = {}", u_converged[0]);
                assert!(stats.line_search_backtracks > 0);
            }
            StepOutcome::NotConverged { reason, .. } => {
                panic!("LineSearch should have rescued Newton: {}", reason)
            }
        }
    }

    /// 1D elastoplastic-like bar with isotropic hardening and a max-step-strain failure threshold
    /// that triggers `ReturnMappingDiverged` when `|u_trial - u_committed| > max_du`, testing
    /// §4.1 M5 state transaction, automatic cutback, loading-unloading, and exact agreement with
    /// a direct small-step baseline!
    #[derive(Clone, Debug, PartialEq)]
    struct BarPlasticState {
        u_committed: f64,
        eps_p: f64,
        kappa: f64,
        commits: usize,
    }

    struct BarPlasticEvaluator {
        e_mod: f64,
        sigma_y0: f64,
        h_mod: f64,
        max_step_du: f64,
        f_max: f64,
    }

    impl BarPlasticEvaluator {
        fn return_map(&self, state: &BarPlasticState, u_trial: f64) -> KernelResult<(f64, f64, f64, f64)> {
            let du = u_trial - state.u_committed;
            if du.abs() > self.max_step_du {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::ReturnMappingDiverged,
                    format!(
                        "Simulated local return-mapping failure: |du|={:.4} > max_step_du={:.4}",
                        du.abs(),
                        self.max_step_du
                    ),
                ));
            }
            let sig_trial = self.e_mod * (u_trial - state.eps_p);
            let yield_lim = self.sigma_y0 + self.h_mod * state.kappa;
            let f_val = sig_trial.abs() - yield_lim;
            if f_val <= 0.0 {
                Ok((sig_trial, self.e_mod, state.eps_p, state.kappa))
            } else {
                let d_gam = f_val / (self.e_mod + self.h_mod);
                let sgn = sig_trial.signum();
                let sig = sig_trial - self.e_mod * d_gam * sgn;
                let eps_p = state.eps_p + d_gam * sgn;
                let kappa = state.kappa + d_gam;
                let e_ep = (self.e_mod * self.h_mod) / (self.e_mod + self.h_mod);
                Ok((sig, e_ep, eps_p, kappa))
            }
        }
    }

    impl NonlinearEvaluator for BarPlasticEvaluator {
        type CommittedState = BarPlasticState;
        type TrialHandle = (f64, f64);

        fn num_dofs(&self) -> usize {
            1
        }

        fn evaluate_trial(
            &self,
            committed: &Self::CommittedState,
            u_trial: &[f64],
            load_factor: f64,
            need_tangent: bool,
        ) -> KernelResult<TrialEvaluation<Self::TrialHandle>> {
            let (sig, k_t, eps_p, kappa) = self.return_map(committed, u_trial[0])?;
            let f_int = vec![sig];
            let f_ext = vec![self.f_max * load_factor];
            let residual = vec![f_ext[0] - f_int[0]];
            let tangent = if need_tangent {
                Some(CscMatrix::from_triplets(
                    1,
                    1,
                    MatrixStorage::SymmetricLower,
                    &[(0, 0, k_t)],
                )?)
            } else {
                None
            };
            Ok(TrialEvaluation {
                tangent,
                f_int,
                f_ext,
                residual,
                physical_system: None,
                trial: (eps_p, kappa),
            })
        }

        fn commit_trial(
            &self,
            committed: &Self::CommittedState,
            u_converged: &[f64],
            _load_factor: f64,
            trial: Self::TrialHandle,
        ) -> KernelResult<Self::CommittedState> {
            Ok(BarPlasticState {
                u_committed: u_converged[0],
                eps_p: trial.0,
                kappa: trial.1,
                commits: committed.commits + 1,
            })
        }
    }

    #[test]
    fn cutback_recovers_from_return_mapping_failure_and_matches_small_step_baseline() {
        let eval = BarPlasticEvaluator {
            e_mod: 100.0,
            sigma_y0: 10.0,
            h_mod: 20.0,
            max_step_du: 0.12, // big initial step triggers ReturnMappingDiverged -> cutback!
            f_max: 20.0,       // yields at u = 0.10, reaches plastic u = 0.70 at lambda = 1.0!
        };
        let init_state = BarPlasticState {
            u_committed: 0.0,
            eps_p: 0.0,
            kappa: 0.0,
            commits: 0,
        };
        let newton = FullNewtonSolver::new(NewtonConfig {
            rel_tol: 1e-12,
            abs_tol: 1e-12,
            max_iters: 15,
            ..Default::default()
        })
        .unwrap();
        let lin = PureRustTestSolver;
        let sink = MemoryEventSink::new();

        // Run with large initial step (0.5 -> fails and cuts back!) along loading -> unloading path [1.0, 0.0].
        let res_cutback = newton
            .run_incremental(
                CutbackConfig {
                    initial_step_size: 0.5,
                    min_step_size: 1e-3,
                    max_step_size: 0.5,
                    cutback_factor: 0.5,
                    growth_factor: 1.25,
                    growth_iter_threshold: 4,
                    max_cutbacks: 20,
                },
                init_state.clone(),
                &[0.0],
                0.0,
                &[1.0, 0.0],
                &eval,
                &lin,
                None,
                Some(&sink),
            )
            .unwrap();
        assert!(res_cutback.total_cutbacks > 0, "Expected at least one cutback");

        // Direct small-step baseline (zero cutbacks!) along the exact same [1.0, 0.0] path.
        let res_small = newton
            .run_incremental(
                CutbackConfig {
                    initial_step_size: 0.05,
                    min_step_size: 1e-3,
                    max_step_size: 0.05,
                    cutback_factor: 0.5,
                    growth_factor: 1.0,
                    growth_iter_threshold: 0,
                    max_cutbacks: 0,
                },
                init_state,
                &[0.0],
                0.0,
                &[1.0, 0.0],
                &eval,
                &lin,
                None,
                None,
            )
            .unwrap();
        assert_eq!(res_small.total_cutbacks, 0);

        // Final unloaded state (residual plastic strain!) MUST match direct small-step baseline to machine precision!
        assert!(
            (res_cutback.final_u[0] - res_small.final_u[0]).abs() < 1e-12,
            "Cutback final u {} != small-step baseline {}",
            res_cutback.final_u[0],
            res_small.final_u[0]
        );
        assert!(
            (res_cutback.committed_state.eps_p - res_small.committed_state.eps_p).abs() < 1e-12
        );
        assert!(
            (res_cutback.committed_state.kappa - res_small.committed_state.kappa).abs() < 1e-12
        );
        // Permanent plastic displacement after unloading to f = 0 is strictly > 0!
        assert!(res_cutback.final_u[0] > 0.4);
    }

    #[test]
    fn cooperative_cancellation_and_divergence_streak_abort_leaving_committed_intact() {
        let eval = SmoothCubic2D {
            tangent_evals: AtomicUsize::new(0),
        };
        let lin = PureRustTestSolver;
        let initial_committed = vec![0.0, 0.0];

        // 1. Pre-cancelled CancellationToken aborts immediately with BUDGET_EXHAUSTED.
        let token = CancellationToken::new();
        token.cancel();
        let newton = FullNewtonSolver::default();
        let err_cancel = newton
            .run_incremental(
                CutbackConfig::default(),
                initial_committed.clone(),
                &[0.0, 0.0],
                0.0,
                &[1.0],
                &eval,
                &lin,
                Some(&token),
                None,
            )
            .unwrap_err();
        assert_eq!(err_cancel.code.as_str(), ErrorCode::BUDGET_EXHAUSTED);

        // 2. Divergence streak limit aborts with BUDGET_EXHAUSTED on a diverging evaluator.
        struct DivergingEval;
        impl NonlinearEvaluator for DivergingEval {
            type CommittedState = Vec<f64>;
            type TrialHandle = ();
            fn num_dofs(&self) -> usize {
                1
            }
            fn evaluate_trial(
                &self,
                _committed: &Self::CommittedState,
                u: &[f64],
                _load_factor: f64,
                need_tangent: bool,
            ) -> KernelResult<TrialEvaluation<()>> {
                // Deliberately wrong-sign tangent (+1 when derivative is -2) forces residual doubling every iter!
                let r = 1.0 + 2.0 * u[0].abs();
                let tangent = if need_tangent {
                    Some(CscMatrix::from_triplets(
                        1,
                        1,
                        MatrixStorage::SymmetricLower,
                        &[(0, 0, 1.0)],
                    )?)
                } else {
                    None
                };
                Ok(TrialEvaluation {
                    tangent,
                    f_int: vec![-r],
                    f_ext: vec![0.0],
                    residual: vec![r],
                    physical_system: None,
                    trial: (),
                })
            }
            fn commit_trial(
                &self,
                committed: &Self::CommittedState,
                _u: &[f64],
                _lf: f64,
                _t: (),
            ) -> KernelResult<Self::CommittedState> {
                Ok(committed.clone())
            }
        }

        let div_solver = FullNewtonSolver::new(NewtonConfig {
            max_iters: 20,
            budget: Budget {
                divergence_streak_limit: Some(2),
                ..Default::default()
            },
            ..Default::default()
        })
        .unwrap();
        let err_div = div_solver
            .step_increment(1, &vec![0.0], &[0.0], 1.0, &DivergingEval, &lin, None, None)
            .err()
            .expect("divergence_streak_limit must abort with BUDGET_EXHAUSTED");
        assert_eq!(err_div.code.as_str(), ErrorCode::BUDGET_EXHAUSTED);
    }

    #[test]
    fn single_iteration_stepping_api_works_step_by_step() {
        let eval = SmoothCubic2D {
            tangent_evals: AtomicUsize::new(0),
        };
        let lin = PureRustTestSolver;
        let committed = vec![0.0, 0.0];
        let mut state = IterationState::new(
            NewtonConfig {
                rel_tol: 1e-12,
                abs_tol: 1e-12,
                max_iters: 20,
                ..Default::default()
            },
            1,
            1.0,
            vec![0.0, 0.0],
        )
        .unwrap();

        let mut steps_taken = 0usize;
        loop {
            steps_taken += 1;
            match step_iteration(&mut state, &eval, &committed, &lin, None, None).unwrap() {
                IterationOutcome::Continue { .. } => {}
                IterationOutcome::Converged { .. } => break,
                IterationOutcome::Failed { reason, .. } => panic!("Unexpected failure: {}", reason),
            }
            assert!(steps_taken <= 20);
        }
        assert!(steps_taken >= 2);
        let (u_conv, trial, _) = state.take_converged_trial().unwrap();
        let next_committed = eval.commit_trial(&committed, &u_conv, 1.0, trial).unwrap();
        assert_eq!(next_committed, u_conv);
    }
}
