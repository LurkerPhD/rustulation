//! Domain-agnostic time-stepping and chunked Rust-side execution protocol (§8.1 #5 & §8.2 #1).
//!
//! Enables high-frequency explicit dynamics / transient / MPM steppers to run thousands of
//! steps inside Rust with zero Python/FFI crossings per step until `max_steps`, `until_time`,
//! a [`StopCondition`] guard, wall-clock budget, or cooperative [`CancellationToken`] fires.

use std::time::Instant;

use kernel::session::CancellationToken;
use kernel::telemetry::{DiagnosticError, ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::diagnostics::{domain_error, DomainErrorCode};

/// Error domain for `kits::time` diagnostics.
pub const DOMAIN_TIME: &str = "kits.time";

/// Current time-integration cursor state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TimeStepState {
    pub step: usize,
    pub time: f64,
    pub dt: f64,
}

/// Configuration for one chunked execution invocation via [`run_step_chunk`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkConfig {
    /// Maximum number of time steps to advance in this chunk.
    pub max_steps: usize,
    /// Optional target simulation time; when set, the final step is clamped to land
    /// cleanly on `until_time` without overshooting.
    pub until_time: Option<f64>,
    /// Nominal time step size `Δt > 0`.
    pub dt: f64,
    /// Optional cooperative wall-clock budget in milliseconds checked between steps.
    pub max_wall_ms: Option<u64>,
}

/// Declarative guard condition checked after each step inside [`run_step_chunk`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StopCondition {
    /// Fires when the named scalar/vector field maximum magnitude strictly exceeds `threshold`.
    MaxValueExceeds { field: String, threshold: f64 },
    /// Fires when the stepper's residual norm drops strictly below `threshold`.
    ResidualBelow { threshold: f64 },
    /// Fires when `current_energy / initial_energy > ratio_limit` (numerical instability guard).
    EnergyBlowup { ratio_limit: f64 },
    /// Domain-defined custom guard evaluated by the concrete [`TimeStepper`].
    Custom { name: String, threshold: f64 },
}

impl StopCondition {
    /// Stable human/machine-readable guard identifier reported in [`StopReason::GuardTriggered`].
    pub fn guard_name(&self) -> String {
        match self {
            Self::MaxValueExceeds { field, .. } => format!("max_value_exceeds:{field}"),
            Self::ResidualBelow { .. } => "residual_below".to_string(),
            Self::EnergyBlowup { .. } => "energy_blowup".to_string(),
            Self::Custom { name, .. } => name.clone(),
        }
    }
}

/// Reason why [`run_step_chunk`] terminated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "snake_case")]
pub enum StopReason {
    MaxStepsReached,
    UntilTimeReached,
    GuardTriggered { name: String, value: f64 },
    BudgetExhausted,
    Cancelled,
}

/// Per-step scalar telemetry summary returned by [`TimeStepper::advance_one`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepMetrics {
    pub step: usize,
    pub time: f64,
    pub dt: f64,
    pub kinetic_energy: Option<f64>,
    pub potential_energy: Option<f64>,
    pub total_energy: Option<f64>,
    pub max_value: Option<f64>,
    pub residual_norm: Option<f64>,
}

/// Aggregate result returned by [`run_step_chunk`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkOutcome {
    pub steps_executed: usize,
    pub start_time: f64,
    pub end_time: f64,
    pub stop_reason: StopReason,
    pub summaries: Vec<StepMetrics>,
}

/// Domain-agnostic time-stepping trait implemented by explicit/implicit integrators across
/// FEM, FVM, FDM, and MPM solvers.
pub trait TimeStepper: Send {
    /// Current simulation time `t`.
    fn current_time(&self) -> f64;

    /// Total completed steps since initialization.
    fn step_count(&self) -> usize;

    /// Advances the state by a single step of size `dt`.
    fn advance_one(&mut self, dt: f64) -> KernelResult<StepMetrics>;

    /// Evaluates `cond` against the current state, returning `Some(observed_value)` if
    /// the stop condition has triggered, or `None` otherwise.
    fn check_guard(&self, cond: &StopCondition) -> Option<f64>;
}

/// Executes up to `cfg.max_steps` time steps entirely inside Rust with zero Python/FFI
/// crossings until `max_steps`, `until_time`, a `StopCondition` guard, wall-clock budget,
/// or cooperative `CancellationToken` terminates the chunk.
pub fn run_step_chunk<S: TimeStepper + ?Sized>(
    stepper: &mut S,
    cfg: &ChunkConfig,
    guards: &[StopCondition],
    cancel: Option<&CancellationToken>,
) -> KernelResult<ChunkOutcome> {
    if !cfg.dt.is_finite() || cfg.dt <= 0.0 {
        return Err(DiagnosticError::new(
            DOMAIN_TIME,
            ErrorCode::INVALID_ARGUMENT,
            format!("ChunkConfig.dt must be finite and > 0, got {}", cfg.dt),
        )
        .with_context_f64("dt", cfg.dt));
    }
    if let Some(t_end) = cfg.until_time {
        if !t_end.is_finite() {
            return Err(domain_error(
                DOMAIN_TIME,
                DomainErrorCode::NonFiniteValue,
                format!("ChunkConfig.until_time must be finite, got {t_end}"),
            ));
        }
    }

    let start_time = stepper.current_time();
    let wall_start = Instant::now();
    let mut summaries = Vec::with_capacity(cfg.max_steps.min(16_384));
    let mut steps_executed = 0usize;

    if let Some(t_end) = cfg.until_time {
        let tol = 1e-14 * t_end.abs().max(cfg.dt).max(1.0);
        if start_time >= t_end - tol {
            return Ok(ChunkOutcome {
                steps_executed: 0,
                start_time,
                end_time: start_time,
                stop_reason: StopReason::UntilTimeReached,
                summaries,
            });
        }
    }

    for _ in 0..cfg.max_steps {
        if let Some(tok) = cancel {
            if tok.is_cancelled() {
                return Ok(ChunkOutcome {
                    steps_executed,
                    start_time,
                    end_time: stepper.current_time(),
                    stop_reason: StopReason::Cancelled,
                    summaries,
                });
            }
        }
        if let Some(limit_ms) = cfg.max_wall_ms {
            if wall_start.elapsed().as_millis() as u64 >= limit_ms {
                return Ok(ChunkOutcome {
                    steps_executed,
                    start_time,
                    end_time: stepper.current_time(),
                    stop_reason: StopReason::BudgetExhausted,
                    summaries,
                });
            }
        }

        let step_dt = if let Some(t_end) = cfg.until_time {
            let remaining = t_end - stepper.current_time();
            let tol = 1e-14 * t_end.abs().max(cfg.dt).max(1.0);
            if remaining <= tol {
                return Ok(ChunkOutcome {
                    steps_executed,
                    start_time,
                    end_time: stepper.current_time(),
                    stop_reason: StopReason::UntilTimeReached,
                    summaries,
                });
            }
            if remaining < cfg.dt {
                remaining
            } else {
                cfg.dt
            }
        } else {
            cfg.dt
        };

        let metrics = stepper.advance_one(step_dt)?;
        summaries.push(metrics);
        steps_executed += 1;

        for cond in guards {
            if let Some(val) = stepper.check_guard(cond) {
                return Ok(ChunkOutcome {
                    steps_executed,
                    start_time,
                    end_time: stepper.current_time(),
                    stop_reason: StopReason::GuardTriggered {
                        name: cond.guard_name(),
                        value: val,
                    },
                    summaries,
                });
            }
        }

        if let Some(t_end) = cfg.until_time {
            let tol = 1e-14 * t_end.abs().max(cfg.dt).max(1.0);
            if stepper.current_time() >= t_end - tol {
                return Ok(ChunkOutcome {
                    steps_executed,
                    start_time,
                    end_time: stepper.current_time(),
                    stop_reason: StopReason::UntilTimeReached,
                    summaries,
                });
            }
        }
    }

    Ok(ChunkOutcome {
        steps_executed,
        start_time,
        end_time: stepper.current_time(),
        stop_reason: StopReason::MaxStepsReached,
        summaries,
    })
}

/// Internal stiffness representation for [`ExplicitCentralDiffStepper`].
#[derive(Debug, Clone)]
enum StiffnessModel {
    /// Uncoupled diagonal oscillators: `(K u)_i = k_i u_i`.
    Diagonal(Vec<f64>),
    /// 1D spring-mass chain fixed at the left end:
    /// `k[0]` connects wall -> mass 0; `k[i]` connects mass `i-1` <-> mass `i`.
    Chain(Vec<f64>),
}

/// Reference symplectic explicit central-difference (velocity-Verlet) multi-DOF
/// mechanical oscillator stepper with exact stability bound `Δt < 2 / ω_max`.
///
/// Advances `M ü + K u = 0` with zero heap allocations per step, preserving the
/// shadow Hamiltonian with zero secular energy drift over tens of thousands of steps.
#[derive(Debug, Clone)]
pub struct ExplicitCentralDiffStepper {
    masses: Vec<f64>,
    stiffness: StiffnessModel,
    u: Vec<f64>,
    v: Vec<f64>,
    a: Vec<f64>,
    time: f64,
    step: usize,
    omega_max: f64,
    initial_energy: f64,
    enforce_stability: bool,
}

impl ExplicitCentralDiffStepper {
    /// Constructs a multi-DOF uncoupled harmonic oscillator bank (`m_i ü_i + k_i u_i = 0`).
    ///
    /// Exact highest natural frequency: `ω_max = max_i sqrt(k_i / m_i)`.
    pub fn new_uncoupled(
        masses: Vec<f64>,
        stiffnesses: Vec<f64>,
        u0: Vec<f64>,
        v0: Vec<f64>,
    ) -> KernelResult<Self> {
        let n = masses.len();
        validate_stepper_arrays(n, &masses, &stiffnesses, &u0, &v0)?;

        let mut omega_max = 0.0_f64;
        for i in 0..n {
            omega_max = omega_max.max((stiffnesses[i] / masses[i]).sqrt());
        }

        let stiffness = StiffnessModel::Diagonal(stiffnesses);
        let mut a = vec![0.0; n];
        compute_acceleration(&masses, &stiffness, &u0, &mut a);
        let initial_energy = compute_kinetic_energy(&masses, &v0) + compute_potential_energy(&stiffness, &u0);

        Ok(Self {
            masses,
            stiffness,
            u: u0,
            v: v0,
            a,
            time: 0.0,
            step: 0,
            omega_max,
            initial_energy,
            enforce_stability: true,
        })
    }

    /// Constructs a coupled 1D multi-DOF spring-mass chain fixed at the left end.
    ///
    /// Computes `ω_max` from the exact spectral radius of `M^{-1/2} K M^{-1/2}`.
    pub fn new_chain(
        masses: Vec<f64>,
        spring_k: Vec<f64>,
        u0: Vec<f64>,
        v0: Vec<f64>,
    ) -> KernelResult<Self> {
        let n = masses.len();
        validate_stepper_arrays(n, &masses, &spring_k, &u0, &v0)?;

        let omega_max = estimate_chain_omega_max(&masses, &spring_k);
        let stiffness = StiffnessModel::Chain(spring_k);
        let mut a = vec![0.0; n];
        compute_acceleration(&masses, &stiffness, &u0, &mut a);
        let initial_energy = compute_kinetic_energy(&masses, &v0) + compute_potential_energy(&stiffness, &u0);

        Ok(Self {
            masses,
            stiffness,
            u: u0,
            v: v0,
            a,
            time: 0.0,
            step: 0,
            omega_max,
            initial_energy,
            enforce_stability: true,
        })
    }

    /// Toggles strict central-difference CFL stability enforcement (`Δt < 2 / ω_max`).
    /// Enabled by default; disabling permits testing `StopCondition::EnergyBlowup`.
    pub fn with_stability_check(mut self, enforce: bool) -> Self {
        self.enforce_stability = enforce;
        self
    }

    /// Highest angular frequency `ω_max` (rad/s).
    pub fn omega_max(&self) -> f64 {
        self.omega_max
    }

    /// Exact central-difference critical time step `Δt_crit = 2 / ω_max` (`f64::INFINITY` if `ω_max == 0`).
    pub fn critical_dt(&self) -> f64 {
        if self.omega_max > 0.0 {
            2.0 / self.omega_max
        } else {
            f64::INFINITY
        }
    }

    pub fn displacements(&self) -> &[f64] {
        &self.u
    }

    pub fn velocities(&self) -> &[f64] {
        &self.v
    }

    pub fn accelerations(&self) -> &[f64] {
        &self.a
    }

    pub fn kinetic_energy(&self) -> f64 {
        compute_kinetic_energy(&self.masses, &self.v)
    }

    pub fn potential_energy(&self) -> f64 {
        compute_potential_energy(&self.stiffness, &self.u)
    }

    pub fn total_energy(&self) -> f64 {
        self.kinetic_energy() + self.potential_energy()
    }

    pub fn initial_energy(&self) -> f64 {
        self.initial_energy
    }

    pub fn state(&self, dt: f64) -> TimeStepState {
        TimeStepState {
            step: self.step,
            time: self.time,
            dt,
        }
    }

    fn max_abs_displacement(&self) -> f64 {
        self.u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max)
    }

    fn max_abs_velocity(&self) -> f64 {
        self.v.iter().map(|v| v.abs()).fold(0.0_f64, f64::max)
    }

    fn max_abs_acceleration(&self) -> f64 {
        self.a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max)
    }
}

impl TimeStepper for ExplicitCentralDiffStepper {
    fn current_time(&self) -> f64 {
        self.time
    }

    fn step_count(&self) -> usize {
        self.step
    }

    fn advance_one(&mut self, dt: f64) -> KernelResult<StepMetrics> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(DiagnosticError::new(
                DOMAIN_TIME,
                ErrorCode::INVALID_ARGUMENT,
                format!("Time step dt must be finite and > 0, got {dt}"),
            )
            .with_context_f64("dt", dt));
        }

        let dt_crit = self.critical_dt();
        if self.enforce_stability && dt >= dt_crit {
            return Err(DiagnosticError::new(
                DOMAIN_TIME,
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "Explicit central-difference stability violated: dt={dt:.6e} >= critical_dt={dt_crit:.6e} (2 / omega_max)"
                ),
            )
            .with_context_f64("dt", dt)
            .with_context_f64("critical_dt", dt_crit)
            .with_context_f64("omega_max", self.omega_max));
        }

        // Symplectic velocity-Verlet / central-difference update (zero allocations):
        //   v_{n+1/2} = v_n + 0.5 * dt * a_n
        //   u_{n+1}   = u_n + dt * v_{n+1/2}
        //   a_{n+1}   = -M^{-1} K u_{n+1}
        //   v_{n+1}   = v_{n+1/2} + 0.5 * dt * a_{n+1}
        let half_dt = 0.5 * dt;
        for i in 0..self.u.len() {
            let v_half = self.v[i] + half_dt * self.a[i];
            self.u[i] += dt * v_half;
            self.v[i] = v_half;
        }
        compute_acceleration(&self.masses, &self.stiffness, &self.u, &mut self.a);
        for i in 0..self.v.len() {
            self.v[i] += half_dt * self.a[i];
        }

        self.time += dt;
        self.step += 1;

        let ke = self.kinetic_energy();
        let pe = self.potential_energy();
        let te = ke + pe;
        let max_u = self.max_abs_displacement();
        let res = self.max_abs_acceleration();

        if !te.is_finite() || !max_u.is_finite() {
            return Err(domain_error(
                DOMAIN_TIME,
                DomainErrorCode::NonFiniteValue,
                format!("Non-finite state encountered at step {}", self.step),
            )
            .with_context_usize("step", self.step));
        }

        Ok(StepMetrics {
            step: self.step,
            time: self.time,
            dt,
            kinetic_energy: Some(ke),
            potential_energy: Some(pe),
            total_energy: Some(te),
            max_value: Some(max_u),
            residual_norm: Some(res),
        })
    }

    fn check_guard(&self, cond: &StopCondition) -> Option<f64> {
        match cond {
            StopCondition::MaxValueExceeds { field, threshold } => {
                let val = match field.as_str() {
                    "velocity" | "v" => self.max_abs_velocity(),
                    "acceleration" | "a" => self.max_abs_acceleration(),
                    "energy" | "total_energy" => self.total_energy(),
                    _ => self.max_abs_displacement(),
                };
                if val > *threshold {
                    Some(val)
                } else {
                    None
                }
            }
            StopCondition::ResidualBelow { threshold } => {
                let res = self.max_abs_acceleration();
                if res < *threshold {
                    Some(res)
                } else {
                    None
                }
            }
            StopCondition::EnergyBlowup { ratio_limit } => {
                let te = self.total_energy();
                let denom = self.initial_energy.abs().max(1e-30);
                let ratio = te / denom;
                if ratio > *ratio_limit {
                    Some(ratio)
                } else {
                    None
                }
            }
            StopCondition::Custom { name, threshold } => {
                let val = match name.as_str() {
                    "time_exceeds" => self.time,
                    "kinetic_energy_exceeds" => self.kinetic_energy(),
                    "potential_energy_exceeds" => self.potential_energy(),
                    _ => self.max_abs_displacement(),
                };
                if val > *threshold {
                    Some(val)
                } else {
                    None
                }
            }
        }
    }
}

fn validate_stepper_arrays(
    n: usize,
    masses: &[f64],
    stiffnesses: &[f64],
    u0: &[f64],
    v0: &[f64],
) -> KernelResult<()> {
    if n == 0 {
        return Err(DiagnosticError::new(
            DOMAIN_TIME,
            ErrorCode::INVALID_ARGUMENT,
            "ExplicitCentralDiffStepper requires at least 1 DOF",
        ));
    }
    if stiffnesses.len() != n || u0.len() != n || v0.len() != n {
        return Err(DiagnosticError::new(
            DOMAIN_TIME,
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "Mismatched DOF vector lengths: masses={}, stiffnesses={}, u0={}, v0={}",
                n,
                stiffnesses.len(),
                u0.len(),
                v0.len()
            ),
        ));
    }
    for i in 0..n {
        if !masses[i].is_finite() || masses[i] <= 0.0 {
            return Err(DiagnosticError::new(
                DOMAIN_TIME,
                ErrorCode::INVALID_ARGUMENT,
                format!("Mass at DOF {i} must be finite and > 0, got {}", masses[i]),
            ));
        }
        if !stiffnesses[i].is_finite() || stiffnesses[i] < 0.0 {
            return Err(DiagnosticError::new(
                DOMAIN_TIME,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Stiffness at DOF {i} must be finite and >= 0, got {}",
                    stiffnesses[i]
                ),
            ));
        }
        if !u0[i].is_finite() || !v0[i].is_finite() {
            return Err(domain_error(
                DOMAIN_TIME,
                DomainErrorCode::NonFiniteValue,
                format!("Initial state (u0, v0) at DOF {i} must be finite"),
            ));
        }
    }
    Ok(())
}

#[inline]
fn compute_acceleration(masses: &[f64], stiffness: &StiffnessModel, u: &[f64], a_out: &mut [f64]) {
    match stiffness {
        StiffnessModel::Diagonal(k) => {
            for i in 0..u.len() {
                a_out[i] = -(k[i] * u[i]) / masses[i];
            }
        }
        StiffnessModel::Chain(k) => {
            let n = u.len();
            for i in 0..n {
                let left_disp = if i == 0 { u[0] } else { u[i] - u[i - 1] };
                let mut f_int = k[i] * left_disp;
                if i + 1 < n {
                    f_int += k[i + 1] * (u[i] - u[i + 1]);
                }
                a_out[i] = -f_int / masses[i];
            }
        }
    }
}

#[inline]
fn compute_kinetic_energy(masses: &[f64], v: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..v.len() {
        sum += masses[i] * v[i] * v[i];
    }
    0.5 * sum
}

#[inline]
fn compute_potential_energy(stiffness: &StiffnessModel, u: &[f64]) -> f64 {
    match stiffness {
        StiffnessModel::Diagonal(k) => {
            let mut sum = 0.0;
            for i in 0..u.len() {
                sum += k[i] * u[i] * u[i];
            }
            0.5 * sum
        }
        StiffnessModel::Chain(k) => {
            let mut sum = 0.0;
            for i in 0..u.len() {
                let diff = if i == 0 { u[0] } else { u[i] - u[i - 1] };
                sum += k[i] * diff * diff;
            }
            0.5 * sum
        }
    }
}

/// Computes `ω_max = sqrt(λ_max(M^{-1/2} K M^{-1/2}))` for a 1D chain via power iteration
/// with an alternating-sign initial vector (aligned with the highest-frequency optical mode).
fn estimate_chain_omega_max(masses: &[f64], spring_k: &[f64]) -> f64 {
    let n = masses.len();
    if n == 1 {
        return (spring_k[0] / masses[0]).sqrt();
    }
    let inv_sqrt_m: Vec<f64> = masses.iter().map(|m| 1.0 / m.sqrt()).collect();
    let mut x: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 { 1.0 } else { -1.0 })
        .collect();
    let norm0 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    for v in &mut x {
        *v /= norm0;
    }

    let mut y = vec![0.0; n];
    let mut lambda = 0.0_f64;
    for _ in 0..200 {
        // y = M^{-1/2} K M^{-1/2} x
        for i in 0..n {
            let ui = inv_sqrt_m[i] * x[i];
            let left_u = if i == 0 { 0.0 } else { inv_sqrt_m[i - 1] * x[i - 1] };
            let mut fi = spring_k[i] * (ui - left_u);
            if i + 1 < n {
                let right_u = inv_sqrt_m[i + 1] * x[i + 1];
                fi += spring_k[i + 1] * (ui - right_u);
            }
            y[i] = inv_sqrt_m[i] * fi;
        }
        let rayleigh: f64 = x.iter().zip(y.iter()).map(|(a, b)| a * b).sum();
        let y_norm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
        if y_norm <= 1e-30 {
            return 0.0;
        }
        lambda = rayleigh.max(0.0);
        let prev = x.clone();
        for i in 0..n {
            x[i] = y[i] / y_norm;
        }
        let diff = x
            .iter()
            .zip(prev.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        if diff < 1e-13 {
            break;
        }
    }
    lambda.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonic_oscillator_10000_steps_conserves_energy_and_checks_stability() {
        let omega = 2.0 * std::f64::consts::PI;
        let mut stepper =
            ExplicitCentralDiffStepper::new_uncoupled(vec![1.0], vec![omega * omega], vec![1.0], vec![0.0])
                .unwrap();
        assert!((stepper.critical_dt() - 2.0 / omega).abs() < 1e-14);

        // Unstable dt >= 2/omega_max is rejected!
        let bad = ChunkConfig {
            max_steps: 10,
            until_time: None,
            dt: stepper.critical_dt(),
            max_wall_ms: None,
        };
        assert!(run_step_chunk(&mut stepper, &bad, &[], None).is_err());

        // 10,000 steps of stable explicit integration.
        let cfg = ChunkConfig {
            max_steps: 10_000,
            until_time: None,
            dt: 1e-3,
            max_wall_ms: None,
        };
        let out = run_step_chunk(&mut stepper, &cfg, &[], None).unwrap();
        assert_eq!(out.steps_executed, 10_000);
        assert_eq!(out.stop_reason, StopReason::MaxStepsReached);
        assert!((out.end_time - 10.0).abs() < 1e-10);
        let e0 = stepper.initial_energy();
        let ef = stepper.total_energy();
        assert!((ef - e0).abs() / e0 < 1e-4, "energy drift = {}", (ef - e0).abs() / e0);
    }

    #[test]
    fn until_time_guard_and_cancellation_stop_reasons() {
        let mut stepper =
            ExplicitCentralDiffStepper::new_uncoupled(vec![1.0], vec![4.0], vec![1.0], vec![0.0])
                .unwrap();

        let out = run_step_chunk(
            &mut stepper,
            &ChunkConfig {
                max_steps: 5000,
                until_time: Some(0.123),
                dt: 0.01,
                max_wall_ms: None,
            },
            &[],
            None,
        )
        .unwrap();
        assert_eq!(out.stop_reason, StopReason::UntilTimeReached);
        assert!((out.end_time - 0.123).abs() < 1e-13);

        // Pre-cancelled token immediately returns Cancelled.
        let tok = CancellationToken::new();
        tok.cancel();
        let out_cancel = run_step_chunk(
            &mut stepper,
            &ChunkConfig {
                max_steps: 100,
                until_time: None,
                dt: 0.01,
                max_wall_ms: None,
            },
            &[],
            Some(&tok),
        )
        .unwrap();
        assert_eq!(out_cancel.stop_reason, StopReason::Cancelled);
        assert_eq!(out_cancel.steps_executed, 0);
    }
}
