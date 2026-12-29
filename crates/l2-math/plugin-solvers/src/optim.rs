//! Pure-L2 Mathematical Optimization (`plugin_solvers::optim`):
//! - **L-BFGS-B** (`optim.lbfgsb`): Byrd-Lu-Nocedal-Zhu (1995) bound-constrained
//!   limited-memory BFGS with compact Hessian representation, generalized Cauchy point,
//!   direct primal subspace minimization, and safeguarded Strong Wolfe line search.
//! - **MMA** (`optim.mma`): Svanberg (1987) Method of Moving Asymptotes for nonlinear
//!   inequality-constrained optimization with box bounds, moving asymptotes, move limits,
//!   strictly convex separable subproblems, and dual L-BFGS-B + Newton polish.
//! - **Nelder-Mead Simplex** (`optim.nelder_mead`): Adaptive simplex derivative-free
//!   optimizer with box-bound projection for low-dimensional black-box calibration.
//! - **Powell Conjugate Direction** (`optim.powell`): Modified Powell's direction-set
//!   derivative-free optimizer with bounded Brent 1D line search.
//!
//! Strictly L2-pure: zero physics, constitutive, or mesh concepts, and compiles cleanly
//! under `--no-default-features`.

use std::any::Any;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use kernel::plugin::{
    CommSideEffect, PluginDescriptor, PluginLifecycle, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::state_bag::StateArtifact;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use serde::{Deserialize, Serialize};

/// Error domain for L2 mathematical optimization algorithms.
pub const DOMAIN_OPTIM: &str = "plugin.solvers.optim";

/// Canonical plugin slot name for pure mathematical optimizers.
pub const OPTIM_SLOT: &str = "optimizer";

/// Canonical plugin & micro-operator ID for bound-constrained L-BFGS-B.
pub const OPTIM_LBFGSB_ID: &str = "optim.lbfgsb";

/// Canonical plugin & micro-operator ID for Svanberg's Method of Moving Asymptotes (MMA).
pub const OPTIM_MMA_ID: &str = "optim.mma";

/// Canonical plugin ID for derivative-free Nelder-Mead Simplex optimization.
pub const OPTIM_NELDER_MEAD_ID: &str = "optim.nelder_mead";

/// Canonical plugin ID for derivative-free Powell Conjugate Direction optimization.
pub const OPTIM_POWELL_ID: &str = "optim.powell";

fn optim_err(code: impl Into<String>, msg: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(ErrorDomain::new(DOMAIN_OPTIM).as_str(), code, msg)
}

/// Static `PluginDescriptor` for `optim.lbfgsb`.
pub fn lbfgsb_optimizer_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        OPTIM_LBFGSB_ID,
        OPTIM_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Byrd-Lu-Nocedal-Zhu bound-constrained L-BFGS-B optimizer with generalized Cauchy point, subspace minimization, and Strong Wolfe line search",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "memory": { "type": "integer", "minimum": 1, "default": 10 },
            "max_iters": { "type": "integer", "minimum": 1, "default": 1000 },
            "grad_tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-8 },
            "f_tol": { "type": "number", "minimum": 0.0, "default": 0.0 },
            "c1": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-4 },
            "c2": { "type": "number", "exclusiveMinimum": 0.0, "default": 0.9 }
        },
        "additionalProperties": false
    });
    desc.provides = vec![OPTIM_SLOT.to_string(), OPTIM_LBFGSB_ID.to_string()];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["optim.problem".to_string()]);
    desc.write_slots = BTreeSet::from(["optim.result".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `optim.mma`.
pub fn mma_optimizer_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        OPTIM_MMA_ID,
        OPTIM_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Svanberg (1987) Method of Moving Asymptotes (MMA) inequality- and box-constrained convex separable optimizer",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "asy_init": { "type": "number", "exclusiveMinimum": 0.0, "default": 0.5 },
            "asy_incr": { "type": "number", "exclusiveMinimum": 1.0, "default": 1.2 },
            "asy_decr": { "type": "number", "exclusiveMinimum": 0.0, "default": 0.7 },
            "move_limit": { "type": "number", "exclusiveMinimum": 0.0, "default": 0.2 },
            "dual_tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-10 },
            "dual_max_iters": { "type": "integer", "minimum": 1, "default": 200 }
        },
        "additionalProperties": false
    });
    desc.provides = vec![OPTIM_SLOT.to_string(), OPTIM_MMA_ID.to_string()];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from([
        "optim.mma_input".to_string(),
        "optim.mma_state".to_string(),
    ]);
    desc.write_slots = BTreeSet::from([
        "optim.mma_state".to_string(),
        "optim.mma_result".to_string(),
    ]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `optim.nelder_mead`.
pub fn nelder_mead_optimizer_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        OPTIM_NELDER_MEAD_ID,
        OPTIM_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Derivative-free Nelder-Mead Simplex optimizer with Gao-Han adaptive coefficients and box-bound projection",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "max_iters": { "type": "integer", "minimum": 1, "default": 2000 },
            "max_evals": { "type": "integer", "minimum": 1, "default": 10000 },
            "x_tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-8 },
            "f_tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-10 },
            "initial_step": { "type": "number", "exclusiveMinimum": 0.0, "default": 0.05 },
            "adaptive": { "type": "boolean", "default": true }
        },
        "additionalProperties": false
    });
    desc.provides = vec![OPTIM_SLOT.to_string(), OPTIM_NELDER_MEAD_ID.to_string()];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["optim.problem".to_string()]);
    desc.write_slots = BTreeSet::from(["optim.result".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `optim.powell`.
pub fn powell_optimizer_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        OPTIM_POWELL_ID,
        OPTIM_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Derivative-free Powell Conjugate Direction optimizer with bounded Brent 1D line search",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "max_iters": { "type": "integer", "minimum": 1, "default": 500 },
            "max_evals": { "type": "integer", "minimum": 1, "default": 20000 },
            "x_tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-8 },
            "f_tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-10 },
            "line_tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-9 }
        },
        "additionalProperties": false
    });
    desc.provides = vec![OPTIM_SLOT.to_string(), OPTIM_POWELL_ID.to_string()];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["optim.problem".to_string()]);
    desc.write_slots = BTreeSet::from(["optim.result".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

// ============================================================================
// Pure-L2 Objective Callback & StateBag Artifacts
// ============================================================================

/// Pure-L2 differentiable scalar objective callback `x -> (f(x), grad f(x))`.
pub trait OptimObjective: Send + Sync {
    /// Evaluates the scalar objective value and gradient vector at `x`.
    fn eval(&self, x: &[f64]) -> KernelResult<(f64, Vec<f64>)>;
}

/// Per-iteration telemetry snapshot emitted by [`LbfgsbOptimizer`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OptimIterRecord {
    /// Iteration index (0 = initial evaluation, >= 1 = accepted steps).
    pub iter: usize,
    /// Objective value `f(x_k)`.
    pub f_val: f64,
    /// Infinity norm of the projected gradient `||P(x_k - g_k) - x_k||_inf`.
    pub grad_norm: f64,
    /// Accepted line-search step length `alpha_k`.
    pub step_size: f64,
}

/// Result returned by [`LbfgsbOptimizer::minimize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptimResult {
    /// Best / final feasible design vector `x*`.
    pub x: Vec<f64>,
    /// Final objective value `f(x*)`.
    pub f_val: f64,
    /// Final KKT projected gradient infinity norm `||P(x* - g*) - x*||_inf`.
    pub grad_norm: f64,
    /// Number of completed outer iterations.
    pub iterations: usize,
    /// Whether convergence criteria were satisfied.
    pub converged: bool,
    /// Optional per-iteration convergence history.
    pub history: Vec<OptimIterRecord>,
    /// Total objective + gradient evaluations performed.
    pub func_evals: usize,
}

/// `StateBag` input artifact for the `optim.lbfgsb` micro-operator.
#[derive(Clone)]
pub struct OptimProblemArtifact {
    /// Initial feasible (or projectable) design vector.
    pub x0: Vec<f64>,
    /// Element-wise lower bounds (`f64::NEG_INFINITY` for unbounded below).
    pub lower: Vec<f64>,
    /// Element-wise upper bounds (`f64::INFINITY` for unbounded above).
    pub upper: Vec<f64>,
    /// Objective value + gradient evaluator.
    pub objective: Arc<dyn OptimObjective>,
}

impl fmt::Debug for OptimProblemArtifact {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OptimProblemArtifact")
            .field("dim", &self.x0.len())
            .finish()
    }
}

impl StateArtifact for OptimProblemArtifact {
    fn type_tag(&self) -> &'static str {
        "optim.problem"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + (self.x0.len() + self.lower.len() + self.upper.len()) * 8
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `StateBag` output artifact produced by the `optim.lbfgsb` micro-operator.
#[derive(Debug, Clone)]
pub struct OptimResultArtifact(pub OptimResult);

impl StateArtifact for OptimResultArtifact {
    fn type_tag(&self) -> &'static str {
        "optim.result"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.0.x.len() * 8
            + self.0.history.len() * std::mem::size_of::<OptimIterRecord>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `StateBag` input artifact for one outer step of the `optim.mma` micro-operator.
#[derive(Debug, Clone)]
pub struct MmaStepInputArtifact(pub MmaStepInput);

impl StateArtifact for MmaStepInputArtifact {
    fn type_tag(&self) -> &'static str {
        "optim.mma_input"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.0.x.len() * 4 + self.0.g.len() + self.0.dg_dx.len() * self.0.x.len()) * 8
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `StateBag` output artifact produced by the `optim.mma` micro-operator.
#[derive(Debug, Clone)]
pub struct MmaResultArtifact(pub MmaResult);

impl StateArtifact for MmaResultArtifact {
    fn type_tag(&self) -> &'static str {
        "optim.mma_result"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.0.x_next.len() * 3 + self.0.lambda.len() * 2) * 8
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// `StateBag` stateful asymptote history artifact maintained by `optim.mma`.
#[derive(Debug, Clone)]
pub struct MmaStateArtifact(pub MmaOptimizer);

impl StateArtifact for MmaStateArtifact {
    fn type_tag(&self) -> &'static str {
        "optim.mma_state"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.0.n * 4 * 8 + self.0.m * 8
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ============================================================================
// Small Dense Linear Algebra Helpers (Pure Rust, Deterministic)
// ============================================================================

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0;
    for i in 0..a.len() {
        sum += a[i] * b[i];
    }
    sum
}

/// Solves a small dense linear system `A x = b` (`k x k`, row-major) using row/column
/// equilibration followed by Gaussian elimination with partial pivoting. Returns `None` if
/// singular or non-finite.
fn solve_small_dense(a_in: &[f64], b_in: &[f64], k: usize) -> Option<Vec<f64>> {
    if k == 0 {
        return Some(Vec::new());
    }
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();

    // Row equilibration
    for i in 0..k {
        let mut rmax = 0.0_f64;
        for j in 0..k {
            rmax = rmax.max(a[i * k + j].abs());
        }
        if !rmax.is_finite() || rmax == 0.0 {
            return None;
        }
        let inv_r = 1.0 / rmax;
        for j in 0..k {
            a[i * k + j] *= inv_r;
        }
        b[i] *= inv_r;
    }

    // Column equilibration
    let mut col_scale = vec![1.0_f64; k];
    for j in 0..k {
        let mut cmax = 0.0_f64;
        for i in 0..k {
            cmax = cmax.max(a[i * k + j].abs());
        }
        if !cmax.is_finite() || cmax == 0.0 {
            return None;
        }
        col_scale[j] = cmax;
        let inv_c = 1.0 / cmax;
        for i in 0..k {
            a[i * k + j] *= inv_c;
        }
    }

    for col in 0..k {
        let mut piv_row = col;
        let mut piv_abs = a[col * k + col].abs();
        for r in (col + 1)..k {
            let v = a[r * k + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if !piv_abs.is_finite() || piv_abs < 1e-14 {
            return None;
        }
        if piv_row != col {
            for j in col..k {
                a.swap(col * k + j, piv_row * k + j);
            }
            b.swap(col, piv_row);
        }
        let diag = a[col * k + col];
        for r in (col + 1)..k {
            let factor = a[r * k + col] / diag;
            a[r * k + col] = 0.0;
            for j in (col + 1)..k {
                a[r * k + j] -= factor * a[col * k + j];
            }
            b[r] -= factor * b[col];
        }
    }

    let mut x = vec![0.0; k];
    for i in (0..k).rev() {
        let mut rhs = b[i];
        for j in (i + 1)..k {
            rhs -= a[i * k + j] * x[j];
        }
        let xi = rhs / a[i * k + i];
        if !xi.is_finite() {
            return None;
        }
        x[i] = xi;
    }
    for j in 0..k {
        x[j] /= col_scale[j];
        if !x[j].is_finite() {
            return None;
        }
    }
    Some(x)
}

/// Inverts a small dense `k x k` row-major matrix via row/column equilibration and Gauss-Jordan
/// elimination with partial pivoting.
fn invert_small_dense(a_in: &[f64], k: usize) -> Option<Vec<f64>> {
    if k == 0 {
        return Some(Vec::new());
    }
    let mut a = a_in.to_vec();

    let mut row_scale = vec![1.0_f64; k];
    for i in 0..k {
        let mut rmax = 0.0_f64;
        for j in 0..k {
            rmax = rmax.max(a[i * k + j].abs());
        }
        if !rmax.is_finite() || rmax == 0.0 {
            return None;
        }
        row_scale[i] = rmax;
        let inv_r = 1.0 / rmax;
        for j in 0..k {
            a[i * k + j] *= inv_r;
        }
    }

    let mut col_scale = vec![1.0_f64; k];
    for j in 0..k {
        let mut cmax = 0.0_f64;
        for i in 0..k {
            cmax = cmax.max(a[i * k + j].abs());
        }
        if !cmax.is_finite() || cmax == 0.0 {
            return None;
        }
        col_scale[j] = cmax;
        let inv_c = 1.0 / cmax;
        for i in 0..k {
            a[i * k + j] *= inv_c;
        }
    }

    let mut inv = vec![0.0; k * k];
    for i in 0..k {
        inv[i * k + i] = 1.0;
    }

    for col in 0..k {
        let mut piv_row = col;
        let mut piv_abs = a[col * k + col].abs();
        for r in (col + 1)..k {
            let v = a[r * k + col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv_row = r;
            }
        }
        if !piv_abs.is_finite() || piv_abs < 1e-14 {
            return None;
        }
        if piv_row != col {
            for j in 0..k {
                a.swap(col * k + j, piv_row * k + j);
                inv.swap(col * k + j, piv_row * k + j);
            }
        }
        let diag = a[col * k + col];
        for j in 0..k {
            a[col * k + j] /= diag;
            inv[col * k + j] /= diag;
        }
        for r in 0..k {
            if r != col {
                let factor = a[r * k + col];
                if factor != 0.0 {
                    for j in 0..k {
                        a[r * k + j] -= factor * a[col * k + j];
                        inv[r * k + j] -= factor * inv[col * k + j];
                    }
                }
            }
        }
    }

    for i in 0..k {
        let inv_ci = 1.0 / col_scale[i];
        for j in 0..k {
            inv[i * k + j] *= inv_ci / row_scale[j];
            if !inv[i * k + j].is_finite() {
                return None;
            }
        }
    }
    Some(inv)
}

fn mat_vec(a: &[f64], v: &[f64], k: usize) -> Vec<f64> {
    let mut out = vec![0.0; k];
    for i in 0..k {
        let row = &a[i * k..(i + 1) * k];
        let mut s = 0.0;
        for j in 0..k {
            s += row[j] * v[j];
        }
        out[i] = s;
    }
    out
}

// ============================================================================
// L-BFGS-B (Byrd-Lu-Nocedal-Zhu 1995)
// ============================================================================

/// Configuration for [`LbfgsbOptimizer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LbfgsbConfig {
    /// Number of curvature `(s, y)` pairs retained in limited-memory history (`m >= 1`).
    pub memory: usize,
    /// Maximum outer L-BFGS-B iterations.
    pub max_iters: usize,
    /// Projected gradient infinity-norm convergence tolerance (`||P(x - g) - x||_inf <= grad_tol`).
    pub grad_tol: f64,
    /// Optional relative objective-change stopping tolerance (`0.0` disables early f-stop).
    pub f_tol: f64,
    /// Armijo sufficient-decrease constant (`0 < c1 < c2 < 1`).
    pub c1: f64,
    /// Strong Wolfe curvature constant (`c1 < c2 < 1`).
    pub c2: f64,
    /// Maximum function evaluations allowed per line search.
    pub max_ls_evals: usize,
    /// Whether to record per-iteration history in [`OptimResult::history`].
    pub record_history: bool,
}

impl Default for LbfgsbConfig {
    fn default() -> Self {
        Self {
            memory: 10,
            max_iters: 1000,
            grad_tol: 1e-8,
            f_tol: 0.0,
            c1: 1e-4,
            c2: 0.9,
            max_ls_evals: 40,
            record_history: true,
        }
    }
}

impl LbfgsbConfig {
    /// Validates configuration invariants.
    pub fn validate(&self) -> KernelResult<()> {
        if self.memory == 0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                "L-BFGS-B memory must be >= 1",
            ));
        }
        if self.max_iters == 0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                "L-BFGS-B max_iters must be >= 1",
            ));
        }
        if !self.grad_tol.is_finite() || self.grad_tol <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("L-BFGS-B grad_tol must be finite and > 0, got {}", self.grad_tol),
            ));
        }
        if !self.f_tol.is_finite() || self.f_tol < 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("L-BFGS-B f_tol must be finite and >= 0, got {}", self.f_tol),
            ));
        }
        if !self.c1.is_finite()
            || !self.c2.is_finite()
            || !(0.0 < self.c1 && self.c1 < self.c2 && self.c2 < 1.0)
        {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "L-BFGS-B Wolfe constants must satisfy 0 < c1 < c2 < 1, got c1={}, c2={}",
                    self.c1, self.c2
                ),
            ));
        }
        if self.max_ls_evals == 0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                "L-BFGS-B max_ls_evals must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Compact limited-memory BFGS Hessian representation `B_k = theta * I - W M W^T`.
struct CompactLbfgs {
    memory: usize,
    s_hist: Vec<Vec<f64>>,
    y_hist: Vec<Vec<f64>>,
    theta: f64,
    /// `M^{-1}` stored as `2p x 2p` row-major.
    m_inv: Vec<f64>,
    /// `M = (M^{-1})^{-1}` stored as `2p x 2p` row-major.
    m_mat: Vec<f64>,
}

impl CompactLbfgs {
    fn new(memory: usize) -> Self {
        Self {
            memory,
            s_hist: Vec::with_capacity(memory),
            y_hist: Vec::with_capacity(memory),
            theta: 1.0,
            m_inv: Vec::new(),
            m_mat: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.s_hist.clear();
        self.y_hist.clear();
        self.theta = 1.0;
        self.m_inv.clear();
        self.m_mat.clear();
    }

    #[inline]
    fn p(&self) -> usize {
        self.s_hist.len()
    }

    fn update(&mut self, s: Vec<f64>, y: Vec<f64>) -> bool {
        let sy = dot(&s, &y);
        let yy = dot(&y, &y);
        let ss = dot(&s, &s);
        if !sy.is_finite()
            || !yy.is_finite()
            || !ss.is_finite()
            || yy <= 0.0
            || ss <= 0.0
            || sy <= 1e-14 * yy.sqrt() * ss.sqrt()
        {
            return false;
        }
        if self.s_hist.len() == self.memory {
            self.s_hist.remove(0);
            self.y_hist.remove(0);
        }
        self.s_hist.push(s);
        self.y_hist.push(y);
        self.theta = yy / sy;
        if !self.rebuild_m() {
            // If history became ill-conditioned, retain only the freshest valid pair.
            let last_s = self.s_hist.pop().unwrap();
            let last_y = self.y_hist.pop().unwrap();
            self.s_hist.clear();
            self.y_hist.clear();
            self.s_hist.push(last_s);
            self.y_hist.push(last_y);
            if !self.rebuild_m() {
                self.reset();
                return false;
            }
        }
        true
    }

    fn rebuild_m(&mut self) -> bool {
        let p = self.p();
        let k = 2 * p;
        if p == 0 {
            self.m_inv.clear();
            self.m_mat.clear();
            return true;
        }
        let mut m_inv = vec![0.0; k * k];
        for i in 0..p {
            // Top-left: -D
            let sy_ii = dot(&self.s_hist[i], &self.y_hist[i]);
            m_inv[i * k + i] = -sy_ii;
            // Strict lower triangle L in bottom-left, L^T in top-right
            for j in 0..i {
                let sy_ij = dot(&self.s_hist[i], &self.y_hist[j]);
                m_inv[(p + i) * k + j] = sy_ij;
                m_inv[j * k + (p + i)] = sy_ij;
            }
            // Bottom-right: theta * S^T S (symmetric)
            for j in 0..=i {
                let val = self.theta * dot(&self.s_hist[i], &self.s_hist[j]);
                m_inv[(p + i) * k + (p + j)] = val;
                m_inv[(p + j) * k + (p + i)] = val;
            }
        }
        match invert_small_dense(&m_inv, k) {
            Some(m_mat) => {
                self.m_inv = m_inv;
                self.m_mat = m_mat;
                true
            }
            None => false,
        }
    }

    /// Computes `W^T v` (length `2p`).
    fn wt_mul(&self, v: &[f64]) -> Vec<f64> {
        let p = self.p();
        let mut out = vec![0.0; 2 * p];
        for j in 0..p {
            out[j] = dot(&self.y_hist[j], v);
            out[p + j] = self.theta * dot(&self.s_hist[j], v);
        }
        out
    }

    /// Extracts row `i` of `W` (length `2p`).
    fn w_row(&self, i: usize, buf: &mut [f64]) {
        let p = self.p();
        for j in 0..p {
            buf[j] = self.y_hist[j][i];
            buf[p + j] = self.theta * self.s_hist[j][i];
        }
    }

    /// Computes `M u` (length `2p`).
    fn m_mul(&self, u: &[f64]) -> Vec<f64> {
        let k = 2 * self.p();
        if k == 0 {
            return Vec::new();
        }
        mat_vec(&self.m_mat, u, k)
    }
}

/// Computes the KKT projected gradient infinity norm `||clamp(x - g, l, u) - x||_inf`.
pub fn projected_gradient_norm(x: &[f64], g: &[f64], lower: &[f64], upper: &[f64]) -> f64 {
    let mut max_pg = 0.0_f64;
    for i in 0..x.len() {
        let proj = (x[i] - g[i]).clamp(lower[i], upper[i]);
        let pg = (proj - x[i]).abs();
        if pg > max_pg {
            max_pg = pg;
        }
    }
    max_pg
}

/// Byrd-Lu-Nocedal-Zhu (1995) generalized Cauchy point `x^c` along `P(x - t g, l, u)`.
/// Returns `(x_cp, c_vec)` where `c_vec = W^T (x_cp - x)`.
fn generalized_cauchy_point(
    x: &[f64],
    g: &[f64],
    lower: &[f64],
    upper: &[f64],
    bfgs: &CompactLbfgs,
) -> (Vec<f64>, Vec<f64>) {
    let n = x.len();
    let k = 2 * bfgs.p();
    let mut d = vec![0.0; n];
    let mut breaks: Vec<(f64, usize)> = Vec::with_capacity(n);

    for i in 0..n {
        let gi = g[i];
        if gi < 0.0 && upper[i].is_finite() {
            let ti = (x[i] - upper[i]) / gi;
            if ti > 0.0 {
                d[i] = -gi;
                breaks.push((ti, i));
            }
        } else if gi > 0.0 && lower[i].is_finite() {
            let ti = (x[i] - lower[i]) / gi;
            if ti > 0.0 {
                d[i] = -gi;
                breaks.push((ti, i));
            }
        } else if gi != 0.0 {
            d[i] = -gi;
        }
    }

    breaks.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut x_cp = x.to_vec();
    let mut c_vec = vec![0.0; k];
    let mut p_vec = bfgs.wt_mul(&d);

    let dd = dot(&d, &d);
    if dd == 0.0 {
        return (x_cp, c_vec);
    }

    let mut f_prime = -dd;
    let mp = bfgs.m_mul(&p_vec);
    let mut f_double_prime = bfgs.theta * dd - dot(&p_vec, &mp);
    if f_double_prime < 0.0 {
        f_double_prime = 0.0;
    }

    let mut t_old = 0.0;
    let mut idx = 0usize;
    let mut w_b = vec![0.0; k];

    while idx < breaks.len() {
        let t_b = breaks[idx].0;
        let dt = t_b - t_old;
        let dt_min = if f_double_prime > 1e-30 {
            -f_prime / f_double_prime
        } else {
            f64::INFINITY
        };

        if f_prime >= 0.0 || dt_min < dt {
            let dt_step = if f_prime < 0.0 && f_double_prime > 1e-30 {
                dt_min.clamp(0.0, dt)
            } else {
                0.0
            };
            let t_opt = t_old + dt_step;
            for j in 0..k {
                c_vec[j] += dt_step * p_vec[j];
            }
            for i in 0..n {
                if d[i] != 0.0 {
                    x_cp[i] = (x[i] + t_opt * d[i]).clamp(lower[i], upper[i]);
                }
            }
            return (x_cp, c_vec);
        }

        // Advance to breakpoint t_b
        for j in 0..k {
            c_vec[j] += dt * p_vec[j];
        }
        f_prime += dt * f_double_prime;

        while idx < breaks.len() && breaks[idx].0 == t_b {
            let b = breaks[idx].1;
            let gb = g[b];
            x_cp[b] = if d[b] > 0.0 { upper[b] } else { lower[b] };
            let zb = x_cp[b] - x[b];

            if k > 0 {
                bfgs.w_row(b, &mut w_b);
                let mc = bfgs.m_mul(&c_vec);
                let mp_cur = bfgs.m_mul(&p_vec);
                let mw = bfgs.m_mul(&w_b);
                f_prime += gb * gb + bfgs.theta * gb * zb - gb * dot(&w_b, &mc);
                f_double_prime += -bfgs.theta * gb * gb
                    - 2.0 * gb * dot(&w_b, &mp_cur)
                    - gb * gb * dot(&w_b, &mw);
                for j in 0..k {
                    p_vec[j] += gb * w_b[j];
                }
            } else {
                f_prime += gb * gb + bfgs.theta * gb * zb;
                f_double_prime -= bfgs.theta * gb * gb;
            }
            if f_double_prime < 0.0 {
                f_double_prime = 0.0;
            }
            d[b] = 0.0;
            idx += 1;
        }
        t_old = t_b;
    }

    // All finite breakpoints passed; minimize along remaining unbounded coordinates
    if f_prime < 0.0 && f_double_prime > 1e-30 {
        let dt_step = -f_prime / f_double_prime;
        let t_opt = t_old + dt_step;
        for j in 0..k {
            c_vec[j] += dt_step * p_vec[j];
        }
        for i in 0..n {
            if d[i] != 0.0 {
                x_cp[i] = (x[i] + t_opt * d[i]).clamp(lower[i], upper[i]);
            }
        }
    } else {
        for i in 0..n {
            if d[i] != 0.0 {
                x_cp[i] = (x[i] + t_old * d[i]).clamp(lower[i], upper[i]);
            }
        }
    }

    (x_cp, c_vec)
}

/// Direct primal subspace minimization (Byrd et al. 1995, Section 5.1) via Woodbury identity.
fn subspace_minimize(
    x: &[f64],
    g: &[f64],
    lower: &[f64],
    upper: &[f64],
    x_cp: &[f64],
    c_vec: &[f64],
    bfgs: &CompactLbfgs,
) -> Vec<f64> {
    let n = x.len();
    let k = 2 * bfgs.p();
    let mut free = Vec::with_capacity(n);
    for i in 0..n {
        if x_cp[i] > lower[i] && x_cp[i] < upper[i] {
            free.push(i);
        }
    }

    let mut x_bar = x_cp.to_vec();
    if free.is_empty() {
        return x_bar;
    }

    let mc = bfgs.m_mul(c_vec);
    let mut w_i = vec![0.0; k];
    let nf = free.len();
    let mut r_c = vec![0.0; nf];
    for (a, &i) in free.iter().enumerate() {
        let mut ri = g[i] + bfgs.theta * (x_cp[i] - x[i]);
        if k > 0 {
            bfgs.w_row(i, &mut w_i);
            ri -= dot(&w_i, &mc);
        }
        r_c[a] = ri;
    }

    let mut d_u = vec![0.0; nf];
    if k == 0 {
        for a in 0..nf {
            d_u[a] = -r_c[a] / bfgs.theta;
        }
    } else {
        // Compute w_r = W_F^T r_c and G = W_F^T W_F
        let mut w_r = vec![0.0; k];
        let mut k_mat = bfgs.m_inv.clone();
        let inv_theta = 1.0 / bfgs.theta;
        for (a, &i) in free.iter().enumerate() {
            bfgs.w_row(i, &mut w_i);
            let ra = r_c[a];
            for r in 0..k {
                w_r[r] += w_i[r] * ra;
                let wir = w_i[r] * inv_theta;
                for c in r..k {
                    k_mat[r * k + c] -= wir * w_i[c];
                }
            }
        }
        // Symmetrize lower triangle of k_mat
        for r in 0..k {
            for c in (r + 1)..k {
                k_mat[c * k + r] = k_mat[r * k + c];
            }
        }

        if let Some(xi) = solve_small_dense(&k_mat, &w_r, k) {
            let inv_theta2 = inv_theta * inv_theta;
            for (a, &i) in free.iter().enumerate() {
                bfgs.w_row(i, &mut w_i);
                d_u[a] = -inv_theta * r_c[a] - inv_theta2 * dot(&w_i, &xi);
            }
        } else {
            // Fallback to Cauchy point if reduced Woodbury matrix is ill-conditioned
            return x_bar;
        }
    }

    // Truncate step to remain inside box constraints
    let mut alpha_star = 1.0_f64;
    for (a, &i) in free.iter().enumerate() {
        let da = d_u[a];
        if da > 0.0 && upper[i].is_finite() {
            alpha_star = alpha_star.min((upper[i] - x_cp[i]) / da);
        } else if da < 0.0 && lower[i].is_finite() {
            alpha_star = alpha_star.min((lower[i] - x_cp[i]) / da);
        }
    }
    alpha_star = alpha_star.clamp(0.0, 1.0);

    for (a, &i) in free.iter().enumerate() {
        x_bar[i] = (x_cp[i] + alpha_star * d_u[a]).clamp(lower[i], upper[i]);
    }
    x_bar
}

/// Safeguarded cubic/quadratic interpolation inside `[a, b]` for Strong Wolfe zoom.
fn interpolate_step(a: f64, fa: f64, ga: f64, b: f64, fb: f64, gb: f64) -> f64 {
    let lo = a.min(b);
    let hi = a.max(b);
    let span = hi - lo;
    if span <= 1e-16 {
        return 0.5 * (lo + hi);
    }

    // Attempt cubic Hermite minimizer on [a, b]
    let d1 = ga + gb - 3.0 * (fa - fb) / (a - b);
    let disc = d1 * d1 - ga * gb;
    let cand = if disc >= 0.0 && d1.is_finite() {
        let d2 = disc.sqrt() * (b - a).signum();
        let denom = gb - ga + 2.0 * d2;
        if denom.abs() > 1e-30 {
            b - (b - a) * (gb + d2 - d1) / denom
        } else {
            0.5 * (a + b)
        }
    } else {
        0.5 * (a + b)
    };

    let margin = 0.1 * span;
    if cand.is_finite() && cand >= lo + margin && cand <= hi - margin {
        cand
    } else {
        0.5 * (lo + hi)
    }
}

struct LineSearchOutput {
    alpha: f64,
    x_new: Vec<f64>,
    f_new: f64,
    g_new: Vec<f64>,
    evals: usize,
    accepted: bool,
}

/// Strong Wolfe line search (Nocedal & Wright Algorithms 3.5 / 3.6) with box-bound ceiling.
#[allow(clippy::too_many_arguments)]
fn strong_wolfe_line_search<F>(
    x: &[f64],
    f0: f64,
    dphi0: f64,
    d: &[f64],
    lower: &[f64],
    upper: &[f64],
    alpha_init: f64,
    alpha_max: f64,
    c1: f64,
    c2: f64,
    max_evals: usize,
    eval_fn: &mut F,
) -> KernelResult<LineSearchOutput>
where
    F: FnMut(&[f64]) -> KernelResult<(f64, Vec<f64>)>,
{
    let n = x.len();
    let mut evals = 0usize;
    let mut eval_at = |alpha: f64,
                       evals_ref: &mut usize|
     -> KernelResult<(Vec<f64>, f64, Vec<f64>, f64)> {
        let mut xt = vec![0.0; n];
        for i in 0..n {
            xt[i] = (x[i] + alpha * d[i]).clamp(lower[i], upper[i]);
        }
        let (ft, gt) = eval_fn(&xt)?;
        if !ft.is_finite() || gt.len() != n || gt.iter().any(|v| !v.is_finite()) {
            return Err(optim_err(
                ErrorCode::NUMERICAL_FAILURE,
                "Objective or gradient returned non-finite value or invalid dimension during line search",
            ));
        }
        let dphit = dot(&gt, d);
        *evals_ref += 1;
        Ok((xt, ft, gt, dphit))
    };

    let mut best_alpha = 0.0;
    let mut best_x = x.to_vec();
    let mut best_f = f0;
    let mut best_g: Option<Vec<f64>> = None;

    let mut a_prev = 0.0;
    let mut f_prev = f0;
    let mut g_prev = dphi0;

    let mut alpha = alpha_init.clamp(1e-16, alpha_max);

    let mut iter = 0usize;
    while evals < max_evals {
        let (xt, ft, gt, dphit) = eval_at(alpha, &mut evals)?;
        if ft < best_f {
            best_alpha = alpha;
            best_x = xt.clone();
            best_f = ft;
            best_g = Some(gt.clone());
        }

        // Armijo violated or function increased -> zoom on [a_prev, alpha]
        if ft > f0 + c1 * alpha * dphi0 || (iter > 0 && ft >= f_prev) {
            let mut a_lo = a_prev;
            let mut f_lo = f_prev;
            let mut g_lo = g_prev;
            let mut a_hi = alpha;
            let mut f_hi = ft;
            let mut g_hi = dphit;

            while evals < max_evals {
                let a_j = interpolate_step(a_lo, f_lo, g_lo, a_hi, f_hi, g_hi);
                let (xj, fj, gj, dphij) = eval_at(a_j, &mut evals)?;
                if fj < best_f {
                    best_alpha = a_j;
                    best_x = xj.clone();
                    best_f = fj;
                    best_g = Some(gj.clone());
                }
                if fj > f0 + c1 * a_j * dphi0 || fj >= f_lo {
                    a_hi = a_j;
                    f_hi = fj;
                    g_hi = dphij;
                } else {
                    if dphij.abs() <= -c2 * dphi0 {
                        return Ok(LineSearchOutput {
                            alpha: a_j,
                            x_new: xj,
                            f_new: fj,
                            g_new: gj,
                            evals,
                            accepted: true,
                        });
                    }
                    if dphij * (a_hi - a_lo) >= 0.0 {
                        a_hi = a_lo;
                        f_hi = f_lo;
                        g_hi = g_lo;
                    }
                    a_lo = a_j;
                    f_lo = fj;
                    g_lo = dphij;
                }
                if (a_hi - a_lo).abs() <= 1e-14 * a_hi.abs().max(1.0) {
                    break;
                }
            }
            break;
        }

        // Strong Wolfe satisfied!
        if dphit.abs() <= -c2 * dphi0 {
            return Ok(LineSearchOutput {
                alpha,
                x_new: xt,
                f_new: ft,
                g_new: gt,
                evals,
                accepted: true,
            });
        }

        // Derivative turned non-negative -> zoom on [alpha, a_prev]
        if dphit >= 0.0 {
            let mut a_lo = alpha;
            let mut f_lo = ft;
            let mut g_lo = dphit;
            let mut a_hi = a_prev;
            let mut f_hi = f_prev;
            let mut g_hi = g_prev;

            while evals < max_evals {
                let a_j = interpolate_step(a_lo, f_lo, g_lo, a_hi, f_hi, g_hi);
                let (xj, fj, gj, dphij) = eval_at(a_j, &mut evals)?;
                if fj < best_f {
                    best_alpha = a_j;
                    best_x = xj.clone();
                    best_f = fj;
                    best_g = Some(gj.clone());
                }
                if fj > f0 + c1 * a_j * dphi0 || fj >= f_lo {
                    a_hi = a_j;
                    f_hi = fj;
                    g_hi = dphij;
                } else {
                    if dphij.abs() <= -c2 * dphi0 {
                        return Ok(LineSearchOutput {
                            alpha: a_j,
                            x_new: xj,
                            f_new: fj,
                            g_new: gj,
                            evals,
                            accepted: true,
                        });
                    }
                    if dphij * (a_hi - a_lo) >= 0.0 {
                        a_hi = a_lo;
                        f_hi = f_lo;
                        g_hi = g_lo;
                    }
                    a_lo = a_j;
                    f_lo = fj;
                    g_lo = dphij;
                }
                if (a_hi - a_lo).abs() <= 1e-14 * a_hi.abs().max(1.0) {
                    break;
                }
            }
            break;
        }

        // Hit box boundary with sufficient decrease and negative slope: accept boundary step!
        if (alpha_max - alpha) <= 1e-12 * alpha_max.max(1.0) {
            return Ok(LineSearchOutput {
                alpha,
                x_new: xt,
                f_new: ft,
                g_new: gt,
                evals,
                accepted: true,
            });
        }

        a_prev = alpha;
        f_prev = ft;
        g_prev = dphit;
        alpha = (2.0 * alpha).min(alpha_max);
        iter += 1;
    }

    if let Some(bg) = best_g {
        return Ok(LineSearchOutput {
            alpha: best_alpha,
            x_new: best_x,
            f_new: best_f,
            g_new: bg,
            evals,
            accepted: best_f < f0,
        });
    }

    Ok(LineSearchOutput {
        alpha: 0.0,
        x_new: x.to_vec(),
        f_new: f0,
        g_new: Vec::new(),
        evals,
        accepted: false,
    })
}

/// Bound-constrained L-BFGS-B optimizer (`optim.lbfgsb`).
#[derive(Debug, Clone)]
pub struct LbfgsbOptimizer {
    config: LbfgsbConfig,
}

impl Default for LbfgsbOptimizer {
    fn default() -> Self {
        Self {
            config: LbfgsbConfig::default(),
        }
    }
}

impl LbfgsbOptimizer {
    /// Constructs a validated L-BFGS-B optimizer.
    pub fn new(config: LbfgsbConfig) -> KernelResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the active configuration.
    pub fn config(&self) -> &LbfgsbConfig {
        &self.config
    }

    /// Minimizes `eval_fn(x) -> (f, grad)` subject to `lower <= x <= upper`.
    pub fn minimize<F>(
        &self,
        x0: &[f64],
        lower: &[f64],
        upper: &[f64],
        mut eval_fn: F,
    ) -> KernelResult<OptimResult>
    where
        F: FnMut(&[f64]) -> KernelResult<(f64, Vec<f64>)>,
    {
        let n = x0.len();
        if n == 0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                "L-BFGS-B requires dimension n >= 1",
            ));
        }
        if lower.len() != n || upper.len() != n {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "L-BFGS-B bound dimension mismatch: x0={}, lower={}, upper={}",
                    n,
                    lower.len(),
                    upper.len()
                ),
            ));
        }

        let mut x = vec![0.0; n];
        for i in 0..n {
            if !x0[i].is_finite() || lower[i].is_nan() || upper[i].is_nan() || lower[i] > upper[i] {
                return Err(optim_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Invalid L-BFGS-B initial point or bounds at coordinate {i}: x0={}, l={}, u={}",
                        x0[i], lower[i], upper[i]
                    ),
                ));
            }
            x[i] = x0[i].clamp(lower[i], upper[i]);
        }

        let (mut f_val, mut g) = eval_fn(&x)?;
        if !f_val.is_finite() || g.len() != n || g.iter().any(|v| !v.is_finite()) {
            return Err(optim_err(
                ErrorCode::NUMERICAL_FAILURE,
                "Initial L-BFGS-B objective or gradient is non-finite or has wrong dimension",
            ));
        }
        let mut func_evals = 1usize;
        let mut grad_norm = projected_gradient_norm(&x, &g, lower, upper);

        let mut history = Vec::new();
        if self.config.record_history {
            history.push(OptimIterRecord {
                iter: 0,
                f_val,
                grad_norm,
                step_size: 0.0,
            });
        }

        if grad_norm <= self.config.grad_tol {
            return Ok(OptimResult {
                x,
                f_val,
                grad_norm,
                iterations: 0,
                converged: true,
                history,
                func_evals,
            });
        }

        let mut bfgs = CompactLbfgs::new(self.config.memory);
        let mut iterations = 0usize;
        let mut converged = false;

        for iter in 1..=self.config.max_iters {
            // Step 1: Generalized Cauchy point
            let (x_cp, c_vec) = generalized_cauchy_point(&x, &g, lower, upper, &bfgs);

            // Step 2: Direct primal subspace minimization
            let x_bar = subspace_minimize(&x, &g, lower, upper, &x_cp, &c_vec, &bfgs);

            let mut d: Vec<f64> = (0..n).map(|i| x_bar[i] - x[i]).collect();
            let mut dphi0 = dot(&g, &d);

            // Descent safeguard: fall back to Cauchy step, then projected steepest descent
            if !dphi0.is_finite() || dphi0 >= 0.0 {
                d = (0..n).map(|i| x_cp[i] - x[i]).collect();
                dphi0 = dot(&g, &d);
                if !dphi0.is_finite() || dphi0 >= 0.0 {
                    bfgs.reset();
                    d = (0..n)
                        .map(|i| (x[i] - g[i]).clamp(lower[i], upper[i]) - x[i])
                        .collect();
                    dphi0 = dot(&g, &d);
                    if !dphi0.is_finite() || dphi0 >= 0.0 {
                        break;
                    }
                }
            }

            // Compute maximum feasible step length along d
            let mut alpha_max = 1e10_f64;
            for i in 0..n {
                if d[i] > 0.0 && upper[i].is_finite() {
                    alpha_max = alpha_max.min((upper[i] - x[i]) / d[i]);
                } else if d[i] < 0.0 && lower[i].is_finite() {
                    alpha_max = alpha_max.min((lower[i] - x[i]) / d[i]);
                }
            }
            if alpha_max < 1.0 && (1.0 - alpha_max) < 1e-12 {
                alpha_max = 1.0;
            }
            if alpha_max <= 0.0 {
                break;
            }

            let d_norm = dot(&d, &d).sqrt();
            let alpha_init = if bfgs.p() == 0 {
                (1.0 / d_norm.max(1.0)).min(alpha_max)
            } else {
                1.0_f64.min(alpha_max)
            };

            let mut ls = strong_wolfe_line_search(
                &x,
                f_val,
                dphi0,
                &d,
                lower,
                upper,
                alpha_init,
                alpha_max,
                self.config.c1,
                self.config.c2,
                self.config.max_ls_evals,
                &mut eval_fn,
            )?;
            func_evals += ls.evals;

            // If line search failed with stale curvature history, reset and retry steepest descent once
            if !ls.accepted && bfgs.p() > 0 {
                bfgs.reset();
                d = (0..n)
                    .map(|i| (x[i] - g[i]).clamp(lower[i], upper[i]) - x[i])
                    .collect();
                dphi0 = dot(&g, &d);
                if dphi0 < 0.0 {
                    let mut amax2 = 1e10_f64;
                    for i in 0..n {
                        if d[i] > 0.0 && upper[i].is_finite() {
                            amax2 = amax2.min((upper[i] - x[i]) / d[i]);
                        } else if d[i] < 0.0 && lower[i].is_finite() {
                            amax2 = amax2.min((lower[i] - x[i]) / d[i]);
                        }
                    }
                    let dn2 = dot(&d, &d).sqrt();
                    ls = strong_wolfe_line_search(
                        &x,
                        f_val,
                        dphi0,
                        &d,
                        lower,
                        upper,
                        (1.0 / dn2.max(1.0)).min(amax2),
                        amax2,
                        self.config.c1,
                        self.config.c2,
                        self.config.max_ls_evals,
                        &mut eval_fn,
                    )?;
                    func_evals += ls.evals;
                }
            }

            if !ls.accepted || ls.g_new.is_empty() {
                break;
            }

            let s_k: Vec<f64> = (0..n).map(|i| ls.x_new[i] - x[i]).collect();
            let y_k: Vec<f64> = (0..n).map(|i| ls.g_new[i] - g[i]).collect();
            let f_prev = f_val;

            x = ls.x_new;
            f_val = ls.f_new;
            g = ls.g_new;
            iterations = iter;
            grad_norm = projected_gradient_norm(&x, &g, lower, upper);

            if self.config.record_history {
                history.push(OptimIterRecord {
                    iter,
                    f_val,
                    grad_norm,
                    step_size: ls.alpha,
                });
            }

            if grad_norm <= self.config.grad_tol {
                converged = true;
                break;
            }

            if self.config.f_tol > 0.0 {
                let f_scale = f_prev.abs().max(f_val.abs()).max(1.0);
                if (f_prev - f_val).abs() <= self.config.f_tol * f_scale {
                    converged = true;
                    break;
                }
            }

            bfgs.update(s_k, y_k);
        }

        Ok(OptimResult {
            x,
            f_val,
            grad_norm,
            iterations,
            converged,
            history,
            func_evals,
        })
    }

    /// Convenience wrapper for unconstrained optimization (`lower = -inf, upper = +inf`).
    pub fn minimize_unconstrained<F>(&self, x0: &[f64], eval_fn: F) -> KernelResult<OptimResult>
    where
        F: FnMut(&[f64]) -> KernelResult<(f64, Vec<f64>)>,
    {
        let n = x0.len();
        let lower = vec![f64::NEG_INFINITY; n];
        let upper = vec![f64::INFINITY; n];
        self.minimize(x0, &lower, &upper, eval_fn)
    }

    /// Minimizes a trait-object [`OptimObjective`] subject to `lower <= x <= upper`.
    pub fn minimize_objective(
        &self,
        x0: &[f64],
        lower: &[f64],
        upper: &[f64],
        obj: &dyn OptimObjective,
    ) -> KernelResult<OptimResult> {
        self.minimize(x0, lower, upper, |x| obj.eval(x))
    }
}

// ============================================================================
// MMA — Method of Moving Asymptotes (Svanberg 1987)
// ============================================================================

/// Configuration for Svanberg's [`MmaOptimizer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MmaConfig {
    /// Initial asymptote distance factor `s_init` relative to `(x_max - x_min)` (default `0.5`).
    pub asy_init: f64,
    /// Asymptote expansion factor when consecutive steps are monotone (default `1.2`).
    pub asy_incr: f64,
    /// Asymptote contraction factor when consecutive steps oscillate (default `0.7`).
    pub asy_decr: f64,
    /// Minimum asymptote distance factor relative to `(x_max - x_min)` (default `0.01`).
    pub asy_min_factor: f64,
    /// Maximum asymptote distance factor relative to `(x_max - x_min)` (default `10.0`).
    pub asy_max_factor: f64,
    /// External move limit fraction of `(x_max - x_min)` per outer step (default `0.2`).
    pub move_limit: f64,
    /// Asymptote safety margin factor `albefa` for subproblem bounds `[alpha, beta]` (default `0.1`).
    pub albefa: f64,
    /// Strict-convexity regularization floor `raa0` (default `1e-5`).
    pub raa0: f64,
    /// Linear penalty `c_i` on auxiliary constraint slacks `y_i >= 0` (default `1000.0`).
    pub c_penalty: f64,
    /// Quadratic penalty `d_i > 0` on auxiliary constraint slacks `y_i >= 0` (default `1.0`).
    pub d_penalty: f64,
    /// Automatically scale `c_penalty` upward when `||df0|| / ||dg_i||` exceeds `c_penalty` (default `true`).
    pub auto_scale_penalty: bool,
    /// Dual subproblem KKT projected gradient tolerance (default `1e-10`).
    pub dual_tol: f64,
    /// Maximum iterations for the dual subproblem solver (default `200`).
    pub dual_max_iters: usize,
}

impl Default for MmaConfig {
    fn default() -> Self {
        Self {
            asy_init: 0.5,
            asy_incr: 1.2,
            asy_decr: 0.7,
            asy_min_factor: 0.01,
            asy_max_factor: 10.0,
            move_limit: 0.2,
            albefa: 0.1,
            raa0: 1e-5,
            c_penalty: 1000.0,
            d_penalty: 1.0,
            auto_scale_penalty: true,
            dual_tol: 1e-10,
            dual_max_iters: 200,
        }
    }
}

impl MmaConfig {
    /// Validates MMA configuration parameters.
    pub fn validate(&self) -> KernelResult<()> {
        if !self.asy_init.is_finite() || self.asy_init <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("MMA asy_init must be > 0, got {}", self.asy_init),
            ));
        }
        if !self.asy_incr.is_finite() || self.asy_incr < 1.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("MMA asy_incr must be >= 1.0, got {}", self.asy_incr),
            ));
        }
        if !self.asy_decr.is_finite() || !(0.0 < self.asy_decr && self.asy_decr <= 1.0) {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("MMA asy_decr must be in (0, 1], got {}", self.asy_decr),
            ));
        }
        if !self.asy_min_factor.is_finite()
            || !self.asy_max_factor.is_finite()
            || self.asy_min_factor <= 0.0
            || self.asy_min_factor > self.asy_max_factor
        {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                "MMA requires 0 < asy_min_factor <= asy_max_factor",
            ));
        }
        if !self.move_limit.is_finite() || self.move_limit <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("MMA move_limit must be > 0, got {}", self.move_limit),
            ));
        }
        if !self.albefa.is_finite() || !(0.0 < self.albefa && self.albefa < 0.5) {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("MMA albefa must be in (0, 0.5), got {}", self.albefa),
            ));
        }
        if !self.raa0.is_finite() || self.raa0 <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("MMA raa0 must be > 0, got {}", self.raa0),
            ));
        }
        if !self.c_penalty.is_finite() || self.c_penalty <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("MMA c_penalty must be > 0, got {}", self.c_penalty),
            ));
        }
        if !self.d_penalty.is_finite() || self.d_penalty <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("MMA d_penalty must be > 0, got {}", self.d_penalty),
            ));
        }
        if !self.dual_tol.is_finite() || self.dual_tol <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("MMA dual_tol must be > 0, got {}", self.dual_tol),
            ));
        }
        if self.dual_max_iters == 0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                "MMA dual_max_iters must be >= 1",
            ));
        }
        Ok(())
    }
}

/// Evaluation data supplied to one outer iteration of [`MmaOptimizer::step`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MmaStepInput {
    /// Current design point `x^(k)` (length `n`).
    pub x: Vec<f64>,
    /// Box lower bounds `x_min` (length `n`, finite).
    pub x_min: Vec<f64>,
    /// Box upper bounds `x_max` (length `n`, finite).
    pub x_max: Vec<f64>,
    /// Objective value `f_0(x^(k))`.
    pub f0: f64,
    /// Objective gradient `df_0/dx` at `x^(k)` (length `n`).
    pub df0_dx: Vec<f64>,
    /// Inequality constraint values `g_i(x^(k)) <= 0` (length `m`).
    pub g: Vec<f64>,
    /// Inequality constraint gradients `dg_i/dx` (`m` rows, each length `n`).
    pub dg_dx: Vec<Vec<f64>>,
}

/// Output of one outer iteration of [`MmaOptimizer::step`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MmaResult {
    /// Updated design vector `x^(k+1)` (length `n`).
    pub x_next: Vec<f64>,
    /// Optimal non-negative dual Lagrange multipliers `lambda` (length `m`).
    pub lambda: Vec<f64>,
    /// Auxiliary slack variables `y` (length `m`; `0.0` whenever subproblem is feasible).
    pub y_slack: Vec<f64>,
    /// Updated lower moving asymptotes `L^(k)` (length `n`).
    pub lower_asymptotes: Vec<f64>,
    /// Updated upper moving asymptotes `U^(k)` (length `n`).
    pub upper_asymptotes: Vec<f64>,
    /// 1-based outer iteration counter after this step.
    pub outer_iter: usize,
    /// Infinity norm of the design change `||x_next - x||_inf`.
    pub step_norm: f64,
    /// Dual subproblem KKT projected gradient norm.
    pub dual_grad_norm: f64,
    /// Number of dual solver iterations used.
    pub dual_iters: usize,
    /// Whether the dual subproblem converged within `dual_tol`.
    pub dual_converged: bool,
    /// Maximum inequality constraint violation `max(0, max_i g_i(x))` at step input.
    pub max_constraint_violation: f64,
    /// Outer KKT residual infinity norm evaluated at `(x, lambda)`.
    pub kkt_norm: f64,
}

/// Summary returned by [`MmaOptimizer::optimize`] when driving an analytical outer loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MmaRunResult {
    /// Final design vector `x*`.
    pub x: Vec<f64>,
    /// Final objective value `f_0(x*)`.
    pub f0: f64,
    /// Final constraint values `g(x*)`.
    pub g: Vec<f64>,
    /// Final dual multipliers `lambda*`.
    pub lambda: Vec<f64>,
    /// Total outer MMA iterations executed.
    pub iterations: usize,
    /// Final outer KKT residual norm.
    pub kkt_norm: f64,
    /// Final design step infinity norm.
    pub step_norm: f64,
    /// Whether outer stopping tolerance was reached.
    pub converged: bool,
}

/// Svanberg (1987) Method of Moving Asymptotes optimizer (`optim.mma`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MmaOptimizer {
    n: usize,
    m: usize,
    config: MmaConfig,
    outer_iter: usize,
    x_prev1: Vec<f64>,
    x_prev2: Vec<f64>,
    low: Vec<f64>,
    upp: Vec<f64>,
    last_lambda: Vec<f64>,
}

/// Internal convex separable subproblem data for dual evaluation.
struct MmaSubproblem {
    n: usize,
    m: usize,
    low: Vec<f64>,
    upp: Vec<f64>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    p0: Vec<f64>,
    q0: Vec<f64>,
    /// Flattened `m x n` row-major `p_{ij}`.
    p_mat: Vec<f64>,
    /// Flattened `m x n` row-major `q_{ij}`.
    q_mat: Vec<f64>,
    /// Subproblem right-hand sides `b_i` (length `m`).
    b: Vec<f64>,
    /// Effective linear slack penalties `c_i` (length `m`).
    c_pen: Vec<f64>,
    /// Quadratic slack penalties `d_i` (length `m`).
    d_pen: Vec<f64>,
}

impl MmaSubproblem {
    /// Computes exact closed-form primal minimizer `x*(lambda)` and `y*(lambda)`.
    fn primal_from_lambda(&self, lambda: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut x = vec![0.0; self.n];
        for j in 0..self.n {
            if (self.beta[j] - self.alpha[j]).abs() <= 1e-15 {
                x[j] = self.alpha[j];
                continue;
            }
            let mut pj = self.p0[j];
            let mut qj = self.q0[j];
            for i in 0..self.m {
                let li = lambda[i];
                if li > 0.0 {
                    pj += li * self.p_mat[i * self.n + j];
                    qj += li * self.q_mat[i * self.n + j];
                }
            }
            let sp = pj.max(1e-300).sqrt();
            let sq = qj.max(1e-300).sqrt();
            let x_unc = (sp * self.low[j] + sq * self.upp[j]) / (sp + sq);
            x[j] = x_unc.clamp(self.alpha[j], self.beta[j]);
        }

        let mut y = vec![0.0; self.m];
        for i in 0..self.m {
            let excess = lambda[i] - self.c_pen[i];
            y[i] = if excess > 0.0 {
                excess / self.d_pen[i]
            } else {
                0.0
            };
        }
        (x, y)
    }

    /// Evaluates negative dual objective `psi(lambda) = -W(lambda)` and gradient `grad psi(lambda)`.
    fn eval_neg_dual(&self, lambda: &[f64]) -> (f64, Vec<f64>) {
        let (x, y) = self.primal_from_lambda(lambda);

        let mut sum_p0q0 = 0.0;
        let mut g_approx = vec![0.0; self.m];
        for j in 0..self.n {
            let inv_ux = 1.0 / (self.upp[j] - x[j]);
            let inv_xl = 1.0 / (x[j] - self.low[j]);
            sum_p0q0 += self.p0[j] * inv_ux + self.q0[j] * inv_xl;
            for i in 0..self.m {
                g_approx[i] +=
                    self.p_mat[i * self.n + j] * inv_ux + self.q_mat[i * self.n + j] * inv_xl;
            }
        }

        let mut psi = -sum_p0q0;
        let mut grad = vec![0.0; self.m];
        for i in 0..self.m {
            psi += lambda[i] * (self.b[i] - g_approx[i]);
            let excess = (lambda[i] - self.c_pen[i]).max(0.0);
            psi += 0.5 * excess * excess / self.d_pen[i];
            grad[i] = self.b[i] + y[i] - g_approx[i];
        }
        (psi, grad)
    }

    /// Computes exact analytical dual Hessian `nabla^2 psi(lambda)` (row-major `m x m`).
    fn eval_neg_dual_hessian(&self, lambda: &[f64]) -> Vec<f64> {
        let (x, _) = self.primal_from_lambda(lambda);
        let m = self.m;
        let mut h = vec![0.0; m * m];
        let mut df_i = vec![0.0; m];

        for j in 0..self.n {
            // Only strictly interior coordinates contribute to dx*/dlambda
            if x[j] <= self.alpha[j] + 1e-14 || x[j] >= self.beta[j] - 1e-14 {
                continue;
            }
            let ux = self.upp[j] - x[j];
            let xl = x[j] - self.low[j];
            let ux2 = ux * ux;
            let xl2 = xl * xl;
            let ux3 = ux2 * ux;
            let xl3 = xl2 * xl;

            let mut pj = self.p0[j];
            let mut qj = self.q0[j];
            for i in 0..m {
                let li = lambda[i];
                if li > 0.0 {
                    pj += li * self.p_mat[i * self.n + j];
                    qj += li * self.q_mat[i * self.n + j];
                }
                df_i[i] = self.p_mat[i * self.n + j] / ux2 - self.q_mat[i * self.n + j] / xl2;
            }
            let d2_xj = 2.0 * (pj / ux3 + qj / xl3);
            if d2_xj <= 1e-30 {
                continue;
            }
            let inv_d2 = 1.0 / d2_xj;
            for i in 0..m {
                let vi = df_i[i] * inv_d2;
                for k in i..m {
                    h[i * m + k] += vi * df_i[k];
                }
            }
        }

        for i in 0..m {
            if lambda[i] > self.c_pen[i] {
                h[i * m + i] += 1.0 / self.d_pen[i];
            }
            for k in (i + 1)..m {
                h[k * m + i] = h[i * m + k];
            }
        }
        h
    }
}

impl MmaOptimizer {
    /// Creates a new stateful MMA optimizer for `n` design variables and `m` inequality constraints.
    pub fn new(n: usize, m: usize, config: MmaConfig) -> KernelResult<Self> {
        if n == 0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                "MMA requires design dimension n >= 1",
            ));
        }
        config.validate()?;
        Ok(Self {
            n,
            m,
            config,
            outer_iter: 0,
            x_prev1: vec![0.0; n],
            x_prev2: vec![0.0; n],
            low: vec![0.0; n],
            upp: vec![0.0; n],
            last_lambda: vec![1.0; m],
        })
    }

    /// Returns the number of completed outer MMA iterations.
    pub fn outer_iter(&self) -> usize {
        self.outer_iter
    }

    /// Returns the active MMA configuration.
    pub fn config(&self) -> &MmaConfig {
        &self.config
    }

    /// Resets moving-asymptote history and iteration counter to initial state.
    pub fn reset(&mut self) {
        self.outer_iter = 0;
        self.x_prev1.fill(0.0);
        self.x_prev2.fill(0.0);
        self.low.fill(0.0);
        self.upp.fill(0.0);
        self.last_lambda.fill(1.0);
    }

    /// Performs one outer MMA iteration: updates moving asymptotes, builds the strictly
    /// convex separable subproblem, solves the dual over `lambda >= 0`, and returns `x_next`.
    pub fn step(&mut self, input: &MmaStepInput) -> KernelResult<MmaResult> {
        self.validate_input(input)?;
        let n = self.n;
        let m = self.m;

        // 1. Update moving asymptotes L^(k), U^(k)
        self.outer_iter += 1;
        let k_iter = self.outer_iter;
        let mut xmami = vec![0.0; n];
        for j in 0..n {
            let span = input.x_max[j] - input.x_min[j];
            xmami[j] = span.max(1e-5);
            if k_iter <= 2 {
                let d = self.config.asy_init * xmami[j];
                self.low[j] = input.x[j] - d;
                self.upp[j] = input.x[j] + d;
            } else {
                let zzz = (input.x[j] - self.x_prev1[j]) * (self.x_prev1[j] - self.x_prev2[j]);
                let gamma = if zzz > 0.0 {
                    self.config.asy_incr
                } else if zzz < 0.0 {
                    self.config.asy_decr
                } else {
                    1.0
                };
                let d_low = (gamma * (self.x_prev1[j] - self.low[j])).clamp(
                    self.config.asy_min_factor * xmami[j],
                    self.config.asy_max_factor * xmami[j],
                );
                let d_upp = (gamma * (self.upp[j] - self.x_prev1[j])).clamp(
                    self.config.asy_min_factor * xmami[j],
                    self.config.asy_max_factor * xmami[j],
                );
                self.low[j] = input.x[j] - d_low;
                self.upp[j] = input.x[j] + d_upp;
            }
        }

        // 2. Compute subproblem box bounds [alpha_j, beta_j] incorporating move limits
        let mut alpha = vec![0.0; n];
        let mut beta = vec![0.0; n];
        for j in 0..n {
            let span = input.x_max[j] - input.x_min[j];
            if span <= 1e-15 {
                alpha[j] = input.x_min[j];
                beta[j] = input.x_min[j];
                continue;
            }
            let a1 = self.low[j] + self.config.albefa * (input.x[j] - self.low[j]);
            let a2 = input.x[j] - self.config.move_limit * span;
            let b1 = self.upp[j] - self.config.albefa * (self.upp[j] - input.x[j]);
            let b2 = input.x[j] + self.config.move_limit * span;
            alpha[j] = input.x_min[j].max(a1).max(a2);
            beta[j] = input.x_max[j].min(b1).min(b2);
            if alpha[j] > beta[j] {
                let mid = input.x[j].clamp(input.x_min[j], input.x_max[j]);
                alpha[j] = mid;
                beta[j] = mid;
            }
        }

        // 3. Construct strictly convex separable approximating functions p_ij, q_ij, b_i
        let mut p0 = vec![0.0; n];
        let mut q0 = vec![0.0; n];
        let mut df0_inf = 0.0_f64;
        for j in 0..n {
            let g0 = input.df0_dx[j];
            df0_inf = df0_inf.max(g0.abs());
            let gp = g0.max(0.0);
            let gm = (-g0).max(0.0);
            let ux = self.upp[j] - input.x[j];
            let xl = input.x[j] - self.low[j];
            let reg = 0.001 * (gp + gm) + self.config.raa0 / xmami[j];
            p0[j] = ux * ux * (gp + reg);
            q0[j] = xl * xl * (gm + reg);
        }

        let mut p_mat = vec![0.0; m * n];
        let mut q_mat = vec![0.0; m * n];
        let mut b = vec![0.0; m];
        let mut c_pen = vec![self.config.c_penalty; m];
        let d_pen = vec![self.config.d_penalty; m];

        for i in 0..m {
            let mut bi = -input.g[i];
            let mut dgi_inf = 0.0_f64;
            for j in 0..n {
                let gi = input.dg_dx[i][j];
                dgi_inf = dgi_inf.max(gi.abs());
                let gp = gi.max(0.0);
                let gm = (-gi).max(0.0);
                let ux = self.upp[j] - input.x[j];
                let xl = input.x[j] - self.low[j];
                let reg = 0.001 * (gp + gm) + self.config.raa0 / xmami[j];
                let pij = ux * ux * (gp + reg);
                let qij = xl * xl * (gm + reg);
                p_mat[i * n + j] = pij;
                q_mat[i * n + j] = qij;
                bi += pij / ux + qij / xl;
            }
            b[i] = bi;
            if self.config.auto_scale_penalty && dgi_inf > 1e-15 {
                let est = 1000.0 * (df0_inf / dgi_inf);
                if est.is_finite() && est > c_pen[i] {
                    c_pen[i] = est.min(1e12);
                }
            }
        }

        let sub = MmaSubproblem {
            n,
            m,
            low: self.low.clone(),
            upp: self.upp.clone(),
            alpha,
            beta,
            p0,
            q0,
            p_mat,
            q_mat,
            b,
            c_pen,
            d_pen,
        };

        // 4. Solve dual subproblem min_{lambda >= 0} psi(lambda)
        let (lambda, dual_grad_norm, dual_iters, dual_converged) = if m == 0 {
            (Vec::new(), 0.0, 0, true)
        } else {
            self.solve_dual(&sub)?
        };

        let (x_next, y_slack) = sub.primal_from_lambda(&lambda);

        // 5. Compute step norm, constraint violation, and outer KKT residual
        let step_norm = (0..n)
            .map(|j| (x_next[j] - input.x[j]).abs())
            .fold(0.0_f64, f64::max);
        let max_constraint_violation = input.g.iter().copied().fold(0.0_f64, f64::max);
        let kkt_norm = compute_outer_kkt_norm(input, &lambda);

        // 6. Shift iterate history for next moving-asymptote update
        self.x_prev2 = std::mem::replace(&mut self.x_prev1, input.x.clone());
        self.last_lambda = lambda.clone();

        Ok(MmaResult {
            x_next,
            lambda,
            y_slack,
            lower_asymptotes: self.low.clone(),
            upper_asymptotes: self.upp.clone(),
            outer_iter: k_iter,
            step_norm,
            dual_grad_norm,
            dual_iters,
            dual_converged,
            max_constraint_violation,
            kkt_norm,
        })
    }

    /// Drives an outer MMA loop until `step_norm <= step_tol` and `kkt_norm <= kkt_tol`
    /// (with constraint satisfaction) or `max_outer_iters` is reached.
    #[allow(clippy::too_many_arguments)]
    pub fn optimize<F>(
        &mut self,
        x0: &[f64],
        x_min: &[f64],
        x_max: &[f64],
        max_outer_iters: usize,
        step_tol: f64,
        kkt_tol: f64,
        mut eval_fn: F,
    ) -> KernelResult<MmaRunResult>
    where
        F: FnMut(&[f64]) -> KernelResult<(f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>)>,
    {
        if x0.len() != self.n || x_min.len() != self.n || x_max.len() != self.n {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                "MMA optimize dimension mismatch",
            ));
        }
        let mut x: Vec<f64> = (0..self.n)
            .map(|j| x0[j].clamp(x_min[j], x_max[j]))
            .collect();
        let mut last_lambda = vec![0.0; self.m];
        let mut last_kkt = f64::INFINITY;
        let mut last_step = f64::INFINITY;
        let mut iters = 0usize;
        let mut converged = false;

        for iter in 1..=max_outer_iters {
            let (f0, df0_dx, g, dg_dx) = eval_fn(&x)?;
            let input = MmaStepInput {
                x: x.clone(),
                x_min: x_min.to_vec(),
                x_max: x_max.to_vec(),
                f0,
                df0_dx,
                g: g.clone(),
                dg_dx,
            };
            let res = self.step(&input)?;
            x = res.x_next;
            last_lambda = res.lambda;
            last_kkt = res.kkt_norm;
            last_step = res.step_norm;
            iters = iter;

            let max_v = g.iter().copied().fold(0.0_f64, f64::max);
            if last_step <= step_tol && last_kkt <= kkt_tol && max_v <= kkt_tol.max(1e-6) {
                converged = true;
                break;
            }
        }

        // Final evaluation at converged x
        let (f0_fin, _, g_fin, _) = eval_fn(&x)?;

        Ok(MmaRunResult {
            x,
            f0: f0_fin,
            g: g_fin,
            lambda: last_lambda,
            iterations: iters,
            kkt_norm: last_kkt,
            step_norm: last_step,
            converged,
        })
    }

    fn validate_input(&self, input: &MmaStepInput) -> KernelResult<()> {
        if input.x.len() != self.n
            || input.x_min.len() != self.n
            || input.x_max.len() != self.n
            || input.df0_dx.len() != self.n
        {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "MMA variable dimension mismatch: expected n={}, got x={}, x_min={}, x_max={}, df0={}",
                    self.n,
                    input.x.len(),
                    input.x_min.len(),
                    input.x_max.len(),
                    input.df0_dx.len()
                ),
            ));
        }
        if input.g.len() != self.m || input.dg_dx.len() != self.m {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "MMA constraint dimension mismatch: expected m={}, got g={}, dg={}",
                    self.m,
                    input.g.len(),
                    input.dg_dx.len()
                ),
            ));
        }
        if !input.f0.is_finite()
            || input.x.iter().any(|v| !v.is_finite())
            || input.x_min.iter().any(|v| !v.is_finite())
            || input.x_max.iter().any(|v| !v.is_finite())
            || input.df0_dx.iter().any(|v| !v.is_finite())
            || input.g.iter().any(|v| !v.is_finite())
        {
            return Err(optim_err(
                ErrorCode::NUMERICAL_FAILURE,
                "MMA step input contains non-finite values",
            ));
        }
        for j in 0..self.n {
            if input.x_min[j] > input.x_max[j] {
                return Err(optim_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "MMA lower bound exceeds upper bound at j={j}: {} > {}",
                        input.x_min[j], input.x_max[j]
                    ),
                ));
            }
        }
        for (i, row) in input.dg_dx.iter().enumerate() {
            if row.len() != self.n || row.iter().any(|v| !v.is_finite()) {
                return Err(optim_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("MMA constraint gradient row {i} has wrong length or non-finite entry"),
                ));
            }
        }
        Ok(())
    }

    /// Solves the dual subproblem `min_{lambda >= 0} psi(lambda)` via L-BFGS-B, followed by
    /// optional safeguarded projected Newton polish for small `m` to guarantee tight KKT accuracy.
    fn solve_dual(&self, sub: &MmaSubproblem) -> KernelResult<(Vec<f64>, f64, usize, bool)> {
        let m = sub.m;
        let lower = vec![0.0; m];
        let upper = vec![f64::INFINITY; m];

        // Warm-start from previous multipliers, clipped strictly non-negative
        let lam0: Vec<f64> = self
            .last_lambda
            .iter()
            .map(|&v| if v.is_finite() && v >= 0.0 { v } else { 1.0 })
            .collect();

        let lbfgsb = LbfgsbOptimizer::new(LbfgsbConfig {
            memory: m.clamp(5, 15),
            max_iters: self.config.dual_max_iters,
            grad_tol: self.config.dual_tol,
            f_tol: 0.0,
            c1: 1e-4,
            c2: 0.9,
            max_ls_evals: 30,
            record_history: false,
        })?;

        let res = lbfgsb.minimize(&lam0, &lower, &upper, |lam| Ok(sub.eval_neg_dual(lam)))?;
        let mut lam = res.x;
        let mut gnorm = res.grad_norm;
        let mut iters = res.iterations;

        // Projected damped Newton polish when m is modest and L-BFGS-B has not yet hit dual_tol
        if gnorm > self.config.dual_tol && m <= 64 {
            let (mut f_cur, mut g_cur) = sub.eval_neg_dual(&lam);
            for _ in 0..30 {
                gnorm = projected_gradient_norm(&lam, &g_cur, &lower, &upper);
                if gnorm <= self.config.dual_tol {
                    break;
                }
                let h = sub.eval_neg_dual_hessian(&lam);
                // Free dual coordinates (not pinned at 0 with positive gradient)
                let free: Vec<usize> = (0..m)
                    .filter(|&i| !(lam[i] <= 1e-15 && g_cur[i] > 0.0))
                    .collect();
                if free.is_empty() {
                    break;
                }
                let nf = free.len();
                let mut hf = vec![0.0; nf * nf];
                let mut rhs = vec![0.0; nf];
                for a in 0..nf {
                    rhs[a] = -g_cur[free[a]];
                    for b in 0..nf {
                        hf[a * nf + b] = h[free[a] * m + free[b]];
                    }
                    hf[a * nf + a] += 1e-12;
                }
                let step_f = match solve_small_dense(&hf, &rhs, nf) {
                    Some(s) => s,
                    None => break,
                };
                let mut dir = vec![0.0; m];
                for (a, &i) in free.iter().enumerate() {
                    dir[i] = step_f[a];
                }
                // Projected Armijo backtracking
                let mut step = 1.0;
                let mut improved = false;
                for _ in 0..25 {
                    let cand: Vec<f64> = (0..m).map(|i| (lam[i] + step * dir[i]).max(0.0)).collect();
                    let (f_cand, g_cand) = sub.eval_neg_dual(&cand);
                    if f_cand <= f_cur {
                        lam = cand;
                        f_cur = f_cand;
                        g_cur = g_cand;
                        iters += 1;
                        improved = true;
                        break;
                    }
                    step *= 0.5;
                }
                if !improved {
                    break;
                }
            }
            gnorm = projected_gradient_norm(&lam, &g_cur, &lower, &upper);
        }

        let converged = gnorm <= self.config.dual_tol;
        Ok((lam, gnorm, iters, converged))
    }
}

/// Computes the outer KKT residual infinity norm at `(x, lambda)`:
/// `max( ||P(x - grad_x L(x, lambda)) - x||_inf, max_i max(0, g_i(x)), max_i |lambda_i * g_i(x)| )`.
fn compute_outer_kkt_norm(input: &MmaStepInput, lambda: &[f64]) -> f64 {
    let n = input.x.len();
    let m = input.g.len();
    let mut grad_l = input.df0_dx.clone();
    for i in 0..m {
        let li = lambda[i];
        if li != 0.0 {
            for j in 0..n {
                grad_l[j] += li * input.dg_dx[i][j];
            }
        }
    }
    let mut kkt = projected_gradient_norm(&input.x, &grad_l, &input.x_min, &input.x_max);
    for i in 0..m {
        let prim_viol = input.g[i].max(0.0);
        let comp_slack = (lambda[i] * input.g[i]).abs();
        kkt = kkt.max(prim_viol).max(comp_slack);
    }
    kkt
}

/// Pure-L2 derivative-free scalar objective callback `x -> f(x)`.
pub trait ScalarObjective: Send + Sync {
    /// Evaluates the scalar objective value `f(x)` at `x`.
    fn eval(&self, x: &[f64]) -> KernelResult<f64>;
}

/// Per-iteration telemetry snapshot emitted by derivative-free optimizers
/// ([`NelderMeadOptimizer`] and [`PowellOptimizer`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DerivativeFreeIterRecord {
    /// Outer iteration / cycle index.
    pub iter: usize,
    /// Best objective value found at this iteration.
    pub f_best: f64,
    /// Simplex vertex diameter or outer step infinity norm.
    pub x_spread: f64,
    /// Objective value spread or cycle decrease.
    pub f_spread: f64,
}

/// Result returned by [`NelderMeadOptimizer::minimize`] and [`PowellOptimizer::minimize`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DerivativeFreeResult {
    /// Best feasible design vector `x*`.
    pub x: Vec<f64>,
    /// Final objective value `f(x*)`.
    pub f_val: f64,
    /// Completed outer iterations / cycles.
    pub iterations: usize,
    /// Total scalar objective evaluations performed.
    pub func_evals: usize,
    /// Whether convergence tolerances (`x_tol` and `f_tol`) were satisfied.
    pub converged: bool,
    /// Final simplex diameter or outer step infinity norm.
    pub x_spread: f64,
    /// Final objective spread or cycle decrease.
    pub f_spread: f64,
    /// Optional per-iteration convergence history.
    pub history: Vec<DerivativeFreeIterRecord>,
}

fn validate_box_inputs(x0: &[f64], lower: &[f64], upper: &[f64]) -> KernelResult<Vec<f64>> {
    let n = x0.len();
    if n == 0 {
        return Err(optim_err(
            ErrorCode::INVALID_ARGUMENT,
            "Optimizer requires dimension n >= 1",
        ));
    }
    if lower.len() != n || upper.len() != n {
        return Err(optim_err(
            ErrorCode::INVALID_ARGUMENT,
            format!(
                "Box-bound dimension mismatch: x0={}, lower={}, upper={}",
                n,
                lower.len(),
                upper.len()
            ),
        ));
    }
    let mut x_proj = Vec::with_capacity(n);
    for i in 0..n {
        if !x0[i].is_finite() || lower[i].is_nan() || upper[i].is_nan() {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Non-finite or NaN initial point/bound at index {i}"),
            ));
        }
        if lower[i] > upper[i] {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Lower bound exceeds upper bound at index {i}: {} > {}",
                    lower[i], upper[i]
                ),
            ));
        }
        x_proj.push(x0[i].clamp(lower[i], upper[i]));
    }
    Ok(x_proj)
}

#[inline]
fn project_box_inplace(x: &mut [f64], lower: &[f64], upper: &[f64]) {
    for i in 0..x.len() {
        x[i] = x[i].clamp(lower[i], upper[i]);
    }
}

// ============================================================================
// Nelder-Mead Simplex Optimizer (Box-Constrained, Gao-Han Adaptive)
// ============================================================================

/// Configuration for [`NelderMeadOptimizer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NelderMeadConfig {
    /// Maximum simplex iterations. Default: `2000`.
    pub max_iters: usize,
    /// Maximum scalar objective evaluations. Default: `10_000`.
    pub max_evals: usize,
    /// Convergence tolerance on simplex vertex diameter `max_i ||v_i - v_0||_inf`. Default: `1e-8`.
    pub x_tol: f64,
    /// Convergence tolerance on simplex objective spread `|f_worst - f_best|`. Default: `1e-10`.
    pub f_tol: f64,
    /// Relative/absolute initial simplex edge length scale. Default: `0.05`.
    pub initial_step: f64,
    /// Reflection coefficient `alpha > 0`. Default: `1.0`.
    pub alpha: f64,
    /// Expansion coefficient `gamma > 1`. Default: `2.0`.
    pub gamma: f64,
    /// Contraction coefficient `0 < rho < 1`. Default: `0.5`.
    pub rho: f64,
    /// Shrink coefficient `0 < sigma < 1`. Default: `0.5`.
    pub sigma: f64,
    /// Enable Gao & Han (2012) dimension-adaptive coefficients for `n_free > 2`. Default: `true`.
    pub adaptive: bool,
    /// Whether to record per-iteration history. Default: `true`.
    pub record_history: bool,
}

impl Default for NelderMeadConfig {
    fn default() -> Self {
        Self {
            max_iters: 2000,
            max_evals: 10_000,
            x_tol: 1e-8,
            f_tol: 1e-10,
            initial_step: 0.05,
            alpha: 1.0,
            gamma: 2.0,
            rho: 0.5,
            sigma: 0.5,
            adaptive: true,
            record_history: true,
        }
    }
}

impl NelderMeadConfig {
    /// Validates Nelder-Mead configuration invariants.
    pub fn validate(&self) -> KernelResult<()> {
        if self.max_iters == 0 || self.max_evals == 0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                "Nelder-Mead max_iters and max_evals must be >= 1",
            ));
        }
        if !self.x_tol.is_finite() || self.x_tol <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Nelder-Mead x_tol must be finite and > 0, got {}", self.x_tol),
            ));
        }
        if !self.f_tol.is_finite() || self.f_tol <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Nelder-Mead f_tol must be finite and > 0, got {}", self.f_tol),
            ));
        }
        if !self.initial_step.is_finite() || self.initial_step <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Nelder-Mead initial_step must be finite and > 0, got {}",
                    self.initial_step
                ),
            ));
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Nelder-Mead alpha must be > 0, got {}", self.alpha),
            ));
        }
        if !self.gamma.is_finite() || self.gamma <= 1.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Nelder-Mead gamma must be > 1, got {}", self.gamma),
            ));
        }
        if !self.rho.is_finite() || !(0.0 < self.rho && self.rho < 1.0) {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Nelder-Mead rho must be in (0, 1), got {}", self.rho),
            ));
        }
        if !self.sigma.is_finite() || !(0.0 < self.sigma && self.sigma < 1.0) {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Nelder-Mead sigma must be in (0, 1), got {}", self.sigma),
            ));
        }
        Ok(())
    }
}

/// Derivative-free Nelder-Mead Simplex optimizer (`optim.nelder_mead`) with box-bound projection.
#[derive(Debug, Clone)]
pub struct NelderMeadOptimizer {
    config: NelderMeadConfig,
}

impl Default for NelderMeadOptimizer {
    fn default() -> Self {
        Self {
            config: NelderMeadConfig::default(),
        }
    }
}

impl NelderMeadOptimizer {
    /// Creates a validated [`NelderMeadOptimizer`].
    pub fn new(config: NelderMeadConfig) -> KernelResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> &NelderMeadConfig {
        &self.config
    }

    /// Minimizes an unconstrained scalar objective `eval_fn(x) -> f(x)`.
    pub fn minimize_unconstrained<F>(
        &self,
        x0: &[f64],
        eval_fn: F,
    ) -> KernelResult<DerivativeFreeResult>
    where
        F: FnMut(&[f64]) -> KernelResult<f64>,
    {
        let lower = vec![f64::NEG_INFINITY; x0.len()];
        let upper = vec![f64::INFINITY; x0.len()];
        self.minimize(x0, &lower, &upper, eval_fn)
    }

    /// Minimizes a [`ScalarObjective`] subject to box bounds `lower <= x <= upper`.
    pub fn minimize_objective(
        &self,
        x0: &[f64],
        lower: &[f64],
        upper: &[f64],
        obj: &dyn ScalarObjective,
    ) -> KernelResult<DerivativeFreeResult> {
        self.minimize(x0, lower, upper, |x| obj.eval(x))
    }

    /// Minimizes `eval_fn(x) -> f(x)` subject to box bounds `lower <= x <= upper`.
    pub fn minimize<F>(
        &self,
        x0: &[f64],
        lower: &[f64],
        upper: &[f64],
        mut eval_fn: F,
    ) -> KernelResult<DerivativeFreeResult>
    where
        F: FnMut(&[f64]) -> KernelResult<f64>,
    {
        let x_init = validate_box_inputs(x0, lower, upper)?;
        let n = x_init.len();
        let free: Vec<usize> = (0..n).filter(|&i| upper[i] - lower[i] > 1e-15).collect();
        let nf = free.len();

        let mut func_evals = 0usize;
        let eval_checked = |x: &[f64],
                            eval_fn: &mut F,
                            func_evals: &mut usize|
         -> KernelResult<f64> {
            *func_evals += 1;
            let val = eval_fn(x)?;
            if !val.is_finite() {
                return Err(optim_err(
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("Nelder-Mead objective returned non-finite value {val}"),
                ));
            }
            Ok(val)
        };

        let f0 = eval_checked(&x_init, &mut eval_fn, &mut func_evals)?;
        if nf == 0 {
            let mut history = Vec::new();
            if self.config.record_history {
                history.push(DerivativeFreeIterRecord {
                    iter: 0,
                    f_best: f0,
                    x_spread: 0.0,
                    f_spread: 0.0,
                });
            }
            return Ok(DerivativeFreeResult {
                x: x_init,
                f_val: f0,
                iterations: 0,
                func_evals,
                converged: true,
                x_spread: 0.0,
                f_spread: 0.0,
                history,
            });
        }

        // Build non-degenerate initial simplex of (nf + 1) feasible vertices.
        let mut verts: Vec<Vec<f64>> = Vec::with_capacity(nf + 1);
        let mut fvals: Vec<f64> = Vec::with_capacity(nf + 1);
        verts.push(x_init.clone());
        fvals.push(f0);

        for &idx in &free {
            let mut v = x_init.clone();
            let base = if v[idx].abs() > 1e-3 {
                self.config.initial_step * v[idx].abs()
            } else {
                self.config.initial_step
            };
            let span = upper[idx] - lower[idx];
            let step = if span.is_finite() {
                base.min(0.5 * span)
            } else {
                base
            };
            if v[idx] + step <= upper[idx] {
                v[idx] += step;
            } else if v[idx] - step >= lower[idx] {
                v[idx] -= step;
            } else {
                let d_hi = (upper[idx] - v[idx]).abs();
                let d_lo = (v[idx] - lower[idx]).abs();
                v[idx] = if d_hi >= d_lo { upper[idx] } else { lower[idx] };
            }
            let fv = eval_checked(&v, &mut eval_fn, &mut func_evals)?;
            verts.push(v);
            fvals.push(fv);
        }

        // Gao & Han (2012) dimension-adaptive coefficients for nf > 2.
        let (alpha, gamma, rho, sigma) = if self.config.adaptive && nf > 2 {
            let dnf = nf as f64;
            (1.0, 1.0 + 2.0 / dnf, 0.75 - 0.5 / dnf, 1.0 - 1.0 / dnf)
        } else {
            (
                self.config.alpha,
                self.config.gamma,
                self.config.rho,
                self.config.sigma,
            )
        };

        let mut order: Vec<usize> = (0..=nf).collect();
        let mut centroid = vec![0.0; n];
        let mut trial = vec![0.0; n];
        let mut trial2 = vec![0.0; n];
        let mut history = Vec::new();
        let mut converged = false;
        let mut iterations = 0usize;
        let mut x_spread = f64::INFINITY;
        let mut f_spread = f64::INFINITY;

        for iter in 0..=self.config.max_iters {
            order.sort_by(|&a, &b| fvals[a].total_cmp(&fvals[b]));
            let best = order[0];
            let second_worst = order[nf - 1];
            let worst = order[nf];

            f_spread = (fvals[worst] - fvals[best]).abs();
            x_spread = 0.0_f64;
            for &vi in &order[1..] {
                for &idx in &free {
                    x_spread = x_spread.max((verts[vi][idx] - verts[best][idx]).abs());
                }
            }

            if self.config.record_history {
                history.push(DerivativeFreeIterRecord {
                    iter,
                    f_best: fvals[best],
                    x_spread,
                    f_spread,
                });
            }

            if x_spread <= self.config.x_tol && f_spread <= self.config.f_tol {
                converged = true;
                iterations = iter;
                break;
            }
            if iter == self.config.max_iters || func_evals >= self.config.max_evals {
                iterations = iter;
                break;
            }

            // Centroid of the nf best vertices
            centroid.fill(0.0);
            for &vi in &order[..nf] {
                for i in 0..n {
                    centroid[i] += verts[vi][i];
                }
            }
            let inv_nf = 1.0 / (nf as f64);
            for c in &mut centroid {
                *c *= inv_nf;
            }

            // Reflection
            for i in 0..n {
                trial[i] = centroid[i] + alpha * (centroid[i] - verts[worst][i]);
            }
            project_box_inplace(&mut trial, lower, upper);
            let f_r = eval_checked(&trial, &mut eval_fn, &mut func_evals)?;

            if f_r < fvals[best] {
                // Expansion
                if func_evals < self.config.max_evals {
                    for i in 0..n {
                        trial2[i] = centroid[i] + gamma * (trial[i] - centroid[i]);
                    }
                    project_box_inplace(&mut trial2, lower, upper);
                    let f_e = eval_checked(&trial2, &mut eval_fn, &mut func_evals)?;
                    if f_e < f_r {
                        verts[worst].copy_from_slice(&trial2);
                        fvals[worst] = f_e;
                    } else {
                        verts[worst].copy_from_slice(&trial);
                        fvals[worst] = f_r;
                    }
                } else {
                    verts[worst].copy_from_slice(&trial);
                    fvals[worst] = f_r;
                }
            } else if f_r < fvals[second_worst] {
                verts[worst].copy_from_slice(&trial);
                fvals[worst] = f_r;
            } else {
                // Outside or inside contraction
                let mut do_shrink = true;
                if func_evals < self.config.max_evals {
                    if f_r < fvals[worst] {
                        // Outside contraction
                        for i in 0..n {
                            trial2[i] = centroid[i] + rho * (trial[i] - centroid[i]);
                        }
                        project_box_inplace(&mut trial2, lower, upper);
                        let f_c = eval_checked(&trial2, &mut eval_fn, &mut func_evals)?;
                        if f_c <= f_r {
                            verts[worst].copy_from_slice(&trial2);
                            fvals[worst] = f_c;
                            do_shrink = false;
                        }
                    } else {
                        // Inside contraction
                        for i in 0..n {
                            trial2[i] = centroid[i] - rho * (centroid[i] - verts[worst][i]);
                        }
                        project_box_inplace(&mut trial2, lower, upper);
                        let f_c = eval_checked(&trial2, &mut eval_fn, &mut func_evals)?;
                        if f_c < fvals[worst] {
                            verts[worst].copy_from_slice(&trial2);
                            fvals[worst] = f_c;
                            do_shrink = false;
                        }
                    }
                }
                if do_shrink {
                    let best_coords = verts[best].clone();
                    for &vi in &order[1..] {
                        if func_evals >= self.config.max_evals {
                            break;
                        }
                        for i in 0..n {
                            verts[vi][i] = best_coords[i] + sigma * (verts[vi][i] - best_coords[i]);
                        }
                        project_box_inplace(&mut verts[vi], lower, upper);
                        fvals[vi] = eval_checked(&verts[vi], &mut eval_fn, &mut func_evals)?;
                    }
                }
            }
            iterations = iter + 1;
        }

        order.sort_by(|&a, &b| fvals[a].total_cmp(&fvals[b]));
        let best = order[0];
        Ok(DerivativeFreeResult {
            x: verts[best].clone(),
            f_val: fvals[best],
            iterations,
            func_evals,
            converged,
            x_spread,
            f_spread,
            history,
        })
    }
}

// ============================================================================
// Powell Conjugate Direction Optimizer (Box-Constrained + Bounded Brent 1D)
// ============================================================================

/// Configuration for [`PowellOptimizer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PowellConfig {
    /// Maximum outer direction-set cycles. Default: `500`.
    pub max_iters: usize,
    /// Maximum scalar objective evaluations. Default: `20_000`.
    pub max_evals: usize,
    /// Outer step infinity-norm convergence tolerance. Default: `1e-8`.
    pub x_tol: f64,
    /// Outer function-decrease convergence tolerance. Default: `1e-10`.
    pub f_tol: f64,
    /// 1D Brent line-search bracket tolerance. Default: `1e-9`.
    pub line_tol: f64,
    /// Maximum 1D Brent line-search iterations per direction. Default: `80`.
    pub max_line_iters: usize,
    /// Whether to record per-cycle history. Default: `true`.
    pub record_history: bool,
}

impl Default for PowellConfig {
    fn default() -> Self {
        Self {
            max_iters: 500,
            max_evals: 20_000,
            x_tol: 1e-8,
            f_tol: 1e-10,
            line_tol: 1e-9,
            max_line_iters: 80,
            record_history: true,
        }
    }
}

impl PowellConfig {
    /// Validates Powell optimizer configuration invariants.
    pub fn validate(&self) -> KernelResult<()> {
        if self.max_iters == 0 || self.max_evals == 0 || self.max_line_iters == 0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                "Powell max_iters, max_evals, and max_line_iters must be >= 1",
            ));
        }
        if !self.x_tol.is_finite() || self.x_tol <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Powell x_tol must be finite and > 0, got {}", self.x_tol),
            ));
        }
        if !self.f_tol.is_finite() || self.f_tol <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Powell f_tol must be finite and > 0, got {}", self.f_tol),
            ));
        }
        if !self.line_tol.is_finite() || self.line_tol <= 0.0 {
            return Err(optim_err(
                ErrorCode::INVALID_ARGUMENT,
                format!("Powell line_tol must be finite and > 0, got {}", self.line_tol),
            ));
        }
        Ok(())
    }
}

/// Computes the feasible 1D segment `[t_min, t_max]` such that `lower <= x + t * dir <= upper`.
fn feasible_line_segment(x: &[f64], dir: &[f64], lower: &[f64], upper: &[f64]) -> (f64, f64) {
    let mut t_min = f64::NEG_INFINITY;
    let mut t_max = f64::INFINITY;
    for i in 0..x.len() {
        let di = dir[i];
        if di > 1e-15 {
            if lower[i].is_finite() {
                t_min = t_min.max((lower[i] - x[i]) / di);
            }
            if upper[i].is_finite() {
                t_max = t_max.min((upper[i] - x[i]) / di);
            }
        } else if di < -1e-15 {
            if upper[i].is_finite() {
                t_min = t_min.max((upper[i] - x[i]) / di);
            }
            if lower[i].is_finite() {
                t_max = t_max.min((lower[i] - x[i]) / di);
            }
        }
    }
    if t_min > 0.0 {
        t_min = 0.0;
    }
    if t_max < 0.0 {
        t_max = 0.0;
    }
    (t_min, t_max)
}

/// Derivative-free Powell Conjugate Direction optimizer (`optim.powell`) with box-bound projection
/// and bounded Brent 1D line search.
#[derive(Debug, Clone)]
pub struct PowellOptimizer {
    config: PowellConfig,
}

impl Default for PowellOptimizer {
    fn default() -> Self {
        Self {
            config: PowellConfig::default(),
        }
    }
}

impl PowellOptimizer {
    /// Creates a validated [`PowellOptimizer`].
    pub fn new(config: PowellConfig) -> KernelResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> &PowellConfig {
        &self.config
    }

    /// Minimizes an unconstrained scalar objective `eval_fn(x) -> f(x)`.
    pub fn minimize_unconstrained<F>(
        &self,
        x0: &[f64],
        eval_fn: F,
    ) -> KernelResult<DerivativeFreeResult>
    where
        F: FnMut(&[f64]) -> KernelResult<f64>,
    {
        let lower = vec![f64::NEG_INFINITY; x0.len()];
        let upper = vec![f64::INFINITY; x0.len()];
        self.minimize(x0, &lower, &upper, eval_fn)
    }

    /// Minimizes a [`ScalarObjective`] subject to box bounds `lower <= x <= upper`.
    pub fn minimize_objective(
        &self,
        x0: &[f64],
        lower: &[f64],
        upper: &[f64],
        obj: &dyn ScalarObjective,
    ) -> KernelResult<DerivativeFreeResult> {
        self.minimize(x0, lower, upper, |x| obj.eval(x))
    }

    /// Minimizes `eval_fn(x) -> f(x)` subject to box bounds `lower <= x <= upper`.
    pub fn minimize<F>(
        &self,
        x0: &[f64],
        lower: &[f64],
        upper: &[f64],
        mut eval_fn: F,
    ) -> KernelResult<DerivativeFreeResult>
    where
        F: FnMut(&[f64]) -> KernelResult<f64>,
    {
        let mut x = validate_box_inputs(x0, lower, upper)?;
        let n = x.len();
        let free: Vec<usize> = (0..n).filter(|&i| upper[i] - lower[i] > 1e-15).collect();
        let nf = free.len();

        let mut func_evals = 0usize;
        let eval_point = |pt: &[f64],
                          eval_fn: &mut F,
                          func_evals: &mut usize|
         -> KernelResult<f64> {
            *func_evals += 1;
            let v = eval_fn(pt)?;
            if !v.is_finite() {
                return Err(optim_err(
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("Powell objective returned non-finite value {v}"),
                ));
            }
            Ok(v)
        };

        let mut f_cur = eval_point(&x, &mut eval_fn, &mut func_evals)?;
        if nf == 0 {
            let mut history = Vec::new();
            if self.config.record_history {
                history.push(DerivativeFreeIterRecord {
                    iter: 0,
                    f_best: f_cur,
                    x_spread: 0.0,
                    f_spread: 0.0,
                });
            }
            return Ok(DerivativeFreeResult {
                x,
                f_val: f_cur,
                iterations: 0,
                func_evals,
                converged: true,
                x_spread: 0.0,
                f_spread: 0.0,
                history,
            });
        }

        // Initialize canonical coordinate basis for free variables.
        let mut dirs: Vec<Vec<f64>> = free
            .iter()
            .map(|&idx| {
                let mut d = vec![0.0; n];
                d[idx] = 1.0;
                d
            })
            .collect();

        let mut scratch = vec![0.0; n];
        let mut history = Vec::new();
        if self.config.record_history {
            history.push(DerivativeFreeIterRecord {
                iter: 0,
                f_best: f_cur,
                x_spread: f64::INFINITY,
                f_spread: f64::INFINITY,
            });
        }

        let mut converged = false;
        let mut iterations = 0usize;
        let mut last_step = f64::INFINITY;
        let mut last_df = f64::INFINITY;

        for iter in 1..=self.config.max_iters {
            let x_start = x.clone();
            let f_start = f_cur;
            let mut i_big = 0usize;
            let mut delta_max = 0.0_f64;

            for i in 0..nf {
                if func_evals >= self.config.max_evals {
                    break;
                }
                let f_before = f_cur;
                let (t_opt, f_opt) = self.line_search_1d(
                    &x,
                    f_cur,
                    &dirs[i],
                    lower,
                    upper,
                    &mut scratch,
                    &mut eval_fn,
                    &mut func_evals,
                )?;
                if f_opt < f_cur {
                    for k in 0..n {
                        x[k] = (x[k] + t_opt * dirs[i][k]).clamp(lower[k], upper[k]);
                    }
                    f_cur = f_opt;
                }
                let dec = f_before - f_cur;
                if dec > delta_max {
                    delta_max = dec;
                    i_big = i;
                }
            }

            let step_inf = (0..n)
                .map(|k| (x[k] - x_start[k]).abs())
                .fold(0.0_f64, f64::max);
            let df = (f_start - f_cur).abs();
            last_step = step_inf;
            last_df = df;
            iterations = iter;

            if self.config.record_history {
                history.push(DerivativeFreeIterRecord {
                    iter,
                    f_best: f_cur,
                    x_spread: step_inf,
                    f_spread: df,
                });
            }

            let f_thresh = self.config.f_tol * (f_start.abs() + f_cur.abs()).max(1.0);
            if df <= f_thresh && step_inf <= self.config.x_tol {
                converged = true;
                break;
            }
            if func_evals >= self.config.max_evals {
                break;
            }

            // Conjugate direction extrapolation & Modified Powell replacement test
            let mut d_ext = vec![0.0; n];
            let mut d_norm_sq = 0.0;
            for k in 0..n {
                d_ext[k] = x[k] - x_start[k];
                d_norm_sq += d_ext[k] * d_ext[k];
            }
            let d_norm = d_norm_sq.sqrt();
            if d_norm > 1e-14 {
                for k in 0..n {
                    scratch[k] = (2.0 * x[k] - x_start[k]).clamp(lower[k], upper[k]);
                }
                let f_ext = eval_point(&scratch, &mut eval_fn, &mut func_evals)?;
                if f_ext < f_start {
                    let lhs = 2.0
                        * (f_start - 2.0 * f_cur + f_ext)
                        * (f_start - f_cur - delta_max).powi(2);
                    let rhs = delta_max * (f_start - f_ext).powi(2);
                    if lhs < rhs {
                        let inv_dn = 1.0 / d_norm;
                        for v in &mut d_ext {
                            *v *= inv_dn;
                        }
                        let (t_opt, f_opt) = self.line_search_1d(
                            &x,
                            f_cur,
                            &d_ext,
                            lower,
                            upper,
                            &mut scratch,
                            &mut eval_fn,
                            &mut func_evals,
                        )?;
                        if f_opt < f_cur {
                            for k in 0..n {
                                x[k] = (x[k] + t_opt * d_ext[k]).clamp(lower[k], upper[k]);
                            }
                            f_cur = f_opt;
                        }
                        // Replace direction of greatest decrease with the new conjugate direction
                        if i_big != nf - 1 {
                            dirs[i_big] = dirs[nf - 1].clone();
                        }
                        dirs[nf - 1] = d_ext;
                    } else if f_ext < f_cur {
                        x.copy_from_slice(&scratch);
                        f_cur = f_ext;
                    }
                }
            }
        }

        Ok(DerivativeFreeResult {
            x,
            f_val: f_cur,
            iterations,
            func_evals,
            converged,
            x_spread: last_step,
            f_spread: last_df,
            history,
        })
    }

    /// Bounded bracketing + Brent's parabolic/golden-section 1D minimization along `x + t * dir`.
    #[allow(clippy::too_many_arguments)]
    fn line_search_1d<F>(
        &self,
        x: &[f64],
        f0: f64,
        dir: &[f64],
        lower: &[f64],
        upper: &[f64],
        scratch: &mut [f64],
        eval_fn: &mut F,
        func_evals: &mut usize,
    ) -> KernelResult<(f64, f64)>
    where
        F: FnMut(&[f64]) -> KernelResult<f64>,
    {
        let (t_min, t_max) = feasible_line_segment(x, dir, lower, upper);
        if t_max - t_min <= 1e-15 {
            return Ok((0.0, f0));
        }

        let n = x.len();
        let mut eval_1d = |t: f64, scratch: &mut [f64], func_evals: &mut usize| -> KernelResult<f64> {
            let tc = t.clamp(t_min, t_max);
            for k in 0..n {
                scratch[k] = (x[k] + tc * dir[k]).clamp(lower[k], upper[k]);
            }
            *func_evals += 1;
            let val = eval_fn(scratch)?;
            if !val.is_finite() {
                return Err(optim_err(
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("Powell 1D line search encountered non-finite value {val}"),
                ));
            }
            Ok(val)
        };

        let mut best_t = 0.0_f64;
        let mut best_f = f0;

        let span = t_max - t_min;
        let h = if span.is_finite() {
            (0.05 * span).clamp(1e-6, 0.5)
        } else {
            0.25
        };

        let t_pos = (h).min(t_max);
        let t_neg = (-h).max(t_min);

        let f_pos = if t_pos > 1e-15 && *func_evals < self.config.max_evals {
            let v = eval_1d(t_pos, scratch, func_evals)?;
            if v < best_f {
                best_f = v;
                best_t = t_pos;
            }
            Some(v)
        } else {
            None
        };
        let f_neg = if t_neg < -1e-15 && *func_evals < self.config.max_evals {
            let v = eval_1d(t_neg, scratch, func_evals)?;
            if v < best_f {
                best_f = v;
                best_t = t_neg;
            }
            Some(v)
        } else {
            None
        };

        // Determine bracket [a, b] containing the minimum along [t_min, t_max].
        const GOLDEN_GROW: f64 = 1.618_033_988_749_895;
        let (mut a, mut b) = if best_t > 0.0 {
            // Expand forward
            let mut left = 0.0_f64;
            let mut mid = t_pos;
            let mut f_mid = f_pos.unwrap();
            let mut step = t_pos;
            let mut right = t_pos;
            for _ in 0..30 {
                if *func_evals >= self.config.max_evals || mid >= t_max - 1e-15 {
                    right = t_max;
                    break;
                }
                step *= GOLDEN_GROW;
                let next = (mid + step).min(t_max);
                let f_next = eval_1d(next, scratch, func_evals)?;
                if f_next < best_f {
                    best_f = f_next;
                    best_t = next;
                }
                if f_next >= f_mid {
                    right = next;
                    break;
                }
                left = mid;
                mid = next;
                f_mid = f_next;
                right = next;
            }
            (left, right)
        } else if best_t < 0.0 {
            // Expand backward
            let mut right = 0.0_f64;
            let mut mid = t_neg;
            let mut f_mid = f_neg.unwrap();
            let mut step = -t_neg;
            let mut left = t_neg;
            for _ in 0..30 {
                if *func_evals >= self.config.max_evals || mid <= t_min + 1e-15 {
                    left = t_min;
                    break;
                }
                step *= GOLDEN_GROW;
                let next = (mid - step).max(t_min);
                let f_next = eval_1d(next, scratch, func_evals)?;
                if f_next < best_f {
                    best_f = f_next;
                    best_t = next;
                }
                if f_next >= f_mid {
                    left = next;
                    break;
                }
                right = mid;
                mid = next;
                f_mid = f_next;
                left = next;
            }
            (left, right)
        } else {
            (t_neg, t_pos)
        };

        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        if b - a <= 1e-15 {
            return Ok((best_t, best_f));
        }

        // Brent's 1D derivative-free minimization on [a, b] seeded with (best_t, best_f).
        const CGOLD: f64 = 0.381_966_011_250_105_1;
        let tol = self.config.line_tol;
        let mut x_b = best_t.clamp(a, b);
        let mut w_b = x_b;
        let mut v_b = x_b;
        let mut fx = best_f;
        let mut fw = fx;
        let mut fv = fx;
        let mut d_step = 0.0_f64;
        let mut e_step = 0.0_f64;

        for _ in 0..self.config.max_line_iters {
            if *func_evals >= self.config.max_evals {
                break;
            }
            let xm = 0.5 * (a + b);
            let tol1 = tol * x_b.abs() + 1e-12;
            let tol2 = 2.0 * tol1;
            if (x_b - xm).abs() <= tol2 - 0.5 * (b - a) {
                break;
            }

            let mut use_golden = true;
            if e_step.abs() > tol1 {
                // Fit parabola through (v_b, fv), (w_b, fw), (x_b, fx)
                let r = (x_b - w_b) * (fx - fv);
                let mut q = (x_b - v_b) * (fx - fw);
                let mut p = (x_b - v_b) * q - (x_b - w_b) * r;
                q = 2.0 * (q - r);
                if q > 0.0 {
                    p = -p;
                }
                q = q.abs();
                let e_prev = e_step;
                e_step = d_step;
                if p.abs() < (0.5 * q * e_prev).abs()
                    && p > q * (a - x_b)
                    && p < q * (b - x_b)
                {
                    d_step = p / q;
                    let u_cand = x_b + d_step;
                    if (u_cand - a) < tol2 || (b - u_cand) < tol2 {
                        d_step = if xm >= x_b { tol1 } else { -tol1 };
                    }
                    use_golden = false;
                }
            }
            if use_golden {
                e_step = if x_b >= xm { a - x_b } else { b - x_b };
                d_step = CGOLD * e_step;
            }

            let u = if d_step.abs() >= tol1 {
                x_b + d_step
            } else if d_step > 0.0 {
                x_b + tol1
            } else {
                x_b - tol1
            };
            let u = u.clamp(a, b);
            let fu = eval_1d(u, scratch, func_evals)?;
            if fu < best_f {
                best_f = fu;
                best_t = u;
            }

            if fu <= fx {
                if u >= x_b {
                    a = x_b;
                } else {
                    b = x_b;
                }
                v_b = w_b;
                fv = fw;
                w_b = x_b;
                fw = fx;
                x_b = u;
                fx = fu;
            } else {
                if u < x_b {
                    a = u;
                } else {
                    b = u;
                }
                if fu <= fw || w_b == x_b {
                    v_b = w_b;
                    fv = fw;
                    w_b = u;
                    fw = fu;
                } else if fu <= fv || v_b == x_b || v_b == w_b {
                    v_b = u;
                    fv = fu;
                }
            }
        }

        Ok((best_t, best_f))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lbfgsb_minimizes_2d_rosenbrock_and_bounded_quadratic() {
        let opt = LbfgsbOptimizer::new(LbfgsbConfig {
            grad_tol: 1e-10,
            ..Default::default()
        })
        .unwrap();

        // Unconstrained 2D Rosenbrock
        let res = opt
            .minimize_unconstrained(&[-1.2, 1.0], |x| {
                let a = 1.0 - x[0];
                let b = x[1] - x[0] * x[0];
                let f = a * a + 100.0 * b * b;
                let g = vec![-2.0 * a - 400.0 * x[0] * b, 200.0 * b];
                Ok((f, g))
            })
            .unwrap();
        assert!(res.converged, "2D Rosenbrock did not converge: {res:?}");
        assert!(res.f_val < 1e-16);
        assert!((res.x[0] - 1.0).abs() < 1e-8);
        assert!((res.x[1] - 1.0).abs() < 1e-8);

        // Box-constrained quadratic: min 0.5*(x0 - 3)^2 + 0.5*(x1 + 2)^2 s.t. x0 in [0, 1], x1 in [-1, 5]
        let qres = opt
            .minimize(&[0.5, 0.5], &[0.0, -1.0], &[1.0, 5.0], |x| {
                let f = 0.5 * (x[0] - 3.0).powi(2) + 0.5 * (x[1] + 2.0).powi(2);
                let g = vec![x[0] - 3.0, x[1] + 2.0];
                Ok((f, g))
            })
            .unwrap();
        assert!(qres.converged);
        assert!((qres.x[0] - 1.0).abs() < 1e-12);
        assert!((qres.x[1] - (-1.0)).abs() < 1e-12);
        assert!(qres.grad_norm < 1e-12);
    }

    #[test]
    fn mma_solves_two_variable_constrained_problem() {
        // min x0^2 + x1^2 s.t. 1 - x0 - x1 <= 0, x in [0, 5]^2 => x* = (0.5, 0.5), f* = 0.5
        let mut mma = MmaOptimizer::new(
            2,
            1,
            MmaConfig {
                move_limit: 0.5,
                ..Default::default()
            },
        )
        .unwrap();
        let run = mma
            .optimize(&[2.0, 3.0], &[0.0, 0.0], &[5.0, 5.0], 80, 1e-7, 1e-6, |x| {
                let f0 = x[0] * x[0] + x[1] * x[1];
                let df0 = vec![2.0 * x[0], 2.0 * x[1]];
                let g = vec![1.0 - x[0] - x[1]];
                let dg = vec![vec![-1.0, -1.0]];
                Ok((f0, df0, g, dg))
            })
            .unwrap();
        assert!((run.x[0] - 0.5).abs() < 1e-4, "x0={}", run.x[0]);
        assert!((run.x[1] - 0.5).abs() < 1e-4, "x1={}", run.x[1]);
        assert!(run.g[0] <= 1e-6, "g0={}", run.g[0]);
    }

    #[test]
    fn mma_handles_multiple_active_and_inactive_constraints_with_complementary_slackness() {
        // min sum x_j^2 s.t. 4 - x0 - x1 <= 0, 6 - x2 - x3 <= 0, 5 - sum x_j <= 0 (inactive)
        // Exact: x* = [2, 2, 3, 3], lambda* = [4, 6, 0], g* = [0, 0, -5].
        let mut mma = MmaOptimizer::new(
            4,
            3,
            MmaConfig {
                move_limit: 0.5,
                dual_tol: 1e-11,
                ..Default::default()
            },
        )
        .unwrap();
        let run = mma
            .optimize(
                &[4.0, 4.0, 4.0, 4.0],
                &[0.1; 4],
                &[10.0; 4],
                100,
                1e-7,
                1e-6,
                |x| {
                    let f0: f64 = x.iter().map(|v| v * v).sum();
                    let df0: Vec<f64> = x.iter().map(|v| 2.0 * v).collect();
                    let g = vec![
                        4.0 - x[0] - x[1],
                        6.0 - x[2] - x[3],
                        5.0 - (x[0] + x[1] + x[2] + x[3]),
                    ];
                    let dg = vec![
                        vec![-1.0, -1.0, 0.0, 0.0],
                        vec![0.0, 0.0, -1.0, -1.0],
                        vec![-1.0, -1.0, -1.0, -1.0],
                    ];
                    Ok((f0, df0, g, dg))
                },
            )
            .unwrap();
        let x_exact = [2.0, 2.0, 3.0, 3.0];
        for j in 0..4 {
            assert!(
                (run.x[j] - x_exact[j]).abs() < 1e-4,
                "x[{j}]={} != {}",
                run.x[j],
                x_exact[j]
            );
        }
        assert!(run.g[0] <= 1e-6 && run.g[1] <= 1e-6);
        assert!(run.g[2] < -4.9, "inactive constraint g2={}", run.g[2]);
        assert!(
            (run.lambda[0] - 4.0).abs() < 1e-2,
            "lambda0={}",
            run.lambda[0]
        );
        assert!(
            (run.lambda[1] - 6.0).abs() < 1e-2,
            "lambda1={}",
            run.lambda[1]
        );
        assert!(
            run.lambda[2].abs() < 1e-8,
            "inactive lambda2 must be 0, got {}",
            run.lambda[2]
        );
    }

    #[test]
    fn nelder_mead_solves_rosenbrock_and_box_constrained_quadratic() {
        let nm = NelderMeadOptimizer::new(NelderMeadConfig {
            max_iters: 2000,
            max_evals: 10_000,
            x_tol: 1e-9,
            f_tol: 1e-12,
            ..Default::default()
        })
        .unwrap();

        let res = nm
            .minimize_unconstrained(&[-1.2, 1.0], |x| {
                let a = 1.0 - x[0];
                let b = x[1] - x[0] * x[0];
                Ok(a * a + 100.0 * b * b)
            })
            .unwrap();
        assert!(res.converged, "Nelder-Mead 2D Rosenbrock failed: {res:?}");
        assert!(res.f_val < 1e-12, "f_val={}", res.f_val);
        assert!((res.x[0] - 1.0).abs() < 1e-6);
        assert!((res.x[1] - 1.0).abs() < 1e-6);

        // Box-constrained quadratic: unconstrained min at (3, -2), box [0, 1] x [-1, 5] => (1, -1)
        let bres = nm
            .minimize(&[0.5, 0.5], &[0.0, -1.0], &[1.0, 5.0], |x| {
                Ok(0.5 * (x[0] - 3.0).powi(2) + 0.5 * (x[1] + 2.0).powi(2))
            })
            .unwrap();
        assert!(bres.converged, "Nelder-Mead box quadratic failed: {bres:?}");
        assert!((bres.x[0] - 1.0).abs() < 1e-6);
        assert!((bres.x[1] - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn powell_solves_rosenbrock_and_box_constrained_quadratic() {
        let powell = PowellOptimizer::new(PowellConfig {
            max_iters: 500,
            max_evals: 20_000,
            x_tol: 1e-8,
            f_tol: 1e-12,
            line_tol: 1e-10,
            ..Default::default()
        })
        .unwrap();

        let res = powell
            .minimize_unconstrained(&[-1.2, 1.0], |x| {
                let a = 1.0 - x[0];
                let b = x[1] - x[0] * x[0];
                Ok(a * a + 100.0 * b * b)
            })
            .unwrap();
        assert!(res.converged, "Powell 2D Rosenbrock failed: {res:?}");
        assert!(res.f_val < 1e-12, "f_val={}", res.f_val);
        assert!((res.x[0] - 1.0).abs() < 1e-6);
        assert!((res.x[1] - 1.0).abs() < 1e-6);

        // Box-constrained quadratic: unconstrained min at (3, -2), box [0, 1] x [-1, 5] => (1, -1)
        let bres = powell
            .minimize(&[0.5, 0.5], &[0.0, -1.0], &[1.0, 5.0], |x| {
                Ok(0.5 * (x[0] - 3.0).powi(2) + 0.5 * (x[1] + 2.0).powi(2))
            })
            .unwrap();
        assert!(bres.converged, "Powell box quadratic failed: {bres:?}");
        assert!((bres.x[0] - 1.0).abs() < 1e-7);
        assert!((bres.x[1] - (-1.0)).abs() < 1e-7);
    }
}
