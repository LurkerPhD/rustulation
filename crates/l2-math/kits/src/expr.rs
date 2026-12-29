//! Lightweight serializable symbolic expression IR (`ExprIR`) and compiled
//! zero-allocation stack-bytecode evaluator (`CompiledExpr`) (§8.2 #3 & §8.4 P2).
//!
//! Designed for spatio-temporal / state-dependent analytic fields (loads, BCs,
//! initial conditions, stopping guards) with:
//! - Deterministic canonical `content_hash() -> u64` for `SnapshotTree` & `WorkflowSpec` auditing
//! - Zero-FFI, zero-GIL, zero-allocation hot-loop SoA batch evaluation (`eval_batch`)
//! - Strict fail-closed NaN / Inf / domain-error rejection returning `DiagnosticError`.

use std::collections::BTreeMap;

use kernel::telemetry::{DiagnosticError, ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::diagnostics::{domain_error, DomainErrorCode};

/// Error domain for `kits::expr` diagnostics.
pub const DOMAIN_EXPR: &str = "kits.expr";

/// Inline stack capacity used during hot-loop bytecode execution to guarantee
/// zero heap allocations for all expressions with stack depth `<= 64`.
const INLINE_STACK_CAP: usize = 64;

/// Inline cache capacity for resolved named variables during `eval_batch`.
const INLINE_NAMED_CAP: usize = 16;

/// Built-in and user-named variables addressable inside an [`ExprIR`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(tag = "var", content = "name", rename_all = "snake_case")]
pub enum ExprVar {
    X,
    Y,
    Z,
    T,
    Ux,
    Uy,
    Uz,
    Named(String),
}

/// Unary operations supported by [`ExprIR`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnaryOp {
    Neg,
    Abs,
    Sqrt,
    Sin,
    Cos,
    Tan,
    Exp,
    Ln,
    /// Heaviside unit step: `step(v) = 1.0` if `v >= 0.0`, else `0.0`.
    Step,
}

/// Binary operations supported by [`ExprIR`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Min,
    Max,
}

/// Serializable symbolic expression AST (§8.2 #3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExprIR {
    Const {
        value: f64,
    },
    Var {
        var: ExprVar,
    },
    Unary {
        op: UnaryOp,
        arg: Box<ExprIR>,
    },
    Binary {
        op: BinaryOp,
        lhs: Box<ExprIR>,
        rhs: Box<ExprIR>,
    },
    Clamp {
        expr: Box<ExprIR>,
        lo: Box<ExprIR>,
        hi: Box<ExprIR>,
    },
}

impl ExprIR {
    pub fn constant(value: f64) -> Self {
        Self::Const { value }
    }

    pub fn x() -> Self {
        Self::Var { var: ExprVar::X }
    }

    pub fn y() -> Self {
        Self::Var { var: ExprVar::Y }
    }

    pub fn z() -> Self {
        Self::Var { var: ExprVar::Z }
    }

    pub fn t() -> Self {
        Self::Var { var: ExprVar::T }
    }

    pub fn ux() -> Self {
        Self::Var { var: ExprVar::Ux }
    }

    pub fn uy() -> Self {
        Self::Var { var: ExprVar::Uy }
    }

    pub fn uz() -> Self {
        Self::Var { var: ExprVar::Uz }
    }

    pub fn named(name: impl Into<String>) -> Self {
        Self::Var {
            var: ExprVar::Named(name.into()),
        }
    }

    pub fn unary(op: UnaryOp, arg: ExprIR) -> Self {
        Self::Unary {
            op,
            arg: Box::new(arg),
        }
    }

    pub fn binary(op: BinaryOp, lhs: ExprIR, rhs: ExprIR) -> Self {
        Self::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        }
    }

    pub fn add(self, rhs: ExprIR) -> Self {
        Self::binary(BinaryOp::Add, self, rhs)
    }

    pub fn sub(self, rhs: ExprIR) -> Self {
        Self::binary(BinaryOp::Sub, self, rhs)
    }

    pub fn mul(self, rhs: ExprIR) -> Self {
        Self::binary(BinaryOp::Mul, self, rhs)
    }

    pub fn div(self, rhs: ExprIR) -> Self {
        Self::binary(BinaryOp::Div, self, rhs)
    }

    pub fn pow(self, rhs: ExprIR) -> Self {
        Self::binary(BinaryOp::Pow, self, rhs)
    }

    pub fn min(self, rhs: ExprIR) -> Self {
        Self::binary(BinaryOp::Min, self, rhs)
    }

    pub fn max(self, rhs: ExprIR) -> Self {
        Self::binary(BinaryOp::Max, self, rhs)
    }

    pub fn neg(self) -> Self {
        Self::unary(UnaryOp::Neg, self)
    }

    pub fn abs(self) -> Self {
        Self::unary(UnaryOp::Abs, self)
    }

    pub fn sqrt(self) -> Self {
        Self::unary(UnaryOp::Sqrt, self)
    }

    pub fn sin(self) -> Self {
        Self::unary(UnaryOp::Sin, self)
    }

    pub fn cos(self) -> Self {
        Self::unary(UnaryOp::Cos, self)
    }

    pub fn tan(self) -> Self {
        Self::unary(UnaryOp::Tan, self)
    }

    pub fn exp(self) -> Self {
        Self::unary(UnaryOp::Exp, self)
    }

    pub fn ln(self) -> Self {
        Self::unary(UnaryOp::Ln, self)
    }

    pub fn step(self) -> Self {
        Self::unary(UnaryOp::Step, self)
    }

    pub fn clamp(self, lo: ExprIR, hi: ExprIR) -> Self {
        Self::Clamp {
            expr: Box::new(self),
            lo: Box::new(lo),
            hi: Box::new(hi),
        }
    }

    /// Validates that all embedded numeric constants are finite and all named
    /// variable identifiers are non-empty.
    pub fn validate(&self) -> KernelResult<()> {
        match self {
            Self::Const { value } => {
                if !value.is_finite() {
                    return Err(domain_error(
                        DOMAIN_EXPR,
                        DomainErrorCode::NonFiniteValue,
                        format!("ExprIR contains non-finite constant: {value}"),
                    ));
                }
                Ok(())
            }
            Self::Var { var } => {
                if let ExprVar::Named(name) = var {
                    if name.is_empty() {
                        return Err(DiagnosticError::new(
                            DOMAIN_EXPR,
                            ErrorCode::INVALID_ARGUMENT,
                            "ExprIR named variable identifier must not be empty",
                        ));
                    }
                }
                Ok(())
            }
            Self::Unary { arg, .. } => arg.validate(),
            Self::Binary { lhs, rhs, .. } => {
                lhs.validate()?;
                rhs.validate()
            }
            Self::Clamp { expr, lo, hi } => {
                expr.validate()?;
                lo.validate()?;
                hi.validate()
            }
        }
    }

    /// Computes a deterministic canonical 64-bit FNV-1a content hash of the AST
    /// (platform-independent, canonicalizing `-0.0` to `+0.0`).
    pub fn content_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        self.hash_into(&mut h);
        h.finish()
    }

    fn hash_into(&self, h: &mut Fnv1a64) {
        match self {
            Self::Const { value } => {
                h.write_u8(0x01);
                let bits = if *value == 0.0 {
                    0.0_f64.to_bits()
                } else {
                    value.to_bits()
                };
                h.write_u64(bits);
            }
            Self::Var { var } => {
                h.write_u8(0x02);
                match var {
                    ExprVar::X => h.write_u8(0),
                    ExprVar::Y => h.write_u8(1),
                    ExprVar::Z => h.write_u8(2),
                    ExprVar::T => h.write_u8(3),
                    ExprVar::Ux => h.write_u8(4),
                    ExprVar::Uy => h.write_u8(5),
                    ExprVar::Uz => h.write_u8(6),
                    ExprVar::Named(name) => {
                        h.write_u8(7);
                        h.write_u64(name.len() as u64);
                        h.write_bytes(name.as_bytes());
                    }
                }
            }
            Self::Unary { op, arg } => {
                h.write_u8(0x03);
                h.write_u8(unary_tag(*op));
                arg.hash_into(h);
            }
            Self::Binary { op, lhs, rhs } => {
                h.write_u8(0x04);
                h.write_u8(binary_tag(*op));
                lhs.hash_into(h);
                rhs.hash_into(h);
            }
            Self::Clamp { expr, lo, hi } => {
                h.write_u8(0x05);
                expr.hash_into(h);
                lo.hash_into(h);
                hi.hash_into(h);
            }
        }
    }

    /// Compiles this `ExprIR` AST into flat stack-machine bytecode [`CompiledExpr`].
    pub fn compile(&self) -> KernelResult<CompiledExpr> {
        self.validate()?;
        let mut ops = Vec::new();
        let mut named_vars = Vec::new();
        let mut named_index = BTreeMap::<String, usize>::new();
        let mut uses_displacement = false;
        let mut cur_depth: usize = 0;
        let mut max_depth: usize = 0;

        compile_node(
            self,
            &mut ops,
            &mut named_vars,
            &mut named_index,
            &mut uses_displacement,
            &mut cur_depth,
            &mut max_depth,
        );

        debug_assert_eq!(cur_depth, 1);

        Ok(CompiledExpr {
            ops,
            named_vars,
            uses_displacement,
            max_stack_depth: max_depth,
            content_hash: self.content_hash(),
        })
    }
}

fn unary_tag(op: UnaryOp) -> u8 {
    match op {
        UnaryOp::Neg => 0,
        UnaryOp::Abs => 1,
        UnaryOp::Sqrt => 2,
        UnaryOp::Sin => 3,
        UnaryOp::Cos => 4,
        UnaryOp::Tan => 5,
        UnaryOp::Exp => 6,
        UnaryOp::Ln => 7,
        UnaryOp::Step => 8,
    }
}

fn binary_tag(op: BinaryOp) -> u8 {
    match op {
        BinaryOp::Add => 0,
        BinaryOp::Sub => 1,
        BinaryOp::Mul => 2,
        BinaryOp::Div => 3,
        BinaryOp::Pow => 4,
        BinaryOp::Min => 5,
        BinaryOp::Max => 6,
    }
}

/// Deterministic 64-bit FNV-1a hasher (no randomized seed).
struct Fnv1a64(u64);

impl Fnv1a64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn write_u8(&mut self, b: u8) {
        self.0 ^= u64::from(b);
        self.0 = self.0.wrapping_mul(Self::PRIME);
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u8(b);
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

fn compile_node(
    node: &ExprIR,
    ops: &mut Vec<OpCode>,
    named_vars: &mut Vec<String>,
    named_index: &mut BTreeMap<String, usize>,
    uses_displacement: &mut bool,
    cur_depth: &mut usize,
    max_depth: &mut usize,
) {
    match node {
        ExprIR::Const { value } => {
            ops.push(OpCode::PushConst(*value));
            *cur_depth += 1;
            *max_depth = (*max_depth).max(*cur_depth);
        }
        ExprIR::Var { var } => {
            let op = match var {
                ExprVar::X => OpCode::LoadX,
                ExprVar::Y => OpCode::LoadY,
                ExprVar::Z => OpCode::LoadZ,
                ExprVar::T => OpCode::LoadT,
                ExprVar::Ux => {
                    *uses_displacement = true;
                    OpCode::LoadUx
                }
                ExprVar::Uy => {
                    *uses_displacement = true;
                    OpCode::LoadUy
                }
                ExprVar::Uz => {
                    *uses_displacement = true;
                    OpCode::LoadUz
                }
                ExprVar::Named(name) => {
                    let idx = if let Some(&existing) = named_index.get(name) {
                        existing
                    } else {
                        let new_idx = named_vars.len();
                        named_vars.push(name.clone());
                        named_index.insert(name.clone(), new_idx);
                        new_idx
                    };
                    OpCode::LoadNamed(idx)
                }
            };
            ops.push(op);
            *cur_depth += 1;
            *max_depth = (*max_depth).max(*cur_depth);
        }
        ExprIR::Unary { op, arg } => {
            compile_node(
                arg,
                ops,
                named_vars,
                named_index,
                uses_displacement,
                cur_depth,
                max_depth,
            );
            ops.push(OpCode::Unary(*op));
        }
        ExprIR::Binary { op, lhs, rhs } => {
            compile_node(
                lhs,
                ops,
                named_vars,
                named_index,
                uses_displacement,
                cur_depth,
                max_depth,
            );
            compile_node(
                rhs,
                ops,
                named_vars,
                named_index,
                uses_displacement,
                cur_depth,
                max_depth,
            );
            ops.push(OpCode::Binary(*op));
            *cur_depth -= 1;
        }
        ExprIR::Clamp { expr, lo, hi } => {
            compile_node(
                expr,
                ops,
                named_vars,
                named_index,
                uses_displacement,
                cur_depth,
                max_depth,
            );
            compile_node(
                lo,
                ops,
                named_vars,
                named_index,
                uses_displacement,
                cur_depth,
                max_depth,
            );
            compile_node(
                hi,
                ops,
                named_vars,
                named_index,
                uses_displacement,
                cur_depth,
                max_depth,
            );
            ops.push(OpCode::Clamp);
            *cur_depth -= 2;
        }
    }
}

/// Flat stack-machine bytecode instruction emitted by [`ExprIR::compile`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum OpCode {
    PushConst(f64),
    LoadX,
    LoadY,
    LoadZ,
    LoadT,
    LoadUx,
    LoadUy,
    LoadUz,
    LoadNamed(usize),
    Unary(UnaryOp),
    Binary(BinaryOp),
    Clamp,
}

/// Evaluation context for single-point [`CompiledExpr::eval_scalar`].
#[derive(Debug, Clone, Copy)]
pub struct EvalContext<'a> {
    pub coords: [f64; 3],
    pub t: f64,
    pub u: Option<[f64; 3]>,
    pub named: Option<&'a BTreeMap<String, f64>>,
}

impl<'a> EvalContext<'a> {
    pub fn spatial_time(coords: [f64; 3], t: f64) -> Self {
        Self {
            coords,
            t,
            u: None,
            named: None,
        }
    }
}

/// Compiled stack-machine bytecode for zero-allocation scalar and SoA batch evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledExpr {
    ops: Vec<OpCode>,
    named_vars: Vec<String>,
    uses_displacement: bool,
    max_stack_depth: usize,
    content_hash: u64,
}

impl CompiledExpr {
    /// Bytecode instruction slice.
    pub fn ops(&self) -> &[OpCode] {
        &self.ops
    }

    /// Ordered list of named variables referenced by this expression.
    pub fn named_vars(&self) -> &[String] {
        &self.named_vars
    }

    /// Returns `true` if the expression reads `Ux`, `Uy`, or `Uz`.
    pub fn uses_displacement(&self) -> bool {
        self.uses_displacement
    }

    /// Maximum stack depth required during evaluation.
    pub fn max_stack_depth(&self) -> usize {
        self.max_stack_depth
    }

    /// Canonical 64-bit content hash inherited from the source [`ExprIR`].
    pub fn content_hash(&self) -> u64 {
        self.content_hash
    }

    /// Evaluates the expression at a single point using zero heap allocations (for stack depth <= 64).
    pub fn eval_scalar(&self, ctx: &EvalContext<'_>) -> KernelResult<f64> {
        validate_point_inputs(ctx.coords, ctx.t, ctx.u, self.uses_displacement, None)?;

        let mut inline_named = [0.0_f64; INLINE_NAMED_CAP];
        let mut heap_named = Vec::new();
        let named_slice: &[f64] = if self.named_vars.is_empty() {
            &[]
        } else {
            let map = ctx.named.ok_or_else(|| {
                DiagnosticError::new(
                    DOMAIN_EXPR,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Expression references named variable '{}' but no named variable map was provided",
                        self.named_vars[0]
                    ),
                )
                .with_context_str("variable", &self.named_vars[0])
            })?;
            resolve_named_vars(&self.named_vars, map, &mut inline_named, &mut heap_named)?
        };

        let u_val = ctx.u.unwrap_or([0.0; 3]);
        if self.max_stack_depth <= INLINE_STACK_CAP {
            let mut stack = [0.0_f64; INLINE_STACK_CAP];
            exec_bytecode(&self.ops, ctx.coords, ctx.t, u_val, named_slice, &mut stack, None)
        } else {
            let mut stack = vec![0.0_f64; self.max_stack_depth];
            exec_bytecode(&self.ops, ctx.coords, ctx.t, u_val, named_slice, &mut stack, None)
        }
    }

    /// Vectorized SoA batch evaluation with **zero heap allocations in the hot loop**.
    ///
    /// Rejects mismatched lengths, missing named variables, missing displacement slice
    /// when `Ux`/`Uy`/`Uz` are referenced, division by zero, invalid domains (`sqrt(<0)`,
    /// `ln(<=0)`, `clamp(lo > hi)`), and any NaN/Inf input or output with `DiagnosticError`.
    pub fn eval_batch(
        &self,
        coords: &[[f64; 3]],
        t: f64,
        u: Option<&[[f64; 3]]>,
        named: &BTreeMap<String, f64>,
        out: &mut [f64],
    ) -> KernelResult<()> {
        if out.len() != coords.len() {
            return Err(DiagnosticError::new(
                DOMAIN_EXPR,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "eval_batch output slice length {} does not match coords length {}",
                    out.len(),
                    coords.len()
                ),
            )
            .with_context_usize("out_len", out.len())
            .with_context_usize("coords_len", coords.len()));
        }
        if !t.is_finite() {
            return Err(domain_error(
                DOMAIN_EXPR,
                DomainErrorCode::NonFiniteValue,
                format!("eval_batch time t must be finite, got {t}"),
            ));
        }
        if let Some(u_slice) = u {
            if u_slice.len() != coords.len() {
                return Err(DiagnosticError::new(
                    DOMAIN_EXPR,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "eval_batch displacement slice length {} does not match coords length {}",
                        u_slice.len(),
                        coords.len()
                    ),
                )
                .with_context_usize("u_len", u_slice.len())
                .with_context_usize("coords_len", coords.len()));
            }
        } else if self.uses_displacement {
            return Err(DiagnosticError::new(
                DOMAIN_EXPR,
                ErrorCode::INVALID_ARGUMENT,
                "Expression references displacement variable (Ux/Uy/Uz) but displacement slice u is None",
            ));
        }

        let mut inline_named = [0.0_f64; INLINE_NAMED_CAP];
        let mut heap_named = Vec::new();
        let named_slice =
            resolve_named_vars(&self.named_vars, named, &mut inline_named, &mut heap_named)?;

        if self.max_stack_depth <= INLINE_STACK_CAP {
            let mut stack = [0.0_f64; INLINE_STACK_CAP];
            eval_batch_loop(
                &self.ops,
                self.uses_displacement,
                coords,
                t,
                u,
                named_slice,
                &mut stack,
                out,
            )
        } else {
            let mut stack = vec![0.0_f64; self.max_stack_depth];
            eval_batch_loop(
                &self.ops,
                self.uses_displacement,
                coords,
                t,
                u,
                named_slice,
                &mut stack,
                out,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_batch_loop(
    ops: &[OpCode],
    uses_displacement: bool,
    coords: &[[f64; 3]],
    t: f64,
    u: Option<&[[f64; 3]]>,
    named_slice: &[f64],
    stack: &mut [f64],
    out: &mut [f64],
) -> KernelResult<()> {
    match u {
        Some(u_slice) => {
            for i in 0..coords.len() {
                let c = coords[i];
                let ui = u_slice[i];
                if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                    return Err(domain_error(
                        DOMAIN_EXPR,
                        DomainErrorCode::NonFiniteValue,
                        format!("Non-finite coordinate at point index {i}"),
                    )
                    .with_context_usize("point_index", i));
                }
                if uses_displacement
                    && (!ui[0].is_finite() || !ui[1].is_finite() || !ui[2].is_finite())
                {
                    return Err(domain_error(
                        DOMAIN_EXPR,
                        DomainErrorCode::NonFiniteValue,
                        format!("Non-finite displacement at point index {i}"),
                    )
                    .with_context_usize("point_index", i));
                }
                out[i] = exec_bytecode(ops, c, t, ui, named_slice, stack, Some(i))?;
            }
        }
        None => {
            for i in 0..coords.len() {
                let c = coords[i];
                if !c[0].is_finite() || !c[1].is_finite() || !c[2].is_finite() {
                    return Err(domain_error(
                        DOMAIN_EXPR,
                        DomainErrorCode::NonFiniteValue,
                        format!("Non-finite coordinate at point index {i}"),
                    )
                    .with_context_usize("point_index", i));
                }
                out[i] = exec_bytecode(ops, c, t, [0.0; 3], named_slice, stack, Some(i))?;
            }
        }
    }
    Ok(())
}

fn validate_point_inputs(
    coords: [f64; 3],
    t: f64,
    u: Option<[f64; 3]>,
    uses_displacement: bool,
    point_index: Option<usize>,
) -> KernelResult<()> {
    if !coords[0].is_finite() || !coords[1].is_finite() || !coords[2].is_finite() {
        let mut err = domain_error(
            DOMAIN_EXPR,
            DomainErrorCode::NonFiniteValue,
            "Non-finite spatial coordinates in ExprIR evaluation",
        );
        if let Some(i) = point_index {
            err = err.with_context_usize("point_index", i);
        }
        return Err(err);
    }
    if !t.is_finite() {
        return Err(domain_error(
            DOMAIN_EXPR,
            DomainErrorCode::NonFiniteValue,
            format!("Non-finite time value t={t} in ExprIR evaluation"),
        ));
    }
    if uses_displacement {
        match u {
            Some(uv) => {
                if !uv[0].is_finite() || !uv[1].is_finite() || !uv[2].is_finite() {
                    let mut err = domain_error(
                        DOMAIN_EXPR,
                        DomainErrorCode::NonFiniteValue,
                        "Non-finite displacement in ExprIR evaluation",
                    );
                    if let Some(i) = point_index {
                        err = err.with_context_usize("point_index", i);
                    }
                    return Err(err);
                }
            }
            None => {
                return Err(DiagnosticError::new(
                    DOMAIN_EXPR,
                    ErrorCode::INVALID_ARGUMENT,
                    "Expression references displacement variable (Ux/Uy/Uz) but u is None",
                ));
            }
        }
    }
    Ok(())
}

fn resolve_named_vars<'a>(
    names: &[String],
    map: &BTreeMap<String, f64>,
    inline_buf: &'a mut [f64; INLINE_NAMED_CAP],
    heap_buf: &'a mut Vec<f64>,
) -> KernelResult<&'a [f64]> {
    if names.is_empty() {
        return Ok(&[]);
    }
    if names.len() <= INLINE_NAMED_CAP {
        for (idx, name) in names.iter().enumerate() {
            let val = map.get(name).copied().ok_or_else(|| {
                DiagnosticError::new(
                    DOMAIN_EXPR,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Missing required named variable '{name}' in ExprIR evaluation"),
                )
                .with_context_str("variable", name)
            })?;
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_EXPR,
                    DomainErrorCode::NonFiniteValue,
                    format!("Named variable '{name}' has non-finite value {val}"),
                )
                .with_context_str("variable", name));
            }
            inline_buf[idx] = val;
        }
        Ok(&inline_buf[..names.len()])
    } else {
        heap_buf.clear();
        heap_buf.reserve(names.len());
        for name in names {
            let val = map.get(name).copied().ok_or_else(|| {
                DiagnosticError::new(
                    DOMAIN_EXPR,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Missing required named variable '{name}' in ExprIR evaluation"),
                )
                .with_context_str("variable", name)
            })?;
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_EXPR,
                    DomainErrorCode::NonFiniteValue,
                    format!("Named variable '{name}' has non-finite value {val}"),
                )
                .with_context_str("variable", name));
            }
            heap_buf.push(val);
        }
        Ok(heap_buf.as_slice())
    }
}

#[inline]
fn non_finite_err(msg: &str, point_index: Option<usize>) -> DiagnosticError {
    let mut err = domain_error(DOMAIN_EXPR, DomainErrorCode::NonFiniteValue, msg);
    if let Some(i) = point_index {
        err = err.with_context_usize("point_index", i);
    }
    err
}

#[inline]
fn exec_bytecode(
    ops: &[OpCode],
    coords: [f64; 3],
    t: f64,
    u: [f64; 3],
    named: &[f64],
    stack: &mut [f64],
    point_index: Option<usize>,
) -> KernelResult<f64> {
    let mut sp: usize = 0;

    for &op in ops {
        match op {
            OpCode::PushConst(v) => {
                stack[sp] = v;
                sp += 1;
            }
            OpCode::LoadX => {
                stack[sp] = coords[0];
                sp += 1;
            }
            OpCode::LoadY => {
                stack[sp] = coords[1];
                sp += 1;
            }
            OpCode::LoadZ => {
                stack[sp] = coords[2];
                sp += 1;
            }
            OpCode::LoadT => {
                stack[sp] = t;
                sp += 1;
            }
            OpCode::LoadUx => {
                stack[sp] = u[0];
                sp += 1;
            }
            OpCode::LoadUy => {
                stack[sp] = u[1];
                sp += 1;
            }
            OpCode::LoadUz => {
                stack[sp] = u[2];
                sp += 1;
            }
            OpCode::LoadNamed(idx) => {
                stack[sp] = named[idx];
                sp += 1;
            }
            OpCode::Unary(uop) => {
                let a = stack[sp - 1];
                let res = match uop {
                    UnaryOp::Neg => -a,
                    UnaryOp::Abs => a.abs(),
                    UnaryOp::Sqrt => {
                        if a < 0.0 {
                            return Err(non_finite_err(
                                "ExprIR sqrt() received negative argument",
                                point_index,
                            )
                            .with_context_f64("arg", a));
                        }
                        a.sqrt()
                    }
                    UnaryOp::Sin => a.sin(),
                    UnaryOp::Cos => a.cos(),
                    UnaryOp::Tan => a.tan(),
                    UnaryOp::Exp => a.exp(),
                    UnaryOp::Ln => {
                        if a <= 0.0 {
                            return Err(non_finite_err(
                                "ExprIR ln() received non-positive argument",
                                point_index,
                            )
                            .with_context_f64("arg", a));
                        }
                        a.ln()
                    }
                    UnaryOp::Step => {
                        if a >= 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                };
                if !res.is_finite() {
                    return Err(non_finite_err(
                        "ExprIR unary operation produced non-finite value",
                        point_index,
                    ));
                }
                stack[sp - 1] = res;
            }
            OpCode::Binary(bop) => {
                let rhs = stack[sp - 1];
                let lhs = stack[sp - 2];
                sp -= 1;
                let res = match bop {
                    BinaryOp::Add => lhs + rhs,
                    BinaryOp::Sub => lhs - rhs,
                    BinaryOp::Mul => lhs * rhs,
                    BinaryOp::Div => {
                        if rhs == 0.0 {
                            return Err(non_finite_err(
                                "ExprIR division by zero",
                                point_index,
                            ));
                        }
                        lhs / rhs
                    }
                    BinaryOp::Pow => lhs.powf(rhs),
                    BinaryOp::Min => lhs.min(rhs),
                    BinaryOp::Max => lhs.max(rhs),
                };
                if !res.is_finite() {
                    return Err(non_finite_err(
                        "ExprIR binary operation produced non-finite value",
                        point_index,
                    ));
                }
                stack[sp - 1] = res;
            }
            OpCode::Clamp => {
                let hi = stack[sp - 1];
                let lo = stack[sp - 2];
                let val = stack[sp - 3];
                sp -= 2;
                if lo > hi {
                    let mut err = DiagnosticError::new(
                        DOMAIN_EXPR,
                        ErrorCode::INVALID_ARGUMENT,
                        format!("ExprIR clamp lower bound {lo} exceeds upper bound {hi}"),
                    )
                    .with_context_f64("lo", lo)
                    .with_context_f64("hi", hi);
                    if let Some(i) = point_index {
                        err = err.with_context_usize("point_index", i);
                    }
                    return Err(err);
                }
                let res = val.clamp(lo, hi);
                if !res.is_finite() {
                    return Err(non_finite_err(
                        "ExprIR clamp produced non-finite value",
                        point_index,
                    ));
                }
                stack[sp - 1] = res;
            }
        }
    }

    let final_val = stack[0];
    if !final_val.is_finite() {
        return Err(non_finite_err(
            "ExprIR evaluation produced non-finite result",
            point_index,
        ));
    }
    Ok(final_val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expr_compile_eval_scalar_and_batch_exact() {
        let expr = ExprIR::x()
            .sin()
            .mul(ExprIR::y().cos())
            .add(ExprIR::named("k").mul(ExprIR::t()))
            .add(ExprIR::ux().mul(ExprIR::constant(2.0)))
            .clamp(ExprIR::constant(-10.0), ExprIR::constant(10.0));

        let compiled = expr.compile().unwrap();
        assert!(compiled.uses_displacement());
        assert_eq!(compiled.named_vars(), &["k".to_string()]);
        assert_eq!(compiled.content_hash(), expr.content_hash());

        let named = BTreeMap::from([("k".to_string(), 1.5)]);
        let coords = [[0.5, 0.25, 0.0], [1.2, -0.7, 3.0]];
        let u = [[0.1, 0.0, 0.0], [-0.4, 0.2, 0.0]];
        let t = 2.0;

        let s0 = compiled
            .eval_scalar(&EvalContext {
                coords: coords[0],
                t,
                u: Some(u[0]),
                named: Some(&named),
            })
            .unwrap();
        let expected0 = (0.5_f64.sin() * 0.25_f64.cos() + 1.5 * 2.0 + 0.2).clamp(-10.0, 10.0);
        assert!((s0 - expected0).abs() < 1e-15);

        let mut out = [0.0; 2];
        compiled
            .eval_batch(&coords, t, Some(&u), &named, &mut out)
            .unwrap();
        assert!((out[0] - expected0).abs() < 1e-15);
        let expected1 = (1.2_f64.sin() * (-0.7_f64).cos() + 1.5 * 2.0 - 0.8).clamp(-10.0, 10.0);
        assert!((out[1] - expected1).abs() < 1e-15);
    }

    #[test]
    fn expr_rejects_nan_div_zero_and_negative_sqrt() {
        assert!(ExprIR::constant(f64::NAN).compile().is_err());

        let div_expr = ExprIR::constant(1.0).div(ExprIR::x()).compile().unwrap();
        let mut out = [0.0; 1];
        let err = div_expr
            .eval_batch(&[[0.0, 0.0, 0.0]], 0.0, None, &BTreeMap::new(), &mut out)
            .unwrap_err();
        assert_eq!(err.code.as_str(), DomainErrorCode::NonFiniteValue.as_str());

        let sqrt_expr = ExprIR::x().sqrt().compile().unwrap();
        assert!(sqrt_expr
            .eval_scalar(&EvalContext::spatial_time([-1.0, 0.0, 0.0], 0.0))
            .is_err());
    }

    #[test]
    fn expr_step_and_canonical_hash_normalize_negative_zero() {
        let h_pos = ExprIR::constant(0.0).content_hash();
        let h_neg = ExprIR::constant(-0.0).content_hash();
        assert_eq!(h_pos, h_neg);

        let step = ExprIR::x().step().compile().unwrap();
        assert_eq!(
            step.eval_scalar(&EvalContext::spatial_time([-1e-12, 0.0, 0.0], 0.0))
                .unwrap(),
            0.0
        );
        assert_eq!(
            step.eval_scalar(&EvalContext::spatial_time([0.0, 0.0, 0.0], 0.0))
                .unwrap(),
            1.0
        );
        assert_eq!(
            step.eval_scalar(&EvalContext::spatial_time([2.5, 0.0, 0.0], 0.0))
                .unwrap(),
            1.0
        );
    }
}
