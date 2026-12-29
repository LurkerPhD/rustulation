//! Domain-agnostic micro-operator execution protocol (`OperatorContext`, `WorkflowOperator`,
//! `OperatorRegistry`) (§8.1 #2).
//!
//! Lives in L1 `kernel` so every numerical method plugin (`plugin-fem`, `plugin-fvm`,
//! `plugin-mpm`, future `plugin-fdm`) and orchestration layer can register and execute
//! fine-grained operators over [`StateBag`] with zero upward dependency on `control`.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use serde_json::Value;

use crate::session::CancellationToken;
use crate::state_bag::StateBag;
use crate::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

/// Error domain for L1 operator registry validation.
pub const DOMAIN_OPERATOR: &str = "kernel.operator";

/// Runtime execution context passed to dynamically registered [`WorkflowOperator`]s.
pub struct OperatorContext<'a> {
    /// Optional type-erased host session (e.g. a domain-specific session owned by an
    /// upper control layer). Keeps L1 execution strictly decoupled from any concrete method.
    pub host: Option<&'a mut dyn Any>,
    pub state_bag: &'a mut StateBag,
    pub inputs: &'a BTreeMap<String, String>,
    pub params: &'a Value,
    pub outputs: &'a BTreeMap<String, String>,
    pub cancel: &'a CancellationToken,
}

impl<'a> OperatorContext<'a> {
    /// Constructs an [`OperatorContext`] with no attached host session (standalone / non-session mode).
    pub fn standalone(
        state_bag: &'a mut StateBag,
        inputs: &'a BTreeMap<String, String>,
        params: &'a Value,
        outputs: &'a BTreeMap<String, String>,
        cancel: &'a CancellationToken,
    ) -> Self {
        Self {
            host: None,
            state_bag,
            inputs,
            params,
            outputs,
            cancel,
        }
    }

    /// Constructs an [`OperatorContext`] with an optional typed host session.
    pub fn with_host<T: 'static>(
        host: Option<&'a mut T>,
        state_bag: &'a mut StateBag,
        inputs: &'a BTreeMap<String, String>,
        params: &'a Value,
        outputs: &'a BTreeMap<String, String>,
        cancel: &'a CancellationToken,
    ) -> Self {
        Self {
            host: host.map(|h| h as &mut dyn Any),
            state_bag,
            inputs,
            params,
            outputs,
            cancel,
        }
    }

    /// Borrows the attached host session as `&T` if present and matching type `T`.
    pub fn host_ref<T: 'static>(&self) -> Option<&T> {
        self.host.as_deref().and_then(|h| h.downcast_ref::<T>())
    }

    /// Mutably borrows the attached host session as `&mut T` if present and matching type `T`.
    pub fn host_mut<T: 'static>(&mut self) -> Option<&mut T> {
        self.host.as_deref_mut().and_then(|h| h.downcast_mut::<T>())
    }
}

/// Extensible pure-Rust workflow operator interface (§8.1 #2).
///
/// Allows any numerical method plugin or math/orchestration component to plug into
/// validators and executors without editing closed enums.
pub trait WorkflowOperator: Send + Sync {
    fn op_id(&self) -> &str;

    fn version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    /// Returns `true` if this operator requires an attached host session;
    /// `false` allows standalone or method-agnostic workflows.
    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value>;
}

/// Built-in generic domain-agnostic echo/parameter operator (`"core.echo"`).
#[derive(Debug, Default)]
pub struct BuiltinEchoOperator;

impl WorkflowOperator for BuiltinEchoOperator {
    fn op_id(&self) -> &str {
        "core.echo"
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        Ok(serde_json::json!({
            "op_id": self.op_id(),
            "inputs": ctx.inputs,
            "params": ctx.params,
            "outputs": ctx.outputs,
        }))
    }
}

/// Dynamic registry mapping `op_id -> Arc<dyn WorkflowOperator>`.
#[derive(Clone, Default)]
pub struct OperatorRegistry {
    operators: BTreeMap<String, Arc<dyn WorkflowOperator>>,
}

impl OperatorRegistry {
    /// Creates an empty `OperatorRegistry` with no operators registered.
    pub fn empty() -> Self {
        Self {
            operators: BTreeMap::new(),
        }
    }

    /// Creates an `OperatorRegistry` pre-populated with domain-agnostic L1 core operators (`core.echo`).
    pub fn with_core_builtins() -> Self {
        let mut reg = Self::empty();
        let _ = reg.register(Arc::new(BuiltinEchoOperator));
        reg
    }

    /// Registers a [`WorkflowOperator`] under its `op_id()`.
    pub fn register(&mut self, op: Arc<dyn WorkflowOperator>) -> KernelResult<()> {
        let id = op.op_id().trim();
        if id.is_empty() {
            return Err(DiagnosticError::new(
                ErrorDomain::new(DOMAIN_OPERATOR).as_str(),
                ErrorCode::INVALID_ARGUMENT,
                "WorkflowOperator op_id cannot be empty",
            ));
        }
        self.operators.insert(id.to_string(), op);
        Ok(())
    }

    pub fn get(&self, op_id: &str) -> Option<&Arc<dyn WorkflowOperator>> {
        self.operators.get(op_id)
    }

    pub fn contains(&self, op_id: &str) -> bool {
        self.operators.contains_key(op_id)
    }

    pub fn op_ids(&self) -> Vec<String> {
        self.operators.keys().cloned().collect()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &Arc<dyn WorkflowOperator>)> {
        self.operators.iter().map(|(k, v)| (k.as_str(), v))
    }
}
