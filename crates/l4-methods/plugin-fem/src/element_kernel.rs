//! Open Rust `ElementKernel` plugin trait and `ElementRegistry` for L4 `plugin-fem`.
//!
//! Breaks the closed built-in element enum bottleneck: external Rust crates can implement
//! [`ElementKernel`] (custom cohesive elements, piezoelectric/thermo-elastic elements,
//! nonlinear structural springs/bars, higher-order weak forms) and register them into
//! [`ElementRegistry`] / `FemAssembler::with_element_kernel` with ZERO edits to `plugin-fem`.

use std::collections::BTreeMap;
use std::sync::Arc;

use continuum::ConstitutiveModel;
use fem_ir::{CellType, DofKind, ElemId};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

/// Error domain for custom FEM element kernel registration and validation.
pub const DOMAIN_ELEMENT_KERNEL: &str = "plugin.fem.element_kernel";

/// Per-element evaluation inputs supplied by `FemAssembler` to an [`ElementKernel`].
pub struct ElementEvalContext<'a> {
    pub elem_id: ElemId,
    /// Nodal coordinates `[x, y, z]` in canonical element connectivity order (`len == cell_type.num_nodes()`).
    pub coords: &'a [[f64; 3]],
    /// Current element DOF vector in node-major order (`len == coords.len() * node_dofs.len()`).
    pub u_elem: &'a [f64],
    /// Optional registered L3 constitutive model bound to the block's `PropertySpec::material_id`.
    pub material: Option<&'a dyn ConstitutiveModel>,
    /// Optional material scalar parameters from `CaseIR::materials`.
    pub material_params: Option<&'a BTreeMap<String, f64>>,
    /// Custom scalar parameters attached to `ElementBlock::kernel_params`.
    pub kernel_params: &'a BTreeMap<String, f64>,
}

/// Output matrices/vectors returned by [`ElementKernel::evaluate`] for one element.
#[derive(Debug, Clone)]
pub struct ElementEvalOutput {
    /// Row-major `ndof x ndof` element stiffness / tangent matrix `K_e` (required when `need_tangent == true`).
    pub ke: Option<Vec<f64>>,
    /// Element internal force vector `f_int,e` of length `ndof`.
    pub fe_int: Option<Vec<f64>>,
    /// Optional element external/body load vector `f_ext,e` of length `ndof`.
    pub fe_ext: Option<Vec<f64>>,
    /// Whether `ke` is mathematically symmetric (`K_e == K_e^T`).
    pub is_symmetric: bool,
}

/// Open Rust plugin interface for user-defined FEM element formulations & weak forms.
pub trait ElementKernel: Send + Sync {
    /// Unique stable plugin identifier (e.g. `"elem.cohesive_3d"`, `"elem.nonlinear_truss"`).
    fn kernel_id(&self) -> &str;

    /// Cell topology expected by this element kernel.
    fn supported_cell_type(&self) -> CellType;

    /// Ordered list of active DOFs per node in element-local DOF ordering.
    fn node_dofs(&self) -> &'static [DofKind];

    /// Evaluates element tangent stiffness `K_e` (if `need_tangent`) and internal/external forces
    /// at current element displacement `ctx.u_elem`.
    fn evaluate(
        &self,
        ctx: &ElementEvalContext<'_>,
        need_tangent: bool,
    ) -> KernelResult<ElementEvalOutput>;

    /// Optional consistent/lumped element mass matrix `M_e` (row-major `ndof x ndof`).
    fn evaluate_mass(&self, _ctx: &ElementEvalContext<'_>) -> KernelResult<Option<Vec<f64>>> {
        Ok(None)
    }
}

/// Registry mapping `kernel_id -> Arc<dyn ElementKernel>` consulted by `FemAssembler`.
#[derive(Clone, Default)]
pub struct ElementRegistry {
    kernels: BTreeMap<String, Arc<dyn ElementKernel>>,
}

impl ElementRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, kernel: Arc<dyn ElementKernel>) -> KernelResult<()> {
        let id = kernel.kernel_id().trim();
        if id.is_empty() {
            return Err(DiagnosticError::new(
                ErrorDomain::new(DOMAIN_ELEMENT_KERNEL).as_str(),
                ErrorCode::INVALID_ARGUMENT,
                "ElementKernel kernel_id must not be empty",
            ));
        }
        if kernel.node_dofs().is_empty() {
            return Err(DiagnosticError::new(
                ErrorDomain::new(DOMAIN_ELEMENT_KERNEL).as_str(),
                ErrorCode::INVALID_ARGUMENT,
                format!("ElementKernel '{id}' must declare at least one DofKind per node"),
            ));
        }
        self.kernels.insert(id.to_string(), kernel);
        Ok(())
    }

    pub fn get(&self, kernel_id: &str) -> Option<&Arc<dyn ElementKernel>> {
        self.kernels.get(kernel_id)
    }

    pub fn contains(&self, kernel_id: &str) -> bool {
        self.kernels.contains_key(kernel_id)
    }

    pub fn kernel_ids(&self) -> Vec<String> {
        self.kernels.keys().cloned().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }
}
