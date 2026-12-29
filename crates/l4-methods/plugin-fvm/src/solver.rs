//! FVM algebraic solve driver reusing `kits::algebra` (`LinearSolver`, `IterativeLinearSolver`,
//! `Preconditioner`) via `plugin-solvers` (`FaerLuSolver`, `KrystPcgSolver`, `KrystGmresSolver`),
//! plus microkernel control-plane integration (`FvmCaseArtifact`, `FvmDomainAdapter`,
//! `FvmSolveScalarTransportOperator` -> `fvm.solve_scalar_transport`).

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, FieldBuffer, LocationTag};
use kernel::domain::{
    DomainAdapter, DomainCatalog, DomainEntityEntry, DomainMutationPreview, GenericMutation,
    MutationDiff, MutationDiffEntry, MutationWarning, StateDiff, WarningSeverity,
};
use kernel::operator::{OperatorContext, OperatorRegistry, WorkflowOperator};
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PluginRegistry, PrecondRequirement, Symmetry,
    SystemProperties,
};
use kernel::state_bag::{StateArtifact, StateBag};
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::algebra::{LinearOperator, PrecondChoice, Preconditioner};
use kits::transfer::PointCloudFieldArtifact;
use plugin_solvers::{
    solvers, AmgConfig, AmgPrecondPlugin, Ic0PrecondPlugin, Ilu0PrecondPlugin, JacobiPrecondPlugin,
    SolverFactory, SolverOptions, SOLVER_FAER_LU_ID, SOLVER_GMRES_ID, SOLVER_PCG_ID,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::discretize::{
    assemble_scalar_transport_with_state, compute_flux_balance, compute_gradient,
    BoundaryCondition, ConvectionScheme, FluxBalanceReport, GradientScheme, ScalarTransportSpec,
};
use crate::mesh::FvMesh;
use crate::fvm_error;

/// Canonical `StateBag` slot storing [`FvmCaseArtifact`].
pub const SLOT_FVM_CASE: &str = "fvm.case";

/// Canonical `StateBag` slot storing [`FvmResultArtifact`].
pub const SLOT_FVM_RESULT: &str = "fvm.result";

/// Canonical `OperatorRegistry` identifier for cell-centered FVM scalar transport solve.
pub const OP_FVM_SOLVE_SCALAR_TRANSPORT: &str = "fvm.solve_scalar_transport";

/// Selectable `kits::algebra` linear solver backend for FVM scalar transport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "backend", rename_all = "snake_case")]
pub enum FvmLinearSolverChoice {
    /// Startup-registered real direct backend. FVM assembles general CSC.
    RegisteredDirect { id: String },
    /// Startup-registered Krylov backend with independently validated preconditioner.
    RegisteredIterative {
        id: String,
        tol: f64,
        max_iters: usize,
        restart: usize,
        #[serde(default)]
        precond: PrecondChoice,
    },
    /// Sparse direct partial-pivoting LU (`plugin_solvers::FaerLuSolver`).
    FaerLu,
    /// Preconditioned Conjugate Gradient (`plugin_solvers::KrystPcgSolver` + `JacobiPrecondPlugin`).
    /// Appropriate for symmetric positive definite pure-diffusion systems.
    KrystPcg { tol: f64, max_iters: usize },
    /// Restarted GMRES (`plugin_solvers::KrystGmresSolver` + `JacobiPrecondPlugin`).
    /// Appropriate for general unsymmetric convection-diffusion systems.
    KrystGmres {
        restart: usize,
        tol: f64,
        max_iters: usize,
    },
}

impl Default for FvmLinearSolverChoice {
    fn default() -> Self {
        Self::FaerLu
    }
}

struct IterativeSettings {
    tol: f64,
    max_iters: usize,
    restart: usize,
    precond: PrecondChoice,
}

impl FvmLinearSolverChoice {
    /// Resolve canonical plugin IDs for Rust callers and portable workflow overrides.
    pub fn from_plugin_id(id: &str) -> KernelResult<Self> {
        match solvers().factory(id)? {
            SolverFactory::Direct(_) => Ok(Self::RegisteredDirect { id: id.to_owned() }),
            SolverFactory::Iterative(_) => Ok(Self::RegisteredIterative {
                id: id.to_owned(),
                tol: 1e-10,
                max_iters: 1000,
                restart: 50,
                precond: PrecondChoice::Jacobi,
            }),
            _ => Err(fvm_error(ErrorCode::CAPABILITY_MISMATCH, format!(
                "FVM requires a real linear solver, got '{id}'"
            ))),
        }
    }

    fn resolve(&self) -> KernelResult<(&str, Option<IterativeSettings>)> {
        let (id, settings) = match self {
            Self::FaerLu => (SOLVER_FAER_LU_ID, None),
            Self::RegisteredDirect { id } => (id.as_str(), None),
            Self::KrystPcg { tol, max_iters } => (SOLVER_PCG_ID, Some(IterativeSettings {
                tol: *tol, max_iters: *max_iters, restart: 50, precond: PrecondChoice::Jacobi,
            })),
            Self::KrystGmres { tol, max_iters, restart } => (SOLVER_GMRES_ID, Some(IterativeSettings {
                tol: *tol, max_iters: *max_iters, restart: *restart, precond: PrecondChoice::Jacobi,
            })),
            Self::RegisteredIterative { id, tol, max_iters, restart, precond } => (
                id.as_str(), Some(IterativeSettings {
                    tol: *tol, max_iters: *max_iters, restart: *restart, precond: *precond,
                })
            ),
        };
        match (solvers().factory(id)?, &settings) {
            (SolverFactory::Direct(_), None) => {}
            (SolverFactory::Iterative(_), Some(cfg)) => {
                if !cfg.tol.is_finite() || cfg.tol <= 0.0 || cfg.max_iters == 0 || cfg.restart == 0 {
                    return Err(fvm_error(ErrorCode::INVALID_ARGUMENT, "Invalid FVM Krylov settings"));
                }
            }
            _ => return Err(fvm_error(ErrorCode::CAPABILITY_MISMATCH,
                format!("FVM solver settings do not match plugin '{id}'"))),
        }
        Ok((id, settings))
    }
}

/// Positive diffusion is a weighted graph Laplacian. Each connected component
/// needs a fixed value or positive transient mass for the SPD premise. The
/// decomposition and numerical pivot checks remain the backend's responsibility.
fn transport_properties(
    mesh: &FvMesh, spec: &ScalarTransportSpec, matrix: &CscMatrix,
) -> SystemProperties {
    // Face flux overrides take precedence over the uniform velocity. Each
    // nonzero internal flux contributes unequal transpose entries in both schemes.
    let advective = (0..mesh.num_internal_faces()).any(|f| spec.face_flux(mesh, f) != 0.0);
    let mut definiteness = ExpectedDefiniteness::Unknown;
    if !advective {
        let mut anchored = vec![spec.transient.is_some(); mesh.num_cells()];
        let mut nonnegative = true;
        for patch in mesh.boundary_patches.values() {
            let bc = spec.resolved_patch_bc(&patch.name, patch.is_empty_patch());
            for f in patch.face_range() {
                let flux = spec.face_flux(mesh, f);
                match bc {
                    BoundaryCondition::FixedValue { .. } => {
                        anchored[mesh.owner[f]] |= spec.diffusivity > 0.0
                            || (spec.scheme == ConvectionScheme::Upwind && flux > 0.0);
                    }
                    BoundaryCondition::FixedGradient { .. } | BoundaryCondition::ZeroGradient => {
                        nonnegative &= flux >= 0.0;
                        anchored[mesh.owner[f]] |= flux > 0.0;
                    }
                    BoundaryCondition::Empty => {}
                }
            }
        }
        if nonnegative {
            if spec.diffusivity > 0.0 && !anchored.iter().all(|&fixed| fixed) {
                let mut stack: Vec<_> = (0..mesh.num_cells()).filter(|&i| anchored[i]).collect();
                while let Some(i) = stack.pop() {
                    for &j in mesh.cell_graph.neighbors(i) {
                        if !anchored[j] {
                            anchored[j] = true;
                            stack.push(j);
                        }
                    }
                }
            }
            definiteness = if anchored.iter().all(|&fixed| fixed) {
                ExpectedDefiniteness::PositiveDefinite
            } else {
                ExpectedDefiniteness::PositiveSemiDefinite
            };
        }
    }
    SystemProperties {
        symmetry: if advective { Symmetry::Unsymmetric } else { Symmetry::Symmetric },
        expected_definiteness: definiteness,
        needs_pivoting: if definiteness == ExpectedDefiniteness::PositiveDefinite {
            NeedsPivoting::No
        } else {
            NeedsPivoting::Unknown
        },
        storage: matrix.storage(),
        device: matrix.device(),
        dim: Some((matrix.nrows(), matrix.ncols())),
        precond_requirement: PrecondRequirement::Any,
        is_saddle_point: false,
    }
}

fn preconditioner(
    choice: PrecondChoice, matrix: &CscMatrix,
) -> KernelResult<Option<Arc<dyn Preconditioner>>> {
    Ok(match choice {
        PrecondChoice::Identity => None,
        PrecondChoice::Jacobi => Some(Arc::new(JacobiPrecondPlugin::try_from_csc(matrix)?)),
        PrecondChoice::Ic0 => Some(Arc::new(Ic0PrecondPlugin::try_from_csc(matrix)?)),
        PrecondChoice::Ilu0 => Some(Arc::new(Ilu0PrecondPlugin::try_from_csc(matrix)?)),
        PrecondChoice::Amg => Some(Arc::new(AmgPrecondPlugin::try_from_csc(matrix, AmgConfig::default())?)),
    })
}

/// Complete FVM scalar transport solve result with `LocationTag("Cell")` `FieldBuffer`s.
#[derive(Debug, Clone)]
pub struct FvmSolveResult {
    pub phi: FieldBuffer,
    pub gradient: FieldBuffer,
    pub flux_balance: FluxBalanceReport,
    pub residual_norm: f64,
    pub solver_id: String,
    pub iterations: Option<usize>,
    pub non_orthogonal_correctors: usize,
}

impl FvmSolveResult {
    pub fn phi_slice(&self) -> &[f64] {
        self.phi.as_f64_slice().expect("phi FieldBuffer has F64 dtype")
    }

    pub fn gradient_slice(&self) -> &[f64] {
        self.gradient
            .as_f64_slice()
            .expect("grad_phi FieldBuffer has F64 dtype")
    }
}

/// Discretizes and solves the cell-centered FVM scalar convection-diffusion equation directly
/// through `kits::algebra` (`LinearSolver` / `IterativeLinearSolver` / `Preconditioner`) with
/// ZERO dependency on `kits::variational` or `plugin-fem`.
pub fn solve_scalar_transport(
    mesh: &FvMesh,
    spec: &ScalarTransportSpec,
    solver_choice: &FvmLinearSolverChoice,
    non_orth_correctors: usize,
) -> KernelResult<FvmSolveResult> {
    solve_scalar_transport_with_gradient(
        mesh,
        spec,
        solver_choice,
        non_orth_correctors,
        GradientScheme::GreenGauss,
    )
}

/// Discretizes and solves the cell-centered FVM scalar convection-diffusion equation using the
/// requested [`GradientScheme`] (`GreenGauss` or `LeastSquares`), automatically converging outer
/// deferred-correction passes for `LinearUpwind` / TVD schemes (`Minmod`, `VanLeer`, `Superbee`)
/// and non-orthogonal diffusion correction.
pub fn solve_scalar_transport_with_gradient(
    mesh: &FvMesh,
    spec: &ScalarTransportSpec,
    solver_choice: &FvmLinearSolverChoice,
    non_orth_correctors: usize,
    grad_scheme: GradientScheme,
) -> KernelResult<FvmSolveResult> {
    let n_cells = mesh.num_cells();
    let mut prev_phi: Option<Vec<f64>> = None;
    let mut prev_grad: Option<Vec<[f64; 3]>> = None;
    let mut phi = vec![0.0; n_cells];
    let (id, settings) = solver_choice.resolve()?;
    let mut registry = PluginRegistry::new();
    plugin_solvers::register_plugins(&mut registry)?;
    let pc = settings.as_ref().map_or(PrecondChoice::Identity, |cfg| cfg.precond);
    let pc_id = (pc != PrecondChoice::Identity).then(|| pc.plugin_id());
    let mut last_iters: Option<usize> = None;
    let mut last_res_norm = 0.0;

    let deferred = spec.scheme.requires_deferred_correction();
    let max_passes = if deferred {
        non_orth_correctors.max(40)
    } else {
        non_orth_correctors
    };

    // Cached direct factorization across outer deferred-correction / non-orthogonal passes
    // because the implicit matrix A is invariant across RHS updates.
    let mut cached_numeric: Option<Box<dyn kits::algebra::NumericFactor>> = None;

    for pass in 0..=max_passes {
        let sys = assemble_scalar_transport_with_state(
            mesh,
            spec,
            prev_phi.as_deref(),
            prev_grad.as_deref(),
        )?;
        let versions = VersionChain::new();

        if pass == 0 {
            let properties = transport_properties(mesh, spec, &sys.matrix);
            registry.validate_solver_compatibility(&properties, id, pc_id)?;
            if matches!(pc, PrecondChoice::Ic0 | PrecondChoice::Amg)
                && properties.expected_definiteness != ExpectedDefiniteness::PositiveDefinite
            {
                return Err(fvm_error(
                    ErrorCode::CAPABILITY_MISMATCH,
                    format!("{} requires SPD diffusion", pc.plugin_id()),
                ));
            }
        }
        let mut options = SolverOptions::new(true, 1);
        let outcome = if let Some(cfg) = &settings {
            options.restart = cfg.restart;
            let solver = solvers().iterative(id, options)?;
            let precond = preconditioner(pc, &sys.matrix)?;
            let stats = solver.solve_assembled(
                &sys.matrix, precond, &sys.rhs, &mut phi, cfg.tol, cfg.max_iters,
            )?;
            stats.require_convergence(cfg.tol)?;
            last_iters = Some(stats.iterations);
            Some((cfg.tol, stats))
        } else {
            if cached_numeric.is_none() {
                let solver = solvers().direct(id, options)?;
                let symbolic = solver.analyze(&sys.matrix.pattern(), versions.pattern)?;
                cached_numeric =
                    Some(solver.factorize(symbolic.as_ref(), &sys.matrix, versions.numeric)?);
            }
            cached_numeric
                .as_ref()
                .expect("cached direct factor")
                .solve(&sys.rhs, &mut phi)?;
            None
        };
        let error = kits::algebra::linear_backward_error(&sys.matrix, &phi, &sys.rhs)?;
        kits::algebra::verify_linear_backward_error(error)?;

        // Compute true relative linear residual ||A phi - b||_2 / max(||b||_2, 1.0)
        let mut ax = vec![0.0; n_cells];
        sys.matrix.apply(&phi, &mut ax)?;
        let res_sq: f64 = ax
            .iter()
            .zip(sys.rhs.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let rhs_sq: f64 = sys.rhs.iter().map(|b| b * b).sum();
        last_res_norm = res_sq.sqrt() / rhs_sq.sqrt().max(1.0);

        if !last_res_norm.is_finite() || !phi.iter().all(|v| v.is_finite()) {
            return Err(fvm_error(ErrorCode::NUMERICAL_FAILURE, "Non-finite FVM solver result"));
        }
        if let Some((tol, mut stats)) = outcome {
            stats.final_residual = if rhs_sq > 0.0 { res_sq.sqrt() / rhs_sq.sqrt() } else { res_sq.sqrt() };
            stats.require_convergence(tol)?;
        }

        let converged_outer = if let Some(old) = &prev_phi {
            let max_diff = phi
                .iter()
                .zip(old.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let scale = phi.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            deferred && pass >= non_orth_correctors && max_diff < 1e-11 * scale
        } else {
            false
        };

        let grad = compute_gradient(
            mesh,
            &phi,
            &spec.boundaries,
            &spec.boundary_face_values,
            grad_scheme,
        );
        prev_phi = Some(phi.clone());
        prev_grad = Some(grad);
        if converged_outer {
            break;
        }
    }

    let final_grad = prev_grad.unwrap_or_else(|| vec![[0.0; 3]; n_cells]);
    let flux_balance = compute_flux_balance(mesh, spec, &phi, Some(&final_grad));

    let mut grad_flat = Vec::with_capacity(3 * n_cells);
    for g in &final_grad {
        grad_flat.extend_from_slice(g);
    }

    let cell_loc = LocationTag::new("Cell");
    let phi_buf = FieldBuffer::new_f64("phi", vec![n_cells], cell_loc.clone(), None, phi)?;
    let grad_buf = FieldBuffer::new_f64("grad_phi", vec![n_cells, 3], cell_loc, None, grad_flat)?;

    Ok(FvmSolveResult {
        phi: phi_buf,
        gradient: grad_buf,
        flux_balance,
        residual_norm: last_res_norm,
        solver_id: id.to_owned(),
        iterations: last_iters,
        non_orthogonal_correctors: non_orth_correctors,
    })
}

// ============================================================================
// Control-Plane Integration: StateArtifact, FvmDomainAdapter, fvm.solve_scalar_transport
// ============================================================================

/// Immutable FVM case artifact stored in `StateBag` at [`SLOT_FVM_CASE`].
///
/// Structurally shares `mesh: Arc<FvMesh>` zero-copy across boundary/parameter mutations.
#[derive(Debug, Clone)]
pub struct FvmCaseArtifact {
    pub mesh: Arc<FvMesh>,
    pub spec: ScalarTransportSpec,
    pub solver: FvmLinearSolverChoice,
    pub non_orth_correctors: usize,
}

impl FvmCaseArtifact {
    pub fn new(
        mesh: Arc<FvMesh>,
        spec: ScalarTransportSpec,
        solver: FvmLinearSolverChoice,
    ) -> Self {
        Self {
            mesh,
            spec,
            solver,
            non_orth_correctors: 0,
        }
    }

    pub fn into_state_bag(self) -> StateBag {
        let mut bag = StateBag::new();
        bag.insert(SLOT_FVM_CASE, Arc::new(self));
        bag
    }
}

impl StateArtifact for FvmCaseArtifact {
    fn type_tag(&self) -> &'static str {
        "fvm.case_state"
    }

    fn memory_bytes(&self) -> usize {
        self.mesh.estimated_bytes() + self.spec.source.len() * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// FVM solve result artifact stored in `StateBag` at [`SLOT_FVM_RESULT`].
#[derive(Debug, Clone)]
pub struct FvmResultArtifact {
    pub result: FvmSolveResult,
}

impl StateArtifact for FvmResultArtifact {
    fn type_tag(&self) -> &'static str {
        "fvm.solve_result"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.result.phi.len() + self.result.gradient.len()) * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Domain-agnostic L1 `kernel::domain::DomainAdapter` implementation for cell-centered FVM (`domain_id = "fvm"`).
///
/// Supports transactional mutations over `StateBag`:
/// - `"set_boundary_value"`: `target = patch_name`, `params = { "value": f64 }`
/// - `"set_diffusivity"`: `params = { "diffusivity": f64 }`
/// - `"set_velocity"`: `params = { "velocity": [ux, uy, uz] }`
/// - `"set_convection_scheme"`: `params = { "scheme": "upwind" | "central" }`
#[derive(Debug, Clone, Default)]
pub struct FvmDomainAdapter;

impl FvmDomainAdapter {
    pub fn new() -> Self {
        Self
    }

    fn require_case<'a>(state: &'a StateBag) -> KernelResult<&'a FvmCaseArtifact> {
        state.get::<FvmCaseArtifact>(SLOT_FVM_CASE).ok_or_else(|| {
            fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("StateBag does not contain FVM case at slot '{SLOT_FVM_CASE}'"),
            )
        })
    }
}

impl DomainAdapter for FvmDomainAdapter {
    fn domain_id(&self) -> &str {
        "fvm"
    }

    fn catalog(&self, state: &StateBag) -> KernelResult<DomainCatalog> {
        let art = Self::require_case(state)?;
        let mut entities = Vec::new();
        for patch in art.mesh.boundary_patches.values() {
            let bc = art.spec.boundaries.get(&patch.name);
            entities.push(DomainEntityEntry {
                kind: "boundary_patch".to_string(),
                id: patch.name.clone(),
                name: patch.name.clone(),
                metadata: json!({
                    "patch_type": patch.patch_type,
                    "start_face": patch.start_face,
                    "num_faces": patch.num_faces,
                    "bc": bc,
                }),
            });
        }
        Ok(DomainCatalog {
            domain_id: "fvm".to_string(),
            summary: json!({
                "num_cells": art.mesh.num_cells(),
                "num_faces": art.mesh.num_faces(),
                "num_internal_faces": art.mesh.num_internal_faces(),
                "diffusivity": art.spec.diffusivity,
                "velocity": art.spec.velocity,
                "scheme": art.spec.scheme,
                "solver": art.solver,
            }),
            entities,
        })
    }

    fn preview_mutation(
        &self,
        state: &StateBag,
        mutation: &GenericMutation,
    ) -> KernelResult<DomainMutationPreview> {
        let art = Self::require_case(state)?;
        match mutation.op.as_str() {
            "set_boundary_value" => {
                let patch_name = mutation.target.as_deref().ok_or_else(|| {
                    fvm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        "set_boundary_value requires target patch name",
                    )
                })?;
                if !art.mesh.boundary_patches.contains_key(patch_name) {
                    return Err(fvm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Unknown FVM boundary patch '{patch_name}'"),
                    ));
                }
                let value = mutation
                    .params
                    .get("value")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| {
                        fvm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            "set_boundary_value requires numeric param 'value'",
                        )
                    })?;
                let valid = value.is_finite();
                let mut warnings = Vec::new();
                if !valid {
                    warnings.push(MutationWarning {
                        code: "NON_FINITE_BC".to_string(),
                        severity: WarningSeverity::Error,
                        message: "Boundary value must be finite".to_string(),
                    });
                }
                let before = art.spec.boundaries.get(patch_name).copied();
                Ok(DomainMutationPreview {
                    domain_id: "fvm".to_string(),
                    op: mutation.op.clone(),
                    valid,
                    diffs: vec![MutationDiffEntry {
                        field: format!("boundary.{patch_name}"),
                        before: serde_json::to_value(before).unwrap_or(Value::Null),
                        after: serde_json::to_value(BoundaryCondition::FixedValue { value })
                            .unwrap_or(Value::Null),
                    }],
                    invalidates_topology: false,
                    invalidates_pattern: false,
                    warnings,
                    details: json!({ "patch": patch_name }),
                })
            }
            "set_diffusivity" => {
                let diff = mutation
                    .params
                    .get("diffusivity")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| {
                        fvm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            "set_diffusivity requires numeric param 'diffusivity'",
                        )
                    })?;
                let valid = diff.is_finite() && diff >= 0.0;
                Ok(DomainMutationPreview {
                    domain_id: "fvm".to_string(),
                    op: mutation.op.clone(),
                    valid,
                    diffs: vec![MutationDiffEntry {
                        field: "spec.diffusivity".to_string(),
                        before: json!(art.spec.diffusivity),
                        after: json!(diff),
                    }],
                    invalidates_topology: false,
                    invalidates_pattern: false,
                    warnings: Vec::new(),
                    details: Value::Null,
                })
            }
            "set_velocity" => {
                let vel: [f64; 3] = serde_json::from_value(
                    mutation
                        .params
                        .get("velocity")
                        .cloned()
                        .unwrap_or(Value::Null),
                )
                .map_err(|e| {
                    fvm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Invalid velocity vector: {e}"),
                    )
                })?;
                let valid = vel.iter().all(|v| v.is_finite());
                Ok(DomainMutationPreview {
                    domain_id: "fvm".to_string(),
                    op: mutation.op.clone(),
                    valid,
                    diffs: vec![MutationDiffEntry {
                        field: "spec.velocity".to_string(),
                        before: json!(art.spec.velocity),
                        after: json!(vel),
                    }],
                    invalidates_topology: false,
                    invalidates_pattern: false,
                    warnings: Vec::new(),
                    details: Value::Null,
                })
            }
            "set_convection_scheme" => {
                let scheme: ConvectionScheme = serde_json::from_value(
                    mutation
                        .params
                        .get("scheme")
                        .cloned()
                        .unwrap_or(Value::Null),
                )
                .map_err(|e| {
                    fvm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Invalid convection scheme: {e}"),
                    )
                })?;
                Ok(DomainMutationPreview {
                    domain_id: "fvm".to_string(),
                    op: mutation.op.clone(),
                    valid: true,
                    diffs: vec![MutationDiffEntry {
                        field: "spec.scheme".to_string(),
                        before: serde_json::to_value(art.spec.scheme).unwrap_or(Value::Null),
                        after: serde_json::to_value(scheme).unwrap_or(Value::Null),
                    }],
                    invalidates_topology: false,
                    invalidates_pattern: false,
                    warnings: Vec::new(),
                    details: Value::Null,
                })
            }
            other => Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Unsupported FVM mutation op '{other}'"),
            )),
        }
    }

    fn apply_mutation(
        &self,
        state: &StateBag,
        mutation: &GenericMutation,
    ) -> KernelResult<(StateBag, MutationDiff)> {
        let preview = self.preview_mutation(state, mutation)?;
        if !preview.valid {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("FVM mutation '{}' failed validation", mutation.op),
            ));
        }
        let art = Self::require_case(state)?;
        let mut next = art.clone(); // Arc<FvMesh> cloned zero-copy!
        match mutation.op.as_str() {
            "set_boundary_value" => {
                let patch_name = mutation.target.as_deref().unwrap_or_default();
                let value = mutation.params["value"].as_f64().unwrap_or(0.0);
                next.spec
                    .boundaries
                    .insert(patch_name.to_string(), BoundaryCondition::FixedValue { value });
                // Clear any per-face overrides on that patch so the new uniform BC takes effect.
                if let Some(patch) = next.mesh.boundary_patches.get(patch_name) {
                    for f in patch.face_range() {
                        next.spec.boundary_face_values.remove(&f);
                    }
                }
            }
            "set_diffusivity" => {
                next.spec.diffusivity = mutation.params["diffusivity"].as_f64().unwrap_or(1.0);
            }
            "set_velocity" => {
                next.spec.velocity = serde_json::from_value(mutation.params["velocity"].clone())
                    .map_err(|e| {
                        fvm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            format!("Invalid velocity vector: {e}"),
                        )
                    })?;
            }
            "set_convection_scheme" => {
                next.spec.scheme = serde_json::from_value(mutation.params["scheme"].clone())
                    .map_err(|e| {
                        fvm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            format!("Invalid convection scheme: {e}"),
                        )
                    })?;
            }
            _ => unreachable!("validated in preview_mutation"),
        }

        let mut new_bag = state.clone();
        new_bag.insert(SLOT_FVM_CASE, Arc::new(next));

        let diff = MutationDiff {
            domain_id: "fvm".to_string(),
            op: mutation.op.clone(),
            entries: preview.diffs,
            invalidates_pattern: false,
            summary: format!("Applied FVM mutation '{}'", mutation.op),
        };
        Ok((new_bag, diff))
    }

    fn diff_states(&self, state_a: &StateBag, state_b: &StateBag) -> KernelResult<StateDiff> {
        let a = Self::require_case(state_a)?;
        let b = Self::require_case(state_b)?;
        let mut entries = Vec::new();
        let mut metrics = BTreeMap::new();

        if (a.spec.diffusivity - b.spec.diffusivity).abs() > 0.0 {
            entries.push(MutationDiffEntry {
                field: "spec.diffusivity".to_string(),
                before: json!(a.spec.diffusivity),
                after: json!(b.spec.diffusivity),
            });
            metrics.insert(
                "delta.diffusivity".to_string(),
                b.spec.diffusivity - a.spec.diffusivity,
            );
        }
        if a.spec.velocity != b.spec.velocity {
            entries.push(MutationDiffEntry {
                field: "spec.velocity".to_string(),
                before: json!(a.spec.velocity),
                after: json!(b.spec.velocity),
            });
        }
        if a.spec.scheme != b.spec.scheme {
            entries.push(MutationDiffEntry {
                field: "spec.scheme".to_string(),
                before: serde_json::to_value(a.spec.scheme).unwrap_or(Value::Null),
                after: serde_json::to_value(b.spec.scheme).unwrap_or(Value::Null),
            });
        }
        for name in a
            .spec
            .boundaries
            .keys()
            .chain(b.spec.boundaries.keys())
            .collect::<std::collections::BTreeSet<_>>()
        {
            let ba = a.spec.boundaries.get(name);
            let bb = b.spec.boundaries.get(name);
            if ba != bb {
                entries.push(MutationDiffEntry {
                    field: format!("boundary.{name}"),
                    before: serde_json::to_value(ba).unwrap_or(Value::Null),
                    after: serde_json::to_value(bb).unwrap_or(Value::Null),
                });
                if let (
                    Some(BoundaryCondition::FixedValue { value: va }),
                    Some(BoundaryCondition::FixedValue { value: vb }),
                ) = (ba, bb)
                {
                    metrics.insert(format!("delta.boundary.{name}"), vb - va);
                }
            }
        }

        let mut changed_slots = Vec::new();
        if !entries.is_empty() || !Arc::ptr_eq(&a.mesh, &b.mesh) {
            changed_slots.push(SLOT_FVM_CASE.to_string());
        }

        Ok(StateDiff {
            domain_id: "fvm".to_string(),
            changed_slots,
            entries,
            metrics,
        })
    }
}

/// Pure-Rust `WorkflowOperator` executing `fvm.solve_scalar_transport` through `PortableExecutor`
/// with ZERO FEM `ControlSession` dependency.
pub struct FvmSolveScalarTransportOperator {
    initial_case: Option<Arc<FvmCaseArtifact>>,
}

impl Default for FvmSolveScalarTransportOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl FvmSolveScalarTransportOperator {
    pub fn new() -> Self {
        Self { initial_case: None }
    }

    /// Binds an initial [`FvmCaseArtifact`] fallback used when `ctx.state_bag` does not already
    /// hold a case at [`SLOT_FVM_CASE`] (for standalone `PortableExecutor::execute`).
    pub fn with_initial_case(case: Arc<FvmCaseArtifact>) -> Self {
        Self {
            initial_case: Some(case),
        }
    }
}

impl WorkflowOperator for FvmSolveScalarTransportOperator {
    fn op_id(&self) -> &str {
        OP_FVM_SOLVE_SCALAR_TRANSPORT
    }

    fn version(&self) -> &str {
        crate::crate_version()
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let case_slot = ctx
            .inputs
            .get("case")
            .map(String::as_str)
            .unwrap_or(SLOT_FVM_CASE);
        let result_slot = ctx
            .outputs
            .get("result")
            .map(String::as_str)
            .unwrap_or(SLOT_FVM_RESULT);

        let art = ctx
            .state_bag
            .get::<FvmCaseArtifact>(case_slot)
            .cloned()
            .or_else(|| self.initial_case.as_deref().cloned())
            .ok_or_else(|| {
                fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Operator '{OP_FVM_SOLVE_SCALAR_TRANSPORT}' missing FVM case at slot '{case_slot}'"
                    ),
                )
            })?;

        let solver_choice: FvmLinearSolverChoice = match ctx.params.get("solver") {
            Some(Value::String(id)) => FvmLinearSolverChoice::from_plugin_id(id)?,
            Some(v) if !v.is_null() => serde_json::from_value(v.clone()).map_err(|e| {
                fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Invalid FVM solver override: {e}"),
                )
            })?,
            _ => art.solver.clone(),
        };
        let non_orth = ctx
            .params
            .get("non_orth_correctors")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(art.non_orth_correctors);

        let res = solve_scalar_transport(&art.mesh, &art.spec, &solver_choice, non_orth)?;
        let phi = res.phi_slice();
        let min_phi = phi.iter().copied().fold(f64::INFINITY, f64::min);
        let max_phi = phi.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mean_phi = phi.iter().sum::<f64>() / (phi.len().max(1) as f64);

        let summary = json!({
            "num_cells": art.mesh.num_cells(),
            "solver_id": res.solver_id,
            "iterations": res.iterations,
            "residual_norm": res.residual_norm,
            "flux_imbalance": res.flux_balance.imbalance,
            "min_phi": min_phi,
            "max_phi": max_phi,
            "mean_phi": mean_phi,
            "location": res.phi.meta().location.as_str(),
        });

        let cloud_slot = ctx
            .outputs
            .get("point_cloud")
            .map(String::as_str)
            .unwrap_or("fvm.phi_cloud");
        let cell_centers: Arc<[[f64; 3]]> = Arc::from(art.mesh.cell_centers.clone());
        let phi_field = res.phi.clone();
        ctx.state_bag.insert(
            cloud_slot.to_string(),
            Arc::new(PointCloudFieldArtifact {
                points: cell_centers,
                field: phi_field,
            }),
        );
        ctx.state_bag
            .insert(result_slot.to_string(), Arc::new(FvmResultArtifact { result: res }));

        Ok(summary)
    }
}

/// Registers built-in FVM workflow operators (`fvm.solve_scalar_transport`,
/// `fvm.solve_navier_stokes`) into an `OperatorRegistry`.
pub fn register_fvm_operators(registry: &mut OperatorRegistry) -> KernelResult<()> {
    registry.register(Arc::new(FvmSolveScalarTransportOperator::new()))?;
    registry.register(Arc::new(
        crate::navier_stokes::FvmSolveNavierStokesOperator::new(),
    ))
}
