//! Cell-centered incompressible Navier-Stokes FVM solver implementing steady **SIMPLE** and
//! transient **PISO** with **Rhie-Chow face flux interpolation** on collocated 2D/3D meshes.
//!
//! Solves:
//! - Continuity: `∇ · u = 0`
//! - Momentum: `∂(ρ u)/∂t + ∇ · (ρ u u) - ∇ · (μ ∇u) = -∇p + f`
//!
//! Features:
//! - Collocated Rhie-Chow momentum interpolation preventing pressure checkerboarding
//! - Implicit Patankar under-relaxation (`alpha_u`) and pressure under-relaxation (`alpha_p`)
//! - Steady SIMPLE and transient PISO (configurable `n_piso_correctors`, default 2) with
//!   OpenFOAM `ddtPhiCorr`-equivalent time-step consistency
//! - Full support for `Upwind`, `Central`, `LinearUpwind`, `Minmod`, `VanLeer`, and `Superbee`
//!   convection schemes via deferred correction, plus over-relaxed non-orthogonal diffusion &
//!   pressure correction
//! - Velocity BCs (`FixedValue`, `NoSlip`, `ZeroGradient`, `Slip`, `Empty`), pressure BCs
//!   (`FixedValue`, `ZeroGradient`, `Empty`), automatic symmetric pressure reference pinning
//! - L1 micro-operator (`fvm.solve_navier_stokes`) integrated with `OperatorRegistry` & `StateBag`

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, FieldBuffer, LocationTag, MatrixStorage};
use kernel::operator::{OperatorContext, WorkflowOperator};
use kernel::pass::VersionChain;
use kernel::state_bag::{StateArtifact, StateBag};
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::algebra::{LinearSolver, PrecondChoice, Preconditioner, SymbolicFactor};
use kits::transfer::PointCloudFieldArtifact;
use plugin_solvers::{
    solvers, AmgConfig, AmgPrecondPlugin, Ic0PrecondPlugin, Ilu0PrecondPlugin, JacobiPrecondPlugin,
    SolverOptions, SOLVER_FAER_LU_ID, SOLVER_GMRES_ID, SOLVER_PCG_ID,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::discretize::{
    compute_gradient, high_order_convection_delta, internal_face_weight,
    over_relaxed_decomposition, BoundaryCondition, ConvectionScheme, GradientScheme,
};
use crate::fvm_error;
use crate::mesh::{vec3_add, vec3_dot, vec3_norm, vec3_scale, vec3_sub, FvMesh};
use crate::solver::FvmLinearSolverChoice;

/// Canonical `StateBag` slot storing [`FvmNavierStokesCaseArtifact`].
pub const SLOT_FVM_NS_CASE: &str = "fvm.ns_case";

/// Canonical `StateBag` slot storing [`FvmNavierStokesResultArtifact`].
pub const SLOT_FVM_NS_RESULT: &str = "fvm.ns_result";

/// Canonical `OperatorRegistry` identifier for FVM incompressible Navier-Stokes solve.
pub const OP_FVM_SOLVE_NAVIER_STOKES: &str = "fvm.solve_navier_stokes";

/// Velocity boundary condition applied on a named FVM boundary patch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VelocityBc {
    /// Prescribed velocity vector (inlet, moving lid, or stationary wall).
    FixedValue { value: [f64; 3] },
    /// No-slip stationary wall (`u = [0, 0, 0]`).
    NoSlip,
    /// Zero normal velocity gradient (`∂u/∂n = 0`, typical pressure outlet/inlet).
    ZeroGradient,
    /// Free-slip / symmetry wall (`u · n = 0`, zero tangential shear stress).
    Slip,
    /// 2D extruded empty front/back patch.
    Empty,
}

/// Pressure boundary condition applied on a named FVM boundary patch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PressureBc {
    /// Prescribed pressure (`p = value`, typical pressure outlet or pressure inlet).
    FixedValue { value: f64 },
    /// Homogeneous Neumann (`∂p/∂n = 0`, walls and velocity inlets).
    ZeroGradient,
    /// 2D extruded empty front/back patch.
    Empty,
}

/// Pressure-velocity coupling algorithm selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PressureVelocityAlgorithm {
    /// Steady-state Semi-Implicit Method for Pressure-Linked Equations (OpenFOAM `simpleFoam`).
    #[default]
    Simple,
    /// Transient Pressure-Implicit with Splitting of Operators (OpenFOAM `icoFoam` / `pisoFoam`).
    Piso,
}

/// Complete physical and numerical specification for collocated incompressible Navier-Stokes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NavierStokesSpec {
    /// Pressure-velocity coupling algorithm (`Simple` or `Piso`).
    pub algorithm: PressureVelocityAlgorithm,
    /// Kinematic viscosity `ν = μ / ρ > 0`.
    pub nu: f64,
    /// Constant fluid density `ρ > 0` (default `1.0` for OpenFOAM kinematic pressure form).
    pub rho: f64,
    /// Momentum convection discretization scheme.
    pub scheme: ConvectionScheme,
    /// Cell gradient reconstruction scheme (`GreenGauss` or `LeastSquares`).
    pub grad_scheme: GradientScheme,
    /// Velocity boundary conditions per named boundary patch.
    pub velocity_bcs: BTreeMap<String, VelocityBc>,
    /// Pressure boundary conditions per named boundary patch.
    pub pressure_bcs: BTreeMap<String, PressureBc>,
    /// Optional per-face Dirichlet velocity overrides (for spatially-varying inlet profiles).
    pub boundary_u_face_values: BTreeMap<usize, [f64; 3]>,
    /// Optional per-face Dirichlet pressure overrides.
    pub boundary_p_face_values: BTreeMap<usize, f64>,
    /// Optional per-cell body force vector `f_c` (N/m³, empty for zero body force).
    pub body_force: Vec<[f64; 3]>,
    /// Optional initial cell velocity field (length `num_cells`, empty for uniform zero).
    pub initial_velocity: Vec<[f64; 3]>,
    /// Optional initial cell pressure field (length `num_cells`, empty for uniform zero).
    pub initial_pressure: Vec<f64>,
    /// Momentum under-relaxation factor `α_u ∈ (0, 1]` (SIMPLE default `0.7`).
    pub alpha_u: f64,
    /// Pressure under-relaxation factor `α_p ∈ (0, 1]` (SIMPLE default `0.3`).
    pub alpha_p: f64,
    /// Reference cell index for pinning pressure when all pressure BCs are Neumann.
    pub p_ref_cell: usize,
    /// Reference pressure value pinned at `p_ref_cell` when all pressure BCs are Neumann.
    pub p_ref_value: f64,
    /// Convergence tolerance for steady SIMPLE (on both momentum and continuity residuals).
    pub tolerance: f64,
    /// Maximum outer SIMPLE iterations.
    pub max_iterations: usize,
    /// Time step `Δt > 0` for transient PISO.
    pub dt: f64,
    /// Number of time steps for transient PISO.
    pub num_steps: usize,
    /// Number of PISO pressure-velocity corrector loops per time step (standard default `2`).
    pub n_piso_correctors: usize,
    /// Number of extra non-orthogonal pressure corrector passes (default `0` on orthogonal meshes).
    pub n_non_orth_correctors: usize,
}

impl NavierStokesSpec {
    /// Creates a steady SIMPLE specification with standard OpenFOAM relaxation defaults
    /// (`alpha_u = 0.7`, `alpha_p = 0.3`, `rho = 1.0`, `scheme = LinearUpwind`).
    pub fn steady_simple(nu: f64) -> Self {
        Self {
            algorithm: PressureVelocityAlgorithm::Simple,
            nu,
            rho: 1.0,
            scheme: ConvectionScheme::LinearUpwind,
            grad_scheme: GradientScheme::GreenGauss,
            velocity_bcs: BTreeMap::new(),
            pressure_bcs: BTreeMap::new(),
            boundary_u_face_values: BTreeMap::new(),
            boundary_p_face_values: BTreeMap::new(),
            body_force: Vec::new(),
            initial_velocity: Vec::new(),
            initial_pressure: Vec::new(),
            alpha_u: 0.7,
            alpha_p: 0.3,
            p_ref_cell: 0,
            p_ref_value: 0.0,
            tolerance: 1e-7,
            max_iterations: 1000,
            dt: 0.01,
            num_steps: 100,
            n_piso_correctors: 2,
            n_non_orth_correctors: 0,
        }
    }

    /// Creates a transient PISO specification with 2 pressure corrector loops per time step.
    pub fn transient_piso(nu: f64, dt: f64, num_steps: usize) -> Self {
        let mut s = Self::steady_simple(nu);
        s.algorithm = PressureVelocityAlgorithm::Piso;
        s.alpha_u = 1.0;
        s.alpha_p = 1.0;
        s.dt = dt;
        s.num_steps = num_steps;
        s.n_piso_correctors = 2;
        s
    }

    pub fn validate(&self, mesh: &FvMesh) -> KernelResult<()> {
        if !self.nu.is_finite() || self.nu <= 0.0 {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Kinematic viscosity nu must be finite and > 0, got {}", self.nu),
            ));
        }
        if !self.rho.is_finite() || self.rho <= 0.0 {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Density rho must be finite and > 0, got {}", self.rho),
            ));
        }
        if !self.alpha_u.is_finite() || self.alpha_u <= 0.0 || self.alpha_u > 1.0 {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("alpha_u must be in (0, 1], got {}", self.alpha_u),
            ));
        }
        if !self.alpha_p.is_finite() || self.alpha_p <= 0.0 || self.alpha_p > 1.0 {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("alpha_p must be in (0, 1], got {}", self.alpha_p),
            ));
        }
        if self.p_ref_cell >= mesh.num_cells() {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "p_ref_cell {} out of bounds (num_cells={})",
                    self.p_ref_cell,
                    mesh.num_cells()
                ),
            ));
        }
        if !self.body_force.is_empty() && self.body_force.len() != mesh.num_cells() {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "body_force length {} != num_cells {}",
                    self.body_force.len(),
                    mesh.num_cells()
                ),
            ));
        }
        if !self.initial_velocity.is_empty() && self.initial_velocity.len() != mesh.num_cells() {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "initial_velocity length {} != num_cells {}",
                    self.initial_velocity.len(),
                    mesh.num_cells()
                ),
            ));
        }
        if !self.initial_pressure.is_empty() && self.initial_pressure.len() != mesh.num_cells() {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "initial_pressure length {} != num_cells {}",
                    self.initial_pressure.len(),
                    mesh.num_cells()
                ),
            ));
        }
        if self.algorithm == PressureVelocityAlgorithm::Piso {
            if !self.dt.is_finite() || self.dt <= 0.0 {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("PISO dt must be finite and > 0, got {}", self.dt),
                ));
            }
            if self.n_piso_correctors == 0 {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "PISO n_piso_correctors must be >= 1",
                ));
            }
        }
        Ok(())
    }

    #[inline]
    fn resolved_u_bc(&self, patch_name: &str, patch_is_empty: bool) -> VelocityBc {
        if let Some(&bc) = self.velocity_bcs.get(patch_name) {
            bc
        } else if patch_is_empty {
            VelocityBc::Empty
        } else {
            VelocityBc::NoSlip
        }
    }

    #[inline]
    fn resolved_p_bc(&self, patch_name: &str, patch_is_empty: bool) -> PressureBc {
        if let Some(&bc) = self.pressure_bcs.get(patch_name) {
            bc
        } else if patch_is_empty {
            PressureBc::Empty
        } else {
            PressureBc::ZeroGradient
        }
    }
}

/// Residual snapshot recorded at each SIMPLE iteration or PISO time step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IterationResidual {
    pub step: usize,
    pub time: f64,
    pub momentum_residual: f64,
    pub continuity_residual: f64,
    pub pressure_correction_norm: f64,
}

/// Complete incompressible Navier-Stokes FVM solve result.
#[derive(Debug, Clone)]
pub struct NavierStokesResult {
    /// Cell-centered velocity field (`shape = [num_cells, 3]`, `LocationTag("Cell")`).
    pub velocity: FieldBuffer,
    /// Cell-centered pressure field (`shape = [num_cells]`, `LocationTag("Cell")`).
    pub pressure: FieldBuffer,
    /// Divergence-free face volume fluxes `F_f = u_f · S_f` (length `mesh.num_faces()`).
    pub face_fluxes: Vec<f64>,
    /// Algorithm executed (`Simple` or `Piso`).
    pub algorithm: PressureVelocityAlgorithm,
    /// Number of SIMPLE iterations or PISO time steps completed.
    pub iterations: usize,
    /// Final simulation time (`0.0` for steady SIMPLE; `num_steps * dt` for PISO).
    pub final_time: f64,
    /// Whether steady SIMPLE converged within `spec.tolerance` (always `true` for completed PISO).
    pub converged: bool,
    /// Final normalized momentum residual.
    pub momentum_residual: f64,
    /// Final normalized continuity residual (pre-correction mass imbalance for SIMPLE,
    /// post-correction discrete continuity residual for PISO).
    pub continuity_residual: f64,
    /// Post-correction cell-wise mass continuity L2 residual `||div(phi)||_2`.
    pub post_correction_continuity_residual: f64,
    /// Per-iteration / per-step residual history.
    pub history: Vec<IterationResidual>,
}

impl NavierStokesResult {
    /// Returns the flat `[u0, v0, w0, u1, v1, w1, ...]` velocity slice.
    pub fn velocity_slice(&self) -> &[f64] {
        self.velocity
            .as_f64_slice()
            .expect("velocity FieldBuffer has F64 dtype")
    }

    /// Returns the cell-centered `[u, v, w]` velocity vector at cell `c`.
    #[inline]
    pub fn cell_velocity(&self, c: usize) -> [f64; 3] {
        let s = self.velocity_slice();
        [s[3 * c], s[3 * c + 1], s[3 * c + 2]]
    }

    /// Returns the cell-centered pressure slice.
    pub fn pressure_slice(&self) -> &[f64] {
        self.pressure
            .as_f64_slice()
            .expect("pressure FieldBuffer has F64 dtype")
    }
}

/// Cached linear solver wrapper reusing `LinearSolver` + `SymbolicFactor` across SIMPLE/PISO
/// iterations for direct solvers while delegating cleanly to `plugin-solvers`.
struct CachedLinearBackend {
    choice: FvmLinearSolverChoice,
    cached_solver: Option<Box<dyn LinearSolver>>,
    cached_sym: Option<Box<dyn SymbolicFactor>>,
    versions: VersionChain,
    cached_col_ptrs: Vec<usize>,
    cached_row_indices: Vec<usize>,
}

impl CachedLinearBackend {
    fn new(choice: FvmLinearSolverChoice) -> Self {
        Self {
            choice,
            cached_solver: None,
            cached_sym: None,
            versions: VersionChain::new(),
            cached_col_ptrs: Vec::new(),
            cached_row_indices: Vec::new(),
        }
    }

    fn build_precond(
        choice: PrecondChoice,
        matrix: &CscMatrix,
    ) -> KernelResult<Option<Arc<dyn Preconditioner>>> {
        Ok(match choice {
            PrecondChoice::Identity => None,
            PrecondChoice::Jacobi => Some(Arc::new(JacobiPrecondPlugin::try_from_csc(matrix)?)),
            PrecondChoice::Ic0 => Some(Arc::new(Ic0PrecondPlugin::try_from_csc(matrix)?)),
            PrecondChoice::Ilu0 => Some(Arc::new(Ilu0PrecondPlugin::try_from_csc(matrix)?)),
            PrecondChoice::Amg => Some(Arc::new(AmgPrecondPlugin::try_from_csc(
                matrix,
                AmgConfig::default(),
            )?)),
        })
    }

    /// Factorizes `matrix` and solves for one or more RHS vectors sharing the exact same matrix.
    fn solve_multi(&mut self, matrix: &CscMatrix, rhss: &[&[f64]], xs: &mut [&mut [f64]]) -> KernelResult<()> {
        debug_assert_eq!(rhss.len(), xs.len());

        match &self.choice {
            FvmLinearSolverChoice::FaerLu => {
                self.solve_direct_multi(SOLVER_FAER_LU_ID, matrix, rhss, xs)
            }
            FvmLinearSolverChoice::RegisteredDirect { id } => {
                let id_owned = id.clone();
                self.solve_direct_multi(&id_owned, matrix, rhss, xs)
            }
            FvmLinearSolverChoice::KrystPcg { tol, max_iters } => {
                self.solve_iter_multi(SOLVER_PCG_ID, *tol, *max_iters, 50, PrecondChoice::Jacobi, matrix, rhss, xs)
            }
            FvmLinearSolverChoice::KrystGmres { restart, tol, max_iters } => {
                self.solve_iter_multi(SOLVER_GMRES_ID, *tol, *max_iters, *restart, PrecondChoice::Jacobi, matrix, rhss, xs)
            }
            FvmLinearSolverChoice::RegisteredIterative {
                id,
                tol,
                max_iters,
                restart,
                precond,
            } => self.solve_iter_multi(id, *tol, *max_iters, *restart, *precond, matrix, rhss, xs),
        }
    }

    fn solve_direct_multi(
        &mut self,
        id: &str,
        matrix: &CscMatrix,
        rhss: &[&[f64]],
        xs: &mut [&mut [f64]],
    ) -> KernelResult<()> {
        if self.cached_solver.is_none() {
            let options = SolverOptions::new(true, 1);
            self.cached_solver = Some(solvers().direct(id, options)?);
        }
        let solver = self.cached_solver.as_ref().expect("cached direct solver");
        let pat = matrix.pattern();
        let pattern_matches = self.cached_sym.is_some()
            && self.cached_col_ptrs == pat.col_ptrs()
            && self.cached_row_indices == pat.row_indices();
        if !pattern_matches {
            self.versions = self.versions.bump_pattern();
            self.cached_sym = Some(solver.analyze(&pat, self.versions.pattern)?);
            self.cached_col_ptrs = pat.col_ptrs().to_vec();
            self.cached_row_indices = pat.row_indices().to_vec();
        } else {
            self.versions = self.versions.bump_numeric();
        }
        let numeric = solver.factorize(
            self.cached_sym.as_ref().expect("cached symbolic factor").as_ref(),
            matrix,
            self.versions.numeric,
        )?;
        for (rhs, x) in rhss.iter().zip(xs.iter_mut()) {
            numeric.solve(rhs, x)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_iter_multi(
        &self,
        id: &str,
        tol: f64,
        max_iters: usize,
        restart: usize,
        precond_choice: PrecondChoice,
        matrix: &CscMatrix,
        rhss: &[&[f64]],
        xs: &mut [&mut [f64]],
    ) -> KernelResult<()> {
        let mut options = SolverOptions::new(true, 1);
        options.restart = restart;
        let solver = solvers().iterative(id, options)?;
        let precond = Self::build_precond(precond_choice, matrix)?;
        for (rhs, x) in rhss.iter().zip(xs.iter_mut()) {
            let stats = solver.solve_assembled(matrix, precond.clone(), rhs, x, tol, max_iters)?;
            stats.require_convergence(tol)?;
        }
        Ok(())
    }

    /// Factorizes `matrix` and returns a handle for multiple sequential RHS solves (used in PISO
    /// corrector loops and non-orthogonal pressure correctors).
    fn factorize_or_solve_sequence<F>(
        &mut self,
        matrix: &CscMatrix,
        mut body: F,
    ) -> KernelResult<()>
    where
        F: FnMut(&mut dyn FnMut(&[f64], &mut [f64]) -> KernelResult<()>) -> KernelResult<()>,
    {
        match &self.choice {
            FvmLinearSolverChoice::FaerLu => {
                self.run_direct_sequence(SOLVER_FAER_LU_ID, matrix, body)
            }
            FvmLinearSolverChoice::RegisteredDirect { id } => {
                let id_owned = id.clone();
                self.run_direct_sequence(&id_owned, matrix, body)
            }
            FvmLinearSolverChoice::KrystPcg { tol, max_iters } => {
                let (tol, max_iters) = (*tol, *max_iters);
                let mut options = SolverOptions::new(true, 1);
                options.restart = 50;
                let solver = solvers().iterative(SOLVER_PCG_ID, options)?;
                let precond = Self::build_precond(PrecondChoice::Jacobi, matrix)?;
                let mut solve_fn = |rhs: &[f64], x: &mut [f64]| -> KernelResult<()> {
                    let stats = solver.solve_assembled(
                        matrix,
                        precond.clone(),
                        rhs,
                        x,
                        tol,
                        max_iters,
                    )?;
                    stats.require_convergence(tol)
                };
                body(&mut solve_fn)
            }
            FvmLinearSolverChoice::KrystGmres {
                restart,
                tol,
                max_iters,
            } => {
                let (restart, tol, max_iters) = (*restart, *tol, *max_iters);
                let mut options = SolverOptions::new(true, 1);
                options.restart = restart;
                let solver = solvers().iterative(SOLVER_GMRES_ID, options)?;
                let precond = Self::build_precond(PrecondChoice::Jacobi, matrix)?;
                let mut solve_fn = |rhs: &[f64], x: &mut [f64]| -> KernelResult<()> {
                    let stats = solver.solve_assembled(
                        matrix,
                        precond.clone(),
                        rhs,
                        x,
                        tol,
                        max_iters,
                    )?;
                    stats.require_convergence(tol)
                };
                body(&mut solve_fn)
            }
            FvmLinearSolverChoice::RegisteredIterative {
                id,
                tol,
                max_iters,
                restart,
                precond: pc,
            } => {
                let (tol, max_iters, restart, pc) = (*tol, *max_iters, *restart, *pc);
                let mut options = SolverOptions::new(true, 1);
                options.restart = restart;
                let solver = solvers().iterative(id, options)?;
                let precond = Self::build_precond(pc, matrix)?;
                let mut solve_fn = |rhs: &[f64], x: &mut [f64]| -> KernelResult<()> {
                    let stats = solver.solve_assembled(
                        matrix,
                        precond.clone(),
                        rhs,
                        x,
                        tol,
                        max_iters,
                    )?;
                    stats.require_convergence(tol)
                };
                body(&mut solve_fn)
            }
        }
    }

    fn run_direct_sequence<F>(
        &mut self,
        id: &str,
        matrix: &CscMatrix,
        mut body: F,
    ) -> KernelResult<()>
    where
        F: FnMut(&mut dyn FnMut(&[f64], &mut [f64]) -> KernelResult<()>) -> KernelResult<()>,
    {
        if self.cached_solver.is_none() {
            let options = SolverOptions::new(true, 1);
            self.cached_solver = Some(solvers().direct(id, options)?);
        }
        let solver = self.cached_solver.as_ref().expect("cached direct solver");
        let pat = matrix.pattern();
        let pattern_matches = self.cached_sym.is_some()
            && self.cached_col_ptrs == pat.col_ptrs()
            && self.cached_row_indices == pat.row_indices();
        if !pattern_matches {
            self.versions = self.versions.bump_pattern();
            self.cached_sym = Some(solver.analyze(&pat, self.versions.pattern)?);
            self.cached_col_ptrs = pat.col_ptrs().to_vec();
            self.cached_row_indices = pat.row_indices().to_vec();
        } else {
            self.versions = self.versions.bump_numeric();
        }
        let numeric = solver.factorize(
            self.cached_sym.as_ref().expect("cached symbolic factor").as_ref(),
            matrix,
            self.versions.numeric,
        )?;
        let mut solve_fn = |rhs: &[f64], x: &mut [f64]| -> KernelResult<()> { numeric.solve(rhs, x) };
        body(&mut solve_fn)
    }
}

/// Checks whether the problem is purely 2D in the xy-plane (all empty z-patches, constant cell z,
/// zero z-velocity BCs and body force) so the z-momentum solve can be skipped cleanly.
fn detect_is_2d_xy(mesh: &FvMesh, spec: &NavierStokesSpec) -> bool {
    let has_empty = mesh
        .boundary_patches
        .values()
        .any(|p| p.is_empty_patch() || matches!(spec.velocity_bcs.get(&p.name), Some(VelocityBc::Empty)));
    if !has_empty {
        return false;
    }
    let z0 = mesh.cell_centers[0][2];
    if !mesh.cell_centers.iter().all(|c| (c[2] - z0).abs() < 1e-12) {
        return false;
    }
    for bc in spec.velocity_bcs.values() {
        if let VelocityBc::FixedValue { value } = bc {
            if value[2].abs() > 1e-15 {
                return false;
            }
        }
    }
    if spec.boundary_u_face_values.values().any(|v| v[2].abs() > 1e-15) {
        return false;
    }
    if spec.body_force.iter().any(|f| f[2].abs() > 1e-15) {
        return false;
    }
    if spec.initial_velocity.iter().any(|u| u[2].abs() > 1e-15) {
        return false;
    }
    true
}

/// Converts Navier-Stokes [`PressureBc`] map into scalar [`BoundaryCondition`] map for gradient reconstruction.
fn pressure_scalar_bcs(
    mesh: &FvMesh,
    spec: &NavierStokesSpec,
    zero_fixed_values: bool,
) -> (BTreeMap<String, BoundaryCondition>, BTreeMap<usize, f64>) {
    let mut bcs = BTreeMap::new();
    for patch in mesh.boundary_patches.values() {
        let pbc = spec.resolved_p_bc(&patch.name, patch.is_empty_patch());
        let sbc = match pbc {
            PressureBc::FixedValue { value } => BoundaryCondition::FixedValue {
                value: if zero_fixed_values { 0.0 } else { value },
            },
            PressureBc::ZeroGradient => BoundaryCondition::ZeroGradient,
            PressureBc::Empty => BoundaryCondition::Empty,
        };
        bcs.insert(patch.name.clone(), sbc);
    }
    let face_vals = if zero_fixed_values {
        BTreeMap::new()
    } else {
        spec.boundary_p_face_values.clone()
    };
    (bcs, face_vals)
}

/// Converts Navier-Stokes [`VelocityBc`] map into scalar [`BoundaryCondition`] map for component `k`.
fn velocity_component_scalar_bcs(
    mesh: &FvMesh,
    spec: &NavierStokesSpec,
    k: usize,
) -> (BTreeMap<String, BoundaryCondition>, BTreeMap<usize, f64>) {
    let mut bcs = BTreeMap::new();
    for patch in mesh.boundary_patches.values() {
        let ubc = spec.resolved_u_bc(&patch.name, patch.is_empty_patch());
        let sbc = match ubc {
            VelocityBc::FixedValue { value } => BoundaryCondition::FixedValue { value: value[k] },
            VelocityBc::NoSlip => BoundaryCondition::FixedValue { value: 0.0 },
            VelocityBc::ZeroGradient | VelocityBc::Slip => BoundaryCondition::ZeroGradient,
            VelocityBc::Empty => BoundaryCondition::Empty,
        };
        bcs.insert(patch.name.clone(), sbc);
    }
    let face_vals: BTreeMap<usize, f64> = spec
        .boundary_u_face_values
        .iter()
        .map(|(&f, v)| (f, v[k]))
        .collect();
    (bcs, face_vals)
}

/// Computes boundary face velocity value for a `FixedValue` or `NoSlip` patch.
#[inline]
fn boundary_fixed_u(spec: &NavierStokesSpec, bc: VelocityBc, f: usize) -> [f64; 3] {
    if let Some(&override_u) = spec.boundary_u_face_values.get(&f) {
        return override_u;
    }
    match bc {
        VelocityBc::FixedValue { value } => value,
        VelocityBc::NoSlip => [0.0; 3],
        _ => [0.0; 3],
    }
}

/// Computes boundary face pressure value for a `FixedValue` pressure patch.
#[inline]
fn boundary_fixed_p(spec: &NavierStokesSpec, bc: PressureBc, f: usize) -> f64 {
    if let Some(&override_p) = spec.boundary_p_face_values.get(&f) {
        return override_p;
    }
    match bc {
        PressureBc::FixedValue { value } => value,
        _ => 0.0,
    }
}

/// Computes cell-wise mass continuity imbalance `r_P = Σ_{f ∈ ∂V_P} ρ F_f` and returns its
/// normalized L2 norm.
fn compute_continuity_residual(mesh: &FvMesh, rho: f64, face_fluxes: &[f64]) -> (Vec<f64>, f64) {
    let n_cells = mesh.num_cells();
    let n_internal = mesh.num_internal_faces();
    let mut div = vec![0.0_f64; n_cells];
    let mut flux_scale = 0.0_f64;

    for f in 0..n_internal {
        let mf = rho * face_fluxes[f];
        div[mesh.owner[f]] += mf;
        div[mesh.neighbour[f]] -= mf;
        flux_scale += mf.abs();
    }
    for patch in mesh.boundary_patches.values() {
        if patch.is_empty_patch() {
            continue;
        }
        for f in patch.face_range() {
            let mf = rho * face_fluxes[f];
            div[mesh.owner[f]] += mf;
            flux_scale += mf.abs();
        }
    }
    let l2 = div.iter().map(|v| v * v).sum::<f64>().sqrt();
    let norm = l2 / (flux_scale / (n_cells as f64).sqrt()).max(1.0);
    (div, norm)
}

/// Assembled collocated momentum operator storing diagonal `a_p_unrelaxed`, relaxed diagonal
/// `a_p_relaxed`, off-diagonal face coefficients `(owner_off_diag, nbr_off_diag)` for exact
/// PISO `H(u)` evaluation, and per-component RHS vectors (both without and with pressure gradient).
struct MomentumAssembly {
    /// Implicit momentum matrix (shared across components when no `Slip` wall is present;
    /// otherwise one matrix per active component).
    matrices: Vec<CscMatrix>,
    /// Whether a single matrix is shared across all active components.
    shared_matrix: bool,
    /// Unrelaxed diagonal coefficients `a_P` per cell (and per component if not shared).
    a_p_unrelaxed: Vec<Vec<f64>>,
    /// Relaxed diagonal coefficients `A_P = a_P / alpha_u` per cell (shared or per component).
    a_p_relaxed: Vec<Vec<f64>>,
    /// Per internal face `(a_PN, a_NP)`: coefficient of `u_N` in P's eq and `u_P` in N's eq.
    off_diag_internal: Vec<(f64, f64)>,
    /// RHS without pressure gradient term `b_P^{no-p}` (for PISO `H(u) = b^{no-p} - Σ a_N u_N`).
    rhs_no_pressure: Vec<Vec<f64>>,
    /// Full momentum predictor RHS (including `-V_P ∇p_P` and Patankar relaxation term).
    rhs_predictor: Vec<Vec<f64>>,
}

/// Assembles the collocated momentum equations for all active velocity components.
#[allow(clippy::too_many_arguments)]
fn assemble_momentum(
    mesh: &FvMesh,
    spec: &NavierStokesSpec,
    n_comp: usize,
    u_curr: &[[f64; 3]],
    u_old_time: Option<&[[f64; 3]]>,
    face_fluxes: &[f64],
    grad_p: &[[f64; 3]],
    grad_u: &[Vec<[f64; 3]>],
    alpha_u: f64,
    dt: Option<f64>,
) -> KernelResult<MomentumAssembly> {
    let n_cells = mesh.num_cells();
    let n_internal = mesh.num_internal_faces();
    let rho = spec.rho;
    let mu = spec.rho * spec.nu;

    let has_slip = mesh
        .boundary_patches
        .values()
        .any(|p| matches!(spec.resolved_u_bc(&p.name, p.is_empty_patch()), VelocityBc::Slip));
    let n_mats = if has_slip { n_comp } else { 1 };

    let mut diag_unrelaxed = vec![vec![0.0_f64; n_cells]; n_mats];
    let mut off_diag_internal = vec![(0.0_f64, 0.0_f64); n_internal];
    let mut rhs_no_p = vec![vec![0.0_f64; n_cells]; n_comp];

    // 1. Body force source term: V_c * f_c
    if !spec.body_force.is_empty() {
        for c in 0..n_cells {
            for k in 0..n_comp {
                rhs_no_p[k][c] += mesh.cell_volumes[c] * spec.body_force[c][k];
            }
        }
    }

    // 2. Transient backward-Euler term (for PISO): (ρ V_c / Δt) (u_c - u_c^old)
    if let (Some(dt_val), Some(u_n)) = (dt, u_old_time) {
        for c in 0..n_cells {
            let coeff = rho * mesh.cell_volumes[c] / dt_val;
            for m in 0..n_mats {
                diag_unrelaxed[m][c] += coeff;
            }
            for k in 0..n_comp {
                rhs_no_p[k][c] += coeff * u_n[c][k];
            }
        }
    }

    // Prepare component slices for high-order deferred convection
    let mut u_comp_slices = vec![vec![0.0_f64; n_cells]; n_comp];
    for c in 0..n_cells {
        for k in 0..n_comp {
            u_comp_slices[k][c] = u_curr[c][k];
        }
    }

    // 3. Internal faces: diffusion (over-relaxed orthogonal + non-orth deferred) + convection
    for f in 0..n_internal {
        let p = mesh.owner[f];
        let n = mesh.neighbour[f];
        let sf = mesh.face_areas[f];
        let d = vec3_sub(mesh.cell_centers[n], mesh.cell_centers[p]);

        let (orth_geom, tf) = over_relaxed_decomposition(sf, d)?;
        let d_f = mu * orth_geom;
        let gf = internal_face_weight(mesh, f);

        // Symmetric diffusion contributions
        for m in 0..n_mats {
            diag_unrelaxed[m][p] += d_f;
            diag_unrelaxed[m][n] += d_f;
        }
        let mut a_pn = -d_f;
        let mut a_np = -d_f;

        // Explicit non-orthogonal diffusion deferred correction
        if vec3_norm(tf) > 1e-14 * mesh.face_area_mags[f] {
            for k in 0..n_comp {
                let grad_f = vec3_add(
                    vec3_scale(grad_u[k][p], gf),
                    vec3_scale(grad_u[k][n], 1.0 - gf),
                );
                let q_nonorth = mu * vec3_dot(grad_f, tf);
                rhs_no_p[k][p] += q_nonorth;
                rhs_no_p[k][n] -= q_nonorth;
            }
        }

        // Convection: implicit first-order upwind (strictly M-matrix!) + explicit deferred
        // correction for Central / LinearUpwind / TVD (Minmod, VanLeer, Superbee).
        let m_dot = rho * face_fluxes[f];
        if m_dot != 0.0 {
            if m_dot >= 0.0 {
                for m in 0..n_mats {
                    diag_unrelaxed[m][p] += m_dot;
                }
                a_np -= m_dot;
            } else {
                a_pn += m_dot; // m_dot < 0
                for m in 0..n_mats {
                    diag_unrelaxed[m][n] -= m_dot;
                }
            }

            match spec.scheme {
                ConvectionScheme::Upwind => {}
                ConvectionScheme::Central => {
                    // Deferred correction: φ_f^{CD} - φ_f^{UD}
                    for k in 0..n_comp {
                        let u_up = if m_dot >= 0.0 { u_curr[p][k] } else { u_curr[n][k] };
                        let u_cd = gf * u_curr[p][k] + (1.0 - gf) * u_curr[n][k];
                        let q_dc = m_dot * (u_cd - u_up);
                        rhs_no_p[k][p] -= q_dc;
                        rhs_no_p[k][n] += q_dc;
                    }
                }
                ConvectionScheme::LinearUpwind
                | ConvectionScheme::Minmod
                | ConvectionScheme::VanLeer
                | ConvectionScheme::Superbee => {
                    for k in 0..n_comp {
                        let delta = high_order_convection_delta(
                            mesh,
                            f,
                            m_dot,
                            spec.scheme,
                            &u_comp_slices[k],
                            &grad_u[k],
                        );
                        if delta != 0.0 {
                            let q_dc = m_dot * delta;
                            rhs_no_p[k][p] -= q_dc;
                            rhs_no_p[k][n] += q_dc;
                        }
                    }
                }
            }
        }

        off_diag_internal[f] = (a_pn, a_np);
    }

    // 4. Boundary faces
    for patch in mesh.boundary_patches.values() {
        let ubc = spec.resolved_u_bc(&patch.name, patch.is_empty_patch());
        if matches!(ubc, VelocityBc::Empty) {
            continue;
        }
        for f in patch.face_range() {
            let p = mesh.owner[f];
            let sf = mesh.face_areas[f];
            let sf_mag = mesh.face_area_mags[f];
            let d_b = vec3_sub(mesh.face_centers[f], mesh.cell_centers[p]);
            let m_dot = rho * face_fluxes[f];

            match ubc {
                VelocityBc::Empty => {}
                VelocityBc::FixedValue { .. } | VelocityBc::NoSlip => {
                    let u_b = boundary_fixed_u(spec, ubc, f);
                    let (orth_geom, tf) = over_relaxed_decomposition(sf, d_b)?;
                    let d_b_coeff = mu * orth_geom;
                    for m in 0..n_mats {
                        diag_unrelaxed[m][p] += d_b_coeff;
                    }
                    let has_nonorth = vec3_norm(tf) > 1e-14 * sf_mag;
                    for k in 0..n_comp {
                        rhs_no_p[k][p] += d_b_coeff * u_b[k];
                        if has_nonorth {
                            rhs_no_p[k][p] += mu * vec3_dot(grad_u[k][p], tf);
                        }
                        if m_dot != 0.0 {
                            // Fixed boundary velocity carries known convective flux m_dot * u_b
                            rhs_no_p[k][p] -= m_dot * u_b[k];
                        }
                    }
                }
                VelocityBc::ZeroGradient => {
                    // Zero diffusive flux; convective flux uses u_b = u_P.
                    if m_dot > 0.0 {
                        for m in 0..n_mats {
                            diag_unrelaxed[m][p] += m_dot;
                        }
                    } else if m_dot < 0.0 {
                        // Inflow on ZeroGradient boundary (e.g. pressure-driven inlet):
                        // keep matrix strictly M-matrix via explicit inflow flux, exact at steady state.
                        for k in 0..n_comp {
                            rhs_no_p[k][p] -= m_dot * u_curr[p][k];
                        }
                    }
                }
                VelocityBc::Slip => {
                    // Normal component u · n = 0 (Dirichlet-like normal shear), tangential zero-gradient.
                    let (orth_geom, _tf) = over_relaxed_decomposition(sf, d_b)?;
                    let d_b_coeff = mu * orth_geom;
                    let n_hat = vec3_scale(sf, 1.0 / sf_mag);
                    for k in 0..n_comp {
                        let nk = n_hat[k];
                        if nk.abs() > 1e-14 {
                            diag_unrelaxed[k][p] += d_b_coeff * nk * nk;
                            // Cross-component projection for non-axis-aligned slip walls
                            let mut cross = 0.0;
                            for j in 0..n_comp {
                                if j != k {
                                    cross += n_hat[j] * u_curr[p][j];
                                }
                            }
                            rhs_no_p[k][p] -= d_b_coeff * nk * cross;
                        }
                    }
                }
            }
        }
    }

    // 5. Apply Patankar implicit under-relaxation and pressure gradient source
    let mut a_p_relaxed = vec![vec![0.0_f64; n_cells]; n_mats];
    for m in 0..n_mats {
        for c in 0..n_cells {
            let ap = diag_unrelaxed[m][c];
            if !ap.is_finite() || ap <= 0.0 {
                return Err(fvm_error(
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("Non-positive momentum diagonal at cell {c}: {ap}"),
                ));
            }
            a_p_relaxed[m][c] = ap / alpha_u;
        }
    }

    let mut rhs_predictor = vec![vec![0.0_f64; n_cells]; n_comp];
    let relax_factor = (1.0 - alpha_u) / alpha_u;
    for k in 0..n_comp {
        let m = if has_slip { k } else { 0 };
        for c in 0..n_cells {
            rhs_predictor[k][c] = rhs_no_p[k][c] - mesh.cell_volumes[c] * grad_p[c][k]
                + relax_factor * diag_unrelaxed[m][c] * u_curr[c][k];
        }
    }

    // 6. Build CSC matrix (once if shared, or per component if Slip walls exist)
    let mut matrices = Vec::with_capacity(n_mats);
    for m in 0..n_mats {
        let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(n_cells + 2 * n_internal);
        for c in 0..n_cells {
            triplets.push((c, c, a_p_relaxed[m][c]));
        }
        for f in 0..n_internal {
            let p = mesh.owner[f];
            let n = mesh.neighbour[f];
            let (a_pn, a_np) = off_diag_internal[f];
            triplets.push((p, n, a_pn));
            triplets.push((n, p, a_np));
        }
        matrices.push(CscMatrix::from_triplets(
            n_cells,
            n_cells,
            MatrixStorage::General,
            &triplets,
        )?);
    }

    Ok(MomentumAssembly {
        matrices,
        shared_matrix: !has_slip,
        a_p_unrelaxed: diag_unrelaxed,
        a_p_relaxed,
        off_diag_internal,
        rhs_no_pressure: rhs_no_p,
        rhs_predictor,
    })
}

/// Checks if any non-empty boundary patch has `PressureBc::FixedValue`.
fn has_fixed_pressure_bc(mesh: &FvMesh, spec: &NavierStokesSpec) -> bool {
    mesh.boundary_patches.values().any(|p| {
        matches!(
            spec.resolved_p_bc(&p.name, p.is_empty_patch()),
            PressureBc::FixedValue { .. }
        )
    })
}

/// Assembles the symmetric pressure Poisson matrix `A_p` with over-relaxed orthogonal coefficients
/// `ρ D_f |S_f|² / (S_f · d)` and symmetric reference cell pinning when all pressure BCs are Neumann.
fn assemble_pressure_matrix(
    mesh: &FvMesh,
    spec: &NavierStokesSpec,
    d_cell: &[f64],
    pin_ref: bool,
) -> KernelResult<(CscMatrix, Vec<f64>)> {
    let n_cells = mesh.num_cells();
    let n_internal = mesh.num_internal_faces();
    let rho = spec.rho;
    let ref_cell = spec.p_ref_cell;

    let mut diag = vec![0.0_f64; n_cells];
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(n_cells + 2 * n_internal);
    let mut d_face_coeff = vec![0.0_f64; mesh.num_faces()];

    for f in 0..n_internal {
        let p = mesh.owner[f];
        let n = mesh.neighbour[f];
        let sf = mesh.face_areas[f];
        let d = vec3_sub(mesh.cell_centers[n], mesh.cell_centers[p]);
        let (orth_geom, _tf) = over_relaxed_decomposition(sf, d)?;
        let gf = internal_face_weight(mesh, f);
        let d_f = gf * d_cell[p] + (1.0 - gf) * d_cell[n];
        let coeff = rho * d_f * orth_geom;
        d_face_coeff[f] = d_f * orth_geom;

        diag[p] += coeff;
        diag[n] += coeff;
        if !(pin_ref && (p == ref_cell || n == ref_cell)) {
            triplets.push((p, n, -coeff));
            triplets.push((n, p, -coeff));
        }
    }

    for patch in mesh.boundary_patches.values() {
        let pbc = spec.resolved_p_bc(&patch.name, patch.is_empty_patch());
        if let PressureBc::FixedValue { .. } = pbc {
            for f in patch.face_range() {
                let p = mesh.owner[f];
                let sf = mesh.face_areas[f];
                let d_b = vec3_sub(mesh.face_centers[f], mesh.cell_centers[p]);
                let (orth_geom, _tf) = over_relaxed_decomposition(sf, d_b)?;
                let coeff = rho * d_cell[p] * orth_geom;
                d_face_coeff[f] = d_cell[p] * orth_geom;
                diag[p] += coeff;
            }
        }
    }

    for c in 0..n_cells {
        if pin_ref && c == ref_cell {
            triplets.push((c, c, 1.0));
        } else {
            triplets.push((c, c, diag[c]));
        }
    }

    let matrix = CscMatrix::from_triplets(n_cells, n_cells, MatrixStorage::General, &triplets)?;
    Ok((matrix, d_face_coeff))
}

/// Initializes face volume fluxes `F_f = u_f · S_f` consistently with boundary conditions.
fn initialize_face_fluxes(mesh: &FvMesh, spec: &NavierStokesSpec, u: &[[f64; 3]]) -> Vec<f64> {
    let n_faces = mesh.num_faces();
    let n_internal = mesh.num_internal_faces();
    let mut fluxes = vec![0.0_f64; n_faces];

    for f in 0..n_internal {
        let p = mesh.owner[f];
        let n = mesh.neighbour[f];
        let gf = internal_face_weight(mesh, f);
        let u_f = vec3_add(vec3_scale(u[p], gf), vec3_scale(u[n], 1.0 - gf));
        fluxes[f] = vec3_dot(u_f, mesh.face_areas[f]);
    }
    for patch in mesh.boundary_patches.values() {
        let ubc = spec.resolved_u_bc(&patch.name, patch.is_empty_patch());
        for f in patch.face_range() {
            fluxes[f] = match ubc {
                VelocityBc::FixedValue { .. } => {
                    vec3_dot(boundary_fixed_u(spec, ubc, f), mesh.face_areas[f])
                }
                VelocityBc::NoSlip | VelocityBc::Slip | VelocityBc::Empty => 0.0,
                VelocityBc::ZeroGradient => vec3_dot(u[mesh.owner[f]], mesh.face_areas[f]),
            };
        }
    }
    fluxes
}

/// Computes velocity component gradients `∇u_k` for all active components.
fn compute_velocity_gradients(
    mesh: &FvMesh,
    spec: &NavierStokesSpec,
    u: &[[f64; 3]],
    n_comp: usize,
) -> Vec<Vec<[f64; 3]>> {
    let n_cells = mesh.num_cells();
    let mut grads = Vec::with_capacity(n_comp);
    let mut comp = vec![0.0_f64; n_cells];
    for k in 0..n_comp {
        for c in 0..n_cells {
            comp[c] = u[c][k];
        }
        let (bcs, fvals) = velocity_component_scalar_bcs(mesh, spec, k);
        grads.push(compute_gradient(mesh, &comp, &bcs, &fvals, spec.grad_scheme));
    }
    grads
}

/// Computes normalized momentum residual `||A_u u_old - b||_2 / max(||b||_2, 1e-12)` or velocity step change.
fn velocity_relative_change(u_new: &[[f64; 3]], u_old: &[[f64; 3]], n_comp: usize) -> f64 {
    let mut diff_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for (un, uo) in u_new.iter().zip(u_old.iter()) {
        for k in 0..n_comp {
            let d = un[k] - uo[k];
            diff_sq += d * d;
            ref_sq += un[k] * un[k];
        }
    }
    diff_sq.sqrt() / ref_sq.sqrt().max(1e-12)
}

/// Packages velocity and pressure arrays into L1 `FieldBuffer`s with `LocationTag("Cell")`.
#[allow(clippy::too_many_arguments)]
fn build_ns_result(
    u: &[[f64; 3]],
    p: Vec<f64>,
    face_fluxes: Vec<f64>,
    algorithm: PressureVelocityAlgorithm,
    iterations: usize,
    final_time: f64,
    converged: bool,
    momentum_residual: f64,
    continuity_residual: f64,
    post_correction_continuity_residual: f64,
    history: Vec<IterationResidual>,
) -> KernelResult<NavierStokesResult> {
    let n_cells = u.len();
    let mut u_flat = Vec::with_capacity(3 * n_cells);
    for v in u {
        u_flat.extend_from_slice(v);
    }
    let cell_loc = LocationTag::new("Cell");
    let velocity = FieldBuffer::new_f64("U", vec![n_cells, 3], cell_loc.clone(), None, u_flat)?;
    let pressure = FieldBuffer::new_f64("p", vec![n_cells], cell_loc, None, p)?;
    Ok(NavierStokesResult {
        velocity,
        pressure,
        face_fluxes,
        algorithm,
        iterations,
        final_time,
        converged,
        momentum_residual,
        continuity_residual,
        post_correction_continuity_residual,
        history,
    })
}

/// Solves incompressible Navier-Stokes equations using either steady **SIMPLE** or transient **PISO**
/// according to `spec.algorithm`.
pub fn solve_navier_stokes(
    mesh: &FvMesh,
    spec: &NavierStokesSpec,
    solver_choice: &FvmLinearSolverChoice,
) -> KernelResult<NavierStokesResult> {
    spec.validate(mesh)?;
    match spec.algorithm {
        PressureVelocityAlgorithm::Simple => solve_simple(mesh, spec, solver_choice),
        PressureVelocityAlgorithm::Piso => solve_piso(mesh, spec, solver_choice),
    }
}

/// Steady-state **SIMPLE** (Semi-Implicit Method for Pressure-Linked Equations) with collocated
/// **Rhie-Chow** face flux interpolation.
pub fn solve_simple(
    mesh: &FvMesh,
    spec: &NavierStokesSpec,
    solver_choice: &FvmLinearSolverChoice,
) -> KernelResult<NavierStokesResult> {
    spec.validate(mesh)?;
    let n_cells = mesh.num_cells();
    let n_internal = mesh.num_internal_faces();
    let rho = spec.rho;
    let is_2d = detect_is_2d_xy(mesh, spec);
    let n_comp = if is_2d { 2 } else { 3 };
    let pin_ref = !has_fixed_pressure_bc(mesh, spec);

    let mut u = if spec.initial_velocity.is_empty() {
        vec![[0.0_f64; 3]; n_cells]
    } else {
        spec.initial_velocity.clone()
    };
    let mut p = if spec.initial_pressure.is_empty() {
        vec![0.0_f64; n_cells]
    } else {
        spec.initial_pressure.clone()
    };
    let mut face_fluxes = initialize_face_fluxes(mesh, spec, &u);

    let (p_bcs, p_fvals) = pressure_scalar_bcs(mesh, spec, false);
    let (p_prime_bcs, p_prime_fvals) = pressure_scalar_bcs(mesh, spec, true);

    let mut mom_backend = CachedLinearBackend::new(solver_choice.clone());
    let mut p_backend = CachedLinearBackend::new(solver_choice.clone());

    let mut history = Vec::with_capacity(spec.max_iterations.min(2048));
    let mut converged = false;
    let mut last_mom_res = f64::INFINITY;
    let mut last_cont_res = f64::INFINITY;
    let mut last_post_cont_res = f64::INFINITY;
    let mut iters_done = 0usize;

    for iter in 1..=spec.max_iterations {
        iters_done = iter;
        let u_old = u.clone();

        // 1. Reconstruct cell pressure gradient ∇p and velocity gradients ∇u_k
        let grad_p = compute_gradient(mesh, &p, &p_bcs, &p_fvals, spec.grad_scheme);
        let grad_u = compute_velocity_gradients(mesh, spec, &u, n_comp);

        // 2. Assemble & solve momentum predictor with Patankar implicit under-relaxation
        let mom = assemble_momentum(
            mesh,
            spec,
            n_comp,
            &u,
            None,
            &face_fluxes,
            &grad_p,
            &grad_u,
            spec.alpha_u,
            None,
        )?;

        let mut u_star_comps = vec![vec![0.0_f64; n_cells]; n_comp];
        for c in 0..n_cells {
            for k in 0..n_comp {
                u_star_comps[k][c] = u[c][k];
            }
        }
        if mom.shared_matrix {
            let rhss: Vec<&[f64]> = mom.rhs_predictor.iter().map(Vec::as_slice).collect();
            let mut xs: Vec<&mut [f64]> = u_star_comps.iter_mut().map(Vec::as_mut_slice).collect();
            mom_backend.solve_multi(&mom.matrices[0], &rhss, &mut xs)?;
        } else {
            for k in 0..n_comp {
                let rhss = [mom.rhs_predictor[k].as_slice()];
                let mut xs = [u_star_comps[k].as_mut_slice()];
                mom_backend.solve_multi(&mom.matrices[k], &rhss, &mut xs)?;
            }
        }

        let mut u_star = vec![[0.0_f64; 3]; n_cells];
        for c in 0..n_cells {
            for k in 0..n_comp {
                u_star[c][k] = u_star_comps[k][c];
            }
        }

        // Compute consistent reciprocal momentum diagonal D_P = V_P / A_P (A_P = a_P / alpha_u)
        let d_cell: Vec<f64> = (0..n_cells)
            .map(|c| {
                let ap = if mom.shared_matrix {
                    mom.a_p_relaxed[0][c]
                } else {
                    (0..n_comp).map(|k| mom.a_p_relaxed[k][c]).sum::<f64>() / (n_comp as f64)
                };
                mesh.cell_volumes[c] / ap
            })
            .collect();

        // 3. Rhie-Chow predicted face volume fluxes F_f^*
        let mut phi_star = vec![0.0_f64; mesh.num_faces()];
        for f in 0..n_internal {
            let own = mesh.owner[f];
            let nbr = mesh.neighbour[f];
            let sf = mesh.face_areas[f];
            let d = vec3_sub(mesh.cell_centers[nbr], mesh.cell_centers[own]);
            let (orth_geom, _tf) = over_relaxed_decomposition(sf, d)?;
            let gf = internal_face_weight(mesh, f);

            let u_f_lin = vec3_add(vec3_scale(u_star[own], gf), vec3_scale(u_star[nbr], 1.0 - gf));
            let grad_p_f = vec3_add(vec3_scale(grad_p[own], gf), vec3_scale(grad_p[nbr], 1.0 - gf));
            let d_f = gf * d_cell[own] + (1.0 - gf) * d_cell[nbr];

            let rc_corr = d_f * orth_geom * ((p[nbr] - p[own]) - vec3_dot(grad_p_f, d));
            phi_star[f] = vec3_dot(u_f_lin, sf) - rc_corr;
        }
        for patch in mesh.boundary_patches.values() {
            let ubc = spec.resolved_u_bc(&patch.name, patch.is_empty_patch());
            let pbc = spec.resolved_p_bc(&patch.name, patch.is_empty_patch());
            for f in patch.face_range() {
                let own = mesh.owner[f];
                let sf = mesh.face_areas[f];
                phi_star[f] = match ubc {
                    VelocityBc::FixedValue { .. } => vec3_dot(boundary_fixed_u(spec, ubc, f), sf),
                    VelocityBc::NoSlip | VelocityBc::Slip | VelocityBc::Empty => 0.0,
                    VelocityBc::ZeroGradient => {
                        let base = vec3_dot(u_star[own], sf);
                        if matches!(pbc, PressureBc::FixedValue { .. }) {
                            let p_b = boundary_fixed_p(spec, pbc, f);
                            let d_b = vec3_sub(mesh.face_centers[f], mesh.cell_centers[own]);
                            let (orth_geom, _tf) = over_relaxed_decomposition(sf, d_b)?;
                            let rc_corr = d_cell[own]
                                * orth_geom
                                * ((p_b - p[own]) - vec3_dot(grad_p[own], d_b));
                            base - rc_corr
                        } else {
                            base
                        }
                    }
                };
            }
        }

        // Continuity imbalance before pressure correction
        let (div_star, cont_res) = compute_continuity_residual(mesh, rho, &phi_star);

        // 4. Assemble and solve pressure-correction Poisson equation A_p * p' = -div(rho * F^*)
        let (p_matrix, d_face_coeff) = assemble_pressure_matrix(mesh, spec, &d_cell, pin_ref)?;
        let mut p_prime = vec![0.0_f64; n_cells];
        let mut grad_p_prime = vec![[0.0_f64; 3]; n_cells];

        p_backend.factorize_or_solve_sequence(&p_matrix, |solve_fn| {
            for non_orth in 0..=spec.n_non_orth_correctors {
                let mut rhs_p: Vec<f64> = div_star.iter().map(|&v| -v).collect();
                if non_orth > 0 {
                    for f in 0..n_internal {
                        let own = mesh.owner[f];
                        let nbr = mesh.neighbour[f];
                        let sf = mesh.face_areas[f];
                        let d = vec3_sub(mesh.cell_centers[nbr], mesh.cell_centers[own]);
                        let (_orth, tf) = over_relaxed_decomposition(sf, d)?;
                        if vec3_norm(tf) > 1e-14 * mesh.face_area_mags[f] {
                            let gf = internal_face_weight(mesh, f);
                            let d_f = gf * d_cell[own] + (1.0 - gf) * d_cell[nbr];
                            let gp_f = vec3_add(
                                vec3_scale(grad_p_prime[own], gf),
                                vec3_scale(grad_p_prime[nbr], 1.0 - gf),
                            );
                            let q_no = rho * d_f * vec3_dot(gp_f, tf);
                            rhs_p[own] += q_no;
                            rhs_p[nbr] -= q_no;
                        }
                    }
                }
                if pin_ref {
                    rhs_p[spec.p_ref_cell] = 0.0;
                }
                p_prime.fill(0.0);
                solve_fn(&rhs_p, &mut p_prime)?;
                grad_p_prime =
                    compute_gradient(mesh, &p_prime, &p_prime_bcs, &p_prime_fvals, spec.grad_scheme);
            }
            Ok(())
        })?;

        // 5. Correct face fluxes (strictly mass-conserving), cell velocities, and pressure
        for f in 0..n_internal {
            let own = mesh.owner[f];
            let nbr = mesh.neighbour[f];
            let mut flux_corr = -d_face_coeff[f] * (p_prime[nbr] - p_prime[own]);
            if spec.n_non_orth_correctors > 0 {
                let sf = mesh.face_areas[f];
                let d = vec3_sub(mesh.cell_centers[nbr], mesh.cell_centers[own]);
                let (_orth, tf) = over_relaxed_decomposition(sf, d)?;
                if vec3_norm(tf) > 1e-14 * mesh.face_area_mags[f] {
                    let gf = internal_face_weight(mesh, f);
                    let d_f = gf * d_cell[own] + (1.0 - gf) * d_cell[nbr];
                    let gp_f = vec3_add(
                        vec3_scale(grad_p_prime[own], gf),
                        vec3_scale(grad_p_prime[nbr], 1.0 - gf),
                    );
                    flux_corr -= d_f * vec3_dot(gp_f, tf);
                }
            }
            face_fluxes[f] = phi_star[f] + flux_corr;
        }
        for patch in mesh.boundary_patches.values() {
            let pbc = spec.resolved_p_bc(&patch.name, patch.is_empty_patch());
            for f in patch.face_range() {
                let own = mesh.owner[f];
                face_fluxes[f] = if matches!(pbc, PressureBc::FixedValue { .. }) {
                    // p'_b = 0 -> F'_b = -D_P * orth_geom * (0 - p'_P) = +d_face_coeff[f] * p'_P
                    phi_star[f] + d_face_coeff[f] * p_prime[own]
                } else {
                    phi_star[f]
                };
            }
        }

        for c in 0..n_cells {
            for k in 0..n_comp {
                u[c][k] = u_star[c][k] - d_cell[c] * grad_p_prime[c][k];
            }
            p[c] += spec.alpha_p * p_prime[c];
        }
        if pin_ref {
            let shift = spec.p_ref_value - p[spec.p_ref_cell];
            for val in &mut p {
                *val += shift;
            }
        }

        if !u.iter().all(|v| v.iter().all(|x| x.is_finite())) || !p.iter().all(|x| x.is_finite()) {
            return Err(fvm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!("SIMPLE diverged with non-finite values at iteration {iter}"),
            ));
        }

        let mom_res = velocity_relative_change(&u, &u_old, n_comp);
        let p_corr_norm = p_prime.iter().map(|v| v * v).sum::<f64>().sqrt()
            / p.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
        let (_, post_cont_res) = compute_continuity_residual(mesh, rho, &face_fluxes);

        last_mom_res = mom_res;
        last_cont_res = cont_res;
        last_post_cont_res = post_cont_res;
        history.push(IterationResidual {
            step: iter,
            time: 0.0,
            momentum_residual: mom_res,
            continuity_residual: cont_res,
            pressure_correction_norm: p_corr_norm,
        });

        if iter >= 5 && mom_res < spec.tolerance && cont_res < spec.tolerance {
            converged = true;
            break;
        }
    }

    build_ns_result(
        &u,
        p,
        face_fluxes,
        PressureVelocityAlgorithm::Simple,
        iters_done,
        0.0,
        converged,
        last_mom_res,
        last_cont_res,
        last_post_cont_res,
        history,
    )
}

/// Transient **PISO** (Pressure-Implicit with Splitting of Operators — Issa 1986 / OpenFOAM `icoFoam`)
/// with configurable pressure-velocity corrector loops (`spec.n_piso_correctors`, default 2) and
/// `ddtPhiCorr` collocated time-step consistency.
pub fn solve_piso(
    mesh: &FvMesh,
    spec: &NavierStokesSpec,
    solver_choice: &FvmLinearSolverChoice,
) -> KernelResult<NavierStokesResult> {
    spec.validate(mesh)?;
    let n_cells = mesh.num_cells();
    let n_internal = mesh.num_internal_faces();
    let rho = spec.rho;
    let dt = spec.dt;
    let is_2d = detect_is_2d_xy(mesh, spec);
    let n_comp = if is_2d { 2 } else { 3 };
    let pin_ref = !has_fixed_pressure_bc(mesh, spec);

    let mut u = if spec.initial_velocity.is_empty() {
        vec![[0.0_f64; 3]; n_cells]
    } else {
        spec.initial_velocity.clone()
    };
    let mut p = if spec.initial_pressure.is_empty() {
        vec![0.0_f64; n_cells]
    } else {
        spec.initial_pressure.clone()
    };
    let mut face_fluxes = initialize_face_fluxes(mesh, spec, &u);

    let (p_bcs, p_fvals) = pressure_scalar_bcs(mesh, spec, false);

    let mut mom_backend = CachedLinearBackend::new(solver_choice.clone());
    let mut p_backend = CachedLinearBackend::new(solver_choice.clone());

    let mut history = Vec::with_capacity(spec.num_steps);
    let mut last_mom_res = 0.0_f64;
    let mut last_cont_res = 0.0_f64;
    let mut current_time = 0.0_f64;

    for step in 1..=spec.num_steps {
        current_time = (step as f64) * dt;
        let u_old = u.clone();
        let phi_old = face_fluxes.clone();
        let p_old = p.clone();

        // 1. Reconstruct gradients from previous time level
        let grad_p_old = compute_gradient(mesh, &p, &p_bcs, &p_fvals, spec.grad_scheme);
        let grad_u_old = compute_velocity_gradients(mesh, spec, &u, n_comp);

        // 2. Momentum predictor (alpha_u = 1.0, transient backward-Euler)
        let mom = assemble_momentum(
            mesh,
            spec,
            n_comp,
            &u_old,
            Some(&u_old),
            &phi_old,
            &grad_p_old,
            &grad_u_old,
            1.0,
            Some(dt),
        )?;

        let mut u_pred_comps = vec![vec![0.0_f64; n_cells]; n_comp];
        for c in 0..n_cells {
            for k in 0..n_comp {
                u_pred_comps[k][c] = u_old[c][k];
            }
        }
        if mom.shared_matrix {
            let rhss: Vec<&[f64]> = mom.rhs_predictor.iter().map(Vec::as_slice).collect();
            let mut xs: Vec<&mut [f64]> = u_pred_comps.iter_mut().map(Vec::as_mut_slice).collect();
            mom_backend.solve_multi(&mom.matrices[0], &rhss, &mut xs)?;
        } else {
            for k in 0..n_comp {
                let rhss = [mom.rhs_predictor[k].as_slice()];
                let mut xs = [u_pred_comps[k].as_mut_slice()];
                mom_backend.solve_multi(&mom.matrices[k], &rhss, &mut xs)?;
            }
        }

        for c in 0..n_cells {
            for k in 0..n_comp {
                u[c][k] = u_pred_comps[k][c];
            }
        }

        // Reciprocal diagonal D_P = V_P / A_P
        let d_cell: Vec<f64> = (0..n_cells)
            .map(|c| {
                let ap = if mom.shared_matrix {
                    mom.a_p_unrelaxed[0][c]
                } else {
                    (0..n_comp).map(|k| mom.a_p_unrelaxed[k][c]).sum::<f64>() / (n_comp as f64)
                };
                mesh.cell_volumes[c] / ap
            })
            .collect();

        // 3. Assemble pressure Poisson matrix ONCE per time step and reuse across all PISO correctors!
        let (p_matrix, d_face_coeff) = assemble_pressure_matrix(mesh, spec, &d_cell, pin_ref)?;
        let mut grad_p = grad_p_old;

        p_backend.factorize_or_solve_sequence(&p_matrix, |solve_fn| {
            for _corr in 0..spec.n_piso_correctors {
                // 3a. Evaluate H(u) / A_P = (b^{no-p} - Σ_N a_N u_N) / A_P
                let mut h_by_a = vec![[0.0_f64; 3]; n_cells];
                for c in 0..n_cells {
                    for k in 0..n_comp {
                        h_by_a[c][k] = mom.rhs_no_pressure[k][c];
                    }
                }
                for f in 0..n_internal {
                    let own = mesh.owner[f];
                    let nbr = mesh.neighbour[f];
                    let (a_pn, a_np) = mom.off_diag_internal[f];
                    for k in 0..n_comp {
                        h_by_a[own][k] -= a_pn * u[nbr][k];
                        h_by_a[nbr][k] -= a_np * u[own][k];
                    }
                }
                for c in 0..n_cells {
                    for k in 0..n_comp {
                        let m = if mom.shared_matrix { 0 } else { k };
                        h_by_a[c][k] /= mom.a_p_unrelaxed[m][c];
                    }
                }

                // 3b. Compute phi_HbyA including OpenFOAM ddtPhiCorr for small-dt collocated stability
                let mut phi_hbya = vec![0.0_f64; mesh.num_faces()];
                for f in 0..n_internal {
                    let own = mesh.owner[f];
                    let nbr = mesh.neighbour[f];
                    let sf = mesh.face_areas[f];
                    let gf = internal_face_weight(mesh, f);

                    let h_f = vec3_add(vec3_scale(h_by_a[own], gf), vec3_scale(h_by_a[nbr], 1.0 - gf));
                    let u_old_f = vec3_add(
                        vec3_scale(u_old[own], gf),
                        vec3_scale(u_old[nbr], 1.0 - gf),
                    );
                    let d_f = gf * d_cell[own] + (1.0 - gf) * d_cell[nbr];
                    let ddt_corr = (rho / dt) * d_f * (phi_old[f] - vec3_dot(u_old_f, sf));
                    phi_hbya[f] = vec3_dot(h_f, sf) + ddt_corr;
                }
                for patch in mesh.boundary_patches.values() {
                    let ubc = spec.resolved_u_bc(&patch.name, patch.is_empty_patch());
                    for f in patch.face_range() {
                        let own = mesh.owner[f];
                        let sf = mesh.face_areas[f];
                        phi_hbya[f] = match ubc {
                            VelocityBc::FixedValue { .. } => {
                                vec3_dot(boundary_fixed_u(spec, ubc, f), sf)
                            }
                            VelocityBc::NoSlip | VelocityBc::Slip | VelocityBc::Empty => 0.0,
                            VelocityBc::ZeroGradient => vec3_dot(h_by_a[own], sf),
                        };
                    }
                }

                // 3c. Solve full pressure Poisson equation (with optional non-orthogonal sweeps)
                let (div_hbya, _) = compute_continuity_residual(mesh, rho, &phi_hbya);
                for non_orth in 0..=spec.n_non_orth_correctors {
                    let mut rhs_p: Vec<f64> = div_hbya.iter().map(|&v| -v).collect();
                    // Add boundary fixed pressure Dirichlet terms: +rho * D_P * orth_geom * p_b
                    for patch in mesh.boundary_patches.values() {
                        let pbc = spec.resolved_p_bc(&patch.name, patch.is_empty_patch());
                        if matches!(pbc, PressureBc::FixedValue { .. }) {
                            for f in patch.face_range() {
                                let own = mesh.owner[f];
                                let p_b = boundary_fixed_p(spec, pbc, f);
                                rhs_p[own] += rho * d_face_coeff[f] * p_b;
                            }
                        }
                    }
                    if non_orth > 0 {
                        for f in 0..n_internal {
                            let own = mesh.owner[f];
                            let nbr = mesh.neighbour[f];
                            let sf = mesh.face_areas[f];
                            let d = vec3_sub(mesh.cell_centers[nbr], mesh.cell_centers[own]);
                            let (_orth, tf) = over_relaxed_decomposition(sf, d)?;
                            if vec3_norm(tf) > 1e-14 * mesh.face_area_mags[f] {
                                let gf = internal_face_weight(mesh, f);
                                let d_f = gf * d_cell[own] + (1.0 - gf) * d_cell[nbr];
                                let gp_f = vec3_add(
                                    vec3_scale(grad_p[own], gf),
                                    vec3_scale(grad_p[nbr], 1.0 - gf),
                                );
                                let q_no = rho * d_f * vec3_dot(gp_f, tf);
                                rhs_p[own] += q_no;
                                rhs_p[nbr] -= q_no;
                            }
                        }
                    }
                    if pin_ref {
                        // Since we eliminated column ref_cell, shift rhs for ref_value = 0 then shift p.
                        rhs_p[spec.p_ref_cell] = 0.0;
                    }
                    p.fill(0.0);
                    solve_fn(&rhs_p, &mut p)?;
                    if pin_ref && spec.p_ref_value != 0.0 {
                        let shift = spec.p_ref_value - p[spec.p_ref_cell];
                        for val in &mut p {
                            *val += shift;
                        }
                    }
                    grad_p = compute_gradient(mesh, &p, &p_bcs, &p_fvals, spec.grad_scheme);
                }

                // 3d. Reconstruct exact divergence-free face fluxes
                for f in 0..n_internal {
                    let own = mesh.owner[f];
                    let nbr = mesh.neighbour[f];
                    let mut p_flux = -d_face_coeff[f] * (p[nbr] - p[own]);
                    if spec.n_non_orth_correctors > 0 {
                        let sf = mesh.face_areas[f];
                        let d = vec3_sub(mesh.cell_centers[nbr], mesh.cell_centers[own]);
                        let (_orth, tf) = over_relaxed_decomposition(sf, d)?;
                        if vec3_norm(tf) > 1e-14 * mesh.face_area_mags[f] {
                            let gf = internal_face_weight(mesh, f);
                            let d_f = gf * d_cell[own] + (1.0 - gf) * d_cell[nbr];
                            let gp_f = vec3_add(
                                vec3_scale(grad_p[own], gf),
                                vec3_scale(grad_p[nbr], 1.0 - gf),
                            );
                            p_flux -= d_f * vec3_dot(gp_f, tf);
                        }
                    }
                    face_fluxes[f] = phi_hbya[f] + p_flux;
                }
                for patch in mesh.boundary_patches.values() {
                    let pbc = spec.resolved_p_bc(&patch.name, patch.is_empty_patch());
                    for f in patch.face_range() {
                        let own = mesh.owner[f];
                        face_fluxes[f] = if matches!(pbc, PressureBc::FixedValue { .. }) {
                            let p_b = boundary_fixed_p(spec, pbc, f);
                            phi_hbya[f] - d_face_coeff[f] * (p_b - p[own])
                        } else {
                            phi_hbya[f]
                        };
                    }
                }

                // 3e. Update cell velocities from HbyA - D * grad(p)
                for c in 0..n_cells {
                    for k in 0..n_comp {
                        u[c][k] = h_by_a[c][k] - d_cell[c] * grad_p[c][k];
                    }
                }
            }
            Ok(())
        })?;

        if !u.iter().all(|v| v.iter().all(|x| x.is_finite())) || !p.iter().all(|x| x.is_finite()) {
            return Err(fvm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!("PISO diverged with non-finite values at step {step} (t={current_time})"),
            ));
        }

        let mom_res = velocity_relative_change(&u, &u_old, n_comp);
        let (_, cont_res) = compute_continuity_residual(mesh, rho, &face_fluxes);
        let p_diff = p
            .iter()
            .zip(p_old.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            .sqrt()
            / p.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);

        last_mom_res = mom_res;
        last_cont_res = cont_res;
        history.push(IterationResidual {
            step,
            time: current_time,
            momentum_residual: mom_res,
            continuity_residual: cont_res,
            pressure_correction_norm: p_diff,
        });
    }

    build_ns_result(
        &u,
        p,
        face_fluxes,
        PressureVelocityAlgorithm::Piso,
        spec.num_steps,
        current_time,
        true,
        last_mom_res,
        last_cont_res,
        last_cont_res,
        history,
    )
}

// ============================================================================
// Control-Plane Integration: StateArtifacts & `fvm.solve_navier_stokes` Operator
// ============================================================================

/// Immutable FVM incompressible Navier-Stokes case artifact stored at [`SLOT_FVM_NS_CASE`].
#[derive(Debug, Clone)]
pub struct FvmNavierStokesCaseArtifact {
    pub mesh: Arc<FvMesh>,
    pub spec: NavierStokesSpec,
    pub solver: FvmLinearSolverChoice,
}

impl FvmNavierStokesCaseArtifact {
    pub fn new(
        mesh: Arc<FvMesh>,
        spec: NavierStokesSpec,
        solver: FvmLinearSolverChoice,
    ) -> Self {
        Self { mesh, spec, solver }
    }

    pub fn into_state_bag(self) -> StateBag {
        let mut bag = StateBag::new();
        bag.insert(SLOT_FVM_NS_CASE, Arc::new(self));
        bag
    }
}

impl StateArtifact for FvmNavierStokesCaseArtifact {
    fn type_tag(&self) -> &'static str {
        "fvm.navier_stokes_case"
    }

    fn memory_bytes(&self) -> usize {
        self.mesh.estimated_bytes()
            + self.spec.body_force.len() * std::mem::size_of::<[f64; 3]>()
            + self.spec.initial_velocity.len() * std::mem::size_of::<[f64; 3]>()
            + self.spec.initial_pressure.len() * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// FVM Navier-Stokes result artifact stored at [`SLOT_FVM_NS_RESULT`].
#[derive(Debug, Clone)]
pub struct FvmNavierStokesResultArtifact {
    pub result: NavierStokesResult,
}

impl StateArtifact for FvmNavierStokesResultArtifact {
    fn type_tag(&self) -> &'static str {
        "fvm.navier_stokes_result"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + (self.result.velocity.len()
                + self.result.pressure.len()
                + self.result.face_fluxes.len())
                * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Pure-Rust `WorkflowOperator` executing `fvm.solve_navier_stokes` (SIMPLE or PISO) through
/// `OperatorRegistry` + `StateBag` with ZERO FEM dependency.
pub struct FvmSolveNavierStokesOperator {
    initial_case: Option<Arc<FvmNavierStokesCaseArtifact>>,
}

impl Default for FvmSolveNavierStokesOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl FvmSolveNavierStokesOperator {
    pub fn new() -> Self {
        Self { initial_case: None }
    }

    pub fn with_initial_case(case: Arc<FvmNavierStokesCaseArtifact>) -> Self {
        Self {
            initial_case: Some(case),
        }
    }
}

impl WorkflowOperator for FvmSolveNavierStokesOperator {
    fn op_id(&self) -> &str {
        OP_FVM_SOLVE_NAVIER_STOKES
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
            .unwrap_or(SLOT_FVM_NS_CASE);
        let result_slot = ctx
            .outputs
            .get("result")
            .map(String::as_str)
            .unwrap_or(SLOT_FVM_NS_RESULT);

        let art = ctx
            .state_bag
            .get::<FvmNavierStokesCaseArtifact>(case_slot)
            .cloned()
            .or_else(|| self.initial_case.as_deref().cloned())
            .ok_or_else(|| {
                fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Operator '{OP_FVM_SOLVE_NAVIER_STOKES}' missing Navier-Stokes case at slot '{case_slot}'"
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

        let res = solve_navier_stokes(&art.mesh, &art.spec, &solver_choice)?;

        let n_cells = art.mesh.num_cells();
        let u_slice = res.velocity_slice();
        let p_slice = res.pressure_slice();
        let mut max_speed = 0.0_f64;
        for c in 0..n_cells {
            let ux = u_slice[3 * c];
            let uy = u_slice[3 * c + 1];
            let uz = u_slice[3 * c + 2];
            let spd = (ux * ux + uy * uy + uz * uz).sqrt();
            if spd > max_speed {
                max_speed = spd;
            }
        }
        let min_p = p_slice.iter().copied().fold(f64::INFINITY, f64::min);
        let max_p = p_slice.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let summary = json!({
            "num_cells": n_cells,
            "algorithm": res.algorithm,
            "iterations": res.iterations,
            "final_time": res.final_time,
            "converged": res.converged,
            "momentum_residual": res.momentum_residual,
            "continuity_residual": res.continuity_residual,
            "post_correction_continuity_residual": res.post_correction_continuity_residual,
            "max_speed": max_speed,
            "min_pressure": min_p,
            "max_pressure": max_p,
            "location": res.velocity.meta().location.as_str(),
        });

        let vel_cloud_slot = ctx
            .outputs
            .get("velocity_cloud")
            .map(String::as_str)
            .unwrap_or("fvm.velocity_cloud");
        let p_cloud_slot = ctx
            .outputs
            .get("pressure_cloud")
            .map(String::as_str)
            .unwrap_or("fvm.pressure_cloud");
        let cell_centers: Arc<[[f64; 3]]> = Arc::from(art.mesh.cell_centers.clone());
        ctx.state_bag.insert(
            vel_cloud_slot.to_string(),
            Arc::new(PointCloudFieldArtifact {
                points: Arc::clone(&cell_centers),
                field: res.velocity.clone(),
            }),
        );
        ctx.state_bag.insert(
            p_cloud_slot.to_string(),
            Arc::new(PointCloudFieldArtifact {
                points: cell_centers,
                field: res.pressure.clone(),
            }),
        );
        ctx.state_bag.insert(
            result_slot.to_string(),
            Arc::new(FvmNavierStokesResultArtifact { result: res }),
        );

        Ok(summary)
    }
}
