//! True Nonlinear Implicit Dynamics Engine (`SOL 400` / `*DYNAMIC`) with Generalized-$\alpha$,
//! HHT-$\alpha$, and Newmark-$\beta$ Time Integration + Lossless Restart Checkpointing.
//!
//! ## Formulation (Chung & Hulbert 1993)
//! Solves the full nonlinear dynamic equation of motion at generalized midpoint $t_{n+1-\alpha_f}$:
//! $$(1 - \alpha_m)\mathbf{M}\mathbf{a}_{n+1} + \alpha_m \mathbf{M}\mathbf{a}_n
//!   + (1 - \alpha_f)\mathbf{C}\mathbf{v}_{n+1} + \alpha_f \mathbf{C}\mathbf{v}_n
//!   + (1 - \alpha_f)\mathbf{f}_{\text{int}}(\mathbf{u}_{n+1}) + \alpha_f \mathbf{f}_{\text{int}}(\mathbf{u}_n)
//!   = \mathbf{f}_{\text{ext}}(t_{n+1-\alpha_f})$$
//! with Rayleigh damping $\mathbf{C} = \alpha_R \mathbf{M} + \beta_R \mathbf{K}_0$ and exact
//! consistent algorithmic dynamic tangent:
//! $$\mathbf{K}_{\text{eff}}(\mathbf{u}_{n+1})
//!   = \frac{1 - \alpha_m}{\beta \Delta t^2}\mathbf{M}
//!   + \frac{(1 - \alpha_f)\gamma}{\beta \Delta t}\mathbf{C}
//!   + (1 - \alpha_f)\mathbf{K}_T(\mathbf{u}_{n+1})$$
//!
//! Works seamlessly with:
//! - Small-strain elastoplasticity, viscoelasticity, creep, and frictional contact (`FemAssembler`)
//! - Total Lagrangian finite-strain solids (`Tri3/6, Quad4/8, Tet4/10, Hex8/20, Wedge6/15, Pyramid5`)
//!   with hyperelasticity or finite-strain multiplicative J2 plasticity (`F = F^e F^p`)
//! - Element-Independent Co-Rotational (`SO(3)`) large-rotation 3D beams (`Line2`) and shells
//!   (`Tri3`, `Quad4`, `Tri6`, `Quad8`)
//! - Lossless JSON restart checkpoints (`NonlinearDynamicCheckpoint`) preserving `(u, v, a, f_int,
//!   FemMaterialState)` for bit-exact pause/resume across processes!

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use fem_ir::{CaseIR, PhysicalSystem};
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::KernelResult;
use kits::algebra::LinearSolver;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use serde::{Deserialize, Serialize};

use crate::assembly::{FemAssembler, FemMaterialState, SparseMatrixBuilder};

/// Chung–Hulbert Generalized-$\alpha$ time integration parameters (covering Newmark-$\beta$
/// average acceleration and Hilber–Hughes–Taylor HHT-$\alpha$ as exact special cases).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeneralizedAlphaParams {
    pub alpha_m: f64,
    pub alpha_f: f64,
    pub beta: f64,
    pub gamma: f64,
}

impl GeneralizedAlphaParams {
    /// Constructs optimal unconditionally stable 2nd-order Generalized-$\alpha$ parameters from
    /// high-frequency spectral radius `rho_inf ∈ [0.0, 1.0]` (Chung & Hulbert 1993):
    /// - `rho_inf = 1.0`: exact energy-conserving midpoint / Newmark average acceleration
    /// - `rho_inf = 0.8`: mild high-frequency numerical damping (recommended default for NLGEOM)
    /// - `rho_inf = 0.0`: maximal high-frequency annihilation
    pub fn from_spectral_radius(rho_inf: f64) -> KernelResult<Self> {
        if !rho_inf.is_finite() || !(0.0..=1.0).contains(&rho_inf) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("Generalized-alpha spectral radius rho_inf must be in [0, 1], got {rho_inf}"),
            ));
        }
        let alpha_m = (2.0 * rho_inf - 1.0) / (rho_inf + 1.0);
        let alpha_f = rho_inf / (rho_inf + 1.0);
        let gamma = 0.5 - alpha_m + alpha_f;
        let beta = 0.25 * (1.0 - alpha_m + alpha_f).powi(2);
        Ok(Self {
            alpha_m,
            alpha_f,
            beta,
            gamma,
        })
    }

    /// Hilber–Hughes–Taylor HHT-$\alpha$ parameters for `alpha_hht ∈ [-1/3, 0.0]`
    /// (Abaqus `*DYNAMIC` default is `alpha_hht = -0.05`).
    pub fn hht(alpha_hht: f64) -> KernelResult<Self> {
        if !alpha_hht.is_finite() || !(-1.0 / 3.0..=0.0).contains(&alpha_hht) {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("HHT alpha must be in [-1/3, 0], got {alpha_hht}"),
            ));
        }
        let alpha_f = -alpha_hht;
        let gamma = 0.5 + alpha_f;
        let beta = 0.25 * (1.0 + alpha_f).powi(2);
        Ok(Self {
            alpha_m: 0.0,
            alpha_f,
            beta,
            gamma,
        })
    }

    /// Classical Newmark-$\beta$ parameters (`beta = 0.25, gamma = 0.5` = average acceleration).
    pub fn newmark(beta: f64, gamma: f64) -> KernelResult<Self> {
        if !beta.is_finite() || beta <= 0.0 || !gamma.is_finite() || gamma < 0.5 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("Invalid Newmark parameters beta={beta}, gamma={gamma}"),
            ));
        }
        Ok(Self {
            alpha_m: 0.0,
            alpha_f: 0.0,
            beta,
            gamma,
        })
    }
}

impl Default for GeneralizedAlphaParams {
    fn default() -> Self {
        Self::from_spectral_radius(0.9).expect("valid default rho_inf")
    }
}

/// Configuration for [`NonlinearDynamicsSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NonlinearDynamicsConfig {
    /// Generalized-$\alpha$ / HHT-$\alpha$ / Newmark-$\beta$ integrator parameters.
    pub integrator: GeneralizedAlphaParams,
    /// Target time step size `dt > 0`.
    pub dt: f64,
    /// Total number of macro time steps to execute from the current state.
    pub num_steps: usize,
    /// Minimum allowed sub-step size during adaptive cutback.
    pub min_dt: f64,
    /// Maximum adaptive cutbacks per macro step before failing.
    pub max_cutbacks: usize,
    /// Maximum full-Newton iterations per time step.
    pub max_iters: usize,
    /// Relative residual convergence tolerance.
    pub rel_tol: f64,
    /// Absolute residual convergence tolerance.
    pub abs_tol: f64,
    /// Rayleigh mass-proportional damping coefficient `α_R` (`C = α_R M + β_R K_0`).
    pub rayleigh_alpha: f64,
    /// Rayleigh stiffness-proportional damping coefficient `β_R` (`C = α_R M + β_R K_0`).
    pub rayleigh_beta: f64,
    /// Record full snapshot every `save_every` steps (`1` = every step).
    pub save_every: usize,
}

impl Default for NonlinearDynamicsConfig {
    fn default() -> Self {
        Self {
            integrator: GeneralizedAlphaParams::default(),
            dt: 0.01,
            num_steps: 100,
            min_dt: 1e-6,
            max_cutbacks: 8,
            max_iters: 25,
            rel_tol: 1e-8,
            abs_tol: 1e-11,
            rayleigh_alpha: 0.0,
            rayleigh_beta: 0.0,
            save_every: 1,
        }
    }
}

/// Lossless serializable restart checkpoint for [`NonlinearDynamicsSolver`] (TODO #6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonlinearDynamicCheckpoint {
    pub step: usize,
    pub time: f64,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub a: Vec<f64>,
    pub f_int: Vec<f64>,
    pub material_state: FemMaterialState,
}

impl NonlinearDynamicCheckpoint {
    /// Persists this restart checkpoint losslessly as JSON to `path`.
    pub fn save_json(&self, path: impl AsRef<Path>) -> KernelResult<()> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    domain_error(
                        DOMAIN_FEM,
                        DomainErrorCode::InvalidTopology,
                        format!("Failed creating checkpoint dir: {e}"),
                    )
                })?;
            }
        }
        let body = serde_json::to_string_pretty(self).map_err(|e| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Failed serializing NonlinearDynamicCheckpoint: {e}"),
            )
        })?;
        fs::write(p, body).map_err(|e| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Failed writing checkpoint file: {e}"),
            )
        })
    }

    /// Loads a previously saved lossless restart checkpoint from JSON at `path`.
    pub fn load_json(path: impl AsRef<Path>) -> KernelResult<Self> {
        let body = fs::read_to_string(path).map_err(|e| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Failed reading checkpoint file: {e}"),
            )
        })?;
        serde_json::from_str(&body).map_err(|e| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Failed deserializing NonlinearDynamicCheckpoint: {e}"),
            )
        })
    }
}

/// Saved snapshot at one converged nonlinear dynamic step.
#[derive(Debug, Clone, PartialEq)]
pub struct NonlinearDynamicStep {
    pub step: usize,
    pub time: f64,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub a: Vec<f64>,
    pub kinetic_energy: f64,
    pub iterations: usize,
    pub rel_residual: f64,
}

/// Full result returned by [`NonlinearDynamicsSolver`].
#[derive(Debug, Clone)]
pub struct NonlinearDynamicsResult {
    pub steps: Vec<NonlinearDynamicStep>,
    pub final_checkpoint: NonlinearDynamicCheckpoint,
    pub total_iterations: usize,
    pub total_cutbacks: usize,
    pub max_rel_residual: f64,
}

/// Abstract nonlinear internal-force / consistent-tangent evaluator for [`NonlinearDynamicsSolver`].
pub trait NonlinearDynamicEvaluator {
    fn num_dofs(&self) -> usize;

    fn evaluate_stateful(
        &self,
        u: &[f64],
        committed: &FemMaterialState,
    ) -> KernelResult<(CscMatrix, Vec<f64>, FemMaterialState)>;

    /// Optional fast path for Explicit Dynamics skipping tangent stiffness assembly.
    fn evaluate_internal_forces_stateful(
        &self,
        u: &[f64],
        committed: &FemMaterialState,
    ) -> KernelResult<(Vec<f64>, FemMaterialState)> {
        let (_, f_int, next) = self.evaluate_stateful(u, committed)?;
        Ok((f_int, next))
    }
}

/// Built-in [`NonlinearDynamicEvaluator`] backed by [`FemAssembler`] (supports small-strain
/// elastoplasticity/contact AND `NLGEOM` solids, finite-strain J2, and $SO(3)$ co-rotational
/// beams & shells).
pub struct FemDynamicEvaluator<'a> {
    pub assembler: &'a FemAssembler,
    pub case: &'a CaseIR,
    pub physical: &'a PhysicalSystem,
}

impl<'a> NonlinearDynamicEvaluator for FemDynamicEvaluator<'a> {
    fn num_dofs(&self) -> usize {
        self.physical.dof_layout.num_dofs()
    }

    fn evaluate_stateful(
        &self,
        u: &[f64],
        committed: &FemMaterialState,
    ) -> KernelResult<(CscMatrix, Vec<f64>, FemMaterialState)> {
        let nl = self.assembler.assemble_tangent_and_internal_forces(
            self.case,
            self.physical,
            u,
            committed,
        )?;
        Ok((nl.tangent, nl.f_int, nl.trial_state))
    }

    fn evaluate_internal_forces_stateful(
        &self,
        u: &[f64],
        committed: &FemMaterialState,
    ) -> KernelResult<(Vec<f64>, FemMaterialState)> {
        self.assembler.assemble_internal_forces_stateful(
            self.case,
            self.physical,
            u,
            committed,
        )
    }
}

/// Nonlinear Implicit Dynamics Solver (`SOL 400` / `*DYNAMIC`) using Generalized-$\alpha$.
pub struct NonlinearDynamicsSolver {
    pub config: NonlinearDynamicsConfig,
}

impl NonlinearDynamicsSolver {
    pub fn new(config: NonlinearDynamicsConfig) -> Self {
        Self { config }
    }

    /// Runs nonlinear implicit dynamics from initial state `(u0, v0, material_state_0)`.
    ///
    /// - `mass_full`: assembled global mass matrix `M` (`n_dofs × n_dofs`, `General` CSC).
    /// - `k0_full`: optional reference stiffness `K_0` for Rayleigh stiffness damping (`β_R > 0`).
    /// - `fixed_dofs`: homogeneous Dirichlet constrained DOF indices.
    /// - `f_ext_fn`: closure returning the global external force vector `f_ext(t)` at time `t`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve<F>(
        &self,
        evaluator: &dyn NonlinearDynamicEvaluator,
        mass_full: &CscMatrix,
        k0_full: Option<&CscMatrix>,
        fixed_dofs: &[usize],
        u0: Vec<f64>,
        v0: Vec<f64>,
        initial_state: FemMaterialState,
        f_ext_fn: F,
        solver: &dyn LinearSolver,
    ) -> KernelResult<NonlinearDynamicsResult>
    where
        F: Fn(f64) -> Vec<f64>,
    {
        let n = evaluator.num_dofs();
        if u0.len() != n || v0.len() != n {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Initial u0/v0 lengths ({}, {}) != num_dofs {n}", u0.len(), v0.len()),
            ));
        }

        let (free_dofs, full_to_free) = build_free_dofs(n, fixed_dofs)?;
        let nf = free_dofs.len();
        let m_free = extract_free_submatrix(mass_full, &full_to_free, nf)?;
        let c_free = build_rayleigh_damping_free(
            &m_free,
            k0_full,
            &full_to_free,
            nf,
            self.config.rayleigh_alpha,
            self.config.rayleigh_beta,
        )?;

        // Compute consistent initial acceleration M a_0 = f_ext(0) - C v_0 - f_int(u_0)
        let (_, f_int0, _) = evaluator.evaluate_stateful(&u0, &initial_state)?;
        let f_ext0 = f_ext_fn(0.0);
        let v0_free: Vec<f64> = free_dofs.iter().map(|&g| v0[g]).collect();
        let mut cv0 = vec![0.0; nf];
        if let Some(ref c_mat) = c_free {
            c_mat.spmv(&v0_free, &mut cv0)?;
        }
        let mut rhs0 = vec![0.0; nf];
        for (i, &g) in free_dofs.iter().enumerate() {
            rhs0[i] = f_ext0[g] - cv0[i] - f_int0[g];
        }
        let rhs0_norm = rhs0.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mut a0 = vec![0.0; n];
        if rhs0_norm > 1e-15 {
            // Restrict initial acceleration solve M a_0 = r_0 to DOFs with positive mass diagonal
            // (shell drilling rotations Rz and massless nodes legitimately have zero inertia!).
            let mut m_diag = vec![0.0; nf];
            for col in 0..nf {
                for idx in m_free.col_ptrs()[col]..m_free.col_ptrs()[col + 1] {
                    if m_free.row_indices()[idx] == col {
                        m_diag[col] += m_free.values()[idx];
                    }
                }
            }
            let max_m = m_diag.iter().copied().fold(0.0_f64, f64::max);
            let active_m: Vec<usize> = (0..nf)
                .filter(|&i| m_diag[i] > 1e-15 * max_m)
                .collect();
            if !active_m.is_empty() {
                let mut free_to_act = vec![usize::MAX; nf];
                for (ai, &fi) in active_m.iter().enumerate() {
                    free_to_act[fi] = ai;
                }
                let na = active_m.len();
                let m_act = extract_free_submatrix(&m_free, &free_to_act, na)?;
                let rhs_act: Vec<f64> = active_m.iter().map(|&fi| rhs0[fi]).collect();
                let mut a0_act = vec![0.0; na];
                let v0_ver = VersionChain::new().bump_pattern();
                let sym_m = solver.analyze(&m_act.pattern(), v0_ver.pattern)?;
                let fac_m = solver.factorize(sym_m.as_ref(), &m_act, v0_ver.numeric)?;
                fac_m.solve(&rhs_act, &mut a0_act)?;
                for (ai, &fi) in active_m.iter().enumerate() {
                    a0[free_dofs[fi]] = a0_act[ai];
                }
            }
        }

        let ckpt0 = NonlinearDynamicCheckpoint {
            step: 0,
            time: 0.0,
            u: u0,
            v: v0,
            a: a0,
            f_int: f_int0,
            material_state: initial_state,
        };
        self.resume_from_checkpoint(evaluator, mass_full, k0_full, fixed_dofs, ckpt0, f_ext_fn, solver)
    }

    /// Resumes nonlinear implicit dynamics bit-for-bit from a saved [`NonlinearDynamicCheckpoint`].
    #[allow(clippy::too_many_arguments)]
    pub fn resume_from_checkpoint<F>(
        &self,
        evaluator: &dyn NonlinearDynamicEvaluator,
        mass_full: &CscMatrix,
        k0_full: Option<&CscMatrix>,
        fixed_dofs: &[usize],
        checkpoint: NonlinearDynamicCheckpoint,
        f_ext_fn: F,
        solver: &dyn LinearSolver,
    ) -> KernelResult<NonlinearDynamicsResult>
    where
        F: Fn(f64) -> Vec<f64>,
    {
        let cfg = self.config;
        if !cfg.dt.is_finite() || cfg.dt <= 0.0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("NonlinearDynamicsConfig.dt must be finite and > 0, got {}", cfg.dt),
            ));
        }

        let n = evaluator.num_dofs();
        let (free_dofs, full_to_free) = build_free_dofs(n, fixed_dofs)?;
        let nf = free_dofs.len();
        let m_free = extract_free_submatrix(mass_full, &full_to_free, nf)?;
        let c_free = build_rayleigh_damping_free(
            &m_free,
            k0_full,
            &full_to_free,
            nf,
            cfg.rayleigh_alpha,
            cfg.rayleigh_beta,
        )?;

        let am = cfg.integrator.alpha_m;
        let af = cfg.integrator.alpha_f;
        let beta = cfg.integrator.beta;
        let gamma = cfg.integrator.gamma;

        let mut step_num = checkpoint.step;
        let mut t = checkpoint.time;
        let mut u = checkpoint.u;
        let mut v = checkpoint.v;
        let mut a = checkpoint.a;
        let mut f_int_n = checkpoint.f_int;
        let mut committed = checkpoint.material_state;

        let mut steps = Vec::new();
        let save_every = cfg.save_every.max(1);
        let mut total_iters = 0usize;
        let mut total_cutbacks = 0usize;
        let mut max_rel_res = 0.0_f64;

        let mut versions = VersionChain::new();
        let mut cached_pattern: Option<kernel::data_plane::SparsityPattern> = None;
        let mut cached_symbolic: Option<Box<dyn kits::algebra::SymbolicFactor>> = None;

        // Helper buffers on free DOFs
        let mut mv = vec![0.0; nf];
        let mut cv = vec![0.0; nf];

        for local_step in 1..=cfg.num_steps {
            let t_target = t + cfg.dt;
            let mut dt_cur = cfg.dt;
            let mut cutbacks_this_step = 0usize;
            let mut step_iters = 0usize;
            let mut step_rel_res = 0.0_f64;

            // Sub-stepping loop (allows adaptive cutbacks to always reach t_target exactly)
            while t < t_target - 1e-12 * cfg.dt {
                let dt = dt_cur.min(t_target - t);
                let t_next = t + dt;
                let t_alpha = (1.0 - af) * t_next + af * t;
                let f_ext_alpha = f_ext_fn(t_alpha);

                let c_m_u = (1.0 - am) / (beta * dt * dt);
                let c_c_u = (1.0 - af) * gamma / (beta * dt);
                let c_k_u = 1.0 - af;

                // Free-DOF vectors at start of sub-step
                let u_n_f: Vec<f64> = free_dofs.iter().map(|&g| u[g]).collect();
                let v_n_f: Vec<f64> = free_dofs.iter().map(|&g| v[g]).collect();
                let a_n_f: Vec<f64> = free_dofs.iter().map(|&g| a[g]).collect();

                // Constant inertial & damping terms from state n
                let mut m_an = vec![0.0; nf];
                m_free.spmv(&a_n_f, &mut m_an)?;
                let mut c_vn = vec![0.0; nf];
                if let Some(ref c_mat) = c_free {
                    c_mat.spmv(&v_n_f, &mut c_vn)?;
                }

                // Smooth displacement predictor: u_trial = u_n + dt * v_n + 0.5 * dt^2 * a_n
                let mut u_trial = u.clone();
                for (i, &g) in free_dofs.iter().enumerate() {
                    u_trial[g] = u_n_f[i] + dt * v_n_f[i] + 0.5 * dt * dt * a_n_f[i];
                }

                let mut converged = false;
                let mut v_next_f = vec![0.0; nf];
                let mut a_next_f = vec![0.0; nf];
                let mut f_int_next = Vec::new();
                let mut trial_state_next = None;
                let mut iters_sub = 0usize;
                let mut last_rel = f64::INFINITY;

                for iter in 1..=cfg.max_iters {
                    iters_sub = iter;
                    // Kinematical Newmark relations at trial u_trial
                    for (i, &g) in free_dofs.iter().enumerate() {
                        let du = u_trial[g] - u_n_f[i];
                        a_next_f[i] =
                            du / (beta * dt * dt) - v_n_f[i] / (beta * dt) - (0.5 / beta - 1.0) * a_n_f[i];
                        v_next_f[i] = v_n_f[i] + dt * ((1.0 - gamma) * a_n_f[i] + gamma * a_next_f[i]);
                    }

                    let (kt_full, f_int_t, trial_st) = match evaluator.evaluate_stateful(&u_trial, &committed) {
                        Ok(res) => res,
                        Err(_) => break,
                    };

                    // Assemble generalized-alpha dynamic residual on free DOFs
                    m_free.spmv(&a_next_f, &mut mv)?;
                    if let Some(ref c_mat) = c_free {
                        c_mat.spmv(&v_next_f, &mut cv)?;
                    } else {
                        cv.fill(0.0);
                    }

                    let mut r_free = vec![0.0; nf];
                    let mut r_norm_sq = 0.0_f64;
                    let mut scale_sq = 0.0_f64;
                    for (i, &g) in free_dofs.iter().enumerate() {
                        let f_iner = (1.0 - am) * mv[i] + am * m_an[i];
                        let f_damp = (1.0 - af) * cv[i] + af * c_vn[i];
                        let f_el = (1.0 - af) * f_int_t[g] + af * f_int_n[g];
                        let r_i = f_iner + f_damp + f_el - f_ext_alpha[g];
                        r_free[i] = r_i;
                        r_norm_sq += r_i * r_i;
                        let s_i = f_ext_alpha[g].abs().max(f_iner.abs()).max(f_el.abs());
                        scale_sq += s_i * s_i;
                    }
                    let r_norm = r_norm_sq.sqrt();
                    let ref_scale = scale_sq.sqrt().max(1.0);
                    let rel = r_norm / ref_scale;
                    last_rel = rel;

                    if !r_norm.is_finite() {
                        break;
                    }
                    if r_norm <= cfg.abs_tol || rel <= cfg.rel_tol {
                        converged = true;
                        f_int_next = f_int_t;
                        trial_state_next = Some(trial_st);
                        break;
                    }

                    // Assemble exact consistent dynamic tangent K_eff = c_m*M + c_c*C + (1-af)*K_T
                    let kt_free = extract_free_submatrix(&kt_full, &full_to_free, nf)?;
                    let k_eff = combine_dynamic_tangent(
                        &m_free,
                        c_free.as_ref(),
                        &kt_free,
                        c_m_u,
                        c_c_u,
                        c_k_u,
                    )?;
                    let pat = k_eff.pattern();
                    if cached_pattern.as_ref() != Some(&pat) || cached_symbolic.is_none() {
                        versions = versions.bump_pattern();
                        cached_symbolic = Some(solver.analyze(&pat, versions.pattern)?);
                        cached_pattern = Some(pat);
                    } else {
                        versions = versions.bump_numeric();
                    }
                    let fac = match solver.factorize(
                        cached_symbolic.as_deref().unwrap(),
                        &k_eff,
                        versions.numeric,
                    ) {
                        Ok(f) => f,
                        Err(_) => break,
                    };

                    let neg_r: Vec<f64> = r_free.iter().map(|x| -x).collect();
                    let mut du_free = vec![0.0; nf];
                    if fac.solve(&neg_r, &mut du_free).is_err() {
                        break;
                    }
                    for (i, &g) in free_dofs.iter().enumerate() {
                        u_trial[g] += du_free[i];
                    }
                }

                if converged {
                    t = t_next;
                    u = u_trial;
                    for (i, &g) in free_dofs.iter().enumerate() {
                        v[g] = v_next_f[i];
                        a[g] = a_next_f[i];
                    }
                    f_int_n = f_int_next;
                    committed = trial_state_next.expect("committed state on convergence");
                    total_iters += iters_sub;
                    step_iters += iters_sub;
                    step_rel_res = step_rel_res.max(last_rel);
                    max_rel_res = max_rel_res.max(last_rel);
                } else {
                    cutbacks_this_step += 1;
                    total_cutbacks += 1;
                    dt_cur *= 0.5;
                    if cutbacks_this_step > cfg.max_cutbacks || dt_cur < cfg.min_dt {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::SingularConstraint,
                            format!(
                                "NonlinearDynamicsSolver failed at step {} (t={t:.5e}) after {cutbacks_this_step} cutbacks (last rel_res={last_rel:.3e})",
                                step_num + 1
                            ),
                        ));
                    }
                }
            }

            step_num += 1;
            if local_step % save_every == 0 || local_step == cfg.num_steps {
                let v_f: Vec<f64> = free_dofs.iter().map(|&g| v[g]).collect();
                m_free.spmv(&v_f, &mut mv)?;
                let ke = 0.5 * v_f.iter().zip(mv.iter()).map(|(x, y)| x * y).sum::<f64>();
                steps.push(NonlinearDynamicStep {
                    step: step_num,
                    time: t,
                    u: u.clone(),
                    v: v.clone(),
                    a: a.clone(),
                    kinetic_energy: ke,
                    iterations: step_iters,
                    rel_residual: step_rel_res,
                });
            }
        }

        let final_checkpoint = NonlinearDynamicCheckpoint {
            step: step_num,
            time: t,
            u,
            v,
            a,
            f_int: f_int_n,
            material_state: committed,
        };

        Ok(NonlinearDynamicsResult {
            steps,
            final_checkpoint,
            total_iterations: total_iters,
            total_cutbacks,
            max_rel_residual: max_rel_res,
        })
    }
}

fn build_free_dofs(n: usize, fixed_dofs: &[usize]) -> KernelResult<(Vec<usize>, Vec<usize>)> {
    let fixed_set: HashSet<usize> = fixed_dofs.iter().copied().collect();
    let mut free_dofs = Vec::with_capacity(n.saturating_sub(fixed_set.len()));
    let mut full_to_free = vec![usize::MAX; n];
    for i in 0..n {
        if !fixed_set.contains(&i) {
            full_to_free[i] = free_dofs.len();
            free_dofs.push(i);
        }
    }
    if free_dofs.is_empty() {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::SingularConstraint,
            "NonlinearDynamicsSolver requires at least one free DOF",
        ));
    }
    Ok((free_dofs, full_to_free))
}

fn extract_free_submatrix(
    a: &CscMatrix,
    full_to_free: &[usize],
    nf: usize,
) -> KernelResult<CscMatrix> {
    let mut b = SparseMatrixBuilder::new(nf, nf, MatrixStorage::General);
    for col in 0..a.ncols() {
        let fc = full_to_free[col];
        if fc == usize::MAX {
            continue;
        }
        let s = a.col_ptrs()[col];
        let e = a.col_ptrs()[col + 1];
        for idx in s..e {
            let row = a.row_indices()[idx];
            let fr = full_to_free[row];
            if fr != usize::MAX {
                let v = a.values()[idx];
                b.add_entry(fr, fc, v);
                if a.storage() != MatrixStorage::General && fr != fc {
                    b.add_entry(fc, fr, v);
                }
            }
        }
    }
    b.freeze()
}

fn build_rayleigh_damping_free(
    m_free: &CscMatrix,
    k0_full: Option<&CscMatrix>,
    full_to_free: &[usize],
    nf: usize,
    alpha_r: f64,
    beta_r: f64,
) -> KernelResult<Option<CscMatrix>> {
    if alpha_r == 0.0 && beta_r == 0.0 {
        return Ok(None);
    }
    let mut b = SparseMatrixBuilder::new(nf, nf, MatrixStorage::General);
    if alpha_r != 0.0 {
        for col in 0..m_free.ncols() {
            for idx in m_free.col_ptrs()[col]..m_free.col_ptrs()[col + 1] {
                b.add_entry(m_free.row_indices()[idx], col, alpha_r * m_free.values()[idx]);
            }
        }
    }
    if beta_r != 0.0 {
        let k0 = k0_full.ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                "Rayleigh stiffness damping beta_r != 0 requires k0_full",
            )
        })?;
        let k0_free = extract_free_submatrix(k0, full_to_free, nf)?;
        for col in 0..k0_free.ncols() {
            for idx in k0_free.col_ptrs()[col]..k0_free.col_ptrs()[col + 1] {
                b.add_entry(k0_free.row_indices()[idx], col, beta_r * k0_free.values()[idx]);
            }
        }
    }
    Ok(Some(b.freeze()?))
}

fn combine_dynamic_tangent(
    m_free: &CscMatrix,
    c_free: Option<&CscMatrix>,
    kt_free: &CscMatrix,
    cm: f64,
    cc: f64,
    ck: f64,
) -> KernelResult<CscMatrix> {
    let nf = m_free.nrows();
    let cap = m_free.nnz() + kt_free.nnz() + c_free.map_or(0, |c| c.nnz());
    let mut b = SparseMatrixBuilder::with_capacity(nf, nf, MatrixStorage::General, cap);
    if cm != 0.0 {
        for col in 0..nf {
            for idx in m_free.col_ptrs()[col]..m_free.col_ptrs()[col + 1] {
                b.add_entry(m_free.row_indices()[idx], col, cm * m_free.values()[idx]);
            }
        }
    }
    if let Some(c_mat) = c_free {
        if cc != 0.0 {
            for col in 0..nf {
                for idx in c_mat.col_ptrs()[col]..c_mat.col_ptrs()[col + 1] {
                    b.add_entry(c_mat.row_indices()[idx], col, cc * c_mat.values()[idx]);
                }
            }
        }
    }
    if ck != 0.0 {
        for col in 0..nf {
            for idx in kt_free.col_ptrs()[col]..kt_free.col_ptrs()[col + 1] {
                b.add_entry(kt_free.row_indices()[idx], col, ck * kt_free.values()[idx]);
            }
        }
    }
    b.freeze()
}
