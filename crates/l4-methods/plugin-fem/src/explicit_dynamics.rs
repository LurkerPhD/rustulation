//! Explicit Central-Difference Dynamics (`*DYNAMIC, EXPLICIT`) and Seamless
//! Explicit↔Implicit State Transfer (Static Springback & Implicit Ringdown).
//!
//! ## Architecture
//! Shares [`NonlinearDynamicEvaluator`] and [`NonlinearDynamicCheckpoint`] with
//! [`crate::nonlinear_dynamics::NonlinearDynamicsSolver`] so models can transition
//! losslessly between:
//! - **Explicit Central-Difference (Velocity-Verlet)**: $O(N)$ per step, zero matrix
//!   factorization, lumped diagonal mass matrix, automatic CFL critical time step estimation
//!   ($\Delta t_{\text{crit}} = \min_e L_e / c_d$), optional mass scaling and Rayleigh mass
//!   damping ($\alpha_R M v$).
//! - **Implicit Static Springback (`solve_implicit_springback_from_checkpoint`)**: ramps the
//!   out-of-balance forming/inertia force $\mathbf{r}_0 = \mathbf{f}_{\text{int}}(\mathbf{u}_0) - \mathbf{f}_{\text{target}}$
//!   smoothly to zero via consistent-tangent Newton-Raphson while preserving full
//!   [`FemMaterialState`] (plastic strain $\kappa$, multiplicative $F^p$, contact state).
//! - **Implicit Generalized-$\alpha$ Dynamics (`SOL 400`)**: resume directly from any
//!   explicit checkpoint via [`crate::nonlinear_dynamics::NonlinearDynamicsSolver::resume_from_checkpoint`].

use std::collections::HashSet;

use fem_ir::{CaseIR, SectionSpec};
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::KernelResult;
use kits::algebra::LinearSolver;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use serde::{Deserialize, Serialize};

use crate::assembly::FemMaterialState;
use crate::nonlinear_dynamics::{NonlinearDynamicCheckpoint, NonlinearDynamicEvaluator};

/// Extracts a positive-preserving lumped diagonal mass vector from an assembled global mass
/// matrix `M` (`SymmetricLower`, `SymmetricUpper`, or `General`) with optional uniform
/// `mass_scale >= 1.0` (standard explicit mass scaling).
pub fn extract_lumped_mass_diag(mass_full: &CscMatrix, mass_scale: f64) -> KernelResult<Vec<f64>> {
    if !mass_scale.is_finite() || mass_scale <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            format!("Explicit mass_scale must be finite and > 0, got {mass_scale}"),
        ));
    }
    let n = mass_full.nrows();
    let mut diag = vec![0.0_f64; n];
    let sym = mass_full.storage() != MatrixStorage::General;
    for col in 0..mass_full.ncols() {
        let start = mass_full.col_ptrs()[col];
        let end = mass_full.col_ptrs()[col + 1];
        for idx in start..end {
            let row = mass_full.row_indices()[idx];
            let val = mass_full.values()[idx];
            if sym && row != col {
                diag[row] += val;
                diag[col] += val;
            } else {
                diag[row] += val;
            }
        }
    }
    for m in &mut diag {
        if *m > 0.0 {
            *m *= mass_scale;
        } else {
            *m = 0.0;
        }
    }
    Ok(diag)
}

/// Estimates the conservative Courant–Friedrichs–Lewy (CFL) critical explicit time step
/// $\Delta t_{\text{crit}} = \min_e L_e / c_d$ over all structural elements in `case`.
pub fn estimate_critical_time_step(case: &CaseIR) -> KernelResult<f64> {
    case.validate()?;
    let mut dt_min = f64::INFINITY;
    for block in &case.mesh.blocks {
        if block.num_elems() == 0 {
            continue;
        }
        let prop = case.properties.get(&block.property_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("Missing PropertySpec {:?}", block.property_id),
            )
        })?;
        let mat = case.materials.get(&prop.material_id).ok_or_else(|| {
            domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("Missing MaterialSpec {:?}", prop.material_id),
            )
        })?;
        let e_mod = mat.params.get("E").copied().unwrap_or(0.0);
        let nu = mat.params.get("nu").copied().unwrap_or(0.3).clamp(0.0, 0.49);
        let rho = mat.params.get("rho").copied().unwrap_or(0.0) * case.wtmass;
        if e_mod <= 0.0 || rho <= 0.0 {
            continue;
        }
        let c_d = match &prop.section {
            SectionSpec::Rod { .. } | SectionSpec::Beam { .. } => (e_mod / rho).sqrt(),
            SectionSpec::Solid2DPlaneStress { .. }
            | SectionSpec::Shell { .. }
            | SectionSpec::CompositeShell { .. } => (e_mod / (rho * (1.0 - nu * nu))).sqrt(),
            _ => (e_mod * (1.0 - nu) / (rho * (1.0 + nu) * (1.0 - 2.0 * nu))).sqrt(),
        };
        if !c_d.is_finite() || c_d <= 0.0 {
            continue;
        }
        for e in 0..block.num_elems() {
            let nodes = block.nodes_of(e);
            let mut l_min = f64::INFINITY;
            for i in 0..nodes.len() {
                let pi = case.mesh.coords[nodes[i].0];
                for j in (i + 1)..nodes.len() {
                    let pj = case.mesh.coords[nodes[j].0];
                    let d = ((pi[0] - pj[0]).powi(2)
                        + (pi[1] - pj[1]).powi(2)
                        + (pi[2] - pj[2]).powi(2))
                    .sqrt();
                    if d > 1e-15 && d < l_min {
                        l_min = d;
                    }
                }
            }
            if l_min.is_finite() {
                dt_min = dt_min.min(l_min / c_d);
            }
        }
    }
    if !dt_min.is_finite() || dt_min <= 0.0 {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidMaterialParams,
            "Cannot estimate explicit CFL critical time step (missing positive E or rho)",
        ));
    }
    Ok(dt_min)
}

/// Configuration for [`ExplicitDynamicsSolver`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExplicitDynamicsConfig {
    /// Time step size `dt > 0`. If `<= 0.0`, caller should pick `cfl_safety * estimate_critical_time_step(case)`.
    pub dt: f64,
    /// Total number of explicit central-difference time steps.
    pub num_steps: usize,
    /// Mass-proportional Rayleigh damping coefficient `α_R >= 0` (`C = α_R M`).
    pub rayleigh_alpha: f64,
    /// Uniform mass scaling factor (`>= 1.0`, default `1.0` = physical mass).
    pub mass_scale: f64,
    /// Record snapshot every `save_every` steps (`1` = every step).
    pub save_every: usize,
}

impl Default for ExplicitDynamicsConfig {
    fn default() -> Self {
        Self {
            dt: 1e-5,
            num_steps: 1000,
            rayleigh_alpha: 0.0,
            mass_scale: 1.0,
            save_every: 10,
        }
    }
}

/// Saved snapshot at one explicit central-difference step.
#[derive(Debug, Clone, PartialEq)]
pub struct ExplicitDynamicsStep {
    pub step: usize,
    pub time: f64,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub a: Vec<f64>,
    pub kinetic_energy: f64,
    pub internal_energy: f64,
    pub external_work: f64,
}

/// Full result returned by [`ExplicitDynamicsSolver`], including a lossless
/// [`NonlinearDynamicCheckpoint`] ready for immediate Implicit Springback or `SOL 400` resume.
#[derive(Debug, Clone)]
pub struct ExplicitDynamicsResult {
    pub steps: Vec<ExplicitDynamicsStep>,
    pub final_checkpoint: NonlinearDynamicCheckpoint,
    pub dt: f64,
    pub mass_scale: f64,
}

/// Explicit Central-Difference (Velocity-Verlet) Nonlinear Dynamics Solver (`*DYNAMIC, EXPLICIT`).
pub struct ExplicitDynamicsSolver {
    pub config: ExplicitDynamicsConfig,
}

impl ExplicitDynamicsSolver {
    pub fn new(config: ExplicitDynamicsConfig) -> Self {
        Self { config }
    }

    /// Runs explicit central-difference dynamics from `(u0, v0, material_state_0)`.
    ///
    /// - `mass_diag`: lumped diagonal mass vector of length `n_dofs` (from [`extract_lumped_mass_diag`]).
    /// - `fixed_dofs`: homogeneous Dirichlet constrained DOF indices (`u_i = v_i = a_i = 0`).
    /// - `f_ext_fn`: closure returning external force vector `f_ext(t)` at time `t`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve<F>(
        &self,
        evaluator: &dyn NonlinearDynamicEvaluator,
        mass_diag: &[f64],
        fixed_dofs: &[usize],
        u0: &[f64],
        v0: &[f64],
        material_state_0: FemMaterialState,
        f_ext_fn: F,
    ) -> KernelResult<ExplicitDynamicsResult>
    where
        F: Fn(f64) -> Vec<f64>,
    {
        let n = evaluator.num_dofs();
        if mass_diag.len() != n || u0.len() != n || v0.len() != n {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!(
                    "Dimension mismatch in ExplicitDynamicsSolver: n_dofs={n}, mass={}, u0={}, v0={}",
                    mass_diag.len(),
                    u0.len(),
                    v0.len()
                ),
            ));
        }
        let dt = self.config.dt;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("Explicit dt must be finite and > 0, got {dt}"),
            ));
        }
        let alpha = self.config.rayleigh_alpha.max(0.0);
        let fixed: HashSet<usize> = fixed_dofs.iter().copied().collect();

        let mut u = u0.to_vec();
        let mut v = v0.to_vec();
        for &d in &fixed {
            if d < n {
                u[d] = 0.0;
                v[d] = 0.0;
            }
        }

        let (f_int_0, mat_0) = evaluator.evaluate_internal_forces_stateful(&u, &material_state_0)?;
        let f_ext_0 = f_ext_fn(0.0);
        let mut a0 = vec![0.0_f64; n];
        for i in 0..n {
            if !fixed.contains(&i) && mass_diag[i] > 1e-30 {
                a0[i] = (f_ext_0[i] - f_int_0[i] - alpha * mass_diag[i] * v[i]) / mass_diag[i];
            }
        }

        let ckpt0 = NonlinearDynamicCheckpoint {
            step: 0,
            time: 0.0,
            u,
            v,
            a: a0,
            f_int: f_int_0,
            material_state: mat_0,
        };
        self.resume_from_checkpoint(evaluator, mass_diag, fixed_dofs, ckpt0, f_ext_fn)
    }

    /// Resumes explicit central-difference dynamics from any [`NonlinearDynamicCheckpoint`]
    /// (including checkpoints produced by Implicit `SOL 400` or Static Springback).
    pub fn resume_from_checkpoint<F>(
        &self,
        evaluator: &dyn NonlinearDynamicEvaluator,
        mass_diag: &[f64],
        fixed_dofs: &[usize],
        checkpoint: NonlinearDynamicCheckpoint,
        f_ext_fn: F,
    ) -> KernelResult<ExplicitDynamicsResult>
    where
        F: Fn(f64) -> Vec<f64>,
    {
        let n = evaluator.num_dofs();
        let dt = self.config.dt;
        if !dt.is_finite() || dt <= 0.0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("Explicit dt must be finite and > 0, got {dt}"),
            ));
        }
        let alpha = self.config.rayleigh_alpha.max(0.0);
        let damp_denom = 1.0 + 0.5 * alpha * dt;
        let fixed: HashSet<usize> = fixed_dofs.iter().copied().collect();
        let save_every = self.config.save_every.max(1);

        let mut step = checkpoint.step;
        let mut t = checkpoint.time;
        let mut u = checkpoint.u;
        let mut v = checkpoint.v;
        let mut a = checkpoint.a;
        let mut f_int = checkpoint.f_int;
        let mut mat_state = checkpoint.material_state;
        let mut f_ext_prev = f_ext_fn(t);

        let mut internal_energy = 0.0_f64;
        let mut external_work = 0.0_f64;
        let mut steps = Vec::new();

        for local_s in 1..=self.config.num_steps {
            let t_next = t + dt;
            let mut v_half = vec![0.0_f64; n];
            let mut u_next = u.clone();
            for i in 0..n {
                if fixed.contains(&i) {
                    u_next[i] = 0.0;
                    v_half[i] = 0.0;
                } else {
                    v_half[i] = v[i] + 0.5 * dt * a[i];
                    u_next[i] = u[i] + dt * v_half[i];
                }
            }

            let (f_int_next, mat_next) =
                evaluator.evaluate_internal_forces_stateful(&u_next, &mat_state)?;
            let f_ext_next = f_ext_fn(t_next);

            let mut a_next = vec![0.0_f64; n];
            let mut v_next = vec![0.0_f64; n];
            let mut ke = 0.0_f64;
            for i in 0..n {
                let du = u_next[i] - u[i];
                internal_energy += 0.5 * (f_int[i] + f_int_next[i]) * du;
                external_work += 0.5 * (f_ext_prev[i] + f_ext_next[i]) * du;
                if fixed.contains(&i) || mass_diag[i] <= 1e-30 {
                    a_next[i] = 0.0;
                    v_next[i] = 0.0;
                } else {
                    let rhs = f_ext_next[i] - f_int_next[i] - alpha * mass_diag[i] * v_half[i];
                    a_next[i] = rhs / (mass_diag[i] * damp_denom);
                    v_next[i] = v_half[i] + 0.5 * dt * a_next[i];
                    if !u_next[i].is_finite() || !v_next[i].is_finite() || !a_next[i].is_finite() {
                        return Err(domain_error(
                            DOMAIN_FEM,
                            DomainErrorCode::NonFiniteValue,
                            format!(
                                "Explicit dynamics blew up at step {} (t={t_next:.6e}): reduce dt below CFL limit",
                                step + 1
                            ),
                        ));
                    }
                    ke += 0.5 * mass_diag[i] * v_next[i] * v_next[i];
                }
            }

            step += 1;
            t = t_next;
            u = u_next;
            v = v_next;
            a = a_next;
            f_int = f_int_next;
            mat_state = mat_next;
            f_ext_prev = f_ext_next;

            if local_s % save_every == 0 || local_s == self.config.num_steps {
                steps.push(ExplicitDynamicsStep {
                    step,
                    time: t,
                    u: u.clone(),
                    v: v.clone(),
                    a: a.clone(),
                    kinetic_energy: ke,
                    internal_energy,
                    external_work,
                });
            }
        }

        let final_checkpoint = NonlinearDynamicCheckpoint {
            step,
            time: t,
            u,
            v,
            a,
            f_int,
            material_state: mat_state,
        };

        Ok(ExplicitDynamicsResult {
            steps,
            final_checkpoint,
            dt,
            mass_scale: self.config.mass_scale,
        })
    }
}

/// Configuration for Implicit Static Springback (`*IMPORT, STATE=YES` → `*STATIC`) starting from
/// any [`NonlinearDynamicCheckpoint`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ImplicitSpringbackConfig {
    /// Number of unloading ramp increments releasing the out-of-balance forming/inertia force.
    pub num_steps: usize,
    /// Maximum consistent-tangent Newton-Raphson iterations per increment.
    pub max_iters: usize,
    /// Relative residual convergence tolerance on free DOFs.
    pub rel_tol: f64,
    /// Absolute residual convergence tolerance on free DOFs.
    pub abs_tol: f64,
}

impl Default for ImplicitSpringbackConfig {
    fn default() -> Self {
        Self {
            num_steps: 10,
            max_iters: 25,
            rel_tol: 1e-10,
            abs_tol: 1e-12,
        }
    }
}

/// Snapshot at one unloading step during Implicit Springback.
#[derive(Debug, Clone, PartialEq)]
pub struct ImplicitSpringbackStep {
    pub step: usize,
    /// Unloading fraction `lambda in (0, 1]` (`1.0` = fully unloaded to `f_ext_target`).
    pub unload_fraction: f64,
    pub u: Vec<f64>,
    pub iterations: usize,
    pub free_residual_norm: f64,
}

/// Result returned by [`solve_implicit_springback_from_checkpoint`].
#[derive(Debug, Clone)]
pub struct ImplicitSpringbackResult {
    pub steps: Vec<ImplicitSpringbackStep>,
    /// Terminal static equilibrium checkpoint (`v = 0, a = 0`, updated plastic `material_state`).
    pub final_checkpoint: NonlinearDynamicCheckpoint,
    /// Pure elastic springback displacement change `u_final - u_start`.
    pub springback_delta_u: Vec<f64>,
    pub max_free_residual: f64,
    pub total_iterations: usize,
}

/// Solves implicit static springback / relaxation starting seamlessly from a
/// [`NonlinearDynamicCheckpoint`] (e.g. produced by [`ExplicitDynamicsSolver`]).
///
/// At `lambda = 0`, the checkpoint configuration `u_0` is in exact equilibrium with
/// `f_start = f_int(u_0)`. As `lambda` ramps from `0` to `1`, the effective external load
/// ramps smoothly from `f_start` to `f_ext_target` (typically zeros for free springback):
/// $$f_{\text{eff}}(\lambda) = (1 - \lambda)\,\mathbf{f}_{\text{int}}(\mathbf{u}_0) + \lambda\,\mathbf{f}_{\text{target}}$$
/// preserving the complete committed [`FemMaterialState`] (plastic strain, backstress, $F^p$,
/// contact state) at every step.
pub fn solve_implicit_springback_from_checkpoint(
    evaluator: &dyn NonlinearDynamicEvaluator,
    linear_solver: &mut dyn LinearSolver,
    fixed_dofs: &[usize],
    checkpoint: &NonlinearDynamicCheckpoint,
    f_ext_target: &[f64],
    config: &ImplicitSpringbackConfig,
) -> KernelResult<ImplicitSpringbackResult> {
    let n = evaluator.num_dofs();
    if checkpoint.u.len() != n || f_ext_target.len() != n {
        return Err(domain_error(
            DOMAIN_FEM,
            DomainErrorCode::InvalidTopology,
            format!(
                "Dimension mismatch in implicit springback: n_dofs={n}, ckpt.u={}, f_target={}",
                checkpoint.u.len(),
                f_ext_target.len()
            ),
        ));
    }
    let n_steps = config.num_steps.max(1);
    let fixed: HashSet<usize> = fixed_dofs.iter().copied().collect();
    let free_dofs: Vec<usize> = (0..n).filter(|i| !fixed.contains(i)).collect();
    let n_free = free_dofs.len();
    let mut full_to_free = vec![usize::MAX; n];
    for (fi, &full_d) in free_dofs.iter().enumerate() {
        full_to_free[full_d] = fi;
    }

    let u_start = checkpoint.u.clone();
    let mut u = u_start.clone();
    let mut mat_committed = checkpoint.material_state.clone();
    let (_, f_int_0, mat_init) = evaluator.evaluate_stateful(&u, &mat_committed)?;
    mat_committed = mat_init;
    let f_start = f_int_0;

    let mut steps = Vec::with_capacity(n_steps);
    let mut total_iterations = 0usize;
    let mut max_free_residual = 0.0_f64;
    let mut cached_pattern: Option<kernel::data_plane::SparsityPattern> = None;
    let mut cached_symbolic: Option<Box<dyn kits::algebra::SymbolicFactor>> = None;
    let mut versions = VersionChain::new();
    let mut last_f_int = f_start.clone();

    for s in 1..=n_steps {
        let lam = (s as f64) / (n_steps as f64);
        let f_eff: Vec<f64> = (0..n)
            .map(|i| (1.0 - lam) * f_start[i] + lam * f_ext_target[i])
            .collect();
        let f_ref = l2_norm_subset(&f_eff, &free_dofs)
            .max(l2_norm_subset(&f_start, &free_dofs))
            .max(1.0);

        let mut converged = false;
        let mut iters_used = 0usize;
        let mut final_res_norm = f64::INFINITY;
        let mut trial_mat_accepted = mat_committed.clone();

        for iter in 0..config.max_iters {
            let (k_t, f_int_cur, trial_mat) = evaluator.evaluate_stateful(&u, &mat_committed)?;
            let mut r_free = vec![0.0_f64; n_free];
            for (fi, &d) in free_dofs.iter().enumerate() {
                r_free[fi] = f_eff[d] - f_int_cur[d];
            }
            let r_norm = l2_norm(&r_free);
            final_res_norm = r_norm;
            trial_mat_accepted = trial_mat;
            last_f_int = f_int_cur;

            if r_norm <= config.abs_tol || r_norm <= config.rel_tol * f_ref {
                converged = true;
                iters_used = iter;
                break;
            }

            let k_ff = extract_free_submatrix(&k_t, &full_to_free, n_free)?;
            let pat = k_ff.pattern();
            if cached_pattern.as_ref() != Some(&pat) || cached_symbolic.is_none() {
                versions = versions.bump_pattern();
                cached_symbolic = Some(linear_solver.analyze(&pat, versions.pattern)?);
                cached_pattern = Some(pat);
            } else {
                versions = versions.bump_numeric();
            }
            let numeric = linear_solver.factorize(
                cached_symbolic.as_deref().expect("symbolic cached"),
                &k_ff,
                versions.numeric,
            )?;
            let mut du_free = vec![0.0_f64; n_free];
            numeric.solve(&r_free, &mut du_free)?;
            if du_free.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite Newton increment during implicit springback step {s}"),
                ));
            }

            // Backtracking line-search guard for large-deformation or plastic unloading steps
            let mut alpha = 1.0_f64;
            let mut accepted = false;
            for _ls in 0..8 {
                let mut u_try = u.clone();
                for (fi, &d) in free_dofs.iter().enumerate() {
                    u_try[d] += alpha * du_free[fi];
                }
                if let Ok((_, f_try, _)) = evaluator.evaluate_stateful(&u_try, &mat_committed) {
                    let mut r_try = 0.0_f64;
                    for &d in &free_dofs {
                        let ri = f_eff[d] - f_try[d];
                        r_try += ri * ri;
                    }
                    let r_try_norm = r_try.sqrt();
                    if r_try_norm.is_finite() && (r_try_norm < r_norm || alpha <= 0.0625) {
                        u = u_try;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                for (fi, &d) in free_dofs.iter().enumerate() {
                    u[d] += alpha * du_free[fi];
                }
            }
            iters_used = iter + 1;
        }

        if !converged {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                format!(
                    "Implicit springback failed to converge at step {s}/{n_steps} (||r||={final_res_norm:.3e})"
                ),
            ));
        }

        mat_committed = trial_mat_accepted;
        total_iterations += iters_used;
        max_free_residual = max_free_residual.max(final_res_norm);
        steps.push(ImplicitSpringbackStep {
            step: s,
            unload_fraction: lam,
            u: u.clone(),
            iterations: iters_used,
            free_residual_norm: final_res_norm,
        });
    }

    let springback_delta_u: Vec<f64> = u
        .iter()
        .zip(u_start.iter())
        .map(|(&uf, &u0)| uf - u0)
        .collect();

    let final_checkpoint = NonlinearDynamicCheckpoint {
        step: checkpoint.step + n_steps,
        time: checkpoint.time,
        u,
        v: vec![0.0; n],
        a: vec![0.0; n],
        f_int: last_f_int,
        material_state: mat_committed,
    };

    Ok(ImplicitSpringbackResult {
        steps,
        final_checkpoint,
        springback_delta_u,
        max_free_residual,
        total_iterations,
    })
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|&x| x * x).sum::<f64>().sqrt()
}

fn l2_norm_subset(v: &[f64], indices: &[usize]) -> f64 {
    indices.iter().map(|&i| v[i] * v[i]).sum::<f64>().sqrt()
}

fn extract_free_submatrix(
    k_full: &CscMatrix,
    full_to_free: &[usize],
    n_free: usize,
) -> KernelResult<CscMatrix> {
    let mut triplets: Vec<(usize, usize, f64)> = Vec::new();
    let sym = k_full.storage() != MatrixStorage::General;
    for col in 0..k_full.ncols() {
        let fc = full_to_free[col];
        let start = k_full.col_ptrs()[col];
        let end = k_full.col_ptrs()[col + 1];
        for idx in start..end {
            let row = k_full.row_indices()[idx];
            let fr = full_to_free[row];
            let val = k_full.values()[idx];
            if fr != usize::MAX && fc != usize::MAX {
                triplets.push((fr, fc, val));
                if sym && row != col {
                    triplets.push((fc, fr, val));
                }
            }
        }
    }
    let mut builder = crate::assembly::SparseMatrixBuilder::with_capacity(
        n_free,
        n_free,
        MatrixStorage::General,
        triplets.len(),
    );
    for (r, c, v) in triplets {
        builder.add_entry(r, c, v);
    }
    builder.freeze()
}
