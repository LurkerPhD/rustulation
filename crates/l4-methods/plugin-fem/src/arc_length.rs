//! Crisfield Spherical / Cylindrical Riks **Arc-Length Continuation Solver** (`ArcLengthSolver`).
//!
//! Solves nonlinear static equilibrium paths `f_int(u) - λ f_ref = 0` past upper and lower
//! limit points (snap-through and snap-back) where load-controlled Newton-Raphson diverges
//! due to singular / indefinite tangent stiffness `K_t(u)`.
//!
//! ## Formulation (Crisfield 1981 / Riks 1979)
//! - Spherical constraint (`ψ > 0`, cylindrical when `ψ = 0`):
//!   `Δu^T Δu + ψ² Δλ² (f_ref^T f_ref) = Δs²`
//! - Predictor sign selection via secant alignment with the previous converged step:
//!   `sign = sign(Δu_prev^T δu_t + ψ² Δλ_prev (f_ref^T f_ref))`
//!   (automatically flips `Δλ` sign when crossing a load limit point while marching forward!).
//! - Quadratic Crisfield corrector solving `a1 δλ² + a2 δλ + a3 = 0` with maximum-cosine root
//!   selection (preventing doubling-back onto the traversed branch), adaptive arc-length sizing
//!   with cutbacks, and full residual verification at every converged step!
//! - Reuses L2 [`kits::algebra::LinearSolver`] (`analyze -> factorize -> solve`) and integrates
//!   directly with [`FemAssembler`] / Total Lagrangian NLGEOM / custom [`ElementKernel`] models.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::KernelResult;
use continuum::FiniteStrainConstitutiveModel;
use kits::algebra::LinearSolver;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_FEM};
use fem_ir::{CaseIR, DofLayout, MaterialId};

use crate::nlgeom::assemble_total_lagrangian;

/// Abstract nonlinear internal-force and consistent-tangent evaluator for [`ArcLengthSolver`].
pub trait NonlinearEquilibriumEvaluator {
    /// Total number of physical DOFs.
    fn num_dofs(&self) -> usize;

    /// Evaluates consistent tangent `K_t(u)` and internal force vector `f_int(u)` at full
    /// displacement vector `u` (length `num_dofs`).
    fn evaluate(&self, u: &[f64]) -> KernelResult<(CscMatrix, Vec<f64>)>;
}

/// Built-in [`NonlinearEquilibriumEvaluator`] backed by Total Lagrangian NLGEOM assembly
/// (`assemble_total_lagrangian`), supporting 2D/3D solids and finite-strain 3D trusses/rods.
pub struct TotalLagrangianEvaluator<'a> {
    pub case: &'a CaseIR,
    pub dof_layout: &'a DofLayout,
    pub finite_models: &'a BTreeMap<MaterialId, Arc<dyn FiniteStrainConstitutiveModel>>,
    pub storage: MatrixStorage,
}

impl<'a> NonlinearEquilibriumEvaluator for TotalLagrangianEvaluator<'a> {
    fn num_dofs(&self) -> usize {
        self.dof_layout.num_dofs()
    }

    fn evaluate(&self, u: &[f64]) -> KernelResult<(CscMatrix, Vec<f64>)> {
        let res = assemble_total_lagrangian(
            self.case,
            self.dof_layout,
            u,
            self.finite_models,
            self.storage,
        )?;
        Ok((res.tangent, res.f_int))
    }
}

/// Configuration for [`ArcLengthSolver`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArcLengthConfig {
    /// Initial arc-length radius `Δs_0 > 0`.
    pub initial_arc_length: f64,
    /// Minimum allowed arc-length radius during cutbacks.
    pub min_arc_length: f64,
    /// Maximum allowed arc-length radius during step growth.
    pub max_arc_length: f64,
    /// Crisfield load-scaling parameter `ψ` (`0.0` = cylindrical arc-length, `> 0.0` = spherical).
    pub psi: f64,
    /// Maximum number of continuation steps.
    pub max_steps: usize,
    /// Maximum Crisfield Newton corrector iterations per step.
    pub max_iters_per_step: usize,
    /// Desired corrector iteration count for adaptive arc-length sizing.
    pub desired_iters: usize,
    /// Maximum consecutive arc-length cutbacks before declaring failure.
    pub max_cutbacks: usize,
    /// Relative residual convergence tolerance `||r||_2 <= tol * max(||f_ref||_2, |λ| ||f_ref||_2, 1.0)`.
    pub residual_tol: f64,
    /// Initial predictor direction sign (`+1.0` or `-1.0`).
    pub initial_sign: f64,
    /// Optional stopping condition: stop once `λ >= target_lambda` after traversing at least `min_steps`.
    pub target_lambda: Option<f64>,
    /// Optional stopping condition: stop once `||u||_2 >= max_disp_norm`.
    pub max_disp_norm: Option<f64>,
    /// Optional stopping condition: stop once total cumulative arc-length `s >= max_total_arc_length`.
    pub max_total_arc_length: Option<f64>,
}

impl Default for ArcLengthConfig {
    fn default() -> Self {
        Self {
            initial_arc_length: 0.1,
            min_arc_length: 1e-6,
            max_arc_length: 1.0,
            psi: 1.0,
            max_steps: 100,
            max_iters_per_step: 25,
            desired_iters: 4,
            max_cutbacks: 12,
            residual_tol: 1e-9,
            initial_sign: 1.0,
            target_lambda: None,
            max_disp_norm: None,
            max_total_arc_length: None,
        }
    }
}

/// Converged equilibrium state at one step along the arc-length path.
#[derive(Debug, Clone, PartialEq)]
pub struct ArcLengthStep {
    pub step: usize,
    /// Converged load factor `λ`.
    pub lambda: f64,
    /// Full converged displacement vector `u` (length `num_dofs`).
    pub u: Vec<f64>,
    /// Euclidean norm of the free-DOF equilibrium residual `||f_int(u) - λ f_ref||_2`.
    pub residual_norm: f64,
    /// Relative equilibrium residual `residual_norm / f_scale`.
    pub relative_residual: f64,
    /// Number of Crisfield corrector iterations taken.
    pub iterations: usize,
    /// Arc-length radius `Δs` used for this step.
    pub arc_length: f64,
    /// Cumulative path arc-length `Σ Δs`.
    pub cumulative_arc_length: f64,
    /// True if `Δλ` flipped sign relative to the previous step (limit point traversed).
    pub crossed_limit_point: bool,
}

/// Full equilibrium path traced by [`ArcLengthSolver::solve`].
#[derive(Debug, Clone, PartialEq)]
pub struct ArcLengthResult {
    pub steps: Vec<ArcLengthStep>,
    pub limit_points_crossed: usize,
    pub max_relative_residual: f64,
}

/// Crisfield spherical / cylindrical Riks arc-length continuation solver.
#[derive(Debug, Clone, Copy)]
pub struct ArcLengthSolver {
    pub config: ArcLengthConfig,
}

impl ArcLengthSolver {
    pub fn new(config: ArcLengthConfig) -> Self {
        Self { config }
    }

    /// Traces the nonlinear equilibrium path starting from `(u = 0, λ = 0)`.
    ///
    /// - `evaluator`: nonlinear internal force & consistent tangent evaluator.
    /// - `f_ref_full`: full-space reference external load vector `f_ref` (length `num_dofs`).
    /// - `constrained_dofs`: homogeneous Dirichlet-fixed DOF indices (`u_i = 0`).
    /// - `solver`: indefinite-capable L2 [`LinearSolver`] (e.g. `FaerLuSolver` or `FaerLdltSolver`).
    pub fn solve(
        &self,
        evaluator: &dyn NonlinearEquilibriumEvaluator,
        f_ref_full: &[f64],
        constrained_dofs: &[usize],
        solver: &dyn LinearSolver,
    ) -> KernelResult<ArcLengthResult> {
        let cfg = self.config;
        if !cfg.initial_arc_length.is_finite() || cfg.initial_arc_length <= 0.0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("initial_arc_length must be finite and positive, got {}", cfg.initial_arc_length),
            ));
        }
        if !cfg.psi.is_finite() || cfg.psi < 0.0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                format!("psi must be finite and non-negative, got {}", cfg.psi),
            ));
        }

        let n = evaluator.num_dofs();
        if f_ref_full.len() != n {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidTopology,
                format!("f_ref length {} != num_dofs {n}", f_ref_full.len()),
            ));
        }

        let fixed_set: HashSet<usize> = constrained_dofs.iter().copied().collect();
        let mut free_dofs = Vec::with_capacity(n.saturating_sub(fixed_set.len()));
        let mut full_to_free = vec![usize::MAX; n];
        for i in 0..n {
            if !fixed_set.contains(&i) {
                full_to_free[i] = free_dofs.len();
                free_dofs.push(i);
            }
        }
        let nf = free_dofs.len();
        if nf == 0 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::SingularConstraint,
                "ArcLengthSolver requires at least one free DOF",
            ));
        }

        let f_ref: Vec<f64> = free_dofs.iter().map(|&g| f_ref_full[g]).collect();
        let f_ref_norm_sq: f64 = dot(&f_ref, &f_ref);
        let f_ref_norm = f_ref_norm_sq.sqrt();
        if f_ref_norm <= 1e-30 {
            return Err(domain_error(
                DOMAIN_FEM,
                DomainErrorCode::InvalidMaterialParams,
                "ArcLengthSolver reference load vector f_ref is zero on free DOFs",
            ));
        }
        let beta = cfg.psi * cfg.psi * f_ref_norm_sq;

        let mut u_full = vec![0.0; n];
        let mut lambda = 0.0_f64;
        let mut du_prev = vec![0.0; nf];
        let mut dlam_prev = 0.0_f64;
        let mut has_prev = false;
        let mut ds = cfg.initial_arc_length;
        let mut cum_s = 0.0_f64;

        let mut steps = Vec::with_capacity(cfg.max_steps);
        let mut limit_points_crossed = 0usize;
        let mut max_rel_res = 0.0_f64;
        let mut versions = VersionChain::new();
        let mut cached_pattern: Option<kernel::data_plane::SparsityPattern> = None;
        let mut cached_symbolic: Option<Box<dyn kits::algebra::SymbolicFactor>> = None;

        for step_idx in 1..=cfg.max_steps {
            let mut cutbacks = 0usize;
            let mut converged_step: Option<(Vec<f64>, f64, f64, f64, usize)> = None;

            // Evaluate tangent once at converged state (u_n, λ_n) for predictor.
            let (kt_base_full, _) = evaluator.evaluate(&u_full)?;
            let kt_base = extract_free_submatrix(&kt_base_full, &full_to_free, nf)?;
            let pat_base = kt_base.pattern();
            if cached_pattern.as_ref() != Some(&pat_base) || cached_symbolic.is_none() {
                versions = versions.bump_pattern();
                cached_symbolic = Some(solver.analyze(&pat_base, versions.pattern)?);
                cached_pattern = Some(pat_base);
            } else {
                versions = versions.bump_numeric();
            }
            let fac_base = solver.factorize(
                cached_symbolic.as_deref().unwrap(),
                &kt_base,
                versions.numeric,
            )?;

            let mut du_t0 = vec![0.0; nf];
            fac_base.solve(&f_ref, &mut du_t0)?;
            let denom0 = (dot(&du_t0, &du_t0) + beta).sqrt();
            if !denom0.is_finite() || denom0 <= 1e-30 {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::SingularConstraint,
                    format!("ArcLengthSolver singular predictor tangent at step {step_idx}"),
                ));
            }

            // Predictor sign selection (secant alignment with previous converged step).
            let sign = if !has_prev {
                if cfg.initial_sign >= 0.0 { 1.0 } else { -1.0 }
            } else {
                let align = dot(&du_prev, &du_t0) + beta * dlam_prev;
                if align >= 0.0 { 1.0 } else { -1.0 }
            };

            while cutbacks <= cfg.max_cutbacks {
                // Predictor increment
                let mut dlam = sign * ds / denom0;
                let mut du: Vec<f64> = du_t0.iter().map(|&v| dlam * v).collect();

                let mut step_ok = false;
                let mut iters_used = 0usize;
                let mut final_res_norm = f64::INFINITY;
                let mut final_rel_res = f64::INFINITY;

                for iter in 1..=cfg.max_iters_per_step {
                    iters_used = iter;
                    let mut u_trial = u_full.clone();
                    for (i, &g) in free_dofs.iter().enumerate() {
                        u_trial[g] += du[i];
                    }
                    let lam_trial = lambda + dlam;

                    let (kt_full, f_int_full) = evaluator.evaluate(&u_trial)?;
                    let mut r_free = vec![0.0; nf];
                    for (i, &g) in free_dofs.iter().enumerate() {
                        r_free[i] = f_int_full[g] - lam_trial * f_ref[i];
                    }

                    let res_norm = dot(&r_free, &r_free).sqrt();
                    let f_scale = f_ref_norm.max(lam_trial.abs() * f_ref_norm).max(1.0);
                    let rel_res = res_norm / f_scale;
                    final_res_norm = res_norm;
                    final_rel_res = rel_res;

                    if !res_norm.is_finite() {
                        break;
                    }
                    if rel_res <= cfg.residual_tol {
                        step_ok = true;
                        break;
                    }

                    // Factorize consistent tangent K_t(u_trial) and solve two RHSs: -r and f_ref.
                    let kt_free = extract_free_submatrix(&kt_full, &full_to_free, nf)?;
                    let pat = kt_free.pattern();
                    if cached_pattern.as_ref() != Some(&pat) || cached_symbolic.is_none() {
                        versions = versions.bump_pattern();
                        cached_symbolic = Some(solver.analyze(&pat, versions.pattern)?);
                        cached_pattern = Some(pat);
                    } else {
                        versions = versions.bump_numeric();
                    }
                    let fac = match solver.factorize(
                        cached_symbolic.as_deref().unwrap(),
                        &kt_free,
                        versions.numeric,
                    ) {
                        Ok(f) => f,
                        Err(_) => break,
                    };

                    let neg_r: Vec<f64> = r_free.iter().map(|v| -v).collect();
                    let mut du_r = vec![0.0; nf];
                    let mut du_t = vec![0.0; nf];
                    if fac.solve(&neg_r, &mut du_r).is_err() || fac.solve(&f_ref, &mut du_t).is_err() {
                        break;
                    }

                    // Crisfield quadratic constraint: a1 δλ² + a2 δλ + a3 = 0
                    let u_bar: Vec<f64> = du.iter().zip(du_r.iter()).map(|(a, b)| a + b).collect();
                    let a1 = dot(&du_t, &du_t) + beta;
                    let a2 = 2.0 * (dot(&u_bar, &du_t) + beta * dlam);
                    let a3 = dot(&u_bar, &u_bar) + beta * dlam * dlam - ds * ds;

                    let disc = a2 * a2 - 4.0 * a1 * a3;
                    let ddlam = if disc >= 0.0 && a1 > 1e-30 {
                        let sqrt_d = disc.sqrt();
                        let root1 = (-a2 + sqrt_d) / (2.0 * a1);
                        let root2 = (-a2 - sqrt_d) / (2.0 * a1);

                        // Crisfield maximum-cosine alignment with current increment (du, dlam)
                        let score = |dl: f64| -> f64 {
                            let mut s = beta * dlam * (dlam + dl);
                            for i in 0..nf {
                                s += du[i] * (u_bar[i] + dl * du_t[i]);
                            }
                            s
                        };
                        if score(root1) >= score(root2) {
                            root1
                        } else {
                            root2
                        }
                    } else {
                        // Linearized Riks hyperplane fallback if sphere misses slightly;
                        // if this still fails to converge, cutback halves Δs cleanly.
                        let lin_denom = dot(&du, &du_t) + beta * dlam;
                        if lin_denom.abs() <= 1e-30 {
                            break;
                        }
                        -dot(&du, &du_r) / lin_denom
                    };

                    if !ddlam.is_finite() {
                        break;
                    }
                    for i in 0..nf {
                        du[i] = u_bar[i] + ddlam * du_t[i];
                    }
                    dlam += ddlam;
                }

                if step_ok {
                    converged_step = Some((du, dlam, final_res_norm, final_rel_res, iters_used));
                    break;
                }

                // Cut back arc length and retry step
                cutbacks += 1;
                ds *= 0.5;
                if ds < cfg.min_arc_length {
                    break;
                }
            }

            let Some((du_conv, dlam_conv, res_norm, rel_res, iters)) = converged_step else {
                return Err(domain_error(
                    DOMAIN_FEM,
                    DomainErrorCode::SingularConstraint,
                    format!(
                        "ArcLengthSolver failed to converge at step {step_idx} after {cutbacks} cutback(s) (Δs = {ds:.3e})"
                    ),
                ));
            };

            let crossed_lp = has_prev && (dlam_prev * dlam_conv < 0.0);
            if crossed_lp {
                limit_points_crossed += 1;
            }

            for (i, &g) in free_dofs.iter().enumerate() {
                u_full[g] += du_conv[i];
            }
            lambda += dlam_conv;
            cum_s += ds;
            max_rel_res = max_rel_res.max(rel_res);

            steps.push(ArcLengthStep {
                step: step_idx,
                lambda,
                u: u_full.clone(),
                residual_norm: res_norm,
                relative_residual: rel_res,
                iterations: iters,
                arc_length: ds,
                cumulative_arc_length: cum_s,
                crossed_limit_point: crossed_lp,
            });

            du_prev = du_conv;
            dlam_prev = dlam_conv;
            has_prev = true;

            // Adaptive arc-length update
            let ratio = ((cfg.desired_iters as f64) / (iters.max(1) as f64)).sqrt();
            ds = (ds * ratio.clamp(0.5, 1.5)).clamp(cfg.min_arc_length, cfg.max_arc_length);

            // Check optional stopping criteria
            if let Some(max_u) = cfg.max_disp_norm {
                if dot(&u_full, &u_full).sqrt() >= max_u {
                    break;
                }
            }
            if let Some(max_s) = cfg.max_total_arc_length {
                if cum_s >= max_s {
                    break;
                }
            }
            if let Some(t_lam) = cfg.target_lambda {
                if lambda >= t_lam && step_idx > 1 {
                    break;
                }
            }
        }

        Ok(ArcLengthResult {
            steps,
            limit_points_crossed,
            max_relative_residual: max_rel_res,
        })
    }
}

/// Extracts the free-DOF submatrix `K_ff` preserving `mat.storage()`.
fn extract_free_submatrix(
    mat: &CscMatrix,
    full_to_free: &[usize],
    nf: usize,
) -> KernelResult<CscMatrix> {
    let mut triplets = Vec::new();
    for col in 0..mat.ncols() {
        let cf = full_to_free[col];
        if cf == usize::MAX {
            continue;
        }
        let start = mat.col_ptrs()[col];
        let end = mat.col_ptrs()[col + 1];
        for idx in start..end {
            let row = mat.row_indices()[idx];
            let rf = full_to_free[row];
            if rf != usize::MAX {
                let v = mat.values()[idx];
                if v != 0.0 {
                    triplets.push((rf, cf, v));
                }
            }
        }
    }
    CscMatrix::from_triplets(nf, nf, mat.storage(), &triplets)
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}
