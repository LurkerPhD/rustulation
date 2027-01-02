//! Layer-4 orchestration for advanced multi-physics & nonlinear dynamic solvers:
//! - Two-stage Explicit Central-Difference Forming -> Lossless Implicit Plastic Springback
//!   (`run_explicit_springback`)
//! - `SOL 400` True Nonlinear Implicit Dynamics (`Generalized-alpha`, `HHT-alpha`, `Newmark-beta`)
//!   with `NLGEOM`, lossless JSON restart checkpointing, and exact `LocalFrameRotationPass` +
//!   `EliminationConstraintPass` enforcement (`solve_nonlinear_dynamic`)
//! - Two-way Coupled Thermo-Mechanical / Thermo-Plastic analysis (`*COUPLED TEMPERATURE-DISPLACEMENT`)
//!   honoring active subcase mechanical loads and non-zero prescribed displacements
//!   (`solve_coupled_thermo_plastic`)
//!
//! All three workflows expand `*TIE` declarations before solving and **fail closed** with
//! `ErrorCode::CAPABILITY_MISMATCH` whenever an unsupported constraint, non-zero BC, or local
//! coordinate frame cannot be enforced accurately by the underlying solver.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use fem_ir::{
    AnalysisSequence, CaseIR, ConstraintRowKind, ConstraintSet, LinearConstraintRow, LoadSet,
    NodeId, PhysicalSystem, ThermalBoundarySet, ThermalDirichletBc,
};
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::algebra::{SystemPass, SystemSolution, UndoToken};
use plugin_fem::{
    activity_mask_from_case, assemble_mass_matrix, estimate_critical_time_step,
    expand_case_ties_if_present, extract_lumped_mass_diag, solve_coupled_thermo_mechanical,
    solve_implicit_springback_from_checkpoint, CoupledThermoMechConfig, ExplicitDynamicsConfig,
    ExplicitDynamicsSolver, ExtraNeumannLoads, FemAssembler, FemAssemblyConfig,
    FemDynamicEvaluator, FemMaterialState, GeneralizedAlphaParams, ImplicitSpringbackConfig,
    NonlinearDynamicCheckpoint, NonlinearDynamicEvaluator, NonlinearDynamicsConfig,
    NonlinearDynamicsSolver, DEFAULT_DEACTIVATED_ELEMENT_SCALE,
};
use plugin_materials::{constitutive_model_from_spec, finite_strain_model_from_spec};
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};
use plugin_solvers::{EliminationConstraintPass, LocalFrameRotationPass};
use serde::{Deserialize, Serialize};

use crate::snapshot::ControlSession;

/// Request parameters for two-stage Explicit Forming -> Implicit Plastic Springback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplicitSpringbackRequest {
    pub num_explicit_steps: usize,
    pub mass_scale: f64,
    pub rayleigh_alpha: f64,
    pub cfl_safety: f64,
    pub springback_steps: usize,
    pub ramp_fraction: f64,
    pub subcase_id: Option<u32>,
}

impl Default for ExplicitSpringbackRequest {
    fn default() -> Self {
        Self {
            num_explicit_steps: 800,
            mass_scale: 16.0,
            rayleigh_alpha: 150.0,
            cfl_safety: 0.5,
            springback_steps: 10,
            ramp_fraction: 0.6,
            subcase_id: None,
        }
    }
}

/// Result summary returned by [`run_explicit_springback`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplicitSpringbackSummary {
    pub dt_explicit: f64,
    pub explicit_steps: usize,
    pub springback_steps: usize,
    pub u_formed: Vec<f64>,
    pub u_springback: Vec<f64>,
    pub springback_delta_u: Vec<f64>,
    pub max_disp_formed: f64,
    pub max_disp_permanent: f64,
    pub max_rebound: f64,
    pub max_kappa: f64,
    pub rel_residual: f64,
}

/// Request parameters for `SOL 400` true nonlinear implicit dynamics (`*DYNAMIC`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonlinearDynamicRequest {
    pub dt: f64,
    pub num_steps: usize,
    pub rho_inf: f64,
    pub integrator: String,
    pub nlgeom: bool,
    pub rayleigh_alpha: f64,
    pub rayleigh_beta: f64,
    pub load_ramp_time: f64,
    pub coupled_mass: bool,
    pub checkpoint_in: Option<String>,
    pub checkpoint_out: Option<String>,
    pub subcase_id: Option<u32>,
}

impl Default for NonlinearDynamicRequest {
    fn default() -> Self {
        Self {
            dt: 0.01,
            num_steps: 50,
            rho_inf: 0.9,
            integrator: "generalized_alpha".to_string(),
            nlgeom: true,
            rayleigh_alpha: 0.0,
            rayleigh_beta: 0.0,
            load_ramp_time: 0.0,
            coupled_mass: false,
            checkpoint_in: None,
            checkpoint_out: None,
            subcase_id: None,
        }
    }
}

/// Result summary returned by [`solve_nonlinear_dynamic`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NonlinearDynamicSummary {
    pub num_steps: usize,
    pub final_step: usize,
    pub final_time: f64,
    pub u: Vec<f64>,
    pub v: Vec<f64>,
    pub a: Vec<f64>,
    pub times: Vec<f64>,
    pub kinetic_energy: Vec<f64>,
    pub max_disp: f64,
    pub max_kinetic_energy: f64,
    pub total_iterations: usize,
    pub total_cutbacks: usize,
    pub max_rel_residual: f64,
    pub checkpoint_out: Option<String>,
}

/// Request parameters for two-way coupled thermo-mechanical / thermo-plastic analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupledThermoPlasticRequest {
    pub dt: f64,
    pub num_steps: usize,
    pub t_init: f64,
    pub t_ref: Option<f64>,
    pub taylor_quinney: f64,
    pub fixed_temp_nodes: Option<Vec<(usize, f64)>>,
    pub nlgeom: bool,
    pub load_targets: Option<Vec<f64>>,
    pub subcase_id: Option<u32>,
}

impl Default for CoupledThermoPlasticRequest {
    fn default() -> Self {
        Self {
            dt: 0.1,
            num_steps: 10,
            t_init: 293.15,
            t_ref: None,
            taylor_quinney: 0.9,
            fixed_temp_nodes: None,
            nlgeom: false,
            load_targets: None,
            subcase_id: None,
        }
    }
}

/// Per-step summary emitted in [`CoupledThermoPlasticSummary::steps`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupledThermoPlasticStepSummary {
    pub step: usize,
    pub time: f64,
    pub load_factor: f64,
    pub max_kappa: f64,
    pub max_temp: f64,
    pub plastic_heat_power: f64,
}

/// Result summary returned by [`solve_coupled_thermo_plastic`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupledThermoPlasticSummary {
    pub num_steps: usize,
    pub u: Vec<f64>,
    pub temperatures: Vec<f64>,
    pub max_disp: f64,
    pub max_temp: f64,
    pub delta_temp: f64,
    pub max_kappa: f64,
    pub steps: Vec<CoupledThermoPlasticStepSummary>,
}

fn capability_err(msg: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::CAPABILITY_MISMATCH, msg)
}

fn invalid_arg(msg: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(ErrorDomain::PLUGIN, ErrorCode::INVALID_ARGUMENT, msg)
}

fn resolve_active_step_ids(
    case: &CaseIR,
    subcase_id: Option<u32>,
) -> KernelResult<(u32, Option<u32>, Option<u32>)> {
    match &case.analysis {
        AnalysisSequence::IndependentCases(cases) => {
            let lc = match subcase_id {
                Some(id) => cases
                    .iter()
                    .find(|c| c.id == id)
                    .ok_or_else(|| invalid_arg(format!("Subcase {id} not found in CaseIR")))?,
                None => cases
                    .first()
                    .ok_or_else(|| invalid_arg("CaseIR has no load cases"))?,
            };
            Ok((lc.id, lc.load_set_id, lc.constraint_set_id))
        }
        AnalysisSequence::SequentialSteps(steps) => {
            let st = match subcase_id {
                Some(id) => steps
                    .iter()
                    .find(|s| s.id == id)
                    .ok_or_else(|| invalid_arg(format!("Sequential step {id} not found in CaseIR")))?,
                None => steps
                    .last()
                    .ok_or_else(|| invalid_arg("CaseIR has no sequential steps"))?,
            };
            Ok((st.id, st.load_set_id, st.constraint_set_id))
        }
    }
}

fn describe_constraint_row(row: &LinearConstraintRow) -> String {
    match &row.label {
        Some(lbl) => format!("row {:?} (kind={:?}, label='{}', terms={})", row.id, row.kind, lbl, row.terms.len()),
        None => format!("row {:?} (kind={:?}, terms={})", row.id, row.kind, row.terms.len()),
    }
}

fn build_assembler_for_case(
    case: &CaseIR,
    subcase_id: u32,
    nlgeom: bool,
) -> KernelResult<FemAssembler> {
    let mut asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        subcase_id,
        ..Default::default()
    })
    .with_nlgeom(nlgeom);

    if !case.model_changes().is_empty() {
        let mask = activity_mask_from_case(case, subcase_id, DEFAULT_DEACTIVATED_ELEMENT_SCALE)?;
        asm = asm.with_activity_mask(mask);
    }

    let mut solid_mat_ids = BTreeSet::new();
    for blk in &case.mesh.blocks {
        if let Some(prop) = case.properties.get(&blk.property_id) {
            if prop.section.analysis_mode().is_some() {
                solid_mat_ids.insert(prop.material_id);
            }
        }
    }

    for (&mid, spec) in &case.materials {
        let model = constitutive_model_from_spec(spec)?;
        asm.register_material(mid, model);
        if nlgeom {
            if solid_mat_ids.contains(&mid) {
                let finite_model = finite_strain_model_from_spec(spec)?;
                asm.register_finite_material(mid, finite_model);
            } else if let Ok(finite_model) = finite_strain_model_from_spec(spec) {
                asm.register_finite_material(mid, finite_model);
            }
        }
    }
    Ok(asm)
}

fn extract_strict_spc_dofs(
    solver_name: &str,
    cset: Option<&ConstraintSet>,
    layout: &fem_ir::DofLayout,
    allow_nonzero_rhs: bool,
) -> KernelResult<Vec<(usize, f64)>> {
    let Some(cs) = cset else {
        return Ok(Vec::new());
    };
    let mut prescribed: BTreeMap<usize, f64> = BTreeMap::new();
    for row in &cs.rows {
        if row.kind != ConstraintRowKind::Support || row.terms.len() != 1 {
            return Err(capability_err(format!(
                "{solver_name} does not support multi-point constraint {} (MPC/RBE2/RBE3/*COUPLING/*TIE); refusing to silently drop constraint",
                describe_constraint_row(row)
            )));
        }
        let term = row.terms[0];
        if !term.coeff.is_finite() || term.coeff.abs() <= 1e-15 || !row.rhs.is_finite() {
            return Err(invalid_arg(format!(
                "{solver_name} encountered invalid SPC {} (coeff={}, rhs={})",
                describe_constraint_row(row),
                term.coeff,
                row.rhs
            )));
        }
        let value = row.rhs / term.coeff;
        if !allow_nonzero_rhs && value.abs() > 1e-15 {
            return Err(capability_err(format!(
                "{solver_name} does not support non-zero prescribed displacement {} on node {:?} DOF {:?} (value={value:.6e}); refusing to silently drop BC",
                describe_constraint_row(row),
                term.node,
                term.dof
            )));
        }
        if let Some(d) = layout.node_dof(term.node, term.dof) {
            if let Some(&prev) = prescribed.get(&d) {
                if (prev - value).abs() > 1e-12 {
                    return Err(invalid_arg(format!(
                        "{solver_name} detected conflicting SPC values on DOF {d}: {prev:.6e} vs {value:.6e}"
                    )));
                }
            } else {
                prescribed.insert(d, value);
            }
        }
    }
    Ok(prescribed.into_iter().collect())
}

/// Runs a two-stage Explicit Central-Difference Forming -> Lossless Implicit Plastic Springback
/// workflow on `case`.
pub fn run_explicit_springback(
    case: &CaseIR,
    cfg: &ExplicitSpringbackRequest,
) -> KernelResult<ExplicitSpringbackSummary> {
    let expanded = expand_case_ties_if_present(case)?;
    let case = expanded.as_ref();
    case.validate()?;

    if !case.pretension_sections().is_empty() {
        return Err(capability_err(
            "run_explicit_springback does not support *PRE-TENSION SECTION constraints; refusing to silently drop pre-tension section",
        ));
    }
    if !case.mesh.node_frames.is_empty() {
        return Err(capability_err(format!(
            "run_explicit_springback does not support local nodal coordinate frames (mesh.node_frames has {} entry/entries); refusing to silently ignore local CD frames",
            case.mesh.node_frames.len()
        )));
    }

    let (active_sc_id, load_set_id, constraint_set_id) =
        resolve_active_step_ids(case, cfg.subcase_id)?;
    let asm = build_assembler_for_case(case, active_sc_id, case.nlgeom)?;
    let phys = asm.assemble_physical_system_with_thermal(
        case,
        load_set_id,
        &ExtraNeumannLoads::default(),
        constraint_set_id,
        None,
        None,
        VersionChain::new(),
    )?;

    let cset = constraint_set_id.and_then(|cid| case.constraint_sets.get(&cid));
    let fixed_pairs = extract_strict_spc_dofs("run_explicit_springback", cset, &phys.dof_layout, false)?;
    let fixed_dofs: Vec<usize> = fixed_pairs.into_iter().map(|(d, _)| d).collect();

    let mass = assemble_mass_matrix(case, &phys.dof_layout, MatrixStorage::General, false)?;
    let m_diag = extract_lumped_mass_diag(&mass, cfg.mass_scale)?;
    let dt_crit = estimate_critical_time_step(case)? * cfg.mass_scale.sqrt();
    let dt = cfg.cfl_safety.clamp(0.1, 0.9) * dt_crit;
    let explicit_steps = cfg.num_explicit_steps.max(1);
    let springback_steps = cfg.springback_steps.max(1);
    let t_form = dt * (explicit_steps as f64);
    let f_peak = phys.f_ext.clone();
    let n = phys.dof_layout.num_dofs();
    let f_ref_norm = f_peak.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
    let ramp_t = (cfg.ramp_fraction.clamp(0.1, 1.0) * t_form).max(dt);

    let eval = FemDynamicEvaluator {
        assembler: &asm,
        case,
        physical: &phys,
    };
    let state0 = asm.initial_material_state(case)?;
    let exp_res = ExplicitDynamicsSolver::new(ExplicitDynamicsConfig {
        dt,
        num_steps: explicit_steps,
        rayleigh_alpha: cfg.rayleigh_alpha,
        mass_scale: cfg.mass_scale,
        save_every: (explicit_steps / 20).max(1),
    })
    .solve(
        &eval,
        &m_diag,
        &fixed_dofs,
        &vec![0.0; n],
        &vec![0.0; n],
        state0,
        |t| {
            let s = (t / ramp_t).clamp(0.0, 1.0);
            let smooth = s * s * (3.0 - 2.0 * s);
            f_peak.iter().map(|&v| v * smooth).collect()
        },
    )?;

    let mut lu = FaerLuSolver::new(FaerLuConfig::default())?;
    let sb_res = solve_implicit_springback_from_checkpoint(
        &eval,
        &mut lu,
        &fixed_dofs,
        &exp_res.final_checkpoint,
        &vec![0.0; n],
        &ImplicitSpringbackConfig {
            num_steps: springback_steps,
            max_iters: 25,
            rel_tol: 1e-10,
            abs_tol: 1e-11,
        },
    )?;

    let max_abs = |v: &[f64]| v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let kappa_max = sb_res
        .final_checkpoint
        .material_state
        .blocks
        .iter()
        .filter(|b| b.num_vars > 0 && b.num_gp > 0)
        .map(|b| {
            let off = (b.num_vars - 1) * b.num_gp;
            b.data[off..off + b.num_gp]
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
        })
        .fold(0.0_f64, f64::max);

    let max_disp_formed = max_abs(&exp_res.final_checkpoint.u);
    let max_disp_permanent = max_abs(&sb_res.final_checkpoint.u);
    let max_rebound = max_abs(&sb_res.springback_delta_u);

    Ok(ExplicitSpringbackSummary {
        dt_explicit: dt,
        explicit_steps: cfg.num_explicit_steps,
        springback_steps: cfg.springback_steps,
        u_formed: exp_res.final_checkpoint.u,
        u_springback: sb_res.final_checkpoint.u,
        springback_delta_u: sb_res.springback_delta_u,
        max_disp_formed,
        max_disp_permanent,
        max_rebound,
        max_kappa: kappa_max,
        rel_residual: sb_res.max_free_residual / f_ref_norm,
    })
}

/// Reduced-coordinate [`NonlinearDynamicEvaluator`] enforcing `LocalFrameRotationPass` and
/// homogeneous `EliminationConstraintPass` (`*TIE`, `MPC`, `RBE2`/`RBE3`, `*COUPLING`, SPCs)
/// exactly inside `SOL 400` nonlinear implicit dynamics.
struct ReducedDynamicEvaluator<'a> {
    assembler: &'a FemAssembler,
    case: &'a CaseIR,
    physical: &'a PhysicalSystem,
    rotation: &'a LocalFrameRotationPass,
    elim: &'a EliminationConstraintPass,
    token: &'a UndoToken,
    master_dim: usize,
}

impl<'a> ReducedDynamicEvaluator<'a> {
    fn expand_vector(&self, v_master: &[f64]) -> KernelResult<Vec<f64>> {
        let sol = SystemSolution {
            versions: self.token.after_versions,
            subcase_id: self.token.subcase_id,
            u: v_master.to_vec(),
            lambda_support: None,
            lambda_mpc: None,
        };
        let v_loc = self.elim.backward(sol, self.token)?.u;
        if self.rotation.is_empty() {
            Ok(v_loc)
        } else {
            self.rotation.local_to_global(&v_loc)
        }
    }
}

impl<'a> NonlinearDynamicEvaluator for ReducedDynamicEvaluator<'a> {
    fn num_dofs(&self) -> usize {
        self.master_dim
    }

    fn evaluate_stateful(
        &self,
        u: &[f64],
        committed: &FemMaterialState,
    ) -> KernelResult<(CscMatrix, Vec<f64>, FemMaterialState)> {
        let u_full = self.expand_vector(u)?;
        let nl = self.assembler.assemble_tangent_and_internal_forces(
            self.case,
            self.physical,
            &u_full,
            committed,
        )?;
        let k_loc: Cow<'_, CscMatrix> = if self.rotation.is_empty() {
            Cow::Borrowed(&nl.tangent)
        } else {
            Cow::Owned(self.rotation.transform_matrix(&nl.tangent)?)
        };
        let k_red = self.elim.transform_matrix(k_loc.as_ref(), self.token)?;
        let f_int_loc = if self.rotation.is_empty() {
            nl.f_int
        } else {
            self.rotation.global_to_local(&nl.f_int)?
        };
        let f_int_red = self.elim.transform_vector(&f_int_loc, self.token)?;
        Ok((k_red, f_int_red, nl.trial_state))
    }

    fn evaluate_internal_forces_stateful(
        &self,
        u: &[f64],
        committed: &FemMaterialState,
    ) -> KernelResult<(Vec<f64>, FemMaterialState)> {
        let u_full = self.expand_vector(u)?;
        let (f_int, trial) = self.assembler.assemble_internal_forces_stateful(
            self.case,
            self.physical,
            &u_full,
            committed,
        )?;
        let f_int_loc = if self.rotation.is_empty() {
            f_int
        } else {
            self.rotation.global_to_local(&f_int)?
        };
        let f_int_red = self.elim.transform_vector(&f_int_loc, self.token)?;
        Ok((f_int_red, trial))
    }
}

/// Runs `SOL 400` true nonlinear implicit dynamics (`Generalized-alpha`, `HHT-alpha`, or
/// `Newmark-beta`) with optional `NLGEOM` large deformations, exact homogeneous MPC/`*TIE`/CD
/// frame enforcement via `EliminationConstraintPass` + `LocalFrameRotationPass`, and lossless
/// JSON restart checkpointing.
pub fn solve_nonlinear_dynamic(
    case: &CaseIR,
    cfg: &NonlinearDynamicRequest,
) -> KernelResult<NonlinearDynamicSummary> {
    let expanded = expand_case_ties_if_present(case)?;
    let mut working_case = expanded.into_owned();
    working_case.nlgeom = cfg.nlgeom;
    working_case.validate()?;

    if !working_case.pretension_sections().is_empty() {
        return Err(capability_err(
            "solve_nonlinear_dynamic (SOL 400) does not support *PRE-TENSION SECTION declarations directly; refusing to silently drop pre-tension section",
        ));
    }

    let int_params = match cfg.integrator.trim().to_ascii_lowercase().as_str() {
        "generalized_alpha" | "gen_alpha" | "alpha" => {
            GeneralizedAlphaParams::from_spectral_radius(cfg.rho_inf)?
        }
        "hht" | "hht_alpha" => {
            let alpha_hht = -(1.0 - cfg.rho_inf).clamp(0.0, 1.0 / 3.0);
            GeneralizedAlphaParams::hht(alpha_hht)?
        }
        "newmark" | "newmark_beta" => GeneralizedAlphaParams::newmark(0.25, 0.5)?,
        other => {
            return Err(invalid_arg(format!(
                "Unknown integrator {other:?} (expected 'generalized_alpha', 'hht', or 'newmark')"
            )));
        }
    };

    let (active_sc_id, load_set_id, constraint_set_id) =
        resolve_active_step_ids(&working_case, cfg.subcase_id)?;
    let asm = build_assembler_for_case(&working_case, active_sc_id, cfg.nlgeom)?;
    let phys = asm.assemble_physical_system_with_thermal(
        &working_case,
        load_set_id,
        &ExtraNeumannLoads::default(),
        constraint_set_id,
        None,
        None,
        VersionChain::new(),
    )?;

    let cset = constraint_set_id.and_then(|cid| working_case.constraint_sets.get(&cid));
    let mut has_general_mpc = false;
    if let Some(cs) = cset {
        for row in &cs.rows {
            if !row.rhs.is_finite() {
                return Err(invalid_arg(format!(
                    "solve_nonlinear_dynamic (SOL 400) encountered non-finite RHS in {}",
                    describe_constraint_row(row)
                )));
            }
            if row.rhs.abs() > 1e-15 {
                return Err(capability_err(format!(
                    "solve_nonlinear_dynamic (SOL 400) does not support non-zero prescribed constraint RHS in {} (rhs={:.6e}); refusing to silently drop inhomogeneous BC",
                    describe_constraint_row(row),
                    row.rhs
                )));
            }
            if row.kind != ConstraintRowKind::Support || row.terms.len() != 1 {
                has_general_mpc = true;
            }
        }
    }

    let rotation = LocalFrameRotationPass::try_new(fem_ir::extract_local_frame_blocks(
        &working_case.mesh,
        &phys.dof_layout,
    )?)?;
    let mass = assemble_mass_matrix(
        &working_case,
        &phys.dof_layout,
        MatrixStorage::General,
        cfg.coupled_mass,
    )?;
    let solver = FaerLuSolver::new(FaerLuConfig::default())?;
    let dyn_solver = NonlinearDynamicsSolver::new(NonlinearDynamicsConfig {
        integrator: int_params,
        dt: cfg.dt,
        num_steps: cfg.num_steps.max(1),
        rayleigh_alpha: cfg.rayleigh_alpha,
        rayleigh_beta: cfg.rayleigh_beta,
        ..Default::default()
    });

    let load_ramp_time = cfg.load_ramp_time;
    let res = if !has_general_mpc && rotation.is_empty() {
        let fixed_pairs =
            extract_strict_spc_dofs("solve_nonlinear_dynamic (SOL 400)", cset, &phys.dof_layout, false)?;
        let fixed_dofs: Vec<usize> = fixed_pairs.into_iter().map(|(d, _)| d).collect();
        let k0_opt = if cfg.rayleigh_beta > 0.0 {
            Some(&phys.stiffness)
        } else {
            None
        };
        let f_peak = phys.f_ext.clone();
        let n = phys.dof_layout.num_dofs();
        let eval = FemDynamicEvaluator {
            assembler: &asm,
            case: &working_case,
            physical: &phys,
        };
        let load_fn = |t: f64| -> Vec<f64> {
            if load_ramp_time <= 0.0 {
                f_peak.clone()
            } else {
                let s = (t / load_ramp_time).clamp(0.0, 1.0);
                f_peak.iter().map(|&v| v * s).collect()
            }
        };
        let r = if let Some(in_path) = cfg.checkpoint_in.as_deref() {
            let ckpt = NonlinearDynamicCheckpoint::load_json(in_path)?;
            dyn_solver.resume_from_checkpoint(
                &eval,
                &mass,
                k0_opt,
                &fixed_dofs,
                ckpt,
                load_fn,
                &solver,
            )?
        } else {
            let state0 = asm.initial_material_state(&working_case)?;
            dyn_solver.solve(
                &eval,
                &mass,
                k0_opt,
                &fixed_dofs,
                vec![0.0; n],
                vec![0.0; n],
                state0,
                load_fn,
                &solver,
            )?
        };
        if let Some(out_path) = cfg.checkpoint_out.as_deref() {
            r.final_checkpoint.save_json(out_path)?;
        }
        r
    } else {
        // Exact reduced-coordinate SOL 400 path enforcing LocalFrameRotationPass +
        // homogeneous EliminationConstraintPass (*TIE / MPC / RBE2 / RBE3 / *COUPLING / SPCs).
        let elim = EliminationConstraintPass::try_new(
            phys.constraints_support.clone(),
            phys.constraints_mpc.clone(),
        )?;
        let mut reduced = phys.into_initial_reduced();
        if !rotation.is_empty() {
            reduced = rotation.forward(reduced)?.0;
        }
        let (after_mpc, token) = elim.forward(reduced)?;
        let master_dim = after_mpc.active_dof_count;
        let master_cols = EliminationConstraintPass::master_to_full_dofs(&token).ok_or_else(|| {
            invalid_arg("EliminationConstraintPass did not expose master DOF map")
        })?;

        let m_loc: Cow<'_, CscMatrix> = if rotation.is_empty() {
            Cow::Borrowed(&mass)
        } else {
            Cow::Owned(rotation.transform_matrix(&mass)?)
        };
        let m_red = elim.transform_matrix(m_loc.as_ref(), &token)?;

        let k0_red = if cfg.rayleigh_beta > 0.0 {
            let k_loc: Cow<'_, CscMatrix> = if rotation.is_empty() {
                Cow::Borrowed(&phys.stiffness)
            } else {
                Cow::Owned(rotation.transform_matrix(&phys.stiffness)?)
            };
            Some(elim.transform_matrix(k_loc.as_ref(), &token)?)
        } else {
            None
        };

        let f_peak_loc = if rotation.is_empty() {
            phys.f_ext.clone()
        } else {
            rotation.global_to_local(&phys.f_ext)?
        };
        let f_peak_red = elim.transform_vector(&f_peak_loc, &token)?;
        let eval = ReducedDynamicEvaluator {
            assembler: &asm,
            case: &working_case,
            physical: &phys,
            rotation: &rotation,
            elim: &elim,
            token: &token,
            master_dim,
        };
        let load_fn_red = |t: f64| -> Vec<f64> {
            if load_ramp_time <= 0.0 {
                f_peak_red.clone()
            } else {
                let s = (t / load_ramp_time).clamp(0.0, 1.0);
                f_peak_red.iter().map(|&v| v * s).collect()
            }
        };

        let restrict_vec = |v_full: &[f64]| -> KernelResult<Vec<f64>> {
            let v_loc = if rotation.is_empty() {
                Cow::Borrowed(v_full)
            } else {
                Cow::Owned(rotation.global_to_local(v_full)?)
            };
            Ok(master_cols.iter().map(|&d| v_loc[d]).collect())
        };

        let mut r = if let Some(in_path) = cfg.checkpoint_in.as_deref() {
            let mut ckpt = NonlinearDynamicCheckpoint::load_json(in_path)?;
            if ckpt.u.len() == phys.dof_layout.num_dofs() {
                ckpt.u = restrict_vec(&ckpt.u)?;
                ckpt.v = restrict_vec(&ckpt.v)?;
                ckpt.a = restrict_vec(&ckpt.a)?;
            }
            dyn_solver.resume_from_checkpoint(
                &eval,
                &m_red,
                k0_red.as_ref(),
                &[],
                ckpt,
                load_fn_red,
                &solver,
            )?
        } else {
            let state0 = asm.initial_material_state(&working_case)?;
            dyn_solver.solve(
                &eval,
                &m_red,
                k0_red.as_ref(),
                &[],
                vec![0.0; master_dim],
                vec![0.0; master_dim],
                state0,
                load_fn_red,
                &solver,
            )?
        };
        // Expand final state back to canonical global physical DOFs before saving/returning.
        r.final_checkpoint.u = eval.expand_vector(&r.final_checkpoint.u)?;
        r.final_checkpoint.v = eval.expand_vector(&r.final_checkpoint.v)?;
        r.final_checkpoint.a = eval.expand_vector(&r.final_checkpoint.a)?;
        if let Some(out_path) = cfg.checkpoint_out.as_deref() {
            r.final_checkpoint.save_json(out_path)?;
        }
        r
    };

    let max_disp = res
        .final_checkpoint
        .u
        .iter()
        .map(|x| x.abs())
        .fold(0.0_f64, f64::max);
    let max_ke = res
        .steps
        .iter()
        .map(|s| s.kinetic_energy)
        .fold(0.0_f64, f64::max);
    let times: Vec<f64> = res.steps.iter().map(|s| s.time).collect();
    let ke_history: Vec<f64> = res.steps.iter().map(|s| s.kinetic_energy).collect();

    Ok(NonlinearDynamicSummary {
        num_steps: res.steps.len(),
        final_step: res.final_checkpoint.step,
        final_time: res.final_checkpoint.time,
        u: res.final_checkpoint.u,
        v: res.final_checkpoint.v,
        a: res.final_checkpoint.a,
        times,
        kinetic_energy: ke_history,
        max_disp,
        max_kinetic_energy: max_ke,
        total_iterations: res.total_iterations,
        total_cutbacks: res.total_cutbacks,
        max_rel_residual: res.max_rel_residual,
        checkpoint_out: cfg.checkpoint_out.clone(),
    })
}

/// Runs two-way coupled thermo-mechanical / thermo-plastic incremental analysis
/// (Taylor-Quinney inelastic dissipation heating + thermal expansion feedback).
///
/// Honors active subcase mechanical `load_set_id`, non-zero prescribed displacements,
/// `NLGEOM` finite-strain material registration, and `*TIE` expansion (failing closed on
/// unsupported multi-point constraints or local nodal coordinate frames).
pub fn solve_coupled_thermo_plastic(
    case: &CaseIR,
    cfg: &CoupledThermoPlasticRequest,
) -> KernelResult<CoupledThermoPlasticSummary> {
    let expanded = expand_case_ties_if_present(case)?;
    let mut working_case = expanded.into_owned();
    working_case.nlgeom = cfg.nlgeom;
    working_case.validate()?;

    if !working_case.pretension_sections().is_empty() {
        return Err(capability_err(
            "solve_coupled_thermo_plastic does not support *PRE-TENSION SECTION constraints; refusing to silently drop pre-tension section",
        ));
    }
    if !working_case.mesh.node_frames.is_empty() {
        return Err(capability_err(format!(
            "solve_coupled_thermo_plastic does not support local nodal coordinate frames (mesh.node_frames has {} entry/entries); refusing to silently ignore local CD frames",
            working_case.mesh.node_frames.len()
        )));
    }

    let n_nodes = working_case.mesh.num_nodes();
    let (active_sc_id, load_set_id, constraint_set_id) =
        resolve_active_step_ids(&working_case, cfg.subcase_id)?;

    // Normalize the active subcase's mechanical LoadSet and ConstraintSet into ID 1 so
    // `plugin_fem::solve_coupled_thermo_mechanical` (which queries set ID 1 internally)
    // honors the exact active subcase loads and constraints.
    let active_load_set = match load_set_id {
        Some(lid) => {
            let mut ls = working_case
                .load_sets
                .get(&lid)
                .cloned()
                .ok_or_else(|| invalid_arg(format!("Load set {lid} not found in CaseIR")))?;
            ls.id = 1;
            ls
        }
        None => LoadSet {
            id: 1,
            name: "ZERO_MECH_LOAD".to_string(),
            nodal_loads: Vec::new(),
            tractions: Vec::new(),
            varying_tractions: Vec::new(),
            body_forces: Vec::new(),
            line_loads: Vec::new(),
            mass_gravity_accelerations: Vec::new(),
            rotational_loads: Vec::new(),
        },
    };
    let active_cset = match constraint_set_id {
        Some(cid) => {
            let mut cs = working_case
                .constraint_sets
                .get(&cid)
                .cloned()
                .ok_or_else(|| invalid_arg(format!("Constraint set {cid} not found in CaseIR")))?;
            cs.id = 1;
            cs
        }
        None => ConstraintSet::new(1, "EMPTY_SPC"),
    };
    working_case.load_sets.insert(1, active_load_set);
    working_case.constraint_sets.insert(1, active_cset);

    let targets = cfg.load_targets.clone().unwrap_or_else(|| {
        let ns = cfg.num_steps.max(1);
        (1..=ns).map(|i| i as f64 / ns as f64).collect()
    });
    let eff_t_ref = cfg.t_ref.unwrap_or(cfg.t_init);

    let asm = build_assembler_for_case(&working_case, active_sc_id, cfg.nlgeom)?;
    let phys = asm.assemble_physical_system_with_thermal(
        &working_case,
        Some(1),
        &ExtraNeumannLoads::default(),
        Some(1),
        None,
        None,
        VersionChain::new(),
    )?;

    let cset = working_case.constraint_sets.get(&1);
    let fixed_dofs =
        extract_strict_spc_dofs("solve_coupled_thermo_plastic", cset, &phys.dof_layout, true)?;

    let mut bc_set = ThermalBoundarySet::default();
    if let Some(ref fixed_t) = cfg.fixed_temp_nodes {
        for &(nid, temp) in fixed_t {
            if nid >= n_nodes {
                return Err(invalid_arg(format!(
                    "solve_coupled_thermo_plastic fixed_temp_nodes index {nid} out of bounds (num_nodes={n_nodes})"
                )));
            }
            bc_set.dirichlet.push(ThermalDirichletBc {
                node: NodeId(nid),
                temperature: temp,
            });
        }
    }

    let init_temps = vec![cfg.t_init; n_nodes];
    let solver = FaerLuSolver::new(FaerLuConfig::default())?;
    let res = solve_coupled_thermo_mechanical(
        &working_case,
        &asm,
        &bc_set,
        &init_temps,
        &fixed_dofs,
        &targets,
        CoupledThermoMechConfig {
            dt: cfg.dt,
            num_steps: targets.len(),
            taylor_quinney_fraction: cfg.taylor_quinney,
            t_ref: eff_t_ref,
            ..Default::default()
        },
        &solver,
    )?;

    let max_disp = res
        .final_u
        .iter()
        .map(|x| x.abs())
        .fold(0.0_f64, f64::max);
    let max_temp = res
        .final_temperatures
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let max_kappa = res.steps.last().map(|s| s.max_kappa).unwrap_or(0.0);
    let step_summaries: Vec<CoupledThermoPlasticStepSummary> = res
        .steps
        .iter()
        .map(|s| CoupledThermoPlasticStepSummary {
            step: s.step,
            time: s.time,
            load_factor: s.load_factor,
            max_kappa: s.max_kappa,
            max_temp: s
                .temperatures
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max),
            plastic_heat_power: s.total_plastic_heat_power,
        })
        .collect();

    Ok(CoupledThermoPlasticSummary {
        num_steps: res.steps.len(),
        u: res.final_u,
        temperatures: res.final_temperatures,
        max_disp,
        max_temp,
        delta_temp: max_temp - cfg.t_init,
        max_kappa,
        steps: step_summaries,
    })
}

impl ControlSession {
    /// Runs two-stage Explicit Central-Difference Forming -> Lossless Implicit Plastic Springback
    /// on the session's active `CaseIR`.
    pub fn run_explicit_springback(
        &mut self,
        cfg: &ExplicitSpringbackRequest,
    ) -> KernelResult<ExplicitSpringbackSummary> {
        let case = self.current_case()?;
        run_explicit_springback(case, cfg)
    }

    /// Runs `SOL 400` true nonlinear implicit dynamics (`*DYNAMIC`) on the session's active `CaseIR`.
    pub fn solve_nonlinear_dynamic(
        &mut self,
        cfg: &NonlinearDynamicRequest,
    ) -> KernelResult<NonlinearDynamicSummary> {
        let case = self.current_case()?;
        solve_nonlinear_dynamic(case, cfg)
    }

    /// Runs two-way coupled thermo-mechanical / thermo-plastic analysis on the session's active `CaseIR`.
    pub fn solve_coupled_thermo_plastic(
        &mut self,
        cfg: &CoupledThermoPlasticRequest,
    ) -> KernelResult<CoupledThermoPlasticSummary> {
        let case = self.current_case()?;
        solve_coupled_thermo_plastic(case, cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use continuum::{MaterialId, MaterialSpec};
    use fem_ir::{
        CellType, ConstraintId, DofKind, ElemId, ElementBlock, ExternalIdMap, FrameId, FrameKind,
        IndependentLoadCase, LocalFrame, MeshIR, NodalLoad, PropertyId, PropertySpec, SectionSpec,
        SolutionType, ThermalMaterialSpec, TieConstraintSpec, TieMasterSurface,
    };

    fn make_single_quad4_dynamic_case(with_thermal: bool) -> CaseIR {
        let coords = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let mut blk = ElementBlock::new(CellType::Quad4, PropertyId(1));
        blk.elem_ids = vec![ElemId(0)];
        blk.connectivity = vec![NodeId(0), NodeId(1), NodeId(2), NodeId(3)];
        let mesh = MeshIR {
            coords,
            blocks: vec![blk],
            groups: Vec::new(),
            frames: BTreeMap::new(),
            node_frames: BTreeMap::new(),
            external_ids: ExternalIdMap::default(),
            units_tag: None,
        };
        let mut params = BTreeMap::from([
            ("E".to_string(), 10_000.0),
            ("nu".to_string(), 0.25),
            ("rho".to_string(), 1000.0),
        ]);
        let plugin_id = if with_thermal {
            params.insert("sigma_y".to_string(), 100.0);
            params.insert("H".to_string(), 500.0);
            params.insert("alpha".to_string(), 1.2e-5);
            plugin_materials::J2_PLASTIC_PLUGIN_ID
        } else {
            plugin_materials::ELASTIC_PLUGIN_ID
        };
        let mat = MaterialSpec {
            id: MaterialId(1),
            name: "mat1".to_string(),
            model_plugin_id: plugin_id.to_string(),
            params,
            aliases: vec![],
        };
        let prop = PropertySpec {
            id: PropertyId(1),
            name: "p1".to_string(),
            material_id: MaterialId(1),
            section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
            aliases: vec![],
        };
        let mut cset = ConstraintSet::new(1, "fix_left");
        cset.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
        cset.add_spc(ConstraintId(2), NodeId(0), DofKind::Ty, 0.0);
        cset.add_spc(ConstraintId(3), NodeId(3), DofKind::Tx, 0.0);
        cset.add_spc(ConstraintId(4), NodeId(3), DofKind::Ty, 0.0);
        let lset = LoadSet {
            id: 7,
            name: "pull_right".to_string(),
            nodal_loads: vec![
                NodalLoad {
                    node: NodeId(1),
                    dof: DofKind::Tx,
                    value: 150.0,
                },
                NodalLoad {
                    node: NodeId(2),
                    dof: DofKind::Tx,
                    value: 150.0,
                },
            ],
            tractions: vec![],
            varying_tractions: vec![],
            body_forces: vec![],
            line_loads: vec![],
            mass_gravity_accelerations: vec![],
            rotational_loads: vec![],
        };
        let mut case = CaseIR {
            name: "adv_solver_quad4".to_string(),
            mesh: Arc::new(mesh),
            materials: BTreeMap::from([(MaterialId(1), mat)]),
            properties: BTreeMap::from([(PropertyId(1), prop)]),
            load_sets: BTreeMap::from([(7, lset)]),
            thermal_load_sets: BTreeMap::new(),
            constraint_sets: BTreeMap::from([(1, cset)]),
            analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                id: 1,
                name: "STEP1".to_string(),
                load_set_id: Some(7),
                constraint_set_id: Some(1),
                temp_load_set_id: None,
                temp_init_set_id: None,
                method_id: None,
                statsub_id: None,
                frequency_set_id: None,
                dload_set_id: None,
                sdamping_set_id: None,
                loadset_id: None,
                tstep_set_id: None,
                nlparm_set_id: None,
            }]),
            metadata: BTreeMap::new(),
            auto_spc: None,
            auto_spc_eps: None,
            springs: Vec::new(),
            bushings: Vec::new(),
            point_masses: Vec::new(),
            scalar_masses: Vec::new(),
            scalar_points: Vec::new(),
            wtmass: 1.0,
            sol_type: SolutionType::NonlinearStatic106,
            eigen_methods: BTreeMap::new(),
            coupled_mass: false,
            frequency_tables: BTreeMap::new(),
            table_d1s: BTreeMap::new(),
            darea_loads: Vec::new(),
            rload1s: Vec::new(),
            rload2s: Vec::new(),
            dload_combos: BTreeMap::new(),
            lseqs: Vec::new(),
            tabdmp1s: BTreeMap::new(),
            param_g: 0.0,
            param_w3: 0.0,
            param_w4: 0.0,
            tsteps: BTreeMap::new(),
            tload1s: Vec::new(),
            tload2s: Vec::new(),
            nlparms: BTreeMap::new(),
            nlgeom: false,
            contact_pairs: Vec::new(),
        };
        if with_thermal {
            case.set_thermal_material(&ThermalMaterialSpec {
                id: MaterialId(1),
                conductivity: 50.0,
                specific_heat: 500.0,
                density: 1000.0,
                convection_h: None,
            });
        }
        case
    }

    fn make_two_tied_quad4_dynamic_case() -> CaseIR {
        let coords = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ];
        let mut blk = ElementBlock::new(CellType::Quad4, PropertyId(1));
        blk.elem_ids = vec![ElemId(0), ElemId(1)];
        blk.connectivity = vec![
            NodeId(0),
            NodeId(1),
            NodeId(2),
            NodeId(3),
            NodeId(4),
            NodeId(5),
            NodeId(6),
            NodeId(7),
        ];
        let mesh = MeshIR {
            coords,
            blocks: vec![blk],
            groups: Vec::new(),
            frames: BTreeMap::new(),
            node_frames: BTreeMap::new(),
            external_ids: ExternalIdMap::default(),
            units_tag: None,
        };
        let mat = MaterialSpec {
            id: MaterialId(1),
            name: "steel".to_string(),
            model_plugin_id: plugin_materials::ELASTIC_PLUGIN_ID.to_string(),
            params: BTreeMap::from([
                ("E".to_string(), 10_000.0),
                ("nu".to_string(), 0.25),
                ("rho".to_string(), 1000.0),
            ]),
            aliases: vec![],
        };
        let prop = PropertySpec {
            id: PropertyId(1),
            name: "ps".to_string(),
            material_id: MaterialId(1),
            section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
            aliases: vec![],
        };
        let mut cset = ConstraintSet::new(1, "fix_left");
        cset.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
        cset.add_spc(ConstraintId(2), NodeId(0), DofKind::Ty, 0.0);
        cset.add_spc(ConstraintId(3), NodeId(3), DofKind::Tx, 0.0);
        cset.add_spc(ConstraintId(4), NodeId(3), DofKind::Ty, 0.0);
        let lset = LoadSet {
            id: 1,
            name: "tip".to_string(),
            nodal_loads: vec![
                NodalLoad {
                    node: NodeId(5),
                    dof: DofKind::Tx,
                    value: 50.0,
                },
                NodalLoad {
                    node: NodeId(6),
                    dof: DofKind::Tx,
                    value: 50.0,
                },
            ],
            tractions: vec![],
            varying_tractions: vec![],
            body_forces: vec![],
            line_loads: vec![],
            mass_gravity_accelerations: vec![],
            rotational_loads: vec![],
        };
        let mut case = CaseIR {
            name: "sol400_tie".to_string(),
            mesh: Arc::new(mesh),
            materials: BTreeMap::from([(MaterialId(1), mat)]),
            properties: BTreeMap::from([(PropertyId(1), prop)]),
            load_sets: BTreeMap::from([(1, lset)]),
            thermal_load_sets: BTreeMap::new(),
            constraint_sets: BTreeMap::from([(1, cset)]),
            analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                id: 1,
                name: "STEP1".to_string(),
                load_set_id: Some(1),
                constraint_set_id: Some(1),
                temp_load_set_id: None,
                temp_init_set_id: None,
                method_id: None,
                statsub_id: None,
                frequency_set_id: None,
                dload_set_id: None,
                sdamping_set_id: None,
                loadset_id: None,
                tstep_set_id: None,
                nlparm_set_id: None,
            }]),
            metadata: BTreeMap::new(),
            auto_spc: None,
            auto_spc_eps: None,
            springs: Vec::new(),
            bushings: Vec::new(),
            point_masses: Vec::new(),
            scalar_masses: Vec::new(),
            scalar_points: Vec::new(),
            wtmass: 1.0,
            sol_type: SolutionType::NonlinearStatic106,
            eigen_methods: BTreeMap::new(),
            coupled_mass: false,
            frequency_tables: BTreeMap::new(),
            table_d1s: BTreeMap::new(),
            darea_loads: Vec::new(),
            rload1s: Vec::new(),
            rload2s: Vec::new(),
            dload_combos: BTreeMap::new(),
            lseqs: Vec::new(),
            tabdmp1s: BTreeMap::new(),
            param_g: 0.0,
            param_w3: 0.0,
            param_w4: 0.0,
            tsteps: BTreeMap::new(),
            tload1s: Vec::new(),
            tload2s: Vec::new(),
            nlparms: BTreeMap::new(),
            nlgeom: false,
            contact_pairs: Vec::new(),
        };
        case.set_tie_specs(&[TieConstraintSpec {
            name: "TIE_MID".to_string(),
            slave_nodes: vec![NodeId(4), NodeId(7)],
            slave_faces: Vec::new(),
            master: TieMasterSurface::ElementFaces {
                faces: vec![(ElemId(0), 1)],
            },
            position_tolerance: Some(1e-6),
            coupled_dofs: Vec::new(),
        }]);
        case
    }

    #[test]
    fn advanced_solvers_fail_closed_on_unsupported_constraints_and_frames() {
        // 1. Non-zero SPC rejected by explicit springback and SOL 400
        let mut nonzero_case = make_single_quad4_dynamic_case(false);
        nonzero_case
            .constraint_sets
            .get_mut(&1)
            .unwrap()
            .add_spc(ConstraintId(10), NodeId(1), DofKind::Tx, 0.05);
        let err_exp = run_explicit_springback(&nonzero_case, &ExplicitSpringbackRequest::default())
            .expect_err("explicit springback must reject non-zero SPC");
        assert_eq!(err_exp.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
        let err_400 = solve_nonlinear_dynamic(&nonzero_case, &NonlinearDynamicRequest::default())
            .expect_err("SOL 400 must reject non-zero SPC");
        assert_eq!(err_400.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);

        // 2. *TIE rejected by explicit springback & coupled thermo-plastic (not silently dropped!)
        let mut tie_case = make_two_tied_quad4_dynamic_case();
        tie_case.set_thermal_material(&ThermalMaterialSpec {
            id: MaterialId(1),
            conductivity: 50.0,
            specific_heat: 500.0,
            density: 1000.0,
            convection_h: None,
        });
        let err_exp_tie = run_explicit_springback(&tie_case, &ExplicitSpringbackRequest::default())
            .expect_err("explicit springback must reject *TIE");
        assert_eq!(err_exp_tie.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
        let err_th_tie =
            solve_coupled_thermo_plastic(&tie_case, &CoupledThermoPlasticRequest::default())
                .expect_err("coupled thermo-plastic must reject *TIE");
        assert_eq!(err_th_tie.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);

        // 3. node_frames rejected by explicit springback & coupled thermo-plastic
        let mut frame_case = make_single_quad4_dynamic_case(true);
        let mut mesh = (*frame_case.mesh).clone();
        mesh.frames.insert(
            FrameId(1),
            LocalFrame {
                id: FrameId(1),
                kind: FrameKind::Rectangular,
                origin: [0.0, 0.0, 0.0],
                axes: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            },
        );
        mesh.node_frames.insert(NodeId(1), FrameId(1));
        frame_case.mesh = Arc::new(mesh);
        let err_exp_fr = run_explicit_springback(&frame_case, &ExplicitSpringbackRequest::default())
            .expect_err("explicit springback must reject node_frames");
        assert_eq!(err_exp_fr.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
        let err_th_fr =
            solve_coupled_thermo_plastic(&frame_case, &CoupledThermoPlasticRequest::default())
                .expect_err("coupled thermo-plastic must reject node_frames");
        assert_eq!(err_th_fr.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    }

    #[test]
    fn sol400_enforces_tie_constraint_exactly() {
        let case = make_two_tied_quad4_dynamic_case();
        let res = solve_nonlinear_dynamic(
            &case,
            &NonlinearDynamicRequest {
                dt: 0.01,
                num_steps: 5,
                nlgeom: false,
                ..NonlinearDynamicRequest::default()
            },
        )
        .expect("SOL 400 with *TIE must succeed via EliminationConstraintPass");
        assert_eq!(res.num_steps, 5);
        assert!(res.max_disp > 1e-6, "Expected non-zero dynamic motion");
        // Node 4 is tied to Node 1, Node 7 is tied to Node 2 (2 DOFs per node)
        assert!((res.u[4 * 2] - res.u[1 * 2]).abs() < 1e-12);
        assert!((res.u[4 * 2 + 1] - res.u[1 * 2 + 1]).abs() < 1e-12);
        assert!((res.u[7 * 2] - res.u[2 * 2]).abs() < 1e-12);
        assert!((res.u[7 * 2 + 1] - res.u[2 * 2 + 1]).abs() < 1e-12);
    }

    #[test]
    fn coupled_thermo_plastic_honors_non_id1_load_set_and_nonzero_spc() {
        // Test 1: honors mechanical LoadSet ID 7 (> yield stress -> plasticity + Taylor-Quinney heating)
        let case_load = make_single_quad4_dynamic_case(true);
        let mut session = ControlSession::new(case_load).expect("session");
        let res_load = session
            .solve_coupled_thermo_plastic(&CoupledThermoPlasticRequest {
                dt: 0.1,
                num_steps: 4,
                nlgeom: false,
                ..CoupledThermoPlasticRequest::default()
            })
            .expect("coupled thermo-plastic with load_set_id=7");
        assert!(
            res_load.max_disp > 1e-3,
            "Active subcase load_set_id=7 must deform specimen, got max_disp={}",
            res_load.max_disp
        );
        assert!(
            res_load.max_kappa > 0.0 && res_load.delta_temp > 0.0,
            "Expected plastic yielding & Taylor-Quinney heating: kappa={}, dT={}",
            res_load.max_kappa,
            res_load.delta_temp
        );

        // Test 2: honors non-zero prescribed displacement BC (row.rhs != 0.0)
        let mut case_disp = make_single_quad4_dynamic_case(true);
        case_disp.load_sets.get_mut(&7).unwrap().nodal_loads.clear();
        case_disp
            .constraint_sets
            .get_mut(&1)
            .unwrap()
            .add_spc(ConstraintId(11), NodeId(1), DofKind::Tx, 0.05);
        case_disp
            .constraint_sets
            .get_mut(&1)
            .unwrap()
            .add_spc(ConstraintId(12), NodeId(2), DofKind::Tx, 0.05);
        let res_disp = solve_coupled_thermo_plastic(
            &case_disp,
            &CoupledThermoPlasticRequest {
                dt: 0.1,
                num_steps: 4,
                nlgeom: false,
                ..CoupledThermoPlasticRequest::default()
            },
        )
        .expect("coupled thermo-plastic with non-zero SPC");
        assert!(
            (res_disp.u[1 * 2] - 0.05).abs() < 1e-12,
            "Non-zero prescribed displacement must be enforced: got {}",
            res_disp.u[1 * 2]
        );
        assert!(
            res_disp.max_kappa > 0.0 && res_disp.delta_temp > 0.0,
            "Non-zero prescribed displacement must induce plasticity & heating"
        );
    }
}
