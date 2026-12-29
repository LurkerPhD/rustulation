//! `kits::time::TimeStepper` implementation for explicit MLS-MPM / APIC-MPM, plus microkernel
//! control-plane integration (`MpmStateArtifact`, `MpmDomainAdapter`, `MpmStepChunkOperator` -> `mpm.step_chunk`).

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use continuum::{AnalysisMode, ConstitutiveModel};
use kernel::data_plane::FieldBuffer;
use kernel::domain::{
    DomainAdapter, DomainCatalog, DomainEntityEntry, DomainMutationPreview, GenericMutation,
    MutationDiff, MutationDiffEntry, MutationWarning, StateDiff, WarningSeverity,
};
use kernel::operator::{OperatorContext, OperatorRegistry, WorkflowOperator};
use kernel::state_bag::{StateArtifact, StateBag};
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::time::{
    run_step_chunk, ChunkConfig, ChunkOutcome, StepMetrics, StopCondition, TimeStepper,
};
use plugin_materials::{DruckerPrager, Elastic, J2Plastic, NeoHookean};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::apic::{mpm_step_into, ApicStepScratch, TransferScheme};
use crate::constitutive::{
    evaluate_neo_hookean_batch, FiniteDruckerPragerParams, FINITE_PLASTIC_NUM_STATE_VARS,
};
use crate::grid::{suggest_dt as grid_suggest_dt, BackgroundGrid};
use crate::mpm_error;
use crate::particles::ParticleCloud;

/// Canonical `StateBag` slot storing [`MpmStateArtifact`].
pub const SLOT_MPM_STATE: &str = "mpm.state";

/// Canonical `StateBag` slot storing [`MpmChunkResultArtifact`].
pub const SLOT_MPM_RESULT: &str = "mpm.result";

/// Canonical `OperatorRegistry` identifier for chunked explicit MPM execution.
pub const OP_MPM_STEP_CHUNK: &str = "mpm.step_chunk";

/// Constitutive material enum backed directly by L3 `plugin-materials` models.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MpmMaterial {
    /// Small-strain isotropic linear elasticity (`plugin_materials::Elastic`).
    Elastic(Elastic),
    /// Small-strain Drucker-Prager elastoplasticity (`plugin_materials::DruckerPrager`).
    DruckerPrager(DruckerPrager),
    /// Compressible finite-strain Neo-Hookean hyperelasticity (`plugin_materials::NeoHookean`).
    NeoHookean(NeoHookean),
    /// Finite-strain Drucker-Prager granular plasticity in Hencky principal logarithmic strain
    /// space (Klár et al. 2016 / Anura3D standard) wrapping `plugin_materials::DruckerPrager`.
    FiniteDruckerPrager(FiniteDruckerPragerParams),
    /// Finite-strain multiplicative J2 von Mises elastoplasticity in principal stretch space
    /// (Simo 1992 / Hu et al. 2018) wrapping `plugin_materials::J2Plastic`.
    FiniteJ2Plastic(J2Plastic),
}

impl MpmMaterial {
    /// Convenience constructor for plane-strain finite Drucker-Prager granular plasticity.
    pub fn finite_drucker_prager(dp: DruckerPrager) -> Self {
        Self::FiniteDruckerPrager(FiniteDruckerPragerParams::plane_strain(dp))
    }

    pub fn as_constitutive(&self) -> &dyn ConstitutiveModel {
        match self {
            Self::Elastic(m) => m,
            Self::DruckerPrager(m) => m,
            Self::NeoHookean(m) => m,
            Self::FiniteDruckerPrager(p) => &p.model,
            Self::FiniteJ2Plastic(m) => m,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Elastic(_) => "mat.elastic",
            Self::DruckerPrager(_) => "mat.drucker_prager",
            Self::NeoHookean(_) => "material.neo_hookean",
            Self::FiniteDruckerPrager(_) => "mpm.finite_drucker_prager",
            Self::FiniteJ2Plastic(_) => "mpm.finite_j2_plastic",
        }
    }

    /// Number of per-particle SoA state variables required by this material in `ParticleCloud::mat_state`.
    pub fn num_state_vars(&self) -> usize {
        match self {
            Self::Elastic(_) | Self::NeoHookean(_) => 0,
            Self::DruckerPrager(m) => m.state_layout().num_vars(),
            Self::FiniteDruckerPrager(_) | Self::FiniteJ2Plastic(_) => {
                FINITE_PLASTIC_NUM_STATE_VARS
            }
        }
    }

    pub fn youngs_modulus(&self) -> f64 {
        match self {
            Self::Elastic(m) => m.youngs_modulus(),
            Self::DruckerPrager(m) => m.youngs_modulus(),
            Self::NeoHookean(m) => m.youngs_modulus(),
            Self::FiniteDruckerPrager(p) => p.model.youngs_modulus(),
            Self::FiniteJ2Plastic(m) => m.youngs_modulus(),
        }
    }

    pub fn poissons_ratio(&self) -> f64 {
        match self {
            Self::Elastic(m) => m.poissons_ratio(),
            Self::DruckerPrager(m) => m.poissons_ratio(),
            Self::NeoHookean(m) => m.poissons_ratio(),
            Self::FiniteDruckerPrager(p) => p.model.poissons_ratio(),
            Self::FiniteJ2Plastic(m) => m.poissons_ratio(),
        }
    }

    pub fn shear_modulus(&self) -> f64 {
        match self {
            Self::Elastic(m) => m.shear_modulus(),
            Self::DruckerPrager(m) => m.shear_modulus(),
            Self::NeoHookean(m) => m.shear_modulus(),
            Self::FiniteDruckerPrager(p) => p.model.shear_modulus(),
            Self::FiniteJ2Plastic(m) => m.shear_modulus(),
        }
    }

    pub fn lame_lambda(&self) -> f64 {
        match self {
            Self::Elastic(m) => m.lame_lambda(),
            Self::DruckerPrager(m) => m.lame_lambda(),
            Self::NeoHookean(m) => m.lame_lambda(),
            Self::FiniteDruckerPrager(p) => p.model.lame_lambda(),
            Self::FiniteJ2Plastic(m) => m.lame_lambda(),
        }
    }

    /// Longitudinal P-wave speed `c = sqrt((lambda + 2*mu) / rho)`.
    pub fn p_wave_speed(&self, rho: f64) -> f64 {
        ((self.lame_lambda() + 2.0 * self.shear_modulus()) / rho).sqrt()
    }

    /// Longitudinal acoustic wave speed `c_wave = sqrt(M / rho)` for CFL stability bounds.
    pub fn wave_speed(&self, rho: f64, mode: AnalysisMode) -> f64 {
        let e = self.youngs_modulus();
        let nu = self.poissons_ratio();
        let modulus = match mode {
            AnalysisMode::PlaneStress { .. } => e / (1.0 - nu * nu),
            AnalysisMode::PlaneStrain | AnalysisMode::Solid3D => {
                self.lame_lambda() + 2.0 * self.shear_modulus()
            }
        };
        (modulus / rho).sqrt()
    }
}

/// Explicit MLS-MPM / APIC-MPM time stepper implementing `kits::time::TimeStepper` for zero-FFI
/// multi-thousand-step execution through `kits::time::run_step_chunk`.
#[derive(Debug, Clone)]
pub struct MpmStepper {
    pub grid: BackgroundGrid,
    pub particles: ParticleCloud,
    pub material: MpmMaterial,
    pub rho: f64,
    pub mode: AnalysisMode,
    pub transfer_scheme: TransferScheme,
    pub cfl_limit: f64,
    pub enforce_cfl: bool,
    time: f64,
    step: usize,
    initial_energy: f64,
    last_max_speed: f64,
    scratch: ApicStepScratch,
    trial_grid: Option<BackgroundGrid>,
    trial_particles: ParticleCloud,
}

impl MpmStepper {
    pub fn try_new(
        grid: BackgroundGrid,
        mut particles: ParticleCloud,
        material: MpmMaterial,
        rho: f64,
        mode: AnalysisMode,
    ) -> KernelResult<Self> {
        if !rho.is_finite() || rho <= 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Material density rho must be finite and > 0, got {rho}"),
            ));
        }
        particles.validate()?;
        let num_vars = material.num_state_vars();
        particles.ensure_material_state(num_vars);

        if let MpmMaterial::NeoHookean(nh) = &material {
            evaluate_neo_hookean_batch(nh, mode, &particles.f_def, &mut particles.stress)?;
        }

        let initial_energy = particles.kinetic_energy()
            + particles.elastic_strain_energy_for(&material, mode)
            + particles.gravitational_potential_energy(grid.gravity);
        let last_max_speed = particles.max_speed();

        Ok(Self {
            grid,
            particles,
            material,
            rho,
            mode,
            transfer_scheme: TransferScheme::MlsMpm,
            cfl_limit: 0.9,
            enforce_cfl: true,
            time: 0.0,
            step: 0,
            initial_energy,
            last_max_speed,
            scratch: ApicStepScratch::default(),
            trial_grid: None,
            trial_particles: ParticleCloud::new(),
        })
    }

    pub fn with_transfer_scheme(mut self, scheme: TransferScheme) -> Self {
        self.transfer_scheme = scheme;
        self
    }

    pub fn with_cfl_limit(mut self, cfl_limit: f64) -> Self {
        self.cfl_limit = cfl_limit;
        self
    }

    pub fn with_cfl_check(mut self, enforce: bool) -> Self {
        self.enforce_cfl = enforce;
        self
    }

    /// Critical acoustic + advective CFL time step `dx / (c_wave + v_max)`.
    pub fn critical_dt(&self) -> f64 {
        let c_wave = self.material.wave_speed(self.rho, self.mode);
        let v_max = self.particles.max_speed();
        self.grid.dx / (c_wave + v_max).max(1e-30)
    }

    /// Automatic CFL-stable timestep suggestion `cfl_factor * dx / (sqrt((lambda + 2*mu)/rho) + v_max)`.
    ///
    /// Typical safe explicit MLS-MPM values are `cfl_factor` in `0.2..=0.4`.
    pub fn suggest_dt(&self, cfl_factor: f64) -> KernelResult<f64> {
        let v_max = self.particles.max_speed();
        grid_suggest_dt(
            self.grid.dx,
            self.material.lame_lambda(),
            self.material.shear_modulus(),
            self.rho,
            v_max,
            cfl_factor,
        )
    }

    pub fn kinetic_energy(&self) -> f64 {
        self.particles.kinetic_energy()
    }

    pub fn elastic_strain_energy(&self) -> f64 {
        self.particles
            .elastic_strain_energy_for(&self.material, self.mode)
    }

    pub fn potential_energy(&self) -> f64 {
        self.elastic_strain_energy()
            + self.particles.gravitational_potential_energy(self.grid.gravity)
    }

    pub fn total_energy(&self) -> f64 {
        self.kinetic_energy() + self.potential_energy()
    }

    pub fn plastic_dissipation(&self) -> f64 {
        self.particles.total_plastic_dissipation()
    }

    pub fn initial_energy(&self) -> f64 {
        self.initial_energy
    }
}

impl TimeStepper for MpmStepper {
    fn current_time(&self) -> f64 {
        self.time
    }

    fn step_count(&self) -> usize {
        self.step
    }

    fn advance_one(&mut self, dt: f64) -> KernelResult<StepMetrics> {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("MPM dt must be finite and > 0, got {dt}"),
            ));
        }

        self.particles.validate()?;
        let n_state = self.material.num_state_vars();
        if self.particles.len().checked_mul(n_state) != Some(self.particles.mat_state.len()) {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "MPM material history layout changed",
            ));
        }
        if !self.rho.is_finite()
            || self.rho <= 0.0
            || (self.enforce_cfl && (!self.cfl_limit.is_finite() || self.cfl_limit <= 0.0))
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Invalid density or CFL limit",
            ));
        }
        let time = self.time + dt;
        let step = self
            .step
            .checked_add(1)
            .ok_or_else(|| mpm_error(ErrorCode::NUMERICAL_FAILURE, "MPM step count overflow"))?;
        if !time.is_finite() || time <= self.time {
            return Err(mpm_error(
                ErrorCode::NUMERICAL_FAILURE,
                "MPM time no longer advances",
            ));
        }
        let dt_crit = self.critical_dt();
        let dt_max = self.cfl_limit * dt_crit;
        if self.enforce_cfl && dt > dt_max {
            return Err(mpm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "Explicit MLS-MPM CFL stability violated: dt={dt:.6e} > cfl_limit*dt_crit={dt_max:.6e} (dt_crit={dt_crit:.6e})"
                ),
            )
            .with_context_f64("dt", dt)
            .with_context_f64("dt_crit", dt_crit)
            .with_context_f64("cfl_limit", self.cfl_limit));
        }

        // Write only to the inactive buffers. All early returns leave the
        // accepted state intact, and a retry overwrites every trial field.
        self.grid.prepare_trial(&mut self.trial_grid)?;
        let grid = self.trial_grid.as_mut().expect("prepared trial grid");
        let particles = &mut self.trial_particles;
        let stats = mpm_step_into(
            grid,
            particles,
            Some(&self.particles),
            &self.material,
            self.mode,
            dt,
            self.transfer_scheme,
            &mut self.scratch,
        )?;
        let ke = particles.kinetic_energy();
        let pe = particles.elastic_strain_energy_for(&self.material, self.mode)
            + particles.gravitational_potential_energy(grid.gravity);
        let te = ke + pe;
        if ![ke, pe, te, time, stats.max_particle_speed, stats.max_grid_speed]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(mpm_error(
                ErrorCode::NUMERICAL_FAILURE,
                format!("Non-finite MPM state encountered at step {step}"),
            )
            .with_context_usize("step", step));
        }
        std::mem::swap(&mut self.grid, grid);
        std::mem::swap(&mut self.particles, particles);
        self.time = time;
        self.step = step;
        self.last_max_speed = stats.max_particle_speed;

        Ok(StepMetrics {
            step: self.step,
            time: self.time,
            dt,
            kinetic_energy: Some(ke),
            potential_energy: Some(pe),
            total_energy: Some(te),
            max_value: Some(stats.max_particle_speed),
            residual_norm: Some(stats.max_grid_speed),
        })
    }

    fn check_guard(&self, cond: &StopCondition) -> Option<f64> {
        match cond {
            StopCondition::MaxValueExceeds { field, threshold } => {
                let val = match field.as_str() {
                    "velocity" | "speed" | "v" => self.last_max_speed,
                    "stress" | "von_mises" => self.particles.max_von_mises_stress(),
                    "kappa" | "plastic_strain" => self
                        .particles
                        .plastic_kappa()
                        .map(|k| k.iter().copied().fold(0.0_f64, f64::max))
                        .unwrap_or(0.0),
                    "plastic_dissipation" => self.plastic_dissipation(),
                    "x" => self.particles.x.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    "y" => self.particles.y.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    _ => self.last_max_speed,
                };
                if val > *threshold {
                    Some(val)
                } else {
                    None
                }
            }
            StopCondition::ResidualBelow { threshold } => {
                if self.last_max_speed < *threshold {
                    Some(self.last_max_speed)
                } else {
                    None
                }
            }
            StopCondition::EnergyBlowup { ratio_limit } => {
                let te = self.total_energy().abs();
                let denom = self.initial_energy.abs().max(1e-30);
                let ratio = te / denom;
                if ratio > *ratio_limit {
                    Some(ratio)
                } else {
                    None
                }
            }
            StopCondition::Custom { name, threshold } => {
                let val = match name.as_str() {
                    "time_exceeds" => self.time,
                    "kinetic_energy_exceeds" => self.kinetic_energy(),
                    "max_x_exceeds" => self
                        .particles
                        .x
                        .iter()
                        .copied()
                        .fold(f64::NEG_INFINITY, f64::max),
                    _ => self.last_max_speed,
                };
                if val > *threshold {
                    Some(val)
                } else {
                    None
                }
            }
        }
    }
}

// ============================================================================
// Control-Plane Integration: StateArtifact, MpmDomainAdapter, mpm.step_chunk
// ============================================================================

/// Immutable MPM state snapshot stored in `StateBag` at [`SLOT_MPM_STATE`].
#[derive(Debug, Clone)]
pub struct MpmStateArtifact {
    pub grid: BackgroundGrid,
    pub particles: Arc<ParticleCloud>,
    pub material: MpmMaterial,
    pub rho: f64,
    pub mode: AnalysisMode,
    pub transfer_scheme: TransferScheme,
    pub cfl_limit: f64,
    pub enforce_cfl: bool,
    pub time: f64,
    pub step: usize,
}

impl MpmStateArtifact {
    pub fn from_stepper(stepper: &MpmStepper) -> Self {
        Self {
            grid: stepper.grid.clone(),
            particles: Arc::new(stepper.particles.clone()),
            material: stepper.material,
            rho: stepper.rho,
            mode: stepper.mode,
            transfer_scheme: stepper.transfer_scheme,
            cfl_limit: stepper.cfl_limit,
            enforce_cfl: stepper.enforce_cfl,
            time: stepper.time,
            step: stepper.step,
        }
    }

    pub fn to_stepper(&self) -> KernelResult<MpmStepper> {
        let mut s = MpmStepper::try_new(
            self.grid.clone(),
            (*self.particles).clone(),
            self.material,
            self.rho,
            self.mode,
        )?;
        s.transfer_scheme = self.transfer_scheme;
        s.cfl_limit = self.cfl_limit;
        s.enforce_cfl = self.enforce_cfl;
        s.time = self.time;
        s.step = self.step;
        Ok(s)
    }

    pub fn into_state_bag(self) -> StateBag {
        let mut bag = StateBag::new();
        bag.insert(SLOT_MPM_STATE, Arc::new(self));
        bag
    }
}

impl StateArtifact for MpmStateArtifact {
    fn type_tag(&self) -> &'static str {
        "mpm.state"
    }

    fn memory_bytes(&self) -> usize {
        self.grid.estimated_bytes() + self.particles.memory_bytes()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Chunk execution result artifact stored in `StateBag` at [`SLOT_MPM_RESULT`].
#[derive(Debug, Clone)]
pub struct MpmChunkResultArtifact {
    pub outcome: ChunkOutcome,
    pub fields: BTreeMap<String, FieldBuffer>,
}

impl StateArtifact for MpmChunkResultArtifact {
    fn type_tag(&self) -> &'static str {
        "mpm.chunk_result"
    }

    fn memory_bytes(&self) -> usize {
        let field_bytes: usize = self
            .fields
            .values()
            .map(|b| b.len() * std::mem::size_of::<f64>())
            .sum();
        std::mem::size_of::<Self>() + field_bytes
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Domain-agnostic L1 `kernel::domain::DomainAdapter` implementation for explicit MLS-MPM (`domain_id = "mpm"`).
///
/// Supports transactional mutations over `StateBag`:
/// - `"set_gravity"`: `{ "gravity": [gx, gy] }`
/// - `"update_material_param"`: `{ "param": "E"|"nu"|"cohesion"|"phi_deg"|"psi_deg"|"sigma_y"|"hardening", "value": f64 }`
/// - `"set_cfl_limit"`: `{ "cfl_limit": f64 }`
#[derive(Debug, Clone, Default)]
pub struct MpmDomainAdapter;

impl MpmDomainAdapter {
    pub fn new() -> Self {
        Self
    }

    fn require_state<'a>(state: &'a StateBag) -> KernelResult<&'a MpmStateArtifact> {
        state.get::<MpmStateArtifact>(SLOT_MPM_STATE).ok_or_else(|| {
            mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("StateBag does not contain MPM state at slot '{SLOT_MPM_STATE}'"),
            )
        })
    }

    fn mutate_dp_inner(m: DruckerPrager, param: &str, value: f64) -> KernelResult<(DruckerPrager, f64)> {
        let mut e = m.youngs_modulus();
        let mut nu = m.poissons_ratio();
        let mut c = m.cohesion();
        let mut phi = m.phi_deg();
        let mut psi = m.psi_deg();
        let mut h = m.hardening();
        let before = match param {
            "E" | "youngs_modulus" => {
                let b = e;
                e = value;
                b
            }
            "nu" | "poissons_ratio" => {
                let b = nu;
                nu = value;
                b
            }
            "c" | "cohesion" => {
                let b = c;
                c = value;
                b
            }
            "phi_deg" | "phi" => {
                let b = phi;
                phi = value;
                b
            }
            "psi_deg" | "psi" => {
                let b = psi;
                psi = value;
                b
            }
            "H" | "hardening" => {
                let b = h;
                h = value;
                b
            }
            other => {
                return Err(mpm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Unknown DruckerPrager parameter '{other}'"),
                ))
            }
        };
        let updated = DruckerPrager::try_new(e, nu, c, phi, psi, h)?;
        Ok((updated, before))
    }

    fn mutate_material(
        material: MpmMaterial,
        param: &str,
        value: f64,
    ) -> KernelResult<(MpmMaterial, f64)> {
        match material {
            MpmMaterial::Elastic(m) => {
                let (before, e, nu) = match param {
                    "E" | "youngs_modulus" => (m.youngs_modulus(), value, m.poissons_ratio()),
                    "nu" | "poissons_ratio" => (m.poissons_ratio(), m.youngs_modulus(), value),
                    other => {
                        return Err(mpm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            format!("Unknown Elastic parameter '{other}'"),
                        ))
                    }
                };
                let updated = Elastic::try_new(e, nu)?;
                Ok((MpmMaterial::Elastic(updated), before))
            }
            MpmMaterial::DruckerPrager(m) => {
                let (updated, before) = Self::mutate_dp_inner(m, param, value)?;
                Ok((MpmMaterial::DruckerPrager(updated), before))
            }
            MpmMaterial::NeoHookean(m) => {
                let (before, updated) = match param {
                    "E" | "youngs_modulus" => (
                        m.youngs_modulus(),
                        NeoHookean::from_young_poisson(value, m.poissons_ratio())?,
                    ),
                    "nu" | "poissons_ratio" => (
                        m.poissons_ratio(),
                        NeoHookean::from_young_poisson(m.youngs_modulus(), value)?,
                    ),
                    "mu" | "shear_modulus" => {
                        (m.shear_modulus(), NeoHookean::try_new(value, m.lame_lambda())?)
                    }
                    "lambda" => (m.lame_lambda(), NeoHookean::try_new(m.shear_modulus(), value)?),
                    other => {
                        return Err(mpm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            format!("Unknown NeoHookean parameter '{other}'"),
                        ))
                    }
                };
                Ok((MpmMaterial::NeoHookean(updated), before))
            }
            MpmMaterial::FiniteDruckerPrager(mut p) => {
                if param == "tension_cutoff" {
                    let before = p.tension_cutoff.unwrap_or(f64::INFINITY);
                    p = p.with_tension_cutoff(value)?;
                    return Ok((MpmMaterial::FiniteDruckerPrager(p), before));
                }
                let (updated, before) = Self::mutate_dp_inner(p.model, param, value)?;
                p.model = updated;
                Ok((MpmMaterial::FiniteDruckerPrager(p), before))
            }
            MpmMaterial::FiniteJ2Plastic(m) => {
                let mut e = m.youngs_modulus();
                let mut nu = m.poissons_ratio();
                let mut sy = m.yield_stress();
                let mut h = m.hardening_modulus();
                let before = match param {
                    "E" | "youngs_modulus" => {
                        let b = e;
                        e = value;
                        b
                    }
                    "nu" | "poissons_ratio" => {
                        let b = nu;
                        nu = value;
                        b
                    }
                    "sigma_y" | "yield_stress" => {
                        let b = sy;
                        sy = value;
                        b
                    }
                    "H" | "hardening" => {
                        let b = h;
                        h = value;
                        b
                    }
                    other => {
                        return Err(mpm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            format!("Unknown FiniteJ2Plastic parameter '{other}'"),
                        ))
                    }
                };
                let updated = J2Plastic::try_new(e, nu, sy, h)?;
                Ok((MpmMaterial::FiniteJ2Plastic(updated), before))
            }
        }
    }
}

impl DomainAdapter for MpmDomainAdapter {
    fn domain_id(&self) -> &str {
        "mpm"
    }

    fn catalog(&self, state: &StateBag) -> KernelResult<DomainCatalog> {
        let art = Self::require_state(state)?;
        let entities = vec![
            DomainEntityEntry {
                kind: "background_grid".to_string(),
                id: "grid".to_string(),
                name: "background_grid".to_string(),
                metadata: json!({
                    "nx": art.grid.nx,
                    "ny": art.grid.ny,
                    "dx": art.grid.dx,
                    "gravity": art.grid.gravity,
                    "num_obstacles": art.grid.obstacles.len(),
                }),
            },
            DomainEntityEntry {
                kind: "particle_cloud".to_string(),
                id: "particles".to_string(),
                name: "particles".to_string(),
                metadata: json!({
                    "num_particles": art.particles.len(),
                    "kinetic_energy": art.particles.kinetic_energy(),
                    "center_of_mass": art.particles.center_of_mass(),
                }),
            },
            DomainEntityEntry {
                kind: "material".to_string(),
                id: art.material.name().to_string(),
                name: art.material.name().to_string(),
                metadata: serde_json::to_value(art.material).unwrap_or(Value::Null),
            },
        ];
        Ok(DomainCatalog {
            domain_id: "mpm".to_string(),
            summary: json!({
                "num_particles": art.particles.len(),
                "grid_nodes": art.grid.num_nodes(),
                "step": art.step,
                "time": art.time,
                "gravity": art.grid.gravity,
                "material": art.material.name(),
                "transfer_scheme": art.transfer_scheme,
            }),
            entities,
        })
    }

    fn preview_mutation(
        &self,
        state: &StateBag,
        mutation: &GenericMutation,
    ) -> KernelResult<DomainMutationPreview> {
        let art = Self::require_state(state)?;
        match mutation.op.as_str() {
            "set_gravity" => {
                let g: [f64; 2] = serde_json::from_value(
                    mutation
                        .params
                        .get("gravity")
                        .cloned()
                        .unwrap_or(Value::Null),
                )
                .map_err(|e| {
                    mpm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Invalid gravity parameter: {e}"),
                    )
                })?;
                let valid = g.iter().all(|v| v.is_finite());
                let mut warnings = Vec::new();
                if !valid {
                    warnings.push(MutationWarning {
                        code: "NON_FINITE_GRAVITY".to_string(),
                        severity: WarningSeverity::Error,
                        message: "Gravity vector must be finite".to_string(),
                    });
                }
                Ok(DomainMutationPreview {
                    domain_id: "mpm".to_string(),
                    op: mutation.op.clone(),
                    valid,
                    diffs: vec![MutationDiffEntry {
                        field: "grid.gravity".to_string(),
                        before: json!(art.grid.gravity),
                        after: json!(g),
                    }],
                    invalidates_topology: false,
                    invalidates_pattern: false,
                    warnings,
                    details: json!({ "num_particles": art.particles.len() }),
                })
            }
            "update_material_param" => {
                let param = mutation
                    .params
                    .get("param")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        mpm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            "Missing string field 'param' for update_material_param",
                        )
                    })?;
                let value = mutation
                    .params
                    .get("value")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| {
                        mpm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            "Missing numeric field 'value' for update_material_param",
                        )
                    })?;
                let (_new_mat, before) = Self::mutate_material(art.material, param, value)?;
                Ok(DomainMutationPreview {
                    domain_id: "mpm".to_string(),
                    op: mutation.op.clone(),
                    valid: true,
                    diffs: vec![MutationDiffEntry {
                        field: format!("material.{param}"),
                        before: json!(before),
                        after: json!(value),
                    }],
                    invalidates_topology: false,
                    invalidates_pattern: false,
                    warnings: Vec::new(),
                    details: json!({ "material": art.material.name() }),
                })
            }
            "set_cfl_limit" => {
                let cfl = mutation
                    .params
                    .get("cfl_limit")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| {
                        mpm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            "Missing numeric field 'cfl_limit'",
                        )
                    })?;
                let valid = cfl.is_finite() && cfl > 0.0 && cfl <= 1.0;
                Ok(DomainMutationPreview {
                    domain_id: "mpm".to_string(),
                    op: mutation.op.clone(),
                    valid,
                    diffs: vec![MutationDiffEntry {
                        field: "stepper.cfl_limit".to_string(),
                        before: json!(art.cfl_limit),
                        after: json!(cfl),
                    }],
                    invalidates_topology: false,
                    invalidates_pattern: false,
                    warnings: Vec::new(),
                    details: Value::Null,
                })
            }
            other => Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Unsupported MPM mutation op '{other}'"),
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
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("MPM mutation '{}' failed validation", mutation.op),
            ));
        }

        let art = Self::require_state(state)?;
        let mut next = art.clone();
        match mutation.op.as_str() {
            "set_gravity" => {
                let g: [f64; 2] = serde_json::from_value(mutation.params["gravity"].clone())
                    .map_err(|e| {
                        mpm_error(
                            ErrorCode::INVALID_ARGUMENT,
                            format!("Invalid gravity parameter: {e}"),
                        )
                    })?;
                next.grid.gravity = g;
            }
            "update_material_param" => {
                let param = mutation.params["param"].as_str().unwrap_or_default();
                let value = mutation.params["value"].as_f64().unwrap_or(f64::NAN);
                let (new_mat, _) = Self::mutate_material(art.material, param, value)?;
                next.material = new_mat;
            }
            "set_cfl_limit" => {
                next.cfl_limit = mutation.params["cfl_limit"].as_f64().unwrap_or(0.9);
            }
            _ => unreachable!("validated in preview_mutation"),
        }

        let mut new_bag = state.clone();
        new_bag.insert(SLOT_MPM_STATE, Arc::new(next));

        let diff = MutationDiff {
            domain_id: "mpm".to_string(),
            op: mutation.op.clone(),
            entries: preview.diffs,
            invalidates_pattern: false,
            summary: format!("Applied MPM mutation '{}'", mutation.op),
        };
        Ok((new_bag, diff))
    }

    fn diff_states(&self, state_a: &StateBag, state_b: &StateBag) -> KernelResult<StateDiff> {
        let a = Self::require_state(state_a)?;
        let b = Self::require_state(state_b)?;
        let mut entries = Vec::new();
        let mut metrics = BTreeMap::new();

        if a.grid.gravity != b.grid.gravity {
            entries.push(MutationDiffEntry {
                field: "grid.gravity".to_string(),
                before: json!(a.grid.gravity),
                after: json!(b.grid.gravity),
            });
            metrics.insert(
                "delta.gravity_x".to_string(),
                b.grid.gravity[0] - a.grid.gravity[0],
            );
            metrics.insert(
                "delta.gravity_y".to_string(),
                b.grid.gravity[1] - a.grid.gravity[1],
            );
        }
        if a.material != b.material {
            entries.push(MutationDiffEntry {
                field: "material".to_string(),
                before: serde_json::to_value(a.material).unwrap_or(Value::Null),
                after: serde_json::to_value(b.material).unwrap_or(Value::Null),
            });
        }
        if a.step != b.step {
            entries.push(MutationDiffEntry {
                field: "step".to_string(),
                before: json!(a.step),
                after: json!(b.step),
            });
            metrics.insert("delta.steps".to_string(), (b.step as f64) - (a.step as f64));
        }

        let mut changed_slots = Vec::new();
        if !entries.is_empty() || !Arc::ptr_eq(&a.particles, &b.particles) {
            changed_slots.push(SLOT_MPM_STATE.to_string());
        }

        Ok(StateDiff {
            domain_id: "mpm".to_string(),
            changed_slots,
            entries,
            metrics,
        })
    }
}

/// Pure-Rust `WorkflowOperator` executing `mpm.step_chunk` through `PortableExecutor`
/// via `kits::time::run_step_chunk` with ZERO FEM `ControlSession` dependency.
pub struct MpmStepChunkOperator {
    initial_state: Option<Arc<MpmStateArtifact>>,
}

impl Default for MpmStepChunkOperator {
    fn default() -> Self {
        Self::new()
    }
}

impl MpmStepChunkOperator {
    pub fn new() -> Self {
        Self {
            initial_state: None,
        }
    }

    /// Binds an initial [`MpmStateArtifact`] fallback used when `ctx.state_bag` does not
    /// already contain a state at [`SLOT_MPM_STATE`] (for standalone `PortableExecutor::execute`).
    pub fn with_initial_state(state: Arc<MpmStateArtifact>) -> Self {
        Self {
            initial_state: Some(state),
        }
    }
}

impl WorkflowOperator for MpmStepChunkOperator {
    fn op_id(&self) -> &str {
        OP_MPM_STEP_CHUNK
    }

    fn version(&self) -> &str {
        crate::crate_version()
    }

    fn requires_session(&self) -> bool {
        false
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;

        let state_slot = ctx
            .inputs
            .get("state")
            .map(String::as_str)
            .unwrap_or(SLOT_MPM_STATE);
        let result_slot = ctx
            .outputs
            .get("result")
            .map(String::as_str)
            .unwrap_or(SLOT_MPM_RESULT);

        let art = ctx
            .state_bag
            .get::<MpmStateArtifact>(state_slot)
            .cloned()
            .or_else(|| self.initial_state.as_deref().cloned())
            .ok_or_else(|| {
                mpm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Operator '{OP_MPM_STEP_CHUNK}' missing MPM state at slot '{state_slot}'"
                    ),
                )
            })?;

        let max_steps = ctx
            .params
            .get("max_steps")
            .and_then(Value::as_u64)
            .ok_or_else(|| {
                mpm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "mpm.step_chunk requires integer param 'max_steps'",
                )
            })? as usize;
        let dt = ctx
            .params
            .get("dt")
            .and_then(Value::as_f64)
            .ok_or_else(|| {
                mpm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "mpm.step_chunk requires numeric param 'dt'",
                )
            })?;
        let until_time = ctx.params.get("until_time").and_then(Value::as_f64);
        let max_wall_ms = ctx.params.get("max_wall_ms").and_then(Value::as_u64);
        let guards: Vec<StopCondition> = match ctx.params.get("guards") {
            Some(v) if !v.is_null() => serde_json::from_value(v.clone()).map_err(|e| {
                mpm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Invalid mpm.step_chunk 'guards' array: {e}"),
                )
            })?,
            _ => Vec::new(),
        };

        let cfg = ChunkConfig {
            max_steps,
            until_time,
            dt,
            max_wall_ms,
        };

        let mut stepper = art.to_stepper()?;
        let outcome = run_step_chunk(&mut stepper, &cfg, &guards, Some(ctx.cancel))?;
        let fields = stepper.particles.to_field_buffers()?;
        let next_art = MpmStateArtifact::from_stepper(&stepper);

        let summary = json!({
            "steps_executed": outcome.steps_executed,
            "start_time": outcome.start_time,
            "end_time": outcome.end_time,
            "stop_reason": outcome.stop_reason,
            "kinetic_energy": stepper.kinetic_energy(),
            "potential_energy": stepper.potential_energy(),
            "total_energy": stepper.total_energy(),
            "plastic_dissipation": stepper.plastic_dissipation(),
            "max_speed": stepper.particles.max_speed(),
            "center_of_mass": stepper.particles.center_of_mass(),
            "num_particles": stepper.particles.len(),
            "field_names": fields.keys().cloned().collect::<Vec<_>>(),
        });

        ctx.state_bag
            .insert(state_slot.to_string(), Arc::new(next_art));
        ctx.state_bag.insert(
            result_slot.to_string(),
            Arc::new(MpmChunkResultArtifact { outcome, fields }),
        );

        Ok(summary)
    }
}

/// Registers built-in MPM workflow operators (`mpm.step_chunk`) into an `OperatorRegistry`.
pub fn register_mpm_operators(registry: &mut OperatorRegistry) -> KernelResult<()> {
    registry.register(Arc::new(MpmStepChunkOperator::new()))
}
