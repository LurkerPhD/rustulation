//! Structure-of-Arrays (SoA) Lagrangian particle cloud implementing `StateArtifact`
//! and exporting zero-copy `LocationTag("Particle")` `FieldBuffer`s.

use std::any::Any;
use std::collections::BTreeMap;

use continuum::{AnalysisMode, EngineeringStrain, Stress};
use kernel::data_plane::{FieldBuffer, LocationTag};
use kernel::state_bag::StateArtifact;
use kernel::telemetry::{ErrorCode, KernelResult};
use plugin_materials::DRUCKER_PRAGER_NUM_STATE_VARS;
use serde::{Deserialize, Serialize};

use crate::constitutive::{
    hencky_total_strain_energy, neo_hookean_total_strain_energy, FINITE_PLASTIC_NUM_STATE_VARS,
};
use crate::mpm_error;
use crate::stepper::MpmMaterial;

/// SoA Lagrangian material point cloud for 2D MLS-MPM / APIC-MPM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParticleCloud {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub mass: Vec<f64>,
    pub vol0: Vec<f64>,
    pub stress: Vec<Stress>,
    pub strain: Vec<EngineeringStrain>,
    /// 2x2 elastic deformation gradient `F^e` per particle in row-major order `[F00, F01, F10, F11]`.
    pub f_def: Vec<[f64; 4]>,
    /// 2x2 APIC / MLS-MPM affine velocity matrix `C` per particle in row-major order `[C00, C01, C10, C11]`.
    pub c_apic: Vec<[f64; 4]>,
    /// SoA constitutive history buffer (`num_state_vars * num_particles`), empty for stateless models.
    pub mat_state: Vec<f64>,
}

impl Default for ParticleCloud {
    fn default() -> Self {
        Self::new()
    }
}

impl ParticleCloud {
    pub fn new() -> Self {
        Self {
            x: Vec::new(),
            y: Vec::new(),
            vx: Vec::new(),
            vy: Vec::new(),
            mass: Vec::new(),
            vol0: Vec::new(),
            stress: Vec::new(),
            strain: Vec::new(),
            f_def: Vec::new(),
            c_apic: Vec::new(),
            mat_state: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.x.len()
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Appends a single particle with identity deformation gradient and zero stress/strain/APIC matrix.
    pub fn push(&mut self, x: f64, y: f64, vx: f64, vy: f64, mass: f64, vol0: f64) {
        self.x.push(x);
        self.y.push(y);
        self.vx.push(vx);
        self.vy.push(vy);
        self.mass.push(mass);
        self.vol0.push(vol0);
        self.stress.push(Stress::ZERO);
        self.strain.push(EngineeringStrain::ZERO);
        self.f_def.push([1.0, 0.0, 0.0, 1.0]);
        self.c_apic.push([0.0; 4]);
    }

    /// Populates a uniform axis-aligned rectangle `[x0, x1] × [y0, y1]` with `ppc_per_dim × ppc_per_dim`
    /// particles per grid cell of spacing `dx` and material density `rho`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rectangle(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        dx: f64,
        ppc_per_dim: usize,
        rho: f64,
        initial_vel: [f64; 2],
    ) -> KernelResult<usize> {
        if x1 <= x0 || y1 <= y0 || dx <= 0.0 || ppc_per_dim == 0 || rho <= 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Invalid rectangle particle generation parameters",
            ));
        }
        let step = dx / (ppc_per_dim as f64);
        let nx_p = ((x1 - x0) / step).round().max(1.0) as usize;
        let ny_p = ((y1 - y0) / step).round().max(1.0) as usize;
        let sx = (x1 - x0) / (nx_p as f64);
        let sy = (y1 - y0) / (ny_p as f64);
        let vol0 = sx * sy;
        let mass = rho * vol0;
        let start = self.len();

        for iy in 0..ny_p {
            let py = y0 + (iy as f64 + 0.5) * sy;
            for ix in 0..nx_p {
                let px = x0 + (ix as f64 + 0.5) * sx;
                self.push(px, py, initial_vel[0], initial_vel[1], mass, vol0);
            }
        }
        Ok(self.len() - start)
    }

    /// Populates a circular disk centered at `(cx, cy)` with radius `radius` using a regular
    /// sub-cell lattice of spacing `dx / ppc_per_dim` and density `rho`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_disk(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        dx: f64,
        ppc_per_dim: usize,
        rho: f64,
        initial_vel: [f64; 2],
    ) -> KernelResult<usize> {
        if radius <= 0.0 || dx <= 0.0 || ppc_per_dim == 0 || rho <= 0.0 {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Invalid disk particle generation parameters",
            ));
        }
        let step = dx / (ppc_per_dim as f64);
        let half_count = (radius / step).ceil() as isize;
        let vol0 = step * step;
        let mass = rho * vol0;
        let r2 = radius * radius;
        let start = self.len();

        for iy in -half_count..half_count {
            let dy_off = (iy as f64 + 0.5) * step;
            for ix in -half_count..half_count {
                let dx_off = (ix as f64 + 0.5) * step;
                if dx_off * dx_off + dy_off * dy_off <= r2 {
                    self.push(
                        cx + dx_off,
                        cy + dy_off,
                        initial_vel[0],
                        initial_vel[1],
                        mass,
                        vol0,
                    );
                }
            }
        }
        if self.len() == start {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Disk radius too small to contain any particles at given resolution",
            ));
        }
        Ok(self.len() - start)
    }

    /// Ensures `mat_state` has length `num_state_vars * self.len()`, zero-initializing if empty or resized.
    pub fn ensure_material_state(&mut self, num_state_vars: usize) {
        let target = num_state_vars * self.len();
        if self.mat_state.len() != target {
            self.mat_state.clear();
            self.mat_state.resize(target, 0.0);
        }
    }

    /// Validates internal SoA array length consistency and finiteness.
    pub fn validate(&self) -> KernelResult<()> {
        let n = self.len();
        if self.y.len() != n
            || self.vx.len() != n
            || self.vy.len() != n
            || self.mass.len() != n
            || self.vol0.len() != n
            || self.stress.len() != n
            || self.strain.len() != n
            || self.f_def.len() != n
            || self.c_apic.len() != n
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "ParticleCloud SoA vector lengths are inconsistent",
            ));
        }
        for i in 0..n {
            if !self.x[i].is_finite()
                || !self.y[i].is_finite()
                || !self.vx[i].is_finite()
                || !self.vy[i].is_finite()
                || !self.mass[i].is_finite()
                || self.mass[i] <= 0.0
                || !self.vol0[i].is_finite()
                || self.vol0[i] <= 0.0
            {
                return Err(mpm_error(
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("Invalid or non-finite particle state at index {i}"),
                ));
            }
        }
        Ok(())
    }

    /// Total particle mass `sum_p m_p`.
    pub fn total_mass(&self) -> f64 {
        self.mass.iter().sum()
    }

    /// Axis-aligned bounding box `[x_min, x_max, y_min, y_max]`, or `None` if empty.
    pub fn bounding_box(&self) -> Option<[f64; 4]> {
        if self.is_empty() {
            return None;
        }
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        for i in 0..self.len() {
            xmin = xmin.min(self.x[i]);
            xmax = xmax.max(self.x[i]);
            ymin = ymin.min(self.y[i]);
            ymax = ymax.max(self.y[i]);
        }
        Some([xmin, xmax, ymin, ymax])
    }

    /// Total translational kinetic energy `0.5 * sum_p m_p * ||v_p||^2`.
    pub fn kinetic_energy(&self) -> f64 {
        let mut ke = 0.0;
        for i in 0..self.len() {
            ke += 0.5 * self.mass[i] * (self.vx[i] * self.vx[i] + self.vy[i] * self.vy[i]);
        }
        ke
    }

    /// Total small-strain elastic strain energy `0.5 * sum_p V_p0 * (sigma_p : eps_e_p)`.
    ///
    /// For exact finite-strain hyperelastic / Hencky elastoplastic energy, use
    /// [`ParticleCloud::elastic_strain_energy_for`].
    pub fn elastic_strain_energy(&self) -> f64 {
        let n = self.len();
        let has_dp_state = n > 0 && self.mat_state.len() == DRUCKER_PRAGER_NUM_STATE_VARS * n;
        let mut se = 0.0;
        for i in 0..n {
            let s = self.stress[i].0;
            let e = self.strain[i].0;
            let dot = if has_dp_state {
                let mut acc = 0.0;
                for k in 0..6 {
                    let ep = self.mat_state[(12 + k) * n + i];
                    acc += s[k] * (e[k] - ep);
                }
                acc
            } else {
                let mut acc = 0.0;
                for k in 0..6 {
                    acc += s[k] * e[k];
                }
                acc
            };
            se += 0.5 * self.vol0[i] * dot;
        }
        se
    }

    /// Exact elastic strain energy matching the active constitutive model:
    /// - `NeoHookean`: exact compressible Neo-Hookean $\sum_p V_{p0} \Psi(\mathbf{F}_p)$
    /// - `FiniteDruckerPrager` / `FiniteJ2Plastic`: exact Hencky $\sum_p V_{p0} (\mu \|\boldsymbol{\varepsilon}^e\|^2 + \frac{\lambda}{2}(\operatorname{tr}\boldsymbol{\varepsilon}^e)^2)$
    /// - `Elastic` / `DruckerPrager`: linear $\frac{1}{2} \sum_p V_{p0} (\boldsymbol{\sigma}_p : \boldsymbol{\varepsilon}^e_p)$.
    pub fn elastic_strain_energy_for(&self, material: &MpmMaterial, mode: AnalysisMode) -> f64 {
        match material {
            MpmMaterial::Elastic(_) | MpmMaterial::DruckerPrager(_) => self.elastic_strain_energy(),
            MpmMaterial::NeoHookean(nh) => {
                neo_hookean_total_strain_energy(nh, mode, &self.f_def, &self.vol0)
            }
            MpmMaterial::FiniteDruckerPrager(p) => hencky_total_strain_energy(
                p.model.shear_modulus(),
                p.model.lame_lambda(),
                &self.f_def,
                &self.vol0,
                &self.mat_state,
            ),
            MpmMaterial::FiniteJ2Plastic(j2) => hencky_total_strain_energy(
                j2.shear_modulus(),
                j2.lame_lambda(),
                &self.f_def,
                &self.vol0,
                &self.mat_state,
            ),
        }
    }

    /// Gravitational potential energy `sum_p -m_p * (g · x_p)`.
    pub fn gravitational_potential_energy(&self, gravity: [f64; 2]) -> f64 {
        let mut pe = 0.0;
        for i in 0..self.len() {
            pe -= self.mass[i] * (gravity[0] * self.x[i] + gravity[1] * self.y[i]);
        }
        pe
    }

    /// Total linear momentum `(sum m_p vx_p, sum m_p vy_p)`.
    pub fn linear_momentum(&self) -> [f64; 2] {
        let mut px = 0.0;
        let mut py = 0.0;
        for i in 0..self.len() {
            px += self.mass[i] * self.vx[i];
            py += self.mass[i] * self.vy[i];
        }
        [px, py]
    }

    /// Center of mass `(x_cm, y_cm)`.
    pub fn center_of_mass(&self) -> [f64; 2] {
        let mut m_tot = 0.0;
        let mut sx = 0.0;
        let mut sy = 0.0;
        for i in 0..self.len() {
            m_tot += self.mass[i];
            sx += self.mass[i] * self.x[i];
            sy += self.mass[i] * self.y[i];
        }
        if m_tot > 0.0 {
            [sx / m_tot, sy / m_tot]
        } else {
            [0.0, 0.0]
        }
    }

    /// Maximum particle speed `max_p ||v_p||`.
    pub fn max_speed(&self) -> f64 {
        let mut vmax = 0.0_f64;
        for i in 0..self.len() {
            let v = (self.vx[i] * self.vx[i] + self.vy[i] * self.vy[i]).sqrt();
            if v > vmax {
                vmax = v;
            }
        }
        vmax
    }

    /// Maximum Von Mises equivalent stress `max_p q(sigma_p)`.
    pub fn max_von_mises_stress(&self) -> f64 {
        self.stress.iter().map(Stress::q).fold(0.0_f64, f64::max)
    }

    /// Returns the equivalent plastic strain slice `kappa` when small-strain 19-var Drucker-Prager state is active.
    pub fn drucker_prager_kappa(&self) -> Option<&[f64]> {
        let n = self.len();
        if n > 0 && self.mat_state.len() == DRUCKER_PRAGER_NUM_STATE_VARS * n {
            Some(&self.mat_state[18 * n..19 * n])
        } else {
            None
        }
    }

    /// Returns the equivalent plastic strain slice `kappa` for either small-strain 19-var
    /// `DruckerPrager` or finite-strain 4-var `FiniteDruckerPrager` / `FiniteJ2Plastic`.
    pub fn plastic_kappa(&self) -> Option<&[f64]> {
        let n = self.len();
        if n == 0 {
            return None;
        }
        if self.mat_state.len() == DRUCKER_PRAGER_NUM_STATE_VARS * n {
            Some(&self.mat_state[18 * n..19 * n])
        } else if self.mat_state.len() == FINITE_PLASTIC_NUM_STATE_VARS * n {
            Some(&self.mat_state[n..2 * n])
        } else {
            None
        }
    }

    /// Returns cumulative plastic dissipation density per particle when finite-strain plasticity is active.
    pub fn plastic_dissipation_density(&self) -> Option<&[f64]> {
        let n = self.len();
        if n > 0 && self.mat_state.len() == FINITE_PLASTIC_NUM_STATE_VARS * n {
            Some(&self.mat_state[2 * n..3 * n])
        } else {
            None
        }
    }

    /// Total integrated plastic dissipation `sum_p V_p0 * D_p` for finite-strain plasticity models.
    pub fn total_plastic_dissipation(&self) -> f64 {
        let Some(diss) = self.plastic_dissipation_density() else {
            return 0.0;
        };
        let mut total = 0.0;
        for i in 0..self.len() {
            total += self.vol0[i] * diss[i];
        }
        total
    }

    /// Exports particle fields as self-describing `LocationTag("Particle")` `FieldBuffer`s.
    pub fn to_field_buffers(&self) -> KernelResult<BTreeMap<String, FieldBuffer>> {
        let n = self.len();
        let loc = LocationTag::new("Particle");
        let mut out = BTreeMap::new();

        let mut pos = Vec::with_capacity(2 * n);
        let mut vel = Vec::with_capacity(2 * n);
        let mut stress_flat = Vec::with_capacity(6 * n);
        let mut strain_flat = Vec::with_capacity(6 * n);
        let mut vol_curr = Vec::with_capacity(n);

        for i in 0..n {
            pos.push(self.x[i]);
            pos.push(self.y[i]);
            vel.push(self.vx[i]);
            vel.push(self.vy[i]);
            stress_flat.extend_from_slice(&self.stress[i].0);
            strain_flat.extend_from_slice(&self.strain[i].0);
            let f = self.f_def[i];
            let j = (f[0] * f[3] - f[1] * f[2]).clamp(0.1, 10.0);
            vol_curr.push(self.vol0[i] * j);
        }

        out.insert(
            "position".to_string(),
            FieldBuffer::new_f64("position", vec![n, 2], loc.clone(), Some("m".to_string()), pos)?,
        );
        out.insert(
            "velocity".to_string(),
            FieldBuffer::new_f64("velocity", vec![n, 2], loc.clone(), Some("m/s".to_string()), vel)?,
        );
        out.insert(
            "mass".to_string(),
            FieldBuffer::new_f64(
                "mass",
                vec![n],
                loc.clone(),
                Some("kg".to_string()),
                self.mass.clone(),
            )?,
        );
        out.insert(
            "volume".to_string(),
            FieldBuffer::new_f64(
                "volume",
                vec![n],
                loc.clone(),
                Some("m^2".to_string()),
                vol_curr,
            )?,
        );
        out.insert(
            "stress".to_string(),
            FieldBuffer::new_f64(
                "stress",
                vec![n, 6],
                loc.clone(),
                Some("Pa".to_string()),
                stress_flat,
            )?,
        );
        out.insert(
            "strain".to_string(),
            FieldBuffer::new_f64("strain", vec![n, 6], loc.clone(), None, strain_flat)?,
        );

        if let Some(kappa) = self.plastic_kappa() {
            out.insert(
                "kappa".to_string(),
                FieldBuffer::new_f64("kappa", vec![n], loc.clone(), None, kappa.to_vec())?,
            );
        }
        if let Some(diss) = self.plastic_dissipation_density() {
            out.insert(
                "plastic_dissipation".to_string(),
                FieldBuffer::new_f64(
                    "plastic_dissipation",
                    vec![n],
                    loc,
                    Some("J/m^2".to_string()),
                    diss.to_vec(),
                )?,
            );
        }

        Ok(out)
    }
}

impl StateArtifact for ParticleCloud {
    fn type_tag(&self) -> &'static str {
        "mpm.particle_cloud"
    }

    fn memory_bytes(&self) -> usize {
        let n = self.len();
        std::mem::size_of::<Self>()
            + n * (6 * std::mem::size_of::<f64>()
                + std::mem::size_of::<Stress>()
                + std::mem::size_of::<EngineeringStrain>()
                + 2 * std::mem::size_of::<[f64; 4]>())
            + self.mat_state.len() * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
