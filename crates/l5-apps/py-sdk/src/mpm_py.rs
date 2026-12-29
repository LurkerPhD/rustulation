//! PyO3 bindings for `plugin-mpm` explicit Hu et al. (2018) MLS-MPM / APIC-MPM:
//! - `PyMpmMaterial`: `Elastic`, `NeoHookean`, `DruckerPrager`, `FiniteDruckerPrager`, `FiniteJ2Plastic`
//! - `PyRigidObstacle`: `HalfSpace`, `Disk`, `Box2D` with `Free`/`Slip`/`Sticky`/`Friction(mu)`
//! - `PyParticleCloud`: SoA Lagrangian particle cloud builder with zero-copy `FieldBuffer` export
//! - `PyMpmStepper`: GIL-free chunked MLS-MPM/APIC time integration with energy/momentum/runout telemetry

use std::collections::HashMap;

use continuum::AnalysisMode;
use kernel::data_plane::{FieldBuffer, LocationTag};
use kits::time::TimeStepper;
use plugin_materials::{DruckerPrager, Elastic, J2Plastic, NeoHookean};
use plugin_mpm::{
    BackgroundGrid, DruckerPragerCone, FiniteDruckerPragerParams, MpmMaterial, MpmStepper,
    ParticleCloud, RigidObstacle, TransferScheme, WallBoundary, WallConditions,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::{diag_to_pyerr, serialize_to_py};
use crate::field_buffer::PyFieldBuffer;

fn parse_wall_boundary_obj(obj: &Bound<'_, PyAny>) -> PyResult<WallBoundary> {
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "free" => Ok(WallBoundary::Free),
            "slip" => Ok(WallBoundary::Slip),
            "sticky" | "no_slip" | "noslip" => Ok(WallBoundary::Sticky),
            "friction" => Ok(WallBoundary::Friction { mu: 0.0 }),
            other => Err(PyValueError::new_err(format!(
                "Unknown MPM wall boundary '{other}' (expected 'free', 'slip', 'sticky', or ('friction', mu))"
            ))),
        };
    }
    if let Ok((kind, mu)) = obj.extract::<(String, f64)>() {
        return match kind.trim().to_ascii_lowercase().as_str() {
            "friction" | "coulomb" => {
                let wb = WallBoundary::Friction { mu };
                wb.validate().map_err(diag_to_pyerr)?;
                Ok(wb)
            }
            other => Err(PyValueError::new_err(format!(
                "Unknown MPM tuple boundary kind '{other}' (expected ('friction', mu))"
            ))),
        };
    }
    if let Ok(map) = obj.extract::<HashMap<String, f64>>() {
        if let Some(&mu) = map.get("friction").or_else(|| map.get("mu")) {
            let wb = WallBoundary::Friction { mu };
            wb.validate().map_err(diag_to_pyerr)?;
            return Ok(wb);
        }
    }
    Err(PyValueError::new_err(
        "Unsupported MPM wall boundary (expected 'free', 'slip', 'sticky', ('friction', mu), or {'friction': mu})",
    ))
}

fn parse_boundary_str_and_mu(boundary: &str, mu: f64) -> PyResult<WallBoundary> {
    let wb = match boundary.trim().to_ascii_lowercase().as_str() {
        "free" => WallBoundary::Free,
        "slip" => WallBoundary::Slip,
        "sticky" | "no_slip" | "noslip" => WallBoundary::Sticky,
        "friction" | "coulomb" => WallBoundary::Friction { mu },
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown MPM boundary '{other}' (expected 'free', 'slip', 'sticky', or 'friction')"
            )))
        }
    };
    wb.validate().map_err(diag_to_pyerr)?;
    Ok(wb)
}

fn parse_wall_conditions(
    py: Python<'_>,
    walls: Option<&Bound<'_, PyAny>>,
) -> PyResult<WallConditions> {
    let Some(obj) = walls else {
        return Ok(WallConditions::default());
    };
    if let Ok(preset) = obj.extract::<String>() {
        return match preset.trim().to_ascii_lowercase().as_str() {
            "default" => Ok(WallConditions::default()),
            "all_free" | "free" => Ok(WallConditions::all_free()),
            "all_slip" | "slip" => Ok(WallConditions::all_slip()),
            "all_sticky" | "sticky" => Ok(WallConditions {
                left: WallBoundary::Sticky,
                right: WallBoundary::Sticky,
                bottom: WallBoundary::Sticky,
                top: WallBoundary::Sticky,
                pad: 2,
            }),
            other => Err(PyValueError::new_err(format!(
                "Unknown wall preset '{other}' (expected 'default', 'all_free', 'all_slip', 'all_sticky', or dict)"
            ))),
        };
    }
    let map: HashMap<String, Py<PyAny>> = obj.extract()?;
    let mut conds = WallConditions::default();
    for (k, v) in map {
        let bound = v.bind(py);
        match k.trim().to_ascii_lowercase().as_str() {
            "left" => conds.left = parse_wall_boundary_obj(bound)?,
            "right" => conds.right = parse_wall_boundary_obj(bound)?,
            "bottom" => conds.bottom = parse_wall_boundary_obj(bound)?,
            "top" => conds.top = parse_wall_boundary_obj(bound)?,
            "pad" => conds.pad = bound.extract::<usize>()?,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown wall key '{other}' (expected 'left', 'right', 'bottom', 'top', or 'pad')"
                )))
            }
        }
    }
    conds.validate().map_err(diag_to_pyerr)?;
    Ok(conds)
}

fn parse_transfer_scheme(scheme: &str) -> PyResult<TransferScheme> {
    match scheme.trim().to_ascii_lowercase().as_str() {
        "mls_mpm" | "mlsmpm" | "mls" => Ok(TransferScheme::MlsMpm),
        "apic" => Ok(TransferScheme::Apic),
        other => Err(PyValueError::new_err(format!(
            "Unknown MPM transfer scheme '{other}' (expected 'mls_mpm' or 'apic')"
        ))),
    }
}

fn parse_analysis_mode(mode: &str) -> PyResult<AnalysisMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "plane_strain" => Ok(AnalysisMode::PlaneStrain),
        "plane_stress" => Ok(AnalysisMode::PlaneStress { thickness: 1.0 }),
        other => Err(PyValueError::new_err(format!(
            "Unknown MPM 2D analysis mode '{other}' (expected 'plane_strain' or 'plane_stress')"
        ))),
    }
}

/// Constitutive material specification for `plugin-mpm`.
#[pyclass(name = "MpmMaterial")]
#[derive(Clone)]
pub struct PyMpmMaterial {
    pub(crate) inner: MpmMaterial,
}

#[pymethods]
impl PyMpmMaterial {
    /// Small-strain isotropic linear elasticity (`E`, `nu`).
    #[staticmethod]
    fn elastic(e: f64, nu: f64) -> PyResult<Self> {
        let m = Elastic::try_new(e, nu).map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: MpmMaterial::Elastic(m),
        })
    }

    /// Compressible finite-strain Neo-Hookean hyperelasticity (specify either `(e, nu)` or `(mu, lam)`).
    #[staticmethod]
    #[pyo3(signature = (e=None, nu=None, mu=None, lam=None))]
    fn neo_hookean(
        e: Option<f64>,
        nu: Option<f64>,
        mu: Option<f64>,
        lam: Option<f64>,
    ) -> PyResult<Self> {
        let (mu_val, lam_val) = match (mu, lam, e, nu) {
            (Some(m), Some(l), _, _) => (m, l),
            (None, None, Some(ev), Some(nuv)) => {
                if !ev.is_finite() || ev <= 0.0 || !nuv.is_finite() || nuv <= -1.0 || nuv >= 0.5 {
                    return Err(PyValueError::new_err(format!(
                        "Invalid Neo-Hookean (e, nu) = ({ev}, {nuv})"
                    )));
                }
                let m = ev / (2.0 * (1.0 + nuv));
                let l = ev * nuv / ((1.0 + nuv) * (1.0 - 2.0 * nuv));
                (m, l)
            }
            _ => {
                return Err(PyValueError::new_err(
                    "MpmMaterial.neo_hookean requires either (e, nu) or (mu, lam)",
                ))
            }
        };
        let nh = NeoHookean::try_new(mu_val, lam_val).map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: MpmMaterial::NeoHookean(nh),
        })
    }

    /// Small-strain Drucker-Prager elastoplasticity.
    #[staticmethod]
    #[pyo3(signature = (e, nu, cohesion, phi_deg, psi_deg=0.0, hardening=0.0))]
    fn drucker_prager(
        e: f64,
        nu: f64,
        cohesion: f64,
        phi_deg: f64,
        psi_deg: f64,
        hardening: f64,
    ) -> PyResult<Self> {
        let dp =
            DruckerPrager::try_new(e, nu, cohesion, phi_deg, psi_deg, hardening).map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: MpmMaterial::DruckerPrager(dp),
        })
    }

    /// Finite-strain Hencky Drucker-Prager granular plasticity (Klár et al. 2016 / Anura3D).
    #[staticmethod]
    #[pyo3(signature = (e, nu, cohesion, phi_deg, psi_deg=0.0, hardening=0.0, cone="plane_strain", tension_cutoff=None))]
    #[allow(clippy::too_many_arguments)]
    fn finite_drucker_prager(
        e: f64,
        nu: f64,
        cohesion: f64,
        phi_deg: f64,
        psi_deg: f64,
        hardening: f64,
        cone: &str,
        tension_cutoff: Option<f64>,
    ) -> PyResult<Self> {
        let dp =
            DruckerPrager::try_new(e, nu, cohesion, phi_deg, psi_deg, hardening).map_err(diag_to_pyerr)?;
        let mut params = match cone.trim().to_ascii_lowercase().as_str() {
            "plane_strain" => FiniteDruckerPragerParams::plane_strain(dp),
            "triaxial" | "triaxial_compression" => FiniteDruckerPragerParams::triaxial_compression(dp),
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown Drucker-Prager cone '{other}' (expected 'plane_strain' or 'triaxial_compression')"
                )))
            }
        };
        if let Some(pt) = tension_cutoff {
            params = params.with_tension_cutoff(pt).map_err(diag_to_pyerr)?;
        }
        let _ = DruckerPragerCone::PlaneStrain;
        Ok(Self {
            inner: MpmMaterial::FiniteDruckerPrager(params),
        })
    }

    /// Finite-strain multiplicative J2 von Mises elastoplasticity (Simo 1992 / Hu et al. 2018).
    #[staticmethod]
    #[pyo3(signature = (e, nu, sigma_y, hardening=0.0))]
    fn finite_j2_plastic(e: f64, nu: f64, sigma_y: f64, hardening: f64) -> PyResult<Self> {
        let j2 = J2Plastic::try_new(e, nu, sigma_y, hardening).map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: MpmMaterial::FiniteJ2Plastic(j2),
        })
    }

    #[getter]
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    #[getter]
    fn youngs_modulus(&self) -> f64 {
        self.inner.youngs_modulus()
    }

    #[getter]
    fn poissons_ratio(&self) -> f64 {
        self.inner.poissons_ratio()
    }

    #[getter]
    fn shear_modulus(&self) -> f64 {
        self.inner.shear_modulus()
    }

    #[getter]
    fn lame_lambda(&self) -> f64 {
        self.inner.lame_lambda()
    }

    fn __repr__(&self) -> String {
        format!(
            "MpmMaterial(name='{}', E={:.4e}, nu={:.4})",
            self.inner.name(),
            self.inner.youngs_modulus(),
            self.inner.poissons_ratio()
        )
    }
}

/// Analytical 2D rigid obstacle enforced on Eulerian grid nodes during MPM stepping.
#[pyclass(name = "RigidObstacle", from_py_object)]
#[derive(Clone)]
pub struct PyRigidObstacle {
    pub(crate) inner: RigidObstacle,
}

#[pymethods]
impl PyRigidObstacle {
    #[staticmethod]
    #[pyo3(signature = (point, normal, velocity=(0.0, 0.0), boundary="slip", mu=0.0))]
    fn half_space(
        point: (f64, f64),
        normal: (f64, f64),
        velocity: (f64, f64),
        boundary: &str,
        mu: f64,
    ) -> PyResult<Self> {
        let wb = parse_boundary_str_and_mu(boundary, mu)?;
        let obs = RigidObstacle::half_space(
            [point.0, point.1],
            [normal.0, normal.1],
            [velocity.0, velocity.1],
            wb,
        )
        .map_err(diag_to_pyerr)?;
        Ok(Self { inner: obs })
    }

    #[staticmethod]
    #[pyo3(signature = (center, radius, velocity=(0.0, 0.0), boundary="slip", mu=0.0))]
    fn disk(
        center: (f64, f64),
        radius: f64,
        velocity: (f64, f64),
        boundary: &str,
        mu: f64,
    ) -> PyResult<Self> {
        let wb = parse_boundary_str_and_mu(boundary, mu)?;
        let obs = RigidObstacle::disk([center.0, center.1], radius, [velocity.0, velocity.1], wb)
            .map_err(diag_to_pyerr)?;
        Ok(Self { inner: obs })
    }

    #[staticmethod]
    #[pyo3(signature = (min_pt, max_pt, velocity=(0.0, 0.0), boundary="slip", mu=0.0))]
    fn box_2d(
        min_pt: (f64, f64),
        max_pt: (f64, f64),
        velocity: (f64, f64),
        boundary: &str,
        mu: f64,
    ) -> PyResult<Self> {
        let wb = parse_boundary_str_and_mu(boundary, mu)?;
        let obs = RigidObstacle::box_2d(
            [min_pt.0, min_pt.1],
            [max_pt.0, max_pt.1],
            [velocity.0, velocity.1],
            wb,
        )
        .map_err(diag_to_pyerr)?;
        Ok(Self { inner: obs })
    }

    fn __repr__(&self) -> String {
        format!("RigidObstacle({:?})", self.inner)
    }
}

fn cloud_positions_fb(cloud: &ParticleCloud) -> PyResult<PyFieldBuffer> {
    let n = cloud.len();
    let mut flat = Vec::with_capacity(2 * n);
    for i in 0..n {
        flat.push(cloud.x[i]);
        flat.push(cloud.y[i]);
    }
    let fb = FieldBuffer::new_f64(
        "mpm.position",
        vec![n, 2],
        LocationTag::new("Particle"),
        Some("m".to_string()),
        flat,
    )
    .map_err(diag_to_pyerr)?;
    Ok(PyFieldBuffer::from_kernel(fb))
}

fn cloud_velocities_fb(cloud: &ParticleCloud) -> PyResult<PyFieldBuffer> {
    let n = cloud.len();
    let mut flat = Vec::with_capacity(2 * n);
    for i in 0..n {
        flat.push(cloud.vx[i]);
        flat.push(cloud.vy[i]);
    }
    let fb = FieldBuffer::new_f64(
        "mpm.velocity",
        vec![n, 2],
        LocationTag::new("Particle"),
        Some("m/s".to_string()),
        flat,
    )
    .map_err(diag_to_pyerr)?;
    Ok(PyFieldBuffer::from_kernel(fb))
}

fn cloud_stresses_fb(cloud: &ParticleCloud) -> PyResult<PyFieldBuffer> {
    let n = cloud.len();
    let mut flat = Vec::with_capacity(6 * n);
    for i in 0..n {
        flat.extend_from_slice(&cloud.stress[i].0);
    }
    let fb = FieldBuffer::new_f64(
        "mpm.stress",
        vec![n, 6],
        LocationTag::new("Particle"),
        Some("Pa".to_string()),
        flat,
    )
    .map_err(diag_to_pyerr)?;
    Ok(PyFieldBuffer::from_kernel(fb))
}

/// 2D SoA Lagrangian particle cloud (`plugin_mpm::ParticleCloud`).
#[pyclass(name = "ParticleCloud")]
#[derive(Clone)]
pub struct PyParticleCloud {
    pub(crate) inner: ParticleCloud,
}

#[pymethods]
impl PyParticleCloud {
    #[new]
    fn new() -> Self {
        Self {
            inner: ParticleCloud::new(),
        }
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[pyo3(signature = (x, y, vx=0.0, vy=0.0, mass=1.0, vol0=1.0))]
    fn push(&mut self, x: f64, y: f64, vx: f64, vy: f64, mass: f64, vol0: f64) {
        self.inner.push(x, y, vx, vy, mass, vol0);
    }

    #[pyo3(signature = (x0, y0, x1, y1, dx, ppc_per_dim=2, rho=1000.0, velocity=(0.0, 0.0)))]
    #[allow(clippy::too_many_arguments)]
    fn add_rectangle(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        dx: f64,
        ppc_per_dim: usize,
        rho: f64,
        velocity: (f64, f64),
    ) -> PyResult<usize> {
        self.inner
            .add_rectangle(x0, y0, x1, y1, dx, ppc_per_dim, rho, [velocity.0, velocity.1])
            .map_err(diag_to_pyerr)
    }

    #[pyo3(signature = (cx, cy, radius, dx, ppc_per_dim=2, rho=1000.0, velocity=(0.0, 0.0)))]
    #[allow(clippy::too_many_arguments)]
    fn add_disk(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        dx: f64,
        ppc_per_dim: usize,
        rho: f64,
        velocity: (f64, f64),
    ) -> PyResult<usize> {
        self.inner
            .add_disk(cx, cy, radius, dx, ppc_per_dim, rho, [velocity.0, velocity.1])
            .map_err(diag_to_pyerr)
    }

    fn total_mass(&self) -> f64 {
        self.inner.total_mass()
    }

    fn bounding_box(&self) -> Option<(f64, f64, f64, f64)> {
        self.inner.bounding_box().map(|b| (b[0], b[1], b[2], b[3]))
    }

    fn kinetic_energy(&self) -> f64 {
        self.inner.kinetic_energy()
    }

    fn linear_momentum(&self) -> (f64, f64) {
        let p = self.inner.linear_momentum();
        (p[0], p[1])
    }

    fn center_of_mass(&self) -> (f64, f64) {
        let c = self.inner.center_of_mass();
        (c[0], c[1])
    }

    fn max_speed(&self) -> f64 {
        self.inner.max_speed()
    }

    fn positions(&self) -> PyResult<PyFieldBuffer> {
        cloud_positions_fb(&self.inner)
    }

    fn velocities(&self) -> PyResult<PyFieldBuffer> {
        cloud_velocities_fb(&self.inner)
    }

    fn stresses(&self) -> PyResult<PyFieldBuffer> {
        cloud_stresses_fb(&self.inner)
    }

    fn fields(&self) -> PyResult<HashMap<String, PyFieldBuffer>> {
        let map = self.inner.to_field_buffers().map_err(diag_to_pyerr)?;
        Ok(map
            .into_iter()
            .map(|(k, v)| (k, PyFieldBuffer::from_kernel(v)))
            .collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "ParticleCloud(n={}, total_mass={:.4e})",
            self.inner.len(),
            self.inner.total_mass()
        )
    }
}

/// Explicit MLS-MPM / APIC-MPM 2D time stepper (`plugin_mpm::MpmStepper`).
#[pyclass(name = "MpmStepper")]
pub struct PyMpmStepper {
    inner: MpmStepper,
    initial_xmax: f64,
    initial_xmin: f64,
}

impl PyMpmStepper {
    fn summary_json(&self, steps_executed: usize) -> serde_json::Value {
        let bb = self.inner.particles.bounding_box();
        let mom = self.inner.particles.linear_momentum();
        let cm = self.inner.particles.center_of_mass();
        let runout = bb.map(|b| b[1] - self.initial_xmax).unwrap_or(0.0);
        serde_json::json!({
            "steps_executed": steps_executed,
            "step_count": self.inner.step_count(),
            "time": self.inner.current_time(),
            "num_particles": self.inner.particles.len(),
            "kinetic_energy": self.inner.kinetic_energy(),
            "elastic_strain_energy": self.inner.elastic_strain_energy(),
            "potential_energy": self.inner.potential_energy(),
            "total_energy": self.inner.total_energy(),
            "initial_energy": self.inner.initial_energy(),
            "plastic_dissipation": self.inner.plastic_dissipation(),
            "max_speed": self.inner.particles.max_speed(),
            "max_von_mises_stress": self.inner.particles.max_von_mises_stress(),
            "linear_momentum": [mom[0], mom[1]],
            "center_of_mass": [cm[0], cm[1]],
            "bounding_box": bb,
            "runout": runout,
        })
    }
}

#[pymethods]
impl PyMpmStepper {
    #[new]
    #[pyo3(signature = (
        lx,
        ly,
        dx,
        particles,
        material,
        rho,
        gravity=(0.0, -9.81),
        walls=None,
        obstacles=None,
        scheme="mls_mpm",
        mode="plane_strain",
        cfl_limit=0.9,
        enforce_cfl=true
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        lx: f64,
        ly: f64,
        dx: f64,
        particles: &PyParticleCloud,
        material: &PyMpmMaterial,
        rho: f64,
        gravity: (f64, f64),
        walls: Option<&Bound<'_, PyAny>>,
        obstacles: Option<Vec<PyRigidObstacle>>,
        scheme: &str,
        mode: &str,
        cfl_limit: f64,
        enforce_cfl: bool,
    ) -> PyResult<Self> {
        let wall_conds = parse_wall_conditions(py, walls)?;
        let mut grid = BackgroundGrid::for_physical_domain(
            lx,
            ly,
            dx,
            wall_conds,
            [gravity.0, gravity.1],
        )
        .map_err(diag_to_pyerr)?;
        if let Some(obs_list) = obstacles {
            for o in obs_list {
                o.inner.validate().map_err(diag_to_pyerr)?;
                grid.obstacles.push(o.inner);
            }
        }
        let xfer = parse_transfer_scheme(scheme)?;
        let amode = parse_analysis_mode(mode)?;
        let bb0 = particles.inner.bounding_box();
        let (initial_xmin, initial_xmax) = bb0.map(|b| (b[0], b[1])).unwrap_or((0.0, 0.0));
        let stepper = MpmStepper::try_new(grid, particles.inner.clone(), material.inner, rho, amode)
            .map_err(diag_to_pyerr)?
            .with_transfer_scheme(xfer)
            .with_cfl_limit(cfl_limit)
            .with_cfl_check(enforce_cfl);
        Ok(Self {
            inner: stepper,
            initial_xmax,
            initial_xmin,
        })
    }

    fn add_obstacle(&mut self, obstacle: &PyRigidObstacle) -> PyResult<()> {
        obstacle.inner.validate().map_err(diag_to_pyerr)?;
        self.inner.grid.obstacles.push(obstacle.inner);
        Ok(())
    }

    #[pyo3(signature = (cfl_factor=0.25))]
    fn suggest_dt(&self, cfl_factor: f64) -> PyResult<f64> {
        self.inner.suggest_dt(cfl_factor).map_err(diag_to_pyerr)
    }

    fn critical_dt(&self) -> f64 {
        self.inner.critical_dt()
    }

    /// Advances one explicit MLS-MPM / APIC step (releasing the GIL).
    #[pyo3(signature = (dt=None, cfl_factor=0.25))]
    fn step(&mut self, py: Python<'_>, dt: Option<f64>, cfl_factor: f64) -> PyResult<Py<PyAny>> {
        let step_dt = match dt {
            Some(v) => v,
            None => self.inner.suggest_dt(cfl_factor).map_err(diag_to_pyerr)?,
        };
        let metrics = py
            .detach(|| self.inner.advance_one(step_dt))
            .map_err(diag_to_pyerr)?;
        let val = serde_json::json!({
            "step_index": metrics.step,
            "time": metrics.time,
            "dt": metrics.dt,
            "max_speed": self.inner.particles.max_speed(),
            "energy": self.inner.total_energy(),
            "kinetic_energy": metrics.kinetic_energy,
            "elastic_strain_energy": self.inner.elastic_strain_energy(),
            "potential_energy": metrics.potential_energy,
            "total_energy": self.inner.total_energy(),
            "plastic_dissipation": self.inner.plastic_dissipation(),
        });
        serialize_to_py(py, &val)
    }

    /// Advances `steps` explicit MLS-MPM / APIC steps inside Rust with GIL released.
    #[pyo3(signature = (steps, dt=None, cfl_factor=0.25))]
    fn step_n(
        &mut self,
        py: Python<'_>,
        steps: usize,
        dt: Option<f64>,
        cfl_factor: f64,
    ) -> PyResult<Py<PyAny>> {
        py.detach(|| -> kernel::telemetry::KernelResult<()> {
            for _ in 0..steps {
                let step_dt = match dt {
                    Some(v) => v,
                    None => self.inner.suggest_dt(cfl_factor)?,
                };
                self.inner.advance_one(step_dt)?;
            }
            Ok(())
        })
        .map_err(diag_to_pyerr)?;
        let val = self.summary_json(steps);
        serialize_to_py(py, &val)
    }

    /// Advances inside Rust until `time >= t_end` (releasing the GIL).
    #[pyo3(signature = (t_end, dt=None, cfl_factor=0.25, max_steps=100000))]
    fn advance_to(
        &mut self,
        py: Python<'_>,
        t_end: f64,
        dt: Option<f64>,
        cfl_factor: f64,
        max_steps: usize,
    ) -> PyResult<Py<PyAny>> {
        if !t_end.is_finite() || t_end < self.inner.current_time() {
            return Err(PyValueError::new_err(format!(
                "t_end ({t_end}) must be finite and >= current_time ({})",
                self.inner.current_time()
            )));
        }
        let executed = py
            .detach(|| -> kernel::telemetry::KernelResult<usize> {
                let mut count = 0usize;
                while self.inner.current_time() < t_end - 1e-14 && count < max_steps {
                    let rem = t_end - self.inner.current_time();
                    let base_dt = match dt {
                        Some(v) => v,
                        None => self.inner.suggest_dt(cfl_factor)?,
                    };
                    let step_dt = base_dt.min(rem);
                    if step_dt <= 0.0 {
                        break;
                    }
                    self.inner.advance_one(step_dt)?;
                    count += 1;
                }
                Ok(count)
            })
            .map_err(diag_to_pyerr)?;
        let val = self.summary_json(executed);
        serialize_to_py(py, &val)
    }

    fn positions(&self) -> PyResult<PyFieldBuffer> {
        cloud_positions_fb(&self.inner.particles)
    }

    fn velocities(&self) -> PyResult<PyFieldBuffer> {
        cloud_velocities_fb(&self.inner.particles)
    }

    fn stresses(&self) -> PyResult<PyFieldBuffer> {
        cloud_stresses_fb(&self.inner.particles)
    }

    fn fields(&self) -> PyResult<HashMap<String, PyFieldBuffer>> {
        let map = self.inner.particles.to_field_buffers().map_err(diag_to_pyerr)?;
        Ok(map
            .into_iter()
            .map(|(k, v)| (k, PyFieldBuffer::from_kernel(v)))
            .collect())
    }

    #[getter]
    fn time(&self) -> f64 {
        self.inner.current_time()
    }

    #[getter]
    fn step_count(&self) -> usize {
        self.inner.step_count()
    }

    #[getter]
    fn num_particles(&self) -> usize {
        self.inner.particles.len()
    }

    #[getter]
    fn total_mass(&self) -> f64 {
        self.inner.particles.total_mass()
    }

    #[getter]
    fn kinetic_energy(&self) -> f64 {
        self.inner.kinetic_energy()
    }

    #[getter]
    fn elastic_strain_energy(&self) -> f64 {
        self.inner.elastic_strain_energy()
    }

    #[getter]
    fn potential_energy(&self) -> f64 {
        self.inner.potential_energy()
    }

    #[getter]
    fn total_energy(&self) -> f64 {
        self.inner.total_energy()
    }

    #[getter]
    fn initial_energy(&self) -> f64 {
        self.inner.initial_energy()
    }

    #[getter]
    fn plastic_dissipation(&self) -> f64 {
        self.inner.plastic_dissipation()
    }

    #[getter]
    fn max_speed(&self) -> f64 {
        self.inner.particles.max_speed()
    }

    #[getter]
    fn max_von_mises_stress(&self) -> f64 {
        self.inner.particles.max_von_mises_stress()
    }

    #[getter]
    fn linear_momentum(&self) -> (f64, f64) {
        let p = self.inner.particles.linear_momentum();
        (p[0], p[1])
    }

    #[getter]
    fn center_of_mass(&self) -> (f64, f64) {
        let c = self.inner.particles.center_of_mass();
        (c[0], c[1])
    }

    #[getter]
    fn bounding_box(&self) -> Option<(f64, f64, f64, f64)> {
        self.inner
            .particles
            .bounding_box()
            .map(|b| (b[0], b[1], b[2], b[3]))
    }

    /// Horizontal runout distance `x_max(t) - x_max(0)` relative to initial particle extent.
    #[getter]
    fn runout(&self) -> f64 {
        self.inner
            .particles
            .bounding_box()
            .map(|b| b[1] - self.initial_xmax)
            .unwrap_or(0.0)
    }

    /// Total horizontal spread `x_max(t) - x_min(0)`.
    #[getter]
    fn runout_extent(&self) -> f64 {
        self.inner
            .particles
            .bounding_box()
            .map(|b| b[1] - self.initial_xmin)
            .unwrap_or(0.0)
    }

    fn __repr__(&self) -> String {
        format!(
            "MpmStepper(n={}, t={:.4e}, steps={}, scheme={:?}, material='{}')",
            self.inner.particles.len(),
            self.inner.current_time(),
            self.inner.step_count(),
            self.inner.transfer_scheme,
            self.inner.material.name()
        )
    }
}
