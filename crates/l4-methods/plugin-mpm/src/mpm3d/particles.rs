//! 3D Structure-of-Arrays (SoA) Lagrangian particle cloud implementing `StateArtifact`
//! and exporting `LocationTag("Particle")` `FieldBuffer`s.

use std::any::Any;
use std::collections::BTreeMap;

use continuum::Stress;
use kernel::data_plane::{FieldBuffer, LocationTag};
use kernel::state_bag::StateArtifact;
use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::mpm3d::constitutive::{
    det_3x3, hencky_3d_total_strain_energy, neo_hookean_3d_total_strain_energy, MpmMaterial3D,
};
use crate::mpm_error;

/// Identity 3×3 matrix in row-major order.
pub const MAT3_IDENTITY: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

/// SoA Lagrangian material point cloud for 3D Hu et al. (2018) MLS-MPM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParticleCloud3D {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub vz: Vec<f64>,
    /// Particle mass `m_p`.
    pub m: Vec<f64>,
    /// Initial particle volume `V_p0`.
    pub v0: Vec<f64>,
    /// 3×3 elastic deformation gradient `F^e` per particle in row-major order.
    pub f: Vec<[f64; 9]>,
    /// 3×3 MLS-MPM affine velocity matrix `C_p` per particle in row-major order.
    pub c: Vec<[f64; 9]>,
    /// Accumulated equivalent plastic strain `kappa >= 0` per particle.
    pub kappa: Vec<f64>,
    /// Cumulative plastic dissipation per unit reference volume `V_p0`.
    pub plastic_dissipation: Vec<f64>,
    /// Cumulative volumetric plastic log-strain `ln(J^p)`.
    pub ln_jp: Vec<f64>,
    /// Cauchy stress per particle (Voigt 6-vector `[sxx, syy, szz, sxy, syz, sxz]`).
    pub stress: Vec<Stress>,
    /// Body / material group ID per particle.
    pub body_id: Vec<u32>,
}

impl Default for ParticleCloud3D {
    fn default() -> Self {
        Self::new()
    }
}

impl ParticleCloud3D {
    pub fn new() -> Self {
        Self {
            x: Vec::new(),
            y: Vec::new(),
            z: Vec::new(),
            vx: Vec::new(),
            vy: Vec::new(),
            vz: Vec::new(),
            m: Vec::new(),
            v0: Vec::new(),
            f: Vec::new(),
            c: Vec::new(),
            kappa: Vec::new(),
            plastic_dissipation: Vec::new(),
            ln_jp: Vec::new(),
            stress: Vec::new(),
            body_id: Vec::new(),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            x: Vec::with_capacity(cap),
            y: Vec::with_capacity(cap),
            z: Vec::with_capacity(cap),
            vx: Vec::with_capacity(cap),
            vy: Vec::with_capacity(cap),
            vz: Vec::with_capacity(cap),
            m: Vec::with_capacity(cap),
            v0: Vec::with_capacity(cap),
            f: Vec::with_capacity(cap),
            c: Vec::with_capacity(cap),
            kappa: Vec::with_capacity(cap),
            plastic_dissipation: Vec::with_capacity(cap),
            ln_jp: Vec::with_capacity(cap),
            stress: Vec::with_capacity(cap),
            body_id: Vec::with_capacity(cap),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.x.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Appends a single 3D particle with identity deformation gradient and zero affine/plastic state.
    pub fn push(&mut self, pos: [f64; 3], vel: [f64; 3], mass: f64, v0: f64, body_id: u32) {
        self.x.push(pos[0]);
        self.y.push(pos[1]);
        self.z.push(pos[2]);
        self.vx.push(vel[0]);
        self.vy.push(vel[1]);
        self.vz.push(vel[2]);
        self.m.push(mass);
        self.v0.push(v0);
        self.f.push(MAT3_IDENTITY);
        self.c.push([0.0; 9]);
        self.kappa.push(0.0);
        self.plastic_dissipation.push(0.0);
        self.ln_jp.push(0.0);
        self.stress.push(Stress::ZERO);
        self.body_id.push(body_id);
    }

    /// Populates a uniform axis-aligned 3D box `[min[0], max[0]] × [min[1], max[1]] × [min[2], max[2]]`
    /// with `ppc_per_dim^3` particles per cell of spacing `dx` and density `rho`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_box(
        &mut self,
        min: [f64; 3],
        max: [f64; 3],
        dx: f64,
        ppc_per_dim: usize,
        rho: f64,
        initial_vel: [f64; 3],
        body_id: u32,
    ) -> KernelResult<usize> {
        if !min.iter().chain(&max).chain(&initial_vel).all(|v| v.is_finite())
            || max[0] <= min[0]
            || max[1] <= min[1]
            || max[2] <= min[2]
            || !dx.is_finite()
            || dx <= 0.0
            || ppc_per_dim == 0
            || !rho.is_finite()
            || rho <= 0.0
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Invalid 3D box particle generation parameters",
            ));
        }

        let step = dx / (ppc_per_dim as f64);
        let nx_p = ((max[0] - min[0]) / step).round().max(1.0) as usize;
        let ny_p = ((max[1] - min[1]) / step).round().max(1.0) as usize;
        let nz_p = ((max[2] - min[2]) / step).round().max(1.0) as usize;
        let sx = (max[0] - min[0]) / (nx_p as f64);
        let sy = (max[1] - min[1]) / (ny_p as f64);
        let sz = (max[2] - min[2]) / (nz_p as f64);
        let vol0 = sx * sy * sz;
        let mass = rho * vol0;
        let start = self.len();

        for iz in 0..nz_p {
            let pz = min[2] + (iz as f64 + 0.5) * sz;
            for iy in 0..ny_p {
                let py = min[1] + (iy as f64 + 0.5) * sy;
                for ix in 0..nx_p {
                    let px = min[0] + (ix as f64 + 0.5) * sx;
                    self.push([px, py, pz], initial_vel, mass, vol0, body_id);
                }
            }
        }
        Ok(self.len() - start)
    }

    /// Populates a 3D sphere centered at `center` with `radius` on a symmetric sub-cell lattice
    /// of spacing `dx / ppc_per_dim` and density `rho`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_sphere(
        &mut self,
        center: [f64; 3],
        radius: f64,
        dx: f64,
        ppc_per_dim: usize,
        rho: f64,
        initial_vel: [f64; 3],
        body_id: u32,
    ) -> KernelResult<usize> {
        if !center.iter().chain(&initial_vel).all(|v| v.is_finite())
            || !radius.is_finite()
            || radius <= 0.0
            || !dx.is_finite()
            || dx <= 0.0
            || ppc_per_dim == 0
            || !rho.is_finite()
            || rho <= 0.0
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Invalid 3D sphere particle generation parameters",
            ));
        }

        let step = dx / (ppc_per_dim as f64);
        let half_count = (radius / step).ceil() as isize;
        let vol0 = step * step * step;
        let mass = rho * vol0;
        let r2 = radius * radius;
        let start = self.len();

        for iz in -half_count..half_count {
            let dz = (iz as f64 + 0.5) * step;
            let dz2 = dz * dz;
            if dz2 > r2 {
                continue;
            }
            for iy in -half_count..half_count {
                let dy = (iy as f64 + 0.5) * step;
                let dyz2 = dy * dy + dz2;
                if dyz2 > r2 {
                    continue;
                }
                for ix in -half_count..half_count {
                    let dx_off = (ix as f64 + 0.5) * step;
                    if dx_off * dx_off + dyz2 <= r2 {
                        self.push(
                            [center[0] + dx_off, center[1] + dy, center[2] + dz],
                            initial_vel,
                            mass,
                            vol0,
                            body_id,
                        );
                    }
                }
            }
        }
        if self.len() == start {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Sphere radius too small to contain any particles at given resolution",
            ));
        }
        Ok(self.len() - start)
    }

    /// Populates a vertical 3D cylinder aligned with the `y`-axis:
    /// base center `(cx, y0, cz)`, circular cross-section of `radius` in the `xz` plane,
    /// height `height` spanning `[y0, y0 + height]`, with exact X/Z 4-fold lattice symmetry.
    #[allow(clippy::too_many_arguments)]
    pub fn add_cylinder_y(
        &mut self,
        cx: f64,
        y0: f64,
        cz: f64,
        radius: f64,
        height: f64,
        dx: f64,
        ppc_per_dim: usize,
        rho: f64,
        initial_vel: [f64; 3],
        body_id: u32,
    ) -> KernelResult<usize> {
        if ![cx, y0, cz, radius, height, dx, rho]
            .iter()
            .chain(&initial_vel)
            .all(|v| v.is_finite())
            || radius <= 0.0
            || height <= 0.0
            || dx <= 0.0
            || ppc_per_dim == 0
            || rho <= 0.0
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Invalid 3D cylinder particle generation parameters",
            ));
        }

        let step = dx / (ppc_per_dim as f64);
        let half_count = (radius / step).ceil() as isize;
        let ny_p = (height / step).round().max(1.0) as usize;
        let sy = height / (ny_p as f64);
        let vol0 = step * sy * step;
        let mass = rho * vol0;
        let r2 = radius * radius;
        let start = self.len();

        for iy in 0..ny_p {
            let py = y0 + (iy as f64 + 0.5) * sy;
            for iz in -half_count..half_count {
                let dz = (iz as f64 + 0.5) * step;
                let dz2 = dz * dz;
                if dz2 > r2 {
                    continue;
                }
                for ix in -half_count..half_count {
                    let dx_off = (ix as f64 + 0.5) * step;
                    if dx_off * dx_off + dz2 <= r2 {
                        self.push(
                            [cx + dx_off, py, cz + dz],
                            initial_vel,
                            mass,
                            vol0,
                            body_id,
                        );
                    }
                }
            }
        }
        if self.len() == start {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Cylinder radius too small to contain any particles at given resolution",
            ));
        }
        Ok(self.len() - start)
    }

    /// Populates a closed 3D triangle mesh (e.g. from an `.obj` or `.stl` CAD surface) with
    /// material points using exact odd-even `+Z` ray-casting over a 2D XY spatial hash grid.
    ///
    /// - `vertices`: 3D vertex coordinates `[x, y, z]` already transformed into world MPM units.
    /// - `triangles`: 0-based vertex index triples `[i0, i1, i2]` forming a closed watertight surface.
    /// - `dx`, `ppc_per_dim`: background cell size and particles per cell per axis.
    #[allow(clippy::too_many_arguments)]
    pub fn add_closed_triangle_mesh(
        &mut self,
        vertices: &[[f64; 3]],
        triangles: &[[usize; 3]],
        dx: f64,
        ppc_per_dim: usize,
        rho: f64,
        initial_vel: [f64; 3],
        body_id: u32,
    ) -> KernelResult<usize> {
        if vertices.is_empty()
            || triangles.is_empty()
            || ![dx, rho].iter().chain(&initial_vel).all(|v| v.is_finite())
            || dx <= 0.0
            || ppc_per_dim == 0
            || rho <= 0.0
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Invalid 3D closed triangle mesh particle generation parameters",
            ));
        }
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for v in vertices {
            for k in 0..3 {
                if !v[k].is_finite() {
                    return Err(mpm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        "Non-finite vertex coordinate in triangle mesh",
                    ));
                }
                mn[k] = mn[k].min(v[k]);
                mx[k] = mx[k].max(v[k]);
            }
        }
        let step = dx / (ppc_per_dim as f64);
        let nx_p = (((mx[0] - mn[0]) / step).ceil() as usize).max(1);
        let ny_p = (((mx[1] - mn[1]) / step).ceil() as usize).max(1);
        let nz_p = (((mx[2] - mn[2]) / step).ceil() as usize).max(1);

        // Build 2D XY spatial bin grid over triangle bounding boxes for fast Z-column ray casting.
        let mut bins: Vec<Vec<usize>> = vec![Vec::new(); nx_p * ny_p];
        for (ti, tri) in triangles.iter().enumerate() {
            if tri[0] >= vertices.len() || tri[1] >= vertices.len() || tri[2] >= vertices.len() {
                return Err(mpm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Triangle {ti} vertex index out of bounds"),
                ));
            }
            let v0 = vertices[tri[0]];
            let v1 = vertices[tri[1]];
            let v2 = vertices[tri[2]];
            let x_lo = v0[0].min(v1[0]).min(v2[0]);
            let x_hi = v0[0].max(v1[0]).max(v2[0]);
            let y_lo = v0[1].min(v1[1]).min(v2[1]);
            let y_hi = v0[1].max(v1[1]).max(v2[1]);
            let ix0 = (((x_lo - mn[0]) / step).floor().max(0.0) as usize).min(nx_p - 1);
            let ix1 = (((x_hi - mn[0]) / step).floor().max(0.0) as usize).min(nx_p - 1);
            let iy0 = (((y_lo - mn[1]) / step).floor().max(0.0) as usize).min(ny_p - 1);
            let iy1 = (((y_hi - mn[1]) / step).floor().max(0.0) as usize).min(ny_p - 1);
            for iy in iy0..=iy1 {
                let row = iy * nx_p;
                for ix in ix0..=ix1 {
                    bins[row + ix].push(ti);
                }
            }
        }

        let vol0 = step * step * step;
        let mass = rho * vol0;
        let start = self.len();
        let mut z_hits: Vec<f64> = Vec::with_capacity(16);

        for iy in 0..ny_p {
            // Deterministic irrational micro-offset avoids exact vertex/edge ray degeneracies.
            let py = mn[1] + (iy as f64 + 0.500_000_13) * step;
            let row = iy * nx_p;
            for ix in 0..nx_p {
                let bin = &bins[row + ix];
                if bin.is_empty() {
                    continue;
                }
                let px = mn[0] + (ix as f64 + 0.500_000_07) * step;
                z_hits.clear();
                for &ti in bin {
                    let tri = triangles[ti];
                    let a = vertices[tri[0]];
                    let b = vertices[tri[1]];
                    let c = vertices[tri[2]];
                    let e1x = b[0] - a[0];
                    let e1y = b[1] - a[1];
                    let e2x = c[0] - a[0];
                    let e2y = c[1] - a[1];
                    let det = e1x * e2y - e1y * e2x;
                    if det.abs() < 1e-18 {
                        continue;
                    }
                    let inv_det = 1.0 / det;
                    let dx0 = px - a[0];
                    let dy0 = py - a[1];
                    let u = (dx0 * e2y - dy0 * e2x) * inv_det;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let v = (e1x * dy0 - e1y * dx0) * inv_det;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let z_hit = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]);
                    z_hits.push(z_hit);
                }
                if z_hits.len() < 2 {
                    continue;
                }
                z_hits.sort_by(|a, b| a.total_cmp(b));
                // Pair up sorted z-intersections: interior intervals are [z_hits[2k], z_hits[2k+1]]
                let n_pairs = z_hits.len() / 2;
                let px_clean = mn[0] + (ix as f64 + 0.5) * step;
                let py_clean = mn[1] + (iy as f64 + 0.5) * step;
                for k in 0..n_pairs {
                    let z_lo = z_hits[2 * k];
                    let z_hi = z_hits[2 * k + 1];
                    if z_hi <= z_lo {
                        continue;
                    }
                    let iz0 = (((z_lo - mn[2]) / step).ceil().max(0.0) as usize).min(nz_p);
                    let iz1 = (((z_hi - mn[2]) / step).floor().max(0.0) as usize).min(nz_p);
                    for iz in iz0..=iz1 {
                        let pz = mn[2] + (iz as f64 + 0.5) * step;
                        if pz > z_lo && pz < z_hi {
                            self.push([px_clean, py_clean, pz], initial_vel, mass, vol0, body_id);
                        }
                    }
                }
            }
        }
        if self.len() == start {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Triangle mesh produced zero interior particles at given resolution",
            ));
        }
        Ok(self.len() - start)
    }

    /// Validates internal SoA vector lengths and finiteness/positivity of particle quantities.
    pub fn validate(&self) -> KernelResult<()> {
        let n = self.len();
        if self.y.len() != n
            || self.z.len() != n
            || self.vx.len() != n
            || self.vy.len() != n
            || self.vz.len() != n
            || self.m.len() != n
            || self.v0.len() != n
            || self.f.len() != n
            || self.c.len() != n
            || self.kappa.len() != n
            || self.plastic_dissipation.len() != n
            || self.ln_jp.len() != n
            || self.stress.len() != n
            || self.body_id.len() != n
        {
            return Err(mpm_error(
                ErrorCode::INVALID_ARGUMENT,
                "ParticleCloud3D SoA vector lengths are inconsistent",
            ));
        }
        for i in 0..n {
            if !self.x[i].is_finite()
                || !self.y[i].is_finite()
                || !self.z[i].is_finite()
                || !self.vx[i].is_finite()
                || !self.vy[i].is_finite()
                || !self.vz[i].is_finite()
                || !self.m[i].is_finite()
                || self.m[i] <= 0.0
                || !self.v0[i].is_finite()
                || self.v0[i] <= 0.0
                || !self.kappa[i].is_finite()
                || !self.plastic_dissipation[i].is_finite()
                || !self.ln_jp[i].is_finite()
            {
                return Err(mpm_error(
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("Invalid or non-finite 3D particle state at index {i}"),
                ));
            }
        }
        Ok(())
    }

    /// Total particle mass `sum_p m_p`.
    pub fn total_mass(&self) -> f64 {
        self.m.iter().sum()
    }

    /// Axis-aligned 3D bounding box `[x_min, x_max, y_min, y_max, z_min, z_max]`, or `None` if empty.
    pub fn bounding_box(&self) -> Option<[f64; 6]> {
        if self.is_empty() {
            return None;
        }
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        let mut zmin = f64::INFINITY;
        let mut zmax = f64::NEG_INFINITY;
        for i in 0..self.len() {
            xmin = xmin.min(self.x[i]);
            xmax = xmax.max(self.x[i]);
            ymin = ymin.min(self.y[i]);
            ymax = ymax.max(self.y[i]);
            zmin = zmin.min(self.z[i]);
            zmax = zmax.max(self.z[i]);
        }
        Some([xmin, xmax, ymin, ymax, zmin, zmax])
    }

    /// Center of mass and mass-averaged velocity for particles matching `body_id`.
    pub fn body_cm_and_vel(&self, body_id: u32) -> Option<([f64; 3], [f64; 3])> {
        let mut m_tot = 0.0;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sz = 0.0;
        let mut vx = 0.0;
        let mut vy = 0.0;
        let mut vz = 0.0;
        for i in 0..self.len() {
            if self.body_id[i] == body_id {
                let mi = self.m[i];
                m_tot += mi;
                sx += mi * self.x[i];
                sy += mi * self.y[i];
                sz += mi * self.z[i];
                vx += mi * self.vx[i];
                vy += mi * self.vy[i];
                vz += mi * self.vz[i];
            }
        }
        if m_tot > 0.0 {
            let inv = 1.0 / m_tot;
            Some(([sx * inv, sy * inv, sz * inv], [vx * inv, vy * inv, vz * inv]))
        } else {
            None
        }
    }

    /// Total translational kinetic energy `0.5 * sum_p m_p * ||v_p||^2`.
    pub fn kinetic_energy(&self) -> f64 {
        let mut ke = 0.0;
        for i in 0..self.len() {
            let vx = self.vx[i];
            let vy = self.vy[i];
            let vz = self.vz[i];
            ke += 0.5 * self.m[i] * (vx * vx + vy * vy + vz * vz);
        }
        ke
    }

    /// Exact finite-strain elastic strain energy for the active 3D material model.
    pub fn elastic_strain_energy_for(&self, material: &MpmMaterial3D) -> f64 {
        match material {
            MpmMaterial3D::NeoHookean(nh) => neo_hookean_3d_total_strain_energy(nh, &self.f, &self.v0),
            MpmMaterial3D::DruckerPrager(p) => hencky_3d_total_strain_energy(
                p.model.shear_modulus(),
                p.model.lame_lambda(),
                &self.f,
                &self.v0,
            ),
            MpmMaterial3D::J2Plastic(j2) => hencky_3d_total_strain_energy(
                j2.shear_modulus(),
                j2.lame_lambda(),
                &self.f,
                &self.v0,
            ),
        }
    }

    /// Gravitational potential energy `sum_p -m_p * (g · x_p)`.
    pub fn gravitational_potential_energy(&self, gravity: [f64; 3]) -> f64 {
        let mut pe = 0.0;
        for i in 0..self.len() {
            pe -= self.m[i]
                * (gravity[0] * self.x[i] + gravity[1] * self.y[i] + gravity[2] * self.z[i]);
        }
        pe
    }

    /// Total 3D linear momentum `sum_p m_p * v_p`.
    pub fn linear_momentum(&self) -> [f64; 3] {
        let mut px = 0.0;
        let mut py = 0.0;
        let mut pz = 0.0;
        for i in 0..self.len() {
            let mi = self.m[i];
            px += mi * self.vx[i];
            py += mi * self.vy[i];
            pz += mi * self.vz[i];
        }
        [px, py, pz]
    }

    /// Global center of mass.
    pub fn center_of_mass(&self) -> [f64; 3] {
        let mut m_tot = 0.0;
        let mut sx = 0.0;
        let mut sy = 0.0;
        let mut sz = 0.0;
        for i in 0..self.len() {
            let mi = self.m[i];
            m_tot += mi;
            sx += mi * self.x[i];
            sy += mi * self.y[i];
            sz += mi * self.z[i];
        }
        if m_tot > 0.0 {
            let inv = 1.0 / m_tot;
            [sx * inv, sy * inv, sz * inv]
        } else {
            [0.0, 0.0, 0.0]
        }
    }

    /// Maximum particle speed `max_p ||v_p||`.
    pub fn max_speed(&self) -> f64 {
        let mut vmax2 = 0.0_f64;
        for i in 0..self.len() {
            let s2 = self.vx[i] * self.vx[i] + self.vy[i] * self.vy[i] + self.vz[i] * self.vz[i];
            if s2 > vmax2 {
                vmax2 = s2;
            }
        }
        vmax2.sqrt()
    }

    /// Maximum equivalent plastic strain `max_p kappa_p`.
    pub fn max_kappa(&self) -> f64 {
        self.kappa.iter().copied().fold(0.0_f64, f64::max)
    }

    /// Maximum Von Mises equivalent stress `max_p q(sigma_p)`.
    pub fn max_von_mises_stress(&self) -> f64 {
        self.stress.iter().map(Stress::q).fold(0.0_f64, f64::max)
    }

    /// Total integrated plastic dissipation `sum_p V_p0 * D_p`.
    pub fn total_plastic_dissipation(&self) -> f64 {
        let mut total = 0.0;
        for i in 0..self.len() {
            total += self.v0[i] * self.plastic_dissipation[i];
        }
        total
    }

    /// Exports 3D particle fields as self-describing `LocationTag("Particle")` `FieldBuffer`s.
    pub fn to_field_buffers(&self) -> KernelResult<BTreeMap<String, FieldBuffer>> {
        let n = self.len();
        let loc = LocationTag::new("Particle");
        let mut out = BTreeMap::new();

        let mut pos = Vec::with_capacity(3 * n);
        let mut vel = Vec::with_capacity(3 * n);
        let mut stress_flat = Vec::with_capacity(6 * n);
        let mut vol_curr = Vec::with_capacity(n);
        let mut body_ids_f64 = Vec::with_capacity(n);

        for i in 0..n {
            pos.push(self.x[i]);
            pos.push(self.y[i]);
            pos.push(self.z[i]);
            vel.push(self.vx[i]);
            vel.push(self.vy[i]);
            vel.push(self.vz[i]);
            stress_flat.extend_from_slice(&self.stress[i].0);
            let j = (det_3x3(self.f[i]) * self.ln_jp[i].exp()).clamp(0.05, 20.0);
            vol_curr.push(self.v0[i] * j);
            body_ids_f64.push(self.body_id[i] as f64);
        }

        out.insert(
            "position".to_string(),
            FieldBuffer::new_f64("position", vec![n, 3], loc.clone(), Some("m".to_string()), pos)?,
        );
        out.insert(
            "velocity".to_string(),
            FieldBuffer::new_f64(
                "velocity",
                vec![n, 3],
                loc.clone(),
                Some("m/s".to_string()),
                vel,
            )?,
        );
        out.insert(
            "mass".to_string(),
            FieldBuffer::new_f64(
                "mass",
                vec![n],
                loc.clone(),
                Some("kg".to_string()),
                self.m.clone(),
            )?,
        );
        out.insert(
            "volume".to_string(),
            FieldBuffer::new_f64(
                "volume",
                vec![n],
                loc.clone(),
                Some("m^3".to_string()),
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
            "kappa".to_string(),
            FieldBuffer::new_f64("kappa", vec![n], loc.clone(), None, self.kappa.clone())?,
        );
        out.insert(
            "plastic_dissipation".to_string(),
            FieldBuffer::new_f64(
                "plastic_dissipation",
                vec![n],
                loc.clone(),
                Some("J/m^3".to_string()),
                self.plastic_dissipation.clone(),
            )?,
        );
        out.insert(
            "body_id".to_string(),
            FieldBuffer::new_f64("body_id", vec![n], loc, None, body_ids_f64)?,
        );

        Ok(out)
    }
}

impl StateArtifact for ParticleCloud3D {
    fn type_tag(&self) -> &'static str {
        "mpm.particle_cloud_3d"
    }

    fn memory_bytes(&self) -> usize {
        let n = self.len();
        std::mem::size_of::<Self>()
            + n * (11 * std::mem::size_of::<f64>()
                + 2 * std::mem::size_of::<[f64; 9]>()
                + std::mem::size_of::<Stress>()
                + std::mem::size_of::<u32>())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_triangle_mesh_unit_cube_voxelization() {
        // Watertight unit cube [0, 1]^3 triangulated into 12 triangles.
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let tris = vec![
            [0, 2, 1], [0, 3, 2], // z=0
            [4, 5, 6], [4, 6, 7], // z=1
            [0, 1, 5], [0, 5, 4], // y=0
            [2, 3, 7], [2, 7, 6], // y=1
            [0, 4, 7], [0, 7, 3], // x=0
            [1, 2, 6], [1, 6, 5], // x=1
        ];
        let mut cloud = ParticleCloud3D::new();
        let n = cloud
            .add_closed_triangle_mesh(&verts, &tris, 0.25, 2, 1000.0, [0.0, -10.0, 0.0], 7)
            .unwrap();
        // step = 0.25 / 2 = 0.125 -> 8 x 8 x 8 = 512 exact interior particles, total mass = 1000.0 kg
        assert_eq!(n, 512);
        assert!((cloud.total_mass() - 1000.0).abs() < 1e-9);
        cloud.validate().unwrap();
    }
}
