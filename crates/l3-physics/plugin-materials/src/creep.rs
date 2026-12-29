//! Norton-Bailey power-law creep constitutive model (`material.norton_bailey_creep` —
//! Abaqus `*CREEP, LAW=TIME` / `LAW=STRAIN` and ANSYS `TB,CREEP`).
//!
//! ## Formulation
//! Equivalent creep strain rate:
//! - **Time-Hardening** (`CreepHardeningLaw::TimeHardening`):
//!   $$\dot{\bar{\varepsilon}}_{cr} = A \, q^n \, t^m$$
//!   integrated implicitly in von Mises stress $q_{n+1}$ and analytically in $t^m$ over $[t_n, t_{n+1}]$:
//!   $$\Delta \bar{\varepsilon}_{cr}(q_{n+1}) = \frac{A}{m + 1} q_{n+1}^n \left(t_{n+1}^{m+1} - t_n^{m+1}\right)$$
//! - **Strain-Hardening** (`CreepHardeningLaw::StrainHardening`):
//!   $$\dot{\bar{\varepsilon}}_{cr} = \left(A \, q^n \, \left[(m+1)\bar{\varepsilon}_{cr}\right]^m\right)^{\frac{1}{m+1}}$$
//!   integrated implicitly in $q_{n+1}$ and analytically in $\bar{\varepsilon}_{cr}^m$:
//!   $$\Delta \bar{\varepsilon}_{cr}(q_{n+1}) = \frac{1}{m+1} \left[\left((m+1)\bar{\varepsilon}_{cr, n}\right)^{\frac{1}{m+1}} + \left(A q_{n+1}^n\right)^{\frac{1}{m+1}} \Delta t\right]^{m+1} - \bar{\varepsilon}_{cr, n}$$
//!
//! Both formulations are singularity-free at $t = 0$ and $\bar{\varepsilon}_{cr} = 0$ for $-1 < m \le 0$,
//! and reproduce the exact analytical constant-stress creep law $\bar{\varepsilon}_{cr}(t) = \frac{A}{m+1} \sigma^n t^{m+1}$.
//!
//! ## Implicit Backward-Euler Radial Return & Consistent Elastoviscoplastic Tangent
//! Scalar radial-return equation for $q = q_{n+1} \in (0, q_{\text{tr}}]$:
//! $$R(q) = q + 3 G \, \Delta \bar{\varepsilon}_{cr}(q) - q_{\text{tr}} = 0$$
//! Exact symmetric consistent elastoviscoplastic tangent:
//! $$\mathbb{C}^{\text{alg}} = K (\mathbf{I} \otimes \mathbf{I}) + 2 G \theta \, \mathbb{I}_{\text{dev}}
//!   + 2 G \left(\frac{1}{1 + 3 G \eta} - \theta\right) (\hat{\mathbf{n}} \otimes \hat{\mathbf{n}})$$
//! where $\theta = q / q_{\text{tr}}$, $\eta = d(\Delta \bar{\varepsilon}_{cr})/dq$, and
//! $\hat{\mathbf{n}} = \mathbf{s}_{\text{tr}} / \|\mathbf{s}_{\text{tr}}\|$.
//!
//! ## SoA State Transaction Layout (20 variables per point)
//! - `0..6`:   committed stress
//! - `6..12`:  committed total engineering strain
//! - `12..18`: committed creep engineering strain `ε_cr`
//! - `18`:     committed equivalent creep strain `ε̄_cr >= 0`
//! - `19`:     committed creep time `t >= 0`

use std::collections::BTreeMap;

use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, MaterialSpec, MaterialStateLayout, Stress,
};
use kernel::plugin::{CommSideEffect, PluginDescriptor, PluginLifecycle, Symmetry, ThreadSafety};
use kernel::telemetry::KernelResult;
use kits::diagnostics::{domain_error, DomainErrorCode};
use serde::{Deserialize, Serialize};
use serde_json::json;

/// Canonical plugin identifier for Norton-Bailey power-law creep.
pub const NORTON_BAILEY_CREEP_PLUGIN_ID: &str = "material.norton_bailey_creep";
/// Short plugin alias for Norton-Bailey power-law creep.
pub const NORTON_BAILEY_CREEP_PLUGIN_ALIAS: &str = "mat.norton_bailey_creep";

/// Number of SoA history variables stored per material point.
pub const NORTON_BAILEY_NUM_STATE_VARS: usize = 20;

const DOMAIN_MATERIALS: &str = "plugin.materials";

const STATE_VAR_NAMES: [&str; NORTON_BAILEY_NUM_STATE_VARS] = [
    "stress_xx",
    "stress_yy",
    "stress_zz",
    "stress_xy",
    "stress_yz",
    "stress_zx",
    "strain_xx",
    "strain_yy",
    "strain_zz",
    "strain_xy",
    "strain_yz",
    "strain_zx",
    "eps_cr_xx",
    "eps_cr_yy",
    "eps_cr_zz",
    "eps_cr_xy",
    "eps_cr_yz",
    "eps_cr_zx",
    "eq_creep_strain",
    "time",
];

/// Hardening formulation for Norton-Bailey power-law creep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CreepHardeningLaw {
    /// Time-hardening form (`*CREEP, LAW=TIME`): `d(eps_cr)/dt = A * q^n * t^m`.
    TimeHardening,
    /// Strain-hardening form (`*CREEP, LAW=STRAIN`):
    /// `d(eps_cr)/dt = (A * q^n * ((m + 1) * eps_cr)^m)^(1 / (m + 1))`.
    StrainHardening,
}

/// Per-point state snapshot unpacked from or packed into the SoA state buffer.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct NortonBaileyPointState {
    pub stress: Stress,
    pub total_strain: EngineeringStrain,
    pub creep_strain: EngineeringStrain,
    pub eq_creep_strain: f64,
    pub time: f64,
}

/// Result of single-point implicit radial-return Norton-Bailey creep evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NortonBaileyPointResult {
    pub stress: Stress,
    pub tangent: [f64; 36],
    pub trial_state: NortonBaileyPointState,
    pub delta_eq_creep: f64,
}

/// Norton-Bailey power-law elastoviscoplastic creep model (`material.norton_bailey_creep`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NortonBaileyCreep {
    e: f64,
    nu: f64,
    a: f64,
    n: f64,
    m: f64,
    law: CreepHardeningLaw,
    default_dt: f64,
}

impl NortonBaileyCreep {
    /// Constructs a validated Norton-Bailey creep model.
    ///
    /// Enforces finite `E > 0`, `-1 < nu < 0.5`, `A > 0`, `n > 0`, and `m > -1.0`.
    pub fn try_new(
        e: f64,
        nu: f64,
        a: f64,
        n: f64,
        m: f64,
        law: CreepHardeningLaw,
    ) -> KernelResult<Self> {
        for (name, val) in [("E", e), ("nu", nu), ("A", a), ("n", n), ("m", m)] {
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("NortonBaileyCreep parameter '{name}' must be finite"),
                )
                .with_context_str("param", name));
            }
        }
        if e <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Young's modulus E must be > 0, got {e}"),
            ));
        }
        if nu <= -1.0 || nu >= 0.5 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Poisson's ratio nu must satisfy -1 < nu < 0.5, got {nu}"),
            ));
        }
        if a <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Creep coefficient A must be > 0, got {a}"),
            ));
        }
        if n <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Creep stress exponent n must be > 0, got {n}"),
            ));
        }
        if m <= -1.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Creep time exponent m must be > -1.0, got {m}"),
            ));
        }
        Ok(Self {
            e,
            nu,
            a,
            n,
            m,
            law,
            default_dt: 1.0,
        })
    }

    /// Sets the default time increment `dt >= 0` used by `ConstitutiveModel::evaluate_batch`.
    pub fn with_default_dt(mut self, dt: f64) -> KernelResult<Self> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("NortonBaileyCreep default_dt must be finite and >= 0, got {dt}"),
            ));
        }
        self.default_dt = dt;
        Ok(self)
    }

    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let get_req = |keys: &[&str], label: &str| -> KernelResult<f64> {
            for &k in keys {
                if let Some(&v) = params.get(k) {
                    return Ok(v);
                }
            }
            Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Missing required parameter '{label}' for {NORTON_BAILEY_CREEP_PLUGIN_ID}"),
            ))
        };
        let e = get_req(&["E", "e"], "E")?;
        let nu = get_req(&["nu", "NU"], "nu")?;
        let a = get_req(&["A", "a", "creep_a"], "A")?;
        let n = get_req(&["n", "N", "creep_n"], "n")?;
        let m = params
            .get("m")
            .or_else(|| params.get("M"))
            .or_else(|| params.get("creep_m"))
            .copied()
            .unwrap_or(0.0);
        let law = match params.get("strain_hardening").copied().unwrap_or(0.0) {
            v if v > 0.5 => CreepHardeningLaw::StrainHardening,
            _ => CreepHardeningLaw::TimeHardening,
        };
        let mut model = Self::try_new(e, nu, a, n, m, law)?;
        if let Some(&dt) = params.get("dt").or_else(|| params.get("DT")) {
            model = model.with_default_dt(dt)?;
        }
        Ok(model)
    }

    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        match spec.model_plugin_id.as_str() {
            NORTON_BAILEY_CREEP_PLUGIN_ID | NORTON_BAILEY_CREEP_PLUGIN_ALIAS => {
                Self::from_params(&spec.params)
            }
            other => Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets '{other}', expected '{NORTON_BAILEY_CREEP_PLUGIN_ID}'",
                    spec.name
                ),
            )),
        }
    }

    #[inline]
    pub fn youngs_modulus(&self) -> f64 {
        self.e
    }

    #[inline]
    pub fn poissons_ratio(&self) -> f64 {
        self.nu
    }

    #[inline]
    pub fn shear_modulus(&self) -> f64 {
        self.e / (2.0 * (1.0 + self.nu))
    }

    #[inline]
    pub fn bulk_modulus(&self) -> f64 {
        self.e / (3.0 * (1.0 - 2.0 * self.nu))
    }

    #[inline]
    pub fn lame_lambda(&self) -> f64 {
        self.e * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu))
    }

    #[inline]
    pub fn creep_a(&self) -> f64 {
        self.a
    }

    #[inline]
    pub fn creep_n(&self) -> f64 {
        self.n
    }

    #[inline]
    pub fn creep_m(&self) -> f64 {
        self.m
    }

    #[inline]
    pub fn hardening_law(&self) -> CreepHardeningLaw {
        self.law
    }

    #[inline]
    pub fn default_dt(&self) -> f64 {
        self.default_dt
    }

    #[inline]
    pub fn tangent_symmetry(&self) -> Symmetry {
        Symmetry::Symmetric
    }

    /// Exact analytical constant-stress equivalent creep strain `eps_cr(t) = A / (m + 1) * q^n * t^(m + 1)`.
    pub fn analytical_constant_stress_creep_strain(&self, sigma_eq: f64, t: f64) -> f64 {
        (self.a / (self.m + 1.0)) * sigma_eq.powf(self.n) * t.powf(self.m + 1.0)
    }

    /// Allocates a zero-initialized SoA state buffer for `num_points` material points.
    pub fn initial_soa_state(num_points: usize) -> Vec<f64> {
        vec![0.0; NORTON_BAILEY_NUM_STATE_VARS * num_points]
    }

    #[inline]
    pub fn read_soa_point(
        buf: &[f64],
        point_idx: usize,
        num_points: usize,
    ) -> NortonBaileyPointState {
        let mut s = [0.0; 6];
        let mut e_tot = [0.0; 6];
        let mut e_cr = [0.0; 6];
        for k in 0..6 {
            s[k] = buf[k * num_points + point_idx];
            e_tot[k] = buf[(6 + k) * num_points + point_idx];
            e_cr[k] = buf[(12 + k) * num_points + point_idx];
        }
        NortonBaileyPointState {
            stress: Stress(s),
            total_strain: EngineeringStrain(e_tot),
            creep_strain: EngineeringStrain(e_cr),
            eq_creep_strain: buf[18 * num_points + point_idx],
            time: buf[19 * num_points + point_idx],
        }
    }

    #[inline]
    pub fn write_soa_point(
        buf: &mut [f64],
        point_idx: usize,
        num_points: usize,
        state: &NortonBaileyPointState,
    ) {
        for k in 0..6 {
            buf[k * num_points + point_idx] = state.stress.0[k];
            buf[(6 + k) * num_points + point_idx] = state.total_strain.0[k];
            buf[(12 + k) * num_points + point_idx] = state.creep_strain.0[k];
        }
        buf[18 * num_points + point_idx] = state.eq_creep_strain;
        buf[19 * num_points + point_idx] = state.time;
    }

    #[inline]
    fn elastic_tangent_3d(&self) -> [f64; 36] {
        let g = self.shear_modulus();
        let lam = self.lame_lambda();
        let c11 = lam + 2.0 * g;
        [
            c11, lam, lam, 0.0, 0.0, 0.0,
            lam, c11, lam, 0.0, 0.0, 0.0,
            lam, lam, c11, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, g,   0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, g,   0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, g,
        ]
    }

    /// Evaluates `(delta_eps_cr(q), d(delta_eps_cr)/dq)` for `q > 0` and `dt > 0`.
    #[inline]
    fn creep_increment_and_deriv(
        &self,
        q: f64,
        t_n: f64,
        eq_cr_n: f64,
        dt: f64,
    ) -> (f64, f64) {
        let mp1 = self.m + 1.0;
        match self.law {
            CreepHardeningLaw::TimeHardening => {
                let t_np1 = t_n + dt;
                let phi = (t_np1.powf(mp1) - t_n.powf(mp1)) / mp1;
                let qn_m1 = q.powf(self.n - 1.0);
                let qn = qn_m1 * q;
                let d_eq = self.a * phi * qn;
                let d_eq_dq = self.a * phi * self.n * qn_m1;
                (d_eq, d_eq_dq)
            }
            CreepHardeningLaw::StrainHardening => {
                let inv_mp1 = 1.0 / mp1;
                let u0 = if eq_cr_n > 0.0 {
                    (mp1 * eq_cr_n).powf(inv_mp1)
                } else {
                    0.0
                };
                let v = (self.a * q.powf(self.n)).powf(inv_mp1) * dt;
                let u = u0 + v;
                let d_eq = (u.powf(mp1) / mp1 - eq_cr_n).max(0.0);
                let d_eq_dq = (self.n * inv_mp1) * u.powf(self.m) * (v / q);
                (d_eq, d_eq_dq)
            }
        }
    }

    /// Evaluates single-point implicit radial-return Norton-Bailey creep update and exact
    /// consistent elastoviscoplastic tangent `∂σ/∂ε^eng`.
    pub fn evaluate_point(
        &self,
        mode: AnalysisMode,
        total_strain: EngineeringStrain,
        committed: &NortonBaileyPointState,
        dt: f64,
        point_index: usize,
    ) -> KernelResult<NortonBaileyPointResult> {
        validate_mode(mode)?;
        if !dt.is_finite() || dt < 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("NortonBaileyCreep dt must be finite and >= 0, got {dt}"),
            ));
        }
        if total_strain.0.iter().any(|v| !v.is_finite())
            || committed.creep_strain.0.iter().any(|v| !v.is_finite())
            || !committed.eq_creep_strain.is_finite()
            || committed.eq_creep_strain < -1e-15
            || !committed.time.is_finite()
            || committed.time < -1e-15
        {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                format!("Invalid or non-finite strain/state in NortonBaileyCreep at point {point_index}"),
            ));
        }

        match mode {
            AnalysisMode::Solid3D => self.return_map_3d(total_strain, committed, dt, point_index),
            AnalysisMode::PlaneStrain => {
                let eps_pe = EngineeringStrain([
                    total_strain.0[0],
                    total_strain.0[1],
                    0.0,
                    total_strain.0[3],
                    0.0,
                    0.0,
                ]);
                let mut res = self.return_map_3d(eps_pe, committed, dt, point_index)?;
                let mut d_pe = [0.0; 36];
                for &r in &[0usize, 1, 2, 3] {
                    for &c in &[0usize, 1, 3] {
                        d_pe[6 * r + c] = res.tangent[6 * r + c];
                    }
                }
                res.tangent = d_pe;
                Ok(res)
            }
            AnalysisMode::PlaneStress { .. } => {
                self.return_map_plane_stress(total_strain, committed, dt, point_index)
            }
        }
    }

    fn return_map_3d(
        &self,
        total_strain: EngineeringStrain,
        committed: &NortonBaileyPointState,
        dt: f64,
        point_index: usize,
    ) -> KernelResult<NortonBaileyPointResult> {
        let g = self.shear_modulus();
        let bulk = self.bulk_modulus();
        let lam = self.lame_lambda();
        let c11 = lam + 2.0 * g;

        let t_n = committed.time.max(0.0);
        let eq_cr_n = committed.eq_creep_strain.max(0.0);

        let mut ee = [0.0; 6];
        for k in 0..6 {
            ee[k] = total_strain.0[k] - committed.creep_strain.0[k];
        }
        let s_tr_full = [
            c11 * ee[0] + lam * (ee[1] + ee[2]),
            c11 * ee[1] + lam * (ee[0] + ee[2]),
            c11 * ee[2] + lam * (ee[0] + ee[1]),
            g * ee[3],
            g * ee[4],
            g * ee[5],
        ];
        let p_tr = (s_tr_full[0] + s_tr_full[1] + s_tr_full[2]) / 3.0;
        let dev_tr = [
            s_tr_full[0] - p_tr,
            s_tr_full[1] - p_tr,
            s_tr_full[2] - p_tr,
            s_tr_full[3],
            s_tr_full[4],
            s_tr_full[5],
        ];
        let dev_norm_sq = dev_tr[0] * dev_tr[0]
            + dev_tr[1] * dev_tr[1]
            + dev_tr[2] * dev_tr[2]
            + 2.0 * (dev_tr[3] * dev_tr[3] + dev_tr[4] * dev_tr[4] + dev_tr[5] * dev_tr[5]);
        let dev_norm = dev_norm_sq.sqrt();
        let q_tr = (1.5_f64 * dev_norm_sq).sqrt();

        // Zero time increment or hydrostatic / zero deviatoric trial stress -> purely elastic step.
        if dt == 0.0 || q_tr <= 1e-30 * self.e {
            let stress = Stress(s_tr_full);
            return Ok(NortonBaileyPointResult {
                stress,
                tangent: self.elastic_tangent_3d(),
                trial_state: NortonBaileyPointState {
                    stress,
                    total_strain,
                    creep_strain: committed.creep_strain,
                    eq_creep_strain: eq_cr_n,
                    time: t_n + dt,
                },
                delta_eq_creep: 0.0,
            });
        }

        // Solve strictly monotone scalar equation: R(q) = q + 3 G * Δε_cr(q) - q_tr = 0 on (0, q_tr].
        let mut lo = 0.0_f64;
        let mut hi = q_tr;
        let mut q = q_tr;
        let tol = 1e-13 * q_tr.max(1e-30);
        let mut converged = false;

        for _iter in 0..80 {
            let (d_eq, d_eq_dq) = self.creep_increment_and_deriv(q, t_n, eq_cr_n, dt);
            let res = q + 3.0 * g * d_eq - q_tr;
            if res.abs() <= tol || (hi - lo) <= 1e-14 * q_tr {
                converged = true;
                break;
            }
            if res > 0.0 {
                hi = hi.min(q);
            } else {
                lo = lo.max(q);
            }
            let jac = 1.0 + 3.0 * g * d_eq_dq;
            let cand = if jac.is_finite() && jac > 0.0 {
                q - res / jac
            } else {
                0.5 * (lo + hi)
            };
            // Safeguard strictly inside open bracket (lo, hi).
            if cand > lo && cand < hi && cand.is_finite() {
                q = cand;
            } else {
                q = 0.5 * (lo + hi);
            }
        }

        if !converged {
            let (d_eq, _) = self.creep_increment_and_deriv(q, t_n, eq_cr_n, dt);
            let final_res = (q + 3.0 * g * d_eq - q_tr).abs();
            if final_res > 1e-9 * q_tr {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::ReturnMappingDiverged,
                    format!(
                        "NortonBaileyCreep scalar return mapping failed at point {point_index} (|R|={final_res}, q_tr={q_tr})"
                    ),
                ));
            }
        }

        let (d_eq, eta) = self.creep_increment_and_deriv(q, t_n, eq_cr_n, dt);
        let theta = q / q_tr;
        let stress = Stress([
            p_tr + theta * dev_tr[0],
            p_tr + theta * dev_tr[1],
            p_tr + theta * dev_tr[2],
            theta * dev_tr[3],
            theta * dev_tr[4],
            theta * dev_tr[5],
        ]);

        // Engineering creep strain increment (engineering shear = 2 * tensor shear).
        let flow_fac = 1.5 * d_eq / q_tr;
        let mut ecr_new = committed.creep_strain.0;
        ecr_new[0] += flow_fac * dev_tr[0];
        ecr_new[1] += flow_fac * dev_tr[1];
        ecr_new[2] += flow_fac * dev_tr[2];
        ecr_new[3] += 2.0 * flow_fac * dev_tr[3];
        ecr_new[4] += 2.0 * flow_fac * dev_tr[4];
        ecr_new[5] += 2.0 * flow_fac * dev_tr[5];

        // Exact consistent symmetric elastoviscoplastic tangent:
        // C_alg = K (I ⊗ I) + 2 G θ I_dev + 2 G (1 / (1 + 3 G η) - θ) (n̂ ⊗ n̂)
        let n_hat = [
            dev_tr[0] / dev_norm,
            dev_tr[1] / dev_norm,
            dev_tr[2] / dev_norm,
            dev_tr[3] / dev_norm,
            dev_tr[4] / dev_norm,
            dev_tr[5] / dev_norm,
        ];
        let p_dev = deviatoric_proj_voigt();
        let two_g_theta = 2.0 * g * theta;
        let coeff_nn = 2.0 * g * (1.0 / (1.0 + 3.0 * g * eta) - theta);

        let mut tangent = [0.0; 36];
        for i in 0..6 {
            for j in 0..6 {
                let vol = if i < 3 && j < 3 { bulk } else { 0.0 };
                tangent[6 * i + j] =
                    vol + two_g_theta * p_dev[6 * i + j] + coeff_nn * n_hat[i] * n_hat[j];
            }
        }

        Ok(NortonBaileyPointResult {
            stress,
            tangent,
            trial_state: NortonBaileyPointState {
                stress,
                total_strain,
                creep_strain: EngineeringStrain(ecr_new),
                eq_creep_strain: eq_cr_n + d_eq,
                time: t_n + dt,
            },
            delta_eq_creep: d_eq,
        })
    }

    /// Nested scalar Newton solver enforcing `σ_zz = 0` for `PlaneStress` + exact static condensation.
    fn return_map_plane_stress(
        &self,
        total_strain: EngineeringStrain,
        committed: &NortonBaileyPointState,
        dt: f64,
        point_index: usize,
    ) -> KernelResult<NortonBaileyPointResult> {
        let exx = total_strain.0[0];
        let eyy = total_strain.0[1];
        let gxy = total_strain.0[3];

        let mut ezz = committed.creep_strain.0[2]
            - (self.nu / (1.0 - self.nu))
                * ((exx - committed.creep_strain.0[0]) + (eyy - committed.creep_strain.0[1]));

        let scale = 1.0_f64.max(self.e * (exx.abs() + eyy.abs() + gxy.abs() + 1e-6));
        let tol = 1e-13 * scale;
        const MAX_ITERS: usize = 40;
        let mut last_res = f64::INFINITY;

        for _iter in 0..MAX_ITERS {
            let eps_cand = EngineeringStrain([exx, eyy, ezz, gxy, 0.0, 0.0]);
            let r3d = self.return_map_3d(eps_cand, committed, dt, point_index)?;
            let s_zz = r3d.stress.0[2];
            last_res = s_zz.abs();

            if last_res <= tol {
                let c22 = r3d.tangent[6 * 2 + 2];
                if !c22.is_finite() || c22.abs() <= 1e-14 * self.e {
                    return Err(domain_error(
                        DOMAIN_MATERIALS,
                        DomainErrorCode::ReturnMappingDiverged,
                        format!("PlaneStress NortonBaileyCreep singular C_22 ({c22}) at point {point_index}"),
                    ));
                }
                let mut c_ps = [0.0; 36];
                for &i in &[0usize, 1, 3] {
                    for &j in &[0usize, 1, 3] {
                        c_ps[6 * i + j] = r3d.tangent[6 * i + j]
                            - (r3d.tangent[6 * i + 2] * r3d.tangent[6 * 2 + j]) / c22;
                    }
                }
                let mut s_out = r3d.stress;
                s_out.0[2] = 0.0;
                s_out.0[4] = 0.0;
                s_out.0[5] = 0.0;
                let mut st_out = r3d.trial_state;
                st_out.stress = s_out;
                return Ok(NortonBaileyPointResult {
                    stress: s_out,
                    tangent: c_ps,
                    trial_state: st_out,
                    delta_eq_creep: r3d.delta_eq_creep,
                });
            }

            let ds_dezz = r3d.tangent[6 * 2 + 2];
            if !ds_dezz.is_finite() || ds_dezz.abs() <= 1e-14 * self.e {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::ReturnMappingDiverged,
                    format!(
                        "PlaneStress NortonBaileyCreep singular d(sigma_zz)/d(eps_zz) ({ds_dezz}) at point {point_index}"
                    ),
                ));
            }
            let step = -s_zz / ds_dezz;
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ls in 0..8 {
                let cand = ezz + alpha * step;
                let cand_res = self
                    .return_map_3d(
                        EngineeringStrain([exx, eyy, cand, gxy, 0.0, 0.0]),
                        committed,
                        dt,
                        point_index,
                    )?
                    .stress
                    .0[2]
                    .abs();
                if cand_res < last_res || cand_res <= tol {
                    ezz = cand;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                ezz += alpha * step;
            }
        }

        Err(domain_error(
            DOMAIN_MATERIALS,
            DomainErrorCode::ReturnMappingDiverged,
            format!(
                "PlaneStress NortonBaileyCreep failed to converge in {MAX_ITERS} iterations at point {point_index} (|sigma_zz|={last_res})"
            ),
        ))
    }

    /// Evaluates a SoA batch with explicit time step `dt >= 0`.
    pub fn evaluate_batch_with_dt(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        dt: f64,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        validate_mode(input.mode)?;
        let n = input.strains.len();
        if output.stresses.len() != n {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "NortonBaileyCreep stress length {} != strains length {n}",
                    output.stresses.len()
                ),
            ));
        }
        if let Some(tangents) = output.tangents.as_deref() {
            if tangents.len() != n {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "NortonBaileyCreep tangent length {} != strains length {n}",
                        tangents.len()
                    ),
                ));
            }
        }
        let expected_state_len = NORTON_BAILEY_NUM_STATE_VARS * n;
        if let Some(committed) = input.committed_state {
            if committed.len() != expected_state_len {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "NortonBaileyCreep committed_state length {} != {expected_state_len}",
                        committed.len()
                    ),
                ));
            }
        }
        if let Some(trial) = output.trial_state.as_deref() {
            if trial.len() != expected_state_len {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "NortonBaileyCreep trial_state length {} != {expected_state_len}",
                        trial.len()
                    ),
                ));
            }
        }

        for idx in 0..n {
            let committed = match input.committed_state {
                Some(buf) => Self::read_soa_point(buf, idx, n),
                None => NortonBaileyPointState::default(),
            };
            let res = self.evaluate_point(input.mode, input.strains[idx], &committed, dt, idx)?;
            output.stresses[idx] = res.stress;
            if let Some(tangents) = output.tangents.as_deref_mut() {
                tangents[idx] = res.tangent;
            }
            if let Some(trial_buf) = output.trial_state.as_deref_mut() {
                Self::write_soa_point(trial_buf, idx, n, &res.trial_state);
            }
        }
        Ok(())
    }
}

impl ConstitutiveModel for NortonBaileyCreep {
    fn id(&self) -> &str {
        NORTON_BAILEY_CREEP_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        MaterialStateLayout {
            var_names: STATE_VAR_NAMES.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        self.evaluate_batch_with_dt(input, self.default_dt, output)
    }
}

#[inline]
fn deviatoric_proj_voigt() -> [f64; 36] {
    let mut p = [0.0; 36];
    let two_thirds = 2.0 / 3.0;
    let neg_third = -1.0 / 3.0;
    p[0] = two_thirds;
    p[1] = neg_third;
    p[2] = neg_third;
    p[6] = neg_third;
    p[7] = two_thirds;
    p[8] = neg_third;
    p[12] = neg_third;
    p[13] = neg_third;
    p[14] = two_thirds;
    p[21] = 0.5;
    p[28] = 0.5;
    p[35] = 0.5;
    p
}

fn validate_mode(mode: AnalysisMode) -> KernelResult<()> {
    if let AnalysisMode::PlaneStress { thickness } = mode {
        if !thickness.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "PlaneStress thickness must be finite",
            ));
        }
        if thickness <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("PlaneStress thickness must be strictly positive, got {thickness}"),
            ));
        }
    }
    Ok(())
}

/// Static `PluginDescriptor` for `material.norton_bailey_creep`.
pub fn norton_bailey_creep_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        NORTON_BAILEY_CREEP_PLUGIN_ID,
        "material",
        crate::crate_version(),
        "Norton-Bailey power-law creep model (Abaqus *CREEP / ANSYS TB,CREEP) with implicit radial-return update and consistent tangent",
    );
    desc.provides = vec![
        "material".to_string(),
        "constitutive_model".to_string(),
        "creep".to_string(),
        NORTON_BAILEY_CREEP_PLUGIN_ID.to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Norton-Bailey Power-Law Creep Parameters",
        "type": "object",
        "required": ["E", "nu", "A", "n"],
        "additionalProperties": true,
        "properties": {
            "E": { "type": "number", "exclusiveMinimum": 0.0 },
            "nu": { "type": "number", "exclusiveMinimum": -1.0, "exclusiveMaximum": 0.5 },
            "A": { "type": "number", "exclusiveMinimum": 0.0 },
            "n": { "type": "number", "exclusiveMinimum": 0.0 },
            "m": { "type": "number", "exclusiveMinimum": -1.0, "default": 0.0 },
            "strain_hardening": { "type": "number", "default": 0.0 },
            "dt": { "type": "number", "minimum": 0.0, "default": 1.0 }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}
