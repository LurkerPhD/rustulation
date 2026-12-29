//! Prony-series isotropic linear viscoelastic constitutive model
//! (`material.prony_viscoelastic` — Abaqus `*VISCOELASTIC` / ANSYS `TB,PRONY`).
//!
//! ## Formulation
//! Relaxation shear and bulk moduli represented by $N$ Maxwell branches in parallel with an
//! equilibrium (long-term) elastic spring:
//! $$G(t) = G_\infty + \sum_{k=1}^N G_k e^{-t / \tau_k}, \qquad
//!   G_k = G_0 g_k, \quad G_\infty = G_0 \left(1 - \sum_{k=1}^N g_k\right)$$
//! $$K(t) = K_\infty + \sum_{k=1}^N K_k e^{-t / \tau_k}, \qquad
//!   K_k = K_0 k_k, \quad K_\infty = K_0 \left(1 - \sum_{k=1}^N k_k\right)$$
//!
//! ## Exact Recursive Hereditary Integral Update (Simo & Hughes 1998 §10.2)
//! Assuming constant strain rate over $[t_n, t_{n+1}]$ ($\Delta t = t_{n+1} - t_n \ge 0$):
//! $$\mathbf{q}_{k, n+1} = e^{-\Delta t / \tau_k} \mathbf{q}_{k, n}
//!   + 2 G_k \alpha_k(\Delta t) (\mathbf{e}_{n+1} - \mathbf{e}_n)$$
//! $$r_{k, n+1} = e^{-\Delta t / \tau_k} r_{k, n}
//!   + K_k \alpha_k(\Delta t) (\theta_{n+1} - \theta_n)$$
//! where $\alpha_k(\Delta t) = \frac{1 - e^{-\Delta t / \tau_k}}{\Delta t / \tau_k}$ (with smooth
//! Taylor limit $\alpha_k(0) = 1$ so instantaneous step strains at $\Delta t = 0$ are exact).
//!
//! Total stress and exact symmetric algorithmic tangent modulus:
//! $$\boldsymbol{\sigma}_{n+1} = 2 G_\infty \mathbf{e}_{n+1} + \sum_{k=1}^N \mathbf{q}_{k, n+1}
//!   + \left(K_\infty \theta_{n+1} + \sum_{k=1}^N r_{k, n+1}\right) \mathbf{I}$$
//! $$\mathbb{C}^{\text{alg}}(\Delta t) = K_{\text{alg}}(\Delta t)(\mathbf{I} \otimes \mathbf{I})
//!   + 2 G_{\text{alg}}(\Delta t)\mathbb{I}_{\text{dev}}$$
//! with $G_{\text{alg}}(\Delta t) = G_\infty + \sum_k G_k \alpha_k(\Delta t)$ and
//! $K_{\text{alg}}(\Delta t) = K_\infty + \sum_k K_k \alpha_k(\Delta t)$.
//!
//! ## SoA State Transaction Layout
//! `committed_state` is strictly read-only (`&[f64]`) with `13 + 7 * N` variables per point:
//! - `0..6`:   committed stress `[σ_xx, σ_yy, σ_zz, τ_xy, τ_yz, τ_zx]`
//! - `6..12`:  committed total engineering strain `[ε_xx, ε_yy, ε_zz, γ_xy, γ_yz, γ_zx]`
//! - `12`:     committed time `t`
//! - `13 + 7*k .. 13 + 7*k + 6`: branch `k` deviatoric viscous stress `q_k` `[xx, yy, zz, xy, yz, zx]`
//! - `13 + 7*k + 6`: branch `k` volumetric viscous stress `r_k`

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

/// Canonical plugin identifier for Prony-series linear viscoelasticity.
pub const PRONY_VISCOELASTIC_PLUGIN_ID: &str = "material.prony_viscoelastic";
/// Short plugin alias for Prony-series linear viscoelasticity.
pub const PRONY_VISCOELASTIC_PLUGIN_ALIAS: &str = "mat.prony_viscoelastic";

const DOMAIN_MATERIALS: &str = "plugin.materials";

/// Single Maxwell branch in a Prony-series viscoelastic model (Abaqus `*VISCOELASTIC`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PronyBranch {
    /// Dimensionless shear relaxation weight `g_k >= 0` (`G_k = G_0 * g_k`).
    pub g_i: f64,
    /// Dimensionless bulk relaxation weight `k_k >= 0` (`K_k = K_0 * k_k`).
    pub k_i: f64,
    /// Relaxation time constant `tau_k > 0`.
    pub tau_i: f64,
}

impl PronyBranch {
    /// Creates a purely deviatoric (shear) Maxwell branch (`k_i = 0.0`).
    pub fn shear(g_i: f64, tau_i: f64) -> Self {
        Self {
            g_i,
            k_i: 0.0,
            tau_i,
        }
    }

    /// Creates a coupled shear + bulk Maxwell branch.
    pub fn new(g_i: f64, k_i: f64, tau_i: f64) -> Self {
        Self { g_i, k_i, tau_i }
    }
}

/// Per-point state snapshot unpacked from or packed into the SoA state buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct PronyPointState {
    pub stress: Stress,
    pub total_strain: EngineeringStrain,
    pub time: f64,
    pub branch_q: Vec<[f64; 6]>,
    pub branch_r: Vec<f64>,
}

impl PronyPointState {
    /// Creates a zero-initialized state for `num_branches` Maxwell branches.
    pub fn zero(num_branches: usize) -> Self {
        Self {
            stress: Stress::ZERO,
            total_strain: EngineeringStrain::ZERO,
            time: 0.0,
            branch_q: vec![[0.0; 6]; num_branches],
            branch_r: vec![0.0; num_branches],
        }
    }
}

/// Result of single-point Prony viscoelastic hereditary update.
#[derive(Debug, Clone, PartialEq)]
pub struct PronyPointResult {
    pub stress: Stress,
    pub tangent: [f64; 36],
    pub trial_state: PronyPointState,
}

/// Isotropic Prony-series linear viscoelastic constitutive model (`material.prony_viscoelastic`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PronyViscoelastic {
    g0: f64,
    k0: f64,
    branches: Vec<PronyBranch>,
    default_dt: f64,
}

impl PronyViscoelastic {
    /// Constructs a validated Prony-series viscoelastic model from instantaneous shear modulus `G_0`,
    /// instantaneous bulk modulus `K_0`, and `N` Maxwell branches `(g_k, k_k, tau_k)`.
    ///
    /// Enforces `G_0 > 0`, `K_0 > 0`, `g_k >= 0`, `k_k >= 0`, `tau_k > 0`,
    /// `sum(g_k) < 1`, and `sum(k_k) < 1` (positive equilibrium moduli `G_inf > 0`, `K_inf > 0`).
    pub fn try_new(g0: f64, k0: f64, branches: Vec<PronyBranch>) -> KernelResult<Self> {
        if !g0.is_finite() || !k0.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "PronyViscoelastic instantaneous moduli G0 and K0 must be finite",
            ));
        }
        if g0 <= 0.0 || k0 <= 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("PronyViscoelastic requires G0 > 0 and K0 > 0, got G0={g0}, K0={k0}"),
            ));
        }
        if branches.is_empty() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                "PronyViscoelastic requires at least one Maxwell branch",
            ));
        }
        let mut sum_g = 0.0;
        let mut sum_k = 0.0;
        for (idx, b) in branches.iter().enumerate() {
            if !b.g_i.is_finite() || !b.k_i.is_finite() || !b.tau_i.is_finite() {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite PronyBranch parameter at index {idx}"),
                ));
            }
            if b.g_i < 0.0 || b.k_i < 0.0 || b.tau_i <= 0.0 {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "Invalid PronyBranch[{idx}]: g_i={}, k_i={}, tau_i={} (require g_i>=0, k_i>=0, tau_i>0)",
                        b.g_i, b.k_i, b.tau_i
                    ),
                ));
            }
            sum_g += b.g_i;
            sum_k += b.k_i;
        }
        if sum_g >= 1.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Sum of Prony shear weights sum(g_i) = {sum_g} must be < 1.0"),
            ));
        }
        if sum_k >= 1.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Sum of Prony bulk weights sum(k_i) = {sum_k} must be < 1.0"),
            ));
        }
        Ok(Self {
            g0,
            k0,
            branches,
            default_dt: 1.0,
        })
    }

    /// Constructs from instantaneous Young's modulus `E_0`, Poisson's ratio `nu_0`, and Prony branches.
    pub fn from_young_poisson(e0: f64, nu0: f64, branches: Vec<PronyBranch>) -> KernelResult<Self> {
        if !e0.is_finite() || !nu0.is_finite() {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::NonFiniteValue,
                "PronyViscoelastic E0 and nu0 must be finite",
            ));
        }
        if e0 <= 0.0 || nu0 <= -1.0 || nu0 >= 0.5 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Invalid PronyViscoelastic (E0={e0}, nu0={nu0}): require E0>0, -1<nu0<0.5"),
            ));
        }
        let g0 = e0 / (2.0 * (1.0 + nu0));
        let k0 = e0 / (3.0 * (1.0 - 2.0 * nu0));
        Self::try_new(g0, k0, branches)
    }

    /// Sets the default time increment `dt >= 0` used by `ConstitutiveModel::evaluate_batch`.
    pub fn with_default_dt(mut self, dt: f64) -> KernelResult<Self> {
        if !dt.is_finite() || dt < 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("PronyViscoelastic default_dt must be finite and >= 0, got {dt}"),
            ));
        }
        self.default_dt = dt;
        Ok(self)
    }

    /// Constructs from a parameter map accepting either `(G0, K0)` or `(E, nu)` plus indexed
    /// Prony terms `(g1, tau1, [k1])`, `(g2, tau2, [k2])`, ... and optional `dt`.
    pub fn from_params(params: &BTreeMap<String, f64>) -> KernelResult<Self> {
        let mut branches = Vec::new();
        let mut idx = 1usize;
        loop {
            let tau_opt = params
                .get(&format!("tau{idx}"))
                .or_else(|| params.get(&format!("TAU{idx}")))
                .copied();
            let g_opt = params
                .get(&format!("g{idx}"))
                .or_else(|| params.get(&format!("G{idx}")))
                .copied();
            let k_opt = params
                .get(&format!("k{idx}"))
                .or_else(|| params.get(&format!("K{idx}")))
                .copied();
            match tau_opt {
                Some(tau_i) => {
                    branches.push(PronyBranch {
                        g_i: g_opt.unwrap_or(0.0),
                        k_i: k_opt.unwrap_or(0.0),
                        tau_i,
                    });
                    idx += 1;
                }
                None => break,
            }
        }
        let mut model = if let (Some(&g0), Some(&k0)) = (
            params.get("G0").or_else(|| params.get("g0")),
            params.get("K0").or_else(|| params.get("k0")),
        ) {
            Self::try_new(g0, k0, branches)?
        } else if let (Some(&e0), Some(&nu0)) = (
            params
                .get("E0")
                .or_else(|| params.get("E"))
                .or_else(|| params.get("e")),
            params
                .get("nu0")
                .or_else(|| params.get("nu"))
                .or_else(|| params.get("NU")),
        ) {
            Self::from_young_poisson(e0, nu0, branches)?
        } else {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "{PRONY_VISCOELASTIC_PLUGIN_ID} requires (G0, K0) or (E, nu) and indexed (g1, tau1, ...)"
                ),
            ));
        };
        if let Some(&dt) = params.get("dt").or_else(|| params.get("DT")) {
            model = model.with_default_dt(dt)?;
        }
        Ok(model)
    }

    pub fn from_spec(spec: &MaterialSpec) -> KernelResult<Self> {
        match spec.model_plugin_id.as_str() {
            PRONY_VISCOELASTIC_PLUGIN_ID | PRONY_VISCOELASTIC_PLUGIN_ALIAS => {
                Self::from_params(&spec.params)
            }
            other => Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!(
                    "MaterialSpec '{}' targets '{other}', expected '{PRONY_VISCOELASTIC_PLUGIN_ID}'",
                    spec.name
                ),
            )),
        }
    }

    pub fn instantaneous_shear_modulus(&self) -> f64 {
        self.g0
    }

    pub fn instantaneous_bulk_modulus(&self) -> f64 {
        self.k0
    }

    pub fn equilibrium_shear_modulus(&self) -> f64 {
        let sum_g: f64 = self.branches.iter().map(|b| b.g_i).sum();
        self.g0 * (1.0 - sum_g)
    }

    pub fn equilibrium_bulk_modulus(&self) -> f64 {
        let sum_k: f64 = self.branches.iter().map(|b| b.k_i).sum();
        self.k0 * (1.0 - sum_k)
    }

    pub fn branches(&self) -> &[PronyBranch] {
        &self.branches
    }

    pub fn num_branches(&self) -> usize {
        self.branches.len()
    }

    pub fn default_dt(&self) -> f64 {
        self.default_dt
    }

    pub fn num_state_vars(&self) -> usize {
        13 + 7 * self.branches.len()
    }

    pub fn tangent_symmetry(&self) -> Symmetry {
        Symmetry::Symmetric
    }

    /// Exact analytical shear relaxation modulus `G(t) = G_inf + sum_k G_k * exp(-t / tau_k)`.
    pub fn shear_relaxation_modulus(&self, t: f64) -> f64 {
        let mut g = self.equilibrium_shear_modulus();
        for b in &self.branches {
            g += self.g0 * b.g_i * (-t / b.tau_i).exp();
        }
        g
    }

    /// Exact analytical bulk relaxation modulus `K(t) = K_inf + sum_k K_k * exp(-t / tau_k)`.
    pub fn bulk_relaxation_modulus(&self, t: f64) -> f64 {
        let mut k = self.equilibrium_bulk_modulus();
        for b in &self.branches {
            k += self.k0 * b.k_i * (-t / b.tau_i).exp();
        }
        k
    }

    /// Exact algorithmic shear and bulk moduli `(G_alg(dt), K_alg(dt))` for time step `dt >= 0`.
    pub fn algorithmic_moduli(&self, dt: f64) -> (f64, f64) {
        let mut g_alg = self.equilibrium_shear_modulus();
        let mut k_alg = self.equilibrium_bulk_modulus();
        for b in &self.branches {
            let alpha = prony_alpha(dt / b.tau_i);
            g_alg += self.g0 * b.g_i * alpha;
            k_alg += self.k0 * b.k_i * alpha;
        }
        (g_alg, k_alg)
    }

    /// Allocates a zero-initialized SoA state buffer for `num_points` material points.
    pub fn initial_soa_state(&self, num_points: usize) -> Vec<f64> {
        vec![0.0; self.num_state_vars() * num_points]
    }

    /// Reads one material point's viscoelastic state from a contiguous SoA buffer.
    pub fn read_soa_point(&self, buf: &[f64], point_idx: usize, num_points: usize) -> PronyPointState {
        let mut s = [0.0; 6];
        let mut e = [0.0; 6];
        for k in 0..6 {
            s[k] = buf[k * num_points + point_idx];
            e[k] = buf[(6 + k) * num_points + point_idx];
        }
        let time = buf[12 * num_points + point_idx];
        let nb = self.branches.len();
        let mut branch_q = Vec::with_capacity(nb);
        let mut branch_r = Vec::with_capacity(nb);
        for b in 0..nb {
            let base = 13 + 7 * b;
            let mut q = [0.0; 6];
            for k in 0..6 {
                q[k] = buf[(base + k) * num_points + point_idx];
            }
            let r = buf[(base + 6) * num_points + point_idx];
            branch_q.push(q);
            branch_r.push(r);
        }
        PronyPointState {
            stress: Stress(s),
            total_strain: EngineeringStrain(e),
            time,
            branch_q,
            branch_r,
        }
    }

    /// Writes one material point's viscoelastic state into a contiguous SoA buffer.
    pub fn write_soa_point(
        &self,
        buf: &mut [f64],
        point_idx: usize,
        num_points: usize,
        state: &PronyPointState,
    ) {
        for k in 0..6 {
            buf[k * num_points + point_idx] = state.stress.0[k];
            buf[(6 + k) * num_points + point_idx] = state.total_strain.0[k];
        }
        buf[12 * num_points + point_idx] = state.time;
        for b in 0..self.branches.len() {
            let base = 13 + 7 * b;
            for k in 0..6 {
                buf[(base + k) * num_points + point_idx] = state.branch_q[b][k];
            }
            buf[(base + 6) * num_points + point_idx] = state.branch_r[b];
        }
    }

    /// Evaluates single-point exact recursive Prony hereditary integral update and consistent
    /// algorithmic tangent `∂σ/∂ε^eng` for time step `dt >= 0`.
    pub fn evaluate_point(
        &self,
        mode: AnalysisMode,
        total_strain: EngineeringStrain,
        committed: &PronyPointState,
        dt: f64,
        point_index: usize,
    ) -> KernelResult<PronyPointResult> {
        validate_mode(mode)?;
        if !dt.is_finite() || dt < 0.0 {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("PronyViscoelastic dt must be finite and >= 0, got {dt}"),
            ));
        }
        if total_strain.0.iter().any(|v| !v.is_finite())
            || !committed.time.is_finite()
            || committed.total_strain.0.iter().any(|v| !v.is_finite())
            || committed.branch_q.len() != self.branches.len()
            || committed.branch_r.len() != self.branches.len()
        {
            return Err(domain_error(
                DOMAIN_MATERIALS,
                DomainErrorCode::InvalidMaterialParams,
                format!("Invalid or non-finite strain/state in PronyViscoelastic at point {point_index}"),
            ));
        }

        match mode {
            AnalysisMode::Solid3D => Ok(self.update_3d(total_strain, committed, dt)),
            AnalysisMode::PlaneStrain => {
                let eps_pe = EngineeringStrain([
                    total_strain.0[0],
                    total_strain.0[1],
                    0.0,
                    total_strain.0[3],
                    0.0,
                    0.0,
                ]);
                let mut res = self.update_3d(eps_pe, committed, dt);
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
                // The viscoelastic update is strictly affine in ε_{n+1} for fixed committed state and dt,
                // so σ_zz(ε_zz) = σ_zz(0) + C_22^alg * ε_zz = 0 solves in one exact closed-form step!
                let eps_zero_z = EngineeringStrain([
                    total_strain.0[0],
                    total_strain.0[1],
                    0.0,
                    total_strain.0[3],
                    0.0,
                    0.0,
                ]);
                let probe = self.update_3d(eps_zero_z, committed, dt);
                let c22 = probe.tangent[6 * 2 + 2];
                let ezz = -probe.stress.0[2] / c22;
                let eps_ps = EngineeringStrain([
                    total_strain.0[0],
                    total_strain.0[1],
                    ezz,
                    total_strain.0[3],
                    0.0,
                    0.0,
                ]);
                let mut res = self.update_3d(eps_ps, committed, dt);
                res.stress.0[2] = 0.0;
                res.stress.0[4] = 0.0;
                res.stress.0[5] = 0.0;
                res.trial_state.stress = res.stress;

                // Exact static condensation of C^alg:
                let mut d_ps = [0.0; 36];
                for &i in &[0usize, 1, 3] {
                    for &j in &[0usize, 1, 3] {
                        d_ps[6 * i + j] = res.tangent[6 * i + j]
                            - (res.tangent[6 * i + 2] * res.tangent[6 * 2 + j]) / c22;
                    }
                }
                res.tangent = d_ps;
                Ok(res)
            }
        }
    }

    fn update_3d(
        &self,
        total_strain: EngineeringStrain,
        committed: &PronyPointState,
        dt: f64,
    ) -> PronyPointResult {
        // Volumetric and deviatoric strain (tensor shear = 0.5 * engineering shear).
        let theta_new = total_strain.volumetric();
        let theta_old = committed.total_strain.volumetric();
        let d_theta = theta_new - theta_old;

        let e_new = deviatoric_strain_tensor(total_strain);
        let e_old = deviatoric_strain_tensor(committed.total_strain);
        let mut de = [0.0; 6];
        for k in 0..6 {
            de[k] = e_new[k] - e_old[k];
        }

        let g_inf = self.equilibrium_shear_modulus();
        let k_inf = self.equilibrium_bulk_modulus();

        let mut s_dev = [0.0; 6];
        for k in 0..6 {
            s_dev[k] = 2.0 * g_inf * e_new[k];
        }
        let mut p_vol = k_inf * theta_new;

        let nb = self.branches.len();
        let mut new_q = Vec::with_capacity(nb);
        let mut new_r = Vec::with_capacity(nb);

        let mut g_alg = g_inf;
        let mut k_alg = k_inf;

        for (idx, b) in self.branches.iter().enumerate() {
            let x = dt / b.tau_i;
            let decay = (-x).exp();
            let alpha = prony_alpha(x);
            let gk = self.g0 * b.g_i;
            let kk = self.k0 * b.k_i;

            let mut qk = [0.0; 6];
            for k in 0..6 {
                qk[k] = decay * committed.branch_q[idx][k] + 2.0 * gk * alpha * de[k];
                s_dev[k] += qk[k];
            }
            let rk = decay * committed.branch_r[idx] + kk * alpha * d_theta;
            p_vol += rk;

            new_q.push(qk);
            new_r.push(rk);

            g_alg += gk * alpha;
            k_alg += kk * alpha;
        }

        let stress = Stress([
            s_dev[0] + p_vol,
            s_dev[1] + p_vol,
            s_dev[2] + p_vol,
            s_dev[3],
            s_dev[4],
            s_dev[5],
        ]);

        let lam_alg = k_alg - (2.0 / 3.0) * g_alg;
        let c11 = lam_alg + 2.0 * g_alg;
        let tangent = [
            c11, lam_alg, lam_alg, 0.0, 0.0, 0.0,
            lam_alg, c11, lam_alg, 0.0, 0.0, 0.0,
            lam_alg, lam_alg, c11, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, g_alg, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, g_alg, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, g_alg,
        ];

        PronyPointResult {
            stress,
            tangent,
            trial_state: PronyPointState {
                stress,
                total_strain,
                time: committed.time + dt,
                branch_q: new_q,
                branch_r: new_r,
            },
        }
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
                    "PronyViscoelastic stress length {} != strains length {n}",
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
                        "PronyViscoelastic tangent length {} != strains length {n}",
                        tangents.len()
                    ),
                ));
            }
        }
        let expected_state_len = self.num_state_vars() * n;
        if let Some(committed) = input.committed_state {
            if committed.len() != expected_state_len {
                return Err(domain_error(
                    DOMAIN_MATERIALS,
                    DomainErrorCode::InvalidMaterialParams,
                    format!(
                        "PronyViscoelastic committed_state length {} != {expected_state_len}",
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
                        "PronyViscoelastic trial_state length {} != {expected_state_len}",
                        trial.len()
                    ),
                ));
            }
        }

        let zero_state = PronyPointState::zero(self.branches.len());
        for idx in 0..n {
            let committed = match input.committed_state {
                Some(buf) => self.read_soa_point(buf, idx, n),
                None => zero_state.clone(),
            };
            let res = self.evaluate_point(input.mode, input.strains[idx], &committed, dt, idx)?;
            output.stresses[idx] = res.stress;
            if let Some(tangents) = output.tangents.as_deref_mut() {
                tangents[idx] = res.tangent;
            }
            if let Some(trial_buf) = output.trial_state.as_deref_mut() {
                self.write_soa_point(trial_buf, idx, n, &res.trial_state);
            }
        }
        Ok(())
    }
}

impl ConstitutiveModel for PronyViscoelastic {
    fn id(&self) -> &str {
        PRONY_VISCOELASTIC_PLUGIN_ID
    }

    fn state_layout(&self) -> MaterialStateLayout {
        let mut names = vec![
            "stress_xx".to_string(),
            "stress_yy".to_string(),
            "stress_zz".to_string(),
            "stress_xy".to_string(),
            "stress_yz".to_string(),
            "stress_zx".to_string(),
            "strain_xx".to_string(),
            "strain_yy".to_string(),
            "strain_zz".to_string(),
            "strain_xy".to_string(),
            "strain_yz".to_string(),
            "strain_zx".to_string(),
            "time".to_string(),
        ];
        for b in 0..self.branches.len() {
            for comp in ["xx", "yy", "zz", "xy", "yz", "zx"] {
                names.push(format!("prony_q{b}_{comp}"));
            }
            names.push(format!("prony_r{b}"));
        }
        MaterialStateLayout { var_names: names }
    }

    fn evaluate_batch(
        &self,
        input: &ConstitutiveBatchInput<'_>,
        output: &mut ConstitutiveBatchOutput<'_>,
    ) -> KernelResult<()> {
        self.evaluate_batch_with_dt(input, self.default_dt, output)
    }
}

/// Evaluates `alpha(x) = (1 - exp(-x)) / x` with cancellation-free precision for all `x >= 0`.
#[inline]
fn prony_alpha(x: f64) -> f64 {
    if x <= 1e-8 {
        // Exact Taylor expansion: 1 - x/2 + x^2/6 - x^3/24
        1.0 - 0.5 * x + (x * x) / 6.0 - (x * x * x) / 24.0
    } else {
        -((-x).exp_m1()) / x
    }
}

/// Returns the deviatoric strain tensor components `[e_xx, e_yy, e_zz, e_xy, e_yz, e_zx]`
/// (true tensor shear `e_ij = 0.5 * gamma_ij`).
#[inline]
fn deviatoric_strain_tensor(eps: EngineeringStrain) -> [f64; 6] {
    let mean = eps.volumetric() / 3.0;
    [
        eps.0[0] - mean,
        eps.0[1] - mean,
        eps.0[2] - mean,
        0.5 * eps.0[3],
        0.5 * eps.0[4],
        0.5 * eps.0[5],
    ]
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

/// Static `PluginDescriptor` for `material.prony_viscoelastic`.
pub fn prony_viscoelastic_plugin_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        PRONY_VISCOELASTIC_PLUGIN_ID,
        "material",
        crate::crate_version(),
        "Isotropic Prony-series linear viscoelastic model (Abaqus *VISCOELASTIC / ANSYS TB,PRONY) with exact hereditary integral update",
    );
    desc.provides = vec![
        "material".to_string(),
        "constitutive_model".to_string(),
        "viscoelastic".to_string(),
        PRONY_VISCOELASTIC_PLUGIN_ID.to_string(),
    ];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Prony-Series Linear Viscoelastic Parameters",
        "type": "object",
        "additionalProperties": true,
        "properties": {
            "G0": { "type": "number", "exclusiveMinimum": 0.0 },
            "K0": { "type": "number", "exclusiveMinimum": 0.0 },
            "E": { "type": "number", "exclusiveMinimum": 0.0 },
            "nu": { "type": "number", "exclusiveMinimum": -1.0, "exclusiveMaximum": 0.5 },
            "g1": { "type": "number", "minimum": 0.0, "exclusiveMaximum": 1.0 },
            "k1": { "type": "number", "minimum": 0.0, "exclusiveMaximum": 1.0 },
            "tau1": { "type": "number", "exclusiveMinimum": 0.0 },
            "dt": { "type": "number", "minimum": 0.0 }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}
