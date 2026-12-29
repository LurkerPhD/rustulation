//! Cell-centered Finite Volume discretization of steady and transient scalar Convection-Diffusion:
//! `∂(ρ φ)/∂t + ∇ · (u φ) - ∇ · (Γ ∇φ) = S`
//!
//! Features:
//! - Orthogonal + over-relaxed non-orthogonal diffusion flux (`Γ |S_f|² / (S_f · d_PN)`)
//! - First-order Upwind and second-order Central Differencing convection schemes
//! - Dirichlet (`FixedValue`), Neumann (`FixedGradient` / `ZeroGradient`), and 2D `Empty` patches
//! - Green-Gauss cell-centered gradient reconstruction `∇φ_c = (1 / V_c) Σ_f φ_f S_f`
//! - Exact discrete boundary flux conservation audit

use std::collections::BTreeMap;

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::fvm_error;
use crate::mesh::{vec3_add, vec3_dot, vec3_norm, vec3_scale, vec3_sub, FvMesh};

/// Face convection interpolation scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvectionScheme {
    /// First-order upwind (strictly M-matrix / bounded & oscillation-free at any Peclét number).
    Upwind,
    /// Second-order linear/central differencing (`O(h^2)` accuracy on smooth solutions).
    Central,
}

/// Boundary condition applied on a named FVM boundary patch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BoundaryCondition {
    /// Dirichlet value `φ = value`.
    FixedValue { value: f64 },
    /// Neumann outward normal gradient `∂φ/∂n = gradient`.
    FixedGradient { gradient: f64 },
    /// Homogeneous Neumann `∂φ/∂n = 0` (outflow / insulated wall / symmetry).
    ZeroGradient,
    /// 2D extruded empty front/back patch (contributes zero flux).
    Empty,
}

/// Optional implicit backward-Euler transient term `(ρ V_c / Δt) (φ^{n+1} - φ^n)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransientTerm {
    pub dt: f64,
    pub rho: f64,
    pub phi_old: Vec<f64>,
}

/// Complete physical specification for cell-centered scalar Convection-Diffusion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScalarTransportSpec {
    /// Uniform advective velocity vector `u` (used when `face_fluxes` is `None`).
    pub velocity: [f64; 3],
    /// Optional explicit face volume fluxes `F_f = u_f · S_f` (length `mesh.num_faces()`).
    pub face_fluxes: Option<Vec<f64>>,
    /// Scalar diffusivity `Γ > 0`.
    pub diffusivity: f64,
    /// Volumetric source `S_c` per cell (length `mesh.num_cells()` or empty for zero source).
    pub source: Vec<f64>,
    /// Convection discretization scheme (`Upwind` or `Central`).
    pub scheme: ConvectionScheme,
    /// Boundary condition assigned per named boundary patch.
    pub boundaries: BTreeMap<String, BoundaryCondition>,
    /// Optional per-face Dirichlet override values (for spatially-varying analytical BCs).
    pub boundary_face_values: BTreeMap<usize, f64>,
    /// Optional backward-Euler transient term.
    pub transient: Option<TransientTerm>,
}

impl ScalarTransportSpec {
    pub fn steady_diffusion(diffusivity: f64) -> Self {
        Self {
            velocity: [0.0, 0.0, 0.0],
            face_fluxes: None,
            diffusivity,
            source: Vec::new(),
            scheme: ConvectionScheme::Central,
            boundaries: BTreeMap::new(),
            boundary_face_values: BTreeMap::new(),
            transient: None,
        }
    }

    pub fn validate(&self, mesh: &FvMesh) -> KernelResult<()> {
        if !self.diffusivity.is_finite() || self.diffusivity < 0.0 {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Diffusivity must be finite and >= 0, got {}", self.diffusivity),
            ));
        }
        if !self.velocity.iter().all(|v| v.is_finite()) {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                "Velocity vector must be finite",
            ));
        }
        if let Some(fluxes) = &self.face_fluxes {
            if fluxes.len() != mesh.num_faces() {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "face_fluxes length {} != mesh.num_faces() {}",
                        fluxes.len(),
                        mesh.num_faces()
                    ),
                ));
            }
        }
        if !self.source.is_empty() && self.source.len() != mesh.num_cells() {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "source length {} != mesh.num_cells() {}",
                    self.source.len(),
                    mesh.num_cells()
                ),
            ));
        }
        if let Some(tr) = &self.transient {
            if !tr.dt.is_finite() || tr.dt <= 0.0 || !tr.rho.is_finite() || tr.rho <= 0.0 {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "TransientTerm dt and rho must be finite and > 0",
                ));
            }
            if tr.phi_old.len() != mesh.num_cells() {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "TransientTerm phi_old length {} != mesh.num_cells() {}",
                        tr.phi_old.len(),
                        mesh.num_cells()
                    ),
                ));
            }
        }
        Ok(())
    }

    #[inline]
    pub fn face_flux(&self, mesh: &FvMesh, face_idx: usize) -> f64 {
        if let Some(fluxes) = &self.face_fluxes {
            fluxes[face_idx]
        } else {
            vec3_dot(self.velocity, mesh.face_areas[face_idx])
        }
    }

    pub(crate) fn resolved_patch_bc(&self, patch_name: &str, patch_is_empty: bool) -> BoundaryCondition {
        if let Some(&bc) = self.boundaries.get(patch_name) {
            bc
        } else if patch_is_empty {
            BoundaryCondition::Empty
        } else {
            BoundaryCondition::ZeroGradient
        }
    }
}

/// Assembled cell-centered FVM linear system `A * phi = rhs`.
#[derive(Debug, Clone)]
pub struct AssembledFvSystem {
    pub matrix: CscMatrix,
    pub rhs: Vec<f64>,
}

/// Discrete conservation audit comparing total net boundary flux against total integrated source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FluxBalanceReport {
    pub total_boundary_flux: f64,
    pub total_source_integral: f64,
    pub imbalance: f64,
    pub patch_fluxes: BTreeMap<String, f64>,
}

/// Computes geometric interpolation weight `g_f = |x_N - x_f| / |x_N - x_P|` (`φ_f = g_f φ_P + (1 - g_f) φ_N`).
#[inline]
fn internal_face_weight(mesh: &FvMesh, f: usize) -> f64 {
    let xp = mesh.cell_centers[mesh.owner[f]];
    let xn = mesh.cell_centers[mesh.neighbour[f]];
    let xf = mesh.face_centers[f];
    let d_pn = vec3_norm(vec3_sub(xn, xp));
    if d_pn <= 1e-30 {
        return 0.5;
    }
    let d_nf = vec3_norm(vec3_sub(xn, xf));
    (d_nf / d_pn).clamp(0.0, 1.0)
}

/// Over-relaxed orthogonal/non-orthogonal decomposition of face area vector `S_f = E_f + T_f`
/// along displacement vector `d`. Returns `(orthogonal_coeff = |S_f|² / (S_f · d), T_f)`.
#[inline]
fn over_relaxed_decomposition(sf: [f64; 3], d: [f64; 3]) -> KernelResult<(f64, [f64; 3])> {
    let s_dot_d = vec3_dot(sf, d);
    if !s_dot_d.is_finite() || s_dot_d <= 1e-30 {
        return Err(fvm_error(
            ErrorCode::NUMERICAL_FAILURE,
            format!("Invalid face geometry: S_f · d = {s_dot_d} <= 0"),
        ));
    }
    let s_sq = vec3_dot(sf, sf);
    let coeff = s_sq / s_dot_d;
    let ef = vec3_scale(d, coeff);
    let tf = vec3_sub(sf, ef);
    Ok((coeff, tf))
}

/// Assembles the cell-centered Finite Volume linear system `A * phi = rhs` into a validated
/// `kernel::data_plane::CscMatrix` (`MatrixStorage::General`).
///
/// When `prev_grad` is supplied, adds explicit non-orthogonal diffusion deferred correction
/// `Γ (∇φ)_f · T_f` to `rhs` (zero on orthogonal Cartesian meshes where `T_f == 0`).
pub fn assemble_scalar_transport(
    mesh: &FvMesh,
    spec: &ScalarTransportSpec,
    prev_grad: Option<&[[f64; 3]]>,
) -> KernelResult<AssembledFvSystem> {
    spec.validate(mesh)?;
    let n_cells = mesh.num_cells();
    let n_internal = mesh.num_internal_faces();
    let gamma = spec.diffusivity;

    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(n_cells + 4 * n_internal);
    let mut rhs = vec![0.0; n_cells];

    // 1. Volumetric source term: ∫ S dV = S_c * V_c
    if !spec.source.is_empty() {
        for c in 0..n_cells {
            rhs[c] += spec.source[c] * mesh.cell_volumes[c];
        }
    }

    // 2. Optional backward-Euler transient term: (ρ V_c / Δt) (φ_c - φ_c^old)
    if let Some(tr) = &spec.transient {
        for c in 0..n_cells {
            let coeff = tr.rho * mesh.cell_volumes[c] / tr.dt;
            triplets.push((c, c, coeff));
            rhs[c] += coeff * tr.phi_old[c];
        }
    }

    // 3. Internal faces: owner P -> neighbour N
    for f in 0..n_internal {
        let p = mesh.owner[f];
        let n = mesh.neighbour[f];
        let sf = mesh.face_areas[f];
        let d = vec3_sub(mesh.cell_centers[n], mesh.cell_centers[p]);

        // Diffusion: -Γ (∇φ)_f · S_f = D_f (φ_P - φ_N) - Γ (∇φ)_f · T_f
        let (orth_geom, tf) = over_relaxed_decomposition(sf, d)?;
        let d_f = gamma * orth_geom;
        if d_f != 0.0 {
            triplets.push((p, p, d_f));
            triplets.push((p, n, -d_f));
            triplets.push((n, p, -d_f));
            triplets.push((n, n, d_f));
        }

        if let Some(grads) = prev_grad {
            if vec3_norm(tf) > 1e-14 * mesh.face_area_mags[f] && gamma > 0.0 {
                let gf = internal_face_weight(mesh, f);
                let grad_f = vec3_add(vec3_scale(grads[p], gf), vec3_scale(grads[n], 1.0 - gf));
                let q_nonorth = gamma * vec3_dot(grad_f, tf);
                rhs[p] += q_nonorth;
                rhs[n] -= q_nonorth;
            }
        }

        // Convection: F_f * φ_f (out of P, into N)
        let flux = spec.face_flux(mesh, f);
        if flux != 0.0 {
            match spec.scheme {
                ConvectionScheme::Upwind => {
                    if flux >= 0.0 {
                        triplets.push((p, p, flux));
                        triplets.push((n, p, -flux));
                    } else {
                        triplets.push((p, n, flux));
                        triplets.push((n, n, -flux));
                    }
                }
                ConvectionScheme::Central => {
                    let gf = internal_face_weight(mesh, f);
                    let w_p = flux * gf;
                    let w_n = flux * (1.0 - gf);
                    triplets.push((p, p, w_p));
                    triplets.push((p, n, w_n));
                    triplets.push((n, p, -w_p));
                    triplets.push((n, n, -w_n));
                }
            }
        }
    }

    // 4. Boundary patches
    for patch in mesh.boundary_patches.values() {
        let bc = spec.resolved_patch_bc(&patch.name, patch.is_empty_patch());
        if matches!(bc, BoundaryCondition::Empty) {
            continue;
        }
        for f in patch.face_range() {
            let p = mesh.owner[f];
            let sf = mesh.face_areas[f];
            let sf_mag = mesh.face_area_mags[f];
            let d_b = vec3_sub(mesh.face_centers[f], mesh.cell_centers[p]);
            let flux = spec.face_flux(mesh, f);

            match bc {
                BoundaryCondition::Empty => {}
                BoundaryCondition::FixedValue { value } => {
                    let phi_b = spec
                        .boundary_face_values
                        .get(&f)
                        .copied()
                        .unwrap_or(value);

                    // Diffusion: D_b (φ_P - φ_b) - Γ (∇φ)_P · T_b
                    let (orth_geom, tf) = over_relaxed_decomposition(sf, d_b)?;
                    let d_b_coeff = gamma * orth_geom;
                    if d_b_coeff != 0.0 {
                        triplets.push((p, p, d_b_coeff));
                        rhs[p] += d_b_coeff * phi_b;
                    }
                    if let Some(grads) = prev_grad {
                        if vec3_norm(tf) > 1e-14 * sf_mag && gamma > 0.0 {
                            rhs[p] += gamma * vec3_dot(grads[p], tf);
                        }
                    }

                    // Convection: Upwind uses cell value φ_P on outflow (flux > 0) to guarantee
                    // an M-matrix (discrete maximum principle) at arbitrarily high Peclét numbers,
                    // and boundary value φ_b on inflow (flux < 0). Central always uses φ_b.
                    if flux != 0.0 {
                        match spec.scheme {
                            ConvectionScheme::Upwind if flux > 0.0 => {
                                triplets.push((p, p, flux));
                            }
                            _ => {
                                rhs[p] -= flux * phi_b;
                            }
                        }
                    }
                }
                BoundaryCondition::FixedGradient { gradient } => {
                    // Diffusion: outward diffusive flux = -Γ * (∂φ/∂n) * |S_f| -> RHS += Γ * g * |S_f|
                    rhs[p] += gamma * gradient * sf_mag;
                    // Convection: φ_b = φ_P + gradient * (d_b · n_hat)
                    if flux != 0.0 {
                        let n_hat = vec3_scale(sf, 1.0 / sf_mag);
                        let dn = vec3_dot(d_b, n_hat);
                        triplets.push((p, p, flux));
                        rhs[p] -= flux * gradient * dn;
                    }
                }
                BoundaryCondition::ZeroGradient => {
                    // Zero diffusive flux; convective flux uses φ_b = φ_P.
                    if flux != 0.0 {
                        triplets.push((p, p, flux));
                    }
                }
            }
        }
    }

    let matrix = CscMatrix::from_triplets(n_cells, n_cells, MatrixStorage::General, &triplets)?;
    Ok(AssembledFvSystem { matrix, rhs })
}

/// Green-Gauss cell-centered gradient reconstruction:
/// `∇φ_c = (1 / V_c) Σ_{f ∈ ∂V_c} φ_f S_f^{out}`.
pub fn green_gauss_gradient(
    mesh: &FvMesh,
    phi: &[f64],
    boundaries: &BTreeMap<String, BoundaryCondition>,
    boundary_face_values: &BTreeMap<usize, f64>,
) -> Vec<[f64; 3]> {
    let n_cells = mesh.num_cells();
    let n_internal = mesh.num_internal_faces();
    let mut grad = vec![[0.0; 3]; n_cells];

    for f in 0..n_internal {
        let p = mesh.owner[f];
        let n = mesh.neighbour[f];
        let gf = internal_face_weight(mesh, f);
        let phi_f = gf * phi[p] + (1.0 - gf) * phi[n];
        let contrib = vec3_scale(mesh.face_areas[f], phi_f);
        grad[p] = vec3_add(grad[p], contrib);
        grad[n] = vec3_sub(grad[n], contrib);
    }

    for patch in mesh.boundary_patches.values() {
        let bc = boundaries.get(&patch.name).copied().unwrap_or_else(|| {
            if patch.is_empty_patch() {
                BoundaryCondition::Empty
            } else {
                BoundaryCondition::ZeroGradient
            }
        });
        if matches!(bc, BoundaryCondition::Empty) {
            continue;
        }
        for f in patch.face_range() {
            let p = mesh.owner[f];
            let sf = mesh.face_areas[f];
            let sf_mag = mesh.face_area_mags[f];
            let phi_f = match bc {
                BoundaryCondition::Empty => continue,
                BoundaryCondition::FixedValue { value } => {
                    boundary_face_values.get(&f).copied().unwrap_or(value)
                }
                BoundaryCondition::FixedGradient { gradient } => {
                    let d_b = vec3_sub(mesh.face_centers[f], mesh.cell_centers[p]);
                    let n_hat = vec3_scale(sf, 1.0 / sf_mag);
                    phi[p] + gradient * vec3_dot(d_b, n_hat)
                }
                BoundaryCondition::ZeroGradient => phi[p],
            };
            grad[p] = vec3_add(grad[p], vec3_scale(sf, phi_f));
        }
    }

    for c in 0..n_cells {
        grad[c] = vec3_scale(grad[c], 1.0 / mesh.cell_volumes[c]);
    }
    grad
}

/// Computes the exact discrete net boundary flux and compares it to the total integrated source
/// (including transient accumulation if active) to verify strict FVM conservation.
pub fn compute_flux_balance(
    mesh: &FvMesh,
    spec: &ScalarTransportSpec,
    phi: &[f64],
    prev_grad: Option<&[[f64; 3]]>,
) -> FluxBalanceReport {
    let gamma = spec.diffusivity;
    let mut patch_fluxes = BTreeMap::new();
    let mut total_boundary_flux = 0.0;

    for patch in mesh.boundary_patches.values() {
        let bc = spec.resolved_patch_bc(&patch.name, patch.is_empty_patch());
        if matches!(bc, BoundaryCondition::Empty) {
            continue;
        }
        let mut patch_sum = 0.0;
        for f in patch.face_range() {
            let p = mesh.owner[f];
            let sf = mesh.face_areas[f];
            let sf_mag = mesh.face_area_mags[f];
            let d_b = vec3_sub(mesh.face_centers[f], mesh.cell_centers[p]);
            let flux = spec.face_flux(mesh, f);

            let net_f = match bc {
                BoundaryCondition::Empty => 0.0,
                BoundaryCondition::FixedValue { value } => {
                    let phi_b = spec
                        .boundary_face_values
                        .get(&f)
                        .copied()
                        .unwrap_or(value);
                    let (orth_geom, tf) =
                        over_relaxed_decomposition(sf, d_b).unwrap_or((0.0, [0.0; 3]));
                    let q_diff_orth = gamma * orth_geom * (phi[p] - phi_b);
                    let q_diff_nonorth = if let Some(grads) = prev_grad {
                        if vec3_norm(tf) > 1e-14 * sf_mag && gamma > 0.0 {
                            -gamma * vec3_dot(grads[p], tf)
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    let q_conv = match spec.scheme {
                        ConvectionScheme::Upwind if flux > 0.0 => flux * phi[p],
                        _ => flux * phi_b,
                    };
                    q_conv + q_diff_orth + q_diff_nonorth
                }
                BoundaryCondition::FixedGradient { gradient } => {
                    let n_hat = vec3_scale(sf, 1.0 / sf_mag);
                    let dn = vec3_dot(d_b, n_hat);
                    let phi_b = phi[p] + gradient * dn;
                    flux * phi_b - gamma * gradient * sf_mag
                }
                BoundaryCondition::ZeroGradient => flux * phi[p],
            };
            patch_sum += net_f;
        }
        total_boundary_flux += patch_sum;
        patch_fluxes.insert(patch.name.clone(), patch_sum);
    }

    let mut total_source_integral = 0.0;
    if !spec.source.is_empty() {
        for c in 0..mesh.num_cells() {
            total_source_integral += spec.source[c] * mesh.cell_volumes[c];
        }
    }
    if let Some(tr) = &spec.transient {
        for c in 0..mesh.num_cells() {
            total_source_integral -=
                (tr.rho * mesh.cell_volumes[c] / tr.dt) * (phi[c] - tr.phi_old[c]);
        }
    }

    FluxBalanceReport {
        total_boundary_flux,
        total_source_integral,
        imbalance: (total_boundary_flux - total_source_integral).abs(),
        patch_fluxes,
    }
}
