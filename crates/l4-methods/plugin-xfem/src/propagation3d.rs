//! 3D Incremental Displacement-Controlled & Non-Planar Crack Propagation Engine (`propagation3d.rs`):
//! - Supports true incremental loading (`u_bar_k = k * delta_u`) with fracture toughness initiation
//!   threshold `K_eq >= K_Ic` (elastic ramp -> initiation -> stable propagation -> P-delta softening!)
//! - Also supports fixed-step geometric path tracking for pure Mode-I / Mixed-Mode I+II+III 3D cracks
//! - Works uniformly across ALL 3D crack topologies via `CrackSurface3D`:
//!   1. 3D through-thickness slanted/curved edge cracks
//!   2. 3D semi-elliptical surface cracks & internal penny-shaped cracks (curved non-uniform front)
//!   3. 3D non-planar twisting/kinking cracks under combined tension + Mode-III shear/torsion.

use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::sif3d::{compute_3d_front_extensions, compute_front_sifs_3d, FrontSif3D};
use crate::solver::SplitSurfaceMesh;
use crate::solver3d_general::{
    solve_xfem_3d_general, BoundaryConditions3D, CrackSurfaceOverlay3D,
};
use crate::surface3d::CrackSurface3D;
use crate::xfem3d::{ElasticMaterial3D, Mesh3D};
use crate::xfem_error;

/// Loading protocol for 3D crack propagation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LoadingProtocol3D {
    /// Incremental displacement control on `YMax`: `u_y(k) = u_start + k * u_step` (`k = 0..num_load_steps`),
    /// optionally paired with tangential shear `(u_x_ratio, u_z_ratio) * u_y(k)`.
    /// Crack stays stationary while `K_eq_max < k_ic` (elastic ramp) and propagates whenever
    /// `K_eq_max >= k_ic` (producing a real load-displacement P-delta softening curve!).
    IncrementalDisplacement {
        u_start: f64,
        u_step: f64,
        num_load_steps: usize,
        /// Material fracture toughness `K_Ic` (Pa*sqrt(m)) governing initiation & arrest.
        k_ic: f64,
        /// Optional in-plane shear displacement ratio `u_x / u_y` (Mode II).
        ux_ratio: f64,
        /// Optional anti-plane tearing displacement ratio `u_z / u_y` (Mode III twist).
        uz_ratio: f64,
        /// Max sub-advances allowed per single load step if `K_eq >= K_Ic` persists.
        max_substeps_per_load: usize,
    },
    /// Exact Griffith / LEFM quasi-static equilibrium path tracking with `K_Ic`:
    /// First emits `num_elastic_steps` linear elastic loading frames ramping `u` from
    /// `0 -> u_crit(a0)` until `K_eq == K_Ic`, then advances the 3D crack `num_growth_steps`
    /// times and scales each state by `lambda_k = k_ic / K_eq_unit(a_k)` so EVERY propagating
    /// frame satisfies `K_eq(u_k, a_k) == k_ic` exactly (tracing the true P-delta softening /
    /// snap-back equilibrium curve!).
    GriffithEquilibrium {
        k_ic: f64,
        num_elastic_steps: usize,
        num_growth_steps: usize,
        ux_ratio: f64,
        uz_ratio: f64,
    },
    /// Constant applied boundary condition with `num_growth_steps` fixed-increment crack extensions
    /// (for direct 3D path / shape-evolution verification).
    ConstantLoadSteps {
        num_growth_steps: usize,
    },
}

/// Configuration for 3D XFEM crack propagation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PropagationConfig3D {
    pub protocol: LoadingProtocol3D,
    /// Maximum front extension increment `delta_a_max` per propagation advance.
    pub step_length: f64,
    /// Radial domain-integral radius `r_q` in multiples of `h_char`.
    pub q_radius_factor: f64,
    /// Axial half-length `half_len_q` along the front in multiples of `h_char`.
    pub q_half_len_factor: f64,
    /// Non-uniform front growth exponent (`0.0` = uniform, `2.0` = Paris-like `(K_eq/K_max)^2`).
    pub growth_exponent: f64,
    /// Maximum in-plane kink angle per advance (degrees).
    pub max_kink_deg: f64,
    /// Maximum out-of-plane Mode-III twist angle per advance (degrees).
    pub max_twist_deg: f64,
    /// Enable 3D out-of-plane Mode-III helical twisting.
    pub enable_twist: bool,
    /// Gentle front curve smoothing weight `[0.0, 0.35]`.
    pub smooth_alpha: f64,
    /// Capture exterior `SplitSurfaceMesh` + internal `CrackSurfaceOverlay3D` at every recorded frame.
    pub capture_visuals: bool,
}

impl Default for PropagationConfig3D {
    fn default() -> Self {
        Self {
            protocol: LoadingProtocol3D::ConstantLoadSteps {
                num_growth_steps: 5,
            },
            step_length: 0.08,
            q_radius_factor: 2.2,
            q_half_len_factor: 1.8,
            growth_exponent: 0.0,
            max_kink_deg: 55.0,
            max_twist_deg: 35.0,
            enable_twist: true,
            smooth_alpha: 0.15,
            capture_visuals: false,
        }
    }
}

/// Recorded state at a single step of 3D incremental / propagating fracture.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropagationStepRecord3D {
    pub frame_index: usize,
    pub load_step: usize,
    pub applied_disp_y: f64,
    pub reaction_force: [f64; 3],
    pub crack_area: f64,
    pub propagated_this_step: bool,
    pub ki_avg: f64,
    pub kii_avg: f64,
    pub kiii_avg: f64,
    pub k_eq_max: f64,
    pub front_sifs: Vec<FrontSif3D>,
    pub front_polyline: Vec<[f64; 3]>,
    pub backward_error: f64,
    pub total_dofs: usize,
    pub split_mesh: Option<SplitSurfaceMesh>,
    pub crack_overlay: Option<CrackSurfaceOverlay3D>,
}

/// Complete multi-step 3D crack propagation result on a fixed unmodified `Hex8` mesh.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropagationResult3D {
    pub mesh: Mesh3D,
    pub final_surface: CrackSurface3D,
    pub steps: Vec<PropagationStepRecord3D>,
}

/// Runs multi-step 3D XFEM crack propagation (incremental displacement-controlled with `K_Ic`
/// initiation/softening OR fixed-load path tracking) on the **same fixed unmodified `Hex8` mesh**.
pub fn propagate_crack_3d(
    mesh: &Mesh3D,
    initial_surface: &CrackSurface3D,
    material: ElasticMaterial3D,
    base_bc: Option<&BoundaryConditions3D>,
    cfg: PropagationConfig3D,
) -> KernelResult<PropagationResult3D> {
    if !cfg.step_length.is_finite() || cfg.step_length <= 0.0 {
        return Err(xfem_error(
            ErrorCode::INVALID_ARGUMENT,
            "PropagationConfig3D step_length must be positive",
        ));
    }
    let h_char = mesh.h_char();
    let r_q = cfg.q_radius_factor * h_char;
    let half_len_q = cfg.q_half_len_factor * h_char;
    let margin = 1.05 * mesh.hx().min(mesh.hy());
    let domain_clamp = [
        mesh.x_min,
        mesh.x_max - margin,
        mesh.y_min + margin,
        mesh.y_max - margin,
        mesh.z_min,
        mesh.z_max,
    ];

    let mut surface = initial_surface.clone();
    let mut steps = Vec::new();
    let mut frame_index = 0usize;

    match cfg.protocol {
        LoadingProtocol3D::IncrementalDisplacement {
            u_start,
            u_step,
            num_load_steps,
            k_ic,
            ux_ratio,
            uz_ratio,
            max_substeps_per_load,
        } => {
            if k_ic <= 0.0 {
                return Err(xfem_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "IncrementalDisplacement requires k_ic > 0",
                ));
            }
            for load_step in 0..=num_load_steps {
                let u_y = u_start + (load_step as f64) * u_step;
                let bc = if ux_ratio.abs() > 1e-12 || uz_ratio.abs() > 1e-12 {
                    BoundaryConditions3D::mixed_mode_displacement_y(
                        mesh,
                        ux_ratio * u_y,
                        u_y,
                        uz_ratio * u_y,
                    )
                } else {
                    BoundaryConditions3D::displacement_tension_y(mesh, u_y)
                };

                let mut sub = 0usize;
                loop {
                    let sol = solve_xfem_3d_general(mesh, &surface, material, &bc)?;
                    let sifs = compute_front_sifs_3d(&sol, r_q, half_len_q);
                    let nf = sifs.len().max(1) as f64;
                    let ki_avg = sifs.iter().map(|s| s.ki).sum::<f64>() / nf;
                    let kii_avg = sifs.iter().map(|s| s.kii).sum::<f64>() / nf;
                    let kiii_avg = sifs.iter().map(|s| s.kiii).sum::<f64>() / nf;
                    let k_eq_max = sifs.iter().map(|s| s.k_eq).fold(0.0_f64, f64::max);

                    let should_grow = k_eq_max >= k_ic && sub < max_substeps_per_load;
                    let will_hit_boundary = surface
                        .front
                        .iter()
                        .all(|f| f.pos[0] >= mesh.lx - 1.3 * margin);

                    let split_mesh = if cfg.capture_visuals {
                        Some(sol.extract_split_surface_mesh())
                    } else {
                        None
                    };
                    let crack_overlay = if cfg.capture_visuals {
                        Some(sol.extract_crack_surface_overlay())
                    } else {
                        None
                    };

                    steps.push(PropagationStepRecord3D {
                        frame_index,
                        load_step,
                        applied_disp_y: u_y,
                        reaction_force: sol.reaction_force,
                        crack_area: surface.total_area(),
                        propagated_this_step: sub > 0,
                        ki_avg,
                        kii_avg,
                        kiii_avg,
                        k_eq_max,
                        front_sifs: sifs.clone(),
                        front_polyline: surface.front_polyline(),
                        backward_error: sol.backward_error,
                        total_dofs: sol.total_dofs,
                        split_mesh,
                        crack_overlay,
                    });
                    frame_index += 1;

                    if !should_grow || will_hit_boundary {
                        break;
                    }

                    let deltas = compute_3d_front_extensions(
                        &surface.front,
                        &sifs,
                        cfg.step_length,
                        cfg.growth_exponent,
                        cfg.max_kink_deg,
                        cfg.max_twist_deg,
                        cfg.enable_twist,
                        surface.front_closed,
                    );
                    surface.advance_front(&deltas, domain_clamp, cfg.smooth_alpha)?;
                    sub += 1;
                }
            }
        }
        LoadingProtocol3D::GriffithEquilibrium {
            k_ic,
            num_elastic_steps,
            num_growth_steps,
            ux_ratio,
            uz_ratio,
        } => {
            if k_ic <= 0.0 {
                return Err(xfem_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "GriffithEquilibrium requires k_ic > 0",
                ));
            }
            let u_unit = 1.0e-5_f64;
            let unit_bc = if ux_ratio.abs() > 1e-12 || uz_ratio.abs() > 1e-12 {
                BoundaryConditions3D::mixed_mode_displacement_y(
                    mesh,
                    ux_ratio * u_unit,
                    u_unit,
                    uz_ratio * u_unit,
                )
            } else {
                BoundaryConditions3D::displacement_tension_y(mesh, u_unit)
            };

            let scale_visuals = |mut sm: SplitSurfaceMesh,
                                 mut ov: CrackSurfaceOverlay3D,
                                 fac: f64|
             -> (SplitSurfaceMesh, CrackSurfaceOverlay3D) {
                for d in &mut sm.displacements {
                    d[0] *= fac;
                    d[1] *= fac;
                    d[2] *= fac;
                }
                for v in &mut sm.von_mises {
                    *v *= fac.abs();
                }
                for d in &mut ov.displacements {
                    d[0] *= fac;
                    d[1] *= fac;
                    d[2] *= fac;
                }
                for d in &mut ov.front_displacements {
                    d[0] *= fac;
                    d[1] *= fac;
                    d[2] *= fac;
                }
                (sm, ov)
            };

            for gstep in 0..=num_growth_steps {
                let sol = solve_xfem_3d_general(mesh, &surface, material, &unit_bc)?;
                let sifs_unit = compute_front_sifs_3d(&sol, r_q, half_len_q);
                let k_eq_unit = sifs_unit
                    .iter()
                    .map(|s| s.k_eq)
                    .fold(0.0_f64, f64::max)
                    .max(1e-12);
                let scale_crit = k_ic / k_eq_unit;

                let base_vis = if cfg.capture_visuals {
                    Some((
                        sol.extract_split_surface_mesh(),
                        sol.extract_crack_surface_overlay(),
                    ))
                } else {
                    None
                };

                // Emit pre-initiation elastic ramp frames on step 0 (K_eq < K_Ic, stationary crack!)
                if gstep == 0 && num_elastic_steps > 0 {
                    for el in 1..=num_elastic_steps {
                        let frac = (el as f64) / ((num_elastic_steps + 1) as f64);
                        let fac = scale_crit * frac;
                        let sifs_sc: Vec<FrontSif3D> = sifs_unit
                            .iter()
                            .map(|s| FrontSif3D {
                                ki: s.ki * fac,
                                kii: s.kii * fac,
                                kiii: s.kiii * fac,
                                k_eq: s.k_eq * fac,
                                ..*s
                            })
                            .collect();
                        let nf = sifs_sc.len().max(1) as f64;
                        let (sm, ov) = match &base_vis {
                            Some((s0, o0)) => {
                                let (s1, o1) = scale_visuals(s0.clone(), o0.clone(), fac);
                                (Some(s1), Some(o1))
                            }
                            None => (None, None),
                        };
                        steps.push(PropagationStepRecord3D {
                            frame_index,
                            load_step: frame_index,
                            applied_disp_y: u_unit * fac,
                            reaction_force: [
                                sol.reaction_force[0] * fac,
                                sol.reaction_force[1] * fac,
                                sol.reaction_force[2] * fac,
                            ],
                            crack_area: surface.total_area(),
                            propagated_this_step: false,
                            ki_avg: sifs_sc.iter().map(|s| s.ki).sum::<f64>() / nf,
                            kii_avg: sifs_sc.iter().map(|s| s.kii).sum::<f64>() / nf,
                            kiii_avg: sifs_sc.iter().map(|s| s.kiii).sum::<f64>() / nf,
                            k_eq_max: k_eq_unit * fac,
                            front_sifs: sifs_sc,
                            front_polyline: surface.front_polyline(),
                            backward_error: sol.backward_error,
                            total_dofs: sol.total_dofs,
                            split_mesh: sm,
                            crack_overlay: ov,
                        });
                        frame_index += 1;
                    }
                }

                // Emit exact Griffith equilibrium state where K_eq == K_Ic
                let sifs_sc: Vec<FrontSif3D> = sifs_unit
                    .iter()
                    .map(|s| FrontSif3D {
                        ki: s.ki * scale_crit,
                        kii: s.kii * scale_crit,
                        kiii: s.kiii * scale_crit,
                        k_eq: s.k_eq * scale_crit,
                        ..*s
                    })
                    .collect();
                let nf = sifs_sc.len().max(1) as f64;
                let (sm, ov) = match base_vis {
                    Some((s0, o0)) => {
                        let (s1, o1) = scale_visuals(s0, o0, scale_crit);
                        (Some(s1), Some(o1))
                    }
                    None => (None, None),
                };
                steps.push(PropagationStepRecord3D {
                    frame_index,
                    load_step: frame_index,
                    applied_disp_y: u_unit * scale_crit,
                    reaction_force: [
                        sol.reaction_force[0] * scale_crit,
                        sol.reaction_force[1] * scale_crit,
                        sol.reaction_force[2] * scale_crit,
                    ],
                    crack_area: surface.total_area(),
                    propagated_this_step: gstep > 0,
                    ki_avg: sifs_sc.iter().map(|s| s.ki).sum::<f64>() / nf,
                    kii_avg: sifs_sc.iter().map(|s| s.kii).sum::<f64>() / nf,
                    kiii_avg: sifs_sc.iter().map(|s| s.kiii).sum::<f64>() / nf,
                    k_eq_max: k_eq_unit * scale_crit,
                    front_sifs: sifs_sc,
                    front_polyline: surface.front_polyline(),
                    backward_error: sol.backward_error,
                    total_dofs: sol.total_dofs,
                    split_mesh: sm,
                    crack_overlay: ov,
                });
                frame_index += 1;

                if gstep == num_growth_steps {
                    break;
                }
                let will_hit_boundary = surface
                    .front
                    .iter()
                    .all(|f| f.pos[0] >= mesh.lx - 1.3 * margin);
                if will_hit_boundary {
                    break;
                }

                let deltas = compute_3d_front_extensions(
                    &surface.front,
                    &sifs_unit,
                    cfg.step_length,
                    cfg.growth_exponent,
                    cfg.max_kink_deg,
                    cfg.max_twist_deg,
                    cfg.enable_twist,
                    surface.front_closed,
                );
                surface.advance_front(&deltas, domain_clamp, cfg.smooth_alpha)?;
            }
        }
        LoadingProtocol3D::ConstantLoadSteps { num_growth_steps } => {
            let bc = base_bc.ok_or_else(|| {
                xfem_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "ConstantLoadSteps requires base_bc to be Some",
                )
            })?;
            for step in 0..=num_growth_steps {
                let sol = solve_xfem_3d_general(mesh, &surface, material, bc)?;
                let sifs = compute_front_sifs_3d(&sol, r_q, half_len_q);
                let nf = sifs.len().max(1) as f64;
                let ki_avg = sifs.iter().map(|s| s.ki).sum::<f64>() / nf;
                let kii_avg = sifs.iter().map(|s| s.kii).sum::<f64>() / nf;
                let kiii_avg = sifs.iter().map(|s| s.kiii).sum::<f64>() / nf;
                let k_eq_max = sifs.iter().map(|s| s.k_eq).fold(0.0_f64, f64::max);

                let split_mesh = if cfg.capture_visuals {
                    Some(sol.extract_split_surface_mesh())
                } else {
                    None
                };
                let crack_overlay = if cfg.capture_visuals {
                    Some(sol.extract_crack_surface_overlay())
                } else {
                    None
                };

                steps.push(PropagationStepRecord3D {
                    frame_index,
                    load_step: step,
                    applied_disp_y: 0.0,
                    reaction_force: sol.reaction_force,
                    crack_area: surface.total_area(),
                    propagated_this_step: step > 0,
                    ki_avg,
                    kii_avg,
                    kiii_avg,
                    k_eq_max,
                    front_sifs: sifs.clone(),
                    front_polyline: surface.front_polyline(),
                    backward_error: sol.backward_error,
                    total_dofs: sol.total_dofs,
                    split_mesh,
                    crack_overlay,
                });
                frame_index += 1;

                if step == num_growth_steps {
                    break;
                }
                let deltas = compute_3d_front_extensions(
                    &surface.front,
                    &sifs,
                    cfg.step_length,
                    cfg.growth_exponent,
                    cfg.max_kink_deg,
                    cfg.max_twist_deg,
                    cfg.enable_twist,
                    surface.front_closed,
                );
                surface.advance_front(&deltas, domain_clamp, cfg.smooth_alpha)?;
            }
        }
    }

    Ok(PropagationResult3D {
        mesh: mesh.clone(),
        final_surface: surface,
        steps,
    })
}
