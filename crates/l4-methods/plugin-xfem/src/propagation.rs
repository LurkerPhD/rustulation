//! Multi-step quasi-static 2D XFEM crack propagation on a **fixed unmodified background mesh**
//! (zero remeshing!) driven by the Domain Interaction Integral (`K_I, K_II`) and Erdogan-Sih
//! maximum hoop stress kink criterion.

use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::level_set::{Crack2D, Mesh2D};
use crate::sif::compute_sif_2d;
use crate::solver::{
    solve_xfem_2d, BoundaryConditions2D, ElasticMaterial2D, SplitSurfaceMesh, XfemConfig2D,
};
use crate::xfem_error;

/// Configuration for multi-step quasi-static XFEM crack propagation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PropagationConfig {
    /// Number of crack extension steps to execute (produces `num_steps + 1` solved states).
    pub num_steps: usize,
    /// Fixed crack increment length `delta_a` per step.
    pub step_length: f64,
    /// Interaction integral `q`-radius in multiples of `mesh.h_char()`.
    pub q_radius_factor: f64,
    /// XFEM enrichment configuration.
    pub xfem_cfg: XfemConfig2D,
    /// Maximum allowed kink angle magnitude per step (degrees).
    pub max_kink_deg: f64,
    /// Whether to extract a crack-split surface mesh at every propagation step (for visualization).
    pub capture_split_meshes: bool,
}

impl Default for PropagationConfig {
    fn default() -> Self {
        Self {
            num_steps: 8,
            step_length: 0.05,
            q_radius_factor: 2.5,
            xfem_cfg: XfemConfig2D::default(),
            max_kink_deg: 75.0,
            capture_split_meshes: false,
        }
    }
}

/// Recorded state and fracture metrics at a single propagation step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropagationStepRecord {
    pub step: usize,
    pub tip_pos: [f64; 2],
    pub crack_length: f64,
    pub tip_angle_deg: f64,
    pub ki: f64,
    pub kii: f64,
    pub theta_c_deg: f64,
    pub min_cod: f64,
    pub max_cod: f64,
    pub num_heaviside_nodes: usize,
    pub num_tip_nodes: usize,
    pub backward_error: f64,
    pub crack_polyline: Vec<[f64; 2]>,
    pub split_mesh: Option<SplitSurfaceMesh>,
}

/// Complete multi-step crack propagation result on a fixed unmodified background mesh.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropagationResult {
    pub mesh: Mesh2D,
    pub final_crack: Crack2D,
    pub steps: Vec<PropagationStepRecord>,
}

/// Runs multi-step quasi-static XFEM crack propagation advancing the end tip of `initial_crack`
/// on the **same fixed background mesh** (`mesh`) with zero remeshing!
pub fn propagate_crack_2d(
    mesh: &Mesh2D,
    initial_crack: &Crack2D,
    material: ElasticMaterial2D,
    bc: &BoundaryConditions2D,
    cfg: PropagationConfig,
) -> KernelResult<PropagationResult> {
    if !initial_crack.end_is_tip {
        return Err(xfem_error(
            ErrorCode::INVALID_ARGUMENT,
            "propagate_crack_2d requires initial_crack.end_is_tip == true",
        ));
    }
    if !cfg.step_length.is_finite() || cfg.step_length <= 0.0 {
        return Err(xfem_error(
            ErrorCode::INVALID_ARGUMENT,
            "PropagationConfig step_length must be positive",
        ));
    }

    let mut crack = initial_crack.clone();
    let mut steps = Vec::with_capacity(cfg.num_steps + 1);
    let margin = 1.5 * mesh.h_char();

    for step in 0..=cfg.num_steps {
        let sol = solve_xfem_2d(mesh, &crack, material, bc, cfg.xfem_cfg)?;
        // Advance the end tip (last entry in `tips`)
        let tip_idx = sol.enrichment.tips.len() - 1;
        let tip = sol.enrichment.tips[tip_idx];
        let q_radius = cfg.q_radius_factor * mesh.local_h_at(tip.pos);
        let sif = compute_sif_2d(&sol, tip_idx, q_radius);

        let cod_samples = sol.crack_opening_profile(24);
        let min_cod = cod_samples
            .iter()
            .map(|c| c.delta_un)
            .fold(f64::INFINITY, f64::min);
        let max_cod = cod_samples
            .iter()
            .map(|c| c.delta_un)
            .fold(f64::NEG_INFINITY, f64::max);

        let split_mesh = if cfg.capture_split_meshes {
            Some(sol.extract_split_mesh())
        } else {
            None
        };

        steps.push(PropagationStepRecord {
            step,
            tip_pos: tip.pos,
            crack_length: crack.total_length(),
            tip_angle_deg: tip.angle_rad.to_degrees(),
            ki: sif.ki,
            kii: sif.kii,
            theta_c_deg: sif.theta_c_deg,
            min_cod,
            max_cod,
            num_heaviside_nodes: sol.enrichment.heaviside_nodes.len(),
            num_tip_nodes: sol.enrichment.tip_nodes.len(),
            backward_error: sol.backward_error,
            crack_polyline: crack.points.clone(),
            split_mesh,
        });

        if step == cfg.num_steps {
            break;
        }

        let kink_deg = sif.theta_c_deg.clamp(-cfg.max_kink_deg, cfg.max_kink_deg);
        let new_angle = tip.angle_rad + kink_deg.to_radians();
        let next_tip = [
            tip.pos[0] + cfg.step_length * new_angle.cos(),
            tip.pos[1] + cfg.step_length * new_angle.sin(),
        ];

        // Stop cleanly if crack reaches an outer boundary or breaks into an internal hole
        if mesh.locate_elem(next_tip).is_none()
            || next_tip[0] >= mesh.x_max - margin
            || next_tip[0] <= mesh.x_min + margin
            || next_tip[1] >= mesh.y_max - margin
            || next_tip[1] <= mesh.y_min + margin
        {
            break;
        }

        crack.extend_end_tip(next_tip)?;
    }

    Ok(PropagationResult {
        mesh: mesh.clone(),
        final_crack: crack,
        steps,
    })
}
