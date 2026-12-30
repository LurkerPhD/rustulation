//! L1 `kernel::operator::OperatorRegistry` micro-operators for `plugin-xfem`:
//! - `xfem.solve_crack` (`XfemSolveCrackOperator`)
//! - `xfem.propagate_crack` (`XfemPropagateCrackOperator`)
//!
//! Operates directly over L1 `StateBag` using zero-copy `Arc` `StateArtifact`s with ZERO
//! dependency on `control`, `fem-ir`, or any sibling L4 numerical method plugin.

use std::any::Any;
use std::sync::Arc;

use kernel::operator::{OperatorContext, OperatorRegistry, WorkflowOperator};
use kernel::state_bag::StateArtifact;
use kernel::telemetry::KernelResult;
use serde_json::{json, Value};

use crate::level_set::{Crack2D, Mesh2D};
use crate::propagation::{propagate_crack_2d, PropagationConfig, PropagationResult};
use crate::sif::{compute_sif_2d, SifResult2D};
use crate::solver::{
    solve_xfem_2d, BoundaryConditions2D, ElasticMaterial2D, PlaneMode, XfemConfig2D,
    XfemSolution2D,
};

/// Canonical `OperatorRegistry` identifier for 2D XFEM crack solve + SIF extraction.
pub const OP_XFEM_SOLVE_CRACK: &str = "xfem.solve_crack";
/// Canonical `OperatorRegistry` identifier for multi-step 2D XFEM crack propagation.
pub const OP_XFEM_PROPAGATE_CRACK: &str = "xfem.propagate_crack";

/// Canonical `StateBag` slots for XFEM case inputs and results.
pub const SLOT_XFEM_CASE: &str = "xfem.crack.case";
pub const SLOT_XFEM_RESULT: &str = "xfem.crack.result";
pub const SLOT_XFEM_PROPAGATION_CASE: &str = "xfem.propagation.case";
pub const SLOT_XFEM_PROPAGATION_RESULT: &str = "xfem.propagation.result";

/// Input artifact stored in `StateBag` for `xfem.solve_crack`.
#[derive(Debug, Clone)]
pub struct XfemCrackCaseArtifact {
    pub mesh: Mesh2D,
    pub crack: Crack2D,
    pub material: ElasticMaterial2D,
    pub bc: BoundaryConditions2D,
    pub cfg: XfemConfig2D,
    pub q_radius_factor: f64,
}

impl StateArtifact for XfemCrackCaseArtifact {
    fn type_tag(&self) -> &'static str {
        "xfem.crack_case"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.crack.points.len() * std::mem::size_of::<[f64; 2]>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Output artifact stored in `StateBag` by `xfem.solve_crack`.
#[derive(Debug, Clone)]
pub struct XfemCrackResultArtifact {
    pub solution: XfemSolution2D,
    pub sifs: Vec<SifResult2D>,
}

impl StateArtifact for XfemCrackResultArtifact {
    fn type_tag(&self) -> &'static str {
        "xfem.crack_result"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.solution.u.len() * std::mem::size_of::<f64>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Input artifact stored in `StateBag` for `xfem.propagate_crack`.
#[derive(Debug, Clone)]
pub struct XfemPropagationCaseArtifact {
    pub mesh: Mesh2D,
    pub initial_crack: Crack2D,
    pub material: ElasticMaterial2D,
    pub bc: BoundaryConditions2D,
    pub config: PropagationConfig,
}

impl StateArtifact for XfemPropagationCaseArtifact {
    fn type_tag(&self) -> &'static str {
        "xfem.propagation_case"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.initial_crack.points.len() * std::mem::size_of::<[f64; 2]>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Output artifact stored in `StateBag` by `xfem.propagate_crack`.
#[derive(Debug, Clone)]
pub struct XfemPropagationResultArtifact {
    pub result: PropagationResult,
}

impl StateArtifact for XfemPropagationResultArtifact {
    fn type_tag(&self) -> &'static str {
        "xfem.propagation_result"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.result.steps.len() * 256
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Pure-Rust L1 `WorkflowOperator` for 2D XFEM crack elasticity + Domain `M`-integral (`xfem.solve_crack`).
#[derive(Debug, Default)]
pub struct XfemSolveCrackOperator;

impl WorkflowOperator for XfemSolveCrackOperator {
    fn op_id(&self) -> &str {
        OP_XFEM_SOLVE_CRACK
    }

    fn version(&self) -> &str {
        crate::crate_version()
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let case_slot = ctx
            .inputs
            .get("case")
            .map(String::as_str)
            .unwrap_or(SLOT_XFEM_CASE);
        let result_slot = ctx
            .outputs
            .get("result")
            .map(String::as_str)
            .unwrap_or(SLOT_XFEM_RESULT);

        let case = if let Some(art) = ctx.state_bag.get::<XfemCrackCaseArtifact>(case_slot) {
            art.clone()
        } else {
            // Standalone JSON parameter fallback: SENT plate under uniaxial tension
            let width = ctx.params.get("width").and_then(Value::as_f64).unwrap_or(1.0);
            let height = ctx.params.get("height").and_then(Value::as_f64).unwrap_or(2.0);
            let nx = ctx.params.get("nx").and_then(Value::as_u64).unwrap_or(20) as usize;
            let ny = ctx.params.get("ny").and_then(Value::as_u64).unwrap_or(40) as usize;
            let a = ctx
                .params
                .get("crack_length")
                .and_then(Value::as_f64)
                .unwrap_or(0.3 * width);
            let y_crack = ctx
                .params
                .get("y_crack")
                .and_then(Value::as_f64)
                .unwrap_or(0.5 * height + 0.37 * (height / ny as f64));
            let sigma = ctx
                .params
                .get("sigma")
                .and_then(Value::as_f64)
                .unwrap_or(1.0e6);
            let e_mod = ctx.params.get("e").and_then(Value::as_f64).unwrap_or(210e9);
            let nu = ctx.params.get("nu").and_then(Value::as_f64).unwrap_or(0.3);
            let q_radius_factor = ctx
                .params
                .get("q_radius_factor")
                .and_then(Value::as_f64)
                .unwrap_or(2.5);

            let mesh = Mesh2D::try_new(0.0, width, 0.0, height, nx, ny)?;
            let crack = Crack2D::edge_crack([0.0, y_crack], [a, y_crack])?;
            let material = ElasticMaterial2D::try_new(e_mod, nu, 1.0, PlaneMode::PlaneStrain)?;
            let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);
            XfemCrackCaseArtifact {
                mesh,
                crack,
                material,
                bc,
                cfg: XfemConfig2D::default(),
                q_radius_factor,
            }
        };

        let sol = solve_xfem_2d(&case.mesh, &case.crack, case.material, &case.bc, case.cfg)?;
        let q_radius = case.q_radius_factor * case.mesh.h_char();
        let sifs: Vec<SifResult2D> = (0..sol.enrichment.tips.len())
            .map(|t| compute_sif_2d(&sol, t, q_radius))
            .collect();

        let primary = sifs.last().copied();
        let summary = json!({
            "total_dofs": sol.dof_table.total_dofs,
            "num_heaviside_nodes": sol.enrichment.heaviside_nodes.len(),
            "num_tip_nodes": sol.enrichment.tip_nodes.len(),
            "solver_id": sol.solver_id,
            "backward_error": sol.backward_error,
            "ki": primary.map(|s| s.ki),
            "kii": primary.map(|s| s.kii),
            "theta_c_deg": primary.map(|s| s.theta_c_deg),
        });

        ctx.state_bag.insert(
            result_slot.to_string(),
            Arc::new(XfemCrackResultArtifact {
                solution: sol,
                sifs,
            }),
        );
        Ok(summary)
    }
}

/// Pure-Rust L1 `WorkflowOperator` for multi-step 2D XFEM crack propagation (`xfem.propagate_crack`).
#[derive(Debug, Default)]
pub struct XfemPropagateCrackOperator;

impl WorkflowOperator for XfemPropagateCrackOperator {
    fn op_id(&self) -> &str {
        OP_XFEM_PROPAGATE_CRACK
    }

    fn version(&self) -> &str {
        crate::crate_version()
    }

    fn execute(&self, ctx: &mut OperatorContext<'_>) -> KernelResult<Value> {
        ctx.cancel.check()?;
        let case_slot = ctx
            .inputs
            .get("case")
            .map(String::as_str)
            .unwrap_or(SLOT_XFEM_PROPAGATION_CASE);
        let result_slot = ctx
            .outputs
            .get("result")
            .map(String::as_str)
            .unwrap_or(SLOT_XFEM_PROPAGATION_RESULT);

        let case = if let Some(art) = ctx.state_bag.get::<XfemPropagationCaseArtifact>(case_slot) {
            art.clone()
        } else {
            let nx = ctx.params.get("nx").and_then(Value::as_u64).unwrap_or(20) as usize;
            let ny = ctx.params.get("ny").and_then(Value::as_u64).unwrap_or(40) as usize;
            let num_steps = ctx
                .params
                .get("num_steps")
                .and_then(Value::as_u64)
                .unwrap_or(5) as usize;
            let step_length = ctx
                .params
                .get("step_length")
                .and_then(Value::as_f64)
                .unwrap_or(0.06);
            let angle_deg = ctx
                .params
                .get("initial_angle_deg")
                .and_then(Value::as_f64)
                .unwrap_or(30.0);
            let a0 = ctx
                .params
                .get("initial_length")
                .and_then(Value::as_f64)
                .unwrap_or(0.22);

            let mesh = Mesh2D::try_new(0.0, 1.0, 0.0, 2.0, nx, ny)?;
            let rad = angle_deg.to_radians();
            let mouth = [0.0, 0.93];
            let tip = [mouth[0] + a0 * rad.cos(), mouth[1] + a0 * rad.sin()];
            let initial_crack = Crack2D::edge_crack(mouth, tip)?;
            let material = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain)?;
            let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, 1.0e6);
            let config = PropagationConfig {
                num_steps,
                step_length,
                ..Default::default()
            };
            XfemPropagationCaseArtifact {
                mesh,
                initial_crack,
                material,
                bc,
                config,
            }
        };

        let result = propagate_crack_2d(
            &case.mesh,
            &case.initial_crack,
            case.material,
            &case.bc,
            case.config,
        )?;
        let last = result.steps.last().unwrap();
        let summary = json!({
            "steps_completed": result.steps.len().saturating_sub(1),
            "final_crack_length": last.crack_length,
            "final_tip_angle_deg": last.tip_angle_deg,
            "final_ki": last.ki,
            "final_kii": last.kii,
            "final_theta_c_deg": last.theta_c_deg,
        });

        ctx.state_bag.insert(
            result_slot.to_string(),
            Arc::new(XfemPropagationResultArtifact { result }),
        );
        Ok(summary)
    }
}

/// Registers all built-in XFEM micro-operators (`xfem.solve_crack`, `xfem.propagate_crack`)
/// into an L1 `OperatorRegistry`.
pub fn register_xfem_operators(registry: &mut OperatorRegistry) -> KernelResult<()> {
    registry.register(Arc::new(XfemSolveCrackOperator))?;
    registry.register(Arc::new(XfemPropagateCrackOperator))?;
    Ok(())
}
