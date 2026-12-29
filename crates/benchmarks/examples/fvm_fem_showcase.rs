//! Showcase 05: Zero-direct-dependency, in-process zero-copy `FVM x FEM` thermal-mechanical
//! coupling demonstration.
//!
//! Run with:
//! `cargo run --release --locked -p benchmarks --example fvm_fem_showcase`

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use control::{
    build_builtin_case, register_builtin_sol_operators, BuiltinModelSpec, ControlSession,
    ExecutionTier, OperatorRegistry, PortableExecutor, Sol101ResultArtifact, StateBag,
    WorkflowNode, WorkflowNodeKind, WorkflowSpec, SLOT_SOL101_RESULT,
};
use kernel::session::Budget;
use kits::variational::AnalysisSequence;
use plugin_fvm::{
    register_fvm_operators, BoundaryCondition, FvMesh, FvmCaseArtifact, FvmLinearSolverChoice,
    ScalarTransportSpec, OP_FVM_SOLVE_SCALAR_TRANSPORT, SLOT_FVM_CASE,
};
use plugin_io::TraceProfilerPlugin;

fn main() {
    let t_total = Instant::now();
    let length = 2.0_f64;
    let height = 0.5_f64;
    let alpha = 1.2e-5_f64;
    let t_ref = 20.0_f64;
    let t_left = 100.0_f64;
    let t_right = 200.0_f64;

    let fvm_nx = 24usize;
    let fvm_ny = 6usize;
    let fem_nx = 16usize;
    let fem_ny = 4usize;

    let fvm_mesh = FvMesh::structured_2d(length, height, fvm_nx, fvm_ny, 1.0).unwrap();
    let fvm_cells = fvm_mesh.num_cells();
    let mut fvm_spec = ScalarTransportSpec::steady_diffusion(50.0);
    fvm_spec
        .boundaries
        .insert("left".to_string(), BoundaryCondition::FixedValue { value: t_left });
    fvm_spec
        .boundaries
        .insert("right".to_string(), BoundaryCondition::FixedValue { value: t_right });
    fvm_spec
        .boundaries
        .insert("bottom".to_string(), BoundaryCondition::ZeroGradient);
    fvm_spec
        .boundaries
        .insert("top".to_string(), BoundaryCondition::ZeroGradient);
    fvm_spec
        .boundaries
        .insert("frontAndBack".to_string(), BoundaryCondition::Empty);

    let mut fem_case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length,
        nx: fem_nx,
        ny: fem_ny,
        e: 2.0e5,
        nu: 0.3,
        traction: 0.0,
        thickness: 1.0,
        units_tag: Some("SI".to_string()),
    })
    .unwrap();
    let fem_nodes = fem_case.mesh.coords.len();
    let fem_elems: usize = fem_case
        .mesh
        .blocks
        .iter()
        .map(|b| b.elem_ids.len())
        .sum();

    let mat = fem_case.materials.values_mut().next().unwrap();
    mat.params.insert("alpha".to_string(), alpha);
    mat.params.insert("tref".to_string(), t_ref);
    for ls in fem_case.load_sets.values_mut() {
        ls.nodal_loads.clear();
        ls.tractions.clear();
    }
    if let AnalysisSequence::IndependentCases(ref mut lcs) = fem_case.analysis {
        lcs[0].load_set_id = None;
    }

    let mut session = ControlSession::new(fem_case).unwrap();
    let mut registry = OperatorRegistry::new();
    register_builtin_sol_operators(&mut registry);
    register_fvm_operators(&mut registry).unwrap();

    let spec = WorkflowSpec {
        schema_version: "1.0".to_string(),
        name: "coupled_fvm_heat_to_fem_thermal_stress".to_string(),
        tier: ExecutionTier::Portable,
        budget: Budget::default(),
        nodes: vec![
            WorkflowNode::new(
                "fvm_heat",
                WorkflowNodeKind::OpInvocation {
                    op_id: OP_FVM_SOLVE_SCALAR_TRANSPORT.to_string(),
                    inputs: BTreeMap::from([("case".to_string(), SLOT_FVM_CASE.to_string())]),
                    outputs: BTreeMap::from([
                        ("result".to_string(), "fvm.result".to_string()),
                        ("point_cloud".to_string(), "fvm.temp_cloud".to_string()),
                    ]),
                    params: serde_json::json!({}),
                },
            ),
            WorkflowNode::new(
                "map_temp",
                WorkflowNodeKind::OpInvocation {
                    op_id: "transfer.map_field".to_string(),
                    inputs: BTreeMap::from([("source".to_string(), "fvm.temp_cloud".to_string())]),
                    outputs: BTreeMap::from([(
                        "mapped".to_string(),
                        "fem.nodal_temp".to_string(),
                    )]),
                    params: serde_json::json!({
                        "method": "inverse_distance",
                        "k": 4,
                        "power": 2.0,
                        "field_name": "temperature"
                    }),
                },
            )
            .depends_on("fvm_heat"),
            WorkflowNode::new(
                "inject_temp",
                WorkflowNodeKind::OpInvocation {
                    op_id: "fem.apply_nodal_temperature".to_string(),
                    inputs: BTreeMap::from([(
                        "temperature".to_string(),
                        "fem.nodal_temp".to_string(),
                    )]),
                    outputs: BTreeMap::new(),
                    params: serde_json::json!({ "thermal_set_id": 9001, "bind_subcases": true }),
                },
            )
            .depends_on("map_temp"),
            WorkflowNode::new(
                "fem_solve",
                WorkflowNodeKind::ForEachSubcase {
                    subcases: None,
                    selection: "static".to_string(),
                    body: vec![
                        WorkflowNode::new(
                            "assemble",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "fem.assemble_linear".to_string(),
                                inputs: BTreeMap::new(),
                                outputs: BTreeMap::from([(
                                    "physical".to_string(),
                                    "sol.physical".to_string(),
                                )]),
                                params: serde_json::json!({}),
                            },
                        ),
                        WorkflowNode::new(
                            "pass_apply",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "pass.apply".to_string(),
                                inputs: BTreeMap::from([(
                                    "physical".to_string(),
                                    "sol.physical".to_string(),
                                )]),
                                outputs: BTreeMap::from([(
                                    "algebraic".to_string(),
                                    "sol.algebraic".to_string(),
                                )]),
                                params: serde_json::json!({ "pass": "elimination" }),
                            },
                        )
                        .depends_on("assemble"),
                        WorkflowNode::new(
                            "auto_solve",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "solver.auto".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                ]),
                                outputs: BTreeMap::from([
                                    ("plan".to_string(), "solver.plan".to_string()),
                                    ("solution".to_string(), "sol.solution".to_string()),
                                ]),
                                params: serde_json::json!({}),
                            },
                        )
                        .depends_on("pass_apply"),
                        WorkflowNode::new(
                            "pass_recover",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "pass.recover".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                    ("solution".to_string(), "sol.solution".to_string()),
                                ]),
                                outputs: BTreeMap::from([(
                                    "displacement".to_string(),
                                    "sol.displacement".to_string(),
                                )]),
                                params: serde_json::json!({ "mode": "displacement" }),
                            },
                        )
                        .depends_on("auto_solve"),
                        WorkflowNode::new(
                            "recover_fields",
                            WorkflowNodeKind::OpInvocation {
                                op_id: "fem.recover_fields".to_string(),
                                inputs: BTreeMap::from([
                                    ("physical".to_string(), "sol.physical".to_string()),
                                    ("algebraic".to_string(), "sol.algebraic".to_string()),
                                    ("displacement".to_string(), "sol.displacement".to_string()),
                                ]),
                                outputs: BTreeMap::from([(
                                    "subcase_result".to_string(),
                                    "sol.subcase_result".to_string(),
                                )]),
                                params: serde_json::json!({}),
                            },
                        )
                        .depends_on("pass_recover"),
                    ],
                },
            )
            .depends_on("inject_temp"),
            WorkflowNode::new(
                "commit",
                WorkflowNodeKind::OpInvocation {
                    op_id: "control.commit_attempt".to_string(),
                    inputs: BTreeMap::new(),
                    outputs: BTreeMap::from([(
                        "result".to_string(),
                        SLOT_SOL101_RESULT.to_string(),
                    )]),
                    params: serde_json::json!({ "sol_type": "sol_101" }),
                },
            )
            .depends_on("fem_solve"),
        ],
        metadata: BTreeMap::new(),
    };

    let mut initial_bag = StateBag::new();
    initial_bag.insert(
        SLOT_FVM_CASE,
        Arc::new(FvmCaseArtifact {
            mesh: Arc::new(fvm_mesh),
            spec: fvm_spec,
            solver: FvmLinearSolverChoice::KrystPcg {
                tol: 1e-12,
                max_iters: 1000,
            },
            non_orth_correctors: 0,
        }),
    );

    let profiler = TraceProfilerPlugin::with_defaults();
    let report = {
        let _active = profiler.activate();
        let executor = PortableExecutor::with_operator_registry(registry);
        executor
            .execute_on_session_with_state(&mut session, &spec, initial_bag, None, None)
            .unwrap()
    };

    let sol = &report
        .state_bag
        .get::<Sol101ResultArtifact>(SLOT_SOL101_RESULT)
        .expect("committed coupled FEM result")
        .0;
    let sc = &sol.subcases[&1];
    let case = session.current_case().unwrap();
    let mut right_ux_sum = 0.0_f64;
    let mut right_count = 0usize;
    let disp_slice = sc.displacement_field.as_f64_slice().unwrap();
    for (i, p) in case.mesh.coords.iter().enumerate() {
        if (p[0] - length).abs() < 1e-9 {
            right_ux_sum += disp_slice[i * 3];
            right_count += 1;
        }
    }
    let avg_ux_right = right_ux_sum / right_count as f64;
    let analytical_ux = alpha * length * (0.5 * (t_left + t_right) - t_ref);
    let rel_err_pct = ((avg_ux_right - analytical_ux).abs() / analytical_ux) * 100.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;
    let prof_rep = profiler.report();

    let summary = serde_json::json!({
        "fvm_cells": fvm_cells,
        "fvm_grid": format!("{fvm_nx}x{fvm_ny}"),
        "fem_nodes": fem_nodes,
        "fem_elements": fem_elems,
        "fem_grid": format!("{fem_nx}x{fem_ny}"),
        "coupled_ux_right": avg_ux_right,
        "analytical_ux_right": analytical_ux,
        "relative_error_pct": rel_err_pct,
        "total_ms": total_ms,
        "profile_span_count": prof_rep.span_count,
        "zero_direct_cross_plugin_dep": true,
        "ipc_or_disk_io": false
    });
    println!("SHOWCASE_JSON:{}", summary);
}
