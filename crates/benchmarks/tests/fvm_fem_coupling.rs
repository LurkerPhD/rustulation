//! End-to-end in-process zero-copy `FVM x FEM` thermal-mechanical multiphysics coupling test!
//!
//! Demonstrates Rustulation's multi-method microkernel architecture (§8.1):
//! - `plugin-fvm` (ZERO dep on `plugin-fem`) solves 2D steady heat conduction on an FVM mesh
//!   (`T(x=0) = 100`, `T(x=L) = 200`, analytical `T(x) = 100 + 100 * x / L`) and writes a
//!   domain-agnostic `PointCloudFieldArtifact` into `StateBag`.
//! - `transfer.map_field` (`kits::transfer`) maps FVM cell temperatures zero-copy onto FEM mesh
//!   nodes (on a DIFFERENT non-matching FEM mesh!).
//! - `fem.apply_nodal_temperature` commits a `ThermalLoadSet` child snapshot (bumping `rhs_version`
//!   only so direct stiffness factorizations remain reusable).
//! - FEM `SOL 101` (with `solver.auto`) solves free thermal expansion and verifies exact match
//!   against the analytical integral `u_x(L) = alpha * integral_0^L (T(x) - T_ref) dx`!
//! - Wrapped inside the opt-in `TraceProfilerPlugin`, verifying every cross-method operator appears
//!   in one unified self-profile report!

use std::collections::BTreeMap;
use std::sync::Arc;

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

#[test]
fn in_process_zero_copy_fvm_to_fem_thermal_expansion_coupling_matches_analytical() {
    let length = 2.0_f64;
    let height = 0.5_f64;
    let alpha = 1.2e-5_f64;
    let t_ref = 20.0_f64;
    let t_left = 100.0_f64;
    let t_right = 200.0_f64;

    // 1. Build FVM steady-state heat conduction problem on a 24x6 cell mesh (non-matching with FEM!).
    let fvm_mesh = FvMesh::structured_2d(length, height, 24, 6, 1.0).unwrap();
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

    // 2. Build FEM 2D plane-stress bar on a DIFFERENT 16x4 Quad4 mesh with zero mechanical traction
    //    and free thermal expansion (x=0 pinned in Ux, bottom-left pinned in Uy, alpha=1.2e-5).
    let mut fem_case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length,
        nx: 16,
        ny: 4,
        e: 2.0e5,
        nu: 0.3,
        traction: 0.0,
        thickness: 1.0,
        units_tag: None,
    })
    .unwrap();
    // Set thermal expansion coefficient and reference temperature on material 1.
    let mat = fem_case.materials.values_mut().next().unwrap();
    mat.params.insert("alpha".to_string(), alpha);
    mat.params.insert("tref".to_string(), t_ref);
    // Clear mechanical loads so deformation is 100% driven by FVM temperature field.
    for ls in fem_case.load_sets.values_mut() {
        ls.nodal_loads.clear();
        ls.tractions.clear();
    }
    if let AnalysisSequence::IndependentCases(ref mut lcs) = fem_case.analysis {
        lcs[0].load_set_id = None;
    }

    let mut session = ControlSession::new(fem_case).unwrap();

    // 3. Register BOTH standard SOL/transfer/auto operators AND FVM operators into ONE registry!
    let mut registry = OperatorRegistry::new();
    register_builtin_sol_operators(&mut registry);
    register_fvm_operators(&mut registry).unwrap();

    // 4. Compose a single unified FVM -> Transfer -> FEM WorkflowSpec!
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

    // 5. Execute the entire cross-method coupled workflow under our opt-in self-profiler!
    let profiler = TraceProfilerPlugin::with_defaults();
    let report = {
        let _active = profiler.activate();
        let executor = PortableExecutor::with_operator_registry(registry);
        executor
            .execute_on_session_with_state(&mut session, &spec, initial_bag, None, None)
            .unwrap()
    };

    // 6. Verify exact analytical axial thermal elongation:
    //    Mean temperature T_avg = (100 + 200)/2 = 150 -> delta_T_avg = 130 -> u_x(L) = alpha * L * 130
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
    let avg_right_ux = right_ux_sum / right_count as f64;
    let expected_ux = alpha * length * (0.5 * (t_left + t_right) - t_ref);
    let rel_err = (avg_right_ux - expected_ux).abs() / expected_ux;
    assert!(
        rel_err < 0.015,
        "FVM->FEM coupled thermal expansion mismatch: got {avg_right_ux:.6e}, expected {expected_ux:.6e} (rel_err={rel_err:.4})"
    );

    // 7. Verify unified profiler captured BOTH FVM, Transfer, and FEM operators in ONE trace!
    let prof_rep = profiler.report();
    println!("{}", prof_rep.render_table(15));
    assert!(prof_rep
        .entries
        .iter()
        .any(|e| e.name == OP_FVM_SOLVE_SCALAR_TRANSPORT));
    assert!(prof_rep
        .entries
        .iter()
        .any(|e| e.name == "transfer.map_field"));
    assert!(prof_rep
        .entries
        .iter()
        .any(|e| e.name == "fem.apply_nodal_temperature"));
    assert!(prof_rep.entries.iter().any(|e| e.name == "solver.auto"));
}
