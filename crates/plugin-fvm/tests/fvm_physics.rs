use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::Arc;

use control::{
    DomainAdapterRegistry, DomainTransactionSession, ExecutionTier, GenericMutation,
    PortableExecutor, WorkflowNode, WorkflowNodeKind, WorkflowSpec,
};
use kernel::data_plane::LocationTag;
use plugin_fvm::{
    solve_scalar_transport, BoundaryCondition, ConvectionScheme, FvMesh, FvmCaseArtifact,
    FvmDomainAdapter, FvmLinearSolverChoice, FvmResultArtifact, FvmSolveScalarTransportOperator,
    ScalarTransportSpec, OP_FVM_SOLVE_SCALAR_TRANSPORT, SLOT_FVM_CASE, SLOT_FVM_RESULT,
};
use serde_json::json;

fn peclet_exact(x: f64, length: f64, pe: f64) -> f64 {
    ((pe * x / length).exp() - 1.0) / (pe.exp() - 1.0)
}

fn l2_error_weighted(mesh: &FvMesh, phi: &[f64], exact_fn: impl Fn([f64; 3]) -> f64) -> f64 {
    let mut num = 0.0;
    let mut vol = 0.0;
    for c in 0..mesh.num_cells() {
        let e = phi[c] - exact_fn(mesh.cell_centers[c]);
        num += mesh.cell_volumes[c] * e * e;
        vol += mesh.cell_volumes[c];
    }
    (num / vol).sqrt()
}

/// Test 1: 1D Exact Convection-Diffusion (Peclét Analytical Solution) for Pe = 0.1, 2.0, 10.0,
/// plus Pe = 50 Upwind boundedness & monotonicity and KrystGmres cross-verification.
#[test]
fn convection_diffusion_1d_peclet_central_o_h2_and_upwind_bounded() {
    let length = 1.0_f64;
    let gamma = 1.0_f64;

    for &pe in &[0.1_f64, 2.0, 10.0] {
        let u = pe * gamma / length;
        let mut errs = Vec::new();
        for &nx in &[40usize, 80, 160] {
            let mesh = FvMesh::structured_2d(length, 0.1, nx, 1, 0.1).unwrap();
            let mut boundaries = BTreeMap::new();
            boundaries.insert("left".to_string(), BoundaryCondition::FixedValue { value: 0.0 });
            boundaries.insert("right".to_string(), BoundaryCondition::FixedValue { value: 1.0 });
            boundaries.insert("bottom".to_string(), BoundaryCondition::ZeroGradient);
            boundaries.insert("top".to_string(), BoundaryCondition::ZeroGradient);
            boundaries.insert("frontAndBack".to_string(), BoundaryCondition::Empty);

            let spec = ScalarTransportSpec {
                velocity: [u, 0.0, 0.0],
                face_fluxes: None,
                diffusivity: gamma,
                source: Vec::new(),
                scheme: ConvectionScheme::Central,
                boundaries,
                boundary_face_values: BTreeMap::new(),
                transient: None,
            };

            let res = solve_scalar_transport(&mesh, &spec, &FvmLinearSolverChoice::FaerLu, 0)
                .unwrap();
            assert!(
                res.flux_balance.imbalance < 1e-12,
                "Pe={pe}, nx={nx}: flux imbalance = {:.3e}",
                res.flux_balance.imbalance
            );

            // Cross-verify KrystGmres iterative solver on the unsymmetric Pe=2.0, nx=40 system!
            if (pe - 2.0).abs() < 1e-12 && nx == 40 {
                let res_gmres = solve_scalar_transport(
                    &mesh,
                    &spec,
                    &FvmLinearSolverChoice::KrystGmres {
                        restart: 30,
                        tol: 1e-12,
                        max_iters: 500,
                    },
                    0,
                )
                .unwrap();
                let max_diff = res
                    .phi_slice()
                    .iter()
                    .zip(res_gmres.phi_slice().iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_diff < 1e-9,
                    "KrystGmres vs FaerLu mismatch on Pe=2.0: {max_diff:.3e}"
                );
            }

            let l2 = l2_error_weighted(&mesh, res.phi_slice(), |xc| peclet_exact(xc[0], length, pe));
            let linf = res
                .phi_slice()
                .iter()
                .enumerate()
                .map(|(c, &v)| (v - peclet_exact(mesh.cell_centers[c][0], length, pe)).abs())
                .fold(0.0_f64, f64::max);
            errs.push((nx, l2, linf));
        }

        // Verify O(h^2) convergence order >= 1.95 between nx=80 and nx=160
        let order = (errs[1].1 / errs[2].1).log2();
        println!(
            "FVM 1D Pe={pe}: order={order:.4}, nx=160 L2={:.3e}, Linf={:.3e}",
            errs[2].1, errs[2].2
        );
        assert!(
            order >= 1.95,
            "Pe={pe}: Central differencing L2 order = {order:.4} (< 1.95), errs={errs:?}"
        );
        assert!(
            errs[2].2 < 1e-3,
            "Pe={pe}: nx=160 L_inf error = {:.3e} (>= 1e-3)",
            errs[2].2
        );
    }

    // High Peclét Pe = 50 on coarse mesh (cell Pe = 2.5 > 2): Upwind must be strictly bounded [0, 1] and monotonic!
    let pe_high = 50.0_f64;
    let mesh_coarse = FvMesh::structured_2d(length, 0.1, 20, 1, 0.1).unwrap();
    let mut boundaries = BTreeMap::new();
    boundaries.insert("left".to_string(), BoundaryCondition::FixedValue { value: 0.0 });
    boundaries.insert("right".to_string(), BoundaryCondition::FixedValue { value: 1.0 });
    boundaries.insert("bottom".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("top".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("frontAndBack".to_string(), BoundaryCondition::Empty);

    let upwind_spec = ScalarTransportSpec {
        velocity: [pe_high * gamma / length, 0.0, 0.0],
        face_fluxes: None,
        diffusivity: gamma,
        source: Vec::new(),
        scheme: ConvectionScheme::Upwind,
        boundaries,
        boundary_face_values: BTreeMap::new(),
        transient: None,
    };

    let res_upwind = solve_scalar_transport(
        &mesh_coarse,
        &upwind_spec,
        &FvmLinearSolverChoice::FaerLu,
        0,
    )
    .unwrap();
    let phi = res_upwind.phi_slice();
    for (c, &v) in phi.iter().enumerate() {
        assert!(
            (-1e-14..=1.0 + 1e-14).contains(&v),
            "Upwind at Pe=50 violated [0, 1] bounds at cell {c}: phi={v}"
        );
    }
    for w in phi.windows(2) {
        assert!(
            w[1] >= w[0] - 1e-14,
            "Upwind at Pe=50 must be oscillation-free / monotonic: {} -> {}",
            w[0],
            w[1]
        );
    }
    assert!(res_upwind.flux_balance.imbalance < 1e-12);
}

/// Test 2: 2D Steady Heat Conduction (Manufactured Solution `phi = sin(pi x) sin(pi y)`)
/// across `8x8`, `16x16`, `32x32` meshes.
/// Verifies L2 convergence order >= 1.95, exact flux conservation (< 1e-12), and `KrystPcg` reuse!
#[test]
fn heat_conduction_2d_manufactured_o_h2_and_exact_flux_conservation() {
    let exact_phi = |xc: [f64; 3]| -> f64 { (PI * xc[0]).sin() * (PI * xc[1]).sin() };
    let source_fn = |xc: [f64; 3]| -> f64 { 2.0 * PI * PI * (PI * xc[0]).sin() * (PI * xc[1]).sin() };

    let mut l2_errors = Vec::new();

    for &n in &[8usize, 16, 32] {
        let mesh = FvMesh::structured_2d(1.0, 1.0, n, n, 1.0).unwrap();
        let source: Vec<f64> = mesh.cell_centers.iter().copied().map(source_fn).collect();

        let mut boundaries = BTreeMap::new();
        for patch in ["left", "right", "bottom", "top"] {
            boundaries.insert(patch.to_string(), BoundaryCondition::FixedValue { value: 0.0 });
        }
        boundaries.insert("frontAndBack".to_string(), BoundaryCondition::Empty);

        let spec = ScalarTransportSpec {
            velocity: [0.0, 0.0, 0.0],
            face_fluxes: None,
            diffusivity: 1.0,
            source,
            scheme: ConvectionScheme::Central,
            boundaries,
            boundary_face_values: BTreeMap::new(),
            transient: None,
        };

        let res = solve_scalar_transport(&mesh, &spec, &FvmLinearSolverChoice::FaerLu, 0).unwrap();
        assert_eq!(res.phi.meta().location, LocationTag::new("Cell"));
        assert_eq!(res.gradient.meta().location, LocationTag::new("Cell"));
        assert!(
            res.flux_balance.imbalance < 1e-12,
            "Mesh {n}x{n}: boundary flux imbalance = {:.3e} (>= 1e-12)",
            res.flux_balance.imbalance
        );

        // Cross-verify SPD KrystPcg iterative solver on 16x16 mesh
        if n == 16 {
            let res_pcg = solve_scalar_transport(
                &mesh,
                &spec,
                &FvmLinearSolverChoice::KrystPcg {
                    tol: 1e-12,
                    max_iters: 1000,
                },
                0,
            )
            .unwrap();
            let max_diff = res
                .phi_slice()
                .iter()
                .zip(res_pcg.phi_slice().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-9,
                "KrystPcg vs FaerLu mismatch on 16x16 heat conduction: {max_diff:.3e}"
            );
        }

        let err_l2 = l2_error_weighted(&mesh, res.phi_slice(), exact_phi);
        l2_errors.push((n, err_l2));
    }

    let order_8_16 = (l2_errors[0].1 / l2_errors[1].1).log2();
    let order_16_32 = (l2_errors[1].1 / l2_errors[2].1).log2();
    println!(
        "FVM 2D Heat: order 8->16={order_8_16:.4}, 16->32={order_16_32:.4}, L2(32x32)={:.3e}",
        l2_errors[2].1
    );
    assert!(
        order_8_16 >= 1.95 && order_16_32 >= 1.95,
        "2D FVM L2 convergence order below 1.95: 8->16={order_8_16:.4}, 16->32={order_16_32:.4}, errs={l2_errors:?}"
    );
}

/// Test 3: OpenFOAM `constant/polyMesh/{points,faces,owner,neighbour,boundary}` ASCII Reader
/// Round-Trip & Exact Linear Patch Test (`< 1e-13`).
#[test]
fn openfoam_polymesh_reader_roundtrip_and_linear_patch_exact() {
    let orig = FvMesh::structured_2d(2.0, 1.5, 6, 4, 0.5).unwrap();
    let tmp_dir = std::env::temp_dir().join(format!(
        "rustulation_fvm_polymesh_test_{}",
        std::process::id()
    ));
    let poly_dir = tmp_dir.join("constant").join("polyMesh");
    orig.write_openfoam_polymesh(&poly_dir).unwrap();

    let loaded = FvMesh::from_openfoam_polymesh(&poly_dir).unwrap();
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert_eq!(loaded.num_cells(), orig.num_cells());
    assert_eq!(loaded.num_faces(), orig.num_faces());
    assert_eq!(loaded.num_internal_faces(), orig.num_internal_faces());
    assert_eq!(loaded.cell_graph, orig.cell_graph);
    assert_eq!(loaded.boundary_patches.len(), orig.boundary_patches.len());

    // Exact linear patch test: phi(x, y) = 2.0 + 3.0 * x - 5.0 * y (exact harmonic function!)
    let linear_fn = |p: [f64; 3]| -> f64 { 2.0 + 3.0 * p[0] - 5.0 * p[1] };

    let mut boundaries = BTreeMap::new();
    let mut face_vals = BTreeMap::new();
    for patch in loaded.boundary_patches.values() {
        if patch.is_empty_patch() {
            boundaries.insert(patch.name.clone(), BoundaryCondition::Empty);
        } else {
            boundaries.insert(patch.name.clone(), BoundaryCondition::FixedValue { value: 0.0 });
            for f in patch.face_range() {
                face_vals.insert(f, linear_fn(loaded.face_centers[f]));
            }
        }
    }

    let spec = ScalarTransportSpec {
        velocity: [0.0, 0.0, 0.0],
        face_fluxes: None,
        diffusivity: 1.5,
        source: Vec::new(),
        scheme: ConvectionScheme::Central,
        boundaries,
        boundary_face_values: face_vals,
        transient: None,
    };

    let res = solve_scalar_transport(&loaded, &spec, &FvmLinearSolverChoice::FaerLu, 0).unwrap();
    let phi = res.phi_slice();
    let max_err = phi
        .iter()
        .enumerate()
        .map(|(c, &v)| (v - linear_fn(loaded.cell_centers[c])).abs())
        .fold(0.0_f64, f64::max);
    println!(
        "FVM OpenFOAM polyMesh round-trip: linear patch max_err={max_err:.3e}, flux_imbalance={:.3e}",
        res.flux_balance.imbalance
    );
    assert!(
        max_err < 1e-13,
        "OpenFOAM polyMesh linear patch max error = {max_err:.3e} (>= 1e-13)"
    );

    // Verify Green-Gauss cell gradient reproduces exact [3.0, -5.0, 0.0]
    let grad = res.gradient_slice();
    for c in 0..loaded.num_cells() {
        let gx = grad[3 * c];
        let gy = grad[3 * c + 1];
        assert!(
            (gx - 3.0).abs() < 1e-12 && (gy - (-5.0)).abs() < 1e-12,
            "Green-Gauss gradient mismatch at cell {c}: ({gx}, {gy})"
        );
    }
    assert!(res.flux_balance.imbalance < 1e-12);
}

/// Test 4: Microkernel control-plane integration (`FvmDomainAdapter` mutating inlet boundary
/// value in `StateBag` + `fvm.solve_scalar_transport` running through `PortableExecutor`
/// with ZERO dependency on `plugin-fem` or `kits::variational`).
#[test]
fn fvm_domain_adapter_and_portable_executor_integration() {
    let mesh = Arc::new(FvMesh::structured_2d(1.0, 0.2, 10, 2, 0.2).unwrap());
    let mesh_ptr = Arc::as_ptr(&mesh);

    let mut boundaries = BTreeMap::new();
    boundaries.insert("left".to_string(), BoundaryCondition::FixedValue { value: 0.0 });
    boundaries.insert("right".to_string(), BoundaryCondition::FixedValue { value: 0.0 });
    boundaries.insert("bottom".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("top".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("frontAndBack".to_string(), BoundaryCondition::Empty);

    let spec = ScalarTransportSpec {
        velocity: [0.0, 0.0, 0.0],
        face_fluxes: None,
        diffusivity: 1.0,
        source: Vec::new(),
        scheme: ConvectionScheme::Central,
        boundaries,
        boundary_face_values: BTreeMap::new(),
        transient: None,
    };

    let initial_bag =
        FvmCaseArtifact::new(Arc::clone(&mesh), spec, FvmLinearSolverChoice::FaerLu)
            .into_state_bag();

    let mut adapter_reg = DomainAdapterRegistry::with_defaults();
    adapter_reg.register(Arc::new(FvmDomainAdapter::new())).unwrap();
    let adapter = Arc::clone(adapter_reg.get("fvm").unwrap());

    let mut tx = DomainTransactionSession::new(adapter, initial_bag);
    let root_id = tx.current_snapshot_id();

    let cat = tx.catalog().unwrap();
    assert_eq!(cat.domain_id, "fvm");
    assert_eq!(cat.summary["num_cells"], json!(20));

    // Mutate inlet ("left") FixedValue from 0.0 -> 10.0 via GenericMutation
    let mut_inlet = GenericMutation::new(
        "set_boundary_value",
        Some("left".to_string()),
        json!({ "value": 10.0 }),
    );
    let preview = tx.preview_mutation(&mut_inlet).unwrap();
    assert!(preview.valid);
    assert!(!preview.invalidates_pattern);

    let (snap1, diff1) = tx.apply_mutation(&mut_inlet, "raise_inlet_temp").unwrap();
    assert_eq!(diff1.domain_id, "fvm");

    // Verify Arc<FvMesh> zero-copy sharing across boundary mutation!
    let mutated_case = tx
        .current_state()
        .get::<FvmCaseArtifact>(SLOT_FVM_CASE)
        .unwrap();
    assert_eq!(Arc::as_ptr(&mutated_case.mesh), mesh_ptr);

    let sdiff = tx.diff_snapshots(root_id, snap1).unwrap();
    assert!((sdiff.metrics["delta.boundary.left"] - 10.0).abs() < 1e-12);

    // Run `fvm.solve_scalar_transport` through pure-Rust PortableExecutor!
    let mut executor = PortableExecutor::new();
    executor
        .register_operator(Arc::new(FvmSolveScalarTransportOperator::with_initial_case(
            Arc::new(mutated_case.clone()),
        )))
        .unwrap();

    let mut wf = WorkflowSpec::new("fvm_inlet_transport", ExecutionTier::Portable);
    wf.push_node(WorkflowNode::new(
        "solve_fvm",
        WorkflowNodeKind::OpInvocation {
            op_id: OP_FVM_SOLVE_SCALAR_TRANSPORT.to_string(),
            inputs: BTreeMap::new(),
            params: json!({}),
            outputs: BTreeMap::new(),
        },
    ));

    let report = executor.execute(&wf, None, None).unwrap();
    assert_eq!(report.executed_nodes, vec!["solve_fvm".to_string()]);
    assert_eq!(report.op_outputs["solve_fvm"]["location"], json!("Cell"));

    let res_art = report
        .state_bag
        .get::<FvmResultArtifact>(SLOT_FVM_RESULT)
        .expect("SLOT_FVM_RESULT must be populated by PortableExecutor");
    assert_eq!(res_art.result.phi.meta().location, LocationTag::new("Cell"));
    assert!(res_art.result.flux_balance.imbalance < 1e-12);

    // Exact linear solution with left=10.0, right=0.0 is phi(x) = 10 * (1 - x)
    let phi = res_art.result.phi_slice();
    for c in 0..mesh.num_cells() {
        let exact = 10.0 * (1.0 - mesh.cell_centers[c][0]);
        assert!(
            (phi[c] - exact).abs() < 1e-12,
            "Cell {c}: got {}, expected {exact}",
            phi[c]
        );
    }

    // Verify rollback restores original boundary value
    tx.rollback(root_id).unwrap();
    let rolled_case = tx
        .current_state()
        .get::<FvmCaseArtifact>(SLOT_FVM_CASE)
        .unwrap();
    assert_eq!(
        rolled_case.spec.boundaries["left"],
        BoundaryCondition::FixedValue { value: 0.0 }
    );
}
