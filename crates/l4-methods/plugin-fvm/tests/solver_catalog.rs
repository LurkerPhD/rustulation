//! A separate test executable isolates the once-only startup catalog installation.
use kits::algebra::PrecondChoice;
use kernel::data_plane::{CscMatrix, SparsityPattern};
use kernel::pass::{NumericVersion, PatternVersion};
use kernel::plugin::PluginDescriptor;
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::algebra::{LinearSolver, NumericFactor, SymbolicFactor};
use plugin_fvm::{
    solve_scalar_transport, BoundaryCondition, ConvectionScheme, FvMesh, FvmLinearSolverChoice,
    ScalarTransportSpec, TransientTerm,
};
use plugin_solvers::{
    install_solver_catalog, solvers, SolverCatalog, SolverFactory, SOLVER_FAER_LU_ID,
    SOLVER_GMRES_ID, SOLVER_PCG_ID,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const ID: &str = "solver.fvm_counting_lu";
static CALLS: AtomicUsize = AtomicUsize::new(0);
struct CountingLu(Box<dyn LinearSolver>);

fn descriptor() -> PluginDescriptor {
    let mut d = plugin_solvers::faer_lu_descriptor();
    d.id = ID.into();
    d
}

impl LinearSolver for CountingLu {
    fn descriptor(&self) -> PluginDescriptor {
        descriptor()
    }
    fn analyze(
        &self,
        pattern: &SparsityPattern,
        version: PatternVersion,
    ) -> KernelResult<Box<dyn SymbolicFactor>> {
        self.0.analyze(pattern, version)
    }
    fn factorize(
        &self,
        sym: &dyn SymbolicFactor,
        matrix: &CscMatrix,
        version: NumericVersion,
    ) -> KernelResult<Box<dyn NumericFactor>> {
        CALLS.fetch_add(1, Ordering::SeqCst);
        self.0.factorize(sym, matrix, version)
    }
}

fn diffusion() -> (FvMesh, ScalarTransportSpec) {
    let mesh = FvMesh::structured_2d(1., 1., 8, 2, 0.1).unwrap();
    let mut spec = ScalarTransportSpec::steady_diffusion(1.);
    spec.boundaries
        .insert("left".into(), BoundaryCondition::FixedValue { value: 0. });
    spec.boundaries
        .insert("right".into(), BoundaryCondition::FixedValue { value: 1. });
    (mesh, spec)
}

#[test]
fn custom_id_and_solver_capability_checks_use_the_same_catalog() {
    let mut catalog = SolverCatalog::builtins().unwrap();
    catalog
        .register(
            descriptor(),
            SolverFactory::Direct(|options| {
                Ok(Box::new(CountingLu(
                    solvers().direct(SOLVER_FAER_LU_ID, options)?,
                )))
            }),
        )
        .unwrap();
    install_solver_catalog(catalog).unwrap();

    let (mesh, mut spec) = diffusion();
    let custom = FvmLinearSolverChoice::from_plugin_id(ID).unwrap();
    let parsed: FvmLinearSolverChoice =
        serde_json::from_value(serde_json::to_value(&custom).unwrap()).unwrap();
    let result = solve_scalar_transport(&mesh, &spec, &parsed, 0).unwrap();
    assert_eq!(result.solver_id, ID);
    assert_eq!(CALLS.load(Ordering::SeqCst), 1);
    for (value, center) in result.phi_slice().iter().zip(&mesh.cell_centers) {
        assert!((value - center[0]).abs() < 1e-12);
    }

    assert!(FvmLinearSolverChoice::from_plugin_id("solver.absent").is_err());
    assert!(FvmLinearSolverChoice::from_plugin_id("nonlinear.newton").is_err());
    let invalid = FvmLinearSolverChoice::RegisteredDirect {
        id: SOLVER_PCG_ID.into(),
    };
    let ilu = FvmLinearSolverChoice::RegisteredIterative {
        id: SOLVER_PCG_ID.into(),
        tol: 1e-12,
        max_iters: 100,
        restart: 20,
        precond: PrecondChoice::Ilu0,
    };
    for choice in [&invalid, &ilu] {
        let error = solve_scalar_transport(&mesh, &spec, choice, 0).unwrap_err();
        assert_eq!(error.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    }

    let pcg = FvmLinearSolverChoice::from_plugin_id(SOLVER_PCG_ID).unwrap();
    let gmres = FvmLinearSolverChoice::from_plugin_id(SOLVER_GMRES_ID).unwrap();
    for scheme in [ConvectionScheme::Upwind, ConvectionScheme::Central] {
        spec.scheme = scheme;
        // Uniform velocity is zero. The explicitly prescribed internal face
        // flux determines whether the assembled operator can be used by PCG.
        spec.face_fluxes = Some(mesh.face_areas.iter().map(|sf| sf[0]).collect());
        let error = solve_scalar_transport(&mesh, &spec, &pcg, 0).unwrap_err();
        assert_eq!(error.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
        assert!(error.message.contains("Unsymmetric"));
        let iterative = solve_scalar_transport(&mesh, &spec, &gmres, 0).unwrap();
        let reference = solve_scalar_transport(&mesh, &spec, &custom, 0).unwrap();
        for (a, b) in iterative.phi_slice().iter().zip(reference.phi_slice()) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    spec.velocity = [1., 0., 0.];
    spec.face_fluxes = Some(vec![0.; mesh.num_faces()]);
    solve_scalar_transport(&mesh, &spec, &pcg, 0).unwrap();
    spec.boundaries.clear();
    let error = solve_scalar_transport(&mesh, &spec, &pcg, 0).unwrap_err();
    assert_eq!(error.code.as_str(), ErrorCode::CAPABILITY_MISMATCH);
    assert!(error.message.contains("PositiveSemiDefinite"));

    spec.transient = Some(TransientTerm {
        dt: 0.1,
        rho: 1.,
        phi_old: vec![0.75; mesh.num_cells()],
    });
    let constant = solve_scalar_transport(&mesh, &spec, &pcg, 0).unwrap();
    assert!(constant
        .phi_slice()
        .iter()
        .all(|u| (u - 0.75).abs() < 1e-12));
}
