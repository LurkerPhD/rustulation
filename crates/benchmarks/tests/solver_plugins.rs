//! A dedicated process isolates installation of the startup catalog.
use control::{
    build_builtin_case, BuiltinModelSpec, ControlSession, LinearSolverChoice, PrecondChoice,
    SubcaseSolveConfig,
};
use kernel::data_plane::{CscMatrix, SparsityPattern};
use kernel::pass::{NumericVersion, PatternVersion};
use kernel::plugin::PluginDescriptor;
use kernel::telemetry::KernelResult;
use kits::algebra::{LinearSolver, NumericFactor, SymbolicFactor};
use plugin_solvers::{
    install_solver_catalog, solvers, SolverCatalog, SolverFactory, SolverOptions,
    SOLVER_FAER_LU_ID, SOLVER_PCG_ID,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const ID: &str = "solver.test_lu";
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

#[test]
fn linked_plugin_is_discovered_validated_and_executed() {
    let mut catalog = SolverCatalog::builtins().unwrap();
    assert_eq!(catalog.descriptors().len(), 11);
    let factory = SolverFactory::Direct(|o| {
        Ok(Box::new(CountingLu(
            solvers().direct(SOLVER_FAER_LU_ID, o)?,
        )))
    });
    assert!(catalog
        .register(descriptor(), catalog.factory(SOLVER_PCG_ID).unwrap())
        .is_err());
    catalog.register(descriptor(), factory).unwrap();
    assert!(catalog.register(descriptor(), factory).is_err());
    assert!(catalog.iterative(ID, SolverOptions::new(true, 1)).is_err());
    install_solver_catalog(catalog).unwrap();
    let case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 1.0,
        nx: 2,
        ny: 2,
        e: 1000.0,
        nu: 0.3,
        traction: 10.0,
        thickness: 1.0,
        units_tag: None,
    })
    .unwrap();
    let mut session = ControlSession::new(case).unwrap();
    let solver =
        LinearSolverChoice::from_plugin_id(ID, 1e-10, 100, 50, PrecondChoice::Identity).unwrap();
    assert!(session
        .preflight()
        .unwrap()
        .compatible_recipes
        .iter()
        .any(|r| r.solver == solver));
    let config = SubcaseSolveConfig {
        solver,
        ..Default::default()
    };
    let parsed: SubcaseSolveConfig =
        serde_json::from_value(serde_json::to_value(&config).unwrap()).unwrap();
    assert_eq!(parsed, config);
    let result = session
        .solve_sol101_with_configs(None, Some(&[(1, parsed)].into()), None)
        .unwrap();
    assert!(result.subcases[&1].max_displacement > 0.0);
    assert_eq!(CALLS.load(Ordering::SeqCst), 1);
}
