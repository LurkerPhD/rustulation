//! Executable solver plugins. Descriptors and their typed factories are registered
//! together. Registry entries are immutable after startup. Instances are per solve
//! or owned by a session's symbolic cache, never global mutable solver state.
use std::collections::BTreeMap;
use std::sync::OnceLock;

use kernel::comm::CommBackend;
use kernel::plugin::{CommSideEffect, PluginDescriptor, PluginRegistry};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::algebra::{IterativeLinearSolver, IterativeSolveStats, LinearSolver};

use crate::*;

#[derive(Clone, Debug)]
pub struct SolverOptions {
    pub deterministic: bool,
    pub thread_budget: usize,
    pub restart: usize,
    pub resources: SolverResourceConfig,
}

impl SolverOptions {
    pub fn new(deterministic: bool, threads: usize) -> Self {
        Self {
            deterministic: deterministic || threads <= 1,
            thread_budget: if deterministic { 1 } else { threads.max(1) },
            restart: 50,
            resources: SolverResourceConfig::default(),
        }
    }
}

pub const DISTRIBUTED_PCG_ID: &str = "solver.distributed_pcg";
pub type DistributedSolve = fn(
    &dyn CommBackend,
    &DistributedCscMatrix,
    &DistributedPreconditioner,
    &[f64],
    &mut [f64],
    f64,
    usize,
) -> KernelResult<IterativeSolveStats>;

#[cfg(feature = "backend-faer")]
pub type SweepFactory = fn(
    &kernel::data_plane::CscMatrix,
    &kernel::data_plane::CscMatrix,
    Option<&kernel::data_plane::CscMatrix>,
    bool,
    ComplexSolverConfig,
) -> KernelResult<ComplexHarmonicSweep>;

#[derive(Clone, Copy)]
pub enum SolverFactory {
    Direct(fn(SolverOptions) -> KernelResult<Box<dyn LinearSolver>>),
    Iterative(fn(SolverOptions) -> KernelResult<Box<dyn IterativeLinearSolver>>),
    Nonlinear(fn(NewtonConfig, CutbackConfig) -> KernelResult<IncrementalNonlinearDriver>),
    Distributed(DistributedSolve),
    #[cfg(feature = "backend-faer")]
    Eigen(fn() -> Box<dyn EigenSolver>),
    #[cfg(feature = "backend-faer")]
    Harmonic(SweepFactory),
}

impl SolverFactory {
    fn slot(self) -> &'static str {
        match self {
            Self::Direct(_) | Self::Iterative(_) => "linear_solver",
            Self::Nonlinear(_) => NONLINEAR_SOLVER_SLOT,
            Self::Distributed(_) => "distributed_solver",
            #[cfg(feature = "backend-faer")]
            Self::Eigen(_) => EIGEN_SOLVER_SLOT,
            #[cfg(feature = "backend-faer")]
            Self::Harmonic(_) => LINEAR_SOLVER_SLOT,
        }
    }
}

#[derive(Default)]
pub struct SolverCatalog {
    metadata: PluginRegistry,
    entries: BTreeMap<String, SolverFactory>,
    direct_resources: BTreeMap<String, SolverResourceConfig>,
}

fn mismatch(id: &str, kind: &str) -> DiagnosticError {
    DiagnosticError::new(
        ErrorDomain::PLUGIN,
        ErrorCode::CAPABILITY_MISMATCH,
        format!("Solver '{id}' is not a registered {kind} plugin"),
    )
    .with_context_str("solver_id", id)
}

static ACTIVE: OnceLock<SolverCatalog> = OnceLock::new();

/// Select the startup catalog before the first preflight or solve.
pub fn install_solver_catalog(catalog: SolverCatalog) -> KernelResult<()> {
    ACTIVE.set(catalog).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::PLUGIN,
            ErrorCode::INVALID_ARGUMENT,
            "Solver catalog already initialized",
        )
    })
}

pub fn solvers() -> &'static SolverCatalog {
    ACTIVE.get_or_init(|| SolverCatalog::builtins().expect("valid linked solver descriptors"))
}

impl SolverCatalog {
    pub fn register(
        &mut self,
        descriptor: PluginDescriptor,
        factory: SolverFactory,
    ) -> KernelResult<()> {
        let id = descriptor.id.clone();
        if descriptor.slot != factory.slot() {
            return Err(mismatch(&id, factory.slot()));
        }
        if matches!(
            factory,
            SolverFactory::Direct(_) | SolverFactory::Iterative(_)
        ) && descriptor
            .solver_capability
            .as_ref()
            .map(|cap| cap.is_iterative)
            != Some(matches!(factory, SolverFactory::Iterative(_)))
        {
            return Err(mismatch(&id, "linear solver with matching capabilities"));
        }
        self.metadata.register(descriptor)?;
        self.entries.insert(id, factory);
        Ok(())
    }

    pub fn descriptor(&self, id: &str) -> KernelResult<&PluginDescriptor> {
        self.metadata.get(id).ok_or_else(|| mismatch(id, "solver"))
    }

    pub fn descriptors(&self) -> Vec<&PluginDescriptor> {
        self.metadata.list()
    }

    pub fn factory(&self, id: &str) -> KernelResult<SolverFactory> {
        self.entries
            .get(id)
            .copied()
            .ok_or_else(|| mismatch(id, "solver"))
    }

    /// Startup defaults shared by preflight-selected and explicitly selected direct plugins.
    pub fn set_direct_resources(&mut self, id: &str, resources: SolverResourceConfig) -> KernelResult<()> {
        if !matches!(self.factory(id)?, SolverFactory::Direct(_)) {
            return Err(mismatch(id, "direct"));
        }
        validate_ooc_scratch_dir(&resources)?;
        self.direct_resources.insert(id.to_owned(), resources);
        Ok(())
    }

    pub fn direct(&self, id: &str, mut options: SolverOptions) -> KernelResult<Box<dyn LinearSolver>> {
        let SolverFactory::Direct(build) = self.factory(id)? else {
            return Err(mismatch(id, "direct"));
        };
        if let Some(resources) = self.direct_resources.get(id) {
            options.resources = resources.clone();
        }
        let backend = build(options)?;
        if backend.descriptor().id != id
            || backend.descriptor().solver_capability != self.descriptor(id)?.solver_capability
        {
            return Err(mismatch(id, "matching direct"));
        }
        Ok(backend)
    }

    pub fn iterative(
        &self,
        id: &str,
        options: SolverOptions,
    ) -> KernelResult<Box<dyn IterativeLinearSolver>> {
        let SolverFactory::Iterative(build) = self.factory(id)? else {
            return Err(mismatch(id, "iterative"));
        };
        let backend = build(options)?;
        if backend.descriptor().id != id
            || backend.descriptor().solver_capability != self.descriptor(id)?.solver_capability
        {
            return Err(mismatch(id, "matching iterative"));
        }
        Ok(backend)
    }

    pub fn nonlinear(
        &self,
        config: NewtonConfig,
        cutback: CutbackConfig,
    ) -> KernelResult<IncrementalNonlinearDriver> {
        let id = config.solver_id();
        let SolverFactory::Nonlinear(build) = self.factory(id)? else {
            return Err(mismatch(id, "nonlinear"));
        };
        build(config, cutback)
    }

    #[cfg(feature = "backend-faer")]
    pub fn eigen(&self, id: &str) -> KernelResult<Box<dyn EigenSolver>> {
        let SolverFactory::Eigen(build) = self.factory(id)? else {
            return Err(mismatch(id, "eigen"));
        };
        let backend = build();
        if backend.descriptor().id != id
            || backend.descriptor().solver_capability != self.descriptor(id)?.solver_capability
        {
            return Err(mismatch(id, "matching eigen"));
        }
        Ok(backend)
    }

    #[cfg(feature = "backend-faer")]
    pub fn harmonic(&self, id: &str) -> KernelResult<SweepFactory> {
        let SolverFactory::Harmonic(build) = self.factory(id)? else {
            return Err(mismatch(id, "harmonic"));
        };
        Ok(build)
    }

    pub fn builtins() -> KernelResult<Self> {
        use SolverFactory::*;
        let mut c = Self::default();
        #[cfg(feature = "backend-mumps")]
        c.register(mumps::descriptor(), Direct(|o| Ok(Box::new(mumps::MumpsSolver::new(o.resources)?))))?;
        #[cfg(feature = "backend-superlu")]
        c.register(superlu::descriptor(), Direct(|_| Ok(Box::new(superlu::SuperluSolver::new()))))?;
        #[cfg(feature = "backend-mkl-pardiso")]
        c.register(
            mkl_pardiso::descriptor(),
            Direct(|o| {
                Ok(Box::new(mkl_pardiso::MklPardisoSolver::load_default(
                    o.deterministic,
                    o.thread_budget,
                    o.resources,
                )?))
            }),
        )?;
        #[cfg(feature = "backend-umfpack")]
        c.register(
            umfpack::descriptor(),
            Direct(|_| Ok(Box::new(umfpack::UmfpackSolver::load_default()?))),
        )?;
        c.register(
            newton_solver_descriptor(),
            Nonlinear(|mut config, cutback| {
                config.method = NewtonMethod::FullNewton;
                IncrementalNonlinearDriver::new(config, cutback)
            }),
        )?;
        c.register(
            modified_newton_solver_descriptor(),
            Nonlinear(|mut config, cutback| {
                config.method = NewtonMethod::ModifiedNewton;
                IncrementalNonlinearDriver::new(config, cutback)
            }),
        )?;
        let mut distributed = PluginDescriptor::new(
            DISTRIBUTED_PCG_ID,
            "distributed_solver",
            env!("CARGO_PKG_VERSION"),
            "Distributed PCG with halo exchange and collective reductions",
        );
        distributed.comm_side_effects = CommSideEffect::Collective;
        c.register(distributed, Distributed(distributed_pcg))?;
        #[cfg(feature = "backend-faer")]
        {
            c.register(
                faer_llt_descriptor(),
                Direct(|o| {
                    Ok(Box::new(FaerLltSolver::new(FaerLltConfig {
                        deterministic: o.deterministic,
                        thread_budget: o.thread_budget,
                        resources: o.resources,
                        ..Default::default()
                    })?))
                }),
            )?;
            c.register(
                faer_lu_descriptor(),
                Direct(|o| {
                    Ok(Box::new(FaerLuSolver::new(FaerLuConfig {
                        deterministic: o.deterministic,
                        thread_budget: o.thread_budget,
                        resources: o.resources,
                        ..Default::default()
                    })?))
                }),
            )?;
            c.register(
                eigen_lanczos_descriptor(),
                Eigen(|| Box::new(ShiftInvertLanczosSolver::new())),
            )?;
            c.register(
                eigen_subspace_descriptor(),
                Eigen(|| Box::new(SubspaceIterationSolver::new())),
            )?;
            c.register(
                complex_direct_descriptor(),
                Harmonic(ComplexHarmonicSweep::new),
            )?;
        }
        #[cfg(feature = "backend-krylov")]
        {
            c.register(
                pcg_solver_descriptor(),
                Iterative(|o| {
                    Ok(Box::new(KrystPcgSolver::new(KrystPcgConfig {
                        deterministic: o.deterministic,
                    })))
                }),
            )?;
            c.register(
                gmres_solver_descriptor(),
                Iterative(|o| {
                    Ok(Box::new(KrystGmresSolver::try_new(KrystGmresConfig {
                        deterministic: o.deterministic,
                        restart: o.restart,
                    })?))
                }),
            )?;
            c.register(
                minres_solver_descriptor(),
                Iterative(|_| {
                    Ok(Box::new(OxiblasMinresSolver::try_new(
                        OxiblasMinresConfig::default(),
                    )?))
                }),
            )?;
        }
        #[cfg(feature = "backend-vulkan")]
        c.register(
            vulkan_pcg_descriptor(),
            Iterative(|_| Ok(Box::new(VulkanPcgSolver::try_new(None)?))),
        )?;
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_register_enabled_runtime_dlopen_backends() {
        let catalog = SolverCatalog::builtins().expect("valid builtin solver catalog");
        assert!(!catalog.descriptors().is_empty());
        #[cfg(feature = "backend-mkl-pardiso")]
        assert!(matches!(
            catalog.factory(mkl_pardiso::SOLVER_MKL_PARDISO_ID),
            Ok(SolverFactory::Direct(_))
        ));
        #[cfg(feature = "backend-umfpack")]
        assert!(matches!(
            catalog.factory(umfpack::SOLVER_UMFPACK_ID),
            Ok(SolverFactory::Direct(_))
        ));
        #[cfg(feature = "backend-vulkan")]
        assert!(matches!(
            catalog.factory(SOLVER_VULKAN_PCG_ID),
            Ok(SolverFactory::Iterative(_))
        ));
    }
}
