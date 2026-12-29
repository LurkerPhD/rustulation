//! End-to-end verification of Rust `ElementKernel` plugin extensibility (`ElementRegistry`).
//!
//! Proves an external crate (`benchmarks`) can define a brand-new nonlinear structural element
//! (`NonlinearCubicBarKernel`: axial force `N(eps) = EA * eps + beta * eps^3`) with ZERO
//! modifications to `plugin-fem` enum match arms, register it on `FemAssembler`, and solve BOTH:
//! 1. Linear static system (`SpcEliminationPass` + `FaerLltSolver`) matching exact `u = F*L / (EA)` to `< 1e-14`.
//! 2. Nonlinear cubic-hardening system (`FullNewtonSolver` + `FaerLltSolver`) achieving quadratic
//!    convergence and exact analytical solution of `EA * (u/L) + beta * (u/L)^3 = F` to `< 1e-13`.

use std::collections::BTreeMap;
use std::sync::Arc;

use continuum::{MaterialId, MaterialSpec};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    IndependentLoadCase, LoadSet, MeshIR, NodalLoad, NodeId, PropertyId, PropertySpec,
    RecoveryStack, SectionSpec, SystemPass, SystemSolution,
};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kernel::telemetry::KernelResult;
use plugin_fem::{
    ElementEvalContext, ElementEvalOutput, ElementKernel, FemAssembler, FemAssemblyConfig,
    FemMaterialState,
};
use plugin_solvers::{
    FaerLltConfig, FaerLltSolver, FullNewtonSolver, NewtonConfig, NewtonMethod, NonlinearEvaluator,
    SpcEliminationPass, StepOutcome, TrialEvaluation,
};

/// External custom Rust element: 2-node 3D nonlinear cubic-hardening bar `N = EA * eps + beta * eps^3`.
struct NonlinearCubicBarKernel;

impl ElementKernel for NonlinearCubicBarKernel {
    fn kernel_id(&self) -> &str {
        "elem.external_cubic_bar_3d"
    }

    fn supported_cell_type(&self) -> CellType {
        CellType::Line2
    }

    fn node_dofs(&self) -> &'static [DofKind] {
        const DOFS: [DofKind; 3] = [DofKind::Tx, DofKind::Ty, DofKind::Tz];
        &DOFS
    }

    fn evaluate(
        &self,
        ctx: &ElementEvalContext<'_>,
        need_tangent: bool,
    ) -> KernelResult<ElementEvalOutput> {
        let p0 = ctx.coords[0];
        let p1 = ctx.coords[1];
        let dx = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let l = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
        let n = [dx[0] / l, dx[1] / l, dx[2] / l];

        let ea = ctx.kernel_params.get("EA").copied().unwrap_or(1.0e5);
        let beta = ctx.kernel_params.get("beta").copied().unwrap_or(0.0);

        // Engineering axial strain eps = ((u1 - u0) . n) / L
        let du = [
            ctx.u_elem[3] - ctx.u_elem[0],
            ctx.u_elem[4] - ctx.u_elem[1],
            ctx.u_elem[5] - ctx.u_elem[2],
        ];
        let eps = (du[0] * n[0] + du[1] * n[1] + du[2] * n[2]) / l;

        let axial_force = ea * eps + beta * eps * eps * eps;
        let k_axial = (ea + 3.0 * beta * eps * eps) / l;

        // Element vector b = [-nx, -ny, -nz, nx, ny, nz]
        let b = [-n[0], -n[1], -n[2], n[0], n[1], n[2]];
        let fe_int: Vec<f64> = b.iter().map(|&bi| axial_force * bi).collect();
        let ke = if need_tangent {
            let mut m = vec![0.0_f64; 36];
            for r in 0..6 {
                for c in 0..6 {
                    m[r * 6 + c] = k_axial * b[r] * b[c];
                }
            }
            Some(m)
        } else {
            None
        };

        Ok(ElementEvalOutput {
            ke,
            fe_int: Some(fe_int),
            fe_ext: None,
            is_symmetric: true,
        })
    }
}

fn build_bar_case(length: f64, ea: f64, beta: f64, tip_force: f64) -> CaseIR {
    let mut block = ElementBlock::new(CellType::Line2, PropertyId(1)).with_custom_kernel(
        "elem.external_cubic_bar_3d",
        BTreeMap::from([("EA".to_string(), ea), ("beta".to_string(), beta)]),
    );
    block
        .push_element(ElemId(0), &[NodeId(0), NodeId(1)])
        .unwrap();

    let mesh = MeshIR {
        coords: vec![[0.0, 0.0, 0.0], [length, 0.0, 0.0]],
        blocks: vec![block],
        ..Default::default()
    };

    let mut cset = ConstraintSet::new(1, "clamp_bar_1d");
    cset.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
    cset.add_spc(ConstraintId(2), NodeId(0), DofKind::Ty, 0.0);
    cset.add_spc(ConstraintId(3), NodeId(0), DofKind::Tz, 0.0);
    cset.add_spc(ConstraintId(4), NodeId(1), DofKind::Ty, 0.0);
    cset.add_spc(ConstraintId(5), NodeId(1), DofKind::Tz, 0.0);

    let mut lset = LoadSet {
        id: 1,
        name: "tip_pull".to_string(),
        ..Default::default()
    };
    lset.nodal_loads.push(NodalLoad {
        node: NodeId(1),
        dof: DofKind::Tx,
        value: tip_force,
    });

    CaseIR {
        name: "external_custom_element_bar".to_string(),
        mesh: Arc::new(mesh),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "dummy".to_string(),
                model_plugin_id: "mat.elastic".to_string(),
                params: BTreeMap::from([("E".to_string(), 1.0), ("nu".to_string(), 0.3)]),
                aliases: Vec::new(),
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "custom_bar_prop".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::rod(1.0, 0.0, 0.0, 0.0),
                aliases: Vec::new(),
            },
        )]),
        load_sets: BTreeMap::from([(1, lset)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "pull".to_string(),
            load_set_id: Some(1),
            constraint_set_id: Some(1),
            temp_load_set_id: None,
            temp_init_set_id: None,
            method_id: None,
            statsub_id: None,
            frequency_set_id: None,
            dload_set_id: None,
            sdamping_set_id: None,
            loadset_id: None,
            tstep_set_id: None,
            nlparm_set_id: None,
        }]),
        metadata: BTreeMap::new(),
        auto_spc: None,
        auto_spc_eps: None,
        springs: Vec::new(),
        bushings: Vec::new(),
        point_masses: Vec::new(),
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        sol_type: fem_ir::SolutionType::Static101,
        eigen_methods: BTreeMap::new(),
        coupled_mass: false,
        frequency_tables: BTreeMap::new(),
        table_d1s: BTreeMap::new(),
        darea_loads: Vec::new(),
        rload1s: Vec::new(),
        rload2s: Vec::new(),
        dload_combos: BTreeMap::new(),
        lseqs: Vec::new(),
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps: BTreeMap::new(),
        tload1s: Vec::new(),
        tload2s: Vec::new(),
        nlparms: BTreeMap::new(),
        nlgeom: false,
        contact_pairs: Vec::new(),
    }
}

#[test]
fn external_rust_element_kernel_solves_linear_and_nonlinear_exact_analytical() {
    let length = 2.0_f64;
    let ea = 1.0e5_f64;
    let beta = 5.0e7_f64;
    let force = 1.2e4_f64;

    // 1. Linear static solve (beta=0 at u=0 -> K_0 = EA/L)
    let case_lin = build_bar_case(length, ea, 0.0, force);
    let assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_element_kernel(Arc::new(NonlinearCubicBarKernel))
    .unwrap();

    let phys = assembler
        .assemble_linear_subcase(&case_lin, 1, VersionChain::new())
        .unwrap();
    let spc = Arc::new(
        SpcEliminationPass::try_new(
            fem_ir::extract_spc_prescribed(&case_lin.constraint_sets[&1], &phys.dof_layout)
                .unwrap(),
        )
        .unwrap(),
    );
    let (red, tok) = spc.forward(phys.into_initial_reduced()).unwrap();
    let llt = FaerLltSolver::new(FaerLltConfig::default()).unwrap();
    let sym = llt
        .analyze_typed(&red.matrix.pattern(), red.versions.pattern)
        .unwrap();
    let fac = llt
        .factorize_typed(&sym, &red.matrix, red.versions.numeric)
        .unwrap();
    let mut u_red = vec![0.0; red.active_dof_count];
    fac.solve_with_stats(&red.rhs, &mut u_red).unwrap();
    let mut stack = RecoveryStack::new();
    stack.push(spc, tok);
    let sol = stack
        .recover(SystemSolution {
            versions: red.versions,
            subcase_id: 1,
            u: u_red,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    let tip_dof = phys.dof_layout.node_dof(NodeId(1), DofKind::Tx).unwrap();
    let u_lin_exact = force * length / ea;
    assert!(
        (sol.u[tip_dof] - u_lin_exact).abs() < 1e-14,
        "Linear custom ElementKernel mismatch: got {}, expected {u_lin_exact}",
        sol.u[tip_dof]
    );

    // 2. Nonlinear cubic-hardening solve via L2 FullNewtonSolver!
    let case_nl = build_bar_case(length, ea, beta, force);
    let phys_nl = assembler
        .assemble_linear_subcase(&case_nl, 1, VersionChain::new())
        .unwrap();
    let spc_nl = SpcEliminationPass::try_new(
        fem_ir::extract_spc_prescribed(&case_nl.constraint_sets[&1], &phys_nl.dof_layout).unwrap(),
    )
    .unwrap();
    let free_dof = phys_nl.dof_layout.node_dof(NodeId(1), DofKind::Tx).unwrap();

    struct CustomBarEvaluator {
        case: CaseIR,
        assembler: FemAssembler,
        phys: fem_ir::PhysicalSystem,
        spc: SpcEliminationPass,
        free_dof: usize,
    }
    impl NonlinearEvaluator for CustomBarEvaluator {
        type CommittedState = FemMaterialState;
        type TrialHandle = FemMaterialState;

        fn num_dofs(&self) -> usize {
            1
        }

        fn evaluate_trial(
            &self,
            committed: &Self::CommittedState,
            u_trial: &[f64],
            load_factor: f64,
            need_tangent: bool,
        ) -> KernelResult<TrialEvaluation<Self::TrialHandle>> {
            let mut u_full = vec![0.0; self.phys.dof_layout.num_dofs()];
            u_full[self.free_dof] = u_trial[0];
            let asm = self.assembler.assemble_tangent_and_internal_forces(
                &self.case,
                &self.phys,
                &u_full,
                committed,
            )?;
            let f_int = vec![asm.f_int[self.free_dof]];
            let f_ext = vec![self.phys.f_ext[self.free_dof] * load_factor];
            let residual = vec![f_ext[0] - f_int[0]];
            let tangent = if need_tangent {
                let mut p = self.phys.clone();
                p.stiffness = asm.tangent;
                let (red, _) = self.spc.forward(p.into_initial_reduced())?;
                Some(red.matrix)
            } else {
                None
            };
            Ok(TrialEvaluation {
                tangent,
                f_int,
                f_ext,
                residual,
                trial: asm.trial_state,
            })
        }

        fn commit_trial(
            &self,
            _committed: &Self::CommittedState,
            _u_converged: &[f64],
            _load_factor: f64,
            trial: Self::TrialHandle,
        ) -> KernelResult<Self::CommittedState> {
            Ok(trial)
        }
    }

    let init_state = assembler.initial_material_state(&case_nl).unwrap();
    let eval = CustomBarEvaluator {
        case: case_nl,
        assembler,
        phys: phys_nl,
        spc: spc_nl,
        free_dof,
    };
    let newton = FullNewtonSolver::new(NewtonConfig {
        method: NewtonMethod::FullNewton,
        rel_tol: 1e-13,
        abs_tol: 1e-13,
        max_iters: 25,
        ..Default::default()
    })
    .unwrap();
    let outcome = newton
        .step_increment(1, &init_state, &[0.0], 1.0, &eval, &llt, None, None)
        .unwrap();
    match outcome {
        StepOutcome::Converged {
            u_converged, stats, ..
        } => {
            let eps = u_converged[0] / length;
            let n_int = ea * eps + beta * eps * eps * eps;
            assert!(
                (n_int - force).abs() / force < 1e-13,
                "Nonlinear custom ElementKernel force balance error: N={n_int}, F={force}"
            );
            assert!(
                stats.iterations <= 10,
                "Expected fast quadratic Newton convergence, took {} iters",
                stats.iterations
            );
        }
        StepOutcome::NotConverged { reason, .. } => {
            panic!("Custom ElementKernel Newton failed: {reason}")
        }
    }
}
