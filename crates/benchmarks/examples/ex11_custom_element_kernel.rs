//! Example 11: Custom External Rust `ElementKernel` + `ElementRegistry` (Nonlinear Cubic-Hardening Bar)
//!
//! Demonstrates zero-core-modification element extensibility:
//! - Defines an external Rust `ElementKernel` (`NonlinearCubicBarKernel`) with axial constitutive
//!   law `N(eps) = EA * eps + beta * eps^3` and registers it on `FemAssembler` via `ElementRegistry`.
//! - Solves both linearly (`SpcEliminationPass` + `FaerLltSolver`) and across 20 nonlinear load
//!   steps via L2 `FullNewtonSolver`, matching the exact cubic root of `EA*(u/L) + beta*(u/L)^3 = F`
//!   to `< 1e-13` with quadratic Newton convergence.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex11_custom_element_kernel`
//!   `cargo run --release -p benchmarks --example ex11_custom_element_kernel -- --json /tmp/ex11.json`

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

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

fn parse_json_arg() -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--json" {
            return args.next();
        }
        if let Some(rest) = arg.strip_prefix("--json=") {
            return Some(rest.to_string());
        }
    }
    None
}

fn write_json(path: &str, value: &serde_json::Value) {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create json output parent dir");
        }
    }
    fs::write(path, serde_json::to_string_pretty(value).unwrap()).expect("write JSON output");
}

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

        let du = [
            ctx.u_elem[3] - ctx.u_elem[0],
            ctx.u_elem[4] - ctx.u_elem[1],
            ctx.u_elem[5] - ctx.u_elem[2],
        ];
        let eps = (du[0] * n[0] + du[1] * n[1] + du[2] * n[2]) / l;
        let axial_force = ea * eps + beta * eps * eps * eps;
        let k_axial = (ea + 3.0 * beta * eps * eps) / l;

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
    block.push_element(ElemId(0), &[NodeId(0), NodeId(1)]).unwrap();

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

/// Exact unique real root of depressed cubic `beta * eps^3 + ea * eps - force = 0` via Cardano.
fn exact_cubic_bar_u(length: f64, ea: f64, beta: f64, force: f64) -> f64 {
    if force == 0.0 {
        return 0.0;
    }
    if beta == 0.0 {
        return force * length / ea;
    }
    let p = ea / beta;
    let q = -force / beta;
    let disc = (0.5 * q).powi(2) + (p / 3.0).powi(3);
    let s = disc.sqrt();
    let eps = (-0.5 * q + s).cbrt() + (-0.5 * q - s).cbrt();
    eps * length
}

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

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    let length = 2.0_f64;
    let ea = 1.0e5_f64;
    let beta = 5.0e7_f64;
    let f_max = 1.2e4_f64;

    let assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_element_kernel(Arc::new(NonlinearCubicBarKernel))
    .unwrap();

    // 1. Linear static solve at F_max (beta = 0 -> K_0 = EA / L)
    let case_lin = build_bar_case(length, ea, 0.0, f_max);
    let phys_lin = assembler
        .assemble_linear_subcase(&case_lin, 1, VersionChain::new())
        .unwrap();
    let spc_lin = Arc::new(
        SpcEliminationPass::try_new(
            fem_ir::extract_spc_prescribed(&case_lin.constraint_sets[&1], &phys_lin.dof_layout)
                .unwrap(),
        )
        .unwrap(),
    );
    let (red_lin, tok_lin) = spc_lin.forward(phys_lin.into_initial_reduced()).unwrap();
    let llt = FaerLltSolver::new(FaerLltConfig::default()).unwrap();
    let sym_lin = llt
        .analyze_typed(&red_lin.matrix.pattern(), red_lin.versions.pattern)
        .unwrap();
    let fac_lin = llt
        .factorize_typed(&sym_lin, &red_lin.matrix, red_lin.versions.numeric)
        .unwrap();
    let mut u_red_lin = vec![0.0; red_lin.active_dof_count];
    fac_lin.solve_with_stats(&red_lin.rhs, &mut u_red_lin).unwrap();
    let mut stack = RecoveryStack::new();
    stack.push(spc_lin, tok_lin);
    let sol_lin = stack
        .recover(SystemSolution {
            versions: red_lin.versions,
            subcase_id: 1,
            u: u_red_lin,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    let tip_dof_lin = phys_lin.dof_layout.node_dof(NodeId(1), DofKind::Tx).unwrap();
    let u_lin_max_comp = sol_lin.u[tip_dof_lin];
    let u_lin_max_exact = f_max * length / ea;
    let linear_rel_err = (u_lin_max_comp - u_lin_max_exact).abs() / u_lin_max_exact;
    assert!(linear_rel_err < 1e-14);

    // 2. Nonlinear load-stepping curve via L2 FullNewtonSolver (20 load steps from 0 to F_max)
    let case_nl = build_bar_case(length, ea, beta, f_max);
    let phys_nl = assembler
        .assemble_linear_subcase(&case_nl, 1, VersionChain::new())
        .unwrap();
    let spc_nl = SpcEliminationPass::try_new(
        fem_ir::extract_spc_prescribed(&case_nl.constraint_sets[&1], &phys_nl.dof_layout).unwrap(),
    )
    .unwrap();
    let free_dof = phys_nl.dof_layout.node_dof(NodeId(1), DofKind::Tx).unwrap();

    let mut committed = assembler.initial_material_state(&case_nl).unwrap();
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

    let n_steps = 20usize;
    let mut forces = Vec::with_capacity(n_steps + 1);
    let mut u_nl_comp = Vec::with_capacity(n_steps + 1);
    let mut u_nl_exact = Vec::with_capacity(n_steps + 1);
    let mut u_lin_curve = Vec::with_capacity(n_steps + 1);
    let mut k_tangent_comp = Vec::with_capacity(n_steps + 1);
    let mut k_secant_comp = Vec::with_capacity(n_steps + 1);
    let mut newton_iters = Vec::with_capacity(n_steps + 1);

    forces.push(0.0);
    u_nl_comp.push(0.0);
    u_nl_exact.push(0.0);
    u_lin_curve.push(0.0);
    k_tangent_comp.push(ea / length);
    k_secant_comp.push(ea / length);
    newton_iters.push(0usize);

    let mut u_prev = vec![0.0_f64];
    let mut max_nl_u_err = 0.0_f64;
    let mut max_force_bal_err = 0.0_f64;

    for step in 1..=n_steps {
        let lam = (step as f64) / (n_steps as f64);
        let f_step = lam * f_max;
        let outcome = newton
            .step_increment(step, &committed, &u_prev, lam, &eval, &llt, None, None)
            .unwrap();
        match outcome {
            StepOutcome::Converged {
                u_converged,
                trial,
                stats,
            } => {
                let next_state = eval.commit_trial(&committed, &u_converged, lam, trial).unwrap();
                let u_val = u_converged[0];
                let u_ex = exact_cubic_bar_u(length, ea, beta, f_step);
                let eps = u_val / length;
                let n_int = ea * eps + beta * eps.powi(3);
                max_nl_u_err = max_nl_u_err.max((u_val - u_ex).abs() / u_ex);
                max_force_bal_err = max_force_bal_err.max((n_int - f_step).abs() / f_step);

                // Query real assembled tangent stiffness from custom kernel at converged state
                let trial = eval.evaluate_trial(&next_state, &u_converged, lam, true).unwrap();
                let k_tan = trial.tangent.unwrap().values()[0];

                forces.push(f_step);
                u_nl_comp.push(u_val);
                u_nl_exact.push(u_ex);
                u_lin_curve.push(u_lin_max_comp * lam);
                k_tangent_comp.push(k_tan);
                k_secant_comp.push(f_step / u_val);
                newton_iters.push(stats.iterations);

                u_prev = u_converged;
                committed = next_state;
            }
            StepOutcome::NotConverged { reason, .. } => {
                panic!("Custom ElementKernel Newton failed at step {step}: {reason}")
            }
        }
    }
    assert!(max_nl_u_err < 1e-13);
    assert!(max_force_bal_err < 1e-13);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 11: External Custom Rust ElementKernel + ElementRegistry ===");
    println!(
        "Model:     Custom NonlinearCubicBarKernel (L={length} m, EA={ea:.1e}, beta={beta:.1e}, F_max={f_max:.1e} N, {n_steps} Newton steps)"
    );
    println!(
        "Computed:  Linear u(F_max)={u_lin_max_comp:.6} m | Nonlinear u(F_max)={:.6} m, K_t(F_max)={:.1} N/m ({:.2}x K_0)",
        *u_nl_comp.last().unwrap(),
        *k_tangent_comp.last().unwrap(),
        *k_tangent_comp.last().unwrap() / (ea / length)
    );
    println!(
        "Reference: Exact linear err={linear_rel_err:.2e} | Exact Cardano cubic root err={max_nl_u_err:.2e}, force_bal={max_force_bal_err:.2e} | runtime={elapsed_ms:.1} ms"
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex11_custom_element_kernel",
            "title": "External Rust ElementKernel & ElementRegistry (Nonlinear Cubic-Hardening Bar)",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": format!("External NonlinearCubicBarKernel registered on ElementRegistry (L={length}, EA={ea:.1e}, beta={beta:.1e})"),
                "computed": format!("Linear u={u_lin_max_comp:.5} m vs Nonlinear u={:.5} m (stiffening {:.2}x)", *u_nl_comp.last().unwrap(), *k_tangent_comp.last().unwrap() / (ea / length)),
                "reference": format!("Exact analytical Cardano cubic root (max u err={max_nl_u_err:.2e}, linear err={linear_rel_err:.2e})")
            },
            "metrics": {
                "linear_rel_err": linear_rel_err,
                "nonlinear_max_u_rel_err": max_nl_u_err,
                "nonlinear_max_force_balance_err": max_force_bal_err,
                "initial_stiffness_k0": ea / length,
                "final_tangent_stiffness": *k_tangent_comp.last().unwrap(),
                "stiffening_ratio": *k_tangent_comp.last().unwrap() / (ea / length)
            },
            "plot_data": {
                "length": length,
                "EA": ea,
                "beta": beta,
                "F": forces,
                "u_computed": u_nl_comp,
                "u_exact": u_nl_exact,
                "u_linear": u_lin_curve,
                "k_tangent": k_tangent_comp,
                "k_secant": k_secant_comp,
                "k_linear": ea / length,
                "newton_iters": newton_iters
            }
        });
        write_json(&path, &payload);
    }
}
