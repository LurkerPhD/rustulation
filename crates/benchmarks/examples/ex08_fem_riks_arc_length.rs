//! Example 08: Von Mises Shallow Two-Bar Truss Snap-Through via Crisfield Riks `ArcLengthSolver`
//!
//! Traces the complete geometrically nonlinear Total Lagrangian equilibrium path of the classic
//! Von Mises shallow symmetric two-bar truss (`a = 10.0, H = 1.0, L = 20.0`) past BOTH upper and
//! lower limit points, through the unstable softening snap-through branch, and onto the second
//! stable branch, matching exact analytical `P(delta) = (E A / L0^3) delta (2H - delta)(H - delta)`
//! to `< 1e-6`.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex08_fem_riks_arc_length`
//!   `cargo run --release -p benchmarks --example ex08_fem_riks_arc_length -- --json /tmp/ex08.json`

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    ExternalIdMap, IndependentLoadCase, LoadSet, MaterialId, MaterialSpec, MeshIR, NodalLoad,
    NodeId, PropertyId, PropertySpec, SectionSpec,
};
use kernel::data_plane::MatrixStorage;
use plugin_fem::{ArcLengthConfig, ArcLengthSolver, FemAssembler, TotalLagrangianEvaluator};
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};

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

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    let a = 10.0_f64; // half-span
    let l_span = 2.0 * a; // total span L = 20.0
    let h = 1.0_f64; // apex height H = 1.0
    let l0 = (a * a + h * h).sqrt();
    let e_mod = 1.0e6_f64;
    let area = 1.0_f64;

    let p_exact_fn = |delta: f64| -> f64 {
        (e_mod * area / l0.powi(3)) * delta * (2.0 * h - delta) * (h - delta)
    };
    let p_cr = (2.0 / (3.0 * 3.0_f64.sqrt())) * (e_mod * area * h.powi(3) / l0.powi(3));

    let mut block = ElementBlock::new(CellType::Line2, PropertyId(1));
    block.push_element(ElemId(0), &[NodeId(0), NodeId(2)]).unwrap();
    block.push_element(ElemId(1), &[NodeId(1), NodeId(2)]).unwrap();

    let mesh = MeshIR {
        coords: vec![[-a, 0.0, 0.0], [a, 0.0, 0.0], [0.0, h, 0.0]],
        blocks: vec![block],
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        groups: Vec::new(),
        external_ids: ExternalIdMap::default(),
        units_tag: None,
    };

    let materials = BTreeMap::from([(
        MaterialId(1),
        MaterialSpec {
            id: MaterialId(1),
            name: "steel_rod".to_string(),
            model_plugin_id: "mat.elastic".to_string(),
            params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), 0.3)]),
            aliases: vec![],
        },
    )]);
    let properties = BTreeMap::from([(
        PropertyId(1),
        PropertySpec {
            id: PropertyId(1),
            name: "truss_bar".to_string(),
            material_id: MaterialId(1),
            section: SectionSpec::rod(area, 0.0, 0.0, 0.0),
            aliases: vec![],
        },
    )]);

    let mut cset = ConstraintSet::new(1, "pins");
    let mut cid = 1u32;
    for nid in [NodeId(0), NodeId(1)] {
        for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            cset.add_spc(ConstraintId(cid), nid, dk, 0.0);
            cid += 1;
        }
    }
    cset.add_spc(ConstraintId(cid), NodeId(2), DofKind::Tz, 0.0);

    let mut load_set = LoadSet::default();
    load_set.id = 1;
    load_set.name = "apex_down".to_string();
    load_set.nodal_loads.push(NodalLoad {
        node: NodeId(2),
        dof: DofKind::Ty,
        value: -p_cr,
    });

    let case = CaseIR {
        name: "von_mises_truss_snap_through".to_string(),
        mesh: Arc::new(mesh),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, load_set)]),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "SNAP".to_string(),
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
        thermal_load_sets: BTreeMap::new(),
        sol_type: fem_ir::SolutionType::NonlinearStatic106,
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
        nlgeom: true,
        contact_pairs: Vec::new(),
    };

    let dof_layout =
        FemAssembler::build_dof_layout_for_case(&case, Some(&case.constraint_sets[&1])).unwrap();
    let n_dofs = dof_layout.num_dofs();
    let mut f_ref = vec![0.0; n_dofs];
    let apex_tx = dof_layout.node_dof(NodeId(2), DofKind::Tx).unwrap();
    let apex_ty = dof_layout.node_dof(NodeId(2), DofKind::Ty).unwrap();
    f_ref[apex_ty] = -p_cr;

    let mut fixed = Vec::new();
    for nid in [NodeId(0), NodeId(1)] {
        for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            fixed.push(dof_layout.node_dof(nid, dk).unwrap());
        }
    }
    fixed.push(dof_layout.node_dof(NodeId(2), DofKind::Tz).unwrap());

    let finite_models = BTreeMap::new();
    let evaluator = TotalLagrangianEvaluator {
        case: &case,
        dof_layout: &dof_layout,
        finite_models: &finite_models,
        storage: MatrixStorage::General,
    };

    let arc_solver = ArcLengthSolver::new(ArcLengthConfig {
        initial_arc_length: 0.08,
        min_arc_length: 1e-5,
        max_arc_length: 0.12,
        psi: 0.25 / p_cr,
        max_steps: 60,
        max_iters_per_step: 25,
        desired_iters: 4,
        max_cutbacks: 10,
        residual_tol: 1e-11,
        initial_sign: 1.0,
        target_lambda: None,
        max_disp_norm: Some(2.35 * h),
        max_total_arc_length: None,
    });
    let linear_solver = FaerLuSolver::new(FaerLuConfig::default()).unwrap();

    let res = arc_solver
        .solve(&evaluator, &f_ref, &fixed, &linear_solver)
        .expect("Crisfield Riks ArcLengthSolver");
    assert!(res.limit_points_crossed >= 2);

    let mut steps_idx = Vec::with_capacity(res.steps.len() + 1);
    let mut deltas = Vec::with_capacity(res.steps.len() + 1);
    let mut lambdas = Vec::with_capacity(res.steps.len() + 1);
    let mut p_computed = Vec::with_capacity(res.steps.len() + 1);
    let mut p_exact = Vec::with_capacity(res.steps.len() + 1);
    let mut apex_x_path = Vec::with_capacity(res.steps.len() + 1);
    let mut apex_y_path = Vec::with_capacity(res.steps.len() + 1);

    // Include unloaded origin (delta = 0, P = 0)
    steps_idx.push(0usize);
    deltas.push(0.0);
    lambdas.push(0.0);
    p_computed.push(0.0);
    p_exact.push(0.0);
    apex_x_path.push(0.0);
    apex_y_path.push(h);

    let mut max_p_rel_err = 0.0_f64;
    let mut peak_idx = 0usize;
    let mut peak_lam = f64::NEG_INFINITY;
    let mut valley_idx = 0usize;
    let mut valley_lam = f64::INFINITY;

    for (k, st) in res.steps.iter().enumerate() {
        let delta = -st.u[apex_ty];
        let p_num = st.lambda * p_cr;
        let p_ana = p_exact_fn(delta);
        let rel = (p_num - p_ana).abs() / p_cr;
        max_p_rel_err = max_p_rel_err.max(rel);
        if st.lambda > peak_lam && delta < h {
            peak_lam = st.lambda;
            peak_idx = k + 1;
        }
        if st.lambda < valley_lam {
            valley_lam = st.lambda;
            valley_idx = k + 1;
        }
        steps_idx.push(st.step);
        deltas.push(delta);
        lambdas.push(st.lambda);
        p_computed.push(p_num);
        p_exact.push(p_ana);
        apex_x_path.push(st.u[apex_tx]);
        apex_y_path.push(h + st.u[apex_ty]);
    }
    assert!(max_p_rel_err < 1e-6);

    // Pick 3 key states from real solver steps: upper limit point, mid snap-through (closest to delta=H), lower limit point
    let mid_idx = deltas
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - h).abs().total_cmp(&(*b - h).abs()))
        .map(|(i, _)| i)
        .unwrap();
    let last_idx = deltas.len() - 1;

    let make_state = |label: &str, idx: usize| {
        serde_json::json!({
            "label": label,
            "step": steps_idx[idx],
            "delta": deltas[idx],
            "lambda": lambdas[idx],
            "P_computed": p_computed[idx],
            "P_exact": p_exact[idx],
            "apex_pos": [apex_x_path[idx], apex_y_path[idx]]
        })
    };
    let key_states = vec![
        make_state("Upper Limit Point (Peak)", peak_idx),
        make_state("Unstable Midpoint (Snap-Through)", mid_idx),
        make_state("Lower Limit Point (Valley)", valley_idx),
        make_state("Second Stable Branch (Inverted)", last_idx),
    ];

    // Smooth dense analytical reference curve on [0, max_delta]
    let d_max = *deltas.last().unwrap();
    let n_ref = 200usize;
    let delta_ref: Vec<f64> = (0..=n_ref)
        .map(|i| d_max * (i as f64) / (n_ref as f64))
        .collect();
    let p_ref_curve: Vec<f64> = delta_ref.iter().map(|&d| p_exact_fn(d)).collect();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 08: Von Mises Shallow Two-Bar Truss Snap-Through (Crisfield Riks) ===");
    println!(
        "Model:     2-bar Total Lagrangian truss (span L={l_span}, half-span a={a}, height H={h}, E={e_mod:.1e}, A={area})"
    );
    println!(
        "Computed:  {} Riks steps, {} limit points crossed, peak lambda={peak_lam:.5}, valley lambda={valley_lam:.5}, final delta={d_max:.4}",
        res.steps.len(),
        res.limit_points_crossed
    );
    println!(
        "Reference: Exact P_cr={p_cr:.4} | max_P_rel_err={max_p_rel_err:.2e} (<1e-6), max_res={:.2e} | runtime={elapsed_ms:.1} ms",
        res.max_relative_residual
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex08_fem_riks_arc_length",
            "title": "Von Mises Shallow Truss Snap-Through (Crisfield Riks Arc-Length)",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": format!("Von Mises two-bar Total Lagrangian shallow truss (H={h}, L={l_span}, L0={l0:.3})"),
                "computed": format!("{} arc-length steps traversing {} limit points (peak lam={peak_lam:.4}, valley lam={valley_lam:.4})", res.steps.len(), res.limit_points_crossed),
                "reference": format!("Exact analytical snap-through curve P(delta), max rel err={max_p_rel_err:.2e}")
            },
            "metrics": {
                "num_steps": res.steps.len(),
                "limit_points_crossed": res.limit_points_crossed,
                "p_cr_exact": p_cr,
                "peak_lambda": peak_lam,
                "valley_lambda": valley_lam,
                "final_delta": d_max,
                "max_p_rel_err": max_p_rel_err,
                "max_relative_residual": res.max_relative_residual
            },
            "plot_data": {
                "geometry": {
                    "H": h,
                    "L": l_span,
                    "half_span_a": a,
                    "bar_length_L0": l0,
                    "supports": [[-a, 0.0], [a, 0.0]],
                    "initial_apex": [0.0, h]
                },
                "key_states": key_states,
                "step": steps_idx,
                "delta": deltas,
                "lambda": lambdas,
                "P_computed": p_computed,
                "P_exact": p_exact,
                "P_cr": p_cr,
                "delta_exact_curve": delta_ref,
                "P_exact_curve": p_ref_curve
            }
        });
        write_json(&path, &payload);
    }
}
