//! Example 06: 3D Cantilever `SOL 103` Normal Modes, `SOL 105` Euler Buckling & Craig-Bampton CMS
//!
//! Demonstrates modal analysis, linear buckling, and superelement reduction:
//! 1. **3D Cantilever `Hex8` (`24x2x2`, 648 active DOFs) `SOL 103` vs Craig-Bampton CMS (`39` DOFs,
//!    93.98% DOF reduction)**: reproduces first 5 full-model natural frequencies to `< 0.2%` plus
//!    exact static boundary-load recovery (`< 1e-11`) and mode shapes `phi_1..3(x)`.
//! 2. **`SOL 105` Linear Euler Column Buckling** (`ControlSession::solve_sol105`) for both
//!    fixed-free (`P_cr = pi^2 E I / (4 L^2)`) and pinned-pinned (`P_cr = pi^2 E I / L^2`) columns.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex06_fem_modal_buckling_cms`
//!   `cargo run --release -p benchmarks --example ex06_fem_modal_buckling_cms -- --json /tmp/ex06.json`

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use control::ControlSession;
use deck::{DeckImporter, ImportOptions, NastranImporter};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    ExternalIdMap, IndependentLoadCase, LoadSet, MaterialId, MaterialSpec, MeshIR, NodalLoad,
    NodeId, PropertyId, PropertySpec, RecoveryStack, SectionSpec, SystemPass, SystemSolution,
};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kits::algebra::LinearSolver;
use plugin_fem::{
    assemble_mass_matrix, build_craig_bampton, solve_full_sparse_eigenmodes, CmsConfig,
    FemAssembler, FemAssemblyConfig,
};
use plugin_materials::constitutive_model_from_spec;
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};
use plugin_solvers::EliminationConstraintPass;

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

fn extract_dominant_centerline_mode(
    phi: &[f64],
    dof_layout: &fem_ir::DofLayout,
    nx: usize,
    ny: usize,
    nz: usize,
) -> (Vec<f64>, &'static str) {
    let nid_of = |ix: usize| -> NodeId {
        NodeId(((nz / 2) * (ny + 1) + (ny / 2)) * (nx + 1) + ix)
    };
    let mut max_y = 0.0_f64;
    let mut max_z = 0.0_f64;
    let mut max_x = 0.0_f64;
    for ix in 0..=nx {
        let n = nid_of(ix);
        max_x = max_x.max(phi[dof_layout.node_dof(n, DofKind::Tx).unwrap()].abs());
        max_y = max_y.max(phi[dof_layout.node_dof(n, DofKind::Ty).unwrap()].abs());
        max_z = max_z.max(phi[dof_layout.node_dof(n, DofKind::Tz).unwrap()].abs());
    }
    let (dk, axis) = if max_z >= max_y && max_z >= max_x {
        (DofKind::Tz, "Z-bending")
    } else if max_y >= max_x {
        (DofKind::Ty, "Y-bending")
    } else {
        (DofKind::Tx, "X-axial")
    };
    let mut vals: Vec<f64> = (0..=nx)
        .map(|ix| phi[dof_layout.node_dof(nid_of(ix), dk).unwrap()])
        .collect();
    let tip = *vals.last().unwrap();
    let peak = vals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1e-15);
    let sign = if tip < 0.0 { -1.0 } else { 1.0 };
    for v in &mut vals {
        *v = sign * (*v) / peak;
    }
    (vals, axis)
}

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    // ========================================================================
    // Part 1: 3D Cantilever Hex8 (24x2x2) Full SOL 103 vs Craig-Bampton CMS
    // ========================================================================
    let (l, w, h) = (10.0_f64, 1.0_f64, 0.6_f64);
    let (nx, ny, nz) = (24usize, 2usize, 2usize);
    let e_mod = 210.0e9_f64;
    let nu = 0.3_f64;
    let rho = 7850.0_f64;

    let mut coords = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    let nid_of = |ix: usize, iy: usize, iz: usize| -> NodeId {
        NodeId((iz * (ny + 1) + iy) * (nx + 1) + ix)
    };
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                coords.push([
                    l * (ix as f64) / (nx as f64),
                    w * (iy as f64) / (ny as f64),
                    h * (iz as f64) / (nz as f64),
                ]);
            }
        }
    }
    let mut blk = ElementBlock::new(CellType::Hex8, PropertyId(1));
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let eid = ElemId(blk.elem_ids.len());
                blk.elem_ids.push(eid);
                blk.connectivity.extend_from_slice(&[
                    nid_of(ix, iy, iz),
                    nid_of(ix + 1, iy, iz),
                    nid_of(ix + 1, iy + 1, iz),
                    nid_of(ix, iy + 1, iz),
                    nid_of(ix, iy, iz + 1),
                    nid_of(ix + 1, iy, iz + 1),
                    nid_of(ix + 1, iy + 1, iz + 1),
                    nid_of(ix, iy + 1, iz + 1),
                ]);
            }
        }
    }
    let n_nodes = coords.len();
    let n_elems = blk.elem_ids.len();
    let mesh = Arc::new(MeshIR {
        coords,
        blocks: vec![blk],
        external_ids: ExternalIdMap::one_based(n_nodes, n_elems),
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        groups: vec![],
        units_tag: None,
    });
    let case = CaseIR {
        name: "cms_cantilever_3d".to_string(),
        mesh: mesh.clone(),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "steel".to_string(),
                model_plugin_id: "mat.elastic".to_string(),
                params: BTreeMap::from([
                    ("E".to_string(), e_mod),
                    ("nu".to_string(), nu),
                    ("rho".to_string(), rho),
                ]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "solid".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::new(),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "modes".to_string(),
            load_set_id: None,
            constraint_set_id: None,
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
        springs: vec![],
        bushings: vec![],
        point_masses: vec![],
        scalar_masses: vec![],
        scalar_points: vec![],
        wtmass: 1.0,
        thermal_load_sets: BTreeMap::new(),
        sol_type: fem_ir::SolutionType::NormalModes103,
        eigen_methods: BTreeMap::new(),
        coupled_mass: true,
        frequency_tables: BTreeMap::new(),
        table_d1s: BTreeMap::new(),
        darea_loads: vec![],
        rload1s: vec![],
        rload2s: vec![],
        dload_combos: BTreeMap::new(),
        lseqs: vec![],
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps: BTreeMap::new(),
        tload1s: vec![],
        tload2s: vec![],
        nlparms: BTreeMap::new(),
        nlgeom: false,
        contact_pairs: vec![],
    };

    let mut asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    });
    for (&mid, mspec) in &case.materials {
        asm.register_material(mid, constitutive_model_from_spec(mspec).unwrap());
    }
    let phys = asm.assemble_linear_subcase(&case, 1, VersionChain::new()).unwrap();
    let mass = assemble_mass_matrix(&case, &phys.dof_layout, MatrixStorage::General, true).unwrap();

    let mut fixed_dofs = Vec::new();
    let mut boundary_dofs = Vec::new();
    for iz in 0..=nz {
        for iy in 0..=ny {
            let root = nid_of(0, iy, iz);
            let tip = nid_of(nx, iy, iz);
            for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                fixed_dofs.push(phys.dof_layout.node_dof(root, dk).unwrap());
                boundary_dofs.push(phys.dof_layout.node_dof(tip, dk).unwrap());
            }
        }
    }

    let solver = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let cb = build_craig_bampton(
        &phys.stiffness,
        &mass,
        &boundary_dofs,
        &fixed_dofs,
        &solver,
        CmsConfig {
            num_fixed_interface_modes: 12,
            ..CmsConfig::default()
        },
    )
    .expect("build_craig_bampton");

    let cms_modes = cb.solve_eigenmodes(5, &[]).expect("CMS eigenmodes");
    let full_modes = solve_full_sparse_eigenmodes(
        &phys.stiffness,
        &mass,
        &fixed_dofs,
        5,
        &solver,
        1e-11,
        120,
    )
    .expect("Full sparse eigenmodes");

    let mut freq_rel_errs = Vec::with_capacity(5);
    let mut max_freq_err = 0.0_f64;
    for r in 0..5 {
        let rel = (cms_modes.frequencies_hz[r] - full_modes.frequencies_hz[r]).abs()
            / full_modes.frequencies_hz[r];
        freq_rel_errs.push(rel);
        max_freq_err = max_freq_err.max(rel);
    }
    assert!(max_freq_err < 0.002);

    // Static tip load recovery comparison (CMS Guyan modes are exact!)
    let mut f_tip = vec![0.0; phys.dof_layout.num_dofs()];
    let tip_center = nid_of(nx, ny / 2, nz / 2);
    let tip_tz = phys.dof_layout.node_dof(tip_center, DofKind::Tz).unwrap();
    f_tip[tip_tz] = -10_000.0;
    let (_q_cb, u_cb_static) = cb.solve_static(&f_tip, &[]).unwrap();

    let mut cset_full = ConstraintSet::new(1, "root");
    let mut cid = 1u32;
    for iz in 0..=nz {
        for iy in 0..=ny {
            for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                cset_full.add_spc(ConstraintId(cid), nid_of(0, iy, iz), dk, 0.0);
                cid += 1;
            }
        }
    }
    let mut lset_full = LoadSet::default();
    lset_full.id = 1;
    lset_full.name = "tip".to_string();
    lset_full.nodal_loads.push(NodalLoad {
        node: tip_center,
        dof: DofKind::Tz,
        value: -10_000.0,
    });
    let mut case_static = case.clone();
    case_static.constraint_sets.insert(1, cset_full);
    case_static.load_sets.insert(1, lset_full);
    if let AnalysisSequence::IndependentCases(ref mut lcs) = case_static.analysis {
        lcs[0].constraint_set_id = Some(1);
        lcs[0].load_set_id = Some(1);
    }
    let phys_st = asm
        .assemble_linear_subcase(&case_static, 1, VersionChain::new())
        .unwrap();
    let elim = Arc::new(
        EliminationConstraintPass::try_new(
            phys_st.constraints_support.clone(),
            phys_st.constraints_mpc.clone(),
        )
        .unwrap(),
    );
    let mut stack = RecoveryStack::new();
    let (red, tok) = elim.forward(phys_st.into_initial_reduced()).unwrap();
    stack.push(elim, tok);
    let sym = solver.analyze(&red.matrix.pattern(), red.versions.pattern).unwrap();
    let fac = solver
        .factorize(sym.as_ref(), &red.matrix, red.versions.numeric)
        .unwrap();
    let mut u_red = vec![0.0; red.rhs.len()];
    fac.solve(&red.rhs, &mut u_red).unwrap();
    let u_full_static = stack
        .recover(SystemSolution {
            versions: red.versions,
            subcase_id: 1,
            u: u_red,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap()
        .u;
    let static_rel_err =
        (u_cb_static[tip_tz] - u_full_static[tip_tz]).abs() / u_full_static[tip_tz].abs();
    assert!(static_rel_err < 1e-11);

    let x_beam: Vec<f64> = (0..=nx).map(|ix| l * (ix as f64) / (nx as f64)).collect();
    let (phi1_full, axis1) =
        extract_dominant_centerline_mode(&full_modes.full_modes[0], &phys.dof_layout, nx, ny, nz);
    let (phi2_full, axis2) =
        extract_dominant_centerline_mode(&full_modes.full_modes[1], &phys.dof_layout, nx, ny, nz);
    let (phi3_full, axis3) =
        extract_dominant_centerline_mode(&full_modes.full_modes[2], &phys.dof_layout, nx, ny, nz);
    let (phi1_cms, _) =
        extract_dominant_centerline_mode(&cms_modes.full_modes[0], &phys.dof_layout, nx, ny, nz);
    let (phi2_cms, _) =
        extract_dominant_centerline_mode(&cms_modes.full_modes[1], &phys.dof_layout, nx, ny, nz);
    let (phi3_cms, _) =
        extract_dominant_centerline_mode(&cms_modes.full_modes[2], &phys.dof_layout, nx, ny, nz);

    // ========================================================================
    // Part 2: SOL 105 Euler Column Buckling (Fixed-Free & Pinned-Pinned)
    // ========================================================================
    let l_col = 4.0_f64;
    let e_col = 2.0e11_f64;
    let a_col = 1.0e-3_f64;
    let i1_col = 1.0e-6_f64;
    let i2_col = 4.0e-6_f64;
    let p_ref = 1000.0_f64;
    let n_col = 16usize;
    let dx_col = l_col / (n_col as f64);

    let run_euler_col = |pinned: bool| -> (f64, Vec<f64>, Vec<f64>) {
        let spc_lines = if pinned {
            format!("SPC1, 1, 1234, 1\nSPC1, 1, 23, {}\n", n_col + 1)
        } else {
            "SPC1, 1, 123456, 1\n".to_string()
        };
        let mut bdf = format!(
            "SOL 105\nCEND\nSPC = 1\nSUBCASE 1\n  LOAD = 1\nSUBCASE 2\n  STATSUB = 1\n  METHOD = 1\nBEGIN BULK\n\
             EIGRL, 1, , , 2\n\
             MAT1, 1, {e_col:.6E}, , 0.3\n\
             PBAR, 1, 1, {a_col:.6E}, {i1_col:.6E}, {i2_col:.6E}, 2.0E-6\n\
             {spc_lines}\
             FORCE, 1, {}, 0, 1.0, -{p_ref:.4}, 0.0, 0.0\n",
            n_col + 1
        );
        for i in 0..=n_col {
            let gid = i + 1;
            bdf.push_str(&format!("GRID, {gid}, , {:.8}, 0.0, 0.0\n", (i as f64) * dx_col));
            if i > 0 {
                bdf.push_str(&format!("CBAR, {i}, 1, {i}, {gid}, 0.0, 1.0, 0.0\n"));
            }
        }
        bdf.push_str("ENDDATA\n");
        let (c_col, _) = NastranImporter
            .import_str(&bdf, &ImportOptions::default())
            .expect("import SOL 105 BDF");
        let mut sess = ControlSession::new(c_col.clone()).unwrap();
        let res = sess.solve_sol105(None, None, None).unwrap();
        let sc = res.first_subcase().unwrap();
        let p_cr = sc.modes[0].eigenvalue * p_ref;
        let xs: Vec<f64> = (0..=n_col).map(|i| (i as f64) * dx_col).collect();
        let mut phi_y: Vec<f64> = (0..=n_col)
            .map(|i| {
                let nid = c_col.mesh.external_ids.internal_node_id((i + 1) as i64).unwrap();
                sc.modes[0].phi_full[sc.dof_layout.node_dof(nid, DofKind::Ty).unwrap()]
            })
            .collect();
        let peak = phi_y.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1e-15);
        let mid_sign = if phi_y[n_col / 2] < 0.0 { -1.0 } else { 1.0 };
        for v in &mut phi_y {
            *v = mid_sign * (*v) / peak;
        }
        (p_cr, xs, phi_y)
    };

    let (p_cr_ff_got, col_x, buckle_ff_phi) = run_euler_col(false);
    let (p_cr_pp_got, _, buckle_pp_phi) = run_euler_col(true);
    let p_cr_ff_exact = PI * PI * e_col * i1_col / (4.0 * l_col * l_col);
    let p_cr_pp_exact = PI * PI * e_col * i1_col / (l_col * l_col);
    let err_ff = (p_cr_ff_got - p_cr_ff_exact).abs() / p_cr_ff_exact;
    let err_pp = (p_cr_pp_got - p_cr_pp_exact).abs() / p_cr_pp_exact;
    assert!(err_ff < 1e-4);
    assert!(err_pp < 2e-4);

    let buckle_ff_exact: Vec<f64> = col_x
        .iter()
        .map(|&x| 1.0 - (0.5 * PI * x / l_col).cos())
        .collect();
    let buckle_pp_exact: Vec<f64> = col_x.iter().map(|&x| (PI * x / l_col).sin()).collect();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 06: 3D Cantilever SOL 103, SOL 105 Buckling & Craig-Bampton CMS ===");
    println!(
        "Model:     3D Hex8 cantilever ({} -> {} DOFs, {:.2}% CMS reduction) + Euler columns (L={l_col} m)",
        cb.active_full_dofs(),
        cb.reduced_dofs(),
        cb.reduction_ratio() * 100.0
    );
    println!(
        "Computed:  Mode 1..5 Full={:?} Hz vs CMS={:?} Hz | Buckling FF={p_cr_ff_got:.2} N, PP={p_cr_pp_got:.2} N",
        full_modes.frequencies_hz.iter().map(|f| (f * 100.0).round() / 100.0).collect::<Vec<_>>(),
        cms_modes.frequencies_hz.iter().map(|f| (f * 100.0).round() / 100.0).collect::<Vec<_>>()
    );
    println!(
        "Reference: CMS max 5-mode freq err={:.4}%, static err={static_rel_err:.2e} | Euler P_cr err: FF={:.4}%, PP={:.4}% | runtime={elapsed_ms:.1} ms",
        100.0 * max_freq_err,
        100.0 * err_ff,
        100.0 * err_pp
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex06_fem_modal_buckling_cms",
            "title": "3D Cantilever SOL 103 Modes, SOL 105 Euler Buckling & Craig-Bampton CMS",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": format!("3D Hex8 cantilever ({} -> {} CMS DOFs, {:.2}% reduction) + SOL 105 Euler columns", cb.active_full_dofs(), cb.reduced_dofs(), cb.reduction_ratio() * 100.0),
                "computed": format!("CMS 5-mode max err={:.4}%, Euler FF P_cr={p_cr_ff_got:.1} N, PP P_cr={p_cr_pp_got:.1} N", 100.0 * max_freq_err),
                "reference": format!("Full sparse SOL 103 + exact Euler formulas (FF={p_cr_ff_exact:.1} N, PP={p_cr_pp_exact:.1} N)")
            },
            "metrics": {
                "full_active_dofs": cb.active_full_dofs(),
                "cms_reduced_dofs": cb.reduced_dofs(),
                "dof_reduction_ratio": cb.reduction_ratio(),
                "cms_max_freq_rel_err": max_freq_err,
                "cms_static_rel_err": static_rel_err,
                "euler_ff_rel_err": err_ff,
                "euler_pp_rel_err": err_pp
            },
            "plot_data": {
                "cms": {
                    "full_dofs": cb.active_full_dofs(),
                    "cms_dofs": cb.reduced_dofs(),
                    "boundary_dofs": boundary_dofs.len(),
                    "fixed_interface_modes": 12,
                    "dof_reduction_ratio": cb.reduction_ratio(),
                    "dof_reduction_pct": cb.reduction_ratio() * 100.0,
                    "mode_indices": [1, 2, 3, 4, 5],
                    "freqs_full_hz": full_modes.frequencies_hz,
                    "freqs_cms_hz": cms_modes.frequencies_hz,
                    "freq_rel_errors": freq_rel_errs,
                    "static_tip_full": u_full_static[tip_tz],
                    "static_tip_cms": u_cb_static[tip_tz],
                    "x": x_beam,
                    "phi_1_full": phi1_full,
                    "phi_2_full": phi2_full,
                    "phi_3_full": phi3_full,
                    "phi_1_cms": phi1_cms,
                    "phi_2_cms": phi2_cms,
                    "phi_3_cms": phi3_cms,
                    "mode_axes": [axis1, axis2, axis3]
                },
                "buckling": {
                    "column_length": l_col,
                    "fixed_free_computed": p_cr_ff_got,
                    "fixed_free_exact": p_cr_ff_exact,
                    "pinned_pinned_computed": p_cr_pp_got,
                    "pinned_pinned_exact": p_cr_pp_exact,
                    "x": col_x,
                    "phi_ff_computed": buckle_ff_phi,
                    "phi_ff_exact": buckle_ff_exact,
                    "phi_pp_computed": buckle_pp_phi,
                    "phi_pp_exact": buckle_pp_exact
                }
            }
        });
        write_json(&path, &payload);
    }
}
