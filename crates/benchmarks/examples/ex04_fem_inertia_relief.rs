//! Example 04: Free-Free Beam Inertia Relief via `SUPORT` / `SUPORT1` (`control::run_sol101`)
//!
//! Solves an unconstrained free-free `CBAR` beam under unbalanced transverse loads using
//! NASTRAN `SUPORT` / `SUPORT1` + `PARAM, INREL, -1` through `control::run_sol101`:
//! 1. **Subcase 1 (Center load `P` at `x = L/2`, `SUPORT` at center)**: uniform inertia relief
//!    load `q_in(x) = -P/L`, exact tip deflection `v(0) = v(L) = -P L^3 / (128 E I)`, exact peak
//!    bending moment `|M_max| = P L / 8`, and `SUPORT` reactions `< 1e-10`.
//! 2. **Subcase 2 (Tip load `P` at `x = L`, `SUPORT1` at root)**: linear translational + angular
//!    inertia relief load `q_in(x) = -(P/L)(6x/L - 2)`, exact peak bending moment
//!    `M_max = (4/27) P L` at `x = 2L/3`, and `SUPORT1` reactions `< 1e-10`.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex04_fem_inertia_relief`
//!   `cargo run --release -p benchmarks --example ex04_fem_inertia_relief -- --json /tmp/ex04.json`

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::Instant;

use control::{run_sol101, LinearSolverChoice, SolverCache, SubcaseSolveConfig};
use deck::{import_deck_str, DeckFormat, ImportOptions};
use fem_ir::{DofKind, NodeId};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kernel::session::CancellationToken;
use plugin_fem::{
    assemble_mass_matrix, beam_geometry, beam_neutral_axis_end_forces, solve_inertia_relief,
    BeamMaterial, BeamProperties, FemAssembler, FemAssemblyConfig, InertiaReliefConfig,
};
use plugin_materials::constitutive_model_from_spec;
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

fn recover_dalembert_moments(
    n_elem: usize,
    elem_len: f64,
    rho: f64,
    bm: BeamMaterial,
    props: BeamProperties,
    dof_layout: &fem_ir::DofLayout,
    u: &[f64],
    a: &[f64],
) -> Vec<f64> {
    let me = plugin_fem::mass::beam_local_mass(elem_len, rho, props, 1.0, true);
    let mut moments = Vec::with_capacity(n_elem + 1);
    for e in 0..n_elem {
        let na = NodeId(e);
        let nb = NodeId(e + 1);
        let mut ue = [0.0; 12];
        let mut ae = [0.0; 12];
        for (k, &dk) in [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ]
        .iter()
        .enumerate()
        {
            let da = dof_layout.node_dof(na, dk).unwrap();
            let db = dof_layout.node_dof(nb, dk).unwrap();
            ue[k] = u[da];
            ue[6 + k] = u[db];
            ae[k] = a[da];
            ae[6 + k] = a[db];
        }
        let geom = beam_geometry(
            &[
                [e as f64 * elem_len, 0.0, 0.0],
                [(e + 1) as f64 * elem_len, 0.0, 0.0],
            ],
            [0.0, 1.0, 0.0],
            [0.0; 3],
            [0.0; 3],
            0,
            0,
            None,
            None,
        )
        .unwrap();
        let f_na = beam_neutral_axis_end_forces(&geom, bm, props, &ue);
        let mut f_true = f_na;
        for r in 0..12 {
            for c in 0..12 {
                f_true[r] += me[r][c] * ae[c];
            }
        }
        if e == 0 {
            moments.push(-f_true[5]);
        }
        moments.push(f_true[11]);
    }
    moments
}

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    let l = 10.0_f64;
    let n_elem = 24usize;
    let elem_len = l / (n_elem as f64);
    let e_mod = 200e9_f64;
    let nu = 0.3_f64;
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let area = 0.01_f64;
    let i1 = 1.0e-4_f64;
    let i2 = 1.0e-4_f64;
    let j = 2.0e-4_f64;
    let rho = 7850.0_f64;
    let p_load = 100.0_f64;
    let center_gid = (n_elem / 2 + 1) as i64;
    let tip_gid = (n_elem + 1) as i64;

    let mut bdf = String::new();
    writeln!(bdf, "SOL 101").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "SUBCASE 1").unwrap();
    writeln!(bdf, "  LOAD = 1").unwrap();
    writeln!(bdf, "SUBCASE 2").unwrap();
    writeln!(bdf, "  LOAD = 2").unwrap();
    writeln!(bdf, "  SUPORT1 = 20").unwrap();
    writeln!(bdf, "BEGIN BULK").unwrap();
    writeln!(bdf, "PARAM, COUPMASS, 1").unwrap();
    writeln!(bdf, "PARAM, INREL, -1").unwrap();
    writeln!(bdf, "MAT1, 1, {e_mod:.15e}, {g_mod:.15e}, {nu:.15}, {rho:.6}").unwrap();
    writeln!(bdf, "PBAR, 1, 1, {area:.6e}, {i1:.6e}, {i2:.6e}, {j:.6e}").unwrap();
    for i in 0..=n_elem {
        let x = l * (i as f64) / (n_elem as f64);
        writeln!(bdf, "GRID, {}, , {x:.15e}, 0.0, 0.0", i + 1).unwrap();
    }
    for e in 0..n_elem {
        writeln!(bdf, "CBAR, {}, 1, {}, {}, 0.0, 1.0, 0.0", e + 1, e + 1, e + 2).unwrap();
    }
    writeln!(bdf, "SUPORT, {center_gid}, 123456").unwrap();
    writeln!(bdf, "SUPORT1, 20, 1, 123456").unwrap();
    writeln!(bdf, "FORCE, 1, {center_gid}, 0, 1.0, 0.0, {p_load:.6}, 0.0").unwrap();
    writeln!(bdf, "FORCE, 2, {tip_gid}, 0, 1.0, 0.0, {p_load:.6}, 0.0").unwrap();
    writeln!(bdf, "ENDDATA").unwrap();

    let (case, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import SUPORT/SUPORT1 BDF");

    // Solve end-to-end through control::run_sol101!
    let cache = SolverCache::new();
    let cfg = SubcaseSolveConfig {
        solver: LinearSolverChoice::FaerLu,
        storage: MatrixStorage::General,
        deterministic: true,
        ..SubcaseSolveConfig::default()
    };
    let run = run_sol101(
        &case,
        VersionChain::new(),
        None,
        &BTreeMap::new(),
        &cfg,
        &cache,
        1,
        &CancellationToken::new(),
        None,
    )
    .expect("control::run_sol101 SUPORT inertia relief");

    let sc1 = &run.subcases[&1];
    let sc2 = &run.subcases[&2];

    let max_reac_1 = sc1.reactions.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let max_reac_2 = sc2.reactions.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(
        max_reac_1 < 1e-9,
        "SC1 SUPORT reaction {max_reac_1:.3e} >= 1e-9"
    );
    assert!(
        max_reac_2 < 1e-9,
        "SC2 SUPORT1 reaction {max_reac_2:.3e} >= 1e-9"
    );

    // Also obtain rigid-body acceleration fields from solve_inertia_relief for d'Alembert M(x) & q_inertia(x)
    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    });
    for (&mid, mspec) in &case.materials {
        assembler.register_material(mid, constitutive_model_from_spec(mspec).unwrap());
    }
    let lu = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let phys1 = assembler.assemble_linear_subcase(&case, 1, VersionChain::new()).unwrap();
    let phys2 = assembler.assemble_linear_subcase(&case, 2, VersionChain::new()).unwrap();
    let mass = assemble_mass_matrix(&case, &phys1.dof_layout, MatrixStorage::General, true).unwrap();
    let ir1 = solve_inertia_relief(&phys1, &mass, &case.suport_dofs(), &lu, InertiaReliefConfig::default()).unwrap();
    let ir2 = solve_inertia_relief(&phys2, &mass, &case.suport1_set(20).unwrap().dofs, &lu, InertiaReliefConfig::default()).unwrap();

    assert!(ir1.max_suport_reaction < 1e-10);
    assert!(ir2.max_suport_reaction < 1e-10);

    let props = BeamProperties {
        area,
        i1,
        i2,
        j,
        i12: 0.0,
        k1: None,
        k2: None,
        nsm: 0.0,
        neutral_axis_offset_a: [0.0; 2],
        neutral_axis_offset_b: [0.0; 2],
    };
    let bm = BeamMaterial { e: e_mod, g: g_mod };

    let m1_comp = recover_dalembert_moments(
        n_elem,
        elem_len,
        rho,
        bm,
        props,
        &sc1.dof_layout,
        &sc1.u_full,
        &ir1.rigid_body_acceleration,
    );
    let m2_comp = recover_dalembert_moments(
        n_elem,
        elem_len,
        rho,
        bm,
        props,
        &sc2.dof_layout,
        &sc2.u_full,
        &ir2.rigid_body_acceleration,
    );

    let mut x_stations = Vec::with_capacity(n_elem + 1);
    let mut v1_comp = Vec::with_capacity(n_elem + 1);
    let mut v1_exact = Vec::with_capacity(n_elem + 1);
    let mut m1_exact = Vec::with_capacity(n_elem + 1);
    let mut q1_inertia = Vec::with_capacity(n_elem + 1);

    let mut v2_comp = Vec::with_capacity(n_elem + 1);
    let mut v2_exact = Vec::with_capacity(n_elem + 1);
    let mut m2_exact = Vec::with_capacity(n_elem + 1);
    let mut q2_inertia = Vec::with_capacity(n_elem + 1);

    let mut max_v1_err = 0.0_f64;
    let mut max_m1_err = 0.0_f64;
    let mut max_v2_err = 0.0_f64;
    let mut max_m2_err = 0.0_f64;

    let v1_scale = p_load * l.powi(3) / (128.0 * e_mod * i1);
    let m1_scale = p_load * l / 8.0;
    let m2_scale = (4.0 / 27.0) * p_load * l;
    let v2_scale = p_load * l.powi(3) / (30.0 * e_mod * i1);

    for i in 0..=n_elem {
        let nid = NodeId(i);
        let x = case.mesh.coords[i][0];
        let dof_ty_1 = sc1.dof_layout.node_dof(nid, DofKind::Ty).unwrap();
        let dof_ty_2 = sc2.dof_layout.node_dof(nid, DofKind::Ty).unwrap();

        let v1 = sc1.u_full[dof_ty_1];
        let s = if x <= 0.5 * l { x } else { l - x };
        let half = 0.5 * l;
        // M(s) = -(P / (2L)) s^2, v(s) = -(P / (24 E I L)) * (s^4 - 4 half^3 s + 3 half^4)
        let v1_ex = -(p_load / (24.0 * e_mod * i1 * l))
            * (s.powi(4) - 4.0 * half.powi(3) * s + 3.0 * half.powi(4));
        let m1_ex = -(p_load / (2.0 * l)) * s * s;
        let q1 = -rho * area * ir1.rigid_body_acceleration[dof_ty_1];

        let v2 = sc2.u_full[dof_ty_2];
        // Tip load +P at x=L: q_inertia = -(P/L)*(6x/L - 2), M(x) = (P/L)*x^2*(1 - x/L),
        // E I v'' = M(x) with v(0)=v'(0)=0 => v(x) = (P / (E I L)) * (x^4/12 - x^5/(20L))
        let m2_ex = (p_load / l) * x * x * (1.0 - x / l);
        let v2_ex = (p_load / (e_mod * i1 * l)) * (x.powi(4) / 12.0 - x.powi(5) / (20.0 * l));
        let q2 = -rho * area * ir2.rigid_body_acceleration[dof_ty_2];

        max_v1_err = max_v1_err.max((v1 - v1_ex).abs() / v1_scale);
        max_m1_err = max_m1_err.max((m1_comp[i] - m1_ex).abs() / m1_scale);
        max_v2_err = max_v2_err.max((v2 - v2_ex).abs() / v2_scale);
        max_m2_err = max_m2_err.max((m2_comp[i] - m2_ex).abs() / m2_scale);

        x_stations.push(x);
        v1_comp.push(v1);
        v1_exact.push(v1_ex);
        m1_exact.push(m1_ex);
        q1_inertia.push(q1);

        v2_comp.push(v2);
        v2_exact.push(v2_ex);
        m2_exact.push(m2_ex);
        q2_inertia.push(q2);
    }

    assert!(max_v1_err < 1e-10);
    assert!(max_m1_err < 1e-10);
    assert!(max_v2_err < 1e-10);
    assert!(max_m2_err < 1e-10);

    let suport_dofs_1: Vec<f64> = case
        .suport_dofs()
        .iter()
        .map(|sd| {
            let d = sc1.dof_layout.node_dof(sd.node, sd.dof).unwrap();
            sc1.reactions[d]
        })
        .collect();
    let suport_dofs_2: Vec<f64> = case
        .suport1_set(20)
        .unwrap()
        .dofs
        .iter()
        .map(|sd| {
            let d = sc2.dof_layout.node_dof(sd.node, sd.dof).unwrap();
            sc2.reactions[d]
        })
        .collect();

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 04: Free-Free Beam Inertia Relief (SUPORT / SUPORT1 via control::run_sol101) ===");
    println!(
        "Model:     {n_elem}-element free-free CBAR (L={l} m, rho={rho}, P={p_load} N), Subcase 1 center load + Subcase 2 tip load"
    );
    println!(
        "Computed:  SC1 |M_max|={:.4} (exact PL/8={m1_scale:.4}), v_tip={:.6e} | SC2 M_max={:.4} (exact 4/27 PL={m2_scale:.4})",
        m1_comp.iter().map(|v| v.abs()).fold(0.0_f64, f64::max),
        v1_comp[n_elem],
        m2_comp.iter().map(|v| v.abs()).fold(0.0_f64, f64::max)
    );
    println!(
        "Reference: SUPORT reactions ir=({:.2e}, {:.2e}) < 1e-10, control=({max_reac_1:.2e}, {max_reac_2:.2e}) | max_err: M=({max_m1_err:.2e}, {max_m2_err:.2e}), v=({max_v1_err:.2e}, {max_v2_err:.2e}) | runtime={elapsed_ms:.1} ms",
        ir1.max_suport_reaction, ir2.max_suport_reaction
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex04_fem_inertia_relief",
            "title": "Free-Free Beam Inertia Relief (SUPORT / SUPORT1 via control::run_sol101)",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": format!("Unconstrained {n_elem}-elem free-free CBAR (L={l} m) under unbalanced center & tip loads"),
                "computed": format!("SC1 M_max={:.3}, SC2 M_max={:.3}, SUPORT reaction=({:.2e}, {:.2e})", m1_scale, m2_scale, ir1.max_suport_reaction, ir2.max_suport_reaction),
                "reference": format!("Exact d'Alembert analytical M(x) & v(x) (max rel err={:.2e}), zero SUPORT reactions (<1e-10)", max_m1_err.max(max_m2_err).max(max_v1_err).max(max_v2_err))
            },
            "metrics": {
                "sc1_ir_max_suport_reaction": ir1.max_suport_reaction,
                "sc2_ir_max_suport_reaction": ir2.max_suport_reaction,
                "sc1_control_max_suport_reaction": max_reac_1,
                "sc2_control_max_suport_reaction": max_reac_2,
                "sc1_max_v_rel_err": max_v1_err,
                "sc1_max_m_rel_err": max_m1_err,
                "sc2_max_v_rel_err": max_v2_err,
                "sc2_max_m_rel_err": max_m2_err
            },
            "plot_data": {
                "length": l,
                "p_load": p_load,
                "x": x_stations,
                "subcase1_center_load": {
                    "applied_load_x": 0.5 * l,
                    "applied_load_fy": p_load,
                    "suport_x": 0.5 * l,
                    "q_inertia": q1_inertia,
                    "moment_computed": m1_comp,
                    "moment_exact": m1_exact,
                    "deflection_computed": v1_comp,
                    "deflection_exact": v1_exact,
                    "suport_reactions": suport_dofs_1,
                    "max_suport_reaction": max_reac_1
                },
                "subcase2_tip_load": {
                    "applied_load_x": l,
                    "applied_load_fy": p_load,
                    "suport_x": 0.0,
                    "q_inertia": q2_inertia,
                    "moment_computed": m2_comp,
                    "moment_exact": m2_exact,
                    "deflection_computed": v2_comp,
                    "deflection_exact": v2_exact,
                    "suport_reactions": suport_dofs_2,
                    "max_suport_reaction": max_reac_2
                }
            }
        });
        write_json(&path, &payload);
    }
}
