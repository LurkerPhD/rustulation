//! Example 10: `SOL 153` Steady Fin, `SOL 159` Transient Cooling & Coupled Thermal-Structural (`MAT4`)
//!
//! Demonstrates thermal conduction and one-way coupled thermo-mechanical analysis:
//! 1. **`SOL 153` Steady 2D Robin Convection Fin** (`MAT4`, `PCONV`, `CHBDYE`, `CONV`, `TEMP`, `SPC`)
//!    matching the exact hyperbolic cosine fin profile to `< 0.5%`.
//! 2. **`SOL 159` Transient Slab Cooling** (`Crank-Nicolson` vs `Backward Euler`) compared against
//!    the exact Fourier series over time `t in [0, 0.5] s` (`< 1%`).
//! 3. **Coupled Thermal-Structural Constrained 3D Bar** (`MAT1` + `MAT4`) across a temperature
//!    sweep `dT = [20, 40, 60, 80, 100] K` matching exact `sigma = -E * alpha * dT` to `< 1e-12`.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex10_fem_thermal_coupled`
//!   `cargo run --release -p benchmarks --example ex10_fem_thermal_coupled -- --json /tmp/ex10.json`

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use deck::{import_deck_str, DeckFormat, ImportOptions};
use fem_ir::{
    AnalysisSequence, CaseIR, MaterialId, MaterialSpec, NodeId, PropertyId, PropertySpec,
    RecoveryStack, SectionSpec, SystemPass, SystemSolution, ThermalBoundarySet, ThermalDirichletBc,
    ThermalMaterialSpec,
};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kits::algebra::LinearSolver;
use plugin_fem::{
    apply_thermal_field_to_structural_case, solve_steady_thermal, solve_transient_thermal,
    FemAssembler, FemAssemblyConfig, ThermalTimeIntegrator, TransientThermalConfig,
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

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();
    let solver = FaerLuSolver::new(FaerLuConfig::default()).unwrap();

    // ========================================================================
    // Part 1: SOL 153 Steady 2D Robin Convection Fin
    // ========================================================================
    let l_fin = 1.0_f64;
    let h_fin = 0.04_f64;
    let k_cond = 50.0_f64;
    let h_conv = 25.0_f64;
    let t0_base = 100.0_f64;
    let t_inf = 20.0_f64;
    let nx = 40usize;
    let ny = 2usize;

    let mut bdf = String::new();
    writeln!(bdf, "SOL 153\nCEND\n  SPC = 1\n  TEMPERATURE(LOAD) = 10\nBEGIN BULK").unwrap();
    writeln!(bdf, "MAT4, 1, {k_cond:.6}, 500.0, 7800.0, {h_conv:.6}").unwrap();
    writeln!(bdf, "PSHELL, 1, 1, 1.0, 1\nPCONV, 10, 1").unwrap();

    let gid = |ix: usize, iy: usize| -> i64 { (iy * (nx + 1) + ix + 1) as i64 };
    for iy in 0..=ny {
        let y = h_fin * (iy as f64) / (ny as f64);
        for ix in 0..=nx {
            let x = l_fin * (ix as f64) / (nx as f64);
            writeln!(bdf, "GRID, {}, , {x:.12e}, {y:.12e}, 0.0", gid(ix, iy)).unwrap();
        }
    }
    let amb_gid = 9000i64;
    writeln!(bdf, "GRID, {amb_gid}, , 0.0, 1.0, 0.0").unwrap();
    writeln!(bdf, "TEMP, 10, {amb_gid}, {t_inf:.6}").unwrap();

    let mut eid = 1i64;
    let mut chbdy_eid = 1000i64;
    for iy in 0..ny {
        for ix in 0..nx {
            writeln!(
                bdf,
                "CQUAD4, {eid}, 1, {}, {}, {}, {}",
                gid(ix, iy),
                gid(ix + 1, iy),
                gid(ix + 1, iy + 1),
                gid(ix, iy + 1)
            )
            .unwrap();
            if iy == 0 {
                writeln!(bdf, "CHBDYE, {chbdy_eid}, {eid}, 1").unwrap();
                writeln!(bdf, "CONV, {chbdy_eid}, 10, , , {amb_gid}").unwrap();
                chbdy_eid += 1;
            }
            if iy == ny - 1 {
                writeln!(bdf, "CHBDYE, {chbdy_eid}, {eid}, 3").unwrap();
                writeln!(bdf, "CONV, {chbdy_eid}, 10, , , {amb_gid}").unwrap();
                chbdy_eid += 1;
            }
            eid += 1;
        }
    }
    for iy in 0..=ny {
        writeln!(bdf, "SPC, 1, {}, 1, {t0_base:.6}", gid(0, iy)).unwrap();
    }
    writeln!(bdf, "ENDDATA").unwrap();

    let (fin_case, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import SOL 153 BDF");
    let fin_bc = fin_case.thermal_bc_set(1).unwrap();
    let fin_res = solve_steady_thermal(&fin_case, &fin_bc, &solver).unwrap();

    let m_fin = (2.0 * h_conv / (k_cond * h_fin)).sqrt();
    let mut fin_x = Vec::with_capacity(nx + 1);
    let mut fin_t_comp = Vec::with_capacity(nx + 1);
    let mut fin_t_exact = Vec::with_capacity(nx + 1);
    let mut max_fin_err = 0.0_f64;

    for ix in 0..=nx {
        let x = l_fin * (ix as f64) / (nx as f64);
        let t_ex = t_inf + (t0_base - t_inf) * (m_fin * (l_fin - x)).cosh() / (m_fin * l_fin).cosh();
        let mid_nid = fin_case.mesh.external_ids.internal_node_id(gid(ix, ny / 2)).unwrap();
        let t_num = fin_res.temperatures[mid_nid.0];
        max_fin_err = max_fin_err.max((t_num - t_ex).abs() / t_ex);
        fin_x.push(x);
        fin_t_comp.push(t_num);
        fin_t_exact.push(t_ex);
    }
    assert!(max_fin_err < 0.005);

    // ========================================================================
    // Part 2: SOL 159 Transient Slab Cooling (Crank-Nicolson vs Backward Euler)
    // ========================================================================
    let l_slab = 1.0_f64;
    let alpha = 0.1_f64;
    let t_init_val = 100.0_f64;
    let nx_tr = 40usize;
    let slab_mesh = fem_ir::builtin::generate_quad4_grid(l_slab, 0.1, nx_tr, 1, PropertyId(1)).unwrap();
    let n_slab = slab_mesh.num_nodes();

    let mut slab_case = CaseIR {
        name: "transient_slab".to_string(),
        mesh: Arc::new(slab_mesh),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "slab_mat".to_string(),
                model_plugin_id: "mat.elastic".to_string(),
                params: BTreeMap::from([("E".to_string(), 1.0), ("nu".to_string(), 0.0)]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "slab_prop".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::new(),
        analysis: AnalysisSequence::IndependentCases(vec![]),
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
        sol_type: fem_ir::SolutionType::Static101,
        eigen_methods: BTreeMap::new(),
        coupled_mass: false,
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
    slab_case.set_thermal_material(&ThermalMaterialSpec {
        id: MaterialId(1),
        conductivity: 1.0,
        specific_heat: 1.0,
        density: 1.0 / alpha,
        convection_h: None,
    });
    let mut tr_bc = ThermalBoundarySet {
        id: 1,
        dirichlet: Vec::new(),
        convection: Vec::new(),
        fluxes: Vec::new(),
        sources: Vec::new(),
    };
    let mut mid_slab_node = 0usize;
    let mut best_mid_dist = f64::INFINITY;
    for i in 0..n_slab {
        let [x, y, _] = slab_case.mesh.coords[i];
        if x < 1e-12 || (x - l_slab).abs() < 1e-12 {
            tr_bc.dirichlet.push(ThermalDirichletBc {
                node: NodeId(i),
                temperature: 0.0,
            });
        }
        let d = (x - 0.5 * l_slab).abs() + y.abs();
        if d < best_mid_dist {
            best_mid_dist = d;
            mid_slab_node = i;
        }
    }
    let t_init_vec = vec![t_init_val; n_slab];

    // Both integrators save at identical times t = 0.00, 0.01, ..., 0.50 (51 points)
    let res_cn = solve_transient_thermal(
        &slab_case,
        &tr_bc,
        &t_init_vec,
        &solver,
        TransientThermalConfig {
            integrator: ThermalTimeIntegrator::CrankNicolson,
            dt: 0.005,
            num_steps: 100,
            lumped_capacitance: false,
            save_every: 2,
        },
    )
    .unwrap();
    let res_be = solve_transient_thermal(
        &slab_case,
        &tr_bc,
        &t_init_vec,
        &solver,
        TransientThermalConfig {
            integrator: ThermalTimeIntegrator::BackwardEuler,
            dt: 0.002,
            num_steps: 250,
            lumped_capacitance: false,
            save_every: 5,
        },
    )
    .unwrap();

    let fourier_exact = |x: f64, t: f64| -> f64 {
        if t <= 0.0 {
            return if x > 1e-12 && (l_slab - x) > 1e-12 {
                t_init_val
            } else {
                0.0
            };
        }
        let mut s = 0.0;
        for m in 0..80 {
            let odd = (2 * m + 1) as f64;
            let k_n = odd * PI / l_slab;
            s += (1.0 / odd) * (k_n * x).sin() * (-alpha * k_n * k_n * t).exp();
        }
        (4.0 * t_init_val / PI) * s
    };

    let t_mid_end_exact = fourier_exact(0.5 * l_slab, 0.5);
    let mut max_cn_err = 0.0_f64;
    let mut max_be_err = 0.0_f64;
    for i in 0..n_slab {
        let x = slab_case.mesh.coords[i][0];
        let ex = fourier_exact(x, 0.5);
        max_cn_err = max_cn_err.max((res_cn.final_temperatures[i] - ex).abs() / t_mid_end_exact);
        max_be_err = max_be_err.max((res_be.final_temperatures[i] - ex).abs() / t_mid_end_exact);
    }
    assert!(max_cn_err < 0.01 && max_be_err < 0.01);

    let tr_times = res_cn.times.clone();
    let tr_t_cn: Vec<f64> = res_cn
        .temperatures_history
        .iter()
        .map(|v| v[mid_slab_node])
        .collect();
    let tr_t_be: Vec<f64> = res_be
        .temperatures_history
        .iter()
        .map(|v| v[mid_slab_node])
        .collect();
    let tr_t_exact: Vec<f64> = tr_times
        .iter()
        .map(|&t| fourier_exact(0.5 * l_slab, t))
        .collect();

    // ========================================================================
    // Part 3: Coupled Thermal-Structural Constrained 3D Bar (sigma = -E*alpha*dT)
    // ========================================================================
    let e_bar = 210.0e9_f64;
    let alpha_th = 1.2e-5_f64;
    let t_ref = 20.0_f64;
    let delta_ts = [20.0_f64, 40.0, 60.0, 80.0, 100.0];

    let bar_bdf = format!(
        "\
SOL 101
CEND
  SPC = 1
BEGIN BULK
MAT1, 1, {e_bar:.6e}, , 0.0, 7850.0, {alpha_th:.6e}, {t_ref:.6}
MAT4, 1, 50.0, 500.0, 7850.0
PSOLID, 1, 1
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
GRID, 3, , 1.0, 0.2, 0.0
GRID, 4, , 0.0, 0.2, 0.0
GRID, 5, , 0.0, 0.0, 0.2
GRID, 6, , 1.0, 0.0, 0.2
GRID, 7, , 1.0, 0.2, 0.2
GRID, 8, , 0.0, 0.2, 0.2
CHEXA, 1, 1, 1, 2, 3, 4, 5, 6, +H1
+H1, 7, 8
SPC1, 1, 1, 1, THRU, 8
SPC1, 1, 2, 1, 2, 5, 6
SPC1, 1, 3, 1, 2, 3, 4
ENDDATA
"
    );
    let (bar_template, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &bar_bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .unwrap();

    let mut sigma_coupled_comp = Vec::with_capacity(delta_ts.len());
    let mut sigma_coupled_exact = Vec::with_capacity(delta_ts.len());
    let mut max_coupled_err = 0.0_f64;

    for &dt_val in &delta_ts {
        let mut bar_case = bar_template.clone();
        let t_hot = t_ref + dt_val;
        let mut bar_tbc = ThermalBoundarySet {
            id: 1,
            dirichlet: (0..bar_case.mesh.num_nodes())
                .map(|i| ThermalDirichletBc {
                    node: NodeId(i),
                    temperature: t_hot,
                })
                .collect(),
            convection: Vec::new(),
            fluxes: Vec::new(),
            sources: Vec::new(),
        };
        let bar_therm = solve_steady_thermal(&bar_case, &bar_tbc, &solver).unwrap();
        let _ = &mut bar_tbc;

        apply_thermal_field_to_structural_case(&mut bar_case, &bar_therm.temperatures, t_ref, 100, 101);
        let mut bar_asm = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::General,
            deterministic: true,
            subcase_id: 1,
        });
        for (&mid, mspec) in &bar_case.materials {
            bar_asm.register_material(mid, constitutive_model_from_spec(mspec).unwrap());
        }
        let bar_phys = bar_asm
            .assemble_physical_system_with_thermal(
                &bar_case,
                None,
                &plugin_fem::ExtraNeumannLoads::default(),
                Some(1),
                Some(100),
                Some(101),
                VersionChain::new(),
            )
            .unwrap();
        let elim = Arc::new(
            EliminationConstraintPass::try_new(
                bar_phys.constraints_support.clone(),
                bar_phys.constraints_mpc.clone(),
            )
            .unwrap(),
        );
        let mut stack = RecoveryStack::new();
        let (red, tok) = elim.forward(bar_phys.into_initial_reduced()).unwrap();
        stack.push(elim, tok);
        let sym = solver.analyze(&red.matrix.pattern(), red.versions.pattern).unwrap();
        let fac = solver
            .factorize(sym.as_ref(), &red.matrix, red.versions.numeric)
            .unwrap();
        let mut u_red = vec![0.0; red.rhs.len()];
        fac.solve(&red.rhs, &mut u_red).unwrap();
        let bar_u = stack
            .recover(SystemSolution {
                versions: red.versions,
                subcase_id: 1,
                u: u_red,
                lambda_support: None,
                lambda_mpc: None,
            })
            .unwrap()
            .u;
        let bar_rec = bar_asm
            .compute_internal_forces_with_thermal(&bar_case, &bar_phys, &bar_u, Some(100), Some(101))
            .unwrap();
        let s_comp = bar_rec.blocks[0].stresses[0].0[0];
        let s_ex = -e_bar * alpha_th * dt_val;
        max_coupled_err = max_coupled_err.max((s_comp - s_ex).abs() / s_ex.abs());
        sigma_coupled_comp.push(s_comp);
        sigma_coupled_exact.push(s_ex);
    }
    assert!(max_coupled_err < 1e-12);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 10: SOL 153 Steady Fin, SOL 159 Transient Cooling & Coupled Thermal-Structural ===");
    println!(
        "Model:     SOL 153 40x2 Robin fin | SOL 159 40x1 slab cooling (CN & BE) | Coupled 3D Hex8 bar (dT=20..100 K)"
    );
    println!(
        "Computed:  Fin tip T={:.3} C (exact {:.3} C) | Slab mid T(0.5s) CN={:.3}, BE={:.3} | Coupled sigma(dT=80K)={:.3} MPa",
        fin_t_comp[nx],
        fin_t_exact[nx],
        *tr_t_cn.last().unwrap(),
        *tr_t_be.last().unwrap(),
        sigma_coupled_comp[3] / 1e6
    );
    println!(
        "Reference: Fin err={:.4}% | Transient CN={:.4}%, BE={:.4}% | Coupled -E*alpha*dT err={max_coupled_err:.2e} | runtime={elapsed_ms:.1} ms",
        100.0 * max_fin_err,
        100.0 * max_cn_err,
        100.0 * max_be_err
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex10_fem_thermal_coupled",
            "title": "SOL 153 Steady Fin, SOL 159 Transient Cooling & Coupled Thermal Stress",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": "NASTRAN SOL 153 Robin convection fin + SOL 159 Crank-Nicolson/Backward Euler cooling + MAT4 coupled 3D bar",
                "computed": format!("Fin err={:.3}%, Transient CN err={:.3}%, Coupled stress err={max_coupled_err:.2e}", 100.0 * max_fin_err, 100.0 * max_cn_err),
                "reference": "Exact analytical cosh fin profile, Fourier cooling series, and sigma = -E*alpha*dT"
            },
            "metrics": {
                "fin_max_rel_err": max_fin_err,
                "transient_cn_max_rel_err": max_cn_err,
                "transient_be_max_rel_err": max_be_err,
                "coupled_stress_max_rel_err": max_coupled_err
            },
            "plot_data": {
                "steady_fin": {
                    "x": fin_x,
                    "T_computed": fin_t_comp,
                    "T_exact": fin_t_exact,
                    "T_base": t0_base,
                    "T_inf": t_inf
                },
                "transient_cooling": {
                    "t": tr_times,
                    "T_cn": tr_t_cn,
                    "T_be": tr_t_be,
                    "T_exact": tr_t_exact
                },
                "coupled_bar": {
                    "E": e_bar,
                    "alpha": alpha_th,
                    "T_ref": t_ref,
                    "delta_T": delta_ts,
                    "sigma_computed": sigma_coupled_comp,
                    "sigma_exact": sigma_coupled_exact,
                    "sigma_computed_mpa": sigma_coupled_comp.iter().map(|s| s / 1e6).collect::<Vec<_>>(),
                    "sigma_exact_mpa": sigma_coupled_exact.iter().map(|s| s / 1e6).collect::<Vec<_>>()
                }
            }
        });
        write_json(&path, &payload);
    }
}
