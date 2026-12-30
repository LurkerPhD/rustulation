//! Example 03: `CBEAM` / `PBEAM` Cantilever with Non-Zero Neutral-Axis Offsets (`N1=0.15, N2=-0.10`)
//!
//! Demonstrates NASTRAN `PBEAM` neutral-axis eccentricity offsets (`N1(A)=N1(B)=0.15`,
//! `N2(A)=N2(B)=-0.10`) under combined axial (`Fx`) and transverse (`Fy, Fz`) tip loading:
//! - Axial force at the reference grid axis generates eccentricity bending moments
//!   `M_z,ecc = +Fx * N1` and `M_y,ecc = -Fx * N2`.
//! - Transverse tip forces generate eccentricity torque `T_ecc = N2 * Fy - N1 * Fz`.
//! - Compares 20-element `CBEAM` deflections `u(x)`, `v(x)`, `w(x)` and neutral-axis bending
//!   moment `M_z(x)` against exact Euler-Bernoulli analytical formulas (`< 1e-10`) and a
//!   zero-offset baseline.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex03_fem_offset_beam`
//!   `cargo run --release -p benchmarks --example ex03_fem_offset_beam -- --json /tmp/ex03.json`

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use deck::{import_deck_str, DeckFormat, ImportOptions};
use fem_ir::{CaseIR, DofKind, ElemId, PhysicalSystem, RecoveryStack, SystemPass, SystemSolution};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kits::algebra::LinearSolver;
use plugin_fem::{
    beam_geometry, beam_neutral_axis_end_forces, BeamMaterial, BeamProperties, FemAssembler,
    FemAssemblyConfig,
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

fn build_and_solve_pbeam(
    l: f64,
    n_elem: usize,
    e_mod: f64,
    nu: f64,
    area: f64,
    i1: f64,
    i2: f64,
    j: f64,
    dy: f64,
    dz: f64,
    fx: f64,
    fy: f64,
    fz: f64,
) -> (CaseIR, PhysicalSystem, Vec<f64>) {
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let mut bdf = String::new();
    writeln!(bdf, "SOL 101").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "  SPC = 1").unwrap();
    writeln!(bdf, "  LOAD = 1").unwrap();
    writeln!(bdf, "BEGIN BULK").unwrap();
    for i in 0..=n_elem {
        let x = l * (i as f64) / (n_elem as f64);
        writeln!(bdf, "GRID, {}, , {x:.15e}, 0.0, 0.0", i + 1).unwrap();
    }
    writeln!(bdf, "MAT1, 1, {e_mod:.15e}, {g_mod:.15e}, {nu:.15}").unwrap();
    writeln!(
        bdf,
        "PBEAM, 1, 1, {area:.6e}, {i1:.6e}, {i2:.6e}, 0.0, {j:.6e}, 0.0, +P1"
    )
    .unwrap();
    writeln!(bdf, "+P1, , , , , , , , , +P2").unwrap();
    writeln!(bdf, "+P2, 0.0, 0.0, , , , , 0.0, 0.0, +P3").unwrap();
    writeln!(
        bdf,
        "+P3, 0.0, 0.0, 0.0, 0.0, {dy:.6}, {dz:.6}, {dy:.6}, {dz:.6}"
    )
    .unwrap();
    for e in 0..n_elem {
        writeln!(bdf, "CBEAM, {}, 1, {}, {}, 0.0, 1.0, 0.0", e + 1, e + 1, e + 2).unwrap();
    }
    writeln!(bdf, "SPC1, 1, 123456, 1").unwrap();
    writeln!(
        bdf,
        "FORCE, 1, {}, 0, 1.0, {fx:.6}, {fy:.6}, {fz:.6}",
        n_elem + 1
    )
    .unwrap();
    writeln!(bdf, "ENDDATA").unwrap();

    let (case, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import offset PBEAM BDF");

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    });
    for (&mid, mspec) in &case.materials {
        assembler.register_material(mid, constitutive_model_from_spec(mspec).unwrap());
    }
    let phys = assembler
        .assemble_linear_subcase(&case, 1, VersionChain::new())
        .unwrap();

    let elim = Arc::new(
        EliminationConstraintPass::try_new(
            phys.constraints_support.clone(),
            phys.constraints_mpc.clone(),
        )
        .unwrap(),
    );
    let mut stack = RecoveryStack::new();
    let (reduced, tok) = elim.forward(phys.into_initial_reduced()).unwrap();
    stack.push(elim, tok);

    let solver = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let sym = solver
        .analyze(&reduced.matrix.pattern(), reduced.versions.pattern)
        .unwrap();
    let fac = solver
        .factorize(sym.as_ref(), &reduced.matrix, reduced.versions.numeric)
        .unwrap();
    let mut u_red = vec![0.0; reduced.rhs.len()];
    fac.solve(&reduced.rhs, &mut u_red).unwrap();
    let recovered = stack
        .recover(SystemSolution {
            versions: reduced.versions,
            subcase_id: 1,
            u: u_red,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    (case, phys, recovered.u)
}

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    let l = 4.0_f64;
    let n_elem = 20usize;
    let e_mod = 200e9_f64;
    let nu = 0.3_f64;
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let area = 0.02_f64;
    let i1 = 8.0e-5_f64;
    let i2 = 4.0e-5_f64;
    let j = 6.0e-5_f64;
    let dy = 0.15_f64; // N1
    let dz = -0.10_f64; // N2
    let fx = 10_000.0_f64;
    let fy = 2_000.0_f64;
    let fz = -1_500.0_f64;

    let (case, phys, u) =
        build_and_solve_pbeam(l, n_elem, e_mod, nu, area, i1, i2, j, dy, dz, fx, fy, fz);
    let (case_zero, phys_zero, u_zero) =
        build_and_solve_pbeam(l, n_elem, e_mod, nu, area, i1, i2, j, 0.0, 0.0, fx, fy, fz);

    let mz_ecc = fx * dy;
    let my_ecc = -fx * dz;
    let t_ecc = dz * fy - dy * fz;

    let mut x_stations = Vec::with_capacity(n_elem + 1);
    let mut u_comp = Vec::with_capacity(n_elem + 1);
    let mut u_exact = Vec::with_capacity(n_elem + 1);
    let mut v_comp = Vec::with_capacity(n_elem + 1);
    let mut v_exact = Vec::with_capacity(n_elem + 1);
    let mut w_comp = Vec::with_capacity(n_elem + 1);
    let mut w_exact = Vec::with_capacity(n_elem + 1);
    let mut v_no_offset = Vec::with_capacity(n_elem + 1);
    let mut u_no_offset = Vec::with_capacity(n_elem + 1);

    let mut max_u_rel_err = 0.0_f64;
    let mut max_v_rel_err = 0.0_f64;

    for i in 0..=n_elem {
        let gid = (i + 1) as i64;
        let nid = case.mesh.external_ids.internal_node_id(gid).unwrap();
        let nid_z = case_zero.mesh.external_ids.internal_node_id(gid).unwrap();
        let x = case.mesh.coords[nid.0][0];

        let ux = u[phys.dof_layout.node_dof(nid, DofKind::Tx).unwrap()];
        let uy = u[phys.dof_layout.node_dof(nid, DofKind::Ty).unwrap()];
        let uz = u[phys.dof_layout.node_dof(nid, DofKind::Tz).unwrap()];
        let ux0 = u_zero[phys_zero.dof_layout.node_dof(nid_z, DofKind::Tx).unwrap()];
        let uy0 = u_zero[phys_zero.dof_layout.node_dof(nid_z, DofKind::Ty).unwrap()];

        let rz_ex = (fy / (e_mod * i1)) * (l * x - 0.5 * x * x) + (mz_ecc / (e_mod * i1)) * x;
        let ry_ex = -((fz / (e_mod * i2)) * (l * x - 0.5 * x * x) - (my_ecc / (e_mod * i2)) * x);
        let rx_ex = (t_ecc / (g_mod * j)) * x;

        let u_na_ex = (fx / (e_mod * area)) * x;
        let v_na_ex =
            (fy / (e_mod * i1)) * (0.5 * l * x * x - x.powi(3) / 6.0) + (mz_ecc / (e_mod * i1)) * 0.5 * x * x;
        let w_na_ex =
            (fz / (e_mod * i2)) * (0.5 * l * x * x - x.powi(3) / 6.0) - (my_ecc / (e_mod * i2)) * 0.5 * x * x;

        let ux_ex = u_na_ex + dy * rz_ex - dz * ry_ex;
        let uy_ex = v_na_ex + dz * rx_ex;
        let uz_ex = w_na_ex - dy * rx_ex;

        if i > 0 {
            max_u_rel_err = max_u_rel_err.max((ux - ux_ex).abs() / ux_ex.abs().max(1e-12));
            max_v_rel_err = max_v_rel_err.max((uy - uy_ex).abs() / uy_ex.abs().max(1e-12));
        }

        x_stations.push(x);
        u_comp.push(ux);
        u_exact.push(ux_ex);
        v_comp.push(uy);
        v_exact.push(uy_ex);
        w_comp.push(uz);
        w_exact.push(uz_ex);
        u_no_offset.push(ux0);
        v_no_offset.push(uy0);
    }

    // Recover element neutral-axis eccentricity bending moment M_z(x) at all stations
    let props = BeamProperties {
        area,
        i1,
        i2,
        j,
        i12: 0.0,
        k1: None,
        k2: None,
        nsm: 0.0,
        neutral_axis_offset_a: [dy, dz],
        neutral_axis_offset_b: [dy, dz],
    };
    let bm = BeamMaterial { e: e_mod, g: g_mod };
    let mut mz_comp = Vec::with_capacity(n_elem + 1);
    let mut mz_exact = Vec::with_capacity(n_elem + 1);
    let mut mz_no_offset = Vec::with_capacity(n_elem + 1);
    let mut max_mz_rel_err = 0.0_f64;

    for e in 0..n_elem {
        let na = case.mesh.external_ids.internal_node_id((e + 1) as i64).unwrap();
        let nb = case.mesh.external_ids.internal_node_id((e + 2) as i64).unwrap();
        let mut ue = [0.0; 12];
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
            ue[k] = u[phys.dof_layout.node_dof(na, dk).unwrap()];
            ue[6 + k] = u[phys.dof_layout.node_dof(nb, dk).unwrap()];
        }
        let geom = beam_geometry(
            &[case.mesh.coords[na.0], case.mesh.coords[nb.0]],
            [0.0, 1.0, 0.0],
            [0.0; 3],
            [0.0; 3],
            0,
            0,
            Some(ElemId(e)),
            Some((e + 1) as i64),
        )
        .unwrap();
        let f_na = beam_neutral_axis_end_forces(&geom, bm, props, &ue);

        if e == 0 {
            // Left end internal moment = -f_na[5]
            let m0 = -f_na[5];
            let m0_ex = fy * l + mz_ecc;
            max_mz_rel_err = max_mz_rel_err.max((m0 - m0_ex).abs() / m0_ex.abs());
            mz_comp.push(m0);
            mz_exact.push(m0_ex);
            mz_no_offset.push(fy * l);
        }
        let xb = case.mesh.coords[nb.0][0];
        let mb = f_na[11];
        let mb_ex = fy * (l - xb) + mz_ecc;
        max_mz_rel_err = max_mz_rel_err.max((mb - mb_ex).abs() / mb_ex.abs().max(1.0));
        mz_comp.push(mb);
        mz_exact.push(mb_ex);
        mz_no_offset.push(fy * (l - xb));
    }

    assert!(max_u_rel_err < 1e-10);
    assert!(max_v_rel_err < 1e-10);
    assert!(max_mz_rel_err < 1e-10);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 03: Offset CBEAM/PBEAM Cantilever (N1={dy}, N2={dz}) ===");
    println!(
        "Model:     {n_elem} CBEAM elements (L={l} m, E={e_mod:.1e}, N1={dy}, N2={dz}), F=({fx}, {fy}, {fz}) N"
    );
    println!(
        "Computed:  Tip u={:.6e} m, v={:.6e} m, M_z(0)={:.2} N*m, M_z(L)={:.2} N*m (eccentricity Fx*N1={mz_ecc:.2})",
        u_comp[n_elem], v_comp[n_elem], mz_comp[0], mz_comp[n_elem]
    );
    println!(
        "Reference: Exact Euler-Bernoulli shifted-axis | max_err: u={max_u_rel_err:.2e}, v={max_v_rel_err:.2e}, M_z={max_mz_rel_err:.2e} | runtime={elapsed_ms:.1} ms"
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex03_fem_offset_beam",
            "title": "Offset CBEAM / PBEAM Cantilever (N1=0.15, N2=-0.10)",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": format!("{n_elem}-element NASTRAN CBEAM/PBEAM cantilever with neutral-axis offsets N1={dy}, N2={dz}"),
                "computed": format!("Tip v={:.4e} m, u={:.4e} m, M_z(L)={:.1} N*m", v_comp[n_elem], u_comp[n_elem], mz_comp[n_elem]),
                "reference": format!("Exact shifted-axis analytical solution (max rel err = {:.2e})", max_v_rel_err.max(max_u_rel_err).max(max_mz_rel_err))
            },
            "metrics": {
                "num_elements": n_elem,
                "max_u_rel_err": max_u_rel_err,
                "max_v_rel_err": max_v_rel_err,
                "max_mz_rel_err": max_mz_rel_err,
                "mz_eccentricity": mz_ecc,
                "my_eccentricity": my_ecc,
                "torque_eccentricity": t_ecc
            },
            "plot_data": {
                "length": l,
                "offset_n1": dy,
                "offset_n2": dz,
                "loads": { "fx": fx, "fy": fy, "fz": fz },
                "x": x_stations,
                "u_computed": u_comp,
                "u_exact": u_exact,
                "u_zero_offset": u_no_offset,
                "v_computed": v_comp,
                "v_exact": v_exact,
                "v_zero_offset": v_no_offset,
                "w_computed": w_comp,
                "w_exact": w_exact,
                "mz_computed": mz_comp,
                "mz_exact": mz_exact,
                "mz_zero_offset": mz_no_offset
            }
        });
        write_json(&path, &payload);
    }
}
