//! Example 02: Curved Shells — `CQUAD8` Scordelis-Lo Barrel Vault & `CTRIA6` Simply-Supported Plate
//!
//! Demonstrates high-order curved shell elements imported from NASTRAN BDF decks:
//! 1. **`CQUAD8` Scordelis-Lo Barrel Vault Roof** (MacNeal-Harder / NAFEMS benchmark, `8x8`
//!    quarter model, ref vertical deflection `w = 0.3024` at midpoint of free edge).
//! 2. **`CTRIA6` Simply-Supported Square Plate** (`2x2`, `4x4`, `8x8` mesh refinement sequence)
//!    compared against the exact analytical Navier double-series deflection.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex02_fem_curved_shells`
//!   `cargo run --release -p benchmarks --example ex02_fem_curved_shells -- --json /tmp/ex02.json`

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use deck::{import_deck_str, DeckFormat, ImportOptions};
use fem_ir::{CaseIR, DofKind, PhysicalSystem, RecoveryStack, SystemPass, SystemSolution};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kits::algebra::LinearSolver;
use plugin_fem::{FemAssembler, FemAssemblyConfig};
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

fn solve_linear_case(case: &CaseIR, subcase_id: u32) -> (PhysicalSystem, Vec<f64>) {
    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id,
    });
    for (&mid, mspec) in &case.materials {
        let model = constitutive_model_from_spec(mspec).expect("constitutive_model_from_spec");
        assembler.register_material(mid, model);
    }

    let phys = assembler
        .assemble_linear_subcase(case, subcase_id, VersionChain::new())
        .expect("assemble_linear_subcase");

    let mut stack = RecoveryStack::new();
    let mut reduced = phys.into_initial_reduced();
    if phys.constraints_support.is_some() || phys.constraints_mpc.is_some() {
        let elim = Arc::new(
            EliminationConstraintPass::try_new(
                phys.constraints_support.clone(),
                phys.constraints_mpc.clone(),
            )
            .expect("EliminationConstraintPass"),
        );
        let (sys_red, tok) = elim.forward(reduced).expect("elim forward");
        stack.push(elim, tok);
        reduced = sys_red;
    }

    let solver = FaerLuSolver::new(FaerLuConfig::default()).expect("FaerLuSolver");
    let sym = solver
        .analyze(&reduced.matrix.pattern(), reduced.versions.pattern)
        .expect("LU symbolic");
    let fac = solver
        .factorize(sym.as_ref(), &reduced.matrix, reduced.versions.numeric)
        .expect("LU numeric");
    let mut u_red = vec![0.0; reduced.rhs.len()];
    fac.solve(&reduced.rhs, &mut u_red).expect("LU solve");

    let recovered = stack
        .recover(SystemSolution {
            versions: reduced.versions,
            subcase_id,
            u: u_red,
            lambda_support: None,
            lambda_mpc: None,
        })
        .expect("RecoveryStack recover");
    (phys, recovered.u)
}

fn navier_ss_plate(x: f64, y: f64, a: f64, q: f64, d_flex: f64) -> f64 {
    let mut sum = 0.0_f64;
    for m in (1..=51).step_by(2) {
        let mf = m as f64;
        let sm = (mf * PI * x / a).sin();
        for n in (1..=51).step_by(2) {
            let nf = n as f64;
            let sn = (nf * PI * y / a).sin();
            let denom = mf * nf * ((mf / a).powi(2) + (nf / a).powi(2)).powi(2);
            sum += (sm * sn) / denom;
        }
    }
    16.0 * q / (PI.powi(6) * d_flex) * sum
}

fn solve_ctria6_plate(n: usize, a: f64, thickness: f64, e_mod: f64, nu: f64, q: f64) -> (f64, usize, Vec<f64>, Vec<f64>) {
    let g_dim = 2 * n + 1;
    let mut bdf = String::new();
    writeln!(bdf, "SOL 101").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "  SPC = 1").unwrap();
    writeln!(bdf, "  LOAD = 1").unwrap();
    writeln!(bdf, "BEGIN BULK").unwrap();
    writeln!(bdf, "MAT1, 1, {e_mod:.6e}, , {nu:.6}").unwrap();
    writeln!(bdf, "PSHELL, 1, 1, {thickness:.6}, 1, , 1").unwrap();

    let gid_of = |ix: usize, iy: usize| -> i64 { (iy * g_dim + ix + 1) as i64 };
    for iy in 0..g_dim {
        let y = a * (iy as f64) / ((g_dim - 1) as f64);
        for ix in 0..g_dim {
            let x = a * (ix as f64) / ((g_dim - 1) as f64);
            writeln!(bdf, "GRID, {}, , {x:.12e}, {y:.12e}, 0.0", gid_of(ix, iy)).unwrap();
        }
    }

    let mut eid = 1i64;
    for ey in 0..n {
        let iy = 2 * ey;
        for ex in 0..n {
            let ix = 2 * ex;
            writeln!(
                bdf,
                "CTRIA6, {eid}, 1, {}, {}, {}, {}, {}, {}",
                gid_of(ix, iy),
                gid_of(ix + 2, iy),
                gid_of(ix + 2, iy + 2),
                gid_of(ix + 1, iy),
                gid_of(ix + 2, iy + 1),
                gid_of(ix + 1, iy + 1)
            )
            .unwrap();
            writeln!(bdf, "PLOAD4, 1, {eid}, {q:.6}").unwrap();
            eid += 1;

            writeln!(
                bdf,
                "CTRIA6, {eid}, 1, {}, {}, {}, {}, {}, {}",
                gid_of(ix, iy),
                gid_of(ix + 2, iy + 2),
                gid_of(ix, iy + 2),
                gid_of(ix + 1, iy + 1),
                gid_of(ix + 1, iy + 2),
                gid_of(ix, iy + 1)
            )
            .unwrap();
            writeln!(bdf, "PLOAD4, 1, {eid}, {q:.6}").unwrap();
            eid += 1;
        }
    }

    for iy in 0..g_dim {
        for ix in 0..g_dim {
            let on_x = ix == 0 || ix == g_dim - 1;
            let on_y = iy == 0 || iy == g_dim - 1;
            if on_x && on_y {
                writeln!(bdf, "SPC1, 1, 345, {}", gid_of(ix, iy)).unwrap();
            } else if on_x {
                writeln!(bdf, "SPC1, 1, 34, {}", gid_of(ix, iy)).unwrap();
            } else if on_y {
                writeln!(bdf, "SPC1, 1, 35, {}", gid_of(ix, iy)).unwrap();
            }
        }
    }
    writeln!(bdf, "SPC1, 1, 12, {}", gid_of(0, 0)).unwrap();
    writeln!(bdf, "SPC1, 1, 2, {}", gid_of(g_dim - 1, 0)).unwrap();
    writeln!(bdf, "ENDDATA").unwrap();

    let (case, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("CTRIA6 BDF import");

    let (phys, u) = solve_linear_case(&case, 1);
    let center_nid = case.mesh.external_ids.internal_node_id(gid_of(n, n)).unwrap();
    let w_center = u[phys.dof_layout.node_dof(center_nid, DofKind::Tz).unwrap()];

    let mut xs = Vec::with_capacity(g_dim);
    let mut ws = Vec::with_capacity(g_dim);
    for ix in 0..g_dim {
        let nid = case.mesh.external_ids.internal_node_id(gid_of(ix, n)).unwrap();
        xs.push(case.mesh.coords[nid.0][0]);
        ws.push(u[phys.dof_layout.node_dof(nid, DofKind::Tz).unwrap()]);
    }
    (w_center, phys.dof_layout.num_dofs(), xs, ws)
}

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    // ========================================================================
    // Part 1: CQUAD8 Scordelis-Lo Barrel Vault Roof (8x8 Quarter Model)
    // ========================================================================
    let r = 25.0_f64;
    let half_l = 25.0_f64;
    let phi_max = 40.0_f64.to_radians();
    let thickness = 0.25_f64;
    let e_mod = 4.32e8_f64;
    let nu = 0.0_f64;
    let q_z = 90.0_f64;
    let rho = q_z / thickness;

    let (n_phi, n_y) = (8usize, 8usize);
    let (g_phi, g_y) = (2 * n_phi + 1, 2 * n_y + 1);

    let mut bdf = String::new();
    writeln!(bdf, "SOL 101").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "  SPC = 1").unwrap();
    writeln!(bdf, "  LOAD = 1").unwrap();
    writeln!(bdf, "BEGIN BULK").unwrap();
    writeln!(bdf, "MAT1, 1, {e_mod:.6e}, , {nu:.6}, {rho:.6}").unwrap();
    writeln!(bdf, "PSHELL, 1, 1, {thickness:.6}, 1, , 1").unwrap();

    let mut gid_map: BTreeMap<(usize, usize), i64> = BTreeMap::new();
    let mut next_gid = 1i64;
    for iy in 0..g_y {
        let y = half_l * (iy as f64) / ((g_y - 1) as f64);
        for ip in 0..g_phi {
            if iy % 2 == 1 && ip % 2 == 1 {
                continue;
            }
            let phi = phi_max * (ip as f64) / ((g_phi - 1) as f64);
            let x = r * phi.sin();
            let z = r * phi.cos();
            let gid = next_gid;
            next_gid += 1;
            gid_map.insert((ip, iy), gid);
            writeln!(bdf, "GRID, {gid}, , {x:.12e}, {y:.12e}, {z:.12e}").unwrap();
        }
    }

    let mut eid = 1i64;
    for ey in 0..n_y {
        let iy0 = 2 * ey;
        for ep in 0..n_phi {
            let ip0 = 2 * ep;
            let g1 = gid_map[&(ip0, iy0)];
            let g2 = gid_map[&(ip0 + 2, iy0)];
            let g3 = gid_map[&(ip0 + 2, iy0 + 2)];
            let g4 = gid_map[&(ip0, iy0 + 2)];
            let g5 = gid_map[&(ip0 + 1, iy0)];
            let g6 = gid_map[&(ip0 + 2, iy0 + 1)];
            let g7 = gid_map[&(ip0 + 1, iy0 + 2)];
            let g8 = gid_map[&(ip0, iy0 + 1)];
            writeln!(
                bdf,
                "CQUAD8, {eid}, 1, {g1}, {g2}, {g3}, {g4}, {g5}, {g6}, +E{eid}"
            )
            .unwrap();
            writeln!(bdf, "+E{eid}, {g7}, {g8}").unwrap();
            eid += 1;
        }
    }

    for (&(ip, iy), &gid) in &gid_map {
        if iy == 0 {
            writeln!(bdf, "SPC1, 1, 135, {gid}").unwrap();
        }
        if iy == g_y - 1 {
            writeln!(bdf, "SPC1, 1, 246, {gid}").unwrap();
        }
        if ip == 0 {
            writeln!(bdf, "SPC1, 1, 156, {gid}").unwrap();
        }
    }
    writeln!(bdf, "GRAV, 1, 0, 1.0, 0.0, 0.0, -1.0").unwrap();
    writeln!(bdf, "ENDDATA").unwrap();

    let (vault_case, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("CQUAD8 Scordelis-Lo BDF import");

    let (vault_phys, vault_u) = solve_linear_case(&vault_case, 1);

    let deform_scale = 10.0_f64;
    let n_vault_nodes = vault_case.mesh.num_nodes();
    let mut nodes_undeformed = Vec::with_capacity(n_vault_nodes);
    let mut nodes_deformed = Vec::with_capacity(n_vault_nodes);
    let mut displacements = Vec::with_capacity(n_vault_nodes);
    let mut w_nodal = Vec::with_capacity(n_vault_nodes);

    for i in 0..n_vault_nodes {
        let nid = fem_ir::NodeId(i);
        let p = vault_case.mesh.coords[i];
        let ux = vault_u[vault_phys.dof_layout.node_dof(nid, DofKind::Tx).unwrap()];
        let uy = vault_u[vault_phys.dof_layout.node_dof(nid, DofKind::Ty).unwrap()];
        let uz = vault_u[vault_phys.dof_layout.node_dof(nid, DofKind::Tz).unwrap()];
        nodes_undeformed.push(p);
        displacements.push([ux, uy, uz]);
        nodes_deformed.push([
            p[0] + deform_scale * ux,
            p[1] + deform_scale * uy,
            p[2] + deform_scale * uz,
        ]);
        w_nodal.push(-uz);
    }

    let mut vault_quads = Vec::with_capacity(n_phi * n_y);
    for blk in &vault_case.mesh.blocks {
        let stride = blk.cell_type.num_nodes();
        for chunk in blk.connectivity.chunks_exact(stride) {
            vault_quads.push([chunk[0].0, chunk[1].0, chunk[2].0, chunk[3].0]);
        }
    }

    let mut free_edge_y = Vec::with_capacity(g_y);
    let mut free_edge_w = Vec::with_capacity(g_y);
    let mut crown_y = Vec::with_capacity(g_y);
    let mut crown_w = Vec::with_capacity(g_y);

    for iy in 0..g_y {
        let gid_edge = gid_map[&(g_phi - 1, iy)];
        let nid_edge = vault_case.mesh.external_ids.internal_node_id(gid_edge).unwrap();
        free_edge_y.push(vault_case.mesh.coords[nid_edge.0][1]);
        free_edge_w.push(-vault_u[vault_phys.dof_layout.node_dof(nid_edge, DofKind::Tz).unwrap()]);

        let gid_crown = gid_map[&(0, iy)];
        let nid_crown = vault_case.mesh.external_ids.internal_node_id(gid_crown).unwrap();
        crown_y.push(vault_case.mesh.coords[nid_crown.0][1]);
        crown_w.push(-vault_u[vault_phys.dof_layout.node_dof(nid_crown, DofKind::Tz).unwrap()]);
    }

    let w_edge_mid = *free_edge_w.last().unwrap();
    let w_ref = 0.3024_f64;
    let vault_rel_err = (w_edge_mid - w_ref).abs() / w_ref;
    assert!(vault_rel_err < 0.03);

    // ========================================================================
    // Part 2: CTRIA6 Simply-Supported Plate Refinement Sequence vs Navier Exact
    // ========================================================================
    let plate_a = 10.0_f64;
    let plate_t = 0.1_f64;
    let plate_e = 210e3_f64;
    let plate_nu = 0.3_f64;
    let plate_q = 1.0_f64;
    let d_flex = plate_e * plate_t.powi(3) / (12.0 * (1.0 - plate_nu * plate_nu));
    let w_navier_center = navier_ss_plate(0.5 * plate_a, 0.5 * plate_a, plate_a, plate_q, d_flex);

    let mesh_sizes = [2usize, 4, 8];
    let mut plate_num_elems = Vec::new();
    let mut plate_num_dofs = Vec::new();
    let mut plate_w_center = Vec::new();
    let mut plate_rel_errs = Vec::new();
    let mut plate_center_x = Vec::new();
    let mut plate_center_w_comp = Vec::new();
    let mut plate_center_w_exact = Vec::new();

    for &n in &mesh_sizes {
        let (wc, ndofs, xs, ws) = solve_ctria6_plate(n, plate_a, plate_t, plate_e, plate_nu, plate_q);
        let rel = (wc - w_navier_center).abs() / w_navier_center;
        plate_num_elems.push(2 * n * n);
        plate_num_dofs.push(ndofs);
        plate_w_center.push(wc);
        plate_rel_errs.push(rel);
        if n == 8 {
            plate_center_x = xs.clone();
            plate_center_w_comp = ws;
            plate_center_w_exact = xs
                .iter()
                .map(|&x| navier_ss_plate(x, 0.5 * plate_a, plate_a, plate_q, d_flex))
                .collect();
        }
    }
    let plate_8x8_err = *plate_rel_errs.last().unwrap();
    assert!(plate_8x8_err < 0.02);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 02: Curved Shells (CQUAD8 Scordelis-Lo & CTRIA6 SS Plate) ===");
    println!(
        "Model:     CQUAD8 8x8 Scordelis-Lo vault ({} DOFs) | CTRIA6 SS plate refinement 2x2..8x8",
        vault_phys.dof_layout.num_dofs()
    );
    println!(
        "Computed:  Scordelis-Lo w_free_edge = {w_edge_mid:.6} | CTRIA6 8x8 w_center = {:.6}",
        plate_w_center[2]
    );
    println!(
        "Reference: Scordelis-Lo ref = {w_ref:.4} (err = {:.3}%) | Navier w_center = {w_navier_center:.6} (err = {:.3}%) | runtime = {elapsed_ms:.1} ms",
        100.0 * vault_rel_err,
        100.0 * plate_8x8_err
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex02_fem_curved_shells",
            "title": "Curved Shells: CQUAD8 Scordelis-Lo Barrel Vault & CTRIA6 Plate",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": "CQUAD8 8x8 Scordelis-Lo quarter barrel vault + CTRIA6 simply-supported square plate (2x2, 4x4, 8x8)",
                "computed": format!("Vault w={w_edge_mid:.5}, Plate 8x8 w={:.5}", plate_w_center[2]),
                "reference": format!("MacNeal-Harder ref=0.3024 (err={:.2}%), Navier={w_navier_center:.5} (err={:.2}%)", 100.0 * vault_rel_err, 100.0 * plate_8x8_err)
            },
            "metrics": {
                "vault_dofs": vault_phys.dof_layout.num_dofs(),
                "vault_w_computed": w_edge_mid,
                "vault_w_ref": w_ref,
                "vault_rel_err": vault_rel_err,
                "plate_8x8_w_computed": plate_w_center[2],
                "plate_navier_exact": w_navier_center,
                "plate_8x8_rel_err": plate_8x8_err
            },
            "plot_data": {
                "scordelis_lo": {
                    "radius": r,
                    "half_length": half_l,
                    "phi_max_deg": 40.0,
                    "deform_scale": deform_scale,
                    "nodes_undeformed": nodes_undeformed,
                    "nodes_deformed": nodes_deformed,
                    "displacements": displacements,
                    "w_nodal": w_nodal,
                    "quads": vault_quads,
                    "free_edge_y": free_edge_y,
                    "free_edge_w_computed": free_edge_w,
                    "crown_y": crown_y,
                    "crown_w_computed": crown_w,
                    "w_free_edge_mid_computed": w_edge_mid,
                    "w_free_edge_mid_ref": w_ref
                },
                "ctria6_plate": {
                    "side_length": plate_a,
                    "mesh_sizes": mesh_sizes,
                    "num_elements": plate_num_elems,
                    "num_dofs": plate_num_dofs,
                    "w_center_computed": plate_w_center,
                    "w_navier_exact": w_navier_center,
                    "rel_errors": plate_rel_errs,
                    "centerline_x": plate_center_x,
                    "centerline_w_computed": plate_center_w_comp,
                    "centerline_w_exact": plate_center_w_exact
                }
            }
        });
        write_json(&path, &payload);
    }
}
