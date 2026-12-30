//! Example 05: Dissimilar-Mesh `*TIE` Patch Test & Abaqus `*COUPLING` (`control::run_sol101`)
//!
//! Demonstrates non-conforming mesh coupling via `control::run_sol101`:
//! 1. **2D `Quad4` Dissimilar-Mesh `*TIE` Patch Test (`2x2` coarse vs `3x3` fine)** imported
//!    from Abaqus `.inp` and automatically expanded into exact tied MPC constraints: exact
//!    uniform uniaxial stress `sigma_xx = 100.0` and linear displacement field across the
//!    non-conforming interface (`< 1e-11`).
//! 2. **3D `Hex8` Dissimilar-Mesh `*TIE` Patch Test (`1x2x2` vs `1x3x3`)** via `control::run_sol101`.
//! 3. **Abaqus `*COUPLING` (`*DISTRIBUTING` RBE3 & `*KINEMATIC` RBE2)** matching exact
//!    analytical uniaxial extension `u_x = F L / (E A)` to `< 1e-12`.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex05_fem_tie_coupling`
//!   `cargo run --release -p benchmarks --example ex05_fem_tie_coupling -- --json /tmp/ex05.json`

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

    let e_mod = 210_000.0_f64;
    let nu = 0.3_f64;
    let sigma0 = 100.0_f64;
    let exx_exact = sigma0 / e_mod;
    let eyy_exact = -nu * exx_exact;

    let cache = SolverCache::new();
    let cfg = SubcaseSolveConfig {
        solver: LinearSolverChoice::FaerLu,
        storage: MatrixStorage::General,
        deterministic: true,
        ..SubcaseSolveConfig::default()
    };

    // ========================================================================
    // Part 1: 2D Quad4 Dissimilar-Mesh *TIE Patch Test (2x2 Coarse vs 3x3 Fine)
    // ========================================================================
    let mut inp2d = String::new();
    writeln!(inp2d, "*HEADING").unwrap();
    writeln!(inp2d, "2D Quad4 2x2 vs 3x3 Dissimilar *TIE Patch Test").unwrap();
    writeln!(inp2d, "*NODE").unwrap();

    let c2 = |ix: usize, iy: usize| -> i64 { (iy * 3 + ix + 1) as i64 };
    for iy in 0..=2 {
        for ix in 0..=2 {
            writeln!(
                inp2d,
                "{}, {:.12e}, {:.12e}, 0.0",
                c2(ix, iy),
                (ix as f64) / 2.0,
                (iy as f64) / 2.0
            )
            .unwrap();
        }
    }
    let f2 = |ix: usize, iy: usize| -> i64 { (100 + iy * 4 + ix + 1) as i64 };
    for iy in 0..=3 {
        for ix in 0..=3 {
            writeln!(
                inp2d,
                "{}, {:.12e}, {:.12e}, 0.0",
                f2(ix, iy),
                1.0 + (ix as f64) / 3.0,
                (iy as f64) / 3.0
            )
            .unwrap();
        }
    }

    writeln!(inp2d, "*ELEMENT, TYPE=CPS4, ELSET=ALL_2D").unwrap();
    let mut eid = 1i64;
    let mut coarse_eids = Vec::new();
    for iy in 0..2 {
        for ix in 0..2 {
            writeln!(
                inp2d,
                "{eid}, {}, {}, {}, {}",
                c2(ix, iy),
                c2(ix + 1, iy),
                c2(ix + 1, iy + 1),
                c2(ix, iy + 1)
            )
            .unwrap();
            coarse_eids.push(eid);
            eid += 1;
        }
    }
    let mut fine_eids = Vec::new();
    for iy in 0..3 {
        for ix in 0..3 {
            writeln!(
                inp2d,
                "{eid}, {}, {}, {}, {}",
                f2(ix, iy),
                f2(ix + 1, iy),
                f2(ix + 1, iy + 1),
                f2(ix, iy + 1)
            )
            .unwrap();
            fine_eids.push(eid);
            eid += 1;
        }
    }
    // Interface element sets (coarse x=1 column: ix=1 -> eids 2, 4; fine x=1 column: ix=0 -> eids 5, 8, 11)
    writeln!(inp2d, "*ELSET, ELSET=MASTER_EL").unwrap();
    writeln!(inp2d, "2, 4").unwrap();
    writeln!(inp2d, "*ELSET, ELSET=SLAVE_EL").unwrap();
    writeln!(inp2d, "5, 8, 11").unwrap();
    writeln!(inp2d, "*ELSET, ELSET=LOAD_EL").unwrap();
    writeln!(inp2d, "7, 10, 13").unwrap();

    writeln!(inp2d, "*SURFACE, NAME=MASTER_SURF, TYPE=ELEMENT").unwrap();
    writeln!(inp2d, "MASTER_EL, S2").unwrap();
    writeln!(inp2d, "*SURFACE, NAME=SLAVE_SURF, TYPE=ELEMENT").unwrap();
    writeln!(inp2d, "SLAVE_EL, S4").unwrap();
    writeln!(inp2d, "*TIE, NAME=TIE_2D, POSITION TOLERANCE=1.0E-6").unwrap();
    writeln!(inp2d, "SLAVE_SURF, MASTER_SURF").unwrap();

    writeln!(inp2d, "*NSET, NSET=FIX_X").unwrap();
    writeln!(inp2d, "{}, {}, {}", c2(0, 0), c2(0, 1), c2(0, 2)).unwrap();
    writeln!(inp2d, "*NSET, NSET=FIX_Y").unwrap();
    writeln!(inp2d, "{}", c2(0, 0)).unwrap();

    writeln!(inp2d, "*MATERIAL, NAME=STEEL").unwrap();
    writeln!(inp2d, "*ELASTIC").unwrap();
    writeln!(inp2d, "{e_mod:.6e}, {nu:.6}").unwrap();
    writeln!(inp2d, "*SOLID SECTION, ELSET=ALL_2D, MATERIAL=STEEL").unwrap();
    writeln!(inp2d, "1.0").unwrap();
    writeln!(inp2d, "*STEP").unwrap();
    writeln!(inp2d, "*STATIC").unwrap();
    writeln!(inp2d, "*BOUNDARY").unwrap();
    writeln!(inp2d, "FIX_X, 1, 1, 0.0").unwrap();
    writeln!(inp2d, "FIX_Y, 2, 2, 0.0").unwrap();
    writeln!(inp2d, "*DLOAD").unwrap();
    writeln!(inp2d, "LOAD_EL, P2, {:.6}", -sigma0).unwrap();
    writeln!(inp2d, "*END STEP").unwrap();

    let (case2d, _) = import_deck_str(
        DeckFormat::AbaqusInp,
        &inp2d,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import 2D *TIE .inp");

    let run2d = run_sol101(
        &case2d,
        VersionChain::new(),
        None,
        &BTreeMap::new(),
        &cfg,
        &cache,
        1,
        &CancellationToken::new(),
        None,
    )
    .expect("control::run_sol101 2D *TIE");
    let sc2d = &run2d.subcases[&1];

    let mut nodes_2d = Vec::new();
    let mut disp_2d = Vec::new();
    let mut disp_2d_exact = Vec::new();
    let mut max_u_err_2d = 0.0_f64;

    for i in 0..case2d.mesh.num_nodes() {
        let [x, y, _] = case2d.mesh.coords[i];
        let ux = sc2d.u_full[sc2d.dof_layout.node_dof(NodeId(i), DofKind::Tx).unwrap()];
        let uy = sc2d.u_full[sc2d.dof_layout.node_dof(NodeId(i), DofKind::Ty).unwrap()];
        let ux_ex = exx_exact * x;
        let uy_ex = eyy_exact * y;
        max_u_err_2d = max_u_err_2d.max((ux - ux_ex).abs()).max((uy - uy_ex).abs());
        nodes_2d.push([x, y]);
        disp_2d.push([ux, uy]);
        disp_2d_exact.push([ux_ex, uy_ex]);
    }

    let stress_slice = sc2d.stress_elem_field.as_f64_slice().unwrap();
    let mut coarse_polys = Vec::new();
    let mut fine_polys = Vec::new();
    let mut elem_centroids_x = Vec::new();
    let mut elem_centroids_y = Vec::new();
    let mut elem_sigma_xx = Vec::new();
    let mut elem_sigma_yy = Vec::new();
    let mut elem_tau_xy = Vec::new();
    let mut elem_side = Vec::new();
    let mut max_sig_err_2d = 0.0_f64;

    let blk = &case2d.mesh.blocks[0];
    for (e_idx, chunk) in blk.connectivity.chunks_exact(4).enumerate() {
        let poly: Vec<[f64; 2]> = chunk
            .iter()
            .map(|n| [case2d.mesh.coords[n.0][0], case2d.mesh.coords[n.0][1]])
            .collect();
        let cx = poly.iter().map(|p| p[0]).sum::<f64>() / 4.0;
        let cy = poly.iter().map(|p| p[1]).sum::<f64>() / 4.0;
        let sxx = stress_slice[e_idx * 6];
        let syy = stress_slice[e_idx * 6 + 1];
        let sxy = stress_slice[e_idx * 6 + 3];
        max_sig_err_2d = max_sig_err_2d
            .max((sxx - sigma0).abs() / sigma0)
            .max(syy.abs() / sigma0)
            .max(sxy.abs() / sigma0);

        if e_idx < coarse_eids.len() {
            coarse_polys.push(poly);
            elem_side.push("coarse_2x2");
        } else {
            fine_polys.push(poly);
            elem_side.push("fine_3x3");
        }
        elem_centroids_x.push(cx);
        elem_centroids_y.push(cy);
        elem_sigma_xx.push(sxx);
        elem_sigma_yy.push(syy);
        elem_tau_xy.push(sxy);
    }
    assert!(max_u_err_2d < 1e-11);
    assert!(max_sig_err_2d < 1e-11);

    // ========================================================================
    // Part 2: 3D Hex8 Dissimilar-Mesh *TIE Patch Test (1x2x2 vs 1x3x3)
    // ========================================================================
    let mut inp3d = String::new();
    writeln!(inp3d, "*HEADING").unwrap();
    writeln!(inp3d, "3D Hex8 2x2 vs 3x3 *TIE Patch Test").unwrap();
    writeln!(inp3d, "*NODE").unwrap();
    let c3 = |ix: usize, iy: usize, iz: usize| -> i64 { (iz * 6 + iy * 2 + ix + 1) as i64 };
    for iz in 0..=2 {
        for iy in 0..=2 {
            for ix in 0..=1 {
                writeln!(
                    inp3d,
                    "{}, {:.12e}, {:.12e}, {:.12e}",
                    c3(ix, iy, iz),
                    ix as f64,
                    iy as f64 / 2.0,
                    iz as f64 / 2.0
                )
                .unwrap();
            }
        }
    }
    let f3 = |ix: usize, iy: usize, iz: usize| -> i64 { (100 + iz * 8 + iy * 2 + ix + 1) as i64 };
    for iz in 0..=3 {
        for iy in 0..=3 {
            for ix in 0..=1 {
                writeln!(
                    inp3d,
                    "{}, {:.12e}, {:.12e}, {:.12e}",
                    f3(ix, iy, iz),
                    1.0 + ix as f64,
                    iy as f64 / 3.0,
                    iz as f64 / 3.0
                )
                .unwrap();
            }
        }
    }
    writeln!(inp3d, "*ELEMENT, TYPE=C3D8, ELSET=ALL_SOLID").unwrap();
    let mut e3 = 1i64;
    for iz in 0..2 {
        for iy in 0..2 {
            writeln!(
                inp3d,
                "{e3}, {}, {}, {}, {}, {}, {}, {}, {}",
                c3(0, iy, iz),
                c3(1, iy, iz),
                c3(1, iy + 1, iz),
                c3(0, iy + 1, iz),
                c3(0, iy, iz + 1),
                c3(1, iy, iz + 1),
                c3(1, iy + 1, iz + 1),
                c3(0, iy + 1, iz + 1)
            )
            .unwrap();
            e3 += 1;
        }
    }
    for iz in 0..3 {
        for iy in 0..3 {
            writeln!(
                inp3d,
                "{e3}, {}, {}, {}, {}, {}, {}, {}, {}",
                f3(0, iy, iz),
                f3(1, iy, iz),
                f3(1, iy + 1, iz),
                f3(0, iy + 1, iz),
                f3(0, iy, iz + 1),
                f3(1, iy, iz + 1),
                f3(1, iy + 1, iz + 1),
                f3(0, iy + 1, iz + 1)
            )
            .unwrap();
            e3 += 1;
        }
    }
    writeln!(inp3d, "*ELSET, ELSET=COARSE_EL\n1, 2, 3, 4").unwrap();
    writeln!(inp3d, "*ELSET, ELSET=FINE_EL\n5, 6, 7, 8, 9, 10, 11, 12, 13").unwrap();
    writeln!(inp3d, "*SURFACE, NAME=M3, TYPE=ELEMENT\nCOARSE_EL, S4").unwrap();
    writeln!(inp3d, "*SURFACE, NAME=S3, TYPE=ELEMENT\nFINE_EL, S6").unwrap();
    writeln!(inp3d, "*TIE, NAME=TIE_3D, POSITION TOLERANCE=1.0E-6\nS3, M3").unwrap();
    writeln!(inp3d, "*MATERIAL, NAME=STEEL\n*ELASTIC\n{e_mod:.6e}, {nu:.6}").unwrap();
    writeln!(inp3d, "*SOLID SECTION, ELSET=ALL_SOLID, MATERIAL=STEEL").unwrap();
    writeln!(inp3d, "*STEP\n*STATIC\n*BOUNDARY").unwrap();
    for iz in 0..=2 {
        for iy in 0..=2 {
            writeln!(inp3d, "{}, 1, 1, 0.0", c3(0, iy, iz)).unwrap();
        }
    }
    for iz in 0..=2 {
        writeln!(inp3d, "{}, 2, 2, 0.0", c3(0, 0, iz)).unwrap();
    }
    for iy in 0..=2 {
        writeln!(inp3d, "{}, 3, 3, 0.0", c3(0, iy, 0)).unwrap();
    }
    writeln!(inp3d, "*DLOAD\nFINE_EL, P4, {:.6}\n*END STEP", -sigma0).unwrap();

    let (case3d, _) = import_deck_str(
        DeckFormat::AbaqusInp,
        &inp3d,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Import 3D *TIE .inp");
    let run3d = run_sol101(
        &case3d,
        VersionChain::new(),
        None,
        &BTreeMap::new(),
        &cfg,
        &cache,
        1,
        &CancellationToken::new(),
        None,
    )
    .expect("control::run_sol101 3D *TIE");
    let sc3d = &run3d.subcases[&1];
    let s3d = sc3d.stress_elem_field.as_f64_slice().unwrap();
    let mut max_sig_err_3d = 0.0_f64;
    for e in 0..13 {
        max_sig_err_3d = max_sig_err_3d
            .max((s3d[e * 6] - sigma0).abs() / sigma0)
            .max(s3d[e * 6 + 1].abs() / sigma0)
            .max(s3d[e * 6 + 2].abs() / sigma0);
    }
    assert!(max_sig_err_3d < 1e-11);

    // ========================================================================
    // Part 3: Abaqus *COUPLING (*DISTRIBUTING RBE3 & *KINEMATIC RBE2)
    // ========================================================================
    let run_coupling = |kind_kw: &str| -> (f64, f64, f64) {
        let coup_inp = format!(
            "\
*HEADING
Abaqus Coupling {kind_kw}
*NODE
1, 0.0, 0.0, 0.0
2, 2.0, 0.0, 0.0
3, 2.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
100, 2.0, 0.5, 0.0
*ELEMENT, TYPE=CPS4, ELSET=PLATE
1, 1, 2, 3, 4
*MATERIAL, NAME=AL
*ELASTIC
100000.0, 0.0
*SOLID SECTION, ELSET=PLATE, MATERIAL=AL
1.0
*NSET, NSET=RIGHT_EDGE
2, 3
*COUPLING, CONSTRAINT NAME=TIP_COUP, REF NODE=100, SURFACE=RIGHT_EDGE
{kind_kw}
1, 2
*STEP
*STATIC
*BOUNDARY
1, 1, 2, 0.0
4, 1, 2, 0.0
*CLOAD
100, 1, 500.0
*END STEP
"
        );
        let (cc, _) = import_deck_str(
            DeckFormat::AbaqusInp,
            &coup_inp,
            &ImportOptions {
                fail_on_unsupported_physics: true,
                ..ImportOptions::default()
            },
        )
        .expect("Import *COUPLING .inp");
        let rr = run_sol101(
            &cc,
            VersionChain::new(),
            None,
            &BTreeMap::new(),
            &cfg,
            &cache,
            1,
            &CancellationToken::new(),
            None,
        )
        .expect("run_sol101 *COUPLING");
        let sc = &rr.subcases[&1];
        let ref_nid = cc.mesh.external_ids.internal_node_id(100).unwrap();
        let n2 = cc.mesh.external_ids.internal_node_id(2).unwrap();
        let ux_ref = sc.u_full[sc.dof_layout.node_dof(ref_nid, DofKind::Tx).unwrap()];
        let ux_edge = sc.u_full[sc.dof_layout.node_dof(n2, DofKind::Tx).unwrap()];
        let ux_exact = 500.0 * 2.0 / (100_000.0 * 1.0);
        (ux_ref, ux_edge, (ux_ref - ux_exact).abs() / ux_exact)
    };

    let (dist_ref_ux, dist_edge_ux, dist_err) =
        run_coupling("*DISTRIBUTING, WEIGHTING METHOD=UNIFORM");
    let (kin_ref_ux, kin_edge_ux, kin_err) = run_coupling("*KINEMATIC");
    assert!(dist_err < 1e-12);
    assert!(kin_err < 1e-12);

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 05: Dissimilar-Mesh *TIE Patch Test & *COUPLING (control::run_sol101) ===");
    println!(
        "Model:     2D Quad4 (2x2 vs 3x3) + 3D Hex8 (2x2 vs 3x3) *TIE + Abaqus *COUPLING (RBE3/RBE2)"
    );
    println!(
        "Computed:  2D *TIE sigma_xx=[{:.6}..{:.6}] | *COUPLING RBE3 ux={dist_ref_ux:.6}, RBE2 ux={kin_ref_ux:.6}",
        elem_sigma_xx.iter().cloned().fold(f64::INFINITY, f64::min),
        elem_sigma_xx.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
    );
    println!(
        "Reference: Uniform sigma_xx={sigma0:.1}: 2D err={max_sig_err_2d:.2e}, 3D err={max_sig_err_3d:.2e}, u_err={max_u_err_2d:.2e} | *COUPLING err=({dist_err:.2e}, {kin_err:.2e}) | runtime={elapsed_ms:.1} ms"
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex05_fem_tie_coupling",
            "title": "Dissimilar-Mesh *TIE Patch Test & *COUPLING (control::run_sol101)",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": "2D Quad4 (2x2 vs 3x3) & 3D Hex8 (2x2 vs 3x3) *TIE patch tests + *COUPLING (DISTRIBUTING/KINEMATIC)",
                "computed": format!("2D *TIE max_sig_err={max_sig_err_2d:.2e}, 3D *TIE max_sig_err={max_sig_err_3d:.2e}"),
                "reference": format!("Exact uniform tension sigma_xx={sigma0:.1} & exact coupling ux=0.01 (err={dist_err:.2e})")
            },
            "metrics": {
                "tie_2d_max_u_err": max_u_err_2d,
                "tie_2d_max_stress_rel_err": max_sig_err_2d,
                "tie_3d_max_stress_rel_err": max_sig_err_3d,
                "coupling_distributing_rel_err": dist_err,
                "coupling_kinematic_rel_err": kin_err
            },
            "plot_data": {
                "sigma_exact": sigma0,
                "interface_x": 1.0,
                "coarse_polygons": coarse_polys,
                "fine_polygons": fine_polys,
                "nodes": nodes_2d,
                "displacements": disp_2d,
                "displacements_exact": disp_2d_exact,
                "elem_centroids_x": elem_centroids_x,
                "elem_centroids_y": elem_centroids_y,
                "elem_sigma_xx": elem_sigma_xx,
                "elem_sigma_yy": elem_sigma_yy,
                "elem_tau_xy": elem_tau_xy,
                "elem_side": elem_side,
                "coupling": {
                    "ux_exact": 0.01,
                    "distributing_ref_ux": dist_ref_ux,
                    "distributing_edge_ux": dist_edge_ux,
                    "kinematic_ref_ux": kin_ref_ux,
                    "kinematic_edge_ux": kin_edge_ux
                }
            }
        });
        write_json(&path, &payload);
    }
}
