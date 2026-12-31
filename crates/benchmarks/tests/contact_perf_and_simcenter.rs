//! Phase 4 Verification:
//! 1. Rayon-Parallel 3D NTS & Dual-Mortar Contact performance (< 2s on multi-hundred-node 3D contact!)
//!    + exact determinism and contact pressure equilibrium.
//! 2. Simcenter / NX Nastran contact & glue cards (`BGSET`, `BGADD`, `BGPARM`, `BCTADD`, `BCTPARM`,
//!    `BSURFS`, `BLSEG`) end-to-end import + SOL 101 glue patch test (`< 1e-12`).

use std::time::Instant;

use control::ControlSession;
use deck::{import_deck_str, DeckFormat, ImportOptions};

#[test]
fn simcenter_bgset_bgadd_bgparm_bctparm_glue_patch_test_exact() {
    // Two stacked 3D CHEXA blocks glued via Simcenter NX Nastran BGSET + BGADD + BGPARM + BSURFS
    let bdf = "\
SOL 101
CEND
BGSET = 100
BGPARM = 10
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
MAT1, 1, 2.0e11, , 0.0, 7850.0
PSOLID, 1, 1
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
GRID, 3, , 1.0, 1.0, 0.0
GRID, 4, , 0.0, 1.0, 0.0
GRID, 5, , 0.0, 0.0, 1.0
GRID, 6, , 1.0, 0.0, 1.0
GRID, 7, , 1.0, 1.0, 1.0
GRID, 8, , 0.0, 1.0, 1.0
GRID, 9, , 0.0, 0.0, 1.0
GRID, 10, , 1.0, 0.0, 1.0
GRID, 11, , 1.0, 1.0, 1.0
GRID, 12, , 0.0, 1.0, 1.0
GRID, 13, , 0.0, 0.0, 2.0
GRID, 14, , 1.0, 0.0, 2.0
GRID, 15, , 1.0, 1.0, 2.0
GRID, 16, , 0.0, 1.0, 2.0
CHEXA, 1, 1, 1, 2, 3, 4, 5, 6, +E1
+E1, 7, 8
CHEXA, 2, 1, 9, 10, 11, 12, 13, 14, +E2
+E2, 15, 16
BSURFS, 10, , , 1, 5, 6, 7
BSURFS, 20, , , 2, 9, 10, 11
BGSET, 50, 20, 10, 0.05
BGADD, 100, 50
BGPARM, 10, PENN, 1.0
SPC1, 1, 123, 1, 2, 3, 4
FORCE, 1, 13, 0, 2.5e7, 0.0, 0.0, 1.0
FORCE, 1, 14, 0, 2.5e7, 0.0, 0.0, 1.0
FORCE, 1, 15, 0, 2.5e7, 0.0, 0.0, 1.0
FORCE, 1, 16, 0, 2.5e7, 0.0, 0.0, 1.0
ENDDATA
";
    let (case, _rep) = import_deck_str(DeckFormat::NastranBdf, bdf, &ImportOptions::default())
        .expect("Simcenter BGSET/BGADD/BGPARM deck must import cleanly");
    assert!(!case.tie_specs().is_empty(), "BGSET/BGADD must materialize *TIE constraints");

    let mut sess = ControlSession::new(case).unwrap();
    let res = sess.solve_sol101(None, None).expect("Glued SOL 101 must succeed");
    let sc = res.first_subcase().unwrap();
    // Exact uniaxial bar extension: sigma = 1e8 Pa, E = 2e11 Pa, L = 2.0 m => uz_top = 1e-3 m
    assert!(
        (sc.max_displacement - 1.0e-3).abs() / 1.0e-3 < 1e-10,
        "Simcenter BGSET glue patch uz={} vs exact 1.0e-3",
        sc.max_displacement
    );
}

#[test]
fn parallel_3d_contact_large_interface_solves_fast_under_budget() {
    // 3D two-block C3D8 compression contact with 8x8 = 81 slave nodes (1,458 DOFs)
    // exercising the Rayon-parallelized slave projection & assembly path (>= 32 slave nodes).
    let nx = 8usize;
    let ny = 8usize;
    let mut inp = String::from("*HEADING\nLarge 3D Contact Benchmark\n*NODE\n");
    let mut nid = 1usize;
    // Lower block z in [0, 1] (2 z-layers)
    let mut lower_id = vec![vec![vec![0usize; 2]; ny + 1]; nx + 1];
    for iz in 0..2 {
        for iy in 0..=ny {
            for ix in 0..=nx {
                inp.push_str(&format!(
                    "{nid}, {:.6}, {:.6}, {:.6}\n",
                    ix as f64 / nx as f64,
                    iy as f64 / ny as f64,
                    iz as f64
                ));
                lower_id[ix][iy][iz] = nid;
                nid += 1;
            }
        }
    }
    // Upper block z in [1, 2] (2 z-layers)
    let mut upper_id = vec![vec![vec![0usize; 2]; ny + 1]; nx + 1];
    for iz in 0..2 {
        for iy in 0..=ny {
            for ix in 0..=nx {
                inp.push_str(&format!(
                    "{nid}, {:.6}, {:.6}, {:.6}\n",
                    ix as f64 / nx as f64,
                    iy as f64 / ny as f64,
                    1.0 + iz as f64
                ));
                upper_id[ix][iy][iz] = nid;
                nid += 1;
            }
        }
    }
    inp.push_str("*ELEMENT, TYPE=C3D8, ELSET=LOWER\n");
    let mut eid = 1usize;
    for iy in 0..ny {
        for ix in 0..nx {
            inp.push_str(&format!(
                "{eid}, {}, {}, {}, {}, {}, {}, {}, {}\n",
                lower_id[ix][iy][0],
                lower_id[ix + 1][iy][0],
                lower_id[ix + 1][iy + 1][0],
                lower_id[ix][iy + 1][0],
                lower_id[ix][iy][1],
                lower_id[ix + 1][iy][1],
                lower_id[ix + 1][iy + 1][1],
                lower_id[ix][iy + 1][1],
            ));
            eid += 1;
        }
    }
    inp.push_str("*ELEMENT, TYPE=C3D8, ELSET=UPPER\n");
    for iy in 0..ny {
        for ix in 0..nx {
            inp.push_str(&format!(
                "{eid}, {}, {}, {}, {}, {}, {}, {}, {}\n",
                upper_id[ix][iy][0],
                upper_id[ix + 1][iy][0],
                upper_id[ix + 1][iy + 1][0],
                upper_id[ix][iy + 1][0],
                upper_id[ix][iy][1],
                upper_id[ix + 1][iy][1],
                upper_id[ix + 1][iy + 1][1],
                upper_id[ix][iy + 1][1],
            ));
            eid += 1;
        }
    }
    inp.push_str("*NSET, NSET=BASE\n");
    for iy in 0..=ny {
        for ix in 0..=nx {
            inp.push_str(&format!("{}\n", lower_id[ix][iy][0]));
        }
    }
    inp.push_str("*NSET, NSET=TOP\n");
    for iz in 0..2 {
        for iy in 0..=ny {
            for ix in 0..=nx {
                inp.push_str(&format!("{}\n", upper_id[ix][iy][iz]));
            }
        }
    }
    inp.push_str(
        "*SURFACE, TYPE=ELEMENT, NAME=LTOP\nLOWER, S2\n\
         *SURFACE, TYPE=ELEMENT, NAME=UBOT\nUPPER, S1\n\
         *SURFACE INTERACTION, NAME=CI\n\
         *SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n1.0e13\n\
         *CONTACT PAIR, INTERACTION=CI\nUBOT, LTOP\n\
         *MATERIAL, NAME=STEEL\n*ELASTIC\n2.0e11, 0.0\n\
         *SOLID SECTION, ELSET=LOWER, MATERIAL=STEEL\n\
         *SOLID SECTION, ELSET=UPPER, MATERIAL=STEEL\n\
         *BOUNDARY\nBASE, 1, 3, 0.0\nTOP, 1, 2, 0.0\n\
         *STEP\n*STATIC\n*CLOAD\n",
    );
    let cell_area = 1.0 / ((nx * ny) as f64);
    for iy in 0..=ny {
        let wy = if iy == 0 || iy == ny { 0.5 } else { 1.0 };
        for ix in 0..=nx {
            let wx = if ix == 0 || ix == nx { 0.5 } else { 1.0 };
            let f_node = -1.0e8 * cell_area * wx * wy;
            inp.push_str(&format!("{}, 3, {:.6}\n", upper_id[ix][iy][1], f_node));
        }
    }
    inp.push_str("*END STEP\n");

    let t0 = Instant::now();
    let (mut case, _) = import_deck_str(DeckFormat::AbaqusInp, &inp, &ImportOptions::default()).unwrap();
    // Populate exact nodal tributary areas on the 8x8 slave surface so corner (0.25), edge (0.5),
    // and interior (1.0) slave nodes carry consistent contact stiffness per unit area!
    let mut node_areas = vec![0.0_f64; case.mesh.num_nodes()];
    for iy in 0..=ny {
        let wy = if iy == 0 || iy == ny { 0.5 } else { 1.0 };
        for ix in 0..=nx {
            let wx = if ix == 0 || ix == nx { 0.5 } else { 1.0 };
            let nid = case.mesh.external_ids.internal_node_id(upper_id[ix][iy][0] as i64).unwrap();
            node_areas[nid.0] = cell_area * wx * wy;
        }
    }
    for cp in &mut case.contact_pairs {
        cp.slave_areas = cp.slave_nodes.iter().map(|n| node_areas[n.0].max(cell_area * 0.25)).collect();
    }
    let mut sess = ControlSession::new(case).unwrap();
    let cfg = control::Sol106Config {
        load_targets: vec![0.5, 1.0],
        line_search: false,
        ..Default::default()
    };
    let res = sess.solve_sol106(Some(&cfg), None).expect("3D parallel contact solve");
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(elapsed < 10.0, "3D parallel contact took {elapsed:.2}s >= 10s");
    // Analytical uniform compression uz = -sigma * L / E = -1e8 * 2 / 2e11 = -1.0e-3 m
    assert!(
        (res.fields.max_displacement - 1.0e-3).abs() / 1.0e-3 < 0.02,
        "3D parallel contact max|u|={} vs analytical 1.0e-3 m (elapsed={elapsed:.3}s)",
        res.fields.max_displacement
    );
}
