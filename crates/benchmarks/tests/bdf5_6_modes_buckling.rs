//! Wave 7 (`BDF-5` `SOL 103` Normal Modes + `BDF-6` `SOL 105` Linear Buckling)
//! analytical benchmarks, invariance checks, and real MYSTRAN `.F06` golden verifications.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;

use control::{ControlSession, Sol103Config, Sol105Config};
use deck::{import_deck_path, DeckFormat, DeckImporter, ImportOptions, NastranImporter};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, EigenMethodSpec,
    EigenNormSpec, ElemId, ElementBlock, ExternalIdMap, IndependentLoadCase, Line2ElementAux,
    LoadSet, MaterialId, MaterialSpec, MeshIR, NodalLoad, NodeId, PointMassElement, PropertyId,
    PropertySpec, ScalarSpringElement, SectionSpec, SolutionType,
};

fn import_bdf_str(bdf: &str) -> CaseIR {
    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("BDF import should succeed");
    assert!(
        report.can_solve(),
        "BDF import blocked: {:?}",
        report.unsupported_physics_count
    );
    case
}

/// Parses the `R E A L   E I G E N V A L U E S` table from a MYSTRAN `.F06` file.
/// Returns `(eigenvalues, frequencies_hz)` (for buckling `.F06`s, `frequencies_hz` is empty).
fn parse_mystran_f06_eigenvalues(path: &Path) -> (Vec<f64>, Vec<f64>) {
    let text = std::fs::read_to_string(path).expect("read MYSTRAN F06");
    let mut in_table = false;
    let mut eigs = Vec::new();
    let mut freqs = Vec::new();
    for line in text.lines() {
        if line.contains("R E A L   E I G E N V A L U E S") || line.contains("REAL EIGENVALUES") {
            in_table = true;
            continue;
        }
        if !in_table {
            continue;
        }
        if line.contains(">> LINK") || (line.trim().is_empty() && !eigs.is_empty()) {
            break;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() >= 3
            && toks[0].parse::<usize>().is_ok()
            && toks[1].parse::<usize>().is_ok()
        {
            if let Ok(lam) = toks[2].parse::<f64>() {
                eigs.push(lam);
                if toks.len() >= 5 {
                    if let Ok(hz) = toks[4].parse::<f64>() {
                        freqs.push(hz);
                    }
                }
            }
        }
    }
    (eigs, freqs)
}

// ============================================================================
// 1. SOL 103 Analytical Verification Benchmarks
// ============================================================================

#[test]
fn sol103_analytical_fixed_free_rod_lumped_and_coupled() {
    // Fixed-free axial rod of length L=10, E=2e11, rho=7800, A=0.01 (20 CROD elements).
    // Exact analytical: f_n = (2n - 1) / (4 L) * sqrt(E / rho).
    let l = 10.0_f64;
    let e_mod = 2.0e11_f64;
    let rho = 7800.0_f64;
    let n_elem = 20usize;
    let dx = l / (n_elem as f64);

    let mut bdf = String::from(
        "SOL 103\nCEND\nSPC = 1\nMETHOD = 1\nBEGIN BULK\n\
         EIGRL, 1, , , 3\n\
         MAT1, 1, 2.0E11, , 0.3, 7800.0\n\
         PROD, 1, 1, 0.01\n\
         SPC1, 1, 123, 1\n",
    );
    for i in 0..=n_elem {
        let gid = i + 1;
        bdf.push_str(&format!("GRID, {gid}, , {:.6}, 0.0, 0.0\n", (i as f64) * dx));
        if i > 0 {
            // Constrain transverse DOFs (2, 3) so pure axial modes appear cleanly first.
            bdf.push_str(&format!("SPC1, 1, 23, {gid}\n"));
            bdf.push_str(&format!("CROD, {i}, 1, {i}, {gid}\n"));
        }
    }
    bdf.push_str("ENDDATA\n");

    let f1_exact = (1.0 / (4.0 * l)) * (e_mod / rho).sqrt();
    let f2_exact = (3.0 / (4.0 * l)) * (e_mod / rho).sqrt();

    let case = import_bdf_str(&bdf);
    assert_eq!(case.sol_type, SolutionType::NormalModes103);

    for coupled in [false, true] {
        let mut session = ControlSession::new(case.clone()).unwrap();
        let cfg = Sol103Config {
            coupled_mass: Some(coupled),
            tol: 1e-10,
            ..Default::default()
        };
        let res = session.solve_sol103(None, Some(&cfg), None).unwrap();
        let sc = res.first_subcase().unwrap();
        assert_eq!(sc.modes.len(), 3);
        let err1 = (sc.modes[0].frequency_hz - f1_exact).abs() / f1_exact;
        let err2 = (sc.modes[1].frequency_hz - f2_exact).abs() / f2_exact;
        assert!(
            err1 < 1e-3,
            "Rod f1 (coupled={coupled}): got {:.4}, exact {:.4}, rel_err={:.3e}",
            sc.modes[0].frequency_hz,
            f1_exact,
            err1
        );
        assert!(
            err2 < 5e-3,
            "Rod f2 (coupled={coupled}): got {:.4}, exact {:.4}, rel_err={:.3e}",
            sc.modes[1].frequency_hz,
            f2_exact,
            err2
        );
        assert!(sc.max_eigen_residual < 1e-10);
    }
}

#[test]
fn sol103_analytical_cantilever_euler_bernoulli_beam() {
    // Cantilever beam L=2.0, E=2.1e11, nu=0.3, rho=7850, square b=h=0.05 (A=2.5e-3, I=5.2083333e-7).
    // Exact: f_1 = (1.875104^2 / (2 pi L^2)) * sqrt(E I / (rho A)).
    let l = 2.0_f64;
    let e_mod = 2.1e11_f64;
    let rho = 7850.0_f64;
    let area = 2.5e-3_f64;
    let i_val = 0.05_f64.powi(4) / 12.0;
    let n_elem = 16usize;
    let dx = l / (n_elem as f64);

    let mut bdf = format!(
        "SOL 103\nCEND\nSPC = 1\nMETHOD = 1\nBEGIN BULK\n\
         EIGRL, 1, , , 4\n\
         MAT1, 1, {e_mod:.6E}, , 0.3, {rho:.6E}\n\
         PBAR, 1, 1, {area:.8E}, {i_val:.8E}, {i_val:.8E}, {:.8E}\n\
         SPC1, 1, 123456, 1\n",
        1.5 * i_val
    );
    for i in 0..=n_elem {
        let gid = i + 1;
        bdf.push_str(&format!("GRID, {gid}, , {:.8}, 0.0, 0.0\n", (i as f64) * dx));
        if i > 0 {
            bdf.push_str(&format!("CBAR, {i}, 1, {i}, {gid}, 0.0, 1.0, 0.0\n"));
        }
    }
    bdf.push_str("ENDDATA\n");

    let f1_exact = (1.875_104_07_f64.powi(2) / (2.0 * PI * l * l)) * (e_mod * i_val / (rho * area)).sqrt();
    let f2_exact = (4.694_091_13_f64.powi(2) / (2.0 * PI * l * l)) * (e_mod * i_val / (rho * area)).sqrt();

    let case = import_bdf_str(&bdf);
    for coupled in [false, true] {
        let mut session = ControlSession::new(case.clone()).unwrap();
        let cfg = Sol103Config {
            coupled_mass: Some(coupled),
            tol: 1e-10,
            ..Default::default()
        };
        let res = session.solve_sol103(None, Some(&cfg), None).unwrap();
        let sc = res.first_subcase().unwrap();
        // Repeated bending pair (Y & Z) for mode 1 and mode 2
        let err1 = (sc.modes[0].frequency_hz - f1_exact).abs() / f1_exact;
        let err1_pair = (sc.modes[1].frequency_hz - f1_exact).abs() / f1_exact;
        let err2 = (sc.modes[2].frequency_hz - f2_exact).abs() / f2_exact;
        assert!(
            err1 < 3e-3 && err1_pair < 3e-3,
            "Cantilever f1 (coupled={coupled}): got {:.4}/{:.4}, exact {:.4}",
            sc.modes[0].frequency_hz,
            sc.modes[1].frequency_hz,
            f1_exact
        );
        assert!(
            err2 < 1e-2,
            "Cantilever f2 (coupled={coupled}): got {:.4}, exact {:.4}",
            sc.modes[2].frequency_hz,
            f2_exact
        );
        assert!(sc.max_eigen_residual < 1e-10);
    }
}

#[test]
fn sol103_analytical_simply_supported_square_plate() {
    // Simply-supported thin square plate L=1.0, t=0.01, E=2.0e11, nu=0.3, rho=7800 (8x8 Quad4).
    // Exact Kirchhoff Navier: f_{11} = (pi / L^2) * sqrt(D / (rho * t)), D = E t^3 / (12 (1 - nu^2)).
    let l = 1.0_f64;
    let t = 0.01_f64;
    let e_mod = 2.0e11_f64;
    let nu = 0.3_f64;
    let rho = 7800.0_f64;
    let d_flex = e_mod * t.powi(3) / (12.0 * (1.0 - nu * nu));
    let f11_exact = (PI / (l * l)) * (d_flex / (rho * t)).sqrt();

    let n = 8usize;
    let h = l / (n as f64);
    let mut bdf = format!(
        "SOL 103\nCEND\nSPC = 1\nMETHOD = 1\nBEGIN BULK\n\
         EIGRL, 1, , , 4\n\
         MAT1, 1, {e_mod:.6E}, , {nu}, {rho:.6E}\n\
         PSHELL, 1, 1, {t}, 1, , 1\n"
    );
    for iy in 0..=n {
        for ix in 0..=n {
            let gid = iy * (n + 1) + ix + 1;
            bdf.push_str(&format!(
                "GRID, {gid}, , {:.6}, {:.6}, 0.0\n",
                (ix as f64) * h,
                (iy as f64) * h
            ));
            if ix == 0 || ix == n || iy == 0 || iy == n {
                // Simply supported: fix w (3) on all edges, plus in-plane (1,2) to prevent in-plane RBMs
                bdf.push_str(&format!("SPC1, 1, 123, {gid}\n"));
            }
        }
    }
    let mut eid = 1usize;
    for iy in 0..n {
        for ix in 0..n {
            let g1 = iy * (n + 1) + ix + 1;
            let g2 = g1 + 1;
            let g3 = g2 + (n + 1);
            let g4 = g1 + (n + 1);
            bdf.push_str(&format!("CQUAD4, {eid}, 1, {g1}, {g2}, {g3}, {g4}\n"));
            eid += 1;
        }
    }
    bdf.push_str("ENDDATA\n");

    let case = import_bdf_str(&bdf);
    for coupled in [false, true] {
        let mut session = ControlSession::new(case.clone()).unwrap();
        let cfg = Sol103Config {
            coupled_mass: Some(coupled),
            tol: 1e-10,
            ..Default::default()
        };
        let res = session.solve_sol103(None, Some(&cfg), None).unwrap();
        let sc = res.first_subcase().unwrap();
        let err = (sc.modes[0].frequency_hz - f11_exact).abs() / f11_exact;
        assert!(
            err < 2.5e-2,
            "SS plate f11 (coupled={coupled}): got {:.4} Hz, exact {:.4} Hz, rel_err={:.3e}",
            sc.modes[0].frequency_hz,
            f11_exact,
            err
        );
        assert!(sc.max_eigen_residual < 1e-10);
    }
}

#[test]
fn sol103_free_free_3d_solid_block_six_zero_rbms_and_elastic_mode() {
    // Free-free 3D solid bar 4x1x1 (4x1x1 Hex8, E=2.0e11, nu=0.3, rho=7800):
    // Must extract 6 rigid-body zero modes (f < 1e-3 Hz) + positive first elastic mode!
    let mut bdf = String::from(
        "SOL 103\nCEND\nMETHOD = 1\nBEGIN BULK\n\
         EIGRL, 1, -1.0, , 8\n\
         MAT1, 1, 2.0E11, , 0.3, 7800.0\n\
         PSOLID, 1, 1\n",
    );
    let nx = 4usize;
    let ny = 1usize;
    let nz = 1usize;
    let gid = |ix: usize, iy: usize, iz: usize| iz * (ny + 1) * (nx + 1) + iy * (nx + 1) + ix + 1;
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                bdf.push_str(&format!(
                    "GRID, {}, , {:.4}, {:.4}, {:.4}\n",
                    gid(ix, iy, iz),
                    ix as f64,
                    iy as f64,
                    iz as f64
                ));
            }
        }
    }
    let mut eid = 1usize;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let n1 = gid(ix, iy, iz);
                let n2 = gid(ix + 1, iy, iz);
                let n3 = gid(ix + 1, iy + 1, iz);
                let n4 = gid(ix, iy + 1, iz);
                let n5 = gid(ix, iy, iz + 1);
                let n6 = gid(ix + 1, iy, iz + 1);
                let n7 = gid(ix + 1, iy + 1, iz + 1);
                let n8 = gid(ix, iy + 1, iz + 1);
                bdf.push_str(&format!(
                    "CHEXA, {eid}, 1, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, +\n+, {n7}, {n8}\n"
                ));
                eid += 1;
            }
        }
    }
    bdf.push_str("ENDDATA\n");

    let case = import_bdf_str(&bdf);
    let mut session = ControlSession::new(case).unwrap();
    let res = session.solve_sol103(None, None, None).unwrap();
    let sc = res.first_subcase().unwrap();
    assert_eq!(sc.modes.len(), 8);
    for i in 0..6 {
        assert!(
            sc.modes[i].frequency_hz < 1e-2,
            "Expected RBM #{}: got {:.4e} Hz",
            i + 1,
            sc.modes[i].frequency_hz
        );
    }
    // Modes 7 & 8: first bending pair of free-free bar (strictly positive elastic frequency!)
    assert!(
        sc.modes[6].frequency_hz > 100.0 && sc.modes[7].frequency_hz > 100.0,
        "Expected positive elastic modes 7 & 8, got {:.2}, {:.2}",
        sc.modes[6].frequency_hz,
        sc.modes[7].frequency_hz
    );
    assert!(
        (sc.modes[6].frequency_hz - sc.modes[7].frequency_hz).abs() / sc.modes[6].frequency_hz
            < 1e-10
    );
    assert!(sc.max_eigen_residual < 1e-6);
}

#[test]
fn sol103_conm2_mass_spring_and_rbe2_rotated_cd_invariance() {
    // 1. Single DOF spring-mass with CONM2 + PARAM,WTMASS,0.5:
    //    k = 1000.0, m_raw = 5.0, wtmass = 0.5 => m_phys = 2.5, f = sqrt(1000/2.5)/(2 pi).
    let bdf_sm = "\
SOL 103
CEND
SPC = 1
METHOD = 1
BEGIN BULK
PARAM, WTMASS, 0.5
EIGRL, 1, , , 1
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
SPC1, 1, 123456, 1
CELAS2, 10, 1000.0, 1, 1, 2, 1
CONM2, 20, 2, 0, 5.0
ENDDATA
";
    let case_sm = import_bdf_str(bdf_sm);
    let mut sess_sm = ControlSession::new(case_sm).unwrap();
    let res_sm = sess_sm.solve_sol103(None, None, None).unwrap();
    let f_got = res_sm.first_subcase().unwrap().modes[0].frequency_hz;
    let f_exact = (1000.0_f64 / 2.5).sqrt() / (2.0 * PI);
    assert!(
        (f_got - f_exact).abs() / f_exact < 1e-12,
        "CONM2 spring-mass: got {f_got:.10}, exact {f_exact:.10}"
    );

    // 2. RBE2 + rotated CD != 0 modal frame invariance:
    //    Cantilever beam with tip RBE2 carrying a CONM2; compare basic CD=0 vs rotated CORD2R CD=7!
    let make_rbe2_bdf = |cd: i32| -> String {
        format!(
            "\
SOL 103
CEND
SPC = 1
METHOD = 1
BEGIN BULK
EIGRL, 1, , , 4
CORD2R, 7, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, +C7
+C7, 0.7071067811865476, 0.7071067811865476, 0.0
MAT1, 1, 2.0E11, , 0.3, 7800.0
PBAR, 1, 1, 1.0E-3, 1.0E-6, 2.0E-6, 1.5E-6
GRID, 1, 0, 0.0, 0.0, 0.0, {cd}
GRID, 2, 0, 0.5, 0.0, 0.0, {cd}
GRID, 3, 0, 1.0, 0.0, 0.0, {cd}
GRID, 4, 0, 1.0, 0.2, 0.0, {cd}
SPC1, 1, 123456, 1
CBAR, 1, 1, 1, 2, 0.0, 1.0, 0.0
CBAR, 2, 1, 2, 3, 0.0, 1.0, 0.0
RBE2, 100, 3, 123456, 4
CONM2, 200, 4, 0, 2.0, 0.0, 0.0, 0.0, , +M
+M, 0.05, 0.0, 0.06, 0.0, 0.0, 0.07
ENDDATA
"
        )
    };
    let mut s0 = ControlSession::new(import_bdf_str(&make_rbe2_bdf(0))).unwrap();
    let mut s7 = ControlSession::new(import_bdf_str(&make_rbe2_bdf(7))).unwrap();
    let f0 = s0
        .solve_sol103(None, None, None)
        .unwrap()
        .first_subcase()
        .unwrap()
        .frequencies_hz();
    let f7 = s7
        .solve_sol103(None, None, None)
        .unwrap()
        .first_subcase()
        .unwrap()
        .frequencies_hz();
    assert_eq!(f0.len(), 4);
    assert_eq!(f7.len(), 4);
    for k in 0..4 {
        let rel = (f0[k] - f7[k]).abs() / f0[k].max(1e-12);
        assert!(
            rel < 1e-10,
            "RBE2+CD modal invariance mode {}: CD=0 {:.8} Hz vs CD=7 {:.8} Hz (rel={:.3e})",
            k + 1,
            f0[k],
            f7[k],
            rel
        );
    }
}

// ============================================================================
// 2. SOL 105 Analytical Buckling Verification Benchmarks
// ============================================================================

#[test]
fn sol105_analytical_euler_fixed_free_and_pinned_pinned_columns() {
    let l = 4.0_f64;
    let e_mod = 2.0e11_f64;
    let area = 1.0e-3_f64;
    let i1 = 1.0e-6_f64; // weaker axis (Plane 1, Y bending)
    let i2 = 4.0e-6_f64; // stronger axis (Plane 2, Z bending)
    let p_ref = 1000.0_f64;
    let n_elem = 10usize;
    let dx = l / (n_elem as f64);

    // 1. Fixed-free column: P_cr = pi^2 E I1 / (4 L^2)
    let mut bdf_ff = format!(
        "SOL 105\nCEND\nSPC = 1\nSUBCASE 1\n  LOAD = 1\nSUBCASE 2\n  STATSUB = 1\n  METHOD = 1\nBEGIN BULK\n\
         EIGB, 1, INV, 0.0, , , 2\n\
         MAT1, 1, {e_mod:.6E}, , 0.3\n\
         PBAR, 1, 1, {area:.6E}, {i1:.6E}, {i2:.6E}, 2.0E-6\n\
         SPC1, 1, 123456, 1\n\
         FORCE, 1, {}, 0, 1.0, -{p_ref:.4}, 0.0, 0.0\n",
        n_elem + 1
    );
    for i in 0..=n_elem {
        let gid = i + 1;
        bdf_ff.push_str(&format!("GRID, {gid}, , {:.6}, 0.0, 0.0\n", (i as f64) * dx));
        if i > 0 {
            bdf_ff.push_str(&format!("CBAR, {i}, 1, {i}, {gid}, 0.0, 1.0, 0.0\n"));
        }
    }
    bdf_ff.push_str("ENDDATA\n");

    let p_cr_ff_exact = PI * PI * e_mod * i1 / (4.0 * l * l);
    let mut sess_ff = ControlSession::new(import_bdf_str(&bdf_ff)).unwrap();
    let res_ff = sess_ff.solve_sol105(None, None, None).unwrap();
    let sc_ff = res_ff.first_subcase().unwrap();
    let p_cr_ff_got = sc_ff.modes[0].eigenvalue * p_ref;
    let err_ff = (p_cr_ff_got - p_cr_ff_exact).abs() / p_cr_ff_exact;
    assert!(
        err_ff < 1e-4,
        "Fixed-free column P_cr: got {p_cr_ff_got:.4}, exact {p_cr_ff_exact:.4}, err={err_ff:.3e}"
    );
    assert!(sc_ff.max_eigen_residual < 1e-9);

    // 2. Pinned-pinned column: P_cr = pi^2 E I1 / L^2
    let mut bdf_pp = format!(
        "SOL 105\nCEND\nSPC = 1\nSUBCASE 1\n  LOAD = 1\nSUBCASE 2\n  STATSUB = 1\n  METHOD = 1\nBEGIN BULK\n\
         EIGRL, 1, , , 2\n\
         MAT1, 1, {e_mod:.6E}, , 0.3\n\
         PBAR, 1, 1, {area:.6E}, {i1:.6E}, {i2:.6E}, 2.0E-6\n\
         SPC1, 1, 1234, 1\n\
         SPC1, 1, 23, {}\n\
         FORCE, 1, {}, 0, 1.0, -{p_ref:.4}, 0.0, 0.0\n",
        n_elem + 1,
        n_elem + 1
    );
    for i in 0..=n_elem {
        let gid = i + 1;
        bdf_pp.push_str(&format!("GRID, {gid}, , {:.6}, 0.0, 0.0\n", (i as f64) * dx));
        if i > 0 {
            bdf_pp.push_str(&format!("CBAR, {i}, 1, {i}, {gid}, 0.0, 1.0, 0.0\n"));
        }
    }
    bdf_pp.push_str("ENDDATA\n");

    let p_cr_pp_exact = PI * PI * e_mod * i1 / (l * l);
    let mut sess_pp = ControlSession::new(import_bdf_str(&bdf_pp)).unwrap();
    let res_pp = sess_pp.solve_sol105(None, None, None).unwrap();
    let sc_pp = res_pp.first_subcase().unwrap();
    let p_cr_pp_got = sc_pp.modes[0].eigenvalue * p_ref;
    let err_pp = (p_cr_pp_got - p_cr_pp_exact).abs() / p_cr_pp_exact;
    assert!(
        err_pp < 2e-4,
        "Pinned-pinned column P_cr: got {p_cr_pp_got:.4}, exact {p_cr_pp_exact:.4}, err={err_pp:.3e}"
    );
    assert!(sc_pp.max_eigen_residual < 1e-9);
}

#[test]
fn sol105_analytical_uniaxial_simply_supported_square_plate_buckling() {
    // Simply-supported square plate L=1.0, t=0.01, E=2.0e11, nu=0.3 under uniform uniaxial
    // edge compression N_x = 1.0 (8x8 Quad4).
    // Exact Timoshenko: N_{x,cr} = 4 * pi^2 * D / L^2.
    let l = 1.0_f64;
    let t = 0.01_f64;
    let e_mod = 2.0e11_f64;
    let nu = 0.3_f64;
    let d_flex = e_mod * t.powi(3) / (12.0 * (1.0 - nu * nu));
    let n_cr_exact = 4.0 * PI * PI * d_flex / (l * l);

    let n = 8usize;
    let h = l / (n as f64);
    let mut bdf = format!(
        "SOL 105\nCEND\nSPC = 1\nSUBCASE 1\n  LOAD = 1\nSUBCASE 2\n  STATSUB = 1\n  METHOD = 1\nBEGIN BULK\n\
         EIGRL, 1, , , 2\n\
         MAT1, 1, {e_mod:.6E}, , {nu}\n\
         PSHELL, 1, 1, {t}, 1, , 1\n"
    );
    for iy in 0..=n {
        for ix in 0..=n {
            let gid = iy * (n + 1) + ix + 1;
            bdf.push_str(&format!(
                "GRID, {gid}, , {:.6}, {:.6}, 0.0\n",
                (ix as f64) * h,
                (iy as f64) * h
            ));
            // Simply-supported out-of-plane (w=0) on all 4 edges; u=0 on x=0; v=0 at (0,0)
            // so Poisson lateral expansion in Y is completely free (exact uniaxial stress σ_xx = -1/t, σ_yy = 0!).
            if ix == 0 && iy == 0 {
                bdf.push_str(&format!("SPC1, 1, 123, {gid}\n"));
            } else if ix == 0 {
                bdf.push_str(&format!("SPC1, 1, 13, {gid}\n"));
            } else if ix == n || iy == 0 || iy == n {
                bdf.push_str(&format!("SPC1, 1, 3, {gid}\n"));
            }
            // Uniform compressive edge load N_x = 1.0 N/m along x = L
            if ix == n {
                let w = if iy == 0 || iy == n { 0.5 * h } else { h };
                bdf.push_str(&format!("FORCE, 1, {gid}, 0, 1.0, -{w:.8}, 0.0, 0.0\n"));
            }
        }
    }
    let mut eid = 1usize;
    for iy in 0..n {
        for ix in 0..n {
            let g1 = iy * (n + 1) + ix + 1;
            let g2 = g1 + 1;
            let g3 = g2 + (n + 1);
            let g4 = g1 + (n + 1);
            bdf.push_str(&format!("CQUAD4, {eid}, 1, {g1}, {g2}, {g3}, {g4}\n"));
            eid += 1;
        }
    }
    bdf.push_str("ENDDATA\n");

    let mut session = ControlSession::new(import_bdf_str(&bdf)).unwrap();
    let res = session.solve_sol105(None, None, None).unwrap();
    let sc = res.first_subcase().unwrap();
    let n_cr_got = sc.modes[0].eigenvalue;
    let err = (n_cr_got - n_cr_exact).abs() / n_cr_exact;
    assert!(
        err < 3.0e-2,
        "SS square plate N_x,cr: got {n_cr_got:.4}, exact {n_cr_exact:.4}, rel_err={err:.3e}"
    );
    assert!(sc.max_eigen_residual < 1e-6);
}

#[test]
fn sol105_analytical_3d_solid_column_buckling() {
    // 3D Hex8 fixed-free slender solid column: L=10.0, b=0.5, h=0.5 (10x1x1 Hex8, E=2.0e11, nu=0.0).
    // Using nu=0 eliminates 3D clamping Poisson stiffening at the base so exact Euler P_cr = pi^2 E I / (4 L^2).
    let l = 10.0_f64;
    let b = 0.5_f64;
    let e_mod = 2.0e11_f64;
    let i_val = b.powi(4) / 12.0;
    let p_cr_exact = PI * PI * e_mod * i_val / (4.0 * l * l);
    let p_ref = 1000.0_f64;

    let nx = 10usize;
    let dx = l / (nx as f64);
    let mut bdf = format!(
        "SOL 105\nCEND\nSPC = 1\nSUBCASE 1\n  LOAD = 1\nSUBCASE 2\n  STATSUB = 1\n  METHOD = 1\nBEGIN BULK\n\
         EIGRL, 1, , , 2\n\
         MAT1, 1, {e_mod:.6E}, , 0.0\n\
         PSOLID, 1, 1\n"
    );
    let gid = |ix: usize, iy: usize, iz: usize| iz * 2 * (nx + 1) + iy * (nx + 1) + ix + 1;
    for iz in 0..=1 {
        for iy in 0..=1 {
            for ix in 0..=nx {
                let g = gid(ix, iy, iz);
                bdf.push_str(&format!(
                    "GRID, {g}, , {:.6}, {:.6}, {:.6}\n",
                    (ix as f64) * dx,
                    (iy as f64) * b,
                    (iz as f64) * b
                ));
                if ix == 0 {
                    bdf.push_str(&format!("SPC1, 1, 123, {g}\n"));
                }
                if ix == nx {
                    bdf.push_str(&format!(
                        "FORCE, 1, {g}, 0, 1.0, -{:.6}, 0.0, 0.0\n",
                        0.25 * p_ref
                    ));
                }
            }
        }
    }
    let mut eid = 1usize;
    for ix in 0..nx {
        let n1 = gid(ix, 0, 0);
        let n2 = gid(ix + 1, 0, 0);
        let n3 = gid(ix + 1, 1, 0);
        let n4 = gid(ix, 1, 0);
        let n5 = gid(ix, 0, 1);
        let n6 = gid(ix + 1, 0, 1);
        let n7 = gid(ix + 1, 1, 1);
        let n8 = gid(ix, 1, 1);
        bdf.push_str(&format!(
            "CHEXA, {eid}, 1, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, +\n+, {n7}, {n8}\n"
        ));
        eid += 1;
    }
    bdf.push_str("ENDDATA\n");

    let mut session = ControlSession::new(import_bdf_str(&bdf)).unwrap();
    let res = session.solve_sol105(None, None, None).unwrap();
    let sc = res.first_subcase().unwrap();
    let p_cr_got = sc.modes[0].eigenvalue * p_ref;
    let err = (p_cr_got - p_cr_exact).abs() / p_cr_exact;
    // Standard trilinear Hex8 has mild shear stiffening on a 10x1x1 coarse bending mesh (~3-6%),
    // confirming exact sign, magnitude, and repeated symmetric pair (Y & Z)!
    assert!(
        err < 8.0e-2,
        "3D solid Hex8 column P_cr: got {p_cr_got:.4}, exact {p_cr_exact:.4}, rel_err={err:.3e}"
    );
    assert!(
        (sc.modes[0].eigenvalue - sc.modes[1].eigenvalue).abs() / sc.modes[0].eigenvalue < 1e-9
    );
    assert!(sc.max_eigen_residual < 1e-6);
}

#[test]
fn sol103_and_sol105_case_ir_direct_builder_works() {
    // Directly exercise CaseIR protocol fields (`sol_type`, `eigen_methods`, `coupled_mass`,
    // `method_id`, `statsub_id`) and serde round-trip safety.
    let mut case = CaseIR {
        name: "direct_protocol_test".to_string(),
        mesh: std::sync::Arc::new(MeshIR {
            coords: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            blocks: vec![ElementBlock {
                cell_type: CellType::Line2,
                property_id: PropertyId(1),
                elem_ids: vec![ElemId(0)],
                connectivity: vec![NodeId(0), NodeId(1)],
                solid3d_formulation: fem_ir::Solid3DFormulation::default(),
                quad4_formulation: fem_ir::Quad4Formulation::default(),
                quad8_formulation: fem_ir::Quad8Formulation::default(),
                shell_mat_orient: Vec::new(),
                material_frame_id: None,
                line2_aux: vec![Line2ElementAux::default()],
                kernel_id: None,
                kernel_params: BTreeMap::new(),
            }],
            groups: Vec::new(),
            frames: BTreeMap::new(),
            node_frames: BTreeMap::new(),
            external_ids: ExternalIdMap::default(),
            units_tag: Some("SI".to_string()),
        }),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "steel".to_string(),
                model_plugin_id: "mat.elastic".to_string(),
                params: BTreeMap::from([
                    ("E".to_string(), 2.0e11),
                    ("nu".to_string(), 0.3),
                    ("rho".to_string(), 7800.0),
                ]),
                aliases: Vec::new(),
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "beam".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::beam(1.0e-3, 1.0e-6, 1.0e-6, 2.0e-6, 0.0, None, None, 0.0),
                aliases: Vec::new(),
            },
        )]),
        load_sets: BTreeMap::from([(
            1,
            LoadSet {
                id: 1,
                name: "comp".to_string(),
                nodal_loads: vec![NodalLoad {
                    node: NodeId(1),
                    dof: DofKind::Tx,
                    value: -1000.0,
                }],
                ..Default::default()
            },
        )]),
        constraint_sets: BTreeMap::from([(1, {
            let mut cs = ConstraintSet::new(1, "fixed");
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
                cs.add_spc(ConstraintId((k + 1) as u32), NodeId(0), dk, 0.0);
            }
            cs
        })]),
        analysis: AnalysisSequence::IndependentCases(vec![
            IndependentLoadCase {
                id: 1,
                name: "PRELOAD".to_string(),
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
            },
            IndependentLoadCase {
                id: 2,
                name: "BUCKLE".to_string(),
                load_set_id: None,
                constraint_set_id: Some(1),
                temp_load_set_id: None,
                temp_init_set_id: None,
                method_id: Some(10),
                statsub_id: Some(1),
                frequency_set_id: None,
                dload_set_id: None,
                sdamping_set_id: None,
                loadset_id: None,
                tstep_set_id: None,
                nlparm_set_id: None,
            },
        ]),
        metadata: BTreeMap::new(),
        auto_spc: None,
        auto_spc_eps: None,
        springs: vec![ScalarSpringElement {
            id: ElemId(1),
            node1: NodeId(1),
            dof1: DofKind::Ty,
            node2: None,
            stiffness: 0.0,
            stress_coeff: 0.0,
            damping: 0.0,
        }],
        bushings: Vec::new(),
        point_masses: vec![PointMassElement {
            id: ElemId(2),
            node: NodeId(1),
            mass: 0.5,
            offset_global: [0.0; 3],
            inertia_cg_global: [[0.0; 3]; 3],
        }],
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        thermal_load_sets: BTreeMap::new(),
        sol_type: SolutionType::LinearBuckling105,
        eigen_methods: BTreeMap::from([(
            10,
            EigenMethodSpec {
                id: 10,
                v1: None,
                v2: None,
                nd: Some(2),
                norm: EigenNormSpec::Max,
                is_buckling: true,
            },
        )]),
        coupled_mass: true,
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
    };

    // Serde JSON round-trip preserves all new Wave 7 protocol fields.
    let json = serde_json::to_string(&case).unwrap();
    let roundtrip: CaseIR = serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip.sol_type, SolutionType::LinearBuckling105);
    assert!(roundtrip.coupled_mass);
    assert_eq!(roundtrip.eigen_methods[&10].nd, Some(2));
    roundtrip.validate().unwrap();

    // Solve both SOL 105 and SOL 103 cleanly on this model.
    let mut sess = ControlSession::new(case.clone()).unwrap();
    let res105 = sess
        .solve_sol105(None, Some(&Sol105Config::default()), None)
        .unwrap();
    assert_eq!(res105.first_subcase().unwrap().modes.len(), 2);

    case.sol_type = SolutionType::NormalModes103;
    let mut sess103 = ControlSession::new(case).unwrap();
    let res103 = sess103.solve_sol103(Some(&[2]), None, None).unwrap();
    assert_eq!(res103.first_subcase().unwrap().modes.len(), 2);
}

// ============================================================================
// 3. Real MYSTRAN Corpus Golden `.F06` Verification
// ============================================================================

#[test]
fn mystran_validation_golden_f06_sol103_and_sol105_accuracy() {
    let val_root = Path::new(
        "/home/lurker/rustulation/docs/ignore/open_bdf_corpus/repos/MYSTRAN_Validation",
    );
    if !val_root.is_dir() {
        eprintln!("Skipping MYSTRAN golden F06 test: corpus path not present");
        return;
    }

    // --- SOL 103 #1: 103_bar_micron.bdf (unit-independent micron mass ~5e-18 kg) ---
    {
        let deck = val_root.join("decks/103_bar_micron.bdf");
        let (case, rep) =
            import_deck_path(&deck, Some(DeckFormat::NastranBdf), &ImportOptions::default())
                .unwrap();
        assert!(rep.can_solve());
        let mut sess = ControlSession::new(case).unwrap();
        let res = sess.solve_sol103(None, None, None).unwrap();
        let freqs = res.first_subcase().unwrap().frequencies_hz();
        let expected = [1.37353e8_f64, 2.74706e8_f64, 8.51199e8_f64];
        for (k, (&got, &exp)) in freqs.iter().zip(expected.iter()).enumerate() {
            let rel = (got - exp).abs() / exp;
            assert!(
                rel < 1e-4,
                "103_bar_micron mode {}: got {:.6e} Hz, expected {:.6e} Hz (rel={:.3e})",
                k + 1,
                got,
                exp,
                rel
            );
        }
    }

    // --- SOL 103 #2: conm2_cidm1_eigen.bdf (exact 6-DOF CONM2 CID=-1 + rotated CD=7) ---
    {
        let deck = val_root.join("decks/conm2_cidm1_eigen.bdf");
        let (case, rep) =
            import_deck_path(&deck, Some(DeckFormat::NastranBdf), &ImportOptions::default())
                .unwrap();
        assert!(rep.can_solve());
        let mut sess = ControlSession::new(case).unwrap();
        let res = sess.solve_sol103(None, None, None).unwrap();
        let eigs = res.first_subcase().unwrap().eigenvalues();
        let expected = [
            4.463394e1_f64,
            4.705321e1_f64,
            2.038538e2_f64,
            6.541206e2_f64,
            1.850340e3_f64,
            4.605079e3_f64,
        ];
        for (k, (&got, &exp)) in eigs.iter().zip(expected.iter()).enumerate() {
            let rel = (got - exp).abs() / exp;
            assert!(
                rel < 1e-5,
                "conm2_cidm1_eigen mode {}: got {:.6e}, expected {:.6e} (rel={:.3e})",
                k + 1,
                got,
                exp,
                rel
            );
        }
    }

    // --- SOL 103 #3: V30 node-surface coupling RBE3 13.bdf vs MYSTRAN F06 ---
    {
        let deck = val_root.join("decks/vic/9/V30 node-surface coupling RBE3 13.bdf");
        let f06 = val_root.join("reference_mystran/vic/9/V30 node-surface coupling RBE3 13.F06");
        let (_, golden_freqs) = parse_mystran_f06_eigenvalues(&f06);
        assert!(golden_freqs.len() >= 2);
        let (case, rep) =
            import_deck_path(&deck, Some(DeckFormat::NastranBdf), &ImportOptions::default())
                .unwrap();
        assert!(rep.can_solve());
        let mut sess = ControlSession::new(case).unwrap();
        let res = sess.solve_sol103(None, None, None).unwrap();
        let freqs = res.first_subcase().unwrap().frequencies_hz();
        for k in 0..2 {
            let rel = (freqs[k] - golden_freqs[k]).abs() / golden_freqs[k];
            assert!(
                rel < 2e-3,
                "RBE3 modal mode {}: got {:.5} Hz, MYSTRAN F06 {:.5} Hz (rel={:.3e})",
                k + 1,
                freqs[k],
                golden_freqs[k],
                rel
            );
        }
    }

    // --- SOL 103 #4: NAS V30 hex20 pinned support.bdf vs MYSTRAN F06 ---
    {
        let deck = val_root.join("decks/vic/12/NAS V30 hex20 pinned support.bdf");
        let f06 = val_root.join("reference_mystran/vic/12/NAS V30 hex20 pinned support.F06");
        let (_, golden_freqs) = parse_mystran_f06_eigenvalues(&f06);
        assert!(golden_freqs.len() >= 2);
        let (case, rep) =
            import_deck_path(&deck, Some(DeckFormat::NastranBdf), &ImportOptions::default())
                .unwrap();
        assert!(rep.can_solve());
        let mut sess = ControlSession::new(case).unwrap();
        let res = sess.solve_sol103(None, None, None).unwrap();
        let freqs = res.first_subcase().unwrap().frequencies_hz();
        for k in 0..2 {
            let rel = (freqs[k] - golden_freqs[k]).abs() / golden_freqs[k];
            assert!(
                rel < 1.5e-2,
                "Hex20 modal mode {}: got {:.4} Hz, MYSTRAN F06 {:.4} Hz (rel={:.3e})",
                k + 1,
                freqs[k],
                golden_freqs[k],
                rel
            );
        }
    }

    // --- SOL 105 #1: NAS B30 beam thermal stress.bdf vs MYSTRAN F06 ---
    {
        let deck = val_root.join("decks/vic/2/NAS B30 beam thermal stress.bdf");
        let f06 = val_root.join("reference_mystran/vic/2/NAS B30 beam thermal stress.F06");
        let (golden_lams, _) = parse_mystran_f06_eigenvalues(&f06);
        assert!(golden_lams.len() >= 2);
        let (case, rep) =
            import_deck_path(&deck, Some(DeckFormat::NastranBdf), &ImportOptions::default())
                .unwrap();
        assert!(rep.can_solve());
        let mut sess = ControlSession::new(case).unwrap();
        let res = sess.solve_sol105(None, None, None).unwrap();
        let lams = res.first_subcase().unwrap().buckling_factors();
        for k in 0..2 {
            let rel = (lams[k] - golden_lams[k]).abs() / golden_lams[k].abs();
            assert!(
                rel < 1e-4,
                "Beam thermal buckling mode {}: got {:.6e}, MYSTRAN F06 {:.6e} (rel={:.3e})",
                k + 1,
                lams[k],
                golden_lams[k],
                rel
            );
        }
    }

    // --- SOL 105 #2: NAS B30 quad4 column.bdf vs MYSTRAN F06 ---
    {
        let deck = val_root.join("decks/vic/2/NAS B30 quad4 column.bdf");
        let f06 = val_root.join("reference_mystran/vic/2/NAS B30 quad4 column.F06");
        let (golden_lams, _) = parse_mystran_f06_eigenvalues(&f06);
        assert!(golden_lams.len() >= 2);
        let (case, rep) =
            import_deck_path(&deck, Some(DeckFormat::NastranBdf), &ImportOptions::default())
                .unwrap();
        assert!(rep.can_solve());
        let mut sess = ControlSession::new(case).unwrap();
        let res = sess.solve_sol105(None, None, None).unwrap();
        let lams = res.first_subcase().unwrap().buckling_factors();
        let rel1 = (lams[0] - golden_lams[0]).abs() / golden_lams[0].abs();
        let rel2 = (lams[1] - golden_lams[1]).abs() / golden_lams[1].abs();
        assert!(
            rel1 < 2e-2 && rel2 < 3.5e-2,
            "Quad4 column buckling: got ({:.4}, {:.4}), MYSTRAN F06 ({:.4}, {:.4})",
            lams[0],
            lams[1],
            golden_lams[0],
            golden_lams[1]
        );
    }

    // --- SOL 105 #3: B30 pinned support hex20.bdf vs MYSTRAN F06 ---
    {
        let deck = val_root.join("decks/vic/12/B30 pinned support hex20.bdf");
        let f06 = val_root.join("reference_mystran/vic/12/B30 pinned support hex20.F06");
        let (golden_lams, _) = parse_mystran_f06_eigenvalues(&f06);
        assert!(golden_lams.len() >= 4);
        let (case, rep) =
            import_deck_path(&deck, Some(DeckFormat::NastranBdf), &ImportOptions::default())
                .unwrap();
        assert!(rep.can_solve());
        let mut sess = ControlSession::new(case).unwrap();
        let res = sess.solve_sol105(None, None, None).unwrap();
        let lams = res.first_subcase().unwrap().buckling_factors();
        for k in 0..4 {
            let rel = (lams[k] - golden_lams[k]).abs() / golden_lams[k].abs();
            assert!(
                rel < 1.5e-2,
                "Hex20 buckling mode {}: got {:.6e}, MYSTRAN F06 {:.6e} (rel={:.3e})",
                k + 1,
                lams[k],
                golden_lams[k],
                rel
            );
        }
    }

    // --- SOL 105 #4: 105_two_statsubs.bdf (multiple STATSUB pairs) & 105_pinflag_vs_duplicate_node_hinge.bdf ---
    {
        let deck2 = val_root.join("decks/105_two_statsubs.bdf");
        let (case2, rep2) =
            import_deck_path(&deck2, Some(DeckFormat::NastranBdf), &ImportOptions::default())
                .unwrap();
        assert!(rep2.can_solve());
        let mut sess2 = ControlSession::new(case2).unwrap();
        let res2 = sess2.solve_sol105(None, None, None).unwrap();
        assert_eq!(res2.subcases.len(), 2);
        let l3 = res2.subcases[&3].modes[0].eigenvalue;
        let l4 = res2.subcases[&4].modes[0].eigenvalue;
        assert!(
            ((l3 / l4) - 3.0).abs() < 1e-10,
            "105_two_statsubs ratio l3/l4 = {:.12}, expected 3.0",
            l3 / l4
        );

        let deck_pin = val_root.join("decks/105_pinflag_vs_duplicate_node_hinge.bdf");
        let (case_pin, rep_pin) =
            import_deck_path(&deck_pin, Some(DeckFormat::NastranBdf), &ImportOptions::default())
                .unwrap();
        assert!(rep_pin.can_solve());
        let mut sess_pin = ControlSession::new(case_pin).unwrap();
        let res_pin = sess_pin.solve_sol105(None, None, None).unwrap();
        let lams = res_pin.first_subcase().unwrap().buckling_factors();
        assert!(
            (lams[0] - lams[1]).abs() / lams[0].abs() < 1e-7,
            "Pinflag vs duplicate-node hinge mismatch: {:.8} vs {:.8}",
            lams[0],
            lams[1]
        );
    }
}
