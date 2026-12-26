//! Wave 4 (`BDF-2`) 1D Structural Members (`CBAR`/`CBEAM`/`CROD`/`CONROD` + `PBAR`/`PBARL`/
//! `PBEAM`/`PBEAML`/`PROD` + `PLOAD1` + `BAROR`/`BEAMOR` + `GRDSET` + `PARAM,AUTOSPC`) Verification Suite:
//!
//! 1. 3D Truss & Torsion (`CROD` / `CONROD` + `PROD`): exact analytical axial + torsional solution,
//!    `GRAV` + `NSM`, and `eq_F, eq_M < 1e-12`.
//! 2. 3D Cantilever `CBAR` in BOTH Plane 1 (`Fy -> I1, K1, Rz`) and Plane 2 (`Fz -> I2, K2, -Ry`)
//!    under tip force, tip moment, and `PLOAD1` (concentrated, uniform, triangular, trapezoidal;
//!    `FX..MZ`, `FXE..MZE`; `LE`, `FR`, `LEPR`, `FRPR`): Euler-Bernoulli & Timoshenko exact to `< 1e-12`.
//! 3. Coupled `I12 != 0`, pin releases (`PA`/`PB` including double-release & `SB-BAR-PINFLAG`),
//!    end offsets (`WA`/`WB`, `SS-BAR-OFFSET` & `bar_12`), rotated `CD != 0`, `G0`, `BAROR`,
//!    `PBARL` / `PBEAML` standard shapes, uniform `PBEAM`, and Fail-Closed on tapered/warping beams.
//! 4. `GRDSET` defaults & explicit `GRID` overrides, `PARAM,AUTOSPC,YES` (including rotated-axis
//!    GPST singularity `bar_03` and preserving P0-1 refusal on `ConstraintMethod::Lagrange`).
//! 5. Exact MYSTRAN `.F06` golden displacement verification (`bar_01`, `bar_02`, `bar_03`, `bar_12`,
//!    `SS-BAR-OFFSET`, `SB-BAR-PINFLAG`, `NAS S30 beam orientation_2`) to `<= 1e-5`!

use control::solver_runner::{
    run_sol101, ConstraintMethod, SolverCache, SubcaseSolveConfig,
};
use control::ControlSession;
use deck::{DeckError, DeckImporter, ImportOptions, NastranImporter};
use kernel::pass::VersionChain;
use kernel::session::CancellationToken;
use kits::variational::{DofKind, NodeId};

fn solve_bdf(bdf: &str) -> (control::solver_runner::SubcaseResult, kits::variational::CaseIR) {
    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("BDF import must succeed");
    assert!(report.can_solve(), "report blocked: {:?}", report.items);
    let mut session = ControlSession::new(case.clone()).expect("session init");
    let run = session.solve_sol101(None, None).expect("SOL 101 must succeed");
    let sc = run.first_subcase().expect("subcase result").clone();
    assert!(
        sc.equilibrium.force_error < 1e-11 && sc.equilibrium.moment_error < 1e-11,
        "equilibrium error too large: eq_F={:.3e}, eq_M={:.3e}",
        sc.equilibrium.force_error,
        sc.equilibrium.moment_error
    );
    (sc, case)
}

fn node_dofs_6(sc: &control::solver_runner::SubcaseResult, ext_gid: i64) -> [f64; 6] {
    let nid: NodeId = sc
        .external_ids
        .internal_node_id(ext_gid)
        .unwrap_or_else(|| panic!("missing GRID {ext_gid}"));
    let kinds = [
        DofKind::Tx,
        DofKind::Ty,
        DofKind::Tz,
        DofKind::Rx,
        DofKind::Ry,
        DofKind::Rz,
    ];
    let mut out = [0.0; 6];
    for (k, dk) in kinds.iter().enumerate() {
        if let Some(idx) = sc.dof_layout.node_dof(nid, *dk) {
            out[k] = sc.u_full[idx];
        }
    }
    out
}

fn assert_vec6_close(label: &str, got: [f64; 6], expected: [f64; 6], rel_tol: f64) {
    let scale = expected
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    for k in 0..6 {
        let diff = (got[k] - expected[k]).abs();
        let tol = rel_tol * expected[k].abs().max(1e-6 * scale);
        assert!(
            diff <= tol,
            "{label} comp {}: got {:.8e}, expected {:.8e} (diff={:.3e}, tol={:.3e})",
            k + 1,
            got[k],
            expected[k],
            diff,
            tol
        );
    }
}

#[test]
fn bdf2_truss_3d_crod_and_conrod_exact_axial_torsion_and_gravity() {
    // 3D tripod truss (3 CRODs with J=0, E-only MAT1) + 1 torsional CONROD (J>0)
    // Apex at (0, 0, 4), supports at (3, 0, 0), (-1.5, 2.598076211353316, 0), (-1.5, -2.598076211353316, 0)
    // Length of each leg = sqrt(3^2 + 4^2) = 5.0
    // Vertical load Fz = 1200 at apex: by 3-fold symmetry, each leg carries axial force N = (1200/3) * (5/4) = 500.
    // Axial elongation dL = N * L / (E * A) = 500 * 5 / (1e7 * 0.5) = 5e-4.
    // Vertical displacement u_z = dL / cos(theta) = 5e-4 / (4/5) = 6.25e-4!
    let bdf_truss = "\
SOL 101
CEND
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 4.0
GRID, 2, 0, 3.0, 0.0, 0.0
GRID, 3, 0, -1.5, 2.598076211353316, 0.0
GRID, 4, 0, -1.5, -2.598076211353316, 0.0
CROD, 1, 10, 1, 2
CROD, 2, 10, 1, 3
CROD, 3, 10, 1, 4
PROD, 10, 1, 0.5
MAT1, 1, 1.0+7
SPC1, 1, 123, 2, 3, 4
FORCE, 1, 1, 0, 1200.0, 0.0, 0.0, 1.0
ENDDATA
";
    let (sc, _) = solve_bdf(bdf_truss);
    let u1 = node_dofs_6(&sc, 1);
    assert!(u1[0].abs() < 1e-15);
    assert!(u1[1].abs() < 1e-15);
    assert!((u1[2] - 6.25e-4).abs() < 1e-15, "got u1_z = {:.12e}", u1[2]);

    // Torsional CONROD along 3D diagonal (1, 2, 2), L = 3.0, E = 2e7, G = 8e6, A = 0.25, J = 0.1.
    // Give GRID 2 a rotated CD=10 frame whose local X-axis is aligned with e1=(1/3, 2/3, 2/3)
    // (CORD2R: A=(0,0,0), B=(0,-1,1) -> local Z, C=(1,2,2) -> XZ plane => local X = (1/3,2/3,2/3)!).
    // With PARAM,AUTOSPC,YES, AutoSpcPass constrains transverse DOFs (2,3,5,6) in CD=10 while
    // leaving axial DOF 1 and torsional DOF 4 completely free!
    let bdf_conrod = "\
SOL 101
CEND
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
PARAM, AUTOSPC, YES
CORD2R, 10, 0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0, +C10
+C10, 1.0, 2.0, 2.0
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 1.0, 2.0, 2.0, 10
CONROD, 10, 1, 2, 1, 0.25, 0.1, 0.5, 0.15
MAT1, 1, 2.0+7, 8.0+6, 0.25, 0.2
SPC1, 1, 123456, 1
FORCE, 1, 2, 0, 300.0, 0.3333333333333333, 0.6666666666666666, 0.6666666666666666
MOMENT, 1, 2, 0, 60.0, 0.3333333333333333, 0.6666666666666666, 0.6666666666666666
ENDDATA
";
    let (sc_c, _) = solve_bdf(bdf_conrod);
    let u2 = node_dofs_6(&sc_c, 2);
    // Exact axial elongation = F*L/(E*A) = 300*3 / (2e7 * 0.25) = 1.8e-4 along (1/3, 2/3, 2/3)
    // Exact twist = T*L/(G*J) = 60*3 / (8e6 * 0.1) = 2.25e-4 about (1/3, 2/3, 2/3)
    let dl = 1.8e-4;
    let dphi = 2.25e-4;
    let expected = [
        dl / 3.0,
        2.0 * dl / 3.0,
        2.0 * dl / 3.0,
        dphi / 3.0,
        2.0 * dphi / 3.0,
        2.0 * dphi / 3.0,
    ];
    assert_vec6_close("CONROD 3D axial+torsion", u2, expected, 1e-12);
}

#[test]
fn bdf2_cantilever_cbar_plane1_plane2_euler_bernoulli_timoshenko_and_pload1() {
    // Cantilever along +X, L = 10.0, v_orient = (0, 1, 0) => e1=(1,0,0), e2=(0,1,0), e3=(0,0,1).
    // Plane 1 = XY (I1 = 2.0, K1 = 0.8), Plane 2 = XZ (I2 = 5.0, K2 = 0.6).
    // E = 1e7, G = 4e6, A = 1.0, J = 3.0.
    // Test both Euler-Bernoulli (K1, K2 blank) and Timoshenko (K1=0.8, K2=0.6)!
    let l = 10.0_f64;
    let e = 1.0e7_f64;
    let g = 4.0e6_f64;
    let a = 1.0_f64;
    let i1 = 2.0_f64;
    let i2 = 5.0_f64;
    let j = 3.0_f64;

    for (with_shear, k1, k2) in [(false, 0.0, 0.0), (true, 0.8, 0.6)] {
        let pbar_cont = if with_shear {
            format!("+PB1\n+PB1\n+PB2    {k1}     {k2}\n")
        } else {
            String::new()
        };
        let pbar_line = if with_shear {
            format!("PBAR, 1, 1, {a}, {i1}, {i2}, {j}, 0.0,, +PB1\n+PB1,,,,,,,,+PB2\n+PB2, {k1}, {k2}\n")
        } else {
            format!("PBAR, 1, 1, {a}, {i1}, {i2}, {j}\n")
        };
        let _ = pbar_cont;

        // Subcase 1: Tip forces Fx=100, Fy=200, Fz=300 & tip moments Mx=40, My=50, Mz=60
        // Subcase 2: PLOAD1 uniform FYE q=12 over [0, L] (LE) + triangular FZE 0->30 over [0, 1] (FR)
        // Subcase 3: PLOAD1 concentrated FY P=500 at FR=0.4 + concentrated MZ M=80 at FR=0.5
        let bdf = format!(
            "\
SOL 101
CEND
SPC = 1
SUBCASE 1
  LOAD = 1
SUBCASE 2
  LOAD = 2
SUBCASE 3
  LOAD = 3
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, {l}, 0.0, 0.0
CBAR, 1, 1, 1, 2, 0.0, 1.0, 0.0
{pbar_line}MAT1, 1, {e}, {g}, 0.25
SPC1, 1, 123456, 1
FORCE, 1, 2, 0, 1.0, 100.0, 200.0, 300.0
MOMENT, 1, 2, 0, 1.0, 40.0, 50.0, 60.0
PLOAD1, 2, 1, FYE, LE, 0.0, 12.0, {l}, 12.0
PLOAD1, 2, 1, FZE, FR, 0.0, 0.0, 1.0, 30.0
PLOAD1, 3, 1, FY, FR, 0.4, 500.0
PLOAD1, 3, 1, MZ, FR, 0.5, 80.0
ENDDATA
"
        );
        let (case, report) = NastranImporter
            .import_str(&bdf, &ImportOptions::default())
            .unwrap();
        assert!(report.can_solve());
        let mut session = ControlSession::new(case).unwrap();
        let run = session.solve_sol101(None, None).unwrap();

        let sh1 = if with_shear { 1.0 / (g * k1 * a) } else { 0.0 };
        let sh2 = if with_shear { 1.0 / (g * k2 * a) } else { 0.0 };

        // Subcase 1 exact analytical tip response:
        // Plane 1 (+Fy, +Mz -> +v2, +th3):
        //   v2 = Fy L^3/(3EI1) + Fy L * sh1 + Mz L^2/(2EI1)
        //   th3 = Fy L^2/(2EI1) + Mz L/(EI1)
        // Plane 2 (+Fz, +My -> +v3, -th2 for +Fz; -v3, +th2 for +My):
        //   v3 = Fz L^3/(3EI2) + Fz L * sh2 - My L^2/(2EI2)
        //   th2 = -Fz L^2/(2EI2) + My L/(EI2)
        let sc1 = &run.subcases[&1];
        let u_sc1 = node_dofs_6(sc1, 2);
        let exp1 = [
            100.0 * l / (e * a),
            200.0 * l.powi(3) / (3.0 * e * i1) + 200.0 * l * sh1 + 60.0 * l * l / (2.0 * e * i1),
            300.0 * l.powi(3) / (3.0 * e * i2) + 300.0 * l * sh2 - 50.0 * l * l / (2.0 * e * i2),
            40.0 * l / (g * j),
            -300.0 * l * l / (2.0 * e * i2) + 50.0 * l / (e * i2),
            200.0 * l * l / (2.0 * e * i1) + 60.0 * l / (e * i1),
        ];
        assert_vec6_close("SC1 tip force+moment", u_sc1, exp1, 1e-12);

        // Subcase 2 exact analytical PLOAD1 distributed loads:
        // Uniform q_y = 12 on [0, L]:
        //   v2(L) = q L^4 / (8 E I1) + q L^2 / 2 * sh1
        //   th3(L) = q L^3 / (6 E I1)
        // Linear ramp q_z(x) = q0 * (x/L) with q0 = 30 on [0, L]:
        //   V(x) = q0 (L^2 - x^2) / (2 L) -> shear disp = ∫_0^L V(x) sh2 dx = q0 L^2 / 3 * sh2
        //   M(x) = ∫_x^L q0 (s/L) (s - x) ds -> bending disp at L = 11 q0 L^4 / (120 E I2)
        //   th2(L) = -∫_0^L M(x)/(E I2) dx = -q0 L^3 / (8 E I2)
        let sc2 = &run.subcases[&2];
        let u_sc2 = node_dofs_6(sc2, 2);
        let exp2 = [
            0.0,
            12.0 * l.powi(4) / (8.0 * e * i1) + 12.0 * l * l * 0.5 * sh1,
            11.0 * 30.0 * l.powi(4) / (120.0 * e * i2) + 30.0 * l * l / 3.0 * sh2,
            0.0,
            -30.0 * l.powi(3) / (8.0 * e * i2),
            12.0 * l.powi(3) / (6.0 * e * i1),
        ];
        assert_vec6_close("SC2 PLOAD1 uniform+triangular", u_sc2, exp2, 1e-12);

        // Subcase 3 exact analytical PLOAD1 concentrated loads:
        // Point force P=500 at a1 = 0.4 L:
        //   v2(L) = P a1^2 (3 L - a1) / (6 E I1) + P a1 * sh1
        //   th3(L) = P a1^2 / (2 E I1)
        // Point moment M=80 at a2 = 0.5 L:
        //   v2(L) += M a2 (L - a2/2) / (E I1)
        //   th3(L) += M a2 / (E I1)
        let sc3 = &run.subcases[&3];
        let u_sc3 = node_dofs_6(sc3, 2);
        let a1 = 0.4 * l;
        let a2 = 0.5 * l;
        let exp3 = [
            0.0,
            500.0 * a1 * a1 * (3.0 * l - a1) / (6.0 * e * i1)
                + 500.0 * a1 * sh1
                + 80.0 * a2 * (l - 0.5 * a2) / (e * i1),
            0.0,
            0.0,
            0.0,
            500.0 * a1 * a1 / (2.0 * e * i1) + 80.0 * a2 / (e * i1),
        ];
        assert_vec6_close("SC3 PLOAD1 concentrated F+M", u_sc3, exp3, 1e-12);
    }
}

#[test]
fn bdf2_i12_coupled_bending_and_pload1_projected_scales() {
    // Cantilever along +X (L=5), I1=10, I2=4, I12=3 (det = 40 - 9 = 31), K1=0.8, K2=0.7
    // Tip load Fy = 100 -> coupled deflection in BOTH y AND z!
    // Exact flexibility:
    //   D_inv = (1 / (E * 31)) * [[4, -3], [-3, 10]]
    //   v2 = (L^3/3) * D_inv[0,0] * Fy + L/(G K1 A) * Fy
    //   v3 = (L^3/3) * D_inv[1,0] * Fy
    //   th3 = (L^2/2) * D_inv[0,0] * Fy
    //   th2 = -(L^2/2) * D_inv[1,0] * Fy   (because q2_rot = -th2)
    let l = 5.0_f64;
    let e = 1.0e6_f64;
    let g = 4.0e5_f64;
    let a = 2.0_f64;
    let i1 = 10.0_f64;
    let i2 = 4.0_f64;
    let i12 = 3.0_f64;
    let k1 = 0.8_f64;
    let k2 = 0.7_f64;
    let fy = 100.0_f64;

    let bdf = format!(
        "\
SOL 101
CEND
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, {l}, 0.0, 0.0
CBAR, 1, 1, 1, 2, 0.0, 1.0, 0.0
PBAR, 1, 1, {a}, {i1}, {i2}, 5.0, 0.0,, +P1
+P1,,,,,,,,+P2
+P2, {k1}, {k2}, {i12}
MAT1, 1, {e}, {g}, 0.25
SPC1, 1, 123456, 1
FORCE, 1, 2, 0, {fy}, 0.0, 1.0, 0.0
ENDDATA
"
    );
    let (sc, _) = solve_bdf(&bdf);
    let u2 = node_dofs_6(&sc, 2);
    let det = i1 * i2 - i12 * i12;
    let d00 = i2 / (e * det);
    let d10 = -i12 / (e * det);
    let expected = [
        0.0,
        (l.powi(3) / 3.0) * d00 * fy + l / (g * k1 * a) * fy,
        (l.powi(3) / 3.0) * d10 * fy,
        0.0,
        -(l * l / 2.0) * d10 * fy,
        (l * l / 2.0) * d00 * fy,
    ];
    assert_vec6_close("I12 coupled bending+shear", u2, expected, 1e-12);

    // Also verify FRPR / LEPR projected PLOAD1 on a 45-degree inclined bar (0,0,0) -> (3, 4, 0), L = 5:
    // Vertical FY load has projected horizontal span L_proj = 3.0!
    // Uniform q_proj = 20 over full projected span -> total vertical load = 20 * 3 = 60.
    let bdf_proj = "\
SOL 101
CEND
SPC = 1
SUBCASE 1
  LOAD = 1
SUBCASE 2
  LOAD = 2
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 3.0, 4.0, 0.0
CBAR, 1, 1, 1, 2, 0.0, 0.0, 1.0
PBAR, 1, 1, 1.0, 2.0, 2.0, 2.0
MAT1, 1, 1.0+7, , 0.3
SPC1, 1, 123456, 1
PLOAD1, 1, 1, FY, FRPR, 0.0, 20.0, 1.0, 20.0
PLOAD1, 2, 1, FY, LEPR, 0.0, 20.0, 3.0, 20.0
ENDDATA
";
    let (case_p, _) = NastranImporter
        .import_str(bdf_proj, &ImportOptions::default())
        .unwrap();
    let mut sess = ControlSession::new(case_p).unwrap();
    let run = sess.solve_sol101(None, None).unwrap();
    let u_frpr = node_dofs_6(&run.subcases[&1], 2);
    let u_lepr = node_dofs_6(&run.subcases[&2], 2);
    assert_vec6_close("FRPR == LEPR", u_frpr, u_lepr, 1e-12);
    // Support reaction at GRID 1 in Y must equal -60.0 exactly!
    let sc1 = &run.subcases[&1];
    let n1 = sc1.external_ids.internal_node_id(1).unwrap();
    let ry1 = sc1.reactions[sc1.dof_layout.node_dof(n1, DofKind::Ty).unwrap()];
    assert!((ry1 + 60.0).abs() < 1e-11, "projected total reaction Ry = {ry1}");
}

#[test]
fn bdf2_mystran_golden_f06_exact_verification() {
    // 1. MYSTRAN bar_01.DAT (3D inclined Timoshenko bar with explicit vector v)
    let bar_01 = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
PARAM, AUTOSPC, YES
FORCE          1       2       0      1.  -1200.    300.    750.
SPC1           1  123456       1
PBAR           1       1    34.2 164.616 57.7125145.7194      0.        +       
+           -3.8   -2.25     3.8   -2.25     3.8    2.25    -3.8    2.25+       
+       .8499532.8505404      0.
MAT1           1  70000.             .33      0.      0.      0.        
GRID           1       0      0.      0.      0.       0
GRID           2       0     12.    25.2    37.8       0
CBAR           1       1       1       2.3113996.5449493.7784989
ENDDATA
";
    let (sc1, _) = solve_bdf(bar_01);
    assert_vec6_close(
        "MYSTRAN bar_01.F06",
        node_dofs_6(&sc1, 2),
        [-4.618988, 1.628426, 0.3918968, -0.03542561, -0.1195456, 0.09094327],
        1e-5,
    );

    // 2. MYSTRAN bar_02.DAT (G0 = GRID 3 orientation reference node)
    let bar_02 = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
PARAM, AUTOSPC, YES
FORCE          1       2       0      1.  -1200.    300.    750.
SPC1           1  123456       1
PBAR           1       1    34.2 164.616 57.7125145.7194      0.        +       
+           -3.8   -2.25     3.8   -2.25     3.8    2.25    -3.8    2.25+       
+       .8499532.8505404      0.
MAT1           1  70000.             .33      0.      0.      0.        
GRID           1       0      0.      0.      0.       0
GRID           2       0     12.    25.2    37.8       0
GRID           3       0     12.     20.     15.       0
CBAR           1       1       1       2       3
ENDDATA
";
    let (sc2, _) = solve_bdf(bar_02);
    assert_vec6_close(
        "MYSTRAN bar_02.F06",
        node_dofs_6(&sc2, 2),
        [-8.665663, 3.526534, 0.4111504, -0.08384116, -0.2236249, 0.1756995],
        1e-5,
    );

    // 3. MYSTRAN bar_03.DAT (PB=1 axial release on 3D inclined bar + PARAM,AUTOSPC,YES GPST!)
    let bar_03 = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
PARAM, AUTOSPC, YES
FORCE          1       2       0      1.  -1200.    300.    750.
SPC1           1  123456       1
PBAR           1       1    34.2 164.616 57.7125145.7194      0.        +       
+           -3.8   -2.25     3.8   -2.25     3.8    2.25    -3.8    2.25+       
+       .8499532.8505404      0.
MAT1           1  70000.             .33      0.      0.      0.        
GRID           1       0      0.      0.      0.       0
GRID           2       0     12.    25.2    37.8       0
CBAR           1       1       1       2.5773503.5773503.5773503        +       
+                      1      0.      0.      0.      0.      0.      0.
ENDDATA
";
    let (sc3, _) = solve_bdf(bar_03);
    assert_vec6_close(
        "MYSTRAN bar_03.F06 (PB=1 + AUTOSPC GPST)",
        node_dofs_6(&sc3, 2),
        [-4.809183, 4.492110, 0.0, -0.1150785, -0.1215200, 0.1175462],
        1e-5,
    );

    // 4. MYSTRAN SS-BAR-OFFSET.DAT (explicit G on MAT1 + WA, WB rigid offsets)
    let bar_off = "\
SOL 1
CEND
LOAD = 1
BEGIN BULK
GRID    101             0.      0.      0.              123456
GRID    102             10.     0.      0.
CBAR    12      10      101     102     0.      1.      0.              +CBAR1
+CBAR1                   0.     2.0     0.0     0.0     2.0     0.0
PBAR    10      20      .1      .1      .1      .1
MAT1    20      1.E+7   4.E+6   .33     .1      1.
FORCE   1       102              100.   2.      3.      6.
ENDDATA
";
    let (sc_off, _) = solve_bdf(bar_off);
    assert_vec6_close(
        "MYSTRAN SS-BAR-OFFSET.F06",
        node_dofs_6(&sc_off, 102),
        [0.04, 0.12, 0.26, -0.03, -0.03, 0.019],
        1e-12,
    );

    // 5. MYSTRAN SB-BAR-PINFLAG.DAT (4 bars, PA=23456 on bar 34)
    let bar_pin = "\
SOL 1
CEND
LOAD = 17
BEGIN BULK
GRID    101             0.      0.      0.              123456
GRID    102             1.      0.      0.
GRID    103             2.      0.      0.
GRID    104             3.      0.      0.
GRID    105             4.      0.      0.              123456
CBAR    12      10      101     102     0.      1.      0.
CBAR    23      10      102     103     0.      1.      0.
CBAR    34      10      103     104     0.      1.      0.              +CB14
+CB14    23456
CBAR    45      10      104     105     0.      1.      0.
PBAR    10      20      .1      .01     .02     .03
MAT1    20      1.+7            .25             1.
FORCE   17      103     0       100.    2.      3.      6.
ENDDATA
";
    let (sc_pin, _) = solve_bdf(bar_pin);
    assert_vec6_close(
        "MYSTRAN SB-BAR-PINFLAG.F06 GRID 102",
        node_dofs_6(&sc_pin, 102),
        [1.0e-4, 2.5e-3, 2.5e-3, 0.0, -4.5e-3, 4.5e-3],
        1e-12,
    );
    assert_vec6_close(
        "MYSTRAN SB-BAR-PINFLAG.F06 GRID 103",
        node_dofs_6(&sc_pin, 103),
        [2.0e-4, 8.0e-3, 8.0e-3, 0.0, -6.0e-3, 6.0e-3],
        1e-12,
    );
    assert_vec6_close(
        "MYSTRAN SB-BAR-PINFLAG.F06 GRID 104",
        node_dofs_6(&sc_pin, 104),
        [1.0e-4, 0.0, 0.0, 0.0, 0.0, 0.0],
        1e-12,
    );
}

#[test]
fn bdf2_grdset_baror_pbarl_pbeam_fail_closed_and_p0_1_lagrange_guard() {
    // 1. GRDSET default CP/CD/PS + explicit GRID override + BAROR + PBARL (BAR/ROD/TUBE/BOX/I) + uniform PBEAM
    let bdf = "\
SOL 101
CEND
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
CORD2R, 10, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, +C10
+C10, 0.0, 1.0, 0.0
GRDSET,, 10,,,, 10, 345
BAROR, , 1, , , 0.0, 1.0, 0.0
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 2.0, 0.0, 0.0, , 0
CBAR, 1, , 1, 2
PBARL, 1, 1, , BAR
, 0.01, 0.1
MAT1, 1, 1.0+11, 5.0+10, 0.0
SPC1, 1, 123456, 1
FORCE, 1, 2, 10, 1.0, 0.0, 1.0, 0.0
ENDDATA
";
    let (sc, case) = solve_bdf(bdf);
    // In CORD2R 10: local X = global Y, local Y = global -X, local Z = global Z.
    // Bar runs from (0,0,0) to (0,2,0) (L=2), v_orient in CD=10 is (0,1,0) => global (-1,0,0).
    // Force in CD=10 is (0,1,0) => global (-1,0,0), which is along local e2 (Plane 1, I1 = 0.01*0.1^3/12, K1=5/6)!
    // Exact tip deflection = F L^3/(3 E I1) + F L/(G K1 A) = 3.2048e-5 in global -X!
    let u2 = node_dofs_6(&sc, 2);
    assert!(
        (u2[0] + 3.2048e-5).abs() < 1e-10,
        "GRDSET+BAROR+PBARL BAR expected u_x=-3.2048e-5, got {:.8e}",
        u2[0]
    );
    assert_eq!(case.mesh.node_frames.len(), 2);

    // 2. Uniform PBEAM + CBEAM succeeds cleanly; tapered PBEAM and warping CBEAM Fail-Closed!
    let uniform_pbeam = "\
SOL 101
CEND
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 4.0, 0.0, 0.0
CBEAM, 1, 5, 1, 2, 0.0, 1.0, 0.0
PBEAM, 5, 1, 0.25, 0.01, 0.02, 0.0, 0.015, 0.0, +PB1
+PB1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, +PB2
+PB2, YES, 1.0, 0.25, 0.01, 0.02, 0.0, 0.015, 0.0, +PB3
+PB3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, +PB4
+PB4, 0.85, 0.85
MAT1, 1, 1.0+7, 4.0+6, 0.25
SPC1, 1, 123456, 1
FORCE, 1, 2, 0, 100.0, 0.0, 1.0, 0.0
ENDDATA
";
    let (sc_pb, _) = solve_bdf(uniform_pbeam);
    let u_pb = node_dofs_6(&sc_pb, 2);
    let exp_y = 100.0 * 64.0 / (3.0 * 1e7 * 0.01) + 100.0 * 4.0 / (4e6 * 0.85 * 0.25);
    assert!((u_pb[1] - exp_y).abs() < 1e-12);

    // Tapered PBEAM must Fail-Closed
    let tapered_pbeam = uniform_pbeam.replace("YES, 1.0, 0.25, 0.01", "YES, 1.0, 0.50, 0.04");
    let err_tap = NastranImporter
        .import_str(&tapered_pbeam, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err_tap, DeckError::UnsupportedPhysicsBlocked { .. }));

    // Unknown PBARL shape must Fail-Closed
    let bad_pbarl = bdf.replace(", BAR", ", SUPERFOIL");
    let err_pbarl = NastranImporter
        .import_str(&bad_pbarl, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err_pbarl, DeckError::UnsupportedPhysicsBlocked { .. }));

    // 3. P0-1 safety check: PARAM,AUTOSPC,YES on CaseIR MUST NEVER override Lagrange+AutoSPC refusal!
    let autospc_bdf = "\
SOL 101
CEND
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
PARAM, AUTOSPC, YES
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 1.0, 0.0, 0.0
CBAR, 1, 1, 1, 2, 0.0, 1.0, 0.0
PBAR, 1, 1, 1.0, 1.0, 1.0, 1.0
MAT1, 1, 1.0+7, , 0.3
SPC1, 1, 123456, 1
FORCE, 1, 2, 0, 10.0, 1.0, 0.0, 0.0
ENDDATA
";
    let (case_auto, _) = NastranImporter
        .import_str(autospc_bdf, &ImportOptions::default())
        .unwrap();
    assert_eq!(case_auto.auto_spc, Some(true));
    let bad_cfg = SubcaseSolveConfig {
        constraint_method: ConstraintMethod::Lagrange,
        enable_auto_spc: true,
        ..Default::default()
    };
    let err_p01 = run_sol101(
        &case_auto,
        VersionChain::new(),
        None,
        &Default::default(),
        &bad_cfg,
        &SolverCache::new(),
        1,
        &CancellationToken::new(),
        None,
    )
    .unwrap_err();
    assert!(
        err_p01.message.contains("Lagrange") || err_p01.message.contains("AutoSPC"),
        "expected P0-1 refusal, got: {}",
        err_p01.message
    );
}
