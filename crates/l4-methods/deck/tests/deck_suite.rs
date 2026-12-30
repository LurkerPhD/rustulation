use std::path::PathBuf;
use std::process::Command;

use deck::{
    error_code, export_deck_string, import_deck_str, inspect_mesh_quality, parse_nastran_f64,
    AbaqusExporter, AbaqusImporter, DeckError, DeckExporter, DeckFormat, DeckImporter,
    ExportOptions, ImportOptions, LossyDowngradeConfirmation, NastranExporter, NastranFieldFormat,
    NastranImporter,
};
use fem_ir::{
    AnalysisSequence, CellType, ConstraintRowKind, DofKind, FrameId, FrameKind, NodeId,
    SectionSpec, StepInheritance,
};

fn approx_eq(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn nastran_exponent_less_float_parser_handles_all_variants() {
    assert!(approx_eq(parse_nastran_f64("1.25-5").unwrap(), 1.25e-5, 1e-18));
    assert!(approx_eq(parse_nastran_f64("2.1+5").unwrap(), 2.1e5, 1e-9));
    assert!(approx_eq(parse_nastran_f64("-3.0-4").unwrap(), -3.0e-4, 1e-18));
    assert!(approx_eq(parse_nastran_f64("+4.5+2").unwrap(), 450.0, 1e-12));
    assert!(approx_eq(parse_nastran_f64(".25-3").unwrap(), 2.5e-4, 1e-18));
    assert!(approx_eq(parse_nastran_f64("-.5-2").unwrap(), -5.0e-3, 1e-18));
    assert!(approx_eq(parse_nastran_f64("1-5").unwrap(), 1.0e-5, 1e-18));
    assert!(approx_eq(parse_nastran_f64("-1+3").unwrap(), -1000.0, 1e-12));
    assert!(approx_eq(parse_nastran_f64("1.5D-3").unwrap(), 1.5e-3, 1e-18));
    assert!(approx_eq(parse_nastran_f64(" 2.1E+11 ").unwrap(), 2.1e11, 1.0));
    assert!(parse_nastran_f64("").is_err());
    assert!(parse_nastran_f64("NaN").is_err());
    assert!(parse_nastran_f64("not_a_num").is_err());
}

#[test]
fn nastran_free_small_large_fields_continuations_and_out_of_order_cards() {
    // Deliberately mixes:
    // - Out-of-order declarations (CQUAD4 before GRID, PSHELL before MAT1, FORCE/SPC before GRID)
    // - Small-field (8-char fixed) GRID + MAT1 with exponent-less floats
    // - Large-field (16-char fixed `*` continuation) GRID* + CORD2R*
    // - Free-field (comma) CQUAD4 + FORCE + SPC
    // - $ HMNAME and $ ANSA_NAME semantic comment tags
    let bdf = "\
SOL 101
CEND
TITLE = Mixed Format Out-Of-Order Plate
SUBCASE 10
  LABEL = Tension_X
  SPC = 100
  LOAD = 200
BEGIN BULK
$HMNAME COMP 10 \"Plate_Component\"
$HMNAME MAT 5 \"Steel_S235\"
$ANSA_NAME;200;LOAD;Axial_Pull;
$ Element declared BEFORE GRIDs and BEFORE PSHELL/MAT1
CQUAD4, 1001, 10, 11, 12, 13, 14
$ Force and SPC declared BEFORE GRIDs
FORCE, 200, 12, 0, 1.25+3, 1.0, 0.0, 0.0
SPC, 100, 11, 12, 0.0, 14, 1, 0.0
$ Property declared BEFORE MAT1
PSHELL  10      5       2.5-2
$ Small-field GRIDs with exponent-less floats
GRID    11      0       0.0     0.0     0.0
GRID    12      0       1.0+0   0.0     0.0
$ Large-field GRID* with continuation and CD=50
GRID*   13              0               1.0000000000    1.0000000000    +G13
*G13    0.0             50
$ Free-field GRID using CP=50 (CORD2R declared AFTER this GRID!)
GRID, 14, 50, 0.0, 1.0, 0.0, 50
$ Large-field CORD2R* rotated 90 deg around Z? No, identity translated to (0,0,0) with axes:
$ A=(0,0,0), B=(0,0,1) -> e3=(0,0,1), C=(1,0,0) -> e2=(0,1,0), e1=(1,0,0)
CORD2R* 50              0               0.0             0.0             +C1
*C1     0.0             0.0             0.0             1.0             +C2
*C2     1.0             0.0             0.0
$ Small-field MAT1 with exponent-less Young's modulus 2.1+5 and nu 3.0-1
MAT1    5       2.1+5           3.0-1   7.85-9
ENDDATA
";

    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("import valid mixed-format BDF");

    assert!(report.can_solve());
    assert!(report.mesh_quality.valid);
    assert_eq!(case.name, "Mixed Format Out-Of-Order Plate");
    assert_eq!(case.mesh.num_nodes(), 4);
    assert_eq!(case.mesh.num_elements(), 1);
    assert_eq!(case.mesh.blocks[0].cell_type, CellType::Quad4);

    // Check ExternalIdMap preservation.
    assert_eq!(case.mesh.external_ids.internal_node_id(11), Some(NodeId(0)));
    assert_eq!(case.mesh.external_ids.internal_node_id(14), Some(NodeId(3)));
    assert_eq!(
        case.mesh.external_ids.external_elem_id(case.mesh.blocks[0].elem_ids[0]),
        Some(1001)
    );

    // Check $ HMNAME & $ ANSA_NAME extraction.
    let prop = case.properties.values().next().unwrap();
    assert_eq!(prop.name, "Plate_Component");
    assert_eq!(
        prop.section,
        SectionSpec::Solid2DPlaneStress { thickness: 0.025 }
    );
    let mat = case.materials.values().next().unwrap();
    assert_eq!(mat.name, "Steel_S235");
    assert!(approx_eq(mat.params["E"], 2.1e5, 1e-6));
    assert!(approx_eq(mat.params["nu"], 0.3, 1e-12));
    assert!(approx_eq(mat.params["rho"], 7.85e-9, 1e-18));
    assert_eq!(case.load_sets[&200].name, "Axial_Pull");

    // Check CD local frame attachment on nodes 13 and 14.
    let n13 = case.mesh.external_ids.internal_node_id(13).unwrap();
    let n14 = case.mesh.external_ids.internal_node_id(14).unwrap();
    assert_eq!(case.mesh.node_frames.get(&n13), Some(&FrameId(50)));
    assert_eq!(case.mesh.node_frames.get(&n14), Some(&FrameId(50)));
}

#[test]
fn nastran_cord2r_cord2c_chained_frames_and_cd_local_frame() {
    // CORD2R 10: origin=(10, 0, 0), B=(10, 0, 1) -> e3=(0,0,1), C=(10, 1, 0) -> e1=(0,1,0), e2=(-1,0,0) (90 deg CCW around Z)
    // CORD2C 20 referenced to RID=10: local origin=(0, 5, 0) in frame 10 -> global (5, 0, 0)?
    // Wait: in frame 10: e1=(0,1,0), e2=(-1,0,0), e3=(0,0,1)
    // So local (0, 5, 0) in frame 10 = (10,0,0) + 5*(-1,0,0) = (5, 0, 0)!
    let bdf = "\
SOL 101
CEND
SUBCASE 1
  SPC = 1
BEGIN BULK
CORD2R, 10, 0, 10.0, 0.0, 0.0, 10.0, 0.0, 1.0, +C10
+C10, 10.0, 1.0, 0.0
CORD2C, 20, 10, 0.0, 5.0, 0.0, 0.0, 5.0, 1.0, +C20
+C20, 1.0, 5.0, 0.0
$ Node 1 in frame 10 at local (2, 3, 4) => (10,0,0) + 2*(0,1,0) + 3*(-1,0,0) + 4*(0,0,1) = (7, 2, 4)
GRID, 1, 10, 2.0, 3.0, 4.0, 10
$ Node 2 in cylindrical frame 20 at (R=2, theta=90 deg, z=1):
$ Frame 20 has origin=(5,0,0), e1=(0,1,0), e2=(-1,0,0), e3=(0,0,1)
$ local cart = (0, 2, 1) => global = (5,0,0) + 2*(-1,0,0) + 1*(0,0,1) = (3, 0, 1)
GRID, 2, 20, 2.0, 90.0, 1.0, 20
GRID, 3, 0, 8.0, 2.0, 4.0, 0
CTRIA3, 1, 1, 1, 3, 2
PSHELL, 1, 1, 1.0
MAT1, 1, 1.0+5, , 0.3
SPC, 1, 1, 123, 0.0
ENDDATA
";

    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("import chained CORD2R/CORD2C");
    assert!(report.can_solve());

    let n1 = case.mesh.external_ids.internal_node_id(1).unwrap();
    let n2 = case.mesh.external_ids.internal_node_id(2).unwrap();
    let c1 = case.mesh.coord(n1);
    let c2 = case.mesh.coord(n2);
    assert!(approx_eq(c1[0], 7.0, 1e-12));
    assert!(approx_eq(c1[1], 2.0, 1e-12));
    assert!(approx_eq(c1[2], 4.0, 1e-12));

    assert!(approx_eq(c2[0], 3.0, 1e-12));
    assert!(approx_eq(c2[1], 0.0, 1e-12));
    assert!(approx_eq(c2[2], 1.0, 1e-12));

    let f10 = case.mesh.frames[&FrameId(10)];
    assert_eq!(f10.kind, FrameKind::Rectangular);
    assert!(approx_eq(f10.axes[0][1], 1.0, 1e-12));
    assert!(approx_eq(f10.axes[1][0], -1.0, 1e-12));
    assert!(approx_eq(f10.axes[2][2], 1.0, 1e-12));

    let f20 = case.mesh.frames[&FrameId(20)];
    assert_eq!(f20.kind, FrameKind::Cylindrical);
    assert_eq!(case.mesh.node_frames[&n1], FrameId(10));
    assert_eq!(case.mesh.node_frames[&n2], FrameId(20));
}

#[test]
fn nastran_multi_subcase_maps_strictly_to_independent_load_cases_with_rbe2_and_mpc() {
    let bdf = "\
SOL 101
CEND
SUBCASE 1
  LABEL = Pull_Right
  SPC = 10
  MPC = 50
  LOAD = 101
SUBCASE 2
  LABEL = Shear_Top
  SPC = 20
  LOAD = 102
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 1.0, 0.0, 0.0
GRID, 3, 0, 1.0, 1.0, 0.0
GRID, 4, 0, 0.0, 1.0, 0.0
GRID, 5, 0, 2.0, 0.5, 0.0
CQUAD4, 1, 1, 1, 2, 3, 4
PSHELL, 1, 1, 1.0
MAT1, 1, 200.0+3, , 0.3
$ RBE2 couples independent node 5 to dependent nodes 2 and 3 in Tx, Ty
RBE2, 900, 5, 12, 2, 3
$ MPC couples node 4 Ty to node 1 Ty
MPC, 50, 4, 2, 1.0, 1, 2, -1.0
SPC1, 10, 12, 1, 4
SPC1, 20, 12, 1, THRU, 2
FORCE, 101, 5, 0, 100.0, 1.0, 0.0, 0.0
MOMENT, 101, 5, 0, 25.0, 0.0, 0.0, 1.0
FORCE, 102, 3, 0, 50.0, 0.0, 1.0, 0.0
ENDDATA
";

    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("import multi-subcase with RBE2 & MPC");
    assert!(report.can_solve());

    // MUST be IndependentCases, NEVER SequentialSteps!
    let cases = match &case.analysis {
        AnalysisSequence::IndependentCases(v) => v,
        AnalysisSequence::SequentialSteps(_) => {
            panic!("NASTRAN SUBCASE must NEVER be mapped to SequentialSteps")
        }
    };
    assert_eq!(cases.len(), 2);
    assert_eq!(cases[0].id, 1);
    assert_eq!(cases[0].name, "Pull_Right");
    assert_eq!(cases[0].load_set_id, Some(101));
    assert_eq!(cases[1].id, 2);
    assert_eq!(cases[1].name, "Shear_Top");
    assert_eq!(cases[1].load_set_id, Some(102));

    // Subcase 1 has SPC 10 (4 support rows) + MPC 50 (1 MPC row) + RBE2 900 (2 nodes * 2 dofs = 4 MPC rows) = 5 MPC rows.
    let cs1 = &case.constraint_sets[&cases[0].constraint_set_id.unwrap()];
    assert_eq!(cs1.support_rows().count(), 4);
    assert_eq!(cs1.mpc_rows().count(), 5);

    // Check exact RBE2 kinematic lever-arm coefficient for node 2 (1,0,0) relative to master 5 (2,0.5,0):
    // r = (-1.0, -0.5, 0.0). For Tx: u_2x - u_5x + r_y * theta_5z = u_2x - u_5x - 0.5 * theta_5z = 0
    let n2 = case.mesh.external_ids.internal_node_id(2).unwrap();
    let n5 = case.mesh.external_ids.internal_node_id(5).unwrap();
    let rbe_tx_n2 = cs1
        .mpc_rows()
        .find(|r| {
            r.label.as_deref() == Some("RBE2:900")
                && r.terms.iter().any(|t| t.node == n2 && t.dof == DofKind::Tx)
        })
        .expect("RBE2 Tx row for node 2");
    let rz_term = rbe_tx_n2
        .terms
        .iter()
        .find(|t| t.node == n5 && t.dof == DofKind::Rz)
        .expect("RBE2 lever arm Rz term");
    assert!(approx_eq(rz_term.coeff, -0.5, 1e-12));

    // Subcase 2 has SPC1 20 (1 THRU 2 -> 2 nodes * 2 dofs = 4 support rows) + RBE2 (4 MPC rows), NO MPC 50!
    let cs2 = &case.constraint_sets[&cases[1].constraint_set_id.unwrap()];
    assert_eq!(cs2.support_rows().count(), 4);
    assert_eq!(cs2.mpc_rows().count(), 4);

    // Check FORCE + MOMENT on subcase 1 load set 101.
    let ls1 = &case.load_sets[&101];
    assert!(ls1
        .nodal_loads
        .iter()
        .any(|l| l.node == n5 && l.dof == DofKind::Tx && approx_eq(l.value, 100.0, 1e-12)));
    assert!(ls1
        .nodal_loads
        .iter()
        .any(|l| l.node == n5 && l.dof == DofKind::Rz && approx_eq(l.value, 25.0, 1e-12)));
}

#[test]
fn nastran_alter_card_is_always_hard_error_even_with_wildcard_downgrade() {
    let bdf = "\
SOL 101
ALTER 42
MATPRN KGG// $
CEND
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 0.0
ENDDATA
";
    // Default options -> UnsupportedAlterCard
    let err = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .unwrap_err();
    assert!(
        matches!(err, DeckError::UnsupportedAlterCard { line: 2, .. }),
        "expected UnsupportedAlterCard at line 2, got {err:?}"
    );
    let diag = err.to_diagnostic();
    assert_eq!(diag.code.as_str(), error_code::UNSUPPORTED_ALTER_CARD);

    // Even with fail_on_unsupported_physics = false and wildcard downgrade confirmation, ALTER MUST STILL FAIL!
    let relaxed = ImportOptions {
        fail_on_unsupported_physics: false,
        downgrade_confirmations: vec![LossyDowngradeConfirmation::new("*", "attempt bypass")],
        ..Default::default()
    };
    let err2 = NastranImporter.import_str(bdf, &relaxed).unwrap_err();
    assert!(matches!(err2, DeckError::UnsupportedAlterCard { .. }));
}

#[test]
fn unsupported_physics_is_fail_closed_while_ignored_non_physical_passes_cleanly() {
    // 1. Deck with ONLY IgnoredNonPhysical cards passes cleanly!
    let bdf_non_physical = "\
SOL 101
CEND
TITLE = Ignored Non-Physical Test
SUBTITLE = Display Only
ECHO = SORT
DISPLACEMENT(PLOT) = ALL
STRESS(CORNER) = ALL
SPCFORCES = ALL
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
PARAM, POST, -1
PARAM, PRTMAXIM, YES
PLOTEL, 999, 1, 2
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 1.0, 0.0, 0.0
GRID, 3, 0, 1.0, 1.0, 0.0
GRID, 4, 0, 0.0, 1.0, 0.0
CQUAD4, 1, 1, 1, 2, 3, 4
PSHELL, 1, 1, 1.0
MAT1, 1, 1.0+5, , 0.3
SPC, 1, 1, 12, 0.0
FORCE, 1, 2, 0, 10.0, 1.0, 0.0, 0.0
ENDDATA
";
    let (_case, report) = NastranImporter
        .import_str(bdf_non_physical, &ImportOptions::default())
        .expect("IgnoredNonPhysical cards must pass cleanly");
    assert!(report.can_solve());
    assert!(report.lossless);
    assert_eq!(report.unsupported_physics_count, 0);
    assert!(report.ignored_non_physical_count >= 7);
    assert!(!report.warnings.is_empty());

    // 2. Deck with UnsupportedPhysics (CGAP + PARAM,LGDISP,1) MUST fail-closed by default!
    let bdf_unsupported = format!(
        "{}\nCGAP, 500, 1, 1, 2\nPARAM, LGDISP, 1\nENDDATA\n",
        bdf_non_physical.trim_end_matches("ENDDATA\n")
    );
    let err = NastranImporter
        .import_str(&bdf_unsupported, &ImportOptions::default())
        .unwrap_err();
    match &err {
        DeckError::UnsupportedPhysicsBlocked { count, items, .. } => {
            assert_eq!(*count, 2);
            assert!(items.iter().any(|i| i.card_name == "CGAP"));
            assert!(items.iter().any(|i| i.card_name == "PARAM,LGDISP"));
        }
        other => panic!("expected UnsupportedPhysicsBlocked, got {other:?}"),
    }

    // 3. Explicit per-card LossyDowngradeConfirmation with rationale unlocks degraded model (lossless=false).
    let confirmed_opts = ImportOptions {
        downgrade_confirmations: vec![
            LossyDowngradeConfirmation::new("CGAP", "Static test ignores gap contact")
                .with_confirmed_by("engineer-a"),
            LossyDowngradeConfirmation::new("PARAM,LGDISP", "Small-strain linear check only"),
        ],
        ..Default::default()
    };
    let (_case_deg, report_deg) = NastranImporter
        .import_str(&bdf_unsupported, &confirmed_opts)
        .expect("confirmed downgrade succeeds");
    assert!(report_deg.can_solve());
    assert!(!report_deg.lossless, "downgraded model must NEVER be marked lossless");
    assert_eq!(report_deg.accepted_downgrades.len(), 2);
}

#[test]
fn nastran_hex20_vtk_permutation_and_negative_jacobian_detection() {
    // Unit cube [0,1]^3 as a 20-node CHEXA in NASTRAN ordering:
    // G1..G8 corners
    // G9..G12 bottom midsides: (0.5,0,0), (1,0.5,0), (0.5,1,0), (0,0.5,0)
    // G13..G16 VERTICAL midsides (NASTRAN!): (0,0,0.5), (1,0,0.5), (1,1,0.5), (0,1,0.5)
    // G17..G20 TOP midsides (NASTRAN!): (0.5,0,1), (1,0.5,1), (0.5,1,1), (0,0.5,1)
    let bdf = "\
SOL 101
CEND
SUBCASE 1
  SPC = 1
BEGIN BULK
GRID,  1, 0, 0.0, 0.0, 0.0
GRID,  2, 0, 1.0, 0.0, 0.0
GRID,  3, 0, 1.0, 1.0, 0.0
GRID,  4, 0, 0.0, 1.0, 0.0
GRID,  5, 0, 0.0, 0.0, 1.0
GRID,  6, 0, 1.0, 0.0, 1.0
GRID,  7, 0, 1.0, 1.0, 1.0
GRID,  8, 0, 0.0, 1.0, 1.0
GRID,  9, 0, 0.5, 0.0, 0.0
GRID, 10, 0, 1.0, 0.5, 0.0
GRID, 11, 0, 0.5, 1.0, 0.0
GRID, 12, 0, 0.0, 0.5, 0.0
GRID, 13, 0, 0.0, 0.0, 0.5
GRID, 14, 0, 1.0, 0.0, 0.5
GRID, 15, 0, 1.0, 1.0, 0.5
GRID, 16, 0, 0.0, 1.0, 0.5
GRID, 17, 0, 0.5, 0.0, 1.0
GRID, 18, 0, 1.0, 0.5, 1.0
GRID, 19, 0, 0.5, 1.0, 1.0
GRID, 20, 0, 0.0, 0.5, 1.0
CHEXA, 77, 1, 1, 2, 3, 4, 5, 6, +H1
+H1, 7, 8, 9, 10, 11, 12, 13, 14, +H2
+H2, 15, 16, 17, 18, 19, 20
PSOLID, 1, 1
MAT1, 1, 2.0+5, , 0.3
SPC, 1, 1, 123, 0.0
ENDDATA
";
    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("import 20-node CHEXA");

    assert!(report.mesh_quality.valid, "correctly permuted Hex20 must have positive Jacobian");
    // Unit cube [-1,1]^3 -> [0,1]^3 has Jacobian det = (0.5)^3 = 0.125 at every Gauss point!
    assert!(approx_eq(report.mesh_quality.min_jacobian.unwrap(), 0.125, 1e-12));
    assert!(approx_eq(report.mesh_quality.max_jacobian.unwrap(), 0.125, 1e-12));

    // Verify VTK node 12 is TOP midside (0.5,0,1) = ext node 17, and VTK node 16 is VERTICAL midside (0,0,0.5) = ext node 13!
    let vtk_nodes = case.mesh.blocks[0].nodes_of(0);
    assert_eq!(case.mesh.external_ids.external_node_id(vtk_nodes[12]), Some(17));
    assert_eq!(case.mesh.external_ids.external_node_id(vtk_nodes[16]), Some(13));

    // Now test inverted (negative-Jacobian) CQUAD4 with external ID 888.
    let bad_bdf = "\
SOL 101
CEND
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 1.0, 0.0, 0.0
GRID, 3, 0, 1.0, 1.0, 0.0
GRID, 4, 0, 0.0, 1.0, 0.0
$ Clockwise ordering -> negative Jacobian!
CQUAD4, 888, 1, 1, 4, 3, 2
PSHELL, 1, 1, 1.0
MAT1, 1, 1.0+5, , 0.3
ENDDATA
";
    let (bad_case, bad_report) = NastranImporter
        .import_str(bad_bdf, &ImportOptions::default())
        .unwrap();
    assert!(!bad_report.mesh_quality.valid);
    assert_eq!(bad_report.mesh_quality.negative_jacobian_elements, vec![888]);
    assert!(bad_report.mesh_quality.min_jacobian.unwrap() < 0.0);
    assert!(!inspect_mesh_quality(&bad_case.mesh).valid);
}

#[test]
fn nastran_recursive_include_and_cycle_detection() {
    let dir = std::env::temp_dir().join(format!(
        "rustulation_deck_inc_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mat_file = dir.join("materials.bdf");
    let mesh_file = dir.join("mesh.bdf");
    let main_file = dir.join("main.bdf");

    std::fs::write(&mat_file, "MAT1, 1, 210000.0, , 0.3\nPSHELL, 1, 1, 0.5\n").unwrap();
    std::fs::write(
        &mesh_file,
        "GRID, 1, 0, 0., 0., 0.\nGRID, 2, 0, 1., 0., 0.\nGRID, 3, 0, 0., 1., 0.\nCTRIA3, 1, 1, 1, 2, 3\nINCLUDE 'materials.bdf'\n",
    )
    .unwrap();
    std::fs::write(
        &main_file,
        "SOL 101\nCEND\nSUBCASE 1\nBEGIN BULK\nINCLUDE 'mesh.bdf'\nENDDATA\n",
    )
    .unwrap();

    let (case, report) = NastranImporter
        .import_path(&main_file, &ImportOptions::default())
        .expect("import nested INCLUDE BDF");
    assert!(report.mesh_quality.valid);
    assert_eq!(case.mesh.num_nodes(), 3);
    assert_eq!(case.mesh.num_elements(), 1);

    // Circular INCLUDE must fail with IncludeError.
    let cyc_a = dir.join("cyc_a.bdf");
    let cyc_b = dir.join("cyc_b.bdf");
    std::fs::write(&cyc_a, "INCLUDE 'cyc_b.bdf'\n").unwrap();
    std::fs::write(&cyc_b, "INCLUDE 'cyc_a.bdf'\n").unwrap();
    let err = NastranImporter
        .import_path(&cyc_a, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err, DeckError::IncludeError { .. }));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn abaqus_step_inheritance_op_mod_vs_op_new_and_all_supported_cards() {
    let inp = "\
** Comprehensive Abaqus multi-step OP=MOD vs OP=NEW test
*HEADING
Cantilever Multi-Step OP Test
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 2.0, 0.0, 0.0
6, 2.0, 1.0, 0.0
*ELEMENT, TYPE=CPS4, ELSET=ALL_ELEMS
10, 1, 2, 3, 4
20, 2, 5, 6, 3
*NSET, NSET=LEFT
1, 4
*NSET, NSET=RIGHT, GENERATE
5, 6, 1
*ELSET, ELSET=RIGHT_EL
20
*SURFACE, NAME=RIGHT_EDGE, TYPE=ELEMENT
RIGHT_EL, S2
*MATERIAL, NAME=STEEL
*ELASTIC
210000.0, 0.3
*DENSITY
7.85e-9
*SOLID SECTION, ELSET=ALL_ELEMS, MATERIAL=STEEL
0.25,
*EQUATION
2
3, 2, 1.0, 2, 2, -1.0
*BOUNDARY
LEFT, 1, 2, 0.0
*STEP, NAME=STEP_LOAD_1
*STATIC
*CLOAD
5, 2, -100.0
*DSLOAD
RIGHT_EDGE, P, 50.0
*NODE PRINT
U
*END STEP
*STEP, NAME=STEP_MOD_2
*STATIC
*BOUNDARY, OP=MOD
6, 2, 2, 0.01
*CLOAD, OP=MOD
6, 2, -200.0
*END STEP
*STEP, NAME=STEP_REPLACE_3
*STATIC
*BOUNDARY, OP=NEW
1, PINNED
*CLOAD, OP=NEW
5, 1, 500.0
*DLOAD, OP=NEW
ALL_ELEMS, GRAV, 9810.0, 0.0, -1.0, 0.0
*END STEP
*STEP, NAME=STEP_CLEAR_4
*STATIC
*BOUNDARY, OP=NEW
*CLOAD, OP=NEW
*DLOAD, OP=NEW
*END STEP
";

    let (case, report) = AbaqusImporter
        .import_str(inp, &ImportOptions::default())
        .expect("import multi-step Abaqus .inp");
    assert!(report.can_solve());
    assert!(report.mesh_quality.valid);
    assert!(report.ignored_non_physical_count >= 2); // *HEADING + *NODE PRINT

    // Verify *SOLID SECTION thickness on CPS4 -> Solid2DPlaneStress { thickness: 0.25 }.
    let prop = case.properties.values().next().unwrap();
    assert_eq!(
        prop.section,
        SectionSpec::Solid2DPlaneStress { thickness: 0.25 }
    );

    // Must map STRICTLY to SequentialSteps with explicit parent chain & policies!
    let steps = match &case.analysis {
        AnalysisSequence::SequentialSteps(s) => s,
        AnalysisSequence::IndependentCases(_) => {
            panic!("Abaqus *STEP must map to SequentialSteps")
        }
    };
    assert_eq!(steps.len(), 4);

    // Step 1: inherits model-level LEFT BCs (4 support rows) + 1 *EQUATION MPC row; CLOAD on node 5 (-100 Ty) + DSLOAD pressure on RIGHT_EDGE
    assert_eq!(steps[0].parent_step_id, None);
    let cs1 = &case.constraint_sets[&steps[0].constraint_set_id.unwrap()];
    assert_eq!(cs1.support_rows().count(), 4);
    assert_eq!(cs1.mpc_rows().count(), 1);
    let ls1 = &case.load_sets[&steps[0].load_set_id.unwrap()];
    assert_eq!(ls1.nodal_loads.len(), 1);
    assert_eq!(ls1.tractions.len(), 1);

    // Step 2 (OP=MOD): Inherits Step 1 BCs (4) + adds node 6 Ty=0.01 -> 5 support rows!
    // Inherits Step 1 CLOAD on node 5 (-100) + adds node 6 (-200) -> 2 nodal loads!
    assert_eq!(steps[1].parent_step_id, Some(1));
    assert_eq!(steps[1].constraint_policy, StepInheritance::Inherit);
    assert_eq!(steps[1].load_policy, StepInheritance::Inherit);
    let cs2 = &case.constraint_sets[&steps[1].constraint_set_id.unwrap()];
    assert_eq!(cs2.support_rows().count(), 5);
    let ls2 = &case.load_sets[&steps[1].load_set_id.unwrap()];
    assert_eq!(ls2.nodal_loads.len(), 2);

    // Step 3 (OP=NEW with new data): Replaces BCs with node 1 PINNED (3 support rows: Tx, Ty, Tz)!
    // Replaces CLOAD with ONLY node 5 Tx=500 (1 nodal load), replaces DLOAD with GRAV body force (0 tractions, 1 body force)!
    assert_eq!(steps[2].parent_step_id, Some(2));
    assert_eq!(steps[2].constraint_policy, StepInheritance::Replace);
    assert_eq!(steps[2].load_policy, StepInheritance::Replace);
    let cs3 = &case.constraint_sets[&steps[2].constraint_set_id.unwrap()];
    assert_eq!(cs3.support_rows().count(), 3);
    assert_eq!(cs3.mpc_rows().count(), 1); // model-level *EQUATION remains active
    let ls3 = &case.load_sets[&steps[2].load_set_id.unwrap()];
    assert_eq!(ls3.nodal_loads.len(), 1);
    assert!(approx_eq(ls3.nodal_loads[0].value, 500.0, 1e-12));
    assert_eq!(ls3.tractions.len(), 0);
    assert_eq!(ls3.body_forces.len(), 1);

    // Step 4 (OP=NEW empty): Clears all support BCs and all loads!
    assert_eq!(steps[3].parent_step_id, Some(3));
    assert_eq!(steps[3].constraint_policy, StepInheritance::Clear);
    assert_eq!(steps[3].load_policy, StepInheritance::Clear);
    assert_eq!(steps[3].load_set_id, None);
    let cs4 = &case.constraint_sets[&steps[3].constraint_set_id.unwrap()];
    assert_eq!(cs4.support_rows().count(), 0);
    assert_eq!(cs4.mpc_rows().count(), 1);
}

#[test]
fn bdf_to_caseir_to_inp_to_caseir_preserves_geometry_bcs_mpcs_loads_and_frames() {
    // 3D Hex8 cube + rotated local frame CD + SPC + MPC + FORCE + PLOAD4 + GRAV
    let bdf = "\
SOL 101
CEND
TITLE = 3D Cube Cross-Format Fidelity
SUBCASE 1
  LABEL = LoadCase_A
  SPC = 10
  MPC = 20
  LOAD = 30
BEGIN BULK
$HMNAME COMP 1 \"Cube_Solid\"
$HMNAME MAT 1 \"Titanium\"
CORD2R, 5, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, +C5
+C5, 0.0, 1.0, 0.0
GRID, 101, 0, 0.0, 0.0, 0.0
GRID, 102, 0, 2.0, 0.0, 0.0
GRID, 103, 0, 2.0, 2.0, 0.0
GRID, 104, 0, 0.0, 2.0, 0.0
GRID, 105, 0, 0.0, 0.0, 2.0, 5
GRID, 106, 0, 2.0, 0.0, 2.0
GRID, 107, 0, 2.0, 2.0, 2.0
GRID, 108, 0, 0.0, 2.0, 2.0
CHEXA, 501, 1, 101, 102, 103, 104, 105, 106, +H1
+H1, 107, 108
PSOLID, 1, 1
MAT1, 1, 1.1+5, , 0.34, 4.43-9
SPC1, 10, 123, 101, 102, 103, 104
MPC, 20, 106, 3, 1.0, 107, 3, -1.0
FORCE, 30, 108, 0, 250.0, 0.0, 0.0, -1.0
PLOAD4, 30, 501, 10.0, , , , 105, 107
GRAV, 30, 0, 9810.0, 0.0, 0.0, -1.0
ENDDATA
";

    // Stage 1: .bdf -> CaseIR_1
    let (case1, imp1) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("BDF -> CaseIR");
    assert!(imp1.can_solve());
    assert!(imp1.mesh_quality.valid);

    // Stage 2: CaseIR_1 -> .inp
    let (inp_text, exp_inp) = AbaqusExporter
        .export_string(&case1, &ExportOptions::default())
        .expect("CaseIR -> INP");
    assert!(exp_inp.unsupported_physics_count == 0);
    assert!(inp_text.contains("*ELEMENT, TYPE=C3D8"));
    assert!(inp_text.contains("*TRANSFORM"));
    assert!(inp_text.contains("*EQUATION"));

    // Stage 3: .inp -> CaseIR_2
    let (case2, imp2) = AbaqusImporter
        .import_str(&inp_text, &ImportOptions::default())
        .expect("INP -> CaseIR");
    assert!(imp2.can_solve());
    assert!(imp2.mesh_quality.valid);

    // Structural fidelity assertions between CaseIR_1 and CaseIR_2:
    assert_eq!(case1.mesh.num_nodes(), case2.mesh.num_nodes());
    assert_eq!(case1.mesh.num_elements(), case2.mesh.num_elements());
    assert_eq!(
        case1.mesh.external_ids.node_int_to_ext,
        case2.mesh.external_ids.node_int_to_ext
    );
    assert_eq!(
        case1.mesh.external_ids.elem_int_to_ext,
        case2.mesh.external_ids.elem_int_to_ext
    );
    for i in 0..case1.mesh.num_nodes() {
        for k in 0..3 {
            assert!(approx_eq(case1.mesh.coords[i][k], case2.mesh.coords[i][k], 1e-12));
        }
    }
    assert_eq!(case1.mesh.blocks[0].cell_type, case2.mesh.blocks[0].cell_type);
    assert_eq!(
        case1.mesh.blocks[0].connectivity,
        case2.mesh.blocks[0].connectivity
    );

    // Material parameters fidelity:
    let m1 = case1.materials.values().next().unwrap();
    let m2 = case2.materials.values().next().unwrap();
    assert!(approx_eq(m1.params["E"], m2.params["E"], 1e-9));
    assert!(approx_eq(m1.params["nu"], m2.params["nu"], 1e-12));
    assert!(approx_eq(m1.params["rho"], m2.params["rho"], 1e-18));

    // Local frame (CD=5 on node 105) preserved via *TRANSFORM:
    let n105_1 = case1.mesh.external_ids.internal_node_id(105).unwrap();
    let n105_2 = case2.mesh.external_ids.internal_node_id(105).unwrap();
    let f1 = case1.mesh.frames[&case1.mesh.node_frames[&n105_1]];
    let f2 = case2.mesh.frames[&case2.mesh.node_frames[&n105_2]];
    for axis in 0..3 {
        for k in 0..3 {
            assert!(approx_eq(f1.axes[axis][k], f2.axes[axis][k], 1e-12));
        }
    }

    // Constraints fidelity (12 SPC support rows + 1 MPC row):
    let cs1 = case1.constraint_sets.values().next().unwrap();
    let cs2 = case2.constraint_sets.values().next().unwrap();
    assert_eq!(cs1.support_rows().count(), 12);
    assert_eq!(cs2.support_rows().count(), 12);
    assert_eq!(cs1.mpc_rows().count(), 1);
    assert_eq!(cs2.mpc_rows().count(), 1);

    // Loads fidelity (nodal force, face traction, gravity body force):
    let ls1 = case1.load_sets.values().next().unwrap();
    let ls2 = case2.load_sets.values().next().unwrap();
    assert_eq!(ls1.nodal_loads.len(), ls2.nodal_loads.len());
    assert!(approx_eq(ls1.nodal_loads[0].value, ls2.nodal_loads[0].value, 1e-12));
    assert_eq!(ls1.tractions.len(), ls2.tractions.len());
    for k in 0..3 {
        assert!(approx_eq(
            ls1.tractions[0].traction[k],
            ls2.tractions[0].traction[k],
            1e-12
        ));
    }
    assert_eq!(ls1.body_forces.len(), ls2.body_forces.len());
    for k in 0..3 {
        assert!(approx_eq(
            ls1.body_forces[0].force_per_vol[k],
            ls2.body_forces[0].force_per_vol[k],
            1e-12
        ));
    }

    // Stage 4: Round-trip CaseIR_1 -> .bdf (Small, Large, Free) -> CaseIR_3
    for fmt in [
        NastranFieldFormat::Large,
        NastranFieldFormat::Free,
        NastranFieldFormat::Small,
    ] {
        let (bdf_rt, _) = NastranExporter
            .export_string(
                &case1,
                &ExportOptions {
                    nastran_field_format: fmt,
                    ..Default::default()
                },
            )
            .expect("export BDF roundtrip");
        let (case3, imp3) = NastranImporter
            .import_str(&bdf_rt, &ImportOptions::default())
            .expect("re-import BDF roundtrip");
        assert!(imp3.mesh_quality.valid);
        assert_eq!(case3.mesh.num_nodes(), case1.mesh.num_nodes());
        assert_eq!(case3.mesh.num_elements(), case1.mesh.num_elements());
        assert_eq!(
            case3.mesh.blocks[0].connectivity,
            case1.mesh.blocks[0].connectivity
        );
    }

    // Stage 5: JSON CaseIR round-trip
    let (json_text, _) = export_deck_string(DeckFormat::CaseIrJson, &case1, &ExportOptions::default())
        .expect("export JSON");
    let (case_json, _) =
        import_deck_str(DeckFormat::CaseIrJson, &json_text, &ImportOptions::default())
            .expect("import JSON");
    assert_eq!(case_json, case1);
}

#[test]
fn abaqus_supports_all_10_solid_element_types_with_positive_jacobians() {
    // Spot-check C3D4, C3D10, C3D20, CPS3, CPE4, CPS8 in one deck (ensuring wrapped C3D20 lines work!).
    let inp = "\
*HEADING
All Element Types Quality Check
*NODE
1, 0., 0., 0.
2, 1., 0., 0.
3, 0., 1., 0.
4, 0., 0., 1.
5, 0.5, 0., 0.
6, 0.5, 0.5, 0.
7, 0., 0.5, 0.
8, 0., 0., 0.5
9, 0.5, 0., 0.5
10, 0., 0.5, 0.5
11, 2., 0., 0.
12, 3., 0., 0.
13, 3., 1., 0.
14, 2., 1., 0.
15, 2.5, 0., 0.
16, 3., 0.5, 0.
17, 2.5, 1., 0.
18, 2., 0.5, 0.
21, 5., 0., 0.
22, 6., 0., 0.
23, 6., 1., 0.
24, 5., 1., 0.
25, 5., 0., 1.
26, 6., 0., 1.
27, 6., 1., 1.
28, 5., 1., 1.
29, 5.5, 0., 0.
30, 6., 0.5, 0.
31, 5.5, 1., 0.
32, 5., 0.5, 0.
33, 5.5, 0., 1.
34, 6., 0.5, 1.
35, 5.5, 1., 1.
36, 5., 0.5, 1.
37, 5., 0., 0.5
38, 6., 0., 0.5
39, 6., 1., 0.5
40, 5., 1., 0.5
*ELEMENT, TYPE=C3D10, ELSET=E_TET10
1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
*ELEMENT, TYPE=CPS8, ELSET=E_QUAD8
2, 11, 12, 13, 14, 15, 16, 17, 18
*ELEMENT, TYPE=C3D20, ELSET=E_HEX20
3, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
  36, 37, 38, 39, 40
*MATERIAL, NAME=M1
*ELASTIC
1000.0, 0.25
*SOLID SECTION, ELSET=E_TET10, MATERIAL=M1
*SOLID SECTION, ELSET=E_QUAD8, MATERIAL=M1
1.0,
*SOLID SECTION, ELSET=E_HEX20, MATERIAL=M1
*STEP
*STATIC
*END STEP
";
    let (case, report) = AbaqusImporter
        .import_str(inp, &ImportOptions::default())
        .expect("import Tet10 + Quad8 + Hex20");
    assert!(report.mesh_quality.valid);
    assert_eq!(case.mesh.num_elements(), 3);
    assert_eq!(report.mesh_quality.elements_by_type.get("Tet10"), Some(&1));
    assert_eq!(report.mesh_quality.elements_by_type.get("Quad8"), Some(&1));
    assert_eq!(report.mesh_quality.elements_by_type.get("Hex20"), Some(&1));
}

#[test]
fn rdeck_cli_inspect_and_convert_end_to_end() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_rdeck"));
    let dir = std::env::temp_dir().join(format!(
        "rustulation_rdeck_cli_test_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let bdf_path = dir.join("plate.bdf");
    let inp_path = dir.join("plate.inp");
    let json_path = dir.join("plate.json");
    let alter_path = dir.join("alter.bdf");

    std::fs::write(
        &bdf_path,
        "\
SOL 101
CEND
TITLE = CLI Smoke Plate
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 1.0, 0.0, 0.0
GRID, 3, 0, 1.0, 1.0, 0.0
GRID, 4, 0, 0.0, 1.0, 0.0
CQUAD4, 1, 1, 1, 2, 3, 4
PSHELL, 1, 1, 0.5
MAT1, 1, 2.1+5, , 0.3
SPC, 1, 1, 12, 0.0
FORCE, 1, 2, 0, 100.0, 1.0, 0.0, 0.0
ENDDATA
",
    )
    .unwrap();
    std::fs::write(&alter_path, "SOL 101\nALTER 10\nCEND\nBEGIN BULK\nENDDATA\n").unwrap();

    // 1. rdeck inspect plate.bdf --json
    let out_inspect = Command::new(&bin)
        .args(["inspect", bdf_path.to_str().unwrap(), "--json"])
        .output()
        .expect("run rdeck inspect");
    assert!(
        out_inspect.status.success(),
        "rdeck inspect failed: {}",
        String::from_utf8_lossy(&out_inspect.stderr)
    );
    let inspect_json: serde_json::Value =
        serde_json::from_slice(&out_inspect.stdout).expect("valid JSON output");
    assert_eq!(inspect_json["model_name"], "CLI Smoke Plate");
    assert_eq!(inspect_json["import_report"]["mesh_quality"]["valid"], true);

    // 2. rdeck convert plate.bdf -o plate.inp
    let out_conv1 = Command::new(&bin)
        .args([
            "convert",
            bdf_path.to_str().unwrap(),
            "-o",
            inp_path.to_str().unwrap(),
        ])
        .output()
        .expect("run rdeck convert bdf->inp");
    assert!(
        out_conv1.status.success(),
        "rdeck convert bdf->inp failed: {}",
        String::from_utf8_lossy(&out_conv1.stderr)
    );
    assert!(inp_path.exists());

    // 3. rdeck convert plate.inp -o plate.json
    let out_conv2 = Command::new(&bin)
        .args([
            "convert",
            inp_path.to_str().unwrap(),
            "-o",
            json_path.to_str().unwrap(),
        ])
        .output()
        .expect("run rdeck convert inp->json");
    assert!(out_conv2.status.success());
    let case_json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    assert_eq!(case_json["mesh"]["coords"].as_array().unwrap().len(), 4);

    // 4. rdeck inspect alter.bdf MUST fail with non-zero exit and mention ALTER!
    let out_alter = Command::new(&bin)
        .args(["inspect", alter_path.to_str().unwrap()])
        .output()
        .expect("run rdeck inspect alter");
    assert!(!out_alter.status.success());
    assert!(
        String::from_utf8_lossy(&out_alter.stderr).contains("ALTER"),
        "stderr was: {}",
        String::from_utf8_lossy(&out_alter.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn report_classification_covers_exact_equivalent_approximate_and_unsupported_split() {
    // Check that ExportReport accurately marks Approximate when exporting multi-SUBCASE BDF to Abaqus .inp
    let bdf = "\
SOL 101
CEND
SUBCASE 1
  SPC = 1
  LOAD = 1
SUBCASE 2
  SPC = 1
  LOAD = 2
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 1.0, 0.0, 0.0
GRID, 3, 0, 1.0, 1.0, 0.0
GRID, 4, 0, 0.0, 1.0, 0.0
CQUAD4, 1, 1, 1, 2, 3, 4
PSHELL, 1, 1, 1.0
MAT1, 1, 2.0+5, , 0.3
SPC, 1, 1, 12, 0.0
FORCE, 1, 2, 0, 10.0, 1.0, 0.0, 0.0
FORCE, 2, 3, 0, 20.0, 0.0, 1.0, 0.0
ENDDATA
";
    let (case, imp) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .unwrap();
    assert!(imp.exact_count > 0);
    assert!(imp.equivalent_count > 0); // membrane PSHELL -> Solid2DPlaneStress

    let (_inp, exp) = AbaqusExporter
        .export_string(&case, &ExportOptions::default())
        .unwrap();
    assert!(exp.approximate_count >= 2); // multi-subcase mapped to sequential steps with OP=NEW
    assert!(!exp.lossless);
    for item in exp.items.iter().filter(|i| i.fidelity == deck::FidelityLevel::Approximate) {
        assert!(item.assumption.is_some());
        assert!(item.impact.is_some());
    }

    // Check internal constraint row kind classification.
    let cs = case.constraint_sets.values().next().unwrap();
    assert!(cs.rows.iter().all(|r| r.kind == ConstraintRowKind::Support));
}

#[test]
fn nastran_cord2s_sol106_ctetra10_cquad8_and_load_combination() {
    let bdf = "\
SOL 106
CEND
SUBCASE 1
  SPC = 1
  LOAD = 99
BEGIN BULK
CORD2S, 30, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, +S1
+S1, 1.0, 0.0, 0.0
$ (R=2, theta=90 deg, phi=90 deg) -> (0, 2, 0)
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 30, 2.0, 90.0, 0.0
GRID, 3, 30, 2.0, 90.0, 90.0
GRID, 4, 30, 2.0, 0.0, 0.0
GRID, 5, 0, 1.0, 0.0, 0.0
GRID, 6, 0, 1.0, 1.0, 0.0
GRID, 7, 0, 0.0, 1.0, 0.0
GRID, 8, 0, 0.0, 0.0, 1.0
GRID, 9, 0, 1.0, 0.0, 1.0
GRID, 10, 0, 0.0, 1.0, 1.0
CTETRA, 1, 1, 1, 2, 3, 4, 5, 6, +T1
+T1, 7, 8, 9, 10
PSOLID, 1, 1
MAT1, 1, 1.0+5, , 0.25
SPC, 1, 1, 123, 0.0
FORCE, 10, 4, 0, 10.0, 1.0, 0.0, 0.0
FORCE, 20, 4, 0, 5.0, 0.0, 1.0, 0.0
LOAD, 99, 2.0, 1.5, 10, 3.0, 20
ENDDATA
";
    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("import SOL 106 + CORD2S + CTETRA10 + LOAD");
    assert!(report.can_solve());
    assert!(report.mesh_quality.valid);
    assert_eq!(case.metadata.get("nastran.sol").map(String::as_str), Some("106"));

    // Verify spherical coordinates:
    let n2 = case.mesh.external_ids.internal_node_id(2).unwrap();
    let n3 = case.mesh.external_ids.internal_node_id(3).unwrap();
    let n4 = case.mesh.external_ids.internal_node_id(4).unwrap();
    assert!(approx_eq(case.mesh.coord(n2)[0], 2.0, 1e-12));
    assert!(approx_eq(case.mesh.coord(n2)[1], 0.0, 1e-12));
    assert!(approx_eq(case.mesh.coord(n3)[0], 0.0, 1e-12));
    assert!(approx_eq(case.mesh.coord(n3)[1], 2.0, 1e-12));
    assert!(approx_eq(case.mesh.coord(n4)[2], 2.0, 1e-12));

    // Verify LOAD 99 = 2.0 * (1.5 * 10 Fx + 3.0 * 5 Fy) = (30 Fx, 30 Fy)
    let ls = &case.load_sets[&99];
    assert!(ls
        .nodal_loads
        .iter()
        .any(|l| l.node == n4 && l.dof == DofKind::Tx && approx_eq(l.value, 30.0, 1e-12)));
    assert!(ls
        .nodal_loads
        .iter()
        .any(|l| l.node == n4 && l.dof == DofKind::Ty && approx_eq(l.value, 30.0, 1e-12)));
}

#[test]
fn abaqus_unsupported_physics_fail_closed_and_inp_to_bdf_roundtrip() {
    let inp_with_hyperelastic = "\
*NODE
1, 0., 0., 0.
2, 1., 0., 0.
3, 1., 1., 0.
4, 0., 1., 0.
*ELEMENT, TYPE=CPE4, ELSET=E1
1, 1, 2, 3, 4
*MATERIAL, NAME=M1
*ELASTIC
2.0e5, 0.3
*HYPERELASTIC, MOONEY-RIVLIN
100.0, 20.0, 0.01
*SOLID SECTION, ELSET=E1, MATERIAL=M1
*STEP
*STATIC
*BOUNDARY
1, 1, 2, 0.0
*CLOAD
2, 1, 50.0
*END STEP
";
    // Default Fail-Closed blocks *HYPERELASTIC
    let err = AbaqusImporter
        .import_str(inp_with_hyperelastic, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err, DeckError::UnsupportedPhysicsBlocked { count: 1, .. }));

    // Confirmed downgrade unlocks degraded CaseIR and exports cleanly to .bdf
    let opts = ImportOptions {
        downgrade_confirmations: vec![LossyDowngradeConfirmation::new(
            "*HYPERELASTIC",
            "Linear elastic envelope check",
        )],
        ..Default::default()
    };
    let (case, imp_rep) = AbaqusImporter.import_str(inp_with_hyperelastic, &opts).unwrap();
    assert!(!imp_rep.lossless);
    assert!(imp_rep.can_solve());
    assert_eq!(
        case.properties.values().next().unwrap().section,
        SectionSpec::Solid2DPlaneStrain
    );

    let (bdf_text, exp_rep) = NastranExporter
        .export_string(&case, &ExportOptions::default())
        .unwrap();
    // Plane strain -> NASTRAN PSHELL is explicitly flagged Approximate!
    assert!(!exp_rep.lossless);
    assert!(exp_rep.approximate_count >= 1);

    let (case_rt, imp_rt) = NastranImporter
        .import_str(&bdf_text, &ImportOptions::default())
        .unwrap();
    assert!(imp_rt.mesh_quality.valid);
    assert_eq!(case_rt.mesh.num_nodes(), 4);
    assert_eq!(case_rt.mesh.num_elements(), 1);
}

#[test]
fn nastran_case_control_output_requests_abbrevs_param_and_sol1() {
    let bdf = "\
SOL 1
CEND
TITL = Real World Case Control Test
SUBTI = Abbreviated Subtitle
ECHO = NONE
DISP(PLOT) = ALL
STRE(SORT1,REAL) = ALL
STRA(PLOT) = ALL
SPCF(PLOT) = ALL
SPCFORCE(PRINT) = ALL
MPCFORCE(PLOT) = ALL
OLOA(PLOT) = ALL
OLOAD(PRINT) = ALL
FORCE(PLOT) = ALL
ESE = ALL
GPFORCE(PLOT) = ALL
GPSTRESS(PLOT,PRINT) = ALL
STRFIELD(PLOT,PRINT) = ALL
GPSDCON(PLOT,PRINT) = ALL
ELSDCON(PLOT,PRINT) = ALL
GPKE = ALL
OUTPUT(POST)
SET 200 = ALL
SURFACE 100 SET 200 NORMAL X3
VOLUME 101 SET 200
PARAM,POST,1
PARAM,PRTMAXIM,YES
SUBCASE 1
  LABE = STATIC_CASE
  SPC = 1
  LOAD = 1
BEGIN BULK
PARAM,STR_CID,-2
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
CQUAD4,1,1,1,2,3,4
PSHELL,1,1,1.0
MAT1,1,2.0+5,,0.3
SPC1,1,12,1,4
FORCE,1,2,0,10.0,1.0,0.0,0.0
ENDDATA
";
    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("real-world Case Control / SOL 1 / PARAM,STR_CID should import cleanly");
    assert!(report.can_solve());
    assert!(report.lossless);
    assert_eq!(report.unsupported_physics_count, 0);
    assert!(report.ignored_non_physical_count >= 20);
    assert_eq!(case.name, "Real World Case Control Test");
    assert_eq!(
        case.metadata.get("nastran.param.STR_CID").map(String::as_str),
        Some("-2")
    );
    assert_eq!(
        case.metadata.get("nastran.param.POST").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        case.metadata
            .get("nastran.param.PRTMAXIM")
            .map(String::as_str),
        Some("YES")
    );

    // Physics-affecting Case Control PARAM (e.g., AUTOMSET) must STILL fail closed!
    let bdf_bad_param = bdf.replace("PARAM,POST,1", "PARAM,AUTOMSET,YES");
    let err = NastranImporter
        .import_str(&bdf_bad_param, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err, DeckError::UnsupportedPhysicsBlocked { count: 1, .. }));
}

#[test]
fn nastran_pshell_bending_mid2_supported_mid4_fail_closed_and_membrane_supported() {
    let bdf_bending = "\
SOL 101
CEND
SPC = 1
BEGIN BULK
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
CQUAD4,1,1,1,2,3,4
PSHELL,1,1,0.5,1,1.2,1,0.8333333333333334
MAT1,1,2.0+5,,0.3
SPC1,1,123456,1,4
ENDDATA
";
    // Bending PSHELL (MID2 > 0, MID3 > 0, MID4 blank) is now supported as 3D 6-DOF SectionSpec::Shell
    let (case_bend, rep_bend) = NastranImporter
        .import_str(bdf_bending, &ImportOptions::default())
        .unwrap();
    assert!(rep_bend.can_solve());
    assert!(rep_bend.lossless);
    assert_eq!(rep_bend.unsupported_physics_count, 0);
    use fem_ir::MaterialId;
    assert_eq!(
        case_bend.properties.values().next().unwrap().section,
        SectionSpec::Shell {
            thickness: 0.5,
            membrane_material_id: Some(MaterialId(1)),
            bending_material_id: Some(MaterialId(1)),
            bending_inertia_ratio: 1.2,
            shear_material_id: Some(MaterialId(1)),
            shear_thickness_ratio: 0.8333333333333334,
            coupling_material_id: None,
            z1: None,
            z2: None,
            k6rot: 100.0,
            z_offset: 0.0,
            nsm: 0.0,
        }
    );

    // Membrane-bending coupling PSHELL (MID4 > 0) now imports losslessly (Wave 6A)
    let bdf_mid4 = bdf_bending.replace(
        "PSHELL,1,1,0.5,1,1.2,1,0.8333333333333334",
        "PSHELL,1,1,0.5,1,1.0,1,0.8333333,0.0,+\n+,-0.25,0.25,1",
    );
    let (case_mid4, rep_mid4) = NastranImporter
        .import_str(&bdf_mid4, &ImportOptions::default())
        .unwrap();
    assert!(rep_mid4.can_solve());
    assert_eq!(rep_mid4.unsupported_physics_count, 0);
    assert_eq!(
        case_mid4.properties.values().next().unwrap().section,
        SectionSpec::Shell {
            thickness: 0.5,
            membrane_material_id: Some(MaterialId(1)),
            bending_material_id: Some(MaterialId(1)),
            bending_inertia_ratio: 1.0,
            shear_material_id: Some(MaterialId(1)),
            shear_thickness_ratio: 0.8333333,
            coupling_material_id: Some(MaterialId(1)),
            z1: Some(-0.25),
            z2: Some(0.25),
            k6rot: 100.0,
            z_offset: 0.0,
            nsm: 0.0,
        }
    );

    // Inspect mode (fail_on_unsupported_physics: false) reports can_solve == false for invalid
    // PSHELL specifying MID3 without bending MID2.
    let bdf_mid3_no_mid2 = bdf_bending.replace(
        "PSHELL,1,1,0.5,1,1.2,1,0.8333333333333334",
        "PSHELL,1,1,0.5,,,1,0.8333333",
    );
    let opts = ImportOptions {
        fail_on_unsupported_physics: false,
        ..Default::default()
    };
    let (_case, report) = NastranImporter.import_str(&bdf_mid3_no_mid2, &opts).unwrap();
    assert!(!report.can_solve());
    assert!(!report.lossless);
    assert_eq!(report.unsupported_physics_count, 1);

    // Pure membrane PSHELL (blank MID2/MID3/MID4) remains supported as Solid2DPlaneStress
    let bdf_membrane = bdf_bending.replace(
        "PSHELL,1,1,0.5,1,1.2,1,0.8333333333333334",
        "PSHELL,1,1,0.5",
    );
    let (case_mem, rep_mem) = NastranImporter
        .import_str(&bdf_membrane, &ImportOptions::default())
        .unwrap();
    assert!(rep_mem.can_solve());
    assert!(rep_mem.lossless);
    assert_eq!(
        case_mem.properties.values().next().unwrap().section,
        SectionSpec::Solid2DPlaneStress { thickness: 0.5 }
    );
}

#[test]
fn nastran_psolid_nondefault_integration_options_marked_approximate() {
    let bdf_reduced = "\
SOL 101
CEND
SPC = 1
BEGIN BULK
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
GRID,5,,0.,0.,1.
GRID,6,,1.,0.,1.
GRID,7,,1.,1.,1.
GRID,8,,0.,1.,1.
CHEXA,1,1,1,2,3,4,5,6,
,7,8
PSOLID,1,1,0,2,,REDUCED
MAT1,1,1.0+6,,0.25
SPC1,1,123,1,2,3,4
ENDDATA
";
    let (_case, report) = NastranImporter
        .import_str(bdf_reduced, &ImportOptions::default())
        .unwrap();
    assert!(report.can_solve());
    assert!(!report.lossless);
    assert_eq!(report.approximate_count, 1);
    assert!(report
        .items
        .iter()
        .any(|it| it.card_name == "PSOLID" && it.fidelity == deck::FidelityLevel::Approximate));

    // Default / FULL PSOLID stays Exact & lossless
    let bdf_full = bdf_reduced.replace("PSOLID,1,1,0,2,,REDUCED", "PSOLID,1,1,0,3,,FULL");
    let (_case_full, report_full) = NastranImporter
        .import_str(&bdf_full, &ImportOptions::default())
        .unwrap();
    assert!(report_full.can_solve());
    assert!(report_full.lossless);
    assert_eq!(report_full.approximate_count, 0);
}

#[test]
fn nastran_pload4_nonuniform_and_unsupported_sorl_or_2d_surface() {
    let bdf = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
MAT1,1,1.0+9,,0.0
PSOLID,1,1
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
GRID,5,,0.,0.,1.
GRID,6,,1.,0.,1.
GRID,7,,1.,1.,1.
GRID,8,,0.,1.,1.
CHEXA,1,1,1,2,3,4,5,6,
,7,8
SPC1,1,123,1,2,3,4
PLOAD4,1,1,0.0,0.0,80.0,80.0,5,7
ENDDATA
";
    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .unwrap();
    assert!(report.lossless);
    assert_eq!(report.approximate_count, 0);
    let ls = &case.load_sets[&1];
    assert!(ls.tractions.is_empty());
    assert_eq!(ls.varying_tractions.len(), 1);
    let vt = &ls.varying_tractions[0];
    assert_eq!(vt.face_idx, 1);
    assert_eq!(
        vt.corner_tractions,
        vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -80.0],
            [0.0, 0.0, -80.0],
        ]
    );

    // Shifted G1=6, G3=8 with rotated [P1..P4] = [0, 80, 80, 0] must yield identical corner tractions!
    let bdf_rot = bdf.replace(
        "PLOAD4,1,1,0.0,0.0,80.0,80.0,5,7",
        "PLOAD4,1,1,0.0,80.0,80.0,0.0,6,8",
    );
    let (case_rot, _) = NastranImporter
        .import_str(&bdf_rot, &ImportOptions::default())
        .unwrap();
    assert_eq!(
        case_rot.load_sets[&1].varying_tractions[0].corner_tractions,
        vt.corner_tractions
    );

    // Unsupported SORL=LINE must fail closed as UnsupportedPhysics
    let bdf_sorl = bdf.replace(
        "PLOAD4,1,1,0.0,0.0,80.0,80.0,5,7",
        "PLOAD4,1,1,0.0,0.0,80.0,80.0,5,7\n,0,0.,0.,1.,LINE",
    );
    let err = NastranImporter
        .import_str(&bdf_sorl, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err, DeckError::UnsupportedPhysicsBlocked { count: 1, .. }));

    // Out-of-plane surface PLOAD4 on 2D membrane CQUAD4 (no G1/G34) must fail closed
    let bdf_2d_surf = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
CQUAD4,1,1,1,2,3,4
PSHELL,1,1,1.0
MAT1,1,1.0+9,,0.0
SPC1,1,12,1,4
PLOAD4,1,1,0.0,0.0,80.0,80.0
ENDDATA
";
    let err_2d = NastranImporter
        .import_str(bdf_2d_surf, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err_2d, DeckError::UnsupportedPhysicsBlocked { count: 1, .. }));
}

#[test]
fn nastran_free_field_trailing_comma_continuation_without_leading_comma() {
    let bdf = "\
SOL 101
CEND
BEGIN BULK
PSOLID,1,1,0,2,
GRID           1            0.0     0.0     0.0
BSURF, 1,1050,1133,1146,1125,1143,1055,
1054,1002,1025,1077,1194,1157,1164,1131,
1106,1154,1440
ENDDATA
";
    let parsed = deck::nastran::lexer::lex_nastran(bdf, None, &ImportOptions::default()).unwrap();
    let names: Vec<&str> = parsed.bulk_cards.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, vec!["PSOLID", "GRID", "BSURF"]);
    let bsurf = &parsed.bulk_cards[2];
    assert_eq!(bsurf.fields.len(), 18);
    assert_eq!(bsurf.fields[0], "1");
    assert_eq!(bsurf.fields[7], "1054");
    assert_eq!(bsurf.fields[15], "1106");
    assert_eq!(bsurf.fields[17], "1440");
}

#[test]
fn nastran_rbe2_rotated_cd_master_and_slave_coefficients() {
    // Case A: Master GRID 5 at (0,0,1) with 45 deg CD=1, slave GRID 4 at (0,1,0) with CD=0.
    // Exact geometry from MYSTRAN `S30 node-surface coupling 1 rotated constraint.bdf`.
    let bdf_master_rot = "\
SOL 101
CEND
SPC = 1
BEGIN BULK
CORD2R, 1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, +C1
+C1, 0.7071067811865476, 0.7071067811865476, 0.0
GRID, 1, 0, 0.0, 0.0, 0.0, 0
GRID, 2, 0, 1.0, 0.0, 0.0, 0
GRID, 3, 0, 1.0, 1.0, 0.0, 0
GRID, 4, 0, 0.0, 1.0, 0.0, 0
GRID, 5, 0, 0.0, 0.0, 1.0, 1
CQUAD4, 1, 1, 1, 2, 3, 4
PSHELL, 1, 1, 1.0
MAT1, 1, 2.0+11, , 0.0
SPC, 1, 1, 123, 0.0
RBE2, 4, 5, 123, 4, 1, 2, 3
ENDDATA
";
    let (case_a, rep_a) = NastranImporter
        .import_str(bdf_master_rot, &ImportOptions::default())
        .expect("import rotated-CD RBE2");
    assert!(rep_a.can_solve());
    let n4 = case_a.mesh.external_ids.internal_node_id(4).unwrap();
    let n5 = case_a.mesh.external_ids.internal_node_id(5).unwrap();
    let cs_a = case_a.constraint_sets.values().next().unwrap();
    let s = std::f64::consts::FRAC_1_SQRT_2;

    // For slave node 4 (0,1,0, CD=0) and master node 5 (0,0,1, CD=1): r = (0, 1, -1).
    // e_m0 = (s, s, 0), e_m1 = (-s, s, 0), e_m2 = (0, 0, 1).
    // Tx row: +1*Tx(4) - s*Tx(5) + s*Ty(5) + s*Rx(5) + s*Ry(5) + 1*Rz(5) = 0
    let tx_row = cs_a
        .mpc_rows()
        .find(|r| {
            r.label.as_deref() == Some("RBE2:4")
                && r.terms.iter().any(|t| t.node == n4 && t.dof == DofKind::Tx)
        })
        .expect("RBE2 Tx row for GRID 4");
    let coeff = |node: NodeId, dof: DofKind| -> f64 {
        tx_row
            .terms
            .iter()
            .find(|t| t.node == node && t.dof == dof)
            .map(|t| t.coeff)
            .unwrap_or(0.0)
    };
    assert!(approx_eq(coeff(n4, DofKind::Tx), 1.0, 1e-12));
    assert!(approx_eq(coeff(n5, DofKind::Tx), -s, 1e-12));
    assert!(approx_eq(coeff(n5, DofKind::Ty), s, 1e-12));
    assert!(approx_eq(coeff(n5, DofKind::Tz), 0.0, 1e-15));
    assert!(approx_eq(coeff(n5, DofKind::Rx), s, 1e-12));
    assert!(approx_eq(coeff(n5, DofKind::Ry), s, 1e-12));
    assert!(approx_eq(coeff(n5, DofKind::Rz), 1.0, 1e-12));
    // Verify near-zero Tz term was omitted.
    assert!(!tx_row.terms.iter().any(|t| t.node == n5 && t.dof == DofKind::Tz));

    // Case B: BOTH master (CD=1, 45 deg about Z) and slave (CD=2, 90 deg about X) rotated, CM=123456.
    // Check that all 6 constraint rows hold with zero residual for arbitrary 6-DOF master motion!
    let bdf_both_rot = "\
SOL 101
CEND
SPC = 1
BEGIN BULK
CORD2R, 1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, +C1
+C1, 0.7071067811865476, 0.7071067811865476, 0.0
$ CD=2: A=(0,0,0), B=(0,-1,0) -> e3=(0,-1,0); C=(1,0,0) -> e2=e3 x AC=(0,0,1), e1=e2 x e3=(1,0,0)
CORD2R, 2, 0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, +C2
+C2, 1.0, 0.0, 0.0
GRID, 1, 0, 0.0, 0.0, 0.0, 0
GRID, 2, 0, 1.0, 0.0, 0.0, 0
GRID, 3, 0, 1.0, 1.0, 0.0, 0
GRID, 4, 0, 2.0, 3.0, -1.5, 2
GRID, 5, 0, -0.5, 1.0, 2.0, 1
CQUAD4, 1, 1, 1, 2, 3, 4
PSHELL, 1, 1, 1.0
MAT1, 1, 2.0+11, , 0.3
SPC, 1, 1, 123, 0.0
RBE2, 9, 5, 123456, 4
ENDDATA
";
    let (case_b, _) = NastranImporter
        .import_str(bdf_both_rot, &ImportOptions::default())
        .expect("import dual rotated-CD RBE2");
    let m_id = case_b.mesh.external_ids.internal_node_id(5).unwrap();
    let s_id = case_b.mesh.external_ids.internal_node_id(4).unwrap();
    let qm = case_b.mesh.frames[&FrameId(1)].basis_at(case_b.mesh.coord(m_id));
    let qs = case_b.mesh.frames[&FrameId(2)].basis_at(case_b.mesh.coord(s_id));
    let xm = case_b.mesh.coord(m_id);
    let xs = case_b.mesh.coord(s_id);
    let r = [xs[0] - xm[0], xs[1] - xm[1], xs[2] - xm[2]];

    // Arbitrary master local displacement & rotation:
    let u_m_loc = [0.13, -0.27, 0.41];
    let th_m_loc = [0.05, -0.08, 0.11];
    let to_glob = |q: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
        [
            v[0] * q[0][0] + v[1] * q[1][0] + v[2] * q[2][0],
            v[0] * q[0][1] + v[1] * q[1][1] + v[2] * q[2][1],
            v[0] * q[0][2] + v[1] * q[1][2] + v[2] * q[2][2],
        ]
    };
    let to_loc = |q: [[f64; 3]; 3], v: [f64; 3]| -> [f64; 3] {
        [
            q[0][0] * v[0] + q[0][1] * v[1] + q[0][2] * v[2],
            q[1][0] * v[0] + q[1][1] * v[1] + q[1][2] * v[2],
            q[2][0] * v[0] + q[2][1] * v[1] + q[2][2] * v[2],
        ]
    };
    let u_m_g = to_glob(qm, u_m_loc);
    let th_m_g = to_glob(qm, th_m_loc);
    // Rigid body: u_s_g = u_m_g + th_m_g x r, th_s_g = th_m_g
    let cross_th_r = [
        th_m_g[1] * r[2] - th_m_g[2] * r[1],
        th_m_g[2] * r[0] - th_m_g[0] * r[2],
        th_m_g[0] * r[1] - th_m_g[1] * r[0],
    ];
    let u_s_loc = to_loc(
        qs,
        [
            u_m_g[0] + cross_th_r[0],
            u_m_g[1] + cross_th_r[1],
            u_m_g[2] + cross_th_r[2],
        ],
    );
    let th_s_loc = to_loc(qs, th_m_g);

    let cs_b = case_b.constraint_sets.values().next().unwrap();
    let rbe_rows: Vec<_> = cs_b
        .mpc_rows()
        .filter(|row| row.label.as_deref() == Some("RBE2:9"))
        .collect();
    assert_eq!(rbe_rows.len(), 6);
    for row in rbe_rows {
        let mut res = 0.0;
        for t in &row.terms {
            assert!(t.coeff.abs() > 1e-15, "near-zero coeff should be dropped");
            let val = if t.node == m_id {
                match t.dof {
                    DofKind::Tx => u_m_loc[0],
                    DofKind::Ty => u_m_loc[1],
                    DofKind::Tz => u_m_loc[2],
                    DofKind::Rx => th_m_loc[0],
                    DofKind::Ry => th_m_loc[1],
                    DofKind::Rz => th_m_loc[2],
                    _ => 0.0,
                }
            } else {
                assert_eq!(t.node, s_id);
                match t.dof {
                    DofKind::Tx => u_s_loc[0],
                    DofKind::Ty => u_s_loc[1],
                    DofKind::Tz => u_s_loc[2],
                    DofKind::Rx => th_s_loc[0],
                    DofKind::Ry => th_s_loc[1],
                    DofKind::Rz => th_s_loc[2],
                    _ => 0.0,
                }
            };
            res += t.coeff * val;
        }
        assert!(
            res.abs() < 1e-12,
            "RBE2 kinematic residual too large ({res}) on row {:?}",
            row
        );
    }
}

#[test]
fn nastran_load_combo_preserves_shared_sid_direct_loads_and_rejects_self_cycle() {
    // Repro of MYSTRAN `NAS S30 multiple custom texts.bdf` pattern:
    // LOAD 1 references FORCE 2 AND four direct FORCE* cards ALSO carry SID=1.
    // Overall scale S=2.0 on LOAD 1 must scale FORCE 2 ONLY, preserving direct FORCE* 1 unscaled!
    let bdf = "\
SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 1.0, 0.0, 0.0
GRID, 3, 0, 1.0, 1.0, 0.0
GRID, 4, 0, 0.0, 1.0, 0.0
CQUAD4, 1, 1, 1, 2, 3, 4
PSHELL, 1, 1, 1.0
MAT1, 1, 2.0+2, , 0.0
SPC, 1, 1, 12, 0.0
FORCE, 2, 2, 0, 1.0, 1.0, 0.0, 0.0
LOAD, 1, 2.0, 1.5, 2
FORCE*                 1               3               0          1.0+00*
*                 0.0+00          2.5-01          0.0+00
FORCE*                 1               4               0          1.0+00*
*                 0.0+00          2.5-01          0.0+00
ENDDATA
";
    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("shared SID LOAD + direct FORCE* must merge cleanly");
    assert!(report.can_solve());
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("LOAD 1") && w.contains("shares SID")),
        "expected shared-SID diagnostic warning, got: {:?}",
        report.warnings
    );

    let ls = &case.load_sets[&1];
    let n2 = case.mesh.external_ids.internal_node_id(2).unwrap();
    let n3 = case.mesh.external_ids.internal_node_id(3).unwrap();
    let n4 = case.mesh.external_ids.internal_node_id(4).unwrap();
    let sum_dof = |node: NodeId, dof: DofKind| -> f64 {
        ls.nodal_loads
            .iter()
            .filter(|l| l.node == node && l.dof == dof)
            .map(|l| l.value)
            .sum()
    };
    // Scaled LOAD component: 2.0 * 1.5 * 1.0 = 3.0 on node 2 Tx
    assert!(approx_eq(sum_dof(n2, DofKind::Tx), 3.0, 1e-12));
    // Direct FORCE* 1 preserved unscaled: 0.25 on nodes 3 & 4 Ty
    assert!(approx_eq(sum_dof(n3, DofKind::Ty), 0.25, 1e-12));
    assert!(approx_eq(sum_dof(n4, DofKind::Ty), 0.25, 1e-12));

    // Self-referencing LOAD cycle MUST fail closed with DeckError::ParseError!
    let bdf_cycle = bdf.replace("LOAD, 1, 2.0, 1.5, 2", "LOAD, 1, 1.0, 1.0, 1");
    let err = NastranImporter
        .import_str(&bdf_cycle, &ImportOptions::default())
        .unwrap_err();
    assert!(
        matches!(err, DeckError::ParseError { ref message, .. } if message.contains("cycle")),
        "expected self-referencing LOAD cycle error, got: {err:?}"
    );
}

#[test]
fn empty_zero_node_or_zero_element_deck_rejected() {
    // 1. Empty NASTRAN diagnostic deck (d01001a.inp pattern: 0 nodes, 0 elements)
    let empty_bdf = "\
SOL 1
CEND
SUBTITLE = EMPTY DIAGNOSTIC DECK
ECHO = NONE
BEGIN BULK
ENDDATA
";
    let err = NastranImporter
        .import_str(empty_bdf, &ImportOptions::default())
        .unwrap_err();
    assert!(
        matches!(err, DeckError::InvalidModel(ref m) if m.contains("empty mesh")),
        "expected InvalidModel for 0-node/0-elem BDF, got: {err:?}"
    );

    // Inspect mode (`fail_on_unsupported_physics: false`) must STILL report can_solve=false & mesh_valid=false!
    let inspect_opts = ImportOptions {
        fail_on_unsupported_physics: false,
        ..Default::default()
    };
    let (_case, rep) = NastranImporter.import_str(empty_bdf, &inspect_opts).unwrap();
    assert!(!rep.can_solve());
    assert!(!rep.mesh_quality.valid);

    // 2. Nodes-only BDF (0 elements) also rejected!
    let nodes_only = "SOL 101\nCEND\nBEGIN BULK\nGRID, 1, 0, 0., 0., 0.\nENDDATA\n";
    let err2 = NastranImporter
        .import_str(nodes_only, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err2, DeckError::InvalidModel(_)));

    // 3. Empty Abaqus deck also rejected!
    let empty_inp = "*HEADING\nEmpty Abaqus Model\n";
    let err3 = AbaqusImporter
        .import_str(empty_inp, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err3, DeckError::InvalidModel(_)));

    // 4. `rdeck inspect` CLI on empty BDF MUST exit non-zero!
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_rdeck"));
    let empty_path = std::env::temp_dir().join(format!(
        "rustulation_empty_deck_{}.bdf",
        std::process::id()
    ));
    std::fs::write(&empty_path, empty_bdf).unwrap();
    let out = Command::new(&bin)
        .args(["inspect", empty_path.to_str().unwrap(), "--format", "bdf"])
        .output()
        .expect("run rdeck inspect on empty deck");
    let _ = std::fs::remove_file(&empty_path);
    assert!(
        !out.status.success(),
        "rdeck inspect must reject empty 0-node/0-elem deck"
    );
}

#[test]
fn nastran_m0_non_physical_case_control_debug_and_params_respect_fail_closed() {
    let bdf = "\
SOL 101
CEND
ACCELERATION = ALL
ACCE(PLOT) = ALL
VELOCITY = ALL
VELO(PRINT) = ALL
DISPLACEMENTS = ALL
MEFFMASS = ALL
MPFACTOR = ALL
OLOAD = ALL
MPCFORCES = ALL
MPCF = ALL
ESE = ALL
GPFORCE = ALL
GPFO = ALL
GPKE = ALL
MAXMIN = ALL
SDISPLACEMENT = ALL
SVELOCITY = ALL
SACCELERATION = ALL
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
DEBUG, 1, 0, 2, 0
PARAM, SOLLIB, BANDED
PARAM, SPARSTOR, SYM
PARAM, EQCHECK, 1
PARAM, BAILOUT, 0
PARAM, PRTDOF, 1
PARAM, PRTSTIFD, 1
PARAM, PRTPHIXA, 1
PARAM, PRTDLR, 1
PARAM, PRTCGLTM, 1
PARAM, PRTMASS, 1
PARAM, PRTBGPDT, 1
PARAM, PRTGOA, 1
PARAM, PRTDISP, 1
PARAM, PRTOUT, 1
PARAM, POST, -1
PARAM, POSTEXT, YES
PARAM, NEWSEQ, -1
PARAM, MAXRATIO, 1.0E7
PARAM, OGEOM, NO
PARAM, OUGCORD, BASIC
PARAM, GRDPNT, 0
PARAM, RCONDK, Y
PARAM, USETPRT, 0
GRID, 1, 0, 0.0, 0.0, 0.0
GRID, 2, 0, 1.0, 0.0, 0.0
GRID, 3, 0, 1.0, 1.0, 0.0
GRID, 4, 0, 0.0, 1.0, 0.0
CQUAD4, 1, 1, 1, 2, 3, 4
PSHELL, 1, 1, 1.0
MAT1, 1, 2.0+5, , 0.3
SPC1, 1, 12, 1, 4
FORCE, 1, 2, 0, 10.0, 1.0, 0.0, 0.0
ENDDATA
";
    let (_case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("verified M0 non-physical cards must pass cleanly");
    assert!(report.can_solve());
    assert!(report.lossless);
    assert_eq!(report.unsupported_physics_count, 0);
    assert!(report.ignored_non_physical_count >= 40);

    // PARAM,AUTOSPC,YES is now supported and propagates to CaseIR.auto_spc!
    let autospc_bdf = bdf.replace("PARAM, BAILOUT, 0", "PARAM, AUTOSPC, YES");
    let (autospc_case, autospc_rep) = NastranImporter
        .import_str(&autospc_bdf, &ImportOptions::default())
        .expect("PARAM,AUTOSPC,YES must import cleanly");
    assert!(autospc_rep.can_solve());
    assert_eq!(autospc_case.auto_spc, Some(true));

    // PARAM,WTMASS is now supported and propagates to CaseIR.wtmass!
    let wtmass_bdf = bdf.replace("PARAM, BAILOUT, 0", "PARAM, WTMASS, 0.00259");
    let (wtmass_case, wtmass_rep) = NastranImporter
        .import_str(&wtmass_bdf, &ImportOptions::default())
        .expect("PARAM,WTMASS must import cleanly");
    assert!(wtmass_rep.can_solve());
    assert!((wtmass_case.wtmass - 0.00259).abs() < 1e-12);

    // PARAM,COUPMASS is now supported and propagates to CaseIR.coupled_mass!
    let coupmass_bdf = bdf.replace("PARAM, BAILOUT, 0", "PARAM, COUPMASS, 1");
    let (coupmass_case, coupmass_rep) = NastranImporter
        .import_str(&coupmass_bdf, &ImportOptions::default())
        .expect("PARAM,COUPMASS,1 must import cleanly");
    assert!(coupmass_rep.can_solve());
    assert!(coupmass_case.coupled_mass);

    // Every unsupported physics-affecting PARAM — and negative BAILOUT (-1) — MUST remain Fail-Closed!
    for bad_param in [
        "PARAM, BAILOUT, -1",
        "PARAM, AUTOSPC, BOGUS",
        "PARAM, WTMASS, -1.0",
        "PARAM, QUAD4TYP, BOGUS",
        "PARAM, COUPMASS, BOGUS",
        "PARAM, ART_MASS, Y",
    ] {
        let mutated = bdf.replace("PARAM, BAILOUT, 0", bad_param);
        let err = NastranImporter
            .import_str(&mutated, &ImportOptions::default())
            .unwrap_err();
        assert!(
            matches!(err, DeckError::UnsupportedPhysicsBlocked { count: 1, .. }),
            "expected Fail-Closed UnsupportedPhysicsBlocked for `{bad_param}`, got: {err:?}"
        );
    }
}

#[test]
fn nastran_lexer_expands_8_column_tabs_and_embedded_float_whitespace() {
    // 1. Direct float parser checks for Fortran/NASTRAN embedded whitespace.
    assert!(approx_eq(parse_nastran_f64("10.4  +6").unwrap(), 10.4e6, 1.0));
    assert!(approx_eq(parse_nastran_f64("1.6  E7").unwrap(), 1.6e7, 1.0));
    assert!(approx_eq(parse_nastran_f64("12.5 E-6").unwrap(), 12.5e-6, 1e-18));
    assert!(approx_eq(parse_nastran_f64("- 1.0").unwrap(), -1.0, 1e-15));
    assert!(approx_eq(parse_nastran_f64("1.0 + 3").unwrap(), 1000.0, 1e-12));
    assert!(approx_eq(parse_nastran_f64(".2523 -3").unwrap(), 0.2523e-3, 1e-18));
    // Distinct space-separated numbers must STILL fail cleanly!
    assert!(parse_nastran_f64("1 2").is_err());
    assert!(parse_nastran_f64("0.0  0.0  0.0").is_err());

    // 2. Full BDF with 8-column tabs in GRID, CQUAD4, PSHELL, MAT1, SPC1, and leading-tab continuation!
    let bdf = concat!(
        "SOL 101\n",
        "CEND\n",
        "SPC = 10\n",
        "BEGIN BULK\n",
        "GRID     1               0.\t0.\t0.\n",
        "GRID     2               1.\t0.\t0.\n",
        "GRID     3               1.\t1.\t0.\n",
        "GRID     4              -0.\t1.\t0.\n",
        "CQUAD4\t 1\t 1\t 1\t 2\t 3\t 4\n",
        "PSHELL\t1\t1\t0.5\n",
        "MAT1     1      10.4  +6        .3\t0.01\n",
        "SPC1\t    10\t 12\t   1\t   4\n",
        "ENDDATA\n",
    );
    let (case, rep) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("tab-expanded BDF with embedded float spaces should parse cleanly");
    assert!(rep.can_solve());
    assert!(rep.mesh_quality.valid);
    assert_eq!(case.mesh.num_nodes(), 4);
    assert_eq!(case.mesh.num_elements(), 1);
    let mat = case.materials.values().next().unwrap();
    assert!(approx_eq(mat.params["E"], 10.4e6, 1.0));
    assert!(approx_eq(mat.params["nu"], 0.3, 1e-12));
    assert!(approx_eq(mat.params["rho"], 0.01, 1e-12));

    // Leading-tab continuation on a 10-node CTETRA (cols 0..8 blank after 8-col tab expansion).
    let bdf_tab_cont = concat!(
        "SOL 101\nCEND\nBEGIN BULK\n",
        "GRID    1               0.      0.      0.\n",
        "GRID    2               1.      0.      0.\n",
        "GRID    3               0.      1.      0.\n",
        "GRID    4               0.      0.      1.\n",
        "GRID    5               .5      0.      0.\n",
        "GRID    6               .5      .5      0.\n",
        "GRID    7               0.      .5      0.\n",
        "GRID    8               0.      0.      .5\n",
        "GRID    9               .5      0.      .5\n",
        "GRID    10              0.      .5      .5\n",
        "CTETRA  1       1       1       2       3       4       5       6\n",
        "\t7\t8\t9\t10\n",
        "PSOLID  1       1\n",
        "MAT1    1       1.6  E7         .35\n",
        "ENDDATA\n",
    );
    let (case_tet, rep_tet) = NastranImporter
        .import_str(bdf_tab_cont, &ImportOptions::default())
        .expect("leading-tab continuation line should assemble cleanly");
    assert!(rep_tet.mesh_quality.valid);
    assert_eq!(case_tet.mesh.blocks[0].cell_type, CellType::Tet10);
}

#[test]
fn nastran_thru_and_by_ranges_in_spc1_rbe2_pload4_and_case_set() {
    // Tests:
    // - Case Control `SET 10 = 1 THRU 12 BY 2`
    // - `SPC1` with packed single-field `"1 THRU 4"` AND `THRU ... BY 2`
    // - `RBE2` with `THRU ... BY 2`
    // - `PLOAD4` Format 2 (`THRU EID2`) on 3D solids (valid) and 2D shells (Fail-Closed, not PARSE_ERROR)
    let bdf = "\
SOL 101
CEND
SET 10 = 1 THRU 12 BY 2
SUBCASE 1
  SPC = 1
  LOAD = 1
SUBCASE 2
  SPC = 2
  LOAD = 1
BEGIN BULK
GRID,  1, 0, 0.0, 0.0, 0.0
GRID,  2, 0, 1.0, 0.0, 0.0
GRID,  3, 0, 1.0, 1.0, 0.0
GRID,  4, 0, 0.0, 1.0, 0.0
GRID,  5, 0, 0.0, 0.0, 1.0
GRID,  6, 0, 1.0, 0.0, 1.0
GRID,  7, 0, 1.0, 1.0, 1.0
GRID,  8, 0, 0.0, 1.0, 1.0
GRID,  9, 0, 2.0, 0.0, 0.0
GRID, 10, 0, 2.0, 1.0, 0.0
GRID, 11, 0, 2.0, 0.0, 1.0
GRID, 12, 0, 2.0, 1.0, 1.0
GRID, 99, 0, 1.5, 0.5, 1.5
CHEXA, 1, 1, 1, 2, 3, 4, 5, 6, +H1
+H1, 7, 8
CHEXA, 2, 1, 2, 9, 10, 3, 6, 11, +H2
+H2, 12, 7
PSOLID, 1, 1
MAT1, 1, 1.0+6, , 0.25
$ Packed single-field `1 THRU 4` (as in NASTRAN-95 t01341a.inp)
SPC1, 1, 123, 1 THRU 4
$ Multi-term THRU ... BY ... (nodes 1, 3, 5, 7 + single node 9)
SPC1, 2, 12, 1, THRU, 8, BY, 2, 9
$ RBE2 using THRU ... BY ... (slaves 6, 8, 10, 12)
RBE2, 50, 99, 123, 6, THRU, 12, BY, 2
$ PLOAD4 Format 2 THRU across CHEXA 1..=2
PLOAD4, 1, 1, 25.0, , , , THRU, 2
ENDDATA
";
    let (case, rep) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("THRU/BY in SPC1, RBE2, PLOAD4, and SET should parse cleanly");
    assert!(rep.can_solve());
    assert!(rep.mesh_quality.valid);

    let cases = match &case.analysis {
        AnalysisSequence::IndependentCases(v) => v,
        _ => panic!("expected IndependentCases"),
    };
    let cs1 = &case.constraint_sets[&cases[0].constraint_set_id.unwrap()];
    // SPC1 1: nodes 1..=4 * 3 DOFs = 12 support rows
    assert_eq!(cs1.support_rows().count(), 12);
    // RBE2 50: slaves {6, 8, 10, 12} * 3 DOFs = 12 MPC rows
    assert_eq!(cs1.mpc_rows().count(), 12);

    let cs2 = &case.constraint_sets[&cases[1].constraint_set_id.unwrap()];
    // SPC1 2: nodes {1, 3, 5, 7, 9} * 2 DOFs = 10 support rows
    assert_eq!(cs2.support_rows().count(), 10);

    // PLOAD4 Format 2 expanded to both CHEXA 1 and CHEXA 2 -> 2 surface tractions!
    assert_eq!(case.load_sets[&1].tractions.len(), 2);

    // PLOAD4 Format 2 THRU on 2D CQUAD4 must Fail-Closed as UnsupportedPhysics (NOT PARSE_ERROR!)
    let bdf_2d_thru = "\
SOL 101
CEND
LOAD = 1
BEGIN BULK
GRID, 1, 0, 0., 0., 0.
GRID, 2, 0, 1., 0., 0.
GRID, 3, 0, 1., 1., 0.
GRID, 4, 0, 0., 1., 0.
GRID, 5, 0, 2., 0., 0.
GRID, 6, 0, 2., 1., 0.
CQUAD4, 1, 1, 1, 2, 3, 4
CQUAD4, 2, 1, 2, 5, 6, 3
PSHELL, 1, 1, 1.0
MAT1, 1, 1.0+5, , 0.3
PLOAD4, 1, 1, 10.0, , , , THRU, 2
ENDDATA
";
    let err = NastranImporter
        .import_str(bdf_2d_thru, &ImportOptions::default())
        .unwrap_err();
    assert!(
        matches!(err, DeckError::UnsupportedPhysicsBlocked { count: 1, .. }),
        "expected Fail-Closed UnsupportedPhysicsBlocked for 2D PLOAD4 THRU, got: {err:?}"
    );
}

#[test]
fn nastran_single_constant_mat1_parses_and_fails_closed_for_continuum() {
    // 1. E-only MAT1 (MID=2) and G-only MAT1 (MID=3) NOT used by 2D/3D continuum -> parse cleanly without PARSE_ERROR!
    let bdf_ok = "\
SOL 101
CEND
BEGIN BULK
GRID, 1, 0, 0., 0., 0.
GRID, 2, 0, 1., 0., 0.
GRID, 3, 0, 1., 1., 0.
GRID, 4, 0, 0., 1., 0.
CQUAD4, 1, 1, 1, 2, 3, 4
PSHELL, 1, 1, 1.0
MAT1, 1, 2.0+5, , 0.3
MAT1, 2, 30.0+6
MAT1, 3, , 12.0+6
ENDDATA
";
    let (case, rep) = NastranImporter
        .import_str(bdf_ok, &ImportOptions::default())
        .expect("unused/1D single-constant MAT1 must parse without PARSE_ERROR");
    assert!(rep.can_solve());
    let m2 = &case.materials[&fem_ir::MaterialId(2)];
    assert!(approx_eq(m2.params["E"], 30.0e6, 1.0));
    assert!(!m2.params.contains_key("nu"), "must NOT fabricate nu for E-only MAT1");
    let m3 = &case.materials[&fem_ir::MaterialId(3)];
    assert!(approx_eq(m3.params["G"], 12.0e6, 1.0));
    assert!(!m3.params.contains_key("nu"), "must NOT fabricate nu for G-only MAT1");

    // 2. E-only MAT1 used by PSOLID -> MUST fail closed as UnsupportedPhysics (NOT PARSE_ERROR, NOT fabricated nu!)
    let bdf_solid_e_only = "\
SOL 101
CEND
BEGIN BULK
GRID, 1, 0, 0., 0., 0.
GRID, 2, 0, 1., 0., 0.
GRID, 3, 0, 0., 1., 0.
GRID, 4, 0, 0., 0., 1.
CTETRA, 1, 1, 1, 2, 3, 4
PSOLID, 1, 1
MAT1, 1, 30.0+6
ENDDATA
";
    let err_e = NastranImporter
        .import_str(bdf_solid_e_only, &ImportOptions::default())
        .unwrap_err();
    assert!(
        matches!(err_e, DeckError::UnsupportedPhysicsBlocked { count: 1, .. }),
        "expected UnsupportedPhysicsBlocked for E-only MAT1 on PSOLID, got: {err_e:?}"
    );

    // 3. G-only MAT1 used by PSHELL -> MUST fail closed as UnsupportedPhysics!
    let bdf_shell_g_only = bdf_ok.replace("PSHELL, 1, 1, 1.0", "PSHELL, 1, 3, 1.0");
    let err_g = NastranImporter
        .import_str(&bdf_shell_g_only, &ImportOptions::default())
        .unwrap_err();
    assert!(
        matches!(err_g, DeckError::UnsupportedPhysicsBlocked { count: 1, .. }),
        "expected UnsupportedPhysicsBlocked for G-only MAT1 on PSHELL, got: {err_g:?}"
    );
}

#[test]
fn nastran_omitted_midside_nodes_on_cquad8_and_ctetra() {
    // 1. 4-node CQUAD8 (all midside nodes omitted) maps cleanly to Quad4!
    let bdf_q8_4 = "\
SOL 101
CEND
BEGIN BULK
GRID, 1, 0, 0., 0., 0.
GRID, 2, 0, 1., 0., 0.
GRID, 3, 0, 1., 1., 0.
GRID, 4, 0, 0., 1., 0.
CQUAD8, 181, 1, 1, 2, 3, 4
PSHELL, 1, 1, 1.0
MAT1, 1, 2.0+5, , 0.3
ENDDATA
";
    let (case_q4, rep_q4) = NastranImporter
        .import_str(bdf_q8_4, &ImportOptions::default())
        .expect("4-node CQUAD8 must map cleanly to Quad4");
    assert!(rep_q4.can_solve());
    assert!(rep_q4.mesh_quality.valid);
    assert_eq!(case_q4.mesh.blocks[0].cell_type, CellType::Quad4);

    // 2. 7-node CQUAD8 (partially omitted midside node) -> Fail-Closed UnsupportedPhysics (NOT PARSE_ERROR!)
    let bdf_q8_7 = "\
SOL 101
CEND
BEGIN BULK
GRID, 1, 0, 0., 0., 0.
GRID, 2, 0, 1., 0., 0.
GRID, 3, 0, 1., 1., 0.
GRID, 4, 0, 0., 1., 0.
GRID, 5, 0, 0.5, 0., 0.
GRID, 7, 0, 0.5, 1., 0.
GRID, 8, 0, 0., 0.5, 0.
CQUAD8, 2, 1, 1, 2, 3, 4, 5, , +Q8
+Q8, 7, 8
PSHELL, 1, 1, 1.0
MAT1, 1, 2.0+5, , 0.3
ENDDATA
";
    let err_q8_7 = NastranImporter
        .import_str(bdf_q8_7, &ImportOptions::default())
        .unwrap_err();
    assert!(
        matches!(err_q8_7, DeckError::UnsupportedPhysicsBlocked { count: 1, .. }),
        "expected Fail-Closed UnsupportedPhysicsBlocked for 7-node CQUAD8, got: {err_q8_7:?}"
    );

    // 3. 9-node CTETRA (partially omitted midside node) -> Fail-Closed UnsupportedPhysics (NOT PARSE_ERROR!)
    let bdf_tet9 = "\
SOL 101
CEND
BEGIN BULK
GRID, 1, 0, 0., 0., 0.
GRID, 2, 0, 1., 0., 0.
GRID, 3, 0, 0., 1., 0.
GRID, 4, 0, 0., 0., 1.
GRID, 5, 0, .5, 0., 0.
GRID, 6, 0, .5, .5, 0.
GRID, 8, 0, 0., 0., .5
GRID, 9, 0, .5, 0., .5
GRID, 10, 0, 0., .5, .5
CTETRA, 646, 1, 1, 2, 3, 4, 5, 6, +T1
+T1, , 8, 9, 10
PSOLID, 1, 1
MAT1, 1, 2.0+5, , 0.3
ENDDATA
";
    let err_tet9 = NastranImporter
        .import_str(bdf_tet9, &ImportOptions::default())
        .unwrap_err();
    assert!(
        matches!(err_tet9, DeckError::UnsupportedPhysicsBlocked { count: 1, .. }),
        "expected Fail-Closed UnsupportedPhysicsBlocked for 9-node CTETRA, got: {err_tet9:?}"
    );
}

#[test]
fn nastran_psolid_formulation_selection_and_abaqus_c3d8i_roundtrip() {
    use fem_ir::Solid3DFormulation;

    let make_bdf = |psolid_line: &str| {
        format!(
            "\
SOL 101
CEND
SPC = 1
BEGIN BULK
MAT1,1,3.0+7,,0.3
{psolid_line}
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
GRID,5,,0.,0.,2.
GRID,6,,1.,0.,2.
GRID,7,,1.,1.,2.
GRID,8,,0.,1.,2.
CHEXA,1,1,1,2,3,4,5,6,
,7,8
SPC1,1,123,1,2,3,4
ENDDATA
"
        )
    };

    // 1. Blank IN + blank ISOP (MSC NASTRAN default) -> Eas21, Exact & lossless
    let (case_def, rep_def) = NastranImporter
        .import_str(&make_bdf("PSOLID,1,1"), &ImportOptions::default())
        .unwrap();
    assert!(rep_def.lossless);
    assert_eq!(case_def.mesh.blocks[0].solid3d_formulation, Solid3DFormulation::Eas21);

    // 2. IN=BUBBLE, ISOP=FULL -> IncompatibleBubble (Wilson-Taylor QM6-3D), Exact & lossless
    let (case_bub, rep_bub) = NastranImporter
        .import_str(&make_bdf("PSOLID,1,1,0,BUBBLE,,FULL"), &ImportOptions::default())
        .unwrap();
    assert!(rep_bub.lossless);
    assert_eq!(
        case_bub.mesh.blocks[0].solid3d_formulation,
        Solid3DFormulation::IncompatibleBubble
    );

    // 3. MYSTRAN IN=2, ISOP=1 (and IN=3, ISOP=FULL) -> Standard, Exact & lossless
    let (case_m2, rep_m2) = NastranImporter
        .import_str(
            &make_bdf("PSOLID         1       1       0       2               1"),
            &ImportOptions::default(),
        )
        .unwrap();
    assert!(rep_m2.lossless);
    assert_eq!(case_m2.mesh.blocks[0].solid3d_formulation, Solid3DFormulation::Standard);

    // 4. NASTRAN round-trip preserves all three formulations losslessly!
    for (src_case, expected_form) in [
        (&case_def, Solid3DFormulation::Eas21),
        (&case_bub, Solid3DFormulation::IncompatibleBubble),
        (&case_m2, Solid3DFormulation::Standard),
    ] {
        let (bdf_out, exp_rep) = NastranExporter
            .export_string(src_case, &ExportOptions::default())
            .unwrap();
        assert_eq!(exp_rep.unsupported_physics_count, 0);
        let (reimp, reimp_rep) = NastranImporter
            .import_str(&bdf_out, &ImportOptions::default())
            .unwrap();
        assert!(reimp_rep.lossless);
        assert_eq!(reimp.mesh.blocks[0].solid3d_formulation, expected_form);
    }

    // 5. Abaqus C3D8I imports losslessly as IncompatibleBubble and round-trips as C3D8I!
    let (inp_bub, exp_inp_rep) = AbaqusExporter
        .export_string(&case_bub, &ExportOptions::default())
        .unwrap();
    assert!(exp_inp_rep.unsupported_physics_count == 0);
    assert!(inp_bub.contains("*ELEMENT, TYPE=C3D8I"));
    let (reimp_inp, reimp_inp_rep) = AbaqusImporter
        .import_str(&inp_bub, &ImportOptions::default())
        .unwrap();
    assert!(reimp_inp_rep.lossless);
    assert_eq!(
        reimp_inp.mesh.blocks[0].solid3d_formulation,
        Solid3DFormulation::IncompatibleBubble
    );
}

#[test]
fn nastran_cquadr_ctriar_resvec_no_lines_mdlprm_and_non_utf8_comments() {
    use fem_ir::SectionSpec;

    // 1. CQUADR + CTRIAR + RESVEC=NO + LINES + MDLPRM,HDF5,1 + multi-line SET continuation,
    // even when PARAM,K6ROT,0.0 is set (CQUADR/CTRIAR must preserve active drilling stiffness).
    let bdf = "\
SOL 103
CEND
LINES = 999999
RESVEC = NO
SET 1 = 1 THRU 4,
  5 THRU 6
SUBCASE 1
  SPC = 1
  METHOD = 1
BEGIN BULK
MDLPRM, HDF5, 1
PARAM, K6ROT, 0.0
PARAM, RESVEC, NO
EIGRL, 1, , , 5
MAT1, 1, 7.0+10, , 0.33, 2700.0
PSHELL, 1, 1, 0.01, 1, , 1
GRID, 1, 0, 0., 0., 0.
GRID, 2, 0, 1., 0., 0.
GRID, 3, 0, 1., 1., 0.
GRID, 4, 0, 0., 1., 0.
GRID, 5, 0, 2., 0., 0.
CQUADR, 1, 1, 1, 2, 3, 4
CTRIAR, 2, 1, 2, 5, 3
SPC1, 1, 123456, 1, 4
ENDDATA
";
    let (case, rep) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("CQUADR/CTRIAR/RESVEC=NO/LINES/MDLPRM,HDF5/SET-cont must import cleanly");
    assert!(rep.can_solve());
    assert_eq!(case.mesh.num_elements(), 2);
    for prop in case.properties.values() {
        if let SectionSpec::Shell { k6rot, .. } = prop.section {
            assert!(
                k6rot >= 100.0,
                "CQUADR/CTRIAR must keep active drilling stiffness even under PARAM,K6ROT,0.0, got {k6rot}"
            );
        }
    }

    // 2. Active RESVEC=YES and physics-affecting MDLPRM must remain Fail-Closed!
    let bdf_resvec_yes = bdf.replace("RESVEC = NO", "RESVEC = YES");
    let err_rv = NastranImporter
        .import_str(&bdf_resvec_yes, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err_rv, DeckError::UnsupportedPhysicsBlocked { .. }));

    let bdf_mdlprm_phys = bdf.replace("MDLPRM, HDF5, 1", "MDLPRM, OFFDEF, LROFF");
    let err_mp = NastranImporter
        .import_str(&bdf_mdlprm_phys, &ImportOptions::default())
        .unwrap_err();
    assert!(matches!(err_mp, DeckError::UnsupportedPhysicsBlocked { .. }));

    // 3. Non-UTF8 byte in comment line (like Femap Windows-1255/1252 paths in MODEL-0012.dat)
    // must load cleanly via import_path without failing UTF-8 decoding.
    let tmp_path = std::env::temp_dir().join("rustulation_non_utf8_comment_test.bdf");
    let mut raw_bytes = b"SOL 101\nCEND\nSPC = 1\nBEGIN BULK\n$ Output To: C:\\Users\\Test\\".to_vec();
    raw_bytes.extend_from_slice(&[0xE9, 0xF0, 0xFF]); // invalid UTF-8 bytes inside comment
    raw_bytes.extend_from_slice(
        b"\\out\\\nMAT1,1,2.0+5,,0.3\nPSHELL,1,1,0.1,1,,1\nGRID,1,,0.,0.,0.\nGRID,2,,1.,0.,0.\nGRID,3,,1.,1.,0.\nGRID,4,,0.,1.,0.\nCQUADR,1,1,1,2,3,4\nSPC1,1,123456,1,4\nENDDATA\n",
    );
    std::fs::write(&tmp_path, &raw_bytes).unwrap();
    let (case_path, rep_path) = NastranImporter
        .import_path(&tmp_path, &ImportOptions::default())
        .expect("non-UTF8 comment bytes must not fail BDF import_path");
    let _ = std::fs::remove_file(&tmp_path);
    assert!(rep_path.can_solve());
    assert_eq!(case_path.mesh.num_elements(), 1);
}

#[test]
fn nastran_bctable_glued_tie_and_abaqus_dynamic() {
    // 1. MSC NASTRAN BCONTACT + BSURF + BCBODY + BCTABLE(IGLUE=1) maps to TieConstraintSpec
    let bdf = "\
SOL 101
CEND
BCONTACT = 5
SPC = 1
LOAD = 1
BEGIN BULK
MAT1, 1, 2.1+5, , 0.3
PSOLID, 1, 1
PSHELL, 2, 1, 0.5, 1, , 1
GRID, 1, 0, 0., 0., 0.
GRID, 2, 0, 1., 0., 0.
GRID, 3, 0, 0., 1., 0.
GRID, 4, 0, 0., 0., 1.
GRID, 5, 0, 1.05, 0., 0.
GRID, 6, 0, 2.05, 0., 0.
GRID, 7, 0, 2.05, 1., 0.
GRID, 8, 0, 1.05, 1., 0.
CTETRA, 10, 1, 1, 2, 3, 4
CQUAD4, 20, 2, 5, 6, 7, 8
SPC1, 1, 123, 1, 3, 4
FORCE, 1, 6, 0, 10.0, 0.0, 1.0, 0.0
BSURF, 1, 10
BSURF, 3, 20
BCBODY, 2, 3D, DEFORM, 1, 0, 0.0
BCBODY, 4, 3D, DEFORM, 3, 0, 0.0
BCTABLE        5                       1
        SLAVE          2     0.5                               1
        MASTERS        4
ENDDATA
";
    let (case, rep) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("BCONTACT/BCTABLE glued contact must import cleanly");
    assert!(rep.can_solve());
    assert_eq!(case.tie_specs().len(), 1);
    assert_eq!(case.tie_specs()[0].position_tolerance, Some(0.5));

    // 2. Abaqus *DYNAMIC step maps to DirectTransient109 (linear) with TstepSpec
    let inp = "\
*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
*ELEMENT, TYPE=CPS4, ELSET=EALL
1, 1, 2, 3, 4
*MATERIAL, NAME=STEEL
*ELASTIC
210e9, 0.3
*DENSITY
7800.0
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
0.01
*STEP
*DYNAMIC
1e-3, 5e-3
*BOUNDARY
1, 1, 2
4, 1, 2
*CLOAD
2, 1, 100.0
*END STEP
";
    let (acase, arep) = AbaqusImporter
        .import_str(inp, &ImportOptions::default())
        .expect("Abaqus *DYNAMIC must import cleanly");
    assert!(arep.can_solve());
    assert_eq!(acase.sol_type, fem_ir::SolutionType::DirectTransient109);
    assert_eq!(acase.tsteps.get(&1).map(|t| t.total_steps()), Some(5));
}


