//! Physical transition tests for sequential Abaqus static steps.
use control::{run_sol106_incremental, Sol106Config};
use deck::{import_deck_str, DeckFormat, ImportOptions};
use kernel::session::CancellationToken;
use kits::variational::CaseIR;

const PLATE: &str = "*NODE,NSET=ALL
1,0,0
2,1,0
3,1,1
4,0,1
*ELEMENT,TYPE=CPS4,ELSET=E
1,1,2,3,4
*MATERIAL,NAME=M
*ELASTIC
1000.,0.
*SOLID SECTION,ELSET=E,MATERIAL=M
1.
";

fn model(steps: &str) -> CaseIR {
    let deck = format!("{PLATE}{steps}");
    import_deck_str(DeckFormat::AbaqusInp, &deck, &ImportOptions::default())
        .unwrap()
        .0
}

#[test]
fn released_support_ramps_its_reaction_while_new_support_starts_at_old_displacement() {
    let case = model(
        "*STEP
*STATIC
*BOUNDARY
1,1,2
2,2,2
4,1,1
2,1,1,0.02
3,1,1,0.02
*CLOAD
3,2,5.
4,2,5.
*END STEP
*STEP
*STATIC
*BOUNDARY,OP=NEW
1,1,2
2,2,2
4,1,1
3,2,2,0.03
4,2,2,0.03
*END STEP
",
    );
    // nu=0. The first step develops 20 units of x reaction and y extension 0.01.
    // The x reaction falls to 10 and y displacement rises to 0.02 at mid-step.
    for (factor, expected_x, expected_y) in [(0.5, 0.01, 0.02), (1.0, 0.0, 0.03)] {
        let config = Sol106Config {
            load_targets: vec![factor],
            ..Default::default()
        };
        let result = run_sol106_incremental(&case, &config, 1, &CancellationToken::new()).unwrap();
        assert_eq!(result.executed_steps, [1, 2]);
        let displacement = result.fields.displacement.as_f64_slice().unwrap();
        assert!((displacement[6] - expected_x).abs() < 1e-12);
        assert!((displacement[7] - expected_y).abs() < 1e-12);
        assert!(result.fields.equilibrium.force_error < 1e-12);
    }
}

#[test]
fn identical_temperature_fields_are_inert_but_thermal_changes_fail_closed() {
    let solve = |temperature: &str| {
        let case = model(&format!(
            "*BOUNDARY
1,1,2
2,2,2
4,1,1
*INITIAL CONDITIONS,TYPE=TEMPERATURE
ALL,293.
*STEP,NLGEOM
*STATIC
{temperature}*CLOAD
3,2,5.
4,2,5.
*END STEP
"
        ));
        run_sol106_incremental(
            &case,
            &Sol106Config::default(),
            1,
            &CancellationToken::new(),
        )
    };
    let reference = solve("").unwrap();
    let same = solve("*TEMPERATURE\nALL,293.\n").unwrap();
    assert_eq!(
        same.fields.displacement.as_f64_slice().unwrap(),
        reference.fields.displacement.as_f64_slice().unwrap()
    );
    for temperature in ["*TEMPERATURE\nALL,293.00000001\n", "*TEMPERATURE\n1,293.\n"] {
        assert!(solve(temperature)
            .unwrap_err()
            .message
            .contains("temperature"));
    }
}

#[test]
fn surface_pair_discretization_change_is_reported() {
    let input = format!(
        "{PLATE}*SURFACE,TYPE=ELEMENT,NAME=TOP
1,S3
*SURFACE,TYPE=ELEMENT,NAME=BOTTOM
1,S1
*CONTACT PAIR,INTERACTION=INT,TYPE=SURFACE TO SURFACE
TOP,BOTTOM
*SURFACE INTERACTION,NAME=INT
*SURFACE BEHAVIOR,PRESSURE-OVERCLOSURE=LINEAR
1.E6
*STEP
*STATIC
*END STEP
"
    );
    let (_, report) =
        import_deck_str(DeckFormat::AbaqusInp, &input, &ImportOptions::default()).unwrap();
    let pair = report
        .items
        .iter()
        .find(|item| item.card_name == "*CONTACT PAIR")
        .unwrap();
    assert_eq!(pair.fidelity, deck::FidelityLevel::Approximate);
    assert!(!report.lossless);
}

#[test]
fn quadratic_master_edge_transfers_contact_load_to_its_midpoint() {
    use kits::variational::{DofKind, DofLayoutBuilder, NodeId};
    use plugin_fem::{assemble_contact_contributions, ContactState};

    let deck = "*NODE
1,0,0
2,1,0
3,1,1
4,0,1
5,0.5,0
6,1,0.5
7,0.5,1
8,0,0.5
9,0.5,1
*ELEMENT,TYPE=CPS8,ELSET=E
1,1,2,3,4,5,6,7,8
*MATERIAL,NAME=M
*ELASTIC
1000.,0.
*SOLID SECTION,ELSET=E,MATERIAL=M
1.
*NSET,NSET=TIP
9
*SURFACE,TYPE=ELEMENT,NAME=TOP
1,S3
*CONTACT PAIR,INTERACTION=INT,TYPE=NODE TO SURFACE
TIP,TOP
*SURFACE INTERACTION,NAME=INT
*SURFACE BEHAVIOR,PRESSURE-OVERCLOSURE=LINEAR
1000.
*STEP
*STATIC
*END STEP
";
    let case = import_deck_str(DeckFormat::AbaqusInp, deck, &ImportOptions::default())
        .unwrap()
        .0;
    let mut builder = DofLayoutBuilder::new();
    for n in 0..case.mesh.num_nodes() {
        builder.activate_node_dofs(NodeId(n), &[DofKind::Tx, DofKind::Ty]);
    }
    let layout = builder.build_serial();
    let ty = |id| {
        layout
            .node_dof(
                case.mesh.external_ids.internal_node_id(id).unwrap(),
                DofKind::Ty,
            )
            .unwrap()
    };
    let mut u = vec![0.0; layout.num_dofs()];
    u[ty(9)] = -0.01;
    let mut force = vec![0.0; layout.num_dofs()];
    let state = ContactState::initial_for_case(&case, layout.num_dofs());
    let contact =
        assemble_contact_contributions(&case, &layout, &u, &state, None, &mut force).unwrap();
    assert_eq!(contact.active_count, 1);
    assert!((force[ty(9)] + 10.).abs() < 1e-12);
    assert!((force[ty(7)] - 10.).abs() < 1e-12);
    assert_eq!(force[ty(3)], 0.);
    assert_eq!(force[ty(4)], 0.);
}
