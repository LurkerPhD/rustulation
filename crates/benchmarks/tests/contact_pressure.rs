//! Pressure/overclosure is stiffness per unit area, unlike a nodal spring.
use control::FemNonlinearEvaluator;
use deck::{import_deck_str, DeckFormat, ImportOptions};
use kernel::data_plane::MatrixStorage;
use kits::variational::{DofKind, NodeId};
use plugin_fem::FemAssembler;
use plugin_solvers::NonlinearEvaluator;

const CONTACT: &str = r#"*NODE
1,0,0,0
2,2,0,0
3,2,3,0
4,0,3,0
5,0,0,1
6,2,0,1
7,2,3,1
8,0,3,1
9,0,0,1
10,2,0,1
11,2,3,1
12,0,3,1
13,0,0,2
14,2,0,2
15,2,3,2
16,0,3,2
*ELEMENT,TYPE=C3D8,ELSET=ALL
1,1,2,3,4,5,6,7,8
2,9,10,11,12,13,14,15,16
*MATERIAL,NAME=M
*ELASTIC
1000,0.25
*SOLID SECTION,ELSET=ALL,MATERIAL=M
*SURFACE,NAME=LOWER
1,S2
*SURFACE,NAME=UPPER
2,S1
*CONTACT PAIR,INTERACTION=I,TYPE=SURFACE TO SURFACE
UPPER,LOWER
*SURFACE INTERACTION,NAME=I
*SURFACE BEHAVIOR,PRESSURE-OVERCLOSURE=LINEAR
100.
*STEP
*STATIC
*CLOAD
13,3,-1.
*END STEP
"#;

#[test]
fn pressure_law_integrates_area_and_opening_clears_contact_tangent() {
    let (mut case, _) =
        import_deck_str(DeckFormat::AbaqusInp, CONTACT, &ImportOptions::default()).unwrap();
    let pair = &case.contact_pairs[0];
    assert_eq!(pair.slave_areas.len(), 4);
    for area in &pair.slave_areas {
        assert!((area - 1.5).abs() < 1e-13);
    }
    let layout = FemAssembler::build_dof_layout_for_case(&case, None).unwrap();
    let mut translation = vec![0.0; layout.num_dofs()];
    for i in 9..=16 {
        let node = case.mesh.external_ids.internal_node_id(i).unwrap();
        translation[layout.node_dof(node, DofKind::Tz).unwrap()] = 1.0;
    }
    let sum = |force: &[f64]| -> f64 { translation.iter().zip(force).map(|(u, f)| u * f).sum() };

    // Upper body translates rigidly. Its elastic force and tangent in the
    // translation direction vanish. Contact alone contributes K A Δu.
    for storage in [MatrixStorage::General, MatrixStorage::SymmetricLower] {
        let ev = FemNonlinearEvaluator::build(&case, None, storage, true, false).unwrap();
        let state = ev.initial_committed_state().unwrap();
        let mut pattern = None;
        for dz in [-0.02, 0.03, -0.01] {
            let u: Vec<_> = translation.iter().map(|v| v * dz).collect();
            let trial = ev.evaluate_trial(&state, &u, 1.0, true).unwrap();
            let k = trial.tangent.unwrap();
            if let Some(p) = &pattern {
                assert_eq!(&k.pattern(), p);
            }
            pattern = Some(k.pattern());
            let mut derivative = vec![0.0; layout.num_dofs()];
            k.spmv(&translation, &mut derivative).unwrap();
            let stiffness = if dz < 0.0 { 600.0 } else { 0.0 };
            assert!((sum(&derivative) - stiffness).abs() < 1e-10);
            assert!((sum(&trial.f_int) - dz * stiffness).abs() < 1e-11);
            let reaction: f64 = (0..16)
                .map(|i| trial.f_int[layout.node_dof(NodeId(i), DofKind::Tz).unwrap()])
                .sum();
            assert!(reaction.abs() < 1e-11);
            let recovered = ev.recover_fields(&state, &u, 1.0).unwrap();
            assert!((recovered.contact_total_normal_force + dz * stiffness).abs() < 1e-11);
        }
    }
    case.contact_pairs[0].slave_areas.pop();
    assert!(case.validate().is_err());
}
