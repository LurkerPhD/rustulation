//! Independent kinematic and energy checks for explicitly requested MITC4+.
use kits::variational::Quad4Formulation;
use plugin_fem::shell::{
    quad4_shell_geometry, quad4_shell_recover, quad4_shell_stiffness, quad4_shell_thermal_loads,
    ShellConstitutive, ShellElemThermal,
};

/// Unit extensional stiffness, zero Poisson ratio. Suppress drilling so
/// the energy check measures only membrane and plate contributions.
fn material() -> ShellConstitutive {
    let c = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.5]];
    ShellConstitutive {
        thickness: 1.0,
        has_membrane: true,
        has_bending: true,
        has_coupling: false,
        is_composite: false,
        c_m: c,
        d_m: c,
        c_b: c,
        d_b: c.map(|row| row.map(|x| x / 12.0)),
        d_mb: [[0.0; 3]; 3],
        d_s: Some([[5.0 / 12.0, 0.0], [0.0, 5.0 / 12.0]]),
        a_alpha: [1.0, 1.0, 0.0],
        b_alpha: [0.0; 3],
        d_alpha: [0.0; 3],
        n_th_tref_offset: [0.0; 3],
        m_th_tref_offset: [0.0; 3],
        alpha_m: [1.0, 1.0, 0.0],
        alpha_b: [0.0; 3],
        tref_m: 0.0,
        tref_b: 0.0,
        g_ref: 0.5,
        k6rot: 0.0,
        z1: -0.5,
        z2: 0.5,
        z_offset: 0.0,
        quad4_formulation: Quad4Formulation::Mitc4Plus2017,
    }
}

#[test]
fn pure_in_plane_bending_has_no_parasitic_shear_at_any_aspect_ratio() {
    for length in [1., 2., 5., 10.] {
        let nodes = [
            [0., -0.5, 0.],
            [length, -0.5, 0.],
            [length, 0.5, 0.],
            [0., 0.5, 0.],
        ];
        let geom = quad4_shell_geometry(&nodes, None, None).unwrap();
        let mut u = [0.0; 24];
        // Unit-curvature Euler-Bernoulli field sampled at the four grid points.
        for (i, [x, y, _]) in nodes.into_iter().enumerate() {
            u[6 * i] = -x * y;
            u[6 * i + 1] = 0.5 * x * x;
            u[6 * i + 5] = x;
        }
        let (f, points, strains, _) = quad4_shell_recover(&geom, &material(), &u);
        for (p, e) in points.iter().zip(strains) {
            assert!((e.0[0] + p[1]).abs() < 1e-12);
            assert!(e.0[1].abs() < 1e-12 && e.0[3].abs() < 1e-12);
        }
        let twice_energy = f.iter().zip(u).map(|(f, u)| f * u).sum::<f64>();
        assert!((twice_energy - length / 12.).abs() < 1e-11);
    }
}

#[test]
fn saddle_warp_contributes_to_membrane_and_thermal_virtual_work() {
    // z = h*r*s, w = r*s. All four edges extend by h to first order and
    // centre shear vanishes. The assumed metric strain is isotropic.
    let h = 0.1;
    let nodes = [[-1., -1., h], [1., -1., -h], [1., 1., h], [-1., 1., -h]];
    let geom = quad4_shell_geometry(&nodes, None, None).unwrap();
    let mat = material();
    let mut u = [0.0; 24];
    for (i, [r, s, _]) in nodes.into_iter().enumerate() {
        u[6 * i + 2] = r * s;
    }
    let (_, _, strains, _) = quad4_shell_recover(&geom, &mat, &u);
    for e in strains {
        assert!((e.0[0] - h).abs() < 1e-12 && (e.0[1] - h).abs() < 1e-12);
        assert!(e.0[3].abs() < 1e-12);
    }
    let thermal = ShellElemThermal {
        t_nodes: Some([1.; 4]),
        t_init_nodes: None,
        tempp1: None,
    };
    let f = quad4_shell_thermal_loads(&geom, &mat, &thermal);
    let work = f.iter().zip(u).map(|(f, u)| f * u).sum::<f64>();
    assert!((work - 8. * h).abs() < 1e-12);
}

#[test]
fn warped_skew_element_preserves_rigid_rotations_and_cyclic_invariance() {
    let nodes = [
        [-1., -1., 0.15],
        [1., -1., -0.1],
        [1.3, 1.2, 0.1],
        [-0.9, 1.6, -0.2],
    ];
    let mut mat = material();
    mat.k6rot = 100.;
    let ke = quad4_shell_stiffness(&quad4_shell_geometry(&nodes, None, None).unwrap(), &mat);
    let mut u = [0.0; 24];
    for (i, [x, y, z]) in nodes.into_iter().enumerate() {
        u[6 * i..6 * i + 6].copy_from_slice(&[2. * z - 3. * y, 3. * x - z, y - 2. * x, 1., 2., 3.]);
    }
    for row in ke {
        let f = row.iter().zip(u).map(|(k, u)| k * u).sum::<f64>();
        assert!(f.abs() < 1e-12);
    }
    let mut rotated = nodes;
    rotated.rotate_left(1);
    let other = quad4_shell_stiffness(&quad4_shell_geometry(&rotated, None, None).unwrap(), &mat);
    for i in 0..24 {
        for j in 0..24 {
            assert!((other[i][j] - ke[(i + 6) % 24][(j + 6) % 24]).abs() < 1e-12);
        }
    }
}

#[test]
fn macneal_residual_flexibility_matches_clamped_guided_strip_compliance() {
    let mut mat = material();
    mat.quad4_formulation = Quad4Formulation::Qm6Rbf;
    for len in [1., 2., 10.] {
        let nodes = [[0., 0., 0.], [len, 0., 0.], [len, 1., 0.], [0., 1., 0.]];
        let geom = quad4_shell_geometry(&nodes, None, None).unwrap();
        let mut u = [0.; 24];
        u[8] = 1.;
        u[14] = 1.;
        let (f, ..) = quad4_shell_recover(&geom, &mat, &u);
        let compliance = 1.0 / (f[8] + f[14]);
        let exact = len / mat.d_s.unwrap()[0][0] + len.powi(3) / (12.0 * mat.d_b[0][0]);
        assert!((compliance / exact - 1.).abs() < 1e-12);
    }
}

#[test]
fn shell_revision_is_preserved_or_export_is_refused() {
    use deck::{export_deck_string, import_deck_str, DeckFormat, ExportOptions, ImportOptions};
    let input = "SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
PARAM,QUAD4TYP,MITC4+
GRID,1,,0.,0.,0.
GRID,2,,1.,0.,0.
GRID,3,,1.,1.,0.
GRID,4,,0.,1.,0.
MAT1,1,1.0+7,,0.3
PSHELL,1,1,0.1,1,,1
CQUAD4,1,1,1,2,3,4
SPC1,1,123456,1,4
FORCE,1,2,,1.,0.,0.,1.
ENDDATA
";
    let (mut case, report) =
        import_deck_str(DeckFormat::NastranBdf, input, &ImportOptions::default()).unwrap();
    assert!(report.can_solve());
    let (text, _) =
        export_deck_string(DeckFormat::NastranBdf, &case, &ExportOptions::default()).unwrap();
    let (copy, _) =
        import_deck_str(DeckFormat::NastranBdf, &text, &ImportOptions::default()).unwrap();
    assert_eq!(
        copy.mesh.blocks[0].quad4_formulation,
        Quad4Formulation::Mitc4Plus
    );
    for form in [Quad4Formulation::Mitc4Plus2017, Quad4Formulation::Qm6Rbf] {
        std::sync::Arc::make_mut(&mut case.mesh).blocks[0].quad4_formulation = form;
        let (json, _) =
            export_deck_string(DeckFormat::CaseIrJson, &case, &ExportOptions::default()).unwrap();
        let (copy, _) =
            import_deck_str(DeckFormat::CaseIrJson, &json, &ImportOptions::default()).unwrap();
        assert_eq!(copy.mesh.blocks[0].quad4_formulation, form);
        for format in [DeckFormat::NastranBdf, DeckFormat::AbaqusInp] {
            let err = export_deck_string(format, &case, &ExportOptions::default()).unwrap_err();
            assert!(matches!(
                err,
                deck::DeckError::UnsupportedPhysicsBlocked { .. }
            ));
        }
    }
}

#[test]
fn mitc8_membrane_curvature_and_transverse_shear_energy() {
    use kits::variational::Quad8Formulation;
    use plugin_fem::shell::{quad8_shell_geometry, quad8_shell_recover, quad8_shell_thermal_loads};
    let mut coords = [
        [-1., -1., 0.],
        [1., -1., 0.],
        [1., 1., 0.],
        [-1., 1., 0.],
        [0., -1., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
        [-1., 0., 0.],
    ];
    let geom = quad8_shell_geometry(&coords, None, None)
        .unwrap()
        .with_formulation(Quad8Formulation::Mitc8)
        .unwrap();
    let mat = material();
    let thermal = ShellElemThermal {
        t_nodes: Some([1.; 8]),
        t_init_nodes: None,
        tempp1: None,
    };
    let fth = quad8_shell_thermal_loads(&geom, &mat, &thermal);
    for (extension, curvature, shear, twice_energy) in [
        (1., 0., 0., 8.),
        (0., 1., 0., 4. / 12.),
        (0., 0., 1., 4. * 5. / 12.),
    ] {
        let mut u = [0.; 48];
        for (i, [x, y, _]) in coords.into_iter().enumerate() {
            u[6 * i] = extension * x;
            u[6 * i + 1] = extension * y;
            u[6 * i + 2] = shear * x - 0.5 * curvature * x * x;
            u[6 * i + 4] = curvature * x;
        }
        let (f, _, strains, _) = quad8_shell_recover(&geom, &mat, &u);
        let work = f.iter().zip(u).map(|(f, u)| f * u).sum::<f64>();
        assert!((work - twice_energy).abs() < 1e-11);
        for e in strains {
            assert!((e.0[0] - extension).abs() <= 0.5 * curvature + 1e-12);
            assert!((e.0[1] - extension).abs() < 1e-12 && e.0[3].abs() < 1e-12);
        }
        if extension != 0. {
            for (a, b) in f.iter().zip(fth) {
                assert!((a - b).abs() < 1e-12);
            }
        }
    }
    coords[6][2] = 0.01;
    assert!(quad8_shell_geometry(&coords, None, None)
        .unwrap()
        .with_formulation(Quad8Formulation::Mitc8)
        .is_err());
}

#[test]
fn mitc8_explicit_selection_survives_json_and_reaches_session_assembly() {
    use deck::{export_deck_string, import_deck_str, DeckFormat, ExportOptions, ImportOptions};
    use kits::variational::Quad8Formulation;
    let input = "SOL 101
CEND
SPC = 1
LOAD = 1
BEGIN BULK
GRID,1,,-1.,-1.,0.
GRID,2,,1.,-1.,0.
GRID,3,,1.,1.,0.
GRID,4,,-1.,1.,0.
GRID,5,,0.,-1.,0.
GRID,6,,1.,0.,0.
GRID,7,,0.,1.,0.
GRID,8,,-1.,0.,0.
MAT1,1,1.0+7,,0.3
PSHELL,1,1,0.1,1,,1
CQUAD8,1,1,1,2,3,4,5,6,+1
+1,7,8
SPC1,1,123456,1,4,8
FORCE,1,6,,1.,0.,0.,1.
ENDDATA
";
    let (mut case, report) =
        import_deck_str(DeckFormat::NastranBdf, input, &ImportOptions::default()).unwrap();
    assert!(report.can_solve());
    let solve = |c| {
        control::ControlSession::new(c)
            .unwrap()
            .solve_sol101(None, None)
            .unwrap()
            .first_subcase()
            .unwrap()
            .max_displacement
    };
    let standard = solve(case.clone());
    std::sync::Arc::make_mut(&mut case.mesh).blocks[0].quad8_formulation = Quad8Formulation::Mitc8;
    let (json, _) =
        export_deck_string(DeckFormat::CaseIrJson, &case, &ExportOptions::default()).unwrap();
    let (copy, _) =
        import_deck_str(DeckFormat::CaseIrJson, &json, &ImportOptions::default()).unwrap();
    assert_eq!(
        copy.mesh.blocks[0].quad8_formulation,
        Quad8Formulation::Mitc8
    );
    let assumed = solve(copy);
    assert!(assumed.is_finite() && assumed > 0. && (assumed - standard).abs() > 1e-12);
    for format in [DeckFormat::NastranBdf, DeckFormat::AbaqusInp] {
        assert!(matches!(
            export_deck_string(format, &case, &ExportOptions::default()),
            Err(deck::DeckError::UnsupportedPhysicsBlocked { .. })
        ));
    }
}
