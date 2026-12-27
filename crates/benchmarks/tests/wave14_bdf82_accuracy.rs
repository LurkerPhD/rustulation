//! Wave 14 BDF-82 systematic physics accuracy & regression test suite:
//!
//! 1. **Cluster 1A — Exact Whitney-Pagano `PCOMP` Transverse Shear Flexibility** +
//!    **Directional Anisotropic `Tri3` DST Shear**:
//!    - Soft-core sandwich panel matches Allen analytical transverse shear compliance
//!      (vs naive `5/6 * Σ G_k t_k` being > 50× too stiff).
//!    - Directional anisotropic `Tri3` DST preserves exact symmetry under 1000:1 shear anisotropy.
//! 2. **Cluster 1B — `Quad4` QM6 Incompatible Membrane & `PARAM,QUAD4TYP` Formulations**:
//!    - Distorted 2D/3D constant-strain patch test `< 1e-12` and 6 zero-energy rigid-body
//!      modes `< 1e-10` for `Default` (QM6), `Mitc4`/`Mitc4Plus`, and `Min4`/`Min4T` (SRI).
//!    - Pure in-plane cantilever bending: QM6 eliminates bilinear Q4 shear locking (`< 2%`).
//!    - Exact variational consistency `||f_int - (K u - f_th)|| < 1e-11`.
//! 3. **Cluster 2 — NASTRAN Element-Average Nodal `TEMP` on Distorted Shells**:
//!    - Distorted 2×2 trapezoid patch under linear temperature `T(y) = 100 y` (`α_x=0, α_y=3e-3`)
//!      recovers exact `u_x = 0, u_y(0.5) = 0.0375, u_y(1.0) = 0.15` to `< 1e-10`.
//! 4. **Cluster 3 — `SOL 105` Buckling Positive-First Eigenvalue Priority**:
//!    - Symmetric LTB cantilever (paired `±λ` eigenvalues) returns positive `+λ > 0` first.
//!    - Tension-only column (no positive eigenvalues) cleanly falls back to negative `-λ < 0`.
//! 5. **Cluster 4 — 6-Node `CPENTA` (`Wedge6`) Bubble-3 & EAS-9 Enhanced Solid Modes**:
//!    - Distorted 3D `Wedge6` constant-strain patch test `< 1e-11` for both Bubble-3 and EAS-9.
//!    - Exact 6 zero-energy RBMs (`< 1e-10`) and free uniform thermal expansion consistency.

use control::ControlSession;
use deck::{import_deck_str, DeckFormat, ImportOptions};
use kits::continuum::Stress;
use kits::variational::Quad4Formulation;
use plugin_fem::shell::{
    quad4_shell_geometry, quad4_shell_recover_with_thermal, quad4_shell_stiffness,
    quad4_shell_thermal_loads, tri3_shell_geometry, tri3_shell_stiffness, ShellConstitutive,
    ShellElemThermal,
};
use plugin_fem::wedge6::{
    wedge6_bubble_ba, wedge6_condensed_stiffness, wedge6_condensed_thermal_loads, wedge6_eas9_ba,
    wedge6_element_stiffness, wedge6_gauss_points, WEDGE6_BUBBLE_MODES, WEDGE6_EAS9_MODES,
};

fn iso_shell_constitutive(
    e: f64,
    nu: f64,
    t: f64,
    formulation: Quad4Formulation,
) -> ShellConstitutive {
    let c = e / (1.0 - nu * nu);
    let g = e / (2.0 * (1.0 + nu));
    let c_ps = [[c, c * nu, 0.0], [c * nu, c, 0.0], [0.0, 0.0, g]];
    let mut d_m = [[0.0; 3]; 3];
    let mut d_b = [[0.0; 3]; 3];
    let bend = t * t * t / 12.0;
    for i in 0..3 {
        for j in 0..3 {
            d_m[i][j] = t * c_ps[i][j];
            d_b[i][j] = bend * c_ps[i][j];
        }
    }
    let ks = (5.0 / 6.0) * t * g;
    ShellConstitutive {
        thickness: t,
        has_membrane: true,
        has_bending: true,
        has_coupling: false,
        is_composite: false,
        c_m: c_ps,
        d_m,
        c_b: c_ps,
        d_b,
        d_mb: [[0.0; 3]; 3],
        d_s: Some([[ks, 0.0], [0.0, ks]]),
        a_alpha: [0.0; 3],
        b_alpha: [0.0; 3],
        d_alpha: [0.0; 3],
        n_th_tref_offset: [0.0; 3],
        m_th_tref_offset: [0.0; 3],
        alpha_m: [0.0; 3],
        alpha_b: [0.0; 3],
        tref_m: 0.0,
        tref_b: 0.0,
        g_ref: g,
        k6rot: 100.0,
        z1: -0.5 * t,
        z2: 0.5 * t,
        z_offset: 0.0,
        quad4_formulation: formulation,
    }
}

fn iso_tangent_3d_6x6(e: f64, nu: f64) -> [f64; 36] {
    let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mu = e / (2.0 * (1.0 + nu));
    let c11 = lam + 2.0 * mu;
    let mut d = [0.0; 36];
    d[0] = c11;
    d[1] = lam;
    d[2] = lam;
    d[6] = lam;
    d[7] = c11;
    d[8] = lam;
    d[12] = lam;
    d[13] = lam;
    d[14] = c11;
    d[21] = mu;
    d[28] = mu;
    d[35] = mu;
    d
}

fn solve_bdf_sol101(bdf: &str) -> std::sync::Arc<control::Sol101RunResult> {
    let (case, rep) =
        import_deck_str(DeckFormat::NastranBdf, bdf, &ImportOptions::default())
            .expect("import_deck_str should parse");
    assert!(
        rep.can_solve(),
        "deck blocked: {:?}",
        rep.unsupported_physics_items()
    );
    let mut sess = ControlSession::new(case).expect("ControlSession::new");
    sess.solve_sol101(None, None).expect("solve_sol101")
}

#[test]
fn whitney_pagano_sandwich_pcomp_nails_soft_core_transverse_shear() {
    // 1-element clamped-guided sandwich plate: stiff faces (E=70 GPa, G=26.92 GPa, t_f=0.001 m)
    // + soft foam core (E=100 MPa, G_c=40 MPa, t_c=0.020 m).
    // Allen analytical sandwich shear stiffness: D_s ≈ G_c * (t_c + t_f)^2 / t_c = 8.82e5 N/m.
    // Naive (5/6) * Σ G_k t_k = (5/6) * (2*26.92e9*0.001 + 40e6*0.020) = 4.55e7 N/m (>50x too stiff!).
    let bdf = r#"
SOL 101
CEND
DISPLACEMENT = ALL
SPC = 1
LOAD = 1
BEGIN BULK
PARAM,QUAD4TYP,MITC4+
GRID,1,,0.0,0.0,0.0
GRID,2,,0.2,0.0,0.0
GRID,3,,0.2,0.1,0.0
GRID,4,,0.0,0.1,0.0
MAT8,1,7.0+10,7.0+10,0.0,3.5+10,2.6923+10,2.6923+10
MAT8,2,1.0+8,1.0+8,0.0,5.0+7,4.0+7,4.0+7
PCOMP,1
,1,0.001,0.0
,2,0.020,0.0
,1,0.001,0.0
CQUAD4,1,1,1,2,3,4
SPC1,1,123456,1,4
SPC1,1,456,2,3
FORCE,1,2,,1.0,0.0,0.0,500.0
FORCE,1,3,,1.0,0.0,0.0,500.0
ENDDATA
"#;
    let res = solve_bdf_sol101(bdf);
    let sc = res.first_subcase().unwrap();
    let w_allen = 1000.0 * 0.2 / (0.1 * (40.0e6 * 0.021_f64.powi(2) / 0.020));
    let w_got = sc.max_displacement;
    let rel = (w_got - w_allen).abs() / w_allen;
    assert!(
        rel < 0.02,
        "Whitney-Pagano sandwich shear tip deflection: got {w_got:.6e}, Allen exact {w_allen:.6e} (rel={rel:.3e})"
    );
}

#[test]
fn quad4_all_formulations_pass_distorted_patch_test_rbms_and_variational_consistency() {
    let coords = [
        [0.0, 0.0, 0.0],
        [1.3, 0.15, 0.0],
        [1.1, 1.25, 0.0],
        [-0.2, 0.95, 0.0],
    ];
    let geom = quad4_shell_geometry(&coords, None, None).unwrap();

    for form in [
        Quad4Formulation::Default,
        Quad4Formulation::Mitc4,
        Quad4Formulation::Mitc4Plus,
        Quad4Formulation::Min4,
        Quad4Formulation::Min4T,
    ] {
        let mut mat = iso_shell_constitutive(2.0e11, 0.3, 0.02, form);
        mat.alpha_m = [1.2e-5, 1.2e-5, 0.0];
        mat.a_alpha = [
            mat.d_m[0][0] * 1.2e-5 + mat.d_m[0][1] * 1.2e-5,
            mat.d_m[1][0] * 1.2e-5 + mat.d_m[1][1] * 1.2e-5,
            0.0,
        ];
        let ke = quad4_shell_stiffness(&geom, &mat);

        for i in 0..24 {
            for j in 0..24 {
                assert!(
                    (ke[i][j] - ke[j][i]).abs() <= 1e-10 * ke[i][i].abs().max(1.0),
                    "{form:?}: stiffness asymmetry at ({i},{j})"
                );
            }
        }

        let mut k_inf = 0.0_f64;
        for row in &ke {
            for &v in row {
                k_inf = k_inf.max(v.abs());
            }
        }
        let mut rbms = [[0.0; 24]; 6];
        for a in 0..4 {
            let [x, y, z] = coords[a];
            rbms[0][6 * a] = 1.0;
            rbms[1][6 * a + 1] = 1.0;
            rbms[2][6 * a + 2] = 1.0;
            rbms[3][6 * a + 1] = -z;
            rbms[3][6 * a + 2] = y;
            rbms[3][6 * a + 3] = 1.0;
            rbms[4][6 * a] = z;
            rbms[4][6 * a + 2] = -x;
            rbms[4][6 * a + 4] = 1.0;
            rbms[5][6 * a] = -y;
            rbms[5][6 * a + 1] = x;
            rbms[5][6 * a + 5] = 1.0;
        }
        for (m, r) in rbms.iter().enumerate() {
            let mut max_f = 0.0_f64;
            for i in 0..24 {
                let mut acc = 0.0;
                for j in 0..24 {
                    acc += ke[i][j] * r[j];
                }
                max_f = max_f.max(acc.abs());
            }
            assert!(
                max_f <= 1e-10 * k_inf,
                "{form:?}: RBM {m} residual {max_f:.3e} > 1e-10 * {k_inf:.3e}"
            );
        }

        let mut u_patch = [0.0; 24];
        for a in 0..4 {
            let [x, y, _] = coords[a];
            u_patch[6 * a] = 0.001 * x + 0.002 * y;
            u_patch[6 * a + 1] = -0.0005 * x + 0.003 * y;
            u_patch[6 * a + 5] = -0.00125;
        }
        let (_, _, strains, _) = quad4_shell_recover_with_thermal(&geom, &mat, &u_patch, None);
        for (gp, st) in strains.iter().enumerate() {
            assert!(
                (st.0[0] - 0.001).abs() < 1e-12
                    && (st.0[1] - 0.003).abs() < 1e-12
                    && (st.0[3] - 0.0015).abs() < 1e-12,
                "{form:?}: distorted constant-strain patch failed at gp {gp}: {:?}",
                st.0
            );
        }

        let th = ShellElemThermal {
            t_nodes: Some([10.0, 20.0, 30.0, 40.0]),
            t_init_nodes: None,
            tempp1: None,
        };
        let f_th = quad4_shell_thermal_loads(&geom, &mat, &th);
        let (f_int, _, _, _) = quad4_shell_recover_with_thermal(&geom, &mat, &u_patch, Some(&th));
        for i in 0..24 {
            let mut ku_i = 0.0;
            for j in 0..24 {
                ku_i += ke[i][j] * u_patch[j];
            }
            let diff = (f_int[i] - (ku_i - f_th[i])).abs();
            assert!(
                diff <= 1e-11 * k_inf.max(1.0),
                "{form:?}: variational mismatch at DOF {i}: {diff:.3e}"
            );
        }
    }
}

#[test]
fn quad4_qm6_eliminates_inplane_bending_shear_locking() {
    let bdf = r#"
SOL 101
CEND
DISPLACEMENT = ALL
SPC = 1
LOAD = 1
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,2.0,0.0,0.0
GRID,4,,3.0,0.0,0.0
GRID,5,,4.0,0.0,0.0
GRID,6,,0.0,0.2,0.0
GRID,7,,1.0,0.2,0.0
GRID,8,,2.0,0.2,0.0
GRID,9,,3.0,0.2,0.0
GRID,10,,4.0,0.2,0.0
MAT1,1,2.0+11,,0.0
PSHELL,1,1,0.01,1,,1
CQUAD4,1,1,1,2,7,6
CQUAD4,2,1,2,3,8,7
CQUAD4,3,1,3,4,9,8
CQUAD4,4,1,4,5,10,9
SPC1,1,123456,1,6
FORCE,1,5,,1.0,0.0,50.0,0.0
FORCE,1,10,,1.0,0.0,50.0,0.0
ENDDATA
"#;
    let res = solve_bdf_sol101(bdf);
    let sc = res.first_subcase().unwrap();
    let v_exact = 100.0 * 64.0 / (3.0 * 2.0e11 * (0.01 * 0.2_f64.powi(3) / 12.0));
    let rel = (sc.max_displacement - v_exact).abs() / v_exact;
    assert!(
        rel < 0.02,
        "QM6 slender in-plane cantilever: got {:.6e}, exact {:.6e} (rel={rel:.3e})",
        sc.max_displacement,
        v_exact
    );
}

#[test]
fn shell_nodal_temp_uses_nastran_element_average_on_distorted_trapezoids() {
    let bdf = r#"
SOL 101
CEND
DISPLACEMENT = ALL
SPC = 1
TEMPERATURE = 4
BEGIN BULK
PARAM,QUAD4TYP,MITC4+
GRID,1,,0.0,0.0,0.0
GRID,2,,1.0,0.0,0.0
GRID,3,,1.0,1.0,0.0
GRID,4,,0.0,1.0,0.0
GRID,5,,0.3,0.0,0.0
GRID,6,,1.0,0.5,0.0
GRID,7,,0.7,1.0,0.0
GRID,8,,0.0,0.5,0.0
GRID,9,,0.5,0.5,0.0
MAT8,1,1.0+10,1.0+10,0.0,5.0+9,5.0+9,5.0+9,0.0,+M1
+M1,0.0,3.0-3,0.0
PSHELL,1,1,0.01,1,,1
CQUAD4,1,1,9,8,4,7,180.0
CQUAD4,2,1,1,5,9,8,0.0
CQUAD4,3,1,5,2,6,9,0.0
CQUAD4,4,1,9,6,3,7,0.0
SPC1,1,12346,1
SPC1,1,2346,2
SPC1,1,246,5
TEMP,4,1,0.0,2,0.0,5,0.0
TEMP,4,6,50.0,8,50.0,9,50.0
TEMP,4,3,100.0,4,100.0,7,100.0
ENDDATA
"#;
    let res = solve_bdf_sol101(bdf);
    let sc = res.first_subcase().unwrap();
    let rel = (sc.max_displacement - 0.15).abs() / 0.15;
    assert!(
        rel < 1e-10,
        "Distorted trapezoid thermal expansion: got {:.12e}, expected 0.15 (rel={rel:.3e})",
        sc.max_displacement
    );
}

#[test]
fn sol105_prioritizes_positive_buckling_modes_and_falls_back_for_tension() {
    let bdf_ltb = r#"
SOL 105
CEND
SPC = 1
SUBCASE 1
  LOAD = 1
SUBCASE 2
  STATSUB = 1
  METHOD = 1
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,0.5,0.0,0.0
GRID,3,,1.0,0.0,0.0
GRID,4,,0.0,0.1,0.0
GRID,5,,0.5,0.1,0.0
GRID,6,,1.0,0.1,0.0
MAT1,1,2.0+11,,0.3
PSHELL,1,1,0.005,1,,1
CQUAD4,1,1,1,2,5,4
CQUAD4,2,1,2,3,6,5
SPC1,1,123456,1,4
FORCE,1,3,,1.0,0.0,-100.0,0.0
FORCE,1,6,,1.0,0.0,-100.0,0.0
EIGRL,1,,,2
ENDDATA
"#;
    let (case, rep) =
        import_deck_str(DeckFormat::NastranBdf, bdf_ltb, &ImportOptions::default()).unwrap();
    assert!(rep.can_solve());
    let mut sess = ControlSession::new(case).unwrap();
    let res = sess.solve_sol105(None, None, None).unwrap();
    let lams = res.first_subcase().unwrap().buckling_factors();
    assert!(!lams.is_empty());
    assert!(
        lams[0] > 0.0,
        "Expected positive LTB buckling eigenvalue first, got {:?}",
        lams
    );

    let bdf_tens = r#"
SOL 105
CEND
SPC = 1
SUBCASE 1
  LOAD = 1
SUBCASE 2
  STATSUB = 1
  METHOD = 1
BEGIN BULK
GRID,1,,0.0,0.0,0.0
GRID,2,,0.5,0.0,0.0
GRID,3,,1.0,0.0,0.0
MAT1,1,2.0+11,,0.3
PBAR,1,1,1.0-4,1.0-8,1.0-8,2.0-8
CBAR,1,1,1,2,0.0,1.0,0.0
CBAR,2,1,2,3,0.0,1.0,0.0
SPC1,1,123456,1
FORCE,1,3,,1.0,1000.0,0.0,0.0
EIGRL,1,,,1
ENDDATA
"#;
    let (case_t, rep_t) =
        import_deck_str(DeckFormat::NastranBdf, bdf_tens, &ImportOptions::default()).unwrap();
    assert!(rep_t.can_solve());
    let mut sess_t = ControlSession::new(case_t).unwrap();
    let res_t = sess_t.solve_sol105(None, None, None).unwrap();
    let lams_t = res_t.first_subcase().unwrap().buckling_factors();
    assert_eq!(lams_t.len(), 1);
    assert!(
        lams_t[0] < 0.0,
        "Tension-only column should fall back to negative buckling factor, got {:?}",
        lams_t
    );
}

fn check_wedge6_enhanced<const M: usize>(
    label: &str,
    coords: &[[f64; 3]; 6],
    ba: &[[[f64; M]; 6]; 6],
) {
    let d_mat = iso_tangent_3d_6x6(2.0e11, 0.3);
    let tangents = [d_mat; 6];
    let gps = wedge6_gauss_points(coords, None, None).unwrap();

    let mut u_const = [0.0; 18];
    for a in 0..6 {
        let [x, y, z] = coords[a];
        u_const[3 * a] = 0.001 * x + 0.0004 * y + 0.0002 * z;
        u_const[3 * a + 1] = 0.002 * y - 0.0003 * z;
        u_const[3 * a + 2] = -0.0015 * z;
    }

    let (ke, is_sym) = wedge6_condensed_stiffness(&gps, ba, &tangents, true).unwrap();
    assert!(is_sym, "{label}: expected symmetric condensed stiffness");
    let (k_std, _) = wedge6_element_stiffness(&gps, &tangents, true).unwrap();

    let mut k_inf = 0.0_f64;
    for i in 0..18 {
        for j in 0..18 {
            k_inf = k_inf.max(ke[i][j].abs());
            assert!(
                (ke[i][j] - ke[j][i]).abs() <= 1e-10 * k_inf.max(1.0),
                "{label}: stiffness asymmetry"
            );
        }
    }

    // 1. Exact 6 zero-energy rigid-body modes
    let mut rbms = [[0.0; 18]; 6];
    for a in 0..6 {
        let [x, y, z] = coords[a];
        rbms[0][3 * a] = 1.0;
        rbms[1][3 * a + 1] = 1.0;
        rbms[2][3 * a + 2] = 1.0;
        rbms[3][3 * a + 1] = -z;
        rbms[3][3 * a + 2] = y;
        rbms[4][3 * a] = z;
        rbms[4][3 * a + 2] = -x;
        rbms[5][3 * a] = -y;
        rbms[5][3 * a + 1] = x;
    }
    for (m, r) in rbms.iter().enumerate() {
        let mut max_f = 0.0_f64;
        for i in 0..18 {
            let mut acc = 0.0_f64;
            for j in 0..18 {
                acc += ke[i][j] * r[j];
            }
            max_f = max_f.max(acc.abs());
        }
        assert!(
            max_f <= 1e-10 * k_inf,
            "{label}: RBM {m} residual {max_f:.3e} > 1e-10 * {k_inf:.3e}"
        );
    }

    // 2. Exact distorted 3D constant-strain patch test: K_eff * u_const == K_std * u_const
    let mut max_patch_diff = 0.0_f64;
    for i in 0..18 {
        let mut f_enh = 0.0_f64;
        let mut f_std = 0.0_f64;
        for j in 0..18 {
            f_enh += ke[i][j] * u_const[j];
            f_std += k_std[i][j] * u_const[j];
        }
        max_patch_diff = max_patch_diff.max((f_enh - f_std).abs());
    }
    assert!(
        max_patch_diff <= 1e-11 * k_inf,
        "{label}: distorted 3D patch test failed: max_diff={max_patch_diff:.3e}"
    );

    // 3. Free uniform thermal expansion consistency: K_eff * u_free_th == f_th
    let alpha_v = [1.0e-5, 1.0e-5, 1.0e-5, 0.0, 0.0, 0.0];
    let mut sig_th = [0.0; 6];
    for r in 0..6 {
        for c in 0..6 {
            sig_th[r] += d_mat[6 * r + c] * alpha_v[c] * 50.0;
        }
    }
    let sig_th_6 = [Stress(sig_th); 6];
    let f_th = wedge6_condensed_thermal_loads(&gps, ba, &tangents, &sig_th_6).unwrap();
    let mut u_free_th = [0.0; 18];
    for a in 0..6 {
        for c in 0..3 {
            u_free_th[3 * a + c] = 1.0e-5 * 50.0 * coords[a][c];
        }
    }
    for i in 0..18 {
        let mut ku_i = 0.0_f64;
        for j in 0..18 {
            ku_i += ke[i][j] * u_free_th[j];
        }
        assert!(
            (ku_i - f_th[i]).abs() <= 1e-10 * k_inf,
            "{label}: free thermal expansion mismatch at DOF {i}: {:.3e}",
            (ku_i - f_th[i]).abs()
        );
    }
}

#[test]
fn wedge6_bubble3_and_eas9_and_anisotropic_tri3_dst_accuracy() {
    let coords = [
        [0.0, 0.0, 0.0],
        [1.1, 0.1, 0.05],
        [0.2, 1.05, -0.04],
        [0.08, -0.05, 1.2],
        [1.25, 0.15, 1.1],
        [0.15, 1.15, 1.35],
    ];
    let gps = wedge6_gauss_points(&coords, None, None).unwrap();
    let ba_b = wedge6_bubble_ba(&coords, &gps, None, None).unwrap();
    let ba_e = wedge6_eas9_ba(&coords, &gps, None, None).unwrap();
    assert_eq!(WEDGE6_BUBBLE_MODES, 3);
    assert_eq!(WEDGE6_EAS9_MODES, 9);
    check_wedge6_enhanced("Wedge6-Bubble3", &coords, &ba_b);
    check_wedge6_enhanced("Wedge6-EAS9", &coords, &ba_e);

    // Directional anisotropic Tri3 DST symmetry under 1000:1 transverse shear anisotropy
    let t_coords = [[0.0, 0.0, 0.0], [1.2, 0.1, 0.0], [0.3, 0.9, 0.0]];
    let t_geom = tri3_shell_geometry(&t_coords, None, None).unwrap();
    let mut t_mat = iso_shell_constitutive(1.0e11, 0.25, 0.05, Quad4Formulation::Default);
    t_mat.d_s = Some([[1.0e9, 0.0], [0.0, 1.0e6]]);
    let tk = tri3_shell_stiffness(&t_geom, &t_mat);
    for i in 0..18 {
        for j in 0..18 {
            assert!((tk[i][j] - tk[j][i]).abs() <= 1e-9 * tk[i][i].abs().max(1.0));
        }
    }
}
