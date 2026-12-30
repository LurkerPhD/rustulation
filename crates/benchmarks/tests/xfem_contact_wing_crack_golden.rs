//! Golden verification benchmarks for Compressive Frictional-Contact XFEM & Wing Crack Propagation:
//! 1. Closed crack zero-penetration & exact `K_I = 0` under pure uniaxial compression (2D & 3D)
//! 2. Inclined 45-deg crack Coulomb friction sweep (`mu = 0.0, 0.3, 0.6, 1.2`) vs analytical
//!    `K_II = max(0, |tau| - mu * |sigma_n|) * sqrt(pi * a)` (sliding + complete frictional lock!)
//! 3. 2D S-shaped Wing Crack propagation: both tips kink at ~+-70.5 deg and curve toward vertical
//!    compression axis while main flaw stays in non-penetrating frictional contact & wings open!
//! 4. 3D Compressive Wing Crack propagation on fixed Hex8 solid with frictional contact!

use plugin_xfem::{
    compute_sif_2d_contact, frictional_inclined_crack_exact_kii, propagate_wing_crack_2d,
    propagate_wing_crack_3d, solve_xfem_2d_contact, uniaxial_compression_3d_y,
    uniaxial_compression_y, ContactConfig2D, ContactConfig3D, Crack2D, CrackSurface3D,
    ElasticMaterial2D, ElasticMaterial3D, Mesh2D, Mesh3D, PlaneMode, WingCrackConfig2D,
    WingCrackConfig3D,
};

#[test]
fn golden_2d_coulomb_friction_sweep_and_lock() {
    let mesh = Mesh2D::try_new(0.0, 2.0, 0.0, 4.0, 28, 56).unwrap();
    let center = [1.0 + 0.19 * mesh.hx(), 2.0 + 0.23 * mesh.hy()];
    let a = 0.22;
    let beta = 45.0_f64.to_radians();
    let crack = Crack2D::center_crack(center, a, beta).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let sigma_c = 1.0e6;
    let bc = uniaxial_compression_y(&mesh, sigma_c);
    let k_scale = sigma_c * (std::f64::consts::PI * a).sqrt();

    let mut prev_kii = f64::INFINITY;
    for mu in [0.0_f64, 0.3, 0.6] {
        let sol = solve_xfem_2d_contact(
            &mesh,
            &crack,
            mat,
            &bc,
            ContactConfig2D {
                friction_mu: mu,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(sol.max_penetration < 1e-8);
        let sif = compute_sif_2d_contact(&sol, 1, 2.5 * mesh.h_char());
        let kii_ex = frictional_inclined_crack_exact_kii(sigma_c, a, beta, mu);
        let rel_err = (sif.kii.abs() - kii_ex).abs() / kii_ex;
        assert!(sif.ki.abs() < 0.03 * k_scale, "mu={mu} K_I={:.3e}", sif.ki);
        assert!(
            rel_err < 0.08,
            "mu={mu} K_II={:.4e} vs exact={:.4e} (err={:.2}%)",
            sif.kii.abs(),
            kii_ex,
            rel_err * 100.0
        );
        assert!(sif.kii.abs() < prev_kii, "K_II must decrease strictly with friction mu");
        prev_kii = sif.kii.abs();
    }

    // Complete stick / frictional lock when mu > tan(45 deg) = 1.0
    let sol_lock = solve_xfem_2d_contact(
        &mesh,
        &crack,
        mat,
        &bc,
        ContactConfig2D {
            friction_mu: 1.2,
            ..Default::default()
        },
    )
    .unwrap();
    let sif_lock = compute_sif_2d_contact(&sol_lock, 1, 2.5 * mesh.h_char());
    assert_eq!(sol_lock.num_slip_pts, 0);
    assert!(sif_lock.kii.abs() < 0.02 * k_scale);
}

#[test]
fn golden_2d_s_shaped_wing_crack_propagation_under_compression() {
    let mesh = Mesh2D::try_new(0.0, 2.0, 0.0, 4.0, 34, 68).unwrap();
    let center = [1.0 + 0.19 * mesh.hx(), 2.0 + 0.23 * mesh.hy()];
    let a = 0.30;
    let beta = 45.0_f64.to_radians();
    let crack = Crack2D::center_crack(center, a, beta).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let bc = uniaxial_compression_y(&mesh, 1.0e6);

    let cfg = WingCrackConfig2D {
        num_steps: 6,
        step_length: 0.11,
        q_radius_factor: 2.3,
        max_kink_deg: 75.0,
        contact_cfg: ContactConfig2D {
            friction_mu: 0.3,
            ..Default::default()
        },
        capture_split_meshes: false,
    };

    let res = propagate_wing_crack_2d(&mesh, &crack, mat, &bc, cfg).unwrap();
    assert_eq!(res.steps.len(), 7);

    // Step 0 must initiate at pure Mode-II kink ~+-70.5 deg!
    let s0 = &res.steps[0];
    assert!(
        (s0.tip0_theta_c_deg.abs() - 70.53).abs() < 3.5,
        "tip0 init kink={:.2} deg",
        s0.tip0_theta_c_deg
    );
    assert!(
        (s0.tip1_theta_c_deg.abs() - 70.53).abs() < 3.5,
        "tip1 init kink={:.2} deg",
        s0.tip1_theta_c_deg
    );

    // Every step must prevent interpenetration on the main closed compressive flaw!
    for rec in &res.steps {
        assert!(
            rec.max_penetration < 1e-8,
            "Step {} penetrated: {:.3e}",
            rec.step,
            rec.max_penetration
        );
    }

    // By the final step, wings must have turned strongly toward the vertical Y compression axis
    // AND opened in tension (num_open_pts > 0, max_wing_opening > 0) while main flaw stays closed!
    let sf = res.steps.last().unwrap();
    assert!(
        sf.num_open_pts > 0 && sf.max_wing_opening > 0.0,
        "Wing tips must open in tension: open_pts={}, max_open={:.3e}",
        sf.num_open_pts,
        sf.max_wing_opening
    );
    assert!(
        sf.num_slip_pts + sf.num_stick_pts > 0,
        "Main inclined flaw must remain in frictional contact!"
    );

    // Check final wing tips moved substantially vertically (|dy| > |dx| on the grown wings!)
    let pts = &res.final_crack.points;
    let tip1_init = crack.points[1];
    let tip1_final = *pts.last().unwrap();
    let dx1 = (tip1_final[0] - tip1_init[0]).abs();
    let dy1 = (tip1_final[1] - tip1_init[1]).abs();
    assert!(
        dy1 > 1.5 * dx1,
        "Wing must curve toward vertical compression axis: dx1={:.3}, dy1={:.3}",
        dx1,
        dy1
    );
}

#[test]
fn golden_3d_compressive_wing_crack_with_frictional_contact() {
    let mesh = Mesh3D::try_new(1.2, 2.4, 0.4, 10, 20, 3).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    // 45-deg slanted through-thickness flaw under 3D uniaxial compression along Y!
    let surf =
        CrackSurface3D::through_edge_crack([0.0, 1.05], 0.32, 45.0_f64.to_radians(), 0.0, 0.4, 3)
            .unwrap();
    let bc = uniaxial_compression_3d_y(&mesh, 1.0e6);

    let cfg = WingCrackConfig3D {
        num_steps: 4,
        step_length: 0.09,
        q_radius_factor: 2.2,
        q_half_len_factor: 1.6,
        max_kink_deg: 75.0,
        smooth_alpha: 0.1,
        contact_cfg: ContactConfig3D {
            friction_mu: 0.3,
            ..Default::default()
        },
        capture_visuals: false,
    };

    let res = propagate_wing_crack_3d(&mesh, &surf, mat, &bc, cfg).unwrap();
    assert_eq!(res.steps.len(), 5);

    // Every step must keep penetration tiny and main flaw in frictional contact
    for rec in &res.steps {
        assert!(
            rec.max_penetration < 2e-8,
            "3D wing step {} penetrated: {:.3e}",
            rec.step,
            rec.max_penetration
        );
        assert!(
            rec.num_slip_pts + rec.num_stick_pts > 0,
            "3D main flaw must stay in frictional contact"
        );
    }

    // Initial step under compression must kink sharply upward/downward (~65-75 deg) toward Y-axis
    assert!(
        res.steps[0].theta_c_avg_deg.abs() > 50.0,
        "Expected sharp Mode-II wing kink in 3D, got {:.2} deg",
        res.steps[0].theta_c_avg_deg
    );
    let area0 = res.steps[0].crack_area;
    let area_end = res.steps.last().unwrap().crack_area;
    assert!(area_end > area0 * 1.8);
}
