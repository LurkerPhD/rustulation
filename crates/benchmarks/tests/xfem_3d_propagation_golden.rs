//! Golden verification benchmarks for 3D XFEM explicit-surface crack propagation (`plugin-xfem`):
//! 1. Sneddon (1946) penny-shaped internal 3D circular crack (`K_I = (2/pi) sigma sqrt(pi a)`)
//! 2. Incremental displacement-controlled 3D slanted through-crack with `K_Ic` initiation threshold
//!    and load-displacement `P-delta` softening curve (elastic ramp -> crack initiation -> softening)
//! 3. 3D non-planar Mixed-Mode I+II+III twisting/helical crack propagation under tension + anti-plane shear
//! 4. 3D semi-elliptical surface flaw non-uniform curved-front growth (Newman-Raju depth-dominated growth)

use plugin_xfem::{
    compute_front_sifs_3d, newman_raju_semi_elliptical_ki, propagate_crack_3d,
    sneddon_penny_crack_ki, solve_xfem_3d_general, BoundaryConditions3D, CrackSurface3D,
    ElasticMaterial3D, LoadingProtocol3D, Mesh3D, PropagationConfig3D,
};

#[test]
fn golden_3d_sneddon_penny_shaped_internal_crack() {
    let l = 2.0_f64;
    let radius = 0.36_f64;
    let sigma = 1.0e6_f64;
    let mesh = Mesh3D::try_new(l, l, l, 14, 14, 14).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let center = [0.5 * l, 0.5 * l + 0.33 * mesh.hy(), 0.5 * l];
    let surf = CrackSurface3D::penny_shaped(center, radius, [0.0, 1.0, 0.0], 24).unwrap();
    let bc = BoundaryConditions3D::uniaxial_tension_y(&mesh, sigma);

    let sol = solve_xfem_3d_general(&mesh, &surf, mat, &bc).unwrap();
    assert!(sol.backward_error < 1e-6, "backward_error={}", sol.backward_error);

    let h = mesh.hx();
    let sifs = compute_front_sifs_3d(&sol, 2.2 * h, 1.15 * h);
    let ki_avg: f64 = sifs.iter().map(|s| s.ki).sum::<f64>() / (sifs.len() as f64);
    let ki_sneddon = sneddon_penny_crack_ki(sigma, radius);
    let rel_err = (ki_avg - ki_sneddon).abs() / ki_sneddon;

    assert!(
        rel_err < 0.12,
        "Penny crack K_I_avg={:.4e} vs Sneddon={:.4e} (rel_err={:.2}%)",
        ki_avg,
        ki_sneddon,
        rel_err * 100.0
    );
    let cod_center = sol.crack_opening_at(center);
    assert!(cod_center[1] > 0.0, "Penny crack must open at center: {:?}", cod_center);
}

#[test]
fn golden_3d_incremental_displacement_kic_initiation_and_softening() {
    let mesh = Mesh3D::try_new(1.0, 2.0, 0.4, 10, 20, 4).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let y0 = 0.92_f64;
    let init_angle = 30.0_f64.to_radians();
    let surf = CrackSurface3D::through_edge_crack([0.0, y0], 0.24, init_angle, 0.0, 0.4, 4).unwrap();

    let k_ic = 1.5e6_f64;
    let cfg = PropagationConfig3D {
        protocol: LoadingProtocol3D::GriffithEquilibrium {
            k_ic,
            num_elastic_steps: 3,
            num_growth_steps: 6,
            ux_ratio: 0.0,
            uz_ratio: 0.0,
        },
        step_length: 0.08,
        q_radius_factor: 2.2,
        q_half_len_factor: 1.8,
        growth_exponent: 0.0,
        max_kink_deg: 55.0,
        max_twist_deg: 0.0,
        enable_twist: false,
        smooth_alpha: 0.1,
        capture_visuals: false,
    };

    let res = propagate_crack_3d(&mesh, &surf, mat, None, cfg).unwrap();
    let area0 = res.steps[0].crack_area;
    let area_end = res.steps.last().unwrap().crack_area;

    // 1) Initial elastic ramp frames below K_Ic must NOT propagate crack
    assert!(
        res.steps[0].k_eq_max < k_ic && (res.steps[2].crack_area - area0).abs() < 1e-12,
        "Crack must remain stationary while K_eq < K_Ic"
    );
    // 2) Initiation frame & all propagating frames must satisfy K_eq == K_Ic exactly
    for s in &res.steps[3..] {
        assert!(
            (s.k_eq_max - k_ic).abs() / k_ic < 1e-9,
            "Griffith equilibrium violated: K_eq={} vs K_Ic={}",
            s.k_eq_max,
            k_ic
        );
    }
    // 3) Crack must grow substantially and reaction force P must peak at initiation and SOFTEN!
    assert!(
        area_end > area0 * 2.5,
        "Crack area did not grow enough: {:.4} -> {:.4}",
        area0,
        area_end
    );
    let p_peak = res.steps[3].reaction_force[1];
    let p_end = res.steps.last().unwrap().reaction_force[1];
    assert!(
        p_end < p_peak * 0.50,
        "Expected true Griffith load softening P_end < 0.5*P_peak: {:.3e} -> {:.3e}",
        p_peak,
        p_end
    );
}

#[test]
fn golden_3d_nonplanar_mixed_mode_twisting_crack_propagation() {
    let mesh = Mesh3D::try_new(1.0, 2.0, 0.6, 10, 18, 6).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let y_c = 1.0 + 0.31 * mesh.hy();
    let surf = CrackSurface3D::through_edge_crack([0.0, y_c], 0.28, 0.0, 0.0, 0.6, 6).unwrap();

    // Combined Mode-I tension (u_y) + strong Mode-III anti-plane tearing shear (u_z)!
    let bc = BoundaryConditions3D::mixed_mode_displacement_y(&mesh, 0.0, 2.0e-5, 3.8e-5);
    let cfg = PropagationConfig3D {
        protocol: LoadingProtocol3D::ConstantLoadSteps {
            num_growth_steps: 5,
        },
        step_length: 0.08,
        q_radius_factor: 2.2,
        q_half_len_factor: 1.5,
        growth_exponent: 0.0,
        max_kink_deg: 45.0,
        max_twist_deg: 35.0,
        enable_twist: true,
        smooth_alpha: 0.12,
        capture_visuals: false,
    };

    let res = propagate_crack_3d(&mesh, &surf, mat, Some(&bc), cfg).unwrap();
    // Step 0 must extract significant Mode-III K_III alongside K_I
    let s0 = &res.steps[0];
    let sf = res.steps.last().unwrap();
    assert!(
        s0.ki_avg > 0.0 && s0.kiii_avg.abs() > 0.15 * s0.ki_avg,
        "Expected genuine Mode I+III: K_I={:.3e}, K_III={:.3e}",
        s0.ki_avg,
        s0.kiii_avg
    );
    // Physically, twisting perpendicular to sigma_1 must KEEP K_I > 0 (crack stays open!)
    assert!(
        sf.ki_avg > 0.5 * s0.ki_avg,
        "Helical twist must stay tensile-opening (K_I > 0): {:.3e} -> {:.3e}",
        s0.ki_avg,
        sf.ki_avg
    );

    // Final crack front must be genuinely non-planar (twisted in y across thickness z!)
    let front_end = &res.final_surface.front;
    let y_min = front_end.iter().map(|f| f.pos[1]).fold(f64::INFINITY, f64::min);
    let y_max = front_end.iter().map(|f| f.pos[1]).fold(f64::NEG_INFINITY, f64::max);
    let twist_span_y = y_max - y_min;
    assert!(
        twist_span_y > 0.04,
        "3D twisted crack front must deflect out-of-plane across thickness: y_span={:.4}",
        twist_span_y
    );
}

#[test]
fn golden_3d_semi_elliptical_surface_crack_nonuniform_growth() {
    let mesh = Mesh3D::try_new(1.0, 2.0, 1.4, 10, 16, 12).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let y_c = 1.0 + 0.29 * mesh.hy();
    let a0 = 0.24_f64;
    let c0 = 0.40_f64;
    let surf = CrackSurface3D::semi_elliptical_surface(0.0, y_c, 0.7, a0, c0, 12).unwrap();
    let bc = BoundaryConditions3D::uniaxial_tension_y(&mesh, 1.0e6);

    let cfg = PropagationConfig3D {
        protocol: LoadingProtocol3D::ConstantLoadSteps {
            num_growth_steps: 4,
        },
        step_length: 0.075,
        q_radius_factor: 2.2,
        q_half_len_factor: 1.6,
        growth_exponent: 2.0, // Non-uniform Paris-like growth along curved 3D front
        max_kink_deg: 20.0,
        max_twist_deg: 0.0,
        enable_twist: false,
        smooth_alpha: 0.15,
        capture_visuals: false,
    };

    let res = propagate_crack_3d(&mesh, &surf, mat, Some(&bc), cfg).unwrap();
    let s0 = &res.steps[0];
    let mid_idx = s0.front_sifs.len() / 2;
    let ki_deepest = s0.front_sifs[mid_idx].ki;
    let ki_nr_deep = newman_raju_semi_elliptical_ki(1.0e6, a0, c0, 1.0, 0.7, std::f64::consts::FRAC_PI_2);
    let rel_err = (ki_deepest - ki_nr_deep).abs() / ki_nr_deep;
    assert!(
        rel_err < 0.20,
        "Semi-elliptical deepest K_I={:.3e} vs Newman-Raju={:.3e} (err={:.1}%)",
        ki_deepest,
        ki_nr_deep,
        rel_err * 100.0
    );

    let a_end = res
        .final_surface
        .front
        .iter()
        .map(|f| f.pos[0])
        .fold(0.0_f64, f64::max);
    assert!(
        a_end > a0 + 0.20,
        "Semi-elliptical crack depth must grow smoothly: {:.3} -> {:.3}",
        a0,
        a_end
    );
}
