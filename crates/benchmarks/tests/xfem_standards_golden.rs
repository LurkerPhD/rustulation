//! Standards-grade golden verification suite for L4 `plugin-xfem`
//! (Moës-Dolbow-Belytschko 1999 XFEM + Domain M-Integral + Zero-Remeshing Propagation + 3D Hex8).
//!
//! Covers 5 hard verification standards:
//! 1. Mode-I SENT Plate vs Tada-Paris-Irwin handbook exact `F(a/W)` (`< 3.5%` error, `|K_II/K_I| < 0.02`)
//! 2. Mixed-Mode 45 deg Inclined Center Crack vs Griffith exact `(K_I, K_II)` (`< 6%`) & Erdogan-Sih `theta_c` (`< 3 deg`)
//! 3. Multi-Step Mixed-Mode Crack Propagation (8-10 steps on fixed background mesh, zero remeshing)
//! 4. 3D Single-Edge Cracked Solid Block (`Hex8` 3D XFEM: symmetric 3D COD > 0 + 3D `K_I` within `< 6%` of plane-strain Tada)
//! 5. L1 Micro-Operator Registration (`xfem.solve_crack` & `xfem.propagate_crack` via `OperatorRegistry` + `StateBag`)

use kernel::operator::{MicroPipeline, OperatorRegistry, PipelineStep};
use kernel::session::CancellationToken;
use kernel::state_bag::StateBag;
use plugin_xfem::{
    compute_sif_2d, griffith_inclined_exact, propagate_crack_2d, register_xfem_operators,
    solve_xfem_2d, solve_xfem_3d_block, tada_sent_ki, BoundaryConditions2D, Crack2D,
    ElasticMaterial2D, ElasticMaterial3D, Mesh2D, Mesh3D, PlaneMode, PropagationConfig,
    Xfem3DConfig, XfemConfig2D, XfemCrackCaseArtifact, XfemCrackResultArtifact,
    XfemPropagationResultArtifact, OP_XFEM_PROPAGATE_CRACK, OP_XFEM_SOLVE_CRACK,
    SLOT_XFEM_CASE, SLOT_XFEM_PROPAGATION_RESULT, SLOT_XFEM_RESULT,
};
use serde_json::json;
use std::sync::Arc;

#[test]
fn golden_1_sent_mode1_tada_paris_irwin_nonconforming_interior_crack() {
    let w = 1.0_f64;
    let h = 2.0_f64;
    let sigma = 1.0e6_f64;
    let mesh = Mesh2D::try_new(0.0, w, 0.0, h, 26, 52).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);

    // Strictly non-conforming crack height off grid lines (y_crack = 1.0 + 0.37 * hy)
    let y_crack = 0.5 * h + 0.37 * mesh.hy();
    assert!(((y_crack / mesh.hy()).fract() - 0.37).abs() < 1e-12);

    for a_over_w in [0.3_f64, 0.4_f64] {
        let a = a_over_w * w;
        let crack = Crack2D::edge_crack([0.0, y_crack], [a, y_crack]).unwrap();
        let sol = solve_xfem_2d(&mesh, &crack, mat, &bc, XfemConfig2D::default()).unwrap();
        let sif = compute_sif_2d(&sol, 0, 2.6 * mesh.h_char());
        let ki_exact = tada_sent_ki(sigma, a, w);
        let rel_err = (sif.ki - ki_exact).abs() / ki_exact;
        let mode_mix = (sif.kii / sif.ki).abs();

        assert!(
            sol.backward_error < 1e-9,
            "SENT a/W={a_over_w}: backward_error={:.3e}",
            sol.backward_error
        );
        assert!(
            rel_err < 0.035,
            "SENT a/W={a_over_w}: K_I={:.4e} vs Tada={:.4e} (rel_err={:.2}% >= 3.5%)",
            sif.ki,
            ki_exact,
            rel_err * 100.0
        );
        assert!(
            mode_mix < 0.02,
            "SENT a/W={a_over_w}: |K_II/K_I|={:.4} >= 0.02",
            mode_mix
        );

        // Positive crack opening displacement along the crack faces
        let cod = sol.crack_opening_profile(16);
        assert!(!cod.is_empty());
        assert!(
            cod.iter().all(|c| c.delta_un > 0.0),
            "SENT a/W={a_over_w}: expected strictly positive COD across crack"
        );
    }
}

#[test]
fn golden_2_mixed_mode_45deg_inclined_center_crack_griffith() {
    let w = 2.0_f64;
    let h = 4.0_f64;
    let a = 0.22_f64; // 2a / W = 0.22 <= 0.25
    let beta_deg = 45.0_f64;
    let beta_rad = beta_deg.to_radians();
    let sigma = 1.0e6_f64;

    let mesh = Mesh2D::try_new(0.0, w, 0.0, h, 36, 72).unwrap();
    let center = [0.5 * w + 0.19 * mesh.hx(), 0.5 * h + 0.23 * mesh.hy()];
    let crack = Crack2D::center_crack(center, a, beta_rad).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);

    let sol = solve_xfem_2d(&mesh, &crack, mat, &bc, XfemConfig2D::default()).unwrap();
    assert!(sol.backward_error < 1e-8);
    assert_eq!(sol.enrichment.tips.len(), 2);

    let (ki_exact, kii_exact, theta_exact_deg) = griffith_inclined_exact(sigma, a, beta_rad);
    assert!((theta_exact_deg - (-53.1301)).abs() < 1e-3);

    // Check both crack tips of the symmetric 45 deg center crack!
    for tip_idx in 0..2 {
        let sif = compute_sif_2d(&sol, tip_idx, 2.5 * mesh.h_char());
        let err_i = (sif.ki - ki_exact).abs() / ki_exact;
        let err_ii = (sif.kii - kii_exact).abs() / kii_exact;
        let err_theta = (sif.theta_c_deg - theta_exact_deg).abs();

        assert!(
            err_i < 0.06,
            "45deg tip {tip_idx}: K_I={:.4e} vs exact={:.4e} (err={:.2}% >= 6%)",
            sif.ki,
            ki_exact,
            err_i * 100.0
        );
        assert!(
            err_ii < 0.06,
            "45deg tip {tip_idx}: K_II={:.4e} vs exact={:.4e} (err={:.2}% >= 6%)",
            sif.kii,
            kii_exact,
            err_ii * 100.0
        );
        assert!(
            err_theta < 3.0,
            "45deg tip {tip_idx}: theta_c={:.2} deg vs exact={:.2} deg (err={:.2} deg >= 3 deg)",
            sif.theta_c_deg,
            theta_exact_deg,
            err_theta
        );
    }
}

#[test]
fn golden_3_multistep_mixed_mode_propagation_zero_remeshing() {
    let w = 1.0_f64;
    let h = 2.0_f64;
    let sigma = 1.0e6_f64;
    let mesh = Mesh2D::try_new(0.0, w, 0.0, h, 24, 48).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);

    // Inclined 35 deg edge crack starting from left boundary (non-conforming)
    let init_angle_deg = 35.0_f64;
    let a0 = 0.22_f64;
    let mouth = [0.0, 0.91];
    let tip0 = [
        mouth[0] + a0 * init_angle_deg.to_radians().cos(),
        mouth[1] + a0 * init_angle_deg.to_radians().sin(),
    ];
    let initial_crack = Crack2D::edge_crack(mouth, tip0).unwrap();

    let cfg = PropagationConfig {
        num_steps: 9,
        step_length: 0.055,
        q_radius_factor: 2.5,
        xfem_cfg: XfemConfig2D::default(),
        max_kink_deg: 75.0,
        capture_split_meshes: false,
    };

    let prop = propagate_crack_2d(&mesh, &initial_crack, mat, &bc, cfg).unwrap();
    assert_eq!(prop.steps.len(), 10, "Expected 9 propagation steps (10 states)");

    let step0 = &prop.steps[0];
    let initial_mix = (step0.kii / step0.ki).abs();
    assert!(
        initial_mix > 0.35,
        "Initial 35 deg inclined edge crack should have strong mixed-mode K_II/K_I, got {initial_mix:.3}"
    );
    assert!(
        step0.theta_c_deg < -20.0,
        "Initial inclined crack should kink downward toward horizontal, got {:.2} deg",
        step0.theta_c_deg
    );

    // Verify every propagation step is numerically healthy with positive COD
    for rec in &prop.steps {
        assert!(rec.ki.is_finite() && rec.ki > 0.0, "Step {} K_I invalid: {}", rec.step, rec.ki);
        assert!(rec.kii.is_finite(), "Step {} K_II NaN/Inf", rec.step);
        assert!(
            rec.backward_error < 1e-8,
            "Step {} backward_error={:.3e}",
            rec.step,
            rec.backward_error
        );
        assert!(
            rec.min_cod > 0.0,
            "Step {} expected positive COD across all cut elements, got min_cod={:.3e}",
            rec.step,
            rec.min_cod
        );
    }

    // After kinking (steps 2..=9), crack runs nearly horizontal (pure Mode-I) and |K_II/K_I| < 0.15!
    for rec in &prop.steps[2..] {
        let mix = (rec.kii / rec.ki).abs();
        assert!(
            mix < 0.15,
            "Step {}: expected |K_II/K_I| < 0.15 after kink, got {:.4} (angle={:.2} deg)",
            rec.step,
            mix,
            rec.tip_angle_deg
        );
        assert!(
            rec.tip_angle_deg.abs() < 15.0,
            "Step {}: expected nearly horizontal propagation, got {:.2} deg",
            rec.step,
            rec.tip_angle_deg
        );
    }

    // K_I grows substantially as the crack lengthens across the fixed mesh
    let final_step = prop.steps.last().unwrap();
    assert!(
        final_step.ki > 1.5 * step0.ki,
        "Expected K_I to increase with crack length: step0={:.3e}, final={:.3e}",
        step0.ki,
        final_step.ki
    );
}

#[test]
fn golden_4_3d_hex8_cracked_solid_block_cod_and_ki() {
    let lx = 1.0_f64;
    let ly = 2.0_f64;
    let lz = 0.4_f64;
    let a = 0.3_f64;
    let sigma = 1.0e6_f64;

    let mesh = Mesh3D::try_new(lx, ly, lz, 16, 32, 4).unwrap();
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    // Non-conforming crack plane cutting strictly through interior Hex8 layer
    let y_crack = 0.5 * ly + 0.37 * mesh.hy();

    let cfg = Xfem3DConfig {
        crack_length: a,
        y_crack,
        sigma_tension: sigma,
        z_plane_strain_rollers: false,
        q_radius_factor: 2.5,
    };

    let sol = solve_xfem_3d_block(&mesh, mat, cfg).unwrap();
    assert!(sol.backward_error < 1e-8);
    assert!(!sol.heaviside_nodes.is_empty());
    assert!(!sol.front_nodes.is_empty());

    // 1. Verify clean 3D COD jump > 0 and exact symmetry across thickness z
    let cod = sol.cod_across_thickness(0.05, 9);
    assert_eq!(cod.len(), 9);
    for c in &cod {
        assert!(
            c.cod_y > 0.0,
            "3D COD at z={} must be > 0, got {}",
            c.z,
            c.cod_y
        );
    }
    let cod_mid = cod[4].cod_y;
    for k in 0..4 {
        let sym_diff = (cod[k].cod_y - cod[8 - k].cod_y).abs() / cod_mid;
        assert!(
            sym_diff < 1e-5,
            "3D COD thickness symmetry violated at z={} vs {}: rel_diff={:.3e}",
            cod[k].z,
            cod[8 - k].z,
            sym_diff
        );
    }

    // 2. Verify 3D K_I matches plane-strain Tada reference within < 6%
    let ki_tada = tada_sent_ki(sigma, a, lx);
    let rel_err = (sol.ki_avg - ki_tada).abs() / ki_tada;
    assert!(
        rel_err < 0.06,
        "3D Hex8 XFEM K_I_avg={:.4e} vs plane-strain Tada={:.4e} (rel_err={:.2}% >= 6%)",
        sol.ki_avg,
        ki_tada,
        rel_err * 100.0
    );

    // 3. Verify 3D split surface mesh separates upper/lower crack lips cleanly
    let split = sol.extract_split_surface_mesh();
    assert!(!split.vertices.is_empty() && !split.triangles.is_empty());
    assert!(split.von_mises.iter().all(|v| v.is_finite() && *v >= 0.0));
}

#[test]
fn golden_5_l1_operator_registry_xfem_solve_and_propagate() {
    let mut reg = OperatorRegistry::with_core_builtins();
    register_xfem_operators(&mut reg).unwrap();
    assert!(reg.contains(OP_XFEM_SOLVE_CRACK));
    assert!(reg.contains(OP_XFEM_PROPAGATE_CRACK));

    let mesh = Mesh2D::try_new(0.0, 1.0, 0.0, 2.0, 20, 40).unwrap();
    let y_crack = 1.0 + 0.37 * mesh.hy();
    let crack = Crack2D::edge_crack([0.0, y_crack], [0.3, y_crack]).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, 1.0e6);

    let mut bag = StateBag::new();
    bag.insert(
        SLOT_XFEM_CASE.to_string(),
        Arc::new(XfemCrackCaseArtifact {
            mesh,
            crack,
            material: mat,
            bc,
            cfg: XfemConfig2D::default(),
            q_radius_factor: 2.5,
        }),
    );

    let mut pipe = MicroPipeline::new("xfem_golden_pipeline");
    pipe.push(PipelineStep::new("sent_solve", OP_XFEM_SOLVE_CRACK))
        .push(
            PipelineStep::new("inclined_prop", OP_XFEM_PROPAGATE_CRACK)
                .with_params(json!({ "nx": 16, "ny": 32, "num_steps": 4, "step_length": 0.07 })),
        );

    let cancel = CancellationToken::new();
    let out = pipe.execute(&reg, &mut bag, &cancel).unwrap();

    let ki_op = out["sent_solve"]["ki"].as_f64().unwrap();
    let ki_tada = tada_sent_ki(1.0e6, 0.3, 1.0);
    assert!((ki_op - ki_tada).abs() / ki_tada < 0.04);
    assert!(bag.get::<XfemCrackResultArtifact>(SLOT_XFEM_RESULT).is_some());

    assert_eq!(out["inclined_prop"]["steps_completed"].as_u64().unwrap(), 4);
    assert!(bag
        .get::<XfemPropagationResultArtifact>(SLOT_XFEM_PROPAGATION_RESULT)
        .is_some());
}
