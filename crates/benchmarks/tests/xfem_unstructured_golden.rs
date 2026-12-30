//! Golden verification benchmarks for Unstructured 2D (`Tri3` / `Quad4` / Mixed / Holed)
//! and Unstructured 3D (`Tet4` / Curved `Hex8` / Circular Cylinder / Holed 3D Solid) XFEM:
//! 1. 2D Mesh-Independence: Perturbed `Tri3` & Mixed `Tri3+Quad4` SENT vs Tada-Paris-Irwin exact `K_I`
//! 2. 2D Non-Convex Circular-Hole Plate (`Tri3` radial O-grid): Crack curves upward toward the hole!
//! 3. 3D Unstructured Perturbed `Tet4` SENT vs Tada reference + 3D Curved `Tet4` Circular Cylinder
//!    under uniaxial compression with frictional contact (zero penetration + Coulomb slip!)
//! 4. 3D Non-Box Curved Holed `Hex8` Solid: Multi-step 3D crack propagation deflecting toward the hole!

use plugin_xfem::{
    compute_front_sifs_3d, compute_sif_2d, propagate_crack_2d, propagate_crack_3d,
    solve_xfem_2d, solve_xfem_3d_contact, solve_xfem_3d_general, tada_sent_ki,
    uniaxial_compression_3d_y, BoundaryConditions2D, BoundaryConditions3D, ContactConfig3D,
    Crack2D, CrackSurface3D, ElasticMaterial2D, ElasticMaterial3D, LoadingProtocol3D, Mesh2D,
    Mesh3D, PlaneMode, PropagationConfig, PropagationConfig3D, XfemConfig2D,
};

#[test]
fn golden_2d_unstructured_tri3_and_mixed_sent_match_tada() {
    let w = 1.0_f64;
    let h = 2.0_f64;
    let a = 0.35_f64;
    let sigma = 1.0e6_f64;
    let y_crack = 1.023_f64;
    let crack = Crack2D::edge_crack([0.0, y_crack], [a, y_crack]).unwrap();
    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let ki_exact = tada_sent_ki(sigma, a, w);

    // 1. Pure perturbed unstructured Tri3 mesh
    let mesh_tri = Mesh2D::unstructured_tri3(0.0, w, 0.0, h, 24, 48, 0.24).unwrap();
    assert!(!mesh_tri.is_structured());
    let bc_tri = BoundaryConditions2D::uniaxial_tension_y(&mesh_tri, sigma);
    let sol_tri = solve_xfem_2d(&mesh_tri, &crack, mat, &bc_tri, XfemConfig2D::default()).unwrap();
    assert!(sol_tri.backward_error < 1e-8);
    let sif_tri = compute_sif_2d(&sol_tri, 0, 2.6 * mesh_tri.h_char());
    let err_tri = (sif_tri.ki - ki_exact).abs() / ki_exact;
    assert!(
        err_tri < 0.04,
        "Unstructured Tri3 SENT K_I={:.4e} vs Tada={:.4e} (err={:.2}%)",
        sif_tri.ki,
        ki_exact,
        err_tri * 100.0
    );
    assert!(
        (sif_tri.kii / sif_tri.ki).abs() < 0.03,
        "Unstructured Tri3 parasitic |K_II/K_I|={:.4}",
        (sif_tri.kii / sif_tri.ki).abs()
    );

    // 2. Mixed Tri3 + distorted Quad4 hybrid mesh
    let mesh_mix = Mesh2D::mixed_tri_quad_plate(0.0, w, 0.0, h, 24, 48, 0.20).unwrap();
    assert!(!mesh_mix.is_structured());
    let bc_mix = BoundaryConditions2D::uniaxial_tension_y(&mesh_mix, sigma);
    let sol_mix = solve_xfem_2d(&mesh_mix, &crack, mat, &bc_mix, XfemConfig2D::default()).unwrap();
    assert!(sol_mix.backward_error < 1e-8);
    let sif_mix = compute_sif_2d(&sol_mix, 0, 2.6 * mesh_mix.h_char());
    let err_mix = (sif_mix.ki - ki_exact).abs() / ki_exact;
    assert!(
        err_mix < 0.04,
        "Mixed Tri3+Quad4 SENT K_I={:.4e} vs Tada={:.4e} (err={:.2}%)",
        sif_mix.ki,
        ki_exact,
        err_mix * 100.0
    );
    assert!(
        (sif_mix.kii / sif_mix.ki).abs() < 0.03,
        "Mixed Tri3+Quad4 parasitic |K_II/K_I|={:.4}",
        (sif_mix.kii / sif_mix.ki).abs()
    );
}

#[test]
fn golden_2d_circular_hole_plate_attracts_propagating_crack() {
    let w = 1.0_f64;
    let h = 2.0_f64;
    let hole_center = [0.52, 1.10];
    let hole_radius = 0.16;
    // Unstructured Tri3 radial O-grid around a genuine interior circular hole!
    let mesh = Mesh2D::plate_with_hole(w, h, hole_center, hole_radius, 12, 16, true).unwrap();
    // Verify interior of hole is genuinely absent from the mesh!
    assert!(mesh.locate_elem(hole_center).is_none());

    let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, 1.0e6);
    let y0 = 0.90_f64;
    let crack = Crack2D::edge_crack([0.0, y0], [0.24, y0]).unwrap();

    let cfg = PropagationConfig {
        num_steps: 9,
        step_length: 0.042,
        q_radius_factor: 2.5,
        xfem_cfg: XfemConfig2D::default(),
        max_kink_deg: 45.0,
        capture_split_meshes: false,
    };

    let prop = propagate_crack_2d(&mesh, &crack, mat, &bc, cfg).unwrap();
    assert!(prop.steps.len() >= 5, "Expected >= 5 propagation steps, got {}", prop.steps.len());

    let tip_end = *prop.final_crack.points.last().unwrap();
    assert!(
        tip_end[1] > y0 + 0.03,
        "Circular hole above crack must attract crack upward: y0={y0:.3} -> y_end={:.3}",
        tip_end[1]
    );
    for rec in &prop.steps {
        assert!(rec.backward_error < 1e-7);
        assert!(rec.ki > 0.0 && rec.min_cod > 0.0);
    }
}

#[test]
fn golden_3d_unstructured_tet4_sent_and_curved_cylinder_contact() {
    // 1. Unstructured perturbed Tet4 SENT block vs Tada plane-strain K_I
    let mesh_tet = Mesh3D::unstructured_tet4(1.0, 2.0, 0.4, 8, 16, 3, 0.14).unwrap();
    assert!(!mesh_tet.is_structured());
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let a = 0.30_f64;
    let sigma = 1.0e6_f64;
    let surf = CrackSurface3D::through_edge_crack([0.0, 1.03], a, 0.0, 0.0, 0.4, 3).unwrap();
    let bc = BoundaryConditions3D::uniaxial_tension_y(&mesh_tet, sigma);

    let sol = solve_xfem_3d_general(&mesh_tet, &surf, mat, &bc).unwrap();
    assert!(sol.backward_error < 1e-6, "Tet4 backward_error={}", sol.backward_error);
    let h = mesh_tet.h_char();
    let sifs = compute_front_sifs_3d(&sol, 2.4 * h, 1.8 * h);
    let ki_avg = sifs.iter().map(|s| s.ki).sum::<f64>() / (sifs.len() as f64);
    let ki_tada = tada_sent_ki(sigma, a, 1.0);
    let rel_err = (ki_avg - ki_tada).abs() / ki_tada;
    assert!(
        rel_err < 0.08,
        "Unstructured Tet4 3D SENT K_I={:.4e} vs Tada={:.4e} (err={:.2}%)",
        ki_avg,
        ki_tada,
        rel_err * 100.0
    );

    // 2. Curved 3D circular cylinder (`Tet4`) with inclined internal crack under uniaxial compression + friction!
    let cyl = Mesh3D::cylinder_tet4(0.5, 1.6, 3, 12, 10).unwrap();
    assert!(cyl.locate_elem([0.48, 0.8, 0.48]).is_none()); // Outside circular cross-section!
    let bc_cyl = uniaxial_compression_3d_y(&cyl, 1.0e6);
    // Internal 45-deg penny-shaped crack inside the cylinder!
    let n_inclined = [-std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::FRAC_1_SQRT_2, 0.0];
    let penny = CrackSurface3D::penny_shaped([0.0, 0.8, 0.0], 0.22, n_inclined, 16).unwrap();

    let csol = solve_xfem_3d_contact(
        &cyl,
        &penny,
        mat,
        &bc_cyl,
        ContactConfig3D {
            friction_mu: 0.3,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        csol.max_penetration < 1e-8,
        "3D Tet4 cylinder crack penetrated: {:.3e}",
        csol.max_penetration
    );
    assert!(
        csol.num_slip_pts + csol.num_stick_pts > 0,
        "Inclined crack inside compressed 3D Tet4 cylinder must be in frictional contact"
    );
    let split = csol.base.extract_split_surface_mesh();
    assert!(!split.vertices.is_empty() && !split.triangles.is_empty());
}

#[test]
fn golden_3d_holed_hex8_solid_crack_deflects_toward_hole() {
    let w = 1.0_f64;
    let h = 2.0_f64;
    let lz = 0.35_f64;
    let hole_center = [0.52, 1.10];
    let hole_radius = 0.16;
    let mesh =
        Mesh3D::plate_with_hole_hex8(w, h, lz, hole_center, hole_radius, 8, 10, 3).unwrap();
    assert!(mesh.locate_elem([hole_center[0], hole_center[1], 0.5 * lz]).is_none());

    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let bc = BoundaryConditions3D::uniaxial_tension_y(&mesh, 1.0e6);
    let y0 = 0.90_f64;
    let surf = CrackSurface3D::through_edge_crack([0.0, y0], 0.24, 0.0, 0.0, lz, 3).unwrap();

    let cfg = PropagationConfig3D {
        protocol: LoadingProtocol3D::ConstantLoadSteps {
            num_growth_steps: 5,
        },
        step_length: 0.055,
        q_radius_factor: 2.3,
        q_half_len_factor: 1.6,
        growth_exponent: 0.0,
        max_kink_deg: 40.0,
        max_twist_deg: 0.0,
        enable_twist: false,
        smooth_alpha: 0.12,
        capture_visuals: false,
    };

    let res = propagate_crack_3d(&mesh, &surf, mat, Some(&bc), cfg).unwrap();
    assert!(res.steps.len() >= 5);
    let y_avg_end: f64 = res
        .final_surface
        .front
        .iter()
        .map(|f| f.pos[1])
        .sum::<f64>()
        / (res.final_surface.front.len() as f64);
    assert!(
        y_avg_end > y0 + 0.02,
        "3D holed Hex8 solid crack must deflect upward toward through-hole: y0={y0:.3} -> y_end={y_avg_end:.3}"
    );
}
