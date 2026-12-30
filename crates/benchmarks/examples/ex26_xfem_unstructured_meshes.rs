//! Example 26: Unstructured 2D (`Tri3`/`Quad4`/Holed) & 3D (`Tet4`/Curved Cylinder/Holed `Hex8`)
//! XFEM Fracture, Crack-Hole Attraction & Frictional Contact Benchmark.
//!
//! Run:
//!   cargo run --release -p benchmarks --example ex26_xfem_unstructured_meshes -- --json /tmp/gallery_data/ex26_xfem_unstructured_meshes.json

use plugin_xfem::{
    compute_front_sifs_3d, compute_sif_2d, propagate_crack_2d, propagate_crack_3d,
    solve_xfem_2d, solve_xfem_3d_contact, solve_xfem_3d_general, tada_sent_ki,
    uniaxial_compression_3d_y, BoundaryConditions2D, BoundaryConditions3D, ContactConfig3D,
    Crack2D, CrackSurface3D, ElasticMaterial2D, ElasticMaterial3D, LoadingProtocol3D, Mesh2D,
    Mesh3D, PlaneMode, PropagationConfig, PropagationConfig3D, XfemConfig2D,
};
use serde_json::json;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let json_path = args
        .windows(2)
        .find(|w| w[0] == "--json")
        .map(|w| w[1].clone());

    let t0 = Instant::now();
    let mat2 = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
    let mat3 = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();

    // =========================================================================
    // 1. 2D Mesh-Independence Study: Structured Quad4 vs Unstructured Tri3 vs Mixed Tri3+Quad4
    // =========================================================================
    let a_sent = 0.35_f64;
    let sigma = 1.0e6_f64;
    let ki_tada = tada_sent_ki(sigma, a_sent, 1.0);
    let sent_crack = Crack2D::edge_crack([0.0, 1.023], [a_sent, 1.023]).unwrap();

    let mut sent_comparison = Vec::new();
    for (label, mesh) in [
        ("Structured Quad4", Mesh2D::try_new(0.0, 1.0, 0.0, 2.0, 24, 48).unwrap()),
        ("Unstructured Tri3 (jitter=0.24)", Mesh2D::unstructured_tri3(0.0, 1.0, 0.0, 2.0, 24, 48, 0.24).unwrap()),
        ("Mixed Tri3+Quad4 (jitter=0.20)", Mesh2D::mixed_tri_quad_plate(0.0, 1.0, 0.0, 2.0, 24, 48, 0.20).unwrap()),
    ] {
        let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);
        let sol = solve_xfem_2d(&mesh, &sent_crack, mat2, &bc, XfemConfig2D::default()).unwrap();
        let sif = compute_sif_2d(&sol, 0, 2.6 * mesh.h_char());
        let err_pct = (sif.ki - ki_tada).abs() / ki_tada * 100.0;
        println!(
            "[2D SENT] {:<32} elems={:4} K_I={:.4} vs Tada={:.4} MPa*sqrt(m) (err={:.2}%, |K_II/K_I|={:.4})",
            label,
            mesh.num_elems(),
            sif.ki * 1e-6,
            ki_tada * 1e-6,
            err_pct,
            (sif.kii / sif.ki).abs()
        );
        sent_comparison.push(json!({
            "label": label,
            "num_elems": mesh.num_elems(),
            "num_nodes": mesh.num_nodes(),
            "ki_mpa": sif.ki * 1e-6,
            "ki_tada_mpa": ki_tada * 1e-6,
            "kii_mpa": sif.kii * 1e-6,
            "rel_err_pct": err_pct,
        }));
    }

    // =========================================================================
    // 2. 2D Non-Convex Circular-Hole Plate (Unstructured Tri3 Radial Mesh) — Crack Attracted by Hole!
    // =========================================================================
    let hole_center = [0.52, 1.10];
    let hole_radius = 0.16;
    let hole_mesh_2d =
        Mesh2D::plate_with_hole(1.0, 2.0, hole_center, hole_radius, 12, 16, true).unwrap();
    let bc_hole_2d = BoundaryConditions2D::uniaxial_tension_y(&hole_mesh_2d, sigma);
    let crack_hole_2d = Crack2D::edge_crack([0.0, 0.90], [0.24, 0.90]).unwrap();

    let prop_hole_2d = propagate_crack_2d(
        &hole_mesh_2d,
        &crack_hole_2d,
        mat2,
        &bc_hole_2d,
        PropagationConfig {
            num_steps: 9,
            step_length: 0.042,
            q_radius_factor: 2.5,
            xfem_cfg: XfemConfig2D::default(),
            max_kink_deg: 45.0,
            capture_split_meshes: true,
        },
    )
    .unwrap();

    let hole_2d_frames: Vec<_> = prop_hole_2d
        .steps
        .iter()
        .map(|s| {
            let sm = s.split_mesh.as_ref().unwrap();
            json!({
                "step": s.step,
                "tip_pos": s.tip_pos,
                "crack_length": s.crack_length,
                "ki_mpa": s.ki * 1e-6,
                "kii_mpa": s.kii * 1e-6,
                "theta_c_deg": s.theta_c_deg,
                "crack_polyline": s.crack_polyline,
                "vertices": sm.vertices,
                "triangles": sm.triangles,
                "edges": sm.edges,
                "aux_edges": sm.aux_edges,
                "displacements": sm.displacements,
                "von_mises": sm.von_mises,
            })
        })
        .collect();
    let tip2d_end = *prop_hole_2d.final_crack.points.last().unwrap();
    println!(
        "[2D Holed Tri3 Plate] {} steps: tip ({:.3}, {:.3}) -> ({:.3}, {:.3}) curving toward hole ({:.2}, {:.2})",
        prop_hole_2d.steps.len() - 1,
        0.24,
        0.90,
        tip2d_end[0],
        tip2d_end[1],
        hole_center[0],
        hole_center[1]
    );

    // =========================================================================
    // 3. 3D Unstructured Tet4 SENT + 3D Curved Tet4 Cylinder Frictional Contact
    // =========================================================================
    let mesh_tet = Mesh3D::unstructured_tet4(1.0, 2.0, 0.4, 8, 16, 3, 0.14).unwrap();
    let surf_tet = CrackSurface3D::through_edge_crack([0.0, 1.03], 0.30, 0.0, 0.0, 0.4, 3).unwrap();
    let bc_tet = BoundaryConditions3D::uniaxial_tension_y(&mesh_tet, sigma);
    let sol_tet = solve_xfem_3d_general(&mesh_tet, &surf_tet, mat3, &bc_tet).unwrap();
    let sifs_tet = compute_front_sifs_3d(&sol_tet, 2.4 * mesh_tet.h_char(), 1.8 * mesh_tet.h_char());
    let ki_tet_avg = sifs_tet.iter().map(|s| s.ki).sum::<f64>() / (sifs_tet.len() as f64);
    let ki_tada_3d = tada_sent_ki(sigma, 0.30, 1.0);
    let tet_err_pct = (ki_tet_avg - ki_tada_3d).abs() / ki_tada_3d * 100.0;
    println!(
        "[3D Unstructured Tet4 SENT] elems={} K_I={:.4} vs Tada={:.4} MPa*sqrt(m) (err={:.2}%)",
        mesh_tet.num_elems(),
        ki_tet_avg * 1e-6,
        ki_tada_3d * 1e-6,
        tet_err_pct
    );

    let cyl_mesh = Mesh3D::cylinder_tet4(0.5, 1.6, 3, 14, 10).unwrap();
    let bc_cyl = uniaxial_compression_3d_y(&cyl_mesh, sigma);
    let n_45 = [
        -std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
        0.0,
    ];
    let penny_cyl = CrackSurface3D::penny_shaped([0.0, 0.8, 0.0], 0.24, n_45, 20).unwrap();
    let csol_cyl = solve_xfem_3d_contact(
        &cyl_mesh,
        &penny_cyl,
        mat3,
        &bc_cyl,
        ContactConfig3D {
            friction_mu: 0.3,
            ..Default::default()
        },
    )
    .unwrap();
    let cyl_split = csol_cyl.base.extract_split_surface_mesh();
    let cyl_overlay = csol_cyl.base.extract_crack_surface_overlay();
    println!(
        "[3D Tet4 Cylinder Contact] elems={} max_pen={:.2e} slip={} stick={} open={}",
        cyl_mesh.num_elems(),
        csol_cyl.max_penetration,
        csol_cyl.num_slip_pts,
        csol_cyl.num_stick_pts,
        csol_cyl.num_open_pts
    );

    // =========================================================================
    // 4. 3D Non-Box Curved Holed Hex8 Solid — 3D Crack Deflecting Toward Through-Hole!
    // =========================================================================
    let lz = 0.35_f64;
    let hole_mesh_3d =
        Mesh3D::plate_with_hole_hex8(1.0, 2.0, lz, hole_center, hole_radius, 8, 10, 3).unwrap();
    let bc_hole_3d = BoundaryConditions3D::uniaxial_tension_y(&hole_mesh_3d, sigma);
    let surf_hole_3d =
        CrackSurface3D::through_edge_crack([0.0, 0.90], 0.24, 0.0, 0.0, lz, 3).unwrap();
    let prop_hole_3d = propagate_crack_3d(
        &hole_mesh_3d,
        &surf_hole_3d,
        mat3,
        Some(&bc_hole_3d),
        PropagationConfig3D {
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
            capture_visuals: true,
        },
    )
    .unwrap();

    let hole_3d_frames: Vec<_> = prop_hole_3d
        .steps
        .iter()
        .map(|s| {
            let sm = s.split_mesh.as_ref().unwrap();
            let ov = s.crack_overlay.as_ref().unwrap();
            json!({
                "frame": s.frame_index,
                "crack_area": s.crack_area,
                "ki_mpa": s.ki_avg * 1e-6,
                "kii_mpa": s.kii_avg * 1e-6,
                "front_polyline": s.front_polyline,
                "vertices": sm.vertices,
                "triangles": sm.triangles,
                "edges": sm.edges,
                "aux_edges": sm.aux_edges,
                "displacements": sm.displacements,
                "von_mises": sm.von_mises,
                "crack_overlay": {
                    "vertices": ov.vertices,
                    "triangles": ov.triangles,
                    "displacements": ov.displacements,
                    "front_polyline": ov.front_polyline,
                    "front_displacements": ov.front_displacements,
                }
            })
        })
        .collect();
    let y3d_end: f64 = prop_hole_3d
        .final_surface
        .front
        .iter()
        .map(|f| f.pos[1])
        .sum::<f64>()
        / (prop_hole_3d.final_surface.front.len() as f64);
    println!(
        "[3D Holed Hex8 Solid] {} steps: front y_avg {:.3} -> {:.3} curving toward hole",
        prop_hole_3d.steps.len() - 1,
        0.90,
        y3d_end
    );

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("Done ex26_xfem_unstructured_meshes in {:.1} ms", elapsed_ms);

    if let Some(path) = json_path {
        let out = json!({
            "id": "ex26_xfem_unstructured_meshes",
            "title": "Ex26 · Unstructured 2D (Tri3/Quad4/Holed) & 3D (Tet4/Cylinder/Holed Hex8) XFEM",
            "elapsed_ms": elapsed_ms,
            "plot_data": {
                "sent_comparison": sent_comparison,
                "holed_plate_2d": {
                    "hole_center": hole_center,
                    "hole_radius": hole_radius,
                    "num_elems": hole_mesh_2d.num_elems(),
                    "num_nodes": hole_mesh_2d.num_nodes(),
                    "final_crack_polyline": prop_hole_2d.final_crack.points,
                    "frames": hole_2d_frames,
                },
                "tet4_sent_3d": {
                    "num_elems": mesh_tet.num_elems(),
                    "ki_mpa": ki_tet_avg * 1e-6,
                    "ki_tada_mpa": ki_tada_3d * 1e-6,
                    "rel_err_pct": tet_err_pct,
                },
                "tet4_cylinder_contact": {
                    "num_elems": cyl_mesh.num_elems(),
                    "max_penetration": csol_cyl.max_penetration,
                    "num_slip_pts": csol_cyl.num_slip_pts,
                    "num_stick_pts": csol_cyl.num_stick_pts,
                    "num_open_pts": csol_cyl.num_open_pts,
                    "vertices": cyl_split.vertices,
                    "triangles": cyl_split.triangles,
                    "edges": cyl_split.edges,
                    "aux_edges": cyl_split.aux_edges,
                    "displacements": cyl_split.displacements,
                    "von_mises": cyl_split.von_mises,
                    "crack_overlay": {
                        "vertices": cyl_overlay.vertices,
                        "triangles": cyl_overlay.triangles,
                        "displacements": cyl_overlay.displacements,
                        "front_polyline": cyl_overlay.front_polyline,
                        "front_displacements": cyl_overlay.front_displacements,
                    }
                },
                "holed_solid_3d": {
                    "hole_center": hole_center,
                    "hole_radius": hole_radius,
                    "num_elems": hole_mesh_3d.num_elems(),
                    "frames": hole_3d_frames,
                }
            }
        });
        if let Some(parent) = std::path::Path::new(&path).parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&path, serde_json::to_string(&out).unwrap()).unwrap();
        println!("Saved JSON to {}", path);
    }
}
