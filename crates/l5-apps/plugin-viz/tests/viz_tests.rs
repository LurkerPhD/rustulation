//! Comprehensive unit & integration tests for `plugin-viz`.

use std::env;
use std::fs;
use std::path::PathBuf;

use kernel::plugin::{PluginRegistry, ThreadSafety};
use kernel::telemetry::DiagnosticError;
use plugin_viz::{
    mesh_to_vtu_xml, particles_to_vtp_xml, plugin_descriptors, register_plugins,
    render_gallery_launcher_html, render_standalone_scene_html, vectors_to_vtp_xml, viewer_url,
    write_gallery_launcher_html, write_scene_vtu, write_vectors_vtp, write_vtp, write_vtu,
    VizCurvePanel, VizCurveSeries, VizManifest, VizMesh, VizParticleFrame, VizParticles,
    VizPluginError, VizScalarField, VizScene, VizSummary, VizVectors, VIZ_EXPORTER_ID, VIZ_SLOT,
};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = env::temp_dir().join(format!(
        "rustulation_plugin_viz_test_{tag}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn plugin_registration_matches_l5_contract() {
    let descriptors = plugin_descriptors();
    assert_eq!(descriptors.len(), 1);
    assert_eq!(descriptors[0].id, VIZ_EXPORTER_ID);
    assert_eq!(descriptors[0].slot, VIZ_SLOT);
    assert_eq!(descriptors[0].thread_safety, ThreadSafety::SendSync);
    assert!(descriptors[0].deterministic);

    let mut reg = PluginRegistry::new();
    register_plugins(&mut reg).unwrap();
    let registered = reg.get(VIZ_EXPORTER_ID).expect("viz exporter registered");
    assert_eq!(registered.version, plugin_viz::crate_version());
}

#[test]
fn hex8_grid_extracts_only_exterior_surface_faces() {
    // 2x2x2 Hex8 grid => 3x3x3 = 27 vertices.
    // Exterior boundary has 6 sides * (2x2 quads) = 24 quads => 48 triangles.
    // Interior shared faces (12 faces) MUST be culled!
    let mesh = VizMesh::from_hex8_grid(2, 2, 2, [0.0, 0.0, 0.0], [2.0, 1.0, 1.0]);
    assert_eq!(mesh.vertices.len(), 27);
    assert_eq!(mesh.triangles.len(), 48);
    assert!(!mesh.edges.is_empty());
    mesh.validate().unwrap();

    let bounds = mesh.bounds();
    assert_eq!(bounds[0], [0.0, 0.0, 0.0]);
    assert_eq!(bounds[1], [2.0, 1.0, 1.0]);
}

#[test]
fn surface_extractors_for_tet4_quad4_quad8_tri3_are_valid() {
    // Tet4: 2 tets sharing face (0,1,2) => 6 exterior faces total (8 - 2 shared).
    let tet_verts = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ];
    let tets = vec![[0, 1, 2, 3], [0, 2, 1, 4]];
    let tet_mesh = VizMesh::from_tet4_cells(tet_verts, &tets);
    assert_eq!(tet_mesh.triangles.len(), 6);
    tet_mesh.validate().unwrap();

    // Quad4 structured 3x2 grid => 12 vertices, 6 quads => 12 triangles, 17 unique edges.
    let q4_mesh = VizMesh::from_quad4_grid(3, 2, [0.0, 0.0], [3.0, 2.0]);
    assert_eq!(q4_mesh.vertices.len(), 12);
    assert_eq!(q4_mesh.triangles.len(), 12);
    assert_eq!(q4_mesh.edges.len(), 17);
    q4_mesh.validate().unwrap();

    // Quad8 single serendipity element => 6 triangles, 8 perimeter edges.
    let q8_verts = vec![
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [2.0, 2.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],
        [2.0, 1.0, 0.0],
        [1.0, 2.0, 0.0],
        [0.0, 1.0, 0.0],
    ];
    let q8_mesh = VizMesh::from_quad8_cells(q8_verts, &[[0, 1, 2, 3, 4, 5, 6, 7]]);
    assert_eq!(q8_mesh.triangles.len(), 6);
    assert_eq!(q8_mesh.edges.len(), 8);
    q8_mesh.validate().unwrap();

    // Tri3
    let tri_verts = vec![
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ];
    let tri_mesh = VizMesh::from_tri3_cells(tri_verts, &[[0, 1, 2], [1, 3, 2]]);
    assert_eq!(tri_mesh.triangles.len(), 2);
    assert_eq!(tri_mesh.edges.len(), 5);
    tri_mesh.validate().unwrap();
}

#[test]
fn full_3d_transient_scene_roundtrip_json_vtk_and_html() {
    let dir = temp_dir("roundtrip");

    let mut mesh = VizMesh::from_hex8_grid(4, 1, 1, [0.0, 0.0, 0.0], [1.0, 0.2, 0.2]);
    let nv = mesh.vertices.len();

    let n_frames = 5;
    let mut frame_times = Vec::with_capacity(n_frames);
    let mut scalar_frames = Vec::with_capacity(n_frames);
    let mut disp_frames = Vec::with_capacity(n_frames);
    for k in 0..n_frames {
        let t = k as f32 * 0.01;
        frame_times.push(t);
        let phase = (t * 50.0).sin();
        let mut s_frame = Vec::with_capacity(nv);
        let mut d_frame = Vec::with_capacity(nv);
        for v in &mesh.vertices {
            let xi = v[0];
            let uy = 0.05 * xi * xi * phase;
            s_frame.push((1.0 - xi) * 120.0 * phase.abs());
            d_frame.push([0.0, uy, 0.0]);
        }
        scalar_frames.push(s_frame);
        disp_frames.push(d_frame);
    }

    mesh.scalar_fields
        .push(VizScalarField::from_frames("von_mises", "MPa", scalar_frames));
    mesh.disp_frames = disp_frames;
    mesh.frame_times = frame_times.clone();
    mesh.time_unit = "s".to_string();

    let vectors = VizVectors::from_raw_vectors(
        "velocity",
        "m/s",
        vec![[0.2, 0.1, 0.1], [0.8, 0.1, 0.1]],
        &[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        0.15,
    );

    let mut scene = VizScene::new(
        "test_3d_cantilever",
        "3D Hex8 Transient Cantilever",
        "FEM",
        3,
        VizSummary {
            model: "4x1x1 Hex8 cantilever".into(),
            computed: "Tip u_y peak = 0.050".into(),
            reference: "Analytical Euler-Bernoulli".into(),
            badge: "误差 < 0.1%".into(),
            example_cmd: "cargo run --release -p benchmarks --example ex19_fem_3d_solid_transient_modal".into(),
            vtu_file: Some("test_3d_cantilever.vtu".into()),
        },
    );
    scene.is_transient = true;
    scene.mesh = Some(mesh);
    scene.vectors = Some(vectors);
    scene.curves.push(VizCurvePanel {
        title: "Tip Deflection vs Time".into(),
        x_label: "t (s)".into(),
        y_label: "u_y (m)".into(),
        y_log: false,
        series: vec![
            VizCurveSeries {
                name: "SOL 109".into(),
                x: frame_times.clone(),
                y: vec![0.0, 0.024, 0.042, 0.050, 0.045],
                style: "line".into(),
                color: "#2563eb".into(),
            },
            VizCurveSeries {
                name: "Reference".into(),
                x: frame_times.clone(),
                y: vec![0.0, 0.024, 0.042, 0.050, 0.045],
                style: "dashed".into(),
                color: "#dc2626".into(),
            },
        ],
        frame_cursor_x: frame_times,
    });

    assert_eq!(scene.frame_count(), 5);
    scene.validate().unwrap();

    // JSON roundtrip
    let scene_path = dir.join("test_3d_cantilever.json");
    scene.write_json(&scene_path).unwrap();
    let loaded = VizScene::from_json_file(&scene_path).unwrap();
    assert_eq!(loaded, scene);

    // Manifest roundtrip
    let manifest = VizManifest::new(
        "Test Gallery",
        vec![scene.manifest_entry("test_3d_cantilever.json")],
    );
    let manifest_path = dir.join("manifest.json");
    manifest.write_json(&manifest_path).unwrap();
    let loaded_manifest = VizManifest::from_json_file(&manifest_path).unwrap();
    assert_eq!(loaded_manifest.scenes.len(), 1);
    assert_eq!(loaded_manifest.scenes[0].frame_count, 5);
    assert!(loaded_manifest.scenes[0].is_transient);
    assert!(loaded_manifest.scenes[0].has_mesh);
    assert!(loaded_manifest.scenes[0].has_vectors);

    // VTK .vtu export
    let vtu_path = dir.join("test_3d_cantilever.vtu");
    write_scene_vtu(&scene, 2, &vtu_path).unwrap();
    let vtu_xml = fs::read_to_string(&vtu_path).unwrap();
    assert!(vtu_xml.contains("<VTKFile type=\"UnstructuredGrid\""));
    assert!(vtu_xml.contains("Name=\"von_mises\""));
    assert!(vtu_xml.contains("Name=\"displacement\" NumberOfComponents=\"3\""));
    assert!(vtu_xml.contains("Name=\"connectivity\""));
    assert!(vtu_xml.contains("Name=\"types\""));

    // Direct mesh write_vtu + vectors write_vectors_vtp
    let vtu_xml2 = mesh_to_vtu_xml(scene.mesh.as_ref().unwrap(), 0).unwrap();
    assert!(vtu_xml2.contains("NumberOfPoints=\"20\""));
    let direct_vtu = dir.join("direct.vtu");
    write_vtu(scene.mesh.as_ref().unwrap(), 0, &direct_vtu).unwrap();
    assert!(direct_vtu.is_file());

    let vec_vtp_path = dir.join("vectors.vtp");
    write_vectors_vtp(scene.vectors.as_ref().unwrap(), &vec_vtp_path).unwrap();
    let vec_vtp_xml = vectors_to_vtp_xml(scene.vectors.as_ref().unwrap()).unwrap();
    assert!(vec_vtp_xml.contains("<VTKFile type=\"PolyData\""));
    assert!(vec_vtp_xml.contains("Name=\"velocity\" NumberOfComponents=\"3\""));

    // HTML launcher export
    assert_eq!(
        viewer_url("docs/viz/index.html", "test_3d_cantilever"),
        "docs/viz/index.html?case=test_3d_cantilever"
    );
    let launcher_html = render_gallery_launcher_html(&scene, "../viz/index.html");
    assert!(launcher_html.contains("../viz/index.html?case=test_3d_cantilever"));
    let standalone_html = render_standalone_scene_html(&scene, "../viz/index.html");
    assert!(standalone_html.contains("test_3d_cantilever.vtu"));

    let launcher_path = dir.join("launcher.html");
    write_gallery_launcher_html(&scene, "docs/viz/index.html", &launcher_path).unwrap();
    assert!(launcher_path.is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn particles_vtp_export_and_error_handling() {
    let dir = temp_dir("particles");

    let particles = VizParticles::from_frames(
        0.015,
        "speed",
        "m/s",
        vec![0.0, 0.05],
        "s",
        vec![
            VizParticleFrame {
                positions: vec![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
                scalars: vec![0.0, 1.5],
            },
            VizParticleFrame {
                positions: vec![[0.15, 0.18, 0.3], [0.45, 0.42, 0.6]],
                scalars: vec![0.8, 2.2],
            },
        ],
    );
    assert!((particles.scalar_min - 0.0).abs() < 1e-6);
    assert!((particles.scalar_max - 2.2).abs() < 1e-6);
    particles.validate().unwrap();

    let vtp_xml = particles_to_vtp_xml(&particles, 1).unwrap();
    assert!(vtp_xml.contains("<VTKFile type=\"PolyData\""));
    assert!(vtp_xml.contains("NumberOfPoints=\"2\" NumberOfVerts=\"2\""));
    assert!(vtp_xml.contains("Name=\"speed\""));

    let vtp_path = dir.join("mpm_frame1.vtp");
    write_vtp(&particles, 1, &vtp_path).unwrap();
    assert!(vtp_path.is_file());

    // Frame out of range returns typed error convertible to DiagnosticError
    let err = particles_to_vtp_xml(&particles, 5).unwrap_err();
    assert!(matches!(err, VizPluginError::FrameOutOfRange { frame: 5, available: 2 }));
    let diag: DiagnosticError = err.into();
    assert_eq!(diag.code.0, "VIZ_FRAME_OUT_OF_RANGE");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn validation_rejects_bad_indices_and_nan() {
    let bad_mesh = VizMesh {
        vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        triangles: vec![[0, 1, 9]],
        ..Default::default()
    };
    assert!(bad_mesh.validate().is_err());

    let bad_scalar = VizMesh {
        vertices: vec![[0.0, 0.0, 0.0]],
        triangles: vec![],
        scalar_fields: vec![VizScalarField {
            name: "T".into(),
            unit: "K".into(),
            min: 0.0,
            max: 1.0,
            frames: vec![vec![f32::NAN]],
        }],
        ..Default::default()
    };
    assert!(bad_scalar.validate().is_err());
}

fn build_demo_cantilever_scene() -> VizScene {
    let mut mesh = VizMesh::from_hex8_grid(10, 2, 2, [0.0, 0.0, 0.0], [1.0, 0.16, 0.16]);
    let nv = mesh.vertices.len();
    let n_frames = 24usize;
    let mut frame_times = Vec::with_capacity(n_frames);
    let mut disp_frames = Vec::with_capacity(n_frames);
    let mut vm_frames = Vec::with_capacity(n_frames);
    let mut disp_mag_frames = Vec::with_capacity(n_frames);
    let mut tip_y = Vec::with_capacity(n_frames);
    let mut ref_y = Vec::with_capacity(n_frames);

    let omega = 2.0 * std::f32::consts::PI * 5.0; // 5 Hz fundamental demo vibration
    let zeta = 0.08_f32;
    let amp = 0.085_f32;

    for k in 0..n_frames {
        let t = k as f32 * 0.015;
        frame_times.push(t);
        let env = (-zeta * omega * t).exp() * (omega * t).sin();
        tip_y.push(amp * env);
        ref_y.push(amp * env);

        let mut d_frame = Vec::with_capacity(nv);
        let mut vm_frame = Vec::with_capacity(nv);
        let mut mag_frame = Vec::with_capacity(nv);
        for v in &mesh.vertices {
            let xi = v[0]; // 0..1 along beam length
            let eta = (v[1] - 0.08) / 0.08; // -1..1 height
            // Exact Euler-Bernoulli cantilever first-bending shape approximation: 0.5*xi^2*(3 - xi)
            let shape = 0.5 * xi * xi * (3.0 - xi);
            let uy = amp * env * shape;
            let ux = -0.025 * env * eta * (2.0 * xi - xi * xi);
            let mag = (ux * ux + uy * uy).sqrt();
            // Bending stress proportional to (1 - xi) * |eta| * |env|
            let sigma = 140.0 * (1.0 - xi) * eta.abs() * env.abs();
            d_frame.push([ux, uy, 0.0]);
            vm_frame.push(sigma);
            mag_frame.push(mag);
        }
        disp_frames.push(d_frame);
        vm_frames.push(vm_frame);
        disp_mag_frames.push(mag_frame);
    }

    mesh.scalar_fields
        .push(VizScalarField::from_frames("von_mises", "MPa", vm_frames));
    mesh.scalar_fields
        .push(VizScalarField::from_frames("|u|", "m", disp_mag_frames));
    mesh.disp_frames = disp_frames;
    mesh.frame_times = frame_times.clone();
    mesh.time_unit = "s".to_string();

    let mut scene = VizScene::new(
        "demo_cantilever_3d",
        "Demo · 3D Hex8 悬臂梁阻尼瞬态振动 (WebGL 自检样例)",
        "FEM",
        3,
        VizSummary {
            model: "10×2×2 Hex8 三维实体悬臂梁 (1.0×0.16×0.16 m)，提取外表面三角网格与特征棱边，24 帧瞬态时间历程。".into(),
            computed: "前端 WebGL 实时渲染变形云图 (von Mises / |u|)、XYZ 三向正交剖切面与 2D 曲线红线同步游标。".into(),
            reference: "阻尼简谐包络解 y(t) = A·exp(-ζωt)·sin(ωt)，用于验证 plugin-viz 与 docs/viz/ 端到端链路。".into(),
            badge: "3D WebGL Ready".into(),
            example_cmd: "python3 -m http.server -d docs/viz 8080".into(),
            vtu_file: Some("demo_cantilever_3d.vtu".into()),
        },
    );
    scene.is_transient = true;
    scene.mesh = Some(mesh);
    scene.curves.push(VizCurvePanel {
        title: "自由端竖向位移时程 u_y(t)".into(),
        x_label: "时间 t (s)".into(),
        y_label: "端部位移 u_y (m)".into(),
        y_log: false,
        series: vec![
            VizCurveSeries {
                name: "3D Hex8 瞬态响应".into(),
                x: frame_times.clone(),
                y: tip_y,
                style: "line".into(),
                color: "#2563eb".into(),
            },
            VizCurveSeries {
                name: "解析阻尼包络参考".into(),
                x: frame_times.clone(),
                y: ref_y,
                style: "dashed".into(),
                color: "#ef4444".into(),
            },
        ],
        frame_cursor_x: frame_times,
    });
    scene
}

#[test]
#[ignore]
fn regenerate_docs_viz_demo_scene() {
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..");
    let scenes_dir = workspace_root.join("docs/viz/scenes");
    let scene = build_demo_cantilever_scene();
    scene
        .write_json(scenes_dir.join("demo_cantilever_3d.json"))
        .unwrap();
    write_scene_vtu(&scene, 6, scenes_dir.join("demo_cantilever_3d.vtu")).unwrap();
    let manifest = VizManifest::new(
        "仿真锈 (Rustulation) 交互式 2D/3D 算例清单",
        vec![scene.manifest_entry("demo_cantilever_3d.json")],
    );
    manifest.write_json(scenes_dir.join("manifest.json")).unwrap();
}

#[test]
fn docs_viz_manifest_and_demo_scenes_are_valid() {
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../..");
    let scenes_dir = workspace_root.join("docs/viz/scenes");
    let manifest_path = scenes_dir.join("manifest.json");
    let manifest = VizManifest::from_json_file(&manifest_path)
        .expect("docs/viz/scenes/manifest.json must exist and parse");
    assert!(
        !manifest.scenes.is_empty(),
        "manifest must contain at least one scene"
    );
    for entry in &manifest.scenes {
        let scene_path = scenes_dir.join(&entry.file);
        let scene = VizScene::from_json_file(&scene_path)
            .unwrap_or_else(|e| panic!("failed to load {}: {e}", scene_path.display()));
        assert_eq!(scene.id, entry.id);
        if let Some(ref vtu_name) = scene.summary.vtu_file {
            let vtu_path = scenes_dir.join(vtu_name);
            let xml = fs::read_to_string(&vtu_path)
                .unwrap_or_else(|e| panic!("missing VTK file {}: {e}", vtu_path.display()));
            assert!(
                xml.contains("<VTKFile") && xml.contains("</VTKFile>"),
                "invalid VTK XML in {}",
                vtu_path.display()
            );
        }
    }
}

#[test]
fn load_overlay_validation_and_roundtrip() {
    let mut scene = build_demo_cantilever_scene();
    scene.loads = Some(plugin_viz::VizLoadOverlay {
        name: "Tip Load -100 N".to_string(),
        unit: "N".to_string(),
        kind: "force".to_string(),
        origins: vec![[1.0, 0.0, 0.0]],
        dirs: vec![[0.0, 0.0, -1.0]],
        magnitudes: vec![100.0],
        scale: 0.0,
        tip_at_origin: true,
        supports: vec![[0.0, 0.0, 0.0]],
    });
    scene.validate().expect("valid load overlay");
    let json = serde_json::to_string(&scene).unwrap();
    let parsed: VizScene = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.loads, scene.loads);

    // Mismatched dirs length must fail validation cleanly
    let mut bad = scene.clone();
    bad.loads.as_mut().unwrap().dirs.clear();
    assert!(bad.validate().is_err());
}
