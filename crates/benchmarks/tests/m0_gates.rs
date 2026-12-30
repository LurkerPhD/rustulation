//! M0 Foundation protocol, mathematical, and compile-time dependency firewall gates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use kernel::data_plane::{CscMatrix, FieldBuffer, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::PluginRegistry;
use kernel::session::compute_thread_budget;
use continuum::Stress;
use kits::diagnostics::LocationKind;
use fem_ir::builtin::generate_quad4_grid;
use fem_ir::{
    compute_equilibrium_metrics, compute_penalty_multipliers, linear_backward_error,
    AnalysisSequence, CaseIR, ConstraintId, ConstraintSet, DofKind, IdentityPreconditioner,
    IndependentLoadCase, LinearOperator, LoadSet, MaterialId, MaterialSpec, NodalLoad, NodeId,
    Preconditioner, PropertyId, PropertySpec, SectionSpec,
};

fn parse_dependencies_section(cargo_toml: &str) -> BTreeSet<String> {
    let mut deps = BTreeSet::new();
    let mut in_deps = false;
    for raw_line in cargo_toml.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            in_deps = line == "[dependencies]";
            continue;
        }
        if in_deps {
            if let Some((key, _)) = line.split_once('=') {
                deps.insert(key.trim().to_string());
            }
        }
    }
    deps
}

#[test]
fn m0_compile_time_dependency_firewall() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();

    // 1. L1 kernel Cargo.toml firewall
    let kernel_toml =
        fs::read_to_string(workspace_root.join("crates/l1-foundation/kernel/Cargo.toml")).unwrap();
    let kernel_deps = parse_dependencies_section(&kernel_toml);
    let allowed_kernel: BTreeSet<String> = ["serde", "serde_json", "rayon", "thiserror"]
        .into_iter()
        .map(String::from)
        .collect();
    assert!(
        kernel_deps.is_subset(&allowed_kernel),
        "Forbidden dependencies in crates/l1-foundation/kernel/Cargo.toml: {:?}",
        kernel_deps.difference(&allowed_kernel).collect::<Vec<_>>()
    );

    // 2. L2 kits Cargo.toml firewall
    let kits_toml =
        fs::read_to_string(workspace_root.join("crates/l2-math/kits/Cargo.toml")).unwrap();
    let kits_deps = parse_dependencies_section(&kits_toml);
    let allowed_kits: BTreeSet<String> = ["kernel", "serde", "thiserror"]
        .into_iter()
        .map(String::from)
        .collect();
    assert!(
        kits_deps.is_subset(&allowed_kits),
        "Forbidden dependencies in crates/l2-math/kits/Cargo.toml: {:?}",
        kits_deps.difference(&allowed_kits).collect::<Vec<_>>()
    );

    // 3. Scan crates/l1-foundation/kernel/src/*.rs for zero physics/domain terms or static Rank field.
    let forbidden_terms = [
        "GaussPoint",
        "NegativeJacobian",
        "ReturnMappingDiverged",
        "EngineeringStrain",
        "ConstitutiveModel",
        "MeshIR",
        "CaseIR",
        "DofOwner",
        "ElementBlock",
    ];
    let kernel_src = workspace_root.join("crates/l1-foundation/kernel/src");
    for entry in fs::read_dir(&kernel_src).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("rs") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        for term in forbidden_terms {
            assert!(
                !text.contains(term),
                "Forbidden domain term '{}' found in {}",
                term,
                path.display()
            );
        }
        if path.file_name().and_then(|s| s.to_str()) == Some("plugin.rs") {
            assert!(
                !text.contains("enum Rank")
                    && !text.contains("struct Rank")
                    && !text.contains("pub rank:"),
                "Static Rank capability field is forbidden in kernel/src/plugin.rs"
            );
        }
    }
}

fn parse_package_name(cargo_toml: &str) -> String {
    let mut in_pkg = false;
    for raw_line in cargo_toml.lines() {
        let line = raw_line.trim();
        if line.starts_with('[') {
            in_pkg = line == "[package]";
            continue;
        }
        if in_pkg && line.starts_with("name") {
            if let Some((_, rhs)) = line.split_once('=') {
                return rhs.trim().trim_matches('"').to_string();
            }
        }
    }
    panic!("Missing [package] name in Cargo.toml");
}

#[test]
fn m0_workspace_layer_firewall() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();

    // Automatically discover every crate and its layer number from `crates/l{1..5}-*/`.
    let layer_dirs = [
        (1usize, "l1-foundation"),
        (2, "l2-math"),
        (3, "l3-physics"),
        (4, "l4-methods"),
        (5, "l5-apps"),
    ];
    let mut layered_crates: BTreeMap<String, (usize, std::path::PathBuf)> = BTreeMap::new();
    for (layer_num, dir_name) in layer_dirs {
        let layer_root = workspace_root.join("crates").join(dir_name);
        assert!(
            layer_root.is_dir(),
            "Missing layer directory {}",
            layer_root.display()
        );
        let agents_md = layer_root.join("AGENTS.md");
        assert!(
            agents_md.is_file() && fs::metadata(&agents_md).unwrap().len() >= 40,
            "Missing per-layer AGENTS.md at {}",
            agents_md.display()
        );
        let gate_py = layer_root.join("gate.py");
        assert!(
            gate_py.is_file() && fs::metadata(&gate_py).unwrap().len() >= 40,
            "Missing per-layer hard gate at {}",
            gate_py.display()
        );
        for entry in fs::read_dir(&layer_root).unwrap() {
            let sub = entry.unwrap().path();
            if !sub.is_dir() {
                continue;
            }
            let toml_path = sub.join("Cargo.toml");
            if !toml_path.is_file() {
                continue;
            }
            let pkg = parse_package_name(&fs::read_to_string(&toml_path).unwrap());
            layered_crates.insert(pkg, (layer_num, sub));
        }
    }

    let fem_only_l4: BTreeSet<&str> = ["fem-ir", "plugin-fem", "deck", "plugin-io", "control"]
        .into_iter()
        .collect();

    for (crate_name, (layer_num, crate_dir)) in &layered_crates {
        let toml_text = fs::read_to_string(crate_dir.join("Cargo.toml")).unwrap();
        let deps = parse_dependencies_section(&toml_text);
        let ws_deps: Vec<&String> = deps
            .iter()
            .filter(|d| layered_crates.contains_key(d.as_str()))
            .collect();

        // 1. Automatic unidirectional rule: layer(dep) <= layer(crate); L1 has 0 workspace deps.
        for dep in &ws_deps {
            let dep_layer = layered_crates[dep.as_str()].0;
            assert!(
                dep_layer <= *layer_num,
                "Layer firewall violated: L{layer_num} `{crate_name}` cannot depend upward on L{dep_layer} `{dep}`"
            );
            assert!(
                *layer_num > 1,
                "L1 `{crate_name}` must have ZERO workspace deps, found `{dep}`"
            );
        }

        // 2. L4 horizontal method isolation
        if *layer_num == 4 && crate_name.starts_with("plugin-") && crate_name != "plugin-io" {
            for dep in &ws_deps {
                let dep_layer = layered_crates[dep.as_str()].0;
                assert!(
                    !(dep_layer == 4 && dep.starts_with("plugin-")),
                    "L4 method plugin `{crate_name}` must not depend on sibling L4 plugin `{dep}`"
                );
            }
            if crate_name != "plugin-fem" {
                for dep in &ws_deps {
                    assert!(
                        !fem_only_l4.contains(dep.as_str()),
                        "Non-FEM L4 method `{crate_name}` must not depend on FEM/control crate `{dep}`"
                    );
                }
            }
        }

        // 3. L5 mcp, plugin-tui, and plugin-viz strict rules
        if crate_name == "plugin-tui" {
            for dep in &ws_deps {
                assert_eq!(
                    dep.as_str(),
                    "kernel",
                    "L5 `plugin-tui` must depend ONLY on `kernel`, found `{dep}`"
                );
            }
        }
        if crate_name == "plugin-viz" {
            for dep in &ws_deps {
                assert_eq!(
                    dep.as_str(),
                    "kernel",
                    "L5 `plugin-viz` must depend ONLY on `kernel`, found `{dep}`"
                );
            }
        }
        if crate_name == "mcp" {
            let allowed_mcp: BTreeSet<&str> = ["kernel", "kits", "fem-ir", "deck", "control"]
                .into_iter()
                .collect();
            for dep in &ws_deps {
                assert!(
                    allowed_mcp.contains(dep.as_str()),
                    "L5 `mcp` has forbidden workspace dep `{dep}`"
                );
            }
        }

        // 4. L2 math zero continuum/fem_ir; L3 physics & non-FEM L4 zero fem_ir; ban SOL-numbered Rust modules
        let src_dir = crate_dir.join("src");
        if src_dir.is_dir() {
            for entry in fs::read_dir(&src_dir).unwrap() {
                let path = entry.unwrap().path();
                if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                    continue;
                }
                let text = fs::read_to_string(&path).unwrap();
                if *layer_num == 2 {
                    assert!(
                        !text.contains("continuum::")
                            && !text.contains("use continuum")
                            && !text.contains("fem_ir::")
                            && !text.contains("use fem_ir"),
                        "L2 math crate `{crate_name}` must not reference physics/FEM in {}",
                        path.display()
                    );
                }
                if *layer_num == 3
                    || (*layer_num == 4
                        && crate_name.starts_with("plugin-")
                        && crate_name != "plugin-fem"
                        && crate_name != "plugin-io")
                {
                    assert!(
                        !text.contains("fem_ir::") && !text.contains("use fem_ir"),
                        "Crate `{crate_name}` must not import `fem_ir` in {}",
                        path.display()
                    );
                }
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                assert!(
                    !(stem.starts_with("sol10")
                        || stem.starts_with("sol11")
                        || stem.starts_with("sol_10")
                        || stem.starts_with("sol_11")),
                    "Upper-layer SOL module '{}' must not live in Rust engine `src/`",
                    path.display()
                );
            }
        }
    }

    // Prevent `control` from re-exporting raw `plugin_*` types across the L4 -> L5 boundary.
    let control_lib =
        fs::read_to_string(workspace_root.join("crates/l4-methods/control/src/lib.rs")).unwrap();
    for forbidden_reexport in [
        "pub use plugin_io::",
        "pub use plugin_fem::",
        "pub use plugin_materials::",
        "pub use plugin_solvers::",
        "pub use plugin_fvm::",
        "pub use plugin_mpm::",
        "pub use plugin_fdm::",
        "pub use plugin_xfem::",
    ] {
        assert!(
            !control_lib.contains(forbidden_reexport),
            "control/src/lib.rs must wrap plugin types behind a control facade instead of `{forbidden_reexport}`"
        );
    }

    // Ensure `l5-apps/mcp/src/` never names any `plugin_*` crate or `TraceProfilerPlugin`.
    let mcp_src = workspace_root.join("crates/l5-apps/mcp/src");
    for entry in fs::read_dir(&mcp_src).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("rs") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        for forbidden_sym in [
            "plugin_fem",
            "plugin_materials",
            "plugin_solvers",
            "plugin_io",
            "plugin_fvm",
            "plugin_mpm",
            "plugin_fdm",
            "plugin_xfem",
            "plugin_viz",
            "TraceProfilerPlugin",
        ] {
            assert!(
                !text.contains(forbidden_sym),
                "Forbidden plugin symbol `{forbidden_sym}` leaked into {}",
                path.display()
            );
        }
    }
}

#[test]
fn m0_end_to_end_protocol_wiring() {
    // Workspace stubs compile and link cleanly.
    assert_eq!(plugin_fem::crate_version(), "0.1.0");
    assert_eq!(plugin_materials::crate_version(), "0.1.0");
    assert_eq!(plugin_solvers::crate_version(), "0.1.0");

    // Thread budget 8 cores / 16 branches => 8 active x 1 thread.
    let plan = compute_thread_budget(8, 16).unwrap();
    assert_eq!((plan.active_branches, plan.threads_per_branch), (8, 1));

    // Builtin Quad4 mesh + CaseIR validation.
    let prop_id = PropertyId(1);
    let mat_id = MaterialId(1);
    let mesh = generate_quad4_grid(1.0, 1.0, 2, 2, prop_id).unwrap();

    let mut materials = BTreeMap::new();
    materials.insert(
        mat_id,
        MaterialSpec {
            id: mat_id,
            name: "steel".to_string(),
            model_plugin_id: "material.elastic".to_string(),
            params: BTreeMap::from([("E".to_string(), 210e9), ("nu".to_string(), 0.3)]),
            aliases: vec![],
        },
    );
    let mut properties = BTreeMap::new();
    properties.insert(
        prop_id,
        PropertySpec {
            id: prop_id,
            name: "plate_1mm".to_string(),
            material_id: mat_id,
            section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
            aliases: vec![],
        },
    );

    let mut cset = ConstraintSet::new(1, "left_support");
    for (idx, &nid) in mesh.group_by_name("left").unwrap().nodes.iter().enumerate() {
        cset.add_spc(ConstraintId(idx as u32 + 1), nid, DofKind::Tx, 0.0);
    }
    cset.add_spc(ConstraintId(100), NodeId(0), DofKind::Ty, 0.0);

    let mut lset = LoadSet {
        id: 1,
        name: "right_tension".to_string(),
        ..Default::default()
    };
    lset.nodal_loads.push(NodalLoad {
        node: NodeId(2),
        dof: DofKind::Tx,
        value: 50.0,
    });

    let case = CaseIR {
        name: "m0_smoke_case".to_string(),
        mesh: std::sync::Arc::new(mesh),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, lset)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "SUBCASE 1".to_string(),
            load_set_id: Some(1),
            constraint_set_id: Some(1),
            temp_load_set_id: None,
            temp_init_set_id: None,
method_id: None,
statsub_id: None,
            frequency_set_id: None,
            dload_set_id: None,
            sdamping_set_id: None,
            loadset_id: None,
            tstep_set_id: None,
            nlparm_set_id: None,
        }]),
        metadata: BTreeMap::new(),
        auto_spc: None,
        auto_spc_eps: None,
        springs: Vec::new(),
        bushings: Vec::new(),
        point_masses: Vec::new(),
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        sol_type: fem_ir::SolutionType::Static101,
        eigen_methods: BTreeMap::new(),
        coupled_mass: false,
        frequency_tables: BTreeMap::new(),
        table_d1s: BTreeMap::new(),
        darea_loads: Vec::new(),
        rload1s: Vec::new(),
        rload2s: Vec::new(),
        dload_combos: BTreeMap::new(),
        lseqs: Vec::new(),
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps: BTreeMap::new(),
        tload1s: Vec::new(),
        tload2s: Vec::new(),
        nlparms: BTreeMap::new(),
        nlgeom: false,
        contact_pairs: Vec::new(),
    };
    case.validate().unwrap();

    // LinearOperator + IdentityPreconditioner + FieldBuffer location tag + plugin registration.
    let mut reg = PluginRegistry::new();
    let mut precond = IdentityPreconditioner;
    reg.register(precond.descriptor()).unwrap();

    let a = CscMatrix::from_triplets(
        2,
        2,
        MatrixStorage::SymmetricUpper,
        &[(0, 0, 4.0), (0, 1, 1.0), (1, 1, 3.0)],
    )
    .unwrap();
    precond.setup(&a).unwrap();
    let mut y = [0.0; 2];
    a.apply(&[1.0, 2.0], &mut y).unwrap();
    assert_eq!(y, [6.0, 7.0]);
    let berr = linear_backward_error(&a, &[1.0, 2.0], &[6.0, 7.0]).unwrap();
    assert_eq!(berr, 0.0);

    let mut z = [0.0; 2];
    precond.apply(&y, &mut z).unwrap();
    assert_eq!(z, y);

    let buf = FieldBuffer::new_f64(
        "stress_xx",
        vec![4],
        LocationKind::GaussPoint.to_tag(),
        Some("Pa".to_string()),
        vec![100.0; 4],
    )
    .unwrap();
    assert_eq!(buf.meta().location.as_str(), "GaussPoint");

    // Penalty multiplier sign and equilibrium helper sanity.
    let c = CscMatrix::from_triplets(1, 1, MatrixStorage::General, &[(0, 0, 1.0)]).unwrap();
    let lam = compute_penalty_multipliers(&c, &[1e-4], &[0.0], 1e4).unwrap();
    assert!((lam[0] - 1.0).abs() < 1e-12);

    let eq = compute_equilibrium_metrics(
        [0.0, 0.0, 0.0],
        &[
            ([0.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            ([1.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
        ],
        10.0,
        1.0,
    )
    .unwrap();
    assert!(eq.force_error < 1e-15);
    assert!(eq.moment_error < 1e-15);

    // Quick sanity on tensor & version chain imports.
    let _s = Stress::ZERO;
    let _v = VersionChain::new();
}
