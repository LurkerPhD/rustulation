//! M0 Foundation protocol, mathematical, and compile-time dependency firewall gates.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use kernel::data_plane::{CscMatrix, FieldBuffer, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::PluginRegistry;
use kernel::session::compute_thread_budget;
use kits::continuum::Stress;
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

    // 1. kernel Cargo.toml firewall
    let kernel_toml = fs::read_to_string(workspace_root.join("crates/kernel/Cargo.toml")).unwrap();
    let kernel_deps = parse_dependencies_section(&kernel_toml);
    let allowed_kernel: BTreeSet<String> = ["serde", "serde_json", "rayon", "thiserror"]
        .into_iter()
        .map(String::from)
        .collect();
    assert!(
        kernel_deps.is_subset(&allowed_kernel),
        "Forbidden dependencies in crates/kernel/Cargo.toml: {:?}",
        kernel_deps.difference(&allowed_kernel).collect::<Vec<_>>()
    );

    // 2. kits Cargo.toml firewall
    let kits_toml = fs::read_to_string(workspace_root.join("crates/kits/Cargo.toml")).unwrap();
    let kits_deps = parse_dependencies_section(&kits_toml);
    let allowed_kits: BTreeSet<String> = ["kernel", "serde", "thiserror"]
        .into_iter()
        .map(String::from)
        .collect();
    assert!(
        kits_deps.is_subset(&allowed_kits),
        "Forbidden dependencies in crates/kits/Cargo.toml: {:?}",
        kits_deps.difference(&allowed_kits).collect::<Vec<_>>()
    );

    // 3. Scan crates/kernel/src/*.rs for zero physics/domain terms or static Rank field.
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
    let kernel_src = workspace_root.join("crates/kernel/src");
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
        // Ensure no static `Rank` enum/struct/field exists in kernel::plugin.
        if path.file_name().and_then(|s| s.to_str()) == Some("plugin.rs") {
            assert!(
                !text.contains("enum Rank") && !text.contains("struct Rank") && !text.contains("pub rank:"),
                "Static Rank capability field is forbidden in kernel/src/plugin.rs"
            );
        }
    }
}

#[test]
fn m0_workspace_layer_firewall() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();

    let workspace_crates: BTreeSet<&str> = [
        "kernel",
        "kits",
        "fem-ir",
        "deck",
        "plugin-fem",
        "plugin-materials",
        "plugin-solvers",
        "plugin-io",
        "plugin-tui",
        "plugin-fvm",
        "plugin-mpm",
        "control",
        "mcp",
        "benchmarks",
    ]
    .into_iter()
    .collect();

    // Exact unidirectional 5-layer dependency whitelist per workspace crate.
    let allowed_ws_deps: &[(&str, &[&str])] = &[
        ("kernel", &[]),
        ("kits", &["kernel"]),
        ("plugin-solvers", &["kernel", "kits"]),
        ("plugin-materials", &["kernel", "kits"]),
        ("fem-ir", &["kernel", "kits"]),
        ("deck", &["kernel", "kits", "fem-ir"]),
        ("plugin-fem", &["kernel", "kits", "fem-ir"]),
        ("plugin-io", &["kernel", "kits", "fem-ir"]),
        ("plugin-tui", &["kernel"]),
        (
            "control",
            &[
                "kernel",
                "kits",
                "fem-ir",
                "deck",
                "plugin-fem",
                "plugin-materials",
                "plugin-solvers",
                "plugin-io",
            ],
        ),
        ("plugin-fvm", &["kernel", "kits", "plugin-solvers"]),
        ("plugin-mpm", &["kernel", "kits", "plugin-materials"]),
        ("mcp", &["kernel", "kits", "fem-ir", "deck", "control"]),
    ];

    for (crate_name, allowed) in allowed_ws_deps {
        let toml_path = workspace_root.join(format!("crates/{crate_name}/Cargo.toml"));
        let toml_text = fs::read_to_string(&toml_path).unwrap();
        let deps = parse_dependencies_section(&toml_text);
        let allowed_set: BTreeSet<String> = allowed.iter().map(|s| (*s).to_string()).collect();
        let forbidden: Vec<String> = deps
            .into_iter()
            .filter(|d| workspace_crates.contains(d.as_str()) && !allowed_set.contains(d))
            .collect();
        assert!(
            forbidden.is_empty(),
            "Layer firewall violated in crates/{crate_name}/Cargo.toml: forbidden workspace deps {forbidden:?}"
        );
    }

    // Prevent `control` from re-exporting raw `plugin_*` types across the L4 -> L5 boundary.
    let control_lib =
        fs::read_to_string(workspace_root.join("crates/control/src/lib.rs")).unwrap();
    for forbidden_reexport in [
        "pub use plugin_io::",
        "pub use plugin_fem::",
        "pub use plugin_materials::",
        "pub use plugin_solvers::",
        "pub use plugin_fvm::",
        "pub use plugin_mpm::",
    ] {
        assert!(
            !control_lib.contains(forbidden_reexport),
            "crates/control/src/lib.rs must wrap plugin types behind a control facade instead of `{forbidden_reexport}`"
        );
    }

    // Ensure `crates/mcp/src/` never names any `plugin_*` crate or `TraceProfilerPlugin`.
    let mcp_src = workspace_root.join("crates/mcp/src");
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
            "TraceProfilerPlugin",
        ] {
            assert!(
                !text.contains(forbidden_sym),
                "Forbidden plugin symbol `{forbidden_sym}` leaked into {}",
                path.display()
            );
        }
    }

    // L2 math (`kits`, `plugin-solvers`), L3 physics (`plugin-materials`), and non-FEM L4 plugins
    // (`plugin-fvm`, `plugin-mpm`) must NEVER import `fem_ir`.
    for non_fem_crate in [
        "kits",
        "plugin-solvers",
        "plugin-materials",
        "plugin-fvm",
        "plugin-mpm",
    ] {
        let src_dir = workspace_root.join(format!("crates/{non_fem_crate}/src"));
        for entry in fs::read_dir(&src_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
            }
            let text = fs::read_to_string(&path).unwrap();
            assert!(
                !text.contains("fem_ir::") && !text.contains("use fem_ir"),
                "Non-FEM crate `{non_fem_crate}` must not import `fem_ir` in {}",
                path.display()
            );
        }
    }

    // Upper-layer SOL sequence numbers belong in Python orchestration, never as Rust engine modules.
    for crate_name in workspace_crates {
        let src_dir = workspace_root.join(format!("crates/{crate_name}/src"));
        if !src_dir.is_dir() {
            continue;
        }
        for entry in fs::read_dir(&src_dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("rs") {
                continue;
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
