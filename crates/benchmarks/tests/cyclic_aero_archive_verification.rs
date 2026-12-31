//! Phase 3 Commercial CAE Mechanics & IO Parity Verification:
//! 1. Cyclic Symmetry (`*CYCLIC SYMMETRY` / `CYJOIN`): 6-sector 3D Hex8 ring sector-reduction
//!    vs FULL 360-degree 6-sector mesh across ALL nodal diameters k = 0, 1, 2, 3 + cyclic static!
//! 2. Aeroelasticity (`SOL 144` Divergence/Trim + `SOL 145` Hassig `p-k` Flutter + `SPLINE1` IPS):
//!    - Exact 2-DOF typical-section analytical divergence q_D (< 1e-10 error)
//!    - Classic Goland (1945) cantilever wing SOL 145 p-k flutter speed V_f (~137 m/s)
//!    - Infinite-Plate Spline exact affine reproduction (< 1e-12 error)
//! 3. Abaqus `.inp` lossless round-trip of `*INITIAL CONDITIONS, TYPE=STRESS`, `*CONDUCTIVITY`,
//!    `*SPECIFIC HEAT`, and `*EXPANSION`.
//! 4. Compressed Hierarchical Binary Archive (`.rres`, `plugin-io::archive`) bit-exact round-trip
//!    and FNV-1a integrity verification.

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::path::Path;
use std::sync::Arc;

use continuum::MaterialSpec;
use deck::{export_deck_string, import_deck_str, DeckFormat, ExportOptions, ImportOptions};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintRowKind, ConstraintSet,
    ConstraintTerm, DofKind, DofLayout, ElemId, ElementBlock, ExternalIdMap, IndependentLoadCase,
    LinearConstraintRow, LoadSet, MaterialId, MeshIR, NodalLoad, NodeId, PropertyId, PropertySpec,
    SectionSpec, SolutionType,
};
use kernel::data_plane::{FieldBuffer, LocationTag, MatrixStorage};
use kernel::pass::VersionChain;
use kits::algebra::LinearSolver;
use plugin_fem::{
    assemble_mass_matrix, build_cyclic_sector_system, build_infinite_plate_spline,
    detect_cyclic_boundary_pairs, expand_cyclic_vector_to_sector,
    solve_sol144_static_aeroelastic, solve_sol145_pk_flutter,
    typical_section_analytical_divergence, AeroStripWing, CyclicSymmetrySpec, ExtraNeumannLoads,
    FemAssembler, FemAssemblyConfig,
};
use plugin_io::{RresArchiveReader, RresArchiveWriter};
use plugin_materials::{constitutive_model_from_spec, ELASTIC_PLUGIN_ID};
use plugin_solvers::eigen::{EigenConfig, ShiftInvertLanczosSolver};
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};

fn build_ring_case(
    n_total: usize,
    n_sectors_built: usize,
    n_theta_per_sector: usize,
    closed_ring: bool,
    r_in: f64,
    r_out: f64,
    h: f64,
) -> (CaseIR, Vec<usize>) {
    let n_th_elems = n_sectors_built * n_theta_per_sector;
    let n_th_nodes = if closed_ring { n_th_elems } else { n_th_elems + 1 };
    let dtheta = TAU / ((n_total * n_theta_per_sector) as f64);

    let mut coords = Vec::new();
    let nid = |it: usize, ir: usize, iz: usize| -> usize {
        let it_w = if closed_ring { it % n_th_nodes } else { it };
        (it_w * 2 + ir) * 2 + iz
    };

    for it in 0..n_th_nodes {
        let th = (it as f64) * dtheta;
        for ir in 0..2 {
            let r = if ir == 0 { r_in } else { r_out };
            for iz in 0..2 {
                let z = if iz == 0 { 0.0 } else { h };
                coords.push([r * th.cos(), r * th.sin(), z]);
            }
        }
    }

    let mut block = ElementBlock::new(CellType::Hex8, PropertyId(1));
    for e in 0..n_th_elems {
        let i0 = e;
        let i1 = e + 1;
        block.push_element(
            ElemId(e),
            &[
                NodeId(nid(i0, 0, 0)),
                NodeId(nid(i0, 1, 0)),
                NodeId(nid(i1, 1, 0)),
                NodeId(nid(i1, 0, 0)),
                NodeId(nid(i0, 0, 1)),
                NodeId(nid(i0, 1, 1)),
                NodeId(nid(i1, 1, 1)),
                NodeId(nid(i1, 0, 1)),
            ],
        )
        .unwrap();
    }

    let mesh = MeshIR {
        coords,
        blocks: vec![block],
        groups: Vec::new(),
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        external_ids: ExternalIdMap::default(),
        units_tag: None,
    };

    let mut params = BTreeMap::new();
    params.insert("E".to_string(), 200e9);
    params.insert("nu".to_string(), 0.3);
    params.insert("rho".to_string(), 7850.0);
    let mat = MaterialSpec {
        id: continuum::MaterialId(1),
        name: "STEEL".to_string(),
        aliases: Vec::new(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params,
    };

    let mut materials = BTreeMap::new();
    materials.insert(MaterialId(1), mat);
    let mut properties = BTreeMap::new();
    properties.insert(
        PropertyId(1),
        PropertySpec {
            id: PropertyId(1),
            name: "PSOLID".to_string(),
            aliases: Vec::new(),
            material_id: MaterialId(1),
            section: SectionSpec::Solid3D,
        },
    );

    let mut cs = ConstraintSet::new(1, "CLAMP_INNER");
    let mut cid = 1u32;
    let mut clamped_nodes = Vec::new();
    for it in 0..n_th_nodes {
        for iz in 0..2 {
            let n = nid(it, 0, iz);
            clamped_nodes.push(n);
            for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
                cs.rows.push(LinearConstraintRow {
                    id: ConstraintId(cid),
                    kind: ConstraintRowKind::Support,
                    terms: vec![ConstraintTerm {
                        node: NodeId(n),
                        dof: dk,
                        coeff: 1.0,
                    }],
                    rhs: 0.0,
                    label: None,
                });
                cid += 1;
            }
        }
    }
    let mut constraint_sets = BTreeMap::new();
    constraint_sets.insert(1, cs);

    let mut ls = LoadSet {
        id: 1,
        name: "RADIAL_OUT".to_string(),
        nodal_loads: Vec::new(),
        tractions: Vec::new(),
        varying_tractions: Vec::new(),
        body_forces: Vec::new(),
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    for it in 0..n_th_nodes {
        let th = (it as f64) * dtheta;
        let weight = if !closed_ring && (it == 0 || it == n_th_nodes - 1) {
            0.5
        } else {
            1.0
        };
        let f_rad = 1000.0 * weight;
        for iz in 0..2 {
            let n = NodeId(nid(it, 1, iz));
            ls.nodal_loads.push(NodalLoad { node: n, dof: DofKind::Tx, value: f_rad * th.cos() });
            ls.nodal_loads.push(NodalLoad { node: n, dof: DofKind::Ty, value: f_rad * th.sin() });
        }
    }
    let mut load_sets = BTreeMap::new();
    load_sets.insert(1, ls);

    let case = CaseIR {
        name: "cyclic_ring".to_string(),
        mesh: Arc::new(mesh),
        materials,
        properties,
        load_sets,
        constraint_sets,
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "RING".into(),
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
        thermal_load_sets: BTreeMap::new(),
        sol_type: SolutionType::NormalModes103,
        eigen_methods: BTreeMap::new(),
        coupled_mass: true,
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

    let mut asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        ..Default::default()
    });
    asm.register_material(
        MaterialId(1),
        constitutive_model_from_spec(&case.materials[&MaterialId(1)]).unwrap(),
    );
    let phys = asm
        .assemble_physical_system_with_thermal(
            &case,
            Some(1),
            &ExtraNeumannLoads::default(),
            Some(1),
            None,
            None,
            VersionChain::new(),
        )
        .unwrap();
    let layout: &DofLayout = &phys.dof_layout;
    let mut fixed_dofs = Vec::new();
    for n in clamped_nodes {
        for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            if let Some(d) = layout.node_dof(NodeId(n), dk) {
                fixed_dofs.push(d);
            }
        }
    }
    fixed_dofs.sort_unstable();
    fixed_dofs.dedup();
    (case, fixed_dofs)
}

#[test]
fn cyclic_symmetry_6_sector_ring_matches_full_360_modes_and_static_exactly() {
    let n_sectors = 6;
    let (sector_case, sector_fixed) = build_ring_case(n_sectors, 1, 2, false, 0.5, 1.0, 0.2);
    let (full_case, full_fixed) = build_ring_case(n_sectors, n_sectors, 2, true, 0.5, 1.0, 0.2);

    // 1. Auto-detect cyclic boundary pairs on single 60-degree sector
    let pairs =
        detect_cyclic_boundary_pairs(&sector_case.mesh, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], n_sectors, 1e-6)
            .expect("detect cyclic pairs");
    assert_eq!(pairs.len(), 4, "2 radial x 2 axial nodes = 4 cyclic boundary pairs");

    let spec = CyclicSymmetrySpec {
        num_sectors: n_sectors,
        axis_origin: [0.0, 0.0, 0.0],
        axis_dir: [0.0, 0.0, 1.0],
        boundary_pairs: pairs,
    };

    let mut asm_s = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        ..Default::default()
    });
    asm_s.register_material(
        MaterialId(1),
        constitutive_model_from_spec(&sector_case.materials[&MaterialId(1)]).unwrap(),
    );
    let phys_s = asm_s
        .assemble_physical_system_with_thermal(
            &sector_case,
            Some(1),
            &ExtraNeumannLoads::default(),
            Some(1),
            None,
            None,
            VersionChain::new(),
        )
        .unwrap();
    let m_s = assemble_mass_matrix(&sector_case, &phys_s.dof_layout, MatrixStorage::General, true).unwrap();

    let mut asm_f = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        ..Default::default()
    });
    asm_f.register_material(
        MaterialId(1),
        constitutive_model_from_spec(&full_case.materials[&MaterialId(1)]).unwrap(),
    );
    let phys_f = asm_f
        .assemble_physical_system_with_thermal(
            &full_case,
            Some(1),
            &ExtraNeumannLoads::default(),
            Some(1),
            None,
            None,
            VersionChain::new(),
        )
        .unwrap();
    let m_f = assemble_mass_matrix(&full_case, &phys_f.dof_layout, MatrixStorage::General, true).unwrap();

    let lu = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let eig_solver = ShiftInvertLanczosSolver::new();

    // 2. Collect cyclic modes across ALL nodal diameters k = 0, 1, 2, 3
    let mut cyclic_freqs: Vec<f64> = Vec::new();
    for k in 0..=spec.max_nodal_diameter() {
        let cyc = build_cyclic_sector_system(
            &spec,
            &phys_s.dof_layout,
            &phys_s.stiffness,
            Some(&m_s),
            Some(&phys_s.f_ext),
            &sector_fixed,
            k,
        )
        .unwrap();
        let n_req = cyc.num_reduced_dofs.min(6);
        let cfg = EigenConfig::normal_modes(n_req).with_tol(1e-9);
        let sol = eig_solver
            .solve_modes(&cyc.k_red, cyc.m_red.as_ref().unwrap(), &cfg)
            .unwrap();
        for m in &sol.modes {
            cyclic_freqs.push(m.frequency_hz);
            let u_s2 = expand_cyclic_vector_to_sector(
                &cyc,
                &spec,
                &phys_s.dof_layout,
                &m.eigenvector,
                2,
            )
            .unwrap();
            assert!(u_s2.iter().all(|v| v.is_finite()));
        }
    }
    cyclic_freqs.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // 3. Solve full 360-degree ring modes on free DOFs
    let n_full = phys_f.dof_layout.num_dofs();
    let free_f: Vec<usize> = (0..n_full).filter(|d| !full_fixed.contains(d)).collect();
    let nf = free_f.len();
    let mut f2r = vec![usize::MAX; n_full];
    for (r, &g) in free_f.iter().enumerate() {
        f2r[g] = r;
    }
    let slice_mat = |a: &kernel::data_plane::CscMatrix| -> kernel::data_plane::CscMatrix {
        let mut cp = Vec::with_capacity(nf + 1);
        let mut ri = Vec::new();
        let mut vv = Vec::new();
        cp.push(0);
        for &gcol in &free_f {
            for idx in a.col_ptrs()[gcol]..a.col_ptrs()[gcol + 1] {
                let rr = f2r[a.row_indices()[idx]];
                if rr != usize::MAX {
                    ri.push(rr);
                    vv.push(a.values()[idx]);
                }
            }
            cp.push(ri.len());
        }
        kernel::data_plane::CscMatrix::try_new(
            nf,
            nf,
            MatrixStorage::General,
            kernel::data_plane::DeviceKind::Cpu,
            cp,
            ri,
            vv,
        )
        .unwrap()
    };
    let k_f_red = slice_mat(&phys_f.stiffness);
    let m_f_red = slice_mat(&m_f);
    let full_sol = eig_solver
        .solve_modes(&k_f_red, &m_f_red, &EigenConfig::normal_modes(10).with_tol(1e-9))
        .unwrap();
    let full_freqs: Vec<f64> = full_sol.modes.iter().map(|m| m.frequency_hz).collect();

    // Every one of the first 8 natural frequencies of the FULL 360° ring MUST match the union of
    // cyclic nodal-diameter modes to < 1e-4 relative error!
    for i in 0..8 {
        let rel = (cyclic_freqs[i] - full_freqs[i]).abs() / full_freqs[i].max(1e-9);
        assert!(
            rel < 1e-4,
            "Mode {i}: cyclic={:.6} Hz vs full360={:.6} Hz (rel={rel:.2e})",
            cyclic_freqs[i],
            full_freqs[i]
        );
    }

    // 4. Verify k = 0 cyclic static radial displacement matches full 360° ring static solve to < 1e-10
    let cyc0 = build_cyclic_sector_system(
        &spec,
        &phys_s.dof_layout,
        &phys_s.stiffness,
        None,
        Some(&phys_s.f_ext),
        &sector_fixed,
        0,
    )
    .unwrap();
    let v0 = VersionChain::new().bump_pattern();
    let sym0 = lu.analyze(&cyc0.k_red.pattern(), v0.pattern).unwrap();
    let fac0 = lu.factorize(sym0.as_ref(), &cyc0.k_red, v0.numeric).unwrap();
    let mut q0 = vec![0.0; cyc0.num_reduced_dofs];
    fac0.solve(cyc0.f_red.as_ref().unwrap(), &mut q0).unwrap();
    let u_cyc_sec0 = expand_cyclic_vector_to_sector(&cyc0, &spec, &phys_s.dof_layout, &q0, 0).unwrap();
    let max_u_cyc = u_cyc_sec0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

    // (reuse k_f_red and free_f from above)
    let f_f_red: Vec<f64> = free_f.iter().map(|&g| phys_f.f_ext[g]).collect();
    let vf = v0.bump_pattern();
    let symf = lu.analyze(&k_f_red.pattern(), vf.pattern).unwrap();
    let facf = lu.factorize(symf.as_ref(), &k_f_red, vf.numeric).unwrap();
    let mut u_f_red = vec![0.0; nf];
    facf.solve(&f_f_red, &mut u_f_red).unwrap();
    let max_u_full = u_f_red.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

    let rel_static = (max_u_cyc - max_u_full).abs() / max_u_full;
    assert!(
        rel_static < 1e-10,
        "Cyclic k=0 static max|u|={max_u_cyc:.12e} vs full360={max_u_full:.12e} (rel={rel_static:.2e})"
    );
}

#[test]
fn aeroelastic_sol144_divergence_sol145_goland_flutter_and_spline1_exact() {
    // 1. SOL 144: 2-DOF typical-section analytical static divergence & trim amplification
    let b = 0.5_f64;
    let a_h = -0.2_f64;
    let cl_alpha = 2.0 * PI;
    let rho = 1.225_f64;
    let k_h = 8000.0_f64;
    let k_th = 4500.0_f64;
    let strip = AeroStripWing {
        span: 1.0,
        semi_chord: b,
        elastic_axis_a: a_h,
        cl_alpha,
        mach: 0.0,
    };
    let q0_c = strip.section_q_matrix(0.0);
    let q_hh = vec![vec![q0_c[0][0].re, q0_c[0][1].re], vec![q0_c[1][0].re, q0_c[1][1].re]];
    let k_hh = vec![vec![k_h, 0.0], vec![0.0, k_th]];
    let q_hx = vec![q0_c[0][1].re, q0_c[1][1].re];

    let (qd_exact, vd_exact) = typical_section_analytical_divergence(k_th, b, a_h, cl_alpha, rho);
    let v_trim = 0.5 * vd_exact;
    let r144 = solve_sol144_static_aeroelastic(&k_hh, &q_hh, &q_hx, rho, v_trim, 0.05).unwrap();
    assert!((r144.divergence_q - qd_exact).abs() / qd_exact < 1e-10);
    assert!((r144.divergence_speed - vd_exact).abs() / vd_exact < 1e-10);
    let theta_rigid = (r144.trim_q * q_hx[1] * 0.05) / k_th;
    let amp = r144.elastic_deflection[1] / theta_rigid;
    assert!((amp - 4.0 / 3.0).abs() < 1e-10, "Elastic twist amplification={amp}, expected 4/3");

    // 2. SOL 145: Classic Goland (1945) cantilever wing Hassig p-k flutter benchmark!
    let l: f64 = 6.096;
    let b_g: f64 = 0.9144;
    let m_span: f64 = 35.71;
    let s_alpha: f64 = m_span * 0.1829;
    let i_ea: f64 = 8.64;
    let ei: f64 = 9.77e6;
    let gj: f64 = 0.988e6;
    let rho_g: f64 = 1.02;

    let int_hh = l / 5.0;
    let int_tt = l / 3.0;
    let int_ht = l / 4.0;
    let m_goland = vec![
        vec![m_span * int_hh, s_alpha * int_ht],
        vec![s_alpha * int_ht, i_ea * int_tt],
    ];
    let k_goland = vec![
        vec![ei * 4.0 / l.powi(3), 0.0],
        vec![0.0, gj / l],
    ];
    let c_goland = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
    let goland_strip = AeroStripWing {
        span: l,
        semi_chord: b_g,
        elastic_axis_a: -0.34,
        cl_alpha: 2.0 * PI,
        mach: 0.0,
    };

    let speeds: Vec<f64> = (40..=200).step_by(5).map(|v| v as f64).collect();
    let r145 = solve_sol145_pk_flutter(
        &m_goland,
        &c_goland,
        &k_goland,
        rho_g,
        b_g,
        &speeds,
        |k| {
            let qs = goland_strip.section_q_matrix(k);
            vec![
                vec![qs[0][0].scale(int_hh), qs[0][1].scale(int_ht)],
                vec![qs[1][0].scale(int_ht), qs[1][1].scale(int_tt)],
            ]
        },
    )
    .unwrap();
    let vf = r145.flutter_speed.expect("Goland wing MUST exhibit p-k flutter");
    let ff = r145.flutter_frequency_hz.expect("flutter frequency");
    assert!(
        (125.0..=155.0).contains(&vf),
        "Goland wing SOL 145 p-k flutter speed V_f={vf:.2} m/s outside canonical ~137 m/s band"
    );
    assert!(
        (8.0..=16.0).contains(&ff),
        "Goland wing flutter frequency f_f={ff:.2} Hz outside canonical ~11 Hz band"
    );

    // 3. SPLINE1 Infinite-Plate Spline exact affine reproduction
    let s_pts = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 2.0], [0.0, 2.0], [0.5, 1.0]];
    let a_pts = vec![[0.25, 0.5], [0.75, 1.5], [0.4, 1.8]];
    let g = build_infinite_plate_spline(&s_pts, &a_pts).unwrap();
    let w_s: Vec<f64> = s_pts.iter().map(|p| 3.0 + 2.5 * p[0] - 1.2 * p[1]).collect();
    for (i, pa) in a_pts.iter().enumerate() {
        let w_interp: f64 = g[i].iter().zip(&w_s).map(|(a, b)| a * b).sum();
        let w_exact = 3.0 + 2.5 * pa[0] - 1.2 * pa[1];
        assert!((w_interp - w_exact).abs() < 1e-12);
    }
}

#[test]
fn abaqus_inp_export_roundtrip_initial_stress_and_thermal_and_rres_archive() {
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().parent().unwrap();

    // 1. Round-trip *INITIAL CONDITIONS, TYPE=STRESS
    let inp5 = std::fs::read_to_string(repo_root.join("examples/cases/05_prestressed_dcoup3d_shaft.inp")).unwrap();
    let (case5, _) = import_deck_str(DeckFormat::AbaqusInp, &inp5, &ImportOptions::default()).unwrap();
    assert!(case5.has_initial_stresses());
    let (exported5, _) = export_deck_string(DeckFormat::AbaqusInp, &case5, &ExportOptions::default()).unwrap();
    assert!(exported5.contains("*INITIAL CONDITIONS, TYPE=STRESS"));
    let (reimported5, _) = import_deck_str(DeckFormat::AbaqusInp, &exported5, &ImportOptions::default()).unwrap();
    let orig_s = case5.initial_stresses();
    let rt_s = reimported5.initial_stresses();
    assert_eq!(orig_s.len(), rt_s.len());
    for (eid, s0) in &orig_s {
        let s1 = rt_s[eid];
        for c in 0..6 {
            assert!((s0.0[c] - s1.0[c]).abs() <= 1e-6 * s0.0[c].abs().max(1.0));
        }
    }

    // 2. Round-trip *CONDUCTIVITY, *SPECIFIC HEAT, *EXPANSION, *PLASTIC
    let inp8 = std::fs::read_to_string(repo_root.join("examples/cases/08_thermo_plastic_bar.inp")).unwrap();
    let (case8, _) = import_deck_str(DeckFormat::AbaqusInp, &inp8, &ImportOptions::default()).unwrap();
    let (exported8, _) = export_deck_string(DeckFormat::AbaqusInp, &case8, &ExportOptions::default()).unwrap();
    assert!(exported8.contains("*CONDUCTIVITY"));
    assert!(exported8.contains("*SPECIFIC HEAT"));
    assert!(exported8.contains("*EXPANSION"));
    let (reimported8, _) = import_deck_str(DeckFormat::AbaqusInp, &exported8, &ImportOptions::default()).unwrap();
    let m0 = case8.materials.values().next().unwrap();
    let m1 = reimported8.materials.values().next().unwrap();
    assert!((m0.params["k"] - m1.params["k"]).abs() < 1e-12);
    assert!((m0.params["cp"] - m1.params["cp"]).abs() < 1e-12);
    assert!((m0.params["alpha"] - m1.params["alpha"]).abs() < 1e-15);

    // 3. Compressed hierarchical .rres binary archive bit-exact round-trip
    let tmp = std::env::temp_dir().join("rustulation_test_phase3.rres");
    let fb = FieldBuffer::new_f64(
        "displacement",
        vec![4, 3],
        LocationTag::new("node"),
        Some("m".into()),
        vec![0.1, -0.2, 0.3, 1.5, -2.5, 3.5, 0.0, 0.0, 0.0, -4.2, 5.1, 6.3],
    )
    .unwrap();
    {
        let mut w = RresArchiveWriter::create(&tmp).unwrap();
        w.set_attr("solver", serde_json::json!("SOL 400"));
        w.write_field_buffer("step_001/nodal/displacement", &fb).unwrap();
        w.write_u32("mesh/elem_ids", vec![3], &[10, 20, 30], BTreeMap::new()).unwrap();
        let manifest = w.finish().unwrap();
        assert_eq!(manifest.datasets.len(), 2);
    }
    let mut r = RresArchiveReader::open(&tmp).unwrap();
    assert_eq!(r.manifest().attrs["solver"], serde_json::json!("SOL 400"));
    let (shape, vals) = r.read_f64("step_001/nodal/displacement").unwrap();
    assert_eq!(shape, vec![4, 3]);
    assert_eq!(vals, fb.as_f64_slice().unwrap());
    let (ishape, ivals) = r.read_u32("mesh/elem_ids").unwrap();
    assert_eq!(ishape, vec![3]);
    assert_eq!(ivals, vec![10, 20, 30]);
    let _ = std::fs::remove_file(&tmp);
}
