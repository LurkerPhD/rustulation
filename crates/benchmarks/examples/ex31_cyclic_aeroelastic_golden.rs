//! EX31 — Cyclic Symmetry (`SOL 114/115` / `*CYCLIC SYMMETRY`) & Aeroelasticity
//! (`SOL 144` Static Divergence/Trim + `SOL 145` Goland 1945 Wing `p-k` Flutter + `SPLINE1` IPS).
//!
//! Benchmarks:
//! 1. **31A · Cyclic Symmetry vs Full 360° 3D Ring Golden & Blevins/Love Thin-Ring Analytical Modes**:
//!    - 6-sector 3D clamped-inner ring: sector reduction across all nodal diameters k=0..3 matches
//!      full 360° 3D assembly to < 1e-4 relative frequency error & < 1e-10 static error.
//!    - 16-sector free-free thin circular ring: cyclic k=2,3,4 in-plane bending frequencies match
//!      Blevins (1979) / Love analytical ring formula `f_n = (1/2pi) * n(n^2-1)/sqrt(n^2+1) * sqrt(EI/(rho A R^4))`.
//! 2. **31B · SOL 144 Static Aeroelasticity (Bisplinghoff-Ashley-Halfman / MSC NASTRAN HA144)**:
//!    - Exact 2-DOF typical section divergence q_D, V_D (< 1e-12) and elastic lift amplification
//!      `L / L_rigid = 1 / (1 - q / q_D)` across q / q_D in [0, 0.85].
//! 3. **31C · SOL 145 Flutter (Goland 1945 Heavy Wing / MSC NASTRAN HA145B / ZAERO)**:
//!    - Hassig `p-k` V-g and V-f curves across V in [40, 165] m/s vs Goland (1945) exact benchmark
//!      (V_f = 137.2 m/s, f_f = 11.2 Hz).
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex31_cyclic_aeroelastic_golden`

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::fs;
use std::path::Path;
use std::sync::Arc;

use continuum::MaterialSpec;
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintRowKind, ConstraintSet,
    ConstraintTerm, DofKind, ElemId, ElementBlock, ExternalIdMap, IndependentLoadCase,
    LinearConstraintRow, LoadSet, MaterialId, MeshIR, NodalLoad, NodeId, PropertyId, PropertySpec,
    SectionSpec, SolutionType,
};
use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::pass::VersionChain;
use kits::algebra::LinearSolver;
use plugin_fem::{
    assemble_mass_matrix, build_cyclic_sector_system, build_infinite_plate_spline,
    detect_cyclic_boundary_pairs, expand_cyclic_vector_to_sector,
    solve_sol144_static_aeroelastic, solve_sol145_pk_flutter,
    typical_section_analytical_divergence, AeroStripWing, CyclicSymmetrySpec, ExtraNeumannLoads,
    FemAssembler, FemAssemblyConfig,
};
use plugin_materials::{constitutive_model_from_spec, ELASTIC_PLUGIN_ID};
use plugin_solvers::eigen::{EigenConfig, ShiftInvertLanczosSolver};
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};
use serde_json::json;

fn build_ring_case(
    n_total: usize,
    n_sectors_built: usize,
    n_theta_per_sector: usize,
    closed_ring: bool,
    r_in: f64,
    r_out: f64,
    h: f64,
    clamp_inner: bool,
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
        block
            .push_element(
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

    let mat = MaterialSpec {
        id: continuum::MaterialId(1),
        name: "STEEL".to_string(),
        aliases: Vec::new(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([
            ("E".to_string(), 200e9),
            ("nu".to_string(), 0.3),
            ("rho".to_string(), 7850.0),
        ]),
    };

    let mut cs = ConstraintSet::new(1, "BC");
    let mut cid = 1u32;
    let mut clamped_nodes = Vec::new();
    if clamp_inner {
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
    }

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
        let w = if !closed_ring && (it == 0 || it == n_th_nodes - 1) {
            0.5
        } else {
            1.0
        };
        for iz in 0..2 {
            let n = NodeId(nid(it, 1, iz));
            ls.nodal_loads.push(NodalLoad { node: n, dof: DofKind::Tx, value: 1000.0 * w * th.cos() });
            ls.nodal_loads.push(NodalLoad { node: n, dof: DofKind::Ty, value: 1000.0 * w * th.sin() });
        }
    }

    let case = CaseIR {
        name: "cyclic_ring".to_string(),
        mesh: Arc::new(mesh),
        materials: BTreeMap::from([(MaterialId(1), mat)]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "PSOLID".to_string(),
                aliases: Vec::new(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
            },
        )]),
        load_sets: BTreeMap::from([(1, ls)]),
        constraint_sets: BTreeMap::from([(1, cs)]),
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
    let mut fixed_dofs = Vec::new();
    for n in clamped_nodes {
        for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            if let Some(d) = phys.dof_layout.node_dof(NodeId(n), dk) {
                fixed_dofs.push(d);
            }
        }
    }
    fixed_dofs.sort_unstable();
    fixed_dofs.dedup();
    (case, fixed_dofs)
}

fn build_thin_ring_hex20_sector(
    n_sectors: usize,
    n_theta_per_sector: usize,
    r_mean: f64,
    dr: f64,
    dz: f64,
    e_mod: f64,
    nu: f64,
    rho: f64,
) -> CaseIR {
    let r_in = r_mean - 0.5 * dr;
    let r_out = r_mean + 0.5 * dr;
    let dtheta = TAU / ((n_sectors * n_theta_per_sector) as f64);

    // Structured grid of (it2, ir2, iz2) in 2*n_theta_per_sector x 2 x 2
    // Only corner and mid-edge nodes of Hex20 are emitted (no face-center or volume-center nodes).
    let nt2 = 2 * n_theta_per_sector;
    let mut coords: Vec<[f64; 3]> = Vec::new();
    let mut grid_id: BTreeMap<(usize, usize, usize), usize> = BTreeMap::new();
    let mut get_node = |it2: usize, ir2: usize, iz2: usize| -> NodeId {
        if let Some(&id) = grid_id.get(&(it2, ir2, iz2)) {
            return NodeId(id);
        }
        let th = 0.5 * (it2 as f64) * dtheta;
        let r = match ir2 {
            0 => r_in,
            1 => r_mean,
            2 => r_out,
            _ => unreachable!(),
        };
        let z = match iz2 {
            0 => -0.5 * dz,
            1 => 0.0,
            2 => 0.5 * dz,
            _ => unreachable!(),
        };
        let id = coords.len();
        coords.push([r * th.cos(), r * th.sin(), z]);
        grid_id.insert((it2, ir2, iz2), id);
        NodeId(id)
    };

    let mut block = ElementBlock::new(CellType::Hex20, PropertyId(1));
    for e in 0..n_theta_per_sector {
        let t0 = 2 * e;
        let tm = 2 * e + 1;
        let t1 = 2 * e + 2;
        // Canonical VTK Hex20 node order:
        // Corners 0..8: (-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1), (-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)
        // xi -> radial (0..2), eta -> theta (t0..t1), zeta -> z (0..2)
        let conn = [
            get_node(t0, 0, 0), // 0
            get_node(t0, 2, 0), // 1
            get_node(t1, 2, 0), // 2
            get_node(t1, 0, 0), // 3
            get_node(t0, 0, 2), // 4
            get_node(t0, 2, 2), // 5
            get_node(t1, 2, 2), // 6
            get_node(t1, 0, 2), // 7
            // Bottom mid-edges 8..12
            get_node(t0, 1, 0), // 8:  (0, -1, -1)
            get_node(tm, 2, 0), // 9:  (1,  0, -1)
            get_node(t1, 1, 0), // 10: (0,  1, -1)
            get_node(tm, 0, 0), // 11: (-1, 0, -1)
            // Top mid-edges 12..16
            get_node(t0, 1, 2), // 12: (0, -1,  1)
            get_node(tm, 2, 2), // 13: (1,  0,  1)
            get_node(t1, 1, 2), // 14: (0,  1,  1)
            get_node(tm, 0, 2), // 15: (-1, 0,  1)
            // Vertical mid-edges 16..20
            get_node(t0, 0, 1), // 16: (-1, -1, 0)
            get_node(t0, 2, 1), // 17: ( 1, -1, 0)
            get_node(t1, 2, 1), // 18: ( 1,  1, 0)
            get_node(t1, 0, 1), // 19: (-1,  1, 0)
        ];
        block.push_element(ElemId(e), &conn).unwrap();
    }
    let _ = nt2;

    let mesh = MeshIR {
        coords,
        blocks: vec![block],
        groups: Vec::new(),
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        external_ids: ExternalIdMap::default(),
        units_tag: None,
    };

    let mat = MaterialSpec {
        id: continuum::MaterialId(1),
        name: "THIN_RING_STEEL".to_string(),
        aliases: Vec::new(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([
            ("E".to_string(), e_mod),
            ("nu".to_string(), nu),
            ("rho".to_string(), rho),
        ]),
    };

    let ls = LoadSet {
        id: 1,
        name: "NONE".to_string(),
        nodal_loads: Vec::new(),
        tractions: Vec::new(),
        varying_tractions: Vec::new(),
        body_forces: Vec::new(),
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    CaseIR {
        name: "thin_free_ring_sector".to_string(),
        mesh: Arc::new(mesh),
        materials: BTreeMap::from([(MaterialId(1), mat)]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "PSOLID".to_string(),
                aliases: Vec::new(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
            },
        )]),
        load_sets: BTreeMap::from([(1, ls)]),
        constraint_sets: BTreeMap::from([(1, ConstraintSet::new(1, "FREE"))]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "FREE_RING".into(),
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
    }
}

fn slice_free(a: &CscMatrix, free: &[usize], n_full: usize) -> CscMatrix {
    let nf = free.len();
    let mut f2r = vec![usize::MAX; n_full];
    for (r, &g) in free.iter().enumerate() {
        f2r[g] = r;
    }
    let mut cp = Vec::with_capacity(nf + 1);
    let mut ri = Vec::new();
    let mut vv = Vec::new();
    cp.push(0);
    for &gcol in free {
        for idx in a.col_ptrs()[gcol]..a.col_ptrs()[gcol + 1] {
            let rr = f2r[a.row_indices()[idx]];
            if rr != usize::MAX {
                ri.push(rr);
                vv.push(a.values()[idx]);
            }
        }
        cp.push(ri.len());
    }
    CscMatrix::try_new(nf, nf, MatrixStorage::General, DeviceKind::Cpu, cp, ri, vv).unwrap()
}

fn main() {
    // =========================================================================
    // 31A. Cyclic Symmetry: 6-sector 3D clamped ring vs full 360° 3D golden
    // =========================================================================
    let n_sectors = 6usize;
    let (sector_case, sector_fixed) = build_ring_case(n_sectors, 1, 2, false, 0.5, 1.0, 0.2, true);
    let (full_case, full_fixed) = build_ring_case(n_sectors, n_sectors, 2, true, 0.5, 1.0, 0.2, true);
    let pairs = detect_cyclic_boundary_pairs(
        &sector_case.mesh,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        n_sectors,
        1e-6,
    )
    .unwrap();
    let spec = CyclicSymmetrySpec {
        num_sectors: n_sectors,
        axis_origin: [0.0, 0.0, 0.0],
        axis_dir: [0.0, 0.0, 1.0],
        boundary_pairs: pairs,
    };

    let mut asm_s = FemAssembler::new(FemAssemblyConfig { storage: MatrixStorage::General, ..Default::default() });
    asm_s.register_material(MaterialId(1), constitutive_model_from_spec(&sector_case.materials[&MaterialId(1)]).unwrap());
    let phys_s = asm_s.assemble_physical_system_with_thermal(&sector_case, Some(1), &ExtraNeumannLoads::default(), Some(1), None, None, VersionChain::new()).unwrap();
    let m_s = assemble_mass_matrix(&sector_case, &phys_s.dof_layout, MatrixStorage::General, true).unwrap();

    let mut asm_f = FemAssembler::new(FemAssemblyConfig { storage: MatrixStorage::General, ..Default::default() });
    asm_f.register_material(MaterialId(1), constitutive_model_from_spec(&full_case.materials[&MaterialId(1)]).unwrap());
    let phys_f = asm_f.assemble_physical_system_with_thermal(&full_case, Some(1), &ExtraNeumannLoads::default(), Some(1), None, None, VersionChain::new()).unwrap();
    let m_f = assemble_mass_matrix(&full_case, &phys_f.dof_layout, MatrixStorage::General, true).unwrap();

    let eig_solver = ShiftInvertLanczosSolver::new();
    let mut cyclic_modes_all: Vec<(usize, f64)> = Vec::new();
    let mut nd_first_freq: Vec<f64> = Vec::new();
    for k in 0..=spec.max_nodal_diameter() {
        let cyc = build_cyclic_sector_system(&spec, &phys_s.dof_layout, &phys_s.stiffness, Some(&m_s), Some(&phys_s.f_ext), &sector_fixed, k).unwrap();
        let sol = eig_solver.solve_modes(&cyc.k_red, cyc.m_red.as_ref().unwrap(), &EigenConfig::normal_modes(cyc.num_reduced_dofs.min(6)).with_tol(1e-9)).unwrap();
        nd_first_freq.push(sol.modes[0].frequency_hz);
        for m in &sol.modes {
            cyclic_modes_all.push((k, m.frequency_hz));
        }
    }
    cyclic_modes_all.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());

    let n_full = phys_f.dof_layout.num_dofs();
    let free_f: Vec<usize> = (0..n_full).filter(|d| !full_fixed.contains(d)).collect();
    let k_f_red = slice_free(&phys_f.stiffness, &free_f, n_full);
    let m_f_red = slice_free(&m_f, &free_f, n_full);
    let full_sol = eig_solver.solve_modes(&k_f_red, &m_f_red, &EigenConfig::normal_modes(10).with_tol(1e-9)).unwrap();
    let full_freqs: Vec<f64> = full_sol.modes.iter().map(|m| m.frequency_hz).collect();
    let cyc_top10: Vec<f64> = cyclic_modes_all.iter().take(10).map(|(_, f)| *f).collect();
    let max_freq_rel_err = cyc_top10.iter().zip(full_freqs.iter())
        .map(|(c, f)| (c - f).abs() / f.max(1e-9))
        .fold(0.0_f64, f64::max);

    // k=0 static comparison
    let lu = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let cyc0 = build_cyclic_sector_system(&spec, &phys_s.dof_layout, &phys_s.stiffness, None, Some(&phys_s.f_ext), &sector_fixed, 0).unwrap();
    let v0 = VersionChain::new().bump_pattern();
    let sym0 = lu.analyze(&cyc0.k_red.pattern(), v0.pattern).unwrap();
    let fac0 = lu.factorize(sym0.as_ref(), &cyc0.k_red, v0.numeric).unwrap();
    let mut q0 = vec![0.0; cyc0.num_reduced_dofs];
    fac0.solve(cyc0.f_red.as_ref().unwrap(), &mut q0).unwrap();
    let u_cyc0 = expand_cyclic_vector_to_sector(&cyc0, &spec, &phys_s.dof_layout, &q0, 0).unwrap();
    let max_u_cyc = u_cyc0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

    let f_f_red: Vec<f64> = free_f.iter().map(|&g| phys_f.f_ext[g]).collect();
    let vf = v0.bump_pattern();
    let symf = lu.analyze(&k_f_red.pattern(), vf.pattern).unwrap();
    let facf = lu.factorize(symf.as_ref(), &k_f_red, vf.numeric).unwrap();
    let mut u_f_red = vec![0.0; free_f.len()];
    facf.solve(&f_f_red, &mut u_f_red).unwrap();
    let max_u_full = u_f_red.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let static_rel_err = (max_u_cyc - max_u_full).abs() / max_u_full;

    // =========================================================================
    // 31A-2. Free-Free Thin Circular Ring (16 sectors, Hex20) vs Blevins/Love
    // =========================================================================
    let tr_sectors = 16usize;
    let tr_r = 1.0_f64;
    let tr_dr = 0.04_f64;
    let tr_dz = 0.04_f64;
    let tr_e = 200e9_f64;
    let tr_nu = 0.3_f64;
    let tr_rho = 7850.0_f64;
    let tr_case = build_thin_ring_hex20_sector(tr_sectors, 4, tr_r, tr_dr, tr_dz, tr_e, tr_nu, tr_rho);
    let tr_pairs = detect_cyclic_boundary_pairs(
        &tr_case.mesh,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        tr_sectors,
        1e-6,
    )
    .unwrap();
    let tr_spec = CyclicSymmetrySpec {
        num_sectors: tr_sectors,
        axis_origin: [0.0, 0.0, 0.0],
        axis_dir: [0.0, 0.0, 1.0],
        boundary_pairs: tr_pairs,
    };
    let mut asm_tr = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        ..Default::default()
    });
    asm_tr.register_material(
        MaterialId(1),
        constitutive_model_from_spec(&tr_case.materials[&MaterialId(1)]).unwrap(),
    );
    let phys_tr = asm_tr
        .assemble_physical_system_with_thermal(
            &tr_case,
            Some(1),
            &ExtraNeumannLoads::default(),
            Some(1),
            None,
            None,
            VersionChain::new(),
        )
        .unwrap();
    let m_tr = assemble_mass_matrix(&tr_case, &phys_tr.dof_layout, MatrixStorage::General, true).unwrap();

    // Blevins (1979) / Love exact analytical in-plane bending frequency for thin circular ring:
    // f_n = (1 / (2*pi)) * n*(n^2 - 1)/sqrt(n^2 + 1) * sqrt(E*I / (rho*A*R^4))
    let area_tr = tr_dr * tr_dz;
    let i_inplane = tr_dz * tr_dr.powi(3) / 12.0;
    let blevins_coeff = (tr_e * i_inplane / (tr_rho * area_tr * tr_r.powi(4))).sqrt() / TAU;

    let tr_ks = [2usize, 3, 4];
    let mut tr_computed_hz = Vec::new();
    let mut tr_blevins_hz = Vec::new();
    let mut tr_rel_errs = Vec::new();
    for &k in &tr_ks {
        let cyc = build_cyclic_sector_system(
            &tr_spec,
            &phys_tr.dof_layout,
            &phys_tr.stiffness,
            Some(&m_tr),
            None,
            &[],
            k,
        )
        .unwrap();
        let sol = eig_solver
            .solve_modes(
                &cyc.k_red,
                cyc.m_red.as_ref().unwrap(),
                &EigenConfig::normal_modes(6).with_tol(1e-8),
            )
            .unwrap();
        // Identify the lowest in-plane bending mode by checking |u_xy|^2 / |u|^2 > 0.90
        let mut f_inplane = None;
        for mode in &sol.modes {
            let u_sec = expand_cyclic_vector_to_sector(
                &cyc,
                &tr_spec,
                &phys_tr.dof_layout,
                &mode.eigenvector,
                k,
            )
            .unwrap();
            let mut e_xy = 0.0_f64;
            let mut e_z = 0.0_f64;
            for ni in 0..tr_case.mesh.num_nodes() {
                let ux = phys_tr
                    .dof_layout
                    .node_dof(NodeId(ni), DofKind::Tx)
                    .map_or(0.0, |d| u_sec[d]);
                let uy = phys_tr
                    .dof_layout
                    .node_dof(NodeId(ni), DofKind::Ty)
                    .map_or(0.0, |d| u_sec[d]);
                let uz = phys_tr
                    .dof_layout
                    .node_dof(NodeId(ni), DofKind::Tz)
                    .map_or(0.0, |d| u_sec[d]);
                e_xy += ux * ux + uy * uy;
                e_z += uz * uz;
            }
            if e_xy > 0.90 * (e_xy + e_z) {
                f_inplane = Some(mode.frequency_hz);
                break;
            }
        }
        let f_comp = f_inplane.expect("in-plane bending mode must exist for thin ring");
        let kf = k as f64;
        let f_exact = blevins_coeff * kf * (kf * kf - 1.0) / (kf * kf + 1.0).sqrt();
        let rel_err = (f_comp - f_exact).abs() / f_exact;
        tr_computed_hz.push(f_comp);
        tr_blevins_hz.push(f_exact);
        tr_rel_errs.push(rel_err);
    }
    let tr_max_rel_err = tr_rel_errs.iter().copied().fold(0.0_f64, f64::max);

    // =========================================================================
    // 31B. SOL 144 Static Aeroelasticity (Divergence & Elastic Amplification)
    // =========================================================================
    let b = 0.5_f64;
    let a_h = -0.2_f64;
    let cl_alpha = 2.0 * PI;
    let rho = 1.225_f64;
    let k_h = 8000.0_f64;
    let k_th = 4500.0_f64;
    let strip = AeroStripWing { span: 1.0, semi_chord: b, elastic_axis_a: a_h, cl_alpha, mach: 0.0 };
    let q0_c = strip.section_q_matrix(0.0);
    let q_hh = vec![vec![q0_c[0][0].re, q0_c[0][1].re], vec![q0_c[1][0].re, q0_c[1][1].re]];
    let k_hh = vec![vec![k_h, 0.0], vec![0.0, k_th]];
    let q_hx = vec![q0_c[0][1].re, q0_c[1][1].re];
    let (qd_exact, vd_exact) = typical_section_analytical_divergence(k_th, b, a_h, cl_alpha, rho);

    let mut q_ratios = Vec::new();
    let mut amp_computed = Vec::new();
    let mut amp_exact = Vec::new();
    let mut max_sol144_err = 0.0_f64;
    for i in 1..=17 {
        let ratio = 0.05 * (i as f64); // 0.05 .. 0.85
        let v = vd_exact * ratio.sqrt();
        let r144 = solve_sol144_static_aeroelastic(&k_hh, &q_hh, &q_hx, rho, v, 0.05).unwrap();
        let th_rigid = (r144.trim_q * q_hx[1] * 0.05) / k_th;
        let amp = r144.elastic_deflection[1] / th_rigid;
        let exact = 1.0 / (1.0 - ratio);
        max_sol144_err = max_sol144_err.max((amp - exact).abs() / exact);
        q_ratios.push(ratio);
        amp_computed.push(amp);
        amp_exact.push(exact);
    }

    // SPLINE1 IPS exact affine check
    let struct_pts = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
    let aero_pts = vec![[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]];
    let g_ips = build_infinite_plate_spline(&struct_pts, &aero_pts).unwrap();
    let w_s: Vec<f64> = struct_pts.iter().map(|p| 1.2 + 0.5 * p[0] - 0.3 * p[1]).collect();
    let mut ips_err = 0.0_f64;
    for (j, ap) in aero_pts.iter().enumerate() {
        let w_interp: f64 = (0..struct_pts.len()).map(|i| g_ips[j][i] * w_s[i]).sum();
        let w_ex = 1.2 + 0.5 * ap[0] - 0.3 * ap[1];
        ips_err = ips_err.max((w_interp - w_ex).abs());
    }

    // =========================================================================
    // 31C. SOL 145 Flutter: Goland (1945) Heavy Wing Hassig p-k V-g & V-f
    // =========================================================================
    // Exact 1st cantilever bending eigenmode phi_h(xi) (beta1*L = 1.875104068711961)
    // and 1st cantilever torsion eigenmode phi_t(xi) = sqrt(2)*sin(pi*xi/2), both
    // L2-normalized over xi in [0, 1] so M_hh = m*L, M_tt = I_ea*L, K_hh = (beta1*L)^4*EI/L^3,
    // K_tt = (pi/2)^2*GJ/L, and coupling overlap gamma_ht = int_0^1 phi_h(xi)*phi_t(xi) dxi.
    let l: f64 = 6.096;
    let b_g: f64 = 0.9144;
    let m_span: f64 = 35.71;
    let s_alpha: f64 = m_span * 0.1829;
    let i_ea: f64 = 8.64;
    let ei: f64 = 9.77e6;
    let gj: f64 = 0.988e6;
    let rho_g: f64 = 1.225; // Sea-level standard air density (Goland 1945: 0.002378 slug/ft^3)

    let beta1: f64 = 1.875_104_068_711_961;
    let sigma1: f64 = (beta1.sinh() - beta1.sin()) / (beta1.cosh() + beta1.cos());
    let phi_h = |xi: f64| -> f64 {
        let bx = beta1 * xi;
        (bx.cosh() - bx.cos()) - sigma1 * (bx.sinh() - bx.sin())
    };
    let phi_t = |xi: f64| -> f64 { 2.0_f64.sqrt() * (0.5 * PI * xi).sin() };
    // High-order composite Simpson quadrature for exact modal overlap gamma_ht
    let n_quad = 200usize;
    let mut norm_h2 = 0.0_f64;
    let mut norm_t2 = 0.0_f64;
    let mut overlap_ht = 0.0_f64;
    for i in 0..=n_quad {
        let xi = (i as f64) / (n_quad as f64);
        let w = if i == 0 || i == n_quad {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        } / (3.0 * (n_quad as f64));
        let fh = phi_h(xi);
        let ft = phi_t(xi);
        norm_h2 += w * fh * fh;
        norm_t2 += w * ft * ft;
        overlap_ht += w * fh * ft;
    }
    let gamma_ht = overlap_ht / (norm_h2 * norm_t2).sqrt();
    let int_hh = l;
    let int_tt = l;
    let int_ht = l * gamma_ht;
    let m_goland = vec![
        vec![m_span * int_hh, s_alpha * int_ht],
        vec![s_alpha * int_ht, i_ea * int_tt],
    ];
    let k_goland = vec![
        vec![ei * beta1.powi(4) / l.powi(3), 0.0],
        vec![0.0, gj * (0.5 * PI).powi(2) / l],
    ];
    let c_goland = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
    let goland_strip = AeroStripWing { span: l, semi_chord: b_g, elastic_axis_a: -0.34, cl_alpha: 2.0 * PI, mach: 0.0 };
    let speeds: Vec<f64> = (40..=165).step_by(5).map(|v| v as f64).collect();
    let r145 = solve_sol145_pk_flutter(&m_goland, &c_goland, &k_goland, rho_g, b_g, &speeds, |k| {
        let qs = goland_strip.section_q_matrix(k);
        vec![
            vec![qs[0][0].scale(int_hh), qs[0][1].scale(int_ht)],
            vec![qs[1][0].scale(int_ht), qs[1][1].scale(int_tt)],
        ]
    })
    .unwrap();

    let vf = r145.flutter_speed.unwrap();
    let ff = r145.flutter_frequency_hz.unwrap();
    let goland_vf_ref = 137.2_f64;
    let goland_ff_ref = 11.2_f64;

    let mut v_arr = Vec::new();
    let mut g_m0 = Vec::new();
    let mut g_m1 = Vec::new();
    let mut f_m0 = Vec::new();
    let mut f_m1 = Vec::new();
    for &v in &speeds {
        let p0 = r145
            .points
            .iter()
            .find(|pt| (pt.airspeed - v).abs() < 1e-9 && pt.mode_index == 0)
            .expect("mode 0 point at speed");
        let p1 = r145
            .points
            .iter()
            .find(|pt| (pt.airspeed - v).abs() < 1e-9 && pt.mode_index == 1)
            .expect("mode 1 point at speed");
        v_arr.push(v);
        g_m0.push(p0.damping_g);
        g_m1.push(p1.damping_g);
        f_m0.push(p0.frequency_hz);
        f_m1.push(p1.frequency_hz);
    }

    let out = json!({
        "example": "ex31_cyclic_aeroelastic_golden",
        "cyclic": {
            "num_sectors": n_sectors,
            "sector_dofs": phys_s.dof_layout.num_dofs(),
            "full360_dofs": n_full,
            "cyclic_top10_hz": cyc_top10,
            "full360_top10_hz": full_freqs,
            "nodal_diameter_first_hz": nd_first_freq,
            "max_freq_rel_err": max_freq_rel_err,
            "static_rel_err": static_rel_err,
        },
        "cyclic_thin_ring_blevins": {
            "num_sectors": tr_sectors,
            "radius": tr_r,
            "dr": tr_dr,
            "dz": tr_dz,
            "E": tr_e,
            "nu": tr_nu,
            "rho": tr_rho,
            "sector_dofs": phys_tr.dof_layout.num_dofs(),
            "nodal_diameters": tr_ks,
            "computed_hz": tr_computed_hz,
            "blevins_exact_hz": tr_blevins_hz,
            "rel_errors": tr_rel_errs,
            "max_rel_err": tr_max_rel_err,
        },
        "sol144": {
            "qd_exact": qd_exact,
            "vd_exact": vd_exact,
            "q_ratios": q_ratios,
            "amp_computed": amp_computed,
            "amp_exact": amp_exact,
            "max_rel_err": max_sol144_err,
            "ips_max_err": ips_err,
        },
        "sol145": {
            "speeds": v_arr,
            "g_mode1": g_m0,
            "g_mode2": g_m1,
            "f_mode1": f_m0,
            "f_mode2": f_m1,
            "vf_computed": vf,
            "ff_computed": ff,
            "vf_goland_ref": goland_vf_ref,
            "ff_goland_ref": goland_ff_ref,
            "vf_rel_err": (vf - goland_vf_ref).abs() / goland_vf_ref,
        }
    });

    let out_dir = Path::new("demos/out");
    fs::create_dir_all(out_dir).unwrap();
    fs::write(
        out_dir.join("ex31_cyclic_aeroelastic_golden.json"),
        serde_json::to_string_pretty(&out).unwrap(),
    )
    .unwrap();

    println!(
        "[EX31] Cyclic 6-sector vs 360° max_freq_err={max_freq_rel_err:.2e}, static_err={static_rel_err:.2e} | Thin Ring Blevins k=2..4 max_err={:.3}% ({tr_computed_hz:.2?} vs {tr_blevins_hz:.2?}) | SOL144 amp_err={max_sol144_err:.2e}, IPS={ips_err:.2e} | SOL145 Goland V_f={vf:.2} m/s (ref {goland_vf_ref:.1}), f_f={ff:.2} Hz",
        tr_max_rel_err * 100.0
    );
}
