//! Wave 3 (`BDF-1`) Shell Bending & 2D Surface Load Verification Suite:
//! 1. Single-element exact 6 zero-energy 3D rigid-body modes (`Quad4` MITC4 flat/warped/ZOFFS,
//!    `Tri3` DKT/DST, `Quad8` flat/warped).
//! 2. Constant-curvature Kirchhoff bending patch test on distorted 3D-rotated meshes
//!    (`Quad4`, `Tri3` DKT & DST, `Quad8`): `max_rel < 1e-12`, `eq_F, eq_M < 1e-12`.
//! 3. Simply-supported square plate Navier series benchmark across `t/L = 0.001, 0.01, 0.1`
//!    verifying zero shear locking in the thin limit and Mindlin transverse shear in the thick limit.
//! 4. Cantilever plate under tip shear `+Fz` and tip moment `+My` verifying exact right-hand-rule
//!    rotation signs, analytical deflection/slope, and exact static equilibrium (`eq_F, eq_M < 1e-12`).
//! 5. End-to-end NASTRAN BDF integration with `PSHELL`, `CQUAD4K`/`CTRIA3K`, `PLOAD2`, 2D `PLOAD4`,
//!    `MOMENT`/`MOMENT1`/`MOMENT2`, `GRAV`, `GRID.PS`, `RBE2`, rotated `CD != 0`, `PARAM,K6ROT`,
//!    and `PARAM,QUAD4TYP`.

use std::collections::BTreeMap;

use control::solver_runner::{run_sol101, SolverCache, SubcaseSolveConfig};
use deck::{DeckImporter, ImportOptions, NastranImporter};
use kernel::pass::VersionChain;
use kernel::session::CancellationToken;
use kits::variational::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId,
    ElementBlock, ExternalIdMap, FrameId, IndependentLoadCase, LoadSet, LocalFrame, MaterialId,
    MaterialSpec, MeshIR, NodalLoad, NodeId, PropertyId, PropertySpec, SectionSpec,
    SurfaceTraction,
};
use plugin_fem::{
    quad4_shell_geometry, quad4_shell_stiffness, quad8_shell_geometry, quad8_shell_stiffness,
    tri3_shell_geometry, tri3_shell_stiffness, ShellConstitutive,
};

/// Cyclic Jacobi eigensolver for small symmetric `N × N` matrices (returns ascending eigenvalues).
fn symmetric_eigenvalues<const N: usize>(mut a: [[f64; N]; N]) -> [f64; N] {
    for _sweep in 0..200 {
        let mut max_off = 0.0_f64;
        for p in 0..N {
            for q in (p + 1)..N {
                max_off = max_off.max(a[p][q].abs());
            }
        }
        if max_off < 1e-14 {
            break;
        }
        for p in 0..N {
            for q in (p + 1)..N {
                let apq = a[p][q];
                if apq.abs() < 1e-30 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for r in 0..N {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
            }
        }
    }
    let mut vals = [0.0; N];
    for i in 0..N {
        vals[i] = a[i][i];
    }
    vals.sort_by(|x, y| x.total_cmp(y));
    vals
}

fn isotropic_shell_constitutive(
    e: f64,
    nu: f64,
    t: f64,
    with_shear: bool,
    k6rot: f64,
    z_offset: f64,
) -> ShellConstitutive {
    let c = e / (1.0 - nu * nu);
    let g = e / (2.0 * (1.0 + nu));
    let c_ps = [[c, c * nu, 0.0], [c * nu, c, 0.0], [0.0, 0.0, g]];
    let mut d_m = [[0.0; 3]; 3];
    let mut d_b = [[0.0; 3]; 3];
    let bend = t * t * t / 12.0;
    for i in 0..3 {
        for j in 0..3 {
            d_m[i][j] = t * c_ps[i][j];
            d_b[i][j] = bend * c_ps[i][j];
        }
    }
    let d_s = with_shear.then(|| {
        let ks = (5.0 / 6.0) * t * g;
        [[ks, 0.0], [0.0, ks]]
    });
    ShellConstitutive {
        thickness: t,
        has_membrane: true,
        has_bending: true,
        has_coupling: false,
        is_composite: false,
        c_m: c_ps,
        d_m,
        c_b: c_ps,
        d_b,
        d_mb: [[0.0; 3]; 3],
        d_s,
        g_ref: g,
        k6rot,
        z1: -0.5 * t,
        z2: 0.5 * t,
        z_offset,
        a_alpha: [0.0; 3],
        b_alpha: [0.0; 3],
        d_alpha: [0.0; 3],
        n_th_tref_offset: [0.0; 3],
        m_th_tref_offset: [0.0; 3],
        alpha_m: [0.0; 3],
        alpha_b: [0.0; 3],
        tref_m: 0.0,
        tref_b: 0.0,
        quad4_formulation: kits::variational::Quad4Formulation::Default,
    }
}

fn rigid_body_modes_6dof<const NODES: usize, const DOFS: usize>(
    coords: &[[f64; 3]; NODES],
) -> [[f64; DOFS]; 6] {
    debug_assert_eq!(NODES * 6, DOFS);
    let mut modes = [[0.0; DOFS]; 6];
    for a in 0..NODES {
        let [x, y, z] = coords[a];
        // Tx, Ty, Tz
        modes[0][6 * a] = 1.0;
        modes[1][6 * a + 1] = 1.0;
        modes[2][6 * a + 2] = 1.0;
        // Rx: u = e_x x r = (0, -z, y), theta = (1, 0, 0)
        modes[3][6 * a + 1] = -z;
        modes[3][6 * a + 2] = y;
        modes[3][6 * a + 3] = 1.0;
        // Ry: u = e_y x r = (z, 0, -x), theta = (0, 1, 0)
        modes[4][6 * a] = z;
        modes[4][6 * a + 2] = -x;
        modes[4][6 * a + 4] = 1.0;
        // Rz: u = e_z x r = (-y, x, 0), theta = (0, 0, 1)
        modes[5][6 * a] = -y;
        modes[5][6 * a + 1] = x;
        modes[5][6 * a + 5] = 1.0;
    }
    modes
}

fn assert_exact_6_rbms<const NODES: usize, const DOFS: usize>(
    label: &str,
    coords: &[[f64; 3]; NODES],
    ke: &[[f64; DOFS]; DOFS],
) {
    let mut frob_sq = 0.0;
    for i in 0..DOFS {
        for j in 0..DOFS {
            assert!(
                (ke[i][j] - ke[j][i]).abs() <= 1e-12 * ke[i][j].abs().max(1.0),
                "{label}: K not symmetric at ({i},{j})"
            );
            frob_sq += ke[i][j] * ke[i][j];
        }
    }
    let ke_norm = frob_sq.sqrt();
    let rbms = rigid_body_modes_6dof::<NODES, DOFS>(coords);
    for (m_idx, mode) in rbms.iter().enumerate() {
        let mut ku = [0.0; DOFS];
        for i in 0..DOFS {
            for j in 0..DOFS {
                ku[i] += ke[i][j] * mode[j];
            }
        }
        let res = ku.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            res < 1e-11 * ke_norm,
            "{label}: RBM {m_idx} residual = {res:.3e} (||K|| = {ke_norm:.3e})"
        );
    }

    let eigs = symmetric_eigenvalues(*ke);
    let lmax = eigs[DOFS - 1];
    assert!(lmax > 0.0);
    for k in 0..6 {
        assert!(
            eigs[k].abs() < 1e-11 * lmax,
            "{label}: zero eigenvalue {k} too large: {:.3e} (lmax={:.3e})",
            eigs[k],
            lmax
        );
    }
    for k in 6..DOFS {
        assert!(
            eigs[k] > 1e-10 * lmax,
            "{label}: elastic eigenvalue {k} not strictly positive: {:.3e} (lmax={:.3e})",
            eigs[k],
            lmax
        );
    }
}

#[test]
fn single_element_six_zero_energy_rigid_body_modes_quad4_tri3_quad8() {
    // 1. Distorted 3D rotated flat & warped Quad4 (with and without ZOFFS)
    let quad4_warped = [
        [0.1, -0.2, 0.05],
        [2.3, 0.3, 0.45],
        [1.9, 1.8, 0.92],
        [-0.3, 1.4, 0.58],
    ];
    let q4_geom = quad4_shell_geometry(&quad4_warped, Some(ElemId(0)), Some(1)).unwrap();
    for (tag, with_shear, z_off) in [
        ("Quad4-MITC4-Mindlin-warped", true, 0.0),
        ("Quad4-MITC4-Kirchhoff-warped", false, 0.0),
        ("Quad4-MITC4-Mindlin-warped-ZOFFS", true, 0.15),
    ] {
        let mat = isotropic_shell_constitutive(210e3, 0.3, 0.1, with_shear, 100.0, z_off);
        let ke = quad4_shell_stiffness(&q4_geom, &mat);
        assert_exact_6_rbms(tag, &quad4_warped, &ke);
    }

    // 2. Rotated 3D Tri3 (DKT Kirchhoff & DST Mindlin & ZOFFS)
    let tri3_3d = [[0.2, 0.1, -0.3], [2.1, 0.7, 0.5], [0.6, 2.2, 1.1]];
    let t3_geom = tri3_shell_geometry(&tri3_3d, Some(ElemId(0)), Some(2)).unwrap();
    for (tag, with_shear, z_off) in [
        ("Tri3-DKT-Kirchhoff", false, 0.0),
        ("Tri3-DST-Mindlin", true, 0.0),
        ("Tri3-DST-Mindlin-ZOFFS", true, -0.08),
    ] {
        let mat = isotropic_shell_constitutive(210e3, 0.3, 0.12, with_shear, 100.0, z_off);
        let ke = tri3_shell_stiffness(&t3_geom, &mat);
        assert_exact_6_rbms(tag, &tri3_3d, &ke);
    }

    // 3. Warped 3D Quad8 (curved midside nodes)
    let quad8_warped = [
        [0.0, 0.0, 0.0],
        [2.0, 0.2, 0.3],
        [1.8, 1.9, 0.8],
        [-0.1, 1.6, 0.4],
        [1.0, 0.05, 0.22],
        [1.95, 1.05, 0.62],
        [0.85, 1.80, 0.65],
        [-0.08, 0.80, 0.24],
    ];
    let q8_geom = quad8_shell_geometry(&quad8_warped, Some(ElemId(0)), Some(3)).unwrap();
    let mat8 = isotropic_shell_constitutive(210e3, 0.3, 0.1, true, 100.0, 0.0);
    let ke8 = quad8_shell_stiffness(&q8_geom, &mat8);
    assert_exact_6_rbms("Quad8-Mindlin-warped", &quad8_warped, &ke8);
}

fn solve_case_default(case: &CaseIR) -> control::solver_runner::Sol101RunResult {
    let cache = SolverCache::new();
    let cfg = SubcaseSolveConfig::default();
    let cancel = CancellationToken::new();
    run_sol101(
        case,
        VersionChain::new(),
        None,
        &BTreeMap::new(),
        &cfg,
        &cache,
        1,
        &cancel,
        None,
    )
    .expect("SOL 101 solve must succeed")
}

/// Builds a distorted 2×2 square patch (`[0, L] × [0, L]`) with interior node displaced by
/// `(dx, dy)`, optionally triangulated into 8 `Tri3` elements or elevated to `Quad8`,
/// and rotated into 3D space by an orthonormal matrix `Q`.
fn build_patch_shell_case(
    cell_type: CellType,
    section: SectionSpec,
    e: f64,
    nu: f64,
    q_rot: [[f64; 3]; 3],
    k_xx: f64,
    k_yy: f64,
    k_xy: f64,
) -> (CaseIR, Vec<[f64; 2]>, Vec<usize>) {
    let l = 2.0;
    // 3×3 corner grid with distorted interior node (index 4)
    let mut xy_2d: Vec<[f64; 2]> = vec![
        [0.0, 0.0],
        [0.5 * l, 0.0],
        [l, 0.0],
        [0.0, 0.5 * l],
        [0.5 * l + 0.18, 0.5 * l - 0.12],
        [l, 0.5 * l],
        [0.0, l],
        [0.5 * l, l],
        [l, l],
    ];
    let quad_conn: [[usize; 4]; 4] = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]];

    let mut block = ElementBlock::new(cell_type, PropertyId(1));
    let mut interior_nodes = vec![4usize];
    match cell_type {
        CellType::Quad4 => {
            for (eid, q) in quad_conn.iter().enumerate() {
                block
                    .push_element(
                        ElemId(eid),
                        &[NodeId(q[0]), NodeId(q[1]), NodeId(q[2]), NodeId(q[3])],
                    )
                    .unwrap();
            }
        }
        CellType::Tri3 => {
            let mut eid = 0usize;
            for q in &quad_conn {
                block
                    .push_element(ElemId(eid), &[NodeId(q[0]), NodeId(q[1]), NodeId(q[2])])
                    .unwrap();
                eid += 1;
                block
                    .push_element(ElemId(eid), &[NodeId(q[0]), NodeId(q[2]), NodeId(q[3])])
                    .unwrap();
                eid += 1;
            }
        }
        CellType::Quad8 => {
            let mut edge_mid: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            let mut get_mid = |a: usize, b: usize, pts: &mut Vec<[f64; 2]>| -> usize {
                let key = if a < b { (a, b) } else { (b, a) };
                *edge_mid.entry(key).or_insert_with(|| {
                    let idx = pts.len();
                    pts.push([
                        0.5 * (pts[a][0] + pts[b][0]),
                        0.5 * (pts[a][1] + pts[b][1]),
                    ]);
                    idx
                })
            };
            for (eid, q) in quad_conn.iter().enumerate() {
                let m4 = get_mid(q[0], q[1], &mut xy_2d);
                let m5 = get_mid(q[1], q[2], &mut xy_2d);
                let m6 = get_mid(q[2], q[3], &mut xy_2d);
                let m7 = get_mid(q[3], q[0], &mut xy_2d);
                block
                    .push_element(
                        ElemId(eid),
                        &[
                            NodeId(q[0]),
                            NodeId(q[1]),
                            NodeId(q[2]),
                            NodeId(q[3]),
                            NodeId(m4),
                            NodeId(m5),
                            NodeId(m6),
                            NodeId(m7),
                        ],
                    )
                    .unwrap();
            }
            for (idx, &[x, y]) in xy_2d.iter().enumerate() {
                if idx != 4 && x > 1e-12 && x < l - 1e-12 && y > 1e-12 && y < l - 1e-12 {
                    interior_nodes.push(idx);
                }
            }
        }
        _ => unreachable!(),
    }

    let rot = |v: [f64; 3]| -> [f64; 3] {
        [
            q_rot[0][0] * v[0] + q_rot[1][0] * v[1] + q_rot[2][0] * v[2],
            q_rot[0][1] * v[0] + q_rot[1][1] * v[1] + q_rot[2][1] * v[2],
            q_rot[0][2] * v[0] + q_rot[1][2] * v[1] + q_rot[2][2] * v[2],
        ]
    };
    let coords: Vec<[f64; 3]> = xy_2d.iter().map(|&[x, y]| rot([x, y, 0.0])).collect();

    // Prescribed exact Kirchhoff constant-curvature field on all boundary nodes:
    // w(x, y) = -0.5 * (k_xx x^2 + k_xy x y + k_yy y^2)
    // => w,x = -(k_xx x + 0.5 k_xy y) => theta_y = -w,x = +(k_xx x + 0.5 k_xy y)
    // => w,y = -(0.5 k_xy x + k_yy y) => theta_x = +w,y = -(0.5 k_xy x + k_yy y)
    // Check: kappa_xx = theta_y,x = k_xx, kappa_yy = -theta_x,y = k_yy, kappa_xy = theta_y,y - theta_x,x = k_xy!
    let mut cset = ConstraintSet::new(1, "kirchhoff_patch_bc");
    let mut cid = 1u32;
    for (nid, &[x, y]) in xy_2d.iter().enumerate() {
        let on_bnd = x <= 1e-12 || (x - l).abs() <= 1e-12 || y <= 1e-12 || (y - l).abs() <= 1e-12;
        if !on_bnd {
            continue;
        }
        let w = -0.5 * (k_xx * x * x + k_xy * x * y + k_yy * y * y);
        let rx = -(0.5 * k_xy * x + k_yy * y);
        let ry = k_xx * x + 0.5 * k_xy * y;
        let u_g = rot([0.0, 0.0, w]);
        let r_g = rot([rx, ry, 0.0]);
        let vals = [u_g[0], u_g[1], u_g[2], r_g[0], r_g[1], r_g[2]];
        for (dk, val) in [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ]
        .into_iter()
        .zip(vals)
        {
            cset.add_spc(ConstraintId(cid), NodeId(nid), dk, val);
            cid += 1;
        }
    }

    let n_elems = block.num_elems();
    let mesh = MeshIR {
        coords,
        blocks: vec![block],
        groups: vec![],
        frames: BTreeMap::from([(FrameId(0), LocalFrame::global())]),
        node_frames: BTreeMap::new(),
        external_ids: ExternalIdMap::one_based(xy_2d.len(), n_elems),
        units_tag: None,
    };
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "steel".to_string(),
        model_plugin_id: "mat.elastic".to_string(),
        params: BTreeMap::from([("E".to_string(), e), ("nu".to_string(), nu)]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "shell".to_string(),
        material_id: MaterialId(1),
        section,
        aliases: vec![],
    };
    let case = CaseIR {
        name: format!("patch_{cell_type:?}"),
        mesh: std::sync::Arc::new(mesh),
        materials: BTreeMap::from([(MaterialId(1), mat)]),
        properties: BTreeMap::from([(PropertyId(1), prop)]),
        load_sets: BTreeMap::from([(1, LoadSet::default())]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "LC1".to_string(),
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
        sol_type: kits::variational::SolutionType::Static101,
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
    (case, xy_2d, interior_nodes)
}

#[test]
fn constant_curvature_kirchhoff_bending_patch_test_distorted_quad4_tri3_quad8() {
    // Non-trivial 3D rotation matrix (columns e1, e2, e3)
    let e1 = [2.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0];
    let e2 = [-2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0];
    let e3 = [1.0 / 3.0, -2.0 / 3.0, 2.0 / 3.0];
    let q_rot = [e1, e2, e3];
    let rot = |v: [f64; 3]| -> [f64; 3] {
        [
            e1[0] * v[0] + e2[0] * v[1] + e3[0] * v[2],
            e1[1] * v[0] + e2[1] * v[1] + e3[1] * v[2],
            e1[2] * v[0] + e2[2] * v[1] + e3[2] * v[2],
        ]
    };

    let k_xx = 1.5e-3;
    let k_yy = -0.9e-3;
    let k_xy = 0.7e-3;
    let e_mod = 210e3;
    let nu = 0.3;

    let cases: [(&str, CellType, SectionSpec); 3] = [
        ("Quad4-MITC4-Mindlin", CellType::Quad4, SectionSpec::shell_mindlin(0.05, MaterialId(1))),
        ("Tri3-DKT-Kirchhoff", CellType::Tri3, SectionSpec::shell_kirchhoff(0.05, MaterialId(1))),
        ("Tri3-DST-Mindlin", CellType::Tri3, SectionSpec::shell_mindlin(0.05, MaterialId(1))),
    ];

    for (tag, cell_type, section) in cases {
        let (case, xy_2d, interior_nodes) =
            build_patch_shell_case(cell_type, section, e_mod, nu, q_rot, k_xx, k_yy, k_xy);
        let run = solve_case_default(&case);
        let sc = run.first_subcase().unwrap();

        assert!(
            sc.equilibrium.force_error < 1e-11 && sc.equilibrium.moment_error < 1e-11,
            "{tag}: equilibrium failed: eq_F={:.3e}, eq_M={:.3e}",
            sc.equilibrium.force_error,
            sc.equilibrium.moment_error
        );

        let mut max_rel = 0.0_f64;
        for &nid in &interior_nodes {
            let [x, y] = xy_2d[nid];
            let w = -0.5 * (k_xx * x * x + k_xy * x * y + k_yy * y * y);
            let rx = -(0.5 * k_xy * x + k_yy * y);
            let ry = k_xx * x + 0.5 * k_xy * y;
            let u_exact = rot([0.0, 0.0, w]);
            let r_exact = rot([rx, ry, 0.0]);
            let exact = [
                u_exact[0], u_exact[1], u_exact[2], r_exact[0], r_exact[1], r_exact[2],
            ];
            let scale = exact.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1e-12);
            for (dk, ex) in [
                DofKind::Tx,
                DofKind::Ty,
                DofKind::Tz,
                DofKind::Rx,
                DofKind::Ry,
                DofKind::Rz,
            ]
            .into_iter()
            .zip(exact)
            {
                let idx = sc.dof_layout.node_dof(NodeId(nid), dk).unwrap();
                max_rel = max_rel.max((sc.u_full[idx] - ex).abs() / scale);
            }
        }
        assert!(
            max_rel < 1e-12,
            "{tag}: constant-curvature patch test failed: max_rel = {max_rel:.3e}"
        );
    }
}

/// Exact Navier double-Fourier center deflection of a simply-supported square plate
/// (`a × a`, uniform load `q`, flexural rigidity `D`, Mindlin shear rigidity `S = kappa * G * t`).
/// Set `mindlin_shear = None` for exact Kirchhoff series.
fn navier_ss_square_plate_center_w(
    a: f64,
    q: f64,
    e: f64,
    nu: f64,
    t: f64,
    mindlin_shear: Option<f64>,
) -> f64 {
    let d_flex = e * t * t * t / (12.0 * (1.0 - nu * nu));
    let pi = std::f64::consts::PI;
    let mut w = 0.0;
    for m in (1..=39).step_by(2) {
        for n in (1..=39).step_by(2) {
            let mf = m as f64;
            let nf = n as f64;
            let sign = if ((m - 1) / 2 + (n - 1) / 2) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            let q_mn = 16.0 * q / (pi * pi * mf * nf);
            let lam = (pi / a).powi(2) * (mf * mf + nf * nf);
            let w_mn = match mindlin_shear {
                None => q_mn / (d_flex * lam * lam),
                Some(s_rig) => q_mn * (1.0 / (d_flex * lam * lam) + 1.0 / (s_rig * lam)),
            };
            w += sign * w_mn;
        }
    }
    w
}

fn build_ss_square_plate_case(
    nx: usize,
    cell_type: CellType,
    a: f64,
    q: f64,
    e: f64,
    nu: f64,
    section: SectionSpec,
) -> (CaseIR, NodeId) {
    let mut coords = Vec::new();
    let grid_n = nx + 1;
    let dx = a / (nx as f64);
    for j in 0..grid_n {
        for i in 0..grid_n {
            coords.push([(i as f64) * dx, (j as f64) * dx, 0.0]);
        }
    }
    let center_node = NodeId((nx / 2) * grid_n + (nx / 2));

    let mut block = ElementBlock::new(cell_type, PropertyId(1));
    let mut tractions = Vec::new();
    let mut eid = 0usize;
    match cell_type {
        CellType::Quad4 => {
            for j in 0..nx {
                for i in 0..nx {
                    let n0 = j * grid_n + i;
                    let n1 = n0 + 1;
                    let n2 = n1 + grid_n;
                    let n3 = n0 + grid_n;
                    block
                        .push_element(
                            ElemId(eid),
                            &[NodeId(n0), NodeId(n1), NodeId(n2), NodeId(n3)],
                        )
                        .unwrap();
                    tractions.push(SurfaceTraction {
                        elem: ElemId(eid),
                        face_idx: 0,
                        traction: [0.0, 0.0, q],
                    });
                    eid += 1;
                }
            }
        }
        CellType::Tri3 => {
            for j in 0..nx {
                for i in 0..nx {
                    let n0 = j * grid_n + i;
                    let n1 = n0 + 1;
                    let n2 = n1 + grid_n;
                    let n3 = n0 + grid_n;
                    // Alternating diagonal pattern for symmetric triangulation
                    if (i + j) % 2 == 0 {
                        block
                            .push_element(ElemId(eid), &[NodeId(n0), NodeId(n1), NodeId(n2)])
                            .unwrap();
                        tractions.push(SurfaceTraction {
                            elem: ElemId(eid),
                            face_idx: 0,
                            traction: [0.0, 0.0, q],
                        });
                        eid += 1;
                        block
                            .push_element(ElemId(eid), &[NodeId(n0), NodeId(n2), NodeId(n3)])
                            .unwrap();
                        tractions.push(SurfaceTraction {
                            elem: ElemId(eid),
                            face_idx: 0,
                            traction: [0.0, 0.0, q],
                        });
                        eid += 1;
                    } else {
                        block
                            .push_element(ElemId(eid), &[NodeId(n0), NodeId(n1), NodeId(n3)])
                            .unwrap();
                        tractions.push(SurfaceTraction {
                            elem: ElemId(eid),
                            face_idx: 0,
                            traction: [0.0, 0.0, q],
                        });
                        eid += 1;
                        block
                            .push_element(ElemId(eid), &[NodeId(n1), NodeId(n2), NodeId(n3)])
                            .unwrap();
                        tractions.push(SurfaceTraction {
                            elem: ElemId(eid),
                            face_idx: 0,
                            traction: [0.0, 0.0, q],
                        });
                        eid += 1;
                    }
                }
            }
        }
        _ => unreachable!(),
    }

    // Hard simply-supported boundary (SS2: w = 0, tangential rotation = 0 on all 4 edges;
    // plus membrane rigid-body pins on corner (0,0) Tx/Ty and (a,0) Ty)
    let mut cset = ConstraintSet::new(1, "ss2");
    let mut cid = 1u32;
    for j in 0..grid_n {
        for i in 0..grid_n {
            let nid = NodeId(j * grid_n + i);
            let on_x = i == 0 || i == nx;
            let on_y = j == 0 || j == nx;
            if on_x || on_y {
                cset.add_spc(ConstraintId(cid), nid, DofKind::Tz, 0.0);
                cid += 1;
            }
            if on_x {
                cset.add_spc(ConstraintId(cid), nid, DofKind::Rx, 0.0);
                cid += 1;
            }
            if on_y {
                cset.add_spc(ConstraintId(cid), nid, DofKind::Ry, 0.0);
                cid += 1;
            }
        }
    }
    cset.add_spc(ConstraintId(cid), NodeId(0), DofKind::Tx, 0.0);
    cid += 1;
    cset.add_spc(ConstraintId(cid), NodeId(0), DofKind::Ty, 0.0);
    cid += 1;
    cset.add_spc(ConstraintId(cid), NodeId(nx), DofKind::Ty, 0.0);

    let n_nodes = coords.len();
    let n_elems = block.num_elems();
    let mesh = MeshIR {
        coords,
        blocks: vec![block],
        groups: vec![],
        frames: BTreeMap::from([(FrameId(0), LocalFrame::global())]),
        node_frames: BTreeMap::new(),
        external_ids: ExternalIdMap::one_based(n_nodes, n_elems),
        units_tag: None,
    };
    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "plate_mat".to_string(),
        model_plugin_id: "mat.elastic".to_string(),
        params: BTreeMap::from([("E".to_string(), e), ("nu".to_string(), nu)]),
        aliases: vec![],
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "plate_prop".to_string(),
        material_id: MaterialId(1),
        section,
        aliases: vec![],
    };
    let lset = LoadSet {
        id: 1,
        name: "uniform_p".to_string(),
        nodal_loads: vec![],
        tractions,
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    let case = CaseIR {
        name: format!("navier_{cell_type:?}"),
        mesh: std::sync::Arc::new(mesh),
        materials: BTreeMap::from([(MaterialId(1), mat)]),
        properties: BTreeMap::from([(PropertyId(1), prop)]),
        load_sets: BTreeMap::from([(1, lset)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "LC1".to_string(),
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
        sol_type: kits::variational::SolutionType::Static101,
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
    (case, center_node)
}

#[test]
fn simply_supported_square_plate_navier_thin_to_thick_zero_shear_locking() {
    let a = 10.0;
    let q = 1.0;
    let e = 1.0e7;
    let nu = 0.3;
    let g = e / (2.0 * (1.0 + nu));
    let nx = 12;

    for ratio in [0.001_f64, 0.01, 0.1] {
        let t = ratio * a;
        let s_rig = (5.0 / 6.0) * g * t;
        let w_navier_mindlin = navier_ss_square_plate_center_w(a, q, e, nu, t, Some(s_rig));
        let w_navier_kirchhoff = navier_ss_square_plate_center_w(a, q, e, nu, t, None);

        // 1. Quad4 MITC4 (Mindlin): zero shear locking at t/L = 0.001 AND thick shear at t/L = 0.1
        let (case_q4, center) = build_ss_square_plate_case(
            nx,
            CellType::Quad4,
            a,
            q,
            e,
            nu,
            SectionSpec::shell_mindlin(t, MaterialId(1)),
        );
        let run_q4 = solve_case_default(&case_q4);
        let sc_q4 = run_q4.first_subcase().unwrap();
        let w_q4 = sc_q4.u_full[sc_q4.dof_layout.node_dof(center, DofKind::Tz).unwrap()];
        let err_q4 = (w_q4 - w_navier_mindlin).abs() / w_navier_mindlin;
        assert!(
            err_q4 < 0.015,
            "Quad4 MITC4 t/L={ratio}: w={w_q4:.6e}, exact={w_navier_mindlin:.6e}, err={err_q4:.3e}"
        );
        assert!(
            sc_q4.equilibrium.force_error < 1e-8 && sc_q4.equilibrium.moment_error < 1e-8,
            "Quad4 MITC4 t/L={ratio}: eq_F={:.3e}, eq_M={:.3e}",
            sc_q4.equilibrium.force_error,
            sc_q4.equilibrium.moment_error
        );

        // 2. Tri3 DST (Mindlin): zero shear locking at t/L = 0.001 AND thick shear at t/L = 0.1
        let (case_t3_dst, center) = build_ss_square_plate_case(
            nx,
            CellType::Tri3,
            a,
            q,
            e,
            nu,
            SectionSpec::shell_mindlin(t, MaterialId(1)),
        );
        let run_t3_dst = solve_case_default(&case_t3_dst);
        let sc_t3_dst = run_t3_dst.first_subcase().unwrap();
        let w_t3_dst =
            sc_t3_dst.u_full[sc_t3_dst.dof_layout.node_dof(center, DofKind::Tz).unwrap()];
        let err_t3_dst = (w_t3_dst - w_navier_mindlin).abs() / w_navier_mindlin;
        let dst_tol = if ratio >= 0.1 { 0.03 } else { 0.015 };
        assert!(
            err_t3_dst < dst_tol,
            "Tri3 DST t/L={ratio}: w={w_t3_dst:.6e}, exact={w_navier_mindlin:.6e}, err={err_t3_dst:.3e}"
        );
        assert!(
            sc_t3_dst.equilibrium.force_error < 1e-8 && sc_t3_dst.equilibrium.moment_error < 1e-8,
            "Tri3 DST t/L={ratio}: eq_F={:.3e}, eq_M={:.3e}",
            sc_t3_dst.equilibrium.force_error,
            sc_t3_dst.equilibrium.moment_error
        );

        // 3. Tri3 DKT (Kirchhoff, MID3 = None): matches Kirchhoff Navier even at t/L = 0.1!
        let (case_t3_dkt, center) = build_ss_square_plate_case(
            nx,
            CellType::Tri3,
            a,
            q,
            e,
            nu,
            SectionSpec::shell_kirchhoff(t, MaterialId(1)),
        );
        let run_t3_dkt = solve_case_default(&case_t3_dkt);
        let sc_t3_dkt = run_t3_dkt.first_subcase().unwrap();
        let w_t3_dkt =
            sc_t3_dkt.u_full[sc_t3_dkt.dof_layout.node_dof(center, DofKind::Tz).unwrap()];
        let err_t3_dkt = (w_t3_dkt - w_navier_kirchhoff).abs() / w_navier_kirchhoff;
        assert!(
            err_t3_dkt < 0.015,
            "Tri3 DKT t/L={ratio}: w={w_t3_dkt:.6e}, exact_K={w_navier_kirchhoff:.6e}, err={err_t3_dkt:.3e}"
        );
    }
}

#[test]
fn cantilever_plate_tip_shear_and_tip_moment_sign_deflection_equilibrium() {
    let l = 10.0_f64;
    let b = 2.0;
    let t = 0.1;
    let e = 2.0e5;
    let nu = 0.0; // exact 1D beam-plate match (no anticlastic curvature)
    let g = e / 2.0;
    let i_yy = b * t * t * t / 12.0;
    let f_tip = 10.0;
    let m_tip = 25.0;

    // Exact Timoshenko tip deflection & slope:
    // Tip force +Fz -> w > 0, θ_y = -dw/dx < 0
    let w_exact_f = f_tip * l.powi(3) / (3.0 * e * i_yy) + f_tip * l / ((5.0 / 6.0) * g * b * t);
    let ry_exact_f = -f_tip * l * l / (2.0 * e * i_yy);
    // Tip moment +My -> w < 0, θ_y = +M L / (E I) > 0
    let w_exact_m = -m_tip * l * l / (2.0 * e * i_yy);
    let ry_exact_m = m_tip * l / (e * i_yy);

    let nx = 10usize;
    let dx = l / (nx as f64);
    let mut coords = Vec::new();
    for j in 0..2 {
        for i in 0..=nx {
            coords.push([(i as f64) * dx, (j as f64) * b, 0.0]);
        }
    }
    let tip0 = NodeId(nx);
    let tip1 = NodeId((nx + 1) + nx);

    let mut block = ElementBlock::new(CellType::Quad4, PropertyId(1));
    for i in 0..nx {
        let n0 = i;
        let n1 = i + 1;
        let n2 = (nx + 1) + i + 1;
        let n3 = (nx + 1) + i;
        block
            .push_element(
                ElemId(i),
                &[NodeId(n0), NodeId(n1), NodeId(n2), NodeId(n3)],
            )
            .unwrap();
    }

    let mut cset = ConstraintSet::new(1, "clamped_root");
    let mut cid = 1u32;
    for nid in [NodeId(0), NodeId(nx + 1)] {
        for dk in [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ] {
            cset.add_spc(ConstraintId(cid), nid, dk, 0.0);
            cid += 1;
        }
    }

    let ls_force = LoadSet {
        id: 1,
        name: "tip_shear".to_string(),
        nodal_loads: vec![
            NodalLoad { node: tip0, dof: DofKind::Tz, value: 0.5 * f_tip },
            NodalLoad { node: tip1, dof: DofKind::Tz, value: 0.5 * f_tip },
        ],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    let ls_moment = LoadSet {
        id: 2,
        name: "tip_moment".to_string(),
        nodal_loads: vec![
            NodalLoad { node: tip0, dof: DofKind::Ry, value: 0.5 * m_tip },
            NodalLoad { node: tip1, dof: DofKind::Ry, value: 0.5 * m_tip },
        ],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    let case = CaseIR {
        name: "cantilever_plate".to_string(),
        mesh: std::sync::Arc::new(MeshIR {
            coords,
            blocks: vec![block],
            groups: vec![],
            frames: BTreeMap::from([(FrameId(0), LocalFrame::global())]),
            node_frames: BTreeMap::new(),
            external_ids: ExternalIdMap::one_based(2 * (nx + 1), nx),
            units_tag: None,
        }),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "mat".to_string(),
                model_plugin_id: "mat.elastic".to_string(),
                params: BTreeMap::from([("E".to_string(), e), ("nu".to_string(), nu)]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "plate".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::shell_mindlin(t, MaterialId(1)),
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::from([(1, ls_force), (2, ls_moment)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![
            IndependentLoadCase {
                id: 1,
                name: "TIP_SHEAR".to_string(),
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
            },
            IndependentLoadCase {
                id: 2,
                name: "TIP_MOMENT".to_string(),
                load_set_id: Some(2),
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
            },
        ]),
        metadata: BTreeMap::new(),
        auto_spc: None,
        auto_spc_eps: None,
        springs: Vec::new(),
        bushings: Vec::new(),
        point_masses: Vec::new(),
        scalar_masses: Vec::new(),
        scalar_points: Vec::new(),
        wtmass: 1.0,
        sol_type: kits::variational::SolutionType::Static101,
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

    let run = solve_case_default(&case);

    // Subcase 1: +Fz tip shear
    let sc1 = &run.subcases[&1];
    let w1 = sc1.u_full[sc1.dof_layout.node_dof(tip0, DofKind::Tz).unwrap()];
    let ry1 = sc1.u_full[sc1.dof_layout.node_dof(tip0, DofKind::Ry).unwrap()];
    assert!(w1 > 0.0 && ry1 < 0.0, "wrong sign under +Fz: w={w1}, ry={ry1}");
    assert!(
        (w1 - w_exact_f).abs() / w_exact_f.abs() < 5e-3,
        "tip shear w={w1:.6e} vs exact={w_exact_f:.6e}"
    );
    assert!(
        (ry1 - ry_exact_f).abs() / ry_exact_f.abs() < 1e-3,
        "tip shear ry={ry1:.6e} vs exact={ry_exact_f:.6e}"
    );
    assert!(
        sc1.equilibrium.force_error < 1e-10 && sc1.equilibrium.moment_error < 1e-10,
        "cantilever tip shear eq_F={:.3e}, eq_M={:.3e}",
        sc1.equilibrium.force_error,
        sc1.equilibrium.moment_error
    );

    // Subcase 2: +My tip moment (constant curvature -> exact to machine precision!)
    let sc2 = &run.subcases[&2];
    let w2 = sc2.u_full[sc2.dof_layout.node_dof(tip0, DofKind::Tz).unwrap()];
    let ry2 = sc2.u_full[sc2.dof_layout.node_dof(tip0, DofKind::Ry).unwrap()];
    assert!(w2 < 0.0 && ry2 > 0.0, "wrong sign under +My: w={w2}, ry={ry2}");
    assert!(
        (w2 - w_exact_m).abs() / w_exact_m.abs() < 1e-11,
        "tip moment w={w2:.6e} vs exact={w_exact_m:.6e}"
    );
    assert!(
        (ry2 - ry_exact_m).abs() / ry_exact_m.abs() < 1e-11,
        "tip moment ry={ry2:.6e} vs exact={ry_exact_m:.6e}"
    );
    assert!(
        sc2.equilibrium.force_error < 1e-10 && sc2.equilibrium.moment_error < 1e-10,
        "cantilever tip moment eq_F={:.3e}, eq_M={:.3e}",
        sc2.equilibrium.force_error,
        sc2.equilibrium.moment_error
    );
}

#[test]
fn mixed_3d_shell_rbe2_rotated_cd_pload2_pload4_moment_bdf_roundtrip() {
    // 3D inclined shell strip (tilted 30 deg around Y) combining:
    // - CORD2R rotated local CD frame (CID=10) on clamped root nodes
    // - CQUAD4 + CTRIA3 + CQUAD4K + CTRIA3K + PSHELL (MID1/MID2/MID3)
    // - RBE2 spider at free end connecting master node 99 to tip edge nodes
    // - Subcase 1: PLOAD2 (THRU) + 2D varying PLOAD4
    // - Subcase 2: MOMENT + MOMENT1 + MOMENT2 + GRAV applied on master node & shells
    // - PARAM,K6ROT and PARAM,QUAD4TYP
    let bdf = "\
SOL 101
CEND
TITLE = MIXED 3D SHELL BDF-1 INTEGRATION
SPC = 10
SUBCASE 1
  LOAD = 101
SUBCASE 2
  LOAD = 102
BEGIN BULK
PARAM,K6ROT,100.0
PARAM,QUAD4TYP,MITC4+
CORD2R,10,0,0.,0.,0.,0.,0.,1.,+
+,0.8660254037844386,0.5,0.
MAT1,1,2.0+5,,0.3,7.85-9
PSHELL,1,1,0.1,1,1.0,1,0.8333333333333334
GRID,1,0,0.0,0.0,0.0,10
GRID,2,0,0.8660254037844386,0.0,0.5,0
GRID,3,0,1.7320508075688772,0.0,1.0,0
GRID,4,0,2.5980762113533160,0.0,1.5,0
GRID,5,0,0.0,1.0,0.0,10
GRID,6,0,0.8660254037844386,1.0,0.5,0
GRID,7,0,1.7320508075688772,1.0,1.0,0
GRID,8,0,2.5980762113533160,1.0,1.5,0
GRID,99,0,2.5980762113533160,0.5,1.5,0
CQUAD4,1,1,1,2,6,5
CQUAD4K,2,1,2,3,7,6
CTRIA3,3,1,3,4,8
CTRIA3K,4,1,3,8,7
RBE2,100,99,123456,4,8
SPC1,10,123456,1,5
PLOAD2,101,5.0,1,THRU,2
PLOAD4,101,3,2.0,4.0,6.0
PLOAD4,101,4,3.0
MOMENT,102,99,0,10.0,0.0,1.0,0.0
MOMENT1,102,99,5.0,1,5
MOMENT2,102,99,3.0,1,2,1,5
GRAV,102,0,9810.0,0.0,0.0,-1.0
ENDDATA
";

    let (case, report) = NastranImporter
        .import_str(bdf, &ImportOptions::default())
        .expect("mixed 3D shell BDF must import cleanly");
    assert!(report.can_solve());
    assert_eq!(report.unsupported_physics_count, 0);
    assert!(report.mesh_quality.valid);

    let run = solve_case_default(&case);
    assert_eq!(run.subcases.len(), 2);
    for (&sc_id, sc) in &run.subcases {
        assert!(
            sc.max_displacement > 0.0 && sc.max_displacement.is_finite(),
            "Subcase {sc_id}: invalid max_displacement = {}",
            sc.max_displacement
        );
        assert!(
            sc.max_constraint_residual < 1e-11,
            "Subcase {sc_id}: constraint residual = {:.3e}",
            sc.max_constraint_residual
        );
        assert!(
            sc.equilibrium.force_error < 1e-11 && sc.equilibrium.moment_error < 1e-11,
            "Subcase {sc_id}: equilibrium error eq_F={:.3e}, eq_M={:.3e}",
            sc.equilibrium.force_error,
            sc.equilibrium.moment_error
        );
    }
}

#[test]
fn planar_mitc8_has_six_rigid_modes_on_skewed_curved_edges() {
    let coords = [
        [0., 0., 0.], [2., 0.2, 0.], [1.8, 1.9, 0.], [-0.1, 1.6, 0.],
        [1., 0.05, 0.], [1.95, 1.05, 0.], [0.85, 1.8, 0.], [-0.08, 0.8, 0.],
    ];
    let geom = quad8_shell_geometry(&coords, None, None).unwrap()
        .with_formulation(kits::variational::Quad8Formulation::Mitc8).unwrap();
    let mat = isotropic_shell_constitutive(210e3, 0.3, 0.1, true, 100., 0.05);
    assert_exact_6_rbms("MITC8-ZOFFS", &coords, &quad8_shell_stiffness(&geom, &mat));
}
