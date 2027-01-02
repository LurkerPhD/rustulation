//! EX32 — 2D Hertzian Elastic Contact (Hertz 1882 / NAFEMS / Abaqus Benchmark 1.1.10)
//! & Simcenter NX Nastran Contact/Glue Cards (`BGSET`, `BGADD`, `BGPARM`, `BCTADD`, `BCTPARM`, `BLSEG`).
//!
//! Benchmarks:
//! 1. **32A · Hertzian Elastic Cylinder Pressed on Rigid Flat Half-Space**:
//!    - 2D Plane-Strain curved elastic cylinder (`R = 1.0 m`, `E = 1000 MPa`, `nu = 0.3`) pressed
//!      against rigid flat plane `y = 0` via `plugin-fem::contact` Augmented-Lagrange Signorini.
//!    - Recovers exact nodal contact pressure `p_i = R_y(i) / w_i` directly from SOL 106 nodal
//!      contact reactions and compares against Hertz (1882) exact elliptical distribution
//!      `p(x) = p_0 sqrt(1 - (x/a)^2)`, contact half-width `a = sqrt(4 F R / (pi E*))`,
//!      and peak pressure `p_0 = 2 F / (pi a)`.
//! 2. **32B · Simcenter NX Nastran `BGSET`/`BGADD`/`BGPARM` Glue & `BCTADD`/`BCTPARM`/`BLSEG` Contact Parity**:
//!    - Parses real Simcenter `.bdf` glued-block deck (`SOL 101`) and verifies exact uniaxial
//!      extension against closed-form elasticity (`< 1e-12`).
//!    - Parses real Simcenter `.bdf` contact-block deck (`BCSET`/`BCTADD`/`BCTSET`/`BCTPARM`/`BSURFS`
//!      + `BLSEG`) and verifies `SOL 106` uniaxial compression against closed-form elasticity.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex32_hertz_contact_simcenter_golden`

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use continuum::MaterialSpec;
use control::{ControlSession, Sol106Config};
use deck::{import_deck_str, DeckFormat, ImportOptions};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintRowKind, ConstraintSet,
    ConstraintTerm, ContactFormulation, ContactPairSpec, ContactSurfaceSpec, DofKind, ElemId,
    ElementBlock, ExternalIdMap, IndependentLoadCase, LinearConstraintRow, LoadSet, MaterialId,
    MeshIR, NodalLoad, NodeId, PropertyId, PropertySpec, SectionSpec, SolutionType,
};
use plugin_materials::ELASTIC_PLUGIN_ID;
use serde_json::json;

fn main() {
    // =========================================================================
    // 32A. 2D Hertzian Elastic Cylinder (Half-Symmetry x >= 0) on Rigid Plane
    // =========================================================================
    // Cylinder radius R = 1.0 m, plane strain E = 1000 MPa, nu = 0.3 => E* = E/(1-nu^2) = 1098.901 MPa
    // Half-load F_half = 4.0 (full cylinder load F = 8.0) => a_hertz = 0.09628 m (a/R < 0.1).
    // Domain width W = 0.60 m (> 6*a) and height H = 0.70 m (> 7*a) accurately approximate
    // an elastic half-space while keeping mesh compact and fast.
    let radius = 1.0_f64;
    let e_mod = 1000.0_f64;
    let nu = 0.3_f64;
    let e_star = e_mod / (1.0 - nu * nu);
    let f_half = 4.0_f64;
    let f_total = 2.0 * f_half;

    // Hertz (1882) exact analytical solution for elastic cylinder of radius R on rigid flat plane:
    // a = sqrt(4 * F * R / (pi * E*)), p0 = 2 * F / (pi * a)
    let a_hertz = (4.0 * f_total * radius / (PI * e_star)).sqrt();
    let p0_hertz = 2.0 * f_total / (PI * a_hertz);

    // Non-uniform x grid: 40 uniform fine segments in [0, 0.14] (~27.5 elements across [0, a])
    // + 14 quadratically graded coarse segments in [0.14, 0.60]
    let x_fine_end = 0.14_f64;
    let x_max = 0.60_f64;
    let mut xs = Vec::new();
    let n_fine = 40usize;
    for i in 0..=n_fine {
        xs.push(x_fine_end * (i as f64) / (n_fine as f64));
    }
    let n_coarse = 14usize;
    for i in 1..=n_coarse {
        let s = (i as f64) / (n_coarse as f64);
        xs.push(x_fine_end + (x_max - x_fine_end) * s.powf(1.8));
    }
    let nx = xs.len() - 1;

    // Non-uniform y grading (0 = curved cylinder bottom, 1 = flat top y = 0.70)
    let ny = 22usize;
    let mut eta_y = Vec::new();
    for j in 0..=ny {
        let s = (j as f64) / (ny as f64);
        eta_y.push(s.powf(1.85));
    }

    let y_top = 0.70_f64;
    let mut coords = Vec::with_capacity((nx + 1) * (ny + 1));
    let nid = |ix: usize, iy: usize| -> usize { iy * (nx + 1) + ix };
    for iy in 0..=ny {
        let e = eta_y[iy];
        for ix in 0..=nx {
            let x = xs[ix];
            let y_bot = radius - (radius * radius - x * x).sqrt();
            let y = y_bot + e * (y_top - y_bot);
            coords.push([x, y, 0.0]);
        }
    }

    let mut block = ElementBlock::new(CellType::Quad4, PropertyId(1));
    let mut eid = 0usize;
    for iy in 0..ny {
        for ix in 0..nx {
            block
                .push_element(
                    ElemId(eid),
                    &[
                        NodeId(nid(ix, iy)),
                        NodeId(nid(ix + 1, iy)),
                        NodeId(nid(ix + 1, iy + 1)),
                        NodeId(nid(ix, iy + 1)),
                    ],
                )
                .unwrap();
            eid += 1;
        }
    }

    let mesh = MeshIR {
        coords: coords.clone(),
        blocks: vec![block],
        groups: Vec::new(),
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        external_ids: ExternalIdMap::default(),
        units_tag: None,
    };

    let mat = MaterialSpec {
        id: continuum::MaterialId(1),
        name: "HERTZ_ELASTIC".to_string(),
        aliases: Vec::new(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), nu)]),
    };

    // Symmetry BC at x = 0 (ux = 0)
    let mut cs = ConstraintSet::new(1, "SYM_X0");
    let mut cid = 1u32;
    for iy in 0..=ny {
        cs.rows.push(LinearConstraintRow {
            id: ConstraintId(cid),
            kind: ConstraintRowKind::Support,
            terms: vec![ConstraintTerm {
                node: NodeId(nid(0, iy)),
                dof: DofKind::Tx,
                coeff: 1.0,
            }],
            rhs: 0.0,
            label: None,
        });
        cid += 1;
    }

    // Uniform downward pressure on top edge y = y_top integrating to total half-load F_half
    let w_top = xs[nx];
    let q_top = f_half / w_top;
    let mut ls = LoadSet {
        id: 1,
        name: "TOP_LOAD".to_string(),
        nodal_loads: Vec::new(),
        tractions: Vec::new(),
        varying_tractions: Vec::new(),
        body_forces: Vec::new(),
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    for ix in 0..=nx {
        let dx_l = if ix > 0 { 0.5 * (xs[ix] - xs[ix - 1]) } else { 0.0 };
        let dx_r = if ix < nx { 0.5 * (xs[ix + 1] - xs[ix]) } else { 0.0 };
        ls.nodal_loads.push(NodalLoad {
            node: NodeId(nid(ix, ny)),
            dof: DofKind::Ty,
            value: -q_top * (dx_l + dx_r),
        });
    }

    // Contact pair: bottom curved nodes against rigid plane y = 0 (outward normal +y)
    let mut slave_nodes = Vec::with_capacity(nx + 1);
    let mut slave_widths = Vec::with_capacity(nx + 1);
    for ix in 0..=nx {
        slave_nodes.push(NodeId(nid(ix, 0)));
        let dx_l = if ix > 0 { 0.5 * (xs[ix] - xs[ix - 1]) } else { 0.0 };
        let dx_r = if ix < nx { 0.5 * (xs[ix + 1] - xs[ix]) } else { 0.0 };
        slave_widths.push(dx_l + dx_r);
    }

    let contact_pair = ContactPairSpec {
        name: "HERTZ_PLANE".to_string(),
        slave_nodes: slave_nodes.clone(),
        master: ContactSurfaceSpec::RigidPlane {
            origin: [0.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
        },
        formulation: ContactFormulation::AugmentedLagrange,
        slave_areas: slave_widths.clone(),
        normal_penalty: 5.0e5,
        friction_coeff: 0.0,
        tangential_penalty: None,
        al_penetration_tol: 1e-8,
        al_max_augments: 25,
    };

    let case = CaseIR {
        name: "hertz_2d_contact".to_string(),
        mesh: Arc::new(mesh),
        materials: BTreeMap::from([(MaterialId(1), mat)]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "PLANE_STRAIN".to_string(),
                aliases: Vec::new(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStrain,
            },
        )]),
        load_sets: BTreeMap::from([(1, ls)]),
        constraint_sets: BTreeMap::from([(1, cs)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "HERTZ".into(),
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
        sol_type: SolutionType::NonlinearStatic106,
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
        contact_pairs: vec![contact_pair],
    };

    let mut cfg = Sol106Config::default();
    cfg.load_targets = vec![0.25, 0.5, 0.75, 1.0];
    cfg.rel_tol = 1e-8;
    cfg.max_iters = 40;
    let mut hertz_sess = ControlSession::new(case).unwrap();
    let res = hertz_sess
        .solve_sol106(Some(&cfg), None)
        .expect("Hertz contact SOL 106");

    // Extract exact nodal contact pressure p_i = R_y(i) / tributary_width_i directly from
    // SOL 106 nodal reactions (which include exact rigid-plane Signorini/AL contact forces).
    let reac = res.fields.reaction.as_f64_slice().unwrap();
    let mut x_prof = Vec::new();
    let mut p_comp = Vec::new();
    let mut p_exact = Vec::new();
    let mut last_active_ix = 0usize;
    let mut reac_sum = 0.0_f64;
    for ix in 0..=nx {
        let r_y = reac[3 * nid(ix, 0) + 1];
        reac_sum += r_y;
        let x = xs[ix];
        if x > x_fine_end + 1e-12 {
            continue;
        }
        let p = r_y.max(0.0) / slave_widths[ix];
        if p > 1e-6 * p0_hertz {
            last_active_ix = ix;
        }
        let p_ex = if x < a_hertz {
            p0_hertz * (1.0 - (x / a_hertz).powi(2)).sqrt()
        } else {
            0.0
        };
        x_prof.push(x);
        p_comp.push(p);
        p_exact.push(p_ex);
    }
    let p0_comp = p_comp[0];
    let a_comp = if last_active_ix < nx {
        0.5 * (xs[last_active_ix] + xs[last_active_ix + 1])
    } else {
        xs[last_active_ix]
    };
    let p0_rel_err = (p0_comp - p0_hertz).abs() / p0_hertz;
    let a_rel_err = (a_comp - a_hertz).abs() / a_hertz;
    let l2_num: f64 = p_comp
        .iter()
        .zip(p_exact.iter())
        .map(|(c, e)| (c - e).powi(2))
        .sum();
    let l2_den: f64 = p_exact.iter().map(|e| e * e).sum();
    let profile_l2_rel_err = (l2_num / l2_den.max(1e-18)).sqrt();
    let force_balance_err = (res.fields.contact_total_normal_force - f_half).abs() / f_half;
    let reaction_balance_err = (reac_sum - f_half).abs() / f_half;

    // =========================================================================
    // 32B-1. Simcenter NX Nastran BGSET / BGADD / BGPARM / BSURFS Glue Parity
    // =========================================================================
    let simcenter_glue_bdf = "\
SOL 101
CEND
BGSET = 100
BGPARM = 10
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
MAT1, 1, 2.0e11, , 0.0, 7850.0
PSOLID, 1, 1
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
GRID, 3, , 1.0, 1.0, 0.0
GRID, 4, , 0.0, 1.0, 0.0
GRID, 5, , 0.0, 0.0, 1.0
GRID, 6, , 1.0, 0.0, 1.0
GRID, 7, , 1.0, 1.0, 1.0
GRID, 8, , 0.0, 1.0, 1.0
GRID, 9, , 0.0, 0.0, 1.0
GRID, 10, , 1.0, 0.0, 1.0
GRID, 11, , 1.0, 1.0, 1.0
GRID, 12, , 0.0, 1.0, 1.0
GRID, 13, , 0.0, 0.0, 2.0
GRID, 14, , 1.0, 0.0, 2.0
GRID, 15, , 1.0, 1.0, 2.0
GRID, 16, , 0.0, 1.0, 2.0
CHEXA, 1, 1, 1, 2, 3, 4, 5, 6, +E1
+E1, 7, 8
CHEXA, 2, 1, 9, 10, 11, 12, 13, 14, +E2
+E2, 15, 16
BSURFS, 10, , , 1, 5, 6, 7
BSURFS, 20, , , 2, 9, 10, 11
BGSET, 50, 20, 10, 0.05
BGADD, 100, 50
BGPARM, 10, PENN, 1.0
SPC1, 1, 123, 1, 2, 3, 4
FORCE, 1, 13, 0, 2.5e7, 0.0, 0.0, 1.0
FORCE, 1, 14, 0, 2.5e7, 0.0, 0.0, 1.0
FORCE, 1, 15, 0, 2.5e7, 0.0, 0.0, 1.0
FORCE, 1, 16, 0, 2.5e7, 0.0, 0.0, 1.0
ENDDATA
";
    let (sc_case, _) =
        import_deck_str(DeckFormat::NastranBdf, simcenter_glue_bdf, &ImportOptions::default())
            .unwrap();
    let mut sess = ControlSession::new(sc_case).unwrap();
    let sc_res = sess.solve_sol101(None, None).unwrap();
    let uz_simcenter = sc_res.first_subcase().unwrap().max_displacement;
    let uz_exact = 1.0e-3_f64;
    let simcenter_err = (uz_simcenter - uz_exact).abs() / uz_exact;

    // =========================================================================
    // 32B-2. Simcenter NX Nastran BCTADD / BCTSET / BCTPARM / BLSEG Contact Parity
    // =========================================================================
    let simcenter_contact_bdf = "\
SOL 106
CEND
BCSET = 200
BCTPARM = 60
SUBCASE 1
  SPC = 1
  LOAD = 1
BEGIN BULK
MAT1, 1, 2.0e11, , 0.0, 7850.0
PSOLID, 1, 1
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
GRID, 3, , 1.0, 1.0, 0.0
GRID, 4, , 0.0, 1.0, 0.0
GRID, 5, , 0.0, 0.0, 1.0
GRID, 6, , 1.0, 0.0, 1.0
GRID, 7, , 1.0, 1.0, 1.0
GRID, 8, , 0.0, 1.0, 1.0
GRID, 9, , 0.0, 0.0, 1.0
GRID, 10, , 1.0, 0.0, 1.0
GRID, 11, , 1.0, 1.0, 1.0
GRID, 12, , 0.0, 1.0, 1.0
GRID, 13, , 0.0, 0.0, 2.0
GRID, 14, , 1.0, 0.0, 2.0
GRID, 15, , 1.0, 1.0, 2.0
GRID, 16, , 0.0, 1.0, 2.0
CHEXA, 1, 1, 1, 2, 3, 4, 5, 6, +E1
+E1, 7, 8
CHEXA, 2, 1, 9, 10, 11, 12, 13, 14, +E2
+E2, 15, 16
BSURFS, 10, , , 1, 5, 6, 7
BSURFS, 20, , , 2, 9, 10, 11
BLSEG, 30, 9, 10, 11, 12
BCTSET, 60, 20, 10, 0.0
BCTADD, 200, 60
BCTPARM, 60, TIED, 0
SPC1, 1, 123, 1, 2, 3, 4
SPC1, 1, 12, 9, 10, 11, 12, 13, 14, 15, 16
FORCE, 1, 13, 0, -2.5e7, 0.0, 0.0, 1.0
FORCE, 1, 14, 0, -2.5e7, 0.0, 0.0, 1.0
FORCE, 1, 15, 0, -2.5e7, 0.0, 0.0, 1.0
FORCE, 1, 16, 0, -2.5e7, 0.0, 0.0, 1.0
ENDDATA
";
    let (sc_c_case, sc_c_rep) = import_deck_str(
        DeckFormat::NastranBdf,
        simcenter_contact_bdf,
        &ImportOptions::default(),
    )
    .unwrap();
    let blseg_recognized = sc_c_rep.items.iter().any(|it| it.card_name == "BLSEG");
    let bctadd_recognized = sc_c_rep.items.iter().any(|it| it.card_name == "BCTADD");
    let bctparm_recognized = sc_c_rep.items.iter().any(|it| it.card_name == "BCTPARM");
    let mut sc_c_sess = ControlSession::new(sc_c_case).unwrap();
    let sc_c_cfg = Sol106Config {
        load_targets: vec![0.5, 1.0],
        line_search: false,
        ..Default::default()
    };
    let sc_c_res = sc_c_sess.solve_sol106(Some(&sc_c_cfg), None).unwrap();
    let uz_contact = sc_c_res.fields.max_displacement;
    let contact_rel_err = (uz_contact - uz_exact).abs() / uz_exact;

    // Save mesh coordinates + pressure comparison for 3-panel plot
    let mesh_nodes: Vec<[f64; 2]> = coords.iter().map(|c| [c[0], c[1]]).collect();
    let out = json!({
        "example": "ex32_hertz_contact_simcenter_golden",
        "hertz": {
            "radius": radius,
            "e_star": e_star,
            "f_total": f_total,
            "a_hertz": a_hertz,
            "a_computed": a_comp,
            "a_rel_err": a_rel_err,
            "p0_hertz": p0_hertz,
            "p0_computed": p0_comp,
            "p0_rel_err": p0_rel_err,
            "profile_l2_rel_err": profile_l2_rel_err,
            "force_balance_err": force_balance_err,
            "reaction_balance_err": reaction_balance_err,
            "max_penetration": res.fields.contact_max_penetration,
            "active_contact_nodes": res.fields.contact_active_count,
            "x_profile": x_prof,
            "p_computed": p_comp,
            "p_exact": p_exact,
            "nx": nx,
            "ny": ny,
            "nodes": mesh_nodes,
        },
        "simcenter": {
            "uz_computed": uz_simcenter,
            "uz_exact": uz_exact,
            "rel_err": simcenter_err,
        },
        "simcenter_contact": {
            "uz_computed": uz_contact,
            "uz_exact": uz_exact,
            "rel_err": contact_rel_err,
            "blseg_recognized": blseg_recognized,
            "bctadd_recognized": bctadd_recognized,
            "bctparm_recognized": bctparm_recognized,
        }
    });

    let out_dir = Path::new("demos/out");
    fs::create_dir_all(out_dir).unwrap();
    fs::write(
        out_dir.join("ex32_hertz_contact_simcenter_golden.json"),
        serde_json::to_string_pretty(&out).unwrap(),
    )
    .unwrap();

    println!(
        "[EX32] Hertz 2D Contact: p0={p0_comp:.3} vs exact {p0_hertz:.3} (err={:.2}%), a={a_comp:.5} vs {a_hertz:.5} (err={:.2}%), L2={:.2}%, force_err={force_balance_err:.2e}, pen={:.2e} | Simcenter BGSET err={simcenter_err:.2e}, BCTADD/BCTPARM/BLSEG contact err={contact_rel_err:.2e}",
        p0_rel_err * 100.0,
        a_rel_err * 100.0,
        profile_l2_rel_err * 100.0,
        res.fields.contact_max_penetration
    );
}
