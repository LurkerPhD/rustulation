//! Example 19: 3D FEM Solid Transient Dynamics (`SOL 109` vs `SOL 112`), 3D Normal Modes
//! (`SOL 103`) & 3D Transient Heat Conduction (`SOL 159` Crank-Nicolson).
//!
//! Demonstrates full 3D solid `Hex8` multi-physics dynamic & thermal transient analysis:
//! 1. **Part A (`SOL 109` Direct Newmark vs `SOL 112` Modal Transient)**:
//!    - 3D `Hex8` cantilever beam (`12x2x2` elements, `117` nodes, `324` free DOFs) subjected to a
//!      step vertical tip load (`TLOAD1`), marched with average-acceleration Newmark-beta across
//!      `120` substeps saving `40` transient time frames (`41` frames including `t = 0`).
//!    - Cross-verified against `SOL 112` modal transient (`24` modes) and the Euler-Bernoulli
//!      fundamental bending period `T_1 = 2*pi*L^2 / (1.8751^2) * sqrt(rho*A / (E*I))`.
//! 2. **Part B (`SOL 103` 3D Normal Modes)**:
//!    - First 4 full 3D mode shapes `(ux, uy, uz)` and natural frequencies on the same `12x2x2`
//!      `Hex8` cantilever, compared with analytical Euler-Bernoulli bending modes.
//! 3. **Part C (`SOL 159` 3D Transient Heat Conduction)**:
//!    - 3D `Hex8` unit cube (`6x6x6` elements, `343` nodes) cooling from initial eigenmode
//!      `T(x,y,z,0) = 100 * sin(pi*x)*sin(pi*y)*sin(pi*z)` with `T = 0` on all 6 faces via
//!      Crank-Nicolson (`25` frames including `t = 0`), verified against the exact 3D
//!      separation-of-variables solution (`< 1%` error).
//!
//! Run:
//!   `cargo run --release --locked -p benchmarks --example ex19_fem_3d_solid_transient_modal`
//!   `cargo run --release --locked -p benchmarks --example ex19_fem_3d_solid_transient_modal -- --json /tmp/ex19.json`

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use control::{ControlSession, Sol103Config, Sol109Config, Sol112Config};
use deck::{import_deck_str, DeckFormat, ImportOptions};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, DofKind, MaterialId, MaterialSpec, MeshIR, NodeId,
    PropertyId, PropertySpec, SectionSpec, ThermalBoundarySet, ThermalDirichletBc,
    ThermalMaterialSpec,
};
use plugin_fem::{solve_transient_thermal, ThermalTimeIntegrator, TransientThermalConfig};
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};
use serde_json::json;

fn parse_json_arg() -> Option<String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--json" {
            return args.next();
        }
        if let Some(rest) = arg.strip_prefix("--json=") {
            return Some(rest.to_string());
        }
    }
    None
}

fn write_json(path: &str, value: &serde_json::Value) {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).expect("create json output parent dir");
        }
    }
    fs::write(path, serde_json::to_string_pretty(value).unwrap()).expect("write JSON output");
}

struct ExteriorSurface {
    quads: Vec<[usize; 4]>,
    tris: Vec<[usize; 3]>,
    edges: Vec<[usize; 2]>,
}

/// Extracts outward-oriented exterior boundary quads, triangles, and deduplicated edges
/// from a 3D `Hex8` `MeshIR`.
fn extract_hex8_exterior_surface(mesh: &MeshIR) -> ExteriorSurface {
    // Canonical VTK Hex8 faces with outward counter-clockwise winding when viewed from outside:
    // bottom (z-), top (z+), front (y-), right (x+), back (y+), left (x-)
    const HEX8_FACES: [[usize; 4]; 6] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];

    let mut face_counts: BTreeMap<[usize; 4], (usize, [usize; 4])> = BTreeMap::new();
    for block in &mesh.blocks {
        if block.cell_type != CellType::Hex8 {
            continue;
        }
        for e in 0..block.num_elems() {
            let conn = &block.connectivity[e * 8..(e + 1) * 8];
            for local_f in HEX8_FACES {
                let quad = [
                    conn[local_f[0]].0,
                    conn[local_f[1]].0,
                    conn[local_f[2]].0,
                    conn[local_f[3]].0,
                ];
                let mut key = quad;
                key.sort_unstable();
                face_counts
                    .entry(key)
                    .and_modify(|(cnt, _)| *cnt += 1)
                    .or_insert((1, quad));
            }
        }
    }

    let mut quads = Vec::new();
    let mut tris = Vec::new();
    let mut edge_set: BTreeSet<[usize; 2]> = BTreeSet::new();
    for (cnt, q) in face_counts.into_values() {
        if cnt == 1 {
            quads.push(q);
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
            for &(a, b) in &[(q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])] {
                edge_set.insert(if a < b { [a, b] } else { [b, a] });
            }
        }
    }

    ExteriorSurface {
        quads,
        tris,
        edges: edge_set.into_iter().collect(),
    }
}

/// Builds a NASTRAN BDF for a 3D `Hex8` cantilever beam (`nx x ny x nz`) clamped at `x = 0`
/// with a uniform step tip load in `-Z` distributed over the tip face (`x = L`).
#[allow(clippy::too_many_arguments)]
fn build_hex8_cantilever_bdf(
    sol: u32,
    lx: f64,
    ly: f64,
    lz: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    e_mod: f64,
    nu: f64,
    rho: f64,
    tip_load_z: f64,
    n_substeps: usize,
    dt: f64,
    output_skip: usize,
    num_modes: usize,
) -> String {
    let mut bdf = String::with_capacity(16_384);
    writeln!(bdf, "SOL {sol}").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "  SPC = 1").unwrap();
    if sol == 103 || sol == 112 {
        writeln!(bdf, "  METHOD = 1").unwrap();
    }
    if sol == 109 || sol == 112 {
        writeln!(bdf, "  DLOAD = 20").unwrap();
        writeln!(bdf, "  TSTEP = 10").unwrap();
    }
    writeln!(bdf, "BEGIN BULK").unwrap();
    writeln!(bdf, "PARAM,COUPMASS,1").unwrap();
    if sol == 103 || sol == 112 {
        writeln!(bdf, "EIGRL, 1, , , {num_modes}").unwrap();
    }
    writeln!(bdf, "MAT1, 1, {e_mod:.6e}, , {nu:.6}, {rho:.6}").unwrap();
    writeln!(bdf, "PSOLID, 1, 1").unwrap();

    let gid = |ix: usize, iy: usize, iz: usize| -> usize {
        (iz * (ny + 1) + iy) * (nx + 1) + ix + 1
    };

    for iz in 0..=nz {
        let z = lz * (iz as f64) / (nz as f64);
        for iy in 0..=ny {
            let y = ly * (iy as f64) / (ny as f64);
            for ix in 0..=nx {
                let x = lx * (ix as f64) / (nx as f64);
                writeln!(
                    bdf,
                    "GRID, {}, , {x:.10e}, {y:.10e}, {z:.10e}",
                    gid(ix, iy, iz)
                )
                .unwrap();
            }
        }
    }

    let mut eid = 1usize;
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let n1 = gid(ix, iy, iz);
                let n2 = gid(ix + 1, iy, iz);
                let n3 = gid(ix + 1, iy + 1, iz);
                let n4 = gid(ix, iy + 1, iz);
                let n5 = gid(ix, iy, iz + 1);
                let n6 = gid(ix + 1, iy, iz + 1);
                let n7 = gid(ix + 1, iy + 1, iz + 1);
                let n8 = gid(ix, iy + 1, iz + 1);
                writeln!(
                    bdf,
                    "CHEXA, {eid}, 1, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, +H{eid}"
                )
                .unwrap();
                writeln!(bdf, "+H{eid}, {n7}, {n8}").unwrap();
                eid += 1;
            }
        }
    }

    // Clamp root face (x = 0)
    for iz in 0..=nz {
        for iy in 0..=ny {
            writeln!(bdf, "SPC1, 1, 123, {}", gid(0, iy, iz)).unwrap();
        }
    }

    if sol == 109 || sol == 112 {
        // Distribute total tip load uniformly across the tip face nodes (x = L)
        let n_tip = (ny + 1) * (nz + 1);
        let f_per_node = tip_load_z / (n_tip as f64);
        for iz in 0..=nz {
            for iy in 0..=ny {
                writeln!(bdf, "DAREA, 30, {}, 3, {f_per_node:.10e}", gid(nx, iy, iz)).unwrap();
            }
        }
        writeln!(bdf, "TABLED1, 40").unwrap();
        writeln!(bdf, ", 0.0, 1.0, 10.0, 1.0, ENDT").unwrap();
        writeln!(bdf, "TLOAD1, 20, 30, , LOAD, 40").unwrap();
        writeln!(bdf, "TSTEP, 10, {n_substeps}, {dt:.12e}, {output_skip}").unwrap();
    }

    writeln!(bdf, "ENDDATA").unwrap();
    bdf
}

/// Estimates fundamental oscillation period from a step-response tip deflection history
/// by detecting successive positive-slope crossings of the mean value.
fn estimate_period_from_history(times: &[f64], values: &[f64]) -> f64 {
    let v_min = values.iter().copied().fold(f64::INFINITY, f64::min);
    let v_max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mid = 0.5 * (v_min + v_max);
    let mut crossings = Vec::new();
    for k in 1..values.len() {
        let a = values[k - 1] - mid;
        let b = values[k] - mid;
        if a <= 0.0 && b > 0.0 {
            let frac = -a / (b - a);
            crossings.push(times[k - 1] + frac * (times[k] - times[k - 1]));
        }
    }
    if crossings.len() >= 2 {
        return crossings[1] - crossings[0];
    }
    // Fallback: twice the time of first extremum from t=0
    let mut peak_idx = 0usize;
    let mut peak_abs = 0.0_f64;
    for (i, &v) in values.iter().enumerate() {
        if v.abs() > peak_abs {
            peak_abs = v.abs();
            peak_idx = i;
        }
    }
    2.0 * times[peak_idx]
}

fn classify_cantilever_mode(
    disps: &[[f64; 3]],
    coords: &[[f64; 3]],
    ly: f64,
    lz: f64,
) -> &'static str {
    let mut max_x = 0.0_f64;
    let mut max_y = 0.0_f64;
    let mut max_z = 0.0_f64;
    for d in disps {
        max_x = max_x.max(d[0].abs());
        max_y = max_y.max(d[1].abs());
        max_z = max_z.max(d[2].abs());
    }
    // Check if torsion dominates: opposite uz across y edges at tip
    let mut torsion_indicator = 0.0_f64;
    let mut bending_indicator = 0.0_f64;
    for (d, c) in disps.iter().zip(coords.iter()) {
        let dy = c[1] - 0.5 * ly;
        let dz = c[2] - 0.5 * lz;
        torsion_indicator += (dy * d[2] - dz * d[1]).abs();
        bending_indicator += d[1].abs() * (0.5 * ly) + d[2].abs() * (0.5 * lz);
    }
    if max_x > max_y && max_x > max_z {
        "X-axial"
    } else if torsion_indicator > 0.65 * bending_indicator.max(1e-15) {
        "X-torsion"
    } else if max_z >= max_y {
        "Z-bending"
    } else {
        "Y-bending"
    }
}

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    // ========================================================================
    // Shared 3D Hex8 Cantilever Geometry (12x2x2 = 48 Hex8, 117 nodes, 324 free DOFs)
    // ========================================================================
    let lx = 4.0_f64;
    let ly = 0.40_f64;
    let lz = 0.25_f64;
    let (nx, ny, nz) = (12usize, 2usize, 2usize);
    let e_mod = 210.0e9_f64;
    let nu = 0.3_f64;
    let rho = 7850.0_f64;
    let tip_load_z = -5000.0_f64; // -5 kN step load at x = L

    // Euler-Bernoulli analytical reference frequencies & fundamental period
    let area = ly * lz;
    let iy_z_bend = ly * lz.powi(3) / 12.0; // bending in Z (weaker axis)
    let iz_y_bend = lz * ly.powi(3) / 12.0; // bending in Y (stronger axis)
    let beta1_l = 1.875_104_068_711_961_f64;
    let beta2_l = 4.694_091_132_974_174_f64;
    let f1_z_eb = (beta1_l * beta1_l / (2.0 * PI * lx * lx)) * (e_mod * iy_z_bend / (rho * area)).sqrt();
    let f1_y_eb = (beta1_l * beta1_l / (2.0 * PI * lx * lx)) * (e_mod * iz_y_bend / (rho * area)).sqrt();
    let f2_z_eb = (beta2_l * beta2_l / (2.0 * PI * lx * lx)) * (e_mod * iy_z_bend / (rho * area)).sqrt();
    let t1_eb = 1.0 / f1_z_eb;
    let u_static_eb = tip_load_z * lx.powi(3) / (3.0 * e_mod * iy_z_bend);

    // 120 Newmark substeps covering ~2 fundamental periods, saving every 3rd step -> 41 frames (t_0 + 40 steps)
    let n_substeps = 120usize;
    let output_skip = 3usize;
    let dt = (2.0 * t1_eb) / (n_substeps as f64);
    let n_modes_112 = 24usize;

    // ========================================================================
    // Part B first (SOL 103 Normal Modes on the 12x2x2 Hex8 Cantilever)
    // ========================================================================
    let bdf_103 = build_hex8_cantilever_bdf(
        103, lx, ly, lz, nx, ny, nz, e_mod, nu, rho, tip_load_z, n_substeps, dt, output_skip, 6,
    );
    let (case_103, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_103, &ImportOptions::default()).unwrap();
    let beam_mesh = Arc::clone(&case_103.mesh);
    let beam_surface = extract_hex8_exterior_surface(&beam_mesh);

    let mut sess_103 = ControlSession::new(case_103).unwrap();
    let res_103 = sess_103
        .solve_sol103(
            None,
            Some(&Sol103Config {
                num_modes: Some(6),
                tol: 1e-9,
                coupled_mass: Some(true),
                ..Sol103Config::default()
            }),
            None,
        )
        .unwrap();
    let sc_103 = res_103.first_subcase().unwrap();
    assert!(sc_103.modes.len() >= 4, "SOL 103 must extract at least 4 modes");
    let f1_sol103 = sc_103.modes[0].frequency_hz;
    let t1_sol103 = 1.0 / f1_sol103;
    let f1_vs_eb_pct = ((f1_sol103 - f1_z_eb).abs() / f1_z_eb) * 100.0;
    assert!(
        f1_vs_eb_pct < 6.0,
        "3D Hex8 fundamental frequency {f1_sol103:.3} Hz deviated too far from EB {f1_z_eb:.3} Hz ({f1_vs_eb_pct:.2}%)"
    );

    let n_beam_nodes = beam_mesh.num_nodes();
    let mut modes_json = Vec::with_capacity(4);
    for m in sc_103.modes.iter().take(4) {
        let mut raw_disp = Vec::with_capacity(n_beam_nodes);
        let mut max_mag = 0.0_f64;
        for nid in 0..n_beam_nodes {
            let n = NodeId(nid);
            let ux = m.phi_full[sc_103.dof_layout.node_dof(n, DofKind::Tx).unwrap()];
            let uy = m.phi_full[sc_103.dof_layout.node_dof(n, DofKind::Ty).unwrap()];
            let uz = m.phi_full[sc_103.dof_layout.node_dof(n, DofKind::Tz).unwrap()];
            max_mag = max_mag.max((ux * ux + uy * uy + uz * uz).sqrt());
            raw_disp.push([ux, uy, uz]);
        }
        let scale = 1.0 / max_mag.max(1e-15);
        for d in &mut raw_disp {
            d[0] *= scale;
            d[1] *= scale;
            d[2] *= scale;
        }
        let mode_type = classify_cantilever_mode(&raw_disp, &beam_mesh.coords, ly, lz);
        modes_json.push(json!({
            "mode_number": m.mode_number,
            "frequency_hz": m.frequency_hz,
            "eigenvalue": m.eigenvalue,
            "residual": m.residual,
            "backward_error": m.backward_error,
            "mode_type": mode_type,
            "displacements": raw_disp
        }));
    }

    // ========================================================================
    // Part A: 3D Transient Dynamics — SOL 109 (Direct Newmark) vs SOL 112 (Modal)
    // ========================================================================
    let bdf_109 = build_hex8_cantilever_bdf(
        109, lx, ly, lz, nx, ny, nz, e_mod, nu, rho, tip_load_z, n_substeps, dt, output_skip, 6,
    );
    let bdf_112 = build_hex8_cantilever_bdf(
        112,
        lx,
        ly,
        lz,
        nx,
        ny,
        nz,
        e_mod,
        nu,
        rho,
        tip_load_z,
        n_substeps,
        dt,
        output_skip,
        n_modes_112,
    );
    let (case_109, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_109, &ImportOptions::default()).unwrap();
    let (case_112, _) =
        import_deck_str(DeckFormat::NastranBdf, &bdf_112, &ImportOptions::default()).unwrap();

    let mut sess_109 = ControlSession::new(case_109).unwrap();
    let res_109 = sess_109
        .solve_sol109(
            None,
            Some(&Sol109Config {
                coupled_mass: Some(true),
                ..Sol109Config::default()
            }),
            None,
        )
        .unwrap();
    let sc_109 = res_109.first_subcase().unwrap();

    let mut sess_112 = ControlSession::new(case_112).unwrap();
    let res_112 = sess_112
        .solve_sol112(
            None,
            Some(&Sol112Config {
                num_modes: Some(n_modes_112),
                eigen_tol: 1e-9,
                coupled_mass: Some(true),
                ..Sol112Config::default()
            }),
            None,
        )
        .unwrap();
    let sc_112 = res_112.first_subcase().unwrap();

    assert_eq!(sc_109.steps.len(), sc_112.steps.len());
    assert!(sc_109.steps.len() >= 40, "Expected at least 40 transient frames");

    // Tip center node: ix = nx, iy = ny/2, iz = nz/2
    let tip_center_ext = ((nz / 2) * (ny + 1) + (ny / 2)) * (nx + 1) + nx + 1;
    let tip_node_109 = sc_109
        .external_ids
        .internal_node_id(tip_center_ext as i64)
        .unwrap();
    let tip_node_112 = sc_112
        .external_ids
        .internal_node_id(tip_center_ext as i64)
        .unwrap();

    let n_frames_tr = sc_109.steps.len();
    let mut tr_times = Vec::with_capacity(n_frames_tr);
    let mut tip_uz_109 = Vec::with_capacity(n_frames_tr);
    let mut tip_uz_112 = Vec::with_capacity(n_frames_tr);
    let mut tr_ke = Vec::with_capacity(n_frames_tr);
    let mut tr_pe = Vec::with_capacity(n_frames_tr);
    let mut tr_frames_3d: Vec<Vec<[f64; 3]>> = Vec::with_capacity(n_frames_tr);

    let mut max_109_112_diff = 0.0_f64;
    let mut peak_abs_uz_109 = 0.0_f64;
    for (p9, p12) in sc_109.steps.iter().zip(sc_112.steps.iter()) {
        let uz9 = p9
            .dof_displacement(&sc_109.dof_layout, tip_node_109, DofKind::Tz)
            .unwrap();
        let uz12 = p12
            .dof_displacement(&sc_112.dof_layout, tip_node_112, DofKind::Tz)
            .unwrap();
        peak_abs_uz_109 = peak_abs_uz_109.max(uz9.abs());
        max_109_112_diff = max_109_112_diff.max((uz9 - uz12).abs());

        tr_times.push(p9.time);
        tip_uz_109.push(uz9);
        tip_uz_112.push(uz12);
        tr_ke.push(p9.kinetic_energy);
        tr_pe.push(p9.potential_energy);

        let mut frame = Vec::with_capacity(n_beam_nodes);
        for nid in 0..n_beam_nodes {
            let n = NodeId(nid);
            let ux = p9.dof_displacement(&sc_109.dof_layout, n, DofKind::Tx).unwrap();
            let uy = p9.dof_displacement(&sc_109.dof_layout, n, DofKind::Ty).unwrap();
            let uz = p9.dof_displacement(&sc_109.dof_layout, n, DofKind::Tz).unwrap();
            frame.push([ux, uy, uz]);
        }
        tr_frames_3d.push(frame);
    }

    let sol109_vs_112_rel_pct = (max_109_112_diff / peak_abs_uz_109.max(1e-15)) * 100.0;
    let t1_empirical = estimate_period_from_history(&tr_times, &tip_uz_109);
    let t1_vs_sol103_pct = ((t1_empirical - t1_sol103).abs() / t1_sol103) * 100.0;
    let t1_vs_eb_pct = ((t1_empirical - t1_eb).abs() / t1_eb) * 100.0;
    assert!(
        sol109_vs_112_rel_pct < 1.0,
        "SOL 109 vs SOL 112 tip deflection rel diff {sol109_vs_112_rel_pct:.3}% >= 1%"
    );
    assert!(
        t1_vs_sol103_pct < 2.0,
        "Transient period {t1_empirical:.5}s vs SOL 103 period {t1_sol103:.5}s diff {t1_vs_sol103_pct:.2}%"
    );

    // Analytical 1-mode reference step response curve for comparison
    let omega1_eb = 2.0 * PI * f1_z_eb;
    let tip_uz_eb_1mode: Vec<f64> = tr_times
        .iter()
        .map(|&t| u_static_eb * (1.0 - (omega1_eb * t).cos()))
        .collect();

    // ========================================================================
    // Part C: SOL 159 3D Transient Heat Conduction on 6x6x6 Hex8 Solid Block
    // ========================================================================
    let n_th = 6usize;
    let cube_mesh = Arc::new(
        fem_ir::builtin::generate_hex8_grid(1.0, 1.0, 1.0, n_th, n_th, n_th, PropertyId(1))
            .unwrap(),
    );
    let cube_surface = extract_hex8_exterior_surface(&cube_mesh);
    let n_cube_nodes = cube_mesh.num_nodes();

    let alpha_th = 0.04_f64; // thermal diffusivity k / (rho * cp)
    let t0_peak = 100.0_f64;
    let mut th_case = CaseIR {
        name: "hex8_3d_transient_cooling".to_string(),
        mesh: Arc::clone(&cube_mesh),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "thermal_cube_mat".to_string(),
                model_plugin_id: "mat.elastic".to_string(),
                params: BTreeMap::from([("E".to_string(), 1.0), ("nu".to_string(), 0.0)]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "solid_cube".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::new(),
        analysis: AnalysisSequence::IndependentCases(vec![]),
        metadata: BTreeMap::new(),
        auto_spc: None,
        auto_spc_eps: None,
        springs: vec![],
        bushings: vec![],
        point_masses: vec![],
        scalar_masses: vec![],
        scalar_points: vec![],
        wtmass: 1.0,
        thermal_load_sets: BTreeMap::new(),
        sol_type: fem_ir::SolutionType::Static101,
        eigen_methods: BTreeMap::new(),
        coupled_mass: false,
        frequency_tables: BTreeMap::new(),
        table_d1s: BTreeMap::new(),
        darea_loads: vec![],
        rload1s: vec![],
        rload2s: vec![],
        dload_combos: BTreeMap::new(),
        lseqs: vec![],
        tabdmp1s: BTreeMap::new(),
        param_g: 0.0,
        param_w3: 0.0,
        param_w4: 0.0,
        tsteps: BTreeMap::new(),
        tload1s: vec![],
        tload2s: vec![],
        nlparms: BTreeMap::new(),
        nlgeom: false,
        contact_pairs: vec![],
    };
    th_case.set_thermal_material(&ThermalMaterialSpec {
        id: MaterialId(1),
        conductivity: 1.0,
        specific_heat: 1.0,
        density: 1.0 / alpha_th,
        convection_h: None,
    });

    let mut th_bc = ThermalBoundarySet {
        id: 1,
        dirichlet: Vec::new(),
        convection: Vec::new(),
        fluxes: Vec::new(),
        sources: Vec::new(),
    };
    let mut t_init = Vec::with_capacity(n_cube_nodes);
    let mut center_node_idx = 0usize;
    let mut best_center_d = f64::INFINITY;
    for i in 0..n_cube_nodes {
        let [x, y, z] = cube_mesh.coords[i];
        let on_boundary = x < 1e-12
            || (1.0 - x).abs() < 1e-12
            || y < 1e-12
            || (1.0 - y).abs() < 1e-12
            || z < 1e-12
            || (1.0 - z).abs() < 1e-12;
        if on_boundary {
            th_bc.dirichlet.push(ThermalDirichletBc {
                node: NodeId(i),
                temperature: 0.0,
            });
            t_init.push(0.0);
        } else {
            t_init.push(t0_peak * (PI * x).sin() * (PI * y).sin() * (PI * z).sin());
        }
        let dc = (x - 0.5).abs() + (y - 0.5).abs() + (z - 0.5).abs();
        if dc < best_center_d {
            best_center_d = dc;
            center_node_idx = i;
        }
    }

    // 48 Crank-Nicolson steps, save_every = 2 -> 25 frames (t = 0.00 .. 0.24 s)
    let th_dt = 0.005_f64;
    let th_steps = 48usize;
    let th_save_every = 2usize;
    let lu_solver = FaerLuSolver::new(FaerLuConfig::default()).unwrap();
    let th_res = solve_transient_thermal(
        &th_case,
        &th_bc,
        &t_init,
        &lu_solver,
        TransientThermalConfig {
            integrator: ThermalTimeIntegrator::CrankNicolson,
            dt: th_dt,
            num_steps: th_steps,
            lumped_capacitance: false,
            save_every: th_save_every,
        },
    )
    .unwrap();
    assert_eq!(th_res.times.len(), 25, "Expected 25 thermal frames");

    let exact_3d_temp = |x: f64, y: f64, z: f64, t: f64| -> f64 {
        t0_peak
            * (-3.0 * PI * PI * alpha_th * t).exp()
            * (PI * x).sin()
            * (PI * y).sin()
            * (PI * z).sin()
    };

    let mut th_center_comp = Vec::with_capacity(th_res.times.len());
    let mut th_center_exact = Vec::with_capacity(th_res.times.len());
    let mut th_frame_l2_rel_pct = Vec::with_capacity(th_res.times.len());
    for (t_vec, &t) in th_res.temperatures_history.iter().zip(th_res.times.iter()) {
        th_center_comp.push(t_vec[center_node_idx]);
        th_center_exact.push(exact_3d_temp(0.5, 0.5, 0.5, t));

        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for i in 0..n_cube_nodes {
            let [x, y, z] = cube_mesh.coords[i];
            let ex = exact_3d_temp(x, y, z, t);
            err_sq += (t_vec[i] - ex).powi(2);
            ref_sq += ex * ex;
        }
        th_frame_l2_rel_pct.push((err_sq / ref_sq.max(1e-30)).sqrt() * 100.0);
    }
    let th_final_l2_pct = *th_frame_l2_rel_pct.last().unwrap();
    assert!(
        th_final_l2_pct < 1.0,
        "3D SOL 159 Hex8 transient cooling L2 error {th_final_l2_pct:.4}% >= 1.0%"
    );

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 19: 3D FEM Solid Transient (SOL 109/112), Normal Modes (SOL 103) & Thermal (SOL 159) ===");
    println!(
        "Model:     3D Hex8 Cantilever ({nx}x{ny}x{nz}, {n_beam_nodes} nodes) + 3D Hex8 Cube ({n_th}x{n_th}x{n_th}, {n_cube_nodes} nodes)"
    );
    println!(
        "Computed:  SOL 109 peak tip uz={:.4e} m ({} frames, {} fact) | SOL 103 f1..f4=[{:.2}, {:.2}, {:.2}, {:.2}] Hz | SOL 159 T_center(t_end)={:.2} C ({} frames)",
        tip_uz_109.iter().copied().fold(0.0_f64, |a, b| if b.abs() > a.abs() { b } else { a }),
        tr_frames_3d.len(),
        sc_109.factorizations,
        sc_103.modes[0].frequency_hz,
        sc_103.modes[1].frequency_hz,
        sc_103.modes[2].frequency_hz,
        sc_103.modes[3].frequency_hz,
        *th_center_comp.last().unwrap(),
        th_res.times.len()
    );
    println!(
        "Reference: SOL109 vs SOL112={sol109_vs_112_rel_pct:.4}% | T1_emp={t1_empirical:.5}s vs T1_103={t1_sol103:.5}s ({t1_vs_sol103_pct:.2}%), T1_EB={t1_eb:.5}s ({t1_vs_eb_pct:.2}%) | 3D Thermal L2={th_final_l2_pct:.4}% | runtime={elapsed_ms:.1} ms"
    );

    if let Some(path) = json_out {
        let payload = json!({
            "example": "ex19_fem_3d_solid_transient_modal",
            "title": "3D FEM Solid: SOL 109/112 Transient Dynamics, SOL 103 Modes & SOL 159 3D Thermal",
            "category": "FEM",
            "is_3d": true,
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": format!("3D Hex8 cantilever ({nx}x{ny}x{nz}, {n_beam_nodes} nodes) + 3D Hex8 block ({n_th}x{n_th}x{n_th}, {n_cube_nodes} nodes)"),
                "computed": format!("SOL109 vs SOL112={sol109_vs_112_rel_pct:.3}%, f1={f1_sol103:.2} Hz, 3D Thermal L2={th_final_l2_pct:.3}%"),
                "reference": format!("Euler-Bernoulli f1={f1_z_eb:.2} Hz (T1={t1_eb:.4} s) + exact 3D separation-of-variables cooling")
            },
            "metrics": {
                "beam_nodes": n_beam_nodes,
                "beam_elements": nx * ny * nz,
                "transient_frames": tr_frames_3d.len(),
                "sol109_factorizations": sc_109.factorizations,
                "sol109_vs_sol112_rel_pct": sol109_vs_112_rel_pct,
                "f1_sol103_hz": f1_sol103,
                "f1_eb_hz": f1_z_eb,
                "f1_vs_eb_pct": f1_vs_eb_pct,
                "t1_empirical_s": t1_empirical,
                "t1_sol103_s": t1_sol103,
                "t1_eb_s": t1_eb,
                "t1_vs_sol103_pct": t1_vs_sol103_pct,
                "t1_vs_eb_pct": t1_vs_eb_pct,
                "thermal_frames": th_res.times.len(),
                "thermal_final_l2_rel_pct": th_final_l2_pct,
                "thermal_max_residual_err": th_res.max_residual_error
            },
            "plot_data": {
                "cantilever_mesh": {
                    "dims": [lx, ly, lz],
                    "subdivisions": [nx, ny, nz],
                    "nodes": beam_mesh.coords,
                    "surface_quads": beam_surface.quads,
                    "surface_tris": beam_surface.tris,
                    "surface_edges": beam_surface.edges
                },
                "transient_dynamics": {
                    "dt_substep": dt,
                    "n_substeps": n_substeps,
                    "output_skip": output_skip,
                    "times": tr_times,
                    "tip_uz_109": tip_uz_109,
                    "tip_uz_112": tip_uz_112,
                    "tip_uz_eb_1mode": tip_uz_eb_1mode,
                    "u_static_eb": u_static_eb,
                    "kinetic_energy": tr_ke,
                    "potential_energy": tr_pe,
                    "frames_displacements": tr_frames_3d
                },
                "normal_modes": {
                    "eb_reference_hz": {
                        "f1_z_bending": f1_z_eb,
                        "f1_y_bending": f1_y_eb,
                        "f2_z_bending": f2_z_eb
                    },
                    "modes": modes_json
                },
                "thermal_3d": {
                    "dims": [1.0, 1.0, 1.0],
                    "subdivisions": [n_th, n_th, n_th],
                    "alpha": alpha_th,
                    "t0_peak": t0_peak,
                    "nodes": cube_mesh.coords,
                    "surface_quads": cube_surface.quads,
                    "surface_tris": cube_surface.tris,
                    "surface_edges": cube_surface.edges,
                    "times": th_res.times,
                    "frames_temperatures": th_res.temperatures_history,
                    "center_computed": th_center_comp,
                    "center_exact": th_center_exact,
                    "frame_l2_rel_pct": th_frame_l2_rel_pct
                }
            }
        });
        write_json(&path, &payload);
    }
}
