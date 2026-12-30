//! Example 27: Large-Scale Open-Source Industrial Showcase (100% Permissive-Licensed Real Models)
//!
//! Runs seven real, publicly available permissive-licensed (Apache-2.0 / BSD-3-Clause / MIT)
//! large-scale industrial models end-to-end on Rustulation's native Rust solvers — strictly as
//! **capability & scale showcases** (not golden calibration benchmarks):
//!
//! 1. **NASA uCRM-9 Airliner Wingbox** (`smdogroup/tacs`, Apache-2.0)
//!    - 23,738 nodes, 25,055 `CQUADR` shells (142,428 DOFs) — `SOL 101` + `SOL 103`
//! 2. **NASA N2A Blended Wing Body Aircraft** (`SteveDoyle2/pyNastran`, BSD-3-Clause)
//!    - 10,135 nodes, 9,424 elems (63 `PCOMP` composite laminates, 153 `RBE2`, `CBAR`, `CONM2`) — `SOL 103`
//! 3. **Industrial Oxygen-Bottle Support Structure** (`W1000BOstat.dat`, BSD-3-Clause)
//!    - 6,375 nodes, 6,261 elems (`CQUAD4`/`CTRIA3`/508 `CELAS2`/`RBE2`/`RBE3`/3-axis `GRAV`) — `SOL 101`
//! 4. **NASA iSat Deployed Spacecraft** (`ISat_Dploy_Sm.dat`, BSD-3-Clause)
//!    - 5,367 nodes, 5,523 elems (`CQUAD4`, 790 `CBAR`, 96 `CBUSH`, 73 `CORD2R`, 43 `RBE2`, `CHEXA`) — `SOL 103`
//! 5. **Stitched 3D Aircraft Wingbox** (`wingbox_stitched_together-000.bdf`, BSD-3-Clause)
//!    - 2,675 nodes, 2,657 elems (`2,464 CQUAD4`, `193 CBUSH`, `1,632 PLOAD4`, `CORD2C`/`CORD2S`) — `SOL 101`
//! 6. **MSC NASTRAN 3D Glued-Contact Assembly & Unstructured CAD `Tet4` XFEM** (`contact.bdf`, BSD-3-Clause)
//!    - 789 nodes, 1,137 `CTETRA` + 414 `CQUAD4` (`BCTABLE IGLUE=1` -> `*TIE` `SOL 101` + 3D Unstructured XFEM)
//! 7. **MIT/GE SimJEB Jet Engine Bracket — 3D MLS-MPM Elastoplastic Impact** (`bracket_115.obj`, MIT)
//!    - 15,608-vertex / 31,236-triangle real CAD surface voxelized into J2 elastoplastic MLS-MPM particles
//!
//! Run:
//!   cargo run --release -p benchmarks --example ex27_open_source_industrial_showcase -- \
//!     --json /tmp/gallery_data/ex27_open_source_industrial_showcase.json

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::Instant;

use control::{ControlSession, Sol103Config};
use deck::{DeckImporter, ImportOptions, NastranImporter};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintRowKind, DofKind, DofLayout, ElemId, LoadSet,
    NodalLoad, SolutionType,
};
use kits::time::{run_step_chunk, ChunkConfig, TimeStepper};
use plugin_materials::J2Plastic;
use plugin_mpm::{
    BackgroundGrid3D, MpmMaterial3D, MpmStepper3D, ParticleCloud3D, WallBoundary, WallConditions3D,
};
use plugin_xfem::{
    solve_xfem_3d_general, BoundaryConditions3D, CrackSurface3D, ElasticMaterial3D, Elem3D, Mesh3D,
    NodalConstraint3D, SurfaceFaceTraction3D,
};
use serde_json::{json, Value};

fn r4(v: f64) -> f64 {
    if v.is_finite() {
        (v * 10000.0).round() / 10000.0
    } else {
        0.0
    }
}

fn r5(v: f64) -> f64 {
    if v.is_finite() {
        (v * 100000.0).round() / 100000.0
    } else {
        0.0
    }
}

fn stride_sample<T: Clone>(items: &[T], max_keep: usize) -> Vec<T> {
    if items.len() <= max_keep || max_keep == 0 {
        return items.to_vec();
    }
    let stride = (items.len() as f64) / (max_keep as f64);
    (0..max_keep)
        .map(|i| items[((i as f64 * stride).floor() as usize).min(items.len() - 1)].clone())
        .collect()
}

/// Extracts real applied load arrows (`nodal_loads`, `tractions`, `varying_tractions`, `body_forces`)
/// and real clamped SPC support coordinates directly from `CaseIR` for WebGL visualization.
#[allow(clippy::too_many_arguments)]
fn extract_case_loads_and_supports(
    case: &CaseIR,
    subcase_id: u32,
    max_arrows: usize,
    max_supports: usize,
    name: &str,
    unit: &str,
    kind: &str,
    tip_at_origin: bool,
) -> Value {
    let (load_sid, cset_sid) = match &case.analysis {
        AnalysisSequence::IndependentCases(lcs) => lcs
            .iter()
            .find(|c| c.id == subcase_id)
            .or_else(|| lcs.first())
            .map(|c| (c.load_set_id, c.constraint_set_id))
            .unwrap_or((None, None)),
        AnalysisSequence::SequentialSteps(st) => st
            .iter()
            .find(|s| s.id == subcase_id)
            .or_else(|| st.first())
            .map(|s| (s.load_set_id, s.constraint_set_id))
            .unwrap_or((None, None)),
    };

    let mut elem_loc: HashMap<ElemId, (usize, usize)> = HashMap::new();
    for (bi, block) in case.mesh.blocks.iter().enumerate() {
        for (li, &eid) in block.elem_ids.iter().enumerate() {
            elem_loc.insert(eid, (bi, li));
        }
    }

    let mut raw_arrows: Vec<([f64; 3], [f64; 3], f64)> = Vec::new();
    if let Some(lid) = load_sid {
        if let Some(ls) = case.load_sets.get(&lid) {
            // 1. Nodal forces (sum Fx, Fy, Fz per node)
            let mut nodal_f: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
            for nl in &ls.nodal_loads {
                let entry = nodal_f.entry(nl.node.0).or_insert([0.0; 3]);
                match nl.dof {
                    DofKind::Tx => entry[0] += nl.value,
                    DofKind::Ty => entry[1] += nl.value,
                    DofKind::Tz => entry[2] += nl.value,
                    _ => {}
                }
            }
            for (nid, f) in nodal_f {
                let mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                if mag > 1e-12 && nid < case.mesh.coords.len() {
                    raw_arrows.push((case.mesh.coords[nid], [f[0] / mag, f[1] / mag, f[2] / mag], mag));
                }
            }
            // 2. Uniform surface tractions (PLOAD4)
            for tr in &ls.tractions {
                let mag = (tr.traction[0].powi(2) + tr.traction[1].powi(2) + tr.traction[2].powi(2)).sqrt();
                if mag <= 1e-12 {
                    continue;
                }
                if let Some(&(bi, li)) = elem_loc.get(&tr.elem) {
                    let block = &case.mesh.blocks[bi];
                    let conn = block.nodes_of(li);
                    let mut c = [0.0; 3];
                    let n_pts = if block.cell_type.dimension() == 2 {
                        for &n in conn {
                            let p = case.mesh.coords[n.0];
                            c[0] += p[0]; c[1] += p[1]; c[2] += p[2];
                        }
                        conn.len()
                    } else if let Some(floc) = block.cell_type.canonical_faces().get(tr.face_idx) {
                        for &k in *floc {
                            let p = case.mesh.coords[conn[k].0];
                            c[0] += p[0]; c[1] += p[1]; c[2] += p[2];
                        }
                        floc.len()
                    } else {
                        0
                    };
                    if n_pts > 0 {
                        let inv = 1.0 / (n_pts as f64);
                        raw_arrows.push((
                            [c[0] * inv, c[1] * inv, c[2] * inv],
                            [tr.traction[0] / mag, tr.traction[1] / mag, tr.traction[2] / mag],
                            mag,
                        ));
                    }
                }
            }
            // 3. Varying surface tractions
            for vtr in &ls.varying_tractions {
                if vtr.corner_tractions.is_empty() {
                    continue;
                }
                let mut avg = [0.0; 3];
                for t in &vtr.corner_tractions {
                    avg[0] += t[0]; avg[1] += t[1]; avg[2] += t[2];
                }
                let inv = 1.0 / (vtr.corner_tractions.len() as f64);
                avg[0] *= inv; avg[1] *= inv; avg[2] *= inv;
                let mag = (avg[0].powi(2) + avg[1].powi(2) + avg[2].powi(2)).sqrt();
                if mag <= 1e-12 {
                    continue;
                }
                if let Some(&(bi, li)) = elem_loc.get(&vtr.elem) {
                    let conn = case.mesh.blocks[bi].nodes_of(li);
                    let mut c = [0.0; 3];
                    for &n in conn {
                        let p = case.mesh.coords[n.0];
                        c[0] += p[0]; c[1] += p[1]; c[2] += p[2];
                    }
                    let inv_n = 1.0 / (conn.len().max(1) as f64);
                    raw_arrows.push((
                        [c[0] * inv_n, c[1] * inv_n, c[2] * inv_n],
                        [avg[0] / mag, avg[1] / mag, avg[2] / mag],
                        mag,
                    ));
                }
            }
            // 4. Gravity / body forces (only if no explicit nodal/traction arrows)
            if raw_arrows.is_empty() && !ls.body_forces.is_empty() {
                let mut gsum = [0.0; 3];
                for bf in &ls.body_forces {
                    gsum[0] += bf.force_per_vol[0];
                    gsum[1] += bf.force_per_vol[1];
                    gsum[2] += bf.force_per_vol[2];
                }
                let mag = (gsum[0].powi(2) + gsum[1].powi(2) + gsum[2].powi(2)).sqrt();
                if mag > 1e-12 {
                    let dir = [gsum[0] / mag, gsum[1] / mag, gsum[2] / mag];
                    let sampled_coords = stride_sample(&case.mesh.coords, max_arrows);
                    for p in sampled_coords {
                        raw_arrows.push((p, dir, mag));
                    }
                }
            }
        }
    }

    let sampled_arrows = stride_sample(&raw_arrows, max_arrows);
    let origins: Vec<[f64; 3]> = sampled_arrows.iter().map(|a| [r4(a.0[0]), r4(a.0[1]), r4(a.0[2])]).collect();
    let dirs: Vec<[f64; 3]> = sampled_arrows.iter().map(|a| [r4(a.1[0]), r4(a.1[1]), r4(a.1[2])]).collect();
    let magnitudes: Vec<f64> = sampled_arrows.iter().map(|a| r4(a.2)).collect();

    // Extract unique SPC constrained nodes
    let mut spc_nodes: Vec<usize> = Vec::new();
    let mut seen_spc = std::collections::BTreeSet::new();
    if let Some(cid) = cset_sid {
        if let Some(cs) = case.constraint_sets.get(&cid) {
            for row in &cs.rows {
                if row.kind == ConstraintRowKind::Support && row.terms.len() == 1 {
                    let nid = row.terms[0].node.0;
                    if nid < case.mesh.coords.len() && seen_spc.insert(nid) {
                        spc_nodes.push(nid);
                    }
                }
            }
        }
    }
    let sampled_spc = stride_sample(&spc_nodes, max_supports);
    let supports: Vec<[f64; 3]> = sampled_spc
        .iter()
        .map(|&nid| {
            let p = case.mesh.coords[nid];
            [r4(p[0]), r4(p[1]), r4(p[2])]
        })
        .collect();

    json!({
        "name": name,
        "unit": unit,
        "kind": kind,
        "origins": origins,
        "dirs": dirs,
        "magnitudes": magnitudes,
        "scale": 0.0,
        "tip_at_origin": tip_at_origin,
        "supports": supports,
    })
}

/// Extracts nodal 3D translational displacement `[ux, uy, uz]` for every mesh node from a full DOF vector.
fn nodal_xyz_displacements(num_nodes: usize, layout: &DofLayout, u_full: &[f64]) -> Vec<[f64; 3]> {
    let mut out = vec![[0.0_f64; 3]; num_nodes];
    for nid in 0..num_nodes {
        let node = fem_ir::NodeId(nid);
        if let Some(ix) = layout.node_dof(node, DofKind::Tx) {
            out[nid][0] = u_full.get(ix).copied().unwrap_or(0.0);
        }
        if let Some(iy) = layout.node_dof(node, DofKind::Ty) {
            out[nid][1] = u_full.get(iy).copied().unwrap_or(0.0);
        }
        if let Some(iz) = layout.node_dof(node, DofKind::Tz) {
            out[nid][2] = u_full.get(iz).copied().unwrap_or(0.0);
        }
    }
    out
}

/// Extracts compact surface triangles (splitting quads + exterior solid faces) + wireframe segments
/// for interactive Three.js rendering, remapping only referenced vertices so payloads stay compact.
fn extract_case_surface_mesh(
    case: &CaseIR,
    nodal_u: &[[f64; 3]],
) -> (Vec<[f64; 3]>, Vec<[usize; 3]>, Vec<[f64; 3]>, Vec<f64>, Vec<[usize; 2]>) {
    // Count solid faces so only exterior faces of 3D solid elements are emitted.
    let mut solid_face_counts: HashMap<Vec<usize>, usize> = HashMap::new();
    for block in &case.mesh.blocks {
        if block.cell_type.dimension() == 3 {
            for li in 0..block.num_elems() {
                let conn = block.nodes_of(li);
                for &f in block.cell_type.canonical_faces() {
                    let mut key: Vec<usize> = f.iter().map(|&k| conn[k].0).collect();
                    key.sort_unstable();
                    *solid_face_counts.entry(key).or_insert(0) += 1;
                }
            }
        }
    }

    let mut raw_tris: Vec<[usize; 3]> = Vec::new();
    let mut raw_lines: Vec<[usize; 2]> = Vec::new();
    for block in &case.mesh.blocks {
        match block.cell_type {
            CellType::Tri3 => {
                for li in 0..block.num_elems() {
                    let c = block.nodes_of(li);
                    raw_tris.push([c[0].0, c[1].0, c[2].0]);
                }
            }
            CellType::Quad4 => {
                for li in 0..block.num_elems() {
                    let c = block.nodes_of(li);
                    raw_tris.push([c[0].0, c[1].0, c[2].0]);
                    raw_tris.push([c[0].0, c[2].0, c[3].0]);
                }
            }
            CellType::Line2 => {
                for li in 0..block.num_elems() {
                    let c = block.nodes_of(li);
                    raw_lines.push([c[0].0, c[1].0]);
                }
            }
            ct if ct.dimension() == 3 => {
                for li in 0..block.num_elems() {
                    let c = block.nodes_of(li);
                    for &f in ct.canonical_faces() {
                        let mut key: Vec<usize> = f.iter().map(|&k| c[k].0).collect();
                        key.sort_unstable();
                        if solid_face_counts.get(&key).copied().unwrap_or(0) == 1 {
                            if f.len() == 3 {
                                raw_tris.push([c[f[0]].0, c[f[1]].0, c[f[2]].0]);
                            } else if f.len() >= 4 {
                                raw_tris.push([c[f[0]].0, c[f[1]].0, c[f[2]].0]);
                                raw_tris.push([c[f[0]].0, c[f[2]].0, c[f[3]].0]);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Compact vertex table to referenced vertices only.
    let mut old_to_new: HashMap<usize, usize> = HashMap::new();
    let mut verts = Vec::new();
    let mut disps = Vec::new();
    let mut umag = Vec::new();
    let mut map_v = |old: usize| -> usize {
        if let Some(&n) = old_to_new.get(&old) {
            return n;
        }
        let n = verts.len();
        old_to_new.insert(old, n);
        let p = case.mesh.coords[old];
        let u = nodal_u[old];
        let m = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        verts.push([r4(p[0]), r4(p[1]), r4(p[2])]);
        disps.push([r5(u[0]), r5(u[1]), r5(u[2])]);
        umag.push(r5(m));
        n
    };

    let tris: Vec<[usize; 3]> = raw_tris
        .into_iter()
        .map(|t| [map_v(t[0]), map_v(t[1]), map_v(t[2])])
        .collect();
    let lines: Vec<[usize; 2]> = raw_lines
        .into_iter()
        .map(|e| [map_v(e[0]), map_v(e[1])])
        .collect();
    (verts, tris, disps, umag, lines)
}

fn build_ucrm_bdf_with_tacs_props(raw_path: &Path) -> String {
    let raw = std::fs::read_to_string(raw_path).expect("read CRM_box_2nd.bdf");
    let mut header = String::new();
    let mut bulk_body = String::new();
    let mut in_bulk = false;
    for line in raw.lines() {
        let up = line.trim().to_ascii_uppercase();
        if up.starts_with("ENDDATA") {
            break;
        }
        if up.starts_with("BEGIN BULK") {
            in_bulk = true;
            continue;
        }
        if !in_bulk {
            continue;
        }
        bulk_body.push_str(line);
        bulk_body.push('\n');
    }
    header.push_str("SOL 103\nCEND\nSUBCASE 1\n  SPC = 1\n  METHOD = 1\nBEGIN BULK\n");
    header.push_str("EIGRL, 1, , , 6\n");
    header.push_str("MAT1, 1, 7.0+10, , 0.3, 2500.0\n");
    for pid in 1..=242 {
        header.push_str(&format!("PSHELL, {pid}, 1, 0.02, 1, , 1\n"));
    }
    header.push_str(&bulk_body);
    header.push_str("ENDDATA\n");
    header
}

fn build_bwb_sol103_bdf(blk_path: &Path) -> String {
    let blk = std::fs::read_to_string(blk_path).expect("read bwb_geom.blk");
    let mut out = String::with_capacity(blk.len() + 256);
    out.push_str(
        "SOL 103\nCEND\nTITLE = NASA N2A BLENDED WING BODY AIRCRAFT (SOL 103)\n\
         SUBCASE 1\n  SPC = 100\n  MPC = 1\n  METHOD = 40\nBEGIN BULK\n\
         PARAM,WTMASS,0.00259\nEIGRL,40,,,8\n",
    );
    out.push_str(&blk);
    out.push_str("\nENDDATA\n");
    out
}

/// Minimal Wavefront `.obj` parser (vertices + triangle fan of faces).
fn load_obj(path: &Path) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let txt = std::fs::read_to_string(path).expect("read OBJ");
    let mut verts = Vec::new();
    let mut tris = Vec::new();
    for line in txt.lines() {
        let s = line.trim();
        if let Some(rest) = s.strip_prefix("v ") {
            let mut it = rest.split_whitespace();
            if let (Some(a), Some(b), Some(c)) = (it.next(), it.next(), it.next()) {
                if let (Ok(x), Ok(y), Ok(z)) = (a.parse::<f64>(), b.parse::<f64>(), c.parse::<f64>()) {
                    verts.push([x, y, z]);
                }
            }
        } else if let Some(rest) = s.strip_prefix("f ") {
            let idx: Vec<usize> = rest
                .split_whitespace()
                .filter_map(|tok| tok.split('/').next()?.parse::<isize>().ok())
                .map(|i| if i > 0 { (i - 1) as usize } else { (verts.len() as isize + i) as usize })
                .collect();
            for k in 1..idx.len().saturating_sub(1) {
                tris.push([idx[0], idx[k], idx[k + 1]]);
            }
        }
    }
    (verts, tris)
}

fn run_simjeb_bracket_mpm(obj_path: &Path) -> Value {
    let t0 = Instant::now();
    let (raw_v, tris) = load_obj(obj_path);
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for v in &raw_v {
        for k in 0..3 {
            mn[k] = mn[k].min(v[k]);
            mx[k] = mx[k].max(v[k]);
        }
    }
    // Original SimJEB bracket is in mm (~106 x 180 x 52 mm). Convert to meters (0.106 x 0.180 x 0.052 m)
    // and orient so the longest axis spans X, height spans Y (falling onto Y=0 rigid anvil), depth spans Z.
    // Specifically map (x, y, z)_obj -> (y_obj, x_obj, z_obj) in meters, centered in X/Z and lifted 0.014 m above anvil!
    let scale = 1.0e-3_f64;
    let cx = 0.5 * (mn[1] + mx[1]) * scale;
    let cy0 = mn[0] * scale;
    let cz = 0.5 * (mn[2] + mx[2]) * scale;
    let drop_clearance = 0.010_f64;
    let verts: Vec<[f64; 3]> = raw_v
        .iter()
        .map(|v| {
            [
                v[1] * scale - cx,
                (v[0] * scale - cy0) + drop_clearance,
                v[2] * scale - cz,
            ]
        })
        .collect();

    let dx = 0.0052_f64; // 5.2 mm grid spacing -> sharp GE bracket silhouette & bolt lugs!
    let rho = 4430.0_f64; // Ti-6Al-4V aerospace titanium alloy (kg/m^3)
    let v_impact = -260.0_f64; // 260 m/s high-speed impact onto rigid anvil (Taylor-regime plasticity)

    let walls = WallConditions3D {
        x_min: WallBoundary::FreeSlip,
        x_max: WallBoundary::FreeSlip,
        y_min: WallBoundary::Sticky,
        y_max: WallBoundary::Free,
        z_min: WallBoundary::FreeSlip,
        z_max: WallBoundary::FreeSlip,
        pad: 2,
    };
    let grid = BackgroundGrid3D::for_physical_box(
        [-0.14, 0.0, -0.07],
        [0.14, 0.16, 0.07],
        dx,
        walls,
        [0.0, -9.81, 0.0],
    )
    .unwrap();

    let mut particles = ParticleCloud3D::new();
    let np = particles
        .add_closed_triangle_mesh(&verts, &tris, dx, 2, rho, [0.0, v_impact, 0.0], 1)
        .expect("voxelize SimJEB GE Jet Engine Bracket OBJ");

    // Softened-modulus aerospace Ti-6Al-4V for fast explicit CFL while preserving exact yield ratio & plastic crushing
    let j2 = J2Plastic::try_new(11.4e9, 0.34, 420.0e6, 1.2e9).unwrap();
    let mut stepper =
        MpmStepper3D::try_new(grid, particles, MpmMaterial3D::J2Plastic(j2), rho).unwrap();

    let dt = stepper.suggest_dt(0.32).unwrap();
    let t_end = 3.6e-4_f64; // 0.36 ms high-speed impact + plastic rebound
    let total_steps = (t_end / dt).ceil() as usize;
    let n_frames = 22usize;
    let step_per_frame = (total_steps / n_frames).max(1);

    // Keep up to 3,600 evenly strided particles for crisp 60 FPS WebGL playback
    let max_keep = 3600usize;
    let keep: Vec<usize> = if np <= max_keep {
        (0..np).collect()
    } else {
        let stride = (np as f64) / (max_keep as f64);
        (0..max_keep)
            .map(|i| ((i as f64 * stride).floor() as usize).min(np - 1))
            .collect()
    };

    let mut frame_times_ms = Vec::new();
    let mut frames = Vec::new();
    let mut ke_history = Vec::new();
    let mut max_kappa_history = Vec::new();

    let capture = |st: &MpmStepper3D,
                   frame_times_ms: &mut Vec<f64>,
                   frames: &mut Vec<Value>,
                   ke_history: &mut Vec<f64>,
                   max_kappa_history: &mut Vec<f64>| {
        frame_times_ms.push(r4(st.current_time() * 1e3));
        ke_history.push(r4(st.kinetic_energy()));
        let mk = st.particles.kappa.iter().copied().fold(0.0_f64, f64::max);
        max_kappa_history.push(r4(mk));
        let pos: Vec<[f64; 3]> = keep
            .iter()
            .map(|&i| [r4(st.particles.x[i]), r4(st.particles.y[i]), r4(st.particles.z[i])])
            .collect();
        let kap: Vec<f64> = keep.iter().map(|&i| r4(st.particles.kappa[i])).collect();
        frames.push(json!({ "positions": pos, "scalars": kap }));
    };

    capture(&stepper, &mut frame_times_ms, &mut frames, &mut ke_history, &mut max_kappa_history);
    let mut done = 0usize;
    while done < total_steps {
        let n_run = step_per_frame.min(total_steps - done);
        run_step_chunk(
            &mut stepper,
            &ChunkConfig {
                max_steps: n_run,
                until_time: None,
                dt,
                max_wall_ms: None,
            },
            &[],
            None,
        )
        .unwrap();
        done += n_run;
        capture(&stepper, &mut frame_times_ms, &mut frames, &mut ke_history, &mut max_kappa_history);
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let peak_kappa = max_kappa_history.iter().copied().fold(0.0_f64, f64::max);
    println!(
        "\n[7] MIT/GE SimJEB Jet Engine Bracket 3D MLS-MPM: OK ({elapsed:.2}s) | obj_tris={} | particles={np} | steps={total_steps} | peak_kappa={peak_kappa:.4}",
        tris.len()
    );

    // Sample initial impact velocity arrows (-260 m/s downward) + rigid anvil support grid at y=0
    let init_pts: Vec<[f64; 3]> = keep
        .iter()
        .map(|&i| [r4(stepper.particles.x[i]), r4(stepper.particles.y[i]), r4(stepper.particles.z[i])])
        .collect();
    let init_pos_0: Vec<[f64; 3]> = frames[0]["positions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap(), p[2].as_f64().unwrap()])
        .collect();
    let top_pts: Vec<[f64; 3]> = {
        let ymax = init_pos_0.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        let ymin = init_pos_0.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        let cut = ymin + 0.72 * (ymax - ymin);
        let hi: Vec<[f64; 3]> = init_pos_0.iter().copied().filter(|p| p[1] >= cut).collect();
        stride_sample(&hi, 48)
    };
    let mut anvil_supports: Vec<[f64; 3]> = Vec::new();
    let xmin = init_pos_0.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let xmax = init_pos_0.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
    let zmin = init_pos_0.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
    let zmax = init_pos_0.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
    for ix in 0..7 {
        for iz in 0..4 {
            let x = xmin + (xmax - xmin) * (ix as f64 / 6.0);
            let z = zmin + (zmax - zmin) * (iz as f64 / 3.0);
            anvil_supports.push([r4(x), 0.0, r4(z)]);
        }
    }
    let _ = init_pts;

    json!({
        "name": "MIT/GE SimJEB Jet Engine Bracket (bracket_115.obj)",
        "source": "simjeb/simjeb.github.io (MIT License)",
        "obj_vertices": raw_v.len(),
        "obj_triangles": tris.len(),
        "num_particles": np,
        "displayed_particles": keep.len(),
        "dx_m": dx,
        "total_steps": total_steps,
        "impact_velocity_mps": v_impact.abs(),
        "peak_plastic_strain": r4(peak_kappa),
        "solve_time_s": r4(elapsed),
        "frame_times_ms": frame_times_ms,
        "ke_history": ke_history,
        "max_kappa_history": max_kappa_history,
        "frames": frames,
        "loads": {
            "name": "初始撞击速度 v0 = -260 m/s",
            "unit": "m/s",
            "kind": "velocity",
            "origins": top_pts,
            "dirs": vec![[0.0, -1.0, 0.0]; top_pts.len()],
            "magnitudes": vec![v_impact.abs(); top_pts.len()],
            "scale": 0.0,
            "tip_at_origin": true,
            "supports": anvil_supports,
        },
    })
}

/// Runs real 3D Unstructured `Tet4` XFEM directly on the 1,137-Tet4 CAD solid housing from `contact.bdf`.
fn run_cad_housing_xfem_3d(case: &CaseIR) -> Value {
    let t0 = Instant::now();
    // Extract ONLY the Tet4 block (real unstructured CAD solid housing) and remap its vertices tightly.
    let mut old_to_new: BTreeMap<usize, usize> = BTreeMap::new();
    let mut nodes: Vec<[f64; 3]> = Vec::new();
    let mut elems: Vec<Elem3D> = Vec::new();
    for block in &case.mesh.blocks {
        if block.cell_type == CellType::Tet4 {
            for li in 0..block.num_elems() {
                let c = block.nodes_of(li);
                let mut tet = [0usize; 4];
                for k in 0..4 {
                    let old = c[k].0;
                    let idx = *old_to_new.entry(old).or_insert_with(|| {
                        let id = nodes.len();
                        let p = case.mesh.coords[old];
                        // Convert mm -> m for SI consistency
                        nodes.push([p[0] * 1e-3, p[1] * 1e-3, p[2] * 1e-3]);
                        id
                    });
                    tet[k] = idx;
                }
                elems.push(Elem3D::Tet4(tet));
            }
        }
    }
    let mesh = Mesh3D::from_unstructured(nodes, elems).expect("build unstructured CAD Tet4 Mesh3D");
    let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
    let y_mid = 0.5 * (mesh.y_min + mesh.y_max);
    let y_span = mesh.y_max - mesh.y_min;
    // Clamp the lower-Y mounting region and pull the upper-Y curved flange in +Y (real CAD Mode-I tension)
    let mut bc = BoundaryConditions3D::default();
    for (nid, p) in mesh.nodes.iter().enumerate() {
        if p[1] <= mesh.y_min + 0.14 * y_span {
            for comp in 0..3 {
                bc.nodal_constraints.push(NodalConstraint3D {
                    node: nid,
                    comp,
                    value: 0.0,
                });
            }
        }
    }
    for (face, _elem) in mesh.boundary_faces() {
        let fnodes = face.nodes();
        let yc: f64 = fnodes.iter().map(|&i| mesh.nodes[i][1]).sum::<f64>() / (fnodes.len() as f64);
        if yc >= mesh.y_max - 0.18 * y_span {
            bc.surface_tractions.push(SurfaceFaceTraction3D {
                face,
                traction: [0.0, 60.0e6, 0.0],
            });
        }
    }
    let a_len = 0.52 * (mesh.x_max - mesh.x_min);
    let z_pad = 0.005;
    let crack = CrackSurface3D::through_edge_crack(
        [mesh.x_min, y_mid],
        a_len,
        0.0,
        mesh.z_min - z_pad,
        mesh.z_max + z_pad,
        6,
    )
    .expect("create CAD through-edge crack");

    let sol = solve_xfem_3d_general(&mesh, &crack, mat, &bc).expect("solve 3D unstructured CAD Tet4 XFEM");
    let sm = sol.extract_split_surface_mesh();
    let ov = sol.extract_crack_surface_overlay();
    let max_vm = sm.von_mises.iter().copied().fold(0.0_f64, f64::max);
    let max_u = sm
        .displacements
        .iter()
        .map(|d| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt())
        .fold(0.0_f64, f64::max);
    let elapsed = t0.elapsed().as_secs_f64();
    println!(
        "\n[6b] 3D Unstructured CAD Tet4 XFEM (contact.bdf housing): OK ({elapsed:.2}s) | nodes={} tets={} | ndof={} | max_vm={:.2} MPa | max|u|={:.3e} m",
        mesh.num_nodes(),
        mesh.num_elems(),
        sol.total_dofs,
        max_vm * 1e-6,
        max_u
    );

    // Collect real CAD XFEM surface traction arrows & clamped support nodes
    let mut xfem_origins: Vec<[f64; 3]> = Vec::new();
    for st in &bc.surface_tractions {
        let fnodes = st.face.nodes();
        let inv = 1.0 / (fnodes.len().max(1) as f64);
        let mut c = [0.0; 3];
        for &i in fnodes {
            c[0] += mesh.nodes[i][0];
            c[1] += mesh.nodes[i][1];
            c[2] += mesh.nodes[i][2];
        }
        xfem_origins.push([r5(c[0] * inv), r5(c[1] * inv), r5(c[2] * inv)]);
    }
    let xfem_origins = stride_sample(&xfem_origins, 48);
    let mut xfem_sup_ids = std::collections::BTreeSet::new();
    let mut xfem_supports = Vec::new();
    for nc in &bc.nodal_constraints {
        if xfem_sup_ids.insert(nc.node) {
            let p = mesh.nodes[nc.node];
            xfem_supports.push([r5(p[0]), r5(p[1]), r5(p[2])]);
        }
    }
    let xfem_supports = stride_sample(&xfem_supports, 64);

    json!({
        "name": "3D CAD Housing Unstructured Tet4 XFEM (contact.bdf solid body)",
        "source": "SteveDoyle2/pyNastran (BSD-3-Clause)",
        "num_nodes": mesh.num_nodes(),
        "num_elems": mesh.num_elems(),
        "total_dofs": sol.total_dofs,
        "solve_time_s": r4(elapsed),
        "max_vm_mpa": r4(max_vm * 1e-6),
        "max_disp_m": max_u,
        "vertices": sm.vertices.iter().map(|v| [r5(v[0]), r5(v[1]), r5(v[2])]).collect::<Vec<_>>(),
        "triangles": sm.triangles,
        "edges": sm.edges,
        "aux_edges": sm.aux_edges,
        "displacements": sm.displacements.iter().map(|d| [r5(d[0]), r5(d[1]), r5(d[2])]).collect::<Vec<_>>(),
        "von_mises_mpa": sm.von_mises.iter().map(|v| r4(v * 1e-6)).collect::<Vec<_>>(),
        "crack_overlay": {
            "vertices": ov.vertices.iter().map(|v| [r5(v[0]), r5(v[1]), r5(v[2])]).collect::<Vec<_>>(),
            "triangles": ov.triangles,
            "displacements": ov.displacements.iter().map(|d| [r5(d[0]), r5(d[1]), r5(d[2])]).collect::<Vec<_>>(),
            "front_polyline": ov.front_polyline,
            "front_displacements": ov.front_displacements,
        },
        "loads": {
            "name": "上法兰单轴拉伸面力 +60 MPa",
            "unit": "MPa",
            "kind": "traction",
            "origins": xfem_origins,
            "dirs": vec![[0.0, 1.0, 0.0]; xfem_origins.len()],
            "magnitudes": vec![60.0; xfem_origins.len()],
            "scale": 0.0,
            "tip_at_origin": false,
            "supports": xfem_supports,
        }
    })
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let json_path = args
        .windows(2)
        .find(|w| w[0] == "--json")
        .map(|w| w[1].clone());

    let only = args
        .windows(2)
        .find(|w| w[0] == "--only")
        .map(|w| w[1].clone());
    let run_it = |tag: &str| only.as_deref().map_or(true, |o| o == tag);

    println!("=========================================================================");
    println!("  Ex27 · Large-Scale Open-Source Industrial Showcase (Permissive Models)");
    println!("=========================================================================");

    // --- 1. NASA uCRM-9 Commercial Airliner Wingbox (23,738 nodes, 25,055 CQUADR, 142,428 DOFs) ---
    let ucrm_json = if run_it("ucrm") {
        let p = Path::new("data/external_models/nasa_crm/CRM_box_2nd.bdf");
        let bdf = build_ucrm_bdf_with_tacs_props(p);
        let t_imp = Instant::now();
        let (mut case, _) = NastranImporter
            .import_str(&bdf, &ImportOptions::default())
            .expect("import uCRM-9");
        let import_s = t_imp.elapsed().as_secs_f64();

        // SOL 103 Modal (first 6 modes)
        let t103 = Instant::now();
        let mut sess103 = ControlSession::new(case.clone()).unwrap();
        let mut cfg103 = Sol103Config::default();
        cfg103.num_modes = Some(6);
        let res103 = sess103.solve_sol103(None, Some(&cfg103), None).expect("uCRM SOL 103");
        let solve103_s = t103.elapsed().as_secs_f64();
        let sc103 = res103.subcases.values().next().unwrap();
        let freqs: Vec<f64> = sc103.modes.iter().map(|m| r4(m.frequency_hz)).collect();
        let mode1_u = nodal_xyz_displacements(case.mesh.num_nodes(), &sc103.dof_layout, &sc103.modes[0].phi_full);

        // SOL 101 Static Lift Bending (TACS crm.py: +100 N Z-load per node)
        case.sol_type = SolutionType::Static101;
        let mut ls = LoadSet {
            id: 1,
            name: "TACS_UNIFORM_Z_LIFT".to_string(),
            ..LoadSet::default()
        };
        for nid in 0..case.mesh.num_nodes() {
            ls.nodal_loads.push(NodalLoad {
                node: fem_ir::NodeId(nid),
                dof: DofKind::Tz,
                value: 100.0,
            });
        }
        case.load_sets.insert(1, ls);
        if let fem_ir::AnalysisSequence::IndependentCases(ref mut cases) = case.analysis {
            if let Some(c0) = cases.first_mut() {
                c0.load_set_id = Some(1);
                c0.method_id = None;
            }
        }
        let t101 = Instant::now();
        let mut sess101 = ControlSession::new(case.clone()).unwrap();
        let res101 = sess101.solve_sol101(None, None).expect("uCRM SOL 101");
        let solve101_s = t101.elapsed().as_secs_f64();
        let sc101 = res101.subcases.values().next().unwrap();
        let max_u = sc101.u_full.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let static_u = nodal_xyz_displacements(case.mesh.num_nodes(), &sc101.dof_layout, &sc101.u_full);
        let (verts, tris, disps, umag, _) = extract_case_surface_mesh(&case, &static_u);
        let (_, _, mode1_disps, mode1_umag, _) = extract_case_surface_mesh(&case, &mode1_u);

        println!(
            "\n[1] NASA uCRM-9 Wingbox (Apache-2.0): nodes={} elems={} ndof={} | SOL101={solve101_s:.2}s (max|u|={max_u:.3}m, berr={:.2e}) | SOL103={solve103_s:.2}s modes={freqs:?}",
            case.mesh.num_nodes(),
            case.mesh.num_elements(),
            sc101.u_full.len(),
            sc101.backward_error
        );
        let ucrm_loads = extract_case_loads_and_supports(
            &case,
            1,
            110,
            96,
            "均布 Z 向气动升力 (+100 N/节点)",
            "N",
            "force",
            false,
        );
        json!({
            "name": "NASA uCRM-9 Airliner Wingbox",
            "source": "smdogroup/tacs (Apache-2.0) / NASA CRM",
            "num_nodes": case.mesh.num_nodes(),
            "num_elems": case.mesh.num_elements(),
            "num_dofs": sc101.u_full.len(),
            "import_time_s": r4(import_s),
            "sol101_time_s": r4(solve101_s),
            "sol103_time_s": r4(solve103_s),
            "max_disp_m": r4(max_u),
            "backward_error": sc101.backward_error,
            "frequencies_hz": freqs,
            "vertices": verts,
            "triangles": tris,
            "displacements": disps,
            "u_mag": umag,
            "mode1_displacements": mode1_disps,
            "mode1_u_mag": mode1_umag,
            "loads": ucrm_loads,
        })
    } else {
        json!(null)
    };

    // --- 2. NASA N2A Blended Wing Body Aircraft (10,135 nodes, 9,424 elems, 63 PCOMP, SOL 103) ---
    let bwb_json = if run_it("bwb") {
        let p = Path::new("data/external_models/nasa_bwb/bwb_geom.blk");
        let bdf = build_bwb_sol103_bdf(p);
        let opts = ImportOptions {
            fail_on_unsupported_physics: false,
            ..ImportOptions::default()
        };
        let (case, _) = NastranImporter.import_str(&bdf, &opts).expect("import NASA BWB");
        let ts = Instant::now();
        let mut sess = ControlSession::new(case.clone()).unwrap();
        let mut cfg = Sol103Config::default();
        cfg.num_modes = Some(8);
        let res = sess.solve_sol103(None, Some(&cfg), None).expect("BWB SOL 103");
        let solve_s = ts.elapsed().as_secs_f64();
        let sc = res.subcases.values().next().unwrap();
        let freqs: Vec<f64> = sc.modes.iter().map(|m| r4(m.frequency_hz)).collect();
        // First elastic mode (> 0.5 Hz) is mode index 2 (2.62 Hz) or index 3 (5.18 Hz wing bending)
        let elastic_idx = sc.modes.iter().position(|m| m.frequency_hz > 4.0).unwrap_or(2);
        let mode_u = nodal_xyz_displacements(case.mesh.num_nodes(), &sc.dof_layout, &sc.modes[elastic_idx].phi_full);
        let (verts, tris, disps, umag, lines) = extract_case_surface_mesh(&case, &mode_u);
        println!(
            "\n[2] NASA N2A BWB Aircraft (BSD-3-Clause): nodes={} elems={} ndof={} | SOL103={solve_s:.2}s | modes={freqs:?}",
            case.mesh.num_nodes(),
            case.mesh.num_elements(),
            sc.dof_layout.num_dofs()
        );
        let bwb_loads = extract_case_loads_and_supports(
            &case,
            1,
            0,
            90,
            "对称面边界条件 (SOL 103 自由固有模态)",
            "",
            "force",
            false,
        );
        json!({
            "name": "NASA N2A Blended Wing Body Aircraft",
            "source": "SteveDoyle2/pyNastran (BSD-3-Clause) / NASA N2A",
            "num_nodes": case.mesh.num_nodes(),
            "num_elems": case.mesh.num_elements(),
            "num_dofs": sc.dof_layout.num_dofs(),
            "sol103_time_s": r4(solve_s),
            "frequencies_hz": freqs,
            "animated_mode_index": elastic_idx + 1,
            "animated_freq_hz": r4(sc.modes[elastic_idx].frequency_hz),
            "vertices": verts,
            "triangles": tris,
            "lines": lines,
            "displacements": disps,
            "u_mag": umag,
            "loads": bwb_loads,
        })
    } else {
        json!(null)
    };

    // --- 3. NASA iSat Deployed Spacecraft (5,367 nodes, 5,523 elems, SOL 103 Free-Free) ---
    let isat_json = if run_it("isat") {
        let p = Path::new("data/external_models/nasa_isat/ISat_Dploy_Sm.dat");
        let opts = ImportOptions {
            fail_on_unsupported_physics: false,
            ..ImportOptions::default()
        };
        let (case, _) = NastranImporter.import_path(p, &opts).expect("import NASA iSat");
        let ts = Instant::now();
        let mut sess = ControlSession::new(case.clone()).unwrap();
        let mut cfg = Sol103Config::default();
        cfg.num_modes = Some(12);
        let res = sess.solve_sol103(None, Some(&cfg), None).expect("iSat SOL 103");
        let solve_s = ts.elapsed().as_secs_f64();
        let sc = res.subcases.values().next().unwrap();
        let freqs: Vec<f64> = sc.modes.iter().map(|m| r4(m.frequency_hz)).collect();
        let elastic_idx = sc.modes.iter().position(|m| m.frequency_hz > 0.2).unwrap_or(6);
        let mode_u = nodal_xyz_displacements(case.mesh.num_nodes(), &sc.dof_layout, &sc.modes[elastic_idx].phi_full);
        let (verts, tris, disps, umag, lines) = extract_case_surface_mesh(&case, &mode_u);
        println!(
            "\n[3] NASA iSat Deployed Spacecraft (BSD-3-Clause): nodes={} elems={} ndof={} | SOL103={solve_s:.2}s | elastic_modes={:?}",
            case.mesh.num_nodes(),
            case.mesh.num_elements(),
            sc.dof_layout.num_dofs(),
            &freqs[elastic_idx..]
        );
        json!({
            "name": "NASA iSat Deployed Spacecraft",
            "source": "SteveDoyle2/pyNastran (BSD-3-Clause) / NASA iSat",
            "num_nodes": case.mesh.num_nodes(),
            "num_elems": case.mesh.num_elements(),
            "num_dofs": sc.dof_layout.num_dofs(),
            "sol103_time_s": r4(solve_s),
            "frequencies_hz": freqs,
            "animated_mode_index": elastic_idx + 1,
            "animated_freq_hz": r4(sc.modes[elastic_idx].frequency_hz),
            "vertices": verts,
            "triangles": tris,
            "lines": lines,
            "displacements": disps,
            "u_mag": umag,
        })
    } else {
        json!(null)
    };

    // --- 4. Industrial Oxygen-Bottle Support Structure (W1000BOstat.dat, 38,167 DOFs, SOL 101) ---
    let support_json = if run_it("support") {
        let p = Path::new("data/external_models/support_structure/W1000BOstat.dat");
        let (case, _) = NastranImporter.import_path(p, &ImportOptions::default()).expect("import W1000BOstat");
        let ts = Instant::now();
        let mut sess = ControlSession::new(case.clone()).unwrap();
        let res = sess.solve_sol101(None, None).expect("W1000BOstat SOL 101");
        let solve_s = ts.elapsed().as_secs_f64();
        let sc = res.subcases.get(&2).or_else(|| res.subcases.values().next()).unwrap();
        let max_u = sc.u_full.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let nodal_u = nodal_xyz_displacements(case.mesh.num_nodes(), &sc.dof_layout, &sc.u_full);
        let (verts, tris, disps, umag, lines) = extract_case_surface_mesh(&case, &nodal_u);
        println!(
            "\n[4] Industrial Support Structure W1000BOstat (BSD-3-Clause): nodes={} elems={} ndof={} | SOL101(3 subcases)={solve_s:.2}s | max|u|={max_u:.4e} | berr={:.2e}",
            case.mesh.num_nodes(),
            case.mesh.num_elements(),
            sc.u_full.len(),
            sc.backward_error
        );
        let sup_loads = extract_case_loads_and_supports(
            &case,
            2,
            64,
            80,
            "三向重力加速度体荷载 (GRAV 工况 2)",
            "N/mm³",
            "gravity",
            false,
        );
        json!({
            "name": "Industrial Oxygen-Bottle Support Structure (W1000BOstat)",
            "source": "SteveDoyle2/pyNastran (BSD-3-Clause)",
            "num_nodes": case.mesh.num_nodes(),
            "num_elems": case.mesh.num_elements(),
            "num_dofs": sc.u_full.len(),
            "num_subcases": res.subcases.len(),
            "sol101_time_s": r4(solve_s),
            "max_disp": r5(max_u),
            "backward_error": sc.backward_error,
            "vertices": verts,
            "triangles": tris,
            "lines": lines,
            "displacements": disps,
            "u_mag": umag,
            "loads": sup_loads,
        })
    } else {
        json!(null)
    };

    // --- 5. Stitched 3D Aircraft Wingbox (2,675 nodes, 1,632 PLOAD4, 193 CBUSH, SOL 101) ---
    let wingbox_json = if run_it("wingbox") {
        let p = Path::new("data/external_models/wingbox/wingbox_stitched_together-000.bdf");
        let (case, _) = NastranImporter.import_path(p, &ImportOptions::default()).expect("import wingbox");
        let ts = Instant::now();
        let mut sess = ControlSession::new(case.clone()).unwrap();
        let res = sess.solve_sol101(None, None).expect("wingbox SOL 101");
        let solve_s = ts.elapsed().as_secs_f64();
        let sc = res.subcases.values().next().unwrap();
        let max_u = sc.u_full.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let nodal_u = nodal_xyz_displacements(case.mesh.num_nodes(), &sc.dof_layout, &sc.u_full);
        let (verts, tris, disps, umag, _) = extract_case_surface_mesh(&case, &nodal_u);
        println!(
            "\n[5] Stitched 3D Wingbox (BSD-3-Clause): nodes={} elems={} ndof={} | SOL101={solve_s:.2}s | max|u|={max_u:.4e} | berr={:.2e}",
            case.mesh.num_nodes(),
            case.mesh.num_elements(),
            sc.u_full.len(),
            sc.backward_error
        );
        let wb_loads = extract_case_loads_and_supports(
            &case,
            1,
            120,
            80,
            "1,632 单元气动面压力 (PLOAD4)",
            "psi",
            "pressure",
            true,
        );
        json!({
            "name": "Stitched 3D Aircraft Wingbox (1,632 PLOAD4 + 193 CBUSH)",
            "source": "SteveDoyle2/pyNastran (BSD-3-Clause)",
            "num_nodes": case.mesh.num_nodes(),
            "num_elems": case.mesh.num_elements(),
            "num_dofs": sc.u_full.len(),
            "sol101_time_s": r4(solve_s),
            "max_disp": r4(max_u),
            "backward_error": sc.backward_error,
            "vertices": verts,
            "triangles": tris,
            "displacements": disps,
            "u_mag": umag,
            "loads": wb_loads,
        })
    } else {
        json!(null)
    };

    // --- 6a & 6b. MSC NASTRAN 3D Glued-Contact Assembly (contact.bdf) + 3D Unstructured CAD Tet4 XFEM ---
    let (contact_json, cad_xfem_json) = if run_it("contact") {
        let p = Path::new("data/external_models/nastran_contact/contact.bdf");
        let (case, _) = NastranImporter.import_path(p, &ImportOptions::default()).expect("import contact.bdf");
        let ts = Instant::now();
        let mut sess = ControlSession::new(case.clone()).unwrap();
        let res = sess.solve_sol101(None, None).expect("contact.bdf glued *TIE SOL 101");
        let solve_s = ts.elapsed().as_secs_f64();
        let sc = res.subcases.values().next().unwrap();
        let max_u = sc.u_full.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let nodal_u = nodal_xyz_displacements(case.mesh.num_nodes(), &sc.dof_layout, &sc.u_full);
        let (verts, tris, disps, umag, _) = extract_case_surface_mesh(&case, &nodal_u);
        println!(
            "\n[6a] MSC NASTRAN 3D Glued-Contact (BCTABLE IGLUE=1 -> *TIE, BSD-3-Clause): nodes={} elems={} ties={} ndof={} | SOL101={solve_s:.2}s | max|u|={max_u:.4e} | berr={:.2e}",
            case.mesh.num_nodes(),
            case.mesh.num_elements(),
            case.tie_specs().len(),
            sc.u_full.len(),
            sc.backward_error
        );
        let cjson = json!({
            "name": "3D Solid-to-Shell Glued Contact Assembly (BCTABLE IGLUE=1 -> *TIE)",
            "source": "SteveDoyle2/pyNastran (BSD-3-Clause)",
            "num_nodes": case.mesh.num_nodes(),
            "num_elems": case.mesh.num_elements(),
            "num_dofs": sc.u_full.len(),
            "num_ties": case.tie_specs().len(),
            "sol101_time_s": r4(solve_s),
            "max_disp": r5(max_u),
            "backward_error": sc.backward_error,
            "vertices": verts,
            "triangles": tris,
            "displacements": disps,
            "u_mag": umag,
        });
        let xjson = run_cad_housing_xfem_3d(&case);
        (cjson, xjson)
    } else {
        (json!(null), json!(null))
    };

    // --- 7. MIT/GE SimJEB Jet Engine Bracket 3D MLS-MPM Elastoplastic Impact ---
    let mpm_json = if run_it("mpm") {
        run_simjeb_bracket_mpm(Path::new("data/external_models/simjeb/bracket_115.obj"))
    } else {
        json!(null)
    };

    if let Some(path) = json_path {
        if let Some(parent) = Path::new(&path).parent() {
            std::fs::create_dir_all(parent).ok();
        }
        let payload = json!({
            "example": "ex27_open_source_industrial_showcase",
            "title": "Large-Scale Open-Source Industrial Showcase (Permissive-Licensed Real Models)",
            "nasa_ucrm9": ucrm_json,
            "nasa_bwb": bwb_json,
            "nasa_isat": isat_json,
            "industrial_support": support_json,
            "stitched_wingbox": wingbox_json,
            "nastran_glued_contact": contact_json,
            "cad_housing_xfem_3d": cad_xfem_json,
            "simjeb_bracket_mpm": mpm_json,
        });
        std::fs::write(&path, serde_json::to_string(&payload).unwrap()).expect("write ex27 JSON");
        let sz = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        println!("\nExported full showcase JSON to {path} ({:.2} MiB)", sz as f64 / 1048576.0);
    }
}
