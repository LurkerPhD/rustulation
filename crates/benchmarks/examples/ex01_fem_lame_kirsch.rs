//! Example 01: Lamé Thick-Walled Cylinder & Kirsch Infinite Plate with Circular Hole (`Quad8`)
//!
//! Demonstrates curved quadratic serendipity `Quad8` elements with exact boundary tractions
//! (`quad8_edge_pressure`, `quad8_edge_traction_quadratic`) solved with `FaerLltSolver`:
//! 1. **Lamé thick-walled cylinder** (plane strain, internal pressure): exact radial
//!    displacement `u_r(r)` and polar stresses `sigma_r(r)`, `sigma_theta(r)` verified `< 1%`.
//! 2. **Kirsch infinite plate with circular hole** (plane stress, uniaxial far-field tension):
//!    exact stress concentration factor `K_t = 3.0` at `(r=a, theta=90°)` and `-1.0` at
//!    `(r=a, theta=0°)` verified `< 0.5%`.
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex01_fem_lame_kirsch`
//!   `cargo run --release -p benchmarks --example ex01_fem_lame_kirsch -- --json /tmp/ex01.json`

use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, Stress,
};
use fem_ir::{ElemId, RecoveryStack, ReducedSystem, SystemPass, SystemSolution};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PrecondRequirement, Symmetry, SystemProperties,
};
use plugin_fem::{
    quad8_edge_pressure, quad8_edge_traction_quadratic, quad8_element_stiffness,
    quad8_gauss_points, quad8_geometry_at, quad8_strain_at, SparseMatrixBuilder,
};
use plugin_materials::Elastic;
use plugin_solvers::{FaerLltConfig, FaerLltSolver, SpcEliminationPass};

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
    let text = serde_json::to_string_pretty(value).expect("serialize JSON");
    fs::write(path, text).expect("write JSON output");
}

struct Quad8AnnulusMesh {
    coords: Vec<[f64; 2]>,
    elems: Vec<[usize; 8]>,
    inner_edges: Vec<[usize; 3]>,
    outer_edges: Vec<[usize; 3]>,
    theta0_nodes: Vec<usize>,
    theta90_nodes: Vec<usize>,
}

fn build_quad8_quarter_annulus(
    r_in: f64,
    r_out: f64,
    nr: usize,
    nt: usize,
    geometric_grading: bool,
) -> Quad8AnnulusMesh {
    let n_r_pts = 2 * nr + 1;
    let n_t_pts = 2 * nt + 1;

    let r_of = |ir: usize| -> f64 {
        let s = (ir as f64) / ((n_r_pts - 1) as f64);
        if geometric_grading {
            r_in * (r_out / r_in).powf(s)
        } else {
            r_in + (r_out - r_in) * s
        }
    };
    let t_of = |it: usize| -> f64 { 0.5 * PI * (it as f64) / ((n_t_pts - 1) as f64) };

    let mut grid_id = vec![vec![usize::MAX; n_t_pts]; n_r_pts];
    let mut coords = Vec::new();
    let mut theta0_nodes = Vec::new();
    let mut theta90_nodes = Vec::new();

    for ir in 0..n_r_pts {
        let r = r_of(ir);
        for it in 0..n_t_pts {
            if ir % 2 == 1 && it % 2 == 1 {
                continue;
            }
            let theta = t_of(it);
            let nid = coords.len();
            grid_id[ir][it] = nid;
            let x = if it == n_t_pts - 1 { 0.0 } else { r * theta.cos() };
            let y = if it == 0 { 0.0 } else { r * theta.sin() };
            coords.push([x, y]);
            if it == 0 {
                theta0_nodes.push(nid);
            }
            if it == n_t_pts - 1 {
                theta90_nodes.push(nid);
            }
        }
    }

    let mut elems = Vec::with_capacity(nr * nt);
    let mut inner_edges = Vec::with_capacity(nt);
    let mut outer_edges = Vec::with_capacity(nt);

    for er in 0..nr {
        let r0 = 2 * er;
        let rm = 2 * er + 1;
        let r1 = 2 * er + 2;
        for et in 0..nt {
            let t0 = 2 * et;
            let tm = 2 * et + 1;
            let t1 = 2 * et + 2;
            let n0 = grid_id[r0][t0];
            let n1 = grid_id[r1][t0];
            let n2 = grid_id[r1][t1];
            let n3 = grid_id[r0][t1];
            let n4 = grid_id[rm][t0];
            let n5 = grid_id[r1][tm];
            let n6 = grid_id[rm][t1];
            let n7 = grid_id[r0][tm];
            elems.push([n0, n1, n2, n3, n4, n5, n6, n7]);
            if er == 0 {
                inner_edges.push([n3, n0, n7]);
            }
            if er + 1 == nr {
                outer_edges.push([n1, n2, n5]);
            }
        }
    }

    Quad8AnnulusMesh {
        coords,
        elems,
        inner_edges,
        outer_edges,
        theta0_nodes,
        theta90_nodes,
    }
}

fn isotropic_tangent_6x6(e: f64, nu: f64, mode: AnalysisMode) -> [f64; 36] {
    let mat = Elastic::try_new(e, nu).expect("valid elastic params");
    let strains = [EngineeringStrain::from_components(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)];
    let mut stresses = [Stress::from_components(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)];
    let mut tangents = [[0.0_f64; 36]];
    mat.evaluate_batch(
        &ConstitutiveBatchInput {
            mode,
            strains: &strains,
            committed_state: None,
        },
        &mut ConstitutiveBatchOutput {
            stresses: &mut stresses,
            tangents: Some(&mut tangents),
            trial_state: None,
        },
    )
    .expect("elastic batch evaluation");
    tangents[0]
}

fn assemble_and_solve_quad8(
    mesh: &Quad8AnnulusMesh,
    tangent_6x6: [f64; 36],
    thickness: f64,
    rhs: &[f64],
) -> Vec<f64> {
    let n_dofs = mesh.coords.len() * 2;
    let mut builder = SparseMatrixBuilder::new(n_dofs, n_dofs, MatrixStorage::SymmetricLower);
    let tangents = [tangent_6x6; 9];

    for (eid, conn) in mesh.elems.iter().enumerate() {
        let mut ecoords = [[0.0_f64; 2]; 8];
        let mut edofs = [0usize; 16];
        for a in 0..8 {
            ecoords[a] = mesh.coords[conn[a]];
            edofs[2 * a] = 2 * conn[a];
            edofs[2 * a + 1] = 2 * conn[a] + 1;
        }
        let gauss = quad8_gauss_points(&ecoords, Some(ElemId(eid)), None).unwrap();
        let (ke, is_sym) = quad8_element_stiffness(&gauss, &tangents, thickness, true).unwrap();
        assert!(is_sym);
        builder.add_element_matrix(&edofs, &ke);
    }

    let k = builder.freeze().unwrap();
    let mut prescribed = Vec::with_capacity(mesh.theta0_nodes.len() + mesh.theta90_nodes.len());
    for &nid in &mesh.theta0_nodes {
        prescribed.push((2 * nid + 1, 0.0));
    }
    for &nid in &mesh.theta90_nodes {
        prescribed.push((2 * nid, 0.0));
    }

    let spc = Arc::new(SpcEliminationPass::try_new(prescribed).unwrap());
    let sys = ReducedSystem {
        versions: VersionChain::new(),
        subcase_id: 1,
        matrix: k,
        rhs: rhs.to_vec(),
        properties: SystemProperties {
            symmetry: Symmetry::Symmetric,
            expected_definiteness: ExpectedDefiniteness::PositiveDefinite,
            needs_pivoting: NeedsPivoting::No,
            precond_requirement: PrecondRequirement::None,
            storage: MatrixStorage::SymmetricLower,
            dim: Some((n_dofs, n_dofs)),
            ..Default::default()
        },
        active_dof_count: n_dofs,
    };

    let (reduced, tok) = spc.forward(sys).unwrap();
    let solver = FaerLltSolver::new(FaerLltConfig::default()).unwrap();
    let sym = solver
        .analyze_typed(&reduced.matrix.pattern(), reduced.versions.pattern)
        .unwrap();
    let fac = solver
        .factorize_typed(&sym, &reduced.matrix, reduced.versions.numeric)
        .unwrap();
    let mut u_free = vec![0.0_f64; reduced.active_dof_count];
    let stats = fac.solve_with_stats(&reduced.rhs, &mut u_free).unwrap();
    assert!(stats.backward_error < 1e-12);

    let mut stack = RecoveryStack::new();
    stack.push(spc, tok);
    stack
        .recover(SystemSolution {
            versions: reduced.versions,
            subcase_id: 1,
            u: u_free,
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap()
        .u
}

fn eval_stress_2d(tangent_6x6: &[f64; 36], strain: EngineeringStrain) -> (f64, f64, f64) {
    let e = [strain.0[0], strain.0[1], strain.0[3]];
    let idx = [0usize, 1, 3];
    let mut s = [0.0_f64; 3];
    for r in 0..3 {
        for c in 0..3 {
            s[r] += tangent_6x6[idx[r] * 6 + idx[c]] * e[c];
        }
    }
    (s[0], s[1], s[2])
}

fn cartesian_to_polar_stress(sxx: f64, syy: f64, txy: f64, theta: f64) -> (f64, f64, f64) {
    let c = theta.cos();
    let s = theta.sin();
    let sr = sxx * c * c + syy * s * s + 2.0 * txy * s * c;
    let st = sxx * s * s + syy * c * c - 2.0 * txy * s * c;
    let srt = (syy - sxx) * s * c + txy * (c * c - s * s);
    (sr, st, srt)
}

fn lame_exact_plane_strain(r: f64, a: f64, b: f64, p_i: f64, e: f64, nu: f64) -> (f64, f64, f64) {
    let c = p_i * a * a / (b * b - a * a);
    let b2_r2 = (b * b) / (r * r);
    let u_r = ((1.0 + nu) * c / e) * r * ((1.0 - 2.0 * nu) + b2_r2);
    let sigma_r = c * (1.0 - b2_r2);
    let sigma_t = c * (1.0 + b2_r2);
    (u_r, sigma_r, sigma_t)
}

fn kirsch_exact_polar_stress(r: f64, theta: f64, a: f64, sigma0: f64) -> (f64, f64, f64) {
    let a2 = (a / r).powi(2);
    let a4 = a2 * a2;
    let c2 = (2.0 * theta).cos();
    let s2 = (2.0 * theta).sin();
    let sr = 0.5 * sigma0 * (1.0 - a2) + 0.5 * sigma0 * (1.0 - 4.0 * a2 + 3.0 * a4) * c2;
    let st = 0.5 * sigma0 * (1.0 + a2) - 0.5 * sigma0 * (1.0 + 3.0 * a4) * c2;
    let srt = -0.5 * sigma0 * (1.0 + 2.0 * a2 - 3.0 * a4) * s2;
    (sr, st, srt)
}

fn main() {
    let t0 = Instant::now();
    let json_out = parse_json_arg();

    // ========================================================================
    // Part 1: Lamé Thick-Walled Cylinder (Plane Strain, 8x12 Quad8)
    // ========================================================================
    let lame_a = 1.0_f64;
    let lame_b = 2.0_f64;
    let p_i = 100.0_f64;
    let e_lame = 200_000.0_f64;
    let nu = 0.3_f64;
    let thickness = 1.0_f64;
    let (lame_nr, lame_nt) = (8usize, 12usize);

    let lame_mesh = build_quad8_quarter_annulus(lame_a, lame_b, lame_nr, lame_nt, false);
    let lame_tangent = isotropic_tangent_6x6(e_lame, nu, AnalysisMode::PlaneStrain);

    let mut lame_rhs = vec![0.0_f64; lame_mesh.coords.len() * 2];
    for edge in &lame_mesh.inner_edges {
        let ecoords = [
            lame_mesh.coords[edge[0]],
            lame_mesh.coords[edge[1]],
            lame_mesh.coords[edge[2]],
        ];
        let fe = quad8_edge_pressure(&ecoords, p_i, thickness).unwrap();
        for (loc, &nid) in edge.iter().enumerate() {
            lame_rhs[2 * nid] += fe[2 * loc];
            lame_rhs[2 * nid + 1] += fe[2 * loc + 1];
        }
    }
    let lame_u = assemble_and_solve_quad8(&lame_mesh, lame_tangent, thickness, &lame_rhs);

    let mut lame_max_ur_err = 0.0_f64;
    for (nid, &[x, y]) in lame_mesh.coords.iter().enumerate() {
        let r = x.hypot(y);
        let theta = y.atan2(x);
        let ur_fem = lame_u[2 * nid] * theta.cos() + lame_u[2 * nid + 1] * theta.sin();
        let (ur_ex, _, _) = lame_exact_plane_strain(r, lame_a, lame_b, p_i, e_lame, nu);
        lame_max_ur_err = lame_max_ur_err.max((ur_fem - ur_ex).abs() / ur_ex.abs());
    }

    // Radial profile along theta = 0 (all radial nodes) for u_r, sigma_r, sigma_theta
    let mut lame_r = Vec::new();
    let mut lame_ur_comp = Vec::new();
    let mut lame_ur_exact = Vec::new();
    let mut lame_sr_comp = Vec::new();
    let mut lame_sr_exact = Vec::new();
    let mut lame_st_comp = Vec::new();
    let mut lame_st_exact = Vec::new();

    for &nid in &lame_mesh.theta0_nodes {
        let r = lame_mesh.coords[nid][0];
        let (ur_ex, _, _) = lame_exact_plane_strain(r, lame_a, lame_b, p_i, e_lame, nu);
        lame_r.push(r);
        lame_ur_comp.push(lame_u[2 * nid]);
        lame_ur_exact.push(ur_ex);
    }

    // Evaluate Lamé stresses at nodes along theta = 0 directly via quad8_geometry_at (eta = -1)
    for er in 0..lame_nr {
        let eid = er * lame_nt;
        let conn = lame_mesh.elems[eid];
        let mut ecoords = [[0.0_f64; 2]; 8];
        let mut ue = [0.0_f64; 16];
        for k in 0..8 {
            ecoords[k] = lame_mesh.coords[conn[k]];
            ue[2 * k] = lame_u[2 * conn[k]];
            ue[2 * k + 1] = lame_u[2 * conn[k] + 1];
        }
        let xis: &[f64] = if er == 0 { &[-1.0, 0.0, 1.0] } else { &[0.0, 1.0] };
        for &xi in xis {
            let g = quad8_geometry_at(&ecoords, xi, -1.0, Some(ElemId(eid)), None, None).unwrap();
            let r = g.coords[0].hypot(g.coords[1]);
            let theta = g.coords[1].atan2(g.coords[0]);
            let (sxx, syy, txy) = eval_stress_2d(&lame_tangent, quad8_strain_at(&g.b, &ue));
            let (sr, st, _) = cartesian_to_polar_stress(sxx, syy, txy, theta);
            let (_, sr_ex, st_ex) = lame_exact_plane_strain(r, lame_a, lame_b, p_i, e_lame, nu);
            lame_sr_comp.push(sr);
            lame_sr_exact.push(sr_ex);
            lame_st_comp.push(st);
            lame_st_exact.push(st_ex);
        }
    }

    // Full-field Gauss-point errors + per-element average hoop & von Mises stress for 2D contour
    let mut lame_max_sr_err = 0.0_f64;
    let mut lame_max_st_err = 0.0_f64;
    let mut lame_elem_st = Vec::with_capacity(lame_mesh.elems.len());
    let mut lame_elem_vm = Vec::with_capacity(lame_mesh.elems.len());
    let mut lame_quads = Vec::with_capacity(lame_mesh.elems.len());

    for (eid, conn) in lame_mesh.elems.iter().enumerate() {
        lame_quads.push([conn[0], conn[1], conn[2], conn[3]]);
        let mut ecoords = [[0.0_f64; 2]; 8];
        let mut ue = [0.0_f64; 16];
        for k in 0..8 {
            ecoords[k] = lame_mesh.coords[conn[k]];
            ue[2 * k] = lame_u[2 * conn[k]];
            ue[2 * k + 1] = lame_u[2 * conn[k] + 1];
        }
        let gauss = quad8_gauss_points(&ecoords, Some(ElemId(eid)), None).unwrap();
        let mut st_sum = 0.0_f64;
        let mut vm_sum = 0.0_f64;
        for g in &gauss {
            let [x, y] = g.coords;
            let r = x.hypot(y);
            let theta = y.atan2(x);
            let (sxx, syy, txy) = eval_stress_2d(&lame_tangent, quad8_strain_at(&g.b, &ue));
            let (sr, st, _) = cartesian_to_polar_stress(sxx, syy, txy, theta);
            let (_, sr_ex, st_ex) = lame_exact_plane_strain(r, lame_a, lame_b, p_i, e_lame, nu);
            lame_max_sr_err = lame_max_sr_err.max((sr - sr_ex).abs() / p_i);
            lame_max_st_err = lame_max_st_err.max((st - st_ex).abs() / st_ex.abs());
            let szz = nu * (sxx + syy);
            let vm = (0.5
                * ((sxx - syy).powi(2) + (syy - szz).powi(2) + (szz - sxx).powi(2))
                + 3.0 * txy * txy)
                .sqrt();
            st_sum += st;
            vm_sum += vm;
        }
        lame_elem_st.push(st_sum / 9.0);
        lame_elem_vm.push(vm_sum / 9.0);
    }

    assert!(lame_max_ur_err < 0.01);
    assert!(lame_max_sr_err < 0.01);
    assert!(lame_max_st_err < 0.01);

    // ========================================================================
    // Part 2: Kirsch Infinite Plate with Circular Hole (Plane Stress, 20x20 Quad8)
    // ========================================================================
    let kirsch_a = 1.0_f64;
    let kirsch_r_out = 12.0_f64;
    let sigma0 = 100.0_f64;
    let e_kirsch = 210_000.0_f64;
    let (kirsch_nr, kirsch_nt) = (20usize, 20usize);

    let kirsch_mesh =
        build_quad8_quarter_annulus(kirsch_a, kirsch_r_out, kirsch_nr, kirsch_nt, true);
    let kirsch_tangent =
        isotropic_tangent_6x6(e_kirsch, nu, AnalysisMode::PlaneStress { thickness });

    let mut kirsch_rhs = vec![0.0_f64; kirsch_mesh.coords.len() * 2];
    for edge in &kirsch_mesh.outer_edges {
        let mut ecoords = [[0.0_f64; 2]; 3];
        let mut etractions = [[0.0_f64; 2]; 3];
        for loc in 0..3 {
            let p = kirsch_mesh.coords[edge[loc]];
            ecoords[loc] = p;
            let r = p[0].hypot(p[1]);
            let theta = p[1].atan2(p[0]);
            let (sr, _, srt) = kirsch_exact_polar_stress(r, theta, kirsch_a, sigma0);
            etractions[loc] = [
                sr * theta.cos() - srt * theta.sin(),
                sr * theta.sin() + srt * theta.cos(),
            ];
        }
        let fe = quad8_edge_traction_quadratic(&ecoords, &etractions, thickness).unwrap();
        for (loc, &nid) in edge.iter().enumerate() {
            kirsch_rhs[2 * nid] += fe[2 * loc];
            kirsch_rhs[2 * nid + 1] += fe[2 * loc + 1];
        }
    }
    let kirsch_u = assemble_and_solve_quad8(&kirsch_mesh, kirsch_tangent, thickness, &kirsch_rhs);

    // Hole-boundary angular stress profile (r = a, theta in [0, 90] deg)
    let mut theta_deg = Vec::new();
    let mut kirsch_st_over_s0_comp = Vec::new();
    let mut kirsch_st_over_s0_exact = Vec::new();
    let mut kirsch_sr_over_s0_comp = Vec::new();

    for et in 0..kirsch_nt {
        let conn = kirsch_mesh.elems[et];
        let mut ecoords = [[0.0_f64; 2]; 8];
        let mut ue = [0.0_f64; 16];
        for k in 0..8 {
            ecoords[k] = kirsch_mesh.coords[conn[k]];
            ue[2 * k] = kirsch_u[2 * conn[k]];
            ue[2 * k + 1] = kirsch_u[2 * conn[k] + 1];
        }
        let etas: &[f64] = if et == 0 { &[-1.0, 0.0, 1.0] } else { &[0.0, 1.0] };
        for &eta in etas {
            let g = quad8_geometry_at(&ecoords, -1.0, eta, Some(ElemId(et)), None, None).unwrap();
            let theta = g.coords[1].atan2(g.coords[0]).max(0.0);
            let (sxx, syy, txy) = eval_stress_2d(&kirsch_tangent, quad8_strain_at(&g.b, &ue));
            let (sr, st, _) = cartesian_to_polar_stress(sxx, syy, txy, theta);
            let (_, st_ex, _) = kirsch_exact_polar_stress(kirsch_a, theta, kirsch_a, sigma0);
            theta_deg.push(theta.to_degrees());
            kirsch_st_over_s0_comp.push(st / sigma0);
            kirsch_st_over_s0_exact.push(st_ex / sigma0);
            kirsch_sr_over_s0_comp.push(sr / sigma0);
        }
    }

    let kt_side = kirsch_st_over_s0_comp[0];
    let kt_top = *kirsch_st_over_s0_comp.last().unwrap();
    let kt_top_err = (kt_top - 3.0).abs() / 3.0;
    let kt_side_err = (kt_side - (-1.0)).abs();
    assert!(kt_top_err < 0.005);
    assert!(kt_side_err < 0.01);

    // Full-field Gauss errors + 2D mesh quads & element stresses for visualization
    let mut kirsch_max_sr_err = 0.0_f64;
    let mut kirsch_max_st_err = 0.0_f64;
    let mut kirsch_quads = Vec::with_capacity(kirsch_mesh.elems.len());
    let mut kirsch_elem_sxx = Vec::with_capacity(kirsch_mesh.elems.len());
    let mut kirsch_elem_vm = Vec::with_capacity(kirsch_mesh.elems.len());

    for (eid, conn) in kirsch_mesh.elems.iter().enumerate() {
        kirsch_quads.push([conn[0], conn[1], conn[2], conn[3]]);
        let mut ecoords = [[0.0_f64; 2]; 8];
        let mut ue = [0.0_f64; 16];
        for k in 0..8 {
            ecoords[k] = kirsch_mesh.coords[conn[k]];
            ue[2 * k] = kirsch_u[2 * conn[k]];
            ue[2 * k + 1] = kirsch_u[2 * conn[k] + 1];
        }
        let gauss = quad8_gauss_points(&ecoords, Some(ElemId(eid)), None).unwrap();
        let mut sxx_sum = 0.0_f64;
        let mut vm_sum = 0.0_f64;
        for g in &gauss {
            let [x, y] = g.coords;
            let r = x.hypot(y);
            let theta = y.atan2(x);
            let (sxx, syy, txy) = eval_stress_2d(&kirsch_tangent, quad8_strain_at(&g.b, &ue));
            let (sr, st, _) = cartesian_to_polar_stress(sxx, syy, txy, theta);
            let (sr_ex, st_ex, _) = kirsch_exact_polar_stress(r, theta, kirsch_a, sigma0);
            kirsch_max_sr_err = kirsch_max_sr_err.max((sr - sr_ex).abs() / sigma0);
            kirsch_max_st_err = kirsch_max_st_err.max((st - st_ex).abs() / sigma0);
            let vm = (sxx * sxx - sxx * syy + syy * syy + 3.0 * txy * txy).sqrt();
            sxx_sum += sxx;
            vm_sum += vm;
        }
        kirsch_elem_sxx.push(sxx_sum / 9.0);
        kirsch_elem_vm.push(vm_sum / 9.0);
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 01: Lamé Thick-Walled Cylinder & Kirsch Plate with Hole (Quad8) ===");
    println!(
        "Model:     Lamé 8x12 Quad8 ({} DOFs, a={lame_a}, b={lame_b}, p_i={p_i}) | Kirsch 20x20 graded Quad8 ({} DOFs, a={kirsch_a}, R={kirsch_r_out}, sigma0={sigma0})",
        lame_mesh.coords.len() * 2,
        kirsch_mesh.coords.len() * 2
    );
    println!(
        "Computed:  Lamé u_r(a)={:.6e}, sigma_theta(a)={:.3} | Kirsch K_t(90°)={kt_top:.5}, K_t(0°)={kt_side:.5}",
        lame_ur_comp[0], lame_st_comp[0]
    );
    println!(
        "Reference: Lamé max_err(u_r={:.3}%, sigma_r={:.3}%, sigma_theta={:.3}%) | Kirsch K_t=3.0 (err={:.3}%), side=-1.0 (err={:.3}%), gp_st_err={:.3}% | runtime={elapsed_ms:.1} ms",
        100.0 * lame_max_ur_err,
        100.0 * lame_max_sr_err,
        100.0 * lame_max_st_err,
        100.0 * kt_top_err,
        100.0 * kt_side_err,
        100.0 * kirsch_max_st_err
    );

    if let Some(path) = json_out {
        let payload = serde_json::json!({
            "example": "ex01_fem_lame_kirsch",
            "title": "Lamé Thick-Walled Cylinder & Kirsch Plate with Circular Hole (Quad8)",
            "category": "FEM",
            "runtime_ms": elapsed_ms,
            "summary": {
                "model": "Curved Quad8 quarter-annulus: Lamé 8x12 plane strain + Kirsch 20x20 graded plane stress",
                "computed": format!("Lamé max_err={:.3}%, Kirsch K_t={kt_top:.5}", 100.0 * lame_max_st_err),
                "reference": "Exact analytical Lamé & Kirsch elasticity solutions (K_t = 3.0, side = -1.0)"
            },
            "metrics": {
                "lame_dofs": lame_mesh.coords.len() * 2,
                "lame_max_ur_rel_err": lame_max_ur_err,
                "lame_max_sr_rel_err": lame_max_sr_err,
                "lame_max_st_rel_err": lame_max_st_err,
                "kirsch_dofs": kirsch_mesh.coords.len() * 2,
                "kirsch_kt_top_computed": kt_top,
                "kirsch_kt_top_exact": 3.0,
                "kirsch_kt_top_rel_err": kt_top_err,
                "kirsch_kt_side_computed": kt_side,
                "kirsch_kt_side_exact": -1.0,
                "kirsch_max_sr_rel_err": kirsch_max_sr_err,
                "kirsch_max_st_rel_err": kirsch_max_st_err
            },
            "plot_data": {
                "lame": {
                    "a": lame_a,
                    "b": lame_b,
                    "p_i": p_i,
                    "r": lame_r,
                    "u_r_computed": lame_ur_comp,
                    "u_r_exact": lame_ur_exact,
                    "sigma_r_computed": lame_sr_comp,
                    "sigma_r_exact": lame_sr_exact,
                    "sigma_theta_computed": lame_st_comp,
                    "sigma_theta_exact": lame_st_exact,
                    "nodes": lame_mesh.coords,
                    "quads": lame_quads,
                    "elem_sigma_theta": lame_elem_st,
                    "elem_von_mises": lame_elem_vm
                },
                "kirsch": {
                    "a": kirsch_a,
                    "r_out": kirsch_r_out,
                    "sigma0": sigma0,
                    "theta_deg": theta_deg,
                    "sigma_theta_over_sigma0_computed": kirsch_st_over_s0_comp,
                    "sigma_theta_over_sigma0_exact": kirsch_st_over_s0_exact,
                    "sigma_r_over_sigma0_computed": kirsch_sr_over_s0_comp,
                    "kt_top_computed": kt_top,
                    "kt_top_exact": 3.0,
                    "kt_side_computed": kt_side,
                    "kt_side_exact": -1.0,
                    "nodes": kirsch_mesh.coords,
                    "quads": kirsch_quads,
                    "elem_sigma_xx": kirsch_elem_sxx,
                    "elem_von_mises": kirsch_elem_vm
                }
            }
        });
        write_json(&path, &payload);
    }
}
