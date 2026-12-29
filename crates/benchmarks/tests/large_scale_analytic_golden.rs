//! Large-Scale Analytic Exact Golden Verification Benchmarks:
//! 1. **Lamé Thick-Walled Cylinder** (plane strain, curved `Quad8` quarter-annulus):
//!    exact radial displacement `u_r(r)` and polar stresses `(sigma_r(r), sigma_theta(r))` verified `< 1%`.
//! 2. **Kirsch Infinite Plate with Circular Hole** (plane stress, graded curved `Quad8` + exact
//!    far-field Kirsch boundary tractions): exact stress concentration factor `K_t = 3.0` and
//!    compressive side factor `-1.0` verified to `< 0.5%`, full-field stresses `< 1%`.
//! 3. **100k+ DOF (`47^3 = 103,823` DOFs) 3D Sparse SPD Scaling Test**:
//!    exact manufactured solution verified with CPU `PCG + SA-AMG` (`rel_res < 1e-10`) and
//!    `VulkanPcgSolver` (`FP64 Jacobi`, `FP64 Polynomial(d=3)`, and `MixedFp32Fp64` hitting
//!    `< 1e-12` FP64 accuracy on local Vulkan GPU, with graceful CI skip when unavailable).
//! 4. **Derivative-Free Nelder-Mead & Powell Golden Benchmarks**:
//!    2D & 4D Rosenbrock plus box-constrained black-box Lamé cylinder parameter identification.

use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Instant;

use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, Stress,
};
use fem_ir::{RecoveryStack, ReducedSystem, SystemPass, SystemSolution};
use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::{
    ExpectedDefiniteness, NeedsPivoting, PrecondRequirement, Symmetry, SystemProperties,
};
use kits::algebra::IterativeLinearSolver;
use plugin_fem::{
    quad8_edge_pressure, quad8_edge_traction_quadratic, quad8_element_stiffness,
    quad8_gauss_points, quad8_geometry_at, quad8_strain_at, SparseMatrixBuilder,
};
use plugin_materials::Elastic;
use plugin_solvers::{
    probe_vulkan_gpus, AmgConfig, AmgPrecondPlugin, FaerLltConfig, FaerLltSolver,
    GpuPrecisionMode, GpuPrecondKind, KrystPcgConfig, KrystPcgSolver, NelderMeadConfig,
    NelderMeadOptimizer, PowellConfig, PowellOptimizer, SpcEliminationPass, VulkanPcgConfig,
    VulkanPcgSolver,
};

// ============================================================================
// Structured Curved Quad8 Quarter-Annulus Mesh Helper
// ============================================================================

struct Quad8AnnulusMesh {
    coords: Vec<[f64; 2]>,
    elems: Vec<[usize; 8]>,
    inner_edges: Vec<[usize; 3]>, // [corner3, corner0, mid7] along r = r_in (CCW around element)
    outer_edges: Vec<[usize; 3]>, // [corner1, corner2, mid5] along r = r_out (CCW around element)
    theta0_nodes: Vec<usize>,     // nodes on y = 0 (u_y = 0)
    theta90_nodes: Vec<usize>,    // nodes on x = 0 (u_x = 0)
}

/// Builds a structured `nr x nt` curved `Quad8` quarter-annulus mesh for `r in [r_in, r_out]`,
/// `theta in [0, pi/2]`. When `geometric_grading == true`, radial intervals grow geometrically
/// from `r_in` to `r_out` for sharp boundary-layer resolution near the hole.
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
            // Quad8 serendipity omits interior element centers (both ir and it odd).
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
            // VTK Quad8 ordering: corners (0,1,2,3) CCW, midsides (4,5,6,7)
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
                // Inner boundary edge CCW around element interior: [3, 0, 7]
                inner_edges.push([n3, n0, n7]);
            }
            if er + 1 == nr {
                // Outer boundary edge CCW around element interior: [1, 2, 5]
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
        let gauss = quad8_gauss_points(&ecoords, Some(fem_ir::ElemId(eid)), None).unwrap();
        let (ke, is_sym) = quad8_element_stiffness(&gauss, &tangents, thickness, true).unwrap();
        assert!(is_sym);
        builder.add_element_matrix(&edofs, &ke);
    }

    let k = builder.freeze().unwrap();
    let mut prescribed = Vec::with_capacity(mesh.theta0_nodes.len() + mesh.theta90_nodes.len());
    for &nid in &mesh.theta0_nodes {
        prescribed.push((2 * nid + 1, 0.0)); // u_y = 0 on theta = 0
    }
    for &nid in &mesh.theta90_nodes {
        prescribed.push((2 * nid, 0.0)); // u_x = 0 on theta = pi/2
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
    // 2D in-plane stress from 6x6 tangent: [s_xx, s_yy, tau_xy]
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

// ============================================================================
// 1. Lamé Thick-Walled Cylinder Exact Analytical Golden Benchmark
// ============================================================================

fn lame_exact_plane_strain(r: f64, a: f64, b: f64, p_i: f64, e: f64, nu: f64) -> (f64, f64, f64) {
    let c = p_i * a * a / (b * b - a * a);
    let b2_r2 = (b * b) / (r * r);
    let u_r = ((1.0 + nu) * c / e) * r * ((1.0 - 2.0 * nu) + b2_r2);
    let sigma_r = c * (1.0 - b2_r2);
    let sigma_t = c * (1.0 + b2_r2);
    (u_r, sigma_r, sigma_t)
}

#[test]
fn golden_lame_thick_walled_cylinder_exact_analytic() {
    let a = 1.0_f64;
    let b = 2.0_f64;
    let p_i = 100.0_f64;
    let e = 200_000.0_f64;
    let nu = 0.3_f64;
    let thickness = 1.0_f64;

    let mesh = build_quad8_quarter_annulus(a, b, 8, 12, false);
    let tangent = isotropic_tangent_6x6(e, nu, AnalysisMode::PlaneStrain);

    let mut rhs = vec![0.0_f64; mesh.coords.len() * 2];
    for edge in &mesh.inner_edges {
        let ecoords = [
            mesh.coords[edge[0]],
            mesh.coords[edge[1]],
            mesh.coords[edge[2]],
        ];
        let fe = quad8_edge_pressure(&ecoords, p_i, thickness).unwrap();
        for (loc, &nid) in edge.iter().enumerate() {
            rhs[2 * nid] += fe[2 * loc];
            rhs[2 * nid + 1] += fe[2 * loc + 1];
        }
    }

    let u = assemble_and_solve_quad8(&mesh, tangent, thickness, &rhs);

    // Verify nodal radial displacement u_r(r) and zero hoop displacement u_theta across all nodes.
    let mut max_ur_rel_err = 0.0_f64;
    let mut max_ut_abs = 0.0_f64;
    let mut max_ur_ref = 0.0_f64;
    for (nid, &[x, y]) in mesh.coords.iter().enumerate() {
        let r = (x * x + y * y).sqrt();
        let theta = y.atan2(x);
        let ux = u[2 * nid];
        let uy = u[2 * nid + 1];
        let ur_fem = ux * theta.cos() + uy * theta.sin();
        let ut_fem = -ux * theta.sin() + uy * theta.cos();
        let (ur_ex, _, _) = lame_exact_plane_strain(r, a, b, p_i, e, nu);
        max_ur_ref = max_ur_ref.max(ur_ex.abs());
        max_ur_rel_err = max_ur_rel_err.max((ur_fem - ur_ex).abs() / ur_ex.abs());
        max_ut_abs = max_ut_abs.max(ut_fem.abs());
    }

    // Verify radial & hoop stresses (sigma_r, sigma_theta) at every Gauss point.
    let mut max_sr_rel_err = 0.0_f64;
    let mut max_st_rel_err = 0.0_f64;
    let mut max_srt_rel = 0.0_f64;
    for (eid, conn) in mesh.elems.iter().enumerate() {
        let mut ecoords = [[0.0_f64; 2]; 8];
        let mut ue = [0.0_f64; 16];
        for k in 0..8 {
            ecoords[k] = mesh.coords[conn[k]];
            ue[2 * k] = u[2 * conn[k]];
            ue[2 * k + 1] = u[2 * conn[k] + 1];
        }
        let gauss = quad8_gauss_points(&ecoords, Some(fem_ir::ElemId(eid)), None).unwrap();
        for g in &gauss {
            let [x, y] = g.coords;
            let r = (x * x + y * y).sqrt();
            let theta = y.atan2(x);
            let strain = quad8_strain_at(&g.b, &ue);
            let (sxx, syy, txy) = eval_stress_2d(&tangent, strain);
            let (sr, st, srt) = cartesian_to_polar_stress(sxx, syy, txy, theta);
            let (_, sr_ex, st_ex) = lame_exact_plane_strain(r, a, b, p_i, e, nu);
            max_sr_rel_err = max_sr_rel_err.max((sr - sr_ex).abs() / p_i);
            max_st_rel_err = max_st_rel_err.max((st - st_ex).abs() / st_ex.abs());
            max_srt_rel = max_srt_rel.max(srt.abs() / p_i);
        }
    }

    eprintln!(
        "[golden_lame] Quad8 8x12 ({} DOFs): max_ur_err={:.4}% max_sr_err={:.4}% max_st_err={:.4}% max_srt/p={:.2e} max_ut/ur={:.2e}",
        mesh.coords.len() * 2,
        100.0 * max_ur_rel_err,
        100.0 * max_sr_rel_err,
        100.0 * max_st_rel_err,
        max_srt_rel,
        max_ut_abs / max_ur_ref
    );

    assert!(
        max_ur_rel_err < 0.01,
        "Lamé u_r relative error {:.4}% >= 1%",
        100.0 * max_ur_rel_err
    );
    assert!(
        max_sr_rel_err < 0.01,
        "Lamé sigma_r relative error {:.4}% >= 1%",
        100.0 * max_sr_rel_err
    );
    assert!(
        max_st_rel_err < 0.01,
        "Lamé sigma_theta relative error {:.4}% >= 1%",
        100.0 * max_st_rel_err
    );
    assert!(max_srt_rel < 1e-3);
    assert!(max_ut_abs / max_ur_ref < 1e-4);
}

// ============================================================================
// 2. Kirsch Infinite Plate with Circular Hole (K_t = 3.0) Golden Benchmark
// ============================================================================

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

#[test]
fn golden_kirsch_infinite_plate_circular_hole_kt3() {
    let a = 1.0_f64;
    let r_out = 12.0_f64;
    let sigma0 = 100.0_f64;
    let e = 210_000.0_f64;
    let nu = 0.3_f64;
    let thickness = 1.0_f64;

    let nr = 20usize;
    let nt = 20usize;
    let mesh = build_quad8_quarter_annulus(a, r_out, nr, nt, true);
    let tangent = isotropic_tangent_6x6(e, nu, AnalysisMode::PlaneStress { thickness });

    // Apply exact Kirsch infinite-plate traction along outer circular boundary r = r_out.
    let mut rhs = vec![0.0_f64; mesh.coords.len() * 2];
    for edge in &mesh.outer_edges {
        let mut ecoords = [[0.0_f64; 2]; 3];
        let mut etractions = [[0.0_f64; 2]; 3];
        for loc in 0..3 {
            let p = mesh.coords[edge[loc]];
            ecoords[loc] = p;
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            let theta = p[1].atan2(p[0]);
            let (sr, _, srt) = kirsch_exact_polar_stress(r, theta, a, sigma0);
            let tx = sr * theta.cos() - srt * theta.sin();
            let ty = sr * theta.sin() + srt * theta.cos();
            etractions[loc] = [tx, ty];
        }
        let fe = quad8_edge_traction_quadratic(&ecoords, &etractions, thickness).unwrap();
        for (loc, &nid) in edge.iter().enumerate() {
            rhs[2 * nid] += fe[2 * loc];
            rhs[2 * nid + 1] += fe[2 * loc + 1];
        }
    }

    let u = assemble_and_solve_quad8(&mesh, tangent, thickness, &rhs);

    // Evaluate full-field Gauss-point stress accuracy against exact Kirsch analytical field.
    let mut max_sr_err = 0.0_f64;
    let mut max_st_err = 0.0_f64;
    let mut max_srt_err = 0.0_f64;
    for (eid, conn) in mesh.elems.iter().enumerate() {
        let mut ecoords = [[0.0_f64; 2]; 8];
        let mut ue = [0.0_f64; 16];
        for k in 0..8 {
            ecoords[k] = mesh.coords[conn[k]];
            ue[2 * k] = u[2 * conn[k]];
            ue[2 * k + 1] = u[2 * conn[k] + 1];
        }
        let gauss = quad8_gauss_points(&ecoords, Some(fem_ir::ElemId(eid)), None).unwrap();
        for g in &gauss {
            let [x, y] = g.coords;
            let r = (x * x + y * y).sqrt();
            let theta = y.atan2(x);
            let strain = quad8_strain_at(&g.b, &ue);
            let (sxx, syy, txy) = eval_stress_2d(&tangent, strain);
            let (sr, st, srt) = cartesian_to_polar_stress(sxx, syy, txy, theta);
            let (sr_ex, st_ex, srt_ex) = kirsch_exact_polar_stress(r, theta, a, sigma0);
            max_sr_err = max_sr_err.max((sr - sr_ex).abs() / sigma0);
            max_st_err = max_st_err.max((st - st_ex).abs() / sigma0);
            max_srt_err = max_srt_err.max((srt - srt_ex).abs() / sigma0);
        }
    }

    // Direct stress concentration factor K_t at top of hole (r = a, theta = pi/2):
    // Element (er = 0, et = nt - 1) has corner 3 at (xi = -1, eta = +1) = (0, a).
    let top_elem_id = nt - 1;
    let top_conn = mesh.elems[top_elem_id];
    let mut top_coords = [[0.0_f64; 2]; 8];
    let mut top_ue = [0.0_f64; 16];
    for k in 0..8 {
        top_coords[k] = mesh.coords[top_conn[k]];
        top_ue[2 * k] = u[2 * top_conn[k]];
        top_ue[2 * k + 1] = u[2 * top_conn[k] + 1];
    }
    let g_top = quad8_geometry_at(&top_coords, -1.0, 1.0, Some(fem_ir::ElemId(top_elem_id)), None, None).unwrap();
    let (sxx_top, syy_top, _) = eval_stress_2d(&tangent, quad8_strain_at(&g_top.b, &top_ue));
    let kt_top = sxx_top / sigma0; // At theta = pi/2, sigma_theta = sigma_xx, sigma_r = sigma_yy = 0

    // Compressive hoop stress at side of hole (r = a, theta = 0):
    // Element (er = 0, et = 0) has corner 0 at (xi = -1, eta = -1) = (a, 0).
    let side_conn = mesh.elems[0];
    let mut side_coords = [[0.0_f64; 2]; 8];
    let mut side_ue = [0.0_f64; 16];
    for k in 0..8 {
        side_coords[k] = mesh.coords[side_conn[k]];
        side_ue[2 * k] = u[2 * side_conn[k]];
        side_ue[2 * k + 1] = u[2 * side_conn[k] + 1];
    }
    let g_side = quad8_geometry_at(&side_coords, -1.0, -1.0, Some(fem_ir::ElemId(0)), None, None).unwrap();
    let (_, syy_side, _) = eval_stress_2d(&tangent, quad8_strain_at(&g_side.b, &side_ue));
    let kt_side = syy_side / sigma0; // Exact = -1.0

    eprintln!(
        "[golden_kirsch] Quad8 {}x{} ({} DOFs): K_t(top)={:.5} (exact 3.0, err={:.3}%), K_t(side)={:.5} (exact -1.0), sigma_r(top)/s0={:.2e}, max_gp_errs=(sr={:.3}%, st={:.3}%, srt={:.3}%)",
        nr,
        nt,
        mesh.coords.len() * 2,
        kt_top,
        100.0 * (kt_top - 3.0).abs() / 3.0,
        kt_side,
        syy_top / sigma0,
        100.0 * max_sr_err,
        100.0 * max_st_err,
        100.0 * max_srt_err
    );

    assert!(
        (kt_top - 3.0).abs() / 3.0 < 0.005,
        "Kirsch K_t = {kt_top:.5} deviates from 3.0 by more than 0.5%"
    );
    assert!(
        (kt_side - (-1.0)).abs() < 0.01,
        "Kirsch side stress factor = {kt_side:.5} deviates from -1.0"
    );
    assert!(max_sr_err < 0.01 && max_st_err < 0.01 && max_srt_err < 0.01);
}

// ============================================================================
// 3. 100k+ DOF 3D Sparse SPD Scaling Test (PCG+SA-AMG & Vulkan FP64/Mixed)
// ============================================================================

/// Constructs a 3D `m x m x m` 7-point Dirichlet Poisson matrix directly in sorted
/// `SymmetricLower` CSC format in `O(n)` time (no sorting overhead in debug builds).
fn build_3d_poisson_csc_fast(m: usize) -> CscMatrix {
    let n = m * m * m;
    let m2 = m * m;
    let mut col_ptrs = Vec::with_capacity(n + 1);
    let mut row_indices = Vec::with_capacity(n * 4);
    let mut values = Vec::with_capacity(n * 4);
    col_ptrs.push(0);

    for z in 0..m {
        for y in 0..m {
            for x in 0..m {
                let col = (z * m + y) * m + x;
                // Entries strictly in ascending row order >= col:
                row_indices.push(col);
                values.push(6.0);
                if x + 1 < m {
                    row_indices.push(col + 1);
                    values.push(-1.0);
                }
                if y + 1 < m {
                    row_indices.push(col + m);
                    values.push(-1.0);
                }
                if z + 1 < m {
                    row_indices.push(col + m2);
                    values.push(-1.0);
                }
                col_ptrs.push(row_indices.len());
            }
        }
    }
    CscMatrix::try_new(
        n,
        n,
        MatrixStorage::SymmetricLower,
        DeviceKind::Cpu,
        col_ptrs,
        row_indices,
        values,
    )
    .expect("valid SymmetricLower 3D Poisson CSC")
}

fn rel_residual_l2(a: &CscMatrix, u: &[f64], b: &[f64], b_norm: f64) -> f64 {
    let mut ax = vec![0.0_f64; b.len()];
    a.spmv(u, &mut ax).unwrap();
    let r_norm = b
        .iter()
        .zip(&ax)
        .map(|(bi, yi)| (bi - yi).powi(2))
        .sum::<f64>()
        .sqrt();
    r_norm / b_norm
}

#[test]
fn golden_100k_dof_3d_sparse_spd_amg_and_vulkan_mixed_precision() {
    let m = 47usize; // 47^3 = 103,823 DOFs (> 100k DOFs!)
    let t0 = Instant::now();
    let a = build_3d_poisson_csc_fast(m);
    let n = a.nrows();
    assert!(n >= 100_000, "Expected >= 100k DOFs, got {n}");

    // Smooth full-spectrum manufactured exact solution u*(x, y, z) (mix of trig + polynomial
    // bubble so all spatial frequencies are excited, not just 2 discrete eigenmodes).
    let denom = (m + 1) as f64;
    let mut u_exact = vec![0.0_f64; n];
    let mut u_exact_inf = 0.0_f64;
    for z in 0..m {
        let zc = (z + 1) as f64 / denom;
        let sz1 = (PI * zc).sin();
        let sz2 = (2.0 * PI * zc).sin();
        let bz = zc * (1.0 - zc);
        for y in 0..m {
            let yc = (y + 1) as f64 / denom;
            let sy1 = (PI * yc).sin();
            let by = yc * (1.0 - yc);
            for x in 0..m {
                let xc = (x + 1) as f64 / denom;
                let sx1 = (PI * xc).sin();
                let sx2 = (2.0 * PI * xc).sin();
                let bx = xc * (1.0 - xc);
                let val = sx1 * sy1 * sz1 + 0.25 * sx2 * sy1 * sz2 + 32.0 * bx * by * bz;
                u_exact[(z * m + y) * m + x] = val;
                u_exact_inf = u_exact_inf.max(val.abs());
            }
        }
    }
    let mut b = vec![0.0_f64; n];
    a.spmv(&u_exact, &mut b).unwrap();
    let b_norm = b.iter().map(|v| v * v).sum::<f64>().sqrt();
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;

    // 1. CPU PCG + SA-AMG on 103,823 DOFs
    let t_amg = Instant::now();
    let amg = Arc::new(
        AmgPrecondPlugin::try_from_csc(
            &a,
            AmgConfig {
                strength_threshold: 0.08,
                max_coarse_size: 128,
                ..Default::default()
            },
        )
        .unwrap(),
    );
    let amg_setup_ms = t_amg.elapsed().as_secs_f64() * 1e3;

    let t_pcg = Instant::now();
    let pcg = KrystPcgSolver::new(KrystPcgConfig { deterministic: false });
    let mut u_amg = vec![0.0_f64; n];
    let st_amg = pcg
        .solve_assembled(&a, Some(amg), &b, &mut u_amg, 1e-11, 200)
        .unwrap();
    let amg_solve_ms = t_pcg.elapsed().as_secs_f64() * 1e3;
    let rel_res_amg = rel_residual_l2(&a, &u_amg, &b, b_norm);
    let err_amg = u_amg
        .iter()
        .zip(&u_exact)
        .map(|(u, ue)| (u - ue).abs())
        .fold(0.0_f64, f64::max)
        / u_exact_inf;

    eprintln!(
        "[golden_100k_spd] dim={} ({}^3, build={:.1}ms) CPU PCG+SA-AMG: iters={} setup={:.1}ms solve={:.1}ms rel_res={:.2e} sol_err={:.2e}",
        n, m, build_ms, st_amg.iterations, amg_setup_ms, amg_solve_ms, rel_res_amg, err_amg
    );
    assert!(st_amg.converged);
    assert!(rel_res_amg < 1e-10, "CPU PCG+SA-AMG rel_res={rel_res_amg:.3e}");
    assert!(err_amg < 1e-8, "CPU PCG+SA-AMG sol_err={err_amg:.3e}");

    // 2. Vulkan GPU FP64 (Jacobi & Chebyshev Polynomial d=3) + Mixed-Precision FP32/FP64
    let Ok(gpus) = probe_vulkan_gpus() else {
        eprintln!("[golden_100k_spd] Skipping Vulkan GPU subcheck: libvulkan.so.1 unavailable");
        return;
    };
    if gpus.is_empty() {
        eprintln!("[golden_100k_spd] Skipping Vulkan GPU subcheck: no Vulkan GPU detected");
        return;
    }

    let gpu = VulkanPcgSolver::try_new(None).unwrap();

    if gpu.device_info().shader_float64 {
        let mut u_jac = vec![0.0_f64; n];
        let rep_jac = gpu
            .solve_csc_with_config(
                &a,
                &b,
                &mut u_jac,
                1e-11,
                1500,
                VulkanPcgConfig {
                    precond: GpuPrecondKind::Jacobi,
                    precision: GpuPrecisionMode::Fp64,
                    ..Default::default()
                },
            )
            .unwrap();
        let rel_res_jac = rel_residual_l2(&a, &u_jac, &b, b_norm);

        let mut u_poly = vec![0.0_f64; n];
        let rep_poly = gpu
            .solve_csc_with_config(
                &a,
                &b,
                &mut u_poly,
                1e-11,
                1500,
                VulkanPcgConfig {
                    precond: GpuPrecondKind::Polynomial { degree: 3 },
                    precision: GpuPrecisionMode::Fp64,
                    ..Default::default()
                },
            )
            .unwrap();
        let rel_res_poly = rel_residual_l2(&a, &u_poly, &b, b_norm);

        eprintln!(
            "[golden_100k_spd] Vulkan '{}' FP64 Jacobi: iters={} up={:.1}ms sol={:.1}ms rel_res={:.2e} | FP64 Poly(d=3): iters={} sol={:.1}ms rel_res={:.2e}",
            rep_jac.device.name,
            rep_jac.stats.iterations,
            rep_jac.upload_ms,
            rep_jac.solve_ms,
            rel_res_jac,
            rep_poly.stats.iterations,
            rep_poly.solve_ms,
            rel_res_poly
        );
        assert!(rep_jac.stats.converged && rel_res_jac < 1e-10);
        assert!(rep_poly.stats.converged && rel_res_poly < 1e-10);
        assert!(
            rep_poly.stats.iterations < rep_jac.stats.iterations,
            "Polynomial preconditioner ({} iters) must beat Jacobi ({} iters)",
            rep_poly.stats.iterations,
            rep_jac.stats.iterations
        );
    }

    // Mixed-Precision FP32 GPU inner PCG + FP64 defect correction -> < 1e-12 FP64 accuracy!
    let mut u_mix = vec![0.0_f64; n];
    let rep_mix = gpu
        .solve_csc_with_config(
            &a,
            &b,
            &mut u_mix,
            1e-12,
            2000,
            VulkanPcgConfig {
                precond: GpuPrecondKind::Polynomial { degree: 3 },
                precision: GpuPrecisionMode::MixedFp32Fp64,
                mixed_inner_tol: 1e-5,
                max_refinement_iters: 12,
                ..Default::default()
            },
        )
        .unwrap();
    let rel_res_mix = rel_residual_l2(&a, &u_mix, &b, b_norm);
    let err_mix = u_mix
        .iter()
        .zip(&u_exact)
        .map(|(u, ue)| (u - ue).abs())
        .fold(0.0_f64, f64::max)
        / u_exact_inf;

    eprintln!(
        "[golden_100k_spd] Vulkan '{}' MixedFp32Fp64 Poly(d=3): inner_iters={} refinements={} up={:.1}ms sol={:.1}ms true_rel_res={:.2e} sol_err={:.2e}",
        rep_mix.device.name,
        rep_mix.stats.iterations,
        rep_mix.refinement_iters,
        rep_mix.upload_ms,
        rep_mix.solve_ms,
        rel_res_mix,
        err_mix
    );
    assert!(rep_mix.stats.converged);
    assert!(rep_mix.refinement_iters >= 2);
    assert!(
        rel_res_mix < 1e-12,
        "Mixed-precision must hit < 1e-12 FP64 relative residual, got {rel_res_mix:.3e}"
    );
    assert!(
        err_mix < 1e-10,
        "Mixed-precision solution error vs exact manufactured u* = {err_mix:.3e}"
    );
}

// ============================================================================
// 4. Derivative-Free Nelder-Mead & Powell Golden Tests
// ============================================================================

#[test]
fn golden_derivative_free_nelder_mead_and_powell() {
    let rosenbrock = |x: &[f64]| -> kernel::telemetry::KernelResult<f64> {
        let mut s = 0.0;
        for i in 0..(x.len() - 1) {
            let a = 1.0 - x[i];
            let b = x[i + 1] - x[i] * x[i];
            s += a * a + 100.0 * b * b;
        }
        Ok(s)
    };

    let nm = NelderMeadOptimizer::new(NelderMeadConfig {
        max_iters: 6000,
        max_evals: 25_000,
        x_tol: 1e-9,
        f_tol: 1e-12,
        adaptive: true,
        ..Default::default()
    })
    .unwrap();
    let powell = PowellOptimizer::new(PowellConfig {
        max_iters: 500,
        max_evals: 25_000,
        x_tol: 1e-8,
        f_tol: 1e-12,
        line_tol: 1e-10,
        ..Default::default()
    })
    .unwrap();

    // 4A. 2D & 4D Rosenbrock
    let nm_2d = nm.minimize_unconstrained(&[-1.2, 1.0], rosenbrock).unwrap();
    let pw_2d = powell
        .minimize_unconstrained(&[-1.2, 1.0], rosenbrock)
        .unwrap();
    assert!(nm_2d.converged && nm_2d.f_val < 1e-12);
    assert!(pw_2d.converged && pw_2d.f_val < 1e-12);

    let x0_4d = [-1.2, 1.0, -1.2, 1.0];
    let nm_4d = nm.minimize_unconstrained(&x0_4d, rosenbrock).unwrap();
    let pw_4d = powell.minimize_unconstrained(&x0_4d, rosenbrock).unwrap();
    let nm_4d_err = nm_4d
        .x
        .iter()
        .map(|v| (v - 1.0).abs())
        .fold(0.0_f64, f64::max);
    let pw_4d_err = pw_4d
        .x
        .iter()
        .map(|v| (v - 1.0).abs())
        .fold(0.0_f64, f64::max);

    eprintln!(
        "[golden_dfo] 2D Rosenbrock: NM f={:.2e} ({} evals), Powell f={:.2e} ({} evals) | 4D Rosenbrock: NM f={:.2e} err={:.2e} ({} evals), Powell f={:.2e} err={:.2e} ({} evals)",
        nm_2d.f_val, nm_2d.func_evals, pw_2d.f_val, pw_2d.func_evals,
        nm_4d.f_val, nm_4d_err, nm_4d.func_evals,
        pw_4d.f_val, pw_4d_err, pw_4d.func_evals
    );
    assert!(nm_4d.converged && nm_4d.f_val < 1e-10 && nm_4d_err < 1e-4);
    assert!(pw_4d.converged && pw_4d.f_val < 1e-10 && pw_4d_err < 1e-4);

    // 4B. Box-constrained black-box parameter identification of a Lamé cylinder:
    // Recover true (E_GPa = 210.0, nu = 0.28, p_i = 125.0) plus a 4th nuisance bias parameter
    // whose unconstrained optimum lies below the box lower bound (testing active box projection!).
    let a = 1.0_f64;
    let b = 2.0_f64;
    let radii = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0];
    let true_e_gpa = 210.0_f64;
    let true_nu = 0.28_f64;
    let true_p = 125.0_f64;

    let obs_ur: Vec<f64> = radii
        .iter()
        .map(|&r| lame_exact_plane_strain(r, a, b, true_p, true_e_gpa * 1e3, true_nu).0)
        .collect();
    let obs_st: Vec<f64> = radii
        .iter()
        .map(|&r| lame_exact_plane_strain(r, a, b, true_p, true_e_gpa * 1e3, true_nu).2)
        .collect();

    // Parameters: [E_GPa / 100, nu, p_i / 100, reg_param]
    // Box bounds: E_GPa in [100, 350], nu in [0.15, 0.45], p_i in [50, 200], reg_param in [0.2, 1.0]
    let lower = [1.0, 0.15, 0.5, 0.2];
    let upper = [3.5, 0.45, 2.0, 1.0];
    let x0_cal = [1.5, 0.35, 0.9, 0.7];

    let calib_obj = |theta: &[f64]| -> kernel::telemetry::KernelResult<f64> {
        let e_mpa = theta[0] * 1e5;
        let nu_val = theta[1];
        let p_val = theta[2] * 100.0;
        let reg = theta[3];
        let mut loss = 0.0;
        for (k, &r) in radii.iter().enumerate() {
            let (ur, _, st) = lame_exact_plane_strain(r, a, b, p_val, e_mpa, nu_val);
            let du = (ur - obs_ur[k]) / obs_ur[0];
            let ds = (st - obs_st[k]) / obs_st[0];
            loss += du * du + ds * ds;
        }
        // Active lower-bound term minimized at reg = 0.0, clipped to box lower bound 0.2
        loss += 0.1 * reg * reg;
        Ok(loss)
    };

    let nm_cal = nm.minimize(&x0_cal, &lower, &upper, calib_obj).unwrap();
    let pw_cal = powell.minimize(&x0_cal, &lower, &upper, calib_obj).unwrap();

    for (name, res) in [("Nelder-Mead", &nm_cal), ("Powell", &pw_cal)] {
        let e_rec = res.x[0] * 100.0;
        let nu_rec = res.x[1];
        let p_rec = res.x[2] * 100.0;
        let reg_rec = res.x[3];
        eprintln!(
            "[golden_dfo_calib] {name}: E={e_rec:.4} (true {true_e_gpa}), nu={nu_rec:.6} (true {true_nu}), p={p_rec:.4} (true {true_p}), reg={reg_rec:.6} (active bound 0.2), evals={}",
            res.func_evals
        );
        assert!(res.converged, "{name} calibration did not converge");
        assert!((e_rec - true_e_gpa).abs() / true_e_gpa < 1e-4);
        assert!((nu_rec - true_nu).abs() < 1e-4);
        assert!((p_rec - true_p).abs() / true_p < 1e-4);
        assert!(
            (reg_rec - 0.2).abs() < 1e-5,
            "{name} failed to pin active box bound 0.2, got {reg_rec}"
        );
    }
}
