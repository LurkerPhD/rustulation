//! Wave 15 High-Impact FEM Standards Golden Verification Suite
//! (`crates/benchmarks/tests/fem_standards_golden.rs`):
//!
//! 1. **`CQUAD8` Scordelis-Lo Barrel Vault Roof (NAFEMS / MacNeal-Harder 1985)** (`< 3%` of `0.3024`)
//!    + **`CTRIA6` Simply-Supported Plate** analytical Navier deflection (`< 2%`)
//!    + Curved `Tri6` / `Quad8` 6-RBM verification & NASTRAN/Abaqus (`S8R`/`STRI65`) import/export.
//! 2. **Offset `PBEAM` Cantilever (`N1/N2 != 0`)**: NASTRAN BDF `PBEAM` with non-zero neutral-axis
//!    offsets under combined axial + transverse loads matching exact analytical shifted-axis
//!    deflection, twist, & eccentricity bending moments (`< 1e-10`).
//! 3. **`SUPORT` / `SUPORT1` Inertia Relief Free-Free Beam**: NASTRAN BDF with `SUPORT`/`SUPORT1`
//!    solved via exact Inertia Relief under both symmetric center and asymmetric tip loads —
//!    verifying zero reaction forces at `SUPORT` DOFs (`< 1e-10`) AND exact analytical maximum
//!    internal bending moment (`P L / 8` and `4/27 P L`) & deformation shape!
//! 4. **Dissimilar-Mesh `*TIE` Patch Test (3D `Hex8` & 2D `Quad4`)**: Abaqus `.inp` `*TIE` parsed
//!    into `fem-ir` and expanded via `TieConstraintBuilder` (`kits::spatial::KdTree3D`) — exact
//!    uniform stress/strain & linear displacement across tied non-conforming interface (`< 1e-11`).
//! 5. **Von Mises Shallow Two-Bar Truss Snap-Through (Crisfield Spherical Riks Arc-Length)**:
//!    Full nonlinear equilibrium path traced past BOTH upper and lower limit points, through the
//!    unstable softening branch and onto the second stable branch, matching exact analytical
//!    $P(\delta) = \frac{E A}{L_0^3}\delta(2h - \delta)(h - \delta)$ to `< 1e-6`!

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Arc;

use deck::{
    export_deck_string, import_deck_str, DeckFormat, ExportOptions, ImportOptions,
};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId,
    ElementBlock, ExternalIdMap, IndependentLoadCase, LoadSet, MaterialId, MaterialSpec, MeshIR,
    NodalLoad, NodeId, PropertyId, PropertySpec, RecoveryStack, SectionSpec, SystemPass,
    SystemSolution,
};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kits::algebra::LinearSolver;
use plugin_fem::{
    assemble_mass_matrix, beam_geometry, beam_neutral_axis_end_forces, solve_inertia_relief,
    tri6_shell_geometry, tri6_shell_stiffness, ArcLengthConfig, ArcLengthSolver, BeamMaterial,
    BeamProperties, FemAssembler, FemAssemblyConfig, InertiaReliefConfig, ShellConstitutive,
    TieConstraintBuilder, TotalLagrangianEvaluator,
};
use plugin_materials::{constitutive_model_from_spec, Elastic};
use plugin_solvers::faer_lu::{FaerLuConfig, FaerLuSolver};
use plugin_solvers::EliminationConstraintPass;

// ============================================================================
// Shared Direct Linear Solve Helper (FemAssembler + EliminationConstraintPass + FaerLuSolver)
// ============================================================================

fn solve_linear_case(case: &CaseIR, subcase_id: u32) -> (fem_ir::PhysicalSystem, Vec<f64>) {
    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id,
    });
    for (&mid, mspec) in &case.materials {
        let model = constitutive_model_from_spec(mspec)
            .expect("constitutive_model_from_spec must succeed");
        assembler.register_material(mid, model);
    }

    let v0 = VersionChain::new();
    let phys = assembler
        .assemble_linear_subcase(case, subcase_id, v0)
        .expect("assemble_linear_subcase must succeed");

    let mut stack = RecoveryStack::new();
    let mut reduced = phys.into_initial_reduced();

    if phys.constraints_support.is_some() || phys.constraints_mpc.is_some() {
        let elim = Arc::new(
            EliminationConstraintPass::try_new(
                phys.constraints_support.clone(),
                phys.constraints_mpc.clone(),
            )
            .expect("EliminationConstraintPass::try_new"),
        );
        let (sys_red, tok) = elim.forward(reduced).expect("elim forward");
        stack.push(elim, tok);
        reduced = sys_red;
    }

    let solver = FaerLuSolver::new(FaerLuConfig::default()).expect("FaerLuSolver");
    let sym = solver
        .analyze(&reduced.matrix.pattern(), reduced.versions.pattern)
        .expect("LU symbolic");
    let fac = solver
        .factorize(sym.as_ref(), &reduced.matrix, reduced.versions.numeric)
        .expect("LU numeric");
    let mut u_red = vec![0.0; reduced.rhs.len()];
    fac.solve(&reduced.rhs, &mut u_red).expect("LU solve");

    let sol = SystemSolution {
        versions: reduced.versions,
        subcase_id,
        u: u_red,
        lambda_support: None,
        lambda_mpc: None,
    };
    let recovered = stack.recover(sol).expect("RecoveryStack recover");
    (phys, recovered.u)
}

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

// ============================================================================
// GOLDEN 1A: CQUAD8 Scordelis-Lo Barrel Vault Roof (NAFEMS / MacNeal-Harder)
// ============================================================================

#[test]
fn golden_1a_cquad8_scordelis_lo_barrel_vault_roof() {
    // Classic MacNeal-Harder (1985) / NAFEMS Scordelis-Lo Barrel Vault Roof (quarter model):
    //   R = 25.0, L = 50.0 (half-length = 25.0), phi = 40 deg, t = 0.25
    //   E = 4.32e8, nu = 0.0, self-weight q_z = -90.0 / area => rho = 360.0, g_z = -1.0
    // Exact deep-shell benchmark vertical deflection at midpoint of free edge (y=25, phi=40°):
    //   w_exact = -0.3024 (magnitude 0.3024)
    let r = 25.0_f64;
    let half_l = 25.0_f64;
    let phi_max = 40.0_f64.to_radians();
    let thickness = 0.25_f64;
    let e_mod = 4.32e8_f64;
    let nu = 0.0_f64;
    let q_z = 90.0_f64; // downward force per unit area
    let rho = q_z / thickness; // 360.0 so gravity g_z = -1.0 yields b_z = -360.0 => q_z = -90.0

    let n_phi = 8usize;
    let n_y = 8usize;
    let g_phi = 2 * n_phi + 1;
    let g_y = 2 * n_y + 1;

    // Build NASTRAN BDF string with curved 3D CQUAD8 elements (previously Fail-Closed!)
    let mut bdf = String::new();
    writeln!(bdf, "SOL 101").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "  SPC = 1").unwrap();
    writeln!(bdf, "  LOAD = 1").unwrap();
    writeln!(bdf, "BEGIN BULK").unwrap();
    writeln!(bdf, "MAT1, 1, {e_mod:.6e}, , {nu:.6}, {rho:.6}").unwrap();
    writeln!(bdf, "PSHELL, 1, 1, {thickness:.6}, 1, , 1").unwrap();

    // Generate serendipity grid points (skip element center nodes where both i and j are odd)
    let mut gid_map: BTreeMap<(usize, usize), i64> = BTreeMap::new();
    let mut next_gid = 1i64;
    let mut free_edge_mid_gid = 0i64;

    for iy in 0..g_y {
        let y = half_l * (iy as f64) / ((g_y - 1) as f64);
        for ip in 0..g_phi {
            if iy % 2 == 1 && ip % 2 == 1 {
                continue;
            }
            let phi = phi_max * (ip as f64) / ((g_phi - 1) as f64);
            let x = r * phi.sin();
            let z = r * phi.cos();
            let gid = next_gid;
            next_gid += 1;
            gid_map.insert((ip, iy), gid);
            writeln!(bdf, "GRID, {gid}, , {x:.12e}, {y:.12e}, {z:.12e}").unwrap();
            if ip == g_phi - 1 && iy == g_y - 1 {
                free_edge_mid_gid = gid;
            }
        }
    }

    // Generate CQUAD8 elements
    let mut eid = 1i64;
    for ey in 0..n_y {
        let iy0 = 2 * ey;
        for ep in 0..n_phi {
            let ip0 = 2 * ep;
            let g1 = gid_map[&(ip0, iy0)];
            let g2 = gid_map[&(ip0 + 2, iy0)];
            let g3 = gid_map[&(ip0 + 2, iy0 + 2)];
            let g4 = gid_map[&(ip0, iy0 + 2)];
            let g5 = gid_map[&(ip0 + 1, iy0)];
            let g6 = gid_map[&(ip0 + 2, iy0 + 1)];
            let g7 = gid_map[&(ip0 + 1, iy0 + 2)];
            let g8 = gid_map[&(ip0, iy0 + 1)];
            writeln!(bdf, "CQUAD8, {eid}, 1, {g1}, {g2}, {g3}, {g4}, {g5}, {g6}, +E{eid}").unwrap();
            writeln!(bdf, "+E{eid}, {g7}, {g8}").unwrap();
            eid += 1;
        }
    }

    // Symmetry & rigid diaphragm boundary conditions
    for (&(ip, iy), &gid) in &gid_map {
        // Rigid diaphragm at y = 0: ux = uz = ry = 0 (components 1, 3, 5)
        if iy == 0 {
            writeln!(bdf, "SPC1, 1, 135, {gid}").unwrap();
        }
        // Symmetry at mid-span y = L/2: uy = rx = rz = 0 (components 2, 4, 6)
        if iy == g_y - 1 {
            writeln!(bdf, "SPC1, 1, 246, {gid}").unwrap();
        }
        // Symmetry at crown phi = 0 (x = 0): ux = ry = rz = 0 (components 1, 5, 6)
        if ip == 0 {
            writeln!(bdf, "SPC1, 1, 156, {gid}").unwrap();
        }
    }
    // Gravity load g_z = -1.0 (with rho = 360.0 -> b_z = -360.0 -> q_z = -90.0 / area)
    writeln!(bdf, "GRAV, 1, 0, 1.0, 0.0, 0.0, -1.0").unwrap();
    writeln!(bdf, "ENDDATA").unwrap();

    // Import curved CQUAD8 BDF (verifying the curved CQUAD8 Fail-Closed block is lifted!)
    let (case, report) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Curved 3D CQUAD8 Scordelis-Lo BDF must import cleanly");
    assert!(!report.blocked_by_unsupported_physics);
    assert_eq!(case.mesh.num_elements(), n_phi * n_y);

    let (phys, u) = solve_linear_case(&case, 1);
    let mid_edge_nid = case
        .mesh
        .external_ids
        .internal_node_id(free_edge_mid_gid)
        .expect("free edge midpoint node");
    let tz_dof = phys
        .dof_layout
        .node_dof(mid_edge_nid, DofKind::Tz)
        .expect("Tz DOF");
    let w_edge = -u[tz_dof]; // downward positive magnitude

    let w_ref = 0.3024_f64;
    let rel_err = (w_edge - w_ref).abs() / w_ref;
    eprintln!(
        "[GOLDEN 1A] CQUAD8 Scordelis-Lo 8x8: w_free_edge = {w_edge:.6}, ref = {w_ref:.4}, rel_err = {:.3}%",
        rel_err * 100.0
    );
    assert!(
        rel_err < 0.03,
        "Scordelis-Lo CQUAD8 vertical deflection {w_edge:.6} deviates {:.2}% from 0.3024 (limit < 3%)",
        rel_err * 100.0
    );

    // Also verify Abaqus S8R export/re-import round-trip!
    let (inp, _) = export_deck_string(DeckFormat::AbaqusInp, &case, &ExportOptions::default())
        .expect("Export CQUAD8 shell to Abaqus S8R .inp");
    assert!(inp.contains("TYPE=S8R"), "Expected S8R in Abaqus export");
    assert!(inp.contains("*SHELL SECTION"), "Expected *SHELL SECTION in Abaqus export");
    let (re_case, _) = import_deck_str(
        DeckFormat::AbaqusInp,
        &inp,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            check_mesh_quality: false,
            ..ImportOptions::default()
        },
    )
    .expect("Re-import Abaqus S8R shell .inp");
    assert_eq!(re_case.mesh.num_elements(), n_phi * n_y);
}

// ============================================================================
// GOLDEN 1B: CTRIA6 Simply-Supported Square Plate (Navier Analytical) + Curved Tri6 6-RBMs
// ============================================================================

#[test]
fn golden_1b_ctria6_simply_supported_plate_and_curved_rbms() {
    // 1. Verify exact 6 zero-energy rigid-body modes & full rank (30 positive eigenvalues)
    //    on an arbitrarily curved 3D Tri6 shell element with non-zero ZOFFS!
    let tri6_curved = [
        [0.0, 0.0, 0.0],
        [2.2, 0.3, 0.4],
        [0.4, 2.0, 0.5],
        [1.1, 0.12, 0.32],  // curved midside 0-1
        [1.35, 1.18, 0.62], // curved midside 1-2
        [0.18, 1.02, 0.38], // curved midside 2-0
    ];
    let geom = tri6_shell_geometry(&tri6_curved, Some(ElemId(0)), Some(1))
        .expect("tri6_shell_geometry");
    let e_m = 210e3_f64;
    let nu_m = 0.3_f64;
    let t_m = 0.1_f64;
    let g_m = e_m / (2.0 * (1.0 + nu_m));
    let c_fac = e_m / (1.0 - nu_m * nu_m);
    let c_mat = [
        [c_fac, c_fac * nu_m, 0.0],
        [c_fac * nu_m, c_fac, 0.0],
        [0.0, 0.0, g_m],
    ];
    let mut d_m = [[0.0; 3]; 3];
    let mut d_b = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            d_m[i][j] = c_mat[i][j] * t_m;
            d_b[i][j] = c_mat[i][j] * (t_m * t_m * t_m / 12.0);
        }
    }
    let ks = (5.0 / 6.0) * g_m * t_m;
    let shell_mat = ShellConstitutive {
        thickness: t_m,
        has_membrane: true,
        has_bending: true,
        has_coupling: false,
        is_composite: false,
        c_m: c_mat,
        d_m,
        c_b: c_mat,
        d_b,
        d_mb: [[0.0; 3]; 3],
        d_s: Some([[ks, 0.0], [0.0, ks]]),
        a_alpha: [0.0; 3],
        b_alpha: [0.0; 3],
        d_alpha: [0.0; 3],
        n_th_tref_offset: [0.0; 3],
        m_th_tref_offset: [0.0; 3],
        alpha_m: [0.0; 3],
        alpha_b: [0.0; 3],
        tref_m: 0.0,
        tref_b: 0.0,
        g_ref: g_m,
        k6rot: 100.0,
        z1: -0.5 * t_m,
        z2: 0.5 * t_m,
        z_offset: 0.06,
        quad4_formulation: fem_ir::Quad4Formulation::Default,
    };
    let ke = tri6_shell_stiffness(&geom, &shell_mat);
    let eigs = symmetric_eigenvalues(ke);
    let lmax = eigs[35];
    assert!(lmax > 0.0);
    for k in 0..6 {
        assert!(
            eigs[k].abs() < 1e-11 * lmax,
            "Curved Tri6 RBM eigenvalue {k} too large: {:.3e} (lmax={:.3e})",
            eigs[k],
            lmax
        );
    }
    for k in 6..36 {
        assert!(
            eigs[k] > 1e-9 * lmax,
            "Curved Tri6 elastic eigenvalue {k} not strictly positive: {:.3e} (lmax={:.3e})",
            eigs[k],
            lmax
        );
    }

    // 2. Simply-supported square plate (a = 10, t = 0.1, E = 210e3, nu = 0.3, q = 1.0)
    //    discretized with 8x8x2 = 128 CTRIA6 elements imported from NASTRAN BDF!
    let a = 10.0_f64;
    let thickness = 0.1_f64;
    let e_mod = 210e3_f64;
    let nu = 0.3_f64;
    let q = 1.0_f64;
    let n = 8usize;
    let g_dim = 2 * n + 1;

    let mut bdf = String::new();
    writeln!(bdf, "SOL 101").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "  SPC = 1").unwrap();
    writeln!(bdf, "  LOAD = 1").unwrap();
    writeln!(bdf, "BEGIN BULK").unwrap();
    writeln!(bdf, "MAT1, 1, {e_mod:.6e}, , {nu:.6}").unwrap();
    writeln!(bdf, "PSHELL, 1, 1, {thickness:.6}, 1, , 1").unwrap();

    let gid_of = |ix: usize, iy: usize| -> i64 { (iy * g_dim + ix + 1) as i64 };
    for iy in 0..g_dim {
        let y = a * (iy as f64) / ((g_dim - 1) as f64);
        for ix in 0..g_dim {
            let x = a * (ix as f64) / ((g_dim - 1) as f64);
            let gid = gid_of(ix, iy);
            writeln!(bdf, "GRID, {gid}, , {x:.12e}, {y:.12e}, 0.0").unwrap();
        }
    }

    let mut eid = 1i64;
    for ey in 0..n {
        let iy = 2 * ey;
        for ex in 0..n {
            let ix = 2 * ex;
            // Lower-right triangle: (0,0)-(2,0)-(2,2) with midsides (1,0), (2,1), (1,1)
            writeln!(
                bdf,
                "CTRIA6, {eid}, 1, {}, {}, {}, {}, {}, {}",
                gid_of(ix, iy),
                gid_of(ix + 2, iy),
                gid_of(ix + 2, iy + 2),
                gid_of(ix + 1, iy),
                gid_of(ix + 2, iy + 1),
                gid_of(ix + 1, iy + 1)
            )
            .unwrap();
            writeln!(bdf, "PLOAD4, 1, {eid}, {q:.6}").unwrap();
            eid += 1;

            // Upper-left triangle: (0,0)-(2,2)-(0,2) with midsides (1,1), (1,2), (0,1)
            writeln!(
                bdf,
                "CTRIA6, {eid}, 1, {}, {}, {}, {}, {}, {}",
                gid_of(ix, iy),
                gid_of(ix + 2, iy + 2),
                gid_of(ix, iy + 2),
                gid_of(ix + 1, iy + 1),
                gid_of(ix + 1, iy + 2),
                gid_of(ix, iy + 1)
            )
            .unwrap();
            writeln!(bdf, "PLOAD4, 1, {eid}, {q:.6}").unwrap();
            eid += 1;
        }
    }

    // Hard simply-supported boundary (SS2: w = 0 and tangential rotation = 0 on all 4 edges,
    // matching exact Navier analytical BCs: w = 0, θ_x = 0 on x = 0, a; w = 0, θ_y = 0 on y = 0, a)
    for iy in 0..g_dim {
        for ix in 0..g_dim {
            let on_x = ix == 0 || ix == g_dim - 1;
            let on_y = iy == 0 || iy == g_dim - 1;
            if on_x && on_y {
                writeln!(bdf, "SPC1, 1, 345, {}", gid_of(ix, iy)).unwrap();
            } else if on_x {
                writeln!(bdf, "SPC1, 1, 34, {}", gid_of(ix, iy)).unwrap();
            } else if on_y {
                writeln!(bdf, "SPC1, 1, 35, {}", gid_of(ix, iy)).unwrap();
            }
        }
    }
    writeln!(bdf, "SPC1, 1, 12, {}", gid_of(0, 0)).unwrap();
    writeln!(bdf, "SPC1, 1, 2, {}", gid_of(g_dim - 1, 0)).unwrap();
    writeln!(bdf, "ENDDATA").unwrap();

    let (case, report) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("CTRIA6 BDF import");
    assert!(!report.blocked_by_unsupported_physics);
    assert_eq!(case.mesh.num_elements(), 2 * n * n);

    let (phys, u) = solve_linear_case(&case, 1);
    let center_gid = gid_of(n, n);
    let center_nid = case.mesh.external_ids.internal_node_id(center_gid).unwrap();
    let w_center = u[phys.dof_layout.node_dof(center_nid, DofKind::Tz).unwrap()];

    // Exact Navier double series for simply-supported square plate
    let d_flex = e_mod * thickness.powi(3) / (12.0 * (1.0 - nu * nu));
    let pi = std::f64::consts::PI;
    let mut w_navier = 0.0;
    for m in (1..=51).step_by(2) {
        for nn in (1..=51).step_by(2) {
            let sign = if ((m + nn) / 2 - 1) % 2 == 0 { 1.0 } else { -1.0 };
            let mf = m as f64;
            let nf = nn as f64;
            let denom = mf * nf * ((mf / a).powi(2) + (nf / a).powi(2)).powi(2);
            w_navier += sign / denom;
        }
    }
    w_navier *= 16.0 * q / (pi.powi(6) * d_flex);

    let rel_err = (w_center - w_navier).abs() / w_navier;
    eprintln!(
        "[GOLDEN 1B] CTRIA6 SS Plate 8x8: w_center = {w_center:.6}, Navier = {w_navier:.6}, rel_err = {:.3}%",
        rel_err * 100.0
    );
    assert!(
        rel_err < 0.02,
        "CTRIA6 SS plate center deflection {w_center:.6} deviates {:.2}% from Navier {w_navier:.6} (limit < 2%)",
        rel_err * 100.0
    );

    // Verify NASTRAN CTRIA6 + Abaqus STRI65 round-trip export/import!
    let (bdf_out, _) = export_deck_string(DeckFormat::NastranBdf, &case, &ExportOptions::default())
        .expect("Export CTRIA6 BDF");
    assert!(bdf_out.contains("CTRIA6"));
    let (inp_out, _) = export_deck_string(DeckFormat::AbaqusInp, &case, &ExportOptions::default())
        .expect("Export STRI65 INP");
    assert!(inp_out.contains("TYPE=STRI65"));
    let (re_inp, _) = import_deck_str(
        DeckFormat::AbaqusInp,
        &inp_out,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Re-import STRI65 INP");
    assert_eq!(re_inp.mesh.num_elements(), 2 * n * n);
}

// ============================================================================
// GOLDEN 2: Offset PBEAM Cantilever (Non-Zero N1/N2 Neutral-Axis Offsets)
// ============================================================================

#[test]
fn golden_2_offset_pbeam_cantilever_exact_analytical() {
    let l = 4.0_f64;
    let e_mod = 200e9_f64;
    let nu = 0.3_f64;
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let area = 0.02_f64;
    let i1 = 8.0e-5_f64;
    let i2 = 4.0e-5_f64;
    let j = 6.0e-5_f64;
    let dy = 0.15_f64; // N1(A) = N1(B)
    let dz = -0.10_f64; // N2(A) = N2(B)

    let fx = 10_000.0_f64;
    let fy = 2_000.0_f64;
    let fz = -1_500.0_f64;

    // NASTRAN BDF with PBEAM carrying non-zero N1(A), N2(A), N1(B), N2(B) (previously Fail-Closed!)
    let bdf = format!(
        "\
SOL 101
CEND
  SPC = 1
  LOAD = 1
BEGIN BULK
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , {l:.6}, 0.0, 0.0
MAT1, 1, {e_mod:.15e}, {g_mod:.15e}, {nu:.15}
PBEAM, 1, 1, {area:.6e}, {i1:.6e}, {i2:.6e}, 0.0, {j:.6e}, 0.0, +P1
+P1, , , , , , , , , +P2
+P2, 0.0, 0.0, , , , , 0.0, 0.0, +P3
+P3, 0.0, 0.0, 0.0, 0.0, {dy:.6}, {dz:.6}, {dy:.6}, {dz:.6}
CBEAM, 1, 1, 1, 2, 0.0, 1.0, 0.0
SPC1, 1, 123456, 1
FORCE, 1, 2, 0, 1.0, {fx:.6}, {fy:.6}, {fz:.6}
ENDDATA
"
    );

    let (case, report) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("PBEAM with non-zero N1/N2 must import cleanly");
    assert!(!report.blocked_by_unsupported_physics);

    let (phys, u) = solve_linear_case(&case, 1);
    let tip = case.mesh.external_ids.internal_node_id(2).unwrap();
    let get = |dk: DofKind| u[phys.dof_layout.node_dof(tip, dk).unwrap()];
    let ux = get(DofKind::Tx);
    let uy = get(DofKind::Ty);
    let uz = get(DofKind::Tz);
    let rx = get(DofKind::Rx);
    let ry = get(DofKind::Ry);
    let rz = get(DofKind::Rz);

    // Exact analytical Euler-Bernoulli shifted-neutral-axis solution:
    // Axial force Fx at reference axis induces eccentricity moments Mz_ecc = +Fx*dy, My_ecc = -Fx*dz.
    // Transverse forces Fy, Fz at reference axis induce eccentricity torque T_ecc = dz*Fy - dy*Fz.
    let mz_ecc = fx * dy;
    let my_ecc = -fx * dz;
    let t_ecc = dz * fy - dy * fz;

    let rz_exact = fy * l * l / (2.0 * e_mod * i1) + mz_ecc * l / (e_mod * i1);
    let ry_exact = -(fz * l * l / (2.0 * e_mod * i2) - my_ecc * l / (e_mod * i2));
    let rx_exact = t_ecc * l / (g_mod * j);

    let uy_na_exact = fy * l.powi(3) / (3.0 * e_mod * i1) + mz_ecc * l * l / (2.0 * e_mod * i1);
    let uz_na_exact = fz * l.powi(3) / (3.0 * e_mod * i2) - my_ecc * l * l / (2.0 * e_mod * i2);
    let ux_na_exact = fx * l / (e_mod * area);

    // Shift back from neutral axis to reference grid axis: u_ref = u_na - theta × [0, dy, dz]
    let ux_exact = ux_na_exact + dy * rz_exact - dz * ry_exact;
    let uy_exact = uy_na_exact + dz * rx_exact;
    let uz_exact = uz_na_exact - dy * rx_exact;

    let pairs = [
        ("ux", ux, ux_exact),
        ("uy", uy, uy_exact),
        ("uz", uz, uz_exact),
        ("rx", rx, rx_exact),
        ("ry", ry, ry_exact),
        ("rz", rz, rz_exact),
    ];
    let mut max_rel_err = 0.0_f64;
    for (name, got, exp) in pairs {
        let rel = (got - exp).abs() / exp.abs().max(1e-12);
        max_rel_err = max_rel_err.max(rel);
        assert!(
            rel < 1e-10,
            "Offset PBEAM tip {name}: got {got:.12e}, exact {exp:.12e}, rel_err = {rel:.3e}"
        );
    }

    // Verify neutral-axis eccentricity bending moments & torque directly via beam_neutral_axis_end_forces!
    let root = case.mesh.external_ids.internal_node_id(1).unwrap();
    let mut u_elem = [0.0; 12];
    for (k, &dk) in [
        DofKind::Tx,
        DofKind::Ty,
        DofKind::Tz,
        DofKind::Rx,
        DofKind::Ry,
        DofKind::Rz,
    ]
    .iter()
    .enumerate()
    {
        u_elem[k] = u[phys.dof_layout.node_dof(root, dk).unwrap()];
        u_elem[6 + k] = u[phys.dof_layout.node_dof(tip, dk).unwrap()];
    }
    let geom = beam_geometry(
        &[[0.0, 0.0, 0.0], [l, 0.0, 0.0]],
        [0.0, 1.0, 0.0],
        [0.0; 3],
        [0.0; 3],
        0,
        0,
        Some(ElemId(0)),
        Some(1),
    )
    .unwrap();
    let props = BeamProperties {
        area,
        i1,
        i2,
        j,
        i12: 0.0,
        k1: None,
        k2: None,
        nsm: 0.0,
        neutral_axis_offset_a: [dy, dz],
        neutral_axis_offset_b: [dy, dz],
    };
    let f_na = beam_neutral_axis_end_forces(&geom, BeamMaterial { e: e_mod, g: g_mod }, props, &u_elem);
    let mz_b_err = (f_na[11] - mz_ecc).abs() / mz_ecc.abs();
    let my_b_err = (f_na[10] - my_ecc).abs() / my_ecc.abs();
    let t_b_err = (f_na[9] - t_ecc).abs() / t_ecc.abs();
    let mz_a_exact = -(fy * l + mz_ecc);
    let mz_a_err = (f_na[5] - mz_a_exact).abs() / mz_a_exact.abs();
    eprintln!(
        "[GOLDEN 2] Offset PBEAM Cantilever: max_disp_rel_err = {max_rel_err:.3e}, Mz_ecc_err = {mz_b_err:.3e}, My_ecc_err = {my_b_err:.3e}, T_ecc_err = {t_b_err:.3e}"
    );
    assert!(mz_b_err < 1e-10);
    assert!(my_b_err < 1e-10);
    assert!(t_b_err < 1e-10);
    assert!(mz_a_err < 1e-10);

    // Verify PBEAM N1/N2 export round-trip!
    let (bdf_rt, _) = export_deck_string(DeckFormat::NastranBdf, &case, &ExportOptions::default())
        .expect("Export offset PBEAM BDF");
    assert!(bdf_rt.contains("PBEAM"));
    let (case_rt, _) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf_rt,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Re-import exported offset PBEAM BDF");
    let prop_rt = case_rt.properties.values().next().unwrap();
    if let SectionSpec::Beam {
        neutral_axis_offset_a,
        neutral_axis_offset_b,
        ..
    } = prop_rt.section
    {
        assert!((neutral_axis_offset_a[0] - dy).abs() < 1e-6);
        assert!((neutral_axis_offset_a[1] - dz).abs() < 1e-6);
        assert!((neutral_axis_offset_b[0] - dy).abs() < 1e-6);
        assert!((neutral_axis_offset_b[1] - dz).abs() < 1e-6);
    } else {
        panic!("Expected SectionSpec::Beam after PBEAM round-trip");
    }
}

// ============================================================================
// GOLDEN 3: SUPORT / SUPORT1 Inertia Relief Free-Free Beam
// ============================================================================

#[test]
fn golden_3_suport_inertia_relief_free_free_beam() {
    let l = 10.0_f64;
    let n_elem = 24usize;
    let e_mod = 200e9_f64;
    let nu = 0.3_f64;
    let g_mod = e_mod / (2.0 * (1.0 + nu));
    let area = 0.01_f64;
    let i1 = 1.0e-4_f64;
    let i2 = 1.0e-4_f64;
    let j = 2.0e-4_f64;
    let rho = 7850.0_f64;
    let p_load = 100.0_f64;

    let center_gid = (n_elem / 2 + 1) as i64;
    let tip_gid = (n_elem + 1) as i64;

    // NASTRAN BDF with TWO independent subcases:
    //   SUBCASE 1 (uses global SUPORT at center): unbalanced center load P at x = L/2
    //   SUBCASE 2 (uses SUPORT1 = 20 at center): unbalanced tip load P at x = L
    let mut bdf = String::new();
    writeln!(bdf, "SOL 101").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "SUBCASE 1").unwrap();
    writeln!(bdf, "  LOAD = 1").unwrap();
    writeln!(bdf, "SUBCASE 2").unwrap();
    writeln!(bdf, "  LOAD = 2").unwrap();
    writeln!(bdf, "  SUPORT1 = 20").unwrap();
    writeln!(bdf, "BEGIN BULK").unwrap();
    writeln!(bdf, "PARAM, COUPMASS, 1").unwrap();
    writeln!(bdf, "PARAM, INREL, -1").unwrap();
    writeln!(bdf, "MAT1, 1, {e_mod:.15e}, {g_mod:.15e}, {nu:.15}, {rho:.6}").unwrap();
    writeln!(bdf, "PBAR, 1, 1, {area:.6e}, {i1:.6e}, {i2:.6e}, {j:.6e}").unwrap();

    for i in 0..=n_elem {
        let x = l * (i as f64) / (n_elem as f64);
        writeln!(bdf, "GRID, {}, , {x:.15e}, 0.0, 0.0", i + 1).unwrap();
    }
    for e in 0..n_elem {
        writeln!(bdf, "CBAR, {}, 1, {}, {}, 0.0, 1.0, 0.0", e + 1, e + 1, e + 2).unwrap();
    }
    // Global SUPORT (all 6 rigid-body DOFs at center node) & named SUPORT1(20) at root node 1
    writeln!(bdf, "SUPORT, {center_gid}, 123456").unwrap();
    writeln!(bdf, "SUPORT1, 20, 1, 123456").unwrap();
    writeln!(bdf, "FORCE, 1, {center_gid}, 0, 1.0, 0.0, {p_load:.6}, 0.0").unwrap();
    writeln!(bdf, "FORCE, 2, {tip_gid}, 0, 1.0, 0.0, {p_load:.6}, 0.0").unwrap();
    writeln!(bdf, "ENDDATA").unwrap();

    let (case, report) = import_deck_str(
        DeckFormat::NastranBdf,
        &bdf,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("SUPORT/SUPORT1 BDF must import cleanly");
    assert!(!report.blocked_by_unsupported_physics);
    assert!(case.has_inertia_relief());
    assert_eq!(case.suport_dofs().len(), 6);
    assert_eq!(case.suport1_set(20).unwrap().dofs.len(), 6);

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    });
    for (&mid, mspec) in &case.materials {
        assembler.register_material(mid, constitutive_model_from_spec(mspec).unwrap());
    }
    let solver = FaerLuSolver::new(FaerLuConfig::default()).expect("FaerLuSolver");

    // --- Subcase 1: Symmetric center load P at x = L/2 ---
    let phys1 = assembler
        .assemble_linear_subcase(&case, 1, VersionChain::new())
        .unwrap();
    let mass = assemble_mass_matrix(&case, &phys1.dof_layout, MatrixStorage::General, true)
        .expect("assemble consistent mass");
    let suport1 = case.suport_dofs();
    let ir1 = solve_inertia_relief(&phys1, &mass, &suport1, &solver, InertiaReliefConfig::default())
        .expect("Inertia relief subcase 1 must succeed");

    // 1. Zero reactions at SUPORT DOFs (both absolute < 1e-10 and relative < 1e-12)
    assert!(
        ir1.max_suport_reaction < 1e-10 && ir1.max_suport_reaction < 1e-12 * p_load,
        "Subcase 1 SUPORT reaction {:.3e} >= 1e-10",
        ir1.max_suport_reaction
    );

    // 2. Exact rigid-body acceleration a_y = P / (rho * A * L)
    let total_mass = rho * area * l;
    let a_y_exact = p_load / total_mass;
    let center_nid = case.mesh.external_ids.internal_node_id(center_gid).unwrap();
    let a_y_num = ir1.rigid_body_acceleration[phys1.dof_layout.node_dof(center_nid, DofKind::Ty).unwrap()];
    let a_rel_err = (a_y_num - a_y_exact).abs() / a_y_exact;
    assert!(
        a_rel_err < 1e-12,
        "Rigid-body acceleration mismatch: got {a_y_num:.12e}, exact {a_y_exact:.12e}"
    );

    // 3. Exact tip deflection relative to center: v(0) = v(L) = -P L^3 / (128 E I)
    let v_tip_exact = -p_load * l.powi(3) / (128.0 * e_mod * i1);
    let tip_nid = case.mesh.external_ids.internal_node_id(tip_gid).unwrap();
    let v_tip_num = ir1.u[phys1.dof_layout.node_dof(tip_nid, DofKind::Ty).unwrap()];
    let v_rel_err = (v_tip_num - v_tip_exact).abs() / v_tip_exact.abs();

    // 4. Exact maximum internal bending moment at center: |M_max| = P L / 8
    //    For a distributed inertia load q_inertia = -M_e a_e, true element end forces satisfy
    //    d'Alembert equilibrium: f_end = K_e u_e + M_e a_e!
    let elem_len = l / (n_elem as f64);
    let props = BeamProperties {
        area,
        i1,
        i2,
        j,
        i12: 0.0,
        k1: None,
        k2: None,
        nsm: 0.0,
        neutral_axis_offset_a: [0.0; 2],
        neutral_axis_offset_b: [0.0; 2],
    };
    let bm = BeamMaterial { e: e_mod, g: g_mod };
    let mut m_max_1 = 0.0_f64;
    for e in 0..n_elem {
        let na = NodeId(e);
        let nb = NodeId(e + 1);
        let mut ue = [0.0; 12];
        let mut ae = [0.0; 12];
        for (k, &dk) in [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ]
        .iter()
        .enumerate()
        {
            let da = phys1.dof_layout.node_dof(na, dk).unwrap();
            let db = phys1.dof_layout.node_dof(nb, dk).unwrap();
            ue[k] = ir1.u[da];
            ue[6 + k] = ir1.u[db];
            ae[k] = ir1.rigid_body_acceleration[da];
            ae[6 + k] = ir1.rigid_body_acceleration[db];
        }
        let geom = beam_geometry(
            &[[e as f64 * elem_len, 0.0, 0.0], [(e + 1) as f64 * elem_len, 0.0, 0.0]],
            [0.0, 1.0, 0.0],
            [0.0; 3],
            [0.0; 3],
            0,
            0,
            None,
            None,
        )
        .unwrap();
        let f_na = beam_neutral_axis_end_forces(&geom, bm, props, &ue);
        let me = plugin_fem::mass::beam_local_mass(elem_len, rho, props, 1.0, true);
        let mut f_true = f_na;
        for r in 0..12 {
            for c in 0..12 {
                f_true[r] += me[r][c] * ae[c];
            }
        }
        m_max_1 = m_max_1.max(f_true[5].abs()).max(f_true[11].abs());
    }
    let m_exact_1 = p_load * l / 8.0;
    let m1_rel_err = (m_max_1 - m_exact_1).abs() / m_exact_1;
    assert!(
        v_rel_err < 1e-10,
        "Center-loaded free-free beam tip deflection error {v_rel_err:.3e}"
    );
    assert!(
        m1_rel_err < 1e-10,
        "Center-loaded free-free beam max bending moment {m_max_1:.4} vs exact {m_exact_1:.4} (err {m1_rel_err:.3e})"
    );

    // --- Subcase 2: Asymmetric tip load P at x = L using SUPORT1 = 20 ---
    let phys2 = assembler
        .assemble_linear_subcase(&case, 2, VersionChain::new())
        .unwrap();
    let suport_sc2 = case.suport1_set(20).unwrap().dofs;
    let ir2 = solve_inertia_relief(&phys2, &mass, &suport_sc2, &solver, InertiaReliefConfig::default())
        .expect("Inertia relief subcase 2 must succeed");

    assert!(
        ir2.max_suport_reaction < 1e-10 && ir2.max_suport_reaction < 1e-12 * p_load,
        "Subcase 2 SUPORT1 reaction {:.3e} >= 1e-10",
        ir2.max_suport_reaction
    );
    // Exact angular acceleration alpha_z = 6 P / (m L^2)
    let alpha_z_exact = 6.0 * p_load / (total_mass * l);
    let root_nid = NodeId(0);
    let alpha_z_num = ir2.rigid_body_acceleration[phys2.dof_layout.node_dof(root_nid, DofKind::Rz).unwrap()];
    let alpha_err = (alpha_z_num - alpha_z_exact).abs() / alpha_z_exact;
    assert!(
        alpha_err < 1e-10,
        "Tip-loaded angular acceleration got {alpha_z_num:.12e}, exact {alpha_z_exact:.12e}"
    );

    // Exact maximum bending moment M_max = (4/27) P L at x = (2/3) L (node 16 for n_elem = 24!)
    let mut m_max_2 = 0.0_f64;
    for e in 0..n_elem {
        let na = NodeId(e);
        let nb = NodeId(e + 1);
        let mut ue = [0.0; 12];
        let mut ae = [0.0; 12];
        for (k, &dk) in [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ]
        .iter()
        .enumerate()
        {
            let da = phys2.dof_layout.node_dof(na, dk).unwrap();
            let db = phys2.dof_layout.node_dof(nb, dk).unwrap();
            ue[k] = ir2.u[da];
            ue[6 + k] = ir2.u[db];
            ae[k] = ir2.rigid_body_acceleration[da];
            ae[6 + k] = ir2.rigid_body_acceleration[db];
        }
        let geom = beam_geometry(
            &[[e as f64 * elem_len, 0.0, 0.0], [(e + 1) as f64 * elem_len, 0.0, 0.0]],
            [0.0, 1.0, 0.0],
            [0.0; 3],
            [0.0; 3],
            0,
            0,
            None,
            None,
        )
        .unwrap();
        let f_na = beam_neutral_axis_end_forces(&geom, bm, props, &ue);
        let me = plugin_fem::mass::beam_local_mass(elem_len, rho, props, 1.0, true);
        let mut f_true = f_na;
        for r in 0..12 {
            for c in 0..12 {
                f_true[r] += me[r][c] * ae[c];
            }
        }
        m_max_2 = m_max_2.max(f_true[5].abs()).max(f_true[11].abs());
    }
    let m_exact_2 = (4.0 / 27.0) * p_load * l;
    let m2_rel_err = (m_max_2 - m_exact_2).abs() / m_exact_2;
    eprintln!(
        "[GOLDEN 3] SUPORT Inertia Relief: R_suport1={:.3e}, R_suport2={:.3e}, v_tip_err={v_rel_err:.3e}, M1_err={m1_rel_err:.3e}, M2_err={m2_rel_err:.3e}",
        ir1.max_suport_reaction, ir2.max_suport_reaction
    );
    assert!(
        m2_rel_err < 1e-10,
        "Tip-loaded free-free beam max bending moment {m_max_2:.4} vs exact {m_exact_2:.4} (err {m2_rel_err:.3e})"
    );
}

// ============================================================================
// GOLDEN 4: Dissimilar-Mesh *TIE Patch Test (3D Hex8 + 2D Quad4 via Abaqus .inp)
// ============================================================================

#[test]
fn golden_4_dissimilar_mesh_tie_patch_test_hex8_and_quad4() {
    // Build a 3D Hex8 Abaqus .inp with TWO non-conforming blocks tied across x = 1.0:
    //   Coarse block (master): x in [0, 1], y in [0, 1], z in [0, 1], 1 x 2 x 2 Hex8 (4 elems)
    //   Refined block (slave): x in [1, 2], y in [0, 1], z in [0, 1], 1 x 3 x 3 Hex8 (9 elems)
    // Uniaxial tension sigma_xx = 100.0 on x = 2.0, Poisson-free supports on x = 0.
    let e_mod = 210e3_f64;
    let nu = 0.3_f64;
    let sigma0 = 100.0_f64;

    let mut inp = String::new();
    writeln!(inp, "*HEADING").unwrap();
    writeln!(inp, "Dissimilar Hex8 *TIE Patch Test").unwrap();
    writeln!(inp, "*NODE").unwrap();

    // Coarse mesh nodes: nx=1, ny=2, nz=2 -> 2*3*3 = 18 nodes (IDs 1..=18)
    let c_nid = |ix: usize, iy: usize, iz: usize| -> i64 { (iz * 6 + iy * 2 + ix + 1) as i64 };
    for iz in 0..=2 {
        for iy in 0..=2 {
            for ix in 0..=1 {
                let id = c_nid(ix, iy, iz);
                let x = ix as f64;
                let y = (iy as f64) / 2.0;
                let z = (iz as f64) / 2.0;
                writeln!(inp, "{id}, {x:.12e}, {y:.12e}, {z:.12e}").unwrap();
            }
        }
    }

    // Refined mesh nodes: nx=1, ny=3, nz=3 -> 2*4*4 = 32 nodes (IDs 101..=132)
    let f_nid = |ix: usize, iy: usize, iz: usize| -> i64 { (100 + iz * 8 + iy * 2 + ix + 1) as i64 };
    for iz in 0..=3 {
        for iy in 0..=3 {
            for ix in 0..=1 {
                let id = f_nid(ix, iy, iz);
                let x = 1.0 + (ix as f64);
                let y = (iy as f64) / 3.0;
                let z = (iz as f64) / 3.0;
                writeln!(inp, "{id}, {x:.12e}, {y:.12e}, {z:.12e}").unwrap();
            }
        }
    }

    writeln!(inp, "*ELEMENT, TYPE=C3D8, ELSET=ALL_SOLID").unwrap();
    let mut eid = 1i64;
    let mut master_eids = Vec::new();
    for iz in 0..2 {
        for iy in 0..2 {
            // Canonical VTK/Abaqus Hex8 ordering: bottom CCW (z=iz), top CCW (z=iz+1)
            let n0 = c_nid(0, iy, iz);
            let n1 = c_nid(1, iy, iz);
            let n2 = c_nid(1, iy + 1, iz);
            let n3 = c_nid(0, iy + 1, iz);
            let n4 = c_nid(0, iy, iz + 1);
            let n5 = c_nid(1, iy, iz + 1);
            let n6 = c_nid(1, iy + 1, iz + 1);
            let n7 = c_nid(0, iy + 1, iz + 1);
            writeln!(inp, "{eid}, {n0}, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, {n7}").unwrap();
            master_eids.push(eid);
            eid += 1;
        }
    }
    let mut slave_eids = Vec::new();
    for iz in 0..3 {
        for iy in 0..3 {
            let n0 = f_nid(0, iy, iz);
            let n1 = f_nid(1, iy, iz);
            let n2 = f_nid(1, iy + 1, iz);
            let n3 = f_nid(0, iy + 1, iz);
            let n4 = f_nid(0, iy, iz + 1);
            let n5 = f_nid(1, iy, iz + 1);
            let n6 = f_nid(1, iy + 1, iz + 1);
            let n7 = f_nid(0, iy + 1, iz + 1);
            writeln!(inp, "{eid}, {n0}, {n1}, {n2}, {n3}, {n4}, {n5}, {n6}, {n7}").unwrap();
            slave_eids.push(eid);
            eid += 1;
        }
    }

    // Element sets and surfaces:
    // For Hex8 VTK canonical faces:
    //   face 0 (S1): [0,3,2,1] (z-)
    //   face 1 (S2): [4,5,6,7] (z+)
    //   face 2 (S3): [0,1,5,4] (y-)
    //   face 3 (S4): [1,2,6,5] (x+) -> Master interface face on coarse block, loaded face on fine block!
    //   face 4 (S5): [2,3,7,6] (y+)
    //   face 5 (S6): [3,0,4,7] (x-) -> Slave interface face on fine block!
    writeln!(inp, "*ELSET, ELSET=COARSE_EL").unwrap();
    writeln!(
        inp,
        "{}",
        master_eids.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(", ")
    )
    .unwrap();
    writeln!(inp, "*ELSET, ELSET=FINE_EL").unwrap();
    writeln!(
        inp,
        "{}",
        slave_eids.iter().map(|e| e.to_string()).collect::<Vec<_>>().join(", ")
    )
    .unwrap();

    writeln!(inp, "*SURFACE, NAME=MASTER_SURF, TYPE=ELEMENT").unwrap();
    writeln!(inp, "COARSE_EL, S4").unwrap();
    writeln!(inp, "*SURFACE, NAME=SLAVE_SURF, TYPE=ELEMENT").unwrap();
    writeln!(inp, "FINE_EL, S6").unwrap();

    // Surface-to-surface *TIE card!
    writeln!(inp, "*TIE, NAME=PATCH_TIE, POSITION TOLERANCE=1.0E-6").unwrap();
    writeln!(inp, "SLAVE_SURF, MASTER_SURF").unwrap();

    // Boundary node sets (Poisson-free uniaxial supports on coarse block)
    writeln!(inp, "*NSET, NSET=FIX_X").unwrap();
    let fix_x: Vec<String> = (0..=2)
        .flat_map(|iz| (0..=2).map(move |iy| c_nid(0, iy, iz).to_string()))
        .collect();
    writeln!(inp, "{}", fix_x.join(", ")).unwrap();
    writeln!(inp, "*NSET, NSET=FIX_Y").unwrap();
    writeln!(inp, "{}, {}, {}", c_nid(0, 0, 0), c_nid(0, 0, 1), c_nid(0, 0, 2)).unwrap();
    writeln!(inp, "*NSET, NSET=FIX_Z").unwrap();
    writeln!(inp, "{}, {}, {}", c_nid(0, 0, 0), c_nid(0, 1, 0), c_nid(0, 2, 0)).unwrap();

    writeln!(inp, "*MATERIAL, NAME=STEEL").unwrap();
    writeln!(inp, "*ELASTIC").unwrap();
    writeln!(inp, "{e_mod:.6e}, {nu:.6}").unwrap();
    writeln!(inp, "*SOLID SECTION, ELSET=ALL_SOLID, MATERIAL=STEEL").unwrap();
    writeln!(inp, "*STEP").unwrap();
    writeln!(inp, "*STATIC").unwrap();
    writeln!(inp, "*BOUNDARY").unwrap();
    writeln!(inp, "FIX_X, 1, 1, 0.0").unwrap();
    writeln!(inp, "FIX_Y, 2, 2, 0.0").unwrap();
    writeln!(inp, "FIX_Z, 3, 3, 0.0").unwrap();
    writeln!(inp, "*DLOAD").unwrap();
    // Abaqus positive pressure acts inward; negative pressure (-sigma0) applies outward tension +sigma0 on x+ (P4)!
    writeln!(inp, "FINE_EL, P4, {:.6}", -sigma0).unwrap();
    writeln!(inp, "*END STEP").unwrap();

    let (mut case, report) = import_deck_str(
        DeckFormat::AbaqusInp,
        &inp,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Abaqus *TIE .inp must import cleanly");
    assert!(!report.blocked_by_unsupported_physics);

    let ties = case.tie_specs();
    assert_eq!(ties.len(), 1);
    assert_eq!(ties[0].name, "PATCH_TIE");
    assert_eq!(ties[0].slave_nodes.len(), 16);

    // Expand *TIE into exact shape-function-weighted InternalMpc rows using KdTree3D TieConstraintBuilder!
    let tie_builder = TieConstraintBuilder::new();
    let cset = case.constraint_sets.values_mut().next().unwrap();
    let tie_out = tie_builder
        .append_to_constraint_set(&case.mesh, &ties[0], cset)
        .expect("TieConstraintBuilder must succeed");
    assert_eq!(tie_out.untied_slaves.len(), 0);
    assert_eq!(tie_out.projections.len(), 16);
    assert!(tie_out.max_projection_distance < 1e-14);
    assert_eq!(tie_out.rows.len(), 16 * 3); // 16 slave nodes x 3 DOFs

    // Convert SequentialSteps to IndependentCases(1) for solve_linear_case helper
    let step_lid = match &case.analysis {
        AnalysisSequence::SequentialSteps(steps) => steps[0].load_set_id,
        _ => Some(1),
    };
    let step_cid = match &case.analysis {
        AnalysisSequence::SequentialSteps(steps) => steps[0].constraint_set_id,
        _ => Some(1),
    };
    case.analysis = AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
        id: 1,
        name: "TIE_PATCH".to_string(),
        load_set_id: step_lid,
        constraint_set_id: step_cid,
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
    }]);

    let (phys, u) = solve_linear_case(&case, 1);

    // Verify exact linear displacement field everywhere across BOTH coarse and refined meshes!
    let exx_exact = sigma0 / e_mod;
    let eyy_exact = -nu * exx_exact;
    let ezz_exact = -nu * exx_exact;

    let mut max_u_err = 0.0_f64;
    for nid in 0..case.mesh.num_nodes() {
        let [x, y, z] = case.mesh.coords[nid];
        let ux = u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()];
        let uy = u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()];
        let uz = u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Tz).unwrap()];
        max_u_err = max_u_err
            .max((ux - exx_exact * x).abs())
            .max((uy - eyy_exact * y).abs())
            .max((uz - ezz_exact * z).abs());
    }

    // Recover Gauss-point stresses & strains across all 13 Hex8 elements (104 Gauss points)
    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    });
    assembler.register_material(MaterialId(1), Arc::new(Elastic::try_new(e_mod, nu).unwrap()));
    let rec = assembler
        .compute_internal_forces(&case, &phys, &u)
        .expect("compute_internal_forces");

    let mut max_sig_err = 0.0_f64;
    let mut max_eps_err = 0.0_f64;
    for blk in &rec.blocks {
        for sig in &blk.stresses {
            max_sig_err = max_sig_err
                .max((sig.0[0] - sigma0).abs() / sigma0)
                .max(sig.0[1].abs() / sigma0)
                .max(sig.0[2].abs() / sigma0)
                .max(sig.0[3].abs() / sigma0)
                .max(sig.0[4].abs() / sigma0)
                .max(sig.0[5].abs() / sigma0);
        }
        for eps in &blk.strains {
            max_eps_err = max_eps_err
                .max((eps.0[0] - exx_exact).abs() / exx_exact)
                .max((eps.0[1] - eyy_exact).abs() / exx_exact)
                .max((eps.0[2] - ezz_exact).abs() / exx_exact)
                .max(eps.0[3].abs() / exx_exact)
                .max(eps.0[4].abs() / exx_exact)
                .max(eps.0[5].abs() / exx_exact);
        }
    }

    eprintln!(
        "[GOLDEN 4] Dissimilar Hex8 *TIE Patch Test: max_u_err = {max_u_err:.3e}, max_sig_rel_err = {max_sig_err:.3e}, max_eps_rel_err = {max_eps_err:.3e}"
    );
    assert!(
        max_u_err < 1e-11,
        "Hex8 *TIE patch displacement error {max_u_err:.3e} >= 1e-11"
    );
    assert!(
        max_sig_err < 1e-11,
        "Hex8 *TIE patch stress error {max_sig_err:.3e} >= 1e-11"
    );
    assert!(
        max_eps_err < 1e-11,
        "Hex8 *TIE patch strain error {max_eps_err:.3e} >= 1e-11"
    );

    // --- Part B: 2D Plane-Stress Quad4 Dissimilar-Mesh *TIE Patch Test (1x2 coarse tied to 1x3 fine) ---
    let mut inp2d = String::new();
    writeln!(inp2d, "*HEADING").unwrap();
    writeln!(inp2d, "Dissimilar Quad4 *TIE Patch Test").unwrap();
    writeln!(inp2d, "*NODE").unwrap();
    let c2 = |ix: usize, iy: usize| -> i64 { (iy * 2 + ix + 1) as i64 };
    for iy in 0..=2 {
        for ix in 0..=1 {
            writeln!(inp2d, "{}, {:.12e}, {:.12e}, 0.0", c2(ix, iy), ix as f64, (iy as f64) / 2.0).unwrap();
        }
    }
    let f2 = |ix: usize, iy: usize| -> i64 { (100 + iy * 2 + ix + 1) as i64 };
    for iy in 0..=3 {
        for ix in 0..=1 {
            writeln!(inp2d, "{}, {:.12e}, {:.12e}, 0.0", f2(ix, iy), 1.0 + ix as f64, (iy as f64) / 3.0).unwrap();
        }
    }
    writeln!(inp2d, "*ELEMENT, TYPE=CPS4, ELSET=ALL_2D").unwrap();
    let mut e2 = 1i64;
    for iy in 0..2 {
        writeln!(inp2d, "{e2}, {}, {}, {}, {}", c2(0, iy), c2(1, iy), c2(1, iy + 1), c2(0, iy + 1)).unwrap();
        e2 += 1;
    }
    for iy in 0..3 {
        writeln!(inp2d, "{e2}, {}, {}, {}, {}", f2(0, iy), f2(1, iy), f2(1, iy + 1), f2(0, iy + 1)).unwrap();
        e2 += 1;
    }
    writeln!(inp2d, "*ELSET, ELSET=C2_EL").unwrap();
    writeln!(inp2d, "1, 2").unwrap();
    writeln!(inp2d, "*ELSET, ELSET=F2_EL").unwrap();
    writeln!(inp2d, "3, 4, 5").unwrap();
    // Canonical Quad4 edges: S1=(0,1) y-, S2=(1,2) x+, S3=(2,3) y+, S4=(3,0) x-
    writeln!(inp2d, "*SURFACE, NAME=M2_SURF, TYPE=ELEMENT").unwrap();
    writeln!(inp2d, "C2_EL, S2").unwrap();
    writeln!(inp2d, "*SURFACE, NAME=S2_SURF, TYPE=ELEMENT").unwrap();
    writeln!(inp2d, "F2_EL, S4").unwrap();
    writeln!(inp2d, "*TIE, NAME=TIE_2D, POSITION TOLERANCE=1.0E-6").unwrap();
    writeln!(inp2d, "S2_SURF, M2_SURF").unwrap();
    writeln!(inp2d, "*NSET, NSET=FIX_X2").unwrap();
    writeln!(inp2d, "{}, {}, {}", c2(0, 0), c2(0, 1), c2(0, 2)).unwrap();
    writeln!(inp2d, "*NSET, NSET=FIX_Y2").unwrap();
    writeln!(inp2d, "{}", c2(0, 0)).unwrap();
    writeln!(inp2d, "*MATERIAL, NAME=STEEL").unwrap();
    writeln!(inp2d, "*ELASTIC").unwrap();
    writeln!(inp2d, "{e_mod:.6e}, {nu:.6}").unwrap();
    writeln!(inp2d, "*SOLID SECTION, ELSET=ALL_2D, MATERIAL=STEEL").unwrap();
    writeln!(inp2d, "1.0").unwrap();
    writeln!(inp2d, "*STEP").unwrap();
    writeln!(inp2d, "*STATIC").unwrap();
    writeln!(inp2d, "*BOUNDARY").unwrap();
    writeln!(inp2d, "FIX_X2, 1, 1, 0.0").unwrap();
    writeln!(inp2d, "FIX_Y2, 2, 2, 0.0").unwrap();
    writeln!(inp2d, "*DLOAD").unwrap();
    writeln!(inp2d, "F2_EL, P2, {:.6}", -sigma0).unwrap();
    writeln!(inp2d, "*END STEP").unwrap();

    let (mut case2, report2) = import_deck_str(
        DeckFormat::AbaqusInp,
        &inp2d,
        &ImportOptions {
            fail_on_unsupported_physics: true,
            ..ImportOptions::default()
        },
    )
    .expect("Abaqus 2D Quad4 *TIE .inp import");
    assert!(!report2.blocked_by_unsupported_physics);
    let ties2 = case2.tie_specs();
    assert_eq!(ties2.len(), 1);
    let cset2 = case2.constraint_sets.values_mut().next().unwrap();
    let tie_out2 = tie_builder
        .append_to_constraint_set(&case2.mesh, &ties2[0], cset2)
        .expect("2D Quad4 TieConstraintBuilder");
    assert_eq!(tie_out2.untied_slaves.len(), 0);
    let (s2_lid, s2_cid) = match &case2.analysis {
        AnalysisSequence::SequentialSteps(steps) => (steps[0].load_set_id, steps[0].constraint_set_id),
        _ => (Some(1), Some(1)),
    };
    case2.analysis = AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
        id: 1,
        name: "TIE_2D_PATCH".to_string(),
        load_set_id: s2_lid,
        constraint_set_id: s2_cid,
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
    }]);
    let (phys2, u2) = solve_linear_case(&case2, 1);
    let mut max_u2_err = 0.0_f64;
    for nid in 0..case2.mesh.num_nodes() {
        let [x, y, _] = case2.mesh.coords[nid];
        let ux = u2[phys2.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()];
        let uy = u2[phys2.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()];
        max_u2_err = max_u2_err
            .max((ux - exx_exact * x).abs())
            .max((uy - eyy_exact * y).abs());
    }
    let rec2 = assembler
        .compute_internal_forces(&case2, &phys2, &u2)
        .expect("compute_internal_forces 2D");
    let mut max_sig2_err = 0.0_f64;
    for blk in &rec2.blocks {
        for sig in &blk.stresses {
            max_sig2_err = max_sig2_err
                .max((sig.0[0] - sigma0).abs() / sigma0)
                .max(sig.0[1].abs() / sigma0)
                .max(sig.0[3].abs() / sigma0);
        }
    }
    eprintln!(
        "[GOLDEN 4B] Dissimilar Quad4 *TIE Patch Test: max_u_err = {max_u2_err:.3e}, max_sig_rel_err = {max_sig2_err:.3e}"
    );
    assert!(max_u2_err < 1e-11, "Quad4 *TIE patch displacement error {max_u2_err:.3e}");
    assert!(max_sig2_err < 1e-11, "Quad4 *TIE patch stress error {max_sig2_err:.3e}");
}

// ============================================================================
// GOLDEN 5: Von Mises Shallow Two-Bar Truss Snap-Through (Crisfield Riks Arc-Length)
// ============================================================================

#[test]
fn golden_5_von_mises_shallow_truss_snap_through_riks_arc_length() {
    // Classic Von Mises shallow symmetric two-bar truss:
    //   Supports pinned at (-a, 0, 0) and (+a, 0, 0); apex at (0, h, 0)
    //   a = 10.0, h = 1.0 => L0 = sqrt(101), E = 1.0e6, A = 1.0
    //   Exact Total Lagrangian (Green-Lagrange strain + SVK S = E * E_GL) load-deflection curve:
    //     P(delta) = (E A / L0^3) * delta * (2h - delta) * (h - delta)
    //   Upper limit point: delta_1 = h * (1 - 1/sqrt(3)) ≈ 0.42265, P_cr = (2 / (3*sqrt(3))) E A h^3 / L0^3
    //   Unstable zero crossing: delta = h = 1.0, P = 0
    //   Lower limit point: delta_2 = h * (1 + 1/sqrt(3)) ≈ 1.57735, P = -P_cr
    //   Second stable branch: delta > 2h = 2.0, P > 0 rising!
    let a = 10.0_f64;
    let h = 1.0_f64;
    let l0 = (a * a + h * h).sqrt();
    let e_mod = 1.0e6_f64;
    let area = 1.0_f64;

    let p_exact = |delta: f64| -> f64 {
        (e_mod * area / l0.powi(3)) * delta * (2.0 * h - delta) * (h - delta)
    };
    let p_cr = (2.0 / (3.0 * 3.0_f64.sqrt())) * (e_mod * area * h.powi(3) / l0.powi(3));

    // Build CaseIR with 2 Line2 Rod elements
    let mut block = ElementBlock::new(CellType::Line2, PropertyId(1));
    block.push_element(ElemId(0), &[NodeId(0), NodeId(2)]).unwrap();
    block.push_element(ElemId(1), &[NodeId(1), NodeId(2)]).unwrap();

    let mesh = MeshIR {
        coords: vec![[-a, 0.0, 0.0], [a, 0.0, 0.0], [0.0, h, 0.0]],
        blocks: vec![block],
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        groups: Vec::new(),
        external_ids: ExternalIdMap::default(),
        units_tag: None,
    };

    let mut materials = BTreeMap::new();
    materials.insert(
        MaterialId(1),
        MaterialSpec {
            id: MaterialId(1),
            name: "steel_rod".to_string(),
            model_plugin_id: "mat.elastic".to_string(),
            params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), 0.3)]),
            aliases: vec![],
        },
    );
    let mut properties = BTreeMap::new();
    properties.insert(
        PropertyId(1),
        PropertySpec {
            id: PropertyId(1),
            name: "truss_bar".to_string(),
            material_id: MaterialId(1),
            section: SectionSpec::rod(area, 0.0, 0.0, 0.0),
            aliases: vec![],
        },
    );

    let mut cset = ConstraintSet::new(1, "pins");
    let mut cid = 1u32;
    for nid in [NodeId(0), NodeId(1)] {
        for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            cset.add_spc(ConstraintId(cid), nid, dk, 0.0);
            cid += 1;
        }
    }
    // Restrain apex out-of-plane Tz = 0 (keep Tx and Ty free!)
    cset.add_spc(ConstraintId(cid), NodeId(2), DofKind::Tz, 0.0);

    // Reference downward load at apex: P_ref = p_cr (so lambda = P / P_cr reaches +1.0 at peak and -1.0 at valley!)
    let mut load_set = LoadSet::default();
    load_set.id = 1;
    load_set.name = "apex_down".to_string();
    load_set.nodal_loads.push(NodalLoad {
        node: NodeId(2),
        dof: DofKind::Ty,
        value: -p_cr,
    });

    let case = CaseIR {
        name: "von_mises_truss_snap_through".to_string(),
        mesh: Arc::new(mesh),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, load_set)]),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "SNAP".to_string(),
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
        sol_type: fem_ir::SolutionType::NonlinearStatic106,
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
        nlgeom: true,
        contact_pairs: Vec::new(),
    };

    let dof_layout = FemAssembler::build_dof_layout_for_case(&case, Some(&case.constraint_sets[&1]))
        .expect("build_dof_layout");
    let n_dofs = dof_layout.num_dofs();
    let mut f_ref = vec![0.0; n_dofs];
    let apex_ty = dof_layout.node_dof(NodeId(2), DofKind::Ty).unwrap();
    f_ref[apex_ty] = -p_cr;

    let mut fixed = Vec::new();
    for nid in [NodeId(0), NodeId(1)] {
        for dk in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            fixed.push(dof_layout.node_dof(nid, dk).unwrap());
        }
    }
    fixed.push(dof_layout.node_dof(NodeId(2), DofKind::Tz).unwrap());

    let finite_models = BTreeMap::new();
    let evaluator = TotalLagrangianEvaluator {
        case: &case,
        dof_layout: &dof_layout,
        finite_models: &finite_models,
        storage: MatrixStorage::General,
    };

    // Scale psi so load term and displacement term are O(1) balanced: psi = 0.25 / p_cr
    let arc_solver = ArcLengthSolver::new(ArcLengthConfig {
        initial_arc_length: 0.08,
        min_arc_length: 1e-5,
        max_arc_length: 0.12,
        psi: 0.25 / p_cr,
        max_steps: 60,
        max_iters_per_step: 25,
        desired_iters: 4,
        max_cutbacks: 10,
        residual_tol: 1e-11,
        initial_sign: 1.0,
        target_lambda: None,
        max_disp_norm: Some(2.35 * h),
        max_total_arc_length: None,
    });
    let linear_solver = FaerLuSolver::new(FaerLuConfig::default()).expect("FaerLuSolver");

    let res = arc_solver
        .solve(&evaluator, &f_ref, &fixed, &linear_solver)
        .expect("Crisfield Riks ArcLengthSolver must trace full snap-through path");

    // Verify traversal past BOTH upper and lower limit points onto the second stable branch!
    assert!(
        res.limit_points_crossed >= 2,
        "Expected >= 2 limit points crossed (upper peak + lower valley), got {}",
        res.limit_points_crossed
    );

    let mut max_p_rel_err = 0.0_f64;
    let mut peak_lambda = f64::NEG_INFINITY;
    let mut valley_lambda = f64::INFINITY;
    let mut reached_second_stable_branch = false;

    for st in &res.steps {
        let delta = -st.u[apex_ty];
        let p_num = st.lambda * p_cr;
        let p_ana = p_exact(delta);
        let rel_err = (p_num - p_ana).abs() / p_cr;
        max_p_rel_err = max_p_rel_err.max(rel_err);
        peak_lambda = peak_lambda.max(st.lambda);
        valley_lambda = valley_lambda.min(st.lambda);
        if delta > 2.1 * h && st.lambda > 0.5 {
            reached_second_stable_branch = true;
        }
        assert!(
            rel_err < 1e-6,
            "Step {}: delta={delta:.6}, P_num={p_num:.6}, P_exact={p_ana:.6}, rel_err={rel_err:.3e}",
            st.step
        );
    }

    let final_delta = -res.steps.last().unwrap().u[apex_ty];
    eprintln!(
        "[GOLDEN 5] Von Mises Truss Riks Arc-Length: steps={}, limit_pts={}, peak_lam={peak_lambda:.6}, valley_lam={valley_lambda:.6}, final_delta={final_delta:.4}, max_P_rel_err={max_p_rel_err:.3e}, max_res={:.3e}",
        res.steps.len(),
        res.limit_points_crossed,
        res.max_relative_residual
    );
    assert!(peak_lambda > 0.98, "Must reach upper limit point lambda ≈ 1.0 (got {peak_lambda})");
    assert!(valley_lambda < -0.98, "Must traverse softening branch to lower limit point lambda ≈ -1.0 (got {valley_lambda})");
    assert!(
        reached_second_stable_branch,
        "Must climb onto the second stable branch (delta > 2.1 h, lambda > 0.5)"
    );
    assert!(res.max_relative_residual < 1e-10);
}
