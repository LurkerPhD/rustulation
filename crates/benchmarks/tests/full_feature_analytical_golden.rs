//! Fast, deterministic, self-contained golden integration test suite enforcing strict
//! quantitative numerical thresholds on all 11 newly added analytical & commercial
//! verification benchmarks (mirroring `ex31` .. `ex34`):
//!
//! 1. `golden_cyclic_thin_ring_blevins_and_sol144_sol145_goland`
//!    - 16-sector thin circular ring (`Hex20`) cyclic modes `k = 2, 3, 4` vs Blevins (1979) / Love (`< 0.5%`)
//!    - SOL 144 static divergence & elastic lift amplification across `q/q_D ∈ [0.05, 0.85]` (`< 1e-12`) + `SPLINE1` IPS (`< 1e-12`)
//!    - SOL 145 Goland (1945) heavy wing Hassig `p-k` flutter (`V_f` within `1%` of `137.2 m/s`, `f_f` within `3%` of `11.2 Hz`)
//! 2. `golden_hertz_2d_contact_and_simcenter_cards`
//!    - 2D Hertzian elastic cylinder on rigid flat half-space (`R=1, E=1000, nu=0.3, F_total=8.0`):
//!      `p0_rel_err < 1%`, `a_rel_err < 1%`, `profile_l2_rel_err < 1.5%`, `force_balance_err < 1e-10`, `max_penetration < 1e-6`
//!    - Simcenter NX Nastran `BGSET`/`BGADD`/`BGPARM`/`BSURFS` glue (`< 1e-12`) + `BCSET`/`BCTADD`/`BCTPARM`/`BLSEG` contact card recognition & solve
//! 3. `golden_fvm_rans_wall_law_turbulence_and_vof_young_laplace`
//!    - `wall_law_u_plus` across `y+ ∈ [0.5, 500]` (`< 1e-12`)
//!    - Standard `k-ε` & Menter `k-ω SST` 2D channel: positive finite fields, top/bottom symmetry `< 1e-10`,
//!      log-layer equilibrium `nu_t/nu` within `15%` of `kappa * y+`, Bradshaw limiter (`max_nu_t_sst < max_nu_t_ke`)
//!    - VOF Young–Laplace curvature across 4 radii `R ∈ [0.16, 0.20, 0.25, 0.30]` (`kappa` `< 1%`, `Δp` `< 1%`)
//!      + 40-step solid-body vortex droplet rotation (`vol_rel_err < 1e-12`, `0 <= alpha <= 1`, centroid err `< 0.5 * dx`)
//! 4. `golden_sol400_duffing_convergence_and_coupled_thermo_plastic_adiabatic`
//!    - SOL 400 Generalized-α (`rho_inf = 1.0` & `0.8`) hardening Duffing oscillator:
//!      empirical 2nd-order convergence `p ∈ [1.95, 2.05]`, period err `< 1e-3`, JSON checkpoint restart diff `< 1e-12`
//!    - Adiabatic (`alpha = 0`) & two-way coupled (`alpha = 1.2e-5`) Taylor–Quinney thermo-plastic 3D `Hex8` bar:
//!      `ΔT` rel err `< 0.5%`, `sigma_xx` rel err `< 1e-4`
//! 5. `golden_drucker_prager_clt_cohesive_dcb_and_c99_jit_fem`
//!    - Drucker–Prager associated & non-associated confined triaxial compression:
//!      yield residual `< 1e-12`, plastic slope `E_ep` rel err `< 1e-10`
//!    - `[0/90/0]` `PCOMP`/`MAT8` symmetric cross-ply laminate bending (`< 1%`) & uniaxial tension (`< 1e-12`) vs exact CLT
//!    - `BilinearCohesiveLaw` fracture energy `∫ t dδ` vs `G_Ic` (`< 1e-4`), secant unloading / Signorini closure exact,
//!      and Mode-I DCB Williams propagation envelope (`mean_rel_err < 2%`)
//!    - `#[cfg(unix)]` C99 quasi-JIT (`compile_and_load_c99_constitutive`) warm cache hit + batch stress `< 1e-12`,
//!      tangent `< 1e-8`, and end-to-end 3D `Hex8` FEM solve `< 1e-11`

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use continuum::interface::BilinearCohesiveLaw;
use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, MaterialSpec, Stress,
};
use control::{
    run_sol101, ControlSession, LinearSolverChoice, Sol106Config, SolverCache, SubcaseSolveConfig,
};
use deck::{import_deck_str, DeckFormat, DeckImporter, ImportOptions, NastranImporter};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintRowKind, ConstraintSet,
    ConstraintTerm, ContactFormulation, ContactPairSpec, ContactSurfaceSpec, DofKind, ElemId,
    ElementBlock, ExternalIdMap, IndependentLoadCase, LinearConstraintRow, LoadSet, MaterialId,
    MeshIR, NodalLoad, NodeId, PropertyId, PropertySpec, SectionSpec, SolutionType,
    ThermalBoundarySet,
};
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::Symmetry;
use kernel::session::CancellationToken;
use kernel::telemetry::KernelResult;
use kits::algebra::LinearSolver;
use plugin_fem::{
    apply_thermal_field_to_structural_case, assemble_mass_matrix, build_cyclic_sector_system,
    build_infinite_plate_spline, detect_cyclic_boundary_pairs, expand_cyclic_vector_to_sector,
    solve_coupled_thermo_mechanical, solve_sol144_static_aeroelastic, solve_sol145_pk_flutter,
    typical_section_analytical_divergence, AeroStripWing, CoupledThermoMechConfig,
    CyclicSymmetrySpec, ExtraNeumannLoads, FemAssembler, FemAssemblyConfig, FemMaterialState,
    GeneralizedAlphaParams, NonlinearDynamicCheckpoint, NonlinearDynamicEvaluator,
    NonlinearDynamicsConfig, NonlinearDynamicsSolver, SparseMatrixBuilder, ThermalTimeIntegrator,
};
use plugin_fvm::{
    compute_gradient, evaluate_vof_state, solve_rans_turbulence, step_vof_advection,
    wall_law_u_plus, FvMesh, GradientScheme, RansModelKind, RansTurbulenceSpec, VofConfig,
};
use plugin_materials::{
    constitutive_model_from_spec, DruckerPrager, J2Plastic, ELASTIC_PLUGIN_ID,
    J2_PLASTIC_PLUGIN_ID,
};
use plugin_solvers::eigen::{EigenConfig, ShiftInvertLanczosSolver};
use plugin_solvers::FaerLuSolver;

// ============================================================================
// Shared Helpers
// ============================================================================

struct TempPathGuard {
    path: PathBuf,
    is_dir: bool,
}

impl TempPathGuard {
    fn file(path: PathBuf) -> Self {
        Self {
            path,
            is_dir: false,
        }
    }

    #[cfg(unix)]
    fn dir(path: PathBuf) -> Self {
        Self { path, is_dir: true }
    }
}

impl Drop for TempPathGuard {
    fn drop(&mut self) {
        if self.is_dir {
            let _ = fs::remove_dir_all(&self.path);
        } else {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn empty_load_set() -> LoadSet {
    LoadSet {
        id: 1,
        name: "ZERO".to_string(),
        nodal_loads: Vec::new(),
        tractions: Vec::new(),
        varying_tractions: Vec::new(),
        body_forces: Vec::new(),
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    }
}

fn make_case(
    name: &str,
    mesh: MeshIR,
    materials: BTreeMap<MaterialId, MaterialSpec>,
    properties: BTreeMap<PropertyId, PropertySpec>,
    load_set: LoadSet,
    constraint_set: ConstraintSet,
    sol_type: SolutionType,
    contact_pairs: Vec<ContactPairSpec>,
) -> CaseIR {
    CaseIR {
        name: name.to_string(),
        mesh: Arc::new(mesh),
        materials,
        properties,
        load_sets: BTreeMap::from([(1, load_set)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, constraint_set)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "STEP1".to_string(),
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
        sol_type,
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
        contact_pairs,
    }
}

fn build_hex8_bar_mesh(
    nx: usize,
    ny: usize,
    nz: usize,
    length: f64,
    width: f64,
    height: f64,
) -> (MeshIR, impl Fn(usize, usize, usize) -> NodeId) {
    let mut coords = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
    for iz in 0..=nz {
        let z = (iz as f64) * height / (nz as f64);
        for iy in 0..=ny {
            let y = (iy as f64) * width / (ny as f64);
            for ix in 0..=nx {
                let x = (ix as f64) * length / (nx as f64);
                coords.push([x, y, z]);
            }
        }
    }
    let nid = move |ix: usize, iy: usize, iz: usize| -> NodeId {
        NodeId((iz * (ny + 1) + iy) * (nx + 1) + ix)
    };
    let mut block = ElementBlock::new(CellType::Hex8, PropertyId(1));
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                block
                    .push_element(
                        ElemId((iz * ny + iy) * nx + ix),
                        &[
                            nid(ix, iy, iz),
                            nid(ix + 1, iy, iz),
                            nid(ix + 1, iy + 1, iz),
                            nid(ix, iy + 1, iz),
                            nid(ix, iy, iz + 1),
                            nid(ix + 1, iy, iz + 1),
                            nid(ix + 1, iy + 1, iz + 1),
                            nid(ix, iy + 1, iz + 1),
                        ],
                    )
                    .unwrap();
            }
        }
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
    (mesh, nid)
}

// ============================================================================
// TEST 1: Cyclic Thin Ring (Blevins/Love) + SOL 144 + SOL 145 Goland Wing
// ============================================================================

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
        let conn = [
            get_node(t0, 0, 0),
            get_node(t0, 2, 0),
            get_node(t1, 2, 0),
            get_node(t1, 0, 0),
            get_node(t0, 0, 2),
            get_node(t0, 2, 2),
            get_node(t1, 2, 2),
            get_node(t1, 0, 2),
            get_node(t0, 1, 0),
            get_node(tm, 2, 0),
            get_node(t1, 1, 0),
            get_node(tm, 0, 0),
            get_node(t0, 1, 2),
            get_node(tm, 2, 2),
            get_node(t1, 1, 2),
            get_node(tm, 0, 2),
            get_node(t0, 0, 1),
            get_node(t0, 2, 1),
            get_node(t1, 2, 1),
            get_node(t1, 0, 1),
        ];
        block.push_element(ElemId(e), &conn).unwrap();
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
        name: "THIN_RING_STEEL".to_string(),
        aliases: Vec::new(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([
            ("E".to_string(), e_mod),
            ("nu".to_string(), nu),
            ("rho".to_string(), rho),
        ]),
    };

    make_case(
        "thin_free_ring_sector",
        mesh,
        BTreeMap::from([(MaterialId(1), mat)]),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "PSOLID".to_string(),
                aliases: Vec::new(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
            },
        )]),
        empty_load_set(),
        ConstraintSet::new(1, "FREE"),
        SolutionType::NormalModes103,
        Vec::new(),
    )
}

#[test]
fn golden_cyclic_thin_ring_blevins_and_sol144_sol145_goland() {
    // --- 1A. 16-sector thin circular ring (Hex20) cyclic modes k = 2, 3, 4 vs Blevins/Love ---
    let tr_sectors = 16usize;
    let tr_r = 1.0_f64;
    let tr_dr = 0.04_f64;
    let tr_dz = 0.04_f64;
    let tr_e = 200e9_f64;
    let tr_nu = 0.3_f64;
    let tr_rho = 7850.0_f64;

    let tr_case =
        build_thin_ring_hex20_sector(tr_sectors, 4, tr_r, tr_dr, tr_dz, tr_e, tr_nu, tr_rho);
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
    let m_tr =
        assemble_mass_matrix(&tr_case, &phys_tr.dof_layout, MatrixStorage::General, true).unwrap();

    let eig_solver = ShiftInvertLanczosSolver::new();
    let area_tr = tr_dr * tr_dz;
    let i_inplane = tr_dz * tr_dr.powi(3) / 12.0;
    let blevins_coeff = (tr_e * i_inplane / (tr_rho * area_tr * tr_r.powi(4))).sqrt() / TAU;

    for k in [2usize, 3, 4] {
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
        assert!(
            rel_err < 0.005,
            "Cyclic thin ring mode k={k}: f_comp={f_comp:.4} Hz vs Blevins={f_exact:.4} Hz (rel_err={:.4}% >= 0.5%)",
            rel_err * 100.0
        );
    }

    // --- 1B. SOL 144 static divergence & lift amplification + SPLINE1 IPS ---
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
    let q_hh = vec![
        vec![q0_c[0][0].re, q0_c[0][1].re],
        vec![q0_c[1][0].re, q0_c[1][1].re],
    ];
    let k_hh = vec![vec![k_h, 0.0], vec![0.0, k_th]];
    let q_hx = vec![q0_c[0][1].re, q0_c[1][1].re];
    let (qd_exact, vd_exact) = typical_section_analytical_divergence(k_th, b, a_h, cl_alpha, rho);

    for i in 1..=17 {
        let ratio = 0.05 * (i as f64); // 0.05 .. 0.85
        let v = vd_exact * ratio.sqrt();
        let r144 = solve_sol144_static_aeroelastic(&k_hh, &q_hh, &q_hx, rho, v, 0.05).unwrap();
        let qd_err = (r144.divergence_q - qd_exact).abs() / qd_exact;
        let vd_err = (r144.divergence_speed - vd_exact).abs() / vd_exact;
        assert!(
            qd_err < 1e-12 && vd_err < 1e-12,
            "SOL 144 divergence err too large: qd_err={qd_err:.3e}, vd_err={vd_err:.3e}"
        );
        let th_rigid = (r144.trim_q * q_hx[1] * 0.05) / k_th;
        let amp = r144.elastic_deflection[1] / th_rigid;
        let exact = 1.0 / (1.0 - ratio);
        let amp_err = (amp - exact).abs() / exact;
        assert!(
            amp_err < 1e-12,
            "SOL 144 lift amplification at q/q_D={ratio:.2}: err={amp_err:.3e} >= 1e-12"
        );
    }

    let struct_pts = vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]];
    let aero_pts = vec![[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]];
    let g_ips = build_infinite_plate_spline(&struct_pts, &aero_pts).unwrap();
    let w_s: Vec<f64> = struct_pts
        .iter()
        .map(|p| 1.2 + 0.5 * p[0] - 0.3 * p[1])
        .collect();
    for (j, ap) in aero_pts.iter().enumerate() {
        let w_interp: f64 = (0..struct_pts.len()).map(|i| g_ips[j][i] * w_s[i]).sum();
        let w_ex = 1.2 + 0.5 * ap[0] - 0.3 * ap[1];
        let err = (w_interp - w_ex).abs();
        assert!(err < 1e-12, "SPLINE1 IPS affine reproduction err={err:.3e} >= 1e-12");
    }

    // --- 1C. SOL 145 Goland (1945) heavy wing Hassig p-k flutter ---
    let l: f64 = 6.096;
    let b_g: f64 = 0.9144;
    let m_span: f64 = 35.71;
    let s_alpha: f64 = m_span * 0.1829;
    let i_ea: f64 = 8.64;
    let ei: f64 = 9.77e6;
    let gj: f64 = 0.988e6;
    let rho_g: f64 = 1.225;

    let beta1: f64 = 1.875_104_068_711_961;
    let sigma1: f64 = (beta1.sinh() - beta1.sin()) / (beta1.cosh() + beta1.cos());
    let phi_h = |xi: f64| -> f64 {
        let bx = beta1 * xi;
        (bx.cosh() - bx.cos()) - sigma1 * (bx.sinh() - bx.sin())
    };
    let phi_t = |xi: f64| -> f64 { 2.0_f64.sqrt() * (0.5 * PI * xi).sin() };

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
    let goland_strip = AeroStripWing {
        span: l,
        semi_chord: b_g,
        elastic_axis_a: -0.34,
        cl_alpha: 2.0 * PI,
        mach: 0.0,
    };
    let speeds: Vec<f64> = (40..=165).step_by(5).map(|v| v as f64).collect();
    let r145 = solve_sol145_pk_flutter(&m_goland, &c_goland, &k_goland, rho_g, b_g, &speeds, |k| {
        let qs = goland_strip.section_q_matrix(k);
        vec![
            vec![qs[0][0].scale(int_hh), qs[0][1].scale(int_ht)],
            vec![qs[1][0].scale(int_ht), qs[1][1].scale(int_tt)],
        ]
    })
    .unwrap();

    let vf = r145.flutter_speed.expect("Goland flutter speed detected");
    let ff = r145
        .flutter_frequency_hz
        .expect("Goland flutter frequency detected");
    let vf_rel_err = (vf - 137.2).abs() / 137.2;
    let ff_rel_err = (ff - 11.2).abs() / 11.2;
    assert!(
        vf_rel_err < 0.01,
        "Goland flutter speed V_f={vf:.3} m/s vs 137.2 m/s (err={:.2}% >= 1%)",
        vf_rel_err * 100.0
    );
    assert!(
        ff_rel_err < 0.03,
        "Goland flutter frequency f_f={ff:.3} Hz vs 11.2 Hz (err={:.2}% >= 3%)",
        ff_rel_err * 100.0
    );
}

// ============================================================================
// TEST 2: 2D Hertzian Elastic Contact + Simcenter NX Nastran Cards
// ============================================================================

#[test]
fn golden_hertz_2d_contact_and_simcenter_cards() {
    // --- 2A. 2D Hertzian elastic cylinder on rigid flat half-space ---
    let radius = 1.0_f64;
    let e_mod = 1000.0_f64;
    let nu = 0.3_f64;
    let e_star = e_mod / (1.0 - nu * nu);
    let f_half = 4.0_f64;
    let f_total = 2.0 * f_half;

    let a_hertz = (4.0 * f_total * radius / (PI * e_star)).sqrt();
    let p0_hertz = 2.0 * f_total / (PI * a_hertz);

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

    let ny = 22usize;
    let mut eta_y = Vec::with_capacity(ny + 1);
    for j in 0..=ny {
        eta_y.push(((j as f64) / (ny as f64)).powf(1.85));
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
        name: "HERTZ_ELASTIC".to_string(),
        aliases: Vec::new(),
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), nu)]),
    };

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

    let q_top = f_half / xs[nx];
    let mut ls = empty_load_set();
    ls.name = "TOP_LOAD".to_string();
    for ix in 0..=nx {
        let dx_l = if ix > 0 { 0.5 * (xs[ix] - xs[ix - 1]) } else { 0.0 };
        let dx_r = if ix < nx { 0.5 * (xs[ix + 1] - xs[ix]) } else { 0.0 };
        ls.nodal_loads.push(NodalLoad {
            node: NodeId(nid(ix, ny)),
            dof: DofKind::Ty,
            value: -q_top * (dx_l + dx_r),
        });
    }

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
        slave_nodes,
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

    let case = make_case(
        "hertz_2d_contact",
        mesh,
        BTreeMap::from([(MaterialId(1), mat)]),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "PLANE_STRAIN".to_string(),
                aliases: Vec::new(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStrain,
            },
        )]),
        ls,
        cs,
        SolutionType::NonlinearStatic106,
        vec![contact_pair],
    );

    let cfg = Sol106Config {
        load_targets: vec![0.25, 0.5, 0.75, 1.0],
        rel_tol: 1e-8,
        max_iters: 40,
        ..Sol106Config::default()
    };
    let mut hertz_sess = ControlSession::new(case).unwrap();
    let res = hertz_sess
        .solve_sol106(Some(&cfg), None)
        .expect("Hertz contact SOL 106");

    let reac = res.fields.reaction.as_f64_slice().unwrap();
    let mut p_comp = Vec::new();
    let mut p_exact = Vec::new();
    let mut last_active_ix = 0usize;
    for ix in 0..=nx {
        let r_y = reac[3 * nid(ix, 0) + 1];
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
    let max_pen = res.fields.contact_max_penetration;

    assert!(
        p0_rel_err < 0.01,
        "Hertz peak pressure p0 err={:.3}% >= 1% (comp={p0_comp:.4}, exact={p0_hertz:.4})",
        p0_rel_err * 100.0
    );
    assert!(
        a_rel_err < 0.01,
        "Hertz contact half-width a err={:.3}% >= 1% (comp={a_comp:.5}, exact={a_hertz:.5})",
        a_rel_err * 100.0
    );
    assert!(
        profile_l2_rel_err < 0.015,
        "Hertz profile L2 err={:.3}% >= 1.5%",
        profile_l2_rel_err * 100.0
    );
    assert!(
        force_balance_err < 1e-10,
        "Hertz contact force balance err={force_balance_err:.3e} >= 1e-10"
    );
    assert!(
        max_pen < 1e-6,
        "Hertz max penetration={max_pen:.3e} >= 1e-6"
    );

    // --- 2B. Simcenter NX Nastran BGSET/BGADD/BGPARM/BSURFS glue ---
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
    let (sc_case, _) = import_deck_str(
        DeckFormat::NastranBdf,
        simcenter_glue_bdf,
        &ImportOptions::default(),
    )
    .unwrap();
    let mut sess = ControlSession::new(sc_case).unwrap();
    let sc_res = sess.solve_sol101(None, None).unwrap();
    let uz_simcenter = sc_res.first_subcase().unwrap().max_displacement;
    let uz_exact = 1.0e-3_f64;
    let simcenter_err = (uz_simcenter - uz_exact).abs() / uz_exact;
    assert!(
        simcenter_err < 1e-12,
        "Simcenter BGSET/BGADD/BGPARM/BSURFS glue err={simcenter_err:.3e} >= 1e-12"
    );

    // --- 2C. Simcenter NX Nastran BCSET/BCTADD/BCTPARM/BLSEG contact ---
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
    assert!(
        sc_c_rep.items.iter().any(|it| it.card_name == "BLSEG"),
        "BLSEG card must be recognized in import report"
    );
    assert!(
        sc_c_rep.items.iter().any(|it| it.card_name == "BCTADD"),
        "BCTADD card must be recognized in import report"
    );
    assert!(
        sc_c_rep.items.iter().any(|it| it.card_name == "BCTPARM"),
        "BCTPARM card must be recognized in import report"
    );
    assert_eq!(
        sc_c_case.contact_pairs.len(),
        1,
        "BCSET/BCTADD/BCTSET must materialize 1 contact pair"
    );
    let k_n_contact = sc_c_case.contact_pairs[0].normal_penalty;
    let n_slave_contact = sc_c_case.contact_pairs[0].slave_nodes.len() as f64;
    let mut sc_c_sess = ControlSession::new(sc_c_case).unwrap();
    let sc_c_cfg = Sol106Config {
        load_targets: vec![0.5, 1.0],
        line_search: false,
        ..Sol106Config::default()
    };
    let sc_c_res = sc_c_sess.solve_sol106(Some(&sc_c_cfg), None).unwrap();
    let uz_contact = sc_c_res.fields.max_displacement;
    let contact_rel_err = (uz_contact - uz_exact).abs() / uz_exact;
    assert!(
        contact_rel_err < 0.02,
        "Simcenter BCSET/BCTADD/BCTPARM/BLSEG contact SOL 106 elastic err={contact_rel_err:.3e} >= 2%"
    );
    // Exact penalty-contact displacement: uz_elastic + F_total / (n_slave * k_n)
    let uz_penalty_exact = uz_exact + 1.0e8 / (n_slave_contact * k_n_contact);
    let penalty_exact_err = (uz_contact - uz_penalty_exact).abs() / uz_penalty_exact;
    assert!(
        penalty_exact_err < 1e-10,
        "Simcenter penalty-contact displacement err={penalty_exact_err:.3e} >= 1e-10 (got={uz_contact:.9e}, exact={uz_penalty_exact:.9e})"
    );
}

// ============================================================================
// TEST 3: FVM RANS Wall Law & Turbulence + VOF Young-Laplace & Vortex Rotation
// ============================================================================

fn circular_droplet_subcell_alpha(
    mesh: &FvMesh,
    nx: usize,
    ny: usize,
    lx: f64,
    ly: f64,
    cx: f64,
    cy: f64,
    radius: f64,
    sub_n: usize,
) -> Vec<f64> {
    let dx = lx / (nx as f64);
    let dy = ly / (ny as f64);
    let mut alpha = vec![0.0_f64; mesh.num_cells()];
    let inv_total = 1.0 / ((sub_n * sub_n) as f64);
    for iy in 0..ny {
        let y0 = (iy as f64) * dy;
        for ix in 0..nx {
            let x0 = (ix as f64) * dx;
            let mut inside = 0usize;
            for sy in 0..sub_n {
                let y = y0 + ((sy as f64) + 0.5) * dy / (sub_n as f64);
                let dy_c = y - cy;
                for sx in 0..sub_n {
                    let x = x0 + ((sx as f64) + 0.5) * dx / (sub_n as f64);
                    let dx_c = x - cx;
                    if dx_c * dx_c + dy_c * dy_c <= radius * radius {
                        inside += 1;
                    }
                }
            }
            alpha[iy * nx + ix] = (inside as f64) * inv_total;
        }
    }
    alpha
}

fn droplet_centroid(mesh: &FvMesh, alpha: &[f64]) -> ([f64; 2], f64) {
    let mut vol_sum = 0.0_f64;
    let mut mx = 0.0_f64;
    let mut my = 0.0_f64;
    for i in 0..mesh.num_cells() {
        let w = alpha[i] * mesh.cell_volumes[i];
        vol_sum += w;
        mx += w * mesh.cell_centers[i][0];
        my += w * mesh.cell_centers[i][1];
    }
    ([mx / vol_sum, my / vol_sum], vol_sum)
}

#[test]
fn golden_fvm_rans_wall_law_turbulence_and_vof_young_laplace() {
    const KAPPA_VK: f64 = 0.41;
    const E_WALL: f64 = 9.8;
    const Y_PLUS_SWITCH: f64 = 11.225;

    // --- 3A-1. wall_law_u_plus across y+ in [0.5, 500] ---
    let n_wl = 60usize;
    let y_min = 0.5_f64;
    let y_max = 500.0_f64;
    let mut u_plus_max_err = 0.0_f64;
    for i in 0..n_wl {
        let frac = (i as f64) / ((n_wl - 1) as f64);
        let yp = y_min * (y_max / y_min).powf(frac);
        let uc = wall_law_u_plus(yp);
        let ue = if yp < Y_PLUS_SWITCH {
            yp.max(0.0)
        } else {
            (E_WALL * yp).ln() / KAPPA_VK
        };
        u_plus_max_err = u_plus_max_err.max((uc - ue).abs());
    }
    assert!(
        u_plus_max_err < 1e-12,
        "wall_law_u_plus max error={u_plus_max_err:.3e} >= 1e-12"
    );

    // --- 3A-2. Standard k-ε & Menter k-ω SST 2D turbulent channel ---
    let nx_ch = 20usize;
    let ny_ch = 24usize;
    let ch_mesh = FvMesh::structured_2d(2.0, 1.0, nx_ch, ny_ch, 0.1).unwrap();
    let n_ch = ch_mesh.num_cells();
    let nu_lam = 1.5e-5_f64;
    let u_max = 1.5_f64;
    let u_x_ch: Vec<f64> = ch_mesh
        .cell_centers
        .iter()
        .map(|c| 4.0 * u_max * c[1] * (1.0 - c[1]))
        .collect();
    let u_y_ch = vec![0.0_f64; n_ch];

    let spec_ke = RansTurbulenceSpec {
        model: RansModelKind::StandardKEpsilon,
        nu_laminar: nu_lam,
        k_inlet: 1.0e-2,
        diss_inlet: 0.1,
        wall_patches: vec!["bottom".to_string(), "top".to_string()],
        under_relaxation: 0.15,
        max_iters: 400,
        tol: 1e-6,
    };
    let spec_sst = RansTurbulenceSpec {
        model: RansModelKind::KOmegaSst,
        nu_laminar: nu_lam,
        k_inlet: 1.0e-2,
        diss_inlet: 10.0,
        wall_patches: vec!["bottom".to_string(), "top".to_string()],
        under_relaxation: 0.25,
        max_iters: 400,
        tol: 1e-6,
    };

    let res_ke = solve_rans_turbulence(&ch_mesh, &u_x_ch, &u_y_ch, None, &spec_ke).unwrap();
    let res_sst = solve_rans_turbulence(&ch_mesh, &u_x_ch, &u_y_ch, None, &spec_sst).unwrap();

    for (label, res) in [("StandardKEpsilon", &res_ke), ("KOmegaSst", &res_sst)] {
        assert!(res.k.iter().all(|&v| v.is_finite() && v > 0.0), "{label}: invalid k");
        assert!(
            res.dissipation.iter().all(|&v| v.is_finite() && v > 0.0),
            "{label}: invalid dissipation"
        );
        assert!(
            res.nu_t.iter().all(|&v| v.is_finite() && v >= 0.0),
            "{label}: invalid nu_t"
        );
        assert!(
            res.y_plus.iter().all(|&v| v.is_finite() && v > 0.0),
            "{label}: invalid y+"
        );
    }

    let ix_l = nx_ch / 2 - 1;
    let ix_r = nx_ch / 2;
    let mut prof_nut_ke = Vec::with_capacity(ny_ch);
    let mut prof_yp_ke = Vec::with_capacity(ny_ch);
    let mut prof_nut_sst = Vec::with_capacity(ny_ch);
    for iy in 0..ny_ch {
        let cl = iy * nx_ch + ix_l;
        let cr = iy * nx_ch + ix_r;
        prof_nut_ke.push(0.5 * (res_ke.nu_t[cl] + res_ke.nu_t[cr]));
        prof_yp_ke.push(0.5 * (res_ke.y_plus[cl] + res_ke.y_plus[cr]));
        prof_nut_sst.push(0.5 * (res_sst.nu_t[cl] + res_sst.nu_t[cr]));
    }

    let cl_max_nut_ke = prof_nut_ke.iter().copied().fold(0.0_f64, f64::max);
    let cl_max_nut_sst = prof_nut_sst.iter().copied().fold(0.0_f64, f64::max);
    for iy in 0..(ny_ch / 2) {
        let j = ny_ch - 1 - iy;
        let sym_ke = (prof_nut_ke[iy] - prof_nut_ke[j]).abs() / cl_max_nut_ke.max(1e-30);
        let sym_sst = (prof_nut_sst[iy] - prof_nut_sst[j]).abs() / cl_max_nut_sst.max(1e-30);
        assert!(sym_ke < 1e-10, "k-eps symmetry violated at iy={iy}: {sym_ke:.3e}");
        assert!(sym_sst < 1e-10, "SST symmetry violated at iy={iy}: {sym_sst:.3e}");
    }

    for iy_check in [0usize, 2] {
        let nut_ratio = prof_nut_ke[iy_check] / nu_lam;
        let eq_ratio = KAPPA_VK * prof_yp_ke[iy_check];
        let rel_err = (nut_ratio - eq_ratio).abs() / eq_ratio;
        assert!(
            rel_err < 0.15,
            "k-eps log-layer equilibrium at iy={iy_check}: err={:.2}% >= 15%",
            rel_err * 100.0
        );
    }

    let max_nu_t_ke = res_ke.nu_t.iter().copied().fold(0.0_f64, f64::max);
    let max_nu_t_sst = res_sst.nu_t.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        max_nu_t_sst < max_nu_t_ke && cl_max_nut_sst < cl_max_nut_ke,
        "Menter SST Bradshaw limiter violated: max_nu_t_sst={max_nu_t_sst:.4e} vs max_nu_t_ke={max_nu_t_ke:.4e}"
    );

    // --- 3B-1. VOF Young-Laplace curvature across 4 radii ---
    let n_yl = 48usize;
    let dz_yl = 0.1_f64;
    let yl_mesh = FvMesh::structured_2d(1.0, 1.0, n_yl, n_yl, dz_yl).unwrap();
    let dx_yl = 1.0 / (n_yl as f64);
    let vof_cfg = VofConfig::default();
    let sigma = vof_cfg.surface_tension_sigma;
    let eps_tanh = 1.5 * dx_yl;
    let empty_bc = BTreeMap::new();
    let empty_fv = BTreeMap::new();

    for r_drop in [0.16_f64, 0.20, 0.25, 0.30] {
        let alpha: Vec<f64> = yl_mesh
            .cell_centers
            .iter()
            .map(|c| {
                let r = ((c[0] - 0.5).powi(2) + (c[1] - 0.5).powi(2)).sqrt();
                0.5 * (1.0 - ((r - r_drop) / eps_tanh).tanh())
            })
            .collect();
        let state = evaluate_vof_state(&yl_mesh, &alpha, &vof_cfg);
        let grad_a = compute_gradient(
            &yl_mesh,
            &alpha,
            &empty_bc,
            &empty_fv,
            GradientScheme::GreenGauss,
        );

        let mut kap_num = 0.0_f64;
        let mut kap_den = 0.0_f64;
        let mut dp_shell_sum = 0.0_f64;
        for i in 0..yl_mesh.num_cells() {
            let vol = yl_mesh.cell_volumes[i];
            let g = grad_a[i];
            let gmag = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            kap_num += gmag * state.curvature[i] * vol;
            kap_den += gmag * vol;

            let rx = yl_mesh.cell_centers[i][0] - 0.5;
            let ry = yl_mesh.cell_centers[i][1] - 0.5;
            let r = (rx * rx + ry * ry).sqrt();
            if r > 1e-6 {
                let f = state.surface_tension_force[i];
                let f_inward = -(f[0] * rx + f[1] * ry) / r;
                dp_shell_sum += f_inward * vol;
            }
        }
        let kappa_comp = kap_num / kap_den.max(1e-30);
        let kappa_exact = 1.0 / r_drop;
        let kappa_rel_err = (kappa_comp - kappa_exact).abs() / kappa_exact;
        let dp_comp = dp_shell_sum / (2.0 * PI * r_drop * dz_yl);
        let dp_exact = sigma / r_drop;
        let dp_rel_err = (dp_comp - dp_exact).abs() / dp_exact;

        assert!(
            kappa_rel_err < 0.01,
            "Young-Laplace R={r_drop}: kappa rel err={:.3}% >= 1%",
            kappa_rel_err * 100.0
        );
        assert!(
            dp_rel_err < 0.01,
            "Young-Laplace R={r_drop}: Δp rel err={:.3}% >= 1%",
            dp_rel_err * 100.0
        );
    }

    // --- 3B-2. 40-step solid-body vortex droplet rotation ---
    let n_rot = 32usize;
    let dx_rot = 1.0 / (n_rot as f64);
    let rot_mesh = FvMesh::structured_2d(1.0, 1.0, n_rot, n_rot, 0.1).unwrap();
    let cx0 = 0.35_f64;
    let cy0 = 0.50_f64;
    let r_rot = 0.15_f64;
    let omega = 0.5_f64;
    let dt = 0.02_f64;
    let n_steps = 40usize;
    let theta = omega * dt * (n_steps as f64);

    let alpha_init =
        circular_droplet_subcell_alpha(&rot_mesh, n_rot, n_rot, 1.0, 1.0, cx0, cy0, r_rot, 16);
    let u_x_rot: Vec<f64> = rot_mesh
        .cell_centers
        .iter()
        .map(|c| -omega * (c[1] - 0.5))
        .collect();
    let u_y_rot: Vec<f64> = rot_mesh
        .cell_centers
        .iter()
        .map(|c| omega * (c[0] - 0.5))
        .collect();

    let (_, vol_init) = droplet_centroid(&rot_mesh, &alpha_init);
    let mut alpha_cur = alpha_init;
    for step in 1..=n_steps {
        let state_cur =
            step_vof_advection(&rot_mesh, &alpha_cur, &u_x_rot, &u_y_rot, None, dt, &vof_cfg)
                .unwrap();
        assert!(
            state_cur.min_alpha >= 0.0 && state_cur.max_alpha <= 1.0,
            "VOF boundedness violated at step {step}: [{}, {}]",
            state_cur.min_alpha,
            state_cur.max_alpha
        );
        alpha_cur = state_cur.alpha;
    }

    let (centroid_final, vol_final) = droplet_centroid(&rot_mesh, &alpha_cur);
    let xc_exact = 0.5 + (cx0 - 0.5) * theta.cos();
    let yc_exact = 0.5 + (cx0 - 0.5) * theta.sin();
    let centroid_err =
        ((centroid_final[0] - xc_exact).powi(2) + (centroid_final[1] - yc_exact).powi(2)).sqrt();
    let vol_rel_err = (vol_final - vol_init).abs() / vol_init;

    assert!(
        vol_rel_err < 1e-12,
        "VOF vortex volume conservation err={vol_rel_err:.3e} >= 1e-12"
    );
    assert!(
        centroid_err < 0.5 * dx_rot,
        "VOF vortex centroid err={centroid_err:.5} >= 0.5*dx={:.5}",
        0.5 * dx_rot
    );
}

// ============================================================================
// TEST 4: SOL 400 Duffing Convergence + Coupled Thermo-Plastic Adiabatic Bar
// ============================================================================

fn complete_elliptic_k(m: f64) -> f64 {
    let mut a = 1.0_f64;
    let mut b = (1.0 - m).sqrt();
    for _ in 0..32 {
        let an = 0.5 * (a + b);
        let bn = (a * b).sqrt();
        if (an - bn).abs() < 1e-15 * an {
            a = an;
            break;
        }
        a = an;
        b = bn;
    }
    0.5 * PI / a
}

fn jacobi_cn(u: f64, m: f64) -> f64 {
    let mut a = vec![1.0_f64];
    let mut b = vec![(1.0 - m).sqrt()];
    let mut c = vec![m.sqrt()];
    while *c.last().unwrap() > 1e-15 {
        let ak = *a.last().unwrap();
        let bk = *b.last().unwrap();
        a.push(0.5 * (ak + bk));
        b.push((ak * bk).sqrt());
        c.push(0.5 * (ak - bk));
    }
    let n = a.len() - 1;
    let mut phi = (2.0_f64).powi(n as i32) * a[n] * u;
    for k in (1..=n).rev() {
        let arg = ((c[k] / a[k]) * phi.sin()).clamp(-1.0, 1.0);
        phi = 0.5 * (phi + arg.asin());
    }
    phi.cos()
}

struct DuffingEvaluator {
    k1: f64,
    k3: f64,
}

impl NonlinearDynamicEvaluator for DuffingEvaluator {
    fn num_dofs(&self) -> usize {
        1
    }

    fn evaluate_stateful(
        &self,
        u: &[f64],
        committed: &FemMaterialState,
    ) -> KernelResult<(CscMatrix, Vec<f64>, FemMaterialState)> {
        let x = u[0];
        let f_int = vec![self.k1 * x + self.k3 * x * x * x];
        let kt_val = self.k1 + 3.0 * self.k3 * x * x;
        let mut b = SparseMatrixBuilder::new(1, 1, MatrixStorage::General);
        b.add_entry(0, 0, kt_val);
        let kt = b.freeze()?;
        Ok((kt, f_int, committed.clone()))
    }
}

fn empty_material_state() -> FemMaterialState {
    FemMaterialState {
        blocks: Vec::new(),
        contact: plugin_fem::contact::ContactState::default(),
    }
}

fn assert_coupled_thermo_bar(alpha_th: f64, n_steps: usize) {
    let (nx, ny, nz) = (2usize, 1usize, 1usize);
    let (length, width, height) = (1.0_f64, 0.1_f64, 0.1_f64);
    let e_mod = 200e9_f64;
    let nu = 0.3_f64;
    let sigma_y0 = 250e6_f64;
    let hardening = 2.0e9_f64;
    let rho = 7850.0_f64;
    let cp = 460.0_f64;
    let k_cond = 45.0_f64;
    let eta_tq = 0.9_f64;
    let t_init = 300.0_f64;
    let eps_max = 0.05_f64;

    let (mesh, nid) = build_hex8_bar_mesh(nx, ny, nz, length, width, height);
    let n_nodes = mesh.num_nodes();

    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "STEEL_J2_THERMO".to_string(),
        aliases: Vec::new(),
        model_plugin_id: J2_PLASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([
            ("E".to_string(), e_mod),
            ("nu".to_string(), nu),
            ("sigma_y".to_string(), sigma_y0),
            ("H".to_string(), hardening),
            ("rho".to_string(), rho),
            ("cp".to_string(), cp),
            ("k".to_string(), k_cond),
            ("alpha".to_string(), alpha_th),
            ("tref".to_string(), t_init),
        ]),
    };

    let mut cset = ConstraintSet::new(1, "UNIAXIAL_PULL");
    let mut cid = 1u32;
    let mut fixed_dofs = Vec::new();
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                let n = nid(ix, iy, iz);
                if ix == 0 {
                    cset.add_spc(ConstraintId(cid), n, DofKind::Tx, 0.0);
                    cid += 1;
                    fixed_dofs.push((3 * n.0, 0.0));
                } else if ix == nx {
                    cset.add_spc(ConstraintId(cid), n, DofKind::Tx, eps_max * length);
                    cid += 1;
                    fixed_dofs.push((3 * n.0, eps_max * length));
                }
                if iy == 0 {
                    cset.add_spc(ConstraintId(cid), n, DofKind::Ty, 0.0);
                    cid += 1;
                    fixed_dofs.push((3 * n.0 + 1, 0.0));
                }
                if iz == 0 {
                    cset.add_spc(ConstraintId(cid), n, DofKind::Tz, 0.0);
                    cid += 1;
                    fixed_dofs.push((3 * n.0 + 2, 0.0));
                }
            }
        }
    }

    let case = make_case(
        "adiabatic_bar_golden",
        mesh,
        BTreeMap::from([(MaterialId(1), mat.clone())]),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "HEX8_BAR".to_string(),
                aliases: Vec::new(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
            },
        )]),
        empty_load_set(),
        cset,
        SolutionType::NonlinearStatic106,
        Vec::new(),
    );

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    })
    .with_nlgeom(false);
    assembler.register_material(MaterialId(1), Arc::new(J2Plastic::from_spec(&mat).unwrap()));

    let load_targets: Vec<f64> = (1..=n_steps)
        .map(|k| (k as f64) / (n_steps as f64))
        .collect();
    let cfg = CoupledThermoMechConfig {
        dt: 0.01,
        num_steps: n_steps,
        taylor_quinney_fraction: eta_tq,
        thermal_integrator: ThermalTimeIntegrator::BackwardEuler,
        lumped_capacitance: true,
        max_mech_iters: 25,
        mech_rel_tol: 1e-11,
        t_ref: t_init,
    };

    let res = solve_coupled_thermo_mechanical(
        &case,
        &assembler,
        &ThermalBoundarySet::default(),
        &vec![t_init; n_nodes],
        &fixed_dofs,
        &load_targets,
        cfg,
        &FaerLuSolver::default(),
    )
    .unwrap();

    let base_phys = assembler
        .assemble_physical_system(&case, Some(1), Some(1), VersionChain::new())
        .unwrap();
    let mut committed = assembler
        .initial_material_state_for_dofs(&case, base_phys.dof_layout.num_dofs())
        .unwrap();
    let mut prev_temp = vec![t_init; n_nodes];

    let eps_y = sigma_y0 / e_mod;
    let tq_fac = eta_tq / (rho * cp);
    let c_th = alpha_th * tq_fac;
    let k_bulk = e_mod / (3.0 * (1.0 - 2.0 * nu));

    let mut max_dt_rel_err = 0.0_f64;
    let mut max_stress_rel_err = 0.0_f64;

    for st in &res.steps {
        let eps = st.load_factor * eps_max;
        let mut step_case = case.clone();
        apply_thermal_field_to_structural_case(&mut step_case, &prev_temp, t_init, 9001, 9002);
        let step_phys = assembler
            .assemble_physical_system_with_thermal(
                &step_case,
                Some(1),
                &ExtraNeumannLoads::default(),
                Some(1),
                Some(9001),
                Some(9002),
                VersionChain::new(),
            )
            .unwrap();
        let nl = assembler
            .assemble_tangent_and_internal_forces(&step_case, &step_phys, &st.u, &committed)
            .unwrap();
        let prev_t_avg: f64 = prev_temp.iter().sum::<f64>() / (n_nodes as f64);
        let p_thermal = 3.0 * k_bulk * alpha_th * (prev_t_avg - t_init);
        let sigma_comp = nl.blocks[0].stresses[0].0[0] - p_thermal;
        committed = nl.trial_state;
        prev_temp = st.temperatures.clone();

        let t_avg: f64 = st.temperatures.iter().sum::<f64>() / (n_nodes as f64);
        let t_spread = st
            .temperatures
            .iter()
            .map(|&v| (v - t_avg).abs())
            .fold(0.0_f64, f64::max);
        assert!(t_spread < 1e-10, "Adiabatic bar non-uniform temperature: {t_spread:.3e}");
        let dt_comp = t_avg - t_init;

        let (sigma_exact, dt_exact) = if eps <= eps_y {
            (e_mod * eps, 0.0)
        } else {
            let qa = 0.5 * c_th * hardening;
            let qb = 1.0 + hardening / e_mod + c_th * sigma_y0;
            let qc = -(eps - eps_y);
            let ep = if qa.abs() < 1e-24 {
                -qc / qb
            } else {
                (-qb + (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa)
            };
            (
                sigma_y0 + hardening * ep,
                tq_fac * (sigma_y0 * ep + 0.5 * hardening * ep * ep),
            )
        };

        if dt_exact > 0.5 {
            max_dt_rel_err = max_dt_rel_err.max((dt_comp - dt_exact).abs() / dt_exact);
        }
        if sigma_exact > 1e6 {
            max_stress_rel_err =
                max_stress_rel_err.max((sigma_comp - sigma_exact).abs() / sigma_exact);
        }
    }

    assert!(
        max_dt_rel_err < 0.005,
        "Coupled thermo-plasticity (alpha={alpha_th:.1e}) ΔT rel err={:.4}% >= 0.5%",
        max_dt_rel_err * 100.0
    );
    assert!(
        max_stress_rel_err < 1e-4,
        "Coupled thermo-plasticity (alpha={alpha_th:.1e}) sigma_xx rel err={max_stress_rel_err:.3e} >= 1e-4"
    );
}

#[test]
fn golden_sol400_duffing_convergence_and_coupled_thermo_plastic_adiabatic() {
    // --- 4A. SOL 400 Generalized-α hardening Duffing oscillator ---
    let solver = FaerLuSolver::default();
    let mass = 1.0_f64;
    let k1 = 4.0_f64;
    let k3 = 16.0_f64;
    let amp = 1.0_f64;

    let omega = ((k1 + k3 * amp * amp) / mass).sqrt();
    let m_ell = (k3 * amp * amp) / (2.0 * (k1 + k3 * amp * amp));
    let t_period_exact = 4.0 * complete_elliptic_k(m_ell) / omega;

    let eval = DuffingEvaluator { k1, k3 };
    let mut mb = SparseMatrixBuilder::new(1, 1, MatrixStorage::General);
    mb.add_entry(0, 0, mass);
    let m_mat = mb.freeze().unwrap();

    for rho_inf in [1.0_f64, 0.8] {
        let params = GeneralizedAlphaParams::from_spectral_radius(rho_inf).unwrap();
        let step_counts = [40usize, 80, 160];
        let mut max_errs = Vec::with_capacity(step_counts.len());
        let mut fine_period_err = f64::INFINITY;

        for &n_steps in &step_counts {
            let dt = t_period_exact / (n_steps as f64);
            let cfg = NonlinearDynamicsConfig {
                integrator: params,
                dt,
                num_steps: n_steps,
                min_dt: dt * 1e-4,
                max_cutbacks: 4,
                max_iters: 25,
                rel_tol: 1e-10,
                abs_tol: 1e-11,
                rayleigh_alpha: 0.0,
                rayleigh_beta: 0.0,
                save_every: 1,
            };
            let res = NonlinearDynamicsSolver::new(cfg)
                .solve(
                    &eval,
                    &m_mat,
                    None,
                    &[],
                    vec![amp],
                    vec![0.0],
                    empty_material_state(),
                    |_| vec![0.0],
                    &solver,
                )
                .unwrap();

            let mut max_err = 0.0_f64;
            let mut zc_times = Vec::new();
            let mut prev_t = 0.0_f64;
            let mut prev_u = amp;
            for st in &res.steps {
                let u_ex = amp * jacobi_cn(omega * st.time, m_ell);
                max_err = max_err.max((st.u[0] - u_ex).abs());
                if prev_u * st.u[0] <= 0.0 && prev_u != st.u[0] {
                    let frac = prev_u.abs() / (prev_u.abs() + st.u[0].abs());
                    zc_times.push(prev_t + frac * (st.time - prev_t));
                }
                prev_t = st.time;
                prev_u = st.u[0];
            }
            max_errs.push(max_err);
            if n_steps == 160 {
                assert!(zc_times.len() >= 2, "must observe 2 zero crossings in 1 period");
                let t_comp = 2.0 * (zc_times[1] - zc_times[0]);
                fine_period_err = (t_comp - t_period_exact).abs() / t_period_exact;
            }
        }

        let order = (max_errs[1] / max_errs[2]).log2();
        assert!(
            (1.95..=2.05).contains(&order),
            "Duffing Generalized-alpha (rho_inf={rho_inf}): order p={order:.4} not in [1.95, 2.05]"
        );
        assert!(
            fine_period_err < 1e-3,
            "Duffing Generalized-alpha (rho_inf={rho_inf}): period err={fine_period_err:.3e} >= 1e-3"
        );
    }

    // JSON checkpoint restart bit-exactness
    let dt_ckpt = t_period_exact / 80.0;
    let cfg_full = NonlinearDynamicsConfig {
        integrator: GeneralizedAlphaParams::from_spectral_radius(0.8).unwrap(),
        dt: dt_ckpt,
        num_steps: 80,
        min_dt: dt_ckpt * 1e-4,
        max_cutbacks: 4,
        max_iters: 25,
        rel_tol: 1e-10,
        abs_tol: 1e-11,
        rayleigh_alpha: 0.0,
        rayleigh_beta: 0.0,
        save_every: 1,
    };
    let full_res = NonlinearDynamicsSolver::new(cfg_full)
        .solve(
            &eval,
            &m_mat,
            None,
            &[],
            vec![amp],
            vec![0.0],
            empty_material_state(),
            |_| vec![0.0],
            &solver,
        )
        .unwrap();

    let mut cfg_half = cfg_full;
    cfg_half.num_steps = 40;
    let first_half = NonlinearDynamicsSolver::new(cfg_half)
        .solve(
            &eval,
            &m_mat,
            None,
            &[],
            vec![amp],
            vec![0.0],
            empty_material_state(),
            |_| vec![0.0],
            &solver,
        )
        .unwrap();

    let ckpt_guard = TempPathGuard::file(std::env::temp_dir().join(format!(
        "rustulation_golden_duffing_ckpt_{}.json",
        std::process::id()
    )));
    first_half
        .final_checkpoint
        .save_json(&ckpt_guard.path)
        .unwrap();
    let reloaded = NonlinearDynamicCheckpoint::load_json(&ckpt_guard.path).unwrap();
    let second_half = NonlinearDynamicsSolver::new(cfg_half)
        .resume_from_checkpoint(&eval, &m_mat, None, &[], reloaded, |_| vec![0.0], &solver)
        .unwrap();
    let restart_diff = (full_res.final_checkpoint.u[0] - second_half.final_checkpoint.u[0])
        .abs()
        .max((full_res.final_checkpoint.v[0] - second_half.final_checkpoint.v[0]).abs())
        .max((full_res.final_checkpoint.a[0] - second_half.final_checkpoint.a[0]).abs());
    assert!(
        restart_diff < 1e-12,
        "Duffing JSON checkpoint restart diff={restart_diff:.3e} >= 1e-12"
    );

    // --- 4B. Adiabatic & two-way coupled Taylor-Quinney thermo-plastic 3D Hex8 bar ---
    assert_coupled_thermo_bar(0.0, 100);
    assert_coupled_thermo_bar(1.2e-5, 100);
}

// ============================================================================
// TEST 5: Drucker-Prager + CLT PCOMP/MAT8 + Bilinear CZM/DCB + C99 Quasi-JIT
// ============================================================================

fn assert_drucker_prager_triaxial(psi_deg: f64) {
    let e_mod = 30.0e9_f64;
    let nu = 0.2_f64;
    let c0 = 5.0e6_f64;
    let phi_deg = 30.0_f64;
    let hardening = 2.0e9_f64;
    let p0 = 10.0e6_f64;

    let dp = DruckerPrager::try_new(e_mod, nu, c0, phi_deg, psi_deg, hardening).unwrap();
    let k_bulk = dp.bulk_modulus();
    let eta = dp.eta();
    let eta_bar = dp.eta_bar();
    let xi = dp.xi();
    let alpha_phi = eta / 3.0;

    let a_yield = 1.0 / 3.0_f64.sqrt() - eta / 3.0;
    let a_flow = 1.0 / 3.0_f64.sqrt() - eta_bar / 3.0;
    let q_yield_exact = (eta * p0 + xi * c0) / a_yield;
    let eps0 = -p0 / (3.0 * k_bulk);
    let deps_ax_yield = q_yield_exact / e_mod;
    let e_ep_exact = 1.0 / (1.0 / e_mod + (a_yield * a_flow) / (xi * xi * hardening));

    let mut committed_soa = DruckerPrager::initial_soa_state(1);
    let mut trial_soa = DruckerPrager::initial_soa_state(1);
    let mut stresses = [Stress::ZERO];
    let mut tangents = [[0.0_f64; 36]];

    let eps_iso = EngineeringStrain::from_components(eps0, eps0, eps0, 0.0, 0.0, 0.0);
    dp.evaluate_batch(
        &ConstitutiveBatchInput {
            mode: AnalysisMode::Solid3D,
            strains: &[eps_iso],
            committed_state: Some(&committed_soa),
        },
        &mut ConstitutiveBatchOutput {
            stresses: &mut stresses,
            tangents: Some(&mut tangents),
            trial_state: Some(&mut trial_soa),
        },
    )
    .unwrap();
    committed_soa.copy_from_slice(&trial_soa);

    let n_steps = 60usize;
    let max_axial_compression = 0.006_f64;
    let mut eps_lat = eps0;
    let mut max_q_rel_err = 0.0_f64;
    let mut max_yield_res_norm = 0.0_f64;
    let mut max_slope_rel_err = 0.0_f64;
    let mut plastic_slope_count = 0usize;
    let mut prev_q = 0.0_f64;
    let mut prev_deps_ax = 0.0_f64;

    for step in 1..=n_steps {
        let deps_ax = max_axial_compression * (step as f64) / (n_steps as f64);
        let eps_xx = eps0 - deps_ax;
        for _ in 0..12 {
            let e_try =
                EngineeringStrain::from_components(eps_xx, eps_lat, eps_lat, 0.0, 0.0, 0.0);
            dp.evaluate_batch(
                &ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &[e_try],
                    committed_state: Some(&committed_soa),
                },
                &mut ConstitutiveBatchOutput {
                    stresses: &mut stresses,
                    tangents: Some(&mut tangents),
                    trial_state: Some(&mut trial_soa),
                },
            )
            .unwrap();
            let res_lat = stresses[0].0[1] + p0;
            if res_lat.abs() < 1e-8 {
                break;
            }
            let dsig_dlat = tangents[0][6 + 1] + tangents[0][6 + 2];
            eps_lat -= res_lat / dsig_dlat;
        }
        committed_soa.copy_from_slice(&trial_soa);

        let st_pt = DruckerPrager::read_soa_point(&committed_soa, 0, 1);
        let sig = stresses[0];
        let q_comp = sig.0[1] - sig.0[0];
        let q_exact = if deps_ax <= deps_ax_yield {
            e_mod * deps_ax
        } else {
            q_yield_exact + e_ep_exact * (deps_ax - deps_ax_yield)
        };
        max_q_rel_err = max_q_rel_err.max((q_comp - q_exact).abs() / q_exact.max(1.0));

        if deps_ax > deps_ax_yield + 1e-9 {
            let i1 = sig.0[0] + sig.0[1] + sig.0[2];
            let k_c = xi * (c0 + hardening * st_pt.kappa);
            let f_norm = (sig.j2().sqrt() + alpha_phi * i1 - k_c).abs() / (xi * c0);
            max_yield_res_norm = max_yield_res_norm.max(f_norm);

            if prev_deps_ax > deps_ax_yield + 1e-9 {
                let slope = (q_comp - prev_q) / (deps_ax - prev_deps_ax);
                max_slope_rel_err = max_slope_rel_err.max((slope - e_ep_exact).abs() / e_ep_exact);
                plastic_slope_count += 1;
            }
        }
        prev_q = q_comp;
        prev_deps_ax = deps_ax;
    }

    assert!(plastic_slope_count > 10, "must enter smooth cone plastic regime");
    assert!(
        max_yield_res_norm < 1e-12,
        "Drucker-Prager (psi={psi_deg}) yield residual={max_yield_res_norm:.3e} >= 1e-12"
    );
    assert!(
        max_q_rel_err < 1e-10,
        "Drucker-Prager (psi={psi_deg}) deviatoric stress err={max_q_rel_err:.3e} >= 1e-10"
    );
    assert!(
        max_slope_rel_err < 1e-10,
        "Drucker-Prager (psi={psi_deg}) plastic slope E_ep err={max_slope_rel_err:.3e} >= 1e-10"
    );
    let expected_sym = if (psi_deg - phi_deg).abs() < 1e-12 {
        Symmetry::Symmetric
    } else {
        Symmetry::Unsymmetric
    };
    assert_eq!(dp.tangent_symmetry(), expected_sym);
}

#[cfg(unix)]
fn assert_c99_jit_constitutive_and_hex8_fem() {
    use plugin_materials::{compile_and_load_c99_constitutive, JitConstitutiveSpec};

    let solver = FaerLuSolver::default();
    let lam = 100.0e9_f64;
    let mu = 75.0e9_f64;
    let beta = 2.0e14_f64;

    let mut params = BTreeMap::new();
    params.insert("LAM".to_string(), lam);
    params.insert("MU".to_string(), mu);
    params.insert("BETA".to_string(), beta);

    let spec = JitConstitutiveSpec {
        plugin_id: "mat.jit_golden_cubic_iso".to_string(),
        params,
        stress_body_c99: r#"
            double tr = e[0] + e[1] + e[2];
            s[0] = LAM * tr + 2.0 * MU * e[0] + BETA * e[0] * e[0] * e[0];
            s[1] = LAM * tr + 2.0 * MU * e[1] + BETA * e[1] * e[1] * e[1];
            s[2] = LAM * tr + 2.0 * MU * e[2] + BETA * e[2] * e[2] * e[2];
            s[3] = MU * e[3];
            s[4] = MU * e[4];
            s[5] = MU * e[5];
        "#
        .to_string(),
        fd_step: 1e-7,
        tangent_body_c99: None,
    };

    let cache_dir = std::env::temp_dir().join(format!(
        "rustulation_golden_jit_cache_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&cache_dir);
    let _cache_guard = TempPathGuard::dir(cache_dir.clone());

    let (jit_cold, rep_cold) =
        compile_and_load_c99_constitutive(&spec, &cache_dir).expect("cold C99 JIT compile");
    assert!(!rep_cold.cache_hit, "first C99 JIT compile must be cache miss");
    let (jit_model, rep_warm) =
        compile_and_load_c99_constitutive(&spec, &cache_dir).expect("warm C99 JIT cache hit");
    assert!(rep_warm.cache_hit, "second C99 JIT compile must be warm cache hit");
    assert_eq!(rep_cold.content_hash, rep_warm.content_hash);
    drop(jit_cold);

    // Batch stress & tangent accuracy
    let n_pts = 16usize;
    let strains: Vec<EngineeringStrain> = (0..n_pts)
        .map(|k| {
            let f = (k as f64 + 1.0) / (n_pts as f64);
            EngineeringStrain::from_components(
                0.025 * f,
                -0.009 * f,
                0.005 * (1.0 - 0.5 * f),
                0.008 * f,
                -0.004 * f,
                0.003 * f,
            )
        })
        .collect();
    let mut stresses = vec![Stress::ZERO; n_pts];
    let mut tangents = vec![[0.0_f64; 36]; n_pts];
    jit_model
        .evaluate_batch(
            &ConstitutiveBatchInput {
                mode: AnalysisMode::Solid3D,
                strains: &strains,
                committed_state: None,
            },
            &mut ConstitutiveBatchOutput {
                stresses: &mut stresses,
                tangents: Some(&mut tangents),
                trial_state: None,
            },
        )
        .unwrap();

    let mut max_stress_err = 0.0_f64;
    let mut max_tangent_err = 0.0_f64;
    for p in 0..n_pts {
        let e = strains[p].0;
        let tr = e[0] + e[1] + e[2];
        let s_ex = [
            lam * tr + 2.0 * mu * e[0] + beta * e[0].powi(3),
            lam * tr + 2.0 * mu * e[1] + beta * e[1].powi(3),
            lam * tr + 2.0 * mu * e[2] + beta * e[2].powi(3),
            mu * e[3],
            mu * e[4],
            mu * e[5],
        ];
        for i in 0..6 {
            let rel = (stresses[p].0[i] - s_ex[i]).abs() / s_ex[i].abs().max(1.0);
            max_stress_err = max_stress_err.max(rel);
        }
        let mut c_ex = [0.0_f64; 36];
        for i in 0..3 {
            for j in 0..3 {
                c_ex[6 * i + j] = lam
                    + if i == j {
                        2.0 * mu + 3.0 * beta * e[i].powi(2)
                    } else {
                        0.0
                    };
            }
        }
        c_ex[6 * 3 + 3] = mu;
        c_ex[6 * 4 + 4] = mu;
        c_ex[6 * 5 + 5] = mu;
        for idx in 0..36 {
            let scale = c_ex[idx].abs().max(lam);
            let rel = (tangents[p][idx] - c_ex[idx]).abs() / scale;
            max_tangent_err = max_tangent_err.max(rel);
        }
    }
    assert!(
        max_stress_err < 1e-12,
        "C99 JIT batch stress err={max_stress_err:.3e} >= 1e-12"
    );
    assert!(
        max_tangent_err < 1e-8,
        "C99 JIT batch tangent err={max_tangent_err:.3e} >= 1e-8"
    );

    // End-to-end 3D Hex8 FEM nonlinear solve
    let (nx, ny, nz) = (2usize, 1usize, 1usize);
    let (length, width, height) = (1.0_f64, 0.2_f64, 0.2_f64);
    let area = width * height;
    let (mesh, nid) = build_hex8_bar_mesh(nx, ny, nz, length, width, height);

    let mat_spec = MaterialSpec {
        id: MaterialId(1),
        name: "JIT_CUBIC_ISO".to_string(),
        aliases: Vec::new(),
        model_plugin_id: spec.plugin_id.clone(),
        params: BTreeMap::new(),
    };

    let mut cset = ConstraintSet::new(1, "UNIAXIAL_JIT");
    let mut cid = 1u32;
    let mut fixed_dofs = Vec::new();
    for iz in 0..=nz {
        for iy in 0..=ny {
            for ix in 0..=nx {
                let n = nid(ix, iy, iz);
                if ix == 0 {
                    cset.add_spc(ConstraintId(cid), n, DofKind::Tx, 0.0);
                    cid += 1;
                    fixed_dofs.push(3 * n.0);
                }
                if iy == 0 {
                    cset.add_spc(ConstraintId(cid), n, DofKind::Ty, 0.0);
                    cid += 1;
                    fixed_dofs.push(3 * n.0 + 1);
                }
                if iz == 0 {
                    cset.add_spc(ConstraintId(cid), n, DofKind::Tz, 0.0);
                    cid += 1;
                    fixed_dofs.push(3 * n.0 + 2);
                }
            }
        }
    }
    let sigma_max = 6.0e9_f64;
    let mut lset = empty_load_set();
    for iz in 0..=nz {
        for iy in 0..=ny {
            lset.nodal_loads.push(NodalLoad {
                node: nid(nx, iy, iz),
                dof: DofKind::Tx,
                value: 0.25 * sigma_max * area,
            });
        }
    }

    let case = make_case(
        "jit_hex8_golden",
        mesh,
        BTreeMap::from([(MaterialId(1), mat_spec)]),
        BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "HEX8_JIT".to_string(),
                aliases: Vec::new(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
            },
        )]),
        lset,
        cset,
        SolutionType::NonlinearStatic106,
        Vec::new(),
    );

    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    })
    .with_nlgeom(false);
    assembler.register_material(MaterialId(1), jit_model);

    let phys = assembler
        .assemble_physical_system(&case, Some(1), Some(1), VersionChain::new())
        .unwrap();
    let n_dofs = phys.dof_layout.num_dofs();
    let mut is_fixed = vec![false; n_dofs];
    for &d in &fixed_dofs {
        is_fixed[d] = true;
    }
    let free_dofs: Vec<usize> = (0..n_dofs).filter(|&d| !is_fixed[d]).collect();
    let nf = free_dofs.len();
    let mut full_to_free = vec![usize::MAX; n_dofs];
    for (fi, &g) in free_dofs.iter().enumerate() {
        full_to_free[g] = fi;
    }

    let mut u = vec![0.0; n_dofs];
    let committed = assembler
        .initial_material_state_for_dofs(&case, n_dofs)
        .unwrap();
    let mut ver = VersionChain::new();
    let mut cached_sym: Option<Box<dyn kits::algebra::SymbolicFactor>> = None;
    let tip_node = nid(nx, ny, nz);

    let mut max_fem_err = 0.0_f64;
    let n_load_steps = 10usize;
    for step in 1..=n_load_steps {
        let lam_load = (step as f64) / (n_load_steps as f64);
        let f_ext: Vec<f64> = phys.f_ext.iter().map(|&v| lam_load * v).collect();
        let mut last_nl = None;
        for _ in 0..25 {
            let nl = assembler
                .assemble_tangent_and_internal_forces(&case, &phys, &u, &committed)
                .unwrap();
            let mut r_free = vec![0.0; nf];
            let mut r_sq = 0.0;
            for (fi, &g) in free_dofs.iter().enumerate() {
                let ri = nl.f_int[g] - f_ext[g];
                r_free[fi] = ri;
                r_sq += ri * ri;
            }
            if r_sq.sqrt() < 1e-13 * (sigma_max * area) {
                last_nl = Some(nl);
                break;
            }
            let mut kb = SparseMatrixBuilder::new(nf, nf, MatrixStorage::General);
            for col in 0..n_dofs {
                let fc = full_to_free[col];
                if fc == usize::MAX {
                    continue;
                }
                for idx in nl.tangent.col_ptrs()[col]..nl.tangent.col_ptrs()[col + 1] {
                    let fr = full_to_free[nl.tangent.row_indices()[idx]];
                    if fr != usize::MAX {
                        kb.add_entry(fr, fc, nl.tangent.values()[idx]);
                    }
                }
            }
            let kt_free = kb.freeze().unwrap();
            if cached_sym.is_none() {
                ver = ver.bump_pattern();
                cached_sym = Some(solver.analyze(&kt_free.pattern(), ver.pattern).unwrap());
            } else {
                ver = ver.bump_numeric();
            }
            let fac = solver
                .factorize(cached_sym.as_deref().unwrap(), &kt_free, ver.numeric)
                .unwrap();
            let neg_r: Vec<f64> = r_free.iter().map(|v| -v).collect();
            let mut du = vec![0.0; nf];
            fac.solve(&neg_r, &mut du).unwrap();
            for (fi, &g) in free_dofs.iter().enumerate() {
                u[g] += du[fi];
            }
        }
        let nl = last_nl.expect("JIT Hex8 Newton converged");
        let sig_target = lam_load * sigma_max;

        let mut ex = sig_target / (lam + 2.0 * mu);
        let mut et = -lam * ex / (2.0 * (lam + mu));
        for _ in 0..30 {
            let f1 = (lam + 2.0 * mu) * ex + 2.0 * lam * et + beta * ex.powi(3) - sig_target;
            let f2 = lam * ex + 2.0 * (lam + mu) * et + beta * et.powi(3);
            if f1.abs().max(f2.abs()) < 1e-14 * sig_target.max(1.0) {
                break;
            }
            let j11 = lam + 2.0 * mu + 3.0 * beta * ex * ex;
            let j12 = 2.0 * lam;
            let j21 = lam;
            let j22 = 2.0 * (lam + mu) + 3.0 * beta * et * et;
            let det = j11 * j22 - j12 * j21;
            ex -= (j22 * f1 - j12 * f2) / det;
            et -= (-j21 * f1 + j11 * f2) / det;
        }
        let ux_err = (u[3 * tip_node.0] - ex * length).abs() / (ex * length).abs().max(1e-12);
        let uy_err = (u[3 * tip_node.0 + 1] - et * width).abs() / (et * width).abs().max(1e-12);
        let sig_err = (nl.blocks[0].stresses[0].0[0] - sig_target).abs() / sig_target;
        max_fem_err = max_fem_err.max(ux_err).max(uy_err).max(sig_err);
    }

    assert!(
        max_fem_err < 1e-11,
        "C99 JIT 3D Hex8 FEM end-to-end rel err={max_fem_err:.3e} >= 1e-11"
    );
}

#[test]
fn golden_drucker_prager_clt_cohesive_dcb_and_c99_jit_fem() {
    // --- 5A. Drucker-Prager non-associated (psi=15°) & associated (psi=30°) ---
    assert_drucker_prager_triaxial(15.0);
    assert_drucker_prager_triaxial(30.0);

    // --- 5B. [0/90/0] PCOMP/MAT8 symmetric cross-ply laminate vs exact CLT ---
    let e2 = 10.0e9_f64;
    let e1 = 25.0 * e2;
    let nu12 = 0.25_f64;
    let g12 = 0.5 * e2;
    let g1z = 0.5 * e2;
    let g2z = 0.2 * e2;
    let length = 1.0_f64;
    let width = 0.1_f64;
    let h_tot = 0.01_f64;
    let t_ply = h_tot / 3.0;
    let q0_bend = 1000.0_f64;
    let nx_tens = 1.0e6_f64;

    let nu21 = nu12 * e2 / e1;
    let denom = 1.0 - nu12 * nu21;
    let q11 = e1 / denom;
    let q22 = e2 / denom;
    let a11_exact = h_tot * (2.0 * q11 + q22) / 3.0;
    let d11_exact = (h_tot.powi(3) / 12.0) * (26.0 * q11 + q22) / 27.0;
    let w_center_clt_exact = 5.0 * q0_bend * length.powi(4) / (384.0 * d11_exact);
    let ux_tip_clt_exact = nx_tens * length / a11_exact;

    let nx_el = 20usize;
    let ny_el = 2usize;
    let gid = |ix: usize, iy: usize| -> usize { iy * (nx_el + 1) + ix + 1 };

    let mut bdf = String::new();
    writeln!(bdf, "SOL 101").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "SUBCASE 1").unwrap();
    writeln!(bdf, "  SPC = 10").unwrap();
    writeln!(bdf, "  LOAD = 100").unwrap();
    writeln!(bdf, "SUBCASE 2").unwrap();
    writeln!(bdf, "  SPC = 20").unwrap();
    writeln!(bdf, "  LOAD = 200").unwrap();
    writeln!(bdf, "BEGIN BULK").unwrap();
    for iy in 0..=ny_el {
        let y = (iy as f64) * width / (ny_el as f64);
        for ix in 0..=nx_el {
            let x = (ix as f64) * length / (nx_el as f64);
            writeln!(bdf, "GRID,{},, {:.12E},{:.12E},0.0", gid(ix, iy), x, y).unwrap();
        }
    }
    let mut eid = 1usize;
    for iy in 0..ny_el {
        for ix in 0..nx_el {
            writeln!(
                bdf,
                "CQUAD4,{},1,{},{},{},{}",
                eid,
                gid(ix, iy),
                gid(ix + 1, iy),
                gid(ix + 1, iy + 1),
                gid(ix, iy + 1)
            )
            .unwrap();
            writeln!(bdf, "PLOAD4,100,{},{:.12E}", eid, q0_bend).unwrap();
            eid += 1;
        }
    }
    writeln!(
        bdf,
        "MAT8,1,{:.12E},{:.12E},{:.12E},{:.12E},{:.12E},{:.12E}",
        e1, e2, nu12, g12, g1z, g2z
    )
    .unwrap();
    writeln!(bdf, "PCOMP,1,,,,,,,,").unwrap();
    writeln!(
        bdf,
        ",1,{:.15E},0.0,YES,1,{:.15E},90.0,YES",
        t_ply, t_ply
    )
    .unwrap();
    writeln!(bdf, ",1,{:.15E},0.0,YES", t_ply).unwrap();

    for iy in 0..=ny_el {
        for ix in 0..=nx_el {
            let g = gid(ix, iy);
            if ix == 0 {
                writeln!(bdf, "SPC1,10,1234,{g}").unwrap();
                writeln!(bdf, "SPC1,20,12345,{g}").unwrap();
            } else if ix == nx_el {
                writeln!(bdf, "SPC1,10,234,{g}").unwrap();
                writeln!(bdf, "SPC1,20,2345,{g}").unwrap();
            } else {
                writeln!(bdf, "SPC1,10,24,{g}").unwrap();
                writeln!(bdf, "SPC1,20,2345,{g}").unwrap();
            }
        }
    }
    let dy = width / (ny_el as f64);
    for iy in 0..=ny_el {
        let w_node = if iy == 0 || iy == ny_el { 0.5 * dy } else { dy };
        writeln!(
            bdf,
            "FORCE,200,{},0,{:.12E},1.0,0.0,0.0",
            gid(nx_el, iy),
            nx_tens * w_node
        )
        .unwrap();
    }
    writeln!(bdf, "ENDDATA").unwrap();

    let (clt_case, _) = NastranImporter
        .import_str(
            &bdf,
            &ImportOptions {
                fail_on_unsupported_physics: true,
                ..ImportOptions::default()
            },
        )
        .expect("import PCOMP/MAT8 BDF");

    let cache = SolverCache::new();
    let cfg = SubcaseSolveConfig {
        solver: LinearSolverChoice::FaerLu,
        storage: MatrixStorage::General,
        deterministic: true,
        ..SubcaseSolveConfig::default()
    };
    let run = run_sol101(
        &clt_case,
        VersionChain::new(),
        None,
        &BTreeMap::new(),
        &cfg,
        &cache,
        1,
        &CancellationToken::new(),
        None,
    )
    .expect("run_sol101 PCOMP/MAT8");

    let node_for_grid = |ext_id: i64| -> NodeId {
        clt_case
            .mesh
            .external_ids
            .node_ext_to_int
            .get(&ext_id)
            .copied()
            .expect("grid id in external_ids")
    };
    let iy_mid = ny_el / 2;
    let mid_node = node_for_grid(gid(nx_el / 2, iy_mid) as i64);
    let tip_node = node_for_grid(gid(nx_el, iy_mid) as i64);
    let sc_bend = &run.subcases[&1];
    let sc_tens = &run.subcases[&2];

    let w_center_comp = sc_bend.u_full[sc_bend.dof_layout.node_dof(mid_node, DofKind::Tz).unwrap()];
    let ux_tip_comp = sc_tens.u_full[sc_tens.dof_layout.node_dof(tip_node, DofKind::Tx).unwrap()];
    let bend_rel_err = (w_center_comp - w_center_clt_exact).abs() / w_center_clt_exact;
    let tens_rel_err = (ux_tip_comp - ux_tip_clt_exact).abs() / ux_tip_clt_exact;
    assert!(
        bend_rel_err < 0.01,
        "CLT [0/90/0] bending err={:.3}% >= 1%",
        bend_rel_err * 100.0
    );
    assert!(
        tens_rel_err < 1e-12,
        "CLT [0/90/0] uniaxial tension err={tens_rel_err:.3e} >= 1e-12"
    );

    // --- 5C. BilinearCohesiveLaw energy, unloading/closure & Mode-I DCB Williams ---
    let law = BilinearCohesiveLaw {
        t_max: 30.0e6,
        g_c: 260.0,
        k_init: 1.0e14,
        k_contact: 2.0e14,
    };
    let d0 = law.delta_onset();
    let df = law.delta_final();

    let n_int = 8000usize;
    let dx_int = df / (n_int as f64);
    let mut integrated_gc = 0.0_f64;
    let mut dmax = 0.0_f64;
    for k in 0..n_int {
        let g = (k as f64 + 0.5) * dx_int;
        let o = law.eval_normal(g, dmax);
        dmax = o.delta_max;
        integrated_gc += o.t_n * dx_int;
    }
    let gc_rel_err = (integrated_gc - law.g_c).abs() / law.g_c;
    assert!(
        gc_rel_err < 1e-4,
        "BilinearCohesiveLaw ∫ t dδ vs G_Ic err={gc_rel_err:.3e} >= 1e-4"
    );

    // Secant unloading & Signorini closure after full decohesion
    let d1 = 0.45 * df;
    let o1 = law.eval_normal(d1, 0.0);
    let d1_damage_exact = (df * (d1 - d0)) / (d1 * (df - d0));
    let k_sec_exact = (1.0 - d1_damage_exact) * law.k_init;
    for i in 1..=10 {
        let gap = d1 * (1.0 - (i as f64) / 11.0);
        let o_un = law.eval_normal(gap, o1.delta_max);
        assert!(
            (o_un.t_n - k_sec_exact * gap).abs() / law.t_max < 1e-12,
            "Secant unloading traction mismatch"
        );
        assert!(
            (o_un.k_n - k_sec_exact).abs() / law.k_init < 1e-12,
            "Secant unloading stiffness mismatch"
        );
    }
    let o_fail = law.eval_normal(1.2 * df, o1.delta_max);
    let gap_close = -0.1 * df;
    let o_close = law.eval_normal(gap_close, o_fail.delta_max);
    assert_eq!(o_close.damage, 1.0);
    assert!(
        (o_close.t_n - law.k_contact * gap_close).abs() / (law.k_contact * gap_close.abs()) < 1e-12,
        "Signorini closure penalty mismatch"
    );

    // Mode-I DCB FEM + BilinearCohesiveLaw vs Williams (1988) propagation envelope
    let solver = FaerLuSolver::default();
    let l_dcb = 0.100_f64;
    let a0 = 0.030_f64;
    let b_dcb = 0.020_f64;
    let h_arm = 0.0015_f64;
    let e_dcb = 120.0e9_f64;
    let ei_arm = e_dcb * b_dcb * h_arm.powi(3) / 12.0;

    let dcb_law = BilinearCohesiveLaw {
        t_max: 5.0e6,
        g_c: 260.0,
        k_init: 2.0e12,
        k_contact: 2.0e12,
    };

    let n_el = 100usize;
    let dx_el = l_dcb / (n_el as f64);
    let n_nodes = n_el + 1;
    let n_dof = 2 * n_nodes;
    let a0_node = (a0 / dx_el).round() as usize;

    let mut kb = SparseMatrixBuilder::new(n_dof, n_dof, MatrixStorage::General);
    let c = ei_arm / dx_el.powi(3);
    let ke = [
        [12.0 * c, 6.0 * dx_el * c, -12.0 * c, 6.0 * dx_el * c],
        [
            6.0 * dx_el * c,
            4.0 * dx_el * dx_el * c,
            -6.0 * dx_el * c,
            2.0 * dx_el * dx_el * c,
        ],
        [-12.0 * c, -6.0 * dx_el * c, 12.0 * c, -6.0 * dx_el * c],
        [
            6.0 * dx_el * c,
            2.0 * dx_el * dx_el * c,
            -6.0 * dx_el * c,
            4.0 * dx_el * dx_el * c,
        ],
    ];
    for e in 0..n_el {
        let dofs = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3];
        for r in 0..4 {
            for col in 0..4 {
                kb.add_entry(dofs[r], dofs[col], ke[r][col]);
            }
        }
    }
    let k_beam = kb.freeze().unwrap();

    let free_dofs: Vec<usize> = (1..(n_dof - 2)).collect();
    let nf = free_dofs.len();
    let mut full_to_free = vec![usize::MAX; n_dof];
    for (fi, &g) in free_dofs.iter().enumerate() {
        full_to_free[g] = fi;
    }

    let eval_dcb_residual = |u_vec: &[f64], comm_dmax: &[f64]| -> (Vec<f64>, f64) {
        let mut f_int = vec![0.0; n_dof];
        k_beam.spmv(u_vec, &mut f_int).unwrap();
        for node in a0_node..n_nodes {
            let w_seg = if node == a0_node || node == n_nodes - 1 {
                0.5 * dx_el
            } else {
                dx_el
            };
            let coh = dcb_law.eval_normal(2.0 * u_vec[2 * node], comm_dmax[node]);
            f_int[2 * node] += (b_dcb * w_seg) * coh.t_n;
        }
        let mut r_free = vec![0.0; nf];
        let mut r_sq = 0.0_f64;
        for (fi, &g) in free_dofs.iter().enumerate() {
            r_free[fi] = f_int[g];
            r_sq += f_int[g] * f_int[g];
        }
        (r_free, r_sq.sqrt())
    };

    let n_disp_steps = 120usize;
    let delta_max = 0.008_f64;
    let mut u = vec![0.0; n_dof];
    let mut u_prev = vec![0.0; n_dof];
    let mut committed_dmax = vec![0.0_f64; n_nodes];
    let mut ver = VersionChain::new();
    let mut cached_sym: Option<Box<dyn kits::algebra::SymbolicFactor>> = None;
    let mut prop_rel_errs = Vec::new();

    for step in 1..=n_disp_steps {
        let delta_tot = delta_max * (step as f64) / (n_disp_steps as f64);
        let u_saved = u.clone();
        if step > 1 {
            for i in 0..n_dof {
                u[i] = 2.0 * u_saved[i] - u_prev[i];
            }
        }
        u[0] = 0.5 * delta_tot;
        u[n_dof - 2] = 0.0;
        u[n_dof - 1] = 0.0;

        let mut converged = false;
        for iter in 0..100 {
            let (r_free, r_norm) = eval_dcb_residual(&u, &committed_dmax);
            if r_norm < 1e-7 {
                converged = true;
                break;
            }
            let mut k_free_b = SparseMatrixBuilder::new(nf, nf, MatrixStorage::General);
            for col in 0..n_dof {
                let fc = full_to_free[col];
                if fc == usize::MAX {
                    continue;
                }
                for idx in k_beam.col_ptrs()[col]..k_beam.col_ptrs()[col + 1] {
                    let fr = full_to_free[k_beam.row_indices()[idx]];
                    if fr != usize::MAX {
                        k_free_b.add_entry(fr, fc, k_beam.values()[idx]);
                    }
                }
            }
            for node in a0_node..n_nodes {
                let w_seg = if node == a0_node || node == n_nodes - 1 {
                    0.5 * dx_el
                } else {
                    dx_el
                };
                let area_i = b_dcb * w_seg;
                let coh = dcb_law.eval_normal(2.0 * u[2 * node], committed_dmax[node]);
                let fd = full_to_free[2 * node];
                if fd != usize::MAX {
                    let k_eff = if iter < 25 {
                        2.0 * area_i * coh.k_n
                    } else {
                        let k_sec = (1.0 - coh.damage) * dcb_law.k_init;
                        2.0 * area_i * (0.25 * coh.k_n + 0.75 * k_sec.max(0.0))
                    };
                    k_free_b.add_entry(fd, fd, k_eff);
                }
            }
            let k_free = k_free_b.freeze().unwrap();
            if cached_sym.is_none() {
                ver = ver.bump_pattern();
                cached_sym = Some(solver.analyze(&k_free.pattern(), ver.pattern).unwrap());
            } else {
                ver = ver.bump_numeric();
            }
            let fac = solver
                .factorize(cached_sym.as_deref().unwrap(), &k_free, ver.numeric)
                .unwrap();
            let neg_r: Vec<f64> = r_free.iter().map(|v| -v).collect();
            let mut du = vec![0.0; nf];
            fac.solve(&neg_r, &mut du).unwrap();

            let mut alpha = if iter < 25 { 1.0 } else { 0.35 };
            for _ in 0..8 {
                let mut u_cand = u.clone();
                for (fi, &g) in free_dofs.iter().enumerate() {
                    u_cand[g] += alpha * du[fi];
                }
                let (_, rc) = eval_dcb_residual(&u_cand, &committed_dmax);
                if rc < r_norm || alpha <= 0.0625 {
                    u = u_cand;
                    break;
                }
                alpha *= 0.5;
            }
        }
        assert!(converged, "DCB cohesive step {step} failed to converge");
        u_prev = u_saved;
        for node in a0_node..n_nodes {
            let coh = dcb_law.eval_normal(2.0 * u[2 * node], committed_dmax[node]);
            committed_dmax[node] = coh.delta_max;
        }

        if delta_tot >= 0.003 {
            let mut f_reac = vec![0.0; n_dof];
            k_beam.spmv(&u, &mut f_reac).unwrap();
            let p_comp = f_reac[0];
            let p_will = ((2.0 / (3.0 * delta_tot))
                * (b_dcb * dcb_law.g_c).powf(1.5)
                * ei_arm.sqrt())
            .sqrt();
            prop_rel_errs.push((p_comp - p_will).abs() / p_will);
        }
    }
    let prop_mean_rel_err = prop_rel_errs.iter().sum::<f64>() / (prop_rel_errs.len() as f64);
    assert!(
        prop_mean_rel_err < 0.02,
        "Mode-I DCB Williams propagation mean_rel_err={:.3}% >= 2%",
        prop_mean_rel_err * 100.0
    );

    // --- 5D. #[cfg(unix)] C99 quasi-JIT warm cache hit + batch + 3D Hex8 FEM ---
    #[cfg(unix)]
    assert_c99_jit_constitutive_and_hex8_fem();
}
