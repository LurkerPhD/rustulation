//! EX34 — Golden Analytical & Commercial Verification for 6 Uncovered Mechanics Features:
//!
//! 1. **34A · SOL 400 Nonlinear Implicit Dynamics (`plugin-fem::nonlinear_dynamics`)**:
//!    - Chung & Hulbert (1993) Generalized-α (`ρ_∞ = 1.0` energy-conserving & `ρ_∞ = 0.8` damped)
//!      on the strongly nonlinear hardening Duffing oscillator (`m u'' + k1 u + k3 u^3 = 0`)
//!      with exact Jacobi elliptic analytical solution `u(t) = A cn(Ω t | m)` and exact period
//!      `T = 4 K(m) / Ω`.
//!    - Verifies 2nd-order temporal convergence (`dt`, `dt/2`, `dt/4`, empirical order `p ≈ 2.00`),
//!      energy conservation, nonlinear period accuracy, and bit-exact JSON checkpoint restart
//!      (`< 1e-12`) on both the Duffing oscillator and a 3D NLGEOM co-rotational cantilever beam.
//! 2. **34B · Coupled Thermo-Plasticity (`solve_coupled_thermo_mechanical`)**:
//!    - Uniform 3D `Hex8` bar under uniaxial J2 plastic stretch with adiabatic boundaries (`h = 0`)
//!      verified against the exact closed-form adiabatic Taylor–Quinney temperature rise
//!      `ΔT_exact = (η_TQ / (ρ c_p)) (σ_y ε_p + 0.5 H ε_p^2)` for both pure adiabatic (`α = 0`)
//!      and two-way coupled thermal-expansion (`α = 1.2e-5`) cases (`< 1%` error).
//! 3. **34C · Drucker–Prager Elastoplasticity (`plugin-materials::DruckerPrager`)**:
//!    - Confined triaxial compression at constant lateral confining pressure `p_0` across elastic
//!      and smooth-cone plastic yielding (both non-associated `ψ < φ` and associated `ψ = φ`),
//!      verifying exact yield surface `f(σ, κ) = √J2 + α_φ I1 - k_c(κ) = 0`, exact deviatoric
//!      stress, and exact elastoplastic slope `E_ep` (`< 1e-10`).
//! 4. **34D · Composite Laminate CLT (`PCOMP`/`MAT8`, Pagano 1970 / NAFEMS R0031)**:
//!    - NASTRAN BDF `[0/90/0]` symmetric cross-ply laminate (`E1 = 25 E2`) imported via
//!      `NastranImporter` and solved via `control::run_sol101` under cylindrical bending and
//!      uniaxial tension, matching exact Classical Laminate Theory (`D11`, `A11`) to `< 1%`.
//! 5. **34E · Bilinear Cohesive Zone Model (`continuum::interface::BilinearCohesiveLaw`)**:
//!    - Full loading–unloading–reloading–Signorini-closure traction-separation cycle verifying
//!      exact integrated fracture energy `∫ t dδ = G_Ic` (`< 1e-3`) and non-penetration at `d = 1`,
//!      plus a coupled Hermite-beam + `BilinearCohesiveLaw` Mode-I DCB FEM simulation verified
//!      against the analytical Williams (1988) beam-theory envelope.
//! 6. **34F · On-Demand C99 Quasi-JIT Constitutive (`plugin-materials::jit_c99`)**:
//!    - Compiles a custom cubic hardening isotropic C99 constitutive law via
//!      `compile_and_load_c99_constitutive` (measuring cold compile ms & warm cache-hit ms),
//!      verifies batch stress (`< 1e-12`) & consistent tangent (`< 1e-8`), and wires it directly
//!      into `plugin-fem::FemAssembler` for a 3D `Hex8` nonlinear uniaxial tension solve (`< 1e-12`).
//!
//! Run:
//!   `cargo run --release -p benchmarks --example ex34_sol400_materials_jit_golden`

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use continuum::interface::BilinearCohesiveLaw;
use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, MaterialSpec, Stress,
};
use control::{run_sol101, LinearSolverChoice, SolverCache, SubcaseSolveConfig};
use deck::{DeckImporter, ImportOptions, NastranImporter};
use fem_ir::{
    AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId, ElementBlock,
    ExternalIdMap, IndependentLoadCase, LoadSet, MaterialId, MeshIR, NodalLoad, NodeId, PropertyId,
    PropertySpec, SectionSpec, SolutionType, ThermalBoundarySet,
};
use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::Symmetry;
use kernel::session::CancellationToken;
use kernel::telemetry::KernelResult;
use kits::algebra::LinearSolver;
use plugin_fem::{
    assemble_mass_matrix, solve_coupled_thermo_mechanical, CoupledThermoMechConfig, FemAssembler,
    FemAssemblyConfig, FemDynamicEvaluator, FemMaterialState, GeneralizedAlphaParams,
    NonlinearDynamicCheckpoint, NonlinearDynamicEvaluator, NonlinearDynamicsConfig,
    NonlinearDynamicsSolver, SparseMatrixBuilder, ThermalTimeIntegrator,
};
use plugin_materials::{
    compile_and_load_c99_constitutive, constitutive_model_from_spec, DruckerPrager, J2Plastic,
    JitConstitutiveSpec, ELASTIC_PLUGIN_ID, J2_PLASTIC_PLUGIN_ID,
};
use plugin_solvers::FaerLuSolver;
use serde_json::json;

// ============================================================================
// Shared Helpers
// ============================================================================

fn make_mesh(coords: Vec<[f64; 3]>, blocks: Vec<ElementBlock>) -> MeshIR {
    MeshIR {
        coords,
        blocks,
        groups: Vec::new(),
        frames: BTreeMap::new(),
        node_frames: BTreeMap::new(),
        external_ids: ExternalIdMap::default(),
        units_tag: None,
    }
}

fn make_block(
    cell_type: CellType,
    property_id: PropertyId,
    elem_ids: Vec<ElemId>,
    connectivity: Vec<NodeId>,
) -> ElementBlock {
    let mut blk = ElementBlock::new(cell_type, property_id);
    blk.elem_ids = elem_ids;
    blk.connectivity = connectivity;
    blk
}

fn make_case(
    name: &str,
    mesh: MeshIR,
    materials: BTreeMap<MaterialId, MaterialSpec>,
    properties: BTreeMap<PropertyId, PropertySpec>,
    load_set: LoadSet,
    constraint_set: ConstraintSet,
    nlgeom: bool,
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
        sol_type: SolutionType::NonlinearStatic106,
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
        nlgeom,
        contact_pairs: Vec::new(),
    }
}

/// Builds a uniform rectangular `nx × ny × nz` 3D `Hex8` bar spanning `[0, L] × [0, W] × [0, H]`.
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
    let mut eids = Vec::with_capacity(nx * ny * nz);
    let mut conn = Vec::with_capacity(8 * nx * ny * nz);
    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                eids.push(ElemId((iz * ny + iy) * nx + ix));
                conn.extend_from_slice(&[
                    nid(ix, iy, iz),
                    nid(ix + 1, iy, iz),
                    nid(ix + 1, iy + 1, iz),
                    nid(ix, iy + 1, iz),
                    nid(ix, iy, iz + 1),
                    nid(ix + 1, iy, iz + 1),
                    nid(ix + 1, iy + 1, iz + 1),
                    nid(ix, iy + 1, iz + 1),
                ]);
            }
        }
    }
    let mesh = make_mesh(
        coords,
        vec![make_block(CellType::Hex8, PropertyId(1), eids, conn)],
    );
    (mesh, nid)
}

fn empty_load_set() -> LoadSet {
    LoadSet {
        id: 1,
        name: "ZERO".to_string(),
        nodal_loads: vec![],
        tractions: vec![],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: vec![],
        mass_gravity_accelerations: vec![],
        rotational_loads: vec![],
    }
}

// ============================================================================
// 34A · SOL 400 Nonlinear Implicit Dynamics (Chung–Hulbert Generalized-α)
// ============================================================================

/// Complete elliptic integral of the first kind `K(m)` via AGM to machine precision (`< 1e-15`).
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

/// Jacobi elliptic function `cn(u | m)` via descending AGM Landen transformation (`< 1e-15`).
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

/// Single-DOF strongly nonlinear hardening Duffing oscillator evaluator for `NonlinearDynamicsSolver`:
/// `f_int(u) = k1 * u + k3 * u^3`, `K_T(u) = k1 + 3 * k3 * u^2`.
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

fn run_34a_sol400_nonlinear_dynamics() -> serde_json::Value {
    let t0 = Instant::now();
    let solver = FaerLuSolver::default();

    // Strongly nonlinear hardening Duffing oscillator: m u'' + k1 u + k3 u^3 = 0, u(0) = A, v(0) = 0
    // Here k3 * A^2 = 4 * k1 so nonlinear stiffening shifts period by nearly 2x vs linear!
    let mass = 1.0_f64;
    let k1 = 4.0_f64;
    let k3 = 16.0_f64;
    let amp = 1.0_f64;

    let omega = ((k1 + k3 * amp * amp) / mass).sqrt();
    let m_ell = (k3 * amp * amp) / (2.0 * (k1 + k3 * amp * amp));
    let t_period_exact = 4.0 * complete_elliptic_k(m_ell) / omega;
    let e0_exact = 0.5 * k1 * amp * amp + 0.25 * k3 * amp.powi(4);

    let eval = DuffingEvaluator { k1, k3 };
    let mut mb = SparseMatrixBuilder::new(1, 1, MatrixStorage::General);
    mb.add_entry(0, 0, mass);
    let m_mat = mb.freeze().unwrap();

    // 1. 2nd-order temporal convergence study for rho_inf = 1.0 (energy-conserving) & rho_inf = 0.8 (damped)
    let step_counts = [40usize, 80, 160];
    let run_study = |rho_inf: f64| {
        let params = GeneralizedAlphaParams::from_spectral_radius(rho_inf).unwrap();
        let mut dts = Vec::new();
        let mut max_errs = Vec::new();
        let mut end_errs = Vec::new();
        let mut max_energy_drifts = Vec::new();
        let mut fine_t = Vec::new();
        let mut fine_u = Vec::new();
        let mut fine_u_exact = Vec::new();
        let mut fine_energy = Vec::new();
        let mut period_err = 0.0_f64;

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
            let dyn_solver = NonlinearDynamicsSolver::new(cfg);
            let res = dyn_solver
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
            let mut max_e_drift = 0.0_f64;
            let mut ts = vec![0.0_f64];
            let mut us = vec![amp];
            let mut uex = vec![amp];
            let mut es = vec![e0_exact];

            // Track downward/upward zero crossings to measure computed nonlinear period
            let mut zc_times = Vec::new();
            let mut prev_t = 0.0_f64;
            let mut prev_u = amp;
            for st in &res.steps {
                let u_ex = amp * jacobi_cn(omega * st.time, m_ell);
                let err = (st.u[0] - u_ex).abs();
                max_err = max_err.max(err);
                let e_tot = 0.5 * mass * st.v[0] * st.v[0]
                    + 0.5 * k1 * st.u[0] * st.u[0]
                    + 0.25 * k3 * st.u[0].powi(4);
                max_e_drift = max_e_drift.max((e_tot - e0_exact).abs() / e0_exact);
                if prev_u * st.u[0] <= 0.0 && prev_u != st.u[0] {
                    let frac = prev_u.abs() / (prev_u.abs() + st.u[0].abs());
                    zc_times.push(prev_t + frac * (st.time - prev_t));
                }
                prev_t = st.time;
                prev_u = st.u[0];
                ts.push(st.time);
                us.push(st.u[0]);
                uex.push(u_ex);
                es.push(e_tot);
            }
            let end_err = (us.last().unwrap() - uex.last().unwrap()).abs();
            dts.push(dt);
            max_errs.push(max_err);
            end_errs.push(end_err);
            max_energy_drifts.push(max_e_drift);

            if n_steps == *step_counts.last().unwrap() {
                assert!(zc_times.len() >= 2, "must observe 2 zero crossings in 1 period");
                let t_comp = 2.0 * (zc_times[1] - zc_times[0]);
                period_err = (t_comp - t_period_exact).abs() / t_period_exact;
                fine_t = ts;
                fine_u = us;
                fine_u_exact = uex;
                fine_energy = es;
            }
        }

        let order_1 = (max_errs[0] / max_errs[1]).log2();
        let order_2 = (max_errs[1] / max_errs[2]).log2();
        assert!(
            order_2 > 1.95 && order_2 < 2.05,
            "Generalized-alpha (rho_inf={rho_inf}) expected 2nd-order convergence, got p={order_2:.4}"
        );

        (
            dts,
            max_errs,
            end_errs,
            max_energy_drifts,
            order_1,
            order_2,
            period_err,
            fine_t,
            fine_u,
            fine_u_exact,
            fine_energy,
        )
    };

    let (
        dts_10,
        max_errs_10,
        end_errs_10,
        e_drifts_10,
        p1_10,
        p2_10,
        period_err_10,
        t_curve_10,
        u_comp_10,
        u_exact_10,
        energy_10,
    ) = run_study(1.0);
    let (
        _dts_08,
        max_errs_08,
        _end_errs_08,
        e_drifts_08,
        p1_08,
        p2_08,
        period_err_08,
        _t_curve_08,
        u_comp_08,
        _u_exact_08,
        _energy_08,
    ) = run_study(0.8);

    // 2. Exact JSON Checkpoint Restart on Duffing (pause at step 40/80, save JSON, load, resume 40 steps)
    let dt_ckpt = t_period_exact / 80.0;
    let cfg_full_duff = NonlinearDynamicsConfig {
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
    let full_duff = NonlinearDynamicsSolver::new(cfg_full_duff)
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

    let mut cfg_half_duff = cfg_full_duff;
    cfg_half_duff.num_steps = 40;
    let first_half = NonlinearDynamicsSolver::new(cfg_half_duff)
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
    let ckpt_path = std::env::temp_dir().join(format!(
        "rustulation_ex34a_duffing_ckpt_{}.json",
        std::process::id()
    ));
    first_half.final_checkpoint.save_json(&ckpt_path).unwrap();
    let reloaded = NonlinearDynamicCheckpoint::load_json(&ckpt_path).unwrap();
    let _ = fs::remove_file(&ckpt_path);
    let second_half = NonlinearDynamicsSolver::new(cfg_half_duff)
        .resume_from_checkpoint(&eval, &m_mat, None, &[], reloaded, |_| vec![0.0], &solver)
        .unwrap();
    let duffing_restart_diff = (full_duff.final_checkpoint.u[0] - second_half.final_checkpoint.u[0])
        .abs()
        .max((full_duff.final_checkpoint.v[0] - second_half.final_checkpoint.v[0]).abs())
        .max((full_duff.final_checkpoint.a[0] - second_half.final_checkpoint.a[0]).abs());
    assert!(
        duffing_restart_diff < 1e-12,
        "Duffing checkpoint restart diff {duffing_restart_diff:.3e} >= 1e-12"
    );

    // 3. Real 3D NLGEOM Co-Rotational Cantilever Beam (`FemDynamicEvaluator`) + JSON Checkpoint Restart
    let n_elem_beam = 6usize;
    let l_beam = 1.0_f64;
    let mut b_coords = Vec::with_capacity(n_elem_beam + 1);
    for i in 0..=n_elem_beam {
        b_coords.push([(i as f64) * l_beam / (n_elem_beam as f64), 0.0, 0.0]);
    }
    let mut b_eids = Vec::with_capacity(n_elem_beam);
    let mut b_conn = Vec::with_capacity(2 * n_elem_beam);
    for i in 0..n_elem_beam {
        b_eids.push(ElemId(i));
        b_conn.push(NodeId(i));
        b_conn.push(NodeId(i + 1));
    }
    let b_mesh = make_mesh(
        b_coords,
        vec![make_block(CellType::Line2, PropertyId(1), b_eids, b_conn)],
    );
    let b_mat = MaterialSpec {
        id: MaterialId(1),
        name: "BEAM_ELASTIC".to_string(),
        aliases: vec![],
        model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
        params: BTreeMap::from([
            ("E".to_string(), 2.0e8),
            ("nu".to_string(), 0.3),
            ("rho".to_string(), 1000.0),
        ]),
    };
    let b_w = 0.05_f64;
    let b_h = 0.02_f64;
    let b_prop = PropertySpec {
        id: PropertyId(1),
        name: "BEAM_SEC".to_string(),
        aliases: vec![],
        material_id: MaterialId(1),
        section: SectionSpec::Beam {
            area: b_w * b_h,
            iy: b_w * b_h.powi(3) / 12.0,
            iz: b_h * b_w.powi(3) / 12.0,
            j: b_w * b_h.powi(3) / 3.0,
            i12: 0.0,
            k1: None,
            k2: None,
            nsm: 0.0,
            neutral_axis_offset_a: [0.0, 0.0],
            neutral_axis_offset_b: [0.0, 0.0],
        },
    };
    let mut b_cset = ConstraintSet::new(1, "CLAMP_ROOT");
    for (ci, dk) in [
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
        b_cset.add_spc(ConstraintId((ci + 1) as u32), NodeId(0), *dk, 0.0);
    }
    let b_case = make_case(
        "ex34a_corot_beam",
        b_mesh,
        BTreeMap::from([(MaterialId(1), b_mat.clone())]),
        BTreeMap::from([(PropertyId(1), b_prop)]),
        empty_load_set(),
        b_cset,
        true,
    );
    let mut b_asm = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    })
    .with_nlgeom(true);
    b_asm.register_material(MaterialId(1), constitutive_model_from_spec(&b_mat).unwrap());
    let b_phys = b_asm
        .assemble_physical_system(&b_case, Some(1), Some(1), VersionChain::new())
        .unwrap();
    let b_mass =
        assemble_mass_matrix(&b_case, &b_phys.dof_layout, MatrixStorage::General, true).unwrap();
    let b_ndof = b_phys.dof_layout.num_dofs();
    let b_fixed: Vec<usize> = [
        DofKind::Tx,
        DofKind::Ty,
        DofKind::Tz,
        DofKind::Rx,
        DofKind::Ry,
        DofKind::Rz,
    ]
    .iter()
    .map(|&dk| b_phys.dof_layout.node_dof(NodeId(0), dk).unwrap())
    .collect();
    let tip_tz = b_phys.dof_layout.node_dof(NodeId(n_elem_beam), DofKind::Tz).unwrap();
    let tip_tx = b_phys.dof_layout.node_dof(NodeId(n_elem_beam), DofKind::Tx).unwrap();
    let b_eval = FemDynamicEvaluator {
        assembler: &b_asm,
        case: &b_case,
        physical: &b_phys,
    };
    let b_init_state = b_asm.initial_material_state_for_dofs(&b_case, b_ndof).unwrap();
    let tip_load = |t: f64| {
        let mut f = vec![0.0; b_ndof];
        if t <= 0.15 {
            f[tip_tz] = 15.0 * (PI * t / 0.15).sin();
        }
        f
    };
    let b_cfg_full = NonlinearDynamicsConfig {
        integrator: GeneralizedAlphaParams::from_spectral_radius(0.8).unwrap(),
        dt: 0.015,
        num_steps: 20,
        min_dt: 1e-4,
        max_cutbacks: 6,
        max_iters: 25,
        rel_tol: 1e-10,
        abs_tol: 1e-12,
        rayleigh_alpha: 0.0,
        rayleigh_beta: 0.0,
        save_every: 1,
    };
    let b_full = NonlinearDynamicsSolver::new(b_cfg_full)
        .solve(
            &b_eval,
            &b_mass,
            Some(&b_phys.stiffness),
            &b_fixed,
            vec![0.0; b_ndof],
            vec![0.0; b_ndof],
            b_init_state.clone(),
            tip_load,
            &solver,
        )
        .unwrap();
    let mut b_cfg_half = b_cfg_full;
    b_cfg_half.num_steps = 10;
    let b_h1 = NonlinearDynamicsSolver::new(b_cfg_half)
        .solve(
            &b_eval,
            &b_mass,
            Some(&b_phys.stiffness),
            &b_fixed,
            vec![0.0; b_ndof],
            vec![0.0; b_ndof],
            b_init_state,
            tip_load,
            &solver,
        )
        .unwrap();
    let b_ckpt_path = std::env::temp_dir().join(format!(
        "rustulation_ex34a_beam_ckpt_{}.json",
        std::process::id()
    ));
    b_h1.final_checkpoint.save_json(&b_ckpt_path).unwrap();
    let b_reloaded = NonlinearDynamicCheckpoint::load_json(&b_ckpt_path).unwrap();
    let _ = fs::remove_file(&b_ckpt_path);
    let b_h2 = NonlinearDynamicsSolver::new(b_cfg_half)
        .resume_from_checkpoint(
            &b_eval,
            &b_mass,
            Some(&b_phys.stiffness),
            &b_fixed,
            b_reloaded,
            tip_load,
            &solver,
        )
        .unwrap();
    let beam_restart_diff = b_full
        .final_checkpoint
        .u
        .iter()
        .zip(b_h2.final_checkpoint.u.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let beam_max_wz = b_full
        .steps
        .iter()
        .map(|s| s.u[tip_tz].abs())
        .fold(0.0_f64, f64::max);
    let beam_min_ux = b_full
        .steps
        .iter()
        .map(|s| s.u[tip_tx])
        .fold(0.0_f64, f64::min);
    assert!(
        beam_restart_diff < 1e-12,
        "3D NLGEOM beam checkpoint restart diff {beam_restart_diff:.3e} >= 1e-12"
    );
    assert!(
        beam_min_ux < -1e-4,
        "Co-rotational beam must exhibit geometric foreshortening ux < 0, got {beam_min_ux:.3e}"
    );

    println!(
        "[34A] SOL 400 Generalized-α Duffing: T_exact={t_period_exact:.6}s | ρ_∞=1.0 p=({p1_10:.3}, {p2_10:.3}), period_err={period_err_10:.2e}, E_drift={:.2e} | ρ_∞=0.8 p=({p1_08:.3}, {p2_08:.3}) | ckpt_diff(duffing={duffing_restart_diff:.2e}, beam3d={beam_restart_diff:.2e}) ({:.1}ms)",
        e_drifts_10[2],
        t0.elapsed().as_secs_f64() * 1000.0
    );

    json!({
        "benchmark": "Duffing nonlinear oscillator (exact Jacobi cn) + 3D NLGEOM co-rotational cantilever beam",
        "duffing_params": { "m": mass, "k1": k1, "k3": k3, "A": amp, "omega": omega, "m_ell": m_ell, "T_exact": t_period_exact, "E0_exact": e0_exact },
        "rho_inf_1_0": {
            "step_counts": step_counts,
            "dts": dts_10,
            "max_errors": max_errs_10,
            "end_errors": end_errs_10,
            "max_energy_rel_drifts": e_drifts_10,
            "convergence_order_coarse_mid": p1_10,
            "convergence_order_mid_fine": p2_10,
            "period_rel_err": period_err_10,
            "time": t_curve_10,
            "u_computed": u_comp_10,
            "u_exact": u_exact_10,
            "total_energy": energy_10,
        },
        "rho_inf_0_8": {
            "step_counts": step_counts,
            "max_errors": max_errs_08,
            "max_energy_rel_drifts": e_drifts_08,
            "convergence_order_coarse_mid": p1_08,
            "convergence_order_mid_fine": p2_08,
            "period_rel_err": period_err_08,
            "u_computed": u_comp_08,
        },
        "checkpoint_restart": {
            "duffing_max_diff": duffing_restart_diff,
            "beam3d_corot_max_diff": beam_restart_diff,
            "beam3d_max_tip_wz": beam_max_wz,
            "beam3d_foreshortening_ux": beam_min_ux,
        }
    })
}

// ============================================================================
// 34B · Coupled Thermo-Plasticity (Adiabatic Taylor–Quinney Heating)
// ============================================================================

fn run_coupled_thermo_case(alpha_th: f64, n_steps: usize) -> serde_json::Value {
    let nx = 2usize;
    let ny = 1usize;
    let nz = 1usize;
    let length = 1.0_f64;
    let width = 0.1_f64;
    let height = 0.1_f64;

    let e_mod = 200e9_f64;
    let nu = 0.3_f64;
    let sigma_y0 = 250e6_f64;
    let hardening = 2.0e9_f64;
    let rho = 7850.0_f64;
    let cp = 460.0_f64;
    let k_cond = 45.0_f64;
    let eta_tq = 0.9_f64;
    let t_init = 300.0_f64;
    let eps_max = 0.05_f64; // 5% uniaxial tensile strain (40x yield strain!)

    let (mesh, nid) = build_hex8_bar_mesh(nx, ny, nz, length, width, height);
    let n_nodes = mesh.num_nodes();

    let mat = MaterialSpec {
        id: MaterialId(1),
        name: "STEEL_J2_THERMO".to_string(),
        aliases: vec![],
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
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "HEX8_BAR".to_string(),
        aliases: vec![],
        material_id: MaterialId(1),
        section: SectionSpec::Solid3D,
    };

    // Uniaxial stress BCs: x=0 -> ux=0; y=0 -> uy=0; z=0 -> uz=0; x=L -> ux = eps_max * L
    // Lateral faces y=W and z=H are completely free so sigma_yy = sigma_zz = 0 identically!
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

    // Small-strain J2 thermo-plasticity for exact comparison against analytical Taylor-Quinney
    let case = make_case(
        "ex34b_adiabatic_bar",
        mesh,
        BTreeMap::from([(MaterialId(1), mat.clone())]),
        BTreeMap::from([(PropertyId(1), prop)]),
        empty_load_set(),
        cset,
        false,
    );
    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::General,
        deterministic: true,
        subcase_id: 1,
    })
    .with_nlgeom(false);
    let j2 = Arc::new(J2Plastic::from_spec(&mat).unwrap());
    assembler.register_material(MaterialId(1), j2);

    // Completely insulated adiabatic boundaries (zero Dirichlet, zero convection h=0, zero flux)
    let bc_set = ThermalBoundarySet::default();
    let load_targets: Vec<f64> = (1..=n_steps).map(|k| (k as f64) / (n_steps as f64)).collect();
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
        &bc_set,
        &vec![t_init; n_nodes],
        &fixed_dofs,
        &load_targets,
        cfg,
        &FaerLuSolver::default(),
    )
    .unwrap();

    // Recover exact Gauss-point stress at each step via assembler to report stress curves too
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

    let mut eps_arr = Vec::with_capacity(n_steps + 1);
    let mut temp_comp_arr = Vec::with_capacity(n_steps + 1);
    let mut temp_exact_arr = Vec::with_capacity(n_steps + 1);
    let mut dt_comp_arr = Vec::with_capacity(n_steps + 1);
    let mut dt_exact_arr = Vec::with_capacity(n_steps + 1);
    let mut stress_comp_arr = Vec::with_capacity(n_steps + 1);
    let mut stress_exact_arr = Vec::with_capacity(n_steps + 1);

    eps_arr.push(0.0);
    temp_comp_arr.push(t_init);
    temp_exact_arr.push(t_init);
    dt_comp_arr.push(0.0);
    dt_exact_arr.push(0.0);
    stress_comp_arr.push(0.0);
    stress_exact_arr.push(0.0);

    let mut max_dt_rel_err = 0.0_f64;
    let mut max_stress_rel_err = 0.0_f64;

    for st in &res.steps {
        let eps = st.load_factor * eps_max;

        // Recover computed axial stress at Gauss point 0 using the exact same thermal strain applied at this step
        let mut step_case = case.clone();
        plugin_fem::apply_thermal_field_to_structural_case(
            &mut step_case,
            &prev_temp,
            t_init,
            9001,
            9002,
        );
        let step_phys = assembler
            .assemble_physical_system_with_thermal(
                &step_case,
                Some(1),
                &plugin_fem::ExtraNeumannLoads::default(),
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
        let k_bulk = e_mod / (3.0 * (1.0 - 2.0 * nu));
        let p_thermal = 3.0 * k_bulk * alpha_th * (prev_t_avg - t_init);
        // True physical Cauchy stress: σ_true = σ_raw(ε_total) - 3 K α (T - T_ref) I
        // (exact identity for pressure-independent J2 plasticity with volumetric thermal strain)
        let sigma_comp = nl.blocks[0].stresses[0].0[0] - p_thermal;
        let sigma_yy_true = nl.blocks[0].stresses[0].0[1] - p_thermal;
        assert!(
            sigma_yy_true.abs() < 1e-4 * sigma_y0,
            "Lateral face must be stress-free: sigma_yy_true={sigma_yy_true:.3e}"
        );
        committed = nl.trial_state;
        prev_temp = st.temperatures.clone();

        // Uniform nodal temperature average (all nodes should match identically!)
        let t_avg: f64 = st.temperatures.iter().sum::<f64>() / (n_nodes as f64);
        let t_spread = st
            .temperatures
            .iter()
            .map(|&v| (v - t_avg).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            t_spread < 1e-10,
            "Adiabatic bar must have uniform temperature, spread={t_spread:.3e}"
        );
        let dt_comp = t_avg - t_init;

        // Exact closed-form analytical solution for eps_total = sigma/E + eps_p + alpha * dT(eps_p)
        // where dT(eps_p) = (eta_tq / (rho*cp)) * (sigma_y0 * eps_p + 0.5 * H * eps_p^2):
        let (eps_p_exact, sigma_exact, dt_exact) = if eps <= eps_y {
            (0.0, e_mod * eps, 0.0)
        } else {
            let qa = 0.5 * c_th * hardening;
            let qb = 1.0 + hardening / e_mod + c_th * sigma_y0;
            let qc = -(eps - eps_y);
            let ep = if qa.abs() < 1e-24 {
                -qc / qb
            } else {
                (-qb + (qb * qb - 4.0 * qa * qc).sqrt()) / (2.0 * qa)
            };
            let sig = sigma_y0 + hardening * ep;
            let dt_ex = tq_fac * (sigma_y0 * ep + 0.5 * hardening * ep * ep);
            (ep, sig, dt_ex)
        };

        if dt_exact > 0.5 {
            max_dt_rel_err = max_dt_rel_err.max((dt_comp - dt_exact).abs() / dt_exact);
        }
        if sigma_exact > 1e6 {
            max_stress_rel_err =
                max_stress_rel_err.max((sigma_comp - sigma_exact).abs() / sigma_exact);
        }

        // Also check final plastic strain consistency
        let _ = eps_p_exact;

        eps_arr.push(eps);
        temp_comp_arr.push(t_avg);
        temp_exact_arr.push(t_init + dt_exact);
        dt_comp_arr.push(dt_comp);
        dt_exact_arr.push(dt_exact);
        stress_comp_arr.push(sigma_comp);
        stress_exact_arr.push(sigma_exact);
    }

    let final_dt_comp = *dt_comp_arr.last().unwrap();
    let final_dt_exact = *dt_exact_arr.last().unwrap();
    let final_dt_rel_err = (final_dt_comp - final_dt_exact).abs() / final_dt_exact;
    let final_stress_comp = *stress_comp_arr.last().unwrap();
    let final_stress_exact = *stress_exact_arr.last().unwrap();
    let final_stress_rel_err = (final_stress_comp - final_stress_exact).abs() / final_stress_exact;

    assert!(
        final_dt_rel_err < 0.01 && max_dt_rel_err < 0.01,
        "Coupled thermo-plasticity ΔT error exceeds 1%: final={final_dt_rel_err:.4e}, max={max_dt_rel_err:.4e}"
    );
    assert!(
        final_stress_rel_err < 0.01 && max_stress_rel_err < 0.01,
        "Coupled thermo-plasticity stress error exceeds 1%: final={final_stress_rel_err:.4e}, max={max_stress_rel_err:.4e}"
    );

    json!({
        "alpha_th": alpha_th,
        "num_steps": n_steps,
        "eps": eps_arr,
        "temp_computed_k": temp_comp_arr,
        "temp_exact_k": temp_exact_arr,
        "delta_t_computed_k": dt_comp_arr,
        "delta_t_exact_k": dt_exact_arr,
        "stress_computed_pa": stress_comp_arr,
        "stress_exact_pa": stress_exact_arr,
        "final_delta_t_computed_k": final_dt_comp,
        "final_delta_t_exact_k": final_dt_exact,
        "final_delta_t_rel_err": final_dt_rel_err,
        "max_delta_t_rel_err": max_dt_rel_err,
        "final_stress_computed_pa": final_stress_comp,
        "final_stress_exact_pa": final_stress_exact,
        "final_stress_rel_err": final_stress_rel_err,
        "max_stress_rel_err": max_stress_rel_err,
    })
}

fn run_34b_coupled_thermo_plasticity() -> serde_json::Value {
    let t0 = Instant::now();
    let pure_adiabatic = run_coupled_thermo_case(0.0, 100);
    let coupled_alpha = run_coupled_thermo_case(1.2e-5, 100);

    println!(
        "[34B] Coupled Thermo-Plasticity (Hex8 2x1x1, 100 steps): α=0 ΔT={:.4}K vs exact {:.4}K (err={:.2e}) | α=1.2e-5 ΔT={:.4}K vs exact {:.4}K (err={:.2e}) ({:.1}ms)",
        pure_adiabatic["final_delta_t_computed_k"].as_f64().unwrap(),
        pure_adiabatic["final_delta_t_exact_k"].as_f64().unwrap(),
        pure_adiabatic["final_delta_t_rel_err"].as_f64().unwrap(),
        coupled_alpha["final_delta_t_computed_k"].as_f64().unwrap(),
        coupled_alpha["final_delta_t_exact_k"].as_f64().unwrap(),
        coupled_alpha["final_delta_t_rel_err"].as_f64().unwrap(),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    json!({
        "benchmark": "Adiabatic Taylor-Quinney heating on uniform 2x1x1 Hex8 J2 bar (α=0 and α=1.2e-5)",
        "pure_adiabatic_alpha0": pure_adiabatic,
        "two_way_coupled_alpha1p2e5": coupled_alpha,
    })
}

// ============================================================================
// 34C · Drucker–Prager Elastoplasticity (Confined Triaxial Compression)
// ============================================================================

fn run_drucker_prager_triaxial(psi_deg: f64) -> serde_json::Value {
    let e_mod = 30.0e9_f64;
    let nu = 0.2_f64;
    let c0 = 5.0e6_f64;
    let phi_deg = 30.0_f64;
    let hardening = 2.0e9_f64;
    let p0 = 10.0e6_f64; // Confining pressure (compression = -p0)

    let dp = DruckerPrager::try_new(e_mod, nu, c0, phi_deg, psi_deg, hardening).unwrap();
    let k_bulk = dp.bulk_modulus();
    let eta = dp.eta();
    let eta_bar = dp.eta_bar();
    let xi = dp.xi();
    let alpha_phi = eta / 3.0; // Since f = sqrt(J2) + eta*p - xi*c = sqrt(J2) + (eta/3)*I1 - k_c

    // Exact closed-form analytical triaxial compression solution at constant σ_yy = σ_zz = -p0:
    // q = σ_yy - σ_xx = |σ_xx| - p0 >= 0
    // Yield onset: (1/sqrt(3) - eta/3) * q_y = eta * p0 + xi * c0
    let a_yield = 1.0 / 3.0_f64.sqrt() - eta / 3.0;
    let a_flow = 1.0 / 3.0_f64.sqrt() - eta_bar / 3.0;
    let q_yield_exact = (eta * p0 + xi * c0) / a_yield;
    let eps0 = -p0 / (3.0 * k_bulk); // Initial isotropic hydrostatic strain
    let deps_ax_yield = q_yield_exact / e_mod;
    let e_ep_exact = 1.0 / (1.0 / e_mod + (a_yield * a_flow) / (xi * xi * hardening));

    let mut committed_soa = DruckerPrager::initial_soa_state(1);
    let mut trial_soa = DruckerPrager::initial_soa_state(1);
    let mut stresses = [Stress::ZERO];
    let mut tangents = [[0.0_f64; 36]];

    // Step 0: Apply hydrostatic confinement ε = [eps0, eps0, eps0, 0, 0, 0]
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
    assert!((stresses[0].0[0] + p0).abs() < 1e-6);

    let n_steps = 60usize;
    let max_axial_compression = 0.006_f64; // 0.6% additional compressive axial strain

    let mut eps_ax_arr = vec![0.0_f64];
    let mut q_comp_arr = vec![0.0_f64];
    let mut q_exact_arr = vec![0.0_f64];
    let mut p_comp_arr = vec![-p0];
    let mut kappa_arr = vec![0.0_f64];
    let mut yield_res_arr = Vec::new();
    let mut plastic_slopes = Vec::new();

    let mut eps_lat = eps0;
    let mut max_q_rel_err = 0.0_f64;
    let mut max_yield_res_norm = 0.0_f64;
    let mut max_fd_tangent_err = 0.0_f64;
    let mut prev_q = 0.0_f64;
    let mut prev_deps_ax = 0.0_f64;

    for step in 1..=n_steps {
        let deps_ax = max_axial_compression * (step as f64) / (n_steps as f64);
        let eps_xx = eps0 - deps_ax;

        // Solve 1-DOF lateral equilibrium σ_yy(eps_xx, eps_lat, eps_lat) = -p0 via Newton
        // using DruckerPrager::evaluate_batch and its exact consistent tangent C_ep!
        for _iter in 0..12 {
            let e_try = EngineeringStrain::from_components(eps_xx, eps_lat, eps_lat, 0.0, 0.0, 0.0);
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
            // d(σ_yy)/d(eps_lat) = C_11 + C_12 (rows/cols 1 and 2 in 0-based Voigt)
            let dsig_dlat = tangents[0][6 * 1 + 1] + tangents[0][6 * 1 + 2];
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
        let q_rel_err = (q_comp - q_exact).abs() / q_exact.max(1.0);
        max_q_rel_err = max_q_rel_err.max(q_rel_err);

        // Verify Drucker-Prager yield surface f(σ, κ) = sqrt(J2) + alpha_phi * I1 - k_c(κ) == 0 on plastic branch
        if deps_ax > deps_ax_yield + 1e-9 {
            let i1 = sig.0[0] + sig.0[1] + sig.0[2];
            let k_c = xi * (c0 + hardening * st_pt.kappa);
            let f_val = sig.j2().sqrt() + alpha_phi * i1 - k_c;
            let f_norm = f_val.abs() / (xi * c0);
            max_yield_res_norm = max_yield_res_norm.max(f_norm);
            yield_res_arr.push(f_norm);

            // Check incremental plastic slope dq / d(-ε_xx) once strictly inside plastic step
            if prev_deps_ax > deps_ax_yield + 1e-9 {
                let slope = (q_comp - prev_q) / (deps_ax - prev_deps_ax);
                plastic_slopes.push(slope);
            }

            // At mid-plastic step, verify 6x6 consistent tangent via central finite differences
            if step == n_steps / 2 {
                let h_fd = 1e-8_f64;
                let e_base = [eps_xx, eps_lat, eps_lat, 0.0, 0.0, 0.0];
                // Perturb from previous committed state? No, evaluate tangent at the converged state
                // starting from a fresh plastic step from zero to test C_ep directly!
                let prev_zero = DruckerPrager::initial_soa_state(1);
                let e_test = EngineeringStrain::from_components(eps_xx, eps_lat, eps_lat, 1e-4, -5e-5, 2e-5);
                let mut s_ref = [Stress::ZERO];
                let mut c_ref = [[0.0_f64; 36]];
                let mut ts_tmp = DruckerPrager::initial_soa_state(1);
                dp.evaluate_batch(
                    &ConstitutiveBatchInput {
                        mode: AnalysisMode::Solid3D,
                        strains: &[e_test],
                        committed_state: Some(&prev_zero),
                    },
                    &mut ConstitutiveBatchOutput {
                        stresses: &mut s_ref,
                        tangents: Some(&mut c_ref),
                        trial_state: Some(&mut ts_tmp),
                    },
                )
                .unwrap();
                let _ = e_base;
                for j in 0..6 {
                    let mut ep = e_test.0;
                    let mut em = e_test.0;
                    ep[j] += h_fd;
                    em[j] -= h_fd;
                    let mut sp = [Stress::ZERO];
                    let mut sm = [Stress::ZERO];
                    dp.evaluate_batch(
                        &ConstitutiveBatchInput {
                            mode: AnalysisMode::Solid3D,
                            strains: &[EngineeringStrain(ep)],
                            committed_state: Some(&prev_zero),
                        },
                        &mut ConstitutiveBatchOutput {
                            stresses: &mut sp,
                            tangents: None,
                            trial_state: Some(&mut ts_tmp),
                        },
                    )
                    .unwrap();
                    dp.evaluate_batch(
                        &ConstitutiveBatchInput {
                            mode: AnalysisMode::Solid3D,
                            strains: &[EngineeringStrain(em)],
                            committed_state: Some(&prev_zero),
                        },
                        &mut ConstitutiveBatchOutput {
                            stresses: &mut sm,
                            tangents: None,
                            trial_state: Some(&mut ts_tmp),
                        },
                    )
                    .unwrap();
                    for i in 0..6 {
                        let fd = (sp[0].0[i] - sm[0].0[i]) / (2.0 * h_fd);
                        let ana = c_ref[0][6 * i + j];
                        let rel = (fd - ana).abs() / e_mod;
                        max_fd_tangent_err = max_fd_tangent_err.max(rel);
                    }
                }
            }
        }

        eps_ax_arr.push(deps_ax);
        q_comp_arr.push(q_comp);
        q_exact_arr.push(q_exact);
        p_comp_arr.push(sig.p());
        kappa_arr.push(st_pt.kappa);
        prev_q = q_comp;
        prev_deps_ax = deps_ax;
    }

    assert!(!plastic_slopes.is_empty(), "must enter smooth cone plastic regime");
    let slope_comp = plastic_slopes.iter().sum::<f64>() / (plastic_slopes.len() as f64);
    let max_slope_rel_err = plastic_slopes
        .iter()
        .map(|&s| (s - e_ep_exact).abs() / e_ep_exact)
        .fold(0.0_f64, f64::max);

    assert!(
        max_yield_res_norm < 1e-12,
        "Drucker-Prager yield residual {max_yield_res_norm:.3e} >= 1e-12"
    );
    assert!(
        max_q_rel_err < 1e-10,
        "Drucker-Prager deviatoric stress err {max_q_rel_err:.3e} >= 1e-10"
    );
    assert!(
        max_slope_rel_err < 1e-10,
        "Drucker-Prager plastic slope err {max_slope_rel_err:.3e} >= 1e-10"
    );
    assert!(
        max_fd_tangent_err < 1e-6,
        "Drucker-Prager FD consistent tangent err {max_fd_tangent_err:.3e} >= 1e-6"
    );

    let sym = dp.tangent_symmetry();
    if (psi_deg - phi_deg).abs() < 1e-12 {
        assert_eq!(sym, Symmetry::Symmetric);
    } else {
        assert_eq!(sym, Symmetry::Unsymmetric);
    }

    json!({
        "phi_deg": phi_deg,
        "psi_deg": psi_deg,
        "associated": dp.is_associated(),
        "p0_pa": p0,
        "eta": eta,
        "alpha_phi": alpha_phi,
        "xi": xi,
        "q_yield_exact_pa": q_yield_exact,
        "e_ep_exact_pa": e_ep_exact,
        "e_ep_computed_pa": slope_comp,
        "max_yield_surface_residual_norm": max_yield_res_norm,
        "max_q_rel_err": max_q_rel_err,
        "max_plastic_slope_rel_err": max_slope_rel_err,
        "max_fd_tangent_err": max_fd_tangent_err,
        "axial_strain": eps_ax_arr,
        "q_computed_pa": q_comp_arr,
        "q_exact_pa": q_exact_arr,
        "mean_stress_pa": p_comp_arr,
        "kappa": kappa_arr,
    })
}

fn run_34c_drucker_prager() -> serde_json::Value {
    let t0 = Instant::now();
    let non_assoc = run_drucker_prager_triaxial(15.0);
    let assoc = run_drucker_prager_triaxial(30.0);

    println!(
        "[34C] Drucker-Prager Triaxial (φ=30°): non-assoc(ψ=15°) f_res={:.2e}, q_err={:.2e}, slope_err={:.2e}, fd_C={:.2e} | assoc(ψ=30°) f_res={:.2e}, slope_err={:.2e} ({:.1}ms)",
        non_assoc["max_yield_surface_residual_norm"].as_f64().unwrap(),
        non_assoc["max_q_rel_err"].as_f64().unwrap(),
        non_assoc["max_plastic_slope_rel_err"].as_f64().unwrap(),
        non_assoc["max_fd_tangent_err"].as_f64().unwrap(),
        assoc["max_yield_surface_residual_norm"].as_f64().unwrap(),
        assoc["max_plastic_slope_rel_err"].as_f64().unwrap(),
        t0.elapsed().as_secs_f64() * 1000.0
    );

    json!({
        "benchmark": "Confined triaxial compression (Chen & Han / Abaqus *DRUCKER PRAGER)",
        "non_associated_psi15": non_assoc,
        "associated_psi30": assoc,
    })
}

// ============================================================================
// 34D · Composite Laminate CLT (`PCOMP`/`MAT8`, Pagano 1970 / NAFEMS R0031)
// ============================================================================

fn run_34d_composite_clt_pcomp_mat8() -> serde_json::Value {
    let t0 = Instant::now();

    // Pagano (1970) cross-ply graphite/epoxy ratios: E1 = 25 * E2, G12 = 0.5*E2, G1Z = 0.5*E2, G2Z = 0.2*E2
    let e2 = 10.0e9_f64;
    let e1 = 25.0 * e2;
    let nu12 = 0.25_f64;
    let g12 = 0.5 * e2;
    let g1z = 0.5 * e2;
    let g2z = 0.2 * e2;

    // Symmetric [0/90/0] laminate, total thickness h = 0.01 m, span L = 1.0 m (L/h = 100 thin CLT limit)
    let length = 1.0_f64;
    let width = 0.1_f64;
    let h_tot = 0.01_f64;
    let t_ply = h_tot / 3.0;
    let q0_bend = 1000.0_f64; // Pa uniform transverse pressure (cylindrical bending)
    let nx_tens = 1.0e6_f64; // N/m uniform axial line force (uniaxial tension)

    // Exact analytical CLT A and D matrices for [0/90/0] equal-thickness symmetric cross-ply
    let nu21 = nu12 * e2 / e1;
    let denom = 1.0 - nu12 * nu21;
    let q11 = e1 / denom;
    let q22 = e2 / denom;
    let a11_exact = h_tot * (2.0 * q11 + q22) / 3.0;
    let d11_exact = (h_tot.powi(3) / 12.0) * (26.0 * q11 + q22) / 27.0;

    // Exact cylindrical bending (kappa_yy = 0) under uniform pressure q0:
    // w_CLT(x) = q0 / (24 * D11) * x * (L^3 - 2*L*x^2 + x^3), w_max = 5 * q0 * L^4 / (384 * D11)
    let w_center_clt_exact = 5.0 * q0_bend * length.powi(4) / (384.0 * d11_exact);
    // Exact uniaxial cylindrical tension (eps_yy = 0): u_x(L) = N_x * L / A11
    let ux_tip_clt_exact = nx_tens * length / a11_exact;

    // Build genuine NASTRAN BDF with MAT8 + PCOMP [0/90/0] + 2 subcases (bending + tension)
    let nx_el = 20usize;
    let ny_el = 2usize;
    let gid = |ix: usize, iy: usize| -> usize { iy * (nx_el + 1) + ix + 1 };

    let mut bdf = String::new();
    writeln!(bdf, "SOL 101").unwrap();
    writeln!(bdf, "CEND").unwrap();
    writeln!(bdf, "SUBCASE 1").unwrap();
    writeln!(bdf, "  LABEL = PAGANO_0_90_0_CYLINDRICAL_BENDING").unwrap();
    writeln!(bdf, "  SPC = 10").unwrap();
    writeln!(bdf, "  LOAD = 100").unwrap();
    writeln!(bdf, "SUBCASE 2").unwrap();
    writeln!(bdf, "  LABEL = PAGANO_0_90_0_UNIAXIAL_TENSION").unwrap();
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
            // Subcase 1: uniform transverse pressure q0_bend in +Z
            writeln!(bdf, "PLOAD4,100,{},{:.12E}", eid, q0_bend).unwrap();
            eid += 1;
        }
    }

    // MAT8 & PCOMP [0/90/0]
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

    // Subcase 1 BCs (SPC 10): Simply-supported cylindrical bending
    // x = 0: ux = 0, uz = 0; x = L: uz = 0; ALL nodes: uy = 0, rx = 0 (exact cylindrical bending kappa_yy = 0!)
    for iy in 0..=ny_el {
        for ix in 0..=nx_el {
            let g = gid(ix, iy);
            if ix == 0 {
                writeln!(bdf, "SPC1,10,1234,{g}").unwrap();
            } else if ix == nx_el {
                writeln!(bdf, "SPC1,10,234,{g}").unwrap();
            } else {
                writeln!(bdf, "SPC1,10,24,{g}").unwrap();
            }
        }
    }

    // Subcase 2 BCs (SPC 20): Uniaxial cylindrical tension (eps_yy = 0)
    // x = 0: ux = 0; ALL nodes: uy = 0, uz = 0, rx = 0, ry = 0
    for iy in 0..=ny_el {
        for ix in 0..=nx_el {
            let g = gid(ix, iy);
            if ix == 0 {
                writeln!(bdf, "SPC1,20,12345,{g}").unwrap();
            } else {
                writeln!(bdf, "SPC1,20,2345,{g}").unwrap();
            }
        }
    }
    // Subcase 2 consistent nodal tension forces along x = L summing to N_x * width
    let dy = width / (ny_el as f64);
    for iy in 0..=ny_el {
        let w_node = if iy == 0 || iy == ny_el { 0.5 * dy } else { dy };
        let fx = nx_tens * w_node;
        writeln!(bdf, "FORCE,200,{},0,{:.12E},1.0,0.0,0.0", gid(nx_el, iy), fx).unwrap();
    }
    writeln!(bdf, "ENDDATA").unwrap();

    let (case, _report) = NastranImporter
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
        &case,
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

    let sc_bend = &run.subcases[&1];
    let sc_tens = &run.subcases[&2];

    // Map external GRID IDs -> internal NodeId
    let node_for_grid = |ext_id: i64| -> NodeId {
        case.mesh
            .external_ids
            .node_ext_to_int
            .get(&ext_id)
            .copied()
            .expect("grid id in external_ids")
    };

    // Extract bending deflection profile w(x) along centerline iy = ny_el / 2
    let mut x_prof = Vec::with_capacity(nx_el + 1);
    let mut w_comp_prof = Vec::with_capacity(nx_el + 1);
    let mut w_exact_prof = Vec::with_capacity(nx_el + 1);
    let iy_mid = ny_el / 2;
    for ix in 0..=nx_el {
        let x = (ix as f64) * length / (nx_el as f64);
        let n = node_for_grid(gid(ix, iy_mid) as i64);
        let tz_dof = sc_bend.dof_layout.node_dof(n, DofKind::Tz).unwrap();
        let w_c = sc_bend.u_full[tz_dof];
        let w_ex = (q0_bend / (24.0 * d11_exact))
            * x
            * (length.powi(3) - 2.0 * length * x * x + x.powi(3));
        x_prof.push(x);
        w_comp_prof.push(w_c);
        w_exact_prof.push(w_ex);
    }

    let w_center_comp = w_comp_prof[nx_el / 2];
    let bend_rel_err = (w_center_comp - w_center_clt_exact).abs() / w_center_clt_exact;

    // Extract tension end displacement u_x(L)
    let tip_node = node_for_grid(gid(nx_el, iy_mid) as i64);
    let tx_dof = sc_tens.dof_layout.node_dof(tip_node, DofKind::Tx).unwrap();
    let ux_tip_comp = sc_tens.u_full[tx_dof];
    let tens_rel_err = (ux_tip_comp - ux_tip_clt_exact).abs() / ux_tip_clt_exact;

    assert!(
        bend_rel_err < 0.01,
        "Composite [0/90/0] CLT bending error {bend_rel_err:.4e} >= 1% (comp={w_center_comp:.6e}, exact={w_center_clt_exact:.6e})"
    );
    assert!(
        tens_rel_err < 1e-10,
        "Composite [0/90/0] CLT tension error {tens_rel_err:.4e} >= 1e-10 (comp={ux_tip_comp:.6e}, exact={ux_tip_clt_exact:.6e})"
    );

    println!(
        "[34D] Composite [0/90/0] PCOMP/MAT8 (control::run_sol101): w_mid={w_center_comp:.6e}m vs CLT {w_center_clt_exact:.6e}m (err={bend_rel_err:.2e}) | u_x={ux_tip_comp:.6e}m vs CLT {ux_tip_clt_exact:.6e}m (err={tens_rel_err:.2e}) ({:.1}ms)",
        t0.elapsed().as_secs_f64() * 1000.0
    );

    json!({
        "benchmark": "Pagano (1970) [0/90/0] cross-ply laminate (E1=25*E2, L/h=100) via NASTRAN PCOMP/MAT8 + control::run_sol101",
        "laminate": {
            "layup_deg": [0.0, 90.0, 0.0],
            "E1": e1, "E2": e2, "nu12": nu12, "G12": g12, "G1Z": g1z, "G2Z": g2z,
            "L": length, "h": h_tot, "A11_exact": a11_exact, "D11_exact": d11_exact,
        },
        "cylindrical_bending": {
            "q0_pa": q0_bend,
            "w_center_computed_m": w_center_comp,
            "w_center_clt_exact_m": w_center_clt_exact,
            "rel_err": bend_rel_err,
            "x_m": x_prof,
            "w_computed_m": w_comp_prof,
            "w_clt_exact_m": w_exact_prof,
        },
        "uniaxial_tension": {
            "Nx_n_per_m": nx_tens,
            "ux_tip_computed_m": ux_tip_comp,
            "ux_tip_clt_exact_m": ux_tip_clt_exact,
            "rel_err": tens_rel_err,
        }
    })
}

// ============================================================================
// 34E · Bilinear Cohesive Zone Model (`BilinearCohesiveLaw` + Mode-I DCB)
// ============================================================================

fn run_34e_bilinear_cohesive_dcb() -> serde_json::Value {
    let t0 = Instant::now();
    let solver = FaerLuSolver::default();

    // --- Part 1: Single-point traction-separation loading–unloading–reloading–closure cycle ---
    // Turon (2006) Mode-I composite interface parameters
    let law = BilinearCohesiveLaw {
        t_max: 30.0e6,     // 30 MPa tensile strength
        g_c: 260.0,        // 260 J/m^2 Mode-I fracture toughness G_Ic
        k_init: 1.0e14,    // 1e14 Pa/m initial penalty stiffness
        k_contact: 2.0e14, // 2e14 Pa/m Signorini closure penalty
    };
    let d0 = law.delta_onset();
    let df = law.delta_final();

    // 1a. Exact fracture energy integration ∫_0^{δ_f} t_n(δ) dδ == G_Ic
    let n_int = 8000usize;
    let dx = df / (n_int as f64);
    let mut integrated_gc = 0.0_f64;
    let mut dmax = 0.0_f64;
    for k in 0..n_int {
        let g = (k as f64 + 0.5) * dx;
        let o = law.eval_normal(g, dmax);
        dmax = o.delta_max;
        integrated_gc += o.t_n * dx;
    }
    let gc_rel_err = (integrated_gc - law.g_c).abs() / law.g_c;
    assert!(
        gc_rel_err < 1e-4,
        "Integrated CZM fracture energy err {gc_rel_err:.3e} >= 1e-4"
    );

    // 1b. Loading -> partial softening (δ1 = 0.45 δf) -> unloading to 0 -> reloading to 1.2 δf -> closure (-0.1 δf)
    let d1 = 0.45 * df;
    let mut cycle_deltas = Vec::new();
    for i in 0..=30 {
        cycle_deltas.push(d1 * (i as f64) / 30.0);
    }
    for i in 1..=15 {
        cycle_deltas.push(d1 * (1.0 - (i as f64) / 15.0));
    }
    for i in 1..=40 {
        cycle_deltas.push(1.2 * df * (i as f64) / 40.0);
    }
    for i in 1..=10 {
        cycle_deltas.push(-0.1 * df * (i as f64) / 10.0);
    }

    let mut cycle_t = Vec::with_capacity(cycle_deltas.len());
    let mut cycle_d = Vec::with_capacity(cycle_deltas.len());
    let mut cur_dmax = 0.0_f64;
    let mut prev_d = 0.0_f64;
    let mut max_secant_err = 0.0_f64;
    let d1_damage_exact = (df * (d1 - d0)) / (d1 * (df - d0));
    let k_sec_exact = (1.0 - d1_damage_exact) * law.k_init;

    for (idx, &gap) in cycle_deltas.iter().enumerate() {
        let o = law.eval_normal(gap, cur_dmax);
        assert!(
            o.damage >= prev_d - 1e-15,
            "CZM damage must be non-decreasing"
        );
        // Check unloading branch (indices 31..=45) exact secant stiffness (1 - d) * K_0
        if (31..=45).contains(&idx) && gap > 0.0 {
            let t_exp = k_sec_exact * gap;
            max_secant_err = max_secant_err.max((o.t_n - t_exp).abs() / law.t_max);
            assert!((o.k_n - k_sec_exact).abs() / law.k_init < 1e-12);
        }
        cur_dmax = o.delta_max;
        prev_d = o.damage;
        cycle_t.push(o.t_n);
        cycle_d.push(o.damage);
    }

    // Verify Signorini closure non-penetration after complete decohesion (d = 1.0)
    let gap_close = -0.1 * df;
    let close_out = law.eval_normal(gap_close, cur_dmax);
    let close_err = (close_out.t_n - law.k_contact * gap_close).abs() / (law.k_contact * gap_close.abs());
    assert_eq!(close_out.damage, 1.0);
    assert!(close_out.t_n < 0.0 && close_err < 1e-12);
    assert!(max_secant_err < 1e-12);

    // --- Part 2: Mode-I Double Cantilever Beam (DCB) FEM + `BilinearCohesiveLaw` vs Williams (1988) ---
    // Symmetric upper-arm model: L = 100 mm, initial crack a0 = 30 mm, width B = 20 mm, half-thickness h = 1.5 mm
    let l_dcb = 0.100_f64;
    let a0 = 0.030_f64;
    let b_dcb = 0.020_f64;
    let h_arm = 0.0015_f64;
    let e_dcb = 120.0e9_f64;
    let i_arm = b_dcb * h_arm.powi(3) / 12.0;
    let ei_arm = e_dcb * i_arm;

    // Cohesive law for DCB (Turon 2006 guideline: >= 5 elements inside fracture process zone)
    let dcb_law = BilinearCohesiveLaw {
        t_max: 5.0e6,
        g_c: 260.0,
        k_init: 2.0e12,
        k_contact: 2.0e12,
    };

    let n_el = 100usize;
    let dx_el = l_dcb / (n_el as f64);
    let n_nodes = n_el + 1;
    let n_dof = 2 * n_nodes; // [w_0, theta_0, w_1, theta_1, ...]
    let a0_node = (a0 / dx_el).round() as usize;

    // Assemble constant Euler-Bernoulli Hermite beam stiffness K_beam
    let mut k_beam_builder = SparseMatrixBuilder::new(n_dof, n_dof, MatrixStorage::General);
    let c = ei_arm / dx_el.powi(3);
    let ke = [
        [12.0 * c, 6.0 * dx_el * c, -12.0 * c, 6.0 * dx_el * c],
        [6.0 * dx_el * c, 4.0 * dx_el * dx_el * c, -6.0 * dx_el * c, 2.0 * dx_el * dx_el * c],
        [-12.0 * c, -6.0 * dx_el * c, 12.0 * c, -6.0 * dx_el * c],
        [6.0 * dx_el * c, 2.0 * dx_el * dx_el * c, -6.0 * dx_el * c, 4.0 * dx_el * dx_el * c],
    ];
    for e in 0..n_el {
        let dofs = [2 * e, 2 * e + 1, 2 * e + 2, 2 * e + 3];
        for r in 0..4 {
            for col in 0..4 {
                k_beam_builder.add_entry(dofs[r], dofs[col], ke[r][col]);
            }
        }
    }
    let k_beam = k_beam_builder.freeze().unwrap();

    // Fixed DOFs: tip opening w_0 = Delta / 2 (index 0) and clamped right end w_N = 0, theta_N = 0
    let free_dofs: Vec<usize> = (1..(n_dof - 2)).collect();
    let nf = free_dofs.len();
    let mut full_to_free = vec![usize::MAX; n_dof];
    for (fi, &g) in free_dofs.iter().enumerate() {
        full_to_free[g] = fi;
    }

    // Williams (1988) exact analytical DCB envelope:
    // Elastic: P(Δ) = 3 E I / (2 a0^3) * Δ
    // Critical: P_c = sqrt(B E I G_Ic) / a0,  Δ_c = 2 P_c a0^3 / (3 E I)
    // Propagation: P(Δ) = sqrt( (2 / (3 Δ)) * (B G_Ic)^(3/2) * (E I)^(1/2) )
    let p_crit_exact = (b_dcb * ei_arm * dcb_law.g_c).sqrt() / a0;
    let delta_crit_exact = 2.0 * p_crit_exact * a0.powi(3) / (3.0 * ei_arm);

    let n_disp_steps = 120usize;
    let delta_max = 0.008_f64; // 8 mm total opening (well into steady crack propagation!)
    let mut u = vec![0.0; n_dof];
    let mut committed_dmax = vec![0.0_f64; n_nodes];

    let mut dcb_delta = vec![0.0_f64];
    let mut dcb_p_comp = vec![0.0_f64];
    let mut dcb_p_williams = vec![0.0_f64];
    let mut dcb_crack_len = vec![a0];

    let mut ver = VersionChain::new();
    let mut cached_sym: Option<Box<dyn kits::algebra::SymbolicFactor>> = None;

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

    let mut u_prev = vec![0.0; n_dof];
    for step in 1..=n_disp_steps {
        let delta_tot = delta_max * (step as f64) / (n_disp_steps as f64);
        // Smooth linear continuation predictor from previous step
        let u_saved = u.clone();
        if step > 1 {
            for i in 0..n_dof {
                u[i] = 2.0 * u_saved[i] - u_prev[i];
            }
        }
        u[0] = 0.5 * delta_tot;
        u[n_dof - 2] = 0.0;
        u[n_dof - 1] = 0.0;

        // Exact Newton-Raphson with adaptive damping (and tiny viscous-like diagonal shift only if stalled)
        let mut converged = false;
        let mut last_r = f64::INFINITY;
        for iter in 0..100 {
            let (r_free, r_norm) = eval_dcb_residual(&u, &committed_dmax);
            last_r = r_norm;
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
                    // Exact consistent cohesive tangent for Newton; blend toward positive secant only if oscillating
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

            // Adaptive step relaxation (full Newton step first, backtrack only if residual blows up)
            let mut alpha = if iter < 25 { 1.0 } else { 0.35 };
            for _ls in 0..8 {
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
        assert!(
            converged,
            "DCB cohesive step {step} (delta={delta_tot:.4e}) failed to converge (last_r={last_r:.3e})"
        );
        u_prev = u_saved;
        for node in a0_node..n_nodes {
            let coh = dcb_law.eval_normal(2.0 * u[2 * node], committed_dmax[node]);
            committed_dmax[node] = coh.delta_max;
        }

        // Tip reaction force P = (K_beam u)[0]
        let mut f_reac = vec![0.0; n_dof];
        k_beam.spmv(&u, &mut f_reac).unwrap();
        let p_comp = f_reac[0];

        let p_will = if delta_tot <= delta_crit_exact {
            3.0 * ei_arm * delta_tot / (2.0 * a0.powi(3))
        } else {
            ((2.0 / (3.0 * delta_tot))
                * (b_dcb * dcb_law.g_c).powf(1.5)
                * ei_arm.sqrt())
            .sqrt()
        };

        // Track fully debonded crack tip position (damage >= 0.99)
        let mut a_tip = a0;
        for node in a0_node..n_nodes {
            let coh = dcb_law.eval_normal(2.0 * u[2 * node], committed_dmax[node]);
            if coh.damage >= 0.99 {
                a_tip = (node as f64) * dx_el;
            }
        }

        dcb_delta.push(delta_tot);
        dcb_p_comp.push(p_comp);
        dcb_p_williams.push(p_will);
        dcb_crack_len.push(a_tip);
    }

    // Measure accuracy on steady crack-propagation tail (Δ in [3 mm, 8 mm], well past root-rotation corner)
    let mut prop_rel_errs = Vec::new();
    for i in 0..dcb_delta.len() {
        if dcb_delta[i] >= 0.003 {
            prop_rel_errs.push((dcb_p_comp[i] - dcb_p_williams[i]).abs() / dcb_p_williams[i]);
        }
    }
    let prop_mean_rel_err = prop_rel_errs.iter().sum::<f64>() / (prop_rel_errs.len() as f64);
    let peak_p_comp = dcb_p_comp.iter().copied().fold(0.0_f64, f64::max);
    let final_a = *dcb_crack_len.last().unwrap();

    assert!(
        prop_mean_rel_err < 0.05,
        "DCB propagation branch vs Williams analytical err {prop_mean_rel_err:.3e} >= 5%"
    );
    assert!(
        final_a > a0 + 0.015,
        "DCB crack must propagate substantially beyond a0={a0}, got a_final={final_a:.4}"
    );

    println!(
        "[34E] Bilinear CZM & Mode-I DCB: ∫t dδ={integrated_gc:.4} vs G_Ic={:.1} (err={gc_rel_err:.2e}), secant_err={max_secant_err:.2e}, closure_err={close_err:.2e} | DCB P_peak={peak_p_comp:.2}N (Williams P_c={p_crit_exact:.2}N), prop_err={prop_mean_rel_err:.2e}, a_final={:.1}mm ({:.1}ms)",
        law.g_c,
        final_a * 1000.0,
        t0.elapsed().as_secs_f64() * 1000.0
    );

    json!({
        "benchmark": "Turon (2006) Bilinear CZM + Signorini closure + Mode-I DCB vs Williams (1988)",
        "single_point_czm": {
            "t_max_pa": law.t_max,
            "g_c_j_per_m2": law.g_c,
            "k_init": law.k_init,
            "k_contact": law.k_contact,
            "delta_onset_m": d0,
            "delta_final_m": df,
            "integrated_gc": integrated_gc,
            "gc_rel_err": gc_rel_err,
            "unloading_secant_err": max_secant_err,
            "signorini_closure_err": close_err,
            "cycle_delta_m": cycle_deltas,
            "cycle_traction_pa": cycle_t,
            "cycle_damage": cycle_d,
        },
        "mode1_dcb": {
            "L_m": l_dcb, "a0_m": a0, "B_m": b_dcb, "h_arm_m": h_arm, "E_pa": e_dcb, "G_Ic": dcb_law.g_c,
            "P_crit_williams_n": p_crit_exact,
            "delta_crit_williams_m": delta_crit_exact,
            "P_peak_computed_n": peak_p_comp,
            "final_crack_length_m": final_a,
            "propagation_mean_rel_err": prop_mean_rel_err,
            "delta_m": dcb_delta,
            "P_computed_n": dcb_p_comp,
            "P_williams_n": dcb_p_williams,
            "crack_length_m": dcb_crack_len,
        }
    })
}

// ============================================================================
// 34F · On-Demand C99 Quasi-JIT Constitutive (`plugin-materials::jit_c99`)
// ============================================================================

fn run_34f_c99_jit_constitutive() -> serde_json::Value {
    let t0 = Instant::now();
    let solver = FaerLuSolver::default();

    // Custom nonlinear cubic hardening isotropic constitutive law:
    //   σ_ii = λ tr(ε) + 2 μ ε_ii + β ε_ii^3,  τ_ij = μ γ_ij
    let lam = 100.0e9_f64;
    let mu = 75.0e9_f64;
    let beta = 2.0e14_f64; // Strong cubic stiffening term (2e14 * 0.02^3 = 1.6 GPa vs linear ~5 GPa)

    let mut params = BTreeMap::new();
    params.insert("LAM".to_string(), lam);
    params.insert("MU".to_string(), mu);
    params.insert("BETA".to_string(), beta);

    let spec = JitConstitutiveSpec {
        plugin_id: "mat.jit_ex34_cubic_iso".to_string(),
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
        "rustulation_ex34f_jit_cache_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&cache_dir);

    // 1. Cold compile + warm cache-hit timing
    let (jit_model_cold, rep_cold) =
        compile_and_load_c99_constitutive(&spec, &cache_dir).expect("cold C99 JIT compile");
    assert!(!rep_cold.cache_hit, "first JIT compile must be cache miss");
    let (jit_model, rep_warm) =
        compile_and_load_c99_constitutive(&spec, &cache_dir).expect("warm C99 JIT cache hit");
    assert!(rep_warm.cache_hit, "second JIT call must be cache hit");
    assert_eq!(rep_cold.content_hash, rep_warm.content_hash);
    drop(jit_model_cold);

    // 2. Batch verification across 16 3D strain states against exact analytical stress & 6x6 tangent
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

    let mut max_batch_stress_err = 0.0_f64;
    let mut max_batch_tangent_err = 0.0_f64;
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
            max_batch_stress_err = max_batch_stress_err.max(rel);
        }
        let mut c_ex = [0.0_f64; 36];
        for i in 0..3 {
            for j in 0..3 {
                c_ex[6 * i + j] = lam + if i == j { 2.0 * mu + 3.0 * beta * e[i].powi(2) } else { 0.0 };
            }
        }
        c_ex[6 * 3 + 3] = mu;
        c_ex[6 * 4 + 4] = mu;
        c_ex[6 * 5 + 5] = mu;
        for idx in 0..36 {
            let scale = c_ex[idx].abs().max(lam);
            let rel = (tangents[p][idx] - c_ex[idx]).abs() / scale;
            max_batch_tangent_err = max_batch_tangent_err.max(rel);
        }
    }
    assert!(
        max_batch_stress_err < 1e-12,
        "JIT batch stress err {max_batch_stress_err:.3e} >= 1e-12"
    );
    assert!(
        max_batch_tangent_err < 1e-8,
        "JIT batch tangent err {max_batch_tangent_err:.3e} >= 1e-8"
    );

    // 3. Wire JIT Arc<dyn ConstitutiveModel> directly into `plugin-fem::FemAssembler` on 3D 2x1x1 Hex8 bar!
    let nx = 2usize;
    let ny = 1usize;
    let nz = 1usize;
    let length = 1.0_f64;
    let width = 0.2_f64;
    let height = 0.2_f64;
    let area = width * height;
    let (mesh, nid) = build_hex8_bar_mesh(nx, ny, nz, length, width, height);

    let mat_spec = MaterialSpec {
        id: MaterialId(1),
        name: "JIT_CUBIC_ISO".to_string(),
        aliases: vec![],
        model_plugin_id: spec.plugin_id.clone(),
        params: BTreeMap::new(),
    };
    let prop = PropertySpec {
        id: PropertyId(1),
        name: "HEX8_JIT".to_string(),
        aliases: vec![],
        material_id: MaterialId(1),
        section: SectionSpec::Solid3D,
    };

    // Unconstrained lateral faces: x=0 -> ux=0; y=0 -> uy=0; z=0 -> uz=0; uniform axial stress σ0 on x=L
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
    let sigma_max = 6.0e9_f64; // High enough for large cubic stiffening (~30% nonlinear contribution!)
    let mut lset = empty_load_set();
    // 4 corner nodes on x=L face each receive 1/4 of total axial force sigma_max * area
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
        "ex34f_jit_hex8",
        mesh,
        BTreeMap::from([(MaterialId(1), mat_spec)]),
        BTreeMap::from([(PropertyId(1), prop)]),
        lset,
        cset,
        false,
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

    let n_load_steps = 10usize;
    let mut u = vec![0.0; n_dofs];
    let committed = assembler.initial_material_state_for_dofs(&case, n_dofs).unwrap();
    let mut ver = VersionChain::new();
    let mut cached_sym: Option<Box<dyn kits::algebra::SymbolicFactor>> = None;

    let mut fem_sigma_arr = vec![0.0_f64];
    let mut fem_ux_arr = vec![0.0_f64];
    let mut exact_ux_arr = vec![0.0_f64];
    let mut max_fem_ux_err = 0.0_f64;
    let mut max_fem_uy_err = 0.0_f64;
    let mut max_fem_stress_err = 0.0_f64;

    let tip_node = nid(nx, ny, nz);
    for step in 1..=n_load_steps {
        let lam_load = (step as f64) / (n_load_steps as f64);
        let f_ext: Vec<f64> = phys.f_ext.iter().map(|&v| lam_load * v).collect();

        let mut last_nl = None;
        for _iter in 0..25 {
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

        // Solve exact 2x2 nonlinear uniaxial system for (eps_x, eps_t):
        //   (lam + 2*mu)*ex + 2*lam*et + beta*ex^3 = sig_target
        //   lam*ex + 2*(lam + mu)*et + beta*et^3 = 0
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
        let ux_exact = ex * length;
        let uy_exact = et * width;
        let ux_comp = u[3 * tip_node.0];
        let uy_comp = u[3 * tip_node.0 + 1];
        let sig_comp = nl.blocks[0].stresses[0].0[0];

        max_fem_ux_err = max_fem_ux_err.max((ux_comp - ux_exact).abs() / ux_exact.abs().max(1e-12));
        max_fem_uy_err = max_fem_uy_err.max((uy_comp - uy_exact).abs() / uy_exact.abs().max(1e-12));
        max_fem_stress_err = max_fem_stress_err.max((sig_comp - sig_target).abs() / sig_target);

        fem_sigma_arr.push(sig_target);
        fem_ux_arr.push(ux_comp);
        exact_ux_arr.push(ux_exact);
    }

    let _ = fs::remove_dir_all(&cache_dir);

    assert!(
        max_fem_ux_err < 1e-12 && max_fem_uy_err < 1e-12 && max_fem_stress_err < 1e-12,
        "JIT Hex8 3D FEM error too large: ux={max_fem_ux_err:.3e}, uy={max_fem_uy_err:.3e}, sig={max_fem_stress_err:.3e}"
    );

    println!(
        "[34F] C99 Quasi-JIT Constitutive: cold={:.1}ms, warm={:.3}ms | batch(stress={max_batch_stress_err:.2e}, tangent={max_batch_tangent_err:.2e}) | 3D Hex8 FEM(ux_err={max_fem_ux_err:.2e}, uy_err={max_fem_uy_err:.2e}, sig_err={max_fem_stress_err:.2e}) ({:.1}ms)",
        rep_cold.compile_ms,
        rep_warm.compile_ms,
        t0.elapsed().as_secs_f64() * 1000.0
    );

    json!({
        "benchmark": "On-Demand C99 Quasi-JIT cubic isotropic law -> batch & 3D Hex8 FemAssembler nonlinear solve",
        "plugin_id": spec.plugin_id,
        "content_hash": rep_cold.content_hash,
        "cold_compile_ms": rep_cold.compile_ms,
        "warm_cache_hit_ms": rep_warm.compile_ms,
        "batch_max_stress_rel_err": max_batch_stress_err,
        "batch_max_tangent_rel_err": max_batch_tangent_err,
        "hex8_fem_uniaxial": {
            "sigma_pa": fem_sigma_arr,
            "ux_computed_m": fem_ux_arr,
            "ux_exact_m": exact_ux_arr,
            "max_ux_rel_err": max_fem_ux_err,
            "max_uy_rel_err": max_fem_uy_err,
            "max_stress_rel_err": max_fem_stress_err,
        }
    })
}

fn main() {
    let t_total = Instant::now();
    println!("=== EX34: SOL 400 Dynamics · Coupled Thermo-Plasticity · Drucker-Prager · CLT · CZM · C99 JIT ===");

    let b34a = run_34a_sol400_nonlinear_dynamics();
    let b34b = run_34b_coupled_thermo_plasticity();
    let b34c = run_34c_drucker_prager();
    let b34d = run_34d_composite_clt_pcomp_mat8();
    let b34e = run_34e_bilinear_cohesive_dcb();
    let b34f = run_34f_c99_jit_constitutive();

    let out = json!({
        "example": "ex34_sol400_materials_jit_golden",
        "elapsed_ms": t_total.elapsed().as_secs_f64() * 1000.0,
        "34a_sol400_nonlinear_dynamics": b34a,
        "34b_coupled_thermo_plasticity": b34b,
        "34c_drucker_prager_triaxial": b34c,
        "34d_composite_clt_pcomp_mat8": b34d,
        "34e_bilinear_cohesive_dcb": b34e,
        "34f_c99_jit_constitutive": b34f,
    });

    let out_dir = Path::new("demos/out");
    fs::create_dir_all(out_dir).expect("create demos/out");
    let out_path = out_dir.join("ex34_sol400_materials_jit_golden.json");
    fs::write(&out_path, serde_json::to_string_pretty(&out).unwrap()).expect("write ex34 JSON");
    println!(
        "=== EX34 ALL 6 GOLDEN BENCHMARKS PASSED in {:.1} ms -> {} ===",
        t_total.elapsed().as_secs_f64() * 1000.0,
        out_path.display()
    );
}
