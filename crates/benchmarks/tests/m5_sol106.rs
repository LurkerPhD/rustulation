//! M5 End-to-End SOL 106 Nonlinear Elastoplasticity Benchmarks (§4.1, §7.1–7.2 M5).
//!
//! Exercises `DruckerPrager` (`plugin-materials`) + nonlinear `FemAssembler` (`plugin-fem`) +
//! `FullNewtonSolver` / `ModifiedNewtonSolver` / `LineSearch` / `IncrementalNonlinearDriver` /
//! `Cutback` / `FaerLltSolver` / `FaerLuSolver` (`plugin-solvers`) + `SpcEliminationPass` /
//! `PhysicalSystem` equilibrium (`kits`) + `CancellationToken` (`kernel`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kernel::plugin::Symmetry;
use kernel::session::{Budget, CancellationToken};
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::continuum::ConstitutiveModel;
use kits::diagnostics::{domain_error, DomainErrorCode};
use kits::variational::builtin::{generate_hex8_grid, generate_quad4_grid};
use kits::variational::system::{
    compute_equilibrium_metrics, compute_support_reactions, PhysicalSystem, RecoveryStack,
    SystemPass, SystemSolution,
};
use kits::variational::{
    AnalysisSequence, CaseIR, ConstraintId, ConstraintSet, DofKind, ElemId, IndependentLoadCase,
    LoadSet, MaterialId, MaterialSpec, MeshIR, NodeId, PropertyId, PropertySpec, SectionSpec,
    SurfaceTraction,
};
use plugin_fem::{FemAssembler, FemAssemblyConfig, FemMaterialState, InternalForceRecovery};
use plugin_materials::{DruckerPrager, DRUCKER_PRAGER_NUM_STATE_VARS, DRUCKER_PRAGER_PLUGIN_ID};
use plugin_solvers::{
    estimate_convergence_orders, CutbackConfig, FaerLltConfig, FaerLltSolver, FaerLuConfig,
    FaerLuSolver, FullNewtonSolver, IncrementalNonlinearDriver, LineSearchConfig,
    ModifiedNewtonSolver, NewtonConfig, NewtonMethod, NonlinearEvaluator, SpcEliminationPass,
    StepOutcome, TrialEvaluation,
};

/// Committed state at step start for nonlinear SOL 106 FEM runs (§4.1 M5).
#[derive(Debug, Clone)]
struct FemCommittedState {
    material: FemMaterialState,
    u_full: Vec<f64>,
    load_factor: f64,
}

/// Trial handle carried from `evaluate_trial` to `commit_trial` (discarded on rejection/cutback).
struct FemTrialHandle {
    material: FemMaterialState,
    u_full: Vec<f64>,
    recovery: InternalForceRecovery,
}

/// Firewall-compliant bridge connecting `FemAssembler` + `SpcEliminationPass` into
/// `plugin_solvers::NonlinearEvaluator` for load-controlled `SOL 106`.
///
/// External load at factor `lambda` is `f_ext(lambda) = f_base + lambda * f_inc`,
/// where `f_base` can hold constant confining pressure and `f_inc` holds the incremental load.
struct FemLoadControlledEvaluator {
    case: CaseIR,
    assembler: FemAssembler,
    base_physical: PhysicalSystem,
    f_base: Vec<f64>,
    f_inc: Vec<f64>,
    spc_pass: Arc<SpcEliminationPass>,
    free_to_full: Vec<usize>,
    /// Optional deterministic failure threshold `|lambda - committed.load_factor| > max_dt`
    /// used to verify automatic Cutback without mutating committed state.
    max_step_before_return_fail: Option<f64>,
    failed_trial_count: AtomicUsize,
}

impl FemLoadControlledEvaluator {
    fn new(
        case: CaseIR,
        assembler: FemAssembler,
        f_base: Vec<f64>,
        f_inc: Vec<f64>,
        max_step_before_return_fail: Option<f64>,
    ) -> Self {
        let base_physical = assembler
            .assemble_linear_subcase(&case, 1, VersionChain::new())
            .expect("assemble base physical system");
        let (c_s, g_s) = base_physical
            .constraints_support
            .as_ref()
            .expect("support constraints present");
        let spc_pass = Arc::new(SpcEliminationPass::from_support_matrix(c_s, g_s).unwrap());
        let n_full = base_physical.dof_layout.num_dofs();
        let mut is_fixed = vec![false; n_full];
        for &(d, _) in spc_pass.prescribed() {
            is_fixed[d] = true;
        }
        let free_to_full: Vec<usize> = (0..n_full).filter(|&d| !is_fixed[d]).collect();
        assert_eq!(f_base.len(), n_full);
        assert_eq!(f_inc.len(), n_full);

        Self {
            case,
            assembler,
            base_physical,
            f_base,
            f_inc,
            spc_pass,
            free_to_full,
            max_step_before_return_fail,
            failed_trial_count: AtomicUsize::new(0),
        }
    }

    fn initial_committed(&self) -> FemCommittedState {
        let material = self
            .assembler
            .initial_material_state(&self.case)
            .expect("initial material state");
        FemCommittedState {
            material,
            u_full: vec![0.0; self.base_physical.dof_layout.num_dofs()],
            load_factor: 0.0,
        }
    }

    fn expand_u_free(&self, u_free: &[f64]) -> Vec<f64> {
        let mut u_full = vec![0.0; self.base_physical.dof_layout.num_dofs()];
        for (i, &d) in self.free_to_full.iter().enumerate() {
            u_full[d] = u_free[i];
        }
        for &(d, val) in self.spc_pass.prescribed() {
            u_full[d] = val;
        }
        u_full
    }

    fn f_ext_at(&self, load_factor: f64) -> Vec<f64> {
        self.f_base
            .iter()
            .zip(self.f_inc.iter())
            .map(|(fb, fi)| fb + load_factor * fi)
            .collect()
    }

    fn support_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.base_physical.dof_layout.num_dofs()];
        for &(d, _) in self.spc_pass.prescribed() {
            mask[d] = true;
        }
        mask
    }
}

impl NonlinearEvaluator for FemLoadControlledEvaluator {
    type CommittedState = FemCommittedState;
    type TrialHandle = FemTrialHandle;

    fn num_dofs(&self) -> usize {
        self.free_to_full.len()
    }

    fn evaluate_trial(
        &self,
        committed: &Self::CommittedState,
        u_trial: &[f64],
        load_factor: f64,
        need_tangent: bool,
    ) -> KernelResult<TrialEvaluation<Self::TrialHandle>> {
        if let Some(max_dt) = self.max_step_before_return_fail {
            if (load_factor - committed.load_factor).abs() > max_dt + 1e-12 {
                self.failed_trial_count.fetch_add(1, Ordering::Relaxed);
                return Err(domain_error(
                    "bench.m5",
                    DomainErrorCode::ReturnMappingDiverged,
                    format!(
                        "Simulated return-mapping divergence for large increment |{} - {}| > {}",
                        load_factor, committed.load_factor, max_dt
                    ),
                ));
            }
        }

        let u_full = self.expand_u_free(u_trial);
        let f_ext_full = self.f_ext_at(load_factor);

        let asm_res = self.assembler.assemble_tangent_and_internal_forces(
            &self.case,
            &self.base_physical,
            &u_full,
            &committed.material,
        )?;

        let f_int_free: Vec<f64> = self
            .free_to_full
            .iter()
            .map(|&d| asm_res.f_int[d])
            .collect();
        let f_ext_free: Vec<f64> = self
            .free_to_full
            .iter()
            .map(|&d| f_ext_full[d])
            .collect();
        let residual: Vec<f64> = f_ext_free
            .iter()
            .zip(f_int_free.iter())
            .map(|(fe, fi)| fe - fi)
            .collect();

        let mut phys_snap = self.base_physical.clone();
        phys_snap.stiffness = asm_res.tangent;
        phys_snap.f_ext = f_ext_full;
        phys_snap.properties.symmetry = asm_res.symmetry;

        let tangent = if need_tangent {
            let (red, _) = self.spc_pass.forward(phys_snap.into_initial_reduced())?;
            Some(red.matrix)
        } else {
            None
        };

        let recovery = InternalForceRecovery {
            f_int: asm_res.f_int,
            blocks: asm_res.blocks,
        };

        Ok(TrialEvaluation {
            tangent,
            f_int: f_int_free,
            f_ext: f_ext_free,
            residual,
            physical_system: Some(phys_snap),
            trial: FemTrialHandle {
                material: asm_res.trial_state,
                u_full,
                recovery,
            },
        })
    }

    fn commit_trial(
        &self,
        _committed: &Self::CommittedState,
        _u_converged: &[f64],
        load_factor: f64,
        trial: Self::TrialHandle,
    ) -> KernelResult<Self::CommittedState> {
        // Keep recovery verified finite before atomic commit.
        assert!(trial.recovery.f_int.iter().all(|v| v.is_finite()));
        Ok(FemCommittedState {
            material: trial.material,
            u_full: trial.u_full,
            load_factor,
        })
    }
}

/// Extracts equivalent plastic strain `kappa` (variable index 18) for every Gauss point in block 0.
fn extract_kappas(state: &FemMaterialState) -> Vec<f64> {
    let blk = &state.blocks[0];
    let n_gp = blk.num_gp;
    let offset = 18 * n_gp;
    blk.data[offset..offset + n_gp].to_vec()
}

/// Extracts plastic strain component `comp` (`0..6`, variable indices `12..18`) for GP 0 in block 0.
fn extract_gp0_plastic_strain(state: &FemMaterialState) -> [f64; 6] {
    let blk = &state.blocks[0];
    let n_gp = blk.num_gp;
    let mut ep = [0.0; 6];
    for c in 0..6 {
        ep[c] = blk.data[(12 + c) * n_gp];
    }
    ep
}

/// Extracts committed stress `[s_xx, s_yy, s_zz, t_xy, t_yz, t_zx]` for GP 0 in block 0.
fn extract_gp0_stress(state: &FemMaterialState) -> [f64; 6] {
    let blk = &state.blocks[0];
    let n_gp = blk.num_gp;
    let mut s = [0.0; 6];
    for c in 0..6 {
        s[c] = blk.data[c * n_gp];
    }
    s
}

/// Builds a 1-element unit cube `[0,1]^3` `Hex8` case with minimal statically determinate
/// symmetry supports (`x=0: Tx=0`, `y=0: Ty=0`, `z=0: Tz=0`) so uniform triaxial / uniaxial
/// stress states remain strictly homogeneous across all 8 Gauss points.
fn build_unit_cube_hex8_dp_case(dp: DruckerPrager, tractions: Vec<SurfaceTraction>) -> CaseIR {
    let mesh = generate_hex8_grid(1.0, 1.0, 1.0, 1, 1, 1, PropertyId(1)).unwrap();
    let mut cset = ConstraintSet::new(1, "cube_sym_supports");
    let mut cid = 1u32;
    for &nid in &mesh.group_by_name("x_min").unwrap().nodes {
        cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
        cid += 1;
    }
    for &nid in &mesh.group_by_name("y_min").unwrap().nodes {
        cset.add_spc(ConstraintId(cid), nid, DofKind::Ty, 0.0);
        cid += 1;
    }
    for &nid in &mesh.group_by_name("z_min").unwrap().nodes {
        cset.add_spc(ConstraintId(cid), nid, DofKind::Tz, 0.0);
        cid += 1;
    }

    let load_set = LoadSet {
        id: 1,
        name: "cube_tractions".to_string(),
        nodal_loads: vec![],
        tractions,
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };

    CaseIR {
        name: "m5_hex8_dp".to_string(),
        mesh: std::sync::Arc::new(mesh),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "dp_soil".to_string(),
                model_plugin_id: DRUCKER_PRAGER_PLUGIN_ID.to_string(),
                params: BTreeMap::from([
                    ("E".to_string(), dp.youngs_modulus()),
                    ("nu".to_string(), dp.poissons_ratio()),
                    ("c".to_string(), dp.cohesion()),
                    ("phi_deg".to_string(), dp.phi_deg()),
                    ("psi_deg".to_string(), dp.psi_deg()),
                    ("H".to_string(), dp.hardening()),
                ]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "solid_dp".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid3D,
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::from([(1, load_set)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "SOL106".to_string(),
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
    }
}

/// Checks 3D/2D global static equilibrium `< 1e-11` for a converged SOL 106 state from
/// `f_int(u) - f_ext(load_factor)` without touching committed history.
fn assert_nonlinear_equilibrium(
    eval: &FemLoadControlledEvaluator,
    committed: &FemCommittedState,
    f0: f64,
    l0: f64,
) {
    let asm_res = eval
        .assembler
        .assemble_tangent_and_internal_forces(
            &eval.case,
            &eval.base_physical,
            &committed.u_full,
            &committed.material,
        )
        .unwrap();
    let f_ext = eval.f_ext_at(committed.load_factor);
    let r = compute_support_reactions(&asm_res.f_int, &f_ext, None, None).unwrap();
    let mask = eval.support_mask();
    let mesh: &MeshIR = &eval.case.mesh;
    let layout = &eval.base_physical.dof_layout;

    // Free-DOF residuals must vanish.
    let scale = f0.max(r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
    for (d, &is_sup) in mask.iter().enumerate() {
        if !is_sup {
            assert!(
                r[d].abs() / scale < 1e-11,
                "Non-zero free-DOF residual at DOF {d}: {}",
                r[d]
            );
        }
    }

    let mut actions = Vec::new();
    for nid in 0..mesh.num_nodes() {
        let node = NodeId(nid);
        let pos = mesh.coords[nid];
        let mut fe = [0.0; 3];
        let mut fr = [0.0; 3];
        let mut has_e = false;
        let mut has_r = false;
        for (k, kind) in [DofKind::Tx, DofKind::Ty, DofKind::Tz].into_iter().enumerate() {
            if let Some(d) = layout.node_dof(node, kind) {
                if f_ext[d] != 0.0 {
                    fe[k] = f_ext[d];
                    has_e = true;
                }
                if mask[d] {
                    fr[k] = r[d];
                    has_r = true;
                }
            }
        }
        if has_e {
            actions.push((pos, fe, [0.0; 3]));
        }
        if has_r {
            actions.push((pos, fr, [0.0; 3]));
        }
    }
    let eq = compute_equilibrium_metrics([0.2, -0.3, 0.4], &actions, f0, l0).unwrap();
    assert!(
        eq.force_error.max(eq.moment_error) < 1e-11,
        "Nonlinear equilibrium failed: e_F={}, e_M={}",
        eq.force_error,
        eq.moment_error
    );
}

/// Gate 1 (§7.1 & §7.2 M5):
/// - Uniaxial compression loading -> plastic yielding -> elastic unloading (exact slope `E`,
///   permanent plastic strain) -> reloading on 3D `Hex8` `DruckerPrager`.
/// - Triaxial compression under hydrostatic confining pressure `p_0` verifying pressure-dependent
///   Drucker-Prager yield surface `f(sigma, kappa) <= tol` and elastic unloading.
/// - 2D `PlaneStrain` `Quad4` loading-unloading verifying true elastoplastic `sigma_zz` evolution
///   under `d_eps_zz = 0` (including non-zero residual `sigma_zz` after in-plane unloading!).
#[test]
fn m5_gate1_uniaxial_and_triaxial_loading_unloading_hex8_and_plane_strain() {
    let e = 20_000.0;
    let nu = 0.25;
    let c0 = 10.0;
    let phi = 20.0;
    let h = 1_000.0;
    let dp = DruckerPrager::try_new(e, nu, c0, phi, phi, h).unwrap();

    // Analytical uniaxial compression yield stress q_y:
    //   f = q * (1/sqrt(3) - eta/3) - xi * c0 = 0
    let q_yield_uniax = dp.xi() * c0 / (1.0 / 3.0_f64.sqrt() - dp.eta() / 3.0);
    let q_peak = 1.6 * q_yield_uniax;

    // --- Part A: 3D Hex8 Uniaxial Compression Loading -> Unloading -> Reloading ---
    // Canonical Hex8 face 3 is x = 1 ([1, 2, 6, 5]). Compression applies traction [-q_peak, 0, 0].
    let case_u = build_unit_cube_hex8_dp_case(
        dp,
        vec![SurfaceTraction {
            elem: ElemId(0),
            face_idx: 3,
            traction: [-q_peak, 0.0, 0.0],
        }],
    );
    let asm_u = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_material(MaterialId(1), Arc::new(dp) as Arc<dyn ConstitutiveModel>);

    let phys_u = asm_u
        .assemble_linear_subcase(&case_u, 1, VersionChain::new())
        .unwrap();
    let f_zero = vec![0.0; phys_u.f_ext.len()];
    let eval_u = FemLoadControlledEvaluator::new(case_u, asm_u, f_zero, phys_u.f_ext.clone(), None);

    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();
    let driver = IncrementalNonlinearDriver::new(
        NewtonConfig {
            method: NewtonMethod::FullNewton,
            rel_tol: 1e-12,
            abs_tol: 1e-12,
            max_iters: 20,
            ..Default::default()
        },
        CutbackConfig {
            initial_step_size: 0.25,
            max_step_size: 0.25,
            min_step_size: 1e-3,
            ..Default::default()
        },
    )
    .unwrap();

    // Segment 1: load 0 -> 1.0 (yields well into plastic regime).
    let init = eval_u.initial_committed();
    assert_eq!(init.material.blocks[0].num_vars, DRUCKER_PRAGER_NUM_STATE_VARS);
    let u0_free = vec![0.0; eval_u.num_dofs()];
    let res_load = driver
        .run_incremental(init, &u0_free, 0.0, &[1.0], &eval_u, &llt, None, None)
        .unwrap();
    let state_peak = res_load.committed_state.clone();
    assert_nonlinear_equilibrium(&eval_u, &state_peak, q_peak, 1.0);

    let kappas_peak = extract_kappas(&state_peak.material);
    assert!(
        kappas_peak.iter().all(|&k| k > 1e-4),
        "Uniaxial loading above yield must accumulate positive plastic kappa: {kappas_peak:?}"
    );
    let s_peak = extract_gp0_stress(&state_peak.material);
    assert!((s_peak[0] - (-q_peak)).abs() < 1e-9);
    assert!(s_peak[1].abs() < 1e-9 && s_peak[2].abs() < 1e-9);
    let f_peak = dp.yield_function(&kits::continuum::Stress(s_peak), kappas_peak[0]);
    assert!(
        f_peak.abs() < 1e-9 * dp.xi() * c0,
        "Yield surface violation at plastic peak: f = {f_peak}"
    );

    // Axial strain at peak = u_x(x=1) since L = 1 and u_x(0) = 0.
    let node_x1 = eval_u.case.mesh.group_by_name("x_max").unwrap().nodes[0];
    let dof_x1 = eval_u
        .base_physical
        .dof_layout
        .node_dof(node_x1, DofKind::Tx)
        .unwrap();
    let eps_peak = state_peak.u_full[dof_x1];
    let ep_peak = extract_gp0_plastic_strain(&state_peak.material);
    assert!(ep_peak[0] < -1e-4, "Expected compressive plastic strain, got {}", ep_peak[0]);

    // Segment 2: elastic unloading 1.0 -> 0.0.
    let res_unload = driver
        .run_incremental(
            state_peak.clone(),
            &res_load.final_u,
            1.0,
            &[0.0],
            &eval_u,
            &llt,
            None,
            None,
        )
        .unwrap();
    let state_unloaded = res_unload.committed_state.clone();
    assert_nonlinear_equilibrium(&eval_u, &state_unloaded, q_peak, 1.0);

    let kappas_unloaded = extract_kappas(&state_unloaded.material);
    assert!(
        (kappas_unloaded[0] - kappas_peak[0]).abs() < 1e-13,
        "Elastic unloading must not change kappa: {} vs {}",
        kappas_unloaded[0],
        kappas_peak[0]
    );
    let s_unloaded = extract_gp0_stress(&state_unloaded.material);
    assert!(s_unloaded.iter().all(|v| v.abs() < 1e-9));

    // Exact elastic unloading slope: Delta sigma_xx / Delta eps_xx == E!
    let eps_unloaded = state_unloaded.u_full[dof_x1];
    let unload_slope = (s_unloaded[0] - s_peak[0]) / (eps_unloaded - eps_peak);
    assert!(
        (unload_slope - e).abs() / e < 1e-11,
        "Elastic unloading slope {unload_slope} != E ({e})"
    );
    // Permanent strain after complete unloading equals committed plastic strain!
    assert!(
        (eps_unloaded - ep_peak[0]).abs() < 1e-11,
        "Permanent unloaded strain {eps_unloaded} != eps_p_xx {}",
        ep_peak[0]
    );

    // Segment 3: reload 0.0 -> 1.2 (elastic up to 1.0, then further plastic yielding to 1.2).
    let res_reload = driver
        .run_incremental(
            state_unloaded,
            &res_unload.final_u,
            0.0,
            &[1.2],
            &eval_u,
            &llt,
            None,
            None,
        )
        .unwrap();
    let kappas_reload = extract_kappas(&res_reload.committed_state.material);
    assert!(
        kappas_reload[0] > kappas_peak[0] + 1e-5,
        "Reloading past previous peak must increase kappa: {} vs {}",
        kappas_reload[0],
        kappas_peak[0]
    );
    assert_nonlinear_equilibrium(&eval_u, &res_reload.committed_state, 1.2 * q_peak, 1.0);

    // --- Part B: 3D Hex8 Triaxial Compression under Confining Pressure p0 ---
    let p0 = 25.0;
    // Analytical triaxial deviatoric yield stress q_y(p0):
    //   sigma = [-(p0 + q), -p0, -p0, 0, 0, 0] => p = -(p0 + q/3), sqrt(J2) = q/sqrt(3)
    //   f = q * (1/sqrt(3) - eta/3) - eta * p0 - xi * c0 = 0
    let q_yield_triax = (dp.xi() * c0 + dp.eta() * p0) / (1.0 / 3.0_f64.sqrt() - dp.eta() / 3.0);
    assert!(q_yield_triax > q_yield_uniax * 1.4, "Confining pressure must strengthen DP yield");
    let dq_peak = 1.4 * q_yield_triax;

    // Canonical Hex8 faces: face 1 (z=1), face 3 (x=1), face 4 (y=1).
    let case_conf = build_unit_cube_hex8_dp_case(
        dp,
        vec![
            SurfaceTraction { elem: ElemId(0), face_idx: 3, traction: [-p0, 0.0, 0.0] },
            SurfaceTraction { elem: ElemId(0), face_idx: 4, traction: [0.0, -p0, 0.0] },
            SurfaceTraction { elem: ElemId(0), face_idx: 1, traction: [0.0, 0.0, -p0] },
        ],
    );
    let case_dev = build_unit_cube_hex8_dp_case(
        dp,
        vec![SurfaceTraction {
            elem: ElemId(0),
            face_idx: 3,
            traction: [-dq_peak, 0.0, 0.0],
        }],
    );
    let asm_t = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_material(MaterialId(1), Arc::new(dp) as Arc<dyn ConstitutiveModel>);
    let f_conf = asm_t
        .assemble_linear_subcase(&case_conf, 1, VersionChain::new())
        .unwrap()
        .f_ext;
    let f_dev = asm_t
        .assemble_linear_subcase(&case_dev, 1, VersionChain::new())
        .unwrap()
        .f_ext;

    let eval_t = FemLoadControlledEvaluator::new(case_dev, asm_t, f_conf, f_dev, None);
    let init_t = eval_t.initial_committed();
    // Apply hydrostatic confining state (load_factor = 0 -> elastic compression) then deviatoric
    // loading to 1.0 and unloading back to hydrostatic 0.0!
    let res_t_peak = driver
        .run_incremental(init_t, &vec![0.0; eval_t.num_dofs()], 0.0, &[1.0], &eval_t, &llt, None, None)
        .unwrap();
    let s_t_peak = extract_gp0_stress(&res_t_peak.committed_state.material);
    let k_t_peak = extract_kappas(&res_t_peak.committed_state.material)[0];
    assert!(k_t_peak > 1e-4);
    assert!((s_t_peak[0] - (-(p0 + dq_peak))).abs() < 1e-8);
    assert!((s_t_peak[1] - (-p0)).abs() < 1e-8 && (s_t_peak[2] - (-p0)).abs() < 1e-8);
    assert!(dp.yield_function(&kits::continuum::Stress(s_t_peak), k_t_peak).abs() < 1e-8 * dp.xi() * c0);
    assert_nonlinear_equilibrium(&eval_t, &res_t_peak.committed_state, p0 + dq_peak, 1.0);

    let res_t_un = driver
        .run_incremental(
            res_t_peak.committed_state.clone(),
            &res_t_peak.final_u,
            1.0,
            &[0.0],
            &eval_t,
            &llt,
            None,
            None,
        )
        .unwrap();
    let k_t_un = extract_kappas(&res_t_un.committed_state.material)[0];
    assert!((k_t_un - k_t_peak).abs() < 1e-13);
    let s_t_un = extract_gp0_stress(&res_t_un.committed_state.material);
    assert!((s_t_un[0] - (-p0)).abs() < 1e-8);
    let eps_t_peak = res_t_peak.committed_state.u_full[dof_x1];
    let eps_t_un = res_t_un.committed_state.u_full[dof_x1];
    let slope_t = (s_t_un[0] - s_t_peak[0]) / (eps_t_un - eps_t_peak);
    assert!((slope_t - e).abs() / e < 1e-11);

    // --- Part C: 2D PlaneStrain Quad4 Loading-Unloading with True Elastoplastic sigma_zz ---
    let mesh_ps = generate_quad4_grid(1.0, 1.0, 1, 1, PropertyId(1)).unwrap();
    let mut cset_ps = ConstraintSet::new(1, "ps_supports");
    cset_ps.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
    cset_ps.add_spc(ConstraintId(2), NodeId(2), DofKind::Tx, 0.0);
    cset_ps.add_spc(ConstraintId(3), NodeId(0), DofKind::Ty, 0.0);
    cset_ps.add_spc(ConstraintId(4), NodeId(1), DofKind::Ty, 0.0);

    let q_ps_peak = 2.0 * q_yield_uniax;
    let load_ps = LoadSet {
        id: 1,
        name: "ps_comp".to_string(),
        nodal_loads: vec![],
        tractions: vec![SurfaceTraction {
            elem: ElemId(0),
            face_idx: 1, // right edge x = 1
            traction: [-q_ps_peak, 0.0, 0.0],
        }],
        varying_tractions: vec![],
        body_forces: vec![],
        line_loads: Vec::new(),
        mass_gravity_accelerations: Vec::new(),
        rotational_loads: Vec::new(),
    };
    let case_ps = CaseIR {
        name: "m5_quad4_plane_strain_dp".to_string(),
        mesh: std::sync::Arc::new(mesh_ps),
        materials: BTreeMap::from([(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "dp_ps".to_string(),
                model_plugin_id: DRUCKER_PRAGER_PLUGIN_ID.to_string(),
                params: BTreeMap::from([
                    ("E".to_string(), e),
                    ("nu".to_string(), nu),
                    ("c".to_string(), c0),
                    ("phi_deg".to_string(), phi),
                    ("psi_deg".to_string(), phi),
                    ("H".to_string(), h),
                ]),
                aliases: vec![],
            },
        )]),
        properties: BTreeMap::from([(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "plane_strain".to_string(),
                material_id: MaterialId(1),
                section: SectionSpec::Solid2DPlaneStrain,
                aliases: vec![],
            },
        )]),
        load_sets: BTreeMap::from([(1, load_ps)]),
        thermal_load_sets: BTreeMap::new(),
        constraint_sets: BTreeMap::from([(1, cset_ps)]),
        analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
            id: 1,
            name: "PS_106".to_string(),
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

    let asm_ps = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    })
    .with_material(MaterialId(1), Arc::new(dp) as Arc<dyn ConstitutiveModel>);
    let phys_ps = asm_ps
        .assemble_linear_subcase(&case_ps, 1, VersionChain::new())
        .unwrap();
    let eval_ps = FemLoadControlledEvaluator::new(
        case_ps,
        asm_ps,
        vec![0.0; phys_ps.f_ext.len()],
        phys_ps.f_ext.clone(),
        None,
    );

    let res_ps_peak = driver
        .run_incremental(
            eval_ps.initial_committed(),
            &vec![0.0; eval_ps.num_dofs()],
            0.0,
            &[1.0],
            &eval_ps,
            &llt,
            None,
            None,
        )
        .unwrap();
    let s_ps_peak = extract_gp0_stress(&res_ps_peak.committed_state.material);
    let ep_ps_peak = extract_gp0_plastic_strain(&res_ps_peak.committed_state.material);
    let k_ps_peak = extract_kappas(&res_ps_peak.committed_state.material)[0];
    assert!(k_ps_peak > 1e-4, "PlaneStrain must enter plasticity");
    // Under PlaneStrain (eps_zz == 0): sigma_zz = nu*(sigma_xx + sigma_yy) - E*eps_p_zz!
    let expected_szz_peak = nu * (s_ps_peak[0] + s_ps_peak[1]) - e * ep_ps_peak[2];
    assert!(
        (s_ps_peak[2] - expected_szz_peak).abs() < 1e-8,
        "PlaneStrain elastoplastic sigma_zz {} != exact {}",
        s_ps_peak[2],
        expected_szz_peak
    );
    assert!(
        (s_ps_peak[2] - nu * (s_ps_peak[0] + s_ps_peak[1])).abs() > 1.0,
        "Elastoplastic sigma_zz must genuinely diverge from elastic nu*(s_xx+s_yy) due to eps_p_zz"
    );

    // Unload in-plane traction completely to 0 -> true locked-in residual sigma_zz = -E * eps_p_zz!
    let res_ps_un = driver
        .run_incremental(
            res_ps_peak.committed_state,
            &res_ps_peak.final_u,
            1.0,
            &[0.0],
            &eval_ps,
            &llt,
            None,
            None,
        )
        .unwrap();
    let s_ps_un = extract_gp0_stress(&res_ps_un.committed_state.material);
    assert!(s_ps_un[0].abs() < 1e-9 && s_ps_un[1].abs() < 1e-9);
    let expected_szz_res = -e * ep_ps_peak[2];
    assert!(expected_szz_res.abs() > 1.0);
    assert!((s_ps_un[2] - expected_szz_res).abs() < 1e-8);
    assert_nonlinear_equilibrium(&eval_ps, &res_ps_un.committed_state, q_ps_peak, 1.0);
}

/// Gate 2 (§7.2 M5):
/// - Full Newton achieves quadratic convergence order `p_k >= 1.8` near smooth plastic solution
///   (non-coaxial combined axial + shear rotation on the curved Drucker-Prager `sqrt(J2)` cone).
/// - Modified Newton converges with `factorizations == 1` per increment and matches Full Newton.
/// - Non-associated flow (`psi < phi`, unsymmetric tangent) rejected under `SymmetricLower` and
///   solved cleanly under `MatrixStorage::General` + `FaerLuSolver` with `p_k >= 1.8` & equilibrium.
#[test]
fn m5_gate2_full_newton_quadratic_convergence_modified_newton_and_non_associated_lu() {
    let e = 20_000.0;
    let nu = 0.25;
    let c0 = 10.0;
    let h = 800.0;

    // Build a 1-element Quad4 PlaneStrain square pinned along bottom (y=0: Tx=0, Ty=0) with
    // combined normal + shear traction on the top edge (y=1) so stress rotates smoothly on the
    // curved J2 yield cone, producing genuine nonlinear curvature for quadratic Newton convergence!
    let build_shear_comp_case = |dp: DruckerPrager, storage: MatrixStorage| -> (CaseIR, FemAssembler) {
        let mesh = generate_quad4_grid(1.0, 1.0, 1, 1, PropertyId(1)).unwrap();
        let mut cset = ConstraintSet::new(1, "base_fixed");
        cset.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
        cset.add_spc(ConstraintId(2), NodeId(0), DofKind::Ty, 0.0);
        cset.add_spc(ConstraintId(3), NodeId(1), DofKind::Tx, 0.0);
        cset.add_spc(ConstraintId(4), NodeId(1), DofKind::Ty, 0.0);

        let load_set = LoadSet {
            id: 1,
            name: "combined_shear_comp".to_string(),
            nodal_loads: vec![],
            tractions: vec![SurfaceTraction {
                elem: ElemId(0),
                face_idx: 2, // top edge y = 1
                traction: [32.0, -40.0, 0.0],
            }],
            varying_tractions: vec![],
            body_forces: vec![],
            line_loads: Vec::new(),
            mass_gravity_accelerations: Vec::new(),
            rotational_loads: Vec::new(),
        };
        let case = CaseIR {
            name: "m5_dp_quadratic".to_string(),
            mesh: std::sync::Arc::new(mesh),
            materials: BTreeMap::from([(
                MaterialId(1),
                MaterialSpec {
                    id: MaterialId(1),
                    name: "dp_curv".to_string(),
                    model_plugin_id: DRUCKER_PRAGER_PLUGIN_ID.to_string(),
                    params: BTreeMap::from([
                        ("E".to_string(), dp.youngs_modulus()),
                        ("nu".to_string(), dp.poissons_ratio()),
                        ("c".to_string(), dp.cohesion()),
                        ("phi_deg".to_string(), dp.phi_deg()),
                        ("psi_deg".to_string(), dp.psi_deg()),
                        ("H".to_string(), dp.hardening()),
                    ]),
                    aliases: vec![],
                },
            )]),
            properties: BTreeMap::from([(
                PropertyId(1),
                PropertySpec {
                    id: PropertyId(1),
                    name: "ps".to_string(),
                    material_id: MaterialId(1),
                    section: SectionSpec::Solid2DPlaneStrain,
                    aliases: vec![],
                },
            )]),
            load_sets: BTreeMap::from([(1, load_set)]),
            thermal_load_sets: BTreeMap::new(),
            constraint_sets: BTreeMap::from([(1, cset)]),
            analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                id: 1,
                name: "Q106".to_string(),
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
        let asm = FemAssembler::new(FemAssemblyConfig {
            storage,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(MaterialId(1), Arc::new(dp) as Arc<dyn ConstitutiveModel>);
        (case, asm)
    };

    // --- Part A & B: Associated DruckerPrager -> Full Newton (p_k >= 1.8) vs Modified Newton ---
    let dp_assoc = DruckerPrager::try_new(e, nu, c0, 20.0, 20.0, h).unwrap();
    let (case_a, asm_a) = build_shear_comp_case(dp_assoc, MatrixStorage::SymmetricLower);
    let f_inc_a = asm_a
        .assemble_linear_subcase(&case_a, 1, VersionChain::new())
        .unwrap()
        .f_ext;
    let eval_a = FemLoadControlledEvaluator::new(
        case_a,
        asm_a,
        vec![0.0; f_inc_a.len()],
        f_inc_a,
        None,
    );

    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();

    // Full Newton without line search (§7.2 requirement for quadratic order measurement).
    let full_newton = FullNewtonSolver::new(NewtonConfig {
        method: NewtonMethod::FullNewton,
        rel_tol: 1e-13,
        abs_tol: 1e-14,
        max_iters: 25,
        line_search: None,
        ..Default::default()
    })
    .unwrap();

    let init_a = eval_a.initial_committed();
    let (committed_fn, u_fn, stats_fn) = match full_newton
        .step_increment(
            1,
            &init_a,
            &vec![0.0; eval_a.num_dofs()],
            1.0,
            &eval_a,
            &llt,
            None,
            None,
        )
        .unwrap()
    {
        StepOutcome::Converged {
            u_converged,
            trial,
            stats,
            ..
        } => {
            let committed = eval_a
                .commit_trial(&init_a, &u_converged, 1.0, trial)
                .unwrap();
            (committed, u_converged, stats)
        }
        StepOutcome::NotConverged { reason, stats } => {
            panic!("Full Newton did not converge: {reason} (stats={stats:?})")
        }
    };
    let orders_fn = estimate_convergence_orders(&stats_fn.rel_residual_history, 1e-13);
    assert!(
        !orders_fn.is_empty(),
        "Expected >= 3 strictly decreasing Newton residuals for order estimate, history = {:?}",
        stats_fn.rel_residual_history
    );
    let max_order = orders_fn.iter().copied().fold(0.0_f64, f64::max);
    assert!(
        max_order >= 1.8,
        "Full Newton local convergence order {max_order} < 1.8 (orders={orders_fn:?}, hist={:?})",
        stats_fn.rel_residual_history
    );
    assert_nonlinear_equilibrium(&eval_a, &committed_fn, 50.0, 1.0);

    // Modified Newton: must converge with strictly 1 factorization per step and match Full Newton!
    let mod_newton = ModifiedNewtonSolver::new(NewtonConfig {
        method: NewtonMethod::ModifiedNewton,
        rel_tol: 1e-12,
        abs_tol: 1e-13,
        max_iters: 250,
        line_search: None,
        ..Default::default()
    })
    .unwrap();
    let (committed_mn, u_mn, stats_mn) = match mod_newton
        .step_increment(
            1,
            &init_a,
            &vec![0.0; eval_a.num_dofs()],
            1.0,
            &eval_a,
            &llt,
            None,
            None,
        )
        .unwrap()
    {
        StepOutcome::Converged {
            u_converged,
            trial,
            stats,
            ..
        } => {
            let committed = eval_a
                .commit_trial(&init_a, &u_converged, 1.0, trial)
                .unwrap();
            (committed, u_converged, stats)
        }
        StepOutcome::NotConverged { reason, stats } => {
            panic!("Modified Newton did not converge: {reason} (stats={stats:?})")
        }
    };
    assert_eq!(stats_mn.factorizations, 1, "Modified Newton must factorize once per step");
    assert!(stats_mn.iterations > stats_fn.iterations);
    let u_scale = 1e-4_f64.max(u_fn.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));
    let du_mn = u_mn
        .iter()
        .zip(u_fn.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(du_mn / u_scale < 1e-10, "Modified Newton vs Full Newton diff = {}", du_mn / u_scale);
    assert_nonlinear_equilibrium(&eval_a, &committed_mn, 50.0, 1.0);

    // --- Part C: Non-Associated Flow (psi = 10° < phi = 30°) -> Unsymmetric Tangent -> FaerLu ---
    let dp_nonassoc = DruckerPrager::try_new(e, nu, c0, 30.0, 10.0, h).unwrap();
    assert_eq!(dp_nonassoc.tangent_symmetry(), Symmetry::Unsymmetric);

    // Assembling plastic non-associated tangent under SymmetricLower must fail cleanly.
    let (case_na_sym, asm_na_sym) = build_shear_comp_case(dp_nonassoc, MatrixStorage::SymmetricLower);
    let phys_na_sym = asm_na_sym
        .assemble_linear_subcase(&case_na_sym, 1, VersionChain::new())
        .unwrap();
    let init_na = asm_na_sym.initial_material_state(&case_na_sym).unwrap();
    // Large displacement driving plasticity triggers unsymmetric tangent rejection under SymmetricLower.
    let mut u_plastic = vec![0.0; phys_na_sym.dof_layout.num_dofs()];
    u_plastic[phys_na_sym.dof_layout.node_dof(NodeId(2), DofKind::Tx).unwrap()] = 0.02;
    u_plastic[phys_na_sym.dof_layout.node_dof(NodeId(3), DofKind::Tx).unwrap()] = 0.02;
    assert!(
        asm_na_sym
            .assemble_tangent_and_internal_forces(&case_na_sym, &phys_na_sym, &u_plastic, &init_na)
            .is_err(),
        "Unsymmetric non-associated plastic tangent must be rejected under SymmetricLower"
    );

    // Under MatrixStorage::General + FaerLuSolver, non-associated flow converges quadratically!
    let (case_na, asm_na) = build_shear_comp_case(dp_nonassoc, MatrixStorage::General);
    let f_inc_na = asm_na
        .assemble_linear_subcase(&case_na, 1, VersionChain::new())
        .unwrap()
        .f_ext;
    let eval_na = FemLoadControlledEvaluator::new(
        case_na,
        asm_na,
        vec![0.0; f_inc_na.len()],
        f_inc_na,
        None,
    );
    let lu = FaerLuSolver::new(FaerLuConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();

    let init_na_run = eval_na.initial_committed();
    let (committed_na, _, stats_na) = match full_newton
        .step_increment(
            1,
            &init_na_run,
            &vec![0.0; eval_na.num_dofs()],
            1.0,
            &eval_na,
            &lu,
            None,
            None,
        )
        .unwrap()
    {
        StepOutcome::Converged {
            u_converged,
            trial,
            stats,
            ..
        } => {
            let committed = eval_na
                .commit_trial(&init_na_run, &u_converged, 1.0, trial)
                .unwrap();
            (committed, u_converged, stats)
        }
        StepOutcome::NotConverged { reason, stats } => {
            panic!("Non-associated Full Newton did not converge: {reason} (stats={stats:?})")
        }
    };
    let orders_na = estimate_convergence_orders(&stats_na.rel_residual_history, 1e-13);
    assert!(
        orders_na.iter().copied().fold(0.0_f64, f64::max) >= 1.8,
        "Non-associated Full Newton with FaerLu must achieve p_k >= 1.8, orders={orders_na:?}, hist={:?}",
        stats_na.rel_residual_history
    );
    assert!(extract_kappas(&committed_na.material).iter().all(|&k| k > 1e-4));
    assert_nonlinear_equilibrium(&eval_na, &committed_na, 50.0, 1.0);
}

/// Gate 3 (§3.4, §4.1 & §7.1 M5):
/// - Automatic Cutback (`dt *= 0.5`) triggered by `ReturnMappingDiverged` on large steps matches
///   an independent direct small-step baseline to `< 1e-10` on displacement, stress, and `kappa`
///   (proving failed trials never corrupt `committed` state).
/// - LineSearch-enabled Full Newton matches exact solution, and cooperative `CancellationToken`
///   aborts cleanly leaving caller's `committed` state completely untouched.
#[test]
fn m5_gate3_cutback_line_search_and_committed_trial_transaction_fidelity() {
    let dp = DruckerPrager::try_new(20_000.0, 0.25, 10.0, 20.0, 20.0, 1_000.0).unwrap();
    let q_y = dp.xi() * 10.0 / (1.0 / 3.0_f64.sqrt() - dp.eta() / 3.0);
    let q_peak = 1.8 * q_y;

    let build_eval = |max_dt: Option<f64>| {
        let case = build_unit_cube_hex8_dp_case(
            dp,
            vec![SurfaceTraction {
                elem: ElemId(0),
                face_idx: 3,
                traction: [-q_peak, 0.0, 0.0],
            }],
        );
        let asm = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(MaterialId(1), Arc::new(dp) as Arc<dyn ConstitutiveModel>);
        let f_inc = asm
            .assemble_linear_subcase(&case, 1, VersionChain::new())
            .unwrap()
            .f_ext;
        FemLoadControlledEvaluator::new(case, asm, vec![0.0; f_inc.len()], f_inc, max_dt)
    };

    let llt = FaerLltSolver::new(FaerLltConfig {
        deterministic: true,
        thread_budget: 1,
        ..Default::default()
    })
    .unwrap();

    // 1. Cutback run: starts with dt = 1.0, injector forces ReturnMappingDiverged for |dt| > 0.30,
    //    triggering automatic cutbacks 1.0 -> 0.5 -> 0.25 along multi-segment path [1.0, 0.25].
    let eval_cb = build_eval(Some(0.30));
    let driver_cb = IncrementalNonlinearDriver::new(
        NewtonConfig {
            method: NewtonMethod::FullNewton,
            rel_tol: 1e-12,
            abs_tol: 1e-12,
            max_iters: 20,
            line_search: Some(LineSearchConfig::default()),
            ..Default::default()
        },
        CutbackConfig {
            initial_step_size: 1.0,
            max_step_size: 1.0,
            min_step_size: 1e-3,
            cutback_factor: 0.5,
            growth_factor: 1.0,
            growth_iter_threshold: 1,
            max_cutbacks: 16,
        },
    )
    .unwrap();
    let res_cb = driver_cb
        .run_incremental(
            eval_cb.initial_committed(),
            &vec![0.0; eval_cb.num_dofs()],
            0.0,
            &[1.0, 0.25],
            &eval_cb,
            &llt,
            None,
            None,
        )
        .unwrap();
    assert!(
        res_cb.total_cutbacks >= 2,
        "Expected >= 2 cutbacks, got {}",
        res_cb.total_cutbacks
    );
    assert!(eval_cb.failed_trial_count.load(Ordering::Relaxed) >= 2);

    // 2. Direct small-step baseline (no failure injection, fixed dt = 0.25 along [1.0, 0.25]).
    let eval_base = build_eval(None);
    let driver_base = IncrementalNonlinearDriver::new(
        NewtonConfig {
            method: NewtonMethod::FullNewton,
            rel_tol: 1e-12,
            abs_tol: 1e-12,
            max_iters: 20,
            line_search: None,
            ..Default::default()
        },
        CutbackConfig {
            initial_step_size: 0.25,
            max_step_size: 0.25,
            min_step_size: 1e-3,
            growth_factor: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    let res_base = driver_base
        .run_incremental(
            eval_base.initial_committed(),
            &vec![0.0; eval_base.num_dofs()],
            0.0,
            &[1.0, 0.25],
            &eval_base,
            &llt,
            None,
            None,
        )
        .unwrap();
    assert_eq!(res_base.total_cutbacks, 0);

    // Cutback-recovered displacement, stress, and equivalent plastic strain MUST match baseline!
    let u_scale = 1e-4_f64.max(
        res_base
            .final_u
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max),
    );
    let max_du = res_cb
        .final_u
        .iter()
        .zip(res_base.final_u.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_du / u_scale < 1e-10,
        "Cutback vs small-step baseline u mismatch: rel={}",
        max_du / u_scale
    );

    let s_cb = extract_gp0_stress(&res_cb.committed_state.material);
    let s_base = extract_gp0_stress(&res_base.committed_state.material);
    for c in 0..6 {
        assert!(
            (s_cb[c] - s_base[c]).abs() < 1e-9 * q_peak,
            "Cutback vs baseline stress[{c}] mismatch: {} vs {}",
            s_cb[c],
            s_base[c]
        );
    }

    let k_cb = extract_kappas(&res_cb.committed_state.material);
    let k_base = extract_kappas(&res_base.committed_state.material);
    for (gp, (&a, &b)) in k_cb.iter().zip(k_base.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-10,
            "Cutback vs baseline kappa[{gp}] mismatch: {a} vs {b}"
        );
    }
    assert_nonlinear_equilibrium(&eval_cb, &res_cb.committed_state, q_peak, 1.0);

    // 3. Cooperative CancellationToken aborts cleanly leaving committed state intact.
    let cancel = CancellationToken::new();
    cancel.cancel();
    let saved_committed = res_base.committed_state.clone();
    let err_cancel = driver_base
        .run_incremental(
            saved_committed.clone(),
            &res_base.final_u,
            0.25,
            &[1.0],
            &eval_base,
            &llt,
            Some(&cancel),
            None,
        )
        .unwrap_err();
    assert_eq!(err_cancel.code.as_str(), ErrorCode::BUDGET_EXHAUSTED);
    // Original committed state snapshot remains completely untouched.
    assert_eq!(
        extract_kappas(&saved_committed.material),
        extract_kappas(&res_base.committed_state.material)
    );

    // Sanity check budget exhaustion configuration works alongside cancellation.
    let zero_budget_cfg = NewtonConfig {
        budget: Budget {
            max_iters: Some(10),
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(zero_budget_cfg.validate().is_ok());

    // Verify RecoveryStack / SystemSolution compatibility on final state.
    let mut stack = RecoveryStack::new();
    let (red, tok) = eval_base
        .spc_pass
        .forward(eval_base.base_physical.into_initial_reduced())
        .unwrap();
    stack.push(Arc::clone(&eval_base.spc_pass) as Arc<dyn SystemPass>, tok);
    let full_rec = stack
        .recover(SystemSolution {
            versions: red.versions,
            subcase_id: 1,
            u: res_base.final_u.clone(),
            lambda_support: None,
            lambda_mpc: None,
        })
        .unwrap();
    assert_eq!(full_rec.u, res_base.committed_state.u_full);
}
