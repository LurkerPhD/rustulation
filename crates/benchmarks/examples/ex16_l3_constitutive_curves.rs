//! Example 16: L3 Industrial Constitutive Models — Hyperelastic Curves (Mooney-Rivlin, Yeoh,
//! 3-Term Ogden), Prony 4-Branch Viscoelasticity, Norton-Bailey Creep & FD Tangent Consistency.
//!
//! Run:
//!   cargo run --release --locked -p benchmarks --example ex16_l3_constitutive_curves
//!   cargo run --release --locked -p benchmarks --example ex16_l3_constitutive_curves -- --json /tmp/ex16.json

use std::fs;
use std::path::Path;
use std::time::Instant;

use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    DeformationGradient, EngineeringStrain, FiniteStrainConstitutiveModel, Stress,
};
use plugin_materials::{
    CreepHardeningLaw, MooneyRivlin, NortonBaileyCreep, NortonBaileyPointState, Ogden, OgdenTerm,
    PronyBranch, PronyPointState, PronyViscoelastic, Yeoh,
};
use serde_json::json;

fn parse_json_arg() -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--json" && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

fn diag_f(l1: f64, l2: f64, l3: f64) -> DeformationGradient {
    DeformationGradient::from_rows([[l1, 0.0, 0.0], [0.0, l2, 0.0], [0.0, 0.0, l3]])
}

fn fd_finite_strain_tangent(
    model: &dyn FiniteStrainConstitutiveModel,
    f: DeformationGradient,
    mode: AnalysisMode,
) -> [f64; 36] {
    let c0 = f.right_cauchy_green();
    let h = 1e-6;
    let mut d_fd = [0.0; 36];

    let eval_from_c = |c_voigt: [f64; 6]| -> Stress {
        let eig = continuum::symmetric_eigen_3x3(c_voigt).unwrap();
        let mut u = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += eig.vectors[i][k] * eig.values[k].sqrt() * eig.vectors[j][k];
                }
                u[i][j] = sum;
            }
        }
        let fu = DeformationGradient::from_rows(u);
        model.evaluate_finite_batch(&[fu], mode).unwrap().0[0]
    };

    for q in 0..6 {
        let dc = if q < 3 { 2.0 * h } else { h };
        let mut cp = c0;
        let mut cm = c0;
        cp[q] += dc;
        cm[q] -= dc;
        let sp = eval_from_c(cp);
        let sm = eval_from_c(cm);
        for p in 0..6 {
            d_fd[6 * p + q] = (sp.0[p] - sm.0[p]) / (2.0 * h);
        }
    }
    d_fd
}

fn fd_small_strain_tangent(
    model: &dyn ConstitutiveModel,
    mode: AnalysisMode,
    strain: EngineeringStrain,
    committed: Option<&[f64]>,
) -> [f64; 36] {
    let x_ref = strain
        .0
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-6);
    let h_base = f64::EPSILON.cbrt();
    let mut d_fd = [0.0; 36];
    let mut sp = [Stress::ZERO];
    let mut sm = [Stress::ZERO];

    for j in 0..6 {
        let h = h_base * x_ref.max(strain.0[j].abs());
        let mut ep = strain.0;
        let mut em = strain.0;
        ep[j] += h;
        em[j] -= h;

        model
            .evaluate_batch(
                &ConstitutiveBatchInput {
                    mode,
                    strains: &[EngineeringStrain(ep)],
                    committed_state: committed,
                },
                &mut ConstitutiveBatchOutput {
                    stresses: &mut sp,
                    tangents: None,
                    trial_state: None,
                },
            )
            .unwrap();
        model
            .evaluate_batch(
                &ConstitutiveBatchInput {
                    mode,
                    strains: &[EngineeringStrain(em)],
                    committed_state: committed,
                },
                &mut ConstitutiveBatchOutput {
                    stresses: &mut sm,
                    tangents: None,
                    trial_state: None,
                },
            )
            .unwrap();
        for i in 0..6 {
            d_fd[6 * i + j] = (sp[0].0[i] - sm[0].0[i]) / (2.0 * h);
        }
    }
    d_fd
}

fn tangent_errors_6x6(analytic: &[f64; 36], fd: &[f64; 36]) -> (f64, f64) {
    let mut sq_diff = 0.0;
    let mut sq_norm = 0.0;
    let mut max_abs_diff = 0.0_f64;
    let mut max_entry = 0.0_f64;
    for k in 0..36 {
        let diff = (analytic[k] - fd[k]).abs();
        sq_diff += diff * diff;
        sq_norm += fd[k] * fd[k];
        max_abs_diff = max_abs_diff.max(diff);
        max_entry = max_entry.max(fd[k].abs());
    }
    (
        sq_diff.sqrt() / sq_norm.sqrt().max(1.0),
        max_abs_diff / max_entry.max(1.0),
    )
}

fn run_hyperelastic_curves() -> serde_json::Value {
    let mr = MooneyRivlin::try_new(0.40, 0.15, 0.02).unwrap();
    let yeoh = Yeoh::try_new(0.35, -0.04, 0.008, 0.02, 0.5, 2.0).unwrap();
    let ogden = Ogden::try_new(
        vec![
            OgdenTerm::new(0.618, 1.3),
            OgdenTerm::new(0.00118, 5.0),
            OgdenTerm::new(-0.00981, -2.0),
        ],
        100.0,
    )
    .unwrap();

    // 27 stretch samples spanning [0.70, 2.00] in increments of 0.05 (including exact 1.00)
    let lambdas: Vec<f64> = (0..=26).map(|k| 0.70 + 0.05 * (k as f64)).collect();

    let mut mr_uni_c = Vec::new();
    let mut mr_uni_e = Vec::new();
    let mut mr_bi_c = Vec::new();
    let mut mr_bi_e = Vec::new();
    let mut mr_ps_c = Vec::new();
    let mut mr_ps_e = Vec::new();

    let mut yeoh_uni_c = Vec::new();
    let mut yeoh_uni_e = Vec::new();
    let mut yeoh_bi_c = Vec::new();
    let mut yeoh_bi_e = Vec::new();
    let mut yeoh_ps_c = Vec::new();
    let mut yeoh_ps_e = Vec::new();

    let mut ogden_uni_c = Vec::new();
    let mut ogden_uni_e = Vec::new();
    let mut ogden_bi_c = Vec::new();
    let mut ogden_bi_e = Vec::new();
    let mut ogden_ps_c = Vec::new();
    let mut ogden_ps_e = Vec::new();

    let mut max_err_mr = 0.0_f64;
    let mut max_err_yeoh = 0.0_f64;
    let mut max_err_ogden = 0.0_f64;

    let eval_cauchy_diff = |model: &dyn FiniteStrainConstitutiveModel,
                            f: DeformationGradient,
                            lat_idx: usize|
     -> f64 {
        let (s_vec, _) = model
            .evaluate_finite_batch(&[f], AnalysisMode::Solid3D)
            .unwrap();
        let cauchy = f.push_forward_pk2_to_cauchy(s_vec[0]).unwrap();
        cauchy.0[0] - cauchy.0[lat_idx]
    };

    for &lam in &lambdas {
        // 1. Uniaxial isochoric
        let f_uni = diag_f(lam, lam.powf(-0.5), lam.powf(-0.5));
        let mr_u_ex = 2.0 * (mr.c10() + mr.c01() / lam) * (lam * lam - 1.0 / lam);
        let i1_u = lam * lam + 2.0 / lam;
        let y_u_ex = 2.0
            * (yeoh.c10()
                + 2.0 * yeoh.c20() * (i1_u - 3.0)
                + 3.0 * yeoh.c30() * (i1_u - 3.0).powi(2))
            * (lam * lam - 1.0 / lam);
        let o_u_ex: f64 = ogden
            .terms()
            .iter()
            .map(|t| t.mu * (lam.powf(t.alpha) - lam.powf(-0.5 * t.alpha)))
            .sum();

        let mr_u_num = eval_cauchy_diff(&mr, f_uni, 1);
        let y_u_num = eval_cauchy_diff(&yeoh, f_uni, 1);
        let o_u_num = eval_cauchy_diff(&ogden, f_uni, 1);
        mr_uni_c.push(mr_u_num);
        mr_uni_e.push(mr_u_ex);
        yeoh_uni_c.push(y_u_num);
        yeoh_uni_e.push(y_u_ex);
        ogden_uni_c.push(o_u_num);
        ogden_uni_e.push(o_u_ex);

        // 2. Equibiaxial isochoric
        let f_bi = diag_f(lam, lam, 1.0 / (lam * lam));
        let mr_b_ex = 2.0 * (mr.c10() + mr.c01() * lam * lam) * (lam * lam - lam.powi(-4));
        let i1_b = 2.0 * lam * lam + lam.powi(-4);
        let y_b_ex = 2.0
            * (yeoh.c10()
                + 2.0 * yeoh.c20() * (i1_b - 3.0)
                + 3.0 * yeoh.c30() * (i1_b - 3.0).powi(2))
            * (lam * lam - lam.powi(-4));
        let o_b_ex: f64 = ogden
            .terms()
            .iter()
            .map(|t| t.mu * (lam.powf(t.alpha) - lam.powf(-2.0 * t.alpha)))
            .sum();

        let mr_b_num = eval_cauchy_diff(&mr, f_bi, 2);
        let y_b_num = eval_cauchy_diff(&yeoh, f_bi, 2);
        let o_b_num = eval_cauchy_diff(&ogden, f_bi, 2);
        mr_bi_c.push(mr_b_num);
        mr_bi_e.push(mr_b_ex);
        yeoh_bi_c.push(y_b_num);
        yeoh_bi_e.push(y_b_ex);
        ogden_bi_c.push(o_b_num);
        ogden_bi_e.push(o_b_ex);

        // 3. Pure shear isochoric
        let f_ps = diag_f(lam, 1.0, 1.0 / lam);
        let mr_p_ex = 2.0 * (mr.c10() + mr.c01()) * (lam * lam - 1.0 / (lam * lam));
        let i1_p = lam * lam + 1.0 + 1.0 / (lam * lam);
        let y_p_ex = 2.0
            * (yeoh.c10()
                + 2.0 * yeoh.c20() * (i1_p - 3.0)
                + 3.0 * yeoh.c30() * (i1_p - 3.0).powi(2))
            * (lam * lam - 1.0 / (lam * lam));
        let o_p_ex: f64 = ogden
            .terms()
            .iter()
            .map(|t| t.mu * (lam.powf(t.alpha) - lam.powf(-t.alpha)))
            .sum();

        let mr_p_num = eval_cauchy_diff(&mr, f_ps, 2);
        let y_p_num = eval_cauchy_diff(&yeoh, f_ps, 2);
        let o_p_num = eval_cauchy_diff(&ogden, f_ps, 2);
        mr_ps_c.push(mr_p_num);
        mr_ps_e.push(mr_p_ex);
        yeoh_ps_c.push(y_p_num);
        yeoh_ps_e.push(y_p_ex);
        ogden_ps_c.push(o_p_num);
        ogden_ps_e.push(o_p_ex);

        max_err_mr = max_err_mr
            .max((mr_u_num - mr_u_ex).abs())
            .max((mr_b_num - mr_b_ex).abs())
            .max((mr_p_num - mr_p_ex).abs());
        max_err_yeoh = max_err_yeoh
            .max((y_u_num - y_u_ex).abs())
            .max((y_b_num - y_b_ex).abs())
            .max((y_p_num - y_p_ex).abs());
        max_err_ogden = max_err_ogden
            .max((o_u_num - o_u_ex).abs())
            .max((o_b_num - o_b_ex).abs())
            .max((o_p_num - o_p_ex).abs());
    }

    assert!(max_err_mr < 1e-10 && max_err_yeoh < 1e-10 && max_err_ogden < 1e-10);

    json!({
        "lambdas": lambdas,
        "mooney_rivlin": {
            "uniaxial": { "computed": mr_uni_c, "exact": mr_uni_e },
            "equibiaxial": { "computed": mr_bi_c, "exact": mr_bi_e },
            "pure_shear": { "computed": mr_ps_c, "exact": mr_ps_e },
            "max_abs_err": max_err_mr
        },
        "yeoh": {
            "uniaxial": { "computed": yeoh_uni_c, "exact": yeoh_uni_e },
            "equibiaxial": { "computed": yeoh_bi_c, "exact": yeoh_bi_e },
            "pure_shear": { "computed": yeoh_ps_c, "exact": yeoh_ps_e },
            "max_abs_err": max_err_yeoh
        },
        "ogden": {
            "uniaxial": { "computed": ogden_uni_c, "exact": ogden_uni_e },
            "equibiaxial": { "computed": ogden_bi_c, "exact": ogden_bi_e },
            "pure_shear": { "computed": ogden_ps_c, "exact": ogden_ps_e },
            "max_abs_err": max_err_ogden
        }
    })
}

fn run_prony_relaxation() -> serde_json::Value {
    let g0 = 1_200.0;
    let k0 = 3_000.0;
    let branches = vec![
        PronyBranch::new(0.20, 0.10, 0.2),
        PronyBranch::new(0.25, 0.15, 2.0),
        PronyBranch::new(0.15, 0.05, 15.0),
        PronyBranch::new(0.10, 0.08, 120.0),
    ];
    let prony = PronyViscoelastic::try_new(g0, k0, branches).unwrap();

    let t_prony: Vec<f64> = vec![
        0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5, 3.0, 6.0, 12.0, 20.0, 35.0, 60.0, 100.0, 160.0,
        250.0, 380.0, 500.0,
    ];

    let gamma0 = 0.015;
    let eps_shear = EngineeringStrain::from_components(0.0, 0.0, 0.0, gamma0, 0.0, 0.0);
    let e0 = 0.005;
    let eps_vol = EngineeringStrain::from_components(e0, e0, e0, 0.0, 0.0, 0.0);

    let mut state_s = PronyPointState::zero(prony.num_branches());
    let mut state_v = PronyPointState::zero(prony.num_branches());
    let mut g_computed = Vec::with_capacity(t_prony.len());
    let mut g_exact = Vec::with_capacity(t_prony.len());
    let mut k_computed = Vec::with_capacity(t_prony.len());
    let mut k_exact = Vec::with_capacity(t_prony.len());
    let mut max_g_rel_err = 0.0_f64;
    let mut max_k_rel_err = 0.0_f64;

    let mut t_prev = 0.0;
    for &t in &t_prony {
        let dt = t - t_prev;
        let rs = prony
            .evaluate_point(AnalysisMode::Solid3D, eps_shear, &state_s, dt, 0)
            .unwrap();
        state_s = rs.trial_state;
        let rv = prony
            .evaluate_point(AnalysisMode::Solid3D, eps_vol, &state_v, dt, 0)
            .unwrap();
        state_v = rv.trial_state;
        t_prev = t;

        let gn = rs.stress.0[3] / gamma0;
        let ge = prony.shear_relaxation_modulus(t);
        let kn = rv.stress.p() / (3.0 * e0);
        let ke = prony.bulk_relaxation_modulus(t);
        g_computed.push(gn);
        g_exact.push(ge);
        k_computed.push(kn);
        k_exact.push(ke);
        max_g_rel_err = max_g_rel_err.max((gn - ge).abs() / ge);
        max_k_rel_err = max_k_rel_err.max((kn - ke).abs() / ke);
    }

    assert!(max_g_rel_err < 1e-10 && max_k_rel_err < 1e-10);

    json!({
        "g0": g0,
        "k0": k0,
        "g_inf": prony.equilibrium_shear_modulus(),
        "num_branches": prony.num_branches(),
        "t_prony": t_prony,
        "g_computed": g_computed,
        "g_exact": g_exact,
        "k_computed": k_computed,
        "k_exact": k_exact,
        "max_g_rel_err": max_g_rel_err,
        "max_k_rel_err": max_k_rel_err
    })
}

fn solve_uniaxial_constant_stress_step(
    creep: &NortonBaileyCreep,
    committed: &NortonBaileyPointState,
    sigma_target: f64,
    dt: f64,
) -> NortonBaileyPointState {
    let mut eps_ax = committed.total_strain.0[0];
    let mut eps_lat = committed.total_strain.0[1];
    if committed.time == 0.0 && eps_ax == 0.0 {
        eps_ax = sigma_target / creep.youngs_modulus();
        eps_lat = -creep.poissons_ratio() * eps_ax;
    }
    let tol = 1e-12 * sigma_target.abs().max(1.0);
    for _ in 0..30 {
        let eps = EngineeringStrain::from_components(eps_ax, eps_lat, eps_lat, 0.0, 0.0, 0.0);
        let res = creep
            .evaluate_point(AnalysisMode::Solid3D, eps, committed, dt, 0)
            .unwrap();
        let r0 = res.stress.0[0] - sigma_target;
        let r1 = res.stress.0[1];
        if r0.abs().max(r1.abs()) <= tol {
            return res.trial_state;
        }
        let j00 = res.tangent[0];
        let j01 = res.tangent[1] + res.tangent[2];
        let j10 = res.tangent[6];
        let j11 = res.tangent[7] + res.tangent[8];
        let det = j00 * j11 - j01 * j10;
        eps_ax += -(j11 * r0 - j01 * r1) / det;
        eps_lat += -(-j10 * r0 + j00 * r1) / det;
    }
    panic!("Uniaxial constant-stress Newton did not converge");
}

fn run_norton_bailey_creep() -> serde_json::Value {
    let e = 150_000.0;
    let nu = 0.3;
    let a = 1.0e-12;
    let n = 3.2;
    let m = -0.4;
    let sigma_0 = 200.0;

    let t_creep = vec![
        0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 75.0, 125.0, 200.0, 320.0, 500.0, 750.0, 1000.0,
    ];

    let creep_th =
        NortonBaileyCreep::try_new(e, nu, a, n, m, CreepHardeningLaw::TimeHardening).unwrap();
    let creep_sh =
        NortonBaileyCreep::try_new(e, nu, a, n, m, CreepHardeningLaw::StrainHardening).unwrap();

    let mut st_th = NortonBaileyPointState::default();
    let mut st_sh = NortonBaileyPointState::default();
    let mut eps_cr_th = Vec::with_capacity(t_creep.len());
    let mut eps_cr_sh = Vec::with_capacity(t_creep.len());
    let mut eps_cr_exact = Vec::with_capacity(t_creep.len());
    let mut max_th_rel_err = 0.0_f64;
    let mut max_sh_rel_err = 0.0_f64;

    let mut t_prev = 0.0;
    for &t in &t_creep {
        let dt = t - t_prev;
        st_th = solve_uniaxial_constant_stress_step(&creep_th, &st_th, sigma_0, dt);
        st_sh = solve_uniaxial_constant_stress_step(&creep_sh, &st_sh, sigma_0, dt);
        t_prev = t;

        let exact = creep_th.analytical_constant_stress_creep_strain(sigma_0, t);
        eps_cr_th.push(st_th.eq_creep_strain);
        eps_cr_sh.push(st_sh.eq_creep_strain);
        eps_cr_exact.push(exact);

        max_th_rel_err = max_th_rel_err.max((st_th.eq_creep_strain - exact).abs() / exact);
        max_sh_rel_err = max_sh_rel_err.max((st_sh.eq_creep_strain - exact).abs() / exact);
    }

    assert!(max_th_rel_err < 1e-4 && max_sh_rel_err < 1e-4);

    json!({
        "sigma_0_mpa": sigma_0,
        "a": a,
        "n": n,
        "m": m,
        "t_creep": t_creep,
        "eps_cr_time_hardening": eps_cr_th,
        "eps_cr_strain_hardening": eps_cr_sh,
        "eps_cr_exact": eps_cr_exact,
        "max_th_rel_err": max_th_rel_err,
        "max_sh_rel_err": max_sh_rel_err
    })
}

fn run_fd_tangent_verification() -> serde_json::Value {
    let mr = MooneyRivlin::try_new(0.45, 0.18, 0.025).unwrap();
    let yeoh = Yeoh::try_new(0.35, -0.035, 0.009, 0.02, 0.4, 1.5).unwrap();
    let ogden = Ogden::try_new(
        vec![
            OgdenTerm::new(0.618, 1.3),
            OgdenTerm::new(0.00118, 5.0),
            OgdenTerm::new(-0.00981, -2.0),
        ],
        90.0,
    )
    .unwrap();
    let prony = PronyViscoelastic::from_young_poisson(
        3_000.0,
        0.35,
        vec![
            PronyBranch::new(0.25, 0.10, 0.5),
            PronyBranch::new(0.20, 0.08, 4.0),
            PronyBranch::new(0.15, 0.05, 25.0),
        ],
    )
    .unwrap()
    .with_default_dt(1.25)
    .unwrap();
    let creep = NortonBaileyCreep::try_new(
        150_000.0,
        0.3,
        1.5e-11,
        3.2,
        -0.35,
        CreepHardeningLaw::TimeHardening,
    )
    .unwrap()
    .with_default_dt(12.0)
    .unwrap();

    let f_3d = DeformationGradient::from_rows([
        [1.27, 0.19, -0.08],
        [-0.13, 0.91, 0.15],
        [0.07, -0.10, 1.18],
    ]);
    let f_2d = DeformationGradient::from_rows([
        [1.32, 0.21, 0.0],
        [-0.14, 0.87, 0.0],
        [0.0, 0.0, 1.0],
    ]);

    let check_hyper = |model: &dyn FiniteStrainConstitutiveModel| -> (f64, f64) {
        let mut wf = 0.0_f64;
        let mut wc = 0.0_f64;
        for (mode, f) in [
            (AnalysisMode::Solid3D, f_3d),
            (AnalysisMode::PlaneStrain, f_2d),
            (AnalysisMode::PlaneStress { thickness: 1.0 }, f_2d),
        ] {
            let (_, d_vec) = model.evaluate_finite_batch(&[f], mode).unwrap();
            let d_fd = fd_finite_strain_tangent(model, f, mode);
            let (fr, co) = tangent_errors_6x6(&d_vec[0], &d_fd);
            wf = wf.max(fr);
            wc = wc.max(co);
        }
        (wf, wc)
    };

    let (mr_frob, mr_comp) = check_hyper(&mr);
    let (yeoh_frob, yeoh_comp) = check_hyper(&yeoh);
    let (ogden_frob, ogden_comp) = check_hyper(&ogden);

    // Prony FD check
    let eps1 = EngineeringStrain::from_components(1.5e-3, -0.7e-3, 0.4e-3, 2.2e-3, -1.1e-3, 0.8e-3);
    let eps2 = EngineeringStrain::from_components(2.8e-3, -1.2e-3, 0.9e-3, -1.6e-3, 1.4e-3, -0.5e-3);
    let mut s1 = [Stress::ZERO];
    let mut st_p = prony.initial_soa_state(1);
    prony
        .evaluate_batch(
            &ConstitutiveBatchInput {
                mode: AnalysisMode::Solid3D,
                strains: &[eps1],
                committed_state: None,
            },
            &mut ConstitutiveBatchOutput {
                stresses: &mut s1,
                tangents: None,
                trial_state: Some(&mut st_p),
            },
        )
        .unwrap();
    let mut d_p = [[0.0; 36]];
    prony
        .evaluate_batch(
            &ConstitutiveBatchInput {
                mode: AnalysisMode::Solid3D,
                strains: &[eps2],
                committed_state: Some(&st_p),
            },
            &mut ConstitutiveBatchOutput {
                stresses: &mut s1,
                tangents: Some(&mut d_p),
                trial_state: None,
            },
        )
        .unwrap();
    let d_p_fd = fd_small_strain_tangent(&prony, AnalysisMode::Solid3D, eps2, Some(&st_p));
    let (prony_frob, prony_comp) = tangent_errors_6x6(&d_p[0], &d_p_fd);

    // Creep FD check
    let c_eps1 =
        EngineeringStrain::from_components(2.0e-3, -0.6e-3, -0.4e-3, 1.8e-3, -0.9e-3, 1.2e-3);
    let c_eps2 =
        EngineeringStrain::from_components(3.5e-3, -1.1e-3, 0.5e-3, 2.4e-3, -1.3e-3, 0.8e-3);
    let mut st_c = NortonBaileyCreep::initial_soa_state(1);
    creep
        .evaluate_batch(
            &ConstitutiveBatchInput {
                mode: AnalysisMode::Solid3D,
                strains: &[c_eps1],
                committed_state: None,
            },
            &mut ConstitutiveBatchOutput {
                stresses: &mut s1,
                tangents: None,
                trial_state: Some(&mut st_c),
            },
        )
        .unwrap();
    let mut d_c = [[0.0; 36]];
    creep
        .evaluate_batch(
            &ConstitutiveBatchInput {
                mode: AnalysisMode::Solid3D,
                strains: &[c_eps2],
                committed_state: Some(&st_c),
            },
            &mut ConstitutiveBatchOutput {
                stresses: &mut s1,
                tangents: Some(&mut d_c),
                trial_state: None,
            },
        )
        .unwrap();
    let d_c_fd = fd_small_strain_tangent(&creep, AnalysisMode::Solid3D, c_eps2, Some(&st_c));
    let (creep_frob, creep_comp) = tangent_errors_6x6(&d_c[0], &d_c_fd);

    assert!(
        mr_frob < 1e-6
            && yeoh_frob < 1e-6
            && ogden_frob < 1e-6
            && prony_frob < 1e-6
            && creep_frob < 1e-6
    );

    json!({
        "models": ["MooneyRivlin", "Yeoh", "Ogden", "PronyViscoelastic", "NortonBaileyCreep"],
        "frob_rel_err": [mr_frob, yeoh_frob, ogden_frob, prony_frob, creep_frob],
        "comp_rel_err": [mr_comp, yeoh_comp, ogden_comp, prony_comp, creep_comp]
    })
}

fn main() {
    let t0 = Instant::now();
    let json_path = parse_json_arg();

    let hyper = run_hyperelastic_curves();
    let prony = run_prony_relaxation();
    let creep = run_norton_bailey_creep();
    let fd_tangents = run_fd_tangent_verification();
    let runtime_ms = t0.elapsed().as_secs_f64() * 1e3;

    println!("=== Example 16: L3 Constitutive Models (Hyperelastic, Prony, Norton-Bailey, FD Tangents) ===");
    println!(
        "  [1] Hyperelastic (lam in [0.7,2.0]) : MR err={:.2e}, Yeoh err={:.2e}, Ogden err={:.2e}",
        hyper["mooney_rivlin"]["max_abs_err"].as_f64().unwrap(),
        hyper["yeoh"]["max_abs_err"].as_f64().unwrap(),
        hyper["ogden"]["max_abs_err"].as_f64().unwrap()
    );
    println!(
        "  [2] Prony 4-Branch Relaxation       : max_G_rel_err={:.2e}, max_K_rel_err={:.2e}",
        prony["max_g_rel_err"].as_f64().unwrap(),
        prony["max_k_rel_err"].as_f64().unwrap()
    );
    println!(
        "  [3] Norton-Bailey Creep (200 MPa)   : TH rel_err={:.2e}, SH rel_err={:.2e}",
        creep["max_th_rel_err"].as_f64().unwrap(),
        creep["max_sh_rel_err"].as_f64().unwrap()
    );
    println!(
        "  [4] Consistent Tangent FD Max Err   : MR={:.2e}, Yeoh={:.2e}, Ogden={:.2e}, Prony={:.2e}, Creep={:.2e}",
        fd_tangents["frob_rel_err"][0].as_f64().unwrap(),
        fd_tangents["frob_rel_err"][1].as_f64().unwrap(),
        fd_tangents["frob_rel_err"][2].as_f64().unwrap(),
        fd_tangents["frob_rel_err"][3].as_f64().unwrap(),
        fd_tangents["frob_rel_err"][4].as_f64().unwrap()
    );
    println!("  Total runtime: {:.1} ms", runtime_ms);

    if let Some(out_path) = json_path {
        let payload = json!({
            "example": "ex16_l3_constitutive_curves",
            "title": "L3 Constitutive: Mooney-Rivlin, Yeoh, Ogden, Prony & Norton-Bailey Creep",
            "category": "L3-Physics",
            "runtime_ms": runtime_ms,
            "summary": {
                "mr_max_err": hyper["mooney_rivlin"]["max_abs_err"],
                "yeoh_max_err": hyper["yeoh"]["max_abs_err"],
                "ogden_max_err": hyper["ogden"]["max_abs_err"],
                "prony_g_max_rel_err": prony["max_g_rel_err"],
                "creep_th_max_rel_err": creep["max_th_rel_err"],
                "creep_sh_max_rel_err": creep["max_sh_rel_err"]
            },
            "plot_data": {
                "hyperelastic": hyper,
                "prony": prony,
                "creep": creep,
                "fd_tangents": fd_tangents
            }
        });
        let p = Path::new(&out_path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).unwrap();
            }
        }
        fs::write(p, serde_json::to_string_pretty(&payload).unwrap()).unwrap();
        println!("  JSON written to: {out_path}");
    }
}
