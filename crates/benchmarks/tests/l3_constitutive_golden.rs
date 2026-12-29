//! Golden Verification Benchmarks for Industrial L3 Constitutive Models (`crates/l3-physics/`).
//!
//! Covers all 5 industry-standard constitutive models:
//! 1. Compressible Mooney-Rivlin Hyperelasticity (`plugin_materials::MooneyRivlin`)
//! 2. Compressible 3rd-Order Yeoh Hyperelasticity (`plugin_materials::Yeoh`)
//! 3. Compressible N-Term Ogden Hyperelasticity (`plugin_materials::Ogden`)
//! 4. Prony-Series Linear Viscoelasticity (`plugin_materials::PronyViscoelastic`)
//! 5. Norton-Bailey Power-Law Creep (`plugin_materials::NortonBaileyCreep`)
//!
//! Verification gates:
//! - Hyperelastic analytical uniaxial, equibiaxial & pure-shear stress-stretch curves
//!   at `lambda in [0.7, 2.0]` (including coalescent eigenvalues `lambda_1 = lambda_2 = lambda_3 = 1`
//!   and uniaxial `lambda_2 = lambda_3`) match closed-form nominal/Cauchy stresses to `< 1e-10`.
//! - Central finite-difference tangent consistency across all 36 components (`Solid3D`,
//!   `PlaneStrain`, `PlaneStress`) matches analytical consistent tangent to `< 1e-6` relative error
//!   for ALL 5 new models.
//! - Prony viscoelastic step-strain relaxation matches exact `G(t) = G_inf + sum_k G_k exp(-t/tau_k)`
//!   and `K(t) = K_inf + sum_k K_k exp(-t/tau_k)` to `< 1e-10`.
//! - Norton-Bailey constant-stress creep (both time-hardening and strain-hardening) matches exact
//!   `eps_cr(t) = A / (m + 1) * sigma^n * t^(m + 1)` to `< 1e-4` (plus pure-shear stress relaxation ODE).

use continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    DeformationGradient, EngineeringStrain, FiniteStrainConstitutiveModel, Stress,
};
use plugin_materials::{
    CreepHardeningLaw, MooneyRivlin, NortonBaileyCreep, NortonBaileyPointState, Ogden, OgdenTerm,
    PronyBranch, PronyPointState, PronyViscoelastic, Yeoh,
};

/// Central finite difference of `D = ∂S / ∂E^eng` for any `FiniteStrainConstitutiveModel`
/// via symmetric stretch perturbation `U = sqrt(C)`.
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

/// Central finite difference of `D = ∂σ / ∂ε^eng` for a small-strain `ConstitutiveModel`.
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

/// Returns `(frobenius_rel_err, max_component_rel_err)` between two 6×6 row-major tangents.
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
    let frob_rel = sq_diff.sqrt() / sq_norm.sqrt().max(1.0);
    let comp_rel = max_abs_diff / max_entry.max(1.0);
    (frob_rel, comp_rel)
}

fn diag_f(l1: f64, l2: f64, l3: f64) -> DeformationGradient {
    DeformationGradient::from_rows([[l1, 0.0, 0.0], [0.0, l2, 0.0], [0.0, 0.0, l3]])
}

// ============================================================================
// 1. Hyperelastic Analytical Uniaxial, Equibiaxial & Pure-Shear Stress-Stretch Curves
// ============================================================================

#[test]
fn golden_hyperelastic_uniaxial_equibiaxial_pure_shear_curves() {
    let mr = MooneyRivlin::try_new(0.40, 0.15, 0.02).unwrap();
    let yeoh = Yeoh::try_new(0.35, -0.04, 0.008, 0.02, 0.5, 2.0).unwrap();
    // Canonical Treloar 3-term Ogden rubber parameters (MPa)
    let ogden = Ogden::try_new(
        vec![
            OgdenTerm::new(0.618, 1.3),
            OgdenTerm::new(0.00118, 5.0),
            OgdenTerm::new(-0.00981, -2.0),
        ],
        100.0,
    )
    .unwrap();

    let stretches: [f64; 9] = [0.70, 0.80, 0.90, 1.00, 1.15, 1.35, 1.60, 1.85, 2.00];

    let mut max_err_mr = 0.0_f64;
    let mut max_err_yeoh = 0.0_f64;
    let mut max_err_ogden = 0.0_f64;

    for &lam in &stretches {
        // --- A. Uniaxial isochoric stretch: F = diag(lam, lam^(-1/2), lam^(-1/2)), J = 1 ---
        // (Includes triple-coalescent lam=1.0 and double-coalescent lam_2 = lam_3 for all lam!)
        let lam_lat = lam.powf(-0.5);
        let f_uni = diag_f(lam, lam_lat, lam_lat);

        // Exact analytical incompressible/isochoric stress differences sigma_11 - sigma_22
        // and nominal stress P_11_inc = (sigma_11 - sigma_22) / lam:
        // Since J = 1, W_vol'(1) = 0 so tr(sigma) = 0 => sigma_11 = 2/3*(sigma_11 - sigma_22),
        // sigma_22 = sigma_33 = -1/3*(sigma_11 - sigma_22).
        let mr_diff_uni = 2.0 * (mr.c10() + mr.c01() / lam) * (lam * lam - 1.0 / lam);
        let i1_uni = lam * lam + 2.0 / lam;
        let psi1_yeoh_uni = yeoh.c10()
            + 2.0 * yeoh.c20() * (i1_uni - 3.0)
            + 3.0 * yeoh.c30() * (i1_uni - 3.0).powi(2);
        let yeoh_diff_uni = 2.0 * psi1_yeoh_uni * (lam * lam - 1.0 / lam);
        let ogden_diff_uni: f64 = ogden
            .terms()
            .iter()
            .map(|t| t.mu * (lam.powf(t.alpha) - lam.powf(-0.5 * t.alpha)))
            .sum();

        for (label, model, expected_diff, max_err) in [
            ("MooneyRivlin", &mr as &dyn FiniteStrainConstitutiveModel, mr_diff_uni, &mut max_err_mr),
            ("Yeoh", &yeoh as &dyn FiniteStrainConstitutiveModel, yeoh_diff_uni, &mut max_err_yeoh),
            ("Ogden", &ogden as &dyn FiniteStrainConstitutiveModel, ogden_diff_uni, &mut max_err_ogden),
        ] {
            let (s_vec, d_vec) = model
                .evaluate_finite_batch(&[f_uni], AnalysisMode::Solid3D)
                .unwrap();
            assert!(d_vec[0].iter().all(|v| v.is_finite()), "{label} non-finite tangent at uniaxial lam={lam}");
            let cauchy = f_uni.push_forward_pk2_to_cauchy(s_vec[0]).unwrap();
            let pk1 = f_uni.first_piola_kirchhoff_from_pk2(s_vec[0]);

            let diff = cauchy.0[0] - cauchy.0[1];
            let err_diff = (diff - expected_diff).abs();
            let err_s11 = (cauchy.0[0] - (2.0 / 3.0) * expected_diff).abs();
            let err_s22 = (cauchy.0[1] + (1.0 / 3.0) * expected_diff).abs();
            let err_s33 = (cauchy.0[2] + (1.0 / 3.0) * expected_diff).abs();
            let err_p11 = (pk1[0] - (2.0 / 3.0) * expected_diff / lam).abs();
            let err = err_diff.max(err_s11).max(err_s22).max(err_s33).max(err_p11);
            *max_err = max_err.max(err);
            assert!(
                err < 1e-10,
                "{label} uniaxial lam={lam}: err={err:.3e} (diff={diff}, expected={expected_diff})"
            );
        }

        // --- B. Equibiaxial isochoric stretch: F = diag(lam, lam, lam^(-2)), J = 1 ---
        // (Double-coalescent lam_1 = lam_2 for all lam!)
        let f_bi = diag_f(lam, lam, 1.0 / (lam * lam));
        let mr_diff_bi = 2.0 * (mr.c10() + mr.c01() * lam * lam) * (lam * lam - lam.powi(-4));
        let i1_bi = 2.0 * lam * lam + lam.powi(-4);
        let psi1_yeoh_bi = yeoh.c10()
            + 2.0 * yeoh.c20() * (i1_bi - 3.0)
            + 3.0 * yeoh.c30() * (i1_bi - 3.0).powi(2);
        let yeoh_diff_bi = 2.0 * psi1_yeoh_bi * (lam * lam - lam.powi(-4));
        let ogden_diff_bi: f64 = ogden
            .terms()
            .iter()
            .map(|t| t.mu * (lam.powf(t.alpha) - lam.powf(-2.0 * t.alpha)))
            .sum();

        for (label, model, expected_diff, max_err) in [
            ("MooneyRivlin", &mr as &dyn FiniteStrainConstitutiveModel, mr_diff_bi, &mut max_err_mr),
            ("Yeoh", &yeoh as &dyn FiniteStrainConstitutiveModel, yeoh_diff_bi, &mut max_err_yeoh),
            ("Ogden", &ogden as &dyn FiniteStrainConstitutiveModel, ogden_diff_bi, &mut max_err_ogden),
        ] {
            let (s_vec, d_vec) = model
                .evaluate_finite_batch(&[f_bi], AnalysisMode::Solid3D)
                .unwrap();
            assert!(d_vec[0].iter().all(|v| v.is_finite()), "{label} non-finite tangent at equibiaxial lam={lam}");
            let cauchy = f_bi.push_forward_pk2_to_cauchy(s_vec[0]).unwrap();
            let pk1 = f_bi.first_piola_kirchhoff_from_pk2(s_vec[0]);

            let diff = cauchy.0[0] - cauchy.0[2];
            // tr(sigma) = 0 with sigma_11 = sigma_22 => sigma_11 = 1/3 * diff, sigma_33 = -2/3 * diff
            let err_diff = (diff - expected_diff).abs();
            let err_s11 = (cauchy.0[0] - (1.0 / 3.0) * expected_diff).abs();
            let err_s22 = (cauchy.0[1] - (1.0 / 3.0) * expected_diff).abs();
            let err_s33 = (cauchy.0[2] + (2.0 / 3.0) * expected_diff).abs();
            let err_p11 = (pk1[0] - (1.0 / 3.0) * expected_diff / lam).abs();
            let err = err_diff.max(err_s11).max(err_s22).max(err_s33).max(err_p11);
            *max_err = max_err.max(err);
            assert!(
                err < 1e-10,
                "{label} equibiaxial lam={lam}: err={err:.3e}"
            );
        }

        // --- C. Pure shear isochoric stretch: F = diag(lam, 1, lam^(-1)), J = 1 ---
        let f_ps = diag_f(lam, 1.0, 1.0 / lam);
        let mr_diff_ps = 2.0 * (mr.c10() + mr.c01()) * (lam * lam - 1.0 / (lam * lam));
        let i1_ps = lam * lam + 1.0 + 1.0 / (lam * lam);
        let psi1_yeoh_ps = yeoh.c10()
            + 2.0 * yeoh.c20() * (i1_ps - 3.0)
            + 3.0 * yeoh.c30() * (i1_ps - 3.0).powi(2);
        let yeoh_diff_ps = 2.0 * psi1_yeoh_ps * (lam * lam - 1.0 / (lam * lam));
        let ogden_diff_ps: f64 = ogden
            .terms()
            .iter()
            .map(|t| t.mu * (lam.powf(t.alpha) - lam.powf(-t.alpha)))
            .sum();

        for (label, model, expected_diff, max_err) in [
            ("MooneyRivlin", &mr as &dyn FiniteStrainConstitutiveModel, mr_diff_ps, &mut max_err_mr),
            ("Yeoh", &yeoh as &dyn FiniteStrainConstitutiveModel, yeoh_diff_ps, &mut max_err_yeoh),
            ("Ogden", &ogden as &dyn FiniteStrainConstitutiveModel, ogden_diff_ps, &mut max_err_ogden),
        ] {
            let (s_vec, d_vec) = model
                .evaluate_finite_batch(&[f_ps], AnalysisMode::Solid3D)
                .unwrap();
            assert!(d_vec[0].iter().all(|v| v.is_finite()), "{label} non-finite tangent at pure-shear lam={lam}");
            let cauchy = f_ps.push_forward_pk2_to_cauchy(s_vec[0]).unwrap();
            let diff = cauchy.0[0] - cauchy.0[2];
            let err = (diff - expected_diff).abs();
            *max_err = max_err.max(err);
            assert!(
                err < 1e-10,
                "{label} pure-shear lam={lam}: err={err:.3e} (diff={diff}, expected={expected_diff})"
            );
        }

        // --- D. True compressible PlaneStress (sigma_33 = 0) equibiaxial & pure-shear ---
        let mode_ps = AnalysisMode::PlaneStress { thickness: 1.0 };
        for (mode_tag, f2d) in [
            ("equibiaxial", diag_f(lam, lam, 1.0)),
            ("pure_shear", diag_f(lam, 1.0, 1.0)),
        ] {
            for (label, model) in [
                ("MooneyRivlin", &mr as &dyn FiniteStrainConstitutiveModel),
                ("Yeoh", &yeoh as &dyn FiniteStrainConstitutiveModel),
                ("Ogden", &ogden as &dyn FiniteStrainConstitutiveModel),
            ] {
                let (s_ps, _) = model.evaluate_finite_batch(&[f2d], mode_ps).unwrap();
                let f33 = model.plane_stress_f33(f2d).unwrap();
                let f_full = diag_f(f2d.0[0], f2d.0[4], f33);
                let (s_3d, _) = model
                    .evaluate_finite_batch(&[f_full], AnalysisMode::Solid3D)
                    .unwrap();
                // Verify exact PlaneStress consistency: S_33 == 0 and in-plane S matches 3D at solved F_33.
                assert!(
                    s_3d[0].0[2].abs() < 1e-11,
                    "{label} {mode_tag} PlaneStress residual S_33 = {:.3e} at lam={lam}",
                    s_3d[0].0[2]
                );
                assert!(
                    (s_ps[0].0[0] - s_3d[0].0[0]).abs() < 1e-12
                        && (s_ps[0].0[1] - s_3d[0].0[1]).abs() < 1e-12,
                    "{label} {mode_tag} PlaneStress S mismatch at lam={lam}"
                );
            }
        }
    }

    // --- E. Exact algebraic model equivalences (Ogden <-> MooneyRivlin <-> Yeoh) ---
    let f_gen = DeformationGradient::from_rows([
        [1.28, 0.17, -0.09],
        [-0.11, 0.91, 0.13],
        [0.08, -0.07, 1.16],
    ]);
    let ogden_equiv_mr = Ogden::try_new(
        vec![
            OgdenTerm::new(2.0 * mr.c10(), 2.0),
            OgdenTerm::new(-2.0 * mr.c01(), -2.0),
        ],
        2.0 / mr.d1(),
    )
    .unwrap();
    let (s_mr, d_mr) = mr.evaluate_3d_point(f_gen).unwrap();
    let (s_og_mr, d_og_mr) = ogden_equiv_mr.evaluate_3d_point(f_gen).unwrap();
    let eq_s_err = s_mr
        .0
        .iter()
        .zip(s_og_mr.0.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let (eq_d_frob, _) = tangent_errors_6x6(&d_mr, &d_og_mr);
    let eq_w_err = (mr.strain_energy(f_gen).unwrap() - ogden_equiv_mr.strain_energy(f_gen).unwrap()).abs();
    assert!(eq_w_err < 1e-13, "Ogden==MooneyRivlin energy err = {eq_w_err:.3e}");
    assert!(eq_s_err < 1e-12, "Ogden==MooneyRivlin stress err = {eq_s_err:.3e}");
    assert!(eq_d_frob < 1e-12, "Ogden==MooneyRivlin tangent err = {eq_d_frob:.3e}");

    let mr_nh = MooneyRivlin::try_new(0.35, 0.0, 0.02).unwrap();
    let yeoh_nh = Yeoh::try_new(0.35, 0.0, 0.0, 0.02, 0.0, 0.0).unwrap();
    let (s_m1, d_m1) = mr_nh.evaluate_3d_point(f_gen).unwrap();
    let (s_y1, d_y1) = yeoh_nh.evaluate_3d_point(f_gen).unwrap();
    let (eq_my_frob, _) = tangent_errors_6x6(&d_m1, &d_y1);
    assert!(
        s_m1.0
            .iter()
            .zip(s_y1.0.iter())
            .all(|(a, b)| (a - b).abs() < 1e-13)
    );
    assert!(eq_my_frob < 1e-13, "Yeoh==MooneyRivlin(C01=0) tangent err = {eq_my_frob:.3e}");

    eprintln!(
        "[golden_hyperelastic_curves] max_err: MR={max_err_mr:.3e}, Yeoh={max_err_yeoh:.3e}, Ogden={max_err_ogden:.3e}, Ogden==MR(S={eq_s_err:.3e}, D={eq_d_frob:.3e})"
    );
}

// ============================================================================
// 2. Ogden Coalescent & Near-Coalescent Eigenvalue L'Hopital Verification
// ============================================================================

#[test]
fn golden_ogden_coalescent_and_near_coalescent_eigenvalues() {
    let ogden = Ogden::try_new(
        vec![
            OgdenTerm::new(0.618, 1.3),
            OgdenTerm::new(0.00118, 5.0),
            OgdenTerm::new(-0.00981, -2.0),
        ],
        80.0,
    )
    .unwrap();

    // Arbitrary 3D rotation Q in SO(3) to test rotated coalescent states with dense off-diagonals
    let a = 0.63_f64;
    let b = -0.47_f64;
    let q_rot = DeformationGradient::from_rows([
        [a.cos() * b.cos(), -a.sin(), a.cos() * b.sin()],
        [a.sin() * b.cos(), a.cos(), a.sin() * b.sin()],
        [-b.sin(), 0.0, b.cos()],
    ]);
    let q_t = q_rot.transpose();

    let mut cases: Vec<(String, DeformationGradient)> = vec![
        ("reference_identity".into(), DeformationGradient::IDENTITY),
        ("hydrostatic_dilation".into(), diag_f(1.22, 1.22, 1.22)),
        ("uniaxial_aligned".into(), diag_f(1.65, 1.65_f64.powf(-0.5), 1.65_f64.powf(-0.5))),
        (
            "uniaxial_rotated".into(),
            q_rot.mul(&diag_f(1.65, 1.65_f64.powf(-0.5), 1.65_f64.powf(-0.5))).mul(&q_t),
        ),
        ("equibiaxial_aligned".into(), diag_f(1.45, 1.45, 1.45_f64.powi(-2))),
        (
            "equibiaxial_rotated".into(),
            q_rot.mul(&diag_f(1.45, 1.45, 1.45_f64.powi(-2))).mul(&q_t),
        ),
    ];

    // Sweep across the L'Hopital transition threshold (delta_lambda from 0 to 1e-3)
    for &delta in &[1e-12, 1e-9, 1e-7, 5e-7, 1e-6, 5e-6, 1e-4, 1e-3] {
        let f_near = q_rot
            .mul(&diag_f(1.5, 0.82 + delta, 0.82))
            .mul(&q_t);
        cases.push((format!("near_coalescent_delta_{delta:.0e}"), f_near));
    }

    let mut worst_frob = 0.0_f64;
    let mut worst_comp = 0.0_f64;
    for (name, f) in &cases {
        let (s, d_ana) = ogden.evaluate_3d_point(*f).unwrap();
        assert!(s.0.iter().all(|v| v.is_finite()), "Ogden non-finite stress at {name}");
        assert!(d_ana.iter().all(|v| v.is_finite()), "Ogden non-finite tangent at {name}");

        // Symmetry check
        for i in 0..6 {
            for j in 0..6 {
                assert!(
                    (d_ana[6 * i + j] - d_ana[6 * j + i]).abs() < 1e-11,
                    "Ogden tangent asymmetric at {name}"
                );
            }
        }

        let d_fd = fd_finite_strain_tangent(&ogden, *f, AnalysisMode::Solid3D);
        let (frob, comp) = tangent_errors_6x6(&d_ana, &d_fd);
        worst_frob = worst_frob.max(frob);
        worst_comp = worst_comp.max(comp);
        assert!(
            frob < 1e-6 && comp < 1e-6,
            "Ogden coalescent case '{name}' failed FD tangent: frob={frob:.3e}, comp={comp:.3e}"
        );
    }

    // Verify exact linearized isotropic stiffness at F = I:
    let (s_ref, d_ref) = ogden.evaluate_3d_point(DeformationGradient::IDENTITY).unwrap();
    assert!(s_ref.0.iter().all(|&v| v.abs() < 1e-14));
    let mu0 = ogden.initial_shear_modulus();
    let k0 = ogden.initial_bulk_modulus();
    let lam0 = k0 - (2.0 / 3.0) * mu0;
    assert!((d_ref[0] - (lam0 + 2.0 * mu0)).abs() < 1e-12);
    assert!((d_ref[1] - lam0).abs() < 1e-12);
    assert!((d_ref[21] - mu0).abs() < 1e-12);

    eprintln!(
        "[golden_ogden_coalescent] cases={} worst_frob={worst_frob:.3e} worst_comp={worst_comp:.3e}",
        cases.len()
    );
}

// ============================================================================
// 3. Algorithmic Tangent Consistency (FD Verification) Across ALL 5 New Models
// ============================================================================

#[test]
fn golden_algorithmic_tangent_fd_all_five_models() {
    // --- A. Finite-strain hyperelastic models (MooneyRivlin, Yeoh, Ogden) ---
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

    let mut worst_hyper_frob = 0.0_f64;
    let mut worst_hyper_comp = 0.0_f64;
    for (label, model) in [
        ("MooneyRivlin", &mr as &dyn FiniteStrainConstitutiveModel),
        ("Yeoh", &yeoh as &dyn FiniteStrainConstitutiveModel),
        ("Ogden", &ogden as &dyn FiniteStrainConstitutiveModel),
    ] {
        for (mode_name, mode, f) in [
            ("Solid3D", AnalysisMode::Solid3D, f_3d),
            ("PlaneStrain", AnalysisMode::PlaneStrain, f_2d),
            ("PlaneStress", AnalysisMode::PlaneStress { thickness: 1.0 }, f_2d),
        ] {
            let (s_vec, d_vec) = model.evaluate_finite_batch(&[f], mode).unwrap();
            if matches!(mode, AnalysisMode::PlaneStress { .. }) {
                assert!(s_vec[0].0[2].abs() < 1e-12, "{label} PlaneStress S_33 != 0");
            }
            let d_fd = fd_finite_strain_tangent(model, f, mode);
            let (frob, comp) = tangent_errors_6x6(&d_vec[0], &d_fd);
            worst_hyper_frob = worst_hyper_frob.max(frob);
            worst_hyper_comp = worst_hyper_comp.max(comp);
            assert!(
                frob < 1e-6 && comp < 1e-6,
                "{label} ({mode_name}) FD tangent err: frob={frob:.3e}, comp={comp:.3e}"
            );
        }
    }

    // --- B. Prony-Series Linear Viscoelasticity (with non-trivial committed hereditary history) ---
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

    let eps_hist = EngineeringStrain::from_components(1.5e-3, -0.7e-3, 0.4e-3, 2.2e-3, -1.1e-3, 0.8e-3);
    let eps_next = EngineeringStrain::from_components(2.8e-3, -1.2e-3, 0.9e-3, -1.6e-3, 1.4e-3, -0.5e-3);
    let eps_2d = EngineeringStrain::from_components(2.5e-3, -0.9e-3, 0.0, 3.1e-3, 0.0, 0.0);

    let mut worst_prony_frob = 0.0_f64;
    let mut worst_prony_comp = 0.0_f64;
    for (mode_name, mode, eps_step1, eps_step2) in [
        ("Solid3D", AnalysisMode::Solid3D, eps_hist, eps_next),
        ("PlaneStrain", AnalysisMode::PlaneStrain, eps_2d, EngineeringStrain([3.1e-3, -1.3e-3, 0.0, 1.8e-3, 0.0, 0.0])),
        ("PlaneStress", AnalysisMode::PlaneStress { thickness: 1.0 }, eps_2d, EngineeringStrain([3.1e-3, -1.3e-3, 0.0, 1.8e-3, 0.0, 0.0])),
    ] {
        // Step 1 to build non-zero committed Maxwell branch history
        let mut s1 = [Stress::ZERO];
        let mut state1 = prony.initial_soa_state(1);
        prony
            .evaluate_batch(
                &ConstitutiveBatchInput {
                    mode,
                    strains: &[eps_step1],
                    committed_state: None,
                },
                &mut ConstitutiveBatchOutput {
                    stresses: &mut s1,
                    tangents: None,
                    trial_state: Some(&mut state1),
                },
            )
            .unwrap();

        // Step 2: check consistent tangent against central FD from committed `state1`
        let mut s2 = [Stress::ZERO];
        let mut d2 = [[0.0; 36]];
        prony
            .evaluate_batch(
                &ConstitutiveBatchInput {
                    mode,
                    strains: &[eps_step2],
                    committed_state: Some(&state1),
                },
                &mut ConstitutiveBatchOutput {
                    stresses: &mut s2,
                    tangents: Some(&mut d2),
                    trial_state: None,
                },
            )
            .unwrap();
        let d_fd = fd_small_strain_tangent(&prony, mode, eps_step2, Some(&state1));
        let (frob, comp) = tangent_errors_6x6(&d2[0], &d_fd);
        worst_prony_frob = worst_prony_frob.max(frob);
        worst_prony_comp = worst_prony_comp.max(comp);
        assert!(
            frob < 1e-6 && comp < 1e-6,
            "PronyViscoelastic ({mode_name}) FD tangent err: frob={frob:.3e}, comp={comp:.3e}"
        );
    }

    // --- C. Norton-Bailey Power-Law Creep (Time-Hardening & Strain-Hardening, all 3 modes) ---
    let mut worst_creep_frob = 0.0_f64;
    let mut worst_creep_comp = 0.0_f64;
    for (law_name, law) in [
        ("TimeHardening", CreepHardeningLaw::TimeHardening),
        ("StrainHardening", CreepHardeningLaw::StrainHardening),
    ] {
        // Parameters chosen so significant nonlinear creep occurs during the step (q/q_tr ~ 0.65)
        let creep = NortonBaileyCreep::try_new(150_000.0, 0.3, 1.5e-11, 3.2, -0.35, law)
            .unwrap()
            .with_default_dt(12.0)
            .unwrap();

        for (mode_name, mode, eps1, eps2) in [
            (
                "Solid3D",
                AnalysisMode::Solid3D,
                EngineeringStrain::from_components(2.0e-3, -0.6e-3, -0.4e-3, 1.8e-3, -0.9e-3, 1.2e-3),
                EngineeringStrain::from_components(3.5e-3, -1.1e-3, 0.5e-3, 2.4e-3, -1.3e-3, 0.8e-3),
            ),
            (
                "PlaneStrain",
                AnalysisMode::PlaneStrain,
                EngineeringStrain::from_components(2.0e-3, -0.6e-3, 0.0, 1.8e-3, 0.0, 0.0),
                EngineeringStrain::from_components(3.5e-3, -1.1e-3, 0.0, 2.4e-3, 0.0, 0.0),
            ),
            (
                "PlaneStress",
                AnalysisMode::PlaneStress { thickness: 1.0 },
                EngineeringStrain::from_components(2.0e-3, -0.6e-3, 0.0, 1.8e-3, 0.0, 0.0),
                EngineeringStrain::from_components(3.5e-3, -1.1e-3, 0.0, 2.4e-3, 0.0, 0.0),
            ),
        ] {
            // Step 1 to accumulate non-zero creep strain and time
            let mut s1 = [Stress::ZERO];
            let mut state1 = NortonBaileyCreep::initial_soa_state(1);
            creep
                .evaluate_batch(
                    &ConstitutiveBatchInput {
                        mode,
                        strains: &[eps1],
                        committed_state: None,
                    },
                    &mut ConstitutiveBatchOutput {
                        stresses: &mut s1,
                        tangents: None,
                        trial_state: Some(&mut state1),
                    },
                )
                .unwrap();
            let st1 = NortonBaileyCreep::read_soa_point(&state1, 0, 1);
            assert!(
                st1.eq_creep_strain > 1e-6,
                "NortonBaileyCreep ({law_name}/{mode_name}) should accumulate measurable creep"
            );

            // Step 2: verify exact consistent elastoviscoplastic tangent against central FD
            let mut s2 = [Stress::ZERO];
            let mut d2 = [[0.0; 36]];
            creep
                .evaluate_batch(
                    &ConstitutiveBatchInput {
                        mode,
                        strains: &[eps2],
                        committed_state: Some(&state1),
                    },
                    &mut ConstitutiveBatchOutput {
                        stresses: &mut s2,
                        tangents: Some(&mut d2),
                        trial_state: None,
                    },
                )
                .unwrap();
            if matches!(mode, AnalysisMode::PlaneStress { .. }) {
                assert!(s2[0].0[2].abs() < 1e-10, "Creep PlaneStress sigma_zz != 0");
            }
            let d_fd = fd_small_strain_tangent(&creep, mode, eps2, Some(&state1));
            let (frob, comp) = tangent_errors_6x6(&d2[0], &d_fd);
            worst_creep_frob = worst_creep_frob.max(frob);
            worst_creep_comp = worst_creep_comp.max(comp);
            assert!(
                frob < 1e-6 && comp < 1e-6,
                "NortonBaileyCreep ({law_name}/{mode_name}) FD tangent err: frob={frob:.3e}, comp={comp:.3e}"
            );
        }
    }

    eprintln!(
        "[golden_tangent_fd_all_5] Hyperelastic(frob={worst_hyper_frob:.3e}, comp={worst_hyper_comp:.3e}) | Prony(frob={worst_prony_frob:.3e}, comp={worst_prony_comp:.3e}) | Creep(frob={worst_creep_frob:.3e}, comp={worst_creep_comp:.3e})"
    );
}

// ============================================================================
// 4. Prony Viscoelastic Step-Strain Relaxation & Ramp Analytical Benchmark
// ============================================================================

#[test]
fn golden_prony_viscoelastic_step_strain_relaxation() {
    let g0 = 1_200.0;
    let k0 = 3_000.0;
    let branches = vec![
        PronyBranch::new(0.20, 0.10, 0.2),
        PronyBranch::new(0.25, 0.15, 2.0),
        PronyBranch::new(0.15, 0.05, 15.0),
        PronyBranch::new(0.10, 0.08, 120.0),
    ];
    let prony = PronyViscoelastic::try_new(g0, k0, branches).unwrap();

    // Non-uniform time grid spanning 4 decades of relaxation times
    let time_grid = [
        0.0, 0.05, 0.15, 0.35, 0.8, 1.5, 3.0, 6.0, 12.0, 25.0, 60.0, 120.0, 250.0, 500.0,
    ];

    // --- A. Pure shear step strain: gamma_xy(t) = gamma_0 * H(t) ---
    let gamma0 = 0.015;
    let eps_shear = EngineeringStrain::from_components(0.0, 0.0, 0.0, gamma0, 0.0, 0.0);
    let mut state = PronyPointState::zero(prony.num_branches());
    let mut max_g_rel_err = 0.0_f64;

    let mut t_prev = 0.0;
    for &t in &time_grid {
        let dt = t - t_prev;
        let res = prony
            .evaluate_point(AnalysisMode::Solid3D, eps_shear, &state, dt, 0)
            .unwrap();
        state = res.trial_state;
        t_prev = t;

        let g_num = res.stress.0[3] / gamma0;
        let g_exact = prony.shear_relaxation_modulus(t);
        let rel_err = (g_num - g_exact).abs() / g_exact;
        max_g_rel_err = max_g_rel_err.max(rel_err);
        assert!(
            rel_err < 1e-10,
            "Prony shear relaxation at t={t}: g_num={g_num}, g_exact={g_exact}, rel_err={rel_err:.3e}"
        );
    }

    // --- B. Pure volumetric step strain: eps_xx = eps_yy = eps_zz = e0 * H(t) ---
    let e0 = 0.005;
    let eps_vol = EngineeringStrain::from_components(e0, e0, e0, 0.0, 0.0, 0.0);
    let mut state_v = PronyPointState::zero(prony.num_branches());
    let mut max_k_rel_err = 0.0_f64;

    let mut t_prev_v = 0.0;
    for &t in &time_grid {
        let dt = t - t_prev_v;
        let res = prony
            .evaluate_point(AnalysisMode::Solid3D, eps_vol, &state_v, dt, 0)
            .unwrap();
        state_v = res.trial_state;
        t_prev_v = t;

        let k_num = res.stress.p() / (3.0 * e0);
        let k_exact = prony.bulk_relaxation_modulus(t);
        let rel_err = (k_num - k_exact).abs() / k_exact;
        max_k_rel_err = max_k_rel_err.max(rel_err);
        assert!(
            rel_err < 1e-10,
            "Prony bulk relaxation at t={t}: k_num={k_num}, k_exact={k_exact}, rel_err={rel_err:.3e}"
        );
    }

    // --- C. Constant-rate shear ramp: gamma_xy(t) = rate * t ---
    // Exact convolution: tau(t) = rate * [G_inf * t + sum_k G_k * tau_k * (1 - exp(-t/tau_k))]
    let rate = 0.002;
    let mut state_r = PronyPointState::zero(prony.num_branches());
    let mut max_ramp_rel_err = 0.0_f64;
    let mut t_prev_r = 0.0;
    for &t in &time_grid[1..] {
        let dt = t - t_prev_r;
        let eps_r = EngineeringStrain::from_components(0.0, 0.0, 0.0, rate * t, 0.0, 0.0);
        let res = prony
            .evaluate_point(AnalysisMode::Solid3D, eps_r, &state_r, dt, 0)
            .unwrap();
        state_r = res.trial_state;
        t_prev_r = t;

        let mut tau_exact = prony.equilibrium_shear_modulus() * t;
        for b in prony.branches() {
            tau_exact += g0 * b.g_i * b.tau_i * (1.0 - (-t / b.tau_i).exp());
        }
        tau_exact *= rate;
        let rel_err = (res.stress.0[3] - tau_exact).abs() / tau_exact;
        max_ramp_rel_err = max_ramp_rel_err.max(rel_err);
        assert!(
            rel_err < 1e-10,
            "Prony shear ramp at t={t}: rel_err={rel_err:.3e}"
        );
    }

    eprintln!(
        "[golden_prony_relaxation] max_G_rel_err={max_g_rel_err:.3e} max_K_rel_err={max_k_rel_err:.3e} max_ramp_rel_err={max_ramp_rel_err:.3e}"
    );
}

// ============================================================================
// 5. Norton-Bailey Constant-Stress Creep & Stress-Relaxation Analytical Benchmarks
// ============================================================================

/// Solves a single uniaxial stress-controlled step (`sigma_xx = sigma_target, sigma_yy = sigma_zz = 0`)
/// using Newton-Raphson with the model's own consistent tangent `C_alg`!
fn solve_uniaxial_constant_stress_step(
    creep: &NortonBaileyCreep,
    committed: &NortonBaileyPointState,
    sigma_target: f64,
    dt: f64,
) -> (NortonBaileyPointState, usize) {
    // By axial symmetry, eps_yy == eps_zz = eps_lat, shear = 0.
    let mut eps_ax = committed.total_strain.0[0];
    let mut eps_lat = committed.total_strain.0[1];
    if committed.time == 0.0 && eps_ax == 0.0 {
        eps_ax = sigma_target / creep.youngs_modulus();
        eps_lat = -creep.poissons_ratio() * eps_ax;
    }

    let tol = 1e-12 * sigma_target.abs().max(1.0);
    for iter in 0..30 {
        let eps = EngineeringStrain::from_components(eps_ax, eps_lat, eps_lat, 0.0, 0.0, 0.0);
        let res = creep
            .evaluate_point(AnalysisMode::Solid3D, eps, committed, dt, 0)
            .unwrap();
        let r0 = res.stress.0[0] - sigma_target;
        let r1 = res.stress.0[1];
        if r0.abs().max(r1.abs()) <= tol {
            return (res.trial_state, iter + 1);
        }
        // 2x2 reduced tangent: d(sigma_xx, sigma_yy) / d(eps_ax, eps_lat)
        // Because eps_yy = eps_zz = eps_lat:
        // d(sigma_xx)/d(eps_lat) = D[0,1] + D[0,2], d(sigma_yy)/d(eps_lat) = D[1,1] + D[1,2].
        let j00 = res.tangent[0];
        let j01 = res.tangent[1] + res.tangent[2];
        let j10 = res.tangent[6];
        let j11 = res.tangent[7] + res.tangent[8];
        let det = j00 * j11 - j01 * j10;
        let d_ax = -(j11 * r0 - j01 * r1) / det;
        let d_lat = -(-j10 * r0 + j00 * r1) / det;
        eps_ax += d_ax;
        eps_lat += d_lat;
    }
    panic!("Uniaxial constant-stress Newton did not converge");
}

#[test]
fn golden_norton_bailey_constant_stress_creep() {
    let e = 150_000.0; // MPa
    let nu = 0.3;
    let a = 1.0e-12; // MPa^(-n) * s^(-(m+1))
    let n = 3.2;
    let m = -0.4;
    let sigma_0 = 200.0; // MPa

    let time_grid = [0.5, 2.0, 5.0, 15.0, 40.0, 100.0, 250.0, 600.0, 1000.0];

    // --- A. Constant-stress uniaxial creep for BOTH Time-Hardening and Strain-Hardening ---
    for (label, law) in [
        ("TimeHardening(m=-0.4)", CreepHardeningLaw::TimeHardening),
        ("StrainHardening(m=-0.4)", CreepHardeningLaw::StrainHardening),
    ] {
        let creep = NortonBaileyCreep::try_new(e, nu, a, n, m, law).unwrap();
        let mut state = NortonBaileyPointState::default();
        let mut t_prev = 0.0;
        let mut max_rel_err = 0.0_f64;
        let mut max_newton_iters = 0usize;

        for &t in &time_grid {
            let dt = t - t_prev;
            let (next_state, iters) =
                solve_uniaxial_constant_stress_step(&creep, &state, sigma_0, dt);
            state = next_state;
            t_prev = t;
            max_newton_iters = max_newton_iters.max(iters);

            let exact_cr = creep.analytical_constant_stress_creep_strain(sigma_0, t);
            let rel_err_eq = (state.eq_creep_strain - exact_cr).abs() / exact_cr;
            let rel_err_ax = (state.creep_strain.0[0] - exact_cr).abs() / exact_cr;
            // Isochoric creep flow: eps_cr_yy == eps_cr_zz == -0.5 * eps_cr_xx
            let vol_cr = state.creep_strain.volumetric().abs();
            // Total axial strain == elastic + creep
            let tot_err = (state.total_strain.0[0] - (sigma_0 / e + exact_cr)).abs()
                / (sigma_0 / e + exact_cr);

            let err = rel_err_eq.max(rel_err_ax).max(tot_err);
            max_rel_err = max_rel_err.max(err);
            assert!(
                err < 1e-4 && vol_cr < 1e-12,
                "NortonBailey {label} at t={t}: err={err:.3e}, vol_cr={vol_cr:.3e}"
            );
        }
        eprintln!(
            "[golden_norton_bailey_creep] {label}: max_rel_err={max_rel_err:.3e} max_newton_iters={max_newton_iters}"
        );
    }

    // --- B. Pure-shear constant-strain stress relaxation ODE benchmark (time-varying stress!) ---
    // Exact ODE: dq/dt = -3 G A q^n t^m
    // => q(t) = [q_0^(1-n) + (n - 1) * 3 G * A / (m + 1) * t^(m + 1)]^(1 / (1 - n))
    let creep_relax =
        NortonBaileyCreep::try_new(e, nu, 2.0e-11, 3.0, -0.25, CreepHardeningLaw::TimeHardening)
            .unwrap();
    let g = creep_relax.shear_modulus();
    let gamma0 = 0.004;
    let eps_shear = EngineeringStrain::from_components(0.0, 0.0, 0.0, gamma0, 0.0, 0.0);
    let q0 = (3.0_f64).sqrt() * g * gamma0;

    let t_end = 50.0_f64;
    let q_exact = (q0.powf(1.0 - creep_relax.creep_n())
        + (creep_relax.creep_n() - 1.0)
            * 3.0
            * g
            * (creep_relax.creep_a() / (creep_relax.creep_m() + 1.0))
            * t_end.powf(creep_relax.creep_m() + 1.0))
    .powf(1.0 / (1.0 - creep_relax.creep_n()));

    // Graded time mesh t_k = t_end * (k / N)^2 resolves the t^m (m = -0.25) initial transient cleanly;
    // verify both accuracy (< 1e-4) and first-order backward-Euler convergence rate as N doubles.
    let run_relax = |n_steps: usize| -> f64 {
        let mut state_r = NortonBaileyPointState::default();
        let mut t_prev = 0.0;
        for k in 1..=n_steps {
            let frac = (k as f64) / (n_steps as f64);
            let t_curr = t_end * frac * frac;
            let dt = t_curr - t_prev;
            let res = creep_relax
                .evaluate_point(AnalysisMode::Solid3D, eps_shear, &state_r, dt, 0)
                .unwrap();
            state_r = res.trial_state;
            t_prev = t_curr;
        }
        state_r.stress.q()
    };

    let q_coarse = run_relax(2000);
    let q_fine = run_relax(16_000);
    let err_coarse = (q_coarse - q_exact).abs() / q_exact;
    let err_fine = (q_fine - q_exact).abs() / q_exact;
    assert!(
        err_fine < 1e-4,
        "NortonBailey stress relaxation ODE rel_err = {err_fine:.3e} (q_fine={q_fine}, q_exact={q_exact})"
    );
    assert!(
        err_coarse / err_fine > 7.5,
        "Expected ~8x first-order error reduction (2000 -> 16000 steps), got {:.2}x",
        err_coarse / err_fine
    );
    eprintln!(
        "[golden_norton_bailey_relaxation_ode] q0={q0:.2} -> q(50)={q_fine:.4} (exact={q_exact:.4}) rel_err(2000)={err_coarse:.3e}, rel_err(16000)={err_fine:.3e} (ratio={:.2}x)",
        err_coarse / err_fine
    );
}

// ============================================================================
// 6. Hyperelastic Frame Indifference (Material Objectivity under SO(3) Rotations)
// ============================================================================

#[test]
fn golden_hyperelastic_material_objectivity_so3() {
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

    let f = DeformationGradient::from_rows([
        [1.24, 0.18, -0.06],
        [-0.10, 0.93, 0.14],
        [0.05, -0.09, 1.17],
    ]);
    // Proper orthogonal rotation Q in SO(3)
    let a = 0.85_f64;
    let b = -0.52_f64;
    let q = DeformationGradient::from_rows([
        [a.cos() * b.cos(), -a.sin(), a.cos() * b.sin()],
        [a.sin() * b.cos(), a.cos(), a.sin() * b.sin()],
        [-b.sin(), 0.0, b.cos()],
    ]);
    let f_rot = q.mul(&f);
    let qm = q.to_matrix();

    let mut max_obj_err = 0.0_f64;
    for (label, model) in [
        ("MooneyRivlin", &mr as &dyn FiniteStrainConstitutiveModel),
        ("Yeoh", &yeoh as &dyn FiniteStrainConstitutiveModel),
        ("Ogden", &ogden as &dyn FiniteStrainConstitutiveModel),
    ] {
        let (s1, d1) = model.evaluate_finite_batch(&[f], AnalysisMode::Solid3D).unwrap();
        let (s2, d2) = model
            .evaluate_finite_batch(&[f_rot], AnalysisMode::Solid3D)
            .unwrap();
        // PK2 stress and material tangent must be strictly invariant under F -> Q F
        let s_err = s1[0]
            .0
            .iter()
            .zip(s2[0].0.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        let (d_err, _) = tangent_errors_6x6(&d1[0], &d2[0]);

        // Cauchy stress must rotate objectively: sigma(Q F) == Q sigma(F) Q^T
        let sig1 = f.push_forward_pk2_to_cauchy(s1[0]).unwrap().to_matrix();
        let sig2 = f_rot.push_forward_pk2_to_cauchy(s2[0]).unwrap().to_matrix();
        let mut q_sig1_qt = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                let mut sum = 0.0;
                for m in 0..3 {
                    for n in 0..3 {
                        sum += qm[i][m] * sig1[m][n] * qm[j][n];
                    }
                }
                q_sig1_qt[i][j] = sum;
            }
        }
        let mut sig_err = 0.0_f64;
        for i in 0..3 {
            for j in 0..3 {
                sig_err = sig_err.max((sig2[i][j] - q_sig1_qt[i][j]).abs());
            }
        }
        max_obj_err = max_obj_err.max(s_err).max(d_err).max(sig_err);
        assert!(
            s_err < 1e-12 && d_err < 1e-12 && sig_err < 1e-12,
            "{label} objectivity failed: s_err={s_err:.3e}, d_err={d_err:.3e}, sig_err={sig_err:.3e}"
        );
    }
    eprintln!("[golden_hyperelastic_objectivity] max_err={max_obj_err:.3e}");
}
