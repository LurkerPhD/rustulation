//! Solid and geotechnical constitutive models plugin crate.

pub mod anisotropic;
pub mod c_abi;
pub mod creep;
pub mod drucker_prager;
pub mod dynamic_loader;
pub mod elastic;
pub mod hyperelastic;
pub mod j2_plastic;
pub mod jit_c99;
pub mod viscoelastic;

pub use anisotropic::{
    anisotropic2d_plugin_descriptor, anisotropic3d_plugin_descriptor,
    constitutive_model_from_spec, orthotropic2d_plugin_descriptor, rotate_shear_2x2,
    rotate_stiffness_2d, rotate_stiffness_3d, rotate_strain_3d_global_to_local,
    rotate_strain_3d_local_to_global, rotate_strain_vec_2d_mat_to_elem,
    rotate_stress_3d_local_to_global, rotate_stress_vec_2d, strain_transform_2d,
    strain_transform_3d_from_matrix, strain_transform_3d_global_to_local,
    strain_transform_3d_local_to_global, Anisotropic2D, Anisotropic3D, Orthotropic2D,
    ANISOTROPIC2D_PLUGIN_ID, ANISOTROPIC3D_PLUGIN_ID, MAT9_UPPER_KEYS, ORTHOTROPIC2D_PLUGIN_ID,
};
pub use c_abi::CAbiConstitutiveAdapter;
pub use creep::{
    norton_bailey_creep_plugin_descriptor, CreepHardeningLaw, NortonBaileyCreep,
    NortonBaileyPointResult, NortonBaileyPointState, NORTON_BAILEY_CREEP_PLUGIN_ALIAS,
    NORTON_BAILEY_CREEP_PLUGIN_ID, NORTON_BAILEY_NUM_STATE_VARS,
};
pub use drucker_prager::{
    drucker_prager_plugin_descriptor, DruckerPrager, DruckerPragerPointResult,
    DruckerPragerPointState, ReturnBranch, DRUCKER_PRAGER_NUM_STATE_VARS, DRUCKER_PRAGER_PLUGIN_ID,
};
pub use dynamic_loader::{
    DynamicCAbiConstitutive, DynamicLibraryHandle, DYNAMIC_CONSTITUTIVE_SLOT_ID,
    SYMBOL_CONSTITUTIVE_EVAL, SYMBOL_PLUGIN_HEADER,
};
pub use elastic::{elastic_plugin_descriptor, Elastic, ELASTIC_PLUGIN_ID};
pub use hyperelastic::{
    finite_strain_model_from_spec, mooney_rivlin_plugin_descriptor, neo_hookean_plugin_descriptor,
    ogden_plugin_descriptor, svk_plugin_descriptor, yeoh_plugin_descriptor, MooneyRivlin,
    NeoHookean, Ogden, OgdenTerm, SaintVenantKirchhoff, Yeoh, MOONEY_RIVLIN_PLUGIN_ALIAS,
    MOONEY_RIVLIN_PLUGIN_ID, NEO_HOOKEAN_PLUGIN_ALIAS, NEO_HOOKEAN_PLUGIN_ID, OGDEN_PLUGIN_ALIAS,
    OGDEN_PLUGIN_ID, SVK_PLUGIN_ALIAS, SVK_PLUGIN_ID, YEOH_PLUGIN_ALIAS, YEOH_PLUGIN_ID,
};
pub use j2_plastic::{
    j2_plastic_plugin_descriptor, FiniteJ2PointResult, FiniteJ2PointState, FiniteJ2PrincipalReturn,
    J2Plastic, J2PointResult, J2PointState, FINITE_J2_NUM_STATE_VARS, J2_PLASTIC_NUM_STATE_VARS,
    J2_PLASTIC_PLUGIN_ALIAS, J2_PLASTIC_PLUGIN_ID,
};
#[cfg(unix)]
pub use jit_c99::compile_and_load_c99_constitutive;
pub use jit_c99::{generate_c99_source, JitCompileReport, JitConstitutiveSpec};
pub use viscoelastic::{
    prony_viscoelastic_plugin_descriptor, PronyBranch, PronyPointResult, PronyPointState,
    PronyViscoelastic, PRONY_VISCOELASTIC_PLUGIN_ALIAS, PRONY_VISCOELASTIC_PLUGIN_ID,
};

use kernel::plugin::PluginRegistry;
use kernel::telemetry::KernelResult;

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Registers all constitutive model plugins provided by `plugin-materials`.
pub fn register_plugins(registry: &mut PluginRegistry) -> KernelResult<()> {
    registry.register(elastic_plugin_descriptor())?;
    registry.register(orthotropic2d_plugin_descriptor())?;
    registry.register(anisotropic2d_plugin_descriptor())?;
    registry.register(anisotropic3d_plugin_descriptor())?;
    registry.register(drucker_prager_plugin_descriptor())?;
    registry.register(j2_plastic_plugin_descriptor())?;
    registry.register(svk_plugin_descriptor())?;
    registry.register(neo_hookean_plugin_descriptor())?;
    registry.register(mooney_rivlin_plugin_descriptor())?;
    registry.register(yeoh_plugin_descriptor())?;
    registry.register(ogden_plugin_descriptor())?;
    registry.register(prony_viscoelastic_plugin_descriptor())?;
    registry.register(norton_bailey_creep_plugin_descriptor())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernel::plugin::Symmetry;
    use continuum::{
        AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
        EngineeringStrain, Stress,
    };
    use kits::diagnostics::DomainErrorCode;
    use std::collections::BTreeMap;

    fn mat_vec_6(d: &[f64; 36], v: &[f64; 6]) -> [f64; 6] {
        let mut out = [0.0; 6];
        for i in 0..6 {
            let mut sum = 0.0;
            for j in 0..6 {
                sum += d[6 * i + j] * v[j];
            }
            out[i] = sum;
        }
        out
    }

    fn central_fd_tangent_model(
        model: &dyn ConstitutiveModel,
        mode: AnalysisMode,
        strain: EngineeringStrain,
        committed: Option<&[f64]>,
    ) -> [f64; 36] {
        // Dimensionless step per §7.2: h_i = eps_mach^(1/3) * max(x_ref, |x_i|)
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

            let in_p = ConstitutiveBatchInput {
                mode,
                strains: &[EngineeringStrain(ep)],
                committed_state: committed,
            };
            let mut out_p = ConstitutiveBatchOutput {
                stresses: &mut sp,
                tangents: None,
                trial_state: None,
            };
            model.evaluate_batch(&in_p, &mut out_p).unwrap();

            let in_m = ConstitutiveBatchInput {
                mode,
                strains: &[EngineeringStrain(em)],
                committed_state: committed,
            };
            let mut out_m = ConstitutiveBatchOutput {
                stresses: &mut sm,
                tangents: None,
                trial_state: None,
            };
            model.evaluate_batch(&in_m, &mut out_m).unwrap();

            for i in 0..6 {
                d_fd[6 * i + j] = (sp[0].0[i] - sm[0].0[i]) / (2.0 * h);
            }
        }
        d_fd
    }

    fn rel_frobenius_6x6(a: &[f64; 36], b: &[f64; 36]) -> f64 {
        let diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt();
        let norm_b = b.iter().map(|y| y * y).sum::<f64>().sqrt();
        diff / norm_b.max(1.0)
    }

    // =========================================================================
    // Elastic tests
    // =========================================================================

    #[test]
    fn parameter_validation_enforces_physical_bounds_and_finiteness() {
        assert!(Elastic::try_new(210e9, 0.3).is_ok());
        assert!(Elastic::try_new(1.0, -0.99).is_ok());
        assert!(Elastic::try_new(1.0, 0.0).is_ok());
        assert!(Elastic::try_new(1.0, 0.4999).is_ok());

        for (e, nu, expected) in [
            (0.0, 0.3, DomainErrorCode::InvalidMaterialParams),
            (-10.0, 0.3, DomainErrorCode::InvalidMaterialParams),
            (100.0, -1.0, DomainErrorCode::InvalidMaterialParams),
            (100.0, -1.2, DomainErrorCode::InvalidMaterialParams),
            (100.0, 0.5, DomainErrorCode::InvalidMaterialParams),
            (100.0, 0.6, DomainErrorCode::InvalidMaterialParams),
            (f64::NAN, 0.3, DomainErrorCode::NonFiniteValue),
            (f64::INFINITY, 0.3, DomainErrorCode::NonFiniteValue),
            (100.0, f64::NAN, DomainErrorCode::NonFiniteValue),
            (100.0, f64::NEG_INFINITY, DomainErrorCode::NonFiniteValue),
        ] {
            let err = Elastic::try_new(e, nu).unwrap_err();
            assert_eq!(err.code.as_str(), expected.as_str(), "case E={e}, nu={nu}");
        }

        let mut params = BTreeMap::new();
        params.insert("E".to_string(), 200e9);
        params.insert("nu".to_string(), 0.25);
        let mat = Elastic::from_params(&params).unwrap();
        assert_eq!(mat.youngs_modulus(), 200e9);
        assert_eq!(mat.poissons_ratio(), 0.25);
    }

    #[test]
    fn plane_stress_plane_strain_and_solid3d_constitutive_matrices_are_exact() {
        let e = 210e3;
        let nu = 0.3;
        let mat = Elastic::try_new(e, nu).unwrap();
        let g = e / (2.0 * (1.0 + nu));
        let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let c_ps = e / (1.0 - nu * nu);

        let d_ps = mat.tangent_plane_stress();
        assert!((d_ps[0] - c_ps).abs() < 1e-10);
        assert!((d_ps[1] - c_ps * nu).abs() < 1e-10);
        assert!((d_ps[6] - c_ps * nu).abs() < 1e-10);
        assert!((d_ps[7] - c_ps).abs() < 1e-10);
        assert!((d_ps[21] - g).abs() < 1e-10);
        assert_eq!(d_ps[14], 0.0);

        let sig0 = 150.0;
        let eps_uniaxial = EngineeringStrain::from_components(
            sig0 / e,
            -nu * sig0 / e,
            0.0,
            0.002,
            0.0,
            0.0,
        );
        let s_ps = mat
            .evaluate_point(AnalysisMode::PlaneStress { thickness: 1.0 }, eps_uniaxial)
            .unwrap();
        assert!((s_ps.0[0] - sig0).abs() < 1e-12);
        assert!(s_ps.0[1].abs() < 1e-12);
        assert_eq!(s_ps.0[2], 0.0);
        assert!((s_ps.0[3] - g * 0.002).abs() < 1e-12);

        let d_pe = mat.tangent_plane_strain();
        let c11 = lam + 2.0 * g;
        assert!((d_pe[0] - c11).abs() < 1e-10);
        assert!((d_pe[1] - lam).abs() < 1e-10);
        assert!((d_pe[6] - lam).abs() < 1e-10);
        assert!((d_pe[7] - c11).abs() < 1e-10);
        assert!((d_pe[12] - lam).abs() < 1e-10);
        assert!((d_pe[13] - lam).abs() < 1e-10);
        assert!((d_pe[21] - g).abs() < 1e-10);

        let pe_strains = [
            EngineeringStrain::from_components(1e-3, -4e-4, 0.0, 6e-4, 0.0, 0.0),
            EngineeringStrain::from_components(2e-3, 1.5e-3, 0.0, -3e-4, 0.0, 0.0),
            EngineeringStrain::from_components(-5e-4, 3e-4, 9.9e-2, 1e-3, 0.0, 0.0),
        ];
        let mut pe_stresses = vec![Stress::ZERO; pe_strains.len()];
        let mut pe_tangents = vec![[0.0; 36]; pe_strains.len()];
        let input = ConstitutiveBatchInput {
            mode: AnalysisMode::PlaneStrain,
            strains: &pe_strains,
            committed_state: None,
        };
        let mut output = ConstitutiveBatchOutput {
            stresses: &mut pe_stresses,
            tangents: Some(&mut pe_tangents),
            trial_state: None,
        };
        mat.evaluate_batch(&input, &mut output).unwrap();
        for (idx, (eps, sig)) in pe_strains.iter().zip(pe_stresses.iter()).enumerate() {
            let expected_szz = nu * (sig.0[0] + sig.0[1]);
            assert!((sig.0[2] - expected_szz).abs() < 1e-11);
            assert!(sig.0[2].abs() > 1e-3);
            let expected_s = mat_vec_6(&pe_tangents[idx], &eps.0);
            for k in 0..6 {
                assert!((sig.0[k] - expected_s[k]).abs() < 1e-12);
            }
        }

        let d_3d = mat.tangent_3d();
        for i in 0..6 {
            for j in 0..6 {
                assert_eq!(d_3d[6 * i + j], d_3d[6 * j + i]);
            }
        }
        let eps_3d = EngineeringStrain::from_components(1.2e-3, -0.5e-3, 0.8e-3, 2.0e-3, -1.5e-3, 0.7e-3);
        for mode in [
            AnalysisMode::PlaneStress { thickness: 2.5 },
            AnalysisMode::PlaneStrain,
            AnalysisMode::Solid3D,
        ] {
            let d_ana = mat.tangent_matrix(mode).unwrap();
            let d_fd = central_fd_tangent_model(&mat, mode, eps_3d, None);
            let err = rel_frobenius_6x6(&d_ana, &d_fd);
            assert!(err < 1e-9, "FD tangent error for {:?} = {}", mode, err);
        }
    }

    #[test]
    fn batch_evaluation_rejects_mismatched_lengths_and_non_finite_strains() {
        let mat = Elastic::try_new(100.0, 0.25).unwrap();
        let strains = [
            EngineeringStrain::from_components(1e-3, 0.0, 0.0, 0.0, 0.0, 0.0),
            EngineeringStrain::from_components(f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0),
        ];
        let mut stresses = [Stress::ZERO; 2];
        let input = ConstitutiveBatchInput {
            mode: AnalysisMode::Solid3D,
            strains: &strains,
            committed_state: None,
        };
        let mut output = ConstitutiveBatchOutput {
            stresses: &mut stresses,
            tangents: None,
            trial_state: None,
        };
        let err = mat.evaluate_batch(&input, &mut output).unwrap_err();
        assert_eq!(err.code.as_str(), DomainErrorCode::NonFiniteValue.as_str());

        let mut short_stresses = [Stress::ZERO; 1];
        let mut bad_out = ConstitutiveBatchOutput {
            stresses: &mut short_stresses,
            tangents: None,
            trial_state: None,
        };
        let err_len = mat.evaluate_batch(&input, &mut bad_out).unwrap_err();
        assert_eq!(err_len.code.as_str(), DomainErrorCode::InvalidMaterialParams.as_str());
    }

    #[test]
    fn from_spec_and_invalid_plane_stress_thickness_are_validated() {
        use continuum::{MaterialId, MaterialSpec};

        let spec = MaterialSpec {
            id: MaterialId(1),
            name: "aluminum".to_string(),
            model_plugin_id: ELASTIC_PLUGIN_ID.to_string(),
            params: BTreeMap::from([("E".to_string(), 70e3), ("nu".to_string(), 0.33)]),
            aliases: vec![],
        };
        let mat = Elastic::from_spec(&spec).unwrap();
        assert_eq!(mat.youngs_modulus(), 70e3);
        assert_eq!(mat.poissons_ratio(), 0.33);

        let mut bad_spec = spec;
        bad_spec.model_plugin_id = "mat.unknown".to_string();
        assert_eq!(
            Elastic::from_spec(&bad_spec).unwrap_err().code.as_str(),
            DomainErrorCode::InvalidMaterialParams.as_str()
        );

        assert_eq!(
            mat.tangent_matrix(AnalysisMode::PlaneStress { thickness: 0.0 })
                .unwrap_err()
                .code
                .as_str(),
            DomainErrorCode::InvalidMaterialParams.as_str()
        );
        assert_eq!(
            mat.tangent_matrix(AnalysisMode::PlaneStress { thickness: f64::NAN })
                .unwrap_err()
                .code
                .as_str(),
            DomainErrorCode::NonFiniteValue.as_str()
        );
    }

    // =========================================================================
    // M5 DruckerPrager tests
    // =========================================================================

    #[test]
    fn drucker_prager_parameter_validation_and_symmetry_flags() {
        let assoc = DruckerPrager::try_new(30e3, 0.3, 20.0, 30.0, 30.0, 500.0).unwrap();
        assert!(assoc.is_associated());
        assert_eq!(assoc.tangent_symmetry(), Symmetry::Symmetric);

        let non_assoc = DruckerPrager::try_new(30e3, 0.3, 20.0, 30.0, 10.0, 500.0).unwrap();
        assert!(!non_assoc.is_associated());
        assert_eq!(non_assoc.tangent_symmetry(), Symmetry::Unsymmetric);

        // Invalid parameters rejected
        assert!(DruckerPrager::try_new(0.0, 0.3, 20.0, 30.0, 10.0, 0.0).is_err());
        assert!(DruckerPrager::try_new(30e3, 0.5, 20.0, 30.0, 10.0, 0.0).is_err());
        assert!(DruckerPrager::try_new(30e3, 0.3, -1.0, 30.0, 10.0, 0.0).is_err());
        assert!(DruckerPrager::try_new(30e3, 0.3, 20.0, 90.0, 10.0, 0.0).is_err());
        assert!(DruckerPrager::try_new(30e3, 0.3, 20.0, 20.0, 25.0, 0.0).is_err()); // psi > phi
        assert!(DruckerPrager::try_new(30e3, 0.3, 20.0, 20.0, -1.0, 0.0).is_err());
        assert!(DruckerPrager::try_new(30e3, 0.3, 20.0, 20.0, 10.0, -5.0).is_err());
        assert_eq!(
            DruckerPrager::try_new(f64::NAN, 0.3, 20.0, 20.0, 10.0, 0.0)
                .unwrap_err()
                .code
                .as_str(),
            DomainErrorCode::NonFiniteValue.as_str()
        );
    }

    #[test]
    fn drucker_prager_consistent_tangent_matches_central_fd_below_1e_7_all_modes() {
        // Test BOTH associated (psi == phi -> symmetric) and non-associated (psi < phi -> unsymmetric)
        // across Solid3D, PlaneStrain, and PlaneStress!
        let models = [
            (
                "associated_hardening",
                DruckerPrager::try_new(30_000.0, 0.3, 20.0, 30.0, 30.0, 1_500.0).unwrap(),
                true,
            ),
            (
                "non_associated_hardening",
                DruckerPrager::try_new(30_000.0, 0.3, 20.0, 30.0, 10.0, 1_500.0).unwrap(),
                false,
            ),
            (
                "non_associated_zero_dilation",
                DruckerPrager::try_new(30_000.0, 0.3, 20.0, 25.0, 0.0, 800.0).unwrap(),
                false,
            ),
        ];

        // Strained strongly into the smooth plastic cone (compressive mean + shear).
        let eps_plastic = EngineeringStrain::from_components(
            -4.0e-3,
            1.5e-3,
            -1.0e-3,
            5.0e-3,
            -2.0e-3,
            1.8e-3,
        );
        let eps_2d = EngineeringStrain::from_components(-4.0e-3, 1.5e-3, 0.0, 5.0e-3, 0.0, 0.0);

        for (label, model, expect_sym) in &models {
            // 1. Solid3D smooth cone
            let mut s = [Stress::ZERO];
            let mut t = [[0.0; 36]];
            let mut trial = DruckerPrager::initial_soa_state(1);
            let input = ConstitutiveBatchInput {
                mode: AnalysisMode::Solid3D,
                strains: &[eps_plastic],
                committed_state: None,
            };
            let mut output = ConstitutiveBatchOutput {
                stresses: &mut s,
                tangents: Some(&mut t),
                trial_state: Some(&mut trial),
            };
            model.evaluate_batch(&input, &mut output).unwrap();
            let pt_res = model
                .evaluate_point(
                    AnalysisMode::Solid3D,
                    eps_plastic,
                    &DruckerPragerPointState::default(),
                    0,
                )
                .unwrap();
            assert_eq!(pt_res.branch, ReturnBranch::SmoothCone, "{label} Solid3D should yield on cone");
            assert!(model.yield_function(&s[0], pt_res.trial_state.kappa).abs() < 1e-10);

            // Check tangent symmetry matches associated vs non-associated
            let mut asym = 0.0_f64;
            for i in 0..6 {
                for j in 0..6 {
                    asym = asym.max((t[0][6 * i + j] - t[0][6 * j + i]).abs());
                }
            }
            if *expect_sym {
                assert!(asym < 1e-10, "{label} associated tangent must be symmetric, asym={asym}");
            } else {
                assert!(asym > 1e-2, "{label} non-associated tangent must be unsymmetric, asym={asym}");
            }

            let d_fd_3d = central_fd_tangent_model(model, AnalysisMode::Solid3D, eps_plastic, None);
            let err_3d = rel_frobenius_6x6(&t[0], &d_fd_3d);
            assert!(err_3d < 1e-7, "{label} Solid3D FD tangent err = {err_3d}");

            // 2. PlaneStrain smooth cone (also verifying true elastoplastic sigma_zz)
            let mut s_pe = [Stress::ZERO];
            let mut t_pe = [[0.0; 36]];
            let in_pe = ConstitutiveBatchInput {
                mode: AnalysisMode::PlaneStrain,
                strains: &[eps_2d],
                committed_state: None,
            };
            let mut out_pe = ConstitutiveBatchOutput {
                stresses: &mut s_pe,
                tangents: Some(&mut t_pe),
                trial_state: None,
            };
            model.evaluate_batch(&in_pe, &mut out_pe).unwrap();
            assert!(s_pe[0].0[2].abs() > 1.0, "{label} PlaneStrain sigma_zz must be non-zero");
            let d_fd_pe = central_fd_tangent_model(model, AnalysisMode::PlaneStrain, eps_2d, None);
            let err_pe = rel_frobenius_6x6(&t_pe[0], &d_fd_pe);
            assert!(err_pe < 1e-7, "{label} PlaneStrain FD tangent err = {err_pe}");

            // 3. PlaneStress smooth cone (verifying sigma_zz == 0 and condensed consistent tangent)
            let mut s_ps = [Stress::ZERO];
            let mut t_ps = [[0.0; 36]];
            let mode_ps = AnalysisMode::PlaneStress { thickness: 1.0 };
            let in_ps = ConstitutiveBatchInput {
                mode: mode_ps,
                strains: &[eps_2d],
                committed_state: None,
            };
            let mut out_ps = ConstitutiveBatchOutput {
                stresses: &mut s_ps,
                tangents: Some(&mut t_ps),
                trial_state: None,
            };
            model.evaluate_batch(&in_ps, &mut out_ps).unwrap();
            assert!(s_ps[0].0[2].abs() < 1e-12, "{label} PlaneStress must enforce sigma_zz = 0");
            let d_fd_ps = central_fd_tangent_model(model, mode_ps, eps_2d, None);
            let err_ps = rel_frobenius_6x6(&t_ps[0], &d_fd_ps);
            assert!(err_ps < 1e-7, "{label} PlaneStress FD tangent err = {err_ps}");
        }
    }

    #[test]
    fn drucker_prager_apex_return_and_tangent_match_fd() {
        let model = DruckerPrager::try_new(30_000.0, 0.25, 10.0, 30.0, 15.0, 2_000.0).unwrap();
        // Large hydrostatic tension + small deviatoric perturbation -> triggers apex return.
        let eps_apex = EngineeringStrain::from_components(5.0e-3, 5.1e-3, 4.9e-3, 2.0e-4, 0.0, 0.0);
        let pt = model
            .evaluate_point(
                AnalysisMode::Solid3D,
                eps_apex,
                &DruckerPragerPointState::default(),
                0,
            )
            .unwrap();
        assert_eq!(pt.branch, ReturnBranch::Apex);
        // At the apex, deviatoric stress is identically zero and f(σ, κ) == 0.
        assert!(pt.stress.j2() < 1e-24);
        assert!((pt.stress.0[0] - pt.stress.0[1]).abs() < 1e-12);
        assert!((pt.stress.0[1] - pt.stress.0[2]).abs() < 1e-12);
        assert!(model.yield_function(&pt.stress, pt.trial_state.kappa).abs() < 1e-10);

        // Central FD verification of apex consistent tangent.
        let d_fd = central_fd_tangent_model(&model, AnalysisMode::Solid3D, eps_apex, None);
        let err = rel_frobenius_6x6(&pt.tangent, &d_fd);
        assert!(err < 1e-7, "Apex FD tangent err = {err}");
    }

    #[test]
    fn drucker_prager_loading_unloading_reloading_and_state_transaction_immutability() {
        let model = DruckerPrager::try_new(20_000.0, 0.3, 15.0, 25.0, 25.0, 1_000.0).unwrap();
        let committed_zero = DruckerPrager::initial_soa_state(1);

        // Step 1: Elastic uniaxial compression (small strain, below yield).
        let eps1 = EngineeringStrain::from_components(-1.0e-4, 0.3e-4, 0.3e-4, 0.0, 0.0, 0.0);
        let mut s1 = [Stress::ZERO];
        let mut state1 = DruckerPrager::initial_soa_state(1);
        model
            .evaluate_batch(
                &ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &[eps1],
                    committed_state: Some(&committed_zero),
                },
                &mut ConstitutiveBatchOutput {
                    stresses: &mut s1,
                    tangents: None,
                    trial_state: Some(&mut state1),
                },
            )
            .unwrap();
        // Committed state must remain untouched; kappa remains 0.
        assert!(committed_zero.iter().all(|&v| v == 0.0));
        let st1 = DruckerPrager::read_soa_point(&state1, 0, 1);
        assert_eq!(st1.kappa, 0.0);
        assert!((s1[0].0[0] - (-20_000.0 * 1.0e-4)).abs() < 1e-10);

        // Step 2: Plastic loading (confined triaxial compression: large axial strain).
        let eps2 = EngineeringStrain::from_components(-6.0e-3, 1.0e-3, 1.0e-3, 0.0, 0.0, 0.0);
        let mut s2 = [Stress::ZERO];
        let mut state2 = DruckerPrager::initial_soa_state(1);
        model
            .evaluate_batch(
                &ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &[eps2],
                    committed_state: Some(&state1),
                },
                &mut ConstitutiveBatchOutput {
                    stresses: &mut s2,
                    tangents: None,
                    trial_state: Some(&mut state2),
                },
            )
            .unwrap();
        let st2 = DruckerPrager::read_soa_point(&state2, 0, 1);
        assert!(st2.kappa > 0.0, "Plastic loading must accumulate kappa > 0");
        assert!(model.yield_function(&s2[0], st2.kappa).abs() < 1e-10);

        // Step 2b (LineSearch / Newton trial immutability):
        // Evaluating a rejected larger trial from `state1` must not affect `state1`!
        let eps_bad_trial = EngineeringStrain::from_components(-20.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut s_tmp = [Stress::ZERO];
        let mut state_tmp = DruckerPrager::initial_soa_state(1);
        model
            .evaluate_batch(
                &ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &[eps_bad_trial],
                    committed_state: Some(&state1),
                },
                &mut ConstitutiveBatchOutput {
                    stresses: &mut s_tmp,
                    tangents: None,
                    trial_state: Some(&mut state_tmp),
                },
            )
            .unwrap();
        // Re-evaluating eps2 from state1 gives bit-for-bit identical stress & state2!
        let mut s2_again = [Stress::ZERO];
        let mut state2_again = DruckerPrager::initial_soa_state(1);
        model
            .evaluate_batch(
                &ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &[eps2],
                    committed_state: Some(&state1),
                },
                &mut ConstitutiveBatchOutput {
                    stresses: &mut s2_again,
                    tangents: None,
                    trial_state: Some(&mut state2_again),
                },
            )
            .unwrap();
        assert_eq!(s2[0], s2_again[0]);
        assert_eq!(state2, state2_again);

        // Step 3: Elastic uniaxial unloading from committed state2
        // (Δε_xx = +5e-4, Δε_yy = Δε_zz = -ν Δε_xx => Δσ_xx = +E Δε_xx, Δσ_yy = Δσ_zz = 0).
        let de_unload = 5.0e-4;
        let nu = model.poissons_ratio();
        let eps3 = EngineeringStrain::from_components(
            eps2.0[0] + de_unload,
            eps2.0[1] - nu * de_unload,
            eps2.0[2] - nu * de_unload,
            0.0,
            0.0,
            0.0,
        );
        let res3 = model
            .evaluate_point(AnalysisMode::Solid3D, eps3, &st2, 0)
            .unwrap();
        assert_eq!(res3.branch, ReturnBranch::Elastic);
        assert_eq!(res3.trial_state.kappa, st2.kappa);
        assert_eq!(res3.trial_state.plastic_strain, st2.plastic_strain);
        // Uniaxial elastic unloading slope must equal Young's modulus E with zero lateral stress change!
        assert!(((res3.stress.0[0] - st2.stress.0[0]) - model.youngs_modulus() * de_unload).abs() < 1e-9);
        assert!((res3.stress.0[1] - st2.stress.0[1]).abs() < 1e-9);
        assert!((res3.stress.0[2] - st2.stress.0[2]).abs() < 1e-9);
    }

    #[test]
    fn plugin_descriptor_registers_and_exposes_schema_bounds() {
        let mut registry = PluginRegistry::new();
        register_plugins(&mut registry).unwrap();

        let desc = registry.get(ELASTIC_PLUGIN_ID).expect("mat.elastic registered");
        assert_eq!(desc.id, "mat.elastic");
        assert_eq!(desc.slot, "material");
        assert!(desc.deterministic);
        assert_eq!(desc.param_schema["properties"]["E"]["exclusiveMinimum"], 0.0);
        assert_eq!(desc.param_schema["properties"]["nu"]["exclusiveMinimum"], -1.0);
        assert_eq!(desc.param_schema["properties"]["nu"]["exclusiveMaximum"], 0.5);

        let dp = registry
            .get(DRUCKER_PRAGER_PLUGIN_ID)
            .expect("mat.drucker_prager registered");
        assert_eq!(dp.id, "mat.drucker_prager");
        assert_eq!(dp.slot, "material");
        assert!(dp.deterministic);
        assert_eq!(dp.param_schema["properties"]["phi_deg"]["exclusiveMaximum"], 90.0);
        assert_eq!(dp.param_schema["properties"]["c"]["minimum"], 0.0);

        for id in [
            MOONEY_RIVLIN_PLUGIN_ID,
            YEOH_PLUGIN_ID,
            OGDEN_PLUGIN_ID,
            PRONY_VISCOELASTIC_PLUGIN_ID,
            NORTON_BAILEY_CREEP_PLUGIN_ID,
        ] {
            let d = registry.get(id).unwrap_or_else(|| panic!("{id} registered"));
            assert_eq!(d.slot, "material");
            assert!(d.deterministic);
        }
    }

    #[test]
    fn industrial_l3_models_parameter_validation_and_spec_dispatch() {
        use continuum::{MaterialId, MaterialSpec};

        // Mooney-Rivlin validation
        assert!(MooneyRivlin::try_new(0.4, 0.1, 0.02).is_ok());
        assert!(MooneyRivlin::try_new(0.4, -0.4, 0.02).is_err()); // C10 + C01 <= 0
        assert!(MooneyRivlin::try_new(0.4, 0.1, 0.0).is_err()); // D1 <= 0
        assert!(MooneyRivlin::try_new(f64::NAN, 0.1, 0.02).is_err());

        // Yeoh validation
        assert!(Yeoh::try_new(0.35, -0.04, 0.008, 0.02, 0.0, 0.0).is_ok());
        assert!(Yeoh::try_new(0.0, 0.0, 0.0, 0.02, 0.0, 0.0).is_err()); // C10 <= 0
        assert!(Yeoh::try_new(0.35, 0.0, 0.0, 0.02, -0.1, 0.0).is_err()); // D2 < 0

        // Ogden validation
        assert!(Ogden::try_new(vec![OgdenTerm::new(0.6, 1.3)], 100.0).is_ok());
        assert!(Ogden::try_new(vec![], 100.0).is_err());
        assert!(Ogden::try_new(vec![OgdenTerm::new(0.6, 0.0)], 100.0).is_err());
        assert!(Ogden::try_new(vec![OgdenTerm::new(-0.6, 2.0)], 100.0).is_err()); // mu0 <= 0
        assert!(Ogden::try_new(vec![OgdenTerm::new(0.6, 2.0)], 0.0).is_err()); // K <= 0

        // Prony viscoelastic validation
        assert!(PronyViscoelastic::try_new(1000.0, 2000.0, vec![PronyBranch::shear(0.3, 1.0)]).is_ok());
        assert!(PronyViscoelastic::try_new(1000.0, 2000.0, vec![]).is_err());
        assert!(PronyViscoelastic::try_new(1000.0, 2000.0, vec![PronyBranch::shear(1.0, 1.0)]).is_err());
        assert!(PronyViscoelastic::try_new(1000.0, 2000.0, vec![PronyBranch::shear(0.3, 0.0)]).is_err());

        // Norton-Bailey creep validation
        assert!(NortonBaileyCreep::try_new(200e3, 0.3, 1e-12, 3.0, -0.5, CreepHardeningLaw::TimeHardening).is_ok());
        assert!(NortonBaileyCreep::try_new(200e3, 0.3, 1e-12, 3.0, -1.0, CreepHardeningLaw::TimeHardening).is_err());
        assert!(NortonBaileyCreep::try_new(200e3, 0.3, 0.0, 3.0, 0.0, CreepHardeningLaw::TimeHardening).is_err());
        assert!(NortonBaileyCreep::try_new(200e3, 0.3, 1e-12, 0.0, 0.0, CreepHardeningLaw::StrainHardening).is_err());

        // Spec factory dispatch (both finite-strain and small-strain)
        let mr_spec = MaterialSpec {
            id: MaterialId(10),
            name: "rubber_mr".into(),
            model_plugin_id: MOONEY_RIVLIN_PLUGIN_ID.into(),
            params: BTreeMap::from([("C10".into(), 0.4), ("C01".into(), 0.1), ("D1".into(), 0.02)]),
            aliases: vec![],
        };
        assert_eq!(finite_strain_model_from_spec(&mr_spec).unwrap().id(), MOONEY_RIVLIN_PLUGIN_ID);
        assert_eq!(constitutive_model_from_spec(&mr_spec).unwrap().id(), MOONEY_RIVLIN_PLUGIN_ID);

        let yeoh_spec = MaterialSpec {
            id: MaterialId(11),
            name: "rubber_yeoh".into(),
            model_plugin_id: YEOH_PLUGIN_ID.into(),
            params: BTreeMap::from([
                ("C10".into(), 0.35),
                ("C20".into(), -0.04),
                ("C30".into(), 0.008),
                ("D1".into(), 0.02),
            ]),
            aliases: vec![],
        };
        assert_eq!(finite_strain_model_from_spec(&yeoh_spec).unwrap().id(), YEOH_PLUGIN_ID);
        assert_eq!(constitutive_model_from_spec(&yeoh_spec).unwrap().id(), YEOH_PLUGIN_ID);

        let ogden_spec = MaterialSpec {
            id: MaterialId(12),
            name: "rubber_ogden".into(),
            model_plugin_id: OGDEN_PLUGIN_ID.into(),
            params: BTreeMap::from([
                ("K".into(), 100.0),
                ("mu1".into(), 0.618),
                ("alpha1".into(), 1.3),
                ("mu2".into(), -0.01),
                ("alpha2".into(), -2.0),
            ]),
            aliases: vec![],
        };
        assert_eq!(finite_strain_model_from_spec(&ogden_spec).unwrap().id(), OGDEN_PLUGIN_ID);
        assert_eq!(constitutive_model_from_spec(&ogden_spec).unwrap().id(), OGDEN_PLUGIN_ID);

        let prony_spec = MaterialSpec {
            id: MaterialId(13),
            name: "polymer_prony".into(),
            model_plugin_id: PRONY_VISCOELASTIC_PLUGIN_ID.into(),
            params: BTreeMap::from([
                ("E".into(), 3000.0),
                ("nu".into(), 0.35),
                ("g1".into(), 0.3),
                ("tau1".into(), 2.0),
                ("g2".into(), 0.2),
                ("tau2".into(), 20.0),
                ("dt".into(), 0.5),
            ]),
            aliases: vec![],
        };
        assert_eq!(constitutive_model_from_spec(&prony_spec).unwrap().id(), PRONY_VISCOELASTIC_PLUGIN_ID);

        let creep_spec = MaterialSpec {
            id: MaterialId(14),
            name: "alloy_creep".into(),
            model_plugin_id: NORTON_BAILEY_CREEP_PLUGIN_ID.into(),
            params: BTreeMap::from([
                ("E".into(), 150_000.0),
                ("nu".into(), 0.3),
                ("A".into(), 1e-12),
                ("n".into(), 3.2),
                ("m".into(), -0.4),
                ("strain_hardening".into(), 1.0),
                ("dt".into(), 10.0),
            ]),
            aliases: vec![],
        };
        assert_eq!(constitutive_model_from_spec(&creep_spec).unwrap().id(), NORTON_BAILEY_CREEP_PLUGIN_ID);
    }

    #[test]
    fn prony_and_creep_soa_state_transaction_immutability() {
        // Verify committed_state is strictly read-only across repeated trial evaluations
        let prony = PronyViscoelastic::from_young_poisson(
            2000.0,
            0.35,
            vec![PronyBranch::new(0.3, 0.1, 1.5), PronyBranch::new(0.2, 0.0, 10.0)],
        )
        .unwrap();
        let committed = prony.initial_soa_state(2);
        let strains = [
            EngineeringStrain::from_components(1e-3, -3e-4, 2e-4, 5e-4, 0.0, 0.0),
            EngineeringStrain::from_components(-2e-3, 1e-3, 0.0, -4e-4, 3e-4, 1e-4),
        ];
        let mut s1 = [Stress::ZERO; 2];
        let mut trial1 = prony.initial_soa_state(2);
        prony
            .evaluate_batch_with_dt(
                &ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &strains,
                    committed_state: Some(&committed),
                },
                0.75,
                &mut ConstitutiveBatchOutput {
                    stresses: &mut s1,
                    tangents: None,
                    trial_state: Some(&mut trial1),
                },
            )
            .unwrap();
        assert!(committed.iter().all(|&v| v == 0.0));
        let mut s2 = [Stress::ZERO; 2];
        let mut trial2 = prony.initial_soa_state(2);
        prony
            .evaluate_batch_with_dt(
                &ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &strains,
                    committed_state: Some(&committed),
                },
                0.75,
                &mut ConstitutiveBatchOutput {
                    stresses: &mut s2,
                    tangents: None,
                    trial_state: Some(&mut trial2),
                },
            )
            .unwrap();
        assert_eq!(s1, s2);
        assert_eq!(trial1, trial2);

        let creep = NortonBaileyCreep::try_new(
            150_000.0,
            0.3,
            1e-11,
            3.0,
            -0.3,
            CreepHardeningLaw::StrainHardening,
        )
        .unwrap();
        let c_committed = NortonBaileyCreep::initial_soa_state(2);
        let mut cs1 = [Stress::ZERO; 2];
        let mut ctrial1 = NortonBaileyCreep::initial_soa_state(2);
        creep
            .evaluate_batch_with_dt(
                &ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &strains,
                    committed_state: Some(&c_committed),
                },
                5.0,
                &mut ConstitutiveBatchOutput {
                    stresses: &mut cs1,
                    tangents: None,
                    trial_state: Some(&mut ctrial1),
                },
            )
            .unwrap();
        assert!(c_committed.iter().all(|&v| v == 0.0));
        let mut cs2 = [Stress::ZERO; 2];
        let mut ctrial2 = NortonBaileyCreep::initial_soa_state(2);
        creep
            .evaluate_batch_with_dt(
                &ConstitutiveBatchInput {
                    mode: AnalysisMode::Solid3D,
                    strains: &strains,
                    committed_state: Some(&c_committed),
                },
                5.0,
                &mut ConstitutiveBatchOutput {
                    stresses: &mut cs2,
                    tangents: None,
                    trial_state: Some(&mut ctrial2),
                },
            )
            .unwrap();
        assert_eq!(cs1, cs2);
        assert_eq!(ctrial1, ctrial2);
    }
}
