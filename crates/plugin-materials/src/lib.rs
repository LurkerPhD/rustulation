//! Solid and geotechnical constitutive models plugin crate.

pub mod elastic;

pub use elastic::{elastic_plugin_descriptor, Elastic, ELASTIC_PLUGIN_ID};

use kernel::plugin::PluginRegistry;
use kernel::telemetry::KernelResult;

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Registers all constitutive model plugins provided by `plugin-materials`.
pub fn register_plugins(registry: &mut PluginRegistry) -> KernelResult<()> {
    registry.register(elastic_plugin_descriptor())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kits::continuum::{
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

    fn central_fd_tangent(model: &Elastic, mode: AnalysisMode, strain: EngineeringStrain) -> [f64; 36] {
        let h_base = f64::EPSILON.cbrt();
        let mut d_fd = [0.0; 36];
        for j in 0..6 {
            let h = h_base * 1.0_f64.max(strain.0[j].abs());
            let mut ep = strain.0;
            let mut em = strain.0;
            ep[j] += h;
            em[j] -= h;
            let sp = model.evaluate_point(mode, EngineeringStrain(ep)).unwrap();
            let sm = model.evaluate_point(mode, EngineeringStrain(em)).unwrap();
            for i in 0..6 {
                d_fd[6 * i + j] = (sp.0[i] - sm.0[i]) / (2.0 * h);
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

        // 1. PlaneStress tangent & stress
        let d_ps = mat.tangent_plane_stress();
        assert!((d_ps[0] - c_ps).abs() < 1e-10);
        assert!((d_ps[1] - c_ps * nu).abs() < 1e-10);
        assert!((d_ps[6] - c_ps * nu).abs() < 1e-10);
        assert!((d_ps[7] - c_ps).abs() < 1e-10);
        assert!((d_ps[21] - g).abs() < 1e-10);
        assert_eq!(d_ps[14], 0.0);

        // Uniaxial stress state in PlaneStress: ε_xx = σ/E, ε_yy = -ν σ/E => σ_xx = σ, σ_yy = 0, σ_zz = 0.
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

        // 2. PlaneStrain tangent & stress preserving true σ_zz = ν (σ_xx + σ_yy)
        let d_pe = mat.tangent_plane_strain();
        let c11 = lam + 2.0 * g;
        assert!((d_pe[0] - c11).abs() < 1e-10);
        assert!((d_pe[1] - lam).abs() < 1e-10);
        assert!((d_pe[6] - lam).abs() < 1e-10);
        assert!((d_pe[7] - c11).abs() < 1e-10);
        assert!((d_pe[12] - lam).abs() < 1e-10);
        assert!((d_pe[13] - lam).abs() < 1e-10);
        assert!((d_pe[21] - g).abs() < 1e-10);

        // Verify σ_zz = ν (σ_xx + σ_yy) across multiple strains (including non-zero input ε_zz which plane strain constrains to 0).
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
            assert!(
                (sig.0[2] - expected_szz).abs() < 1e-11,
                "PlaneStrain σ_zz mismatch at {idx}: got {}, expected {}",
                sig.0[2],
                expected_szz
            );
            assert!(sig.0[2].abs() > 1e-3, "PlaneStrain σ_zz must be non-zero here");
            let expected_s = mat_vec_6(&pe_tangents[idx], &eps.0);
            for k in 0..6 {
                assert!(
                    (sig.0[k] - expected_s[k]).abs() < 1e-12,
                    "PlaneStrain D*eps mismatch at pt {idx}, comp {k}: {} vs {}",
                    sig.0[k],
                    expected_s[k]
                );
            }
        }

        // 3. Solid3D tangent symmetry, stress, and central FD tangent verification across all 3 modes
        let d_3d = mat.tangent_3d();
        for i in 0..6 {
            for j in 0..6 {
                assert_eq!(d_3d[6 * i + j], d_3d[6 * j + i]);
            }
        }
        let eps_3d = EngineeringStrain::from_components(1.2e-3, -0.5e-3, 0.8e-3, 2.0e-3, -1.5e-3, 0.7e-3);
        let s_3d = mat.evaluate_point(AnalysisMode::Solid3D, eps_3d).unwrap();
        let s_3d_mat = mat_vec_6(&d_3d, &eps_3d.0);
        for k in 0..6 {
            assert!((s_3d.0[k] - s_3d_mat[k]).abs() < 1e-12);
        }

        for mode in [
            AnalysisMode::PlaneStress { thickness: 2.5 },
            AnalysisMode::PlaneStrain,
            AnalysisMode::Solid3D,
        ] {
            let d_ana = mat.tangent_matrix(mode).unwrap();
            let d_fd = central_fd_tangent(&mat, mode, eps_3d);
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

        // Mismatched stress slice length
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
        use kits::variational::{MaterialId, MaterialSpec};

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
    }
}
