//! Finite Element Method numerical plugin crate (`method.fem`, `fem.assemble_linear`).

pub mod assembly;
pub mod constraints;
pub mod hex8;
pub mod quad4;
pub mod tet4;

pub use assembly::{
    BlockGaussRecovery, ExtraNeumannLoads, FemAssembler, FemAssemblyConfig, InternalForceRecovery,
    LinearEdgeTraction, SparseMatrixBuilder, SurfacePressure,
};
pub use constraints::{assemble_constraint_matrices, AssembledConstraints, MpcBuilder, Rbe2Spec};
pub use hex8::{
    hex8_element_body_forces, hex8_element_internal_forces, hex8_element_stiffness,
    hex8_gauss_points, hex8_geometry_at, hex8_shape, hex8_strain_at, quad4_face_3d_pressure,
    quad4_face_3d_traction_bilinear, quad4_face_3d_traction_uniform, Hex8GeometryAtPoint,
    Hex8Shape, HEX8_GAUSS_POINTS, HEX8_GAUSS_WEIGHTS,
};
pub use quad4::{
    extract_in_plane_tangent_3x3, quad4_edge_traction_linear, quad4_edge_traction_uniform,
    quad4_element_body_forces, quad4_element_internal_forces, quad4_element_stiffness,
    quad4_gauss_points, quad4_geometry_at, quad4_shape, quad4_strain_at, Quad4GeometryAtPoint,
    Quad4Shape, GAUSS_1D_2PT, QUAD4_GAUSS_POINTS, QUAD4_GAUSS_WEIGHTS,
};
pub use tet4::{
    tet4_element_body_forces, tet4_element_internal_forces, tet4_element_stiffness,
    tet4_gauss_point, tet4_geometry_at, tet4_shape, tet4_strain_at, tri3_face_pressure,
    tri3_face_traction_linear, tri3_face_traction_uniform, Tet4GeometryAtPoint, Tet4Shape,
    TET4_GAUSS_POINT, TET4_GAUSS_WEIGHT,
};

use std::collections::BTreeSet;

use kernel::plugin::{
    CommSideEffect, PluginDescriptor, PluginLifecycle, PluginRegistry, ThreadSafety,
};
use kernel::telemetry::KernelResult;
use serde_json::json;

/// Plugin identifier for the FEM numerical method slot.
pub const FEM_METHOD_PLUGIN_ID: &str = "method.fem";

/// Plugin identifier for the linear FEM physical-system assembler operator.
pub const FEM_ASSEMBLE_LINEAR_PLUGIN_ID: &str = "fem.assemble_linear";

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Static `PluginDescriptor` for `method.fem`.
pub fn fem_method_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        FEM_METHOD_PLUGIN_ID,
        "numerical_method",
        crate_version(),
        "Isoparametric Finite Element Method (Quad4 2D, Tet4/Hex8 3D, RBE2/MPC constraints)",
    );
    desc.provides = vec![
        "numerical_method".to_string(),
        "fem.quad4".to_string(),
        "fem.tet4".to_string(),
        "fem.hex8".to_string(),
        "fem.rbe2".to_string(),
        "fem.mpc".to_string(),
    ];
    desc.requires = vec!["material".to_string()];
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "FEM Numerical Method Configuration",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "storage": {
                "type": "string",
                "enum": ["symmetric_lower", "symmetric_upper", "general"],
                "default": "symmetric_lower"
            },
            "deterministic": {
                "type": "boolean",
                "default": false
            }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Static `PluginDescriptor` for `fem.assemble_linear`.
pub fn fem_assemble_linear_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        FEM_ASSEMBLE_LINEAR_PLUGIN_ID,
        "assembler",
        crate_version(),
        "Assembles global stiffness CscMatrix, external loads, and constraints into PhysicalSystem",
    );
    desc.provides = vec!["assembler".to_string(), "physical_system".to_string()];
    desc.requires = vec!["method.fem".to_string(), "material".to_string()];
    desc.read_slots = BTreeSet::from(["case_ir".to_string(), "material".to_string()]);
    desc.write_slots = BTreeSet::from([
        "physical_system".to_string(),
        "stiffness_matrix".to_string(),
        "external_force".to_string(),
    ]);
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Linear FEM Assembler Parameters",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "storage": {
                "type": "string",
                "enum": ["symmetric_lower", "symmetric_upper", "general"],
                "default": "symmetric_lower"
            },
            "deterministic": {
                "type": "boolean",
                "default": false
            },
            "subcase_id": {
                "type": "integer",
                "minimum": 0,
                "default": 1
            }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Registers all FEM descriptors (`method.fem`, `fem.assemble_linear`) into `PluginRegistry`.
pub fn register_plugins(registry: &mut PluginRegistry) -> KernelResult<()> {
    registry.register(fem_method_descriptor())?;
    registry.register(fem_assemble_linear_descriptor())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernel::data_plane::MatrixStorage;
    use kernel::pass::VersionChain;
    use kits::continuum::{
        AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
        MaterialStateLayout, Stress,
    };
    use kits::diagnostics::DomainErrorCode;
    use kits::variational::builtin::{
        generate_distorted_quad4_patch_2x2, generate_hex8_grid, generate_quad4_grid,
    };
    use kits::variational::{
        AnalysisSequence, BodyForce, CaseIR, CellType, ConstraintId, ConstraintSet, ConstraintTerm,
        DofKind, ElemId, ElementBlock, ExternalIdMap, FrameId, IndependentLoadCase, LoadSet,
        LocalFrame, MaterialId, MaterialSpec, MeshIR, NodeId, PropertyId, PropertySpec,
        SectionSpec, SurfaceTraction,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    /// Local linear elastic constitutive helper implementing `kits::continuum::ConstitutiveModel`
    /// so `plugin-fem` unit tests stay strictly independent of sibling `plugin-materials`.
    struct TestElastic {
        e: f64,
        nu: f64,
    }

    impl TestElastic {
        fn tangent(&self, mode: AnalysisMode) -> [f64; 36] {
            let mut d = [0.0; 36];
            let g = self.e / (2.0 * (1.0 + self.nu));
            match mode {
                AnalysisMode::PlaneStress { .. } => {
                    let c = self.e / (1.0 - self.nu * self.nu);
                    d[0] = c;
                    d[1] = c * self.nu;
                    d[6] = c * self.nu;
                    d[7] = c;
                    d[21] = g;
                }
                AnalysisMode::PlaneStrain => {
                    let lam = self.e * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu));
                    let c11 = lam + 2.0 * g;
                    d[0] = c11;
                    d[1] = lam;
                    d[6] = lam;
                    d[7] = c11;
                    d[12] = lam;
                    d[13] = lam;
                    d[21] = g;
                }
                AnalysisMode::Solid3D => {
                    let lam = self.e * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu));
                    let c11 = lam + 2.0 * g;
                    d[0] = c11;
                    d[1] = lam;
                    d[2] = lam;
                    d[6] = lam;
                    d[7] = c11;
                    d[8] = lam;
                    d[12] = lam;
                    d[13] = lam;
                    d[14] = c11;
                    d[21] = g;
                    d[28] = g;
                    d[35] = g;
                }
            }
            d
        }
    }

    impl ConstitutiveModel for TestElastic {
        fn id(&self) -> &str {
            "test.elastic"
        }

        fn state_layout(&self) -> MaterialStateLayout {
            MaterialStateLayout::stateless()
        }

        fn evaluate_batch(
            &self,
            input: &ConstitutiveBatchInput<'_>,
            output: &mut ConstitutiveBatchOutput<'_>,
        ) -> KernelResult<()> {
            let d = self.tangent(input.mode);
            for (i, eps) in input.strains.iter().enumerate() {
                let mut sig = [0.0; 6];
                for r in 0..6 {
                    let mut sum = 0.0;
                    for c in 0..6 {
                        sum += d[6 * r + c] * eps.0[c];
                    }
                    sig[r] = sum;
                }
                output.stresses[i] = Stress(sig);
            }
            if let Some(tangents) = output.tangents.as_deref_mut() {
                for t in tangents.iter_mut() {
                    *t = d;
                }
            }
            Ok(())
        }
    }

    /// Cyclic Jacobi eigensolver for small symmetric `N x N` matrices (returns sorted ascending eigenvalues).
    fn symmetric_eigenvalues<const N: usize>(mut a: [[f64; N]; N]) -> [f64; N] {
        for _sweep in 0..150 {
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

    // =========================================================================
    // M1 Quad4 tests
    // =========================================================================

    #[test]
    fn quad4_shape_functions_partition_of_unity_kronecker_delta_and_jacobian() {
        let ref_nodes = CellType::Quad4.reference_node_coords();
        for (a, c) in ref_nodes.iter().enumerate() {
            let s = quad4_shape(c[0], c[1]);
            for b in 0..4 {
                let target = if a == b { 1.0 } else { 0.0 };
                assert!((s.n[b] - target).abs() < 1e-15);
            }
        }

        for &(xi, eta) in &[
            (-0.5, 0.25),
            (0.0, 0.0),
            (0.7, -0.3),
            QUAD4_GAUSS_POINTS[0],
            QUAD4_GAUSS_POINTS[2],
        ] {
            let s = quad4_shape(xi, eta);
            let sum_n: f64 = s.n.iter().sum();
            let sum_dxi: f64 = s.dn_dxi.iter().sum();
            let sum_deta: f64 = s.dn_deta.iter().sum();
            assert!((sum_n - 1.0).abs() < 1e-15);
            assert!(sum_dxi.abs() < 1e-15);
            assert!(sum_deta.abs() < 1e-15);
        }

        let quad: [[f64; 2]; 4] = [[0.0, 0.0], [2.2, 0.3], [1.9, 1.8], [-0.2, 1.4]];
        let expected_area: f64 = 0.5
            * ((quad[0][0] * quad[1][1] - quad[1][0] * quad[0][1])
                + (quad[1][0] * quad[2][1] - quad[2][0] * quad[1][1])
                + (quad[2][0] * quad[3][1] - quad[3][0] * quad[2][1])
                + (quad[3][0] * quad[0][1] - quad[0][0] * quad[3][1]))
                .abs();
        let gps = quad4_gauss_points(&quad, Some(ElemId(0)), Some(101)).unwrap();
        let integrated_area: f64 = gps
            .iter()
            .zip(QUAD4_GAUSS_WEIGHTS.iter())
            .map(|(g, w)| g.det_j * w)
            .sum();
        assert!((integrated_area - expected_area).abs() < 1e-14);

        for g in &gps {
            let dxdx: f64 = (0..4).map(|a| g.dn_dx[a] * quad[a][0]).sum();
            let dxdy: f64 = (0..4).map(|a| g.dn_dx[a] * quad[a][1]).sum();
            let dydx: f64 = (0..4).map(|a| g.dn_dy[a] * quad[a][0]).sum();
            let dydy: f64 = (0..4).map(|a| g.dn_dy[a] * quad[a][1]).sum();
            assert!((dxdx - 1.0).abs() < 1e-14);
            assert!(dxdy.abs() < 1e-14);
            assert!(dydx.abs() < 1e-14);
            assert!((dydy - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn single_quad4_stiffness_is_symmetric_with_three_rigid_body_zero_modes() {
        let quad = [[0.0, 0.0], [2.4, 0.2], [2.0, 1.7], [-0.1, 1.3]];
        let gps = quad4_gauss_points(&quad, Some(ElemId(0)), Some(1)).unwrap();
        let mat = TestElastic { e: 210e3, nu: 0.3 };
        let d = mat.tangent(AnalysisMode::PlaneStress { thickness: 1.5 });
        let ke = quad4_element_stiffness(&gps, &[d, d, d, d], 1.5, true).unwrap();

        let mut frob_sq = 0.0;
        for i in 0..8 {
            for j in 0..8 {
                assert_eq!(ke[i][j], ke[j][i], "K_e not symmetric at ({i}, {j})");
                frob_sq += ke[i][j] * ke[i][j];
            }
        }
        let ke_norm = frob_sq.sqrt();

        let rbm_tx = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let rbm_ty = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0];
        let rbm_rz = [
            -quad[0][1],
            quad[0][0],
            -quad[1][1],
            quad[1][0],
            -quad[2][1],
            quad[2][0],
            -quad[3][1],
            quad[3][0],
        ];
        for (label, mode) in [("Tx", rbm_tx), ("Ty", rbm_ty), ("Rz", rbm_rz)] {
            let mut ku = [0.0; 8];
            for i in 0..8 {
                for j in 0..8 {
                    ku[i] += ke[i][j] * mode[j];
                }
            }
            let norm = ku.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(
                norm < 1e-13 * ke_norm,
                "Rigid-body mode {label} residual = {norm}"
            );
        }

        let eigs = symmetric_eigenvalues(ke);
        let lambda_max = eigs[7];
        assert!(lambda_max > 0.0);
        for k in 0..3 {
            assert!(eigs[k].abs() < 1e-12 * lambda_max);
        }
        for k in 3..8 {
            assert!(eigs[k] > 1e-6 * lambda_max);
        }
    }

    #[test]
    fn negative_jacobian_is_rejected_with_external_element_id() {
        let inverted = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
        let err = quad4_gauss_points(&inverted, Some(ElemId(7)), Some(4007)).unwrap_err();
        assert_eq!(err.code.as_str(), DomainErrorCode::NegativeJacobian.as_str());
        assert_eq!(err.context.get("external_elem_id"), Some(&serde_json::json!(4007)));

        let mut mesh = generate_quad4_grid(2.0, 1.0, 2, 1, PropertyId(1)).unwrap();
        mesh.blocks[0].connectivity[4..8].reverse();
        let case = build_test_case(mesh, SectionSpec::Solid2DPlaneStress { thickness: 1.0 });
        let assembler = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(MaterialId(1), Arc::new(TestElastic { e: 100.0, nu: 0.3 }));

        let asm_err = assembler
            .assemble_physical_system(&case, Some(1), Some(1), VersionChain::new())
            .unwrap_err();
        assert_eq!(
            asm_err.code.as_str(),
            DomainErrorCode::NegativeJacobian.as_str()
        );
        assert_eq!(
            asm_err.context.get("external_elem_id"),
            Some(&serde_json::json!(2))
        );
    }

    #[test]
    fn consistent_edge_traction_integration_is_exact_for_uniform_and_linear_loads() {
        let p0 = [1.0, 0.5];
        let p1 = [4.0, 4.5];
        let length = 5.0;
        let thickness = 2.0;

        let t_uni = [12.0, -6.0];
        let f_uni = quad4_edge_traction_uniform(p0, p1, t_uni, thickness).unwrap();
        assert!((f_uni[0] - 0.5 * t_uni[0] * length * thickness).abs() < 1e-12);
        assert!((f_uni[1] - 0.5 * t_uni[1] * length * thickness).abs() < 1e-12);
        assert!((f_uni[2] - 0.5 * t_uni[0] * length * thickness).abs() < 1e-12);
        assert!((f_uni[3] - 0.5 * t_uni[1] * length * thickness).abs() < 1e-12);

        let t0 = [3.0, -9.0];
        let t1 = [15.0, 3.0];
        let f_lin = quad4_edge_traction_linear(p0, p1, t0, t1, thickness).unwrap();
        assert!((f_lin[0] - thickness * length * (t0[0] / 3.0 + t1[0] / 6.0)).abs() < 1e-12);
        assert!((f_lin[1] - thickness * length * (t0[1] / 3.0 + t1[1] / 6.0)).abs() < 1e-12);
        assert!((f_lin[2] - thickness * length * (t0[0] / 6.0 + t1[0] / 3.0)).abs() < 1e-12);
        assert!((f_lin[3] - thickness * length * (t0[1] / 6.0 + t1[1] / 3.0)).abs() < 1e-12);
    }

    fn build_test_case(mesh: MeshIR, section: SectionSpec) -> CaseIR {
        let mut materials = BTreeMap::new();
        materials.insert(
            MaterialId(1),
            MaterialSpec {
                id: MaterialId(1),
                name: "steel".to_string(),
                model_plugin_id: "mat.elastic".to_string(),
                params: BTreeMap::from([("E".to_string(), 210e3), ("nu".to_string(), 0.3)]),
                aliases: vec![],
            },
        );
        let mut properties = BTreeMap::new();
        properties.insert(
            PropertyId(1),
            PropertySpec {
                id: PropertyId(1),
                name: "plate".to_string(),
                material_id: MaterialId(1),
                section,
                aliases: vec![],
            },
        );

        let mut cset = ConstraintSet::new(1, "supports");
        let left_nodes = mesh
            .group_by_name("left")
            .map(|g| g.nodes.clone())
            .unwrap_or_default();
        let mut cid = 1u32;
        for nid in left_nodes {
            cset.add_spc(ConstraintId(cid), nid, DofKind::Tx, 0.0);
            cid += 1;
        }
        cset.add_spc(ConstraintId(cid), NodeId(0), DofKind::Ty, 0.0);

        let load_set = LoadSet {
            id: 1,
            name: "right_tension".to_string(),
            nodal_loads: vec![],
            tractions: vec![SurfaceTraction {
                elem: ElemId(0),
                face_idx: 1,
                traction: [10.0, 0.0, 0.0],
            }],
            body_forces: vec![],
        };

        CaseIR {
            name: "quad4_test".to_string(),
            mesh,
            materials,
            properties,
            load_sets: BTreeMap::from([(1, load_set)]),
            constraint_sets: BTreeMap::from([(1, cset)]),
            analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                id: 1,
                name: "LC1".to_string(),
                load_set_id: Some(1),
                constraint_set_id: Some(1),
            }]),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn consistent_internal_forces_match_k_times_u_and_parallel_equals_deterministic() {
        let mesh = generate_distorted_quad4_patch_2x2(2.0, [0.2, -0.1], PropertyId(1)).unwrap();

        for (section, storage) in [
            (
                SectionSpec::Solid2DPlaneStress { thickness: 1.25 },
                MatrixStorage::SymmetricLower,
            ),
            (SectionSpec::Solid2DPlaneStrain, MatrixStorage::General),
        ] {
            let case = build_test_case(mesh.clone(), section);
            let mat = Arc::new(TestElastic { e: 210e3, nu: 0.3 });

            let asm_det = FemAssembler::new(FemAssemblyConfig {
                storage,
                deterministic: true,
                subcase_id: 1,
            })
            .with_material(MaterialId(1), Arc::clone(&mat) as Arc<dyn ConstitutiveModel>);

            let asm_par = FemAssembler::new(FemAssemblyConfig {
                storage,
                deterministic: false,
                subcase_id: 1,
            })
            .with_material(MaterialId(1), Arc::clone(&mat) as Arc<dyn ConstitutiveModel>);

            let v0 = VersionChain::new();
            let phys_det = asm_det.assemble_linear_subcase(&case, 1, v0).unwrap();
            let phys_par = asm_par.assemble_linear_subcase(&case, 1, v0).unwrap();

            assert_eq!(phys_det.stiffness.col_ptrs(), phys_par.stiffness.col_ptrs());
            assert_eq!(phys_det.stiffness.row_indices(), phys_par.stiffness.row_indices());
            for (a, b) in phys_det
                .stiffness
                .values()
                .iter()
                .zip(phys_par.stiffness.values().iter())
            {
                assert!((a - b).abs() < 1e-12);
            }
            assert_eq!(phys_det.f_ext, phys_par.f_ext);

            let n_dofs = phys_det.dof_layout.num_dofs();
            let mut u = vec![0.0; n_dofs];
            for nid in 0..case.mesh.num_nodes() {
                let [x, y, _] = case.mesh.coords[nid];
                let ux = 1.2e-3 * x + 0.4e-3 * y + 0.15e-3 * x * y;
                let uy = -0.3e-3 * x + 0.8e-3 * y - 0.1e-3 * x * x;
                u[phys_det.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()] = ux;
                u[phys_det.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()] = uy;
            }

            let mut ku = vec![0.0; n_dofs];
            phys_det.stiffness.spmv(&u, &mut ku).unwrap();

            let rec_det = asm_det.compute_internal_forces(&case, &phys_det, &u).unwrap();
            let rec_par = asm_par.compute_internal_forces(&case, &phys_par, &u).unwrap();

            let ku_inf = ku.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let max_diff = rec_det
                .f_int
                .iter()
                .zip(ku.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_diff < 1e-12 * ku_inf);

            for (a, b) in rec_det.f_int.iter().zip(rec_par.f_int.iter()) {
                assert!((a - b).abs() < 1e-12 * ku_inf);
            }

            let res = rec_det.residual(&phys_det).unwrap();
            for i in 0..n_dofs {
                assert!((res[i] - (ku[i] - phys_det.f_ext[i])).abs() < 1e-12 * ku_inf);
            }

            if matches!(section, SectionSpec::Solid2DPlaneStrain) {
                for s in &rec_det.blocks[0].stresses {
                    let expected_szz = 0.3 * (s.0[0] + s.0[1]);
                    assert!((s.0[2] - expected_szz).abs() < 1e-11);
                }
            }

            let stress_buf = rec_det.blocks[0]
                .to_stress_field_buffer("stress_gp", Some("MPa".to_string()))
                .unwrap();
            assert_eq!(stress_buf.meta().shape, vec![16, 6]);
            assert_eq!(stress_buf.meta().location.as_str(), "GaussPoint");
        }
    }

    #[test]
    fn distorted_patch_affine_field_has_exact_constant_strain_stress_and_zero_interior_residual() {
        let mesh = generate_distorted_quad4_patch_2x2(1.0, [0.1, -0.05], PropertyId(1)).unwrap();
        let case = build_test_case(mesh, SectionSpec::Solid2DPlaneStress { thickness: 1.0 });
        let mat = Arc::new(TestElastic { e: 210e3, nu: 0.3 });
        let assembler = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(MaterialId(1), Arc::clone(&mat) as Arc<dyn ConstitutiveModel>);

        let physical = assembler
            .assemble_physical_system(&case, None, Some(1), VersionChain::new())
            .unwrap();

        let a00 = 2.5e-3;
        let a01 = -1.2e-3;
        let a10 = 0.7e-3;
        let a11 = -1.8e-3;
        let bx = 0.05;
        let by = -0.03;

        let n_dofs = physical.dof_layout.num_dofs();
        let mut u_star = vec![0.0; n_dofs];
        for nid in 0..case.mesh.num_nodes() {
            let [x, y, _] = case.mesh.coords[nid];
            u_star[physical.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()] =
                a00 * x + a01 * y + bx;
            u_star[physical.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()] =
                a10 * x + a11 * y + by;
        }

        let rec = assembler
            .compute_internal_forces(&case, &physical, &u_star)
            .unwrap();
        assert_eq!(rec.blocks[0].strains.len(), 16);
        for eps in &rec.blocks[0].strains {
            assert!((eps.0[0] - a00).abs() < 1e-14);
            assert!((eps.0[1] - a11).abs() < 1e-14);
            assert!((eps.0[3] - (a01 + a10)).abs() < 1e-14);
        }

        let f_inf = rec.f_int.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let d4x = physical.dof_layout.node_dof(NodeId(4), DofKind::Tx).unwrap();
        let d4y = physical.dof_layout.node_dof(NodeId(4), DofKind::Ty).unwrap();
        assert!(rec.f_int[d4x].abs() < 1e-12 * f_inf);
        assert!(rec.f_int[d4y].abs() < 1e-12 * f_inf);
    }

    #[test]
    fn linear_edge_traction_assembly_matches_exact_nodal_forces() {
        let mesh = generate_quad4_grid(2.0, 3.0, 1, 1, PropertyId(1)).unwrap();
        let case = build_test_case(mesh, SectionSpec::Solid2DPlaneStress { thickness: 2.0 });
        let assembler = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(MaterialId(1), Arc::new(TestElastic { e: 100.0, nu: 0.25 }));

        let lt = LinearEdgeTraction {
            elem: ElemId(0),
            face_idx: 1,
            traction_n0: [6.0, 0.0],
            traction_n1: [12.0, 3.0],
        };
        let phys = assembler
            .assemble_physical_system_with_linear_tractions(
                &case,
                None,
                &[lt],
                Some(1),
                VersionChain::new(),
            )
            .unwrap();

        let d1x = phys.dof_layout.node_dof(NodeId(1), DofKind::Tx).unwrap();
        let d1y = phys.dof_layout.node_dof(NodeId(1), DofKind::Ty).unwrap();
        let d3x = phys.dof_layout.node_dof(NodeId(3), DofKind::Tx).unwrap();
        let d3y = phys.dof_layout.node_dof(NodeId(3), DofKind::Ty).unwrap();

        assert!((phys.f_ext[d1x] - 24.0).abs() < 1e-12);
        assert!((phys.f_ext[d3x] - 30.0).abs() < 1e-12);
        assert!((phys.f_ext[d1y] - 3.0).abs() < 1e-12);
        assert!((phys.f_ext[d3y] - 6.0).abs() < 1e-12);
    }

    // =========================================================================
    // M2 Tet4, Hex8, Mixed 3D Assembly, Loads, RBE2 & MPC tests
    // =========================================================================

    fn rigid_body_modes_3d<const NODES: usize, const DOFS: usize>(
        coords: &[[f64; 3]; NODES],
    ) -> [[f64; DOFS]; 6] {
        debug_assert_eq!(NODES * 3, DOFS);
        let mut modes = [[0.0; DOFS]; 6];
        for a in 0..NODES {
            let [x, y, z] = coords[a];
            // Tx, Ty, Tz
            modes[0][3 * a] = 1.0;
            modes[1][3 * a + 1] = 1.0;
            modes[2][3 * a + 2] = 1.0;
            // Rx: (0, -z, y) = e_x x r
            modes[3][3 * a + 1] = -z;
            modes[3][3 * a + 2] = y;
            // Ry: (z, 0, -x) = e_y x r
            modes[4][3 * a] = z;
            modes[4][3 * a + 2] = -x;
            // Rz: (-y, x, 0) = e_z x r
            modes[5][3 * a] = -y;
            modes[5][3 * a + 1] = x;
        }
        modes
    }

    #[test]
    fn tet4_partition_of_unity_jacobian_and_six_rigid_body_zero_modes() {
        // Kronecker delta at canonical VTK Tet4 reference nodes.
        let ref_nodes = CellType::Tet4.reference_node_coords();
        for (a, c) in ref_nodes.iter().enumerate() {
            let s = tet4_shape(c[0], c[1], c[2]);
            for b in 0..4 {
                let target = if a == b { 1.0 } else { 0.0 };
                assert!((s.n[b] - target).abs() < 1e-15);
            }
        }

        // Partition of unity & derivative zero sum at interior point.
        let s = tet4_shape(0.2, 0.3, 0.15);
        assert!((s.n.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!(s.dn_dxi.iter().sum::<f64>().abs() < 1e-15);
        assert!(s.dn_deta.iter().sum::<f64>().abs() < 1e-15);
        assert!(s.dn_dzeta.iter().sum::<f64>().abs() < 1e-15);

        // General skewed Tet4 volume & linear completeness.
        let tet: [[f64; 3]; 4] = [
            [0.2, -0.1, 0.3],
            [2.4, 0.1, 0.4],
            [0.5, 1.9, 0.2],
            [0.4, 0.3, 2.1],
        ];
        let gp = tet4_gauss_point(&tet, Some(ElemId(0)), Some(501)).unwrap();
        let e1 = [tet[1][0] - tet[0][0], tet[1][1] - tet[0][1], tet[1][2] - tet[0][2]];
        let e2 = [tet[2][0] - tet[0][0], tet[2][1] - tet[0][1], tet[2][2] - tet[0][2]];
        let e3 = [tet[3][0] - tet[0][0], tet[3][1] - tet[0][1], tet[3][2] - tet[0][2]];
        let exact_vol = (e1[0] * (e2[1] * e3[2] - e2[2] * e3[1])
            - e1[1] * (e2[0] * e3[2] - e2[2] * e3[0])
            + e1[2] * (e2[0] * e3[1] - e2[1] * e3[0]))
            / 6.0;
        assert!((gp.volume - exact_vol).abs() < 1e-14);

        // Linear completeness: ∑ ∂N_a/∂x_i * x_j = δ_ij.
        for i in 0..3 {
            for j in 0..3 {
                let d_vec = match i {
                    0 => &gp.dn_dx,
                    1 => &gp.dn_dy,
                    _ => &gp.dn_dz,
                };
                let sum: f64 = (0..4).map(|a| d_vec[a] * tet[a][j]).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((sum - target).abs() < 1e-14);
            }
        }

        // Stiffness symmetry, 6 rigid-body zero modes, and 6 strictly positive deformational modes.
        let mat = TestElastic { e: 210e3, nu: 0.3 };
        let d3d = mat.tangent(AnalysisMode::Solid3D);
        let (ke, is_sym) = tet4_element_stiffness(&gp, &d3d, true).unwrap();
        assert!(is_sym);

        let mut frob_sq = 0.0;
        for i in 0..12 {
            for j in 0..12 {
                assert_eq!(ke[i][j], ke[j][i]);
                frob_sq += ke[i][j] * ke[i][j];
            }
        }
        let ke_norm = frob_sq.sqrt();
        for (m_idx, mode) in rigid_body_modes_3d::<4, 12>(&tet).iter().enumerate() {
            let mut ku = [0.0; 12];
            for i in 0..12 {
                for j in 0..12 {
                    ku[i] += ke[i][j] * mode[j];
                }
            }
            let res = ku.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(res < 1e-13 * ke_norm, "Tet4 RBM {m_idx} residual = {res}");
        }

        let eigs = symmetric_eigenvalues(ke);
        let lmax = eigs[11];
        assert!(lmax > 0.0);
        for k in 0..6 {
            assert!(
                eigs[k].abs() < 1e-12 * lmax,
                "Tet4 expected zero eigenvalue at {k}, got {}",
                eigs[k]
            );
        }
        for k in 6..12 {
            assert!(
                eigs[k] > 1e-6 * lmax,
                "Tet4 expected positive eigenvalue at {k}, got {}",
                eigs[k]
            );
        }
    }

    #[test]
    fn hex8_partition_of_unity_jacobian_and_six_rigid_body_zero_modes() {
        let ref_nodes = CellType::Hex8.reference_node_coords();
        for (a, c) in ref_nodes.iter().enumerate() {
            let s = hex8_shape(c[0], c[1], c[2]);
            for b in 0..8 {
                let target = if a == b { 1.0 } else { 0.0 };
                assert!((s.n[b] - target).abs() < 1e-15);
            }
        }

        let s = hex8_shape(0.3, -0.4, 0.25);
        assert!((s.n.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!(s.dn_dxi.iter().sum::<f64>().abs() < 1e-15);
        assert!(s.dn_deta.iter().sum::<f64>().abs() < 1e-15);
        assert!(s.dn_dzeta.iter().sum::<f64>().abs() < 1e-15);

        // Distorted non-orthogonal Hex8 element.
        let hex: [[f64; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [2.1, 0.1, -0.05],
            [2.0, 1.6, 0.08],
            [-0.1, 1.5, 0.02],
            [0.05, -0.05, 1.2],
            [2.2, 0.15, 1.25],
            [2.05, 1.7, 1.35],
            [-0.08, 1.45, 1.18],
        ];
        let gps = hex8_gauss_points(&hex, Some(ElemId(0)), Some(901)).unwrap();
        for g in &gps {
            assert!(g.det_j > 0.0);
            for i in 0..3 {
                for j in 0..3 {
                    let d_vec = match i {
                        0 => &g.dn_dx,
                        1 => &g.dn_dy,
                        _ => &g.dn_dz,
                    };
                    let sum: f64 = (0..8).map(|a| d_vec[a] * hex[a][j]).sum();
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!((sum - target).abs() < 1e-14);
                }
            }
        }

        // Exact box volume on a rectangular 2x3x4 Hex8.
        let rect_hex: [[f64; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.0, 3.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 4.0],
            [2.0, 0.0, 4.0],
            [2.0, 3.0, 4.0],
            [0.0, 3.0, 4.0],
        ];
        let rect_gps = hex8_gauss_points(&rect_hex, Some(ElemId(1)), Some(902)).unwrap();
        let vol: f64 = rect_gps.iter().map(|g| g.det_j).sum();
        assert!((vol - 24.0).abs() < 1e-13);

        // Stiffness symmetry, 6 rigid-body zero modes, and 18 strictly positive deformational modes.
        let mat = TestElastic { e: 210e3, nu: 0.3 };
        let d3d = mat.tangent(AnalysisMode::Solid3D);
        let (ke, is_sym) = hex8_element_stiffness(&gps, &[d3d; 8], true).unwrap();
        assert!(is_sym);

        let mut frob_sq = 0.0;
        for i in 0..24 {
            for j in 0..24 {
                assert_eq!(ke[i][j], ke[j][i]);
                frob_sq += ke[i][j] * ke[i][j];
            }
        }
        let ke_norm = frob_sq.sqrt();
        for (m_idx, mode) in rigid_body_modes_3d::<8, 24>(&hex).iter().enumerate() {
            let mut ku = [0.0; 24];
            for i in 0..24 {
                for j in 0..24 {
                    ku[i] += ke[i][j] * mode[j];
                }
            }
            let res = ku.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(res < 1e-13 * ke_norm, "Hex8 RBM {m_idx} residual = {res}");
        }

        let eigs = symmetric_eigenvalues(ke);
        let lmax = eigs[23];
        assert!(lmax > 0.0);
        for k in 0..6 {
            assert!(
                eigs[k].abs() < 1e-12 * lmax,
                "Hex8 expected zero eigenvalue at {k}, got {}",
                eigs[k]
            );
        }
        for k in 6..24 {
            assert!(
                eigs[k] > 1e-6 * lmax,
                "Hex8 expected positive eigenvalue at {k}, got {}",
                eigs[k]
            );
        }
    }

    #[test]
    fn tet4_and_hex8_negative_jacobian_rejected_with_external_elem_id() {
        // Inverted Tet4 (swap nodes 1 and 2).
        let bad_tet = [
            [0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let err_t = tet4_gauss_point(&bad_tet, Some(ElemId(3)), Some(7003)).unwrap_err();
        assert_eq!(err_t.code.as_str(), DomainErrorCode::NegativeJacobian.as_str());
        assert_eq!(
            err_t.context.get("external_elem_id"),
            Some(&serde_json::json!(7003))
        );

        // Inverted Hex8 (swap bottom face and top face).
        let bad_hex = [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ];
        let err_h = hex8_gauss_points(&bad_hex, Some(ElemId(5)), Some(8005)).unwrap_err();
        assert_eq!(err_h.code.as_str(), DomainErrorCode::NegativeJacobian.as_str());
        assert_eq!(
            err_h.context.get("external_elem_id"),
            Some(&serde_json::json!(8005))
        );
    }

    #[test]
    fn surface_traction_pressure_and_gravity_3d_integration_are_exact() {
        // 1. Tri3 face traction (uniform & linear) and pressure on z = 0 face [0, 2, 1] of unit Tet4.
        // Outward normal of [0, 2, 1] = (0, 0, -1), area = 0.5.
        let p0 = [0.0, 0.0, 0.0];
        let p1 = [0.0, 2.0, 0.0];
        let p2 = [3.0, 0.0, 0.0]; // Area = 3.0, outward normal = (0, 0, -1)
        let f_tri_uni = tri3_face_traction_uniform(p0, p1, p2, [6.0, -3.0, 9.0]).unwrap();
        // Each node gets area/3 * traction = 1.0 * [6, -3, 9].
        for a in 0..3 {
            assert!((f_tri_uni[3 * a] - 6.0).abs() < 1e-13);
            assert!((f_tri_uni[3 * a + 1] + 3.0).abs() < 1e-13);
            assert!((f_tri_uni[3 * a + 2] - 9.0).abs() < 1e-13);
        }

        // Linear traction on triangle: f_0 = (A/12)(2 t0 + t1 + t2)
        let f_tri_lin = tri3_face_traction_linear(
            p0,
            p1,
            p2,
            [12.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        )
        .unwrap();
        // A = 3.0 => A/12 = 0.25 => f0x = 6.0, f1x = 3.0, f2x = 3.0 (sum = 12.0 = A * avg_t)
        assert!((f_tri_lin[0] - 6.0).abs() < 1e-13);
        assert!((f_tri_lin[3] - 3.0).abs() < 1e-13);
        assert!((f_tri_lin[6] - 3.0).abs() < 1e-13);

        // Positive pressure p = 10 on outward normal (0, 0, -1) acts inward along +z: total Fz = +30.
        let f_tri_p = tri3_face_pressure(p0, p1, p2, 10.0).unwrap();
        for a in 0..3 {
            assert!(f_tri_p[3 * a].abs() < 1e-13);
            assert!(f_tri_p[3 * a + 1].abs() < 1e-13);
            assert!((f_tri_p[3 * a + 2] - 10.0).abs() < 1e-13);
        }

        // 2. 3D Quad4 face traction & pressure on top face z = 4 of 2x3x4 box (area = 6, outward +z).
        let qface = [
            [0.0, 0.0, 4.0],
            [2.0, 0.0, 4.0],
            [2.0, 3.0, 4.0],
            [0.0, 3.0, 4.0],
        ];
        let f_q_uni = quad4_face_3d_traction_uniform(&qface, [4.0, -8.0, 12.0]).unwrap();
        // Area = 6 => each node gets 1.5 * traction = [6, -12, 18].
        for a in 0..4 {
            assert!((f_q_uni[3 * a] - 6.0).abs() < 1e-12);
            assert!((f_q_uni[3 * a + 1] + 12.0).abs() < 1e-12);
            assert!((f_q_uni[3 * a + 2] - 18.0).abs() < 1e-12);
        }
        // Positive pressure p = 8 on outward +z acts inward along -z: total Fz = -48 (-12 per node).
        let f_q_p = quad4_face_3d_pressure(&qface, 8.0).unwrap();
        for a in 0..4 {
            assert!(f_q_p[3 * a].abs() < 1e-12);
            assert!(f_q_p[3 * a + 1].abs() < 1e-12);
            assert!((f_q_p[3 * a + 2] + 12.0).abs() < 1e-12);
        }

        // 3. Assemble gravity + surface pressure on a 2x1x1 Hex8 mesh (total volume = 2*3*4 = 24).
        let mesh = generate_hex8_grid(2.0, 3.0, 4.0, 2, 1, 1, PropertyId(1)).unwrap();
        let case = CaseIR {
            name: "hex8_loads".to_string(),
            mesh,
            materials: BTreeMap::from([(
                MaterialId(1),
                MaterialSpec {
                    id: MaterialId(1),
                    name: "steel".to_string(),
                    model_plugin_id: "mat.elastic".to_string(),
                    params: BTreeMap::from([("E".to_string(), 210e3), ("nu".to_string(), 0.3)]),
                    aliases: vec![],
                },
            )]),
            properties: BTreeMap::from([(
                PropertyId(1),
                PropertySpec {
                    id: PropertyId(1),
                    name: "solid".to_string(),
                    material_id: MaterialId(1),
                    section: SectionSpec::Solid3D,
                    aliases: vec![],
                },
            )]),
            load_sets: BTreeMap::from([(
                1,
                LoadSet {
                    id: 1,
                    name: "grav_and_traction".to_string(),
                    nodal_loads: vec![],
                    tractions: vec![
                        // Top face (face_idx = 1, outward +z) on both Hex8 elements (area = 3 each)
                        SurfaceTraction {
                            elem: ElemId(0),
                            face_idx: 1,
                            traction: [10.0, 0.0, 0.0],
                        },
                        SurfaceTraction {
                            elem: ElemId(1),
                            face_idx: 1,
                            traction: [10.0, 0.0, 0.0],
                        },
                    ],
                    body_forces: vec![BodyForce {
                        property_id: None,
                        force_per_vol: [0.0, 0.0, -9.81],
                    }],
                },
            )]),
            constraint_sets: BTreeMap::new(),
            analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                id: 1,
                name: "LC1".to_string(),
                load_set_id: Some(1),
                constraint_set_id: None,
            }]),
            metadata: BTreeMap::new(),
        };

        let asm = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(MaterialId(1), Arc::new(TestElastic { e: 210e3, nu: 0.3 }));

        let extra = ExtraNeumannLoads {
            linear_edge_tractions: vec![],
            surface_pressures: vec![
                // Inward pressure p = 5 on top face (outward +z => -z force = -5 * 6 = -30)
                SurfacePressure {
                    elem: ElemId(0),
                    face_idx: 1,
                    pressure: 5.0,
                },
                SurfacePressure {
                    elem: ElemId(1),
                    face_idx: 1,
                    pressure: 5.0,
                },
            ],
        };
        let phys = asm
            .assemble_physical_system_with_extra_loads(&case, Some(1), &extra, None, VersionChain::new())
            .unwrap();

        let mut total_f = [0.0; 3];
        for nid in 0..case.mesh.num_nodes() {
            total_f[0] += phys.f_ext[phys.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()];
            total_f[1] += phys.f_ext[phys.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()];
            total_f[2] += phys.f_ext[phys.dof_layout.node_dof(NodeId(nid), DofKind::Tz).unwrap()];
        }
        // Expected Fx = 10 * 6 = 60; Fy = 0; Fz = -9.81 * 24 - 5 * 6 = -235.44 - 30 = -265.44.
        assert!((total_f[0] - 60.0).abs() < 1e-11);
        assert!(total_f[1].abs() < 1e-11);
        assert!((total_f[2] - (-9.81 * 24.0 - 30.0)).abs() < 1e-11);
    }

    /// Builds a conforming mixed 3D mesh containing one `Hex8` on `[0,1]x[0,1]x[0,1]`
    /// joined across the `x=1` face to 5 `Tet4` elements decomposing `[1,2]x[0,1]x[0,1]`.
    fn build_mixed_hex8_tet4_mesh() -> MeshIR {
        let coords = vec![
            // Hex8 nodes 0..8 on [0,1]^3
            [0.0, 0.0, 0.0], // 0
            [1.0, 0.0, 0.0], // 1
            [1.0, 1.0, 0.0], // 2
            [0.0, 1.0, 0.0], // 3
            [0.0, 0.0, 1.0], // 4
            [1.0, 0.0, 1.0], // 5
            [1.0, 1.0, 1.0], // 6
            [0.0, 1.0, 1.0], // 7
            // Right-cube nodes 8..12 on x = 2
            [2.0, 0.0, 0.0], // 8
            [2.0, 1.0, 0.0], // 9
            [2.0, 0.0, 1.0], // 10
            [2.0, 1.0, 1.0], // 11
        ];
        let mut hex_block = ElementBlock::new(CellType::Hex8, PropertyId(1));
        hex_block
            .push_element(
                ElemId(0),
                &[
                    NodeId(0),
                    NodeId(1),
                    NodeId(2),
                    NodeId(3),
                    NodeId(4),
                    NodeId(5),
                    NodeId(6),
                    NodeId(7),
                ],
            )
            .unwrap();

        // Standard 5-tet decomposition of cube [n000=1, n100=8, n110=9, n010=2, n001=5, n101=10, n111=11, n011=6]
        let (c0, c1, c2, c3, c4, c5, c6, c7) = (
            NodeId(1),
            NodeId(8),
            NodeId(9),
            NodeId(2),
            NodeId(5),
            NodeId(10),
            NodeId(11),
            NodeId(6),
        );
        let mut tet_block = ElementBlock::new(CellType::Tet4, PropertyId(1));
        let tets = [
            [c0, c1, c2, c5],
            [c0, c2, c3, c7],
            [c0, c4, c5, c7],
            [c2, c5, c6, c7],
            [c0, c2, c7, c5],
        ];
        for (i, t) in tets.iter().enumerate() {
            tet_block.push_element(ElemId(1 + i), t).unwrap();
        }

        let mut frames = BTreeMap::new();
        frames.insert(FrameId(0), LocalFrame::global());
        let external_ids = ExternalIdMap::one_based(coords.len(), 6);
        let mesh = MeshIR {
            coords,
            blocks: vec![hex_block, tet_block],
            groups: vec![],
            frames,
            node_frames: BTreeMap::new(),
            external_ids,
            units_tag: None,
        };
        mesh.validate().unwrap();
        mesh
    }

    #[test]
    fn mixed_hex8_tet4_f_int_matches_k_times_u_and_parallel_equals_deterministic() {
        let mesh = build_mixed_hex8_tet4_mesh();
        let case = CaseIR {
            name: "mixed_3d".to_string(),
            mesh,
            materials: BTreeMap::from([(
                MaterialId(1),
                MaterialSpec {
                    id: MaterialId(1),
                    name: "steel".to_string(),
                    model_plugin_id: "mat.elastic".to_string(),
                    params: BTreeMap::from([("E".to_string(), 210e3), ("nu".to_string(), 0.3)]),
                    aliases: vec![],
                },
            )]),
            properties: BTreeMap::from([(
                PropertyId(1),
                PropertySpec {
                    id: PropertyId(1),
                    name: "solid".to_string(),
                    material_id: MaterialId(1),
                    section: SectionSpec::Solid3D,
                    aliases: vec![],
                },
            )]),
            load_sets: BTreeMap::from([(1, LoadSet::default())]),
            constraint_sets: BTreeMap::from([(1, ConstraintSet::new(1, "empty"))]),
            analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                id: 1,
                name: "LC1".to_string(),
                load_set_id: Some(1),
                constraint_set_id: Some(1),
            }]),
            metadata: BTreeMap::new(),
        };

        let mat = Arc::new(TestElastic { e: 210e3, nu: 0.3 });
        for storage in [
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
            MatrixStorage::General,
        ] {
            let asm_det = FemAssembler::new(FemAssemblyConfig {
                storage,
                deterministic: true,
                subcase_id: 1,
            })
            .with_material(MaterialId(1), Arc::clone(&mat) as Arc<dyn ConstitutiveModel>);

            let asm_par = FemAssembler::new(FemAssemblyConfig {
                storage,
                deterministic: false,
                subcase_id: 1,
            })
            .with_material(MaterialId(1), Arc::clone(&mat) as Arc<dyn ConstitutiveModel>);

            let phys_det = asm_det
                .assemble_physical_system(&case, Some(1), None, VersionChain::new())
                .unwrap();
            let phys_par = asm_par
                .assemble_physical_system(&case, Some(1), None, VersionChain::new())
                .unwrap();

            assert_eq!(phys_det.stiffness.col_ptrs(), phys_par.stiffness.col_ptrs());
            assert_eq!(phys_det.stiffness.row_indices(), phys_par.stiffness.row_indices());
            for (a, b) in phys_det
                .stiffness
                .values()
                .iter()
                .zip(phys_par.stiffness.values().iter())
            {
                assert!((a - b).abs() < 1e-11);
            }

            // General 3D non-linear displacement field (combining stretch, shear, bending, twist).
            let n_dofs = phys_det.dof_layout.num_dofs();
            let mut u = vec![0.0; n_dofs];
            for nid in 0..case.mesh.num_nodes() {
                let [x, y, z] = case.mesh.coords[nid];
                u[phys_det.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()] =
                    1.5e-3 * x + 0.4e-3 * y - 0.3e-3 * z + 0.2e-3 * x * y;
                u[phys_det.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()] =
                    -0.2e-3 * x + 0.9e-3 * y + 0.5e-3 * z - 0.1e-3 * y * z;
                u[phys_det.dof_layout.node_dof(NodeId(nid), DofKind::Tz).unwrap()] =
                    0.3e-3 * x - 0.4e-3 * y + 1.1e-3 * z + 0.15e-3 * x * z;
            }

            let mut ku = vec![0.0; n_dofs];
            phys_det.stiffness.spmv(&u, &mut ku).unwrap();
            let ku_inf = ku.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            assert!(ku_inf > 0.0);

            let rec_det = asm_det.compute_internal_forces(&case, &phys_det, &u).unwrap();
            let rec_par = asm_par.compute_internal_forces(&case, &phys_par, &u).unwrap();
            assert_eq!(rec_det.blocks.len(), 2);
            assert_eq!(rec_det.blocks[0].gauss_points_per_elem, 8); // Hex8
            assert_eq!(rec_det.blocks[1].gauss_points_per_elem, 1); // Tet4
            assert_eq!(rec_det.blocks[0].stresses.len(), 8);
            assert_eq!(rec_det.blocks[1].stresses.len(), 5);

            let max_diff = rec_det
                .f_int
                .iter()
                .zip(ku.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-12 * ku_inf,
                "3D f_int != K*u for {:?}: max_diff={max_diff}, ||Ku||={ku_inf}",
                storage
            );
            for (a, b) in rec_det.f_int.iter().zip(rec_par.f_int.iter()) {
                assert!((a - b).abs() < 1e-12 * ku_inf);
            }
        }
    }

    #[test]
    fn rbe2_3d_kinematic_relation_and_mpc_support_separation() {
        // 1x1x1 Hex8 cube plus an external master reference node at (2.0, 0.5, 0.5).
        let mut mesh = generate_hex8_grid(1.0, 1.0, 1.0, 1, 1, 1, PropertyId(1)).unwrap();
        let master = NodeId(mesh.coords.len());
        mesh.coords.push([2.0, 0.5, 0.5]);
        let right_face_slaves = mesh.group_by_name("x_max").unwrap().nodes.clone();
        assert_eq!(right_face_slaves.len(), 4);

        let mut builder = MpcBuilder::new(1, "supports_and_rbe2");
        // Fix left face nodes via Support SPCs (C_s)
        for &nid in &mesh.group_by_name("x_min").unwrap().nodes {
            builder.add_spc(nid, DofKind::Tx, 0.0).unwrap();
            builder.add_spc(nid, DofKind::Ty, 0.0).unwrap();
            builder.add_spc(nid, DofKind::Tz, 0.0).unwrap();
        }
        // Add 3D RBE2 coupling master -> right face slaves (C_m)
        let rbe2 = Rbe2Spec::solid_3d(master, right_face_slaves.clone()).with_label("end_cap");
        builder.add_rbe2(&mesh, &rbe2).unwrap();
        // Also add a general linear MPC equation (C_m)
        builder
            .add_mpc_equation(
                vec![
                    ConstraintTerm {
                        node: master,
                        dof: DofKind::Tx,
                        coeff: 1.0,
                    },
                    ConstraintTerm {
                        node: master,
                        dof: DofKind::Ty,
                        coeff: -2.0,
                    },
                ],
                0.0,
                Some("custom_mpc".to_string()),
            )
            .unwrap();
        let cset = builder.build();

        assert_eq!(cset.support_rows().count(), 12); // 4 left nodes * 3 DOFs
        assert_eq!(cset.mpc_rows().count(), 4 * 3 + 1); // 4 slaves * 3 DOFs + 1 custom MPC

        // Build DofLayout on demand: master node must get [Tx, Ty, Tz, Rx, Ry, Rz] activated!
        let layout = FemAssembler::build_dof_layout_with_constraints(&mesh, Some(&cset)).unwrap();
        for dof in [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ] {
            assert!(
                layout.node_dof(master, dof).is_some(),
                "Master DOF {:?} should be activated on demand by RBE2",
                dof
            );
        }

        // Assemble C_s and C_m separately via PhysicalSystem.
        let case = CaseIR {
            name: "rbe2_3d_test".to_string(),
            mesh: mesh.clone(),
            materials: BTreeMap::from([(
                MaterialId(1),
                MaterialSpec {
                    id: MaterialId(1),
                    name: "steel".to_string(),
                    model_plugin_id: "mat.elastic".to_string(),
                    params: BTreeMap::from([("E".to_string(), 210e3), ("nu".to_string(), 0.3)]),
                    aliases: vec![],
                },
            )]),
            properties: BTreeMap::from([(
                PropertyId(1),
                PropertySpec {
                    id: PropertyId(1),
                    name: "solid".to_string(),
                    material_id: MaterialId(1),
                    section: SectionSpec::Solid3D,
                    aliases: vec![],
                },
            )]),
            load_sets: BTreeMap::new(),
            constraint_sets: BTreeMap::from([(1, cset)]),
            analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                id: 1,
                name: "LC1".to_string(),
                load_set_id: None,
                constraint_set_id: Some(1),
            }]),
            metadata: BTreeMap::new(),
        };

        let asm = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(MaterialId(1), Arc::new(TestElastic { e: 210e3, nu: 0.3 }));

        let phys = asm
            .assemble_physical_system(&case, None, Some(1), VersionChain::new())
            .unwrap();
        let (cs, gs) = phys.constraints_support.as_ref().expect("C_s assembled");
        let (cm, gm) = phys.constraints_mpc.as_ref().expect("C_m assembled");
        assert_eq!(cs.nrows(), 12);
        assert_eq!(gs.len(), 12);
        assert_eq!(cm.nrows(), 13);
        assert_eq!(gm.len(), 13);

        // Verify exact 3D RBE2 rigid-body kinematics: u_s = u_m + theta_m x (x_s - x_m)
        // satisfies ALL 12 RBE2 rows of C_m * u == 0 to machine precision!
        let u_m = [0.4, 0.2, -0.15]; // satisfies custom MPC u_mx - 2 u_my = 0 too!
        let theta_m = [0.03, -0.05, 0.07];
        let xm = mesh.coords[master.0];
        let mut u = vec![0.0; phys.dof_layout.num_dofs()];
        u[phys.dof_layout.node_dof(master, DofKind::Tx).unwrap()] = u_m[0];
        u[phys.dof_layout.node_dof(master, DofKind::Ty).unwrap()] = u_m[1];
        u[phys.dof_layout.node_dof(master, DofKind::Tz).unwrap()] = u_m[2];
        u[phys.dof_layout.node_dof(master, DofKind::Rx).unwrap()] = theta_m[0];
        u[phys.dof_layout.node_dof(master, DofKind::Ry).unwrap()] = theta_m[1];
        u[phys.dof_layout.node_dof(master, DofKind::Rz).unwrap()] = theta_m[2];

        for &slave in &right_face_slaves {
            let xs = mesh.coords[slave.0];
            let r = [xs[0] - xm[0], xs[1] - xm[1], xs[2] - xm[2]];
            // theta_m x r
            let cross = [
                theta_m[1] * r[2] - theta_m[2] * r[1],
                theta_m[2] * r[0] - theta_m[0] * r[2],
                theta_m[0] * r[1] - theta_m[1] * r[0],
            ];
            u[phys.dof_layout.node_dof(slave, DofKind::Tx).unwrap()] = u_m[0] + cross[0];
            u[phys.dof_layout.node_dof(slave, DofKind::Ty).unwrap()] = u_m[1] + cross[1];
            u[phys.dof_layout.node_dof(slave, DofKind::Tz).unwrap()] = u_m[2] + cross[2];
        }

        let mut cmu = vec![0.0; cm.nrows()];
        cm.spmv(&u, &mut cmu).unwrap();
        for (row, (&val, &rhs)) in cmu.iter().zip(gm.iter()).enumerate() {
            assert!(
                (val - rhs).abs() < 1e-14,
                "RBE2/MPC row {row} violated: {val} != {rhs}"
            );
        }

        // Perturbing a single slave DOF must violate C_m * u == g_m!
        let s0x = phys.dof_layout.node_dof(right_face_slaves[0], DofKind::Tx).unwrap();
        u[s0x] += 1e-3;
        cm.spmv(&u, &mut cmu).unwrap();
        assert!((cmu[0] - 1e-3).abs() < 1e-14);
    }

    #[test]
    fn fem_plugin_descriptors_register_cleanly() {
        let mut registry = PluginRegistry::new();
        register_plugins(&mut registry).unwrap();

        let method = registry.get(FEM_METHOD_PLUGIN_ID).expect("method.fem registered");
        assert_eq!(method.slot, "numerical_method");
        assert!(method.deterministic);
        assert!(method.provides.contains(&"fem.tet4".to_string()));
        assert!(method.provides.contains(&"fem.hex8".to_string()));
        assert!(method.provides.contains(&"fem.rbe2".to_string()));

        let asm = registry
            .get(FEM_ASSEMBLE_LINEAR_PLUGIN_ID)
            .expect("fem.assemble_linear registered");
        assert_eq!(asm.slot, "assembler");
        assert!(asm.read_slots.contains("case_ir"));
        assert!(asm.write_slots.contains("physical_system"));
    }
}
