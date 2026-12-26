//! Finite Element Method numerical plugin crate (`method.fem`, `fem.assemble_linear`).

pub mod assembly;
pub mod quad4;

pub use assembly::{
    BlockGaussRecovery, FemAssembler, FemAssemblyConfig, InternalForceRecovery, LinearEdgeTraction,
    SparseMatrixBuilder,
};
pub use quad4::{
    extract_in_plane_tangent_3x3, quad4_edge_traction_linear, quad4_edge_traction_uniform,
    quad4_element_body_forces, quad4_element_internal_forces, quad4_element_stiffness,
    quad4_gauss_points, quad4_geometry_at, quad4_shape, quad4_strain_at, Quad4GeometryAtPoint,
    Quad4Shape, GAUSS_1D_2PT, QUAD4_GAUSS_POINTS, QUAD4_GAUSS_WEIGHTS,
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
        "Isoparametric Finite Element Method (Quad4 2x2 Gauss quadrature, PlaneStress/PlaneStrain)",
    );
    desc.provides = vec!["numerical_method".to_string(), "fem.quad4".to_string()];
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
    use kits::variational::builtin::{generate_distorted_quad4_patch_2x2, generate_quad4_grid};
    use kits::variational::{
        AnalysisSequence, CaseIR, CellType, ConstraintId, ConstraintSet, DofKind, ElemId,
        IndependentLoadCase, LoadSet, MaterialId, MaterialSpec, NodeId, PropertyId, PropertySpec,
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

    /// Cyclic Jacobi eigensolver for small symmetric 8x8 matrices (returns sorted ascending eigenvalues).
    fn symmetric_eigenvalues_8x8(mut a: [[f64; 8]; 8]) -> [f64; 8] {
        for _sweep in 0..100 {
            let mut max_off = 0.0_f64;
            for p in 0..8 {
                for q in (p + 1)..8 {
                    max_off = max_off.max(a[p][q].abs());
                }
            }
            if max_off < 1e-15 {
                break;
            }
            for p in 0..8 {
                for q in (p + 1)..8 {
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

                    for r in 0..8 {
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
        let mut vals = [0.0; 8];
        for i in 0..8 {
            vals[i] = a[i][i];
        }
        vals.sort_by(|x, y| x.total_cmp(y));
        vals
    }

    #[test]
    fn quad4_shape_functions_partition_of_unity_kronecker_delta_and_jacobian() {
        let ref_nodes = CellType::Quad4.reference_node_coords();
        // Kronecker delta at canonical VTK reference nodes.
        for (a, c) in ref_nodes.iter().enumerate() {
            let s = quad4_shape(c[0], c[1]);
            for b in 0..4 {
                let target = if a == b { 1.0 } else { 0.0 };
                assert!((s.n[b] - target).abs() < 1e-15);
            }
        }

        // Partition of unity & zero derivative sum at interior/Gauss points.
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

        // Exact area integration on a general convex quadrilateral via 2x2 Gauss quadrature.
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

        // Verify linear completeness: ∑ dN_a/dx * x_a == 1, ∑ dN_a/dx * y_a == 0, etc.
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

        // Exact symmetry check.
        let mut frob_sq = 0.0;
        for i in 0..8 {
            for j in 0..8 {
                assert_eq!(ke[i][j], ke[j][i], "K_e not symmetric at ({i}, {j})");
                frob_sq += ke[i][j] * ke[i][j];
            }
        }
        let ke_norm = frob_sq.sqrt();

        // Explicit 2D rigid-body modes: Tx, Ty, and infinitesimal in-plane rotation Rz.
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

        // Full spectrum check: exactly 3 zero eigenvalues and 5 strictly positive eigenvalues.
        let eigs = symmetric_eigenvalues_8x8(ke);
        let lambda_max = eigs[7];
        assert!(lambda_max > 0.0);
        for k in 0..3 {
            assert!(
                eigs[k].abs() < 1e-12 * lambda_max,
                "Expected zero rigid-body eigenvalue at {k}, got {}",
                eigs[k]
            );
        }
        for k in 3..8 {
            assert!(
                eigs[k] > 1e-6 * lambda_max,
                "Expected strictly positive deformational eigenvalue at {k}, got {}",
                eigs[k]
            );
        }
    }

    #[test]
    fn negative_jacobian_is_rejected_with_external_element_id() {
        // Clockwise (inverted) Quad4 element.
        let inverted = [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]];
        let err = quad4_gauss_points(&inverted, Some(ElemId(7)), Some(4007)).unwrap_err();
        assert_eq!(err.code.as_str(), DomainErrorCode::NegativeJacobian.as_str());
        assert_eq!(err.context.get("external_elem_id"), Some(&serde_json::json!(4007)));

        // Also test through full FemAssembler with a corrupted mesh element.
        let mut mesh = generate_quad4_grid(2.0, 1.0, 2, 1, PropertyId(1)).unwrap();
        // Flip node order of second element (internal ElemId(1), external ID 2) to clockwise.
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
        let p1 = [4.0, 4.5]; // Edge length = 5.0
        let length = 5.0;
        let thickness = 2.0;

        // 1. Uniform traction: f0 = f1 = 0.5 * t * L * thickness.
        let t_uni = [12.0, -6.0];
        let f_uni = quad4_edge_traction_uniform(p0, p1, t_uni, thickness).unwrap();
        assert!((f_uni[0] - 0.5 * t_uni[0] * length * thickness).abs() < 1e-12);
        assert!((f_uni[1] - 0.5 * t_uni[1] * length * thickness).abs() < 1e-12);
        assert!((f_uni[2] - 0.5 * t_uni[0] * length * thickness).abs() < 1e-12);
        assert!((f_uni[3] - 0.5 * t_uni[1] * length * thickness).abs() < 1e-12);

        // 2. Linear traction from t0 to t1:
        // Exact integrals: f0 = thickness * L * (t0/3 + t1/6), f1 = thickness * L * (t0/6 + t1/3).
        let t0 = [3.0, -9.0];
        let t1 = [15.0, 3.0];
        let f_lin = quad4_edge_traction_linear(p0, p1, t0, t1, thickness).unwrap();
        let exp_f0x = thickness * length * (t0[0] / 3.0 + t1[0] / 6.0);
        let exp_f0y = thickness * length * (t0[1] / 3.0 + t1[1] / 6.0);
        let exp_f1x = thickness * length * (t0[0] / 6.0 + t1[0] / 3.0);
        let exp_f1y = thickness * length * (t0[1] / 6.0 + t1[1] / 3.0);
        assert!((f_lin[0] - exp_f0x).abs() < 1e-12);
        assert!((f_lin[1] - exp_f0y).abs() < 1e-12);
        assert!((f_lin[2] - exp_f1x).abs() < 1e-12);
        assert!((f_lin[3] - exp_f1y).abs() < 1e-12);

        // Total force & moment equilibrium along edge.
        let total_fx = f_lin[0] + f_lin[2];
        let exact_total_fx = thickness * length * 0.5 * (t0[0] + t1[0]);
        assert!((total_fx - exact_total_fx).abs() < 1e-12);
    }

    fn build_test_case(mesh: kits::variational::MeshIR, section: SectionSpec) -> CaseIR {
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

            // Parallel and deterministic assembly must match tightly.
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

            // Construct a non-trivial displacement field u (combining affine + quadratic modes).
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
            assert_eq!(rec_det.f_int.len(), n_dofs);

            let ku_inf = ku.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            assert!(ku_inf > 0.0);
            let max_diff = rec_det
                .f_int
                .iter()
                .zip(ku.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff < 1e-12 * ku_inf,
                "f_int(u) != K*u for {:?}/{:?}: max_diff = {max_diff}, ||Ku||_inf = {ku_inf}",
                section,
                storage
            );

            // Parallel vs deterministic internal force & stress recovery must match.
            for (a, b) in rec_det.f_int.iter().zip(rec_par.f_int.iter()) {
                assert!((a - b).abs() < 1e-12 * ku_inf);
            }

            // Verify residual convention r = f_int(u) - f_ext.
            let res = rec_det.residual(&phys_det).unwrap();
            for i in 0..n_dofs {
                assert!((res[i] - (ku[i] - phys_det.f_ext[i])).abs() < 1e-12 * ku_inf);
            }

            // In PlaneStrain, verify every Gauss point preserves σ_zz = ν (σ_xx + σ_yy).
            if matches!(section, SectionSpec::Solid2DPlaneStrain) {
                for s in &rec_det.blocks[0].stresses {
                    let expected_szz = 0.3 * (s.0[0] + s.0[1]);
                    assert!((s.0[2] - expected_szz).abs() < 1e-11);
                }
            }

            // Verify FieldBuffer export shapes & location tag.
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

        // Affine displacement u* = A x + b covering normal strains and pure engineering shear.
        let a00 = 2.5e-3;
        let a01 = -1.2e-3;
        let a10 = 0.7e-3;
        let a11 = -1.8e-3;
        let bx = 0.05;
        let by = -0.03;
        let expected_exx = a00;
        let expected_eyy = a11;
        let expected_gxy = a01 + a10;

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

        // Every Gauss point across all 4 distorted elements must recover exact constant strain.
        assert_eq!(rec.blocks[0].strains.len(), 16);
        for eps in &rec.blocks[0].strains {
            assert!((eps.0[0] - expected_exx).abs() < 1e-14);
            assert!((eps.0[1] - expected_eyy).abs() < 1e-14);
            assert!((eps.0[3] - expected_gxy).abs() < 1e-14);
        }

        // Interior node 4 must have identically zero internal force (patch completeness).
        let f_inf = rec.f_int.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(f_inf > 0.0);
        let d4x = physical.dof_layout.node_dof(NodeId(4), DofKind::Tx).unwrap();
        let d4y = physical.dof_layout.node_dof(NodeId(4), DofKind::Ty).unwrap();
        assert!(rec.f_int[d4x].abs() < 1e-12 * f_inf);
        assert!(rec.f_int[d4y].abs() < 1e-12 * f_inf);

        // Global self-equilibrium of internal nodal forces (zero net force and moment).
        let mut sum_fx = 0.0;
        let mut sum_fy = 0.0;
        let mut sum_mz = 0.0;
        for nid in 0..case.mesh.num_nodes() {
            let [x, y, _] = case.mesh.coords[nid];
            let fx = rec.f_int[physical.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()];
            let fy = rec.f_int[physical.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()];
            sum_fx += fx;
            sum_fy += fy;
            sum_mz += x * fy - y * fx;
        }
        assert!(sum_fx.abs() < 1e-12 * f_inf);
        assert!(sum_fy.abs() < 1e-12 * f_inf);
        assert!(sum_mz.abs() < 1e-12 * f_inf);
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

        // Apply linear traction on right edge (face 1: local nodes [1, 2] => NodeId(1) -> NodeId(3), length = 3.0, thickness = 2.0).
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

        // L = 3.0, t = 2.0 => t*L = 6.0.
        // fx(n1) = 6 * (6/3 + 12/6) = 24.0; fx(n3) = 6 * (6/6 + 12/3) = 30.0.
        // fy(n1) = 6 * (0/3 + 3/6) = 3.0;   fy(n3) = 6 * (0/6 + 3/3) = 6.0.
        assert!((phys.f_ext[d1x] - 24.0).abs() < 1e-12);
        assert!((phys.f_ext[d3x] - 30.0).abs() < 1e-12);
        assert!((phys.f_ext[d1y] - 3.0).abs() < 1e-12);
        assert!((phys.f_ext[d3y] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn fem_plugin_descriptors_register_cleanly() {
        let mut registry = PluginRegistry::new();
        register_plugins(&mut registry).unwrap();

        let method = registry.get(FEM_METHOD_PLUGIN_ID).expect("method.fem registered");
        assert_eq!(method.slot, "numerical_method");
        assert!(method.deterministic);

        let asm = registry
            .get(FEM_ASSEMBLE_LINEAR_PLUGIN_ID)
            .expect("fem.assemble_linear registered");
        assert_eq!(asm.slot, "assembler");
        assert!(asm.read_slots.contains("case_ir"));
        assert!(asm.write_slots.contains("physical_system"));
    }
}
