//! Finite Element Method numerical plugin crate (`method.fem`, `fem.assemble_linear`).

pub mod aeroelastic;
pub mod arc_length;
pub mod assembly;
pub mod beam;
pub mod cms;
pub mod constraints;
pub mod contact;
pub mod corotational;
pub mod cyclic_symmetry;
pub mod discrete;
pub mod element_kernel;
pub mod explicit_dynamics;
pub mod geom_stiff;
pub mod hex20;
pub mod hex8;
pub mod inertia_relief;
pub mod mass;
pub mod mortar_contact;
pub mod nlgeom;
pub mod nonlinear_dynamics;
pub mod postprocess;
pub mod prestressed;
pub mod pyramid5;
pub mod quad4;
pub mod quad8;
pub mod shell;
pub mod smoothing;
pub mod tet10;
pub mod tet4;
pub mod thermal;
pub mod tie;
pub mod tri3;
pub mod tri6;
pub mod wedge15;
pub mod wedge6;

pub use aeroelastic::{
    build_infinite_plate_spline, solve_sol144_static_aeroelastic, solve_sol145_pk_flutter,
    theodorsen_c, typical_section_analytical_divergence, AeroStripWing, FlutterBranchPoint,
    Sol144Result, Sol145FlutterResult, C64,
};
pub use arc_length::{
    ArcLengthConfig, ArcLengthResult, ArcLengthSolver, ArcLengthStep,
    NonlinearEquilibriumEvaluator, TotalLagrangianEvaluator,
};

pub use assembly::{
    gauss_points_per_cell, BlockGaussRecovery, BlockMaterialState, ExtraNeumannLoads,
    FemAssembler, FemAssemblyConfig, FemMaterialState, InternalForceRecovery, LinearEdgeTraction,
    NonlinearAssemblyResult, SparseMatrixBuilder, SurfacePressure,
};
pub use beam::{
    beam_body_forces_global, beam_condense_pins, beam_effective_transform_matrix, beam_geometry,
    beam_global_stiffness, beam_local_stiffness, beam_neutral_axis_end_forces,
    beam_offset_transform_matrix, beam_pin_condensation_operator, beam_pload1_global,
    beam_recover, beam_recover_with_thermal, beam_thermal_loads_global, beam_transform_matrix,
    rod_body_forces_12, rod_body_forces_6, rod_geometry, rod_recover_12,
    rod_recover_12_with_thermal, rod_recover_6, rod_recover_6_with_thermal, rod_stiffness_12x12,
    rod_stiffness_6x6, rod_thermal_loads_12, rod_thermal_loads_6, BeamGeometry, BeamMaterial,
    BeamProperties, RodGeometry, RodProperties,
};
pub use inertia_relief::{
    build_geometric_rigid_body_modes, solve_inertia_relief, InertiaReliefConfig,
    InertiaReliefResult,
};
pub use cms::{
    build_craig_bampton, solve_full_sparse_eigenmodes, CmsConfig, CmsModalResult,
    CraigBamptonModel,
};
pub use mortar_contact::{
    assemble_mortar_contact_contributions, solve_mortar_contact, MortarAssemblyOutput,
    MortarContactConfig, MortarContactGeometry, MortarContactMethod, MortarContactResult,
    MortarContactState, MortarNodeOperator, MortarNodeState,
};
pub use postprocess::{
    build_complex_nodal_fields, build_nodal_vector_field, build_reduced_nodal_blocks,
    build_stress_and_strain_fields, compute_case_equilibrium,
    compute_constraint_block_residual_inf, expand_case_ties_if_present,
    material_used_by_continuum,
};
pub use prestressed::{
    activity_mask_from_case, compute_pretension_section_force, ElementActivityMask,
    PreTensionBuildOutput, PreTensionBuilder, DEFAULT_DEACTIVATED_ELEMENT_SCALE,
};
pub use explicit_dynamics::{
    estimate_critical_time_step, extract_lumped_mass_diag,
    solve_implicit_springback_from_checkpoint, ExplicitDynamicsConfig, ExplicitDynamicsResult,
    ExplicitDynamicsSolver, ExplicitDynamicsStep, ImplicitSpringbackConfig,
    ImplicitSpringbackResult, ImplicitSpringbackStep,
};
pub use nonlinear_dynamics::{
    FemDynamicEvaluator, GeneralizedAlphaParams, NonlinearDynamicCheckpoint,
    NonlinearDynamicEvaluator, NonlinearDynamicStep, NonlinearDynamicsConfig,
    NonlinearDynamicsResult, NonlinearDynamicsSolver,
};
pub use thermal::{
    apply_thermal_field_to_structural_case, assemble_element_heat_source, assemble_thermal_system,
    build_thermal_load_set_from_temperatures, solve_coupled_thermo_mechanical,
    solve_steady_thermal, solve_transient_thermal, CoupledThermoMechConfig,
    CoupledThermoMechResult, CoupledThermoMechStep, SteadyThermalResult, ThermalSystem,
    ThermalTimeIntegrator, TransientThermalConfig, TransientThermalResult,
};
pub use tie::{TieBuildOutput, TieConstraintBuilder, TiedSlaveProjection};
pub use geom_stiff::{
    assemble_geometric_stiffness_matrix, beam_global_geom_stiffness, beam_local_geom_stiffness,
    rod_geom_stiffness_12x12, rod_geom_stiffness_6x6,
};
pub use mass::{
    assemble_mass_matrix, beam_global_mass, beam_local_mass, conm2_mass_6x6, rod_mass_12x12,
    rod_mass_6x6,
};
pub use constraints::{
    assemble_constraint_matrices, assemble_constraint_matrices_with_pruned_count, expand_rbe3_rows,
    AssembledConstraints, MpcBuilder, Rbe2Spec, Rbe3IndependentDof, Rbe3Spec,
};
pub use element_kernel::{
    ElementEvalContext, ElementEvalOutput, ElementKernel, ElementRegistry, DOMAIN_ELEMENT_KERNEL,
};
pub use contact::{
    assemble_contact_contributions, ContactAssemblyOutput, ContactPairState, ContactPointState,
    ContactState,
};
pub use corotational::{
    basis_rows_to_rotation_matrix, eval_corotational_element, local_deformation_to_initial_global,
    rotate_global_stiffness_to_local, so3_exp, so3_log, CorotationalEvalResult,
    CorotationalFrameKind,
};
pub use cyclic_symmetry::{
    build_cyclic_sector_system, detect_cyclic_boundary_pairs, expand_cyclic_vector_to_sector,
    rodrigues_rotation, rotate_point_around_axis, CyclicReducedSystem, CyclicSymmetrySpec,
};
pub use nlgeom::{
    assemble_total_lagrangian, assemble_total_lagrangian_into,
    assemble_total_lagrangian_stateful_into, deformed_node_coords, validate_nlgeom_supported_case,
    TotalLagrangianResult,
};
pub use discrete::{
    bushing_active_dof_flags, bushing_kinematic_rows, point_mass_gravity_load,
    point_mass_rforce_load, rforce_acceleration_at, scalar_spring_vector,
    scatter_scalar_mass_gravity, spring_end_projection,
};
pub use pyramid5::{
    pyramid5_element_body_forces, pyramid5_element_internal_forces, pyramid5_element_stiffness,
    pyramid5_gauss_points, pyramid5_geometry_at, pyramid5_shape, pyramid5_strain_at,
    Pyramid5GeometryAtPoint, Pyramid5Shape, PYRAMID5_GAUSS_POINTS, PYRAMID5_GAUSS_WEIGHTS,
};
pub use wedge15::{
    wedge15_element_body_forces, wedge15_element_internal_forces, wedge15_element_stiffness,
    wedge15_gauss_points, wedge15_gauss_rule, wedge15_geometry_at, wedge15_shape,
    wedge15_strain_at, Wedge15GeometryAtPoint, Wedge15Shape,
};
pub use wedge6::{
    wedge6_element_body_forces, wedge6_element_internal_forces, wedge6_element_stiffness,
    wedge6_gauss_points, wedge6_geometry_at, wedge6_shape, wedge6_strain_at,
    Wedge6GeometryAtPoint, Wedge6Shape, WEDGE6_GAUSS_POINTS, WEDGE6_GAUSS_WEIGHTS,
};
pub use hex20::{
    hex20_element_body_forces, hex20_element_internal_forces, hex20_element_stiffness,
    hex20_gauss_points, hex20_gauss_rule, hex20_geometry_at, hex20_shape, hex20_strain_at,
    quad8_face_3d_pressure, quad8_face_3d_traction_bilinear, quad8_face_3d_traction_quadratic,
    quad8_face_3d_traction_uniform, Hex20GeometryAtPoint, Hex20Shape,
};
pub use hex8::{
    hex8_apply_bbar, hex8_bubble_ba, hex8_condensed_stiffness, hex8_condensed_thermal_loads,
    hex8_eas21_ba, hex8_element_body_forces, hex8_element_internal_forces, hex8_element_stiffness,
    hex8_enhanced_residual_and_kaa, hex8_enhanced_strain_at, hex8_gauss_points, hex8_geometry_at,
    hex8_recover_linear_internal_modes, hex8_shape, hex8_strain_at, quad4_face_3d_pressure,
    quad4_face_3d_traction_bilinear, quad4_face_3d_traction_uniform, solve_dense_linear_system,
    Hex8GeometryAtPoint, Hex8Shape, HEX8_BUBBLE_MODES, HEX8_EAS21_MODES, HEX8_GAUSS_POINTS,
    HEX8_GAUSS_WEIGHTS,
};
pub use quad4::{
    extract_in_plane_tangent_3x3, quad4_apply_bbar, quad4_edge_traction_linear,
    quad4_edge_traction_uniform, quad4_element_body_forces, quad4_element_internal_forces,
    quad4_element_stiffness, quad4_gauss_points, quad4_geometry_at, quad4_shape, quad4_strain_at,
    Quad4GeometryAtPoint, Quad4Shape, GAUSS_1D_2PT, QUAD4_GAUSS_POINTS, QUAD4_GAUSS_WEIGHTS,
};
pub use quad8::{
    quad8_edge_pressure, quad8_edge_traction_quadratic, quad8_edge_traction_uniform,
    quad8_element_body_forces, quad8_element_internal_forces, quad8_element_stiffness,
    quad8_gauss_points, quad8_geometry_at, quad8_shape, quad8_strain_at, Quad8GeometryAtPoint,
    Quad8Shape, GAUSS_1D_3PT_NODES, GAUSS_1D_3PT_POS, GAUSS_1D_3PT_WEIGHTS, QUAD8_GAUSS_POINTS,
    QUAD8_GAUSS_WEIGHTS,
};
pub use shell::{
    quad4_shell_body_forces, quad4_shell_geometry, quad4_shell_recover,
    quad4_shell_recover_with_thermal, quad4_shell_stiffness, quad4_shell_surface_traction,
    quad4_shell_thermal_loads, quad8_shell_body_forces, quad8_shell_geometry,
    quad8_shell_recover, quad8_shell_recover_with_thermal, quad8_shell_stiffness,
    quad8_shell_surface_traction, quad8_shell_thermal_loads, shell_element_theta_rad,
    tri3_shell_body_forces, tri3_shell_geometry, tri3_shell_recover,
    tri3_shell_recover_with_thermal, tri3_shell_stiffness, tri3_shell_surface_traction,
    tri3_shell_thermal_loads, tri6_shell_body_forces, tri6_shell_geometry, tri6_shell_recover,
    tri6_shell_recover_with_thermal, tri6_shell_stiffness, tri6_shell_surface_traction,
    tri6_shell_thermal_loads, Quad4ShellGeometry, Quad8ShellGeometry, ShellConstitutive,
    ShellElemThermal, ShellFrame, Tri3ShellGeometry, Tri6ShellGeometry,
};
pub use smoothing::{
    fem_smooth_average_descriptor, fem_smooth_spr_descriptor, smooth_nodal_stresses,
    SmoothedNodalStressGroup, SmoothedStressResult, SmoothingConfig, SmoothingMethod,
    FEM_SMOOTH_AVERAGE_PLUGIN_ID, FEM_SMOOTH_SPR_PLUGIN_ID,
};
pub use tet10::{
    tet10_element_body_forces, tet10_element_internal_forces, tet10_element_stiffness,
    tet10_gauss_points, tet10_geometry_at, tet10_shape, tet10_strain_at, tri6_face_pressure,
    tri6_face_traction_linear, tri6_face_traction_quadratic, tri6_face_traction_uniform,
    Tet10GeometryAtPoint, Tet10Shape, TET10_GAUSS_POINTS, TET10_GAUSS_WEIGHTS,
};
pub use tet4::{
    tet4_element_body_forces, tet4_element_internal_forces, tet4_element_stiffness,
    tet4_gauss_point, tet4_geometry_at, tet4_shape, tet4_strain_at, tri3_face_pressure,
    tri3_face_traction_linear, tri3_face_traction_uniform, Tet4GeometryAtPoint, Tet4Shape,
    TET4_GAUSS_POINT, TET4_GAUSS_WEIGHT,
};
pub use tri3::{
    tri3_element_body_forces, tri3_element_internal_forces, tri3_element_stiffness,
    tri3_gauss_point, tri3_geometry_at, tri3_shape, tri3_strain_at, Tri3GeometryAtPoint, Tri3Shape,
    TRI3_GAUSS_POINT, TRI3_GAUSS_WEIGHT,
};
pub use tri6::{
    tri6_edge_traction_quadratic, tri6_edge_traction_uniform, tri6_element_body_forces,
    tri6_element_internal_forces, tri6_element_stiffness, tri6_gauss_points, tri6_geometry_at,
    tri6_shape, tri6_strain_at, Tri6GeometryAtPoint, Tri6Shape, TRI6_GAUSS_6PT_POINTS,
    TRI6_GAUSS_6PT_WEIGHTS, TRI6_GAUSS_POINTS, TRI6_GAUSS_WEIGHTS,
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
        "Isoparametric Finite Element Method (Tri3/Quad4/Quad8/Tet4/Tet10/Hex8/Hex20, B-bar, RBE2/MPC)",
    );
    desc.provides = vec![
        "numerical_method".to_string(),
        "fem.line2".to_string(),
        "fem.tri3".to_string(),
        "fem.quad4".to_string(),
        "fem.quad8".to_string(),
        "fem.tet4".to_string(),
        "fem.tet10".to_string(),
        "fem.hex8".to_string(),
        "fem.hex20".to_string(),
        "fem.wedge6".to_string(),
        "fem.wedge15".to_string(),
        "fem.pyramid5".to_string(),
        "fem.bbar".to_string(),
        "fem.rbe2".to_string(),
        "fem.rbe3".to_string(),
        "fem.spring".to_string(),
        "fem.bushing".to_string(),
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
            },
            "use_bbar": {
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

/// Registers all FEM descriptors (`method.fem`, `fem.assemble_linear`, `fem.smooth_nodal_average`, `fem.smooth_nodal_spr`).
pub fn register_plugins(registry: &mut PluginRegistry) -> KernelResult<()> {
    registry.register(fem_method_descriptor())?;
    registry.register(fem_assemble_linear_descriptor())?;
    registry.register(fem_smooth_average_descriptor())?;
    registry.register(fem_smooth_spr_descriptor())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use kernel::data_plane::MatrixStorage;
    use kernel::pass::VersionChain;
    use continuum::{
        AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
        MaterialStateLayout, Stress,
    };
    use kits::diagnostics::DomainErrorCode;
    use fem_ir::builtin::{
        generate_distorted_quad4_patch_2x2, generate_hex8_grid, generate_quad4_grid,
    };
    use fem_ir::{
        AnalysisSequence, BodyForce, CaseIR, CellType, ConstraintId, ConstraintSet, ConstraintTerm,
        DofKind, ElemId, ElementBlock, ExternalIdMap, FrameId, IndependentLoadCase, LoadSet,
        LocalFrame, MaterialId, MaterialSpec, MeshIR, NodeId, PropertyId, PropertySpec,
        SectionSpec, SurfaceTraction,
    };
    use std::collections::BTreeMap;
    use std::sync::Arc;

    /// Local linear elastic constitutive helper implementing `continuum::ConstitutiveModel`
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
            varying_tractions: vec![],
            body_forces: vec![],
            line_loads: Vec::new(),
            mass_gravity_accelerations: Vec::new(),
            rotational_loads: Vec::new(),
        };

        CaseIR {
            name: "quad4_test".to_string(),
            mesh: std::sync::Arc::new(mesh),
            materials,
            properties,
            load_sets: BTreeMap::from([(1, load_set)]),
            constraint_sets: BTreeMap::from([(1, cset)]),
            analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                id: 1,
                name: "LC1".to_string(),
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
sol_type: fem_ir::SolutionType::Static101,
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
            let case = build_test_case(mesh.clone(), section.clone());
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
            mesh: std::sync::Arc::new(mesh),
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
                    varying_tractions: vec![],
                    body_forces: vec![BodyForce {
                        property_id: None,
                        force_per_vol: [0.0, 0.0, -9.81],
                    }],
                    line_loads: vec![],
                    mass_gravity_accelerations: vec![],
                    rotational_loads: vec![],
                },
            )]),
            constraint_sets: BTreeMap::new(),
            analysis: AnalysisSequence::IndependentCases(vec![IndependentLoadCase {
                id: 1,
                name: "LC1".to_string(),
                load_set_id: Some(1),
                constraint_set_id: None,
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
sol_type: fem_ir::SolutionType::Static101,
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
            mesh: std::sync::Arc::new(mesh),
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
sol_type: fem_ir::SolutionType::Static101,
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
            mesh: std::sync::Arc::new(mesh.clone()),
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
sol_type: fem_ir::SolutionType::Static101,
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

    // =========================================================================
    // M5/M6 Tri3, Quad8, Tet10, Hex20, B-bar, Per-Property Smoothing & Nonlinear Assembly tests
    // =========================================================================

    #[test]
    fn tri3_partition_of_unity_jacobian_and_three_rigid_body_zero_modes() {
        let ref_nodes = CellType::Tri3.reference_node_coords();
        for (a, c) in ref_nodes.iter().enumerate() {
            let s = tri3_shape(c[0], c[1]);
            for b in 0..3 {
                assert!((s.n[b] - if a == b { 1.0 } else { 0.0 }).abs() < 1e-15);
            }
        }

        let tri = [[0.2, 0.1], [2.4, 0.5], [0.7, 1.9]];
        let gp = tri3_gauss_point(&tri, Some(ElemId(0)), Some(301)).unwrap();
        let exact_area = 0.5
            * ((tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1])
                - (tri[2][0] - tri[0][0]) * (tri[1][1] - tri[0][1]));
        assert!((gp.area - exact_area).abs() < 1e-14);

        let mat = TestElastic { e: 210e3, nu: 0.3 };
        let d = mat.tangent(AnalysisMode::PlaneStress { thickness: 1.0 });
        let (ke, sym) = tri3_element_stiffness(&gp, &d, 1.0, true).unwrap();
        assert!(sym);

        let eigs = symmetric_eigenvalues(ke);
        let lmax = eigs[5];
        for k in 0..3 {
            assert!(eigs[k].abs() < 1e-12 * lmax);
        }
        for k in 3..6 {
            assert!(eigs[k] > 1e-6 * lmax);
        }

        // Inverted Tri3 rejected with external_elem_id
        let bad = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]];
        let err = tri3_gauss_point(&bad, Some(ElemId(1)), Some(302)).unwrap_err();
        assert_eq!(err.code.as_str(), DomainErrorCode::NegativeJacobian.as_str());
        assert_eq!(err.context.get("external_elem_id"), Some(&serde_json::json!(302)));
    }

    #[test]
    fn quad8_curved_quarter_annulus_jacobian_pressure_and_rigid_body_modes() {
        // Kronecker delta & partition of unity at VTK canonical nodes.
        let ref_nodes = CellType::Quad8.reference_node_coords();
        for (a, c) in ref_nodes.iter().enumerate() {
            let s = quad8_shape(c[0], c[1]);
            for b in 0..8 {
                assert!((s.n[b] - if a == b { 1.0 } else { 0.0 }).abs() < 1e-15);
            }
        }
        let s_int = quad8_shape(0.35, -0.42);
        assert!((s_int.n.iter().sum::<f64>() - 1.0).abs() < 1e-15);
        assert!(s_int.dn_dxi.iter().sum::<f64>().abs() < 1e-15);
        assert!(s_int.dn_deta.iter().sum::<f64>().abs() < 1e-15);

        // Curved isoparametric quarter-annulus: inner radius r1 = 1, outer radius r2 = 2, θ ∈ [0, π/2].
        let r1 = 1.0_f64;
        let r2 = 2.0_f64;
        let rm = 0.5 * (r1 + r2);
        let c45 = std::f64::consts::FRAC_1_SQRT_2;
        let curved_q8: [[f64; 2]; 8] = [
            [r1, 0.0],          // 0: (r1, 0)
            [r2, 0.0],          // 1: (r2, 0)
            [0.0, r2],          // 2: (r2, π/2)
            [0.0, r1],          // 3: (r1, π/2)
            [rm, 0.0],          // 4: mid 0-1
            [r2 * c45, r2 * c45], // 5: mid 1-2 (outer arc)
            [0.0, rm],          // 6: mid 2-3
            [r1 * c45, r1 * c45], // 7: mid 3-0 (inner arc)
        ];

        let gps = quad8_gauss_points(&curved_q8, Some(ElemId(0)), Some(801)).unwrap();
        let area: f64 = gps
            .iter()
            .zip(QUAD8_GAUSS_WEIGHTS.iter())
            .map(|(g, w)| g.det_j * w)
            .sum();
        let exact_annulus_area = 0.25 * std::f64::consts::PI * (r2 * r2 - r1 * r1);
        // Exact area enclosed by the quadratic isoparametric 3-node parabolic arc on 90° sector:
        // A_parabola(R) = R^2 * (1/2 + 2/3 * (sqrt(2) - 1)).
        let exact_quad8_area =
            (r2 * r2 - r1 * r1) * (0.5 + (2.0 / 3.0) * (2.0_f64.sqrt() - 1.0));
        assert!((area - exact_quad8_area).abs() < 1e-13);
        assert!((area - exact_annulus_area).abs() / exact_annulus_area < 0.015);

        // Curved outer-arc pressure (face 1: [1, 2, 5]):
        // Exact resultant force of uniform inward pressure p on ANY curve from (r2, 0) to (0, r2)
        // is ALWAYS F = (-p * (y1 - y0), p * (x1 - x0)) = (-p * r2, -p * r2) by path independence!
        let p = 10.0;
        let outer_edge = [curved_q8[1], curved_q8[2], curved_q8[5]];
        let f_edge = quad8_edge_pressure(&outer_edge, p, 1.0).unwrap();
        let sum_fx = f_edge[0] + f_edge[2] + f_edge[4];
        let sum_fy = f_edge[1] + f_edge[3] + f_edge[5];
        assert!((sum_fx - (-p * r2)).abs() < 1e-12);
        assert!((sum_fy - (-p * r2)).abs() < 1e-12);

        // Stiffness symmetry & 3 rigid-body zero modes + 13 positive eigenvalues.
        let mat = TestElastic { e: 210e3, nu: 0.3 };
        let d = mat.tangent(AnalysisMode::PlaneStress { thickness: 1.0 });
        let (ke, sym) = quad8_element_stiffness(&gps, &[d; 9], 1.0, true).unwrap();
        assert!(sym);
        let eigs = symmetric_eigenvalues(ke);
        let lmax = eigs[15];
        for k in 0..3 {
            assert!(eigs[k].abs() < 1e-12 * lmax, "Quad8 zero mode {k} = {}", eigs[k]);
        }
        for k in 3..16 {
            assert!(eigs[k] > 1e-6 * lmax, "Quad8 positive mode {k} = {}", eigs[k]);
        }
    }

    #[test]
    fn tet10_and_hex20_partition_of_unity_rigid_body_modes_and_face_loads() {
        // 1. Tet10 canonical nodes, volume, 6 zero RBMs, and Tri6 face pressure.
        let t_ref = CellType::Tet10.reference_node_coords();
        for (a, c) in t_ref.iter().enumerate() {
            let s = tet10_shape(c[0], c[1], c[2]);
            for b in 0..10 {
                assert!((s.n[b] - if a == b { 1.0 } else { 0.0 }).abs() < 1e-15);
            }
        }
        let tet10_coords: [[f64; 3]; 10] = std::array::from_fn(|i| {
            [t_ref[i][0] * 2.0, t_ref[i][1] * 3.0, t_ref[i][2] * 4.0]
        });
        let t_gps = tet10_gauss_points(&tet10_coords, Some(ElemId(0)), Some(1001)).unwrap();
        let t_vol: f64 = t_gps
            .iter()
            .zip(TET10_GAUSS_WEIGHTS.iter())
            .map(|(g, w)| g.det_j * w)
            .sum();
        assert!((t_vol - 4.0).abs() < 1e-13); // (2*3*4)/6 = 4.0

        let mat = TestElastic { e: 210e3, nu: 0.3 };
        let d3d = mat.tangent(AnalysisMode::Solid3D);
        let (k_t10, sym_t) = tet10_element_stiffness(&t_gps, &[d3d; 4], true).unwrap();
        assert!(sym_t);
        let eigs_t = symmetric_eigenvalues(k_t10);
        for k in 0..6 {
            assert!(eigs_t[k].abs() < 1e-12 * eigs_t[29]);
        }
        for k in 6..30 {
            assert!(eigs_t[k] > 1e-6 * eigs_t[29]);
        }

        // Tri6 face 0 ([0, 2, 1, 6, 5, 4], z=0, outward normal -z, area = 0.5 * 2 * 3 = 3)
        let f0_idx = CellType::Tet10.canonical_faces()[0];
        let f0_coords: [[f64; 3]; 6] = std::array::from_fn(|i| tet10_coords[f0_idx[i]]);
        let f_tri6_p = tri6_face_pressure(&f0_coords, 10.0).unwrap();
        let tot_fz: f64 = (0..6).map(|a| f_tri6_p[3 * a + 2]).sum();
        assert!((tot_fz - 30.0).abs() < 1e-12); // inward pressure along +z

        // 2. Hex20 canonical nodes, volume, 6 zero RBMs, and Quad8 3D face pressure.
        let h_ref = CellType::Hex20.reference_node_coords();
        for (a, c) in h_ref.iter().enumerate() {
            let s = hex20_shape(c[0], c[1], c[2]);
            for b in 0..20 {
                assert!((s.n[b] - if a == b { 1.0 } else { 0.0 }).abs() < 1e-15);
            }
        }
        let hex20_coords: [[f64; 3]; 20] = std::array::from_fn(|i| {
            [
                (h_ref[i][0] + 1.0) * 1.0,
                (h_ref[i][1] + 1.0) * 1.5,
                (h_ref[i][2] + 1.0) * 2.0,
            ]
        }); // Box [0,2] x [0,3] x [0,4], vol = 24
        let h_gps = hex20_gauss_points(&hex20_coords, Some(ElemId(1)), Some(2001)).unwrap();
        let (_, h_wts) = hex20_gauss_rule();
        let h_vol: f64 = h_gps.iter().zip(h_wts.iter()).map(|(g, w)| g.det_j * w).sum();
        assert!((h_vol - 24.0).abs() < 1e-12);

        let (k_h20, sym_h) = hex20_element_stiffness(&h_gps, &[d3d; 27], true).unwrap();
        assert!(sym_h);
        // Verify all 6 rigid-body modes annihilate K_h20 (||K u|| < 1e-12 ||K||)
        let mut frob = 0.0;
        for row in &k_h20 {
            for &v in row {
                frob += v * v;
            }
        }
        let k_norm = frob.sqrt();
        for mode in rigid_body_modes_3d::<20, 60>(&hex20_coords) {
            let mut ku = [0.0; 60];
            for i in 0..60 {
                for j in 0..60 {
                    ku[i] += k_h20[i][j] * mode[j];
                }
            }
            let res = ku.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(res < 1e-12 * k_norm, "Hex20 RBM residual = {res}");
        }

        // Top face (face 1, z = 4, area = 6, outward +z): inward pressure p = 5 => total Fz = -30.
        let hf1 = CellType::Hex20.canonical_faces()[1];
        let hf1_coords: [[f64; 3]; 8] = std::array::from_fn(|i| hex20_coords[hf1[i]]);
        let f_q8_p = quad8_face_3d_pressure(&hf1_coords, 5.0).unwrap();
        let tot_hfz: f64 = (0..8).map(|a| f_q8_p[3 * a + 2]).sum();
        assert!((tot_hfz + 30.0).abs() < 1e-12);
    }

    #[test]
    fn bbar_eliminates_volumetric_locking_at_nu_0_4999_for_quad4_and_hex8() {
        // Near-incompressible PlaneStrain material (nu = 0.4999 => K/G ≈ 5000).
        let e_mod = 1000.0;
        let nu = 0.4999;
        let mat = TestElastic { e: e_mod, nu };
        let d_pe = mat.tangent(AnalysisMode::PlaneStrain);

        // 1. Quad4 pure-bending displacement mode u_x = x*y, u_y = 0 on [-1,1]^2:
        // True volumetric strain ε_v = ∂u_x/∂x = y has ZERO element average,
        // so standard Quad4 produces huge parasitic volumetric energy ~ O(K), while B-bar
        // projects ε_v -> 0 and eliminates locking completely!
        let sq = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
        let u_bend_2d = [1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0]; // u_x = x*y at corners

        let gp_std = quad4_gauss_points(&sq, None, None).unwrap();
        let mut gp_bbar = gp_std;
        quad4_apply_bbar(&mut gp_bbar);

        let k_std = quad4_element_stiffness(&gp_std, &[d_pe; 4], 1.0, true).unwrap();
        let k_bbar = quad4_element_stiffness(&gp_bbar, &[d_pe; 4], 1.0, true).unwrap();

        let quad_form_8 = |k: &[[f64; 8]; 8], u: &[f64; 8]| -> f64 {
            let mut s = 0.0;
            for i in 0..8 {
                for j in 0..8 {
                    s += u[i] * k[i][j] * u[j];
                }
            }
            s
        };
        let energy_std = quad_form_8(&k_std, &u_bend_2d);
        let energy_bbar = quad_form_8(&k_bbar, &u_bend_2d);
        // Standard Quad4 locks (> 1000x stiffer than B-bar), while B-bar remains O(G)!
        assert!(
            energy_std > 500.0 * energy_bbar,
            "Expected severe locking in std Quad4 vs B-bar: std={energy_std}, bbar={energy_bbar}"
        );
        // B-bar must still preserve all 3 rigid-body zero modes!
        let eigs_2d = symmetric_eigenvalues(k_bbar);
        for k in 0..3 {
            assert!(eigs_2d[k].abs() < 1e-11 * eigs_2d[7]);
        }

        // 2. Hex8 pure-bending mode u_x = x*y, u_y = 0, u_z = 0 on [-1,1]^3 at nu = 0.4999.
        let d_3d = mat.tangent(AnalysisMode::Solid3D);
        let cube: [[f64; 3]; 8] = std::array::from_fn(|i| CellType::Hex8.reference_node_coords()[i]);
        let mut u_bend_3d = [0.0; 24];
        for a in 0..8 {
            u_bend_3d[3 * a] = cube[a][0] * cube[a][1];
        }
        let h_std = hex8_gauss_points(&cube, None, None).unwrap();
        let mut h_bbar = h_std;
        hex8_apply_bbar(&mut h_bbar);

        let (kh_std, _) = hex8_element_stiffness(&h_std, &[d_3d; 8], true).unwrap();
        let (kh_bbar, _) = hex8_element_stiffness(&h_bbar, &[d_3d; 8], true).unwrap();
        let quad_form_24 = |k: &[[f64; 24]; 24], u: &[f64; 24]| -> f64 {
            let mut s = 0.0;
            for i in 0..24 {
                for j in 0..24 {
                    s += u[i] * k[i][j] * u[j];
                }
            }
            s
        };
        let he_std = quad_form_24(&kh_std, &u_bend_3d);
        let he_bbar = quad_form_24(&kh_bbar, &u_bend_3d);
        assert!(
            he_std > 500.0 * he_bbar,
            "Expected severe locking in std Hex8 vs B-bar: std={he_std}, bbar={he_bbar}"
        );
        let eigs_3d = symmetric_eigenvalues(kh_bbar);
        for k in 0..6 {
            assert!(eigs_3d[k].abs() < 1e-11 * eigs_3d[23]);
        }

        // 3. Verify FemAssembler with_bbar(true) gives exact f_int(u) == K_bbar * u!
        let mesh = generate_hex8_grid(1.0, 1.0, 1.0, 1, 1, 1, PropertyId(1)).unwrap();
        let case = CaseIR {
            name: "bbar_hex8".to_string(),
            mesh: std::sync::Arc::new(mesh),
            materials: BTreeMap::from([(
                MaterialId(1),
                MaterialSpec {
                    id: MaterialId(1),
                    name: "rubber".to_string(),
                    model_plugin_id: "mat.elastic".to_string(),
                    params: BTreeMap::from([("E".to_string(), e_mod), ("nu".to_string(), nu)]),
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
            constraint_sets: BTreeMap::new(),
            analysis: AnalysisSequence::IndependentCases(vec![]),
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
sol_type: fem_ir::SolutionType::Static101,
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
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_bbar(true)
        .with_material(MaterialId(1), Arc::new(TestElastic { e: e_mod, nu }));
        let phys = asm
            .assemble_physical_system(&case, None, None, VersionChain::new())
            .unwrap();
        let mut ku = vec![0.0; 24];
        phys.stiffness.spmv(&u_bend_3d, &mut ku).unwrap();
        let rec = asm.compute_internal_forces(&case, &phys, &u_bend_3d).unwrap();
        let ku_inf = ku.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let diff = rec
            .f_int
            .iter()
            .zip(ku.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(diff < 1e-11 * ku_inf);
    }

    #[test]
    fn per_property_smoothing_preserves_material_interface_jump_and_spr_recovers_linear_field() {
        // Two-material strip on [0, 2] x [0, 1] with two Quad4 elements:
        // Left element (PropertyId 1, Mat 1: E1=1000, nu=0) and Right element (PropertyId 2, Mat 2: E2=100, nu=0)
        // sharing interface nodes 1 (1, 0) and 4 (1, 1).
        let mut mesh = generate_quad4_grid(2.0, 1.0, 2, 1, PropertyId(1)).unwrap();
        // Split the single block into two blocks with distinct PropertyId(1) and PropertyId(2).
        let e0_nodes = mesh.blocks[0].nodes_of(0).to_vec();
        let e1_nodes = mesh.blocks[0].nodes_of(1).to_vec();
        let mut b1 = ElementBlock::new(CellType::Quad4, PropertyId(1));
        b1.push_element(ElemId(0), &e0_nodes).unwrap();
        let mut b2 = ElementBlock::new(CellType::Quad4, PropertyId(2));
        b2.push_element(ElemId(1), &e1_nodes).unwrap();
        mesh.blocks = vec![b1, b2];

        let case = CaseIR {
            name: "bimaterial_strip".to_string(),
            mesh: std::sync::Arc::new(mesh),
            materials: BTreeMap::from([
                (
                    MaterialId(1),
                    MaterialSpec {
                        id: MaterialId(1),
                        name: "stiff".to_string(),
                        model_plugin_id: "mat.elastic".to_string(),
                        params: BTreeMap::from([("E".to_string(), 1000.0), ("nu".to_string(), 0.0)]),
                        aliases: vec![],
                    },
                ),
                (
                    MaterialId(2),
                    MaterialSpec {
                        id: MaterialId(2),
                        name: "soft".to_string(),
                        model_plugin_id: "mat.elastic".to_string(),
                        params: BTreeMap::from([("E".to_string(), 100.0), ("nu".to_string(), 0.0)]),
                        aliases: vec![],
                    },
                ),
            ]),
            properties: BTreeMap::from([
                (
                    PropertyId(1),
                    PropertySpec {
                        id: PropertyId(1),
                        name: "left_mat".to_string(),
                        material_id: MaterialId(1),
                        section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                        aliases: vec![],
                    },
                ),
                (
                    PropertyId(2),
                    PropertySpec {
                        id: PropertyId(2),
                        name: "right_mat".to_string(),
                        material_id: MaterialId(2),
                        section: SectionSpec::Solid2DPlaneStress { thickness: 1.0 },
                        aliases: vec![],
                    },
                ),
            ]),
            load_sets: BTreeMap::new(),
            constraint_sets: BTreeMap::new(),
            analysis: AnalysisSequence::IndependentCases(vec![]),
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
sol_type: fem_ir::SolutionType::Static101,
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

        let asm = FemAssembler::new(FemAssemblyConfig::default())
            .with_material(MaterialId(1), Arc::new(TestElastic { e: 1000.0, nu: 0.0 }))
            .with_material(MaterialId(2), Arc::new(TestElastic { e: 100.0, nu: 0.0 }));
        let phys = asm
            .assemble_physical_system(&case, None, None, VersionChain::new())
            .unwrap();

        // Uniform strain ε_xx = 1e-3 => exact σ_xx = 1.0 in Property 1, σ_xx = 0.1 in Property 2!
        let mut u = vec![0.0; phys.dof_layout.num_dofs()];
        for nid in 0..case.mesh.num_nodes() {
            let x = case.mesh.coords[nid][0];
            u[phys.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()] = 1e-3 * x;
        }
        let rec = asm.compute_internal_forces(&case, &phys, &u).unwrap();

        // Default per_property_group = true MUST preserve the exact 10x stress jump at shared interface node 1!
        for method in [
            SmoothingMethod::NodalAverage,
            SmoothingMethod::SuperconvergentPatchRecovery,
        ] {
            let cfg = SmoothingConfig {
                method,
                per_property_group: true,
            };
            let smoothed = smooth_nodal_stresses(&case, &rec, &cfg).unwrap();
            assert_eq!(smoothed.groups.len(), 2);
            let g1 = smoothed.group_for_property(PropertyId(1)).unwrap();
            let g2 = smoothed.group_for_property(PropertyId(2)).unwrap();
            let s1_iface = g1.stress_at(NodeId(1)).unwrap();
            let s2_iface = g2.stress_at(NodeId(1)).unwrap();
            assert!((s1_iface.0[0] - 1.0).abs() < 1e-12);
            assert!((s2_iface.0[0] - 0.1).abs() < 1e-12);

            // Verify exported FieldBuffer is LocationKind::Node (separate from GaussPoint).
            let buf = g1.to_field_buffer("stress_nodal_p1", None).unwrap();
            assert_eq!(buf.meta().location.as_str(), "Node");
        }

        // Explicit opt-out per_property_group = false merges across the interface (average = 0.55).
        let merged = smooth_nodal_stresses(
            &case,
            &rec,
            &SmoothingConfig {
                method: SmoothingMethod::NodalAverage,
                per_property_group: false,
            },
        )
        .unwrap();
        let s_merged = merged.global_group().unwrap().stress_at(NodeId(1)).unwrap();
        assert!((s_merged.0[0] - 0.55).abs() < 1e-12);

        // Verify SPR recovers an exact linear stress field on a 2x2 Quad4 mesh to < 1e-11!
        let mesh2 = generate_quad4_grid(2.0, 2.0, 2, 2, PropertyId(1)).unwrap();
        let case2 = build_test_case(mesh2, SectionSpec::Solid2DPlaneStress { thickness: 1.0 });
        let asm2 = FemAssembler::new(FemAssemblyConfig::default())
            .with_material(MaterialId(1), Arc::new(TestElastic { e: 1000.0, nu: 0.0 }));
        let phys2 = asm2
            .assemble_physical_system(&case2, None, None, VersionChain::new())
            .unwrap();
        // Bilinear displacement u_x = x * y, u_y = -0.5 * x * y lies exactly in the Quad4 FE space,
        // giving exact linear strains ε_xx = y, ε_yy = -0.5 * x, γ_xy = x - 0.5 * y
        // and exact linear stresses σ_xx = 1000 * y, σ_yy = -500 * x, τ_xy = 500 * (x - 0.5 * y).
        let mut u2 = vec![0.0; phys2.dof_layout.num_dofs()];
        for nid in 0..case2.mesh.num_nodes() {
            let [x, y, _] = case2.mesh.coords[nid];
            u2[phys2.dof_layout.node_dof(NodeId(nid), DofKind::Tx).unwrap()] = x * y;
            u2[phys2.dof_layout.node_dof(NodeId(nid), DofKind::Ty).unwrap()] = -0.5 * x * y;
        }
        let rec2 = asm2.compute_internal_forces(&case2, &phys2, &u2).unwrap();
        let spr2 = smooth_nodal_stresses(&case2, &rec2, &SmoothingConfig::default()).unwrap();
        let g = spr2.group_for_property(PropertyId(1)).unwrap();
        for nid in 0..case2.mesh.num_nodes() {
            let [x, y, _] = case2.mesh.coords[nid];
            let s = g.stress_at(NodeId(nid)).unwrap();
            let exact_sxx = 1000.0 * y;
            let exact_syy = -500.0 * x;
            let exact_sxy = 500.0 * (x - 0.5 * y);
            assert!(
                (s.0[0] - exact_sxx).abs() < 1e-10,
                "SPR linear σ_xx mismatch at ({x},{y}): got {}, expected {exact_sxx}",
                s.0[0]
            );
            assert!(
                (s.0[1] - exact_syy).abs() < 1e-10,
                "SPR linear σ_yy mismatch at ({x},{y}): got {}, expected {exact_syy}",
                s.0[1]
            );
            assert!(
                (s.0[3] - exact_sxy).abs() < 1e-10,
                "SPR linear τ_xy mismatch at ({x},{y}): got {}, expected {exact_sxy}",
                s.0[3]
            );
        }
    }

    /// Local stateful nonlinear & unsymmetric test model verifying M5 incremental tangent assembly.
    struct TestNonlinearUnsymModel {
        e: f64,
        alpha: f64, // nonlinear cubic stiffness term
        beta: f64,  // unsymmetric coupling term σ_xx += beta * ε_yy (while σ_yy has no ε_xx)
    }

    impl ConstitutiveModel for TestNonlinearUnsymModel {
        fn id(&self) -> &str {
            "test.nonlinear_unsym"
        }

        fn state_layout(&self) -> MaterialStateLayout {
            MaterialStateLayout {
                var_names: vec!["eq_strain_hist".to_string()],
            }
        }

        fn evaluate_batch(
            &self,
            input: &ConstitutiveBatchInput<'_>,
            output: &mut ConstitutiveBatchOutput<'_>,
        ) -> KernelResult<()> {
            let n = input.strains.len();
            for i in 0..n {
                let hist = input.committed_state.map(|s| s[i]).unwrap_or(0.0);
                let exx = input.strains[i].0[0];
                let eyy = input.strains[i].0[1];
                let gxy = input.strains[i].0[3];
                let eff_e = self.e * (1.0 + 0.1 * hist);

                let sxx = eff_e * (exx + self.alpha * exx * exx * exx) + self.beta * eyy;
                let syy = eff_e * (eyy + self.alpha * eyy * eyy * eyy);
                let sxy = 0.5 * eff_e * gxy;
                output.stresses[i] = Stress::from_components(sxx, syy, 0.0, sxy, 0.0, 0.0);

                if let Some(t) = output.tangents.as_deref_mut() {
                    let mut d = [0.0; 36];
                    d[0] = eff_e * (1.0 + 3.0 * self.alpha * exx * exx);
                    d[1] = self.beta; // unsymmetric! d[6] == 0.0
                    d[7] = eff_e * (1.0 + 3.0 * self.alpha * eyy * eyy);
                    d[21] = 0.5 * eff_e;
                    t[i] = d;
                }
                if let Some(ts) = output.trial_state.as_deref_mut() {
                    ts[i] = hist + (exx * exx + eyy * eyy + gxy * gxy).sqrt();
                }
            }
            Ok(())
        }
    }

    #[test]
    fn nonlinear_tangent_assembly_matches_fd_preserves_committed_state_and_detects_asymmetry() {
        let mesh = generate_distorted_quad4_patch_2x2(1.0, [0.1, -0.05], PropertyId(1)).unwrap();
        let case = build_test_case(mesh, SectionSpec::Solid2DPlaneStress { thickness: 1.0 });
        let model = Arc::new(TestNonlinearUnsymModel {
            e: 1000.0,
            alpha: 50.0,
            beta: 120.0,
        });

        let asm_gen = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::General,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(MaterialId(1), Arc::clone(&model) as Arc<dyn ConstitutiveModel>);

        let phys = asm_gen
            .assemble_physical_system(&case, None, Some(1), VersionChain::new())
            .unwrap();
        let committed = asm_gen.initial_material_state(&case).unwrap();
        let committed_snapshot = committed.clone();

        let n_dofs = phys.dof_layout.num_dofs();
        let u_trial: Vec<f64> = (0..n_dofs).map(|i| 0.02 * ((i as f64 + 1.0) * 0.13).sin()).collect();

        let nl = asm_gen
            .assemble_tangent_and_internal_forces(&case, &phys, &u_trial, &committed)
            .unwrap();

        // 1. Committed state must NEVER be mutated; trial state must advance.
        assert_eq!(committed, committed_snapshot);
        assert!(nl.trial_state.blocks[0].data.iter().all(|&v| v > 0.0));
        // 2. Unsymmetric tangent must be propagated as Symmetry::Unsymmetric.
        assert_eq!(nl.symmetry, kernel::plugin::Symmetry::Unsymmetric);

        // 3. Central FD check of global tangent K_t == ∂f_int / ∂u to < 1e-7!
        let mut kt_dense = vec![vec![0.0; n_dofs]; n_dofs];
        for col in 0..n_dofs {
            let mut e_col = vec![0.0; n_dofs];
            e_col[col] = 1.0;
            let mut kt_col = vec![0.0; n_dofs];
            nl.tangent.spmv(&e_col, &mut kt_col).unwrap();
            for row in 0..n_dofs {
                kt_dense[row][col] = kt_col[row];
            }
        }

        let h = 1e-6;
        let mut diff_sq = 0.0;
        let mut fd_sq = 0.0;
        for col in 0..n_dofs {
            let mut up = u_trial.clone();
            let mut um = u_trial.clone();
            up[col] += h;
            um[col] -= h;
            let fp = asm_gen
                .assemble_tangent_and_internal_forces(&case, &phys, &up, &committed)
                .unwrap()
                .f_int;
            let fm = asm_gen
                .assemble_tangent_and_internal_forces(&case, &phys, &um, &committed)
                .unwrap()
                .f_int;
            for row in 0..n_dofs {
                let fd_val = (fp[row] - fm[row]) / (2.0 * h);
                diff_sq += (kt_dense[row][col] - fd_val).powi(2);
                fd_sq += fd_val * fd_val;
            }
        }
        let rel_err = diff_sq.sqrt() / fd_sq.sqrt().max(1.0);
        assert!(rel_err < 1e-7, "Global nonlinear tangent FD error = {rel_err}");

        // 4. Attempting to assemble an unsymmetric tangent into SymmetricLower must fail closed!
        let asm_sym = FemAssembler::new(FemAssemblyConfig {
            storage: MatrixStorage::SymmetricLower,
            deterministic: true,
            subcase_id: 1,
        })
        .with_material(MaterialId(1), model);
        assert_eq!(
            asm_sym
                .assemble_tangent_and_internal_forces(&case, &phys, &u_trial, &committed)
                .unwrap_err()
                .code
                .as_str(),
            DomainErrorCode::InvalidMaterialParams.as_str()
        );
    }

    #[test]
    fn fem_plugin_descriptors_register_cleanly() {
        let mut registry = PluginRegistry::new();
        register_plugins(&mut registry).unwrap();

        let method = registry.get(FEM_METHOD_PLUGIN_ID).expect("method.fem registered");
        assert_eq!(method.slot, "numerical_method");
        assert!(method.deterministic);
        for cap in [
            "fem.tri3",
            "fem.quad4",
            "fem.quad8",
            "fem.tet4",
            "fem.tet10",
            "fem.hex8",
            "fem.hex20",
            "fem.bbar",
            "fem.rbe2",
            "fem.mpc",
        ] {
            assert!(method.provides.contains(&cap.to_string()), "missing {cap}");
        }

        let asm = registry
            .get(FEM_ASSEMBLE_LINEAR_PLUGIN_ID)
            .expect("fem.assemble_linear registered");
        assert_eq!(asm.slot, "assembler");
        assert!(asm.read_slots.contains("case_ir"));
        assert!(asm.write_slots.contains("physical_system"));

        assert!(registry.get(FEM_SMOOTH_AVERAGE_PLUGIN_ID).is_some());
        assert!(registry.get(FEM_SMOOTH_SPR_PLUGIN_ID).is_some());
    }

    #[test]
    fn assemble_constraint_matrices_prunes_zero_inactive_spcs_and_rejects_nonzero() {
        let mut lb = fem_ir::DofLayoutBuilder::new();
        lb.activate_node_dofs(NodeId(0), &[DofKind::Tx, DofKind::Ty, DofKind::Tz]);
        let layout = lb.build_serial();

        let mut cset = ConstraintSet::new(1, "solid_spc");
        cset.add_spc(ConstraintId(1), NodeId(0), DofKind::Tx, 0.0);
        cset.add_spc(ConstraintId(2), NodeId(0), DofKind::Rx, 0.0);
        cset.add_spc(ConstraintId(3), NodeId(0), DofKind::Ry, 0.0);
        cset.add_spc(ConstraintId(4), NodeId(0), DofKind::Rz, 0.0);

        let ((sup, mpc), pruned) =
            assemble_constraint_matrices_with_pruned_count(&cset, &layout).unwrap();
        assert_eq!(pruned, 3);
        assert!(mpc.is_none());
        let (c_s, g_s) = sup.unwrap();
        assert_eq!(c_s.nrows(), 1);
        assert_eq!(g_s, vec![0.0]);

        // Non-zero enforced displacement on inactive Rx must still fail with InvalidTopology!
        cset.add_spc(ConstraintId(5), NodeId(0), DofKind::Rx, 1e-3);
        let err = assemble_constraint_matrices_with_pruned_count(&cset, &layout).unwrap_err();
        assert_eq!(err.code.as_str(), DomainErrorCode::InvalidTopology.as_str());
    }

    #[test]
    fn hex8_bubble_and_eas21_condensed_stiffness_recovery_and_rbm_nullspace() {
        use fem_ir::Solid3DFormulation;

        let coords: [[f64; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [1.1, 0.08, -0.04],
            [1.15, 1.05, 0.06],
            [-0.05, 0.96, 0.03],
            [0.07, -0.05, 1.9],
            [1.03, 0.04, 2.08],
            [1.12, 1.1, 1.97],
            [-0.08, 1.01, 2.04],
        ];
        let mat = TestElastic { e: 3.0e7, nu: 0.3 };
        let d_3d = mat.tangent(AnalysisMode::Solid3D);
        let tangents = [d_3d; 8];
        let gauss = hex8_gauss_points(&coords, Some(ElemId(0)), Some(1)).unwrap();

        // Arbitrary non-linear nodal displacement vector u_e
        let mut u_e = [0.0; 24];
        for (i, v) in u_e.iter_mut().enumerate() {
            *v = 1e-4 * ((i as f64 + 1.0) * 0.73).sin();
        }

        // Rigid-body translation + infinitesimal rotation vector
        let mut u_rbm = [0.0; 24];
        for a in 0..8 {
            let [x, y, z] = coords[a];
            u_rbm[3 * a] = 0.01 - 0.02 * y + 0.03 * z;
            u_rbm[3 * a + 1] = -0.02 + 0.02 * x - 0.015 * z;
            u_rbm[3 * a + 2] = 0.03 - 0.03 * x + 0.015 * y;
        }

        // 1. Wilson-Taylor QM6-3D (9 bubble modes)
        let ba9 = hex8_bubble_ba(&coords, &gauss, Some(ElemId(0)), Some(1)).unwrap();
        let (k9, sym9) = hex8_condensed_stiffness(&gauss, &ba9, &tangents, true).unwrap();
        assert!(sym9);
        let a9 = hex8_recover_linear_internal_modes(&gauss, &ba9, &tangents, &u_e).unwrap();
        let mut s9 = [Stress::ZERO; 8];
        for gp in 0..8 {
            let eps = hex8_enhanced_strain_at(&gauss[gp].b, &ba9[gp], &u_e, &a9);
            let mut sig = [0.0; 6];
            for r in 0..6 {
                for c in 0..6 {
                    sig[r] += d_3d[6 * r + c] * eps.0[c];
                }
            }
            s9[gp] = Stress(sig);
        }
        let fi9 = hex8_element_internal_forces(&gauss, &s9);
        let mut ku9 = [0.0; 24];
        let mut krbm9 = [0.0; 24];
        for i in 0..24 {
            for j in 0..24 {
                ku9[i] += k9[i][j] * u_e[j];
                krbm9[i] += k9[i][j] * u_rbm[j];
            }
        }
        let scale9 = ku9.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        let err9 = fi9
            .iter()
            .zip(ku9.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / scale9;
        let rbm_err9 = krbm9.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) / (3.0e7 * 0.03);
        assert!(err9 < 1e-13, "QM6-3D ||f_int - K_eff u|| / ||K_eff u|| = {err9:.3e}");
        assert!(rbm_err9 < 1e-12, "QM6-3D RBM residual = {rbm_err9:.3e}");

        // 2. Andelfinger-Ramm EAS-21 (21 covariant modes)
        let ba21 = hex8_eas21_ba(&coords, &gauss, Some(ElemId(0)), Some(1)).unwrap();
        let (k21, sym21) = hex8_condensed_stiffness(&gauss, &ba21, &tangents, true).unwrap();
        assert!(sym21);
        let a21 = hex8_recover_linear_internal_modes(&gauss, &ba21, &tangents, &u_e).unwrap();
        let mut s21 = [Stress::ZERO; 8];
        for gp in 0..8 {
            let eps = hex8_enhanced_strain_at(&gauss[gp].b, &ba21[gp], &u_e, &a21);
            let mut sig = [0.0; 6];
            for r in 0..6 {
                for c in 0..6 {
                    sig[r] += d_3d[6 * r + c] * eps.0[c];
                }
            }
            s21[gp] = Stress(sig);
        }
        let fi21 = hex8_element_internal_forces(&gauss, &s21);
        let mut ku21 = [0.0; 24];
        let mut krbm21 = [0.0; 24];
        for i in 0..24 {
            for j in 0..24 {
                ku21[i] += k21[i][j] * u_e[j];
                krbm21[i] += k21[i][j] * u_rbm[j];
            }
        }
        let scale21 = ku21.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        let err21 = fi21
            .iter()
            .zip(ku21.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
            / scale21;
        let rbm_err21 = krbm21.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) / (3.0e7 * 0.03);
        assert!(err21 < 1e-13, "EAS-21 ||f_int - K_eff u|| / ||K_eff u|| = {err21:.3e}");
        assert!(rbm_err21 < 1e-12, "EAS-21 RBM residual = {rbm_err21:.3e}");

        // 3. Verify FemAssembler with_hex8_formulation + assemble_tangent_and_internal_forces
        let mesh = generate_hex8_grid(1.0, 1.0, 2.0, 1, 1, 1, PropertyId(1)).unwrap();
        let case = build_test_case(mesh, SectionSpec::Solid3D);
        for form in [
            Solid3DFormulation::IncompatibleBubble,
            Solid3DFormulation::Eas21,
        ] {
            let asm = FemAssembler::new(FemAssemblyConfig {
                storage: MatrixStorage::SymmetricLower,
                deterministic: true,
                subcase_id: 1,
            })
            .with_hex8_formulation(form)
            .with_material(
                MaterialId(1),
                Arc::new(TestElastic { e: 3.0e7, nu: 0.3 }) as Arc<dyn ConstitutiveModel>,
            );
            let phys = asm
                .assemble_physical_system(&case, None, None, VersionChain::new())
                .unwrap();
            let committed = asm.initial_material_state(&case).unwrap();
            let nl = asm
                .assemble_tangent_and_internal_forces(&case, &phys, &u_e, &committed)
                .unwrap();
            let mut ku_asm = vec![0.0; 24];
            phys.stiffness.spmv(&u_e, &mut ku_asm).unwrap();
            let mut kt_u = vec![0.0; 24];
            nl.tangent.spmv(&u_e, &mut kt_u).unwrap();
            let sc = ku_asm.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
            let diff_fi = nl
                .f_int
                .iter()
                .zip(ku_asm.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
                / sc;
            let diff_kt = kt_u
                .iter()
                .zip(ku_asm.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
                / sc;
            assert!(diff_fi < 1e-13, "{form:?} nonlinear f_int consistency err = {diff_fi:.3e}");
            assert!(diff_kt < 1e-13, "{form:?} nonlinear K_t consistency err = {diff_kt:.3e}");
        }
    }
}
