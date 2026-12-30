//! Extended Finite Element Method (XFEM) fracture mechanics plugin crate (`plugin-xfem`,
//! Moës-Dolbow-Belytschko 1999):
//! - 2D piecewise-linear & 3D planar signed-distance level sets (`phi`, `psi`)
//! - Shifted Heaviside + 4 shifted Williams asymptotic crack-tip branch enrichments (`F_1..F_4`)
//! - Conforming sub-triangulation, tip-fan Duffy singular quadrature, and 3D sub-tetrahedron integration
//! - Domain Interaction Integral (`M`-integral) for exact `K_I`, `K_II`, and Erdogan-Sih kink angle
//! - Zero-remeshing multi-step quasi-static crack propagation on a fixed background mesh
//! - 3D Hex8 solid block through-crack XFEM solver
//! - L1 `OperatorRegistry` micro-operators (`xfem.solve_crack`, `xfem.propagate_crack`)
//!
//! Strictly horizontally isolated in L4: depends ONLY on L1 `kernel`, L2 `kits` / `plugin-solvers`,
//! and L3 `continuum` / `plugin-materials` — ZERO dependency on `fem-ir`, `plugin-fem`, `plugin-fvm`,
//! `plugin-fdm`, `plugin-mpm`, `deck`, `plugin-io`, or `control`.

pub mod contact2d;
pub mod contact3d;
pub mod enrichment;
pub mod level_set;
pub mod mesh2d;
pub mod mesh3d;
pub mod ops;
pub mod propagation;
pub mod propagation3d;
pub mod quadrature;
pub mod sif;
pub mod sif3d;
pub mod solver;
pub mod solver3d_general;
pub mod surface3d;
pub mod xfem3d;

use kernel::telemetry::DiagnosticError;

/// Error domain identifier for `plugin-xfem`.
pub const DOMAIN_XFEM: &str = "plugin.xfem";

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub(crate) fn xfem_error(code: impl Into<String>, message: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(DOMAIN_XFEM, code, message)
}

pub use contact2d::{
    compute_sif_2d_contact, frictional_inclined_crack_exact_kii, propagate_wing_crack_2d,
    solve_xfem_2d_contact, uniaxial_compression_y, ContactConfig2D, ContactXfemSolution2D,
    CrackContactPoint2D, WingCrackConfig2D, WingCrackResult2D, WingCrackStepRecord2D,
};
pub use contact3d::{
    compute_front_sifs_3d_contact, propagate_wing_crack_3d, solve_xfem_3d_contact,
    uniaxial_compression_3d_y, ContactConfig3D, ContactXfemSolution3D, CrackContactPoint3D,
    WingCrackConfig3D, WingCrackResult3D, WingCrackStepRecord3D,
};
pub use enrichment::{
    branch_functions, branch_gradients_global, branch_gradients_local, eval_branch_at_point,
    heaviside, heaviside_side, shifted_heaviside,
};
pub use level_set::{
    chain_lies_on_single_edge, classify_mesh_2d, clip_crack_to_box, clip_segment_to_box, Crack2D,
    CrackPlane3D, CrackTip2D, ElementCategory, EnrichmentMap, Mesh2D, NodeEnrichment,
};
pub use mesh2d::{
    chain_lies_on_single_poly_edge, clip_crack_to_polygon, clip_segment_to_convex_poly,
    is_edge_on_polygon_boundary, quad4_isoparametric_shape_grad, quad4_physical_to_ref, Elem2D,
};
pub use ops::{
    register_xfem_operators, XfemCrackCaseArtifact, XfemCrackResultArtifact,
    XfemPropagateCrackOperator, XfemPropagationCaseArtifact, XfemPropagationResultArtifact,
    XfemSolveCrackOperator, OP_XFEM_PROPAGATE_CRACK, OP_XFEM_SOLVE_CRACK, SLOT_XFEM_CASE,
    SLOT_XFEM_PROPAGATION_CASE, SLOT_XFEM_PROPAGATION_RESULT, SLOT_XFEM_RESULT,
};
pub use propagation::{
    propagate_crack_2d, PropagationConfig, PropagationResult, PropagationStepRecord,
};
pub use quadrature::{
    append_duffy_triangle_points, clip_tet_by_plane, cut_hex8_quadrature, dunavant_tri_13,
    dunavant_tri_7, element_quadrature_2d, gauss_legendre_1d, signed_tri_area,
    subdivide_cut_hex8, subdivide_element_2d, tet_gauss_11, tet_gauss_4, tet_volume, tri_area,
    triangulate_simple_polygon, GaussPoint2D, GaussPoint3D, QuadSubdivision2D, SubTet3D, SubTri2D,
};
pub use sif::{
    auxiliary_mode1, auxiliary_mode2, compute_sif_2d, erdogan_sih_kink_angle,
    griffith_inclined_exact, tada_sent_geometry_factor, tada_sent_ki, AuxiliaryState2D,
    SifResult2D,
};
pub use solver::{
    collect_edge_side_segments_2d, quad4_shape_and_grad, solve_xfem_2d, BoundaryConditions2D,
    CodSample2D, DofTable2D, EdgeSide, EdgeTraction, ElasticMaterial2D, NodalConstraint2D,
    PlaneMode, SegmentTraction2D, SplitSurfaceMesh, XfemConfig2D, XfemSolution2D,
};
pub use mesh3d::{
    hex8_isoparametric_shape_grad, hex8_physical_to_ref, BoundaryFace3D, Elem3D, HEX8_KUHN_TETS,
};
pub use xfem3d::{
    solve_xfem_3d_block, CodSample3D, ElasticMaterial3D, Mesh3D, Xfem3DConfig, XfemSolution3D,
};
pub use propagation3d::{
    propagate_crack_3d, LoadingProtocol3D, PropagationConfig3D, PropagationResult3D,
    PropagationStepRecord3D,
};
pub use sif3d::{
    auxiliary_mode3_3d, compute_3d_front_extensions, compute_front_sifs_3d,
    interaction_integrand_3d_local, newman_raju_semi_elliptical_ki, richard_3d_criterion,
    sneddon_penny_crack_ki, FrontSif3D,
};
pub use solver3d_general::{
    assemble_3d_tractions, classify_mesh_3d, clip_tet_by_nodal_phi, collect_face_nodes_3d,
    hex8_general_quadrature_3d, solve_xfem_3d_general, BoundaryConditions3D, CrackSurfaceOverlay3D,
    Face3D, FaceDisplacement3D, FaceTraction3D, GeneralXfemSolution3D, NodalConstraint3D,
    SurfaceFaceTraction3D,
};
pub use surface3d::{CrackSurface3D, FrontVertex3D, LevelSet3DSample};

#[cfg(test)]
mod tests {
    use kernel::operator::{MicroPipeline, OperatorRegistry, PipelineStep};
    use kernel::session::CancellationToken;
    use kernel::state_bag::StateBag;
    use serde_json::json;

    use super::*;

    #[test]
    fn sent_mode1_quick_smoke_and_split_mesh() {
        let mesh = Mesh2D::try_new(0.0, 1.0, 0.0, 2.0, 20, 40).unwrap();
        let y_crack = 1.0 + 0.37 * mesh.hy();
        let a = 0.3;
        let sigma = 1.0e6;
        let crack = Crack2D::edge_crack([0.0, y_crack], [a, y_crack]).unwrap();
        let mat = ElasticMaterial2D::try_new(210e9, 0.3, 1.0, PlaneMode::PlaneStrain).unwrap();
        let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);

        let sol = solve_xfem_2d(&mesh, &crack, mat, &bc, XfemConfig2D::default()).unwrap();
        let sif = compute_sif_2d(&sol, 0, 2.5 * mesh.h_char());
        let ki_ref = tada_sent_ki(sigma, a, 1.0);
        let rel_err = (sif.ki - ki_ref).abs() / ki_ref;
        assert!(
            rel_err < 0.04,
            "SENT smoke K_I={} vs Tada={} (rel_err={:.3}%)",
            sif.ki,
            ki_ref,
            rel_err * 100.0
        );
        assert!((sif.kii / sif.ki).abs() < 0.02);

        let split = sol.extract_split_mesh();
        assert!(split.vertices.len() > mesh.num_nodes());
        assert!(!split.triangles.is_empty());
        assert!(split.von_mises.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    fn l1_operator_registry_executes_both_xfem_ops() {
        let mut reg = OperatorRegistry::with_core_builtins();
        register_xfem_operators(&mut reg).unwrap();
        assert!(reg.contains(OP_XFEM_SOLVE_CRACK));
        assert!(reg.contains(OP_XFEM_PROPAGATE_CRACK));

        let mut pipe = MicroPipeline::new("xfem_smoke_pipeline");
        pipe.push(
            PipelineStep::new("solve", OP_XFEM_SOLVE_CRACK)
                .with_params(json!({ "nx": 16, "ny": 32, "crack_length": 0.3, "sigma": 1.0e6 })),
        )
        .push(
            PipelineStep::new("prop", OP_XFEM_PROPAGATE_CRACK)
                .with_params(json!({ "nx": 14, "ny": 28, "num_steps": 3, "step_length": 0.07 })),
        );

        let mut bag = StateBag::new();
        let cancel = CancellationToken::new();
        let out = pipe.execute(&reg, &mut bag, &cancel).unwrap();
        assert!(out["solve"]["ki"].as_f64().unwrap() > 1.0e6);
        assert_eq!(out["prop"]["steps_completed"].as_u64().unwrap(), 3);
        assert!(bag.get::<XfemCrackResultArtifact>(SLOT_XFEM_RESULT).is_some());
        assert!(bag
            .get::<XfemPropagationResultArtifact>(SLOT_XFEM_PROPAGATION_RESULT)
            .is_some());
    }
}
