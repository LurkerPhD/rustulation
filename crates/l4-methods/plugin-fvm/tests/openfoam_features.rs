//! Integration tests for OpenFOAM-grade FVM features in `plugin-fvm`:
//! - Over-relaxed non-orthogonal diffusion correction + Least-Squares gradients on skewed meshes
//! - TVD limiters (`Minmod`, `VanLeer`, `Superbee`) & `LinearUpwind` accuracy & flux conservation
//! - 3D Navier-Stokes SIMPLE solve on `FvMesh::structured_3d` + Slip wall BC
//! - `fvm.solve_navier_stokes` micro-operator registration & standalone execution
//! - OpenFOAM dictionary parser unit tests (`0/U`, `0/p`, `transportProperties`, `fvSchemes`, `fvSolution`, `controlDict`)

use std::collections::BTreeMap;
use std::sync::Arc;

use kernel::data_plane::LocationTag;
use kernel::operator::{OperatorContext, OperatorRegistry};
use kernel::session::CancellationToken;
use plugin_fvm::{
    least_squares_gradient, parse_control_dict, parse_fv_schemes, parse_fv_solution,
    parse_openfoam_p_field, parse_openfoam_u_field, parse_transport_properties,
    register_fvm_operators, solve_navier_stokes, solve_scalar_transport,
    solve_scalar_transport_with_gradient, BoundaryCondition, ConvectionScheme, FvMesh,
    FvmLinearSolverChoice, FvmNavierStokesCaseArtifact, FvmNavierStokesResultArtifact,
    GradientScheme, NavierStokesSpec, OpenFoamInternalField, PressureBc,
    PressureVelocityAlgorithm, ScalarTransportSpec, TvdLimiter, VelocityBc,
    OP_FVM_SOLVE_NAVIER_STOKES, OP_FVM_SOLVE_SCALAR_TRANSPORT, SLOT_FVM_NS_RESULT,
};
use serde_json::json;

#[test]
fn non_orthogonal_diffusion_over_relaxed_correction_exact_on_skewed_mesh() {
    // Build a non-uniformly distorted (Kershaw/chevron-skewed) 2D quad mesh where opposite
    // faces have non-cancelling non-orthogonal vectors T_f != 0!
    let base = FvMesh::structured_2d(1.0, 1.0, 8, 8, 0.1).unwrap();
    let pi = std::f64::consts::PI;
    let distorted_points: Vec<[f64; 3]> = base
        .points
        .into_iter()
        .map(|[x, y, z]| {
            let sx = 0.08 * (2.0 * pi * y).sin() * (pi * x).sin();
            let sy = 0.08 * (2.0 * pi * x).sin() * (pi * y).sin();
            [x + sx, y + sy, z]
        })
        .collect();
    let mesh = FvMesh::from_topology(
        distorted_points,
        base.faces,
        base.owner,
        base.neighbour,
        base.boundary_patches,
    )
    .unwrap();

    // Exact harmonic linear field: phi(x, y) = 1.5 + 2.5 * x - 4.0 * y
    let linear_fn = |p: [f64; 3]| -> f64 { 1.5 + 2.5 * p[0] - 4.0 * p[1] };

    let mut boundaries = BTreeMap::new();
    let mut face_vals = BTreeMap::new();
    for patch in mesh.boundary_patches.values() {
        if patch.is_empty_patch() {
            boundaries.insert(patch.name.clone(), BoundaryCondition::Empty);
        } else {
            boundaries.insert(patch.name.clone(), BoundaryCondition::FixedValue { value: 0.0 });
            for f in patch.face_range() {
                face_vals.insert(f, linear_fn(mesh.face_centers[f]));
            }
        }
    }

    let spec = ScalarTransportSpec {
        velocity: [0.0, 0.0, 0.0],
        face_fluxes: None,
        diffusivity: 2.0,
        source: Vec::new(),
        scheme: ConvectionScheme::Central,
        boundaries: boundaries.clone(),
        boundary_face_values: face_vals.clone(),
        transient: None,
    };

    // Without non-orthogonal correctors: significant skewness error
    let res_no_corr = solve_scalar_transport_with_gradient(
        &mesh,
        &spec,
        &FvmLinearSolverChoice::FaerLu,
        0,
        GradientScheme::LeastSquares,
    )
    .unwrap();
    let err_no_corr = res_no_corr
        .phi_slice()
        .iter()
        .enumerate()
        .map(|(c, &v)| (v - linear_fn(mesh.cell_centers[c])).abs())
        .fold(0.0_f64, f64::max);

    // With over-relaxed non-orthogonal correctors + Least-Squares gradient: recovers exact linear field!
    let res_corr = solve_scalar_transport_with_gradient(
        &mesh,
        &spec,
        &FvmLinearSolverChoice::FaerLu,
        25,
        GradientScheme::LeastSquares,
    )
    .unwrap();
    let err_corr = res_corr
        .phi_slice()
        .iter()
        .enumerate()
        .map(|(c, &v)| (v - linear_fn(mesh.cell_centers[c])).abs())
        .fold(0.0_f64, f64::max);

    println!("Skewed mesh linear patch: no_corr max_err={err_no_corr:.3e}, with_corr max_err={err_corr:.3e}");
    assert!(
        err_no_corr > 1e-2,
        "Expected noticeable error without non-orth correction on skewed mesh, got {err_no_corr:.3e}"
    );
    assert!(
        err_corr < 1e-11,
        "Over-relaxed non-orthogonal correction failed to recover exact linear field: {err_corr:.3e}"
    );

    // Verify Least-Squares cell gradient directly reproduces [2.5, -4.0, 0.0] on the skewed mesh
    let exact_phi: Vec<f64> = mesh.cell_centers.iter().copied().map(linear_fn).collect();
    let ls_grad = least_squares_gradient(&mesh, &exact_phi, &boundaries, &face_vals);
    for (c, g) in ls_grad.iter().enumerate() {
        assert!(
            (g[0] - 2.5).abs() < 1e-12 && (g[1] - (-4.0)).abs() < 1e-12 && g[2].abs() < 1e-12,
            "LeastSquares gradient error on skewed mesh cell {c}: {g:?}"
        );
    }
}

#[test]
fn tvd_limiters_sweby_properties_and_high_peclet_accuracy() {
    // Verify Sweby TVD axioms: psi(r <= 0) == 0, psi(1) == 1, 0 <= psi(r) <= min(2r, 2)
    for limiter in [TvdLimiter::Minmod, TvdLimiter::VanLeer, TvdLimiter::Superbee] {
        assert_eq!(limiter.evaluate(-1.0), 0.0);
        assert_eq!(limiter.evaluate(0.0), 0.0);
        assert!((limiter.evaluate(1.0) - 1.0).abs() < 1e-15);
        for &r in &[0.1, 0.25, 0.5, 0.75, 1.5, 2.0, 5.0, 100.0] {
            let psi = limiter.evaluate(r);
            assert!(psi >= 0.0 && psi <= (2.0 * r).min(2.0) + 1e-14);
        }
    }

    // 1D steady convection-diffusion Pe = 10: verify LinearUpwind and TVD schemes beat 1st-order Upwind
    // and preserve strict discrete flux conservation (< 1e-12).
    let length = 1.0;
    let pe = 10.0_f64;
    let mesh = FvMesh::structured_2d(length, 0.1, 40, 1, 0.1).unwrap();
    let exact = |x: f64| ((pe * x / length).exp() - 1.0) / (pe.exp() - 1.0);

    let mut boundaries = BTreeMap::new();
    boundaries.insert("left".to_string(), BoundaryCondition::FixedValue { value: 0.0 });
    boundaries.insert("right".to_string(), BoundaryCondition::FixedValue { value: 1.0 });
    boundaries.insert("bottom".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("top".to_string(), BoundaryCondition::ZeroGradient);
    boundaries.insert("frontAndBack".to_string(), BoundaryCondition::Empty);

    let solve_scheme = |scheme: ConvectionScheme| -> (f64, f64) {
        let spec = ScalarTransportSpec {
            velocity: [pe, 0.0, 0.0],
            face_fluxes: None,
            diffusivity: 1.0,
            source: Vec::new(),
            scheme,
            boundaries: boundaries.clone(),
            boundary_face_values: BTreeMap::new(),
            transient: None,
        };
        let res = solve_scalar_transport(&mesh, &spec, &FvmLinearSolverChoice::FaerLu, 0).unwrap();
        let l2 = (res
            .phi_slice()
            .iter()
            .enumerate()
            .map(|(c, &v)| (v - exact(mesh.cell_centers[c][0])).powi(2))
            .sum::<f64>()
            / (mesh.num_cells() as f64))
            .sqrt();
        (l2, res.flux_balance.imbalance)
    };

    let (l2_upwind, imb_u) = solve_scheme(ConvectionScheme::Upwind);
    let (l2_lu, imb_lu) = solve_scheme(ConvectionScheme::LinearUpwind);
    let (l2_minmod, imb_mm) = solve_scheme(ConvectionScheme::Minmod);
    let (l2_vl, imb_vl) = solve_scheme(ConvectionScheme::VanLeer);
    let (l2_sb, imb_sb) = solve_scheme(ConvectionScheme::Superbee);

    println!(
        "Pe=10 L2 errors: Upwind={l2_upwind:.3e}, LinearUpwind={l2_lu:.3e}, Minmod={l2_minmod:.3e}, VanLeer={l2_vl:.3e}, Superbee={l2_sb:.3e}"
    );
    for imb in [imb_u, imb_lu, imb_mm, imb_vl, imb_sb] {
        assert!(imb < 1e-12, "Flux imbalance exceeded 1e-12: {imb:.3e}");
    }
    assert!(l2_lu < l2_upwind * 0.4, "LinearUpwind should beat Upwind significantly");
    assert!(l2_vl < l2_upwind * 0.4, "VanLeer should beat Upwind significantly");
    assert!(l2_minmod < l2_upwind * 0.6, "Minmod should beat Upwind");
    assert!(l2_sb < l2_upwind * 0.5, "Superbee should beat Upwind");
}

#[test]
fn navier_stokes_3d_channel_and_micro_operator_registration() {
    // 3D Poiseuille slab: no-slip bottom/top (y=0, y=1), slip back/front (z=0, z=0.5),
    // pressure-driven left (p=1.2) -> right (p=0.0), L=1.0, nu=0.1, rho=1.0.
    // Exact: u_x(y) = (dp / (2*mu*L)) * y * (1 - y) = 6 * y * (1 - y), u_max = 1.5, U_avg = 1.0.
    let mesh = Arc::new(FvMesh::structured_3d(1.0, 1.0, 0.5, 6, 12, 3).unwrap());
    let mut spec = NavierStokesSpec::steady_simple(0.1);
    spec.scheme = ConvectionScheme::LinearUpwind;
    spec.tolerance = 1e-7;
    spec.max_iterations = 400;
    spec.velocity_bcs.insert("left".into(), VelocityBc::ZeroGradient);
    spec.velocity_bcs.insert("right".into(), VelocityBc::ZeroGradient);
    spec.velocity_bcs.insert("bottom".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("top".into(), VelocityBc::NoSlip);
    spec.velocity_bcs.insert("back".into(), VelocityBc::Slip);
    spec.velocity_bcs.insert("front".into(), VelocityBc::Slip);

    spec.pressure_bcs.insert("left".into(), PressureBc::FixedValue { value: 1.2 });
    spec.pressure_bcs.insert("right".into(), PressureBc::FixedValue { value: 0.0 });
    spec.pressure_bcs.insert("bottom".into(), PressureBc::ZeroGradient);
    spec.pressure_bcs.insert("top".into(), PressureBc::ZeroGradient);
    spec.pressure_bcs.insert("back".into(), PressureBc::ZeroGradient);
    spec.pressure_bcs.insert("front".into(), PressureBc::ZeroGradient);

    // Test via registered micro-operator `fvm.solve_navier_stokes`!
    let mut op_reg = OperatorRegistry::empty();
    register_fvm_operators(&mut op_reg).unwrap();
    assert!(op_reg.get(OP_FVM_SOLVE_SCALAR_TRANSPORT).is_some());
    let ns_op = op_reg.get(OP_FVM_SOLVE_NAVIER_STOKES).expect("NS operator registered");
    assert!(!ns_op.requires_session());

    let mut bag = FvmNavierStokesCaseArtifact::new(
        Arc::clone(&mesh),
        spec.clone(),
        FvmLinearSolverChoice::FaerLu,
    )
    .into_state_bag();
    let empty_map = BTreeMap::new();
    let params = json!({});
    let cancel = CancellationToken::new();
    let mut ctx = OperatorContext::standalone(&mut bag, &empty_map, &params, &empty_map, &cancel);
    let summary = ns_op.execute(&mut ctx).unwrap();
    assert_eq!(summary["converged"], json!(true));
    assert_eq!(summary["location"], json!("Cell"));

    let res = &bag
        .get::<FvmNavierStokesResultArtifact>(SLOT_FVM_NS_RESULT)
        .expect("SLOT_FVM_NS_RESULT populated")
        .result;
    assert_eq!(res.velocity.meta().location, LocationTag::new("Cell"));
    assert_eq!(res.pressure.meta().location, LocationTag::new("Cell"));
    assert!(res.continuity_residual < 1e-6);

    // Verify 3D parabolic profile u_x(y) = 6 y (1 - y) and u_y, u_z ~ 0
    let mut err_sq = 0.0;
    let mut ref_sq = 0.0;
    for c in 0..mesh.num_cells() {
        let y = mesh.cell_centers[c][1];
        let u_exact = 6.0 * y * (1.0 - y);
        let u = res.cell_velocity(c);
        err_sq += (u[0] - u_exact).powi(2) + u[1].powi(2) + u[2].powi(2);
        ref_sq += u_exact * u_exact;
    }
    let rel_l2 = (err_sq / ref_sq).sqrt();
    println!("3D Poiseuille slab via micro-operator: rel_L2={:.4}%, iters={}", rel_l2 * 100.0, res.iterations);
    assert!(rel_l2 < 0.015, "3D Poiseuille L2 error {rel_l2:.4} >= 1.5%");

    // Cross-check direct API call returns identical result
    let direct = solve_navier_stokes(&mesh, &spec, &FvmLinearSolverChoice::FaerLu).unwrap();
    assert_eq!(direct.iterations, res.iterations);
}

#[test]
fn openfoam_dictionary_parsers_handle_standard_syntax() {
    let u_raw = r#"
/*--------------------------------*- C++ -*----------------------------------*\
| OpenFOAM: The Open Source CFD Toolbox                                       |
\*---------------------------------------------------------------------------*/
FoamFile
{
    version     2.0;
    format      ascii;
    class       volVectorField;
    object      U;
}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    movingWall
    {
        type            fixedValue;
        value           uniform (1 0 0);
    }
    fixedWalls
    {
        type            noSlip;
    }
    outlet
    {
        type            zeroGradient;
    }
    frontAndBack
    {
        type            empty;
    }
}
"#;
    let u = parse_openfoam_u_field(u_raw).unwrap();
    assert_eq!(u.dimensions, Some([0, 1, -1, 0, 0, 0, 0]));
    assert_eq!(u.internal_field, OpenFoamInternalField::Uniform([0.0, 0.0, 0.0]));
    assert_eq!(u.boundary_field["movingWall"], VelocityBc::FixedValue { value: [1.0, 0.0, 0.0] });
    assert_eq!(u.boundary_field["fixedWalls"], VelocityBc::NoSlip);
    assert_eq!(u.boundary_field["outlet"], VelocityBc::ZeroGradient);
    assert_eq!(u.boundary_field["frontAndBack"], VelocityBc::Empty);

    let p_raw = r#"
FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    inlet { type fixedValue; value uniform 1.5; }
    walls { type zeroGradient; }
    frontAndBack { type empty; }
}
"#;
    let p = parse_openfoam_p_field(p_raw).unwrap();
    assert_eq!(p.internal_field, OpenFoamInternalField::Uniform(0.0));
    assert_eq!(p.boundary_field["inlet"], PressureBc::FixedValue { value: 1.5 });
    assert_eq!(p.boundary_field["walls"], PressureBc::ZeroGradient);

    // Support both ESI (`nu [0 2 -1 0 0 0 0] 0.01;`) and Foundation (`nu nu [0 2 -1 0 0 0 0] 0.01;`)
    let tp1 = parse_transport_properties("nu [0 2 -1 0 0 0 0] 0.01;").unwrap();
    let tp2 = parse_transport_properties("transportModel Newtonian;\nnu nu [0 2 -1 0 0 0 0] 0.01;\nrho [1 -3 0 0 0 0 0] 1.2;").unwrap();
    assert!((tp1.nu - 0.01).abs() < 1e-15);
    assert!((tp2.nu - 0.01).abs() < 1e-15);
    assert!((tp2.rho - 1.2).abs() < 1e-15);

    let fvs = parse_fv_schemes(r#"
ddtSchemes { default steadyState; }
gradSchemes { default leastSquares; }
divSchemes { default none; div(phi,U) Gauss vanLeer; }
laplacianSchemes { default Gauss linear corrected; }
snGradSchemes { default corrected; }
"#).unwrap();
    assert_eq!(fvs.grad_scheme, GradientScheme::LeastSquares);
    assert_eq!(fvs.div_phi_u, ConvectionScheme::VanLeer);

    let fvsol = parse_fv_solution(r#"
solvers
{
    p { solver PCG; preconditioner DIC; tolerance 1e-07; relTol 0.0; }
    U { solver smoothSolver; tolerance 1e-07; relTol 0.0; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    pRefCell 0;
    pRefValue 0.0;
    residualControl { p 1e-7; U 1e-7; }
}
relaxationFactors
{
    fields { p 0.3; }
    equations { U 0.7; }
}
"#).unwrap();
    assert_eq!(fvsol.algorithm, PressureVelocityAlgorithm::Simple);
    assert!((fvsol.alpha_u - 0.7).abs() < 1e-15);
    assert!((fvsol.alpha_p - 0.3).abs() < 1e-15);
    assert_eq!(fvsol.n_non_orth_correctors, 1);

    let cd = parse_control_dict(r#"
application     icoFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         0.5;
deltaT          0.005;
writeInterval   20;
"#).unwrap();
    assert_eq!(cd.application, "icoFoam");
    assert!((cd.delta_t - 0.005).abs() < 1e-15);
    assert!((cd.end_time - 0.5).abs() < 1e-15);
}
