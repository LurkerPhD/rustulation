//! PyO3 bindings for `plugin-xfem` (2D/3D XFEM fracture, SIF M-integral & propagation).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use plugin_xfem::{
    compute_sif_2d, propagate_crack_2d, solve_xfem_2d, solve_xfem_3d_block, tada_sent_ki,
    BoundaryConditions2D, Crack2D, ElasticMaterial2D, ElasticMaterial3D, Mesh2D, Mesh3D,
    PlaneMode, PropagationConfig, Xfem3DConfig, XfemConfig2D,
};

use crate::errors::{diag_to_pyerr, serialize_to_py};

fn parse_plane_mode(mode: &str) -> PyResult<PlaneMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "plane_stress" | "stress" => Ok(PlaneMode::PlaneStress),
        "plane_strain" | "strain" => Ok(PlaneMode::PlaneStrain),
        other => Err(PyValueError::new_err(format!(
            "Unknown 2D plane mode {other:?} (expected 'plane_stress' or 'plane_strain')"
        ))),
    }
}

/// Solves a 2D XFEM edge-crack or center-crack plate under uniaxial tension and computes
/// exact M-integral stress intensity factors `(K_I, K_II, theta_c_deg)` and Tada reference.
#[pyfunction]
#[pyo3(signature = (
    *,
    width=1.0,
    height=2.0,
    nx=24,
    ny=48,
    crack_kind="edge",
    crack_length=0.35,
    crack_y=None,
    angle_deg=0.0,
    e=200.0e9,
    nu=0.3,
    thickness=1.0,
    sigma=1.0e6,
    mode="plane_strain",
    q_radius_factor=2.5
))]
#[allow(clippy::too_many_arguments)]
pub fn xfem_solve_2d(
    py: Python<'_>,
    width: f64,
    height: f64,
    nx: usize,
    ny: usize,
    crack_kind: &str,
    crack_length: f64,
    crack_y: Option<f64>,
    angle_deg: f64,
    e: f64,
    nu: f64,
    thickness: f64,
    sigma: f64,
    mode: &str,
    q_radius_factor: f64,
) -> PyResult<Py<PyAny>> {
    let plane_mode = parse_plane_mode(mode)?;
    let cy = crack_y.unwrap_or(0.5 * height);
    let kind_norm = crack_kind.trim().to_ascii_lowercase();
    let payload = py
        .detach(move || -> kernel::telemetry::KernelResult<serde_json::Value> {
            let mesh = Mesh2D::try_new(0.0, width, 0.0, height, nx, ny)?;
            let mat = ElasticMaterial2D::try_new(e, nu, thickness, plane_mode)?;
            let angle_rad = angle_deg.to_radians();
            let crack = match kind_norm.as_str() {
                "edge" => Crack2D::edge_crack(
                    [0.0, cy],
                    [crack_length * angle_rad.cos(), cy + crack_length * angle_rad.sin()],
                )?,
                _ => Crack2D::center_crack([0.5 * width, cy], 0.5 * crack_length, angle_rad)?,
            };
            let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);
            let sol = solve_xfem_2d(&mesh, &crack, mat, &bc, XfemConfig2D::default())?;
            let q_radius = q_radius_factor * mesh.h_char();
            let sif = compute_sif_2d(&sol, 0, q_radius);
            let ki_ref = if kind_norm == "edge" && angle_deg.abs() < 1e-6 {
                Some(tada_sent_ki(sigma, crack_length, width))
            } else {
                None
            };
            Ok(serde_json::json!({
                "total_dofs": sol.dof_table.total_dofs,
                "num_nodes": mesh.num_nodes(),
                "num_elems": mesh.num_elems(),
                "backward_error": sol.backward_error,
                "solver_id": sol.solver_id,
                "ki": sif.ki,
                "kii": sif.kii,
                "theta_c_deg": sif.theta_c_deg,
                "ki_tada_ref": ki_ref,
                "crack_points": crack.points,
                "u": sol.u,
            }))
        })
        .map_err(diag_to_pyerr)?;
    serialize_to_py(py, &payload)
}

/// Runs multi-step zero-remeshing 2D XFEM crack propagation on a fixed background mesh.
#[pyfunction]
#[pyo3(signature = (
    *,
    width=1.0,
    height=2.0,
    nx=20,
    ny=40,
    mouth=(0.0, 1.0),
    tip=(0.30, 1.05),
    num_steps=4,
    step_length=0.08,
    e=200.0e9,
    nu=0.3,
    thickness=1.0,
    sigma=1.0e6,
    mode="plane_strain"
))]
#[allow(clippy::too_many_arguments)]
pub fn xfem_propagate_2d(
    py: Python<'_>,
    width: f64,
    height: f64,
    nx: usize,
    ny: usize,
    mouth: (f64, f64),
    tip: (f64, f64),
    num_steps: usize,
    step_length: f64,
    e: f64,
    nu: f64,
    thickness: f64,
    sigma: f64,
    mode: &str,
) -> PyResult<Py<PyAny>> {
    let plane_mode = parse_plane_mode(mode)?;
    let payload = py
        .detach(move || -> kernel::telemetry::KernelResult<serde_json::Value> {
            let mesh = Mesh2D::try_new(0.0, width, 0.0, height, nx, ny)?;
            let mat = ElasticMaterial2D::try_new(e, nu, thickness, plane_mode)?;
            let crack = Crack2D::edge_crack([mouth.0, mouth.1], [tip.0, tip.1])?;
            let bc = BoundaryConditions2D::uniaxial_tension_y(&mesh, sigma);
            let cfg = PropagationConfig {
                num_steps,
                step_length,
                ..PropagationConfig::default()
            };
            let prop = propagate_crack_2d(&mesh, &crack, mat, &bc, cfg)?;
            let steps: Vec<serde_json::Value> = prop
                .steps
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "step": s.step,
                        "tip": s.tip_pos,
                        "crack_length": s.crack_length,
                        "ki": s.ki,
                        "kii": s.kii,
                        "theta_c_deg": s.theta_c_deg,
                        "max_cod": s.max_cod,
                        "backward_error": s.backward_error,
                    })
                })
                .collect();
            Ok(serde_json::json!({
                "num_steps": prop.steps.len(),
                "final_crack_points": prop.final_crack.points,
                "final_length": prop.final_crack.total_length(),
                "steps": steps,
            }))
        })
        .map_err(diag_to_pyerr)?;
    serialize_to_py(py, &payload)
}

/// Solves a 3D Hex8 solid block with a non-conforming through-thickness edge crack and returns
/// through-thickness `K_I(z)` profile and average `K_I`.
#[pyfunction]
#[pyo3(signature = (
    *,
    lx=1.0,
    ly=2.0,
    lz=0.4,
    nx=10,
    ny=16,
    nz=4,
    crack_length=0.35,
    y_crack=None,
    e=200.0e9,
    nu=0.3,
    sigma=1.0e6,
    z_plane_strain_rollers=true
))]
#[allow(clippy::too_many_arguments)]
pub fn xfem_solve_3d_block(
    py: Python<'_>,
    lx: f64,
    ly: f64,
    lz: f64,
    nx: usize,
    ny: usize,
    nz: usize,
    crack_length: f64,
    y_crack: Option<f64>,
    e: f64,
    nu: f64,
    sigma: f64,
    z_plane_strain_rollers: bool,
) -> PyResult<Py<PyAny>> {
    let yc = y_crack.unwrap_or(0.5 * ly);
    let payload = py
        .detach(move || -> kernel::telemetry::KernelResult<serde_json::Value> {
            let mesh = Mesh3D::try_new(lx, ly, lz, nx, ny, nz)?;
            let mat = ElasticMaterial3D::try_new(e, nu)?;
            let cfg = Xfem3DConfig {
                crack_length,
                y_crack: yc,
                sigma_tension: sigma,
                z_plane_strain_rollers,
                q_radius_factor: 2.5,
            };
            let sol = solve_xfem_3d_block(&mesh, mat, cfg)?;
            let ki_ref = tada_sent_ki(sigma, crack_length, lx);
            Ok(serde_json::json!({
                "total_dofs": sol.total_dofs,
                "ki_avg": sol.ki_avg,
                "ki_per_z_layer": sol.ki_per_z_layer,
                "ki_tada_ref": ki_ref,
                "rel_err_pct": 100.0 * (sol.ki_avg - ki_ref).abs() / ki_ref.max(1e-12),
                "heaviside_nodes": sol.heaviside_nodes.len(),
                "front_nodes": sol.front_nodes.len(),
            }))
        })
        .map_err(diag_to_pyerr)?;
    serialize_to_py(py, &payload)
}
