//! PyO3 bindings for cross-method spatial field transfer (`kits::transfer`) and
//! cell-centered Finite Volume Method (`plugin-fvm`) powering the PyTorch-style
//! `rustulation.functional` (`rl.F`) and `rustulation.fvm` (`rl.fvm`) APIs.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use kernel::data_plane::{FieldBuffer, LocationTag};
use kits::transfer::{FieldTransferPlan, TransferMethod};
use plugin_fvm::{
    assemble_scalar_transport, solve_navier_stokes, solve_scalar_transport, BoundaryCondition,
    ConvectionScheme, FvMesh, FvmLinearSolverChoice, GradientScheme, NavierStokesResult,
    NavierStokesSpec, OpenFoamCase, PressureBc, PressureVelocityAlgorithm, ScalarTransportSpec,
    VelocityBc,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::errors::{diag_to_pyerr, serialize_to_py};
use crate::field_buffer::PyFieldBuffer;
use crate::whitebox::PyCscMatrix;

fn extract_points_n3(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    label: &str,
) -> PyResult<Vec<[f64; 3]>> {
    let np = py.import("numpy")?;
    let arr = np.call_method1("ascontiguousarray", (obj, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape.len() != 2 || (shape[1] != 2 && shape[1] != 3) {
        return Err(PyValueError::new_err(format!(
            "{label} must have shape (N, 2) or (N, 3), got {shape:?}"
        )));
    }
    let flat: Vec<f64> = arr.call_method0("ravel")?.extract()?;
    let n = shape[0];
    let cols = shape[1];
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let base = i * cols;
        pts.push([
            flat[base],
            flat[base + 1],
            if cols == 3 { flat[base + 2] } else { 0.0 },
        ]);
    }
    Ok(pts)
}

fn extract_values_field(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    expected_n: usize,
) -> PyResult<FieldBuffer> {
    if let Ok(fb) = obj.extract::<PyRef<'_, PyFieldBuffer>>() {
        return Ok(fb.inner.clone());
    }
    let np = py.import("numpy")?;
    let arr = np.call_method1("ascontiguousarray", (obj, "float64"))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    if shape.is_empty() || shape[0] != expected_n {
        return Err(PyValueError::new_err(format!(
            "src_values first dimension must match src_points length {expected_n}, got shape {shape:?}"
        )));
    }
    let flat: Vec<f64> = arr.call_method0("ravel")?.extract()?;
    FieldBuffer::new_f64(
        "transfer.src",
        shape,
        LocationTag::new("point"),
        None,
        flat,
    )
    .map_err(diag_to_pyerr)
}

/// Maps a scalar `[N]` or multi-component `[N, C]` field between arbitrary point sets
/// (e.g. FVM cell centers -> FEM nodes, FDM grid -> FEM nodes) in-process via `kits::transfer`.
#[pyfunction]
#[pyo3(signature = (src_points, src_values, dst_points, method="idw", k=4, power=2.0, radius=None))]
#[allow(clippy::too_many_arguments)]
pub fn map_field(
    py: Python<'_>,
    src_points: &Bound<'_, PyAny>,
    src_values: &Bound<'_, PyAny>,
    dst_points: &Bound<'_, PyAny>,
    method: &str,
    k: usize,
    power: f64,
    radius: Option<f64>,
) -> PyResult<(PyFieldBuffer, Py<PyAny>)> {
    let src_pts = extract_points_n3(py, src_points, "src_points")?;
    let dst_pts = extract_points_n3(py, dst_points, "dst_points")?;
    let src_fb = extract_values_field(py, src_values, src_pts.len())?;

    let xfer_method = match method.trim().to_ascii_lowercase().as_str() {
        "nearest" => TransferMethod::Nearest,
        "idw" | "inverse_distance" => TransferMethod::InverseDistance { k, power },
        "shepard" | "shepard_radius" => TransferMethod::ShepardRadius {
            radius: radius.ok_or_else(|| {
                PyValueError::new_err("method='shepard_radius' requires explicit `radius`")
            })?,
            power,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown transfer method '{other}' (expected 'nearest', 'idw', or 'shepard_radius')"
            )))
        }
    };

    let (mapped, report) = py
        .detach(|| {
            let plan = FieldTransferPlan::build(&src_pts, &dst_pts, xfer_method)?;
            plan.apply(&src_fb, "transfer.mapped", LocationTag::new("point"))
        })
        .map_err(diag_to_pyerr)?;

    let rep_val = serde_json::to_value(&report).unwrap_or(serde_json::Value::Null);
    Ok((PyFieldBuffer::from_kernel(mapped), serialize_to_py(py, &rep_val)?))
}

fn parse_bc_dict(
    py: Python<'_>,
    bc_dict: &Bound<'_, PyAny>,
) -> PyResult<BTreeMap<String, BoundaryCondition>> {
    let map: HashMap<String, Py<PyAny>> = bc_dict.extract()?;
    let mut out = BTreeMap::new();
    for (patch, val_obj) in map {
        let bound = val_obj.bind(py);
        if let Ok(v) = bound.extract::<f64>() {
            out.insert(patch, BoundaryCondition::FixedValue { value: v });
        } else if let Ok(s) = bound.extract::<String>() {
            match s.trim().to_ascii_lowercase().as_str() {
                "zero_gradient" | "insulated" | "neumann0" => {
                    out.insert(patch, BoundaryCondition::ZeroGradient);
                }
                "empty" => {
                    out.insert(patch, BoundaryCondition::Empty);
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown FVM BC string '{other}' for patch '{patch}' (expected float, 'zero_gradient', 'empty', or ('fixed_gradient', val))"
                    )))
                }
            }
        } else if let Ok((kind, v)) = bound.extract::<(String, f64)>() {
            match kind.trim().to_ascii_lowercase().as_str() {
                "fixed_value" | "dirichlet" => {
                    out.insert(patch, BoundaryCondition::FixedValue { value: v });
                }
                "fixed_gradient" | "neumann" => {
                    out.insert(patch, BoundaryCondition::FixedGradient { gradient: v });
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown FVM BC tuple kind '{other}' for patch '{patch}'"
                    )))
                }
            }
        } else {
            return Err(PyValueError::new_err(format!(
                "Unsupported FVM BC value for patch '{patch}'"
            )));
        }
    }
    Ok(out)
}

fn build_transport_spec(
    py: Python<'_>,
    mesh: &FvMesh,
    diffusivity: f64,
    bc: &Bound<'_, PyAny>,
    velocity: (f64, f64, f64),
    source: Option<Vec<f64>>,
    scheme: &str,
) -> PyResult<ScalarTransportSpec> {
    let mut spec = ScalarTransportSpec::steady_diffusion(diffusivity);
    spec.velocity = [velocity.0, velocity.1, velocity.2];
    spec.scheme = match scheme.trim().to_ascii_lowercase().as_str() {
        "upwind" => ConvectionScheme::Upwind,
        "central" => ConvectionScheme::Central,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown convection scheme '{other}' (expected 'upwind' or 'central')"
            )))
        }
    };
    if let Some(src) = source {
        if src.len() != mesh.num_cells() {
            return Err(PyValueError::new_err(format!(
                "source length {} does not match mesh num_cells {}",
                src.len(),
                mesh.num_cells()
            )));
        }
        spec.source = src;
    }
    // Default unmentioned patches on 2D structured boxes cleanly:
    for patch_name in mesh.boundary_patches.keys() {
        if patch_name == "frontAndBack" {
            spec.boundaries
                .insert(patch_name.clone(), BoundaryCondition::Empty);
        } else {
            spec.boundaries
                .insert(patch_name.clone(), BoundaryCondition::ZeroGradient);
        }
    }
    for (patch, cond) in parse_bc_dict(py, bc)? {
        spec.boundaries.insert(patch, cond);
    }
    Ok(spec)
}

/// Cell-centered Finite Volume mesh (`plugin_fvm::FvMesh`) exposed to Python.
#[pyclass(name = "FvMesh")]
#[derive(Clone)]
pub struct PyFvMesh {
    inner: Arc<FvMesh>,
}

#[pymethods]
impl PyFvMesh {
    /// Creates a 2D structured hexahedral FVM mesh on `[0, length] x [0, height]`.
    #[staticmethod]
    #[pyo3(signature = (length, height, nx, ny, thickness=1.0))]
    fn box_2d(length: f64, height: f64, nx: usize, ny: usize, thickness: f64) -> PyResult<Self> {
        let mesh = FvMesh::structured_2d(length, height, nx, ny, thickness).map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: Arc::new(mesh),
        })
    }

    #[getter]
    fn num_cells(&self) -> usize {
        self.inner.num_cells()
    }

    #[getter]
    fn patch_names(&self) -> Vec<String> {
        self.inner.boundary_patches.keys().cloned().collect()
    }

    /// Cell centroids as a zero-copy `FieldBuffer` of shape `[num_cells, 3]`.
    fn cell_centers(&self) -> PyResult<PyFieldBuffer> {
        let mut flat = Vec::with_capacity(self.inner.cell_centers.len() * 3);
        for c in &self.inner.cell_centers {
            flat.extend_from_slice(c);
        }
        let fb = FieldBuffer::new_f64(
            "fvm.cell_centers",
            vec![self.inner.cell_centers.len(), 3],
            LocationTag::new("cell"),
            None,
            flat,
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(fb))
    }

    /// Cell volumes as a zero-copy `FieldBuffer` of shape `[num_cells]`.
    fn cell_volumes(&self) -> PyResult<PyFieldBuffer> {
        let fb = FieldBuffer::new_f64(
            "fvm.cell_volumes",
            vec![self.inner.cell_volumes.len()],
            LocationTag::new("cell"),
            None,
            self.inner.cell_volumes.clone(),
        )
        .map_err(diag_to_pyerr)?;
        Ok(PyFieldBuffer::from_kernel(fb))
    }

    /// Assembles steady scalar convection-diffusion into `(A: CscMatrix, b: FieldBuffer)`
    /// so it can be solved by ANY unified `rl.F.solve` / `rl.F.factorize` / GPU / AMG solver!
    #[pyo3(signature = (diffusivity, bc, velocity=(0.0, 0.0, 0.0), source=None, scheme="upwind"))]
    fn assemble_transport(
        &self,
        py: Python<'_>,
        diffusivity: f64,
        bc: &Bound<'_, PyAny>,
        velocity: (f64, f64, f64),
        source: Option<Vec<f64>>,
        scheme: &str,
    ) -> PyResult<(PyCscMatrix, PyFieldBuffer)> {
        let spec = build_transport_spec(py, &self.inner, diffusivity, bc, velocity, source, scheme)?;
        let sys = py
            .detach(|| assemble_scalar_transport(&self.inner, &spec, None))
            .map_err(diag_to_pyerr)?;
        let rhs_fb = FieldBuffer::new_f64(
            "fvm.rhs",
            vec![sys.rhs.len()],
            LocationTag::new("cell"),
            None,
            sys.rhs,
        )
        .map_err(diag_to_pyerr)?;
        Ok((
            PyCscMatrix::from_arc(Arc::new(sys.matrix), None, None),
            PyFieldBuffer::from_kernel(rhs_fb),
        ))
    }

    /// Solves steady scalar convection-diffusion directly using `plugin_fvm::solve_scalar_transport`,
    /// returning `(phi: FieldBuffer, gradient: FieldBuffer, info: dict)`.
    #[pyo3(signature = (diffusivity, bc, velocity=(0.0, 0.0, 0.0), source=None, scheme="upwind", solver="lu", tol=1e-12, max_iters=1000, non_orth_correctors=0))]
    #[allow(clippy::too_many_arguments)]
    fn solve_transport(
        &self,
        py: Python<'_>,
        diffusivity: f64,
        bc: &Bound<'_, PyAny>,
        velocity: (f64, f64, f64),
        source: Option<Vec<f64>>,
        scheme: &str,
        solver: &str,
        tol: f64,
        max_iters: usize,
        non_orth_correctors: usize,
    ) -> PyResult<(PyFieldBuffer, PyFieldBuffer, Py<PyAny>)> {
        let spec = build_transport_spec(py, &self.inner, diffusivity, bc, velocity, source, scheme)?;
        let choice = match solver.trim().to_ascii_lowercase().as_str() {
            "lu" | "faer_lu" => FvmLinearSolverChoice::FaerLu,
            "pcg" => FvmLinearSolverChoice::KrystPcg { tol, max_iters },
            "gmres" => FvmLinearSolverChoice::KrystGmres {
                tol,
                max_iters,
                restart: 50,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown FVM solver '{other}' (expected 'lu', 'pcg', or 'gmres')"
                )))
            }
        };

        let res = py
            .detach(|| solve_scalar_transport(&self.inner, &spec, &choice, non_orth_correctors))
            .map_err(diag_to_pyerr)?;
        let info = serde_json::json!({
            "solver_id": res.solver_id,
            "iterations": res.iterations,
            "residual_norm": res.residual_norm,
            "flux_imbalance": res.flux_balance.imbalance,
            "total_boundary_flux": res.flux_balance.total_boundary_flux,
            "total_source_integral": res.flux_balance.total_source_integral,
        });
        Ok((
            PyFieldBuffer::from_kernel(res.phi),
            PyFieldBuffer::from_kernel(res.gradient),
            serialize_to_py(py, &info)?,
        ))
    }

    /// Selects cell indices whose centroids satisfy a declarative `GeometryPredicate` dict.
    fn select_cells(&self, py: Python<'_>, predicate: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let pred: kits::spatial::GeometryPredicate =
            crate::errors::py_to_deserialize(py, predicate)?;
        let set = self.inner.select_cells(&pred).map_err(diag_to_pyerr)?;
        Ok(set.as_slice().to_vec())
    }

    /// Selects face indices whose centers satisfy a declarative `GeometryPredicate` dict.
    fn select_faces(&self, py: Python<'_>, predicate: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
        let pred: kits::spatial::GeometryPredicate =
            crate::errors::py_to_deserialize(py, predicate)?;
        let set = self.inner.select_faces(&pred).map_err(diag_to_pyerr)?;
        Ok(set.as_slice().to_vec())
    }

    /// Integrates a cell-centered scalar field over `cell_indices`: `\sum_{c \in S} V_c * val[c]`.
    fn integrate_cells(&self, cell_indices: Vec<usize>, values: Vec<f64>) -> PyResult<f64> {
        let set = kernel::selection::EntitySet::new(LocationTag::new("Cell"), cell_indices);
        self.inner
            .integrate_cells(&set, &values)
            .map_err(diag_to_pyerr)
    }

    /// Integrates a face-centered scalar field over `face_indices`: `\sum_{f \in S} |S_f| * val[f]`.
    fn integrate_faces(&self, face_indices: Vec<usize>, values: Vec<f64>) -> PyResult<f64> {
        let set = kernel::selection::EntitySet::new(LocationTag::new("Face"), face_indices);
        self.inner
            .integrate_faces(&set, &values)
            .map_err(diag_to_pyerr)
    }

    fn __repr__(&self) -> String {
        format!(
            "FvMesh(num_cells={}, patches={:?})",
            self.inner.num_cells(),
            self.patch_names()
        )
    }

    /// Loads an OpenFOAM `constant/polyMesh` directory into an `FvMesh`.
    #[staticmethod]
    fn from_openfoam_polymesh(dir: &str) -> PyResult<Self> {
        let mesh = FvMesh::from_openfoam_polymesh(Path::new(dir)).map_err(diag_to_pyerr)?;
        Ok(Self {
            inner: Arc::new(mesh),
        })
    }

    /// Writes this mesh as a standard OpenFOAM ASCII `polyMesh` directory.
    fn write_openfoam_polymesh(&self, dir: &str) -> PyResult<()> {
        self.inner
            .write_openfoam_polymesh(Path::new(dir))
            .map_err(diag_to_pyerr)
    }

    /// Solves incompressible Navier-Stokes (steady SIMPLE or transient PISO with Rhie-Chow
    /// face flux interpolation) via `plugin_fvm::solve_navier_stokes`, returning
    /// `(velocity: FieldBuffer[N, 3], pressure: FieldBuffer[N], info: dict)`.
    #[pyo3(signature = (
        nu,
        velocity_bc,
        pressure_bc,
        algorithm="simple",
        rho=1.0,
        scheme="linear_upwind",
        grad_scheme="green_gauss",
        alpha_u=None,
        alpha_p=None,
        p_ref_cell=0,
        p_ref_value=0.0,
        tol=1e-7,
        max_iters=1000,
        dt=0.01,
        num_steps=100,
        n_piso_correctors=2,
        n_non_orth_correctors=0,
        solver="lu",
        solver_tol=1e-10,
        solver_max_iters=1000,
        body_force=None,
        initial_velocity=None,
        initial_pressure=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_navier_stokes(
        &self,
        py: Python<'_>,
        nu: f64,
        velocity_bc: &Bound<'_, PyAny>,
        pressure_bc: &Bound<'_, PyAny>,
        algorithm: &str,
        rho: f64,
        scheme: &str,
        grad_scheme: &str,
        alpha_u: Option<f64>,
        alpha_p: Option<f64>,
        p_ref_cell: usize,
        p_ref_value: f64,
        tol: f64,
        max_iters: usize,
        dt: f64,
        num_steps: usize,
        n_piso_correctors: usize,
        n_non_orth_correctors: usize,
        solver: &str,
        solver_tol: f64,
        solver_max_iters: usize,
        body_force: Option<&Bound<'_, PyAny>>,
        initial_velocity: Option<&Bound<'_, PyAny>>,
        initial_pressure: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(PyFieldBuffer, PyFieldBuffer, Py<PyAny>)> {
        let algo = parse_pv_algorithm(algorithm)?;
        let mut spec = match algo {
            PressureVelocityAlgorithm::Simple => NavierStokesSpec::steady_simple(nu),
            PressureVelocityAlgorithm::Piso => NavierStokesSpec::transient_piso(nu, dt, num_steps),
        };
        spec.rho = rho;
        spec.scheme = parse_convection_scheme(scheme)?;
        spec.grad_scheme = parse_gradient_scheme(grad_scheme)?;
        if let Some(au) = alpha_u {
            spec.alpha_u = au;
        }
        if let Some(ap) = alpha_p {
            spec.alpha_p = ap;
        }
        spec.p_ref_cell = p_ref_cell;
        spec.p_ref_value = p_ref_value;
        spec.tolerance = tol;
        spec.max_iterations = max_iters;
        spec.n_piso_correctors = n_piso_correctors;
        spec.n_non_orth_correctors = n_non_orth_correctors;

        // Default frontAndBack to Empty cleanly
        for patch_name in self.inner.boundary_patches.keys() {
            if patch_name == "frontAndBack" {
                spec.velocity_bcs
                    .insert(patch_name.clone(), VelocityBc::Empty);
                spec.pressure_bcs
                    .insert(patch_name.clone(), PressureBc::Empty);
            }
        }
        for (patch, bc) in parse_velocity_bc_dict(py, velocity_bc)? {
            spec.velocity_bcs.insert(patch, bc);
        }
        for (patch, bc) in parse_pressure_bc_dict(py, pressure_bc)? {
            spec.pressure_bcs.insert(patch, bc);
        }

        if let Some(bf_obj) = body_force {
            spec.body_force = extract_points_n3(py, bf_obj, "body_force")?;
        }
        if let Some(u0_obj) = initial_velocity {
            spec.initial_velocity = extract_points_n3(py, u0_obj, "initial_velocity")?;
        }
        if let Some(p0_obj) = initial_pressure {
            let np = py.import("numpy")?;
            let arr = np.call_method1("ascontiguousarray", (p0_obj, "float64"))?;
            let flat: Vec<f64> = arr.call_method0("ravel")?.extract()?;
            spec.initial_pressure = flat;
        }

        let choice = parse_fvm_solver_choice(solver, solver_tol, solver_max_iters)?;
        let res = py
            .detach(|| solve_navier_stokes(&self.inner, &spec, &choice))
            .map_err(diag_to_pyerr)?;
        ns_result_to_py(py, res)
    }
}

fn parse_pv_algorithm(algo: &str) -> PyResult<PressureVelocityAlgorithm> {
    match algo.trim().to_ascii_lowercase().as_str() {
        "simple" => Ok(PressureVelocityAlgorithm::Simple),
        "piso" => Ok(PressureVelocityAlgorithm::Piso),
        other => Err(PyValueError::new_err(format!(
            "Unknown Navier-Stokes algorithm '{other}' (expected 'simple' or 'piso')"
        ))),
    }
}

fn parse_convection_scheme(scheme: &str) -> PyResult<ConvectionScheme> {
    match scheme.trim().to_ascii_lowercase().as_str() {
        "upwind" => Ok(ConvectionScheme::Upwind),
        "central" | "linear" => Ok(ConvectionScheme::Central),
        "linear_upwind" | "linearupwind" => Ok(ConvectionScheme::LinearUpwind),
        "minmod" => Ok(ConvectionScheme::Minmod),
        "van_leer" | "vanleer" => Ok(ConvectionScheme::VanLeer),
        "superbee" => Ok(ConvectionScheme::Superbee),
        other => Err(PyValueError::new_err(format!(
            "Unknown FVM convection scheme '{other}' (expected 'upwind', 'central', 'linear_upwind', 'minmod', 'van_leer', or 'superbee')"
        ))),
    }
}

fn parse_gradient_scheme(scheme: &str) -> PyResult<GradientScheme> {
    match scheme.trim().to_ascii_lowercase().as_str() {
        "green_gauss" | "greengauss" | "gauss" => Ok(GradientScheme::GreenGauss),
        "least_squares" | "leastsquares" => Ok(GradientScheme::LeastSquares),
        other => Err(PyValueError::new_err(format!(
            "Unknown FVM gradient scheme '{other}' (expected 'green_gauss' or 'least_squares')"
        ))),
    }
}

fn parse_fvm_solver_choice(
    solver: &str,
    tol: f64,
    max_iters: usize,
) -> PyResult<FvmLinearSolverChoice> {
    match solver.trim().to_ascii_lowercase().as_str() {
        "lu" | "faer_lu" => Ok(FvmLinearSolverChoice::FaerLu),
        "pcg" => Ok(FvmLinearSolverChoice::KrystPcg { tol, max_iters }),
        "gmres" => Ok(FvmLinearSolverChoice::KrystGmres {
            tol,
            max_iters,
            restart: 50,
        }),
        other => Err(PyValueError::new_err(format!(
            "Unknown FVM solver '{other}' (expected 'lu', 'pcg', or 'gmres')"
        ))),
    }
}

fn parse_velocity_bc_dict(
    py: Python<'_>,
    bc_dict: &Bound<'_, PyAny>,
) -> PyResult<BTreeMap<String, VelocityBc>> {
    let map: HashMap<String, Py<PyAny>> = bc_dict.extract()?;
    let mut out = BTreeMap::new();
    for (patch, val_obj) in map {
        let bound = val_obj.bind(py);
        if let Ok(s) = bound.extract::<String>() {
            match s.trim().to_ascii_lowercase().as_str() {
                "no_slip" | "noslip" | "wall" => {
                    out.insert(patch, VelocityBc::NoSlip);
                }
                "zero_gradient" | "zerogradient" | "outlet" => {
                    out.insert(patch, VelocityBc::ZeroGradient);
                }
                "slip" | "symmetry" => {
                    out.insert(patch, VelocityBc::Slip);
                }
                "empty" => {
                    out.insert(patch, VelocityBc::Empty);
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown velocity BC string '{other}' for patch '{patch}' (expected 'no_slip', 'zero_gradient', 'slip', 'empty', or (ux, uy, uz))"
                    )))
                }
            }
        } else if let Ok((ux, uy, uz)) = bound.extract::<(f64, f64, f64)>() {
            out.insert(patch, VelocityBc::FixedValue { value: [ux, uy, uz] });
        } else if let Ok((ux, uy)) = bound.extract::<(f64, f64)>() {
            out.insert(patch, VelocityBc::FixedValue { value: [ux, uy, 0.0] });
        } else if let Ok((kind, vec)) = bound.extract::<(String, (f64, f64, f64))>() {
            match kind.trim().to_ascii_lowercase().as_str() {
                "fixed_value" | "fixedvalue" | "dirichlet" => {
                    out.insert(
                        patch,
                        VelocityBc::FixedValue {
                            value: [vec.0, vec.1, vec.2],
                        },
                    );
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown velocity BC tuple kind '{other}' for patch '{patch}'"
                    )))
                }
            }
        } else {
            return Err(PyValueError::new_err(format!(
                "Unsupported velocity BC value for patch '{patch}'"
            )));
        }
    }
    Ok(out)
}

fn parse_pressure_bc_dict(
    py: Python<'_>,
    bc_dict: &Bound<'_, PyAny>,
) -> PyResult<BTreeMap<String, PressureBc>> {
    let map: HashMap<String, Py<PyAny>> = bc_dict.extract()?;
    let mut out = BTreeMap::new();
    for (patch, val_obj) in map {
        let bound = val_obj.bind(py);
        if let Ok(v) = bound.extract::<f64>() {
            out.insert(patch, PressureBc::FixedValue { value: v });
        } else if let Ok(s) = bound.extract::<String>() {
            match s.trim().to_ascii_lowercase().as_str() {
                "zero_gradient" | "zerogradient" => {
                    out.insert(patch, PressureBc::ZeroGradient);
                }
                "empty" => {
                    out.insert(patch, PressureBc::Empty);
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown pressure BC string '{other}' for patch '{patch}' (expected float, 'zero_gradient', or 'empty')"
                    )))
                }
            }
        } else if let Ok((kind, v)) = bound.extract::<(String, f64)>() {
            match kind.trim().to_ascii_lowercase().as_str() {
                "fixed_value" | "fixedvalue" | "dirichlet" => {
                    out.insert(patch, PressureBc::FixedValue { value: v });
                }
                other => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown pressure BC tuple kind '{other}' for patch '{patch}'"
                    )))
                }
            }
        } else {
            return Err(PyValueError::new_err(format!(
                "Unsupported pressure BC value for patch '{patch}'"
            )));
        }
    }
    Ok(out)
}

fn ns_result_to_py(
    py: Python<'_>,
    res: NavierStokesResult,
) -> PyResult<(PyFieldBuffer, PyFieldBuffer, Py<PyAny>)> {
    let algo_str = match res.algorithm {
        PressureVelocityAlgorithm::Simple => "simple",
        PressureVelocityAlgorithm::Piso => "piso",
    };
    let info = serde_json::json!({
        "algorithm": algo_str,
        "iterations": res.iterations,
        "final_time": res.final_time,
        "converged": res.converged,
        "momentum_residual": res.momentum_residual,
        "continuity_residual": res.continuity_residual,
        "post_correction_continuity_residual": res.post_correction_continuity_residual,
        "history": res.history,
    });
    Ok((
        PyFieldBuffer::from_kernel(res.velocity),
        PyFieldBuffer::from_kernel(res.pressure),
        serialize_to_py(py, &info)?,
    ))
}

/// Parsed OpenFOAM case directory (`0/U`, `0/p`, `constant/transportProperties`, `constant/polyMesh`,
/// `system/{fvSchemes,fvSolution,controlDict}`) backed by `plugin_fvm::OpenFoamCase`.
#[pyclass(name = "OpenFoamCase")]
pub struct PyOpenFoamCase {
    inner: OpenFoamCase,
}

#[pymethods]
impl PyOpenFoamCase {
    #[getter]
    fn mesh(&self) -> PyFvMesh {
        PyFvMesh {
            inner: Arc::new(self.inner.mesh.clone()),
        }
    }

    #[getter]
    fn num_cells(&self) -> usize {
        self.inner.mesh.num_cells()
    }

    #[getter]
    fn patch_names(&self) -> Vec<String> {
        self.inner.mesh.boundary_patches.keys().cloned().collect()
    }

    #[getter]
    fn application(&self) -> &str {
        &self.inner.control_dict.application
    }

    #[getter]
    fn nu(&self) -> f64 {
        self.inner.transport.nu
    }

    #[getter]
    fn rho(&self) -> f64 {
        self.inner.transport.rho
    }

    #[getter]
    fn algorithm(&self) -> &'static str {
        let spec = self.inner.to_navier_stokes_spec();
        match spec.algorithm {
            PressureVelocityAlgorithm::Simple => "simple",
            PressureVelocityAlgorithm::Piso => "piso",
        }
    }

    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let val = serde_json::json!({
            "num_cells": self.inner.mesh.num_cells(),
            "patch_names": self.patch_names(),
            "transport": self.inner.transport,
            "fv_schemes": self.inner.fv_schemes,
            "fv_solution": self.inner.fv_solution,
            "control_dict": self.inner.control_dict,
        });
        serialize_to_py(py, &val)
    }

    /// Executes this OpenFOAM case using `plugin_fvm::OpenFoamCase::solve`, returning
    /// `(velocity: FieldBuffer[N, 3], pressure: FieldBuffer[N], info: dict)`.
    #[pyo3(signature = (solver="lu", tol=1e-10, max_iters=1000))]
    fn solve(
        &self,
        py: Python<'_>,
        solver: &str,
        tol: f64,
        max_iters: usize,
    ) -> PyResult<(PyFieldBuffer, PyFieldBuffer, Py<PyAny>)> {
        let choice = parse_fvm_solver_choice(solver, tol, max_iters)?;
        let res = py
            .detach(|| self.inner.solve(&choice))
            .map_err(diag_to_pyerr)?;
        ns_result_to_py(py, res)
    }

    fn __repr__(&self) -> String {
        format!(
            "OpenFoamCase(app='{}', num_cells={}, nu={:.4e}, rho={:.4e})",
            self.inner.control_dict.application,
            self.inner.mesh.num_cells(),
            self.inner.transport.nu,
            self.inner.transport.rho
        )
    }
}

/// Reads an OpenFOAM case directory (`0/U`, `0/p`, `constant/`, `system/`) into an `OpenFoamCase`.
#[pyfunction]
pub fn load_openfoam_case(py: Python<'_>, dir: &str) -> PyResult<PyOpenFoamCase> {
    let path = dir.to_string();
    let case = py
        .detach(move || OpenFoamCase::from_dir(Path::new(&path)))
        .map_err(diag_to_pyerr)?;
    Ok(PyOpenFoamCase { inner: case })
}
