//! PyO3 bindings for cross-method spatial field transfer (`kits::transfer`) and
//! cell-centered Finite Volume Method (`plugin-fvm`) powering the PyTorch-style
//! `rustulation.functional` (`rl.F`) and `rustulation.fvm` (`rl.fvm`) APIs.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use kernel::data_plane::{FieldBuffer, LocationTag};
use kits::transfer::{FieldTransferPlan, TransferMethod};
use plugin_fvm::{
    assemble_scalar_transport, solve_scalar_transport, BoundaryCondition, ConvectionScheme,
    FvMesh, FvmLinearSolverChoice, ScalarTransportSpec,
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
}
