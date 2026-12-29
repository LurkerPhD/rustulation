//! Face-centered Finite Volume mesh (`FvMesh`), cell-to-cell `CsrGraph`, structured 2D mesh
//! generator, and OpenFOAM `polyMesh` ASCII reader/writer (`points`, `faces`, `owner`,
//! `neighbour`, `boundary`).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use kernel::data_plane::{DeviceKind, LocationTag, MatrixStorage, SparsityPattern};
use kernel::selection::EntitySet;
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::spatial::{select_points, GeometryPredicate};
use serde::{Deserialize, Serialize};

use crate::fvm_error;

/// Compact Compressed-Sparse-Row (`CSR`) cell-to-cell adjacency graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CsrGraph {
    pub num_nodes: usize,
    pub row_ptrs: Vec<usize>,
    pub col_indices: Vec<usize>,
}

impl CsrGraph {
    /// Builds a sorted, deduplicated undirected `CsrGraph` from `(u, v)` cell adjacency edges.
    pub fn from_undirected_edges(num_nodes: usize, edges: &[(usize, usize)]) -> Self {
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
        for &(u, v) in edges {
            if u < num_nodes && v < num_nodes && u != v {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        let mut row_ptrs = Vec::with_capacity(num_nodes + 1);
        let mut col_indices = Vec::new();
        row_ptrs.push(0);
        for nbrs in &mut adj {
            nbrs.sort_unstable();
            nbrs.dedup();
            col_indices.extend_from_slice(nbrs);
            row_ptrs.push(col_indices.len());
        }
        Self {
            num_nodes,
            row_ptrs,
            col_indices,
        }
    }

    pub fn num_nodes(&self) -> usize {
        self.num_nodes
    }

    pub fn num_edges(&self) -> usize {
        self.col_indices.len()
    }

    #[inline]
    pub fn neighbors(&self, cell: usize) -> &[usize] {
        &self.col_indices[self.row_ptrs[cell]..self.row_ptrs[cell + 1]]
    }

    /// Exports the FVM matrix CSC `SparsityPattern` (including self-diagonals and symmetric
    /// cell-neighbour connections) in `MatrixStorage::General`.
    pub fn to_sparsity_pattern_with_diagonal(&self) -> KernelResult<SparsityPattern> {
        let n = self.num_nodes;
        let mut col_ptrs = Vec::with_capacity(n + 1);
        let mut row_indices = Vec::with_capacity(self.col_indices.len() + n);
        col_ptrs.push(0);
        for col in 0..n {
            let nbrs = self.neighbors(col);
            let mut rows = Vec::with_capacity(nbrs.len() + 1);
            rows.extend_from_slice(nbrs);
            rows.push(col);
            rows.sort_unstable();
            rows.dedup();
            row_indices.extend_from_slice(&rows);
            col_ptrs.push(row_indices.len());
        }
        SparsityPattern::try_new(
            n,
            n,
            MatrixStorage::General,
            DeviceKind::Cpu,
            col_ptrs,
            row_indices,
        )
    }
}

/// Named boundary patch referencing a contiguous slice of boundary faces in [`FvMesh`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BoundaryPatch {
    pub name: String,
    pub patch_type: String,
    pub start_face: usize,
    pub num_faces: usize,
}

impl BoundaryPatch {
    pub fn face_range(&self) -> std::ops::Range<usize> {
        self.start_face..(self.start_face + self.num_faces)
    }

    pub fn is_empty_patch(&self) -> bool {
        self.patch_type.eq_ignore_ascii_case("empty")
    }
}

/// Face-centered Finite Volume mesh storing OpenFOAM-compatible `points`, `faces`, `owner`,
/// `neighbour`, `boundary_patches`, precomputed cell/face geometry, and cell `CsrGraph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FvMesh {
    pub points: Vec<[f64; 3]>,
    pub faces: Vec<Vec<usize>>,
    pub owner: Vec<usize>,
    pub neighbour: Vec<usize>,
    pub boundary_patches: BTreeMap<String, BoundaryPatch>,
    pub num_cells: usize,
    pub cell_volumes: Vec<f64>,
    pub cell_centers: Vec<[f64; 3]>,
    pub face_areas: Vec<[f64; 3]>,
    pub face_area_mags: Vec<f64>,
    pub face_centers: Vec<[f64; 3]>,
    pub cell_graph: CsrGraph,
}

impl FvMesh {
    /// Builds a validated `FvMesh` from raw face-centered topology and precomputes all cell
    /// volumes, cell centers, oriented face area vectors, face centers, and `CsrGraph`.
    pub fn from_topology(
        points: Vec<[f64; 3]>,
        faces: Vec<Vec<usize>>,
        owner: Vec<usize>,
        neighbour: Vec<usize>,
        boundary_patches: BTreeMap<String, BoundaryPatch>,
    ) -> KernelResult<Self> {
        let n_faces = faces.len();
        let n_internal = neighbour.len();
        if n_faces == 0 {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                "FvMesh must contain at least one face",
            ));
        }
        if owner.len() != n_faces {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("owner length {} != faces length {n_faces}", owner.len()),
            ));
        }
        if n_internal > n_faces {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("neighbour length {n_internal} exceeds faces length {n_faces}"),
            ));
        }

        let n_points = points.len();
        for (pi, p) in points.iter().enumerate() {
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Non-finite point coordinates at point {pi}"),
                ));
            }
        }
        for (fi, f) in faces.iter().enumerate() {
            if f.len() < 3 {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Face {fi} has fewer than 3 vertices ({})", f.len()),
                ));
            }
            for &vid in f {
                if vid >= n_points {
                    return Err(fvm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Face {fi} references out-of-bounds point {vid} (n_points={n_points})"),
                    ));
                }
            }
        }

        let mut max_cell = 0usize;
        for &c in owner.iter().chain(neighbour.iter()) {
            if c > max_cell {
                max_cell = c;
            }
        }
        let num_cells = max_cell + 1;

        for patch in boundary_patches.values() {
            if patch.num_faces > 0 && patch.start_face < n_internal {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Boundary patch '{}' start_face {} overlaps internal faces ({n_internal})",
                        patch.name, patch.start_face
                    ),
                ));
            }
            if patch.start_face + patch.num_faces > n_faces {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Boundary patch '{}' range {}..{} exceeds total faces ({n_faces})",
                        patch.name,
                        patch.start_face,
                        patch.start_face + patch.num_faces
                    ),
                ));
            }
        }

        // 1. Compute polygon face centers and unoriented area vectors via fan triangulation.
        let mut face_centers = Vec::with_capacity(n_faces);
        let mut face_areas = Vec::with_capacity(n_faces);
        let mut face_area_mags = Vec::with_capacity(n_faces);

        for (fi, verts) in faces.iter().enumerate() {
            let (fc, sf) = polygon_centroid_and_area(&points, verts);
            let mag = vec3_norm(sf);
            if !mag.is_finite() || mag <= 0.0 {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Degenerate face {fi} with zero area"),
                ));
            }
            face_centers.push(fc);
            face_areas.push(sf);
            face_area_mags.push(mag);
        }

        // 2. Initial cell center estimate as average of touching face centers.
        let mut cell_face_lists: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_cells];
        let mut cell_est = vec![[0.0; 3]; num_cells];
        let mut cell_face_counts = vec![0usize; num_cells];
        for f in 0..n_faces {
            let own = owner[f];
            cell_est[own] = vec3_add(cell_est[own], face_centers[f]);
            cell_face_counts[own] += 1;
            if f < n_internal {
                let nbr = neighbour[f];
                cell_est[nbr] = vec3_add(cell_est[nbr], face_centers[f]);
                cell_face_counts[nbr] += 1;
            }
        }
        for c in 0..num_cells {
            if cell_face_counts[c] == 0 {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Cell {c} has no incident faces"),
                ));
            }
            cell_est[c] = vec3_scale(cell_est[c], 1.0 / (cell_face_counts[c] as f64));
        }

        // 3. Orient face area vectors: owner -> neighbour for internal, outward from owner for boundary.
        for f in 0..n_faces {
            let own = owner[f];
            let dir = if f < n_internal {
                vec3_sub(cell_est[neighbour[f]], cell_est[own])
            } else {
                vec3_sub(face_centers[f], cell_est[own])
            };
            if vec3_dot(face_areas[f], dir) < 0.0 {
                face_areas[f] = vec3_scale(face_areas[f], -1.0);
            }
            cell_face_lists[own].push((f, 1.0));
            if f < n_internal {
                cell_face_lists[neighbour[f]].push((f, -1.0));
            }
        }

        // 4. Compute exact polyhedral cell volumes & centroids via pyramid decomposition.
        let mut cell_volumes = vec![0.0; num_cells];
        let mut cell_centers = vec![[0.0; 3]; num_cells];
        for c in 0..num_cells {
            let xref = cell_est[c];
            let mut vol_sum = 0.0;
            let mut mom_sum = [0.0; 3];
            for &(f, sign) in &cell_face_lists[c] {
                let sf_out = vec3_scale(face_areas[f], sign);
                let fc = face_centers[f];
                let d = vec3_sub(fc, xref);
                let v_pyr = vec3_dot(d, sf_out) / 3.0;
                // Pyramid centroid: 3/4 face_center + 1/4 apex(xref)
                let x_pyr = vec3_add(vec3_scale(fc, 0.75), vec3_scale(xref, 0.25));
                vol_sum += v_pyr;
                mom_sum = vec3_add(mom_sum, vec3_scale(x_pyr, v_pyr));
            }
            if !vol_sum.is_finite() || vol_sum <= 0.0 {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Cell {c} has non-positive volume ({vol_sum})"),
                ));
            }
            cell_volumes[c] = vol_sum;
            cell_centers[c] = vec3_scale(mom_sum, 1.0 / vol_sum);
        }

        // 5. Build cell-to-cell CsrGraph from internal faces.
        let edges: Vec<(usize, usize)> = (0..n_internal).map(|f| (owner[f], neighbour[f])).collect();
        let cell_graph = CsrGraph::from_undirected_edges(num_cells, &edges);

        Ok(Self {
            points,
            faces,
            owner,
            neighbour,
            boundary_patches,
            num_cells,
            cell_volumes,
            cell_centers,
            face_areas,
            face_area_mags,
            face_centers,
            cell_graph,
        })
    }

    /// Generates an OpenFOAM-compatible structured 2D rectangular Cartesian mesh on
    /// `[0, lx] × [0, ly] × [0, thickness]` with `nx × ny` cells.
    ///
    /// Cell indexing is row-major `c = iy * nx + ix`.
    /// Boundary patches created: `"left"`, `"right"`, `"bottom"`, `"top"`, and `"frontAndBack"` (`empty`).
    pub fn structured_2d(
        lx: f64,
        ly: f64,
        nx: usize,
        ny: usize,
        thickness: f64,
    ) -> KernelResult<Self> {
        if !lx.is_finite()
            || lx <= 0.0
            || !ly.is_finite()
            || ly <= 0.0
            || !thickness.is_finite()
            || thickness <= 0.0
            || nx == 0
            || ny == 0
        {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Invalid structured_2d parameters: lx={lx}, ly={ly}, nx={nx}, ny={ny}, thickness={thickness}"),
            ));
        }

        let dx = lx / (nx as f64);
        let dy = ly / (ny as f64);
        let npx = nx + 1;
        let npy = ny + 1;
        let layer_pts = npx * npy;

        let mut points = Vec::with_capacity(2 * layer_pts);
        for iz in 0..2 {
            let z = if iz == 0 { 0.0 } else { thickness };
            for iy in 0..npy {
                let y = (iy as f64) * dy;
                for ix in 0..npx {
                    let x = (ix as f64) * dx;
                    points.push([x, y, z]);
                }
            }
        }

        let pt = |ix: usize, iy: usize, iz: usize| -> usize { iz * layer_pts + iy * npx + ix };
        let cell = |ix: usize, iy: usize| -> usize { iy * nx + ix };

        let mut faces: Vec<Vec<usize>> = Vec::new();
        let mut owner: Vec<usize> = Vec::new();
        let mut neighbour: Vec<usize> = Vec::new();

        // 1. Internal faces (owner < neighbour)
        // Internal vertical faces (+x normal)
        for iy in 0..ny {
            for ix in 0..(nx.saturating_sub(1)) {
                let p0 = pt(ix + 1, iy, 0);
                let p1 = pt(ix + 1, iy + 1, 0);
                let p2 = pt(ix + 1, iy + 1, 1);
                let p3 = pt(ix + 1, iy, 1);
                faces.push(vec![p0, p1, p2, p3]);
                owner.push(cell(ix, iy));
                neighbour.push(cell(ix + 1, iy));
            }
        }
        // Internal horizontal faces (+y normal)
        for iy in 0..(ny.saturating_sub(1)) {
            for ix in 0..nx {
                let p0 = pt(ix, iy + 1, 0);
                let p1 = pt(ix, iy + 1, 1);
                let p2 = pt(ix + 1, iy + 1, 1);
                let p3 = pt(ix + 1, iy + 1, 0);
                faces.push(vec![p0, p1, p2, p3]);
                owner.push(cell(ix, iy));
                neighbour.push(cell(ix, iy + 1));
            }
        }

        let mut boundary_patches = BTreeMap::new();

        // 2. Boundary patch: "left" (x = 0, outward -x normal)
        let left_start = faces.len();
        for iy in 0..ny {
            faces.push(vec![
                pt(0, iy, 0),
                pt(0, iy, 1),
                pt(0, iy + 1, 1),
                pt(0, iy + 1, 0),
            ]);
            owner.push(cell(0, iy));
        }
        boundary_patches.insert(
            "left".to_string(),
            BoundaryPatch {
                name: "left".to_string(),
                patch_type: "patch".to_string(),
                start_face: left_start,
                num_faces: ny,
            },
        );

        // 3. Boundary patch: "right" (x = lx, outward +x normal)
        let right_start = faces.len();
        for iy in 0..ny {
            faces.push(vec![
                pt(nx, iy, 0),
                pt(nx, iy + 1, 0),
                pt(nx, iy + 1, 1),
                pt(nx, iy, 1),
            ]);
            owner.push(cell(nx - 1, iy));
        }
        boundary_patches.insert(
            "right".to_string(),
            BoundaryPatch {
                name: "right".to_string(),
                patch_type: "patch".to_string(),
                start_face: right_start,
                num_faces: ny,
            },
        );

        // 4. Boundary patch: "bottom" (y = 0, outward -y normal)
        let bottom_start = faces.len();
        for ix in 0..nx {
            faces.push(vec![
                pt(ix, 0, 0),
                pt(ix + 1, 0, 0),
                pt(ix + 1, 0, 1),
                pt(ix, 0, 1),
            ]);
            owner.push(cell(ix, 0));
        }
        boundary_patches.insert(
            "bottom".to_string(),
            BoundaryPatch {
                name: "bottom".to_string(),
                patch_type: "patch".to_string(),
                start_face: bottom_start,
                num_faces: nx,
            },
        );

        // 5. Boundary patch: "top" (y = ly, outward +y normal)
        let top_start = faces.len();
        for ix in 0..nx {
            faces.push(vec![
                pt(ix, ny, 0),
                pt(ix, ny, 1),
                pt(ix + 1, ny, 1),
                pt(ix + 1, ny, 0),
            ]);
            owner.push(cell(ix, ny - 1));
        }
        boundary_patches.insert(
            "top".to_string(),
            BoundaryPatch {
                name: "top".to_string(),
                patch_type: "patch".to_string(),
                start_face: top_start,
                num_faces: nx,
            },
        );

        // 6. Boundary patch: "frontAndBack" (empty 2D extruded z-faces)
        let fb_start = faces.len();
        for iy in 0..ny {
            for ix in 0..nx {
                // z = 0 (-z normal)
                faces.push(vec![
                    pt(ix, iy, 0),
                    pt(ix, iy + 1, 0),
                    pt(ix + 1, iy + 1, 0),
                    pt(ix + 1, iy, 0),
                ]);
                owner.push(cell(ix, iy));
                // z = thickness (+z normal)
                faces.push(vec![
                    pt(ix, iy, 1),
                    pt(ix + 1, iy, 1),
                    pt(ix + 1, iy + 1, 1),
                    pt(ix, iy + 1, 1),
                ]);
                owner.push(cell(ix, iy));
            }
        }
        boundary_patches.insert(
            "frontAndBack".to_string(),
            BoundaryPatch {
                name: "frontAndBack".to_string(),
                patch_type: "empty".to_string(),
                start_face: fb_start,
                num_faces: 2 * nx * ny,
            },
        );

        Self::from_topology(points, faces, owner, neighbour, boundary_patches)
    }

    /// Generates an OpenFOAM-compatible structured 2D sheared/non-orthogonal mesh on
    /// `[0, lx] × [0, ly] × [0, thickness]` by shifting vertex x-coordinates by `shear * y`.
    pub fn structured_2d_skewed(
        lx: f64,
        ly: f64,
        nx: usize,
        ny: usize,
        thickness: f64,
        shear: f64,
    ) -> KernelResult<Self> {
        if !shear.is_finite() {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Invalid shear parameter: {shear}"),
            ));
        }
        let base = Self::structured_2d(lx, ly, nx, ny, thickness)?;
        let skewed_points: Vec<[f64; 3]> = base
            .points
            .into_iter()
            .map(|[x, y, z]| [x + shear * y, y, z])
            .collect();
        Self::from_topology(
            skewed_points,
            base.faces,
            base.owner,
            base.neighbour,
            base.boundary_patches,
        )
    }

    /// Generates a structured 3D Cartesian hexahedral mesh on `[0, lx] × [0, ly] × [0, lz]`
    /// with `nx × ny × nz` cells.
    ///
    /// Cell indexing is `c = (iz * ny + iy) * nx + ix`.
    /// Boundary patches created: `"left"`, `"right"`, `"bottom"`, `"top"`, `"back"`, `"front"`.
    pub fn structured_3d(
        lx: f64,
        ly: f64,
        lz: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> KernelResult<Self> {
        if !lx.is_finite()
            || lx <= 0.0
            || !ly.is_finite()
            || ly <= 0.0
            || !lz.is_finite()
            || lz <= 0.0
            || nx == 0
            || ny == 0
            || nz == 0
        {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Invalid structured_3d parameters: lx={lx}, ly={ly}, lz={lz}, nx={nx}, ny={ny}, nz={nz}"),
            ));
        }

        let dx = lx / (nx as f64);
        let dy = ly / (ny as f64);
        let dz = lz / (nz as f64);
        let npx = nx + 1;
        let npy = ny + 1;
        let npz = nz + 1;

        let mut points = Vec::with_capacity(npx * npy * npz);
        for iz in 0..npz {
            let z = (iz as f64) * dz;
            for iy in 0..npy {
                let y = (iy as f64) * dy;
                for ix in 0..npx {
                    let x = (ix as f64) * dx;
                    points.push([x, y, z]);
                }
            }
        }

        let pt = |ix: usize, iy: usize, iz: usize| -> usize { (iz * npy + iy) * npx + ix };
        let cell = |ix: usize, iy: usize, iz: usize| -> usize { (iz * ny + iy) * nx + ix };

        let mut faces: Vec<Vec<usize>> = Vec::new();
        let mut owner: Vec<usize> = Vec::new();
        let mut neighbour: Vec<usize> = Vec::new();

        // Internal x-faces (+x normal)
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..(nx.saturating_sub(1)) {
                    faces.push(vec![
                        pt(ix + 1, iy, iz),
                        pt(ix + 1, iy + 1, iz),
                        pt(ix + 1, iy + 1, iz + 1),
                        pt(ix + 1, iy, iz + 1),
                    ]);
                    owner.push(cell(ix, iy, iz));
                    neighbour.push(cell(ix + 1, iy, iz));
                }
            }
        }
        // Internal y-faces (+y normal)
        for iz in 0..nz {
            for iy in 0..(ny.saturating_sub(1)) {
                for ix in 0..nx {
                    faces.push(vec![
                        pt(ix, iy + 1, iz),
                        pt(ix, iy + 1, iz + 1),
                        pt(ix + 1, iy + 1, iz + 1),
                        pt(ix + 1, iy + 1, iz),
                    ]);
                    owner.push(cell(ix, iy, iz));
                    neighbour.push(cell(ix, iy + 1, iz));
                }
            }
        }
        // Internal z-faces (+z normal)
        for iz in 0..(nz.saturating_sub(1)) {
            for iy in 0..ny {
                for ix in 0..nx {
                    faces.push(vec![
                        pt(ix, iy, iz + 1),
                        pt(ix + 1, iy, iz + 1),
                        pt(ix + 1, iy + 1, iz + 1),
                        pt(ix, iy + 1, iz + 1),
                    ]);
                    owner.push(cell(ix, iy, iz));
                    neighbour.push(cell(ix, iy, iz + 1));
                }
            }
        }

        let mut boundary_patches = BTreeMap::new();

        // "left" (x = 0)
        let left_start = faces.len();
        for iz in 0..nz {
            for iy in 0..ny {
                faces.push(vec![
                    pt(0, iy, iz),
                    pt(0, iy, iz + 1),
                    pt(0, iy + 1, iz + 1),
                    pt(0, iy + 1, iz),
                ]);
                owner.push(cell(0, iy, iz));
            }
        }
        boundary_patches.insert(
            "left".to_string(),
            BoundaryPatch {
                name: "left".to_string(),
                patch_type: "patch".to_string(),
                start_face: left_start,
                num_faces: ny * nz,
            },
        );

        // "right" (x = lx)
        let right_start = faces.len();
        for iz in 0..nz {
            for iy in 0..ny {
                faces.push(vec![
                    pt(nx, iy, iz),
                    pt(nx, iy + 1, iz),
                    pt(nx, iy + 1, iz + 1),
                    pt(nx, iy, iz + 1),
                ]);
                owner.push(cell(nx - 1, iy, iz));
            }
        }
        boundary_patches.insert(
            "right".to_string(),
            BoundaryPatch {
                name: "right".to_string(),
                patch_type: "patch".to_string(),
                start_face: right_start,
                num_faces: ny * nz,
            },
        );

        // "bottom" (y = 0)
        let bottom_start = faces.len();
        for iz in 0..nz {
            for ix in 0..nx {
                faces.push(vec![
                    pt(ix, 0, iz),
                    pt(ix + 1, 0, iz),
                    pt(ix + 1, 0, iz + 1),
                    pt(ix, 0, iz + 1),
                ]);
                owner.push(cell(ix, 0, iz));
            }
        }
        boundary_patches.insert(
            "bottom".to_string(),
            BoundaryPatch {
                name: "bottom".to_string(),
                patch_type: "patch".to_string(),
                start_face: bottom_start,
                num_faces: nx * nz,
            },
        );

        // "top" (y = ly)
        let top_start = faces.len();
        for iz in 0..nz {
            for ix in 0..nx {
                faces.push(vec![
                    pt(ix, ny, iz),
                    pt(ix, ny, iz + 1),
                    pt(ix + 1, ny, iz + 1),
                    pt(ix + 1, ny, iz),
                ]);
                owner.push(cell(ix, ny - 1, iz));
            }
        }
        boundary_patches.insert(
            "top".to_string(),
            BoundaryPatch {
                name: "top".to_string(),
                patch_type: "patch".to_string(),
                start_face: top_start,
                num_faces: nx * nz,
            },
        );

        // "back" (z = 0)
        let back_start = faces.len();
        for iy in 0..ny {
            for ix in 0..nx {
                faces.push(vec![
                    pt(ix, iy, 0),
                    pt(ix, iy + 1, 0),
                    pt(ix + 1, iy + 1, 0),
                    pt(ix + 1, iy, 0),
                ]);
                owner.push(cell(ix, iy, 0));
            }
        }
        boundary_patches.insert(
            "back".to_string(),
            BoundaryPatch {
                name: "back".to_string(),
                patch_type: "patch".to_string(),
                start_face: back_start,
                num_faces: nx * ny,
            },
        );

        // "front" (z = lz)
        let front_start = faces.len();
        for iy in 0..ny {
            for ix in 0..nx {
                faces.push(vec![
                    pt(ix, iy, nz),
                    pt(ix + 1, iy, nz),
                    pt(ix + 1, iy + 1, nz),
                    pt(ix, iy + 1, nz),
                ]);
                owner.push(cell(ix, iy, nz - 1));
            }
        }
        boundary_patches.insert(
            "front".to_string(),
            BoundaryPatch {
                name: "front".to_string(),
                patch_type: "patch".to_string(),
                start_face: front_start,
                num_faces: nx * ny,
            },
        );

        Self::from_topology(points, faces, owner, neighbour, boundary_patches)
    }

    /// Reads an OpenFOAM ASCII `polyMesh` directory containing `points`, `faces`, `owner`,
    /// `neighbour`, and `boundary`.
    pub fn from_openfoam_polymesh(dir: &Path) -> KernelResult<Self> {
        let read_str = |name: &str| -> KernelResult<String> {
            let p = dir.join(name);
            fs::read_to_string(&p).map_err(|e| {
                fvm_error(
                    "FVM_IO_ERROR",
                    format!("Failed to read OpenFOAM polyMesh file '{}': {e}", p.display()),
                )
            })
        };

        let points = parse_openfoam_points(&read_str("points")?)?;
        let faces = parse_openfoam_faces(&read_str("faces")?)?;
        let owner = parse_openfoam_label_list(&read_str("owner")?, "owner")?;
        let neighbour = parse_openfoam_label_list(&read_str("neighbour")?, "neighbour")?;
        let boundary_patches = parse_openfoam_boundary(&read_str("boundary")?)?;

        Self::from_topology(points, faces, owner, neighbour, boundary_patches)
    }

    /// Generates an OpenFOAM-compatible structured 2D sheared/non-orthogonal mesh on
    /// Writes this mesh as a standard OpenFOAM ASCII `polyMesh` directory (`points`, `faces`,
    /// `owner`, `neighbour`, `boundary`).
    pub fn write_openfoam_polymesh(&self, dir: &Path) -> KernelResult<()> {
        fs::create_dir_all(dir).map_err(|e| {
            fvm_error(
                "FVM_IO_ERROR",
                format!("Failed to create polyMesh directory '{}': {e}", dir.display()),
            )
        })?;

        let header = |class: &str, object: &str| -> String {
            format!(
                "/*--------------------------------*- C++ -*----------------------------------*\\\n\
                 | =========                 |                                                 |\n\
                 | \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |\n\
                 \\*---------------------------------------------------------------------------*/\n\
                 FoamFile\n{{\n    version     2.0;\n    format      ascii;\n    class       {class};\n    object      {object};\n}}\n\n"
            )
        };

        // points
        let mut pts_s = header("vectorField", "points");
        pts_s.push_str(&format!("{}\n(\n", self.points.len()));
        for p in &self.points {
            pts_s.push_str(&format!("({:.17e} {:.17e} {:.17e})\n", p[0], p[1], p[2]));
        }
        pts_s.push_str(")\n");
        write_text(&dir.join("points"), &pts_s)?;

        // faces
        let mut faces_s = header("faceList", "faces");
        faces_s.push_str(&format!("{}\n(\n", self.faces.len()));
        for f in &self.faces {
            faces_s.push_str(&format!("{}(", f.len()));
            for (k, &vid) in f.iter().enumerate() {
                if k > 0 {
                    faces_s.push(' ');
                }
                faces_s.push_str(&vid.to_string());
            }
            faces_s.push_str(")\n");
        }
        faces_s.push_str(")\n");
        write_text(&dir.join("faces"), &faces_s)?;

        // owner
        let mut own_s = header("labelList", "owner");
        own_s.push_str(&format!("{}\n(\n", self.owner.len()));
        for &c in &self.owner {
            own_s.push_str(&format!("{c}\n"));
        }
        own_s.push_str(")\n");
        write_text(&dir.join("owner"), &own_s)?;

        // neighbour
        let mut nbr_s = header("labelList", "neighbour");
        nbr_s.push_str(&format!("{}\n(\n", self.neighbour.len()));
        for &c in &self.neighbour {
            nbr_s.push_str(&format!("{c}\n"));
        }
        nbr_s.push_str(")\n");
        write_text(&dir.join("neighbour"), &nbr_s)?;

        // boundary (ordered by start_face)
        let mut ordered_patches: Vec<&BoundaryPatch> = self.boundary_patches.values().collect();
        ordered_patches.sort_by_key(|p| p.start_face);
        let mut bnd_s = header("polyBoundaryMesh", "boundary");
        bnd_s.push_str(&format!("{}\n(\n", ordered_patches.len()));
        for p in ordered_patches {
            bnd_s.push_str(&format!(
                "    {}\n    {{\n        type            {};\n        nFaces          {};\n        startFace       {};\n    }}\n",
                p.name, p.patch_type, p.num_faces, p.start_face
            ));
        }
        bnd_s.push_str(")\n");
        write_text(&dir.join("boundary"), &bnd_s)?;

        Ok(())
    }

    pub fn num_cells(&self) -> usize {
        self.num_cells
    }

    pub fn num_faces(&self) -> usize {
        self.faces.len()
    }

    pub fn num_internal_faces(&self) -> usize {
        self.neighbour.len()
    }

    pub fn num_boundary_faces(&self) -> usize {
        self.faces.len() - self.neighbour.len()
    }

    pub fn estimated_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.points.len() * std::mem::size_of::<[f64; 3]>()
            + self.faces.len() * 64
            + (self.owner.len() + self.neighbour.len()) * std::mem::size_of::<usize>()
            + self.num_cells * (std::mem::size_of::<f64>() + std::mem::size_of::<[f64; 3]>())
            + self.faces.len() * (std::mem::size_of::<f64>() + 2 * std::mem::size_of::<[f64; 3]>())
    }
}

fn write_text(path: &Path, content: &str) -> KernelResult<()> {
    fs::write(path, content).map_err(|e| {
        fvm_error(
            "FVM_IO_ERROR",
            format!("Failed to write OpenFOAM file '{}': {e}", path.display()),
        )
    })
}

// ============================================================================
// OpenFOAM ASCII polyMesh Parser Helpers
// ============================================================================

/// Strips C/C++ style comments (`/* ... */`, `// ...`) and the `FoamFile { ... }` dictionary.
pub(crate) fn strip_openfoam_comments_and_header(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let len = bytes.len();
    let mut no_comments = String::with_capacity(len);
    let mut i = 0usize;
    while i < len {
        if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            no_comments.push(' ');
        } else if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            no_comments.push('\n');
        } else {
            no_comments.push(bytes[i] as char);
            i += 1;
        }
    }

    // Remove FoamFile { ... } header block if present.
    if let Some(pos) = no_comments.find("FoamFile") {
        let rest = &no_comments[pos + "FoamFile".len()..];
        if let Some(open_rel) = rest.find('{') {
            let mut depth = 0usize;
            let mut end_rel = None;
            for (idx, ch) in rest[open_rel..].char_indices() {
                match ch {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            end_rel = Some(open_rel + idx + 1);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(er) = end_rel {
                let mut out = String::with_capacity(no_comments.len());
                out.push_str(&no_comments[..pos]);
                out.push(' ');
                out.push_str(&rest[er..]);
                return out;
            }
        }
    }

    no_comments
}

struct FoamCursor<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> FoamCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            src: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8, context: &str) -> KernelResult<()> {
        self.skip_ws();
        match self.src.get(self.pos).copied() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "OpenFOAM {context}: expected '{}', found {:?}",
                    expected as char,
                    other.map(|c| c as char)
                ),
            )),
        }
    }

    fn next_token(&mut self) -> Option<&'a str> {
        self.skip_ws();
        if self.pos >= self.src.len() {
            return None;
        }
        let b = self.src[self.pos];
        if matches!(b, b'(' | b')' | b'{' | b'}' | b';') {
            let start = self.pos;
            self.pos += 1;
            return std::str::from_utf8(&self.src[start..self.pos]).ok();
        }
        let start = self.pos;
        while self.pos < self.src.len() {
            let c = self.src[self.pos];
            if c.is_ascii_whitespace() || matches!(c, b'(' | b')' | b'{' | b'}' | b';') {
                break;
            }
            self.pos += 1;
        }
        std::str::from_utf8(&self.src[start..self.pos]).ok()
    }

    fn parse_usize(&mut self, context: &str) -> KernelResult<usize> {
        let tok = self.next_token().ok_or_else(|| {
            fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("OpenFOAM {context}: unexpected EOF expecting integer"),
            )
        })?;
        tok.parse::<usize>().map_err(|_| {
            fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("OpenFOAM {context}: invalid usize token '{tok}'"),
            )
        })
    }

    fn parse_f64(&mut self, context: &str) -> KernelResult<f64> {
        let tok = self.next_token().ok_or_else(|| {
            fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("OpenFOAM {context}: unexpected EOF expecting float"),
            )
        })?;
        tok.parse::<f64>().map_err(|_| {
            fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("OpenFOAM {context}: invalid f64 token '{tok}'"),
            )
        })
    }
}

fn parse_openfoam_points(raw: &str) -> KernelResult<Vec<[f64; 3]>> {
    let clean = strip_openfoam_comments_and_header(raw);
    let mut cur = FoamCursor::new(&clean);
    let count = cur.parse_usize("points")?;
    cur.expect_byte(b'(', "points")?;
    let mut pts = Vec::with_capacity(count);
    for _ in 0..count {
        cur.expect_byte(b'(', "points vector")?;
        let x = cur.parse_f64("points.x")?;
        let y = cur.parse_f64("points.y")?;
        let z = cur.parse_f64("points.z")?;
        cur.expect_byte(b')', "points vector")?;
        pts.push([x, y, z]);
    }
    cur.expect_byte(b')', "points")?;
    Ok(pts)
}

fn parse_openfoam_faces(raw: &str) -> KernelResult<Vec<Vec<usize>>> {
    let clean = strip_openfoam_comments_and_header(raw);
    let mut cur = FoamCursor::new(&clean);
    let count = cur.parse_usize("faces")?;
    cur.expect_byte(b'(', "faces")?;
    let mut faces = Vec::with_capacity(count);
    for _ in 0..count {
        let nv = cur.parse_usize("face vertex count")?;
        cur.expect_byte(b'(', "face vertices")?;
        let mut verts = Vec::with_capacity(nv);
        for _ in 0..nv {
            verts.push(cur.parse_usize("face vertex")?);
        }
        cur.expect_byte(b')', "face vertices")?;
        faces.push(verts);
    }
    cur.expect_byte(b')', "faces")?;
    Ok(faces)
}

fn parse_openfoam_label_list(raw: &str, name: &str) -> KernelResult<Vec<usize>> {
    let clean = strip_openfoam_comments_and_header(raw);
    let mut cur = FoamCursor::new(&clean);
    let count = cur.parse_usize(name)?;
    cur.expect_byte(b'(', name)?;
    let mut labels = Vec::with_capacity(count);
    for _ in 0..count {
        labels.push(cur.parse_usize(name)?);
    }
    cur.expect_byte(b')', name)?;
    Ok(labels)
}

fn parse_openfoam_boundary(raw: &str) -> KernelResult<BTreeMap<String, BoundaryPatch>> {
    let clean = strip_openfoam_comments_and_header(raw);
    let mut cur = FoamCursor::new(&clean);
    let count = cur.parse_usize("boundary")?;
    cur.expect_byte(b'(', "boundary")?;
    let mut patches = BTreeMap::new();

    for _ in 0..count {
        let name = cur
            .next_token()
            .ok_or_else(|| {
                fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "OpenFOAM boundary: unexpected EOF reading patch name",
                )
            })?
            .to_string();
        cur.expect_byte(b'{', "boundary patch")?;
        let mut patch_type = String::from("patch");
        let mut num_faces: Option<usize> = None;
        let mut start_face: Option<usize> = None;

        while let Some(b) = cur.peek() {
            if b == b'}' {
                cur.expect_byte(b'}', "boundary patch")?;
                break;
            }
            let key = cur.next_token().unwrap_or_default();
            match key {
                "type" => {
                    patch_type = cur.next_token().unwrap_or("patch").to_string();
                    cur.expect_byte(b';', "boundary type")?;
                }
                "nFaces" => {
                    num_faces = Some(cur.parse_usize("boundary nFaces")?);
                    cur.expect_byte(b';', "boundary nFaces")?;
                }
                "startFace" => {
                    start_face = Some(cur.parse_usize("boundary startFace")?);
                    cur.expect_byte(b';', "boundary startFace")?;
                }
                _ => {
                    // Skip arbitrary extra OpenFOAM dictionary entries (e.g. `inGroups 1(wall);`).
                    while let Some(tok) = cur.next_token() {
                        if tok == ";" {
                            break;
                        }
                    }
                }
            }
        }

        patches.insert(
            name.clone(),
            BoundaryPatch {
                name,
                patch_type,
                start_face: start_face.ok_or_else(|| {
                    fvm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        "OpenFOAM boundary patch missing 'startFace'",
                    )
                })?,
                num_faces: num_faces.ok_or_else(|| {
                    fvm_error(
                        ErrorCode::INVALID_ARGUMENT,
                        "OpenFOAM boundary patch missing 'nFaces'",
                    )
                })?,
            },
        );
    }
    cur.expect_byte(b')', "boundary")?;
    Ok(patches)
}

// ============================================================================
// 3D Vector & Polygon Geometry Helpers
// ============================================================================

#[inline]
pub(crate) fn vec3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn vec3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn vec3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn vec3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn vec3_norm(a: [f64; 3]) -> f64 {
    vec3_dot(a, a).sqrt()
}

/// Exact area-weighted polygon centroid and area vector via fan triangulation about vertex average.
fn polygon_centroid_and_area(points: &[[f64; 3]], verts: &[usize]) -> ([f64; 3], [f64; 3]) {
    let nv = verts.len();
    let mut avg = [0.0; 3];
    for &v in verts {
        avg = vec3_add(avg, points[v]);
    }
    avg = vec3_scale(avg, 1.0 / (nv as f64));

    let mut total_area_vec = [0.0; 3];
    let mut weighted_center = [0.0; 3];
    let mut total_area_mag = 0.0;

    for i in 0..nv {
        let p0 = points[verts[i]];
        let p1 = points[verts[(i + 1) % nv]];
        let tri_area = vec3_scale(vec3_cross(vec3_sub(p0, avg), vec3_sub(p1, avg)), 0.5);
        let tri_mag = vec3_norm(tri_area);
        let tri_center = vec3_scale(vec3_add(vec3_add(avg, p0), p1), 1.0 / 3.0);
        total_area_vec = vec3_add(total_area_vec, tri_area);
        weighted_center = vec3_add(weighted_center, vec3_scale(tri_center, tri_mag));
        total_area_mag += tri_mag;
    }

    let center = if total_area_mag > 0.0 {
        vec3_scale(weighted_center, 1.0 / total_area_mag)
    } else {
        avg
    };
    (center, total_area_vec)
}

impl FvMesh {
    /// Selects cells whose geometric centers satisfy `pred`, returning an L1 [`EntitySet`].
    pub fn select_cells(&self, pred: &GeometryPredicate) -> KernelResult<EntitySet> {
        select_points(&self.cell_centers, LocationTag::new("Cell"), pred)
    }

    /// Selects faces whose geometric centers satisfy `pred`, returning an L1 [`EntitySet`].
    pub fn select_faces(&self, pred: &GeometryPredicate) -> KernelResult<EntitySet> {
        select_points(&self.face_centers, LocationTag::new("Face"), pred)
    }

    /// Integrates a cell-centered scalar field over a selected subdomain `domain`:
    /// `\int_\Omega \phi \, dV = \sum_{c \in \Omega} V_c \phi_c`.
    pub fn integrate_cells(&self, domain: &EntitySet, cell_values: &[f64]) -> KernelResult<f64> {
        if cell_values.len() != self.num_cells() {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "integrate_cells expected {} values, got {}",
                    self.num_cells(),
                    cell_values.len()
                ),
            ));
        }
        let mut acc = 0.0_f64;
        for &c in domain.as_slice() {
            if c >= self.num_cells() {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Cell index {c} out of bounds (num_cells={})", self.num_cells()),
                ));
            }
            let v = cell_values[c];
            if !v.is_finite() {
                return Err(fvm_error(
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("Non-finite cell value at index {c}"),
                ));
            }
            acc += self.cell_volumes[c] * v;
        }
        Ok(acc)
    }

    /// Integrates a face-centered scalar flux over a selected face set `faces`:
    /// `\int_\Gamma q \, dA = \sum_{f \in \Gamma} |S_f| q_f`.
    pub fn integrate_faces(&self, faces: &EntitySet, face_values: &[f64]) -> KernelResult<f64> {
        if face_values.len() != self.num_faces() {
            return Err(fvm_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "integrate_faces expected {} values, got {}",
                    self.num_faces(),
                    face_values.len()
                ),
            ));
        }
        let mut acc = 0.0_f64;
        for &f in faces.as_slice() {
            if f >= self.num_faces() {
                return Err(fvm_error(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Face index {f} out of bounds (num_faces={})", self.num_faces()),
                ));
            }
            let v = face_values[f];
            if !v.is_finite() {
                return Err(fvm_error(
                    ErrorCode::NUMERICAL_FAILURE,
                    format!("Non-finite face value at index {f}"),
                ));
            }
            acc += self.face_area_mags[f] * v;
        }
        Ok(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn structured_2d_geometry_and_csr_graph_sparsity() {
        let mesh = FvMesh::structured_2d(2.0, 1.0, 4, 2, 0.5).unwrap();
        assert_eq!(mesh.num_cells(), 8);
        assert_eq!(mesh.num_internal_faces(), 3 * 2 + 4);
        for &v in &mesh.cell_volumes {
            assert!((v - 0.5 * 0.5 * 0.5).abs() < 1e-14);
        }
        assert_eq!(mesh.cell_graph.neighbors(0), &[1, 4]);
        let pat = mesh.cell_graph.to_sparsity_pattern_with_diagonal().unwrap();
        assert_eq!(pat.nrows(), 8);
        assert_eq!(pat.ncols(), 8);
        assert_eq!(pat.nnz(), 8 + 2 * mesh.num_internal_faces());
    }
}
