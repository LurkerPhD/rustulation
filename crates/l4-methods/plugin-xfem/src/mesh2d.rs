//! General 2D unstructured / mixed background mesh (`Elem2D::Tri3` & `Elem2D::Quad4`)
//! for `plugin-xfem`:
//! - Accepts arbitrary node coordinates and `Tri3` / `Quad4` (or mixed) element connectivity
//!   with holes, notches, curved boundaries, and non-uniform local grading
//! - Preserves full backward compatibility with `Mesh2D::try_new(x_min, x_max, y_min, y_max, nx, ny)`
//! - Exact isoparametric shape functions, physical gradients `J^{-T} grad_xi N`, and Newton inverse
//!   mapping (`Tri3` closed-form barycentric; `Quad4` 2D Newton-Raphson)
//! - Uniform spatial hash grid for fast O(1) point-in-mesh location (`locate_elem`)
//! - General convex polygon clipping (`Cyrus-Beck`) for cut-element sub-triangulation & contact
//! - Built-in unstructured mesh builders: perturbed `Tri3`, mixed `Tri3+Quad4`, and circular-hole plates.

use std::collections::BTreeMap;

use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::level_set::Crack2D;
use crate::quadrature::{dunavant_tri_13, dunavant_tri_7, gauss_legendre_1d, GaussPoint2D};
use crate::xfem_error;

/// Supported 2D low-order linear/bilinear background element types (arbitrary unstructured topology).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Elem2D {
    /// 3-node linear triangle (CCW vertex ordering).
    Tri3([usize; 3]),
    /// 4-node bilinear quadrilateral (CCW vertex ordering).
    Quad4([usize; 4]),
}

impl Elem2D {
    #[inline]
    pub fn nodes(&self) -> &[usize] {
        match self {
            Self::Tri3(n) => n,
            Self::Quad4(n) => n,
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        match self {
            Self::Tri3(_) => 3,
            Self::Quad4(_) => 4,
        }
    }
}

/// Uniform AABB spatial hash grid for fast point-in-element lookup on arbitrary unstructured 2D meshes.
#[derive(Debug, Clone, PartialEq)]
struct SpatialGrid2D {
    x_min: f64,
    y_min: f64,
    inv_dx: f64,
    inv_dy: f64,
    gx: usize,
    gy: usize,
    buckets: Vec<Vec<usize>>,
}

impl SpatialGrid2D {
    fn build(
        nodes: &[[f64; 2]],
        elems: &[Elem2D],
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
    ) -> Self {
        let ne = elems.len().max(1);
        let w = (x_max - x_min).max(1e-12);
        let h = (y_max - y_min).max(1e-12);
        let aspect = (w / h).clamp(0.1, 10.0);
        let target_cells = (ne as f64).max(1.0);
        let gx = ((target_cells * aspect).sqrt().ceil() as usize).clamp(1, 256);
        let gy = ((target_cells / aspect).sqrt().ceil() as usize).clamp(1, 256);
        let inv_dx = (gx as f64) / w;
        let inv_dy = (gy as f64) / h;
        let mut buckets = vec![Vec::new(); gx * gy];
        let pad = 1e-9 * w.max(h);

        for (e, elem) in elems.iter().enumerate() {
            let mut bx0 = f64::INFINITY;
            let mut bx1 = f64::NEG_INFINITY;
            let mut by0 = f64::INFINITY;
            let mut by1 = f64::NEG_INFINITY;
            for &nid in elem.nodes() {
                let p = nodes[nid];
                bx0 = bx0.min(p[0]);
                bx1 = bx1.max(p[0]);
                by0 = by0.min(p[1]);
                by1 = by1.max(p[1]);
            }
            let ix0 = (((bx0 - pad - x_min) * inv_dx).floor() as isize).clamp(0, gx as isize - 1)
                as usize;
            let ix1 = (((bx1 + pad - x_min) * inv_dx).floor() as isize).clamp(0, gx as isize - 1)
                as usize;
            let iy0 = (((by0 - pad - y_min) * inv_dy).floor() as isize).clamp(0, gy as isize - 1)
                as usize;
            let iy1 = (((by1 + pad - y_min) * inv_dy).floor() as isize).clamp(0, gy as isize - 1)
                as usize;
            for iy in iy0..=iy1 {
                for ix in ix0..=ix1 {
                    buckets[iy * gx + ix].push(e);
                }
            }
        }

        Self {
            x_min,
            y_min,
            inv_dx,
            inv_dy,
            gx,
            gy,
            buckets,
        }
    }

    #[inline]
    fn candidates(&self, p: [f64; 2]) -> &[usize] {
        let ix = (((p[0] - self.x_min) * self.inv_dx).floor() as isize)
            .clamp(0, self.gx as isize - 1) as usize;
        let iy = (((p[1] - self.y_min) * self.inv_dy).floor() as isize)
            .clamp(0, self.gy as isize - 1) as usize;
        &self.buckets[iy * self.gx + ix]
    }
}

/// General 2D background mesh supporting arbitrary unstructured or mixed `Tri3` / `Quad4` meshes
/// as well as structured rectangular Quad4 grids (`Mesh2D::try_new`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mesh2D {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    /// Structured grid counts (`> 0` for `try_new`, `0` for general unstructured meshes).
    pub nx: usize,
    pub ny: usize,
    /// Explicit nodal coordinates `[x, y]`.
    pub nodes: Vec<[f64; 2]>,
    /// Explicit element connectivity (`Tri3` and/or `Quad4`, strictly CCW positive area).
    pub elems: Vec<Elem2D>,
    /// Precomputed exact polygon area for each element.
    pub elem_areas: Vec<f64>,
    /// Global characteristic element size `mean(sqrt(area))`.
    pub avg_h: f64,
    #[serde(skip)]
    spatial_grid: Option<SpatialGrid2D>,
}

#[inline]
fn signed_tri_area_2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
}

#[inline]
fn signed_poly_area_2d(pts: &[[f64; 2]]) -> f64 {
    let m = pts.len();
    let mut sum = 0.0;
    for i in 0..m {
        let j = (i + 1) % m;
        sum += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1];
    }
    0.5 * sum
}

impl Mesh2D {
    /// Creates a structured regular 2D Quad4 background mesh on `[x_min, x_max] x [y_min, y_max]`.
    pub fn try_new(
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        nx: usize,
        ny: usize,
    ) -> KernelResult<Self> {
        if nx == 0 || ny == 0 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Mesh2D requires nx >= 1 and ny >= 1",
            ));
        }
        if !x_min.is_finite()
            || !x_max.is_finite()
            || !y_min.is_finite()
            || !y_max.is_finite()
            || x_max <= x_min
            || y_max <= y_min
        {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Mesh2D requires finite bounds with x_max > x_min and y_max > y_min",
            ));
        }

        let hx = (x_max - x_min) / (nx as f64);
        let hy = (y_max - y_min) / (ny as f64);
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
        for iy in 0..=ny {
            let y = y_min + (iy as f64) * hy;
            for ix in 0..=nx {
                let x = x_min + (ix as f64) * hx;
                nodes.push([x, y]);
            }
        }
        let mut elems = Vec::with_capacity(nx * ny);
        for ey in 0..ny {
            for ex in 0..nx {
                let n0 = ey * (nx + 1) + ex;
                let n1 = n0 + 1;
                let n2 = n1 + (nx + 1);
                let n3 = n0 + (nx + 1);
                elems.push(Elem2D::Quad4([n0, n1, n2, n3]));
            }
        }
        let area = hx * hy;
        let elem_areas = vec![area; elems.len()];
        let avg_h = area.sqrt();
        let grid = SpatialGrid2D::build(&nodes, &elems, x_min, x_max, y_min, y_max);

        Ok(Self {
            x_min,
            x_max,
            y_min,
            y_max,
            nx,
            ny,
            nodes,
            elems,
            elem_areas,
            avg_h,
            spatial_grid: Some(grid),
        })
    }

    /// Constructs a general unstructured 2D XFEM mesh from arbitrary nodal coordinates and
    /// `Elem2D::Tri3` / `Elem2D::Quad4` (or mixed) element connectivity.
    ///
    /// Automatically re-orients clockwise elements to counter-clockwise and rejects invalid
    /// node indices, non-finite coordinates, or degenerate/non-convex elements.
    pub fn from_unstructured(
        nodes: Vec<[f64; 2]>,
        mut elems: Vec<Elem2D>,
    ) -> KernelResult<Self> {
        if nodes.len() < 3 || elems.is_empty() {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Unstructured Mesh2D requires >= 3 nodes and >= 1 element",
            ));
        }
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        for &[x, y] in &nodes {
            if !x.is_finite() || !y.is_finite() {
                return Err(xfem_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "Mesh2D node coordinates must be finite",
                ));
            }
            x_min = x_min.min(x);
            x_max = x_max.max(x);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
        }
        if x_max <= x_min || y_max <= y_min {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Mesh2D bounding box must have positive width and height",
            ));
        }

        let nn = nodes.len();
        let mut elem_areas = Vec::with_capacity(elems.len());
        let mut sum_h = 0.0;
        for elem in &mut elems {
            for &nid in elem.nodes() {
                if nid >= nn {
                    return Err(xfem_error(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Mesh2D element references out-of-range node {nid} >= {nn}"),
                    ));
                }
            }
            match elem {
                Elem2D::Tri3(n) => {
                    let mut a = signed_tri_area_2d(nodes[n[0]], nodes[n[1]], nodes[n[2]]);
                    if a < 0.0 {
                        n.swap(1, 2);
                        a = -a;
                    }
                    if a <= 1e-18 {
                        return Err(xfem_error(
                            ErrorCode::INVALID_ARGUMENT,
                            "Mesh2D contains degenerate zero-area Tri3 element",
                        ));
                    }
                    elem_areas.push(a);
                    sum_h += (2.0 * a).sqrt();
                }
                Elem2D::Quad4(n) => {
                    let pts = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
                    let mut a = signed_poly_area_2d(&pts);
                    if a < 0.0 {
                        n.reverse();
                        a = -a;
                    }
                    if a <= 1e-18 {
                        return Err(xfem_error(
                            ErrorCode::INVALID_ARGUMENT,
                            "Mesh2D contains degenerate zero-area Quad4 element",
                        ));
                    }
                    // Verify convexity (all 4 corner cross products positive)
                    let p = [nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]];
                    for k in 0..4 {
                        let a_k = signed_tri_area_2d(p[k], p[(k + 1) % 4], p[(k + 2) % 4]);
                        if a_k <= 1e-18 {
                            return Err(xfem_error(
                                ErrorCode::INVALID_ARGUMENT,
                                "Mesh2D contains non-convex or inverted Quad4 element",
                            ));
                        }
                    }
                    elem_areas.push(a);
                    sum_h += a.sqrt();
                }
            }
        }
        let avg_h = sum_h / (elems.len() as f64);
        let grid = SpatialGrid2D::build(&nodes, &elems, x_min, x_max, y_min, y_max);

        Ok(Self {
            x_min,
            x_max,
            y_min,
            y_max,
            nx: 0,
            ny: 0,
            nodes,
            elems,
            elem_areas,
            avg_h,
            spatial_grid: Some(grid),
        })
    }

    /// Generates an unstructured-topology `Tri3` mesh on `[x_min, x_max] x [y_min, y_max]`
    /// with alternating diagonals and optional deterministic interior vertex perturbation
    /// (`jitter in [0, 0.35]` in units of local cell spacing).
    pub fn unstructured_tri3(
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        nx: usize,
        ny: usize,
        jitter: f64,
    ) -> KernelResult<Self> {
        let base = Self::try_new(x_min, x_max, y_min, y_max, nx, ny)?;
        let hx = base.hx();
        let hy = base.hy();
        let jit = jitter.clamp(0.0, 0.35);
        let mut nodes = base.nodes;
        if jit > 0.0 {
            for iy in 1..ny {
                for ix in 1..nx {
                    let nid = iy * (nx + 1) + ix;
                    let s1 = ((ix * 73 + iy * 151) as f64).sin();
                    let s2 = ((ix * 197 + iy * 59) as f64).cos();
                    nodes[nid][0] += jit * hx * s1;
                    nodes[nid][1] += jit * hy * s2;
                }
            }
        }
        let mut elems = Vec::with_capacity(2 * nx * ny);
        for ey in 0..ny {
            for ex in 0..nx {
                let n0 = ey * (nx + 1) + ex;
                let n1 = n0 + 1;
                let n2 = n1 + (nx + 1);
                let n3 = n0 + (nx + 1);
                if (ex + ey) % 2 == 0 {
                    elems.push(Elem2D::Tri3([n0, n1, n2]));
                    elems.push(Elem2D::Tri3([n0, n2, n3]));
                } else {
                    elems.push(Elem2D::Tri3([n0, n1, n3]));
                    elems.push(Elem2D::Tri3([n1, n2, n3]));
                }
            }
        }
        Self::from_unstructured(nodes, elems)
    }

    /// Generates a mixed `Tri3` + `Quad4` unstructured mesh with interior perturbation, proving
    /// seamless hybrid element support across crack interfaces.
    pub fn mixed_tri_quad_plate(
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        nx: usize,
        ny: usize,
        jitter: f64,
    ) -> KernelResult<Self> {
        let base = Self::try_new(x_min, x_max, y_min, y_max, nx, ny)?;
        let hx = base.hx();
        let hy = base.hy();
        let jit = jitter.clamp(0.0, 0.25);
        let mut nodes = base.nodes;
        if jit > 0.0 {
            for iy in 1..ny {
                for ix in 1..nx {
                    let nid = iy * (nx + 1) + ix;
                    let s1 = ((ix * 47 + iy * 113) as f64).sin();
                    let s2 = ((ix * 131 + iy * 83) as f64).cos();
                    nodes[nid][0] += jit * hx * s1;
                    nodes[nid][1] += jit * hy * s2;
                }
            }
        }
        let mut elems = Vec::with_capacity(2 * nx * ny);
        for ey in 0..ny {
            for ex in 0..nx {
                let n0 = ey * (nx + 1) + ex;
                let n1 = n0 + 1;
                let n2 = n1 + (nx + 1);
                let n3 = n0 + (nx + 1);
                if (ex + ey) % 3 == 0 {
                    elems.push(Elem2D::Tri3([n0, n1, n2]));
                    elems.push(Elem2D::Tri3([n0, n2, n3]));
                } else {
                    elems.push(Elem2D::Quad4([n0, n1, n2, n3]));
                }
            }
        }
        Self::from_unstructured(nodes, elems)
    }

    /// Generates a genuinely non-convex 2D rectangular plate `[0, width] x [0, height]` with an
    /// interior circular hole `(hole_center, hole_radius)` using a body-fitted radial O-grid
    /// (`Quad4` or split `Tri3`) with smooth grading around the hole!
    pub fn plate_with_hole(
        width: f64,
        height: f64,
        hole_center: [f64; 2],
        hole_radius: f64,
        n_radial: usize,
        n_per_side: usize,
        as_triangles: bool,
    ) -> KernelResult<Self> {
        if n_radial < 2 || n_per_side < 4 || hole_radius <= 0.0 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "plate_with_hole requires n_radial >= 2, n_per_side >= 4, hole_radius > 0",
            ));
        }
        let [cx, cy] = hole_center;
        if cx - hole_radius <= 0.0
            || cx + hole_radius >= width
            || cy - hole_radius <= 0.0
            || cy + hole_radius >= height
        {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Hole must lie strictly inside [0, width] x [0, height]",
            ));
        }

        // Build closed outer perimeter with `4 * n_per_side` evenly spaced nodes on each side
        // starting from bottom-right corner moving CCW: right -> top -> left -> bottom.
        let n_theta = 4 * n_per_side;
        let mut outer = Vec::with_capacity(n_theta);
        for k in 0..n_per_side {
            let t = (k as f64) / (n_per_side as f64);
            outer.push([width, t * height]);
        }
        for k in 0..n_per_side {
            let t = (k as f64) / (n_per_side as f64);
            outer.push([width * (1.0 - t), height]);
        }
        for k in 0..n_per_side {
            let t = (k as f64) / (n_per_side as f64);
            outer.push([0.0, height * (1.0 - t)]);
        }
        for k in 0..n_per_side {
            let t = (k as f64) / (n_per_side as f64);
            outer.push([width * t, 0.0]);
        }

        // Map each outer boundary point onto the hole circle along the exact radial ray from `hole_center`!
        let mut inner = Vec::with_capacity(n_theta);
        for &po in &outer {
            let dx = po[0] - cx;
            let dy = po[1] - cy;
            let r = dx.hypot(dy);
            inner.push([cx + hole_radius * dx / r, cy + hole_radius * dy / r]);
        }

        // Radial layers `ir = 0..=n_radial` from hole (`ir = 0`) to outer rectangle (`ir = n_radial`)
        let mut nodes = Vec::with_capacity((n_radial + 1) * n_theta);
        for ir in 0..=n_radial {
            let u = (ir as f64) / (n_radial as f64);
            // Mild clustering near the hole for accurate stress concentration
            let s = 0.65 * u + 0.35 * u * u;
            for it in 0..n_theta {
                let x = inner[it][0] * (1.0 - s) + outer[it][0] * s;
                let y = inner[it][1] * (1.0 - s) + outer[it][1] * s;
                nodes.push([x, y]);
            }
        }

        let mut elems = Vec::with_capacity(n_radial * n_theta * if as_triangles { 2 } else { 1 });
        for ir in 0..n_radial {
            for it in 0..n_theta {
                let it_next = (it + 1) % n_theta;
                let n0 = ir * n_theta + it;
                let n1 = (ir + 1) * n_theta + it;
                let n2 = (ir + 1) * n_theta + it_next;
                let n3 = ir * n_theta + it_next;
                if as_triangles {
                    if (ir + it) % 2 == 0 {
                        elems.push(Elem2D::Tri3([n0, n1, n2]));
                        elems.push(Elem2D::Tri3([n0, n2, n3]));
                    } else {
                        elems.push(Elem2D::Tri3([n0, n1, n3]));
                        elems.push(Elem2D::Tri3([n1, n2, n3]));
                    }
                } else {
                    elems.push(Elem2D::Quad4([n0, n1, n2, n3]));
                }
            }
        }
        Self::from_unstructured(nodes, elems)
    }

    #[inline]
    pub fn is_structured(&self) -> bool {
        self.nx > 0 && self.ny > 0 && self.elems.len() == self.nx * self.ny
    }

    pub fn width(&self) -> f64 {
        self.x_max - self.x_min
    }

    pub fn height(&self) -> f64 {
        self.y_max - self.y_min
    }

    pub fn hx(&self) -> f64 {
        if self.nx > 0 {
            self.width() / (self.nx as f64)
        } else {
            self.avg_h
        }
    }

    pub fn hy(&self) -> f64 {
        if self.ny > 0 {
            self.height() / (self.ny as f64)
        } else {
            self.avg_h
        }
    }

    #[inline]
    pub fn h_char(&self) -> f64 {
        self.avg_h
    }

    /// Local characteristic element size `sqrt(area)` at physical point `p` (falls back to `h_char()`).
    pub fn local_h_at(&self, p: [f64; 2]) -> f64 {
        if let Some(e) = self.locate_elem(p) {
            let a = self.elem_areas[e];
            match self.elems[e] {
                Elem2D::Tri3(_) => (2.0 * a).sqrt(),
                Elem2D::Quad4(_) => a.sqrt(),
            }
        } else {
            self.avg_h
        }
    }

    pub fn num_nodes_x(&self) -> usize {
        self.nx + 1
    }

    pub fn num_nodes_y(&self) -> usize {
        self.ny + 1
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn num_elems(&self) -> usize {
        self.elems.len()
    }

    /// Legacy structured grid node lookup (valid when `is_structured()`).
    #[inline]
    pub fn node_id(&self, ix: usize, iy: usize) -> usize {
        iy * (self.nx + 1) + ix
    }

    #[inline]
    pub fn elem_id(&self, ex: usize, ey: usize) -> usize {
        ey * self.nx + ex
    }

    #[inline]
    pub fn elem_ij(&self, elem: usize) -> (usize, usize) {
        (elem % self.nx, elem / self.nx)
    }

    #[inline]
    pub fn node_coords(&self, node: usize) -> [f64; 2] {
        self.nodes[node]
    }

    /// Returns the slice of node indices for element `elem` (length 3 for `Tri3`, 4 for `Quad4`).
    #[inline]
    pub fn elem_nodes_slice(&self, elem: usize) -> &[usize] {
        self.elems[elem].nodes()
    }

    /// Legacy 4-node array getter for Quad4 callers (pads `Tri3` last entry with node 2).
    #[inline]
    pub fn elem_nodes(&self, elem: usize) -> [usize; 4] {
        match self.elems[elem] {
            Elem2D::Quad4(n) => n,
            Elem2D::Tri3([a, b, c]) => [a, b, c, c],
        }
    }

    /// Returns stack-allocated polygon vertices `(verts, count)` (`count` = 3 or 4).
    #[inline]
    pub fn elem_polygon(&self, elem: usize) -> ([[f64; 2]; 4], usize) {
        match self.elems[elem] {
            Elem2D::Tri3([a, b, c]) => ([self.nodes[a], self.nodes[b], self.nodes[c], [0.0; 2]], 3),
            Elem2D::Quad4([a, b, c, d]) => (
                [self.nodes[a], self.nodes[b], self.nodes[c], self.nodes[d]],
                4,
            ),
        }
    }

    /// Element axis-aligned bounding box `[x0, x1, y0, y1]`.
    #[inline]
    pub fn elem_bounds(&self, elem: usize) -> [f64; 4] {
        let mut x0 = f64::INFINITY;
        let mut x1 = f64::NEG_INFINITY;
        let mut y0 = f64::INFINITY;
        let mut y1 = f64::NEG_INFINITY;
        for &nid in self.elems[elem].nodes() {
            let p = self.nodes[nid];
            x0 = x0.min(p[0]);
            x1 = x1.max(p[0]);
            y0 = y0.min(p[1]);
            y1 = y1.max(p[1]);
        }
        [x0, x1, y0, y1]
    }

    /// Element centroid `[cx, cy]`.
    #[inline]
    pub fn elem_centroid(&self, elem: usize) -> [f64; 2] {
        let ns = self.elems[elem].nodes();
        let inv = 1.0 / (ns.len() as f64);
        let mut cx = 0.0;
        let mut cy = 0.0;
        for &nid in ns {
            cx += self.nodes[nid][0];
            cy += self.nodes[nid][1];
        }
        [cx * inv, cy * inv]
    }

    /// Element area.
    #[inline]
    pub fn elem_area(&self, elem: usize) -> f64 {
        self.elem_areas[elem]
    }

    /// Legacy 4-corner getter (for Quad4 callers).
    #[inline]
    pub fn elem_corners(&self, elem: usize) -> [[f64; 2]; 4] {
        let (verts, count) = self.elem_polygon(elem);
        if count == 4 {
            verts
        } else {
            [verts[0], verts[1], verts[2], verts[2]]
        }
    }

    /// Finds the node closest to physical point `target`.
    pub fn nearest_node(&self, target: [f64; 2]) -> usize {
        let mut best_id = 0usize;
        let mut best_d2 = f64::INFINITY;
        for (i, &p) in self.nodes.iter().enumerate() {
            let d2 = (p[0] - target[0]).powi(2) + (p[1] - target[1]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_id = i;
            }
        }
        best_id
    }

    /// Returns all directed boundary edges `[n0, n1]` (exterior and interior holes) that belong
    /// to exactly one element.
    pub fn boundary_edges(&self) -> Vec<[usize; 2]> {
        let mut counts: BTreeMap<(usize, usize), (usize, [usize; 2])> = BTreeMap::new();
        for elem in &self.elems {
            let ns = elem.nodes();
            let m = ns.len();
            for k in 0..m {
                let a = ns[k];
                let b = ns[(k + 1) % m];
                let key = if a < b { (a, b) } else { (b, a) };
                counts
                    .entry(key)
                    .and_modify(|e| e.0 += 1)
                    .or_insert((1, [a, b]));
            }
        }
        counts
            .into_values()
            .filter_map(|(c, edge)| if c == 1 { Some(edge) } else { None })
            .collect()
    }

    /// Exact point-in-element test for `Tri3` or `Quad4` (returns `Some([xi, eta])` if inside).
    pub fn point_in_elem_ref(&self, elem: usize, p: [f64; 2], tol: f64) -> Option<[f64; 2]> {
        match self.elems[elem] {
            Elem2D::Tri3([n0, n1, n2]) => {
                let a = self.nodes[n0];
                let b = self.nodes[n1];
                let c = self.nodes[n2];
                let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
                if det.abs() <= 1e-24 {
                    return None;
                }
                let r = ((p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1])) / det;
                let s = ((b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])) / det;
                if r >= -tol && s >= -tol && (r + s) <= 1.0 + tol {
                    Some([r, s])
                } else {
                    None
                }
            }
            Elem2D::Quad4([n0, n1, n2, n3]) => {
                let pts = [
                    self.nodes[n0],
                    self.nodes[n1],
                    self.nodes[n2],
                    self.nodes[n3],
                ];
                let mut x0 = pts[0][0];
                let mut x1 = pts[0][0];
                let mut y0 = pts[0][1];
                let mut y1 = pts[0][1];
                for pt in &pts[1..] {
                    x0 = x0.min(pt[0]);
                    x1 = x1.max(pt[0]);
                    y0 = y0.min(pt[1]);
                    y1 = y1.max(pt[1]);
                }
                let pad = tol * (x1 - x0).max(y1 - y0).max(1e-12);
                if p[0] < x0 - pad || p[0] > x1 + pad || p[1] < y0 - pad || p[1] > y1 + pad {
                    return None;
                }
                let [xi, eta] = quad4_physical_to_ref(&pts, p);
                if xi.abs() <= 1.0 + tol && eta.abs() <= 1.0 + tol {
                    Some([xi, eta])
                } else {
                    None
                }
            }
        }
    }

    /// Finds the element containing physical point `p` (returns `None` outside domain or inside holes).
    pub fn locate_elem(&self, p: [f64; 2]) -> Option<usize> {
        let eps_box = 1e-10 * self.avg_h;
        if p[0] < self.x_min - eps_box
            || p[0] > self.x_max + eps_box
            || p[1] < self.y_min - eps_box
            || p[1] > self.y_max + eps_box
        {
            return None;
        }
        if self.is_structured() {
            let ex = (((p[0] - self.x_min) / self.hx()).floor() as isize)
                .clamp(0, (self.nx as isize) - 1) as usize;
            let ey = (((p[1] - self.y_min) / self.hy()).floor() as isize)
                .clamp(0, (self.ny as isize) - 1) as usize;
            return Some(self.elem_id(ex, ey));
        }

        let tol = 1e-7;
        if let Some(ref grid) = self.spatial_grid {
            for &e in grid.candidates(p) {
                if self.point_in_elem_ref(e, p, tol).is_some() {
                    return Some(e);
                }
            }
            // Relaxed fallback for boundary points sitting on cell seams
            for &e in grid.candidates(p) {
                if self.point_in_elem_ref(e, p, 1e-4).is_some() {
                    return Some(e);
                }
            }
            return None;
        }

        for e in 0..self.elems.len() {
            if self.point_in_elem_ref(e, p, tol).is_some() {
                return Some(e);
            }
        }
        None
    }

    /// Maps physical point `p` inside `elem` to reference coordinates:
    /// - `Tri3`: `(r, s)` with `N = [1-r-s, r, s]`
    /// - `Quad4`: `(xi, eta) in [-1, 1]^2` via exact isoparametric Newton inverse.
    #[inline]
    pub fn physical_to_ref(&self, elem: usize, p: [f64; 2]) -> [f64; 2] {
        match self.elems[elem] {
            Elem2D::Tri3([n0, n1, n2]) => {
                let a = self.nodes[n0];
                let b = self.nodes[n1];
                let c = self.nodes[n2];
                let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
                let r = ((p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1])) / det;
                let s = ((b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1])) / det;
                [r, s]
            }
            Elem2D::Quad4([n0, n1, n2, n3]) => {
                if self.is_structured() {
                    let [x0, x1, y0, y1] = self.elem_bounds(elem);
                    return [
                        2.0 * (p[0] - x0) / (x1 - x0) - 1.0,
                        2.0 * (p[1] - y0) / (y1 - y0) - 1.0,
                    ];
                }
                let pts = [
                    self.nodes[n0],
                    self.nodes[n1],
                    self.nodes[n2],
                    self.nodes[n3],
                ];
                quad4_physical_to_ref(&pts, p)
            }
        }
    }

    /// Evaluates shape functions `N_a(pos)` and physical gradients `[dN_a/dx, dN_a/dy]`
    /// for any `Tri3` or arbitrarily distorted `Quad4` element at physical point `pos`.
    /// Returns `(n_vals, dn_dx_dy, num_nodes)`.
    #[inline]
    pub fn eval_shape_and_grad(
        &self,
        elem: usize,
        pos: [f64; 2],
    ) -> ([f64; 4], [[f64; 2]; 4], usize) {
        match self.elems[elem] {
            Elem2D::Tri3([n0, n1, n2]) => {
                let a = self.nodes[n0];
                let b = self.nodes[n1];
                let c = self.nodes[n2];
                let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
                let inv_det = 1.0 / det;
                let r = ((pos[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (pos[1] - a[1]))
                    * inv_det;
                let s = ((b[0] - a[0]) * (pos[1] - a[1]) - (pos[0] - a[0]) * (b[1] - a[1]))
                    * inv_det;
                let n = [1.0 - r - s, r, s, 0.0];
                let dn = [
                    [(b[1] - c[1]) * inv_det, (c[0] - b[0]) * inv_det],
                    [(c[1] - a[1]) * inv_det, (a[0] - c[0]) * inv_det],
                    [(a[1] - b[1]) * inv_det, (b[0] - a[0]) * inv_det],
                    [0.0, 0.0],
                ];
                (n, dn, 3)
            }
            Elem2D::Quad4([n0, n1, n2, n3]) => {
                let pts = [
                    self.nodes[n0],
                    self.nodes[n1],
                    self.nodes[n2],
                    self.nodes[n3],
                ];
                let [xi, eta] = if self.is_structured() {
                    let x0 = pts[0][0];
                    let x1 = pts[1][0];
                    let y0 = pts[0][1];
                    let y1 = pts[3][1];
                    [
                        2.0 * (pos[0] - x0) / (x1 - x0) - 1.0,
                        2.0 * (pos[1] - y0) / (y1 - y0) - 1.0,
                    ]
                } else {
                    quad4_physical_to_ref(&pts, pos)
                };
                let (n, dn, _) = quad4_isoparametric_shape_grad(&pts, xi, eta);
                (n, dn, 4)
            }
        }
    }

    /// Generates exact physical Gauss quadrature points for an uncut `Tri3` or `Quad4` element.
    /// `quad_order_1d` is `2` for Standard elements and `5` for Blending / M-integral elements.
    pub fn uncut_quadrature_2d(&self, elem: usize, quad_order_1d: usize) -> Vec<GaussPoint2D> {
        match self.elems[elem] {
            Elem2D::Tri3([n0, n1, n2]) => {
                let a = self.nodes[n0];
                let b = self.nodes[n1];
                let c = self.nodes[n2];
                let area = self.elem_areas[elem];
                let rule = if quad_order_1d <= 2 {
                    dunavant_tri_7()
                } else {
                    dunavant_tri_13()
                };
                let mut pts = Vec::with_capacity(rule.len());
                for &(l1, l2, l3, w) in rule {
                    pts.push(GaussPoint2D {
                        x: l1 * a[0] + l2 * b[0] + l3 * c[0],
                        y: l1 * a[1] + l2 * b[1] + l3 * c[1],
                        weight: w * area,
                        side: 0,
                    });
                }
                pts
            }
            Elem2D::Quad4([n0, n1, n2, n3]) => {
                let pts_c = [
                    self.nodes[n0],
                    self.nodes[n1],
                    self.nodes[n2],
                    self.nodes[n3],
                ];
                let gl = gauss_legendre_1d(quad_order_1d);
                let mut pts = Vec::with_capacity(gl.len() * gl.len());
                for &(eta, wy) in gl {
                    for &(xi, wx) in gl {
                        let (n, _, det_j) = quad4_isoparametric_shape_grad(&pts_c, xi, eta);
                        let x = n[0] * pts_c[0][0]
                            + n[1] * pts_c[1][0]
                            + n[2] * pts_c[2][0]
                            + n[3] * pts_c[3][0];
                        let y = n[0] * pts_c[0][1]
                            + n[1] * pts_c[1][1]
                            + n[2] * pts_c[2][1]
                            + n[3] * pts_c[3][1];
                        pts.push(GaussPoint2D {
                            x,
                            y,
                            weight: wx * wy * det_j.abs(),
                            side: 0,
                        });
                    }
                }
                pts
            }
        }
    }
}

/// Evaluates general isoparametric Quad4 shape functions, physical gradients `[dN/dx, dN/dy]`,
/// and Jacobian determinant `det(J)` at reference coordinates `(xi, eta)`.
#[inline]
pub fn quad4_isoparametric_shape_grad(
    corners: &[[f64; 2]; 4],
    xi: f64,
    eta: f64,
) -> ([f64; 4], [[f64; 2]; 4], f64) {
    let n = [
        0.25 * (1.0 - xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 + eta),
        0.25 * (1.0 - xi) * (1.0 + eta),
    ];
    let dn_dxi = [
        -0.25 * (1.0 - eta),
        0.25 * (1.0 - eta),
        0.25 * (1.0 + eta),
        -0.25 * (1.0 + eta),
    ];
    let dn_deta = [
        -0.25 * (1.0 - xi),
        -0.25 * (1.0 + xi),
        0.25 * (1.0 + xi),
        0.25 * (1.0 - xi),
    ];

    let mut j00 = 0.0;
    let mut j01 = 0.0;
    let mut j10 = 0.0;
    let mut j11 = 0.0;
    for a in 0..4 {
        j00 += dn_dxi[a] * corners[a][0];
        j01 += dn_deta[a] * corners[a][0];
        j10 += dn_dxi[a] * corners[a][1];
        j11 += dn_deta[a] * corners[a][1];
    }
    let det = j00 * j11 - j01 * j10;
    let inv_det = 1.0 / det;

    let mut dn = [[0.0; 2]; 4];
    for a in 0..4 {
        dn[a][0] = (j11 * dn_dxi[a] - j10 * dn_deta[a]) * inv_det;
        dn[a][1] = (-j01 * dn_dxi[a] + j00 * dn_deta[a]) * inv_det;
    }
    (n, dn, det)
}

/// Exact 2D Newton-Raphson inverse isoparametric mapping `p -> (xi, eta)` for an arbitrary
/// convex `Quad4` element (1 step for parallelograms/rectangles, <= 6 steps for distorted quads).
#[inline]
pub fn quad4_physical_to_ref(corners: &[[f64; 2]; 4], p: [f64; 2]) -> [f64; 2] {
    let mut xi = 0.0_f64;
    let mut eta = 0.0_f64;
    for _ in 0..10 {
        let n = [
            0.25 * (1.0 - xi) * (1.0 - eta),
            0.25 * (1.0 + xi) * (1.0 - eta),
            0.25 * (1.0 + xi) * (1.0 + eta),
            0.25 * (1.0 - xi) * (1.0 + eta),
        ];
        let x = n[0] * corners[0][0]
            + n[1] * corners[1][0]
            + n[2] * corners[2][0]
            + n[3] * corners[3][0];
        let y = n[0] * corners[0][1]
            + n[1] * corners[1][1]
            + n[2] * corners[2][1]
            + n[3] * corners[3][1];
        let rx = p[0] - x;
        let ry = p[1] - y;
        if rx * rx + ry * ry < 1e-26 {
            break;
        }
        let dn_dxi = [
            -0.25 * (1.0 - eta),
            0.25 * (1.0 - eta),
            0.25 * (1.0 + eta),
            -0.25 * (1.0 + eta),
        ];
        let dn_deta = [
            -0.25 * (1.0 - xi),
            -0.25 * (1.0 + xi),
            0.25 * (1.0 + xi),
            0.25 * (1.0 - xi),
        ];
        let mut j00 = 0.0;
        let mut j01 = 0.0;
        let mut j10 = 0.0;
        let mut j11 = 0.0;
        for a in 0..4 {
            j00 += dn_dxi[a] * corners[a][0];
            j01 += dn_deta[a] * corners[a][0];
            j10 += dn_dxi[a] * corners[a][1];
            j11 += dn_deta[a] * corners[a][1];
        }
        let det = j00 * j11 - j01 * j10;
        if det.abs() < 1e-24 {
            break;
        }
        let dxi = (j11 * rx - j01 * ry) / det;
        let deta = (-j10 * rx + j00 * ry) / det;
        xi += dxi;
        eta += deta;
        if dxi * dxi + deta * deta < 1e-26 {
            break;
        }
    }
    [xi, eta]
}

// ================================================================================================
// General Convex Polygon Clipping & Perimeter Helpers (Tri3 + Quad4)
// ================================================================================================

/// Clips line segment `(p0, p1)` against a CCW convex polygon `poly` using Cyrus-Beck.
pub fn clip_segment_to_convex_poly(
    p0: [f64; 2],
    p1: [f64; 2],
    poly: &[[f64; 2]],
) -> Option<([f64; 2], [f64; 2])> {
    let m = poly.len();
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let mut t_enter = 0.0_f64;
    let mut t_exit = 1.0_f64;
    let tol = 1e-12;

    for i in 0..m {
        let a = poly[i];
        let b = poly[(i + 1) % m];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let elen = ex.hypot(ey).max(1e-15);
        // Inward unit normal for CCW edge `a -> b`
        let nx = -ey / elen;
        let ny = ex / elen;
        let num = nx * (p0[0] - a[0]) + ny * (p0[1] - a[1]);
        let den = nx * dx + ny * dy;
        if den.abs() <= 1e-15 {
            if num < -tol {
                return None;
            }
        } else {
            let t = -num / den;
            if den > 0.0 {
                // Entering half-plane
                t_enter = t_enter.max(t);
            } else {
                // Leaving half-plane
                t_exit = t_exit.min(t);
            }
            if t_enter > t_exit + 1e-12 {
                return None;
            }
        }
    }
    let te = t_enter.clamp(0.0, 1.0);
    let tx = t_exit.clamp(0.0, 1.0);
    if tx < te - 1e-12 {
        return None;
    }
    let q0 = [p0[0] + te * dx, p0[1] + te * dy];
    let q1 = [p0[0] + tx * dx, p0[1] + tx * dy];
    Some((q0, q1))
}

/// Clips a piecewise-linear `Crack2D` polyline to an arbitrary CCW convex polygon `poly`
/// (`Tri3` or `Quad4`). Returns ordered polyline vertices inside/on the polygon.
pub fn clip_crack_to_polygon(crack: &Crack2D, poly: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut chain: Vec<[f64; 2]> = Vec::new();
    let tol = 1e-11;
    for seg in crack.points.windows(2) {
        if let Some((q0, q1)) = clip_segment_to_convex_poly(seg[0], seg[1], poly) {
            if (q1[0] - q0[0]).hypot(q1[1] - q0[1]) <= tol {
                continue;
            }
            if let Some(&last) = chain.last() {
                if (last[0] - q0[0]).hypot(last[1] - q0[1]) > tol {
                    chain.push(q0);
                }
            } else {
                chain.push(q0);
            }
            chain.push(q1);
        }
    }
    chain
}

/// Returns true if all points of `chain` lie on a single edge of convex polygon `poly`.
pub fn chain_lies_on_single_poly_edge(chain: &[[f64; 2]], poly: &[[f64; 2]], tol: f64) -> bool {
    if chain.is_empty() {
        return true;
    }
    let m = poly.len();
    for i in 0..m {
        let a = poly[i];
        let b = poly[(i + 1) % m];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let elen = ex.hypot(ey).max(1e-15);
        let all_on = chain.iter().all(|&p| {
            let cross = ((p[0] - a[0]) * ey - (p[1] - a[1]) * ex).abs() / elen;
            cross <= tol
        });
        if all_on {
            return true;
        }
    }
    false
}

/// Maps a boundary point `p` of CCW polygon `poly` (size `m = 3` or `4`) to a perimeter parameter
/// `t in [0, m)`, where edge `k` runs from `poly[k]` (`t = k`) to `poly[(k+1)%m]` (`t = k + 1`).
pub fn polygon_perimeter_param(p: [f64; 2], poly: &[[f64; 2]]) -> f64 {
    let m = poly.len();
    let mut best_dist2 = f64::INFINITY;
    let mut best_param = 0.0_f64;
    for k in 0..m {
        let a = poly[k];
        let b = poly[(k + 1) % m];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let l2 = dx * dx + dy * dy;
        let u = if l2 > 1e-28 {
            (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let qx = a[0] + u * dx;
        let qy = a[1] + u * dy;
        let d2 = (p[0] - qx).powi(2) + (p[1] - qy).powi(2);
        if d2 < best_dist2 {
            best_dist2 = d2;
            best_param = (k as f64) + u;
        }
    }
    best_param
}

/// Collects CCW vertices of `poly` strictly between perimeter parameters `t_start` and `t_end`.
pub fn collect_ccw_polygon_corners(
    poly: &[[f64; 2]],
    t_start: f64,
    t_end: f64,
) -> Vec<[f64; 2]> {
    let m = poly.len();
    let mf = m as f64;
    let eps = 1e-9;
    let mut span = t_end - t_start;
    if span <= 0.0 {
        span += mf;
    }
    let mut out = Vec::new();
    for step in 1..=(2 * m) {
        let corner_k = ((t_start.floor() as isize) + (step as isize)).rem_euclid(m as isize) as usize;
        let mut dt = (corner_k as f64) - t_start;
        while dt <= eps {
            dt += mf;
        }
        if dt < span - eps {
            out.push(poly[corner_k]);
        } else {
            break;
        }
    }
    out
}

/// Intersects a ray `origin + t * dir` (`t >= 0`) from an interior point of CCW convex polygon
/// `poly` with the polygon boundary.
pub fn ray_polygon_exit(origin: [f64; 2], dir: [f64; 2], poly: &[[f64; 2]]) -> [f64; 2] {
    let m = poly.len();
    let mut t_min = f64::INFINITY;
    for k in 0..m {
        let a = poly[k];
        let b = poly[(k + 1) % m];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        // Outward normal for CCW edge `a -> b`: `(ey, -ex)`
        let ox = ey;
        let oy = -ex;
        let den = ox * dir[0] + oy * dir[1];
        if den > 1e-15 {
            let num = ox * (a[0] - origin[0]) + oy * (a[1] - origin[1]);
            let t = num / den;
            if t >= -1e-12 && t < t_min {
                t_min = t;
            }
        }
    }
    let t = if t_min.is_finite() { t_min.max(0.0) } else { 0.0 };
    [origin[0] + t * dir[0], origin[1] + t * dir[1]]
}

/// Returns true if segment `(a, b)` lies on any edge of convex polygon `poly` (used to distinguish
/// primary background element edges from fainter interior sub-triangulation `aux_edges`).
pub fn is_edge_on_polygon_boundary(a: [f64; 2], b: [f64; 2], poly: &[[f64; 2]], tol: f64) -> bool {
    let m = poly.len();
    for k in 0..m {
        let p = poly[k];
        let q = poly[(k + 1) % m];
        let ex = q[0] - p[0];
        let ey = q[1] - p[1];
        let elen = ex.hypot(ey).max(1e-15);
        let da = ((a[0] - p[0]) * ey - (a[1] - p[1]) * ex).abs() / elen;
        let db = ((b[0] - p[0]) * ey - (b[1] - p[1]) * ex).abs() / elen;
        if da <= tol && db <= tol {
            return true;
        }
    }
    false
}
