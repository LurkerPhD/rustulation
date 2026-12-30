//! General 3D unstructured / mixed background mesh (`Elem3D::Tet4` & `Elem3D::Hex8`)
//! for `plugin-xfem`:
//! - Accepts arbitrary 3D node coordinates and `Tet4` / `Hex8` (or mixed) element connectivity
//!   including curved cylinders, holed solids, notched blocks, and non-uniform local grading
//! - Preserves full backward compatibility with `Mesh3D::try_new(lx, ly, lz, nx, ny, nz)`
//! - Exact isoparametric shape functions, physical gradients `J^{-T} grad_xi N`, and inverse
//!   mapping (`Tet4` closed-form barycentric; `Hex8` 3D Newton-Raphson)
//! - Uniform 3D spatial hash grid for fast O(1) point location (`locate_elem`) and AABB queries
//! - Automatic exterior/hole `boundary_faces()` extraction (outward-oriented `Tri3` / `Quad4`)
//! - Built-in 3D unstructured mesh builders: perturbed `Tet4` block, curved `Tet4` cylinder,
//!   and 3D holed `Hex8` solid.

use std::collections::BTreeMap;

use kernel::telemetry::{ErrorCode, KernelResult};
use serde::{Deserialize, Serialize};

use crate::mesh2d::{Elem2D, Mesh2D};
use crate::quadrature::{gauss_legendre_1d, tet_gauss_11, tet_gauss_4, GaussPoint3D};
use crate::xfem_error;

/// Supported 3D low-order linear/trilinear background element types (arbitrary unstructured topology).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Elem3D {
    /// 4-node linear tetrahedron (positive signed volume: `dot(v1-v0, (v2-v0) x (v3-v0)) > 0`).
    Tet4([usize; 4]),
    /// 8-node trilinear hexahedron (standard VTK/FEM node numbering).
    Hex8([usize; 8]),
}

impl Elem3D {
    #[inline]
    pub fn nodes(&self) -> &[usize] {
        match self {
            Self::Tet4(n) => n,
            Self::Hex8(n) => n,
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        match self {
            Self::Tet4(_) => 4,
            Self::Hex8(_) => 8,
        }
    }
}

/// Outward-oriented boundary face on a 3D unstructured mesh (`Tri3` from `Tet4`, `Quad4` from `Hex8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoundaryFace3D {
    Tri3([usize; 3]),
    Quad4([usize; 4]),
}

impl BoundaryFace3D {
    #[inline]
    pub fn nodes(&self) -> &[usize] {
        match self {
            Self::Tri3(n) => n,
            Self::Quad4(n) => n,
        }
    }
}

/// 6 Kuhn tetrahedra partitioning a standard VTK `Hex8` cell without introducing interior nodes.
pub const HEX8_KUHN_TETS: [[usize; 4]; 6] = [
    [0, 1, 2, 6],
    [0, 2, 3, 6],
    [0, 3, 7, 6],
    [0, 7, 4, 6],
    [0, 4, 5, 6],
    [0, 5, 1, 6],
];

/// Outward-oriented faces of a positive-volume `Tet4([0,1,2,3])`.
const TET4_OUTWARD_FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];

/// Outward-oriented faces of a standard VTK `Hex8([0..7])`.
const HEX8_OUTWARD_FACES: [[usize; 4]; 6] = [
    [0, 3, 2, 1], // z-
    [4, 5, 6, 7], // z+
    [0, 1, 5, 4], // y-
    [3, 7, 6, 2], // y+
    [0, 4, 7, 3], // x-
    [1, 2, 6, 5], // x+
];

/// Uniform 3D AABB spatial hash grid for fast point-in-element and AABB overlap queries.
#[derive(Debug, Clone, PartialEq)]
struct SpatialGrid3D {
    x_min: f64,
    y_min: f64,
    z_min: f64,
    inv_dx: f64,
    inv_dy: f64,
    inv_dz: f64,
    gx: usize,
    gy: usize,
    gz: usize,
    buckets: Vec<Vec<usize>>,
}

impl SpatialGrid3D {
    fn build(
        nodes: &[[f64; 3]],
        elems: &[Elem3D],
        bounds: [f64; 6],
    ) -> Self {
        let [x_min, x_max, y_min, y_max, z_min, z_max] = bounds;
        let ne = elems.len().max(1) as f64;
        let wx = (x_max - x_min).max(1e-12);
        let wy = (y_max - y_min).max(1e-12);
        let wz = (z_max - z_min).max(1e-12);
        let vol = (wx * wy * wz).max(1e-36);
        let h_cell = (vol / ne).cbrt().max(1e-12);
        let gx = ((wx / h_cell).ceil() as usize).clamp(1, 64);
        let gy = ((wy / h_cell).ceil() as usize).clamp(1, 64);
        let gz = ((wz / h_cell).ceil() as usize).clamp(1, 64);
        let inv_dx = (gx as f64) / wx;
        let inv_dy = (gy as f64) / wy;
        let inv_dz = (gz as f64) / wz;
        let mut buckets = vec![Vec::new(); gx * gy * gz];
        let pad = 1e-8 * wx.max(wy).max(wz);

        for (e, elem) in elems.iter().enumerate() {
            let mut b0 = [f64::INFINITY; 3];
            let mut b1 = [f64::NEG_INFINITY; 3];
            for &nid in elem.nodes() {
                let p = nodes[nid];
                for k in 0..3 {
                    b0[k] = b0[k].min(p[k]);
                    b1[k] = b1[k].max(p[k]);
                }
            }
            let ix0 = (((b0[0] - pad - x_min) * inv_dx).floor() as isize).clamp(0, gx as isize - 1)
                as usize;
            let ix1 = (((b1[0] + pad - x_min) * inv_dx).floor() as isize).clamp(0, gx as isize - 1)
                as usize;
            let iy0 = (((b0[1] - pad - y_min) * inv_dy).floor() as isize).clamp(0, gy as isize - 1)
                as usize;
            let iy1 = (((b1[1] + pad - y_min) * inv_dy).floor() as isize).clamp(0, gy as isize - 1)
                as usize;
            let iz0 = (((b0[2] - pad - z_min) * inv_dz).floor() as isize).clamp(0, gz as isize - 1)
                as usize;
            let iz1 = (((b1[2] + pad - z_min) * inv_dz).floor() as isize).clamp(0, gz as isize - 1)
                as usize;
            for iy in iy0..=iy1 {
                for ix in ix0..=ix1 {
                    for iz in iz0..=iz1 {
                        buckets[(iy * gx + ix) * gz + iz].push(e);
                    }
                }
            }
        }

        Self {
            x_min,
            y_min,
            z_min,
            inv_dx,
            inv_dy,
            inv_dz,
            gx,
            gy,
            gz,
            buckets,
        }
    }

    #[inline]
    fn candidates(&self, p: [f64; 3]) -> &[usize] {
        let ix = (((p[0] - self.x_min) * self.inv_dx).floor() as isize)
            .clamp(0, self.gx as isize - 1) as usize;
        let iy = (((p[1] - self.y_min) * self.inv_dy).floor() as isize)
            .clamp(0, self.gy as isize - 1) as usize;
        let iz = (((p[2] - self.z_min) * self.inv_dz).floor() as isize)
            .clamp(0, self.gz as isize - 1) as usize;
        &self.buckets[(iy * self.gx + ix) * self.gz + iz]
    }

    fn query_aabb(&self, aabb_min: [f64; 3], aabb_max: [f64; 3]) -> Vec<usize> {
        let ix0 = (((aabb_min[0] - self.x_min) * self.inv_dx).floor() as isize)
            .clamp(0, self.gx as isize - 1) as usize;
        let ix1 = (((aabb_max[0] - self.x_min) * self.inv_dx).floor() as isize)
            .clamp(0, self.gx as isize - 1) as usize;
        let iy0 = (((aabb_min[1] - self.y_min) * self.inv_dy).floor() as isize)
            .clamp(0, self.gy as isize - 1) as usize;
        let iy1 = (((aabb_max[1] - self.y_min) * self.inv_dy).floor() as isize)
            .clamp(0, self.gy as isize - 1) as usize;
        let iz0 = (((aabb_min[2] - self.z_min) * self.inv_dz).floor() as isize)
            .clamp(0, self.gz as isize - 1) as usize;
        let iz1 = (((aabb_max[2] - self.z_min) * self.inv_dz).floor() as isize)
            .clamp(0, self.gz as isize - 1) as usize;
        let mut out = Vec::new();
        for iy in iy0..=iy1 {
            for ix in ix0..=ix1 {
                for iz in iz0..=iz1 {
                    out.extend_from_slice(&self.buckets[(iy * self.gx + ix) * self.gz + iz]);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// General 3D background mesh supporting arbitrary unstructured or mixed `Tet4` / `Hex8` meshes
/// as well as structured rectangular `Hex8` blocks (`Mesh3D::try_new`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mesh3D {
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    /// Structured grid counts (`> 0` for `try_new`, `0` for general unstructured meshes).
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub z_min: f64,
    pub z_max: f64,
    /// Explicit 3D nodal coordinates `[x, y, z]`.
    pub nodes: Vec<[f64; 3]>,
    /// Explicit 3D element connectivity (`Tet4` and/or `Hex8`).
    pub elems: Vec<Elem3D>,
    /// Precomputed element volumes.
    pub elem_vols: Vec<f64>,
    /// Global characteristic element size.
    pub avg_h: f64,
    #[serde(skip)]
    spatial_grid: Option<SpatialGrid3D>,
}

#[inline]
fn signed_tet_vol_3d(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let cx = ac[1] * ad[2] - ac[2] * ad[1];
    let cy = ac[2] * ad[0] - ac[0] * ad[2];
    let cz = ac[0] * ad[1] - ac[1] * ad[0];
    (ab[0] * cx + ab[1] * cy + ab[2] * cz) / 6.0
}

#[inline]
fn inv_3x3(m: [[f64; 3]; 3]) -> Option<([[f64; 3]; 3], f64)> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-26 {
        return None;
    }
    let inv = 1.0 / det;
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    Some((
        [
            [c00 * inv, c10 * inv, c20 * inv],
            [c01 * inv, c11 * inv, c21 * inv],
            [c02 * inv, c12 * inv, c22 * inv],
        ],
        det,
    ))
}

impl Mesh3D {
    /// Creates a structured regular 3D `Hex8` background mesh on `[0, lx] x [0, ly] x [0, lz]`.
    pub fn try_new(
        lx: f64,
        ly: f64,
        lz: f64,
        nx: usize,
        ny: usize,
        nz: usize,
    ) -> KernelResult<Self> {
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Mesh3D requires nx, ny, nz >= 1",
            ));
        }
        if !lx.is_finite()
            || !ly.is_finite()
            || !lz.is_finite()
            || lx <= 0.0
            || ly <= 0.0
            || lz <= 0.0
        {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Mesh3D dimensions lx, ly, lz must be finite and > 0",
            ));
        }

        let hx = lx / (nx as f64);
        let hy = ly / (ny as f64);
        let hz = lz / (nz as f64);
        let nn = (nx + 1) * (ny + 1) * (nz + 1);
        let mut nodes = vec![[0.0; 3]; nn];
        for iy in 0..=ny {
            for ix in 0..=nx {
                for iz in 0..=nz {
                    let nid = (iy * (nx + 1) + ix) * (nz + 1) + iz;
                    nodes[nid] = [(ix as f64) * hx, (iy as f64) * hy, (iz as f64) * hz];
                }
            }
        }
        let ne = nx * ny * nz;
        let mut elems = Vec::with_capacity(ne);
        let nid_fn = |ix: usize, iy: usize, iz: usize| (iy * (nx + 1) + ix) * (nz + 1) + iz;
        for ey in 0..ny {
            for ex in 0..nx {
                for ez in 0..nz {
                    elems.push(Elem3D::Hex8([
                        nid_fn(ex, ey, ez),
                        nid_fn(ex + 1, ey, ez),
                        nid_fn(ex + 1, ey + 1, ez),
                        nid_fn(ex, ey + 1, ez),
                        nid_fn(ex, ey, ez + 1),
                        nid_fn(ex + 1, ey, ez + 1),
                        nid_fn(ex + 1, ey + 1, ez + 1),
                        nid_fn(ex, ey + 1, ez + 1),
                    ]));
                }
            }
        }
        let vol = hx * hy * hz;
        let elem_vols = vec![vol; ne];
        let avg_h = vol.cbrt();
        let grid = SpatialGrid3D::build(&nodes, &elems, [0.0, lx, 0.0, ly, 0.0, lz]);

        Ok(Self {
            lx,
            ly,
            lz,
            nx,
            ny,
            nz,
            x_min: 0.0,
            x_max: lx,
            y_min: 0.0,
            y_max: ly,
            z_min: 0.0,
            z_max: lz,
            nodes,
            elems,
            elem_vols,
            avg_h,
            spatial_grid: Some(grid),
        })
    }

    /// Constructs a general unstructured 3D XFEM mesh from arbitrary nodal coordinates and
    /// `Elem3D::Tet4` / `Elem3D::Hex8` (or mixed) connectivity.
    ///
    /// Automatically fixes inverted `Tet4` orientation and validates positive volume on all elements.
    pub fn from_unstructured(
        nodes: Vec<[f64; 3]>,
        mut elems: Vec<Elem3D>,
    ) -> KernelResult<Self> {
        if nodes.len() < 4 || elems.is_empty() {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Unstructured Mesh3D requires >= 4 nodes and >= 1 element",
            ));
        }
        let mut x_min = f64::INFINITY;
        let mut x_max = f64::NEG_INFINITY;
        let mut y_min = f64::INFINITY;
        let mut y_max = f64::NEG_INFINITY;
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for &[x, y, z] in &nodes {
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(xfem_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "Mesh3D node coordinates must be finite",
                ));
            }
            x_min = x_min.min(x);
            x_max = x_max.max(x);
            y_min = y_min.min(y);
            y_max = y_max.max(y);
            z_min = z_min.min(z);
            z_max = z_max.max(z);
        }
        if x_max <= x_min || y_max <= y_min || z_max <= z_min {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Mesh3D bounding box must have positive extents along X, Y, Z",
            ));
        }

        let nn = nodes.len();
        let mut elem_vols = Vec::with_capacity(elems.len());
        let mut sum_h = 0.0;
        for elem in &mut elems {
            for &nid in elem.nodes() {
                if nid >= nn {
                    return Err(xfem_error(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Mesh3D element references out-of-range node {nid} >= {nn}"),
                    ));
                }
            }
            match elem {
                Elem3D::Tet4(n) => {
                    let mut v =
                        signed_tet_vol_3d(nodes[n[0]], nodes[n[1]], nodes[n[2]], nodes[n[3]]);
                    if v < 0.0 {
                        n.swap(2, 3);
                        v = -v;
                    }
                    if v <= 1e-18 {
                        return Err(xfem_error(
                            ErrorCode::INVALID_ARGUMENT,
                            "Mesh3D contains degenerate zero-volume Tet4 element",
                        ));
                    }
                    elem_vols.push(v);
                    // Characteristic edge scale of a tet (~(6 * vol)^{1/3})
                    sum_h += (6.0 * v).cbrt();
                }
                Elem3D::Hex8(n) => {
                    let mut v = 0.0;
                    for kt in HEX8_KUHN_TETS {
                        v += signed_tet_vol_3d(
                            nodes[n[kt[0]]],
                            nodes[n[kt[1]]],
                            nodes[n[kt[2]]],
                            nodes[n[kt[3]]],
                        );
                    }
                    if v <= 1e-18 {
                        return Err(xfem_error(
                            ErrorCode::INVALID_ARGUMENT,
                            "Mesh3D contains inverted or zero-volume Hex8 element",
                        ));
                    }
                    elem_vols.push(v);
                    sum_h += v.cbrt();
                }
            }
        }

        let avg_h = sum_h / (elems.len() as f64);
        let grid = SpatialGrid3D::build(&nodes, &elems, [x_min, x_max, y_min, y_max, z_min, z_max]);

        Ok(Self {
            lx: x_max - x_min,
            ly: y_max - y_min,
            lz: z_max - z_min,
            nx: 0,
            ny: 0,
            nz: 0,
            x_min,
            x_max,
            y_min,
            y_max,
            z_min,
            z_max,
            nodes,
            elems,
            elem_vols,
            avg_h,
            spatial_grid: Some(grid),
        })
    }

    /// Generates a watertight unstructured `Tet4` mesh on `[0, lx] x [0, ly] x [0, lz]`
    /// (6 Kuhn tetrahedra per cell) with optional deterministic interior vertex perturbation
    /// (`jitter in [0, 0.25]`).
    pub fn unstructured_tet4(
        lx: f64,
        ly: f64,
        lz: f64,
        nx: usize,
        ny: usize,
        nz: usize,
        jitter: f64,
    ) -> KernelResult<Self> {
        let base = Self::try_new(lx, ly, lz, nx, ny, nz)?;
        let hx = base.hx();
        let hy = base.hy();
        let hz = base.hz();
        let jit = jitter.clamp(0.0, 0.25);
        let mut nodes = base.nodes.clone();
        if jit > 0.0 {
            for iy in 1..ny {
                for ix in 1..nx {
                    for iz in 1..nz {
                        let nid = base.node_id(ix, iy, iz);
                        nodes[nid][0] += jit * hx * ((ix * 71 + iy * 137 + iz * 29) as f64).sin();
                        nodes[nid][1] += jit * hy * ((ix * 113 + iy * 53 + iz * 89) as f64).cos();
                        nodes[nid][2] += jit * hz * ((ix * 41 + iy * 97 + iz * 151) as f64).sin();
                    }
                }
            }
        }
        let mut elems = Vec::with_capacity(6 * base.elems.len());
        for elem in &base.elems {
            if let Elem3D::Hex8(h) = *elem {
                for kt in HEX8_KUHN_TETS {
                    elems.push(Elem3D::Tet4([h[kt[0]], h[kt[1]], h[kt[2]], h[kt[3]]]));
                }
            }
        }
        Self::from_unstructured(nodes, elems)
    }

    /// Generates a genuinely curved 3D solid circular cylinder aligned along the Y axis
    /// (`y in [0, height]`, circular cross-section `x^2 + z^2 <= radius^2`), meshed with
    /// pure watertight `Tet4` elements (center axis wedges + outer rings split into 6 Kuhn tets).
    pub fn cylinder_tet4(
        radius: f64,
        height: f64,
        n_radial: usize,
        n_theta: usize,
        n_y: usize,
    ) -> KernelResult<Self> {
        if radius <= 0.0 || height <= 0.0 || n_radial < 2 || n_theta < 8 || n_y < 2 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "cylinder_tet4 requires radius>0, height>0, n_radial>=2, n_theta>=8, n_y>=2",
            ));
        }
        // Layer `iy` has: 1 center node + `n_radial * n_theta` ring nodes
        let per_layer = 1 + n_radial * n_theta;
        let mut nodes = Vec::with_capacity((n_y + 1) * per_layer);
        for iy in 0..=n_y {
            let y = height * (iy as f64) / (n_y as f64);
            nodes.push([0.0, y, 0.0]);
            for ir in 1..=n_radial {
                let r = radius * (ir as f64) / (n_radial as f64);
                for it in 0..n_theta {
                    let th = 2.0 * std::f64::consts::PI * (it as f64) / (n_theta as f64);
                    nodes.push([r * th.cos(), y, r * th.sin()]);
                }
            }
        }
        let center_id = |iy: usize| iy * per_layer;
        let ring_id = |iy: usize, ir: usize, it: usize| {
            iy * per_layer + 1 + (ir - 1) * n_theta + (it % n_theta)
        };

        let mut elems = Vec::new();
        for iy in 0..n_y {
            // Inner ring: triangular prisms `[c0, r0, r1] -> [c1, r0', r1']` split into 3 watertight tets
            for it in 0..n_theta {
                let it2 = (it + 1) % n_theta;
                let c0 = center_id(iy);
                let a0 = ring_id(iy, 1, it);
                let b0 = ring_id(iy, 1, it2);
                let c1 = center_id(iy + 1);
                let a1 = ring_id(iy + 1, 1, it);
                let b1 = ring_id(iy + 1, 1, it2);
                // Watertight 3-tet prism decomposition with outer face diagonal `a0 -> b1`
                // matching `HEX8_KUHN_TETS` inner `x-` face diagonal `(0 -> 7)` on ALL sectors!
                elems.push(Elem3D::Tet4([c0, b0, a0, c1]));
                elems.push(Elem3D::Tet4([a0, b0, b1, c1]));
                elems.push(Elem3D::Tet4([a0, b1, a1, c1]));
            }
            // Outer rings: curved hexahedra split into 6 Kuhn tets (consistent face diagonals!)
            for ir in 1..n_radial {
                for it in 0..n_theta {
                    let it2 = (it + 1) % n_theta;
                    let h = [
                        ring_id(iy, ir, it),
                        ring_id(iy, ir + 1, it),
                        ring_id(iy + 1, ir + 1, it),
                        ring_id(iy + 1, ir, it),
                        ring_id(iy, ir, it2),
                        ring_id(iy, ir + 1, it2),
                        ring_id(iy + 1, ir + 1, it2),
                        ring_id(iy + 1, ir, it2),
                    ];
                    for kt in HEX8_KUHN_TETS {
                        elems.push(Elem3D::Tet4([h[kt[0]], h[kt[1]], h[kt[2]], h[kt[3]]]));
                    }
                }
            }
        }
        Self::from_unstructured(nodes, elems)
    }

    /// Extrudes a non-convex 2D plate with a circular hole into a 3D `Hex8` solid
    /// (`[0, width] x [0, height] x [0, thickness]` minus the through-thickness circular hole).
    #[allow(clippy::too_many_arguments)]
    pub fn plate_with_hole_hex8(
        width: f64,
        height: f64,
        thickness: f64,
        hole_center: [f64; 2],
        hole_radius: f64,
        n_radial: usize,
        n_per_side: usize,
        nz: usize,
    ) -> KernelResult<Self> {
        if thickness <= 0.0 || nz == 0 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "plate_with_hole_hex8 requires thickness > 0 and nz >= 1",
            ));
        }
        let m2 = Mesh2D::plate_with_hole(
            width,
            height,
            hole_center,
            hole_radius,
            n_radial,
            n_per_side,
            false,
        )?;
        let n2 = m2.num_nodes();
        let mut nodes = Vec::with_capacity((nz + 1) * n2);
        for iz in 0..=nz {
            let z = thickness * (iz as f64) / (nz as f64);
            for &[x, y] in &m2.nodes {
                nodes.push([x, y, z]);
            }
        }
        let mut elems = Vec::with_capacity(nz * m2.num_elems());
        for iz in 0..nz {
            let o0 = iz * n2;
            let o1 = (iz + 1) * n2;
            for elem in &m2.elems {
                if let Elem2D::Quad4([a, b, c, d]) = *elem {
                    elems.push(Elem3D::Hex8([
                        o0 + a,
                        o0 + b,
                        o0 + c,
                        o0 + d,
                        o1 + a,
                        o1 + b,
                        o1 + c,
                        o1 + d,
                    ]));
                }
            }
        }
        Self::from_unstructured(nodes, elems)
    }

    #[inline]
    pub fn is_structured(&self) -> bool {
        self.nx > 0 && self.ny > 0 && self.nz > 0 && self.elems.len() == self.nx * self.ny * self.nz
    }

    pub fn hx(&self) -> f64 {
        if self.nx > 0 {
            self.lx / (self.nx as f64)
        } else {
            self.avg_h
        }
    }

    pub fn hy(&self) -> f64 {
        if self.ny > 0 {
            self.ly / (self.ny as f64)
        } else {
            self.avg_h
        }
    }

    pub fn hz(&self) -> f64 {
        if self.nz > 0 {
            self.lz / (self.nz as f64)
        } else {
            self.avg_h
        }
    }

    #[inline]
    pub fn h_char(&self) -> f64 {
        self.avg_h
    }

    /// Local characteristic element size at point `p` (falls back to `avg_h`).
    pub fn local_h_at(&self, p: [f64; 3]) -> f64 {
        if let Some(e) = self.locate_elem(p) {
            let v = self.elem_vols[e];
            match self.elems[e] {
                Elem3D::Tet4(_) => (6.0 * v).cbrt(),
                Elem3D::Hex8(_) => v.cbrt(),
            }
        } else {
            self.avg_h
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn num_elems(&self) -> usize {
        self.elems.len()
    }

    /// Legacy structured node lookup (valid when `is_structured()`).
    #[inline]
    pub fn node_id(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iy * (self.nx + 1) + ix) * (self.nz + 1) + iz
    }

    #[inline]
    pub fn elem_id(&self, ex: usize, ey: usize, ez: usize) -> usize {
        (ey * self.nx + ex) * self.nz + ez
    }

    #[inline]
    pub fn elem_ijk(&self, elem: usize) -> (usize, usize, usize) {
        let ez = elem % self.nz;
        let rem = elem / self.nz;
        let ex = rem % self.nx;
        let ey = rem / self.nx;
        (ex, ey, ez)
    }

    #[inline]
    pub fn node_coords(&self, node: usize) -> [f64; 3] {
        self.nodes[node]
    }

    #[inline]
    pub fn elem_nodes_slice(&self, elem: usize) -> &[usize] {
        self.elems[elem].nodes()
    }

    /// Legacy 8-node getter (for Hex8 callers).
    #[inline]
    pub fn elem_nodes(&self, elem: usize) -> [usize; 8] {
        match self.elems[elem] {
            Elem3D::Hex8(n) => n,
            Elem3D::Tet4([a, b, c, d]) => [a, b, c, d, d, d, d, d],
        }
    }

    #[inline]
    pub fn elem_volume(&self, elem: usize) -> f64 {
        self.elem_vols[elem]
    }

    #[inline]
    pub fn elem_bounds(&self, elem: usize) -> [f64; 6] {
        let mut x0 = f64::INFINITY;
        let mut x1 = f64::NEG_INFINITY;
        let mut y0 = f64::INFINITY;
        let mut y1 = f64::NEG_INFINITY;
        let mut z0 = f64::INFINITY;
        let mut z1 = f64::NEG_INFINITY;
        for &nid in self.elems[elem].nodes() {
            let p = self.nodes[nid];
            x0 = x0.min(p[0]);
            x1 = x1.max(p[0]);
            y0 = y0.min(p[1]);
            y1 = y1.max(p[1]);
            z0 = z0.min(p[2]);
            z1 = z1.max(p[2]);
        }
        [x0, x1, y0, y1, z0, z1]
    }

    /// Decomposes `elem` into 1 tetrahedron (`Tet4`) or 6 Kuhn tetrahedra (`Hex8`) as node index quads.
    pub fn elem_tet_node_indices(&self, elem: usize) -> Vec<[usize; 4]> {
        match self.elems[elem] {
            Elem3D::Tet4(n) => vec![n],
            Elem3D::Hex8(h) => HEX8_KUHN_TETS
                .iter()
                .map(|kt| [h[kt[0]], h[kt[1]], h[kt[2]], h[kt[3]]])
                .collect(),
        }
    }

    /// Returns all outward-oriented exterior & hole boundary faces `(face, parent_elem)` that
    /// belong to exactly one 3D element.
    pub fn boundary_faces(&self) -> Vec<(BoundaryFace3D, usize)> {
        let mut counts: BTreeMap<Vec<usize>, (usize, BoundaryFace3D, usize)> = BTreeMap::new();
        for (e, elem) in self.elems.iter().enumerate() {
            match *elem {
                Elem3D::Tet4(n) => {
                    for f in TET4_OUTWARD_FACES {
                        let face = [n[f[0]], n[f[1]], n[f[2]]];
                        let mut key = face.to_vec();
                        key.sort_unstable();
                        counts
                            .entry(key)
                            .and_modify(|v| v.0 += 1)
                            .or_insert((1, BoundaryFace3D::Tri3(face), e));
                    }
                }
                Elem3D::Hex8(h) => {
                    for f in HEX8_OUTWARD_FACES {
                        let face = [h[f[0]], h[f[1]], h[f[2]], h[f[3]]];
                        let mut key = face.to_vec();
                        key.sort_unstable();
                        counts
                            .entry(key)
                            .and_modify(|v| v.0 += 1)
                            .or_insert((1, BoundaryFace3D::Quad4(face), e));
                    }
                }
            }
        }
        counts
            .into_values()
            .filter_map(|(c, face, e)| if c == 1 { Some((face, e)) } else { None })
            .collect()
    }

    /// Finds the node closest to `target`.
    pub fn nearest_node(&self, target: [f64; 3]) -> usize {
        let mut best_id = 0usize;
        let mut best_d2 = f64::INFINITY;
        for (i, &p) in self.nodes.iter().enumerate() {
            let d2 = (p[0] - target[0]).powi(2)
                + (p[1] - target[1]).powi(2)
                + (p[2] - target[2]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_id = i;
            }
        }
        best_id
    }

    /// Returns all element indices overlapping `[aabb_min, aabb_max]`.
    pub fn query_elems_in_aabb(&self, aabb_min: [f64; 3], aabb_max: [f64; 3]) -> Vec<usize> {
        if let Some(ref grid) = self.spatial_grid {
            return grid.query_aabb(aabb_min, aabb_max);
        }
        (0..self.elems.len()).collect()
    }

    /// Exact point-in-element test returning reference coords if `p` is inside `elem`.
    pub fn point_in_elem_ref(&self, elem: usize, p: [f64; 3], tol: f64) -> Option<[f64; 3]> {
        match self.elems[elem] {
            Elem3D::Tet4([n0, n1, n2, n3]) => {
                let a = self.nodes[n0];
                let b = self.nodes[n1];
                let c = self.nodes[n2];
                let d = self.nodes[n3];
                let m = [
                    [b[0] - a[0], c[0] - a[0], d[0] - a[0]],
                    [b[1] - a[1], c[1] - a[1], d[1] - a[1]],
                    [b[2] - a[2], c[2] - a[2], d[2] - a[2]],
                ];
                let (inv, _) = inv_3x3(m)?;
                let rhs = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
                let r = inv[0][0] * rhs[0] + inv[0][1] * rhs[1] + inv[0][2] * rhs[2];
                let s = inv[1][0] * rhs[0] + inv[1][1] * rhs[1] + inv[1][2] * rhs[2];
                let t = inv[2][0] * rhs[0] + inv[2][1] * rhs[1] + inv[2][2] * rhs[2];
                if r >= -tol && s >= -tol && t >= -tol && (r + s + t) <= 1.0 + tol {
                    Some([r, s, t])
                } else {
                    None
                }
            }
            Elem3D::Hex8(h) => {
                let [x0, x1, y0, y1, z0, z1] = self.elem_bounds(elem);
                let pad = tol * (x1 - x0).max(y1 - y0).max(z1 - z0).max(1e-12);
                if p[0] < x0 - pad
                    || p[0] > x1 + pad
                    || p[1] < y0 - pad
                    || p[1] > y1 + pad
                    || p[2] < z0 - pad
                    || p[2] > z1 + pad
                {
                    return None;
                }
                let corners: [[f64; 3]; 8] = std::array::from_fn(|k| self.nodes[h[k]]);
                let [xi, eta, zeta] = hex8_physical_to_ref(&corners, p);
                if xi.abs() <= 1.0 + tol && eta.abs() <= 1.0 + tol && zeta.abs() <= 1.0 + tol {
                    Some([xi, eta, zeta])
                } else {
                    None
                }
            }
        }
    }

    /// Finds the 3D element containing physical point `p` (`None` outside domain or inside holes).
    pub fn locate_elem(&self, p: [f64; 3]) -> Option<usize> {
        let eps = 1e-9 * self.avg_h;
        if p[0] < self.x_min - eps
            || p[0] > self.x_max + eps
            || p[1] < self.y_min - eps
            || p[1] > self.y_max + eps
            || p[2] < self.z_min - eps
            || p[2] > self.z_max + eps
        {
            return None;
        }
        if self.is_structured() {
            let ex = (((p[0] - self.x_min) / self.hx()).floor() as isize)
                .clamp(0, self.nx as isize - 1) as usize;
            let ey = (((p[1] - self.y_min) / self.hy()).floor() as isize)
                .clamp(0, self.ny as isize - 1) as usize;
            let ez = (((p[2] - self.z_min) / self.hz()).floor() as isize)
                .clamp(0, self.nz as isize - 1) as usize;
            return Some(self.elem_id(ex, ey, ez));
        }

        if let Some(ref grid) = self.spatial_grid {
            let cands = grid.candidates(p);
            for &e in cands {
                if self.point_in_elem_ref(e, p, 1e-6).is_some() {
                    return Some(e);
                }
            }
            for &e in cands {
                if self.point_in_elem_ref(e, p, 1e-3).is_some() {
                    return Some(e);
                }
            }
            return None;
        }

        for e in 0..self.elems.len() {
            if self.point_in_elem_ref(e, p, 1e-6).is_some() {
                return Some(e);
            }
        }
        None
    }

    /// Finds the element containing `p`, or falls back to the nearest element centroid if `p`
    /// sits slightly outside a curved boundary.
    pub fn locate_elem_nearest(&self, p: [f64; 3]) -> usize {
        if let Some(e) = self.locate_elem(p) {
            return e;
        }
        if let Some(ref grid) = self.spatial_grid {
            let cands = grid.candidates(p);
            if !cands.is_empty() {
                let mut best_e = cands[0];
                let mut best_d2 = f64::INFINITY;
                for &e in cands {
                    let c = self.elem_centroid(e);
                    let d2 = (c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2) + (c[2] - p[2]).powi(2);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_e = e;
                    }
                }
                return best_e;
            }
        }
        let mut best_e = 0usize;
        let mut best_d2 = f64::INFINITY;
        for e in 0..self.elems.len() {
            let c = self.elem_centroid(e);
            let d2 = (c[0] - p[0]).powi(2) + (c[1] - p[1]).powi(2) + (c[2] - p[2]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_e = e;
            }
        }
        best_e
    }

    #[inline]
    pub fn elem_centroid(&self, elem: usize) -> [f64; 3] {
        let ns = self.elems[elem].nodes();
        let inv = 1.0 / (ns.len() as f64);
        let mut c = [0.0; 3];
        for &nid in ns {
            let p = self.nodes[nid];
            c[0] += p[0];
            c[1] += p[1];
            c[2] += p[2];
        }
        [c[0] * inv, c[1] * inv, c[2] * inv]
    }

    /// Maps physical point `p` inside `elem` to reference coordinates.
    #[inline]
    pub fn physical_to_ref(&self, elem: usize, p: [f64; 3]) -> [f64; 3] {
        match self.elems[elem] {
            Elem3D::Tet4([n0, n1, n2, n3]) => {
                let a = self.nodes[n0];
                let b = self.nodes[n1];
                let c = self.nodes[n2];
                let d = self.nodes[n3];
                let m = [
                    [b[0] - a[0], c[0] - a[0], d[0] - a[0]],
                    [b[1] - a[1], c[1] - a[1], d[1] - a[1]],
                    [b[2] - a[2], c[2] - a[2], d[2] - a[2]],
                ];
                if let Some((inv, _)) = inv_3x3(m) {
                    let rhs = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
                    [
                        inv[0][0] * rhs[0] + inv[0][1] * rhs[1] + inv[0][2] * rhs[2],
                        inv[1][0] * rhs[0] + inv[1][1] * rhs[1] + inv[1][2] * rhs[2],
                        inv[2][0] * rhs[0] + inv[2][1] * rhs[1] + inv[2][2] * rhs[2],
                    ]
                } else {
                    [0.25, 0.25, 0.25]
                }
            }
            Elem3D::Hex8(h) => {
                if self.is_structured() {
                    let [x0, x1, y0, y1, z0, z1] = self.elem_bounds(elem);
                    return [
                        2.0 * (p[0] - x0) / (x1 - x0) - 1.0,
                        2.0 * (p[1] - y0) / (y1 - y0) - 1.0,
                        2.0 * (p[2] - z0) / (z1 - z0) - 1.0,
                    ];
                }
                let corners: [[f64; 3]; 8] = std::array::from_fn(|k| self.nodes[h[k]]);
                hex8_physical_to_ref(&corners, p)
            }
        }
    }

    /// Evaluates shape functions `N_a(pos)` and physical gradients `[dN/dx, dN/dy, dN/dz]`
    /// for any `Tet4` or arbitrarily distorted `Hex8` element at physical point `pos`.
    /// Returns `(n_vals, dn_xyz, num_nodes)`.
    #[inline]
    pub fn eval_shape_and_grad(
        &self,
        elem: usize,
        pos: [f64; 3],
    ) -> ([f64; 8], [[f64; 3]; 8], usize) {
        match self.elems[elem] {
            Elem3D::Tet4([n0, n1, n2, n3]) => {
                let a = self.nodes[n0];
                let b = self.nodes[n1];
                let c = self.nodes[n2];
                let d = self.nodes[n3];
                let m = [
                    [b[0] - a[0], c[0] - a[0], d[0] - a[0]],
                    [b[1] - a[1], c[1] - a[1], d[1] - a[1]],
                    [b[2] - a[2], c[2] - a[2], d[2] - a[2]],
                ];
                let mut n_vals = [0.0; 8];
                let mut dn = [[0.0; 3]; 8];
                if let Some((inv, _)) = inv_3x3(m) {
                    let rhs = [pos[0] - a[0], pos[1] - a[1], pos[2] - a[2]];
                    let r = inv[0][0] * rhs[0] + inv[0][1] * rhs[1] + inv[0][2] * rhs[2];
                    let s = inv[1][0] * rhs[0] + inv[1][1] * rhs[1] + inv[1][2] * rhs[2];
                    let t = inv[2][0] * rhs[0] + inv[2][1] * rhs[1] + inv[2][2] * rhs[2];
                    n_vals[0] = 1.0 - r - s - t;
                    n_vals[1] = r;
                    n_vals[2] = s;
                    n_vals[3] = t;
                    // Row `k` of `inv` is `grad_x(r_k)` since `r_k = sum_j inv[k][j] * (x_j - a_j)`!
                    dn[1] = inv[0];
                    dn[2] = inv[1];
                    dn[3] = inv[2];
                    dn[0] = [
                        -(inv[0][0] + inv[1][0] + inv[2][0]),
                        -(inv[0][1] + inv[1][1] + inv[2][1]),
                        -(inv[0][2] + inv[1][2] + inv[2][2]),
                    ];
                }
                (n_vals, dn, 4)
            }
            Elem3D::Hex8(h) => {
                let corners: [[f64; 3]; 8] = std::array::from_fn(|k| self.nodes[h[k]]);
                let [xi, eta, zeta] = if self.is_structured() {
                    let x0 = corners[0][0];
                    let x1 = corners[1][0];
                    let y0 = corners[0][1];
                    let y1 = corners[3][1];
                    let z0 = corners[0][2];
                    let z1 = corners[4][2];
                    [
                        2.0 * (pos[0] - x0) / (x1 - x0) - 1.0,
                        2.0 * (pos[1] - y0) / (y1 - y0) - 1.0,
                        2.0 * (pos[2] - z0) / (z1 - z0) - 1.0,
                    ]
                } else {
                    hex8_physical_to_ref(&corners, pos)
                };
                let (n, dn, _) = hex8_isoparametric_shape_grad(&corners, xi, eta, zeta);
                (n, dn, 8)
            }
        }
    }

    /// Generates exact physical Gauss quadrature points for an uncut `Tet4` or `Hex8` element.
    pub fn uncut_quadrature_3d(&self, elem: usize, hex_order_1d: usize) -> Vec<GaussPoint3D> {
        match self.elems[elem] {
            Elem3D::Tet4([n0, n1, n2, n3]) => {
                let a = self.nodes[n0];
                let b = self.nodes[n1];
                let c = self.nodes[n2];
                let d = self.nodes[n3];
                let vol = self.elem_vols[elem];
                let rule = if hex_order_1d <= 2 {
                    tet_gauss_4()
                } else {
                    tet_gauss_11()
                };
                let mut pts = Vec::with_capacity(rule.len());
                for &(l0, l1, l2, l3, w) in rule {
                    pts.push(GaussPoint3D {
                        x: l0 * a[0] + l1 * b[0] + l2 * c[0] + l3 * d[0],
                        y: l0 * a[1] + l1 * b[1] + l2 * c[1] + l3 * d[1],
                        z: l0 * a[2] + l1 * b[2] + l2 * c[2] + l3 * d[2],
                        weight: w * vol,
                        side: 0,
                    });
                }
                pts
            }
            Elem3D::Hex8(h) => {
                let corners: [[f64; 3]; 8] = std::array::from_fn(|k| self.nodes[h[k]]);
                let gl = gauss_legendre_1d(hex_order_1d);
                let mut pts = Vec::with_capacity(gl.len().pow(3));
                for &(zeta, wz) in gl {
                    for &(eta, wy) in gl {
                        for &(xi, wx) in gl {
                            let (n, _, det_j) =
                                hex8_isoparametric_shape_grad(&corners, xi, eta, zeta);
                            let mut p = [0.0; 3];
                            for a in 0..8 {
                                p[0] += n[a] * corners[a][0];
                                p[1] += n[a] * corners[a][1];
                                p[2] += n[a] * corners[a][2];
                            }
                            pts.push(GaussPoint3D {
                                x: p[0],
                                y: p[1],
                                z: p[2],
                                weight: wx * wy * wz * det_j.abs(),
                                side: 0,
                            });
                        }
                    }
                }
                pts
            }
        }
    }
}

const HEX8_REF_SIGN: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

/// Evaluates general isoparametric `Hex8` shape functions, physical gradients `[dN/dx, dN/dy, dN/dz]`,
/// and Jacobian determinant `det(J)` at reference coords `(xi, eta, zeta)`.
#[inline]
pub fn hex8_isoparametric_shape_grad(
    corners: &[[f64; 3]; 8],
    xi: f64,
    eta: f64,
    zeta: f64,
) -> ([f64; 8], [[f64; 3]; 8], f64) {
    let mut n = [0.0; 8];
    let mut dref = [[0.0; 3]; 8];
    let mut jac = [[0.0; 3]; 3]; // jac[phys_i][ref_j] = dx_i / dxi_j

    for a in 0..8 {
        let [sx, sy, sz] = HEX8_REF_SIGN[a];
        let lx = 1.0 + sx * xi;
        let ly = 1.0 + sy * eta;
        let lz = 1.0 + sz * zeta;
        n[a] = 0.125 * lx * ly * lz;
        dref[a] = [
            0.125 * sx * ly * lz,
            0.125 * lx * sy * lz,
            0.125 * lx * ly * sz,
        ];
        for i in 0..3 {
            for j in 0..3 {
                jac[i][j] += corners[a][i] * dref[a][j];
            }
        }
    }

    let mut dn = [[0.0; 3]; 8];
    let det = if let Some((j_inv, det)) = inv_3x3(jac) {
        // grad_x N = J^{-T} grad_xi N => dn[a][i] = sum_j j_inv[j][i] * dref[a][j]
        for a in 0..8 {
            for i in 0..3 {
                dn[a][i] =
                    j_inv[0][i] * dref[a][0] + j_inv[1][i] * dref[a][1] + j_inv[2][i] * dref[a][2];
            }
        }
        det
    } else {
        0.0
    };
    (n, dn, det)
}

/// Exact 3D Newton-Raphson inverse isoparametric mapping `p -> (xi, eta, zeta)` for an arbitrary
/// `Hex8` element.
#[inline]
pub fn hex8_physical_to_ref(corners: &[[f64; 3]; 8], p: [f64; 3]) -> [f64; 3] {
    let mut xi = 0.0_f64;
    let mut eta = 0.0_f64;
    let mut zeta = 0.0_f64;

    for _ in 0..10 {
        let mut x = [0.0; 3];
        let mut jac = [[0.0; 3]; 3];
        for a in 0..8 {
            let [sx, sy, sz] = HEX8_REF_SIGN[a];
            let lx = 1.0 + sx * xi;
            let ly = 1.0 + sy * eta;
            let lz = 1.0 + sz * zeta;
            let na = 0.125 * lx * ly * lz;
            let d0 = 0.125 * sx * ly * lz;
            let d1 = 0.125 * lx * sy * lz;
            let d2 = 0.125 * lx * ly * sz;
            for i in 0..3 {
                x[i] += na * corners[a][i];
                jac[i][0] += corners[a][i] * d0;
                jac[i][1] += corners[a][i] * d1;
                jac[i][2] += corners[a][i] * d2;
            }
        }
        let r = [p[0] - x[0], p[1] - x[1], p[2] - x[2]];
        if r[0] * r[0] + r[1] * r[1] + r[2] * r[2] < 1e-26 {
            break;
        }
        let Some((j_inv, _)) = inv_3x3(jac) else {
            break;
        };
        let d0 = j_inv[0][0] * r[0] + j_inv[0][1] * r[1] + j_inv[0][2] * r[2];
        let d1 = j_inv[1][0] * r[0] + j_inv[1][1] * r[1] + j_inv[1][2] * r[2];
        let d2 = j_inv[2][0] * r[0] + j_inv[2][1] * r[1] + j_inv[2][2] * r[2];
        xi += d0;
        eta += d1;
        zeta += d2;
        if d0 * d0 + d1 * d1 + d2 * d2 < 1e-26 {
            break;
        }
    }
    [xi, eta, zeta]
}
