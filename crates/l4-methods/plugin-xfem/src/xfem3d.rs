//! 3D Hex8 solid block XFEM solver with planar through-thickness crack:
//! - Shifted 3D Heaviside enrichment + 3D crack-front Williams branch functions
//! - Sub-tetrahedron quadrature (`6` Kuhn tets clipped by `phi = 0`) for split Hex8 elements
//!   and extruded Duffy singular quadrature for crack-front Hex8 elements
//! - Sparse direct solve via L2 `plugin-solvers` (`FaerLlt` / `FaerLu`)
//! - 3D Crack Opening Displacement (COD) across thickness `z` + 3D Domain Interaction Integral `K_I`
//! - 3D split-crack surface mesh extraction (`vertices`, `triangles`, `edges`, `displacements`, `von_mises`)
//!   for WebGL deformed visualization.

use std::collections::{BTreeMap, BTreeSet};

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::telemetry::{ErrorCode, KernelResult};
use plugin_materials::Elastic;
use serde::{Deserialize, Serialize};

use crate::enrichment::{
    branch_functions, branch_gradients_local, heaviside, heaviside_side, shifted_heaviside,
};
use crate::level_set::{Crack2D, CrackPlane3D, ElementCategory, Mesh2D};
use crate::quadrature::{
    append_duffy_triangle_points, cut_hex8_quadrature, gauss_legendre_1d, subdivide_element_2d,
    GaussPoint3D,
};
use crate::sif::{auxiliary_mode1, interaction_integrand_local};
use crate::solver::{
    solve_sparse_spd_with_fallback, ElasticMaterial2D, PlaneMode, SplitSurfaceMesh,
};
use crate::xfem_error;

/// Structured regular 3D Hex8 background mesh on `[0, lx] x [0, ly] x [0, lz]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mesh3D {
    pub lx: f64,
    pub ly: f64,
    pub lz: f64,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
}

impl Mesh3D {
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
        if !lx.is_finite() || !ly.is_finite() || !lz.is_finite() || lx <= 0.0 || ly <= 0.0 || lz <= 0.0 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Mesh3D dimensions lx, ly, lz must be finite and > 0",
            ));
        }
        Ok(Self {
            lx,
            ly,
            lz,
            nx,
            ny,
            nz,
        })
    }

    pub fn hx(&self) -> f64 {
        self.lx / (self.nx as f64)
    }

    pub fn hy(&self) -> f64 {
        self.ly / (self.ny as f64)
    }

    pub fn hz(&self) -> f64 {
        self.lz / (self.nz as f64)
    }

    pub fn num_nodes(&self) -> usize {
        (self.nx + 1) * (self.ny + 1) * (self.nz + 1)
    }

    pub fn num_elems(&self) -> usize {
        self.nx * self.ny * self.nz
    }

    /// Node numbering with `iz` fastest and `iy` outermost for narrow sparse bandwidth.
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
        let iz = node % (self.nz + 1);
        let rem = node / (self.nz + 1);
        let ix = rem % (self.nx + 1);
        let iy = rem / (self.nx + 1);
        [
            (ix as f64) * self.hx(),
            (iy as f64) * self.hy(),
            (iz as f64) * self.hz(),
        ]
    }

    /// Standard VTK/FEM Hex8 8-node connectivity.
    #[inline]
    pub fn elem_nodes(&self, elem: usize) -> [usize; 8] {
        let (ex, ey, ez) = self.elem_ijk(elem);
        [
            self.node_id(ex, ey, ez),
            self.node_id(ex + 1, ey, ez),
            self.node_id(ex + 1, ey + 1, ez),
            self.node_id(ex, ey + 1, ez),
            self.node_id(ex, ey, ez + 1),
            self.node_id(ex + 1, ey, ez + 1),
            self.node_id(ex + 1, ey + 1, ez + 1),
            self.node_id(ex, ey + 1, ez + 1),
        ]
    }

    #[inline]
    pub fn elem_bounds(&self, elem: usize) -> [f64; 6] {
        let (ex, ey, ez) = self.elem_ijk(elem);
        [
            (ex as f64) * self.hx(),
            ((ex + 1) as f64) * self.hx(),
            (ey as f64) * self.hy(),
            ((ey + 1) as f64) * self.hy(),
            (ez as f64) * self.hz(),
            ((ez + 1) as f64) * self.hz(),
        ]
    }

    #[inline]
    pub fn physical_to_ref(&self, elem: usize, p: [f64; 3]) -> [f64; 3] {
        let [x0, x1, y0, y1, z0, z1] = self.elem_bounds(elem);
        [
            2.0 * (p[0] - x0) / (x1 - x0) - 1.0,
            2.0 * (p[1] - y0) / (y1 - y0) - 1.0,
            2.0 * (p[2] - z0) / (z1 - z0) - 1.0,
        ]
    }

    pub fn locate_elem(&self, p: [f64; 3]) -> Option<usize> {
        let eps = 1e-12 * self.hx().min(self.hy()).min(self.hz());
        if p[0] < -eps
            || p[0] > self.lx + eps
            || p[1] < -eps
            || p[1] > self.ly + eps
            || p[2] < -eps
            || p[2] > self.lz + eps
        {
            return None;
        }
        let ex = ((p[0] / self.hx()).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
        let ey = ((p[1] / self.hy()).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
        let ez = ((p[2] / self.hz()).floor() as isize).clamp(0, self.nz as isize - 1) as usize;
        Some(self.elem_id(ex, ey, ez))
    }
}

/// 3D isotropic linear elasticity validated against L3 `plugin_materials::Elastic`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ElasticMaterial3D {
    pub e: f64,
    pub nu: f64,
}

impl ElasticMaterial3D {
    pub fn try_new(e: f64, nu: f64) -> KernelResult<Self> {
        let _l3_check = Elastic::try_new(e, nu)?;
        Ok(Self { e, nu })
    }

    /// 6x6 isotropic stiffness matrix in continuum Voigt order `[xx, yy, zz, xy, yz, zx]`.
    #[inline]
    pub fn d_matrix(&self) -> [[f64; 6]; 6] {
        let lam = self.e * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu));
        let mu = self.e / (2.0 * (1.0 + self.nu));
        let c11 = lam + 2.0 * mu;
        [
            [c11, lam, lam, 0.0, 0.0, 0.0],
            [lam, c11, lam, 0.0, 0.0, 0.0],
            [lam, lam, c11, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, mu, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, mu],
        ]
    }

    #[inline]
    pub fn stress_from_strain(&self, eps: [f64; 6]) -> [f64; 6] {
        let lam = self.e * self.nu / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu));
        let mu = self.e / (2.0 * (1.0 + self.nu));
        let tr = eps[0] + eps[1] + eps[2];
        [
            lam * tr + 2.0 * mu * eps[0],
            lam * tr + 2.0 * mu * eps[1],
            lam * tr + 2.0 * mu * eps[2],
            mu * eps[3],
            mu * eps[4],
            mu * eps[5],
        ]
    }

    #[inline]
    pub fn von_mises(s: [f64; 6]) -> f64 {
        let d1 = s[0] - s[1];
        let d2 = s[1] - s[2];
        let d3 = s[2] - s[0];
        (0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]))
            .sqrt()
    }
}

/// Configuration for the 3D Hex8 single-edge through-cracked solid block benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Xfem3DConfig {
    /// Horizontal through-crack length `a` from `x = 0` to `x = a`.
    pub crack_length: f64,
    /// Crack plane height `y_crack` (typically non-conforming, cutting interior Hex8 layers).
    pub y_crack: f64,
    /// Uniform top/bottom uniaxial tensile stress `sigma_0`.
    pub sigma_tension: f64,
    /// If `true`, enforces `u_z = 0` on `z = 0` and `z = lz` (exact plane strain);
    /// if `false`, leaves `z = 0` and `z = lz` traction-free with genuine 3D Poisson contraction.
    pub z_plane_strain_rollers: bool,
    /// Interaction integral `q`-radius in multiples of `sqrt(hx * hy)`.
    pub q_radius_factor: f64,
}

/// 3D COD profile entry sampled across thickness `z` at a given `x` behind the crack front.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CodSample3D {
    pub x: f64,
    pub z: f64,
    pub u_upper_y: f64,
    pub u_lower_y: f64,
    pub cod_y: f64,
}

/// Solved 3D Hex8 XFEM cracked solid block with 3D COD, 3D `K_I`, and split surface extraction.
#[derive(Debug, Clone)]
pub struct XfemSolution3D {
    pub mesh: Mesh3D,
    pub plane: CrackPlane3D,
    pub material: ElasticMaterial3D,
    pub config: Xfem3DConfig,
    pub total_dofs: usize,
    pub heaviside_nodes: Vec<usize>,
    pub front_nodes: Vec<usize>,
    pub u: Vec<f64>,
    pub heaviside_dof: Vec<Option<usize>>,
    pub front_dof: Vec<Option<usize>>,
    pub node_h: Vec<f64>,
    pub node_branch: Vec<[f64; 4]>,
    pub elem_category: Vec<ElementCategory>,
    pub backward_error: f64,
    pub solver_id: String,
    pub ki_avg: f64,
    pub ki_per_z_layer: Vec<f64>,
}

/// Hex8 trilinear shape functions `N_a` and physical gradients `[dN/dx, dN/dy, dN/dz]`.
#[inline]
pub(crate) fn hex8_shape_and_grad(
    xi: f64,
    eta: f64,
    zeta: f64,
    hx: f64,
    hy: f64,
    hz: f64,
) -> ([f64; 8], [[f64; 3]; 8]) {
    const SX: [f64; 8] = [-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0];
    const SY: [f64; 8] = [-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0];
    const SZ: [f64; 8] = [-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0];

    let inv_hx = 2.0 / hx;
    let inv_hy = 2.0 / hy;
    let inv_hz = 2.0 / hz;

    let mut n = [0.0; 8];
    let mut dn = [[0.0; 3]; 8];
    for a in 0..8 {
        let px = 1.0 + SX[a] * xi;
        let py = 1.0 + SY[a] * eta;
        let pz = 1.0 + SZ[a] * zeta;
        n[a] = 0.125 * px * py * pz;
        dn[a][0] = 0.125 * SX[a] * py * pz * inv_hx;
        dn[a][1] = 0.125 * px * SY[a] * pz * inv_hy;
        dn[a][2] = 0.125 * px * py * SZ[a] * inv_hz;
    }
    (n, dn)
}

/// Evaluates 3D branch functions `F_1..F_4` and 3D global gradients `[dF/dx, dF/dy, 0]` for a
/// horizontal planar crack `y = y_crack`, front at `x = a`.
#[inline]
fn eval_branch_3d(pos: [f64; 3], plane: &CrackPlane3D, side: i8) -> ([f64; 4], [[f64; 3]; 4]) {
    let (phi, psi) = plane.signed_distance(pos);
    let r = (psi * psi + phi * phi).sqrt();
    let theta = if psi < 0.0 && phi.abs() <= 1e-13 * r.max(1.0) && side != 0 {
        if side < 0 {
            -std::f64::consts::PI
        } else {
            std::f64::consts::PI
        }
    } else if phi == 0.0 && psi < 0.0 {
        std::f64::consts::PI
    } else {
        phi.atan2(psi)
    };
    let vals = branch_functions(r, theta);
    let gl = branch_gradients_local(r, theta);
    let mut gg = [[0.0; 3]; 4];
    for a in 0..4 {
        for c in 0..3 {
            gg[a][c] = gl[a][0] * plane.advance_dir[c] + gl[a][1] * plane.normal[c];
        }
    }
    (vals, gg)
}

/// Generates quadrature points for a 3D Hex8 element according to its XFEM category.
fn hex8_quadrature_3d(
    mesh: &Mesh3D,
    elem: usize,
    plane: &CrackPlane3D,
    cat: ElementCategory,
    mesh2d: &Mesh2D,
    crack2d: &Crack2D,
) -> Vec<GaussPoint3D> {
    let bounds = mesh.elem_bounds(elem);
    let [x0, x1, y0, y1, z0, z1] = bounds;
    let (ex, ey, _ez) = mesh.elem_ijk(elem);

    match cat {
        ElementCategory::Standard => {
            let gl = gauss_legendre_1d(2);
            let jac = 0.125 * (x1 - x0) * (y1 - y0) * (z1 - z0);
            let mut pts = Vec::with_capacity(8);
            for &(zeta, wz) in gl {
                let z = 0.5 * ((1.0 - zeta) * z0 + (1.0 + zeta) * z1);
                for &(eta, wy) in gl {
                    let y = 0.5 * ((1.0 - eta) * y0 + (1.0 + eta) * y1);
                    for &(xi, wx) in gl {
                        let x = 0.5 * ((1.0 - xi) * x0 + (1.0 + xi) * x1);
                        pts.push(GaussPoint3D {
                            x,
                            y,
                            z,
                            weight: wx * wy * wz * jac,
                            side: 0,
                        });
                    }
                }
            }
            pts
        }
        ElementCategory::Blending => {
            let gl4 = gauss_legendre_1d(4);
            let gl2 = gauss_legendre_1d(2);
            let jac = 0.125 * (x1 - x0) * (y1 - y0) * (z1 - z0);
            let mut pts = Vec::with_capacity(32);
            for &(zeta, wz) in gl2 {
                let z = 0.5 * ((1.0 - zeta) * z0 + (1.0 + zeta) * z1);
                for &(eta, wy) in gl4 {
                    let y = 0.5 * ((1.0 - eta) * y0 + (1.0 + eta) * y1);
                    for &(xi, wx) in gl4 {
                        let x = 0.5 * ((1.0 - xi) * x0 + (1.0 + xi) * x1);
                        pts.push(GaussPoint3D {
                            x,
                            y,
                            z,
                            weight: wx * wy * wz * jac,
                            side: 0,
                        });
                    }
                }
            }
            pts
        }
        ElementCategory::Split => cut_hex8_quadrature(bounds, plane),
        ElementCategory::Tip(_) => {
            // Extrude 2D tip-fan Duffy singular quadrature along z with 2-point Gauss-Legendre
            let e2d = mesh2d.elem_id(ex, ey);
            let sub = subdivide_element_2d(mesh2d, e2d, crack2d, ElementCategory::Tip(0));
            let mut pts2d = Vec::new();
            for tri in sub.tris {
                append_duffy_triangle_points(tri, 5, &mut pts2d);
            }
            let gl2 = gauss_legendre_1d(2);
            let jz = 0.5 * (z1 - z0);
            let mut pts = Vec::with_capacity(pts2d.len() * 2);
            for &(zeta, wz) in gl2 {
                let z = 0.5 * ((1.0 - zeta) * z0 + (1.0 + zeta) * z1);
                for p2 in &pts2d {
                    pts.push(GaussPoint3D {
                        x: p2.x,
                        y: p2.y,
                        z,
                        weight: p2.weight * wz * jz,
                        side: p2.side,
                    });
                }
            }
            pts
        }
    }
}

/// Solves a 3D Hex8 solid block with a planar through-thickness edge crack under uniaxial tension.
pub fn solve_xfem_3d_block(
    mesh: &Mesh3D,
    material: ElasticMaterial3D,
    config: Xfem3DConfig,
) -> KernelResult<XfemSolution3D> {
    if config.crack_length <= 0.0 || config.crack_length >= mesh.lx {
        return Err(xfem_error(
            ErrorCode::INVALID_ARGUMENT,
            "Xfem3DConfig crack_length must be strictly inside (0, lx)",
        ));
    }
    if config.y_crack <= 0.0 || config.y_crack >= mesh.ly {
        return Err(xfem_error(
            ErrorCode::INVALID_ARGUMENT,
            "Xfem3DConfig y_crack must be strictly inside (0, ly)",
        ));
    }

    let plane = CrackPlane3D::horizontal_edge_crack(config.crack_length, config.y_crack);
    let mesh2d = Mesh2D::try_new(0.0, mesh.lx, 0.0, mesh.ly, mesh.nx, mesh.ny)?;
    let crack2d = Crack2D::edge_crack([0.0, config.y_crack], [config.crack_length, config.y_crack])?;
    let map2d = crate::level_set::classify_mesh_2d(&mesh2d, &crack2d, 0.0, 1e-4);

    // Lift 2D cross-section classification cleanly to all z-layers of the 3D Hex8 block.
    let n_nodes = mesh.num_nodes();
    let n_elems = mesh.num_elems();
    let mut elem_category = vec![ElementCategory::Standard; n_elems];
    for ey in 0..mesh.ny {
        for ex in 0..mesh.nx {
            let cat2d = map2d.elem_category[mesh2d.elem_id(ex, ey)];
            for ez in 0..mesh.nz {
                elem_category[mesh.elem_id(ex, ey, ez)] = cat2d;
            }
        }
    }

    let mut heaviside_dof = vec![None; n_nodes];
    let mut front_dof = vec![None; n_nodes];
    let mut node_h = vec![0.0; n_nodes];
    let mut node_branch = vec![[0.0; 4]; n_nodes];
    let mut heaviside_nodes = Vec::new();
    let mut front_nodes = Vec::new();

    let mut next_dof = 3 * n_nodes;
    for iy in 0..=mesh.ny {
        for ix in 0..=mesh.nx {
            let n2d = mesh2d.node_id(ix, iy);
            let enr = map2d.node_enrichment[n2d];
            for iz in 0..=mesh.nz {
                let nid = mesh.node_id(ix, iy, iz);
                let p = mesh.node_coords(nid);
                node_h[nid] = heaviside(plane.signed_distance(p).0);
                match enr {
                    crate::level_set::NodeEnrichment::Standard => {}
                    crate::level_set::NodeEnrichment::Heaviside => {
                        heaviside_dof[nid] = Some(next_dof);
                        heaviside_nodes.push(nid);
                        next_dof += 3;
                    }
                    crate::level_set::NodeEnrichment::Tip(_) => {
                        front_dof[nid] = Some(next_dof);
                        front_nodes.push(nid);
                        node_branch[nid] = eval_branch_3d(p, &plane, 0).0;
                        next_dof += 12; // 4 branch functions x 3 displacement components
                    }
                }
            }
        }
    }
    let total_dofs = next_dof;

    // 1. Assemble 3D stiffness matrix (lower triangle triplets).
    let d_mat = material.d_matrix();
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(n_elems * 320);
    let mut edofs: Vec<usize> = Vec::with_capacity(128);
    let mut b_cols: Vec<[f64; 6]> = Vec::with_capacity(128);

    for e in 0..n_elems {
        let cat = elem_category[e];
        let nodes = mesh.elem_nodes(e);
        edofs.clear();
        for &nid in &nodes {
            edofs.push(3 * nid);
            edofs.push(3 * nid + 1);
            edofs.push(3 * nid + 2);
            if let Some(hdof) = heaviside_dof[nid] {
                edofs.push(hdof);
                edofs.push(hdof + 1);
                edofs.push(hdof + 2);
            }
            if let Some(fdof) = front_dof[nid] {
                for k in 0..12 {
                    edofs.push(fdof + k);
                }
            }
        }

        let nd = edofs.len();
        let mut ke = vec![0.0_f64; nd * nd];
        let qpts = hex8_quadrature_3d(mesh, e, &plane, cat, &mesh2d, &crack2d);

        for gp in qpts {
            let pos = [gp.x, gp.y, gp.z];
            let [xi, eta, zeta] = mesh.physical_to_ref(e, pos);
            let (n_val, dn) = hex8_shape_and_grad(xi, eta, zeta, mesh.hx(), mesh.hy(), mesh.hz());
            let h_pt = if gp.side != 0 {
                heaviside_side(gp.side)
            } else {
                heaviside(plane.signed_distance(pos).0)
            };

            let mut cached_branch: Option<([f64; 4], [[f64; 3]; 4])> = None;
            b_cols.clear();

            for a in 0..8 {
                let nid = nodes[a];
                let na = n_val[a];
                let [dnx, dny, dnz] = dn[a];

                // Standard 3D DOFs (ux, uy, uz)
                b_cols.push([dnx, 0.0, 0.0, dny, 0.0, dnz]);
                b_cols.push([0.0, dny, 0.0, dnx, dnz, 0.0]);
                b_cols.push([0.0, 0.0, dnz, 0.0, dny, dnx]);

                // Shifted 3D Heaviside DOFs
                if heaviside_dof[nid].is_some() {
                    let sh = shifted_heaviside(h_pt, node_h[nid]);
                    let gx = dnx * sh;
                    let gy = dny * sh;
                    let gz = dnz * sh;
                    b_cols.push([gx, 0.0, 0.0, gy, 0.0, gz]);
                    b_cols.push([0.0, gy, 0.0, gx, gz, 0.0]);
                    b_cols.push([0.0, 0.0, gz, 0.0, gy, gx]);
                }

                // Shifted 3D crack-front Williams branch DOFs
                if front_dof[nid].is_some() {
                    let (f_pt, df_pt) =
                        *cached_branch.get_or_insert_with(|| eval_branch_3d(pos, &plane, gp.side));
                    let f_node = node_branch[nid];
                    for alpha in 0..4 {
                        let sf = f_pt[alpha] - f_node[alpha];
                        let gx = dnx * sf + na * df_pt[alpha][0];
                        let gy = dny * sf + na * df_pt[alpha][1];
                        let gz = dnz * sf + na * df_pt[alpha][2];
                        b_cols.push([gx, 0.0, 0.0, gy, 0.0, gz]);
                        b_cols.push([0.0, gy, 0.0, gx, gz, 0.0]);
                        b_cols.push([0.0, 0.0, gz, 0.0, gy, gx]);
                    }
                }
            }

            let wt = gp.weight;
            for j in 0..nd {
                let bj = b_cols[j];
                let mut db = [0.0; 6];
                for r in 0..6 {
                    db[r] = d_mat[r][0] * bj[0]
                        + d_mat[r][1] * bj[1]
                        + d_mat[r][2] * bj[2]
                        + d_mat[r][3] * bj[3]
                        + d_mat[r][4] * bj[4]
                        + d_mat[r][5] * bj[5];
                }
                for i in j..nd {
                    let bi = b_cols[i];
                    let dot = bi[0] * db[0]
                        + bi[1] * db[1]
                        + bi[2] * db[2]
                        + bi[3] * db[3]
                        + bi[4] * db[4]
                        + bi[5] * db[5];
                    ke[i * nd + j] += wt * dot;
                }
            }
        }

        for j in 0..nd {
            let gj = edofs[j];
            for i in j..nd {
                let gi = edofs[i];
                let val = ke[i * nd + j];
                if val.abs() > 1e-30 {
                    let (r, c) = if gi >= gj { (gi, gj) } else { (gj, gi) };
                    triplets.push((r, c, val));
                }
            }
        }
    }

    // 2. Assemble uniform top (+sigma) and bottom (-sigma) face traction loads.
    let mut f_global = vec![0.0_f64; total_dofs];
    let gl2 = gauss_legendre_1d(2);
    let face_jac = 0.25 * mesh.hx() * mesh.hz();
    for &(iy, ty) in &[(mesh.ny, config.sigma_tension), (0, -config.sigma_tension)] {
        for ex in 0..mesh.nx {
            for ez in 0..mesh.nz {
                let fnodes = [
                    mesh.node_id(ex, iy, ez),
                    mesh.node_id(ex + 1, iy, ez),
                    mesh.node_id(ex + 1, iy, ez + 1),
                    mesh.node_id(ex, iy, ez + 1),
                ];
                for &(eta, wy) in gl2 {
                    for &(xi, wx) in gl2 {
                        let nf = [
                            0.25 * (1.0 - xi) * (1.0 - eta),
                            0.25 * (1.0 + xi) * (1.0 - eta),
                            0.25 * (1.0 + xi) * (1.0 + eta),
                            0.25 * (1.0 - xi) * (1.0 + eta),
                        ];
                        let wj = wx * wy * face_jac;
                        for a in 0..4 {
                            f_global[3 * fnodes[a] + 1] += wj * nf[a] * ty;
                        }
                    }
                }
            }
        }
    }

    // 3. Apply z-symmetric minimal essential constraints (zero parasitic reactions!).
    let mut prescribed: BTreeMap<usize, f64> = BTreeMap::new();
    // In-plane RBM constraints at z = 0 and z = lz on uncracked right face (x = lx)
    for &iz in &[0, mesh.nz] {
        let br = mesh.node_id(mesh.nx, 0, iz);
        let tr = mesh.node_id(mesh.nx, mesh.ny, iz);
        prescribed.insert(3 * br, 0.0);
        prescribed.insert(3 * br + 1, 0.0);
        prescribed.insert(3 * tr, 0.0);
    }
    if config.z_plane_strain_rollers {
        for iy in 0..=mesh.ny {
            for ix in 0..=mesh.nx {
                for &iz in &[0, mesh.nz] {
                    let nid = mesh.node_id(ix, iy, iz);
                    prescribed.insert(3 * nid + 2, 0.0);
                    if let Some(hdof) = heaviside_dof[nid] {
                        prescribed.insert(hdof + 2, 0.0);
                    }
                    if let Some(fdof) = front_dof[nid] {
                        for alpha in 0..4 {
                            prescribed.insert(fdof + 3 * alpha + 2, 0.0);
                        }
                    }
                }
            }
        }
    } else {
        // Free 3D lateral faces: pin uz = 0 at mid-plane (or z = 0 if nz is odd) on right edge
        let iz_mid = mesh.nz / 2;
        let mid_node = mesh.node_id(mesh.nx, 0, iz_mid);
        prescribed.insert(3 * mid_node + 2, 0.0);
    }

    let mut global_to_free = vec![usize::MAX; total_dofs];
    let mut free_to_global = Vec::with_capacity(total_dofs);
    for dof in 0..total_dofs {
        if !prescribed.contains_key(&dof) {
            global_to_free[dof] = free_to_global.len();
            free_to_global.push(dof);
        }
    }
    let n_free = free_to_global.len();
    let mut rhs_free = vec![0.0_f64; n_free];
    for (fi, &gdof) in free_to_global.iter().enumerate() {
        rhs_free[fi] = f_global[gdof];
    }

    let mut free_triplets = Vec::with_capacity(triplets.len());
    for &(r, c, v) in &triplets {
        let fr = global_to_free[r];
        let fc = global_to_free[c];
        if fr != usize::MAX && fc != usize::MAX {
            let (rr, cc) = if fr >= fc { (fr, fc) } else { (fc, fr) };
            free_triplets.push((rr, cc, v));
        } else if fr != usize::MAX && fc == usize::MAX {
            rhs_free[fr] -= v * prescribed[&c];
        } else if fr == usize::MAX && fc != usize::MAX && r != c {
            rhs_free[fc] -= v * prescribed[&r];
        }
    }

    let k_sym = CscMatrix::from_triplets(
        n_free,
        n_free,
        MatrixStorage::SymmetricLower,
        &free_triplets,
    )?;
    let (u_free, backward_error, solver_id) = solve_sparse_spd_with_fallback(&k_sym, &rhs_free)?;

    let mut u = vec![0.0_f64; total_dofs];
    for (&gdof, &val) in &prescribed {
        u[gdof] = val;
    }
    for (fi, &gdof) in free_to_global.iter().enumerate() {
        u[gdof] = u_free[fi];
    }

    if !u.iter().all(|v| v.is_finite()) {
        return Err(xfem_error(
            ErrorCode::NUMERICAL_FAILURE,
            "Non-finite displacement in 3D Hex8 XFEM solution",
        ));
    }

    let mut sol = XfemSolution3D {
        mesh: mesh.clone(),
        plane,
        material,
        config,
        total_dofs,
        heaviside_nodes,
        front_nodes,
        u,
        heaviside_dof,
        front_dof,
        node_h,
        node_branch,
        elem_category,
        backward_error,
        solver_id,
        ki_avg: 0.0,
        ki_per_z_layer: Vec::new(),
    };

    let (ki_avg, ki_layers) = compute_sif_3d(&sol, &mesh2d, &crack2d);
    sol.ki_avg = ki_avg;
    sol.ki_per_z_layer = ki_layers;
    Ok(sol)
}

impl XfemSolution3D {
    /// Evaluates the exact 3D XFEM displacement `[ux, uy, uz]` at `pos` inside `elem`.
    pub fn eval_displacement_in_elem(&self, elem: usize, pos: [f64; 3], side: i8) -> [f64; 3] {
        let [xi, eta, zeta] = self.mesh.physical_to_ref(elem, pos);
        let (n_val, _) = hex8_shape_and_grad(
            xi,
            eta,
            zeta,
            self.mesh.hx(),
            self.mesh.hy(),
            self.mesh.hz(),
        );
        let nodes = self.mesh.elem_nodes(elem);
        let h_pt = if side != 0 {
            heaviside_side(side)
        } else {
            heaviside(self.plane.signed_distance(pos).0)
        };
        let mut cached_branch: Option<[f64; 4]> = None;
        let mut disp = [0.0; 3];

        for a in 0..8 {
            let nid = nodes[a];
            let na = n_val[a];
            disp[0] += na * self.u[3 * nid];
            disp[1] += na * self.u[3 * nid + 1];
            disp[2] += na * self.u[3 * nid + 2];

            if let Some(hdof) = self.heaviside_dof[nid] {
                let psi = na * shifted_heaviside(h_pt, self.node_h[nid]);
                disp[0] += psi * self.u[hdof];
                disp[1] += psi * self.u[hdof + 1];
                disp[2] += psi * self.u[hdof + 2];
            }
            if let Some(fdof) = self.front_dof[nid] {
                let f_pt = *cached_branch
                    .get_or_insert_with(|| eval_branch_3d(pos, &self.plane, side).0);
                let f_node = self.node_branch[nid];
                for alpha in 0..4 {
                    let phi = na * (f_pt[alpha] - f_node[alpha]);
                    disp[0] += phi * self.u[fdof + 3 * alpha];
                    disp[1] += phi * self.u[fdof + 3 * alpha + 1];
                    disp[2] += phi * self.u[fdof + 3 * alpha + 2];
                }
            }
        }
        disp
    }

    /// Evaluates 3D displacement gradient `grad[i][j] = du_i/dx_j` and 3D Cauchy stress
    /// `[sxx, syy, szz, txy, tyz, tzx]` at `pos` inside `elem`.
    pub fn eval_grad_u_and_stress_in_elem(
        &self,
        elem: usize,
        pos: [f64; 3],
        side: i8,
    ) -> ([[f64; 3]; 3], [f64; 6]) {
        let [xi, eta, zeta] = self.mesh.physical_to_ref(elem, pos);
        let (n_val, dn) = hex8_shape_and_grad(
            xi,
            eta,
            zeta,
            self.mesh.hx(),
            self.mesh.hy(),
            self.mesh.hz(),
        );
        let nodes = self.mesh.elem_nodes(elem);
        let h_pt = if side != 0 {
            heaviside_side(side)
        } else {
            heaviside(self.plane.signed_distance(pos).0)
        };
        let mut cached_branch: Option<([f64; 4], [[f64; 3]; 4])> = None;
        let mut grad = [[0.0; 3]; 3];

        for a in 0..8 {
            let nid = nodes[a];
            let na = n_val[a];
            let [dnx, dny, dnz] = dn[a];
            for comp in 0..3 {
                let u_c = self.u[3 * nid + comp];
                grad[comp][0] += dnx * u_c;
                grad[comp][1] += dny * u_c;
                grad[comp][2] += dnz * u_c;
            }
            if let Some(hdof) = self.heaviside_dof[nid] {
                let sh = shifted_heaviside(h_pt, self.node_h[nid]);
                for comp in 0..3 {
                    let a_c = self.u[hdof + comp];
                    grad[comp][0] += dnx * sh * a_c;
                    grad[comp][1] += dny * sh * a_c;
                    grad[comp][2] += dnz * sh * a_c;
                }
            }
            if let Some(fdof) = self.front_dof[nid] {
                let (f_pt, df_pt) = *cached_branch
                    .get_or_insert_with(|| eval_branch_3d(pos, &self.plane, side));
                let f_node = self.node_branch[nid];
                for alpha in 0..4 {
                    let sf = f_pt[alpha] - f_node[alpha];
                    let gx = dnx * sf + na * df_pt[alpha][0];
                    let gy = dny * sf + na * df_pt[alpha][1];
                    let gz = dnz * sf + na * df_pt[alpha][2];
                    for comp in 0..3 {
                        let b_c = self.u[fdof + 3 * alpha + comp];
                        grad[comp][0] += gx * b_c;
                        grad[comp][1] += gy * b_c;
                        grad[comp][2] += gz * b_c;
                    }
                }
            }
        }

        let strain = [
            grad[0][0],
            grad[1][1],
            grad[2][2],
            grad[0][1] + grad[1][0],
            grad[1][2] + grad[2][1],
            grad[2][0] + grad[0][2],
        ];
        let stress = self.material.stress_from_strain(strain);
        (grad, stress)
    }

    /// Evaluates the 3D Crack Opening Displacement profile across thickness `z` at `x_pos`.
    pub fn cod_across_thickness(&self, x_pos: f64, n_z_samples: usize) -> Vec<CodSample3D> {
        let mut out = Vec::with_capacity(n_z_samples);
        for k in 0..n_z_samples {
            let frac = if n_z_samples <= 1 {
                0.5
            } else {
                (k as f64) / ((n_z_samples - 1) as f64)
            };
            let z = frac * self.mesh.lz;
            let pos = [x_pos, self.config.y_crack, z];
            if let Some(elem) = self.mesh.locate_elem(pos) {
                let u_up = self.eval_displacement_in_elem(elem, pos, 1);
                let u_dn = self.eval_displacement_in_elem(elem, pos, -1);
                out.push(CodSample3D {
                    x: x_pos,
                    z,
                    u_upper_y: u_up[1],
                    u_lower_y: u_dn[1],
                    cod_y: u_up[1] - u_dn[1],
                });
            }
        }
        out
    }

    /// Extracts the 3D exterior surface mesh split cleanly along the planar crack (`y = y_crack`)
    /// so that upper and lower crack lips separate visibly when scaled in WebGL!
    pub fn extract_split_surface_mesh(&self) -> SplitSurfaceMesh {
        let h_min = self.mesh.hx().min(self.mesh.hy()).min(self.mesh.hz());
        let quant = 1e6 / h_min.max(1e-12);
        let y_c = self.config.y_crack;
        let a_c = self.config.crack_length;
        let tol = 1e-6 * h_min;

        let mut vert_map: BTreeMap<(i64, i64, i64, i8), usize> = BTreeMap::new();
        let mut vertices: Vec<[f64; 3]> = Vec::new();
        let mut displacements: Vec<[f64; 3]> = Vec::new();
        let mut vm_sum: Vec<f64> = Vec::new();
        let mut vm_cnt: Vec<usize> = Vec::new();
        let mut triangles: Vec<[usize; 3]> = Vec::new();
        let mut edge_set: BTreeSet<[usize; 2]> = BTreeSet::new();
        let mut aux_edge_set: BTreeSet<[usize; 2]> = BTreeSet::new();

        let is_primary_edge_3d = |p: [f64; 3], q: [f64; 3], orig_b: [f64; 6]| -> bool {
            let [ox0, ox1, oy0, oy1, oz0, oz1] = orig_b;
            let on_x = ((p[0] - ox0).abs() <= tol && (q[0] - ox0).abs() <= tol)
                || ((p[0] - ox1).abs() <= tol && (q[0] - ox1).abs() <= tol);
            let on_y = ((p[1] - oy0).abs() <= tol && (q[1] - oy0).abs() <= tol)
                || ((p[1] - oy1).abs() <= tol && (q[1] - oy1).abs() <= tol);
            let on_z = ((p[2] - oz0).abs() <= tol && (q[2] - oz0).abs() <= tol)
                || ((p[2] - oz1).abs() <= tol && (q[2] - oz1).abs() <= tol);
            let face_hits = (on_x as u8) + (on_y as u8) + (on_z as u8);
            if face_hits >= 2 {
                return true;
            }
            // Physical crack lip / front edges (y = y_c, x <= a_c)
            let on_crack = (p[1] - y_c).abs() <= tol
                && (q[1] - y_c).abs() <= tol
                && p[0] <= a_c + tol
                && q[0] <= a_c + tol;
            on_crack
        };

        let classify_side = |p: [f64; 3], sub_side: i8| -> i8 {
            if (p[1] - y_c).abs() <= tol && p[0] < a_c - tol {
                sub_side
            } else {
                0
            }
        };

        let mut get_or_insert = |elem: usize, p: [f64; 3], sub_side: i8, vm: f64| -> usize {
            let s_key = classify_side(p, sub_side);
            let key = (
                (p[0] * quant).round() as i64,
                (p[1] * quant).round() as i64,
                (p[2] * quant).round() as i64,
                s_key,
            );
            if let Some(&idx) = vert_map.get(&key) {
                vm_sum[idx] += vm;
                vm_cnt[idx] += 1;
                idx
            } else {
                let idx = vertices.len();
                vert_map.insert(key, idx);
                vertices.push(p);
                let eval_side = if s_key != 0 { s_key } else { sub_side };
                let u = self.eval_displacement_in_elem(elem, p, eval_side);
                displacements.push(u);
                vm_sum.push(vm);
                vm_cnt.push(1);
                idx
            }
        };

        let mut add_quad = |elem: usize, orig_b: [f64; 6], q: [[f64; 3]; 4], sub_side: i8, vm: f64| {
            let ids = [
                get_or_insert(elem, q[0], sub_side, vm),
                get_or_insert(elem, q[1], sub_side, vm),
                get_or_insert(elem, q[2], sub_side, vm),
                get_or_insert(elem, q[3], sub_side, vm),
            ];
            triangles.push([ids[0], ids[1], ids[2]]);
            triangles.push([ids[0], ids[2], ids[3]]);
            for (i, j) in [(0usize, 1usize), (1, 2), (2, 3), (3, 0)] {
                let (a, b) = (ids[i], ids[j]);
                let key = if a < b { [a, b] } else { [b, a] };
                if is_primary_edge_3d(q[i], q[j], orig_b) {
                    edge_set.insert(key);
                } else {
                    aux_edge_set.insert(key);
                }
            }
        };

        // Emit exterior faces of every Hex8, splitting Split and Tip Hex8 along y = y_crack!
        let mut add_sub_box_exterior = |elem: usize,
                                        orig_b: [f64; 6],
                                        box_b: [f64; 6],
                                        sub_side: i8,
                                        expose_y_min: bool,
                                        expose_y_max: bool,
                                        ex: usize,
                                        ey: usize,
                                        ez: usize,
                                        is_left_half: bool,
                                        is_right_half: bool| {
            let [x0, x1, y0, y1, z0, z1] = box_b;
            let cx = 0.5 * (x0 + x1);
            let cy = 0.5 * (y0 + y1);
            let cz = 0.5 * (z0 + z1);
            let (_, stress) = self.eval_grad_u_and_stress_in_elem(elem, [cx, cy, cz], sub_side);
            let vm = ElasticMaterial3D::von_mises(stress);

            // z = 0 front exterior face (normal -z)
            if ez == 0 {
                add_quad(
                    elem,
                    orig_b,
                    [[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]],
                    sub_side,
                    vm,
                );
            }
            // z = lz back exterior face (normal +z)
            if ez + 1 == self.mesh.nz {
                add_quad(
                    elem,
                    orig_b,
                    [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
                    sub_side,
                    vm,
                );
            }
            // x = 0 left exterior face (normal -x)
            if ex == 0 && is_left_half {
                add_quad(
                    elem,
                    orig_b,
                    [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]],
                    sub_side,
                    vm,
                );
            }
            // x = lx right exterior face (normal +x)
            if ex + 1 == self.mesh.nx && is_right_half {
                add_quad(
                    elem,
                    orig_b,
                    [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
                    sub_side,
                    vm,
                );
            }
            // y = 0 bottom exterior face OR exposed upper crack lip (normal -y)
            if (ey == 0 && sub_side <= 0) || expose_y_min {
                add_quad(
                    elem,
                    orig_b,
                    [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
                    sub_side,
                    vm,
                );
            }
            // y = ly top exterior face OR exposed lower crack lip (normal +y)
            if (ey + 1 == self.mesh.ny && sub_side >= 0) || expose_y_max {
                add_quad(
                    elem,
                    orig_b,
                    [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]],
                    sub_side,
                    vm,
                );
            }
        };

        for e in 0..self.mesh.num_elems() {
            let (ex, ey, ez) = self.mesh.elem_ijk(e);
            let orig_b = self.mesh.elem_bounds(e);
            let [x0, x1, y0, y1, z0, z1] = orig_b;
            let cat = self.elem_category[e];

            match cat {
                ElementCategory::Split => {
                    // Upper half [y_crack, y1] with exposed crack lip on y_min = y_crack
                    add_sub_box_exterior(
                        e,
                        orig_b,
                        [x0, x1, y_c, y1, z0, z1],
                        1,
                        true,
                        ey + 1 == self.mesh.ny,
                        ex,
                        ey,
                        ez,
                        true,
                        true,
                    );
                    // Lower half [y0, y_crack] with exposed crack lip on y_max = y_crack
                    add_sub_box_exterior(
                        e,
                        orig_b,
                        [x0, x1, y0, y_c, z0, z1],
                        -1,
                        ey == 0,
                        true,
                        ex,
                        ey,
                        ez,
                        true,
                        true,
                    );
                }
                ElementCategory::Tip(_) => {
                    // Behind crack front [x0, a_c]: split into upper/lower crack lips!
                    if a_c > x0 + tol {
                        add_sub_box_exterior(
                            e,
                            orig_b,
                            [x0, a_c, y_c, y1, z0, z1],
                            1,
                            true,
                            ey + 1 == self.mesh.ny,
                            ex,
                            ey,
                            ez,
                            true,
                            false,
                        );
                        add_sub_box_exterior(
                            e,
                            orig_b,
                            [x0, a_c, y0, y_c, z0, z1],
                            -1,
                            ey == 0,
                            true,
                            ex,
                            ey,
                            ez,
                            true,
                            false,
                        );
                    }
                    // Ahead of crack front [a_c, x1]: continuous ligament (split at y_c only to share front vertices)
                    if x1 > a_c + tol {
                        add_sub_box_exterior(
                            e,
                            orig_b,
                            [a_c, x1, y_c, y1, z0, z1],
                            1,
                            false,
                            ey + 1 == self.mesh.ny,
                            ex,
                            ey,
                            ez,
                            false,
                            true,
                        );
                        add_sub_box_exterior(
                            e,
                            orig_b,
                            [a_c, x1, y0, y_c, z0, z1],
                            -1,
                            ey == 0,
                            false,
                            ex,
                            ey,
                            ez,
                            false,
                            true,
                        );
                    }
                }
                ElementCategory::Standard | ElementCategory::Blending => {
                    let cy = 0.5 * (y0 + y1);
                    let side = if cy >= y_c { 1 } else { -1 };
                    add_sub_box_exterior(
                        e,
                        orig_b,
                        [x0, x1, y0, y1, z0, z1],
                        side,
                        ey == 0,
                        ey + 1 == self.mesh.ny,
                        ex,
                        ey,
                        ez,
                        true,
                        true,
                    );
                }
            }
        }

        aux_edge_set.retain(|e| !edge_set.contains(e));

        let von_mises: Vec<f64> = vm_sum
            .iter()
            .zip(&vm_cnt)
            .map(|(&s, &c)| if c > 0 { s / (c as f64) } else { 0.0 })
            .collect();

        SplitSurfaceMesh {
            vertices,
            triangles,
            edges: edge_set.into_iter().collect(),
            aux_edges: aux_edge_set.into_iter().collect(),
            displacements,
            von_mises,
        }
    }
}

/// Computes thickness-averaged 3D Mode-I Stress Intensity Factor `K_I` and per-`z`-layer `K_I(z_k)`
/// using the 3D Domain Interaction Integral (`M`-integral) with plane-strain Mode-I auxiliary field.
fn compute_sif_3d(sol: &XfemSolution3D, mesh2d: &Mesh2D, crack2d: &Crack2D) -> (f64, Vec<f64>) {
    let mesh = &sol.mesh;
    let mat2d = ElasticMaterial2D::try_new(
        sol.material.e,
        sol.material.nu,
        1.0,
        PlaneMode::PlaneStrain,
    )
    .unwrap();
    let e_star = mat2d.e_star();
    let r_q = sol.config.q_radius_factor * mesh2d.h_char();
    let r_q2 = r_q * r_q;
    let tip_x = sol.config.crack_length;
    let tip_y = sol.config.y_crack;

    // 2D plateau q(x, y) extruded uniformly across z (dq/dz = 0)
    let mut q_nodal_2d = vec![0.0_f64; mesh2d.num_nodes()];
    for i in 0..mesh2d.num_nodes() {
        let p = mesh2d.node_coords(i);
        let d2 = (p[0] - tip_x).powi(2) + (p[1] - tip_y).powi(2);
        if d2 <= r_q2 {
            q_nodal_2d[i] = 1.0;
        }
    }

    let mut m_per_layer = vec![0.0_f64; mesh.nz];

    for ey in 0..mesh.ny {
        for ex in 0..mesh.nx {
            let e2d = mesh2d.elem_id(ex, ey);
            let n2 = mesh2d.elem_nodes(e2d);
            let qe = [
                q_nodal_2d[n2[0]],
                q_nodal_2d[n2[1]],
                q_nodal_2d[n2[2]],
                q_nodal_2d[n2[3]],
            ];
            let qs: f64 = qe.iter().sum();
            if qs <= 0.0 || qs >= 4.0 {
                continue;
            }

            for ez in 0..mesh.nz {
                let elem = mesh.elem_id(ex, ey, ez);
                let cat = sol.elem_category[elem];
                let qpts = match cat {
                    ElementCategory::Standard | ElementCategory::Blending => {
                        hex8_quadrature_3d(mesh, elem, &sol.plane, ElementCategory::Blending, mesh2d, crack2d)
                    }
                    _ => hex8_quadrature_3d(mesh, elem, &sol.plane, cat, mesh2d, crack2d),
                };

                for gp in qpts {
                    let pos = [gp.x, gp.y, gp.z];
                    let [xi, eta] = mesh2d.physical_to_ref(e2d, [gp.x, gp.y]);
                    let (_, dn2) = crate::solver::quad4_shape_and_grad(
                        xi,
                        eta,
                        mesh.hx(),
                        mesh.hy(),
                    );
                    let mut dq_dx = 0.0;
                    let mut dq_dy = 0.0;
                    for a in 0..4 {
                        dq_dx += dn2[a][0] * qe[a];
                        dq_dy += dn2[a][1] * qe[a];
                    }

                    let (grad3, stress3) = sol.eval_grad_u_and_stress_in_elem(elem, pos, gp.side);
                    let stress_inplane = [stress3[0], stress3[1], stress3[3]];
                    let du_dx1 = [grad3[0][0], grad3[1][0]];

                    let (r, theta, _, _) = sol.plane.local_polar(pos);
                    let aux1 = auxiliary_mode1(r, theta, mat2d);
                    m_per_layer[ez] += gp.weight
                        * interaction_integrand_local(
                            stress_inplane,
                            du_dx1,
                            &aux1,
                            [dq_dx, dq_dy],
                        );
                }
            }
        }
    }

    let hz = mesh.hz();
    let ki_layers: Vec<f64> = m_per_layer
        .iter()
        .map(|&m| 0.5 * e_star * (m / hz))
        .collect();
    let ki_avg = ki_layers.iter().sum::<f64>() / (mesh.nz as f64);
    (ki_avg, ki_layers)
}
