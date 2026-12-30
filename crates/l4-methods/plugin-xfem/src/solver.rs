//! 2D XFEM linear elasticity assembly (plane stress / plane strain) on a regular Quad4
//! background mesh with shifted Heaviside and Williams crack-tip branch enrichments,
//! sparse direct solve via L2 `plugin-solvers` (`FaerLlt` / `FaerLu`), COD evaluation,
//! and crack-split visualization mesh extraction.

use std::collections::{BTreeMap, BTreeSet};

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::telemetry::{ErrorCode, KernelResult};
use kits::algebra::linear_backward_error;
use plugin_materials::Elastic;
use plugin_solvers::{solvers, SolverOptions, SOLVER_FAER_LLT_ID, SOLVER_FAER_LU_ID};
use serde::{Deserialize, Serialize};

use crate::enrichment::{eval_branch_at_point, heaviside, heaviside_side, shifted_heaviside};
use crate::level_set::{
    classify_mesh_2d, Crack2D, ElementCategory, EnrichmentMap, Mesh2D, NodeEnrichment,
};
use crate::mesh2d::is_edge_on_polygon_boundary;
use crate::quadrature::{element_quadrature_2d, gauss_legendre_1d, subdivide_element_2d};
use crate::xfem_error;

/// 2D elasticity constitutive reduction mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlaneMode {
    PlaneStress,
    PlaneStrain,
}

/// Homogeneous isotropic 2D linear elastic material validated against L3 `plugin_materials::Elastic`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ElasticMaterial2D {
    pub e: f64,
    pub nu: f64,
    pub thickness: f64,
    pub mode: PlaneMode,
}

impl ElasticMaterial2D {
    pub fn try_new(e: f64, nu: f64, thickness: f64, mode: PlaneMode) -> KernelResult<Self> {
        let _l3_check = Elastic::try_new(e, nu)?;
        if !thickness.is_finite() || thickness <= 0.0 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "ElasticMaterial2D thickness must be finite and > 0",
            ));
        }
        Ok(Self {
            e,
            nu,
            thickness,
            mode,
        })
    }

    /// Shear modulus `mu = E / (2 (1 + nu))`.
    #[inline]
    pub fn mu(&self) -> f64 {
        self.e / (2.0 * (1.0 + self.nu))
    }

    /// Effective LEFM modulus `E*` (`E` for plane stress, `E / (1 - nu^2)` for plane strain).
    #[inline]
    pub fn e_star(&self) -> f64 {
        match self.mode {
            PlaneMode::PlaneStress => self.e,
            PlaneMode::PlaneStrain => self.e / (1.0 - self.nu * self.nu),
        }
    }

    /// Kolosov constant `kappa` (`(3-nu)/(1+nu)` for plane stress, `3 - 4 nu` for plane strain).
    #[inline]
    pub fn kolosov_kappa(&self) -> f64 {
        match self.mode {
            PlaneMode::PlaneStress => (3.0 - self.nu) / (1.0 + self.nu),
            PlaneMode::PlaneStrain => 3.0 - 4.0 * self.nu,
        }
    }

    /// 3x3 constitutive matrix `D` in Voigt order `[xx, yy, xy]` (engineering shear `gamma_xy`).
    #[inline]
    pub fn d_matrix(&self) -> [[f64; 3]; 3] {
        match self.mode {
            PlaneMode::PlaneStress => {
                let c = self.e / (1.0 - self.nu * self.nu);
                [
                    [c, c * self.nu, 0.0],
                    [c * self.nu, c, 0.0],
                    [0.0, 0.0, c * 0.5 * (1.0 - self.nu)],
                ]
            }
            PlaneMode::PlaneStrain => {
                let c = self.e / ((1.0 + self.nu) * (1.0 - 2.0 * self.nu));
                [
                    [c * (1.0 - self.nu), c * self.nu, 0.0],
                    [c * self.nu, c * (1.0 - self.nu), 0.0],
                    [0.0, 0.0, c * 0.5 * (1.0 - 2.0 * self.nu)],
                ]
            }
        }
    }

    /// Computes `[s_xx, s_yy, t_xy]` from `[e_xx, e_yy, gamma_xy]`.
    #[inline]
    pub fn stress_from_strain(&self, eps: [f64; 3]) -> [f64; 3] {
        let d = self.d_matrix();
        [
            d[0][0] * eps[0] + d[0][1] * eps[1],
            d[1][0] * eps[0] + d[1][1] * eps[1],
            d[2][2] * eps[2],
        ]
    }

    /// Equivalent von Mises stress from 2D stress `[s_xx, s_yy, t_xy]`.
    #[inline]
    pub fn von_mises(&self, s: [f64; 3]) -> f64 {
        let szz = match self.mode {
            PlaneMode::PlaneStress => 0.0,
            PlaneMode::PlaneStrain => self.nu * (s[0] + s[1]),
        };
        let d1 = s[0] - s[1];
        let d2 = s[1] - szz;
        let d3 = szz - s[0];
        (0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * s[2] * s[2]).sqrt()
    }
}

/// Rectangular domain boundary side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeSide {
    Bottom,
    Top,
    Left,
    Right,
}

/// Uniform traction `[tx, ty]` applied along a rectangular boundary edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EdgeTraction {
    pub edge: EdgeSide,
    pub tx: f64,
    pub ty: f64,
}

/// Prescribed Dirichlet displacement on a standard background nodal DOF (`comp`: `0 = ux`, `1 = uy`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NodalConstraint2D {
    pub node: usize,
    pub comp: usize,
    pub value: f64,
}

/// Uniform traction `[tx, ty]` applied directly to an arbitrary boundary segment `(n0, n1)`
/// on an unstructured 2D mesh (curved edges, holes, inclined boundaries).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SegmentTraction2D {
    pub n0: usize,
    pub n1: usize,
    pub tx: f64,
    pub ty: f64,
}

/// Complete boundary conditions (tractions + essential constraints) for 2D XFEM.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BoundaryConditions2D {
    pub tractions: Vec<EdgeTraction>,
    #[serde(default)]
    pub segment_tractions: Vec<SegmentTraction2D>,
    pub constraints: Vec<NodalConstraint2D>,
}

/// Collects all boundary edge segments `(n0, n1, length)` lying on `side` of any structured or
/// unstructured 2D mesh (works seamlessly on `Tri3`, `Quad4`, mixed, and holed domains).
pub fn collect_edge_side_segments_2d(mesh: &Mesh2D, side: EdgeSide) -> Vec<(usize, usize, f64)> {
    if mesh.is_structured() {
        return match side {
            EdgeSide::Bottom => (0..mesh.nx)
                .map(|ex| (mesh.node_id(ex, 0), mesh.node_id(ex + 1, 0), mesh.hx()))
                .collect(),
            EdgeSide::Top => (0..mesh.nx)
                .map(|ex| {
                    (
                        mesh.node_id(ex, mesh.ny),
                        mesh.node_id(ex + 1, mesh.ny),
                        mesh.hx(),
                    )
                })
                .collect(),
            EdgeSide::Left => (0..mesh.ny)
                .map(|ey| (mesh.node_id(0, ey), mesh.node_id(0, ey + 1), mesh.hy()))
                .collect(),
            EdgeSide::Right => (0..mesh.ny)
                .map(|ey| {
                    (
                        mesh.node_id(mesh.nx, ey),
                        mesh.node_id(mesh.nx, ey + 1),
                        mesh.hy(),
                    )
                })
                .collect(),
        };
    }

    let tol = 1e-6 * mesh.h_char().max(1e-12);
    let mut segs = Vec::new();
    for [n0, n1] in mesh.boundary_edges() {
        let p0 = mesh.node_coords(n0);
        let p1 = mesh.node_coords(n1);
        let on_side = match side {
            EdgeSide::Bottom => {
                (p0[1] - mesh.y_min).abs() <= tol && (p1[1] - mesh.y_min).abs() <= tol
            }
            EdgeSide::Top => {
                (p0[1] - mesh.y_max).abs() <= tol && (p1[1] - mesh.y_max).abs() <= tol
            }
            EdgeSide::Left => {
                (p0[0] - mesh.x_min).abs() <= tol && (p1[0] - mesh.x_min).abs() <= tol
            }
            EdgeSide::Right => {
                (p0[0] - mesh.x_max).abs() <= tol && (p1[0] - mesh.x_max).abs() <= tol
            }
        };
        if on_side {
            let len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
            if len > 1e-14 {
                segs.push((n0, n1, len));
            }
        }
    }
    segs
}

impl BoundaryConditions2D {
    /// Self-equilibrating uniform uniaxial tension `sigma` along `+Y` (top) and `-Y` (bottom)
    /// with minimal 3-DOF rigid-body-mode elimination on the uncracked right corners
    /// `(x_max, y_min)` (`ux = uy = 0`) and `(x_max, y_max)` (`ux = 0`).
    /// Works on both structured and arbitrary unstructured / holed 2D meshes.
    pub fn uniaxial_tension_y(mesh: &Mesh2D, sigma: f64) -> Self {
        let br = mesh.nearest_node([mesh.x_max, mesh.y_min]);
        let tr = mesh.nearest_node([mesh.x_max, mesh.y_max]);
        Self {
            tractions: vec![
                EdgeTraction {
                    edge: EdgeSide::Top,
                    tx: 0.0,
                    ty: sigma,
                },
                EdgeTraction {
                    edge: EdgeSide::Bottom,
                    tx: 0.0,
                    ty: -sigma,
                },
            ],
            segment_tractions: Vec::new(),
            constraints: vec![
                NodalConstraint2D {
                    node: br,
                    comp: 0,
                    value: 0.0,
                },
                NodalConstraint2D {
                    node: br,
                    comp: 1,
                    value: 0.0,
                },
                NodalConstraint2D {
                    node: tr,
                    comp: 0,
                    value: 0.0,
                },
            ],
        }
    }
}

/// Configuration parameters for 2D XFEM enrichment and assembly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct XfemConfig2D {
    /// Geometrical tip enrichment radius in multiples of `h_char` (`0.0` = tip element only).
    pub tip_enrich_radius_factor: f64,
    /// Minimum support area ratio `min(A+, A-)/(A+ + A-)` to keep a Heaviside DOF.
    pub area_ratio_tol: f64,
}

impl Default for XfemConfig2D {
    fn default() -> Self {
        Self {
            tip_enrich_radius_factor: 0.0,
            area_ratio_tol: 1e-4,
        }
    }
}

/// Global DOF numbering for 2D XFEM (standard + shifted Heaviside + shifted Williams branches).
#[derive(Debug, Clone)]
pub struct DofTable2D {
    pub num_std_dofs: usize,
    pub total_dofs: usize,
    /// Starting DOF index for Heaviside `(a_x, a_y)` if node is Heaviside-enriched.
    pub heaviside_dof: Vec<Option<usize>>,
    /// `(tip_idx, start_dof)` for the 8 branch DOFs `(b1_x, b1_y, ..., b4_x, b4_y)`.
    pub tip_dof: Vec<Option<(usize, usize)>>,
    /// Precomputed nodal Heaviside values `H(x_I)` for shifting.
    pub node_h: Vec<f64>,
    /// Precomputed nodal branch values `F_1..F_4(x_I)` for tip-enriched nodes.
    pub node_branch: Vec<[f64; 4]>,
}

impl DofTable2D {
    pub fn build(mesh: &Mesh2D, map: &EnrichmentMap) -> Self {
        let n = mesh.num_nodes();
        let num_std_dofs = 2 * n;
        let mut next_dof = num_std_dofs;
        let mut heaviside_dof = vec![None; n];
        let mut tip_dof = vec![None; n];
        let mut node_h = vec![0.0; n];
        let mut node_branch = vec![[0.0; 4]; n];

        for i in 0..n {
            node_h[i] = heaviside(map.node_phi[i]);
            match map.node_enrichment[i] {
                NodeEnrichment::Standard => {}
                NodeEnrichment::Heaviside => {
                    heaviside_dof[i] = Some(next_dof);
                    next_dof += 2;
                }
                NodeEnrichment::Tip(t_idx) => {
                    tip_dof[i] = Some((t_idx, next_dof));
                    next_dof += 8;
                    let tip = &map.tips[t_idx];
                    let (vals, _) = eval_branch_at_point(mesh.node_coords(i), tip, None);
                    node_branch[i] = vals;
                }
            }
        }

        Self {
            num_std_dofs,
            total_dofs: next_dof,
            heaviside_dof,
            tip_dof,
            node_h,
            node_branch,
        }
    }
}

/// Quad4 bilinear shape functions `N` and physical gradients `[dN/dx, dN/dy]` at `(xi, eta)`.
#[inline]
pub fn quad4_shape_and_grad(xi: f64, eta: f64, hx: f64, hy: f64) -> ([f64; 4], [[f64; 2]; 4]) {
    let n = [
        0.25 * (1.0 - xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 - eta),
        0.25 * (1.0 + xi) * (1.0 + eta),
        0.25 * (1.0 - xi) * (1.0 + eta),
    ];
    let inv_hx = 2.0 / hx;
    let inv_hy = 2.0 / hy;
    let dn = [
        [-0.25 * (1.0 - eta) * inv_hx, -0.25 * (1.0 - xi) * inv_hy],
        [0.25 * (1.0 - eta) * inv_hx, -0.25 * (1.0 + xi) * inv_hy],
        [0.25 * (1.0 + eta) * inv_hx, 0.25 * (1.0 + xi) * inv_hy],
        [-0.25 * (1.0 + eta) * inv_hx, 0.25 * (1.0 - xi) * inv_hy],
    ];
    (n, dn)
}

/// Crack Opening Displacement (COD) sample along the crack polyline.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CodSample2D {
    pub s: f64,
    pub pos: [f64; 2],
    pub delta_un: f64,
    pub delta_ut: f64,
}

/// Crack-split 2D/3D surface mesh with duplicated crack-face vertices for direct WebGL / Matplotlib
/// deformed visualization (dragging Deformation Scale visibly opens the crack!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitSurfaceMesh {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    /// Primary structural background element edges + opened crack-face edges.
    pub edges: Vec<[usize; 2]>,
    /// Faint interior sub-triangulation / sub-cell auxiliary edges used for XFEM integration.
    #[serde(default)]
    pub aux_edges: Vec<[usize; 2]>,
    pub displacements: Vec<[f64; 3]>,
    pub von_mises: Vec<f64>,
}

/// Solved 2D XFEM state containing nodal & enriched DOFs and field evaluation helpers.
#[derive(Debug, Clone)]
pub struct XfemSolution2D {
    pub mesh: Mesh2D,
    pub crack: Crack2D,
    pub material: ElasticMaterial2D,
    pub enrichment: EnrichmentMap,
    pub dof_table: DofTable2D,
    pub u: Vec<f64>,
    pub backward_error: f64,
    pub solver_id: String,
}

impl XfemSolution2D {
    /// Evaluates the exact XFEM displacement `[ux, uy]` at point `pos` inside `elem`
    /// with optional crack side disambiguation (`side = +1` or `-1` for crack faces).
    pub fn eval_displacement_in_elem(&self, elem: usize, pos: [f64; 2], side: i8) -> [f64; 2] {
        let (n_val, _, nn_e) = self.mesh.eval_shape_and_grad(elem, pos);
        let nodes = self.mesh.elem_nodes_slice(elem);
        let h_pt = if side != 0 {
            heaviside_side(side)
        } else {
            heaviside(self.crack.signed_distance(pos).0)
        };

        let mut ux = 0.0;
        let mut uy = 0.0;
        let mut cached_branch: [Option<[f64; 4]>; 2] = [None, None];

        for a in 0..nn_e {
            let nid = nodes[a];
            let na = n_val[a];
            ux += na * self.u[2 * nid];
            uy += na * self.u[2 * nid + 1];

            if let Some(hdof) = self.dof_table.heaviside_dof[nid] {
                let psi = na * shifted_heaviside(h_pt, self.dof_table.node_h[nid]);
                ux += psi * self.u[hdof];
                uy += psi * self.u[hdof + 1];
            }
            if let Some((tip_idx, tdof)) = self.dof_table.tip_dof[nid] {
                let f_pt = *cached_branch[tip_idx].get_or_insert_with(|| {
                    let s_opt = if side != 0 { Some(side) } else { None };
                    eval_branch_at_point(pos, &self.enrichment.tips[tip_idx], s_opt).0
                });
                let f_node = self.dof_table.node_branch[nid];
                for alpha in 0..4 {
                    let phi = na * (f_pt[alpha] - f_node[alpha]);
                    ux += phi * self.u[tdof + 2 * alpha];
                    uy += phi * self.u[tdof + 2 * alpha + 1];
                }
            }
        }
        [ux, uy]
    }

    /// Evaluates global displacement gradient `[[dux/dx, dux/dy], [duy/dx, duy/dy]]`
    /// and global Cauchy stress `[s_xx, s_yy, t_xy]` at `pos` inside `elem`.
    pub fn eval_grad_u_and_stress_in_elem(
        &self,
        elem: usize,
        pos: [f64; 2],
        side: i8,
    ) -> ([[f64; 2]; 2], [f64; 3]) {
        let (n_val, dn, nn_e) = self.mesh.eval_shape_and_grad(elem, pos);
        let nodes = self.mesh.elem_nodes_slice(elem);
        let h_pt = if side != 0 {
            heaviside_side(side)
        } else {
            heaviside(self.crack.signed_distance(pos).0)
        };

        let mut grad = [[0.0; 2]; 2];
        let mut cached_branch: [Option<([f64; 4], [[f64; 2]; 4])>; 2] = [None, None];

        for a in 0..nn_e {
            let nid = nodes[a];
            let na = n_val[a];
            let dnx = dn[a][0];
            let dny = dn[a][1];

            let u0 = self.u[2 * nid];
            let u1 = self.u[2 * nid + 1];
            grad[0][0] += dnx * u0;
            grad[0][1] += dny * u0;
            grad[1][0] += dnx * u1;
            grad[1][1] += dny * u1;

            if let Some(hdof) = self.dof_table.heaviside_dof[nid] {
                let sh = shifted_heaviside(h_pt, self.dof_table.node_h[nid]);
                let ax = self.u[hdof];
                let ay = self.u[hdof + 1];
                grad[0][0] += dnx * sh * ax;
                grad[0][1] += dny * sh * ax;
                grad[1][0] += dnx * sh * ay;
                grad[1][1] += dny * sh * ay;
            }
            if let Some((tip_idx, tdof)) = self.dof_table.tip_dof[nid] {
                let (f_pt, df_pt) = *cached_branch[tip_idx].get_or_insert_with(|| {
                    let s_opt = if side != 0 { Some(side) } else { None };
                    eval_branch_at_point(pos, &self.enrichment.tips[tip_idx], s_opt)
                });
                let f_node = self.dof_table.node_branch[nid];
                for alpha in 0..4 {
                    let sf = f_pt[alpha] - f_node[alpha];
                    let gx = dnx * sf + na * df_pt[alpha][0];
                    let gy = dny * sf + na * df_pt[alpha][1];
                    let bx = self.u[tdof + 2 * alpha];
                    let by = self.u[tdof + 2 * alpha + 1];
                    grad[0][0] += gx * bx;
                    grad[0][1] += gy * bx;
                    grad[1][0] += gx * by;
                    grad[1][1] += gy * by;
                }
            }
        }

        let strain = [grad[0][0], grad[1][1], grad[0][1] + grad[1][0]];
        let stress = self.material.stress_from_strain(strain);
        (grad, stress)
    }

    /// Samples Crack Opening Displacement `(delta_un, delta_ut)` along the crack polyline.
    pub fn crack_opening_profile(&self, n_samples: usize) -> Vec<CodSample2D> {
        let total = self.crack.total_length();
        if n_samples == 0 || total <= 0.0 {
            return Vec::new();
        }
        let n_seg = self.crack.points.len() - 1;
        let mut cum = Vec::with_capacity(n_seg + 1);
        cum.push(0.0);
        for s in 0..n_seg {
            cum.push(cum[s] + self.crack.segment_frame(s).2);
        }

        let mut out = Vec::with_capacity(n_samples);
        let eps_end = 0.02;
        for k in 0..n_samples {
            let frac = if n_samples == 1 {
                0.5
            } else {
                let f0 = if self.crack.start_is_tip { eps_end } else { 0.01 };
                let f1 = if self.crack.end_is_tip {
                    1.0 - eps_end
                } else {
                    0.99
                };
                f0 + (f1 - f0) * (k as f64) / ((n_samples - 1) as f64)
            };
            let s_target = frac * total;
            let mut seg = 0;
            while seg + 1 < n_seg && cum[seg + 1] < s_target {
                seg += 1;
            }
            let (t, n, len) = self.crack.segment_frame(seg);
            let local_u = ((s_target - cum[seg]) / len).clamp(0.0, 1.0);
            let a = self.crack.points[seg];
            let pos = [a[0] + local_u * len * t[0], a[1] + local_u * len * t[1]];
            if let Some(elem) = self.mesh.locate_elem(pos) {
                let u_pos = self.eval_displacement_in_elem(elem, pos, 1);
                let u_neg = self.eval_displacement_in_elem(elem, pos, -1);
                let du = [u_pos[0] - u_neg[0], u_pos[1] - u_neg[1]];
                let delta_un = du[0] * n[0] + du[1] * n[1];
                let delta_ut = du[0] * t[0] + du[1] * t[1];
                out.push(CodSample2D {
                    s: s_target,
                    pos,
                    delta_un,
                    delta_ut,
                });
            }
        }
        out
    }

    /// Extracts a crack-split surface mesh (`vertices`, `triangles`, `edges`, `displacements`,
    /// `von_mises`) where crack-face vertices are duplicated on `+1`/`-1` sides so deformed
    /// rendering cleanly opens the crack faces!
    pub fn extract_split_mesh(&self) -> SplitSurfaceMesh {
        let h = self.mesh.h_char();
        let quant = 1e6 / h.max(1e-12);
        let crack_tol = 1e-6 * h;

        let mut vert_map: BTreeMap<(i64, i64, i8), usize> = BTreeMap::new();
        let mut vertices: Vec<[f64; 3]> = Vec::new();
        let mut displacements: Vec<[f64; 3]> = Vec::new();
        let mut vm_sum: Vec<f64> = Vec::new();
        let mut vm_cnt: Vec<usize> = Vec::new();
        let mut triangles: Vec<[usize; 3]> = Vec::new();
        let mut edge_set: BTreeSet<[usize; 2]> = BTreeSet::new();
        let mut aux_edge_set: BTreeSet<[usize; 2]> = BTreeSet::new();

        let is_primary_edge_2d = |p: [f64; 2], q: [f64; 2], poly: &[[f64; 2]]| -> bool {
            if is_edge_on_polygon_boundary(p, q, poly, crack_tol) {
                return true;
            }
            let (phi_p, psi_p) = self.crack.signed_distance(p);
            let (phi_q, psi_q) = self.crack.signed_distance(q);
            let mid = [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])];
            let (phi_m, psi_m) = self.crack.signed_distance(mid);
            phi_p.abs() <= crack_tol
                && psi_p <= crack_tol
                && phi_q.abs() <= crack_tol
                && psi_q <= crack_tol
                && phi_m.abs() <= crack_tol
                && psi_m <= crack_tol
        };

        let classify_vertex_side = |p: [f64; 2], tri_side: i8| -> i8 {
            // Crack tip itself is continuous (shared between upper/lower faces)
            for tip in &self.enrichment.tips {
                let dt = ((p[0] - tip.pos[0]).powi(2) + (p[1] - tip.pos[1]).powi(2)).sqrt();
                if dt <= crack_tol {
                    return 0;
                }
            }
            let (phi, psi) = self.crack.signed_distance(p);
            if phi.abs() <= crack_tol && psi <= crack_tol {
                tri_side
            } else {
                0
            }
        };

        let mut get_or_insert_vertex = |elem: usize, p: [f64; 2], tri_side: i8, vm: f64| -> usize {
            let s_key = classify_vertex_side(p, tri_side);
            let qx = (p[0] * quant).round() as i64;
            let qy = (p[1] * quant).round() as i64;
            let key = (qx, qy, s_key);
            if let Some(&idx) = vert_map.get(&key) {
                vm_sum[idx] += vm;
                vm_cnt[idx] += 1;
                idx
            } else {
                let idx = vertices.len();
                vert_map.insert(key, idx);
                vertices.push([p[0], p[1], 0.0]);
                let eval_side = if s_key != 0 { s_key } else { tri_side };
                let u = self.eval_displacement_in_elem(elem, p, eval_side);
                displacements.push([u[0], u[1], 0.0]);
                vm_sum.push(vm);
                vm_cnt.push(1);
                idx
            }
        };

        for e in 0..self.mesh.num_elems() {
            let cat = self.enrichment.elem_category[e];
            let (poly_arr, poly_len) = self.mesh.elem_polygon(e);
            let poly = &poly_arr[..poly_len];
            match cat {
                ElementCategory::Standard | ElementCategory::Blending => {
                    let c = self.mesh.elem_centroid(e);
                    let (phi_c, _) = self.crack.signed_distance(c);
                    let side = if phi_c >= 0.0 { 1 } else { -1 };
                    let (_, stress) = self.eval_grad_u_and_stress_in_elem(e, c, side);
                    let vm = self.material.von_mises(stress);
                    let mut ids = [0usize; 4];
                    for k in 0..poly_len {
                        ids[k] = get_or_insert_vertex(e, poly[k], side, vm);
                    }
                    if poly_len == 3 {
                        triangles.push([ids[0], ids[1], ids[2]]);
                        for &(a, b) in &[(ids[0], ids[1]), (ids[1], ids[2]), (ids[2], ids[0])] {
                            edge_set.insert(if a < b { [a, b] } else { [b, a] });
                        }
                    } else {
                        triangles.push([ids[0], ids[1], ids[2]]);
                        triangles.push([ids[0], ids[2], ids[3]]);
                        for &(a, b) in &[
                            (ids[0], ids[1]),
                            (ids[1], ids[2]),
                            (ids[2], ids[3]),
                            (ids[3], ids[0]),
                        ] {
                            edge_set.insert(if a < b { [a, b] } else { [b, a] });
                        }
                    }
                }
                ElementCategory::Split | ElementCategory::Tip(_) => {
                    let sub = subdivide_element_2d(&self.mesh, e, &self.crack, cat);
                    for tri in &sub.tris {
                        let cx = (tri.verts[0][0] + tri.verts[1][0] + tri.verts[2][0]) / 3.0;
                        let cy = (tri.verts[0][1] + tri.verts[1][1] + tri.verts[2][1]) / 3.0;
                        let (_, stress) = self.eval_grad_u_and_stress_in_elem(e, [cx, cy], tri.side);
                        let vm = self.material.von_mises(stress);
                        let ids = [
                            get_or_insert_vertex(e, tri.verts[0], tri.side, vm),
                            get_or_insert_vertex(e, tri.verts[1], tri.side, vm),
                            get_or_insert_vertex(e, tri.verts[2], tri.side, vm),
                        ];
                        triangles.push(ids);
                        for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
                            let (a, b) = (ids[i], ids[j]);
                            let key = if a < b { [a, b] } else { [b, a] };
                            if is_primary_edge_2d(tri.verts[i], tri.verts[j], poly) {
                                edge_set.insert(key);
                            } else {
                                aux_edge_set.insert(key);
                            }
                        }
                    }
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

/// Solves a 2D linear elastic XFEM problem on `mesh` with crack `crack`, material `material`,
/// boundary conditions `bc`, and enrichment configuration `cfg`.
pub fn solve_xfem_2d(
    mesh: &Mesh2D,
    crack: &Crack2D,
    material: ElasticMaterial2D,
    bc: &BoundaryConditions2D,
    cfg: XfemConfig2D,
) -> KernelResult<XfemSolution2D> {
    let tip_radius = cfg.tip_enrich_radius_factor * mesh.h_char();
    let enrichment = classify_mesh_2d(mesh, crack, tip_radius, cfg.area_ratio_tol);
    let dof_table = DofTable2D::build(mesh, &enrichment);
    let n_total = dof_table.total_dofs;
    let d_mat = material.d_matrix();
    let thickness = material.thickness;

    // 1. Assemble global stiffness matrix (lower triangle triplets) and load vector.
    let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(mesh.num_elems() * 80);
    let mut f_global = vec![0.0_f64; n_total];

    let mut edofs: Vec<usize> = Vec::with_capacity(48);
    let mut b_cols: Vec<[f64; 3]> = Vec::with_capacity(48);

    for e in 0..mesh.num_elems() {
        let cat = enrichment.elem_category[e];
        let nodes = mesh.elem_nodes_slice(e);
        edofs.clear();
        let mut has_tip_nodes = false;

        for &nid in nodes {
            edofs.push(2 * nid);
            edofs.push(2 * nid + 1);
            if let Some(hdof) = dof_table.heaviside_dof[nid] {
                edofs.push(hdof);
                edofs.push(hdof + 1);
            }
            if let Some((_, tdof)) = dof_table.tip_dof[nid] {
                has_tip_nodes = true;
                for k in 0..8 {
                    edofs.push(tdof + k);
                }
            }
        }

        let nd = edofs.len();
        let mut ke = vec![0.0_f64; nd * nd];
        let qpts = element_quadrature_2d(mesh, e, crack, cat, has_tip_nodes);

        for gp in qpts {
            let pos = [gp.x, gp.y];
            let (n_val, dn, nn_e) = mesh.eval_shape_and_grad(e, pos);
            let h_pt = if gp.side != 0 {
                heaviside_side(gp.side)
            } else {
                heaviside(crack.signed_distance(pos).0)
            };

            let mut cached_branch: [Option<([f64; 4], [[f64; 2]; 4])>; 2] = [None, None];
            b_cols.clear();

            for a in 0..nn_e {
                let nid = nodes[a];
                let na = n_val[a];
                let dnx = dn[a][0];
                let dny = dn[a][1];

                // Standard DOFs
                b_cols.push([dnx, 0.0, dny]);
                b_cols.push([0.0, dny, dnx]);

                // Shifted Heaviside DOFs
                if dof_table.heaviside_dof[nid].is_some() {
                    let sh = shifted_heaviside(h_pt, dof_table.node_h[nid]);
                    let gx = dnx * sh;
                    let gy = dny * sh;
                    b_cols.push([gx, 0.0, gy]);
                    b_cols.push([0.0, gy, gx]);
                }

                // Shifted Williams crack-tip branch DOFs
                if let Some((tip_idx, _)) = dof_table.tip_dof[nid] {
                    let (f_pt, df_pt) = *cached_branch[tip_idx].get_or_insert_with(|| {
                        let s_opt = if gp.side != 0 { Some(gp.side) } else { None };
                        eval_branch_at_point(pos, &enrichment.tips[tip_idx], s_opt)
                    });
                    let f_node = dof_table.node_branch[nid];
                    for alpha in 0..4 {
                        let sf = f_pt[alpha] - f_node[alpha];
                        let gx = dnx * sf + na * df_pt[alpha][0];
                        let gy = dny * sf + na * df_pt[alpha][1];
                        b_cols.push([gx, 0.0, gy]);
                        b_cols.push([0.0, gy, gx]);
                    }
                }
            }

            let wt = gp.weight * thickness;
            for j in 0..nd {
                let bj = b_cols[j];
                let db0 = d_mat[0][0] * bj[0] + d_mat[0][1] * bj[1];
                let db1 = d_mat[1][0] * bj[0] + d_mat[1][1] * bj[1];
                let db2 = d_mat[2][2] * bj[2];
                for i in j..nd {
                    let bi = b_cols[i];
                    ke[i * nd + j] += wt * (bi[0] * db0 + bi[1] * db1 + bi[2] * db2);
                }
            }
        }

        // Scatter lower triangle into global triplets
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

    // 2. Assemble edge traction loads (including any enriched DOFs active on boundary edges).
    let gl2 = gauss_legendre_1d(2);
    let mut seg_loads: Vec<(usize, usize, f64, f64, f64)> = Vec::new();
    for trac in &bc.tractions {
        if trac.tx == 0.0 && trac.ty == 0.0 {
            continue;
        }
        for (n0, n1, seg_len) in collect_edge_side_segments_2d(mesh, trac.edge) {
            seg_loads.push((n0, n1, seg_len, trac.tx, trac.ty));
        }
    }
    for st in &bc.segment_tractions {
        if st.tx == 0.0 && st.ty == 0.0 {
            continue;
        }
        let p0 = mesh.node_coords(st.n0);
        let p1 = mesh.node_coords(st.n1);
        let seg_len = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
        if seg_len > 1e-14 {
            seg_loads.push((st.n0, st.n1, seg_len, st.tx, st.ty));
        }
    }
    for (n0, n1, seg_len, tx, ty) in seg_loads {
        let p0 = mesh.node_coords(n0);
        let p1 = mesh.node_coords(n1);
        let jac = 0.5 * seg_len * thickness;
        for &(s, w) in gl2 {
            let n_edge = [0.5 * (1.0 - s), 0.5 * (1.0 + s)];
            let pos = [
                n_edge[0] * p0[0] + n_edge[1] * p1[0],
                n_edge[0] * p0[1] + n_edge[1] * p1[1],
            ];
            let h_pt = heaviside(crack.signed_distance(pos).0);
            let wj = w * jac;
            for (k, &nid) in [n0, n1].iter().enumerate() {
                let nk = n_edge[k];
                f_global[2 * nid] += wj * nk * tx;
                f_global[2 * nid + 1] += wj * nk * ty;
                if let Some(hdof) = dof_table.heaviside_dof[nid] {
                    let sh = shifted_heaviside(h_pt, dof_table.node_h[nid]);
                    f_global[hdof] += wj * nk * sh * tx;
                    f_global[hdof + 1] += wj * nk * sh * ty;
                }
                if let Some((tip_idx, tdof)) = dof_table.tip_dof[nid] {
                    let (f_pt, _) = eval_branch_at_point(pos, &enrichment.tips[tip_idx], None);
                    let f_node = dof_table.node_branch[nid];
                    for alpha in 0..4 {
                        let sf = f_pt[alpha] - f_node[alpha];
                        f_global[tdof + 2 * alpha] += wj * nk * sf * tx;
                        f_global[tdof + 2 * alpha + 1] += wj * nk * sf * ty;
                    }
                }
            }
        }
    }

    // 3. Apply exact Dirichlet constraints by DOF elimination onto the free reduced system.
    let mut prescribed: BTreeMap<usize, f64> = BTreeMap::new();
    for c in &bc.constraints {
        if c.node >= mesh.num_nodes() || c.comp >= 2 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                format!("Invalid 2D constraint node={} comp={}", c.node, c.comp),
            ));
        }
        prescribed.insert(2 * c.node + c.comp, c.value);
    }

    let mut global_to_free = vec![usize::MAX; n_total];
    let mut free_to_global = Vec::with_capacity(n_total);
    for dof in 0..n_total {
        if !prescribed.contains_key(&dof) {
            global_to_free[dof] = free_to_global.len();
            free_to_global.push(dof);
        }
    }
    let n_free = free_to_global.len();
    if n_free == 0 {
        return Err(xfem_error(
            ErrorCode::INVALID_ARGUMENT,
            "All DOFs are constrained; no free system to solve",
        ));
    }

    let mut rhs_free = vec![0.0_f64; n_free];
    for (fi, &gdof) in free_to_global.iter().enumerate() {
        rhs_free[fi] = f_global[gdof];
    }

    let mut free_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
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

    // 4. Solve sparse SPD system via L2 `plugin-solvers` (`FaerLlt` with automatic `FaerLu` fallback).
    let (u_free, backward_error, solver_id) = solve_sparse_spd_with_fallback(&k_sym, &rhs_free)?;

    let mut u = vec![0.0_f64; n_total];
    for (&gdof, &val) in &prescribed {
        u[gdof] = val;
    }
    for (fi, &gdof) in free_to_global.iter().enumerate() {
        u[gdof] = u_free[fi];
    }

    if !u.iter().all(|v| v.is_finite()) {
        return Err(xfem_error(
            ErrorCode::NUMERICAL_FAILURE,
            "Non-finite displacement in 2D XFEM solution",
        ));
    }

    Ok(XfemSolution2D {
        mesh: mesh.clone(),
        crack: crack.clone(),
        material,
        enrichment,
        dof_table,
        u,
        backward_error,
        solver_id,
    })
}

/// Shared L2 `plugin-solvers` sparse direct solve helper (`FaerLlt` with `FaerLu` fallback).
pub(crate) fn solve_sparse_spd_with_fallback(
    k_sym: &CscMatrix,
    rhs: &[f64],
) -> KernelResult<(Vec<f64>, f64, String)> {
    let versions = VersionChain::new();
    let opts = SolverOptions::new(true, 1);

    if let Ok(llt) = solvers().direct(SOLVER_FAER_LLT_ID, opts.clone()) {
        if let Ok(sym) = llt.analyze(&k_sym.pattern(), versions.pattern) {
            if let Ok(num) = llt.factorize(sym.as_ref(), k_sym, versions.numeric) {
                let mut sol = vec![0.0_f64; rhs.len()];
                if num.solve(rhs, &mut sol).is_ok() && sol.iter().all(|v| v.is_finite()) {
                    let berr = linear_backward_error(k_sym, &sol, rhs)?;
                    if berr < 1e-6 {
                        return Ok((sol, berr, SOLVER_FAER_LLT_ID.to_string()));
                    }
                }
            }
        }
    }

    // Fallback to partial-pivoting sparse LU on expanded general matrix
    let k_gen = k_sym.expand_to_general()?;
    let lu = solvers().direct(SOLVER_FAER_LU_ID, opts)?;
    let sym = lu.analyze(&k_gen.pattern(), versions.pattern)?;
    let num = lu.factorize(sym.as_ref(), &k_gen, versions.numeric)?;
    let mut sol = vec![0.0_f64; rhs.len()];
    num.solve(rhs, &mut sol)?;
    let berr = linear_backward_error(&k_gen, &sol, rhs)?;
    Ok((sol, berr, SOLVER_FAER_LU_ID.to_string()))
}
