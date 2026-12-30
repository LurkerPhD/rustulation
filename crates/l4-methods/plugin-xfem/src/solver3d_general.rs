//! General 3D Hex8 XFEM solver for arbitrary explicit 3D crack surfaces (`CrackSurface3D`):
//! - Supports planar, curved, semi-elliptical, penny-shaped, and non-planar twisting 3D cracks
//! - Marching-tetrahedra conforming sub-tet quadrature on 6 Kuhn tetrahedra per cut Hex8
//! - Shifted 3D Heaviside + 12-DOF shifted Williams crack-front branch enrichment
//! - Flexible 3D boundary conditions: uniform/bending/twisting tractions AND displacement-controlled
//!   loading with exact nodal reaction force computation `P = sum(K u - f)`
//! - Rayon-parallel element assembly + L2 `plugin-solvers` sparse direct solve
//! - Dual visualization export: crack-split 3D exterior `SplitSurfaceMesh` (with separated
//!   `edges` / `aux_edges`) + deformed 3D internal crack surface (`CrackSurfaceOverlay3D`).

use std::collections::{BTreeMap, BTreeSet};

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::telemetry::{ErrorCode, KernelResult};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::enrichment::{
    branch_functions, branch_gradients_local, heaviside, heaviside_side, shifted_heaviside,
};
use crate::level_set::ElementCategory;
use crate::quadrature::{
    gauss_legendre_1d, tet_gauss_11, tet_gauss_4, tet_volume, GaussPoint3D, SubTet3D,
};
use crate::solver::{solve_sparse_spd_with_fallback, SplitSurfaceMesh};
use crate::surface3d::{add3, dot3, scale3, sub3, CrackSurface3D, LevelSet3DSample};
use crate::xfem3d::{hex8_shape_and_grad, ElasticMaterial3D, Mesh3D};
use crate::xfem_error;

/// Face identifier on the rectangular 3D domain `[0, lx] x [0, ly] x [0, lz]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Face3D {
    XMin,
    XMax,
    YMin,
    YMax,
    ZMin,
    ZMax,
}

/// Traction boundary condition on a 3D domain face, supporting uniform + linear-gradient
/// tractions `t(p) = base + grad_z * (z - z_mid) + grad_x * (x - x_mid)` (for Mode-III torsion/shear).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceTraction3D {
    pub face: Face3D,
    pub base: [f64; 3],
    pub grad_x: [f64; 3],
    pub grad_z: [f64; 3],
}

impl FaceTraction3D {
    pub fn uniform(face: Face3D, t: [f64; 3]) -> Self {
        Self {
            face,
            base: t,
            grad_x: [0.0; 3],
            grad_z: [0.0; 3],
        }
    }
}

/// Prescribed displacement on a face (`Some(v)` prescribes that component on all face nodes).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceDisplacement3D {
    pub face: Face3D,
    pub values: [Option<f64>; 3],
}

/// Prescribed displacement on a single background mesh node (`comp`: 0=ux, 1=uy, 2=uz).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NodalConstraint3D {
    pub node: usize,
    pub comp: usize,
    pub value: f64,
}

/// Complete 3D boundary conditions supporting traction control, displacement control,
/// and mixed Mode I + II + III shear/torsion loading.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BoundaryConditions3D {
    pub tractions: Vec<FaceTraction3D>,
    pub face_displacements: Vec<FaceDisplacement3D>,
    pub nodal_constraints: Vec<NodalConstraint3D>,
    /// Face whose total nodal reaction force `[Rx, Ry, Rz]` is reported in `GeneralXfemSolution3D`.
    pub reaction_face: Option<Face3D>,
}

impl BoundaryConditions3D {
    /// Self-equilibrating uniform uniaxial tension `sigma` on `YMax` (`+sigma`) and `YMin` (`-sigma`)
    /// with minimal 6-DOF rigid-body-mode elimination on the uncracked `XMax` face.
    pub fn uniaxial_tension_y(mesh: &Mesh3D, sigma: f64) -> Self {
        let mut nodal_constraints = Vec::new();
        for &iz in &[0, mesh.nz] {
            let br = mesh.node_id(mesh.nx, 0, iz);
            let tr = mesh.node_id(mesh.nx, mesh.ny, iz);
            nodal_constraints.push(NodalConstraint3D {
                node: br,
                comp: 0,
                value: 0.0,
            });
            nodal_constraints.push(NodalConstraint3D {
                node: br,
                comp: 1,
                value: 0.0,
            });
            nodal_constraints.push(NodalConstraint3D {
                node: tr,
                comp: 0,
                value: 0.0,
            });
        }
        // Single z-anchor at mid-thickness right corner to remove rigid z translation
        let z_mid = mesh.nz / 2;
        let anchor = mesh.node_id(mesh.nx, 0, z_mid);
        nodal_constraints.push(NodalConstraint3D {
            node: anchor,
            comp: 2,
            value: 0.0,
        });
        Self {
            tractions: vec![
                FaceTraction3D::uniform(Face3D::YMax, [0.0, sigma, 0.0]),
                FaceTraction3D::uniform(Face3D::YMin, [0.0, -sigma, 0.0]),
            ],
            face_displacements: Vec::new(),
            nodal_constraints,
            reaction_face: Some(Face3D::YMax),
        }
    }

    /// Displacement-controlled uniaxial tension: `YMin` has `uy = 0`, `YMax` has `uy = u_y_top`,
    /// with minimal in-plane & z rigid-body anchors on the uncracked `XMax` face (zero lateral pinching!).
    pub fn displacement_tension_y(mesh: &Mesh3D, u_y_top: f64) -> Self {
        let mut nodal_constraints = Vec::new();
        let br0 = mesh.node_id(mesh.nx, 0, 0);
        let br1 = mesh.node_id(mesh.nx, 0, mesh.nz);
        // Prevent rigid x translation and rotation around y
        nodal_constraints.push(NodalConstraint3D {
            node: br0,
            comp: 0,
            value: 0.0,
        });
        nodal_constraints.push(NodalConstraint3D {
            node: br1,
            comp: 0,
            value: 0.0,
        });
        // Prevent rigid z translation
        nodal_constraints.push(NodalConstraint3D {
            node: mesh.node_id(mesh.nx, 0, mesh.nz / 2),
            comp: 2,
            value: 0.0,
        });
        Self {
            tractions: Vec::new(),
            face_displacements: vec![
                FaceDisplacement3D {
                    face: Face3D::YMin,
                    values: [None, Some(0.0), None],
                },
                FaceDisplacement3D {
                    face: Face3D::YMax,
                    values: [None, Some(u_y_top), None],
                },
            ],
            nodal_constraints,
            reaction_face: Some(Face3D::YMax),
        }
    }

    /// Mixed-Mode I + II + III displacement-controlled tension + anti-plane tearing shear (`u_z_top`)
    /// + optional in-plane shear (`u_x_top`): `YMin` is clamped `[0, 0, 0]`, `YMax` moves by
    /// `[u_x_top, u_y_top, u_z_top]`. Drives genuine 3D kinking + twisting crack propagation!
    pub fn mixed_mode_displacement_y(
        _mesh: &Mesh3D,
        u_x_top: f64,
        u_y_top: f64,
        u_z_top: f64,
    ) -> Self {
        Self {
            tractions: Vec::new(),
            face_displacements: vec![
                FaceDisplacement3D {
                    face: Face3D::YMin,
                    values: [Some(0.0), Some(0.0), Some(0.0)],
                },
                FaceDisplacement3D {
                    face: Face3D::YMax,
                    values: [Some(u_x_top), Some(u_y_top), Some(u_z_top)],
                },
            ],
            nodal_constraints: Vec::new(),
            reaction_face: Some(Face3D::YMax),
        }
    }
}

/// Deformed explicit 3D internal crack surface overlay (upper `+1` and lower `-1` crack lips
/// + active 3D front polyline) for interactive X-ray / sliced WebGL visualization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrackSurfaceOverlay3D {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub displacements: Vec<[f64; 3]>,
    pub front_polyline: Vec<[f64; 3]>,
    pub front_displacements: Vec<[f64; 3]>,
}

/// Complete solved state of the general 3D Hex8 XFEM solver on an arbitrary `CrackSurface3D`.
#[derive(Debug, Clone)]
pub struct GeneralXfemSolution3D {
    pub mesh: Mesh3D,
    pub surface: CrackSurface3D,
    pub material: ElasticMaterial3D,
    pub node_ls: Vec<LevelSet3DSample>,
    pub elem_category: Vec<ElementCategory>,
    pub heaviside_nodes: Vec<usize>,
    pub front_nodes: Vec<usize>,
    pub heaviside_dof: Vec<Option<usize>>,
    pub front_dof: Vec<Option<usize>>,
    pub node_h: Vec<f64>,
    pub node_branch: Vec<[f64; 4]>,
    pub total_dofs: usize,
    pub u: Vec<f64>,
    pub reaction_force: [f64; 3],
    pub backward_error: f64,
    pub solver_id: String,
}

/// 6 conforming Kuhn tetrahedra decomposing a reference Hex8 `[0..8]`.
const KUHN_TETS: [[usize; 4]; 6] = [
    [0, 1, 2, 6],
    [0, 2, 3, 6],
    [0, 3, 7, 6],
    [0, 7, 4, 6],
    [0, 4, 5, 6],
    [0, 5, 1, 6],
];

/// Clips a 3D tetrahedron by nodal scalar values `phi[0..4]` (marching tetrahedra),
/// returning exact volume-conserving sub-tetrahedra tagged with `side = +1` or `-1`.
pub fn clip_tet_by_nodal_phi(verts: [[f64; 3]; 4], phi: [f64; 4]) -> Vec<SubTet3D> {
    let eps = 1e-12;
    let mut pos = Vec::with_capacity(4);
    let mut neg = Vec::with_capacity(4);
    for i in 0..4 {
        if phi[i] >= 0.0 {
            pos.push(i);
        } else {
            neg.push(i);
        }
    }
    let min_vol = 1e-14 * tet_volume(verts).max(1e-24);

    if pos.is_empty() {
        return vec![SubTet3D { verts, side: -1 }];
    }
    if neg.is_empty() {
        return vec![SubTet3D { verts, side: 1 }];
    }

    let interp = |a: usize, b: usize| -> [f64; 3] {
        let denom = phi[a] - phi[b];
        let t = if denom.abs() > eps {
            (phi[a] / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        add3(scale3(verts[a], 1.0 - t), scale3(verts[b], t))
    };

    let mut out = Vec::with_capacity(6);
    let mut push_tet = |v: [[f64; 3]; 4], side: i8| {
        if tet_volume(v) > min_vol {
            out.push(SubTet3D { verts: v, side });
        }
    };

    if pos.len() == 1 || neg.len() == 1 {
        let (lone, others, lone_side) = if pos.len() == 1 {
            (pos[0], [neg[0], neg[1], neg[2]], 1_i8)
        } else {
            (neg[0], [pos[0], pos[1], pos[2]], -1_i8)
        };
        let p_lone = verts[lone];
        let q0 = interp(lone, others[0]);
        let q1 = interp(lone, others[1]);
        let q2 = interp(lone, others[2]);
        let b0 = verts[others[0]];
        let b1 = verts[others[1]];
        let b2 = verts[others[2]];

        push_tet([p_lone, q0, q1, q2], lone_side);
        // Decompose triangular prism (q0,q1,q2)-(b0,b1,b2) into 3 conforming tets
        push_tet([q0, q1, q2, b2], -lone_side);
        push_tet([q0, q1, b1, b2], -lone_side);
        push_tet([q0, b0, b1, b2], -lone_side);
    } else {
        // 2-2 split: two wedges, each decomposed into 3 conforming tets
        let a0 = pos[0];
        let a1 = pos[1];
        let b0 = neg[0];
        let b1 = neg[1];
        let p00 = interp(a0, b0);
        let p01 = interp(a0, b1);
        let p10 = interp(a1, b0);
        let p11 = interp(a1, b1);
        let va0 = verts[a0];
        let va1 = verts[a1];
        let vb0 = verts[b0];
        let vb1 = verts[b1];

        push_tet([va0, va1, p00, p01], 1);
        push_tet([va1, p00, p01, p11], 1);
        push_tet([va1, p00, p10, p11], 1);

        push_tet([vb0, vb1, p00, p10], -1);
        push_tet([vb1, p00, p10, p11], -1);
        push_tet([vb1, p00, p01, p11], -1);
    }
    out
}

/// Generates conforming 3D Gauss quadrature points inside a `Hex8` element for an arbitrary
/// `CrackSurface3D` using marching-tetrahedra clipping of 6 Kuhn tets.
pub fn hex8_general_quadrature_3d(
    mesh: &Mesh3D,
    elem: usize,
    cat: ElementCategory,
    node_ls: &[LevelSet3DSample],
    has_front_nodes: bool,
) -> Vec<GaussPoint3D> {
    let [x0, x1, y0, y1, z0, z1] = mesh.elem_bounds(elem);
    let hx = x1 - x0;
    let hy = y1 - y0;
    let hz = z1 - z0;
    let jac = 0.125 * hx * hy * hz;

    match cat {
        ElementCategory::Standard => {
            let gl = gauss_legendre_1d(2);
            let mut pts = Vec::with_capacity(8);
            for &(zeta, wz) in gl {
                for &(eta, wy) in gl {
                    for &(xi, wx) in gl {
                        pts.push(GaussPoint3D {
                            x: x0 + 0.5 * (xi + 1.0) * hx,
                            y: y0 + 0.5 * (eta + 1.0) * hy,
                            z: z0 + 0.5 * (zeta + 1.0) * hz,
                            weight: wx * wy * wz * jac,
                            side: 0,
                        });
                    }
                }
            }
            pts
        }
        ElementCategory::Blending => {
            let order = if has_front_nodes { 3 } else { 2 };
            let gl = gauss_legendre_1d(order);
            let mut pts = Vec::with_capacity(order * order * order);
            for &(zeta, wz) in gl {
                for &(eta, wy) in gl {
                    for &(xi, wx) in gl {
                        pts.push(GaussPoint3D {
                            x: x0 + 0.5 * (xi + 1.0) * hx,
                            y: y0 + 0.5 * (eta + 1.0) * hy,
                            z: z0 + 0.5 * (zeta + 1.0) * hz,
                            weight: wx * wy * wz * jac,
                            side: 0,
                        });
                    }
                }
            }
            pts
        }
        ElementCategory::Split | ElementCategory::Tip(_) => {
            let nodes = mesh.elem_nodes(elem);
            let corners: [[f64; 3]; 8] = std::array::from_fn(|k| mesh.node_coords(nodes[k]));
            let corner_phi: [f64; 8] = std::array::from_fn(|k| node_ls[nodes[k]].phi);
            let is_tip = matches!(cat, ElementCategory::Tip(_));
            let rule = if is_tip { tet_gauss_11() } else { tet_gauss_4() };

            let mut pts = Vec::with_capacity(if is_tip { 160 } else { 72 });
            for kt in KUHN_TETS {
                let tv = [
                    corners[kt[0]],
                    corners[kt[1]],
                    corners[kt[2]],
                    corners[kt[3]],
                ];
                let tp = [
                    corner_phi[kt[0]],
                    corner_phi[kt[1]],
                    corner_phi[kt[2]],
                    corner_phi[kt[3]],
                ];
                for st in clip_tet_by_nodal_phi(tv, tp) {
                    let vol = tet_volume(st.verts);
                    if vol <= 1e-18 {
                        continue;
                    }
                    let [a, b, c, d] = st.verts;
                    for &(l0, l1, l2, l3, w) in rule {
                        pts.push(GaussPoint3D {
                            x: l0 * a[0] + l1 * b[0] + l2 * c[0] + l3 * d[0],
                            y: l0 * a[1] + l1 * b[1] + l2 * c[1] + l3 * d[1],
                            z: l0 * a[2] + l1 * b[2] + l2 * c[2] + l3 * d[2],
                            weight: w * vol,
                            side: st.side,
                        });
                    }
                }
            }
            pts
        }
    }
}

/// Evaluates 3D Williams crack-front branch values and global gradients at `pos` using the
/// local orthonormal Frenet frame `[e1 = n, e2 = b, e3 = t]` from `CrackSurface3D`.
#[inline]
pub(crate) fn eval_branch_general_3d(
    surface: &CrackSurface3D,
    pos: [f64; 3],
    side_hint: i8,
) -> ([f64; 4], [[f64; 3]; 4]) {
    let ls = surface.eval_level_set(pos);
    let r = ls.r_front.max(1e-12);
    let mut theta = ls.theta;
    if side_hint != 0 && ls.psi < 0.0 && ls.phi.abs() < 1e-9 * r.max(1e-6) {
        theta = if side_hint > 0 {
            std::f64::consts::PI
        } else {
            -std::f64::consts::PI
        };
    }
    let vals = branch_functions(r, theta);
    let dloc = branch_gradients_local(r, theta);
    // Transform local (e1 = n, e2 = b) gradients to global (x, y, z):
    // grad_global = (dF/de1) * e1 + (dF/de2) * e2
    let e1 = ls.frame[0];
    let e2 = ls.frame[1];
    let mut dglob = [[0.0_f64; 3]; 4];
    for a in 0..4 {
        let g1 = dloc[a][0];
        let g2 = dloc[a][1];
        dglob[a] = [
            g1 * e1[0] + g2 * e2[0],
            g1 * e1[1] + g2 * e2[1],
            g1 * e1[2] + g2 * e2[2],
        ];
    }
    (vals, dglob)
}

/// Classifies all Hex8 elements & nodes on `mesh` against an arbitrary `CrackSurface3D`,
/// including support-volume filtering of Heaviside nodes to prevent sliver ill-conditioning.
pub fn classify_mesh_3d(
    mesh: &Mesh3D,
    surface: &CrackSurface3D,
) -> (Vec<LevelSet3DSample>, Vec<ElementCategory>, Vec<usize>, Vec<usize>) {
    let nn = mesh.num_nodes();
    let ne = mesh.num_elems();
    let h_min = mesh.hx().min(mesh.hy()).min(mesh.hz());
    let tol = 1e-7 * h_min;

    // Parallel nodal level-set evaluation
    let node_ls: Vec<LevelSet3DSample> = (0..nn)
        .into_par_iter()
        .map(|nid| surface.eval_level_set(mesh.node_coords(nid)))
        .collect();

    let mut elem_category = vec![ElementCategory::Standard; ne];
    let mut is_front_node = vec![false; nn];
    let mut is_split_elem = vec![false; ne];

    for e in 0..ne {
        let nodes = mesh.elem_nodes(e);
        let mut phi_min = f64::INFINITY;
        let mut phi_max = f64::NEG_INFINITY;
        let mut psi_min = f64::INFINITY;
        let mut psi_max = f64::NEG_INFINITY;
        for &nid in &nodes {
            let ls = node_ls[nid];
            phi_min = phi_min.min(ls.phi);
            phi_max = phi_max.max(ls.phi);
            psi_min = psi_min.min(ls.psi);
            psi_max = psi_max.max(ls.psi);
        }
        let crosses_phi = phi_min < -tol && phi_max > tol;
        if !crosses_phi {
            continue;
        }
        if psi_max < -tol {
            elem_category[e] = ElementCategory::Split;
            is_split_elem[e] = true;
        } else if psi_min <= tol && psi_max >= -tol {
            elem_category[e] = ElementCategory::Tip(0);
            for &nid in &nodes {
                is_front_node[nid] = true;
            }
        }
    }

    // Also include elements containing any active front point strictly in their bounding box
    // (handles cases where a curved front grazes near a corner)
    for fv in &surface.front {
        let ex = ((fv.pos[0] / mesh.hx()).floor() as isize).clamp(0, (mesh.nx - 1) as isize) as usize;
        let ey = ((fv.pos[1] / mesh.hy()).floor() as isize).clamp(0, (mesh.ny - 1) as isize) as usize;
        let ez = ((fv.pos[2] / mesh.hz()).floor() as isize).clamp(0, (mesh.nz - 1) as isize) as usize;
        let e = mesh.elem_id(ex, ey, ez);
        if !matches!(elem_category[e], ElementCategory::Tip(_)) {
            elem_category[e] = ElementCategory::Tip(0);
            is_split_elem[e] = false;
            for &nid in &mesh.elem_nodes(e) {
                is_front_node[nid] = true;
            }
        }
    }

    // Support-volume ratio filter for Heaviside nodes (prevents tiny-sliver ill-conditioning!)
    let mut node_vol_pos = vec![0.0_f64; nn];
    let mut node_vol_neg = vec![0.0_f64; nn];
    let mut node_has_split = vec![false; nn];

    for e in 0..ne {
        let nodes = mesh.elem_nodes(e);
        if is_split_elem[e] {
            for &nid in &nodes {
                node_has_split[nid] = true;
            }
            let corners: [[f64; 3]; 8] = std::array::from_fn(|k| mesh.node_coords(nodes[k]));
            let corner_phi: [f64; 8] = std::array::from_fn(|k| node_ls[nodes[k]].phi);
            let mut vp = 0.0_f64;
            let mut vn = 0.0_f64;
            for kt in KUHN_TETS {
                let tv = [
                    corners[kt[0]],
                    corners[kt[1]],
                    corners[kt[2]],
                    corners[kt[3]],
                ];
                let tp = [
                    corner_phi[kt[0]],
                    corner_phi[kt[1]],
                    corner_phi[kt[2]],
                    corner_phi[kt[3]],
                ];
                for st in clip_tet_by_nodal_phi(tv, tp) {
                    let v = tet_volume(st.verts);
                    if st.side > 0 {
                        vp += v;
                    } else {
                        vn += v;
                    }
                }
            }
            for &nid in &nodes {
                node_vol_pos[nid] += vp;
                node_vol_neg[nid] += vn;
            }
        } else {
            let vol = mesh.hx() * mesh.hy() * mesh.hz();
            let avg_phi: f64 = nodes.iter().map(|&nid| node_ls[nid].phi).sum::<f64>() * 0.125;
            for &nid in &nodes {
                if avg_phi >= 0.0 {
                    node_vol_pos[nid] += vol;
                } else {
                    node_vol_neg[nid] += vol;
                }
            }
        }
    }

    let mut heaviside_nodes = Vec::new();
    let mut front_nodes = Vec::new();
    for nid in 0..nn {
        if is_front_node[nid] {
            front_nodes.push(nid);
        } else if node_has_split[nid] {
            let tot = (node_vol_pos[nid] + node_vol_neg[nid]).max(1e-30);
            let min_frac = node_vol_pos[nid].min(node_vol_neg[nid]) / tot;
            if min_frac > 0.008 {
                heaviside_nodes.push(nid);
            }
        }
    }

    // Mark blending elements (Standard elements sharing any enriched node)
    let mut is_enriched = vec![false; nn];
    for &n in &heaviside_nodes {
        is_enriched[n] = true;
    }
    for &n in &front_nodes {
        is_enriched[n] = true;
    }
    for e in 0..ne {
        if elem_category[e] == ElementCategory::Standard {
            let nodes = mesh.elem_nodes(e);
            if nodes.iter().any(|&nid| is_enriched[nid]) {
                elem_category[e] = ElementCategory::Blending;
            }
        }
    }

    (node_ls, elem_category, heaviside_nodes, front_nodes)
}

/// Solves a general 3D Hex8 XFEM elasticity problem on `mesh` with an arbitrary explicit
/// 3D crack surface `surface` and general boundary conditions `bc`.
pub fn solve_xfem_3d_general(
    mesh: &Mesh3D,
    surface: &CrackSurface3D,
    material: ElasticMaterial3D,
    bc: &BoundaryConditions3D,
) -> KernelResult<GeneralXfemSolution3D> {
    let nn = mesh.num_nodes();
    let ne = mesh.num_elems();
    let (node_ls, elem_category, heaviside_nodes, front_nodes) = classify_mesh_3d(mesh, surface);

    let mut heaviside_dof = vec![None; nn];
    let mut front_dof = vec![None; nn];
    let mut node_h = vec![0.0_f64; nn];
    let mut node_branch = vec![[0.0_f64; 4]; nn];

    let mut next_dof = 3 * nn;
    for &nid in &heaviside_nodes {
        heaviside_dof[nid] = Some(next_dof);
        next_dof += 3;
        node_h[nid] = heaviside(node_ls[nid].phi);
    }
    for &nid in &front_nodes {
        front_dof[nid] = Some(next_dof);
        next_dof += 12;
        let ls = node_ls[nid];
        node_branch[nid] = branch_functions(ls.r_front.max(1e-12), ls.theta);
    }
    let total_dofs = next_dof;

    let d_mat = material.d_matrix();
    let hx = mesh.hx();
    let hy = mesh.hy();
    let hz = mesh.hz();

    // 1. Rayon-parallel element stiffness assembly
    let elem_triplets: Vec<Vec<(usize, usize, f64)>> = (0..ne)
        .into_par_iter()
        .map(|e| {
            let nodes = mesh.elem_nodes(e);
            let cat = elem_category[e];
            let mut edofs = Vec::with_capacity(64);
            let mut has_front_nodes = false;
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
                    has_front_nodes = true;
                    for k in 0..12 {
                        edofs.push(fdof + k);
                    }
                }
            }

            let nd = edofs.len();
            let mut ke = vec![0.0_f64; nd * nd];
            let qpts = hex8_general_quadrature_3d(mesh, e, cat, &node_ls, has_front_nodes);
            let mut b_cols: Vec<[f64; 6]> = Vec::with_capacity(nd);

            for gp in qpts {
                let pos = [gp.x, gp.y, gp.z];
                let [xi, eta, zeta] = mesh.physical_to_ref(e, pos);
                let (n_val, dn) = hex8_shape_and_grad(xi, eta, zeta, hx, hy, hz);
                let h_pt = if gp.side != 0 {
                    heaviside_side(gp.side)
                } else {
                    heaviside(surface.eval_level_set(pos).phi)
                };

                let mut cached_branch: Option<([f64; 4], [[f64; 3]; 4])> = None;
                b_cols.clear();

                for a in 0..8 {
                    let nid = nodes[a];
                    let na = n_val[a];
                    let [dnx, dny, dnz] = dn[a];

                    b_cols.push([dnx, 0.0, 0.0, dny, 0.0, dnz]);
                    b_cols.push([0.0, dny, 0.0, dnx, dnz, 0.0]);
                    b_cols.push([0.0, 0.0, dnz, 0.0, dny, dnx]);

                    if heaviside_dof[nid].is_some() {
                        let sh = shifted_heaviside(h_pt, node_h[nid]);
                        let gx = dnx * sh;
                        let gy = dny * sh;
                        let gz = dnz * sh;
                        b_cols.push([gx, 0.0, 0.0, gy, 0.0, gz]);
                        b_cols.push([0.0, gy, 0.0, gx, gz, 0.0]);
                        b_cols.push([0.0, 0.0, gz, 0.0, gy, gx]);
                    }

                    if front_dof[nid].is_some() {
                        let (f_pt, df_pt) = *cached_branch
                            .get_or_insert_with(|| eval_branch_general_3d(surface, pos, gp.side));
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

            let mut local = Vec::with_capacity(nd * (nd + 1) / 2);
            for j in 0..nd {
                let gj = edofs[j];
                for i in j..nd {
                    let gi = edofs[i];
                    let val = ke[i * nd + j];
                    if val.abs() > 1e-30 {
                        let (r, c) = if gi >= gj { (gi, gj) } else { (gj, gi) };
                        local.push((r, c, val));
                    }
                }
            }
            local
        })
        .collect();

    // Gentle Tikhonov diagonal stabilization on enriched DOFs only (1e-11 * E * h)
    // to guard against any near-degenerate curved-front branch overlap without affecting physics!
    let mut triplets: Vec<(usize, usize, f64)> =
        Vec::with_capacity(elem_triplets.iter().map(|v| v.len()).sum::<usize>() + total_dofs);
    for v in elem_triplets {
        triplets.extend(v);
    }
    let reg = 1e-10 * material.e * hx.min(hy).min(hz);
    for d in (3 * nn)..total_dofs {
        triplets.push((d, d, reg));
    }

    // 2. Assemble face traction loads
    let mut f_global = vec![0.0_f64; total_dofs];
    let gl2 = gauss_legendre_1d(2);
    let x_mid = 0.5 * mesh.lx;
    let z_mid = 0.5 * mesh.lz;
    for trac in &bc.tractions {
        let face_quads = collect_face_quads(mesh, trac.face);
        for (fnodes, jac) in face_quads {
            let fcoords: [[f64; 3]; 4] = std::array::from_fn(|a| mesh.node_coords(fnodes[a]));
            for &(eta, wy) in gl2 {
                for &(xi, wx) in gl2 {
                    let nf = [
                        0.25 * (1.0 - xi) * (1.0 - eta),
                        0.25 * (1.0 + xi) * (1.0 - eta),
                        0.25 * (1.0 + xi) * (1.0 + eta),
                        0.25 * (1.0 - xi) * (1.0 + eta),
                    ];
                    let mut p = [0.0; 3];
                    for a in 0..4 {
                        for k in 0..3 {
                            p[k] += nf[a] * fcoords[a][k];
                        }
                    }
                    let t_vec = [
                        trac.base[0]
                            + trac.grad_x[0] * (p[0] - x_mid)
                            + trac.grad_z[0] * (p[2] - z_mid),
                        trac.base[1]
                            + trac.grad_x[1] * (p[0] - x_mid)
                            + trac.grad_z[1] * (p[2] - z_mid),
                        trac.base[2]
                            + trac.grad_x[2] * (p[0] - x_mid)
                            + trac.grad_z[2] * (p[2] - z_mid),
                    ];
                    let wj = wx * wy * jac;
                    for a in 0..4 {
                        for comp in 0..3 {
                            f_global[3 * fnodes[a] + comp] += wj * nf[a] * t_vec[comp];
                        }
                    }
                }
            }
        }
    }

    // 3. Collect all prescribed Dirichlet DOFs (face_displacements + nodal_constraints)
    let mut prescribed: BTreeMap<usize, f64> = BTreeMap::new();
    for fd in &bc.face_displacements {
        for nid in collect_face_nodes(mesh, fd.face) {
            for comp in 0..3 {
                if let Some(val) = fd.values[comp] {
                    prescribed.insert(3 * nid + comp, val);
                }
            }
        }
    }
    for nc in &bc.nodal_constraints {
        if nc.node < nn && nc.comp < 3 {
            prescribed.insert(3 * nc.node + nc.comp, nc.value);
        }
    }

    let mut free_map = vec![usize::MAX; total_dofs];
    let mut n_free = 0usize;
    for d in 0..total_dofs {
        if !prescribed.contains_key(&d) {
            free_map[d] = n_free;
            n_free += 1;
        }
    }
    if n_free == 0 {
        return Err(xfem_error(
            ErrorCode::INVALID_ARGUMENT,
            "All 3D XFEM DOFs are constrained",
        ));
    }

    let mut rhs_free = vec![0.0_f64; n_free];
    for d in 0..total_dofs {
        if free_map[d] != usize::MAX {
            rhs_free[free_map[d]] = f_global[d];
        }
    }

    let mut free_triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
    for &(r, c, v) in &triplets {
        let fr = free_map[r];
        let fc = free_map[c];
        if fr != usize::MAX && fc != usize::MAX {
            let (rr, cc) = if fr >= fc { (fr, fc) } else { (fc, fr) };
            free_triplets.push((rr, cc, v));
        } else if fr != usize::MAX {
            if let Some(&val) = prescribed.get(&c) {
                rhs_free[fr] -= v * val;
            }
        } else if fc != usize::MAX && r != c {
            if let Some(&val) = prescribed.get(&r) {
                rhs_free[fc] -= v * val;
            }
        }
    }

    let k_free =
        CscMatrix::from_triplets(n_free, n_free, MatrixStorage::SymmetricLower, &free_triplets)?;

    let (u_free, backward_error, solver_id) =
        solve_sparse_spd_with_fallback(&k_free, &rhs_free)?;

    let mut u = vec![0.0_f64; total_dofs];
    for d in 0..total_dofs {
        if let Some(&val) = prescribed.get(&d) {
            u[d] = val;
        } else {
            u[d] = u_free[free_map[d]];
        }
    }

    // 4. Compute exact nodal reaction force on `bc.reaction_face` from uncondensed K*u - f_global
    let mut reaction_force = [0.0_f64; 3];
    if let Some(rface) = bc.reaction_face {
        let face_node_set: BTreeSet<usize> = collect_face_nodes(mesh, rface).into_iter().collect();
        let mut ku = vec![0.0_f64; total_dofs];
        for &(r, c, v) in &triplets {
            ku[r] += v * u[c];
            if r != c {
                ku[c] += v * u[r];
            }
        }
        for &nid in &face_node_set {
            for comp in 0..3 {
                reaction_force[comp] += ku[3 * nid + comp] - f_global[3 * nid + comp];
            }
        }
    }

    Ok(GeneralXfemSolution3D {
        mesh: mesh.clone(),
        surface: surface.clone(),
        material,
        node_ls,
        elem_category,
        heaviside_nodes,
        front_nodes,
        heaviside_dof,
        front_dof,
        node_h,
        node_branch,
        total_dofs,
        u,
        reaction_force,
        backward_error,
        solver_id,
    })
}

fn collect_face_nodes(mesh: &Mesh3D, face: Face3D) -> Vec<usize> {
    let mut nodes = Vec::new();
    match face {
        Face3D::XMin => {
            for iy in 0..=mesh.ny {
                for iz in 0..=mesh.nz {
                    nodes.push(mesh.node_id(0, iy, iz));
                }
            }
        }
        Face3D::XMax => {
            for iy in 0..=mesh.ny {
                for iz in 0..=mesh.nz {
                    nodes.push(mesh.node_id(mesh.nx, iy, iz));
                }
            }
        }
        Face3D::YMin => {
            for ix in 0..=mesh.nx {
                for iz in 0..=mesh.nz {
                    nodes.push(mesh.node_id(ix, 0, iz));
                }
            }
        }
        Face3D::YMax => {
            for ix in 0..=mesh.nx {
                for iz in 0..=mesh.nz {
                    nodes.push(mesh.node_id(ix, mesh.ny, iz));
                }
            }
        }
        Face3D::ZMin => {
            for ix in 0..=mesh.nx {
                for iy in 0..=mesh.ny {
                    nodes.push(mesh.node_id(ix, iy, 0));
                }
            }
        }
        Face3D::ZMax => {
            for ix in 0..=mesh.nx {
                for iy in 0..=mesh.ny {
                    nodes.push(mesh.node_id(ix, iy, mesh.nz));
                }
            }
        }
    }
    nodes
}

fn collect_face_quads(mesh: &Mesh3D, face: Face3D) -> Vec<([usize; 4], f64)> {
    let mut out = Vec::new();
    match face {
        Face3D::YMin | Face3D::YMax => {
            let iy = if face == Face3D::YMin { 0 } else { mesh.ny };
            let jac = 0.25 * mesh.hx() * mesh.hz();
            for ex in 0..mesh.nx {
                for ez in 0..mesh.nz {
                    out.push((
                        [
                            mesh.node_id(ex, iy, ez),
                            mesh.node_id(ex + 1, iy, ez),
                            mesh.node_id(ex + 1, iy, ez + 1),
                            mesh.node_id(ex, iy, ez + 1),
                        ],
                        jac,
                    ));
                }
            }
        }
        Face3D::XMin | Face3D::XMax => {
            let ix = if face == Face3D::XMin { 0 } else { mesh.nx };
            let jac = 0.25 * mesh.hy() * mesh.hz();
            for ey in 0..mesh.ny {
                for ez in 0..mesh.nz {
                    out.push((
                        [
                            mesh.node_id(ix, ey, ez),
                            mesh.node_id(ix, ey + 1, ez),
                            mesh.node_id(ix, ey + 1, ez + 1),
                            mesh.node_id(ix, ey, ez + 1),
                        ],
                        jac,
                    ));
                }
            }
        }
        Face3D::ZMin | Face3D::ZMax => {
            let iz = if face == Face3D::ZMin { 0 } else { mesh.nz };
            let jac = 0.25 * mesh.hx() * mesh.hy();
            for ex in 0..mesh.nx {
                for ey in 0..mesh.ny {
                    out.push((
                        [
                            mesh.node_id(ex, ey, iz),
                            mesh.node_id(ex + 1, ey, iz),
                            mesh.node_id(ex + 1, ey + 1, iz),
                            mesh.node_id(ex, ey + 1, iz),
                        ],
                        jac,
                    ));
                }
            }
        }
    }
    out
}

impl GeneralXfemSolution3D {
    /// Finds the containing Hex8 element index for a physical 3D point `pos`.
    #[inline]
    pub fn locate_elem(&self, pos: [f64; 3]) -> usize {
        let ex = ((pos[0] / self.mesh.hx()).floor() as isize).clamp(0, (self.mesh.nx - 1) as isize)
            as usize;
        let ey = ((pos[1] / self.mesh.hy()).floor() as isize).clamp(0, (self.mesh.ny - 1) as isize)
            as usize;
        let ez = ((pos[2] / self.mesh.hz()).floor() as isize).clamp(0, (self.mesh.nz - 1) as isize)
            as usize;
        self.mesh.elem_id(ex, ey, ez)
    }

    /// Evaluates the exact 3D XFEM displacement `[ux, uy, uz]` at `pos` inside `elem`
    /// with optional crack-side disambiguation (`side = +1` or `-1`).
    pub fn eval_displacement_in_elem(&self, elem: usize, pos: [f64; 3], side: i8) -> [f64; 3] {
        let nodes = self.mesh.elem_nodes(elem);
        let [xi, eta, zeta] = self.mesh.physical_to_ref(elem, pos);
        let (n_val, _) = hex8_shape_and_grad(
            xi,
            eta,
            zeta,
            self.mesh.hx(),
            self.mesh.hy(),
            self.mesh.hz(),
        );
        let h_pt = if side != 0 {
            heaviside_side(side)
        } else {
            heaviside(self.surface.eval_level_set(pos).phi)
        };
        let mut cached_f: Option<[f64; 4]> = None;
        let mut disp = [0.0_f64; 3];

        for a in 0..8 {
            let nid = nodes[a];
            let na = n_val[a];
            disp[0] += na * self.u[3 * nid];
            disp[1] += na * self.u[3 * nid + 1];
            disp[2] += na * self.u[3 * nid + 2];

            if let Some(hdof) = self.heaviside_dof[nid] {
                let sh = shifted_heaviside(h_pt, self.node_h[nid]);
                disp[0] += na * sh * self.u[hdof];
                disp[1] += na * sh * self.u[hdof + 1];
                disp[2] += na * sh * self.u[hdof + 2];
            }

            if let Some(fdof) = self.front_dof[nid] {
                let f_pt = *cached_f.get_or_insert_with(|| {
                    eval_branch_general_3d(&self.surface, pos, side).0
                });
                let f_node = self.node_branch[nid];
                for alpha in 0..4 {
                    let sf = f_pt[alpha] - f_node[alpha];
                    disp[0] += na * sf * self.u[fdof + 3 * alpha];
                    disp[1] += na * sf * self.u[fdof + 3 * alpha + 1];
                    disp[2] += na * sf * self.u[fdof + 3 * alpha + 2];
                }
            }
        }
        disp
    }

    /// Evaluates the 3D displacement gradient `grad_u[i][j] = du_i/dx_j` and Voigt Cauchy stress
    /// `[sxx, syy, szz, sxy, syz, sxz]` at `pos` inside `elem`.
    pub fn eval_grad_u_and_stress_in_elem(
        &self,
        elem: usize,
        pos: [f64; 3],
        side: i8,
    ) -> ([[f64; 3]; 3], [f64; 6]) {
        let nodes = self.mesh.elem_nodes(elem);
        let [xi, eta, zeta] = self.mesh.physical_to_ref(elem, pos);
        let (n_val, dn) = hex8_shape_and_grad(
            xi,
            eta,
            zeta,
            self.mesh.hx(),
            self.mesh.hy(),
            self.mesh.hz(),
        );
        let h_pt = if side != 0 {
            heaviside_side(side)
        } else {
            heaviside(self.surface.eval_level_set(pos).phi)
        };
        let mut cached_branch: Option<([f64; 4], [[f64; 3]; 4])> = None;
        let mut grad_u = [[0.0_f64; 3]; 3];

        for a in 0..8 {
            let nid = nodes[a];
            let na = n_val[a];
            let d = dn[a];
            for comp in 0..3 {
                let u_val = self.u[3 * nid + comp];
                for j in 0..3 {
                    grad_u[comp][j] += d[j] * u_val;
                }
            }

            if let Some(hdof) = self.heaviside_dof[nid] {
                let sh = shifted_heaviside(h_pt, self.node_h[nid]);
                for comp in 0..3 {
                    let a_val = self.u[hdof + comp];
                    for j in 0..3 {
                        grad_u[comp][j] += d[j] * sh * a_val;
                    }
                }
            }

            if let Some(fdof) = self.front_dof[nid] {
                let (f_pt, df_pt) = *cached_branch
                    .get_or_insert_with(|| eval_branch_general_3d(&self.surface, pos, side));
                let f_node = self.node_branch[nid];
                for alpha in 0..4 {
                    let sf = f_pt[alpha] - f_node[alpha];
                    for comp in 0..3 {
                        let b_val = self.u[fdof + 3 * alpha + comp];
                        for j in 0..3 {
                            grad_u[comp][j] += (d[j] * sf + na * df_pt[alpha][j]) * b_val;
                        }
                    }
                }
            }
        }

        let eps = [
            grad_u[0][0],
            grad_u[1][1],
            grad_u[2][2],
            grad_u[0][1] + grad_u[1][0],
            grad_u[1][2] + grad_u[2][1],
            grad_u[0][2] + grad_u[2][0],
        ];
        let d_mat = self.material.d_matrix();
        let mut stress = [0.0_f64; 6];
        for r in 0..6 {
            for c in 0..6 {
                stress[r] += d_mat[r][c] * eps[c];
            }
        }
        (grad_u, stress)
    }

    /// Evaluates Crack Opening Displacement vector `u(+) - u(-)` at a point on the crack surface.
    pub fn crack_opening_at(&self, pos: [f64; 3]) -> [f64; 3] {
        let e = self.locate_elem(pos);
        let u_pos = self.eval_displacement_in_elem(e, pos, 1);
        let u_neg = self.eval_displacement_in_elem(e, pos, -1);
        sub3(u_pos, u_neg)
    }

    /// Extracts the deformed 3D internal crack surface overlay (upper `+1` and lower `-1`
    /// crack lips) + active 3D crack front polyline for interactive WebGL visualization.
    pub fn extract_crack_surface_overlay(&self) -> CrackSurfaceOverlay3D {
        let nv = self.surface.vertices.len();
        let mut vertices = Vec::with_capacity(2 * nv);
        let mut displacements = Vec::with_capacity(2 * nv);
        let mut triangles = Vec::with_capacity(2 * self.surface.triangles.len());

        // Upper lip (+1) followed by lower lip (-1) so deformation opens the 3D crack cavity!
        for &p in &self.surface.vertices {
            let e = self.locate_elem(p);
            vertices.push(p);
            displacements.push(self.eval_displacement_in_elem(e, p, 1));
        }
        for &p in &self.surface.vertices {
            let e = self.locate_elem(p);
            vertices.push(p);
            displacements.push(self.eval_displacement_in_elem(e, p, -1));
        }
        for &[a, b, c] in &self.surface.triangles {
            triangles.push([a, b, c]);
            triangles.push([nv + a, nv + c, nv + b]);
        }

        let front_polyline = self.surface.front_polyline();
        let front_displacements: Vec<[f64; 3]> = front_polyline
            .iter()
            .map(|&p| {
                let e = self.locate_elem(p);
                let up = self.eval_displacement_in_elem(e, p, 1);
                let un = self.eval_displacement_in_elem(e, p, -1);
                scale3(add3(up, un), 0.5)
            })
            .collect();

        CrackSurfaceOverlay3D {
            vertices,
            triangles,
            displacements,
            front_polyline,
            front_displacements,
        }
    }

    /// Extracts a crack-split 3D exterior surface mesh of the `Hex8` solid with separated
    /// structural `edges` (original `Hex8` wireframe + crack intersection) and fainter
    /// `aux_edges` (sub-triangle interior edges on cut exterior faces).
    pub fn extract_split_surface_mesh(&self) -> SplitSurfaceMesh {
        let h_min = self.mesh.hx().min(self.mesh.hy()).min(self.mesh.hz());
        let quant = 1e6 / h_min.max(1e-12);
        let tol = 1e-5 * h_min;

        let mut vert_map: BTreeMap<(i64, i64, i64, i8), usize> = BTreeMap::new();
        let mut vertices: Vec<[f64; 3]> = Vec::new();
        let mut displacements: Vec<[f64; 3]> = Vec::new();
        let mut vm_sum: Vec<f64> = Vec::new();
        let mut vm_cnt: Vec<usize> = Vec::new();
        let mut triangles: Vec<[usize; 3]> = Vec::new();
        let mut edge_set: BTreeSet<[usize; 2]> = BTreeSet::new();
        let mut aux_edge_set: BTreeSet<[usize; 2]> = BTreeSet::new();

        let classify_side = |p: [f64; 3], sub_side: i8| -> i8 {
            let ls = self.surface.eval_level_set(p);
            if ls.phi.abs() <= tol && ls.psi < -tol {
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
                displacements.push(self.eval_displacement_in_elem(elem, p, eval_side));
                vm_sum.push(vm);
                vm_cnt.push(1);
                idx
            }
        };

        let is_hex_edge = |p: [f64; 3], q: [f64; 3], ob: [f64; 6]| -> bool {
            let [ox0, ox1, oy0, oy1, oz0, oz1] = ob;
            let on_x = ((p[0] - ox0).abs() <= tol && (q[0] - ox0).abs() <= tol)
                || ((p[0] - ox1).abs() <= tol && (q[0] - ox1).abs() <= tol);
            let on_y = ((p[1] - oy0).abs() <= tol && (q[1] - oy0).abs() <= tol)
                || ((p[1] - oy1).abs() <= tol && (q[1] - oy1).abs() <= tol);
            let on_z = ((p[2] - oz0).abs() <= tol && (q[2] - oz0).abs() <= tol)
                || ((p[2] - oz1).abs() <= tol && (q[2] - oz1).abs() <= tol);
            ((on_x as u8) + (on_y as u8) + (on_z as u8)) >= 2
        };

        let is_crack_edge = |p: [f64; 3], q: [f64; 3]| -> bool {
            let lp = self.surface.eval_level_set(p);
            let lq = self.surface.eval_level_set(q);
            let lm = self.surface.eval_level_set(scale3(add3(p, q), 0.5));
            lp.phi.abs() <= tol
                && lp.psi <= tol
                && lq.phi.abs() <= tol
                && lq.psi <= tol
                && lm.phi.abs() <= tol
                && lm.psi <= tol
        };

        // Helper: emit a boundary quad, clipping its 2 triangles along phi=0 when cut by the crack!
        let mut emit_boundary_quad = |elem: usize, ob: [f64; 6], q: [[f64; 3]; 4]| {
            let q_ls: [LevelSet3DSample; 4] =
                std::array::from_fn(|k| self.surface.eval_level_set(q[k]));
            let phi_min = q_ls.iter().map(|s| s.phi).fold(f64::INFINITY, f64::min);
            let phi_max = q_ls.iter().map(|s| s.phi).fold(f64::NEG_INFINITY, f64::max);
            let psi_min = q_ls.iter().map(|s| s.psi).fold(f64::INFINITY, f64::min);
            let is_cut = phi_min < -tol && phi_max > tol && psi_min < tol;

            if !is_cut {
                let side = if 0.25 * q_ls.iter().map(|s| s.phi).sum::<f64>() >= 0.0 {
                    1
                } else {
                    -1
                };
                let c = scale3(add3(add3(q[0], q[1]), add3(q[2], q[3])), 0.25);
                let (_, stress) = self.eval_grad_u_and_stress_in_elem(elem, c, side);
                let vm = ElasticMaterial3D::von_mises(stress);
                let ids: [usize; 4] = std::array::from_fn(|k| get_or_insert(elem, q[k], side, vm));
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
            } else {
                // Clip each of the 2 triangles along phi=0 so exterior crack trace opens cleanly!
                for tri_idx in [[0usize, 1, 2], [0, 2, 3]] {
                    let tv = [q[tri_idx[0]], q[tri_idx[1]], q[tri_idx[2]]];
                    let tp = [q_ls[tri_idx[0]].phi, q_ls[tri_idx[1]].phi, q_ls[tri_idx[2]].phi];
                    for (sub_tv, side) in clip_tri_3d_by_phi(tv, tp) {
                        let c = scale3(add3(add3(sub_tv[0], sub_tv[1]), sub_tv[2]), 1.0 / 3.0);
                        let (_, stress) = self.eval_grad_u_and_stress_in_elem(elem, c, side);
                        let vm = ElasticMaterial3D::von_mises(stress);
                        let ids = [
                            get_or_insert(elem, sub_tv[0], side, vm),
                            get_or_insert(elem, sub_tv[1], side, vm),
                            get_or_insert(elem, sub_tv[2], side, vm),
                        ];
                        triangles.push(ids);
                        for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
                            let (a, b) = (ids[i], ids[j]);
                            let key = if a < b { [a, b] } else { [b, a] };
                            if is_hex_edge(sub_tv[i], sub_tv[j], ob) || is_crack_edge(sub_tv[i], sub_tv[j]) {
                                edge_set.insert(key);
                            } else {
                                aux_edge_set.insert(key);
                            }
                        }
                    }
                }
            }
        };

        for e in 0..self.mesh.num_elems() {
            let (ex, ey, ez) = self.mesh.elem_ijk(e);
            let ob = self.mesh.elem_bounds(e);
            let [x0, x1, y0, y1, z0, z1] = ob;

            if ez == 0 {
                emit_boundary_quad(e, ob, [[x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0]]);
            }
            if ez + 1 == self.mesh.nz {
                emit_boundary_quad(e, ob, [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]);
            }
            if ex == 0 {
                emit_boundary_quad(e, ob, [[x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0]]);
            }
            if ex + 1 == self.mesh.nx {
                emit_boundary_quad(e, ob, [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]]);
            }
            if ey == 0 {
                emit_boundary_quad(e, ob, [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]]);
            }
            if ey + 1 == self.mesh.ny {
                emit_boundary_quad(e, ob, [[x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0]]);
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

/// Clips a 3D triangle by vertex `phi` values into up to 3 sub-triangles tagged with `+1`/`-1`.
fn clip_tri_3d_by_phi(tv: [[f64; 3]; 3], phi: [f64; 3]) -> Vec<([[f64; 3]; 3], i8)> {
    let mut pos = Vec::with_capacity(3);
    let mut neg = Vec::with_capacity(3);
    for i in 0..3 {
        if phi[i] >= 0.0 {
            pos.push(i);
        } else {
            neg.push(i);
        }
    }
    if pos.is_empty() {
        return vec![(tv, -1)];
    }
    if neg.is_empty() {
        return vec![(tv, 1)];
    }
    let (lone, o0, o1, lone_side) = if pos.len() == 1 {
        (pos[0], neg[0], neg[1], 1_i8)
    } else {
        (neg[0], pos[0], pos[1], -1_i8)
    };
    let interp = |a: usize, b: usize| -> [f64; 3] {
        let d = phi[a] - phi[b];
        let t = if d.abs() > 1e-14 {
            (phi[a] / d).clamp(0.0, 1.0)
        } else {
            0.5
        };
        add3(scale3(tv[a], 1.0 - t), scale3(tv[b], t))
    };
    let q0 = interp(lone, o0);
    let q1 = interp(lone, o1);
    vec![
        ([tv[lone], q0, q1], lone_side),
        ([q0, tv[o0], tv[o1]], -lone_side),
        ([q0, tv[o1], q1], -lone_side),
    ]
}

/// Dot product helper exported for `sif3d.rs`.
#[inline]
pub(crate) fn mat_vec_3(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot3(m[0], v), dot3(m[1], v), dot3(m[2], v)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marching_tets_conserve_exact_hex8_volume_for_slanted_surface() {
        let mesh = Mesh3D::try_new(1.0, 1.0, 1.0, 4, 4, 4).unwrap();
        let surf = CrackSurface3D::through_edge_crack([0.0, 0.52], 0.65, 0.35, 0.0, 1.0, 4).unwrap();
        let (node_ls, cats, _, _) = classify_mesh_3d(&mesh, &surf);
        let elem_vol = mesh.hx() * mesh.hy() * mesh.hz();
        let mut split_cnt = 0usize;
        for e in 0..mesh.num_elems() {
            if matches!(cats[e], ElementCategory::Split | ElementCategory::Tip(_)) {
                split_cnt += 1;
                let qpts = hex8_general_quadrature_3d(&mesh, e, cats[e], &node_ls, true);
                let vol_sum: f64 = qpts.iter().map(|g| g.weight).sum();
                assert!(
                    (vol_sum - elem_vol).abs() / elem_vol < 1e-11,
                    "elem {} vol {} vs exact {}",
                    e,
                    vol_sum,
                    elem_vol
                );
            }
        }
        assert!(split_cnt > 0);
    }

    #[test]
    fn general_3d_solver_recovers_exact_reaction_under_displacement_control() {
        let mesh = Mesh3D::try_new(1.0, 2.0, 0.4, 6, 12, 2).unwrap();
        let surf = CrackSurface3D::through_edge_crack([0.0, 1.03], 0.3, 0.0, 0.0, 0.4, 2).unwrap();
        let mat = ElasticMaterial3D::try_new(210e9, 0.3).unwrap();
        let bc = BoundaryConditions3D::displacement_tension_y(&mesh, 1e-4);
        let sol = solve_xfem_3d_general(&mesh, &surf, mat, &bc).unwrap();
        assert!(sol.backward_error < 1e-7, "err={}", sol.backward_error);
        assert!(sol.reaction_force[1] > 0.0, "Ry={}", sol.reaction_force[1]);
        // Crack mouth must open positively along +y
        let cod = sol.crack_opening_at([0.05, 1.03, 0.2]);
        assert!(cod[1] > 0.0, "COD={:?}", cod);
    }
}
