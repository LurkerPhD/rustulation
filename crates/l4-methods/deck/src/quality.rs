//! Isoparametric positive-Jacobian mesh quality checker for all 7 supported `CellType`s.
//!
//! Operates directly on `fem_ir::MeshIR` with zero dependency on `plugin-fem`.

use fem_ir::{CaseIR, CellType, MeshIR, NodeId};

use crate::report::MeshQualitySummary;

const GAUSS_1D_2PT: f64 = 0.577_350_269_189_625_7;
const DEGENERATE_JAC_TOL: f64 = 1e-15;

/// Computes comprehensive mesh geometry and positive-Jacobian quality summary.
pub fn inspect_mesh_quality(mesh: &MeshIR) -> MeshQualitySummary {
    inspect_mesh_quality_impl(mesh, None)
}

/// Computes mesh quality using `CaseIR` section physics: 3D `SectionSpec::Shell` elements
/// define their own local normal `+e3` (so XY-planar shells with `-z` normal are valid),
/// while 2D solid blocks retain strict CCW signed XY-plane Jacobian checks.
pub fn inspect_mesh_quality_for_case(case: &CaseIR) -> MeshQualitySummary {
    inspect_mesh_quality_impl(&case.mesh, Some(case))
}

fn inspect_mesh_quality_impl(mesh: &MeshIR, case: Option<&CaseIR>) -> MeshQualitySummary {
    let total_elems = case
        .map(CaseIR::total_structural_elements)
        .unwrap_or_else(|| mesh.num_elements());
    let mut summary = MeshQualitySummary {
        num_nodes: mesh.num_nodes(),
        num_elements: total_elems,
        valid: mesh.num_nodes() > 0 && total_elems > 0,
        ..Default::default()
    };
    if let Some(c) = case {
        if !c.springs.is_empty() {
            *summary.elements_by_type.entry("ScalarSpring".to_string()).or_insert(0) += c.springs.len();
        }
        if !c.bushings.is_empty() {
            *summary.elements_by_type.entry("Bushing".to_string()).or_insert(0) += c.bushings.len();
        }
    }

    if let Some(&first) = mesh.coords.first() {
        let mut bmin = first;
        let mut bmax = first;
        for c in &mesh.coords[1..] {
            for k in 0..3 {
                if c[k] < bmin[k] {
                    bmin[k] = c[k];
                }
                if c[k] > bmax[k] {
                    bmax[k] = c[k];
                }
            }
        }
        summary.bbox_min = Some(bmin);
        summary.bbox_max = Some(bmax);
    }

    for block in &mesh.blocks {
        let type_key = format!("{:?}", block.cell_type);
        *summary.elements_by_type.entry(type_key).or_insert(0) += block.num_elems();
        let is_shell = case
            .and_then(|c| c.properties.get(&block.property_id))
            .map(|p| p.section.is_shell())
            .unwrap_or(false);

        for local_idx in 0..block.num_elems() {
            let elem_id = block.elem_ids[local_idx];
            let ext_id = mesh
                .external_ids
                .external_elem_id(elem_id)
                .unwrap_or((elem_id.0 + 1) as i64);
            let nodes = block.nodes_of(local_idx);
            let (emin, emax) = if block.cell_type == CellType::Line2 {
                let p0 = mesh.coords[nodes[0].0];
                let p1 = mesh.coords[nodes[1].0];
                let len = if let Some(aux) = block.line2_aux_of(local_idx) {
                    let pa = [p0[0] + aux.wa[0], p0[1] + aux.wa[1], p0[2] + aux.wa[2]];
                    let pb = [p1[0] + aux.wb[0], p1[1] + aux.wb[1], p1[2] + aux.wb[2]];
                    norm3([pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]])
                } else {
                    norm3([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]])
                };
                (len, len)
            } else {
                element_jacobian_bounds_impl(block.cell_type, nodes, &mesh.coords, is_shell)
            };

            summary.min_jacobian = Some(match summary.min_jacobian {
                Some(cur) => cur.min(emin),
                None => emin,
            });
            summary.max_jacobian = Some(match summary.max_jacobian {
                Some(cur) => cur.max(emax),
                None => emax,
            });

            if !emin.is_finite() || !emax.is_finite() || emin < -DEGENERATE_JAC_TOL {
                summary.negative_jacobian_elements.push(ext_id);
                summary.valid = false;
            } else if emin <= DEGENERATE_JAC_TOL {
                summary.zero_or_degenerate_elements.push(ext_id);
                summary.valid = false;
            }
        }
    }

    summary
}

/// Evaluates `(min_det_j, max_det_j)` across Gauss points for a single element.
pub fn element_jacobian_bounds(
    cell_type: CellType,
    nodes: &[NodeId],
    coords: &[[f64; 3]],
) -> (f64, f64) {
    element_jacobian_bounds_impl(cell_type, nodes, coords, false)
}

fn element_jacobian_bounds_impl(
    cell_type: CellType,
    nodes: &[NodeId],
    coords: &[[f64; 3]],
    is_shell: bool,
) -> (f64, f64) {
    match cell_type {
        CellType::Line2 => {
            let p0 = coords[nodes[0].0];
            let p1 = coords[nodes[1].0];
            let len = norm3([p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]]);
            (len, len)
        }
        CellType::Tri3 => {
            let j = tri3_jacobian(
                coords[nodes[0].0],
                coords[nodes[1].0],
                coords[nodes[2].0],
                is_shell,
            );
            (j, j)
        }
        CellType::Tri6 => {
            let mut pts = [[0.0; 3]; 6];
            for i in 0..6 {
                pts[i] = coords[nodes[i].0];
            }
            let gps = [(1.0 / 6.0, 1.0 / 6.0), (2.0 / 3.0, 1.0 / 6.0), (1.0 / 6.0, 2.0 / 3.0)];
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            for &(r, s) in &gps {
                let l0 = 1.0 - r - s;
                let dr = [1.0 - 4.0 * l0, 4.0 * r - 1.0, 0.0, 4.0 * (l0 - r), 4.0 * s, -4.0 * s];
                let ds = [1.0 - 4.0 * l0, 0.0, 4.0 * s - 1.0, -4.0 * r, 4.0 * r, 4.0 * (l0 - s)];
                let mut gr = [0.0; 3];
                let mut gs = [0.0; 3];
                for a in 0..6 {
                    for k in 0..3 {
                        gr[k] += dr[a] * pts[a][k];
                        gs[k] += ds[a] * pts[a][k];
                    }
                }
                let j = if is_shell {
                    let cx = gr[1] * gs[2] - gr[2] * gs[1];
                    let cy = gr[2] * gs[0] - gr[0] * gs[2];
                    let cz = gr[0] * gs[1] - gr[1] * gs[0];
                    (cx * cx + cy * cy + cz * cz).sqrt()
                } else {
                    gr[0] * gs[1] - gr[1] * gs[0]
                };
                min_j = min_j.min(j);
                max_j = max_j.max(j);
            }
            (min_j, max_j)
        }
        CellType::Quad4 => {
            let pts = [
                coords[nodes[0].0],
                coords[nodes[1].0],
                coords[nodes[2].0],
                coords[nodes[3].0],
            ];
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            for &xi in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                for &eta in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                    let j = quad4_jacobian(&pts, xi, eta, is_shell);
                    min_j = min_j.min(j);
                    max_j = max_j.max(j);
                }
            }
            (min_j, max_j)
        }
        CellType::Quad8 => {
            let mut pts = [[0.0; 3]; 8];
            for i in 0..8 {
                pts[i] = coords[nodes[i].0];
            }
            let g3 = [-(0.6_f64).sqrt(), 0.0, (0.6_f64).sqrt()];
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            for &xi in &g3 {
                for &eta in &g3 {
                    let j = quad8_jacobian(&pts, xi, eta, is_shell);
                    min_j = min_j.min(j);
                    max_j = max_j.max(j);
                }
            }
            (min_j, max_j)
        }
        CellType::Tet4 => {
            let j = tet4_jacobian(
                coords[nodes[0].0],
                coords[nodes[1].0],
                coords[nodes[2].0],
                coords[nodes[3].0],
            );
            (j, j)
        }
        CellType::Tet10 => {
            let mut pts = [[0.0; 3]; 10];
            for i in 0..10 {
                pts[i] = coords[nodes[i].0];
            }
            // Standard 4-point symmetric Gauss quadrature on reference tetrahedron.
            let a = 0.585_410_196_624_968_5;
            let b = 0.138_196_601_125_010_5;
            let qpts = [(b, b, b), (a, b, b), (b, a, b), (b, b, a)];
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            for &(r, s, t) in &qpts {
                let j = tet10_jacobian(&pts, r, s, t);
                min_j = min_j.min(j);
                max_j = max_j.max(j);
            }
            (min_j, max_j)
        }
        CellType::Hex8 => {
            let mut pts = [[0.0; 3]; 8];
            for i in 0..8 {
                pts[i] = coords[nodes[i].0];
            }
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            for &xi in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                for &eta in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                    for &zeta in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                        let j = hex8_jacobian(&pts, xi, eta, zeta);
                        min_j = min_j.min(j);
                        max_j = max_j.max(j);
                    }
                }
            }
            (min_j, max_j)
        }
        CellType::Hex20 => {
            let mut pts = [[0.0; 3]; 20];
            for i in 0..20 {
                pts[i] = coords[nodes[i].0];
            }
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            for &xi in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                for &eta in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                    for &zeta in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                        let j = hex20_jacobian(&pts, xi, eta, zeta);
                        min_j = min_j.min(j);
                        max_j = max_j.max(j);
                    }
                }
            }
            (min_j, max_j)
        }
        CellType::Wedge6 => {
            let mut pts = [[0.0; 3]; 6];
            for i in 0..6 {
                pts[i] = coords[nodes[i].0];
            }
            let tri_pts = [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)];
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            for &zeta in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                for &(r, s) in &tri_pts {
                    let j = wedge6_jacobian(&pts, r, s, zeta);
                    min_j = min_j.min(j);
                    max_j = max_j.max(j);
                }
            }
            (min_j, max_j)
        }
        CellType::Wedge15 => {
            let mut pts = [[0.0; 3]; 15];
            for i in 0..15 {
                pts[i] = coords[nodes[i].0];
            }
            let tri_pts = [(0.5, 0.0), (0.5, 0.5), (0.0, 0.5)];
            let z3 = [-(0.6_f64).sqrt(), 0.0, (0.6_f64).sqrt()];
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            for &zeta in &z3 {
                for &(r, s) in &tri_pts {
                    let j = wedge15_jacobian(&pts, r, s, zeta);
                    min_j = min_j.min(j);
                    max_j = max_j.max(j);
                }
            }
            (min_j, max_j)
        }
        CellType::Pyramid5 => {
            let mut pts = [[0.0; 3]; 5];
            for i in 0..5 {
                pts[i] = coords[nodes[i].0];
            }
            let z_pts = [0.5 * (1.0 - GAUSS_1D_2PT), 0.5 * (1.0 + GAUSS_1D_2PT)];
            let mut min_j = f64::INFINITY;
            let mut max_j = f64::NEG_INFINITY;
            for &zeta in &z_pts {
                for &u in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                    for &v in &[-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                        let j = pyramid5_jacobian(&pts, u, v, zeta);
                        min_j = min_j.min(j);
                        max_j = max_j.max(j);
                    }
                }
            }
            (min_j, max_j)
        }
    }
}

fn is_xy_planar(pts: &[[f64; 3]]) -> bool {
    let z0 = pts[0][2];
    pts.iter().all(|p| (p[2] - z0).abs() <= 1e-12)
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn det3(c0: [f64; 3], c1: [f64; 3], c2: [f64; 3]) -> f64 {
    c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
        - c1[0] * (c0[1] * c2[2] - c0[2] * c2[1])
        + c2[0] * (c0[1] * c1[2] - c0[2] * c1[1])
}

fn surface_jacobian_2d(
    pts: &[[f64; 3]],
    dx_dxi: [f64; 3],
    dx_deta: [f64; 3],
    is_shell: bool,
) -> f64 {
    if !is_shell && is_xy_planar(pts) {
        dx_dxi[0] * dx_deta[1] - dx_dxi[1] * dx_deta[0]
    } else {
        norm3(cross3(dx_dxi, dx_deta))
    }
}

fn tri3_jacobian(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], is_shell: bool) -> f64 {
    let dx_dxi = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let dx_deta = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    surface_jacobian_2d(&[p0, p1, p2], dx_dxi, dx_deta, is_shell)
}

fn quad4_jacobian(pts: &[[f64; 3]; 4], xi: f64, eta: f64, is_shell: bool) -> f64 {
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
    let mut dx_dxi = [0.0; 3];
    let mut dx_deta = [0.0; 3];
    for a in 0..4 {
        for k in 0..3 {
            dx_dxi[k] += dn_dxi[a] * pts[a][k];
            dx_deta[k] += dn_deta[a] * pts[a][k];
        }
    }
    surface_jacobian_2d(pts, dx_dxi, dx_deta, is_shell)
}

fn quad8_jacobian(pts: &[[f64; 3]; 8], xi: f64, eta: f64, is_shell: bool) -> f64 {
    // Canonical VTK Quad8 Serendipity shape derivatives:
    // corners 0..3: 0.25*(1+si*xi)*(1+ti*eta)*(si*xi + ti*eta - 1)
    // midsides:
    // 4 (0,-1): 0.5*(1 - xi^2)*(1 - eta)
    // 5 (1, 0): 0.5*(1 + xi)*(1 - eta^2)
    // 6 (0, 1): 0.5*(1 - xi^2)*(1 + eta)
    // 7 (-1,0): 0.5*(1 - xi)*(1 - eta^2)
    let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let mut dn_dxi = [0.0; 8];
    let mut dn_deta = [0.0; 8];
    for (i, &(s, t)) in corners.iter().enumerate() {
        dn_dxi[i] = 0.25 * s * (1.0 + t * eta) * (2.0 * s * xi + t * eta);
        dn_deta[i] = 0.25 * t * (1.0 + s * xi) * (s * xi + 2.0 * t * eta);
    }
    dn_dxi[4] = -xi * (1.0 - eta);
    dn_deta[4] = -0.5 * (1.0 - xi * xi);
    dn_dxi[5] = 0.5 * (1.0 - eta * eta);
    dn_deta[5] = -eta * (1.0 + xi);
    dn_dxi[6] = -xi * (1.0 + eta);
    dn_deta[6] = 0.5 * (1.0 - xi * xi);
    dn_dxi[7] = -0.5 * (1.0 - eta * eta);
    dn_deta[7] = -eta * (1.0 - xi);

    let mut dx_dxi = [0.0; 3];
    let mut dx_deta = [0.0; 3];
    for a in 0..8 {
        for k in 0..3 {
            dx_dxi[k] += dn_dxi[a] * pts[a][k];
            dx_deta[k] += dn_deta[a] * pts[a][k];
        }
    }
    surface_jacobian_2d(pts, dx_dxi, dx_deta, is_shell)
}

fn tet4_jacobian(p0: [f64; 3], p1: [f64; 3], p2: [f64; 3], p3: [f64; 3]) -> f64 {
    let c0 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
    let c1 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
    let c2 = [p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]];
    det3(c0, c1, c2)
}

fn tet10_jacobian(pts: &[[f64; 3]; 10], r: f64, s: f64, t: f64) -> f64 {
    // L0 = 1 - r - s - t, L1 = r, L2 = s, L3 = t
    // N0 = L0*(2*L0-1), N1 = L1*(2*L1-1), N2 = L2*(2*L2-1), N3 = L3*(2*L3-1)
    // N4 = 4*L0*L1, N5 = 4*L1*L2, N6 = 4*L2*L0, N7 = 4*L0*L3, N8 = 4*L1*L3, N9 = 4*L2*L3
    let l0 = 1.0 - r - s - t;
    let dl0 = -(4.0 * l0 - 1.0);
    let dn_dr = [
        dl0,
        4.0 * r - 1.0,
        0.0,
        0.0,
        4.0 * (l0 - r),
        4.0 * s,
        -4.0 * s,
        -4.0 * t,
        4.0 * t,
        0.0,
    ];
    let dn_ds = [
        dl0,
        0.0,
        4.0 * s - 1.0,
        0.0,
        -4.0 * r,
        4.0 * r,
        4.0 * (l0 - s),
        -4.0 * t,
        0.0,
        4.0 * t,
    ];
    let dn_dt = [
        dl0,
        0.0,
        0.0,
        4.0 * t - 1.0,
        -4.0 * r,
        0.0,
        -4.0 * s,
        4.0 * (l0 - t),
        4.0 * r,
        4.0 * s,
    ];
    let mut c0 = [0.0; 3];
    let mut c1 = [0.0; 3];
    let mut c2 = [0.0; 3];
    for a in 0..10 {
        for k in 0..3 {
            c0[k] += dn_dr[a] * pts[a][k];
            c1[k] += dn_ds[a] * pts[a][k];
            c2[k] += dn_dt[a] * pts[a][k];
        }
    }
    det3(c0, c1, c2)
}

fn hex8_jacobian(pts: &[[f64; 3]; 8], xi: f64, eta: f64, zeta: f64) -> f64 {
    let signs: [(f64, f64, f64); 8] = [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ];
    let mut c0 = [0.0; 3];
    let mut c1 = [0.0; 3];
    let mut c2 = [0.0; 3];
    for (a, &(s, t, u)) in signs.iter().enumerate() {
        let dr = 0.125 * s * (1.0 + t * eta) * (1.0 + u * zeta);
        let ds = 0.125 * t * (1.0 + s * xi) * (1.0 + u * zeta);
        let dt = 0.125 * u * (1.0 + s * xi) * (1.0 + t * eta);
        for k in 0..3 {
            c0[k] += dr * pts[a][k];
            c1[k] += ds * pts[a][k];
            c2[k] += dt * pts[a][k];
        }
    }
    det3(c0, c1, c2)
}

fn hex20_jacobian(pts: &[[f64; 3]; 20], xi: f64, eta: f64, zeta: f64) -> f64 {
    // Canonical VTK Hex20 Serendipity shape derivatives.
    let corners: [(f64, f64, f64); 8] = [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ];
    let mut dn_dr = [0.0; 20];
    let mut dn_ds = [0.0; 20];
    let mut dn_dt = [0.0; 20];

    for (i, &(s, t, u)) in corners.iter().enumerate() {
        let f1 = 1.0 + s * xi;
        let f2 = 1.0 + t * eta;
        let f3 = 1.0 + u * zeta;
        let g = s * xi + t * eta + u * zeta - 2.0;
        dn_dr[i] = 0.125 * s * f2 * f3 * (g + f1);
        dn_ds[i] = 0.125 * t * f1 * f3 * (g + f2);
        dn_dt[i] = 0.125 * u * f1 * f2 * (g + f3);
    }

    // Midside nodes along xi (xi_i = 0): N = 0.25*(1 - xi^2)*(1 + t*eta)*(1 + u*zeta)
    // indices: 8 (0,-1,-1), 10 (0,1,-1), 12 (0,-1,1), 14 (0,1,1)
    for &(idx, t, u) in &[(8, -1.0, -1.0), (10, 1.0, -1.0), (12, -1.0, 1.0), (14, 1.0, 1.0)] {
        dn_dr[idx] = -0.5 * xi * (1.0 + t * eta) * (1.0 + u * zeta);
        dn_ds[idx] = 0.25 * (1.0 - xi * xi) * t * (1.0 + u * zeta);
        dn_dt[idx] = 0.25 * (1.0 - xi * xi) * (1.0 + t * eta) * u;
    }

    // Midside nodes along eta (eta_i = 0): N = 0.25*(1 + s*xi)*(1 - eta^2)*(1 + u*zeta)
    // indices: 9 (1,0,-1), 11 (-1,0,-1), 13 (1,0,1), 15 (-1,0,1)
    for &(idx, s, u) in &[(9, 1.0, -1.0), (11, -1.0, -1.0), (13, 1.0, 1.0), (15, -1.0, 1.0)] {
        dn_dr[idx] = 0.25 * s * (1.0 - eta * eta) * (1.0 + u * zeta);
        dn_ds[idx] = -0.5 * eta * (1.0 + s * xi) * (1.0 + u * zeta);
        dn_dt[idx] = 0.25 * (1.0 + s * xi) * (1.0 - eta * eta) * u;
    }

    // Midside nodes along zeta (zeta_i = 0): N = 0.25*(1 + s*xi)*(1 + t*eta)*(1 - zeta^2)
    // indices: 16 (-1,-1,0), 17 (1,-1,0), 18 (1,1,0), 19 (-1,1,0)
    for &(idx, s, t) in &[
        (16, -1.0, -1.0),
        (17, 1.0, -1.0),
        (18, 1.0, 1.0),
        (19, -1.0, 1.0),
    ] {
        dn_dr[idx] = 0.25 * s * (1.0 + t * eta) * (1.0 - zeta * zeta);
        dn_ds[idx] = 0.25 * (1.0 + s * xi) * t * (1.0 - zeta * zeta);
        dn_dt[idx] = -0.5 * zeta * (1.0 + s * xi) * (1.0 + t * eta);
    }

    let mut c0 = [0.0; 3];
    let mut c1 = [0.0; 3];
    let mut c2 = [0.0; 3];
    for a in 0..20 {
        for k in 0..3 {
            c0[k] += dn_dr[a] * pts[a][k];
            c1[k] += dn_ds[a] * pts[a][k];
            c2[k] += dn_dt[a] * pts[a][k];
        }
    }
    det3(c0, c1, c2)
}

fn wedge6_jacobian(pts: &[[f64; 3]; 6], r: f64, s: f64, zeta: f64) -> f64 {
    let t = 1.0 - r - s;
    let zm = 0.5 * (1.0 - zeta);
    let zp = 0.5 * (1.0 + zeta);
    let dn_dr = [-zm, zm, 0.0, -zp, zp, 0.0];
    let dn_ds = [-zm, 0.0, zm, -zp, 0.0, zp];
    let dn_dz = [-0.5 * t, -0.5 * r, -0.5 * s, 0.5 * t, 0.5 * r, 0.5 * s];
    let mut c0 = [0.0; 3];
    let mut c1 = [0.0; 3];
    let mut c2 = [0.0; 3];
    for a in 0..6 {
        for k in 0..3 {
            c0[k] += dn_dr[a] * pts[a][k];
            c1[k] += dn_ds[a] * pts[a][k];
            c2[k] += dn_dz[a] * pts[a][k];
        }
    }
    det3(c0, c1, c2)
}

fn wedge15_jacobian(pts: &[[f64; 3]; 15], r: f64, s: f64, zeta: f64) -> f64 {
    let t = 1.0 - r - s;
    let l = [t, r, s];
    const DL_DR: [f64; 3] = [-1.0, 1.0, 0.0];
    const DL_DS: [f64; 3] = [-1.0, 0.0, 1.0];
    let mut dn_dr = [0.0; 15];
    let mut dn_ds = [0.0; 15];
    let mut dn_dz = [0.0; 15];
    let zm = 1.0 - zeta;
    let zp = 1.0 + zeta;
    let z2 = 1.0 - zeta * zeta;

    for i in 0..3 {
        let li = l[i];
        let d_dl_b = 0.5 * zm * (4.0 * li - 2.0 - zeta);
        dn_dr[i] = d_dl_b * DL_DR[i];
        dn_ds[i] = d_dl_b * DL_DS[i];
        dn_dz[i] = 0.5 * li * (1.0 - 2.0 * li + 2.0 * zeta);

        let d_dl_t = 0.5 * zp * (4.0 * li - 2.0 + zeta);
        dn_dr[3 + i] = d_dl_t * DL_DR[i];
        dn_ds[3 + i] = d_dl_t * DL_DS[i];
        dn_dz[3 + i] = 0.5 * li * (2.0 * li - 1.0 + 2.0 * zeta);
    }
    const TRI_EDGES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
    for (k, &(a, b)) in TRI_EDGES.iter().enumerate() {
        let la = l[a];
        let lb = l[b];
        let dprod_dr = DL_DR[a] * lb + la * DL_DR[b];
        let dprod_ds = DL_DS[a] * lb + la * DL_DS[b];
        dn_dr[6 + k] = 2.0 * dprod_dr * zm;
        dn_ds[6 + k] = 2.0 * dprod_ds * zm;
        dn_dz[6 + k] = -2.0 * la * lb;
        dn_dr[9 + k] = 2.0 * dprod_dr * zp;
        dn_ds[9 + k] = 2.0 * dprod_ds * zp;
        dn_dz[9 + k] = 2.0 * la * lb;
    }
    for i in 0..3 {
        dn_dr[12 + i] = DL_DR[i] * z2;
        dn_ds[12 + i] = DL_DS[i] * z2;
        dn_dz[12 + i] = -2.0 * zeta * l[i];
    }

    let mut c0 = [0.0; 3];
    let mut c1 = [0.0; 3];
    let mut c2 = [0.0; 3];
    for a in 0..15 {
        for k in 0..3 {
            c0[k] += dn_dr[a] * pts[a][k];
            c1[k] += dn_ds[a] * pts[a][k];
            c2[k] += dn_dz[a] * pts[a][k];
        }
    }
    det3(c0, c1, c2)
}

fn pyramid5_jacobian(pts: &[[f64; 3]; 5], u: f64, v: f64, zeta: f64) -> f64 {
    let omz = 1.0 - zeta;
    let um = 1.0 - u;
    let up = 1.0 + u;
    let vm = 1.0 - v;
    let vp = 1.0 + v;
    let dn_du = [-0.25 * vm * omz, 0.25 * vm * omz, 0.25 * vp * omz, -0.25 * vp * omz, 0.0];
    let dn_dv = [-0.25 * um * omz, -0.25 * up * omz, 0.25 * up * omz, 0.25 * um * omz, 0.0];
    let dn_dz = [-0.25 * um * vm, -0.25 * up * vm, -0.25 * up * vp, -0.25 * um * vp, 1.0];
    let mut c0 = [0.0; 3];
    let mut c1 = [0.0; 3];
    let mut c2 = [0.0; 3];
    for a in 0..5 {
        for k in 0..3 {
            c0[k] += dn_du[a] * pts[a][k];
            c1[k] += dn_dv[a] * pts[a][k];
            c2[k] += dn_dz[a] * pts[a][k];
        }
    }
    det3(c0, c1, c2)
}

/// Integrate a unit pressure into positive slave-node tributary areas in the
/// reference geometry. For quadratic solid faces, consistent row sums can be
/// negative. Use positive diagonal scaling for Quad8 and a Tri3 subdivision
/// for Tri6. Neither approximation is a surface-to-surface mortar method.
pub(crate) fn contact_reference_areas(
    p: &[[f64; 3]],
    section: &fem_ir::SectionSpec,
) -> Option<Vec<f64>> {
    use fem_ir::SectionSpec;
    let g = (0.6_f64).sqrt();
    let points = [(-g, 5.0 / 9.0), (0.0, 8.0 / 9.0), (g, 5.0 / 9.0)];
    let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let mut weights = vec![0.0; p.len()];
    match section {
        SectionSpec::Solid3D => match p.len() {
            3 | 6 => {
                let facets: &[[usize; 3]] = if p.len() == 3 {
                    &[[0, 1, 2]]
                } else {
                    &[[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]
                };
                for &[a, b, c] in facets {
                    let share = tri3_jacobian(p[a], p[b], p[c], true) / 6.0;
                    for i in [a, b, c] {
                        weights[i] += share;
                    }
                }
            }
            4 => {
                let face = p.try_into().ok()?;
                for r in [-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                    for s in [-GAUSS_1D_2PT, GAUSS_1D_2PT] {
                        let da = quad4_jacobian(face, r, s, true);
                        for (i, (x, y)) in corners.iter().enumerate() {
                            weights[i] += 0.25 * (1.0 + x * r) * (1.0 + y * s) * da;
                        }
                    }
                }
            }
            8 => {
                let face = p.try_into().ok()?;
                let mut area = 0.0;
                for (r, wr) in points {
                    for (s, ws) in points {
                        let da = wr * ws * quad8_jacobian(face, r, s, true);
                        area += da;
                        for (i, (x, y)) in corners.iter().enumerate() {
                            let n = 0.25 * (1.0 + x * r) * (1.0 + y * s) * (x * r + y * s - 1.0);
                            let mid = if i % 2 == 0 {
                                0.5 * (1.0 - r * r) * (1.0 + y * s)
                            } else {
                                0.5 * (1.0 - s * s) * (1.0 + x * r)
                            };
                            weights[i] += n * n * da;
                            weights[4 + i] += mid * mid * da;
                        }
                    }
                }
                let scale = area / weights.iter().sum::<f64>();
                for v in &mut weights {
                    *v *= scale;
                }
            }
            _ => return None,
        },
        _ => {
            let t = match *section {
                SectionSpec::Solid2DPlaneStress { thickness }
                | SectionSpec::Solid2DPlaneStrainThick { thickness } => thickness,
                SectionSpec::Solid2DPlaneStrain => 1.0,
                _ => return None,
            };
            match p {
                [a, b] => weights.fill(0.5 * t * (b[0] - a[0]).hypot(b[1] - a[1])),
                [a, b, m] => {
                    for (r, w) in points {
                        let d = |i: usize| {
                            0.5 * (b[i] - a[i]) + r * ((a[i] - m[i]) + (b[i] - m[i]))
                        };
                        let da = t * w * d(0).hypot(d(1));
                        weights[0] += 0.5 * r * (r - 1.0) * da;
                        weights[1] += 0.5 * r * (r + 1.0) * da;
                        weights[2] += (1.0 - r * r) * da;
                    }
                }
                _ => return None,
            }
        }
    }
    weights.iter().all(|&v| v.is_finite() && v > 0.0).then_some(weights)
}
