//! Conforming sub-triangulation and quadrature rules for 2D Quad4 and 3D Hex8 XFEM elements:
//! - Standard 2D tensor-product Gauss-Legendre (`2x2`, `5x5`)
//! - Conforming sub-triangulation of split 2D quads along piecewise-linear crack polylines
//!   (handles both straight and kinked cracks) with Dunavant order-5 (7-pt) / order-7 (13-pt) rules
//! - Tip-fan triangulation around crack tip `T` with Duffy collapsed-quad singular quadrature
//!   that algebraically cancels the `1/r` crack-tip singularity
//! - 3D Hex8 decomposition into 6 Kuhn tetrahedra + plane-clipping marching tetrahedra
//!   with Keast/Hammer tetrahedron Gauss quadrature and extruded Duffy front quadrature.

use crate::level_set::{clip_crack_to_box, Crack2D, CrackPlane3D, ElementCategory, Mesh2D};

/// Physical 2D quadrature point with integration weight and crack side tag (`+1`, `-1`, or `0`).
#[derive(Debug, Clone, Copy)]
pub struct GaussPoint2D {
    pub x: f64,
    pub y: f64,
    pub weight: f64,
    pub side: i8,
}

/// Physical 3D quadrature point with integration weight and crack side tag (`+1`, `-1`, or `0`).
#[derive(Debug, Clone, Copy)]
pub struct GaussPoint3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub weight: f64,
    pub side: i8,
}

/// A conforming sub-triangle inside a 2D element, tagged with its crack side (`+1` or `-1`).
#[derive(Debug, Clone, Copy)]
pub struct SubTri2D {
    pub verts: [[f64; 2]; 3],
    pub side: i8,
}

/// Complete conforming subdivision of a 2D Quad4 element (used for both quadrature and
/// crack-split visualization mesh extraction).
#[derive(Debug, Clone)]
pub struct QuadSubdivision2D {
    pub tris: Vec<SubTri2D>,
    pub is_tip: bool,
    pub tip_pos: Option<[f64; 2]>,
}

/// Signed area of a 2D triangle `(a, b, c)` (positive for CCW winding).
#[inline]
pub fn signed_tri_area(verts: [[f64; 2]; 3]) -> f64 {
    let [a, b, c] = verts;
    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
}

/// Unsigned area of a 2D triangle.
#[inline]
pub fn tri_area(verts: [[f64; 2]; 3]) -> f64 {
    signed_tri_area(verts).abs()
}

/// 1D Gauss-Legendre nodes and weights on `[-1, 1]`.
pub fn gauss_legendre_1d(order: usize) -> &'static [(f64, f64)] {
    match order {
        1 => &[(0.0, 2.0)],
        2 => &[
            (-0.577_350_269_189_625_8, 1.0),
            (0.577_350_269_189_625_8, 1.0),
        ],
        3 => &[
            (-0.774_596_669_241_483_4, 0.555_555_555_555_555_6),
            (0.0, 0.888_888_888_888_888_8),
            (0.774_596_669_241_483_4, 0.555_555_555_555_555_6),
        ],
        4 => &[
            (-0.861_136_311_594_052_6, 0.347_854_845_137_453_8),
            (-0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
            (0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
            (0.861_136_311_594_052_6, 0.347_854_845_137_453_8),
        ],
        5 => &[
            (-0.906_179_845_938_664_0, 0.236_926_885_056_189_1),
            (-0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
            (0.0, 0.568_888_888_888_888_9),
            (0.538_469_310_105_683_1, 0.478_628_670_499_366_5),
            (0.906_179_845_938_664_0, 0.236_926_885_056_189_1),
        ],
        6 => &[
            (-0.932_469_514_203_152_1, 0.171_324_492_379_170_4),
            (-0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
            (-0.238_619_186_083_196_9, 0.467_913_934_572_691_0),
            (0.238_619_186_083_196_9, 0.467_913_934_572_691_0),
            (0.661_209_386_466_264_5, 0.360_761_573_048_138_6),
            (0.932_469_514_203_152_1, 0.171_324_492_379_170_4),
        ],
        _ => &[
            (-0.949_107_912_342_758_5, 0.129_484_966_168_869_7),
            (-0.741_531_185_599_394_5, 0.279_705_391_489_276_7),
            (-0.405_845_151_377_397_2, 0.381_830_050_505_118_9),
            (0.0, 0.417_959_183_673_469_4),
            (0.405_845_151_377_397_2, 0.381_830_050_505_118_9),
            (0.741_531_185_599_394_5, 0.279_705_391_489_276_7),
            (0.949_107_912_342_758_5, 0.129_484_966_168_869_7),
        ],
    }
}

/// 7-point order-5 Dunavant triangle rule in barycentric coordinates `(l1, l2, l3, w)`
/// with weights summing to `1.0` (multiply by `tri_area`).
pub fn dunavant_tri_7() -> &'static [(f64, f64, f64, f64)] {
    const A1: f64 = 0.059_715_871_789_770;
    const B1: f64 = 0.470_142_064_105_115;
    const W1: f64 = 0.132_394_152_788_506;

    const A2: f64 = 0.797_426_985_353_087;
    const B2: f64 = 0.101_286_507_323_456;
    const W2: f64 = 0.125_939_180_544_827;

    const C0: f64 = 1.0 / 3.0;
    const W0: f64 = 0.225_000_000_000_000;

    &[
        (C0, C0, C0, W0),
        (A1, B1, B1, W1),
        (B1, A1, B1, W1),
        (B1, B1, A1, W1),
        (A2, B2, B2, W2),
        (B2, A2, B2, W2),
        (B2, B2, A2, W2),
    ]
}

/// 13-point order-7 Dunavant triangle rule in barycentric coordinates `(l1, l2, l3, w)`
/// with weights summing to `1.0`.
pub fn dunavant_tri_13() -> &'static [(f64, f64, f64, f64)] {
    const C0: f64 = 1.0 / 3.0;
    const W0: f64 = -0.149_570_044_467_670;

    const A1: f64 = 0.479_308_067_841_923;
    const B1: f64 = 0.260_345_966_079_038;
    const W1: f64 = 0.175_615_257_433_204;

    const A2: f64 = 0.869_739_794_195_568;
    const B2: f64 = 0.065_130_102_902_216;
    const W2: f64 = 0.053_347_235_608_839;

    const P1: f64 = 0.638_444_188_569_809;
    const P2: f64 = 0.312_865_496_004_875;
    const P3: f64 = 0.048_690_315_425_316;
    const W3: f64 = 0.077_113_760_890_257;

    &[
        (C0, C0, C0, W0),
        (A1, B1, B1, W1),
        (B1, A1, B1, W1),
        (B1, B1, A1, W1),
        (A2, B2, B2, W2),
        (B2, A2, B2, W2),
        (B2, B2, A2, W2),
        (P1, P2, P3, W3),
        (P1, P3, P2, W3),
        (P2, P1, P3, W3),
        (P2, P3, P1, W3),
        (P3, P1, P2, W3),
        (P3, P2, P1, W3),
    ]
}

/// Perimeter parameter `t in [0, 4)` of a point lying on the boundary of axis-aligned quad
/// `[x0, x1, y0, y1]` (0..1 bottom, 1..2 right, 2..3 top, 3..4 left).
fn quad_perimeter_param(p: [f64; 2], bounds: [f64; 4]) -> f64 {
    let [x0, x1, y0, y1] = bounds;
    let dx = x1 - x0;
    let dy = y1 - y0;
    let d_bot = (p[1] - y0).abs() / dy;
    let d_right = (p[0] - x1).abs() / dx;
    let d_top = (p[1] - y1).abs() / dy;
    let d_left = (p[0] - x0).abs() / dx;

    let min_d = d_bot.min(d_right).min(d_top).min(d_left);
    if (d_bot - min_d).abs() < 1e-12 {
        ((p[0] - x0) / dx).clamp(0.0, 1.0)
    } else if (d_right - min_d).abs() < 1e-12 {
        1.0 + ((p[1] - y0) / dy).clamp(0.0, 1.0)
    } else if (d_top - min_d).abs() < 1e-12 {
        2.0 + ((x1 - p[0]) / dx).clamp(0.0, 1.0)
    } else {
        3.0 + ((y1 - p[1]) / dy).clamp(0.0, 1.0)
    }
}

/// Collects CCW quad corners strictly between perimeter parameters `t_from` and `t_to` (mod 4).
fn collect_ccw_corners(bounds: [f64; 4], t_from: f64, t_to: f64) -> Vec<[f64; 2]> {
    let [x0, x1, y0, y1] = bounds;
    let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];
    let eps = 1e-9;
    let mut out = Vec::with_capacity(4);
    let span = (t_to - t_from).rem_euclid(4.0);
    if span <= eps {
        return out;
    }
    // Check corners at parameter k in {0, 1, 2, 3} sorted by CCW distance from t_from.
    let mut hits: Vec<(f64, [f64; 2])> = Vec::with_capacity(4);
    for (k, &c) in corners.iter().enumerate() {
        let d = (k as f64 - t_from).rem_euclid(4.0);
        if d > eps && d < span - eps {
            hits.push((d, c));
        }
    }
    hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, c) in hits {
        out.push(c);
    }
    out
}

/// Removes consecutive duplicate vertices from a closed polygon.
fn clean_polygon(pts: &[[f64; 2]], tol: f64) -> Vec<[f64; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::with_capacity(pts.len());
    for &p in pts {
        if let Some(&last) = out.last() {
            if ((p[0] - last[0]).powi(2) + (p[1] - last[1]).powi(2)).sqrt() <= tol {
                continue;
            }
        }
        out.push(p);
    }
    while out.len() >= 2 {
        let first = out[0];
        let last = *out.last().unwrap();
        if ((first[0] - last[0]).powi(2) + (first[1] - last[1]).powi(2)).sqrt() <= tol {
            out.pop();
        } else {
            break;
        }
    }
    out
}

/// Point-in-triangle test (strict interior) for ear clipping.
fn point_in_tri(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let d1 = (p[0] - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (p[1] - b[1]);
    let d2 = (p[0] - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (p[1] - c[1]);
    let d3 = (p[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (p[1] - a[1]);
    let has_neg = (d1 < -1e-14) || (d2 < -1e-14) || (d3 < -1e-14);
    let has_pos = (d1 > 1e-14) || (d2 > 1e-14) || (d3 > 1e-14);
    !(has_neg && has_pos)
}

/// Ear-clipping triangulation of a simple CCW polygon (works for both convex and concave kinks).
pub fn triangulate_simple_polygon(poly: &[[f64; 2]], side: i8, min_area: f64) -> Vec<SubTri2D> {
    let mut v: Vec<[f64; 2]> = poly.to_vec();
    if v.len() < 3 {
        return Vec::new();
    }
    // Ensure CCW orientation
    let mut area2 = 0.0;
    for i in 0..v.len() {
        let j = (i + 1) % v.len();
        area2 += v[i][0] * v[j][1] - v[j][0] * v[i][1];
    }
    if area2 < 0.0 {
        v.reverse();
    }

    let mut tris = Vec::with_capacity(v.len().saturating_sub(2));
    let mut guard = 0usize;
    while v.len() > 3 && guard < 64 {
        guard += 1;
        let n = v.len();
        let mut clipped = false;
        for i in 0..n {
            let prev = v[(i + n - 1) % n];
            let curr = v[i];
            let next = v[(i + 1) % n];
            let area = signed_tri_area([prev, curr, next]);
            if area <= 1e-15 {
                continue;
            }
            let mut contains_other = false;
            for (k, &pt) in v.iter().enumerate() {
                if k == (i + n - 1) % n || k == i || k == (i + 1) % n {
                    continue;
                }
                if point_in_tri(pt, prev, curr, next) {
                    contains_other = true;
                    break;
                }
            }
            if !contains_other {
                if area > min_area {
                    tris.push(SubTri2D {
                        verts: [prev, curr, next],
                        side,
                    });
                }
                v.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Fallback fan from vertex 0 for nearly collinear degenerate vertices
            for i in 1..(v.len() - 1) {
                let tri = [v[0], v[i], v[i + 1]];
                if tri_area(tri) > min_area {
                    tris.push(SubTri2D { verts: tri, side });
                }
            }
            return tris;
        }
    }
    if v.len() == 3 {
        let tri = [v[0], v[1], v[2]];
        if tri_area(tri) > min_area {
            tris.push(SubTri2D { verts: tri, side });
        }
    }
    tris
}

/// Ray-box exit point from `origin` (inside or on box `bounds`) along unit direction `dir`.
fn ray_box_exit(origin: [f64; 2], dir: [f64; 2], bounds: [f64; 4]) -> [f64; 2] {
    let [x0, x1, y0, y1] = bounds;
    let mut t_min = f64::INFINITY;
    if dir[0] > 1e-15 {
        t_min = t_min.min((x1 - origin[0]) / dir[0]);
    } else if dir[0] < -1e-15 {
        t_min = t_min.min((x0 - origin[0]) / dir[0]);
    }
    if dir[1] > 1e-15 {
        t_min = t_min.min((y1 - origin[1]) / dir[1]);
    } else if dir[1] < -1e-15 {
        t_min = t_min.min((y0 - origin[1]) / dir[1]);
    }
    let t = t_min.max(0.0);
    [
        (origin[0] + t * dir[0]).clamp(x0, x1),
        (origin[1] + t * dir[1]).clamp(y0, y1),
    ]
}

/// Subdivides a 2D Quad4 element into conforming sub-triangles respecting the crack geometry:
/// - `Split`: splits along the clipped crack polyline chain into `side = +1` and `side = -1` polygons
/// - `Tip(tip_idx)`: fans triangles directly around the crack tip `T` (vertex 0 = `T`) split along
///   the crack face and extension ray so Duffy quadrature cancels `1/r` and split visualization is exact.
/// - `Standard` / `Blending`: two triangles covering the quad.
pub fn subdivide_element_2d(
    mesh: &Mesh2D,
    elem: usize,
    crack: &Crack2D,
    cat: ElementCategory,
) -> QuadSubdivision2D {
    let bounds = mesh.elem_bounds(elem);
    let corners = mesh.elem_corners(elem);
    let elem_area = mesh.hx() * mesh.hy();
    let tol = 1e-10 * mesh.h_char();
    let min_area = 1e-13 * elem_area;

    match cat {
        ElementCategory::Standard | ElementCategory::Blending => {
            let cx = 0.5 * (bounds[0] + bounds[1]);
            let cy = 0.5 * (bounds[2] + bounds[3]);
            let (phi_c, _) = crack.signed_distance([cx, cy]);
            let side = if phi_c >= 0.0 { 1 } else { -1 };
            QuadSubdivision2D {
                tris: vec![
                    SubTri2D {
                        verts: [corners[0], corners[1], corners[2]],
                        side,
                    },
                    SubTri2D {
                        verts: [corners[0], corners[2], corners[3]],
                        side,
                    },
                ],
                is_tip: false,
                tip_pos: None,
            }
        }
        ElementCategory::Split => {
            let chain = clip_crack_to_box(crack, bounds);
            if chain.len() < 2 {
                return subdivide_element_2d(mesh, elem, crack, ElementCategory::Standard);
            }
            let p_enter = chain[0];
            let p_exit = *chain.last().unwrap();
            let t_enter = quad_perimeter_param(p_enter, bounds);
            let t_exit = quad_perimeter_param(p_exit, bounds);

            // Polygon on left of chain (+1 side): chain forward, then quad corners CCW from t_exit -> t_enter
            let mut poly_pos = chain.clone();
            poly_pos.extend(collect_ccw_corners(bounds, t_exit, t_enter));
            let poly_pos = clean_polygon(&poly_pos, tol);

            // Polygon on right of chain (-1 side): chain reversed, then quad corners CCW from t_enter -> t_exit
            let mut poly_neg: Vec<[f64; 2]> = chain.iter().copied().rev().collect();
            poly_neg.extend(collect_ccw_corners(bounds, t_enter, t_exit));
            let poly_neg = clean_polygon(&poly_neg, tol);

            let mut tris = triangulate_simple_polygon(&poly_pos, 1, min_area);
            tris.extend(triangulate_simple_polygon(&poly_neg, -1, min_area));
            QuadSubdivision2D {
                tris,
                is_tip: false,
                tip_pos: None,
            }
        }
        ElementCategory::Tip(tip_idx) => {
            let tips = crack.tips();
            let tip = tips[tip_idx];
            let chain = clip_crack_to_box(crack, bounds);
            // Order chain so that it runs from entry boundary point to `tip.pos`.
            let ordered_chain: Vec<[f64; 2]> = if chain.len() >= 2 {
                let d_first = ((chain[0][0] - tip.pos[0]).powi(2)
                    + (chain[0][1] - tip.pos[1]).powi(2))
                .sqrt();
                let d_last = ((chain.last().unwrap()[0] - tip.pos[0]).powi(2)
                    + (chain.last().unwrap()[1] - tip.pos[1]).powi(2))
                .sqrt();
                if d_first < d_last {
                    chain.into_iter().rev().collect()
                } else {
                    chain
                }
            } else {
                // Fallback: trace backwards along -tip.tangent to boundary
                let p_back = ray_box_exit(tip.pos, [-tip.tangent[0], -tip.tangent[1]], bounds);
                vec![p_back, tip.pos]
            };

            let p_enter = ordered_chain[0];
            let p_ext = ray_box_exit(tip.pos, tip.tangent, bounds);
            let t_enter = quad_perimeter_param(p_enter, bounds);
            let t_ext = quad_perimeter_param(p_ext, bounds);

            // For a start tip, `tip.normal` is opposite to the crack polyline's left normal.
            // Determine consistent global `phi` side of the two half-polygons!
            let side_left_of_chain: i8 = if tip.is_start { -1 } else { 1 };
            let side_right_of_chain: i8 = -side_left_of_chain;

            // Boundary segments on the left of `p_enter -> tip -> p_ext` (CCW from t_ext to t_enter)
            let mut bnd_left = vec![p_ext];
            bnd_left.extend(collect_ccw_corners(bounds, t_ext, t_enter));
            bnd_left.push(p_enter);
            let bnd_left = clean_polygon(&bnd_left, tol);

            // Boundary segments on the right of `p_enter -> tip -> p_ext` (CCW from t_enter to t_ext)
            let mut bnd_right = vec![p_enter];
            bnd_right.extend(collect_ccw_corners(bounds, t_enter, t_ext));
            bnd_right.push(p_ext);
            let bnd_right = clean_polygon(&bnd_right, tol);

            let mut tris = Vec::new();
            // Fan directly around `tip.pos` (vertex 0 = tip.pos!) when there are no interior kinks
            // inside the tip element; if there is an interior kink, triangulate polygons first.
            if ordered_chain.len() <= 2 {
                for w in bnd_left.windows(2) {
                    let tri = [tip.pos, w[0], w[1]];
                    if tri_area(tri) > min_area {
                        // Ensure positive area winding while keeping vertex 0 = tip.pos
                        let verts = if signed_tri_area(tri) >= 0.0 {
                            tri
                        } else {
                            [tip.pos, w[1], w[0]]
                        };
                        tris.push(SubTri2D {
                            verts,
                            side: side_left_of_chain,
                        });
                    }
                }
                for w in bnd_right.windows(2) {
                    let tri = [tip.pos, w[0], w[1]];
                    if tri_area(tri) > min_area {
                        let verts = if signed_tri_area(tri) >= 0.0 {
                            tri
                        } else {
                            [tip.pos, w[1], w[0]]
                        };
                        tris.push(SubTri2D {
                            verts,
                            side: side_right_of_chain,
                        });
                    }
                }
            } else {
                // Interior kink inside tip element: polygon split + triangulation
                let mut poly_l = ordered_chain.clone();
                poly_l.extend(bnd_left);
                let poly_l = clean_polygon(&poly_l, tol);
                let mut poly_r: Vec<[f64; 2]> = bnd_right;
                poly_r.extend(ordered_chain.into_iter().rev());
                let poly_r = clean_polygon(&poly_r, tol);
                tris.extend(triangulate_simple_polygon(&poly_l, side_left_of_chain, min_area));
                tris.extend(triangulate_simple_polygon(&poly_r, side_right_of_chain, min_area));
            }

            QuadSubdivision2D {
                tris,
                is_tip: true,
                tip_pos: Some(tip.pos),
            }
        }
    }
}

/// Appends Duffy collapsed-quad singular quadrature points for triangle `(T, A, B)` where
/// vertex `0 = T` is the singular crack tip. The Duffy Jacobian `2 * Area * u` algebraically
/// cancels the `1/r` singularity in `grad F_alpha . grad F_beta`.
pub fn append_duffy_triangle_points(
    tri: SubTri2D,
    order_1d: usize,
    out: &mut Vec<GaussPoint2D>,
) {
    let area = tri_area(tri.verts);
    if area <= 1e-18 {
        return;
    }
    let [t, a, b] = tri.verts;
    let gl = gauss_legendre_1d(order_1d);
    for &(xi, wx) in gl {
        let u = 0.5 * (xi + 1.0); // radial coordinate in (0, 1)
        let wu = 0.5 * wx;
        for &(eta, wy) in gl {
            let v = 0.5 * (eta + 1.0); // angular coordinate along AB in (0, 1)
            let wv = 0.5 * wy;
            let px = t[0] + u * ((1.0 - v) * (a[0] - t[0]) + v * (b[0] - t[0]));
            let py = t[1] + u * ((1.0 - v) * (a[1] - t[1]) + v * (b[1] - t[1]));
            let w = 2.0 * area * u * wu * wv;
            out.push(GaussPoint2D {
                x: px,
                y: py,
                weight: w,
                side: tri.side,
            });
        }
    }
}

/// Generates physical quadrature points for a 2D Quad4 element according to its XFEM category.
pub fn element_quadrature_2d(
    mesh: &Mesh2D,
    elem: usize,
    crack: &Crack2D,
    cat: ElementCategory,
    has_tip_nodes: bool,
) -> Vec<GaussPoint2D> {
    let [x0, x1, y0, y1] = mesh.elem_bounds(elem);
    let hx = x1 - x0;
    let hy = y1 - y0;

    match cat {
        ElementCategory::Standard => {
            let gl = gauss_legendre_1d(2);
            let mut pts = Vec::with_capacity(4);
            let jac = 0.25 * hx * hy;
            for &(eta, wy) in gl {
                let y = 0.5 * ((1.0 - eta) * y0 + (1.0 + eta) * y1);
                for &(xi, wx) in gl {
                    let x = 0.5 * ((1.0 - xi) * x0 + (1.0 + xi) * x1);
                    pts.push(GaussPoint2D {
                        x,
                        y,
                        weight: wx * wy * jac,
                        side: 0,
                    });
                }
            }
            pts
        }
        ElementCategory::Blending => {
            let gl = gauss_legendre_1d(5);
            let mut pts = Vec::with_capacity(25);
            let jac = 0.25 * hx * hy;
            for &(eta, wy) in gl {
                let y = 0.5 * ((1.0 - eta) * y0 + (1.0 + eta) * y1);
                for &(xi, wx) in gl {
                    let x = 0.5 * ((1.0 - xi) * x0 + (1.0 + xi) * x1);
                    pts.push(GaussPoint2D {
                        x,
                        y,
                        weight: wx * wy * jac,
                        side: 0,
                    });
                }
            }
            pts
        }
        ElementCategory::Split => {
            let sub = subdivide_element_2d(mesh, elem, crack, cat);
            let rule = if has_tip_nodes {
                dunavant_tri_13()
            } else {
                dunavant_tri_7()
            };
            let mut pts = Vec::with_capacity(sub.tris.len() * rule.len());
            for tri in sub.tris {
                let area = tri_area(tri.verts);
                if area <= 1e-18 {
                    continue;
                }
                let [a, b, c] = tri.verts;
                for &(l1, l2, l3, w) in rule {
                    pts.push(GaussPoint2D {
                        x: l1 * a[0] + l2 * b[0] + l3 * c[0],
                        y: l1 * a[1] + l2 * b[1] + l3 * c[1],
                        weight: w * area,
                        side: tri.side,
                    });
                }
            }
            pts
        }
        ElementCategory::Tip(_) => {
            let sub = subdivide_element_2d(mesh, elem, crack, cat);
            let tip_pos = sub.tip_pos.unwrap();
            let mut pts = Vec::with_capacity(sub.tris.len() * 36);
            for tri in sub.tris {
                let d0 = ((tri.verts[0][0] - tip_pos[0]).powi(2)
                    + (tri.verts[0][1] - tip_pos[1]).powi(2))
                .sqrt();
                if d0 < 1e-10 * mesh.h_char() {
                    append_duffy_triangle_points(tri, 6, &mut pts);
                } else {
                    let area = tri_area(tri.verts);
                    let [a, b, c] = tri.verts;
                    for &(l1, l2, l3, w) in dunavant_tri_13() {
                        pts.push(GaussPoint2D {
                            x: l1 * a[0] + l2 * b[0] + l3 * c[0],
                            y: l1 * a[1] + l2 * b[1] + l3 * c[1],
                            weight: w * area,
                            side: tri.side,
                        });
                    }
                }
            }
            pts
        }
    }
}

// ================================================================================================
// 3D Sub-Tetrahedralization & Quadrature for Cut Hex8 Elements
// ================================================================================================

/// 4-point order-2 Hammer/Keast tetrahedron Gauss rule in barycentric coordinates `(l0, l1, l2, l3, w)`
/// with weights summing to `1.0` (multiply by tetrahedron volume).
pub fn tet_gauss_4() -> &'static [(f64, f64, f64, f64, f64)] {
    const A: f64 = 0.585_410_196_624_968_5;
    const B: f64 = 0.138_196_601_125_010_5;
    const W: f64 = 0.25;
    &[
        (A, B, B, B, W),
        (B, A, B, B, W),
        (B, B, A, B, W),
        (B, B, B, A, W),
    ]
}

/// 11-point order-4 Keast (1986) tetrahedron Gauss rule in barycentric coordinates
/// `(l0, l1, l2, l3, w)` with weights summing to `1.0`. Integrates all degree <= 4
/// polynomials (including trilinear Hex8 `B^T D B`) exactly to machine precision!
pub fn tet_gauss_11() -> &'static [(f64, f64, f64, f64, f64)] {
    const W0: f64 = -0.078_933_333_333_333_33; // -74/5625 * 6
    const W1: f64 = 0.045_733_333_333_333_33; // 343/45000 * 6
    const W2: f64 = 0.149_333_333_333_333_32; // 56/2250 * 6
    const A1: f64 = 11.0 / 14.0;
    const B1: f64 = 1.0 / 14.0;
    const U: f64 = 0.399_403_576_166_799_22; // (1 + sqrt(5/14)) / 4
    const V: f64 = 0.100_596_423_833_200_80; // (1 - sqrt(5/14)) / 4
    &[
        (0.25, 0.25, 0.25, 0.25, W0),
        (A1, B1, B1, B1, W1),
        (B1, A1, B1, B1, W1),
        (B1, B1, A1, B1, W1),
        (B1, B1, B1, A1, W1),
        (U, U, V, V, W2),
        (U, V, U, V, W2),
        (U, V, V, U, W2),
        (V, U, U, V, W2),
        (V, U, V, U, W2),
        (V, V, U, U, W2),
    ]
}

/// Unsigned volume of a 3D tetrahedron `(a, b, c, d)`.
#[inline]
pub fn tet_volume(v: [[f64; 3]; 4]) -> f64 {
    let [a, b, c, d] = v;
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let ad = [d[0] - a[0], d[1] - a[1], d[2] - a[2]];
    let cx = ac[1] * ad[2] - ac[2] * ad[1];
    let cy = ac[2] * ad[0] - ac[0] * ad[2];
    let cz = ac[0] * ad[1] - ac[1] * ad[0];
    ((ab[0] * cx + ab[1] * cy + ab[2] * cz) / 6.0).abs()
}

/// A 3D sub-tetrahedron tagged with its crack side (`+1` or `-1`).
#[derive(Debug, Clone, Copy)]
pub struct SubTet3D {
    pub verts: [[f64; 3]; 4],
    pub side: i8,
}

#[inline]
fn interp_edge_3d(p0: [f64; 3], p1: [f64; 3], f0: f64, f1: f64) -> [f64; 3] {
    let denom = f0 - f1;
    let t = if denom.abs() > 1e-18 {
        (f0 / denom).clamp(0.0, 1.0)
    } else {
        0.5
    };
    [
        p0[0] + t * (p1[0] - p0[0]),
        p0[1] + t * (p1[1] - p0[1]),
        p0[2] + t * (p1[2] - p0[2]),
    ]
}

/// Splits a triangular prism with bottom triangle `(a0, a1, a2)` and top triangle `(b0, b1, b2)`
/// into 3 non-overlapping tetrahedra whose volumes sum exactly to the prism volume.
fn split_prism_to_tets(
    a0: [f64; 3],
    a1: [f64; 3],
    a2: [f64; 3],
    b0: [f64; 3],
    b1: [f64; 3],
    b2: [f64; 3],
    side: i8,
    out: &mut Vec<SubTet3D>,
) {
    let candidates = [
        [a0, a1, a2, b2],
        [a0, a1, b2, b1],
        [a0, b1, b2, b0],
    ];
    for verts in candidates {
        if tet_volume(verts) > 1e-18 {
            out.push(SubTet3D { verts, side });
        }
    }
}

/// Clips a single tetrahedron against the planar level set `phi = 0`, returning strictly
/// positive (`side = +1`) and negative (`side = -1`) sub-tetrahedra whose volumes sum exactly
/// to the original tetrahedron volume.
pub fn clip_tet_by_plane(verts: [[f64; 3]; 4], phi: [f64; 4], out: &mut Vec<SubTet3D>) {
    let mut pos = Vec::with_capacity(4);
    let mut neg = Vec::with_capacity(4);
    for i in 0..4 {
        if phi[i] >= 0.0 {
            pos.push(i);
        } else {
            neg.push(i);
        }
    }
    if neg.is_empty() {
        if tet_volume(verts) > 1e-18 {
            out.push(SubTet3D { verts, side: 1 });
        }
        return;
    }
    if pos.is_empty() {
        if tet_volume(verts) > 1e-18 {
            out.push(SubTet3D { verts, side: -1 });
        }
        return;
    }

    if pos.len() == 1 {
        let p = pos[0];
        let [n0, n1, n2] = [neg[0], neg[1], neg[2]];
        let e0 = interp_edge_3d(verts[p], verts[n0], phi[p], phi[n0]);
        let e1 = interp_edge_3d(verts[p], verts[n1], phi[p], phi[n1]);
        let e2 = interp_edge_3d(verts[p], verts[n2], phi[p], phi[n2]);
        let t_pos = [verts[p], e0, e1, e2];
        if tet_volume(t_pos) > 1e-18 {
            out.push(SubTet3D {
                verts: t_pos,
                side: 1,
            });
        }
        split_prism_to_tets(e0, e1, e2, verts[n0], verts[n1], verts[n2], -1, out);
    } else if neg.len() == 1 {
        let n = neg[0];
        let [p0, p1, p2] = [pos[0], pos[1], pos[2]];
        let e0 = interp_edge_3d(verts[n], verts[p0], phi[n], phi[p0]);
        let e1 = interp_edge_3d(verts[n], verts[p1], phi[n], phi[p1]);
        let e2 = interp_edge_3d(verts[n], verts[p2], phi[n], phi[p2]);
        let t_neg = [verts[n], e0, e1, e2];
        if tet_volume(t_neg) > 1e-18 {
            out.push(SubTet3D {
                verts: t_neg,
                side: -1,
            });
        }
        split_prism_to_tets(e0, e1, e2, verts[p0], verts[p1], verts[p2], 1, out);
    } else {
        // 2 positive, 2 negative -> two triangular prisms (3 tets each)
        let [p0, p1] = [pos[0], pos[1]];
        let [n0, n1] = [neg[0], neg[1]];
        let q00 = interp_edge_3d(verts[p0], verts[n0], phi[p0], phi[n0]);
        let q01 = interp_edge_3d(verts[p0], verts[n1], phi[p0], phi[n1]);
        let q10 = interp_edge_3d(verts[p1], verts[n0], phi[p1], phi[n0]);
        let q11 = interp_edge_3d(verts[p1], verts[n1], phi[p1], phi[n1]);

        // Positive side: prism with bottom (p0, q00, q01) and top (p1, q10, q11)
        split_prism_to_tets(verts[p0], q00, q01, verts[p1], q10, q11, 1, out);
        // Negative side: prism with bottom (n0, q00, q10) and top (n1, q01, q11)
        split_prism_to_tets(verts[n0], q00, q10, verts[n1], q01, q11, -1, out);
    }
}

/// Decomposes a 3D Hex8 (`[x0, x1, y0, y1, z0, z1]`) into 6 Kuhn tetrahedra and clips each
/// against the planar crack `plane`, returning all positive and negative sub-tetrahedra.
pub fn subdivide_cut_hex8(bounds: [f64; 6], plane: &CrackPlane3D) -> Vec<SubTet3D> {
    let [x0, x1, y0, y1, z0, z1] = bounds;
    let c = [
        [x0, y0, z0], // 0
        [x1, y0, z0], // 1
        [x1, y1, z0], // 2
        [x0, y1, z0], // 3
        [x0, y0, z1], // 4
        [x1, y0, z1], // 5
        [x1, y1, z1], // 6
        [x0, y1, z1], // 7
    ];
    let phi: [f64; 8] = std::array::from_fn(|i| plane.signed_distance(c[i]).0);
    // 6 Kuhn tetrahedra sharing diagonal 0 -> 6 (volumes sum exactly to Hex8 volume)
    const KUHN_TETS: [[usize; 4]; 6] = [
        [0, 1, 2, 6],
        [0, 1, 6, 5],
        [0, 5, 6, 4],
        [0, 4, 6, 7],
        [0, 7, 6, 3],
        [0, 3, 6, 2],
    ];
    let mut sub_tets = Vec::with_capacity(24);
    for kt in KUHN_TETS {
        let tv = [c[kt[0]], c[kt[1]], c[kt[2]], c[kt[3]]];
        let tp = [phi[kt[0]], phi[kt[1]], phi[kt[2]], phi[kt[3]]];
        clip_tet_by_plane(tv, tp, &mut sub_tets);
    }
    sub_tets
}

/// Generates 3D quadrature points for a Hex8 element cut by a planar crack using sub-tetrahedra
/// with the exact degree-4 Keast 11-point tetrahedron rule (exact for trilinear Hex8 `B^T D B`).
pub fn cut_hex8_quadrature(bounds: [f64; 6], plane: &CrackPlane3D) -> Vec<GaussPoint3D> {
    let tets = subdivide_cut_hex8(bounds, plane);
    let rule = tet_gauss_11();
    let mut pts = Vec::with_capacity(tets.len() * rule.len());
    for st in tets {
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
    pts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level_set::classify_mesh_2d;

    #[test]
    fn quadrature_conserves_area_for_split_kinked_and_tip_elements() {
        let mesh = Mesh2D::try_new(0.0, 1.0, 0.0, 1.0, 5, 5).unwrap();
        let mut crack = Crack2D::edge_crack([0.0, 0.47], [0.46, 0.47]).unwrap();
        crack.extend_end_tip([0.73, 0.31]).unwrap();
        let map = classify_mesh_2d(&mesh, &crack, 0.0, 1e-4);
        let target_area = mesh.hx() * mesh.hy();

        for e in 0..mesh.num_elems() {
            let cat = map.elem_category[e];
            let has_tip = mesh
                .elem_nodes(e)
                .iter()
                .any(|&n| matches!(map.node_enrichment[n], crate::level_set::NodeEnrichment::Tip(_)));
            let pts = element_quadrature_2d(&mesh, e, &crack, cat, has_tip);
            let sum_w: f64 = pts.iter().map(|p| p.weight).sum();
            assert!(
                (sum_w - target_area).abs() < 1e-12,
                "Element {e} ({cat:?}) area mismatch: got {sum_w}, expected {target_area}"
            );
        }
    }

    #[test]
    fn duffy_quadrature_integrates_one_over_r_singularity_accurately() {
        // Integrate f(r) = 1/r over unit square [0, 1]^2 split into two triangles around corner (0,0).
        // Exact integral of 1/sqrt(x^2 + y^2) over [0,1]^2 is 2 * asinh(1) = 1.762747174039086.
        let mut pts = Vec::new();
        append_duffy_triangle_points(
            SubTri2D {
                verts: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                side: 1,
            },
            7,
            &mut pts,
        );
        append_duffy_triangle_points(
            SubTri2D {
                verts: [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                side: 1,
            },
            7,
            &mut pts,
        );
        let numerical: f64 = pts
            .iter()
            .map(|p| p.weight / (p.x * p.x + p.y * p.y).sqrt())
            .sum();
        let exact = 2.0 * 1.0_f64.asinh();
        assert!(
            (numerical - exact).abs() < 1e-9,
            "Duffy 1/r error too large: num={numerical}, exact={exact}"
        );
    }

    #[test]
    fn cut_hex8_sub_tetrahedra_conserve_exact_volume() {
        let bounds = [0.1, 0.4, 0.2, 0.7, 0.0, 0.5];
        let v_exact = (0.4 - 0.1) * (0.7 - 0.2) * 0.5;
        // Oblique plane slicing right through the Hex8
        let plane = CrackPlane3D::try_new([0.25, 0.43, 0.25], [1.0, 0.2, 0.0], [-0.2, 1.0, 0.3])
            .unwrap();
        let pts = cut_hex8_quadrature(bounds, &plane);
        let v_num: f64 = pts.iter().map(|p| p.weight).sum();
        assert!(
            (v_num - v_exact).abs() < 1e-13,
            "Cut Hex8 volume mismatch: num={v_num}, exact={v_exact}"
        );
        assert!(pts.iter().any(|p| p.side > 0) && pts.iter().any(|p| p.side < 0));
    }
}
