//! 2D piecewise-linear crack and 3D planar crack signed-distance level sets (`phi`, `psi`),
//! local tip polar coordinates `(r, theta)`, structured Quad4/Hex8 background meshes,
//! and Moës-Dolbow-Belytschko (1999) node/element enrichment classification.

use serde::{Deserialize, Serialize};

use crate::xfem_error;
use kernel::telemetry::{ErrorCode, KernelResult};

/// Structured regular 2D Quad4 background mesh on `[x_min, x_max] x [y_min, y_max]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mesh2D {
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    pub nx: usize,
    pub ny: usize,
}

impl Mesh2D {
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
        Ok(Self {
            x_min,
            x_max,
            y_min,
            y_max,
            nx,
            ny,
        })
    }

    pub fn width(&self) -> f64 {
        self.x_max - self.x_min
    }

    pub fn height(&self) -> f64 {
        self.y_max - self.y_min
    }

    pub fn hx(&self) -> f64 {
        self.width() / (self.nx as f64)
    }

    pub fn hy(&self) -> f64 {
        self.height() / (self.ny as f64)
    }

    pub fn h_char(&self) -> f64 {
        (self.hx() * self.hy()).sqrt()
    }

    pub fn num_nodes_x(&self) -> usize {
        self.nx + 1
    }

    pub fn num_nodes_y(&self) -> usize {
        self.ny + 1
    }

    pub fn num_nodes(&self) -> usize {
        (self.nx + 1) * (self.ny + 1)
    }

    pub fn num_elems(&self) -> usize {
        self.nx * self.ny
    }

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
        let ix = node % (self.nx + 1);
        let iy = node / (self.nx + 1);
        [
            self.x_min + (ix as f64) * self.hx(),
            self.y_min + (iy as f64) * self.hy(),
        ]
    }

    /// Counter-clockwise Quad4 node indices `[bl, br, tr, tl]`.
    #[inline]
    pub fn elem_nodes(&self, elem: usize) -> [usize; 4] {
        let (ex, ey) = self.elem_ij(elem);
        [
            self.node_id(ex, ey),
            self.node_id(ex + 1, ey),
            self.node_id(ex + 1, ey + 1),
            self.node_id(ex, ey + 1),
        ]
    }

    /// Element bounding box `[x0, x1, y0, y1]`.
    #[inline]
    pub fn elem_bounds(&self, elem: usize) -> [f64; 4] {
        let (ex, ey) = self.elem_ij(elem);
        let x0 = self.x_min + (ex as f64) * self.hx();
        let x1 = self.x_min + ((ex + 1) as f64) * self.hx();
        let y0 = self.y_min + (ey as f64) * self.hy();
        let y1 = self.y_min + ((ey + 1) as f64) * self.hy();
        [x0, x1, y0, y1]
    }

    /// Counter-clockwise Quad4 corner coordinates `[bl, br, tr, tl]`.
    #[inline]
    pub fn elem_corners(&self, elem: usize) -> [[f64; 2]; 4] {
        let [x0, x1, y0, y1] = self.elem_bounds(elem);
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
    }

    /// Finds the element containing physical point `p`, if inside `[x_min, x_max] x [y_min, y_max]`.
    pub fn locate_elem(&self, p: [f64; 2]) -> Option<usize> {
        let eps = 1e-12 * self.h_char();
        if p[0] < self.x_min - eps
            || p[0] > self.x_max + eps
            || p[1] < self.y_min - eps
            || p[1] > self.y_max + eps
        {
            return None;
        }
        let ex = (((p[0] - self.x_min) / self.hx()).floor() as isize)
            .clamp(0, (self.nx as isize) - 1) as usize;
        let ey = (((p[1] - self.y_min) / self.hy()).floor() as isize)
            .clamp(0, (self.ny as isize) - 1) as usize;
        Some(self.elem_id(ex, ey))
    }

    /// Maps physical point `p` inside `elem` to reference coordinates `(xi, eta) in [-1, 1]^2`.
    #[inline]
    pub fn physical_to_ref(&self, elem: usize, p: [f64; 2]) -> [f64; 2] {
        let [x0, x1, y0, y1] = self.elem_bounds(elem);
        let xi = 2.0 * (p[0] - x0) / (x1 - x0) - 1.0;
        let eta = 2.0 * (p[1] - y0) / (y1 - y0) - 1.0;
        [xi, eta]
    }
}

/// Local coordinate frame at a 2D crack tip.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrackTip2D {
    pub pos: [f64; 2],
    /// Unit vector pointing outward in the crack propagation direction.
    pub tangent: [f64; 2],
    /// Unit normal rotated +90 deg CCW from `tangent`.
    pub normal: [f64; 2],
    /// Tip orientation angle `atan2(tangent[1], tangent[0])` in radians.
    pub angle_rad: f64,
    /// True if this tip is at the start (`points[0]`) of the polyline, false if at `points.last()`.
    pub is_start: bool,
}

impl CrackTip2D {
    /// Evaluates tip-local polar coordinates `(r, theta, x_loc, y_loc)` for point `p`.
    #[inline]
    pub fn local_polar(&self, p: [f64; 2]) -> (f64, f64, f64, f64) {
        let dx = p[0] - self.pos[0];
        let dy = p[1] - self.pos[1];
        let x_loc = dx * self.tangent[0] + dy * self.tangent[1];
        let y_loc = dx * self.normal[0] + dy * self.normal[1];
        let r = (x_loc * x_loc + y_loc * y_loc).sqrt();
        // Consistent branch cut on negative x_loc axis: y_loc == 0, x_loc < 0 -> +pi (matching H(0) = +1)
        let theta = if y_loc == 0.0 && x_loc < 0.0 {
            std::f64::consts::PI
        } else {
            y_loc.atan2(x_loc)
        };
        (r, theta, x_loc, y_loc)
    }

    /// Evaluates tip-local polar coordinates with explicit side disambiguation (`side` = +1 or -1)
    /// when a point lies directly on the crack face behind the tip (`y_loc ~ 0, x_loc < 0`).
    #[inline]
    pub fn local_polar_sided(&self, p: [f64; 2], side: i8) -> (f64, f64, f64, f64) {
        let dx = p[0] - self.pos[0];
        let dy = p[1] - self.pos[1];
        let x_loc = dx * self.tangent[0] + dy * self.tangent[1];
        let y_loc = dx * self.normal[0] + dy * self.normal[1];
        let r = (x_loc * x_loc + y_loc * y_loc).sqrt();
        let theta = if x_loc < 0.0 && y_loc.abs() <= 1e-13 * r.max(1.0) {
            if side < 0 {
                -std::f64::consts::PI
            } else {
                std::f64::consts::PI
            }
        } else {
            y_loc.atan2(x_loc)
        };
        (r, theta, x_loc, y_loc)
    }
}

/// 2D piecewise-linear crack defined by ordered polyline vertices `P_0, P_1, ..., P_m`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Crack2D {
    pub points: Vec<[f64; 2]>,
    pub start_is_tip: bool,
    pub end_is_tip: bool,
}

impl Crack2D {
    /// Creates a general piecewise-linear crack polyline.
    pub fn try_new(
        points: Vec<[f64; 2]>,
        start_is_tip: bool,
        end_is_tip: bool,
    ) -> KernelResult<Self> {
        if points.len() < 2 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Crack2D requires at least 2 polyline vertices",
            ));
        }
        for w in points.windows(2) {
            let dx = w[1][0] - w[0][0];
            let dy = w[1][1] - w[0][1];
            let len = (dx * dx + dy * dy).sqrt();
            if !len.is_finite() || len <= 1e-14 {
                return Err(xfem_error(
                    ErrorCode::INVALID_ARGUMENT,
                    "Crack2D segments must have finite positive length",
                ));
            }
        }
        Ok(Self {
            points,
            start_is_tip,
            end_is_tip,
        })
    }

    /// Creates a straight edge crack from boundary mouth `mouth` to interior crack tip `tip`.
    pub fn edge_crack(mouth: [f64; 2], tip: [f64; 2]) -> KernelResult<Self> {
        Self::try_new(vec![mouth, tip], false, true)
    }

    /// Creates a straight interior (center) crack with crack tips at both ends.
    pub fn center_crack(center: [f64; 2], half_length: f64, angle_rad: f64) -> KernelResult<Self> {
        if !half_length.is_finite() || half_length <= 0.0 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "Center crack half_length must be positive",
            ));
        }
        let c = angle_rad.cos();
        let s = angle_rad.sin();
        let p0 = [center[0] - half_length * c, center[1] - half_length * s];
        let p1 = [center[0] + half_length * c, center[1] + half_length * s];
        Self::try_new(vec![p0, p1], true, true)
    }

    /// Appends a new tip vertex to advance the crack during multi-step propagation.
    pub fn extend_end_tip(&mut self, new_tip: [f64; 2]) -> KernelResult<()> {
        let last = *self.points.last().unwrap();
        let dx = new_tip[0] - last[0];
        let dy = new_tip[1] - last[1];
        let len = (dx * dx + dy * dy).sqrt();
        if !len.is_finite() || len <= 1e-14 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "New crack tip must be at a positive distance from the current tip",
            ));
        }
        self.points.push(new_tip);
        self.end_is_tip = true;
        Ok(())
    }

    /// Total arc length of the crack polyline.
    pub fn total_length(&self) -> f64 {
        self.points
            .windows(2)
            .map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt())
            .sum()
    }

    /// Returns active crack tips (start tip if `start_is_tip`, end tip if `end_is_tip`).
    pub fn tips(&self) -> Vec<CrackTip2D> {
        let mut out = Vec::with_capacity(2);
        let m = self.points.len();
        if self.start_is_tip {
            let p0 = self.points[0];
            let p1 = self.points[1];
            let dx = p0[0] - p1[0];
            let dy = p0[1] - p1[1];
            let l = (dx * dx + dy * dy).sqrt();
            let t = [dx / l, dy / l];
            let n = [-t[1], t[0]];
            out.push(CrackTip2D {
                pos: p0,
                tangent: t,
                normal: n,
                angle_rad: t[1].atan2(t[0]),
                is_start: true,
            });
        }
        if self.end_is_tip {
            let pa = self.points[m - 2];
            let pb = self.points[m - 1];
            let dx = pb[0] - pa[0];
            let dy = pb[1] - pa[1];
            let l = (dx * dx + dy * dy).sqrt();
            let t = [dx / l, dy / l];
            let n = [-t[1], t[0]];
            out.push(CrackTip2D {
                pos: pb,
                tangent: t,
                normal: n,
                angle_rad: t[1].atan2(t[0]),
                is_start: false,
            });
        }
        out
    }

    /// Unit tangent and left normal of segment `seg_idx` (`points[seg_idx] -> points[seg_idx + 1]`).
    #[inline]
    pub fn segment_frame(&self, seg_idx: usize) -> ([f64; 2], [f64; 2], f64) {
        let a = self.points[seg_idx];
        let b = self.points[seg_idx + 1];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = (dx * dx + dy * dy).sqrt();
        let t = [dx / len, dy / len];
        let n = [-t[1], t[0]];
        (t, n, len)
    }

    /// Evaluates the signed-distance level-set pair `(phi, psi)` at point `p`:
    /// - `phi(p)` is the signed normal distance to the crack (positive on the left of `P_0 -> P_m`,
    ///   extended tangentially past any active crack tip).
    /// - `psi(p) <= 0` behind the crack tip(s), `psi(p) > 0` ahead of the crack tip(s).
    pub fn signed_distance(&self, p: [f64; 2]) -> (f64, f64) {
        let n_seg = self.points.len() - 1;

        // Fast exact path for single straight segment (straight edge or center crack).
        if n_seg == 1 {
            let a = self.points[0];
            let (t, n, len) = self.segment_frame(0);
            let s = (p[0] - a[0]) * t[0] + (p[1] - a[1]) * t[1];
            let phi = (p[0] - a[0]) * n[0] + (p[1] - a[1]) * n[1];
            let psi = match (self.start_is_tip, self.end_is_tip) {
                (false, true) => s - len,
                (true, false) => -s,
                (true, true) => (s - len).max(-s),
                (false, false) => -(len * 0.5),
            };
            return (phi, psi);
        }

        // General piecewise-linear crack polyline.
        let mut best_seg = 0usize;
        let mut best_u = 0.0_f64;
        let mut best_d2 = f64::INFINITY;
        let mut seg_lengths = Vec::with_capacity(n_seg);
        let mut cum_len = Vec::with_capacity(n_seg + 1);
        cum_len.push(0.0);

        for s_idx in 0..n_seg {
            let a = self.points[s_idx];
            let (t, _n, len) = self.segment_frame(s_idx);
            seg_lengths.push(len);
            cum_len.push(cum_len[s_idx] + len);

            let proj = ((p[0] - a[0]) * t[0] + (p[1] - a[1]) * t[1]) / len;
            let u = proj.clamp(0.0, 1.0);
            let qx = a[0] + u * len * t[0];
            let qy = a[1] + u * len * t[1];
            let d2 = (p[0] - qx).powi(2) + (p[1] - qy).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_seg = s_idx;
                best_u = u;
            }
        }
        let total_len = *cum_len.last().unwrap();

        // Check tangential extension past the end tip or start tip.
        let last_seg = n_seg - 1;
        if best_seg == last_seg && best_u >= 1.0 - 1e-13 {
            let b = self.points[n_seg];
            let (t, n, _) = self.segment_frame(last_seg);
            let s_ahead = (p[0] - b[0]) * t[0] + (p[1] - b[1]) * t[1];
            if s_ahead >= 0.0 {
                let phi = (p[0] - b[0]) * n[0] + (p[1] - b[1]) * n[1];
                let psi = if self.end_is_tip { s_ahead } else { -1.0 };
                return (phi, psi);
            }
        }
        if best_seg == 0 && best_u <= 1e-13 {
            let a = self.points[0];
            let (t, n, _) = self.segment_frame(0);
            let s_back = (p[0] - a[0]) * (-t[0]) + (p[1] - a[1]) * (-t[1]);
            if s_back >= 0.0 {
                let phi = (p[0] - a[0]) * n[0] + (p[1] - a[1]) * n[1];
                let psi = if self.start_is_tip { s_back } else { -total_len };
                return (phi, psi);
            }
        }

        // Closest point is on the polyline interior or an internal kink vertex.
        let d = best_d2.sqrt();
        let sign = if best_u > 1e-12 && best_u < 1.0 - 1e-12 {
            let a = self.points[best_seg];
            let (_, n, _) = self.segment_frame(best_seg);
            let val = (p[0] - a[0]) * n[0] + (p[1] - a[1]) * n[1];
            if val >= 0.0 { 1.0 } else { -1.0 }
        } else {
            // Vertex between two adjacent segments: use bisector normal for unambiguous side sign.
            let v_idx = if best_u <= 1e-12 {
                best_seg
            } else {
                best_seg + 1
            };
            let v = self.points[v_idx];
            let n_avg = if v_idx > 0 && v_idx < n_seg {
                let (t0, _, _) = self.segment_frame(v_idx - 1);
                let (t1, _, _) = self.segment_frame(v_idx);
                let tx = t0[0] + t1[0];
                let ty = t0[1] + t1[1];
                let tl = (tx * tx + ty * ty).sqrt();
                if tl > 1e-12 {
                    [-ty / tl, tx / tl]
                } else {
                    self.segment_frame(v_idx).1
                }
            } else {
                self.segment_frame(best_seg).1
            };
            let val = (p[0] - v[0]) * n_avg[0] + (p[1] - v[1]) * n_avg[1];
            if val >= 0.0 { 1.0 } else { -1.0 }
        };

        let s_along = cum_len[best_seg] + best_u * seg_lengths[best_seg];
        let psi = match (self.start_is_tip, self.end_is_tip) {
            (false, true) => -(total_len - s_along),
            (true, false) => -s_along,
            (true, true) => -(s_along.min(total_len - s_along)),
            (false, false) => -1.0,
        };
        (sign * d, psi)
    }
}

/// Liang-Barsky exact clipping of a 2D segment `a -> b` against axis-aligned box `[x0, x1, y0, y1]`.
/// Returns `Some((t0, t1, p_enter, p_exit))` with `0 <= t0 <= t1 <= 1`.
pub fn clip_segment_to_box(
    a: [f64; 2],
    b: [f64; 2],
    bounds: [f64; 4],
) -> Option<(f64, f64, [f64; 2], [f64; 2])> {
    let [x0, x1, y0, y1] = bounds;
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    let checks = [
        (-dx, a[0] - x0),
        (dx, x1 - a[0]),
        (-dy, a[1] - y0),
        (dy, y1 - a[1]),
    ];
    for &(p, q) in &checks {
        if p.abs() < 1e-15 {
            if q < -1e-13 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 + 1e-13 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 - 1e-13 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    if t0 > t1 + 1e-13 {
        return None;
    }
    let t0 = t0.clamp(0.0, 1.0);
    let t1 = t1.clamp(t0, 1.0);
    let p_enter = [a[0] + t0 * dx, a[1] + t0 * dy];
    let p_exit = [a[0] + t1 * dx, a[1] + t1 * dy];
    Some((t0, t1, p_enter, p_exit))
}

/// Returns the ordered clipped polyline chain of `crack` inside element box `bounds = [x0, x1, y0, y1]`.
pub fn clip_crack_to_box(crack: &Crack2D, bounds: [f64; 4]) -> Vec<[f64; 2]> {
    let [x0, x1, y0, y1] = bounds;
    let h = ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
    let dedup_tol = 1e-11 * h;
    let mut chain: Vec<[f64; 2]> = Vec::new();
    for w in crack.points.windows(2) {
        if let Some((_t0, _t1, pe, px)) = clip_segment_to_box(w[0], w[1], bounds) {
            let seg_len = ((px[0] - pe[0]).powi(2) + (px[1] - pe[1]).powi(2)).sqrt();
            if seg_len <= dedup_tol {
                continue;
            }
            if let Some(&last) = chain.last() {
                let d = ((pe[0] - last[0]).powi(2) + (pe[1] - last[1]).powi(2)).sqrt();
                if d > dedup_tol {
                    chain.push(pe);
                }
            } else {
                chain.push(pe);
            }
            chain.push(px);
        }
    }
    chain
}

/// Returns true if all points of `chain` lie on the same outer boundary edge of `bounds`.
pub fn chain_lies_on_single_edge(chain: &[[f64; 2]], bounds: [f64; 4]) -> bool {
    if chain.len() < 2 {
        return true;
    }
    let [x0, x1, y0, y1] = bounds;
    let tol = 1e-10 * ((x1 - x0).max(y1 - y0));
    chain.iter().all(|p| (p[0] - x0).abs() <= tol)
        || chain.iter().all(|p| (p[0] - x1).abs() <= tol)
        || chain.iter().all(|p| (p[1] - y0).abs() <= tol)
        || chain.iter().all(|p| (p[1] - y1).abs() <= tol)
}

/// Node enrichment classification for 2D XFEM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeEnrichment {
    /// Standard unenriched FEM node (2 DOFs: `u_x, u_y`).
    Standard,
    /// Heaviside step-enriched node (2 standard + 2 Heaviside DOFs).
    Heaviside,
    /// Williams crack-tip branch-enriched node for `tip_index` (2 standard + 8 branch DOFs).
    Tip(usize),
}

/// Element topological classification relative to the crack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ElementCategory {
    /// Uncut element with no tip-enriched nodes (`2x2` Gauss).
    Standard,
    /// Uncut element with at least one tip-enriched node (higher-order Gauss).
    Blending,
    /// Element strictly cut through its interior by the crack (sub-triangulated).
    Split,
    /// Element containing crack tip `tip_index` (tip-fan + Duffy quadrature).
    Tip(usize),
}

/// Complete enrichment classification and nodal level sets on a `Mesh2D`.
#[derive(Debug, Clone)]
pub struct EnrichmentMap {
    pub tips: Vec<CrackTip2D>,
    pub node_phi: Vec<f64>,
    pub node_psi: Vec<f64>,
    pub node_enrichment: Vec<NodeEnrichment>,
    pub elem_category: Vec<ElementCategory>,
    pub heaviside_nodes: Vec<usize>,
    pub tip_nodes: Vec<(usize, usize)>,
}

/// Classifies all nodes and elements of `mesh` relative to `crack` following
/// Moës-Dolbow-Belytschko (1999) + area-ratio cutoff for Heaviside conditioning.
///
/// - `tip_enrich_radius`: if `> 0.0`, all nodes within `r <= tip_enrich_radius` of a tip
///   are also tip-enriched (geometrical enrichment); if `<= 0.0`, only the 4 nodes of the
///   tip element are tip-enriched (topological enrichment).
/// - `area_ratio_tol`: minimum support area fraction `min(A+, A-) / (A+ + A-)` required
///   to retain Heaviside enrichment on a node (standard value: `1e-4`).
pub fn classify_mesh_2d(
    mesh: &Mesh2D,
    crack: &Crack2D,
    tip_enrich_radius: f64,
    area_ratio_tol: f64,
) -> EnrichmentMap {
    let n_nodes = mesh.num_nodes();
    let n_elems = mesh.num_elems();
    let tips = crack.tips();

    let mut node_phi = vec![0.0; n_nodes];
    let mut node_psi = vec![0.0; n_nodes];
    for i in 0..n_nodes {
        let (phi, psi) = crack.signed_distance(mesh.node_coords(i));
        node_phi[i] = phi;
        node_psi[i] = psi;
    }

    let mut node_enrichment = vec![NodeEnrichment::Standard; n_nodes];
    let mut elem_category = vec![ElementCategory::Standard; n_elems];

    // 1. Identify Tip elements and Tip-enriched nodes first (Tip takes precedence over Heaviside).
    for (tip_idx, tip) in tips.iter().enumerate() {
        if let Some(tip_elem) = mesh.locate_elem(tip.pos) {
            elem_category[tip_elem] = ElementCategory::Tip(tip_idx);
            for &nid in &mesh.elem_nodes(tip_elem) {
                node_enrichment[nid] = NodeEnrichment::Tip(tip_idx);
            }
        }
        if tip_enrich_radius > 0.0 {
            let r2 = tip_enrich_radius * tip_enrich_radius;
            for i in 0..n_nodes {
                let p = mesh.node_coords(i);
                let d2 = (p[0] - tip.pos[0]).powi(2) + (p[1] - tip.pos[1]).powi(2);
                if d2 <= r2 {
                    node_enrichment[i] = NodeEnrichment::Tip(tip_idx);
                }
            }
        }
    }

    // 2. Identify Split elements (strictly cut by crack polyline) and elements touching crack along an edge.
    let mut node_touches_crack = vec![false; n_nodes];
    let mut elem_pos_area = vec![0.0_f64; n_elems];
    let mut elem_neg_area = vec![0.0_f64; n_elems];

    let elem_area = mesh.hx() * mesh.hy();
    for e in 0..n_elems {
        let bounds = mesh.elem_bounds(e);
        let chain = clip_crack_to_box(crack, bounds);
        let nodes = mesh.elem_nodes(e);

        if matches!(elem_category[e], ElementCategory::Tip(_)) {
            // Estimate +/- area in tip element for neighbor support checks.
            let sub = crate::quadrature::subdivide_element_2d(mesh, e, crack, elem_category[e]);
            for tri in &sub.tris {
                let a = crate::quadrature::tri_area(tri.verts);
                if tri.side >= 0 {
                    elem_pos_area[e] += a;
                } else {
                    elem_neg_area[e] += a;
                }
            }
            continue;
        }

        if chain.len() >= 2 {
            if !chain_lies_on_single_edge(&chain, bounds) {
                elem_category[e] = ElementCategory::Split;
                for &nid in &nodes {
                    node_touches_crack[nid] = true;
                }
                let sub = crate::quadrature::subdivide_element_2d(mesh, e, crack, elem_category[e]);
                for tri in &sub.tris {
                    let a = crate::quadrature::tri_area(tri.verts);
                    if tri.side >= 0 {
                        elem_pos_area[e] += a;
                    } else {
                        elem_neg_area[e] += a;
                    }
                }
                continue;
            } else {
                // Crack runs directly along an element boundary edge.
                let tol = 1e-10 * mesh.h_char();
                for &nid in &nodes {
                    let p = mesh.node_coords(nid);
                    // Only nodes on that edge touch the crack
                    let on_chain = chain.windows(2).any(|w| {
                        let dx = w[1][0] - w[0][0];
                        let dy = w[1][1] - w[0][1];
                        let l2 = dx * dx + dy * dy;
                        if l2 <= 1e-28 {
                            return false;
                        }
                        let u = (((p[0] - w[0][0]) * dx + (p[1] - w[0][1]) * dy) / l2)
                            .clamp(0.0, 1.0);
                        let qx = w[0][0] + u * dx;
                        let qy = w[0][1] + u * dy;
                        ((p[0] - qx).powi(2) + (p[1] - qy).powi(2)).sqrt() <= tol
                    });
                    if on_chain {
                        node_touches_crack[nid] = true;
                    }
                }
            }
        }

        // Uncut element: entire area sits on one side determined by centroid phi.
        let cx = 0.5 * (bounds[0] + bounds[1]);
        let cy = 0.5 * (bounds[2] + bounds[3]);
        let (phi_c, _) = crack.signed_distance([cx, cy]);
        if phi_c >= 0.0 {
            elem_pos_area[e] = elem_area;
        } else {
            elem_neg_area[e] = elem_area;
        }
    }

    // 3. Accumulate nodal support positive/negative areas to apply Moës area-ratio cutoff.
    let mut node_pos_area = vec![0.0_f64; n_nodes];
    let mut node_neg_area = vec![0.0_f64; n_nodes];
    for e in 0..n_elems {
        for &nid in &mesh.elem_nodes(e) {
            node_pos_area[nid] += elem_pos_area[e];
            node_neg_area[nid] += elem_neg_area[e];
        }
    }

    for i in 0..n_nodes {
        if node_enrichment[i] != NodeEnrichment::Standard {
            continue;
        }
        if !node_touches_crack[i] {
            continue;
        }
        let ap = node_pos_area[i];
        let am = node_neg_area[i];
        let tot = ap + am;
        if tot > 0.0 && (ap.min(am) / tot) > area_ratio_tol {
            node_enrichment[i] = NodeEnrichment::Heaviside;
        }
    }

    // 4. Mark uncut elements that touch any tip-enriched node as Blending (higher-order Gauss).
    for e in 0..n_elems {
        if elem_category[e] == ElementCategory::Standard {
            let has_tip_node = mesh
                .elem_nodes(e)
                .iter()
                .any(|&nid| matches!(node_enrichment[nid], NodeEnrichment::Tip(_)));
            if has_tip_node {
                elem_category[e] = ElementCategory::Blending;
            }
        }
    }

    let mut heaviside_nodes = Vec::new();
    let mut tip_nodes = Vec::new();
    for (i, &enr) in node_enrichment.iter().enumerate() {
        match enr {
            NodeEnrichment::Heaviside => heaviside_nodes.push(i),
            NodeEnrichment::Tip(t) => tip_nodes.push((i, t)),
            NodeEnrichment::Standard => {}
        }
    }

    EnrichmentMap {
        tips,
        node_phi,
        node_psi,
        node_enrichment,
        elem_category,
        heaviside_nodes,
        tip_nodes,
    }
}

/// 3D planar through-crack defined by a crack-front point `front_origin`, unit advance direction
/// `advance_dir` (perpendicular to crack front, lying in crack plane), and unit crack normal `normal`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CrackPlane3D {
    /// A point lying on the straight 3D crack front line.
    pub front_origin: [f64; 3],
    /// Unit vector in the crack plane pointing ahead of the crack front (`psi` direction).
    pub advance_dir: [f64; 3],
    /// Unit normal perpendicular to the crack plane (`phi` direction).
    pub normal: [f64; 3],
    /// Unit tangent along the 3D crack front (`advance_dir x normal`).
    pub front_dir: [f64; 3],
}

impl CrackPlane3D {
    /// Creates a 3D planar through-crack from a front point, advance direction, and normal.
    pub fn try_new(
        front_origin: [f64; 3],
        advance_dir: [f64; 3],
        normal: [f64; 3],
    ) -> KernelResult<Self> {
        let t_len = (advance_dir[0].powi(2) + advance_dir[1].powi(2) + advance_dir[2].powi(2)).sqrt();
        let n_len = (normal[0].powi(2) + normal[1].powi(2) + normal[2].powi(2)).sqrt();
        if t_len <= 1e-14 || n_len <= 1e-14 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "CrackPlane3D advance_dir and normal must be non-zero",
            ));
        }
        let t = [advance_dir[0] / t_len, advance_dir[1] / t_len, advance_dir[2] / t_len];
        let mut n = [normal[0] / n_len, normal[1] / n_len, normal[2] / n_len];
        let dot = t[0] * n[0] + t[1] * n[1] + t[2] * n[2];
        n = [n[0] - dot * t[0], n[1] - dot * t[1], n[2] - dot * t[2]];
        let n2 = (n[0].powi(2) + n[1].powi(2) + n[2].powi(2)).sqrt();
        if n2 <= 1e-12 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "CrackPlane3D advance_dir and normal must not be collinear",
            ));
        }
        n = [n[0] / n2, n[1] / n2, n[2] / n2];
        let b = [
            t[1] * n[2] - t[2] * n[1],
            t[2] * n[0] - t[0] * n[2],
            t[0] * n[1] - t[1] * n[0],
        ];
        Ok(Self {
            front_origin,
            advance_dir: t,
            normal: n,
            front_dir: b,
        })
    }

    /// Convenience constructor for a horizontal through-thickness edge crack on `y = y_crack`,
    /// extending from `x = 0` to crack front `x = a` across all `z`.
    pub fn horizontal_edge_crack(a: f64, y_crack: f64) -> Self {
        Self {
            front_origin: [a, y_crack, 0.0],
            advance_dir: [1.0, 0.0, 0.0],
            normal: [0.0, 1.0, 0.0],
            front_dir: [0.0, 0.0, 1.0],
        }
    }

    /// Signed normal distance `phi` and signed advance distance `psi` (`psi <= 0` on crack).
    #[inline]
    pub fn signed_distance(&self, p: [f64; 3]) -> (f64, f64) {
        let d = [
            p[0] - self.front_origin[0],
            p[1] - self.front_origin[1],
            p[2] - self.front_origin[2],
        ];
        let phi = d[0] * self.normal[0] + d[1] * self.normal[1] + d[2] * self.normal[2];
        let psi = d[0] * self.advance_dir[0]
            + d[1] * self.advance_dir[1]
            + d[2] * self.advance_dir[2];
        (phi, psi)
    }

    /// Local polar coordinates `(r, theta, x_loc, y_loc)` in the plane perpendicular to the crack front.
    #[inline]
    pub fn local_polar(&self, p: [f64; 3]) -> (f64, f64, f64, f64) {
        let (phi, psi) = self.signed_distance(p);
        let r = (psi * psi + phi * phi).sqrt();
        let theta = if phi == 0.0 && psi < 0.0 {
            std::f64::consts::PI
        } else {
            phi.atan2(psi)
        };
        (r, theta, psi, phi)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn straight_and_kinked_level_sets_are_exact() {
        let crack = Crack2D::edge_crack([0.0, 0.5], [0.4, 0.5]).unwrap();
        let (phi, psi) = crack.signed_distance([0.2, 0.7]);
        assert!((phi - 0.2).abs() < 1e-14);
        assert!((psi - (-0.2)).abs() < 1e-14);

        let (phi2, psi2) = crack.signed_distance([0.6, 0.3]);
        assert!((phi2 - (-0.2)).abs() < 1e-14);
        assert!((psi2 - 0.2).abs() < 1e-14);

        // Kinked crack: horizontal then 45 deg down
        let mut kinked = Crack2D::edge_crack([0.0, 1.0], [0.3, 1.0]).unwrap();
        kinked.extend_end_tip([0.5, 0.8]).unwrap();
        let (phi_up, psi_up) = kinked.signed_distance([0.15, 1.1]);
        assert!(phi_up > 0.09 && psi_up < 0.0);
        let (phi_dn, psi_dn) = kinked.signed_distance([0.4, 0.8]);
        assert!(phi_dn < 0.0 && psi_dn < 0.0);
        let (phi_ahead, psi_ahead) = kinked.signed_distance([0.6, 0.7]);
        assert!(phi_ahead.abs() < 1e-12 && psi_ahead > 0.1);
    }

    #[test]
    fn classification_separates_heaviside_and_tip_nodes() {
        let mesh = Mesh2D::try_new(0.0, 1.0, 0.0, 2.0, 10, 20).unwrap();
        // Crack at y = 1.035 (strictly interior to row ey = 10)
        let crack = Crack2D::edge_crack([0.0, 1.035], [0.35, 1.035]).unwrap();
        let map = classify_mesh_2d(&mesh, &crack, 0.0, 1e-4);
        assert_eq!(map.tip_nodes.len(), 4);
        assert_eq!(map.heaviside_nodes.len(), 6);
        // Tip and Heaviside sets are strictly disjoint
        for &(tn, _) in &map.tip_nodes {
            assert!(!map.heaviside_nodes.contains(&tn));
        }
    }
}
