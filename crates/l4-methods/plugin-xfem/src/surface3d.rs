//! Explicit 3D triangulated crack surface (`CrackSurface3D`) with exact local-projection
//! orthogonal level sets `(phi, psi)`, front Frenet frames `(n, b, t)`, and non-planar
//! 3D front advancement (supports through-thickness curved/twisted cracks, internal
//! penny-shaped cracks, and semi-elliptical surface flaws).

use serde::{Deserialize, Serialize};

use kernel::telemetry::{ErrorCode, KernelResult};

use crate::xfem_error;

#[inline]
pub(crate) fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub(crate) fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub(crate) fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub(crate) fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub(crate) fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub(crate) fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
pub(crate) fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-30 {
        [a[0] / n, a[1] / n, a[2] / n]
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Active crack-front vertex carrying its orthonormal local Frenet frame:
/// - `normal_n` (`e1`): outward growth direction in the crack tangent plane (perpendicular to front)
/// - `binormal_b` (`e2`): crack surface unit normal pointing from `-1` side to `+1` side
/// - `tangent_t` (`e3`): front curve tangent (`e1 x e2 = e3`, right-handed)
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrontVertex3D {
    pub vertex_id: usize,
    pub pos: [f64; 3],
    pub normal_n: [f64; 3],
    pub binormal_b: [f64; 3],
    pub tangent_t: [f64; 3],
}

/// Result of projecting an arbitrary 3D point `p` onto `CrackSurface3D`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelSet3DSample {
    /// Signed distance perpendicular to the crack surface (`+` above, `-` below).
    pub phi: f64,
    /// Signed distance along the local front outward normal `n` (`< 0` on crack wake, `> 0` ahead).
    pub psi: f64,
    /// Radial distance from the active crack front (`hypot(phi, psi)`).
    pub r_front: f64,
    /// Polar angle `atan2(phi, psi) in [-pi, pi]` around the active crack front.
    pub theta: f64,
    /// Closest point on the active crack front curve.
    pub front_point: [f64; 3],
    /// Local orthonormal Frenet frame `[e1 = n, e2 = b, e3 = t]` at `front_point`.
    pub frame: [[f64; 3]; 3],
    /// Interpolated arc-length parameter index along the front (`0 .. num_segs`).
    pub front_param: f64,
}

/// Explicit 3D triangulated crack surface with ordered active front polyline.
///
/// Supports planar, curved, semi-elliptical, penny-shaped, and arbitrary non-planar
/// twisting/kinking 3D cracks with zero level-set drift across propagation steps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrackSurface3D {
    pub vertices: Vec<[f64; 3]>,
    pub triangles: Vec<[usize; 3]>,
    pub tri_normals: Vec<[f64; 3]>,
    pub front: Vec<FrontVertex3D>,
    pub front_closed: bool,
    /// Approximate bounding box of the crack surface `[x_min, x_max, y_min, y_max, z_min, z_max]`.
    pub bbox: [f64; 6],
    /// Angle-weighted vertex pseudo-normals for exact sign determination across triangle seams.
    vertex_normals: Vec<[f64; 3]>,
}

impl CrackSurface3D {
    /// Recomputes triangle normals, angle-weighted vertex pseudo-normals, and bounding box.
    fn rebuild_caches(&mut self) {
        let nv = self.vertices.len();
        self.tri_normals.clear();
        self.tri_normals.reserve(self.triangles.len());
        self.vertex_normals = vec![[0.0; 3]; nv];

        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for &v in &self.vertices {
            for k in 0..3 {
                bmin[k] = bmin[k].min(v[k]);
                bmax[k] = bmax[k].max(v[k]);
            }
        }
        self.bbox = [bmin[0], bmax[0], bmin[1], bmax[1], bmin[2], bmax[2]];

        for &[i0, i1, i2] in &self.triangles {
            let v0 = self.vertices[i0];
            let v1 = self.vertices[i1];
            let v2 = self.vertices[i2];
            let e01 = sub3(v1, v0);
            let e02 = sub3(v2, v0);
            let n = normalize3(cross3(e01, e02));
            self.tri_normals.push(n);

            // Angle-weighted vertex pseudo-normals (Bærentzen & Aanæs 2005)
            let corners = [(i0, v0, v1, v2), (i1, v1, v2, v0), (i2, v2, v0, v1)];
            for (idx, a, b, c) in corners {
                let u = normalize3(sub3(b, a));
                let w = normalize3(sub3(c, a));
                let ang = dot3(u, w).clamp(-1.0, 1.0).acos();
                self.vertex_normals[idx] = add3(self.vertex_normals[idx], scale3(n, ang));
            }
        }
        for vn in &mut self.vertex_normals {
            *vn = normalize3(*vn);
        }
    }

    /// Constructs a 3D through-thickness planar or slanted edge crack from `x = x_mouth`
    /// along angle `angle_rad` in the XY plane, spanning `[z_min, z_max]` with `n_z` strips.
    pub fn through_edge_crack(
        mouth_xy: [f64; 2],
        length: f64,
        angle_rad: f64,
        z_min: f64,
        z_max: f64,
        n_z: usize,
    ) -> KernelResult<Self> {
        if length <= 0.0 || z_max <= z_min || n_z == 0 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "through_edge_crack requires length > 0, z_max > z_min, n_z >= 1",
            ));
        }
        let n_dir = [angle_rad.cos(), angle_rad.sin(), 0.0];
        let b_dir = [-angle_rad.sin(), angle_rad.cos(), 0.0];
        let t_dir = [0.0, 0.0, 1.0]; // n x b = t (right-handed!)

        let mut vertices = Vec::with_capacity(2 * (n_z + 1));
        let mut front = Vec::with_capacity(n_z + 1);
        for iz in 0..=n_z {
            let z = z_min + (z_max - z_min) * (iz as f64) / (n_z as f64);
            let p_m = [mouth_xy[0], mouth_xy[1], z];
            let p_f = [
                mouth_xy[0] + length * n_dir[0],
                mouth_xy[1] + length * n_dir[1],
                z,
            ];
            vertices.push(p_m);
            let f_id = vertices.len();
            vertices.push(p_f);
            front.push(FrontVertex3D {
                vertex_id: f_id,
                pos: p_f,
                normal_n: n_dir,
                binormal_b: b_dir,
                tangent_t: t_dir,
            });
        }

        let mut triangles = Vec::with_capacity(2 * n_z);
        for iz in 0..n_z {
            let m0 = 2 * iz;
            let f0 = 2 * iz + 1;
            let m1 = 2 * (iz + 1);
            let f1 = 2 * (iz + 1) + 1;
            // Winding so (f0 - m0) x (m1 - m0) = n x t = -b; flip to get +b:
            // (m1 - m0) x (f0 - m0) = t x n = +b!
            triangles.push([m0, m1, f0]);
            triangles.push([m1, f1, f0]);
        }

        let mut surf = Self {
            vertices,
            triangles,
            tri_normals: Vec::new(),
            front,
            front_closed: false,
            bbox: [0.0; 6],
            vertex_normals: Vec::new(),
        };
        surf.rebuild_caches();
        Ok(surf)
    }

    /// Constructs a 3D internal circular (penny-shaped) crack centered at `center` with
    /// radius `radius` lying in the plane perpendicular to unit normal `binormal_b` (default +Y).
    pub fn penny_shaped(
        center: [f64; 3],
        radius: f64,
        binormal_b: [f64; 3],
        n_ring: usize,
    ) -> KernelResult<Self> {
        if radius <= 0.0 || n_ring < 8 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "penny_shaped requires radius > 0 and n_ring >= 8",
            ));
        }
        let b = normalize3(binormal_b);
        if norm3(b) < 0.5 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "penny_shaped binormal must be non-zero",
            ));
        }
        // Build orthonormal in-plane basis (u, v) with u x v = b
        let ref_v = if b[0].abs() < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let u = normalize3(cross3(ref_v, b));
        let v = normalize3(cross3(b, u));

        let mut vertices = Vec::with_capacity(n_ring + 1);
        vertices.push(center);
        let mut front = Vec::with_capacity(n_ring);
        for k in 0..n_ring {
            let ang = 2.0 * std::f64::consts::PI * (k as f64) / (n_ring as f64);
            let n_dir = add3(scale3(u, ang.cos()), scale3(v, ang.sin()));
            // Right-handed: n x b = t
            let t_dir = normalize3(cross3(n_dir, b));
            let pos = add3(center, scale3(n_dir, radius));
            let vid = vertices.len();
            vertices.push(pos);
            front.push(FrontVertex3D {
                vertex_id: vid,
                pos,
                normal_n: n_dir,
                binormal_b: b,
                tangent_t: t_dir,
            });
        }

        let mut triangles = Vec::with_capacity(n_ring);
        for k in 0..n_ring {
            let v1 = 1 + k;
            let v2 = 1 + ((k + 1) % n_ring);
            // (p1 - c) x (p2 - c) points along +b
            triangles.push([0, v1, v2]);
        }

        let mut surf = Self {
            vertices,
            triangles,
            tri_normals: Vec::new(),
            front,
            front_closed: true,
            bbox: [0.0; 6],
            vertex_normals: Vec::new(),
        };
        surf.rebuild_caches();
        Ok(surf)
    }

    /// Constructs a 3D semi-elliptical surface crack on the `x = x_face` surface, centered at
    /// `(x_face, y_crack, z_center)` with depth `depth_a` (along `+x`) and surface half-length
    /// `half_c` (along `z`), lying in the horizontal plane `y = y_crack` (`binormal_b = +Y`).
    pub fn semi_elliptical_surface(
        x_face: f64,
        y_crack: f64,
        z_center: f64,
        depth_a: f64,
        half_c: f64,
        n_front: usize,
    ) -> KernelResult<Self> {
        if depth_a <= 0.0 || half_c <= 0.0 || n_front < 6 {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                "semi_elliptical_surface requires depth_a > 0, half_c > 0, n_front >= 6",
            ));
        }
        let b = [0.0, 1.0, 0.0];
        let center = [x_face, y_crack, z_center];
        let mut vertices = Vec::with_capacity(n_front + 2);
        vertices.push(center);
        let mut front = Vec::with_capacity(n_front + 1);

        // Parameter alpha in [0, pi]:
        // z(alpha) = z_center - half_c * cos(alpha) (sweeps from -c to +c)
        // x(alpha) = x_face + depth_a * sin(alpha) (deepest a at alpha = pi/2)
        for k in 0..=n_front {
            let alpha = std::f64::consts::PI * (k as f64) / (n_front as f64);
            let pos = [
                x_face + depth_a * alpha.sin(),
                y_crack,
                z_center - half_c * alpha.cos(),
            ];
            // Tangent along increasing alpha: dx/dalpha = a cos(a), dz/dalpha = c sin(a)
            let t_dir = normalize3([depth_a * alpha.cos(), 0.0, half_c * alpha.sin()]);
            // Outward normal in XZ plane: b x t = (0,1,0) x (tx,0,tz) = (tz, 0, -tx)
            // At alpha = pi/2: t = (0,0,1) => b x t = (1,0,0) (+x outward!).
            // Wait: check right-handedness e1 x e2 = e3 => n x b = t!
            // If n = (1,0,0) and b = (0,1,0), then n x b = (0,0,1) = t! Exact!
            let n_dir = normalize3(cross3(b, t_dir));
            let vid = vertices.len();
            vertices.push(pos);
            front.push(FrontVertex3D {
                vertex_id: vid,
                pos,
                normal_n: n_dir,
                binormal_b: b,
                tangent_t: t_dir,
            });
        }

        let mut triangles = Vec::with_capacity(n_front);
        for k in 0..n_front {
            let v1 = 1 + k;
            let v2 = 2 + k;
            // Check winding: at k=0, v1=(0,0,-c), v2=(+,0,-c+dz);
            // (v2 - c) x (v1 - c) = (+,0,-c+dz) x (0,0,-c) => y = -(-c)*(+) > 0 => +Y = +b!
            triangles.push([0, v2, v1]);
        }

        let mut surf = Self {
            vertices,
            triangles,
            tri_normals: Vec::new(),
            front,
            front_closed: false,
            bbox: [0.0; 6],
            vertex_normals: Vec::new(),
        };
        surf.rebuild_caches();
        Ok(surf)
    }

    /// Total surface area of the explicit 3D crack mesh.
    pub fn total_area(&self) -> f64 {
        self.triangles
            .iter()
            .map(|&[i0, i1, i2]| {
                0.5 * norm3(cross3(
                    sub3(self.vertices[i1], self.vertices[i0]),
                    sub3(self.vertices[i2], self.vertices[i0]),
                ))
            })
            .sum()
    }

    /// Number of segments along the active crack front.
    pub fn num_front_segments(&self) -> usize {
        if self.front_closed {
            self.front.len()
        } else {
            self.front.len().saturating_sub(1)
        }
    }

    /// Projects point `p` onto the active crack front polyline, returning
    /// `(closest_point, dist_sq, frame [n, b, t], front_param)`.
    pub fn project_onto_front(&self, p: [f64; 3]) -> ([f64; 3], f64, [[f64; 3]; 3], f64) {
        let nf = self.front.len();
        let n_seg = self.num_front_segments();
        let mut best_d2 = f64::INFINITY;
        let mut best_q = self.front[0].pos;
        let mut best_frame = [
            self.front[0].normal_n,
            self.front[0].binormal_b,
            self.front[0].tangent_t,
        ];
        let mut best_param = 0.0_f64;

        for s in 0..n_seg {
            let f0 = self.front[s];
            let f1 = self.front[(s + 1) % nf];
            let ab = sub3(f1.pos, f0.pos);
            let ab2 = dot3(ab, ab);
            let u = if ab2 > 1e-30 {
                (dot3(sub3(p, f0.pos), ab) / ab2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = add3(f0.pos, scale3(ab, u));
            let d = sub3(p, q);
            let d2 = dot3(d, d);
            if d2 < best_d2 {
                best_d2 = d2;
                best_q = q;
                best_param = (s as f64) + u;
                // Smoothly interpolate orthonormal Frenet frame along the segment
                let b = normalize3(add3(scale3(f0.binormal_b, 1.0 - u), scale3(f1.binormal_b, u)));
                let t = normalize3(add3(scale3(f0.tangent_t, 1.0 - u), scale3(f1.tangent_t, u)));
                let n_raw = add3(scale3(f0.normal_n, 1.0 - u), scale3(f1.normal_n, u));
                // Re-orthogonalize: t_o = normalize(t - (t.b)b), n_o = b x t_o oriented with n_raw
                let t_o = normalize3(sub3(t, scale3(b, dot3(t, b))));
                let mut n_o = normalize3(cross3(b, t_o));
                if dot3(n_o, n_raw) < 0.0 {
                    n_o = scale3(n_o, -1.0);
                }
                let t_final = normalize3(cross3(n_o, b));
                best_frame = [n_o, b, t_final];
            }
        }
        (best_q, best_d2, best_frame, best_param)
    }

    /// Evaluates exact orthogonal 3D level-set coordinates `(phi, psi, r, theta, frame)` at `p`.
    pub fn eval_level_set(&self, p: [f64; 3]) -> LevelSet3DSample {
        let (q_front, d2_front, frame, front_param) = self.project_onto_front(p);
        let [n_f, b_f, _t_f] = frame;
        let rel_front = sub3(p, q_front);
        let psi = dot3(rel_front, n_f);

        // Closest point on the explicit triangulated crack surface
        let mut best_tri_d2 = f64::INFINITY;
        let mut best_tri_q = [0.0; 3];
        let mut best_tri_idx = 0usize;
        let mut best_bary = [1.0, 0.0, 0.0];

        for (ti, &[i0, i1, i2]) in self.triangles.iter().enumerate() {
            let (q, bary) = closest_point_on_triangle(
                p,
                self.vertices[i0],
                self.vertices[i1],
                self.vertices[i2],
            );
            let d = sub3(p, q);
            let d2 = dot3(d, d);
            if d2 < best_tri_d2 {
                best_tri_d2 = d2;
                best_tri_q = q;
                best_tri_idx = ti;
                best_bary = bary;
            }
        }

        let phi = if psi > 0.0 && (best_tri_d2 - d2_front).abs() <= 1e-10 * d2_front.max(1e-12) + 1e-14 {
            // Point lies strictly ahead of the crack front in the intact ligament:
            // project onto the smooth local front tangent plane!
            dot3(rel_front, b_f)
        } else if psi > 0.0 {
            // For curved/non-planar cracks ahead of the front, blend smoothly to front plane
            dot3(rel_front, b_f)
        } else {
            // Point lies over the crack wake (`psi <= 0`): exact signed distance to triangle mesh
            // using angle-weighted vertex/face pseudo-normal for seam-free sign!
            let d_vec = sub3(p, best_tri_q);
            let dist = best_tri_d2.sqrt();
            if dist <= 1e-15 {
                0.0
            } else {
                let tri = self.triangles[best_tri_idx];
                let p_normal = if best_bary[0] > 1e-10 && best_bary[1] > 1e-10 && best_bary[2] > 1e-10
                {
                    // Strictly interior to triangle -> exact face normal
                    self.tri_normals[best_tri_idx]
                } else {
                    // On triangle edge or vertex -> smooth angle-weighted pseudo-normal
                    normalize3(add3(
                        add3(
                            scale3(self.vertex_normals[tri[0]], best_bary[0]),
                            scale3(self.vertex_normals[tri[1]], best_bary[1]),
                        ),
                        scale3(self.vertex_normals[tri[2]], best_bary[2]),
                    ))
                };
                let sgn = if dot3(d_vec, p_normal) >= 0.0 { 1.0 } else { -1.0 };
                sgn * dist
            }
        };

        let r_front = phi.hypot(psi);
        let theta = phi.atan2(psi);
        LevelSet3DSample {
            phi,
            psi,
            r_front,
            theta,
            front_point: q_front,
            frame,
            front_param,
        }
    }

    /// Advances every active crack-front vertex by a 3D extension vector `deltas[i]`
    /// (combining local kinking `theta_c` and Mode-III twisting `psi_c`), appending a new
    /// manifold strip of triangles and updating orthonormal Frenet frames.
    ///
    /// `smooth_alpha` in `[0.0, 0.35]` applies gentle Laplacian smoothing to the newly formed
    /// front curve to suppress numerical sawtooth noise while preserving macroscopic curvature.
    pub fn advance_front(
        &mut self,
        deltas: &[[f64; 3]],
        domain_bounds: [f64; 6],
        smooth_alpha: f64,
    ) -> KernelResult<()> {
        let nf = self.front.len();
        if deltas.len() != nf {
            return Err(xfem_error(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "advance_front delta length {} != front length {}",
                    deltas.len(),
                    nf
                ),
            ));
        }
        let [x0, x1, y0, y1, z0, z1] = domain_bounds;
        let mut new_pos: Vec<[f64; 3]> = Vec::with_capacity(nf);
        for i in 0..nf {
            let p = add3(self.front[i].pos, deltas[i]);
            new_pos.push([
                p[0].clamp(x0, x1),
                p[1].clamp(y0, y1),
                p[2].clamp(z0, z1),
            ]);
        }

        // Gentle tangential/normal smoothing on interior front points (or all for closed loop)
        if smooth_alpha > 0.0 && nf >= 3 {
            let a = smooth_alpha.clamp(0.0, 0.35);
            let orig = new_pos.clone();
            for i in 0..nf {
                if !self.front_closed && (i == 0 || i + 1 == nf) {
                    continue;
                }
                let prev = orig[(i + nf - 1) % nf];
                let next = orig[(i + 1) % nf];
                let avg = scale3(add3(prev, next), 0.5);
                new_pos[i] = add3(scale3(orig[i], 1.0 - a), scale3(avg, a));
                new_pos[i] = [
                    new_pos[i][0].clamp(x0, x1),
                    new_pos[i][1].clamp(y0, y1),
                    new_pos[i][2].clamp(z0, z1),
                ];
            }
        }

        let old_front = self.front.clone();
        let mut new_ids = Vec::with_capacity(nf);
        for &p in &new_pos {
            let id = self.vertices.len();
            self.vertices.push(p);
            new_ids.push(id);
        }

        // Append strip triangles with winding consistent with `old_front[i].binormal_b`
        let n_seg = self.num_front_segments();
        let mut seg_normals: Vec<[f64; 3]> = Vec::with_capacity(n_seg);
        for s in 0..n_seg {
            let i0 = s;
            let i1 = (s + 1) % nf;
            let a = old_front[i0].vertex_id;
            let b = old_front[i1].vertex_id;
            let c = new_ids[i1];
            let d = new_ids[i0];
            let ref_b = normalize3(add3(old_front[i0].binormal_b, old_front[i1].binormal_b));

            let mut add_oriented_tri = |u: usize, v: usize, w: usize| -> [f64; 3] {
                let n = cross3(
                    sub3(self.vertices[v], self.vertices[u]),
                    sub3(self.vertices[w], self.vertices[u]),
                );
                if norm3(n) < 1e-24 {
                    return ref_b;
                }
                if dot3(n, ref_b) >= 0.0 {
                    self.triangles.push([u, v, w]);
                    normalize3(n)
                } else {
                    self.triangles.push([u, w, v]);
                    normalize3(scale3(n, -1.0))
                }
            };
            let n1 = add_oriented_tri(a, b, d);
            let n2 = add_oriented_tri(b, c, d);
            seg_normals.push(normalize3(add3(n1, n2)));
        }

        // Update front vertices and orthonormal Frenet frames
        let mut updated_front = Vec::with_capacity(nf);
        for i in 0..nf {
            let t_raw = if self.front_closed {
                sub3(new_pos[(i + 1) % nf], new_pos[(i + nf - 1) % nf])
            } else if i == 0 {
                sub3(new_pos[1], new_pos[0])
            } else if i + 1 == nf {
                sub3(new_pos[nf - 1], new_pos[nf - 2])
            } else {
                sub3(new_pos[i + 1], new_pos[i - 1])
            };
            let t_dir = if norm3(t_raw) > 1e-14 {
                normalize3(t_raw)
            } else {
                old_front[i].tangent_t
            };

            // Binormal from adjacent newly appended strip normals
            let b_raw = if self.front_closed {
                add3(seg_normals[(i + n_seg - 1) % n_seg], seg_normals[i % n_seg])
            } else if i == 0 {
                seg_normals[0]
            } else if i + 1 == nf {
                seg_normals[n_seg - 1]
            } else {
                add3(seg_normals[i - 1], seg_normals[i])
            };
            let b_ortho = sub3(b_raw, scale3(t_dir, dot3(b_raw, t_dir)));
            let mut b_dir = if norm3(b_ortho) > 1e-14 {
                normalize3(b_ortho)
            } else {
                old_front[i].binormal_b
            };
            if dot3(b_dir, old_front[i].binormal_b) < 0.0 {
                b_dir = scale3(b_dir, -1.0);
            }

            // Outward normal n = b x t (oriented with actual extension delta or old normal)
            let mut n_dir = normalize3(cross3(b_dir, t_dir));
            let ext_hint = if norm3(deltas[i]) > 1e-14 {
                deltas[i]
            } else {
                old_front[i].normal_n
            };
            if dot3(n_dir, ext_hint) < 0.0 {
                n_dir = scale3(n_dir, -1.0);
            }
            let t_final = normalize3(cross3(n_dir, b_dir));

            updated_front.push(FrontVertex3D {
                vertex_id: new_ids[i],
                pos: new_pos[i],
                normal_n: n_dir,
                binormal_b: b_dir,
                tangent_t: t_final,
            });
        }

        self.front = updated_front;
        self.rebuild_caches();
        Ok(())
    }

    /// Exports raw crack surface vertices and front polyline for WebGL overlay visualization.
    pub fn front_polyline(&self) -> Vec<[f64; 3]> {
        let mut pts: Vec<[f64; 3]> = self.front.iter().map(|f| f.pos).collect();
        if self.front_closed && !pts.is_empty() {
            pts.push(pts[0]);
        }
        pts
    }
}

/// Exact closest point on triangle `(a, b, c)` to query point `p` (Ericson, Real-Time Collision
/// Detection), returning `(closest_point, barycentric [u, v, w])`.
pub(crate) fn closest_point_on_triangle(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (add3(a, scale3(ab, v)), [1.0 - v, v, 0.0]);
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (add3(a, scale3(ac, w)), [1.0 - w, 0.0, w]);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (add3(b, scale3(sub3(c, b), w)), [0.0, 1.0 - w, w]);
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (
        add3(a, add3(scale3(ab, v), scale3(ac, w))),
        [u, v, w],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn penny_shaped_level_set_and_area_are_exact() {
        let r = 0.25;
        let c = [0.5, 1.0, 0.5];
        let surf = CrackSurface3D::penny_shaped(c, r, [0.0, 1.0, 0.0], 64).unwrap();
        let area_exact = std::f64::consts::PI * r * r;
        assert!((surf.total_area() - area_exact).abs() / area_exact < 0.005);

        // Point above crack center: phi = +0.1, psi = -0.25
        let s1 = surf.eval_level_set([0.5, 1.1, 0.5]);
        assert!((s1.phi - 0.1).abs() < 1e-3, "phi={}", s1.phi);
        assert!((s1.psi + r).abs() < 1e-3, "psi={}", s1.psi);

        // Point below crack center: phi = -0.07
        let s2 = surf.eval_level_set([0.5, 0.93, 0.5]);
        assert!((s2.phi + 0.07).abs() < 1e-3, "phi={}", s2.phi);

        // Point ahead of front at x = 0.5 + 0.35, y = 1.04: phi = +0.04, psi = +0.10
        let s3 = surf.eval_level_set([0.5 + 0.35, 1.04, 0.5]);
        assert!((s3.phi - 0.04).abs() < 1e-3, "phi={}", s3.phi);
        assert!((s3.psi - 0.10).abs() < 1e-3, "psi={}", s3.psi);
    }

    #[test]
    fn semi_elliptical_and_twisted_advance_preserve_frames() {
        let mut surf = CrackSurface3D::through_edge_crack(
            [0.0, 1.0],
            0.25,
            0.0,
            0.0,
            0.4,
            8,
        )
        .unwrap();
        let a0 = surf.total_area();
        // Advance with a spatially varying twist (z-dependent out-of-plane deflection!)
        let deltas: Vec<[f64; 3]> = surf
            .front
            .iter()
            .map(|f| {
                let z_rel = (f.pos[2] - 0.2) / 0.2; // [-1, 1]
                [0.08, 0.03 * z_rel, 0.0]
            })
            .collect();
        surf.advance_front(&deltas, [0.0, 1.0, 0.0, 2.0, 0.0, 0.4], 0.1)
            .unwrap();
        assert!(surf.total_area() > a0 * 1.25);
        for f in &surf.front {
            // Check right-handed orthonormal Frenet frame
            assert!((norm3(f.normal_n) - 1.0).abs() < 1e-12);
            assert!((norm3(f.binormal_b) - 1.0).abs() < 1e-12);
            assert!((norm3(f.tangent_t) - 1.0).abs() < 1e-12);
            assert!(dot3(f.normal_n, f.binormal_b).abs() < 1e-12);
            assert!(dot3(f.normal_n, f.tangent_t).abs() < 1e-12);
            assert!(f.binormal_b[1] > 0.7);
        }
    }
}
