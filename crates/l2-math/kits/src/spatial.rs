//! L2 pure-math spatial indexing (`KdTree3D`) and declarative geometric selection predicates
//! (`GeometryPredicate` + `select_points`).
//!
//! Operates strictly on 3D coordinates `&[[f64; 3]]` and L1 [`EntitySet`] / L2 [`ExprIR`]
//! with ZERO physics, mesh, or FEM concepts. Shared across FEM, FVM, FDM, MPM, and
//! `kits::transfer` (accelerating cross-mesh field transfer from `O(N^2)` to `O(N log N)`).

use std::cmp::Ordering;
use std::collections::BTreeMap;

use kernel::data_plane::LocationTag;
use kernel::selection::EntitySet;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use serde::{Deserialize, Serialize};

use crate::expr::ExprIR;

/// Error domain for L2 spatial queries and geometric selection.
pub const DOMAIN_SPATIAL: &str = "kits.spatial";

fn spatial_err(code: impl Into<String>, msg: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(ErrorDomain::new(DOMAIN_SPATIAL).as_str(), code, msg)
}

#[inline]
fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

// ============================================================================
// Balanced Static 3D KD-Tree (`O(N log N)` build, `O(log N)` k-NN / range)
// ============================================================================

#[derive(Debug, Clone)]
struct KdNode {
    point: [f64; 3],
    orig_index: usize,
    axis: u8,
    left: usize,  // usize::MAX = none
    right: usize, // usize::MAX = none
}

const NO_CHILD: usize = usize::MAX;

/// Balanced static 3D KD-Tree for exact `O(log N)` nearest-neighbor, `k`-NN, sphere-radius,
/// and axis-aligned bounding-box queries over arbitrary 3D point clouds.
#[derive(Debug, Clone)]
pub struct KdTree3D {
    nodes: Vec<KdNode>,
    root: usize,
}

impl KdTree3D {
    /// Builds a balanced KD-Tree over `points` in `O(N log N)` time.
    pub fn build(points: &[[f64; 3]]) -> KernelResult<Self> {
        for (i, p) in points.iter().enumerate() {
            if !p.iter().all(|v| v.is_finite()) {
                return Err(spatial_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Non-finite coordinate in KdTree3D::build at index {i}"),
                ));
            }
        }
        if points.is_empty() {
            return Ok(Self {
                nodes: Vec::new(),
                root: NO_CHILD,
            });
        }
        let mut items: Vec<(usize, [f64; 3])> = points.iter().copied().enumerate().collect();
        let mut nodes = Vec::with_capacity(points.len());
        let root = Self::build_recursive(&mut items, &mut nodes);
        Ok(Self { nodes, root })
    }

    fn build_recursive(items: &mut [(usize, [f64; 3])], nodes: &mut Vec<KdNode>) -> usize {
        if items.is_empty() {
            return NO_CHILD;
        }
        // Choose split axis with largest bounding-box spread for well-balanced trees on thin domains.
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for &(_, p) in items.iter() {
            for a in 0..3 {
                if p[a] < bmin[a] {
                    bmin[a] = p[a];
                }
                if p[a] > bmax[a] {
                    bmax[a] = p[a];
                }
            }
        }
        let mut axis = 0usize;
        let mut best_span = bmax[0] - bmin[0];
        for a in 1..3 {
            let span = bmax[a] - bmin[a];
            if span > best_span {
                best_span = span;
                axis = a;
            }
        }

        let mid = items.len() / 2;
        items.select_nth_unstable_by(mid, |x, y| {
            x.1[axis]
                .partial_cmp(&y.1[axis])
                .unwrap_or(Ordering::Equal)
                .then_with(|| x.0.cmp(&y.0))
        });

        let (orig_index, point) = items[mid];
        let node_idx = nodes.len();
        nodes.push(KdNode {
            point,
            orig_index,
            axis: axis as u8,
            left: NO_CHILD,
            right: NO_CHILD,
        });

        let (left_slice, rest) = items.split_at_mut(mid);
        let right_slice = &mut rest[1..];
        let left = Self::build_recursive(left_slice, nodes);
        let right = Self::build_recursive(right_slice, nodes);
        nodes[node_idx].left = left;
        nodes[node_idx].right = right;
        node_idx
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `(orig_index, dist_sq)` of the exact nearest neighbor to `query`.
    pub fn nearest(&self, query: [f64; 3]) -> Option<(usize, f64)> {
        if self.root == NO_CHILD {
            return None;
        }
        let mut best = (0usize, f64::INFINITY);
        self.nearest_rec(self.root, query, &mut best);
        Some(best)
    }

    fn nearest_rec(&self, idx: usize, query: [f64; 3], best: &mut (usize, f64)) {
        if idx == NO_CHILD {
            return;
        }
        let node = &self.nodes[idx];
        let d2 = dist_sq3(query, node.point);
        if d2 < best.1 || (d2 == best.1 && node.orig_index < best.0) {
            *best = (node.orig_index, d2);
        }
        let axis = node.axis as usize;
        let diff = query[axis] - node.point[axis];
        let (first, second) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        self.nearest_rec(first, query, best);
        if diff * diff <= best.1 {
            self.nearest_rec(second, query, best);
        }
    }

    /// Returns up to `k` nearest neighbors `(orig_index, dist_sq)` sorted by ascending distance.
    pub fn k_nearest(&self, query: [f64; 3], k: usize) -> Vec<(usize, f64)> {
        if self.root == NO_CHILD || k == 0 {
            return Vec::new();
        }
        let mut best: Vec<(usize, f64)> = Vec::with_capacity(k + 1);
        self.k_nearest_rec(self.root, query, k, &mut best);
        best.sort_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        best
    }

    fn k_nearest_rec(
        &self,
        idx: usize,
        query: [f64; 3],
        k: usize,
        best: &mut Vec<(usize, f64)>,
    ) {
        if idx == NO_CHILD {
            return;
        }
        let node = &self.nodes[idx];
        let d2 = dist_sq3(query, node.point);
        if best.len() < k {
            best.push((node.orig_index, d2));
            if best.len() == k {
                best.sort_by(|a, b| {
                    a.1.partial_cmp(&b.1)
                        .unwrap_or(Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
            }
        } else {
            let worst = *best.last().unwrap();
            if d2 < worst.1 || (d2 == worst.1 && node.orig_index < worst.0) {
                let pos = best.partition_point(|x| {
                    x.1 < d2 || (x.1 == d2 && x.0 < node.orig_index)
                });
                best.insert(pos, (node.orig_index, d2));
                best.truncate(k);
            }
        }

        let axis = node.axis as usize;
        let diff = query[axis] - node.point[axis];
        let (first, second) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        self.k_nearest_rec(first, query, k, best);
        let threshold = if best.len() < k {
            f64::INFINITY
        } else {
            best.last().unwrap().1
        };
        if diff * diff <= threshold {
            self.k_nearest_rec(second, query, k, best);
        }
    }

    /// Returns all points `(orig_index, dist_sq)` with `dist_sq <= radius * radius`.
    pub fn within_radius(&self, query: [f64; 3], radius: f64) -> Vec<(usize, f64)> {
        let mut out = Vec::new();
        if self.root == NO_CHILD || !radius.is_finite() || radius < 0.0 {
            return out;
        }
        let r2 = radius * radius;
        self.within_radius_rec(self.root, query, r2, &mut out);
        out.sort_by_key(|&(i, _)| i);
        out
    }

    fn within_radius_rec(
        &self,
        idx: usize,
        query: [f64; 3],
        r2: f64,
        out: &mut Vec<(usize, f64)>,
    ) {
        if idx == NO_CHILD {
            return;
        }
        let node = &self.nodes[idx];
        let d2 = dist_sq3(query, node.point);
        if d2 <= r2 {
            out.push((node.orig_index, d2));
        }
        let axis = node.axis as usize;
        let diff = query[axis] - node.point[axis];
        let (first, second) = if diff <= 0.0 {
            (node.left, node.right)
        } else {
            (node.right, node.left)
        };
        self.within_radius_rec(first, query, r2, out);
        if diff * diff <= r2 {
            self.within_radius_rec(second, query, r2, out);
        }
    }

    /// Returns sorted original indices of all points inside `[min, max]` inclusive.
    pub fn within_aabb(&self, min: [f64; 3], max: [f64; 3]) -> Vec<usize> {
        let mut out = Vec::new();
        if self.root == NO_CHILD {
            return out;
        }
        self.within_aabb_rec(self.root, min, max, &mut out);
        out.sort_unstable();
        out
    }

    fn within_aabb_rec(&self, idx: usize, min: [f64; 3], max: [f64; 3], out: &mut Vec<usize>) {
        if idx == NO_CHILD {
            return;
        }
        let node = &self.nodes[idx];
        let p = node.point;
        if p[0] >= min[0]
            && p[0] <= max[0]
            && p[1] >= min[1]
            && p[1] <= max[1]
            && p[2] >= min[2]
            && p[2] <= max[2]
        {
            out.push(node.orig_index);
        }
        let axis = node.axis as usize;
        if min[axis] <= p[axis] {
            self.within_aabb_rec(node.left, min, max, out);
        }
        if max[axis] >= p[axis] {
            self.within_aabb_rec(node.right, min, max, out);
        }
    }
}

// ============================================================================
// Declarative Serializable Geometric Predicates (`GeometryPredicate`)
// ============================================================================

/// Declarative, JSON-serializable geometric selection predicate evaluated over 3D coordinates.
///
/// Reused across FEM, FVM, FDM, MPM, Python SDK (`rl.geo`), and MCP tools so selection rules
/// stay mesh-density-independent and auditable inside `WorkflowSpec` / `SnapshotTree`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GeometryPredicate {
    /// Axis-aligned bounding box `min[a] <= x[a] <= max[a]` (inclusive).
    Box { min: [f64; 3], max: [f64; 3] },
    /// Closed ball `||x - center|| <= radius`.
    Sphere { center: [f64; 3], radius: f64 },
    /// Finite closed cylinder between endpoints `p0` and `p1` with radius `radius`.
    Cylinder {
        p0: [f64; 3],
        p1: [f64; 3],
        radius: f64,
    },
    /// Closed half-space `(x - point) · normal >= 0`.
    HalfSpace { point: [f64; 3], normal: [f64; 3] },
    /// General implicit expression `expr(x, y, z) >= threshold` evaluated via L2 `ExprIR`.
    Expr {
        expr: ExprIR,
        #[serde(default)]
        threshold: f64,
    },
    /// Logical intersection of child predicates.
    And { predicates: Vec<GeometryPredicate> },
    /// Logical union of child predicates.
    Or { predicates: Vec<GeometryPredicate> },
    /// Logical complement of child predicate.
    Not { predicate: Box<GeometryPredicate> },
}

impl GeometryPredicate {
    pub fn validate(&self) -> KernelResult<()> {
        match self {
            Self::Box { min, max } => {
                if !min.iter().chain(max.iter()).all(|v| v.is_finite()) {
                    return Err(spatial_err(
                        ErrorCode::INVALID_ARGUMENT,
                        "GeometryPredicate::Box requires finite min/max coordinates",
                    ));
                }
                for a in 0..3 {
                    if min[a] > max[a] {
                        return Err(spatial_err(
                            ErrorCode::INVALID_ARGUMENT,
                            format!(
                                "GeometryPredicate::Box min[{a}] ({}) > max[{a}] ({})",
                                min[a], max[a]
                            ),
                        ));
                    }
                }
                Ok(())
            }
            Self::Sphere { center, radius } => {
                if !center.iter().all(|v| v.is_finite()) || !radius.is_finite() || *radius < 0.0 {
                    return Err(spatial_err(
                        ErrorCode::INVALID_ARGUMENT,
                        "GeometryPredicate::Sphere requires finite center and radius >= 0",
                    ));
                }
                Ok(())
            }
            Self::Cylinder { p0, p1, radius } => {
                if !p0.iter().chain(p1.iter()).all(|v| v.is_finite())
                    || !radius.is_finite()
                    || *radius < 0.0
                {
                    return Err(spatial_err(
                        ErrorCode::INVALID_ARGUMENT,
                        "GeometryPredicate::Cylinder requires finite endpoints and radius >= 0",
                    ));
                }
                let len2 = dist_sq3(*p0, *p1);
                if len2 <= 1e-24 {
                    return Err(spatial_err(
                        ErrorCode::INVALID_ARGUMENT,
                        "GeometryPredicate::Cylinder endpoints p0 and p1 must be distinct",
                    ));
                }
                Ok(())
            }
            Self::HalfSpace { point, normal } => {
                if !point.iter().chain(normal.iter()).all(|v| v.is_finite()) {
                    return Err(spatial_err(
                        ErrorCode::INVALID_ARGUMENT,
                        "GeometryPredicate::HalfSpace requires finite point and normal",
                    ));
                }
                let n2 = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
                if n2 <= 1e-24 {
                    return Err(spatial_err(
                        ErrorCode::INVALID_ARGUMENT,
                        "GeometryPredicate::HalfSpace normal must be non-zero",
                    ));
                }
                Ok(())
            }
            Self::Expr { expr, threshold } => {
                if !threshold.is_finite() {
                    return Err(spatial_err(
                        ErrorCode::INVALID_ARGUMENT,
                        "GeometryPredicate::Expr threshold must be finite",
                    ));
                }
                let _ = expr.compile()?;
                Ok(())
            }
            Self::And { predicates } | Self::Or { predicates } => {
                for p in predicates {
                    p.validate()?;
                }
                Ok(())
            }
            Self::Not { predicate } => predicate.validate(),
        }
    }
}

/// Evaluates `pred` over `coords` (optionally accelerating Box/Sphere via a prebuilt [`KdTree3D`])
/// and returns a canonical L1 [`EntitySet`] tagged with `location`.
pub fn select_points_with_index(
    coords: &[[f64; 3]],
    tree: Option<&KdTree3D>,
    location: LocationTag,
    pred: &GeometryPredicate,
) -> KernelResult<EntitySet> {
    pred.validate()?;
    let n = coords.len();
    match pred {
        GeometryPredicate::Box { min, max } => {
            if let Some(kd) = tree {
                return Ok(EntitySet::new(location, kd.within_aabb(*min, *max)));
            }
            let mut hits = Vec::new();
            for (i, &p) in coords.iter().enumerate() {
                if p[0] >= min[0]
                    && p[0] <= max[0]
                    && p[1] >= min[1]
                    && p[1] <= max[1]
                    && p[2] >= min[2]
                    && p[2] <= max[2]
                {
                    hits.push(i);
                }
            }
            Ok(EntitySet::new(location, hits))
        }
        GeometryPredicate::Sphere { center, radius } => {
            if let Some(kd) = tree {
                let hits = kd
                    .within_radius(*center, *radius)
                    .into_iter()
                    .map(|(i, _)| i)
                    .collect();
                return Ok(EntitySet::new(location, hits));
            }
            let r2 = radius * radius;
            let mut hits = Vec::new();
            for (i, &p) in coords.iter().enumerate() {
                if dist_sq3(p, *center) <= r2 {
                    hits.push(i);
                }
            }
            Ok(EntitySet::new(location, hits))
        }
        GeometryPredicate::Cylinder { p0, p1, radius } => {
            let axis = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let len2 = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
            let r2 = radius * radius;
            let mut hits = Vec::new();
            for (i, &p) in coords.iter().enumerate() {
                let d = [p[0] - p0[0], p[1] - p0[1], p[2] - p0[2]];
                let t = (d[0] * axis[0] + d[1] * axis[1] + d[2] * axis[2]) / len2;
                if (0.0..=1.0).contains(&t) {
                    let proj = [
                        p0[0] + t * axis[0],
                        p0[1] + t * axis[1],
                        p0[2] + t * axis[2],
                    ];
                    if dist_sq3(p, proj) <= r2 {
                        hits.push(i);
                    }
                }
            }
            Ok(EntitySet::new(location, hits))
        }
        GeometryPredicate::HalfSpace { point, normal } => {
            let mut hits = Vec::new();
            for (i, &p) in coords.iter().enumerate() {
                let dot = (p[0] - point[0]) * normal[0]
                    + (p[1] - point[1]) * normal[1]
                    + (p[2] - point[2]) * normal[2];
                if dot >= 0.0 {
                    hits.push(i);
                }
            }
            Ok(EntitySet::new(location, hits))
        }
        GeometryPredicate::Expr { expr, threshold } => {
            let compiled = expr.compile()?;
            let mut vals = vec![0.0_f64; n];
            let empty_named = BTreeMap::new();
            compiled.eval_batch(coords, 0.0, None, &empty_named, &mut vals)?;
            let mut hits = Vec::new();
            for (i, &v) in vals.iter().enumerate() {
                if v >= *threshold {
                    hits.push(i);
                }
            }
            Ok(EntitySet::new(location, hits))
        }
        GeometryPredicate::And { predicates } => {
            let mut acc = EntitySet::all(location.clone(), n);
            for p in predicates {
                let sub = select_points_with_index(coords, tree, location.clone(), p)?;
                acc = acc.intersect(&sub)?;
            }
            Ok(acc)
        }
        GeometryPredicate::Or { predicates } => {
            let mut acc = EntitySet::empty(location.clone());
            for p in predicates {
                let sub = select_points_with_index(coords, tree, location.clone(), p)?;
                acc = acc.union(&sub)?;
            }
            Ok(acc)
        }
        GeometryPredicate::Not { predicate } => {
            let sub = select_points_with_index(coords, tree, location, predicate)?;
            Ok(sub.complement(n))
        }
    }
}

/// Evaluates `pred` over `coords` and returns a canonical L1 [`EntitySet`].
pub fn select_points(
    coords: &[[f64; 3]],
    location: LocationTag,
    pred: &GeometryPredicate,
) -> KernelResult<EntitySet> {
    select_points_with_index(coords, None, location, pred)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kdtree_matches_exact_bruteforce_for_nearest_knn_radius_and_aabb() {
        let mut pts = Vec::new();
        for ix in 0..8 {
            for iy in 0..8 {
                for iz in 0..4 {
                    pts.push([ix as f64 * 0.25, iy as f64 * 0.3, iz as f64 * 0.5]);
                }
            }
        }
        let kd = KdTree3D::build(&pts).unwrap();
        let query = [0.61, 0.77, 0.49];

        // Nearest
        let (kd_idx, kd_d2) = kd.nearest(query).unwrap();
        let (bf_idx, bf_d2) = pts
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, dist_sq3(query, p)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        assert_eq!(kd_idx, bf_idx);
        assert!((kd_d2 - bf_d2).abs() < 1e-15);

        // k-NN
        let kd_knn = kd.k_nearest(query, 5);
        let mut bf_all: Vec<(usize, f64)> = pts
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, dist_sq3(query, p)))
            .collect();
        bf_all.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then_with(|| a.0.cmp(&b.0)));
        bf_all.truncate(5);
        assert_eq!(kd_knn, bf_all);

        // Radius
        let r = 0.65;
        let kd_rad: Vec<usize> = kd.within_radius(query, r).into_iter().map(|(i, _)| i).collect();
        let bf_rad: Vec<usize> = pts
            .iter()
            .enumerate()
            .filter(|(_, &p)| dist_sq3(query, p) <= r * r)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(kd_rad, bf_rad);

        // AABB
        let min = [0.2, 0.3, 0.0];
        let max = [1.0, 1.2, 1.0];
        let kd_box = kd.within_aabb(min, max);
        let bf_box: Vec<usize> = pts
            .iter()
            .enumerate()
            .filter(|(_, &p)| {
                p[0] >= min[0]
                    && p[0] <= max[0]
                    && p[1] >= min[1]
                    && p[1] <= max[1]
                    && p[2] >= min[2]
                    && p[2] <= max[2]
            })
            .map(|(i, _)| i)
            .collect();
        assert_eq!(kd_box, bf_box);
    }

    #[test]
    fn geometry_predicates_boolean_and_expr_select_exact_points() {
        let pts = vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 1.0],
        ];
        let pred = GeometryPredicate::And {
            predicates: vec![
                GeometryPredicate::Sphere {
                    center: [0.5, 0.0, 0.0],
                    radius: 0.6,
                },
                GeometryPredicate::HalfSpace {
                    point: [0.25, 0.0, 0.0],
                    normal: [1.0, 0.0, 0.0],
                },
            ],
        };
        let sel = select_points(&pts, LocationTag::new("Node"), &pred).unwrap();
        assert_eq!(sel.as_slice(), &[1, 2, 3]);

        // ExprIR predicate: x + y >= 0.99
        let expr_pred = GeometryPredicate::Expr {
            expr: ExprIR::add(ExprIR::x(), ExprIR::y()),
            threshold: 0.99,
        };
        let sel_expr = select_points(&pts, LocationTag::new("Node"), &expr_pred).unwrap();
        assert_eq!(sel_expr.as_slice(), &[2, 3, 4]);
    }
}
