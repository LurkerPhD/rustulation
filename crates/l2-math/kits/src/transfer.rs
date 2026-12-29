//! Domain-agnostic cross-mesh / mesh-to-mesh / grid-to-particle field transfer protocol
//! (`kits::transfer`, §8.1 Redline #5).
//!
//! Operates strictly on pure 3D point coordinates (`&[[f64; 3]]`) and `kernel::data_plane::FieldBuffer`
//! with ZERO dependency on `plugin-fem`, `plugin-fvm`, or `plugin-mpm`, enabling same-process
//! zero-copy multiphysics coupling (e.g., FVM cell temperatures -> FEM nodal temperatures,
//! MPM particle fields -> background grid / FEM nodes).

use std::any::Any;
use std::cmp::Ordering;
use std::sync::Arc;

use kernel::data_plane::{DType, DeviceKind, FieldBuffer, LocationTag};
use kernel::state_bag::StateArtifact;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use serde::{Deserialize, Serialize};

/// Error domain for cross-method field transfer operations.
pub const DOMAIN_TRANSFER: &str = "kits.transfer";

/// Generic domain-agnostic point-cloud field artifact (`points: Arc<[[f64; 3]]>`, `field: FieldBuffer`)
/// stored in `StateBag` so independent numerical method plugins (FVM, MPM, FEM, FDM, Python) can
/// exchange physical fields zero-copy via `kits::transfer` with ZERO cross-plugin dependencies.
#[derive(Debug, Clone)]
pub struct PointCloudFieldArtifact {
    pub points: Arc<[[f64; 3]]>,
    pub field: FieldBuffer,
}

impl StateArtifact for PointCloudFieldArtifact {
    fn type_tag(&self) -> &'static str {
        "transfer.point_cloud_field"
    }

    fn memory_bytes(&self) -> usize {
        self.points.len() * 24 + self.field.len() * 8
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Generic mapped `FieldBuffer` artifact stored in `StateBag` by `transfer.map_field`.
#[derive(Debug, Clone)]
pub struct FieldBufferArtifact {
    pub field: FieldBuffer,
    pub transfer_report: Option<TransferReport>,
}

impl StateArtifact for FieldBufferArtifact {
    fn type_tag(&self) -> &'static str {
        "transfer.field_buffer"
    }

    fn memory_bytes(&self) -> usize {
        self.field.len() * 8 + 128
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Interpolation kernel used by [`FieldTransferPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum TransferMethod {
    /// Nearest-neighbor lookup (`O(N_dst * N_src)` exact Euclidean distance).
    Nearest,
    /// `k`-nearest Inverse Distance Weighting (Shepard IDW with exact coincidence short-circuit).
    InverseDistance { k: usize, power: f64 },
    /// Compact-support Shepard kernel within `radius` (falls back to nearest if radius is empty).
    ShepardRadius { radius: f64, power: f64 },
}

impl Default for TransferMethod {
    fn default() -> Self {
        Self::InverseDistance { k: 4, power: 2.0 }
    }
}

/// Sparse row-compressed interpolation operator `T: R^{N_src} -> R^{N_dst}` (`y_i = sum_j w_ij x_j`)
/// with exact partition-of-unity (`sum_j w_ij = 1.0`) guaranteeing constant-field preservation.
#[derive(Debug, Clone, PartialEq)]
pub struct FieldTransferPlan {
    src_count: usize,
    dst_count: usize,
    method: TransferMethod,
    /// Row pointers of length `dst_count + 1`.
    row_ptrs: Vec<usize>,
    /// Source point indices for each target row.
    src_indices: Vec<usize>,
    /// Normalized interpolation weights (`sum = 1.0` per target row).
    weights: Vec<f64>,
    /// Maximum distance from any target point to its closest source point.
    max_nearest_distance: f64,
}

/// Summary diagnostics produced by [`FieldTransferPlan::apply`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferReport {
    pub src_count: usize,
    pub dst_count: usize,
    pub num_components: usize,
    pub method: TransferMethod,
    pub max_nearest_distance: f64,
    pub src_min: f64,
    pub src_max: f64,
    pub dst_min: f64,
    pub dst_max: f64,
}

fn transfer_err(code: impl Into<String>, msg: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(ErrorDomain::new(DOMAIN_TRANSFER).as_str(), code, msg)
}

#[inline]
fn dist_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

impl FieldTransferPlan {
    /// Builds a reusable sparse interpolation plan from `src_points` to `dst_points`.
    pub fn build(
        src_points: &[[f64; 3]],
        dst_points: &[[f64; 3]],
        method: TransferMethod,
    ) -> KernelResult<Self> {
        if src_points.is_empty() {
            return Err(transfer_err(
                ErrorCode::INVALID_ARGUMENT,
                "FieldTransferPlan::build requires non-empty src_points",
            ));
        }
        for (i, p) in src_points.iter().enumerate() {
            if !p.iter().all(|v| v.is_finite()) {
                return Err(transfer_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Non-finite coordinate in src_points[{i}]"),
                ));
            }
        }
        for (i, p) in dst_points.iter().enumerate() {
            if !p.iter().all(|v| v.is_finite()) {
                return Err(transfer_err(
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Non-finite coordinate in dst_points[{i}]"),
                ));
            }
        }

        match method {
            TransferMethod::Nearest => {}
            TransferMethod::InverseDistance { k, power } => {
                if k == 0 || !power.is_finite() || power <= 0.0 {
                    return Err(transfer_err(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Invalid InverseDistance params: k={k}, power={power}"),
                    ));
                }
            }
            TransferMethod::ShepardRadius { radius, power } => {
                if !radius.is_finite() || radius <= 0.0 || !power.is_finite() || power <= 0.0 {
                    return Err(transfer_err(
                        ErrorCode::INVALID_ARGUMENT,
                        format!("Invalid ShepardRadius params: radius={radius}, power={power}"),
                    ));
                }
            }
        }

        let n_src = src_points.len();
        let n_dst = dst_points.len();
        let mut row_ptrs = Vec::with_capacity(n_dst + 1);
        row_ptrs.push(0);
        let mut src_indices = Vec::new();
        let mut weights = Vec::new();
        let mut max_nearest_d2 = 0.0_f64;

        let mut scratch: Vec<(usize, f64)> = Vec::with_capacity(n_src);

        for &dp in dst_points {
            match method {
                TransferMethod::Nearest => {
                    let mut best_i = 0usize;
                    let mut best_d2 = f64::INFINITY;
                    for (si, &sp) in src_points.iter().enumerate() {
                        let d2 = dist_sq(dp, sp);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_i = si;
                        }
                    }
                    max_nearest_d2 = max_nearest_d2.max(best_d2);
                    src_indices.push(best_i);
                    weights.push(1.0);
                }
                TransferMethod::InverseDistance { k, power } => {
                    let k_eff = k.min(n_src);
                    scratch.clear();
                    for (si, &sp) in src_points.iter().enumerate() {
                        scratch.push((si, dist_sq(dp, sp)));
                    }
                    if k_eff < n_src {
                        scratch.select_nth_unstable_by(k_eff - 1, |a, b| {
                            a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal)
                        });
                        scratch.truncate(k_eff);
                    }
                    scratch.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(Ordering::Equal));
                    let nearest_d2 = scratch[0].1;
                    max_nearest_d2 = max_nearest_d2.max(nearest_d2);

                    if nearest_d2 <= 1e-28 {
                        // Exact coincidence: reproduce source value identically.
                        src_indices.push(scratch[0].0);
                        weights.push(1.0);
                    } else {
                        let half_p = 0.5 * power;
                        let mut w_sum = 0.0_f64;
                        let start = weights.len();
                        for &(si, d2) in &scratch {
                            let w = d2.powf(-half_p);
                            src_indices.push(si);
                            weights.push(w);
                            w_sum += w;
                        }
                        for w in &mut weights[start..] {
                            *w /= w_sum;
                        }
                    }
                }
                TransferMethod::ShepardRadius { radius, power } => {
                    let r2 = radius * radius;
                    let mut best_i = 0usize;
                    let mut best_d2 = f64::INFINITY;
                    scratch.clear();
                    for (si, &sp) in src_points.iter().enumerate() {
                        let d2 = dist_sq(dp, sp);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_i = si;
                        }
                        if d2 <= r2 {
                            scratch.push((si, d2));
                        }
                    }
                    max_nearest_d2 = max_nearest_d2.max(best_d2);
                    if scratch.is_empty() || best_d2 <= 1e-28 {
                        src_indices.push(best_i);
                        weights.push(1.0);
                    } else {
                        let half_p = 0.5 * power;
                        let mut w_sum = 0.0_f64;
                        let start = weights.len();
                        for &(si, d2) in &scratch {
                            let w = d2.powf(-half_p);
                            src_indices.push(si);
                            weights.push(w);
                            w_sum += w;
                        }
                        for w in &mut weights[start..] {
                            *w /= w_sum;
                        }
                    }
                }
            }
            row_ptrs.push(src_indices.len());
        }

        Ok(Self {
            src_count: n_src,
            dst_count: n_dst,
            method,
            row_ptrs,
            src_indices,
            weights,
            max_nearest_distance: max_nearest_d2.sqrt(),
        })
    }

    pub fn src_count(&self) -> usize {
        self.src_count
    }

    pub fn dst_count(&self) -> usize {
        self.dst_count
    }

    pub fn max_nearest_distance(&self) -> f64 {
        self.max_nearest_distance
    }

    /// Maps an `F64` CPU [`FieldBuffer`] (scalar `[N_src]` or vector/tensor `[N_src, C]`) to the
    /// target point set, returning the mapped [`FieldBuffer`] and conservation/bounds diagnostics.
    pub fn apply(
        &self,
        src_field: &FieldBuffer,
        dst_name: impl Into<String>,
        dst_location: LocationTag,
    ) -> KernelResult<(FieldBuffer, TransferReport)> {
        if src_field.device() != DeviceKind::Cpu {
            return Err(transfer_err(
                ErrorCode::DEVICE_MISMATCH,
                format!(
                    "FieldTransferPlan::apply requires CPU FieldBuffer, got {:?}",
                    src_field.device()
                ),
            ));
        }
        if src_field.meta().dtype != DType::F64 {
            return Err(transfer_err(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "FieldTransferPlan::apply requires F64 FieldBuffer, got {:?}",
                    src_field.meta().dtype
                ),
            ));
        }
        let src_vals = src_field.as_f64_slice()?;
        if src_vals.len() % self.src_count != 0 {
            return Err(transfer_err(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Source field length {} is not a multiple of src_count {}",
                    src_vals.len(),
                    self.src_count
                ),
            ));
        }
        let ncomp = (src_vals.len() / self.src_count).max(1);
        let mut src_min = f64::INFINITY;
        let mut src_max = f64::NEG_INFINITY;
        for &v in src_vals {
            if !v.is_finite() {
                return Err(transfer_err(
                    ErrorCode::NUMERICAL_FAILURE,
                    "Non-finite value in source FieldBuffer during field transfer",
                ));
            }
            src_min = src_min.min(v);
            src_max = src_max.max(v);
        }

        let mut dst_vals = vec![0.0_f64; self.dst_count * ncomp];
        let mut dst_min = f64::INFINITY;
        let mut dst_max = f64::NEG_INFINITY;

        for i in 0..self.dst_count {
            let row_start = self.row_ptrs[i];
            let row_end = self.row_ptrs[i + 1];
            for c in 0..ncomp {
                let mut acc = 0.0_f64;
                for idx in row_start..row_end {
                    let s = self.src_indices[idx];
                    acc += self.weights[idx] * src_vals[s * ncomp + c];
                }
                dst_vals[i * ncomp + c] = acc;
                dst_min = dst_min.min(acc);
                dst_max = dst_max.max(acc);
            }
        }

        let shape = if ncomp == 1 {
            vec![self.dst_count]
        } else {
            vec![self.dst_count, ncomp]
        };
        let out_buf = FieldBuffer::new_f64(
            dst_name,
            shape,
            dst_location,
            src_field.meta().units.clone(),
            dst_vals,
        )?;
        let report = TransferReport {
            src_count: self.src_count,
            dst_count: self.dst_count,
            num_components: ncomp,
            method: self.method,
            max_nearest_distance: self.max_nearest_distance,
            src_min: if src_min.is_finite() { src_min } else { 0.0 },
            src_max: if src_max.is_finite() { src_max } else { 0.0 },
            dst_min: if dst_min.is_finite() { dst_min } else { 0.0 },
            dst_max: if dst_max.is_finite() { dst_max } else { 0.0 },
        };
        Ok((out_buf, report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn field_transfer_preserves_constants_bounds_and_exact_coincidence() {
        let src_pts = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]];
        let dst_pts = vec![[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.25, 0.75, 0.0]];

        let plan = FieldTransferPlan::build(
            &src_pts,
            &dst_pts,
            TransferMethod::InverseDistance { k: 4, power: 2.0 },
        )
        .unwrap();

        // Constant field exact preservation
        let c_buf = FieldBuffer::new_f64(
            "T",
            vec![4],
            LocationTag::new("Cell"),
            Some("K".to_string()),
            vec![350.0; 4],
        )
        .unwrap();
        let (c_out, c_rep) = plan.apply(&c_buf, "T_node", LocationTag::new("Node")).unwrap();
        for &v in c_out.as_f64_slice().unwrap() {
            assert!((v - 350.0).abs() < 1e-12);
        }
        assert_eq!(c_rep.dst_count, 3);

        // Linear field: exact at coincident node & midpoint symmetry
        let l_buf = FieldBuffer::new_f64(
            "T",
            vec![4],
            LocationTag::new("Cell"),
            Some("K".to_string()),
            vec![100.0, 200.0, 100.0, 200.0],
        )
        .unwrap();
        let (l_out, l_rep) = plan.apply(&l_buf, "T_node", LocationTag::new("Node")).unwrap();
        let vals = l_out.as_f64_slice().unwrap();
        assert!((vals[0] - 100.0).abs() < 1e-12);
        assert!((vals[1] - 150.0).abs() < 1e-12);
        assert!(l_rep.dst_min >= l_rep.src_min - 1e-12);
        assert!(l_rep.dst_max <= l_rep.src_max + 1e-12);
    }
}
