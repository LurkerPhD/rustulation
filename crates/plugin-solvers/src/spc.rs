//! Single-Point Constraint (SPC) Dirichlet DOF elimination pass (`constraint.elimination`).
//!
//! Eliminates constrained DOFs `u_c = g` (both zero and non-zero) from `ReducedSystem`:
//!
//! ```text
//! K_ff u_f = f_f - K_fc g
//! ```
//!
//! Preserves symmetry, SPD structure, and `MatrixStorage` (`SymmetricLower`, `SymmetricUpper`,
//! or `General`) while leaving `PhysicalSystem` completely untouched so exact reactions
//! `r = K_orig * u - f_orig` (or `f_int(u) - f_ext`) are never corrupted (§4.3).

use std::collections::BTreeSet;

use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::pass::{VersionChain, VersionLayer};
use kernel::plugin::{
    CommSideEffect, PluginDescriptor, PluginLifecycle, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use kits::variational::case::{ConstraintRowKind, ConstraintSet};
use kits::variational::dof::DofLayout;
use kits::variational::system::{
    ReducedSystem, SystemPass, SystemSolution, UndoPayload, UndoToken,
};

/// Canonical plugin identifier for SPC Dirichlet elimination.
pub const CONSTRAINT_ELIMINATION_ID: &str = "constraint.elimination";

/// Canonical plugin slot name for constraint passes.
pub const CONSTRAINT_PASS_SLOT: &str = "constraint_pass";

/// Tolerance for deduplicating identical prescribed values on the same DOF.
const DUPLICATE_PRESCRIBED_TOL: f64 = 1e-15;

/// Returns the static `PluginDescriptor` for `constraint.elimination` per §3.1.
pub fn spc_elimination_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        CONSTRAINT_ELIMINATION_ID,
        CONSTRAINT_PASS_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Single-Point Constraint (SPC) Dirichlet DOF elimination pass preserving symmetry and SPD (K_ff u_f = f_f - K_fc g)",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "prescribed_dofs": {
                "type": "array",
                "description": "List of (dof_index, prescribed_value) Dirichlet constraints"
            }
        },
        "additionalProperties": false
    });
    desc.provides = vec![
        CONSTRAINT_PASS_SLOT.to_string(),
        CONSTRAINT_ELIMINATION_ID.to_string(),
    ];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from([
        "reduced_system".to_string(),
        "constraints".to_string(),
    ]);
    desc.write_slots = BTreeSet::from([
        "reduced_system".to_string(),
        "recovery_stack".to_string(),
    ]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Bidirectional `SystemPass` implementing exact Dirichlet DOF elimination (`u_c = g`).
///
/// Supports both homogeneous (`g = 0`) and inhomogeneous (`g != 0`) prescribed
/// displacements while keeping the physical-space system untouched for exact
/// reaction recovery.
#[derive(Debug, Clone, PartialEq)]
pub struct SpcEliminationPass {
    /// Sorted, deduplicated `(full_dof_index, prescribed_value)` entries.
    prescribed: Vec<(usize, f64)>,
}

impl SpcEliminationPass {
    /// Constructs a validated `SpcEliminationPass` from `(dof_index, prescribed_value)` pairs.
    ///
    /// Rejects non-finite values and conflicting duplicate constraints on the same DOF.
    /// Identical duplicate constraints on the same DOF (e.g. overlapping boundary sets)
    /// are deduplicated deterministically.
    pub fn try_new(mut prescribed: Vec<(usize, f64)>) -> KernelResult<Self> {
        for &(dof, val) in &prescribed {
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!(
                        "Non-finite prescribed displacement ({}) at DOF {}",
                        val, dof
                    ),
                )
                .with_context_usize("dof", dof));
            }
        }

        prescribed.sort_by_key(|&(dof, _)| dof);

        let mut deduped: Vec<(usize, f64)> = Vec::with_capacity(prescribed.len());
        for (dof, val) in prescribed {
            if let Some(&(prev_dof, prev_val)) = deduped.last() {
                if prev_dof == dof {
                    let scale = 1.0 + prev_val.abs().max(val.abs());
                    if (prev_val - val).abs() > DUPLICATE_PRESCRIBED_TOL * scale {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::SingularConstraint,
                            format!(
                                "Conflicting prescribed displacements on DOF {}: {} vs {}",
                                dof, prev_val, val
                            ),
                        )
                        .with_context_usize("dof", dof)
                        .with_context_f64("value_a", prev_val)
                        .with_context_f64("value_b", val));
                    }
                    continue;
                }
            }
            deduped.push((dof, val));
        }

        Ok(Self {
            prescribed: deduped,
        })
    }

    /// Builds an `SpcEliminationPass` from a `ConstraintSet` and `DofLayout`.
    ///
    /// Only single-term `ConstraintRowKind::Support` rows (`coeff * u_dof = rhs`) are accepted.
    /// Multi-term or `InternalMpc` rows return `CAPABILITY_MISMATCH`.
    pub fn from_constraint_set(cset: &ConstraintSet, layout: &DofLayout) -> KernelResult<Self> {
        let mut prescribed = Vec::with_capacity(cset.rows.len());
        for row in &cset.rows {
            if row.kind != ConstraintRowKind::Support || row.terms.len() != 1 {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::CAPABILITY_MISMATCH,
                    format!(
                        "constraint.elimination supports single-term Support rows only; row {:?} has kind {:?} with {} term(s)",
                        row.id,
                        row.kind,
                        row.terms.len()
                    ),
                )
                .with_context_u64("constraint_id", u64::from(row.id.0))
                .with_context_usize("term_count", row.terms.len()));
            }
            let term = row.terms[0];
            if !term.coeff.is_finite() || !row.rhs.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!(
                        "Non-finite coefficient or RHS in SPC row {:?}",
                        row.id
                    ),
                )
                .with_context_u64("constraint_id", u64::from(row.id.0)));
            }
            if term.coeff == 0.0 {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::SingularConstraint,
                    format!("Zero coefficient in SPC row {:?}", row.id),
                )
                .with_context_u64("constraint_id", u64::from(row.id.0)));
            }
            let dof_idx = layout.node_dof(term.node, term.dof).ok_or_else(|| {
                domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "SPC row {:?} references inactive DOF ({:?}, {:?})",
                        row.id, term.node, term.dof
                    ),
                )
                .with_context_u64("constraint_id", u64::from(row.id.0))
            })?;
            let g = row.rhs / term.coeff;
            if !g.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("Prescribed value rhs/coeff overflowed in SPC row {:?}", row.id),
                ));
            }
            prescribed.push((dof_idx, g));
        }
        Self::try_new(prescribed)
    }

    /// Builds an `SpcEliminationPass` from a support constraint matrix `C_s u = g_s`.
    ///
    /// Each row of `C_s` must have exactly one non-zero entry (single-point constraint).
    pub fn from_support_matrix(c_s: &CscMatrix, g_s: &[f64]) -> KernelResult<Self> {
        if c_s.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!(
                    "SpcEliminationPass supports CPU only, got {:?}",
                    c_s.device()
                ),
            ));
        }
        if c_s.nrows() != g_s.len() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "Support RHS length {} does not match C_s.nrows() {}",
                    g_s.len(),
                    c_s.nrows()
                ),
            ));
        }
        if c_s.storage() != MatrixStorage::General {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_SPARSE_MATRIX,
                format!(
                    "Support constraint matrix C_s must use General storage, got {:?}",
                    c_s.storage()
                ),
            ));
        }

        let mut row_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); c_s.nrows()];
        for col in 0..c_s.ncols() {
            for idx in c_s.col_ptrs()[col]..c_s.col_ptrs()[col + 1] {
                let row = c_s.row_indices()[idx];
                let val = c_s.values()[idx];
                if !val.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("Non-finite entry in C_s at ({}, {})", row, col),
                    ));
                }
                if val != 0.0 {
                    row_entries[row].push((col, val));
                }
            }
        }

        let mut prescribed = Vec::with_capacity(c_s.nrows());
        for (row, entries) in row_entries.into_iter().enumerate() {
            let rhs = g_s[row];
            if !rhs.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite support RHS at row {}", row),
                ));
            }
            match entries.as_slice() {
                [] => {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::SingularConstraint,
                        format!("Empty/zero constraint row {} in C_s", row),
                    )
                    .with_context_usize("row", row));
                }
                &[(col, coeff)] => {
                    let g = rhs / coeff;
                    if !g.is_finite() {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::NonFiniteValue,
                            format!("Prescribed value overflow at C_s row {}", row),
                        ));
                    }
                    prescribed.push((col, g));
                }
                _ => {
                    return Err(DiagnosticError::new(
                        ErrorDomain::PLUGIN,
                        ErrorCode::CAPABILITY_MISMATCH,
                        format!(
                            "Row {} of C_s has {} non-zero terms; constraint.elimination supports single-point constraints only",
                            row,
                            entries.len()
                        ),
                    )
                    .with_context_usize("row", row));
                }
            }
        }
        Self::try_new(prescribed)
    }

    /// Returns the sorted, deduplicated `(full_dof_index, prescribed_value)` entries.
    pub fn prescribed(&self) -> &[(usize, f64)] {
        &self.prescribed
    }

    /// Returns the plugin descriptor for `constraint.elimination`.
    pub fn descriptor(&self) -> PluginDescriptor {
        spc_elimination_descriptor()
    }

    /// Transforms only the RHS (`f_f - K_fc g`) for an additional load case (`SUBCASE`)
    /// sharing the same stiffness matrix `k_orig` and constrained DOF indices as `base_token`.
    ///
    /// Preserves `topology / dof_layout / pattern / numeric / solver_config` versions from
    /// `base_token.after_versions` and bumps only `rhs`, enabling factorization reuse across
    /// multiple subcases per §3.3 while issuing an independent subcase-stamped `UndoToken`.
    pub fn transform_rhs_only(
        &self,
        k_orig: &CscMatrix,
        f_orig: &[f64],
        base_token: &UndoToken,
        subcase_id: u32,
        physical_versions: VersionChain,
    ) -> KernelResult<(Vec<f64>, UndoToken)> {
        if base_token.pass_id != self.id() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "Expected base UndoToken from '{}', got '{}'",
                    self.id(),
                    base_token.pass_id
                ),
            ));
        }
        let (full_dim, free_to_full, base_prescribed) = match &base_token.payload {
            UndoPayload::DofElimination {
                full_dim,
                free_to_full,
                prescribed,
            } => (*full_dim, free_to_full, prescribed),
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "Base UndoToken does not carry DofElimination payload",
                ));
            }
        };

        if k_orig.nrows() != full_dim || k_orig.ncols() != full_dim || f_orig.len() != full_dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "Dimension mismatch in transform_rhs_only: expected {}, got K {}x{} and f len {}",
                    full_dim,
                    k_orig.nrows(),
                    k_orig.ncols(),
                    f_orig.len()
                ),
            ));
        }

        if k_orig.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!(
                    "SpcEliminationPass supports CPU only, got {:?}",
                    k_orig.device()
                ),
            ));
        }
        if !base_token
            .before_versions
            .is_layer_compatible(&physical_versions, VersionLayer::Numeric)
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PASS,
                ErrorCode::VERSION_MISMATCH,
                "transform_rhs_only requires matching Topology/DofLayout/Pattern/Numeric versions (only RHS may change)",
            ));
        }

        // Constrained DOF index set MUST match `base_token` for K_ff factorization reuse.
        if self.prescribed.len() != base_prescribed.len()
            || self
                .prescribed
                .iter()
                .zip(base_prescribed.iter())
                .any(|((d1, _), (d2, _))| d1 != d2)
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PASS,
                ErrorCode::VERSION_MISMATCH,
                "Constrained DOF index set differs from base_token; full SpcEliminationPass::forward required",
            ));
        }

        validate_finite_matrix_and_rhs(k_orig, f_orig)?;

        let (full_to_free, prescribed_map) = build_dof_maps(full_dim, &self.prescribed)?;
        let rhs_f = compute_reduced_rhs(k_orig, f_orig, free_to_full, &full_to_free, &prescribed_map)?;

        let after_versions = base_token.after_versions.bump_rhs_only();
        let token = UndoToken {
            pass_id: self.id().to_string(),
            before_versions: physical_versions,
            after_versions,
            subcase_id,
            payload: UndoPayload::DofElimination {
                full_dim,
                free_to_full: free_to_full.clone(),
                prescribed: self.prescribed.clone(),
            },
        };
        Ok((rhs_f, token))
    }
}

fn validate_finite_matrix_and_rhs(matrix: &CscMatrix, rhs: &[f64]) -> KernelResult<()> {
    if let Some((idx, &v)) = matrix.values().iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("Non-finite matrix entry ({}) at CSC value index {}", v, idx),
        )
        .with_context_usize("csc_value_index", idx));
    }
    if let Some((idx, &v)) = rhs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("Non-finite RHS entry ({}) at DOF {}", v, idx),
        )
        .with_context_usize("dof", idx));
    }
    Ok(())
}

fn build_dof_maps(
    n_full: usize,
    prescribed: &[(usize, f64)],
) -> KernelResult<(Vec<Option<usize>>, Vec<Option<f64>>)> {
    let mut prescribed_map = vec![None; n_full];
    for &(dof, val) in prescribed {
        if dof >= n_full {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "Prescribed DOF index {} out of bounds for system dimension {}",
                    dof, n_full
                ),
            )
            .with_context_usize("dof", dof)
            .with_context_usize("full_dim", n_full));
        }
        prescribed_map[dof] = Some(val);
    }

    let mut full_to_free = vec![None; n_full];
    let mut free_idx = 0usize;
    for dof in 0..n_full {
        if prescribed_map[dof].is_none() {
            full_to_free[dof] = Some(free_idx);
            free_idx += 1;
        }
    }
    Ok((full_to_free, prescribed_map))
}

fn compute_reduced_rhs(
    matrix: &CscMatrix,
    rhs: &[f64],
    free_to_full: &[usize],
    full_to_free: &[Option<usize>],
    prescribed_map: &[Option<f64>],
) -> KernelResult<Vec<f64>> {
    let n_full = matrix.nrows();
    let storage = matrix.storage();
    let col_ptrs = matrix.col_ptrs();
    let row_indices = matrix.row_indices();
    let values = matrix.values();

    let mut rhs_f: Vec<f64> = free_to_full.iter().map(|&d| rhs[d]).collect();

    for j in 0..n_full {
        let start = col_ptrs[j];
        let end = col_ptrs[j + 1];
        if let Some(fc) = full_to_free[j] {
            if storage != MatrixStorage::General {
                for idx in start..end {
                    let r = row_indices[idx];
                    if r != j {
                        if let Some(g_r) = prescribed_map[r] {
                            if g_r != 0.0 {
                                rhs_f[fc] -= values[idx] * g_r;
                            }
                        }
                    }
                }
            }
        } else if let Some(g_j) = prescribed_map[j] {
            if g_j != 0.0 {
                for idx in start..end {
                    let r = row_indices[idx];
                    if let Some(fr) = full_to_free[r] {
                        rhs_f[fr] -= values[idx] * g_j;
                    }
                }
            }
        }
    }

    if let Some((idx, &v)) = rhs_f.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!(
                "Non-finite reduced RHS entry ({}) at free DOF {} after K_fc * g subtraction",
                v, idx
            ),
        )
        .with_context_usize("free_dof", idx));
    }

    Ok(rhs_f)
}

impl SystemPass for SpcEliminationPass {
    fn id(&self) -> &str {
        CONSTRAINT_ELIMINATION_ID
    }

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
        if sys.matrix.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!(
                    "SpcEliminationPass supports CPU only, got {:?}",
                    sys.matrix.device()
                ),
            ));
        }
        if sys.properties.device != sys.matrix.device() {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::DEVICE_MISMATCH,
                format!(
                    "ReducedSystem properties device {:?} does not match matrix device {:?}",
                    sys.properties.device,
                    sys.matrix.device()
                ),
            ));
        }

        let n_full = sys.matrix.nrows();
        if sys.matrix.ncols() != n_full {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INVALID_SPARSE_MATRIX,
                format!(
                    "SpcEliminationPass requires a square stiffness matrix, got {}x{}",
                    n_full,
                    sys.matrix.ncols()
                ),
            ));
        }
        if sys.rhs.len() != n_full || sys.active_dof_count != n_full {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "Inconsistent ReducedSystem dimensions: matrix {}x{}, rhs len {}, active_dof_count {}",
                    n_full,
                    sys.matrix.ncols(),
                    sys.rhs.len(),
                    sys.active_dof_count
                ),
            ));
        }

        validate_finite_matrix_and_rhs(&sys.matrix, &sys.rhs)?;

        let (full_to_free, prescribed_map) = build_dof_maps(n_full, &self.prescribed)?;
        let n_free = n_full - self.prescribed.len();
        let mut free_to_full = Vec::with_capacity(n_free);
        for (dof, entry) in full_to_free.iter().enumerate() {
            if entry.is_some() {
                free_to_full.push(dof);
            }
        }

        let storage = sys.matrix.storage();
        let col_ptrs = sys.matrix.col_ptrs();
        let row_indices = sys.matrix.row_indices();
        let values = sys.matrix.values();

        let mut new_col_ptrs = Vec::with_capacity(n_free + 1);
        new_col_ptrs.push(0usize);
        let mut new_row_indices = Vec::new();
        let mut new_values = Vec::new();
        let mut rhs_f: Vec<f64> = free_to_full.iter().map(|&d| sys.rhs[d]).collect();

        // Single O(nnz) CSC pass extracting K_ff (preserving strict row ordering and storage
        // triangle) and accumulating rhs_f = f_f - K_fc * g without double-counting.
        for j in 0..n_full {
            let start = col_ptrs[j];
            let end = col_ptrs[j + 1];
            if let Some(fc) = full_to_free[j] {
                for idx in start..end {
                    let r = row_indices[idx];
                    let v = values[idx];
                    if let Some(fr) = full_to_free[r] {
                        new_row_indices.push(fr);
                        new_values.push(v);
                    } else if let Some(g_r) = prescribed_map[r] {
                        // In half-triangle symmetric storage, entry (r, j) with r != j also
                        // represents K_{j, r} = v acting on free row j (index fc).
                        if storage != MatrixStorage::General && r != j && g_r != 0.0 {
                            rhs_f[fc] -= v * g_r;
                        }
                    }
                }
                new_col_ptrs.push(new_row_indices.len());
            } else if let Some(g_j) = prescribed_map[j] {
                if g_j != 0.0 {
                    for idx in start..end {
                        let r = row_indices[idx];
                        if let Some(fr) = full_to_free[r] {
                            rhs_f[fr] -= values[idx] * g_j;
                        }
                    }
                }
            }
        }

        if let Some((idx, &v)) = rhs_f.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!(
                    "Non-finite reduced RHS entry ({}) at free DOF {} after K_fc * g subtraction",
                    v, idx
                ),
            )
            .with_context_usize("free_dof", idx));
        }

        let k_ff = CscMatrix::try_new(
            n_free,
            n_free,
            storage,
            sys.matrix.device(),
            new_col_ptrs,
            new_row_indices,
            new_values,
        )?;

        let before_versions = sys.versions;
        let after_versions = if self.prescribed.is_empty() {
            before_versions
        } else {
            // Eliminating DOFs changes active DOF layout, pattern, numeric matrix, and RHS (§3.3).
            before_versions.bump_dof_layout().bump_rhs_only()
        };

        let mut properties = sys.properties;
        properties.dim = Some((n_free, n_free));
        properties.storage = storage;

        let reduced = ReducedSystem {
            versions: after_versions,
            subcase_id: sys.subcase_id,
            matrix: k_ff,
            rhs: rhs_f,
            properties,
            active_dof_count: n_free,
        };

        let token = UndoToken {
            pass_id: self.id().to_string(),
            before_versions,
            after_versions,
            subcase_id: sys.subcase_id,
            payload: UndoPayload::DofElimination {
                full_dim: n_full,
                free_to_full,
                prescribed: self.prescribed.clone(),
            },
        };

        Ok((reduced, token))
    }

    fn backward(&self, sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution> {
        if token.pass_id != self.id() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "UndoToken pass_id '{}' does not match '{}'",
                    token.pass_id,
                    self.id()
                ),
            ));
        }
        if sol.subcase_id != token.subcase_id {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "UndoToken belongs to subcase {}, cannot recover subcase {}",
                    token.subcase_id, sol.subcase_id
                ),
            ));
        }
        if sol.versions.topology != token.after_versions.topology
            || sol.versions.dof_layout != token.after_versions.dof_layout
            || sol.versions.pattern != token.after_versions.pattern
            || sol.versions.numeric != token.after_versions.numeric
            || sol.versions.rhs != token.after_versions.rhs
        {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "UndoToken version mismatch in '{}': expected dof_layout {:?}/numeric {:?}/rhs {:?}, got {:?}/{:?}/{:?}",
                    self.id(),
                    token.after_versions.dof_layout.id,
                    token.after_versions.numeric.id,
                    token.after_versions.rhs.id,
                    sol.versions.dof_layout.id,
                    sol.versions.numeric.id,
                    sol.versions.rhs.id
                ),
            ));
        }

        let (full_dim, free_to_full, prescribed) = match &token.payload {
            UndoPayload::DofElimination {
                full_dim,
                free_to_full,
                prescribed,
            } => (*full_dim, free_to_full, prescribed),
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    format!(
                        "UndoToken for '{}' does not contain DofElimination payload",
                        self.id()
                    ),
                ));
            }
        };

        if sol.u.len() != free_to_full.len() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "Reduced solution length {} does not match free DOF count {}",
                    sol.u.len(),
                    free_to_full.len()
                ),
            ));
        }
        if free_to_full.len() + prescribed.len() != full_dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "Corrupted DofElimination token: {} free + {} prescribed != full_dim {}",
                    free_to_full.len(),
                    prescribed.len(),
                    full_dim
                ),
            ));
        }

        if let Some((idx, &val)) = sol.u.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                format!(
                    "Non-finite reduced solution entry ({}) at free index {}",
                    val, idx
                ),
            )
            .with_context_usize("free_index", idx));
        }

        let mut u_full = vec![0.0; full_dim];
        let mut assigned = vec![false; full_dim];

        for (&val, &full_idx) in sol.u.iter().zip(free_to_full.iter()) {
            if full_idx >= full_dim || assigned[full_idx] {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    format!("Invalid or duplicate free DOF mapping index {}", full_idx),
                ));
            }
            u_full[full_idx] = val;
            assigned[full_idx] = true;
        }

        for &(full_idx, g) in prescribed {
            if !g.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite prescribed value ({}) at DOF {}", g, full_idx),
                ));
            }
            if full_idx >= full_dim || assigned[full_idx] {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    format!(
                        "Invalid or overlapping prescribed DOF mapping index {}",
                        full_idx
                    ),
                ));
            }
            u_full[full_idx] = g;
            assigned[full_idx] = true;
        }

        if !assigned.iter().all(|&a| a) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                "Incomplete DofElimination token: not all physical DOFs were restored",
            ));
        }

        Ok(SystemSolution {
            versions: token.before_versions,
            subcase_id: sol.subcase_id,
            u: u_full,
            lambda_support: sol.lambda_support,
            lambda_mpc: sol.lambda_mpc,
        })
    }
}
