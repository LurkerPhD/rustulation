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
use std::sync::Arc;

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
            let dof_idx = match layout.node_dof(term.node, term.dof) {
                Some(idx) => idx,
                None if row.rhs == 0.0 => continue,
                None => {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "SPC row {:?} references inactive DOF ({:?}, {:?}) with non-zero RHS {}",
                            row.id, term.node, term.dof, row.rhs
                        ),
                    )
                    .with_context_u64("constraint_id", u64::from(row.id.0)));
                }
            };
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

    /// Extracts the free-DOF principal submatrix `A_ff` of a secondary matrix `A` (such as
    /// mass `M` or geometric stiffness `K_g`) matching the elimination recorded in `token`.
    pub fn transform_matrix(
        &self,
        matrix: &CscMatrix,
        token: &UndoToken,
    ) -> KernelResult<CscMatrix> {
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
        let (full_dim, free_to_full) = match &token.payload {
            UndoPayload::DofElimination {
                full_dim,
                free_to_full,
                ..
            } => (*full_dim, free_to_full),
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken does not carry DofElimination payload",
                ));
            }
        };
        if matrix.nrows() != full_dim || matrix.ncols() != full_dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "SpcEliminationPass::transform_matrix dimension mismatch: {}x{}, expected {}x{}",
                    matrix.nrows(),
                    matrix.ncols(),
                    full_dim,
                    full_dim
                ),
            ));
        }
        let n_free = free_to_full.len();
        if n_free == full_dim {
            return Ok(matrix.clone());
        }
        let mut full_to_free = vec![None; full_dim];
        for (f_idx, &full_idx) in free_to_full.iter().enumerate() {
            full_to_free[full_idx] = Some(f_idx);
        }
        let storage = matrix.storage();
        let mut new_col_ptrs = Vec::with_capacity(n_free + 1);
        new_col_ptrs.push(0usize);
        let mut new_row_indices = Vec::new();
        let mut new_values = Vec::new();
        for j in 0..full_dim {
            if full_to_free[j].is_some() {
                for idx in matrix.col_ptrs()[j]..matrix.col_ptrs()[j + 1] {
                    let r = matrix.row_indices()[idx];
                    if let Some(fr) = full_to_free[r] {
                        new_row_indices.push(fr);
                        new_values.push(matrix.values()[idx]);
                    }
                }
                new_col_ptrs.push(new_row_indices.len());
            }
        }
        CscMatrix::try_new(
            n_free,
            n_free,
            storage,
            matrix.device(),
            new_col_ptrs,
            new_row_indices,
            new_values,
        )
    }

    /// Extracts the free-DOF subvector `v_f` of a full-space vector `v` matching the
    /// homogeneous elimination recorded in `token`.
    pub fn transform_vector(&self, v: &[f64], token: &UndoToken) -> KernelResult<Vec<f64>> {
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
        let (full_dim, free_to_full) = match &token.payload {
            UndoPayload::DofElimination {
                full_dim,
                free_to_full,
                ..
            } => (*full_dim, free_to_full),
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in SpcEliminationPass::transform_vector",
                ));
            }
        };
        if v.len() != full_dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "SpcEliminationPass::transform_vector length mismatch: {}, expected {}",
                    v.len(),
                    full_dim
                ),
            ));
        }
        Ok(free_to_full.iter().map(|&idx| v[idx]).collect())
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

/// Canonical plugin identifier for general SPC + MPC/RBE2 master-slave elimination.
pub const CONSTRAINT_ELIMINATION_MPC_ID: &str = "constraint.elimination_mpc";

/// Returns the static `PluginDescriptor` for `constraint.elimination_mpc` per §3.1.
pub fn elimination_mpc_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        CONSTRAINT_ELIMINATION_MPC_ID,
        CONSTRAINT_PASS_SLOT,
        env!("CARGO_PKG_VERSION"),
        "General linear constraint elimination pass (SPC + MPC/RBE2 master-slave static condensation preserving symmetry and SPD)",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "pivot_tol": { "type": "number", "minimum": 0.0, "default": 1e-12 }
        },
        "additionalProperties": false
    });
    desc.provides = vec![
        CONSTRAINT_PASS_SLOT.to_string(),
        CONSTRAINT_ELIMINATION_MPC_ID.to_string(),
    ];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string(), "constraints".to_string()]);
    desc.write_slots = BTreeSet::from([
        "reduced_system".to_string(),
        "recovery_stack".to_string(),
    ]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

#[derive(Debug, Clone)]
struct EliminationMpcUndo {
    full_dim: usize,
    master_dim: usize,
    support_rows: usize,
    mpc_rows: usize,
    /// Full-space map `u_i = sum_{(m, coeff) in p_rows[i]} coeff * u_master[m] + u0[i]`.
    p_rows: Vec<Vec<(usize, f64)>>,
    u0: Vec<f64>,
    /// Pivot (slave) DOF columns in full space (length `m = support_rows + mpc_rows`).
    slave_cols: Vec<usize>,
    /// Sparse rows of `W = C_S^{-1}` (length `m`), where row `k` stores `(orig_row, W[k, orig_row])`
    /// for exact multiplier recovery `lambda = -W^T r_S` in `O(nnz(W))` time and memory.
    c_s_inv_rows: Vec<Vec<(usize, f64)>>,
}

/// General linear constraint elimination pass handling arbitrary SPC + MPC / RBE2 equations
/// `C u = g` via master-slave static condensation (`u = P_full u_M + u_0`).
///
/// Produces `K_red = P_full^T K P_full` and `f_red = P_full^T (f - K u_0)`, preserving
/// symmetry, SPD structure, and `MatrixStorage`, while leaving `PhysicalSystem` untouched.
/// Rejects duplicate or linearly dependent constraint rows with `DomainErrorCode::SingularConstraint`
/// and supports exact multiplier recovery (`lambda_support`, `lambda_mpc`) for `R_s = r - q_m`.
#[derive(Debug, Clone)]
pub struct EliminationConstraintPass {
    support: Option<(CscMatrix, Vec<f64>)>,
    mpc: Option<(CscMatrix, Vec<f64>)>,
    pivot_tol: f64,
}

impl EliminationConstraintPass {
    /// Constructs a validated general elimination pass from optional support (`C_s u = g_s`)
    /// and internal MPC (`C_m u = g_m`) blocks.
    pub fn try_new(
        support: Option<(CscMatrix, Vec<f64>)>,
        mpc: Option<(CscMatrix, Vec<f64>)>,
    ) -> KernelResult<Self> {
        Self::with_pivot_tol(support, mpc, 1e-12)
    }

    /// Constructs a validated general elimination pass with an explicit rank-deficiency tolerance.
    pub fn with_pivot_tol(
        support: Option<(CscMatrix, Vec<f64>)>,
        mpc: Option<(CscMatrix, Vec<f64>)>,
        pivot_tol: f64,
    ) -> KernelResult<Self> {
        if !pivot_tol.is_finite() || pivot_tol < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("pivot_tol must be finite and non-negative, got {}", pivot_tol),
            ));
        }
        for block in [&support, &mpc].into_iter().flatten() {
            let (c, g) = block;
            if c.device() != DeviceKind::Cpu {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::UNSUPPORTED_DEVICE,
                    format!("Constraint matrix supports CPU only, got {:?}", c.device()),
                ));
            }
            if c.storage() != MatrixStorage::General {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::INVALID_SPARSE_MATRIX,
                    format!(
                        "Constraint matrix C must use General storage, got {:?}",
                        c.storage()
                    ),
                ));
            }
            if c.nrows() != g.len() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Constraint RHS length {} != C.nrows() {}", g.len(), c.nrows()),
                ));
            }
            if c.values().iter().any(|v| !v.is_finite()) || g.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    "Non-finite entry in constraint matrix C or RHS g",
                ));
            }
        }
        if let (Some((cs, _)), Some((cm, _))) = (&support, &mpc) {
            if cs.ncols() != cm.ncols() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "Support constraint ncols {} != MPC constraint ncols {}",
                        cs.ncols(),
                        cm.ncols()
                    ),
                ));
            }
        }
        Ok(Self {
            support,
            mpc,
            pivot_tol,
        })
    }

    /// Builds an `EliminationConstraintPass` directly from a `ConstraintSet` and `DofLayout`,
    /// separating `Support` (`C_s`) and `InternalMpc` (`C_m`) rows automatically.
    pub fn from_constraint_set(cset: &ConstraintSet, layout: &DofLayout) -> KernelResult<Self> {
        let n = layout.num_dofs();
        let mut s_triplets = Vec::new();
        let mut g_s = Vec::new();
        let mut m_triplets = Vec::new();
        let mut g_m = Vec::new();
        // Deduplicate identical single-term Support SPCs on the same DOF (matching
        // `SpcEliminationPass::try_new`: overlapping boundary sets are legal in NASTRAN, while
        // conflicting values on the same DOF are rejected with `SingularConstraint`).
        let mut seen_single_spc: std::collections::HashMap<usize, f64> =
            std::collections::HashMap::new();

        for row in &cset.rows {
            if !row.rhs.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite RHS in constraint row {:?}", row.id),
                ));
            }
            if row.terms.is_empty() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::SingularConstraint,
                    format!("Empty constraint row {:?}", row.id),
                ));
            }
            if row.kind == ConstraintRowKind::Support && row.terms.len() == 1 {
                let term = row.terms[0];
                if !term.coeff.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("Non-finite coefficient in constraint row {:?}", row.id),
                    ));
                }
                if term.coeff == 0.0 {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::SingularConstraint,
                        format!("Zero coefficient in constraint row {:?}", row.id),
                    ));
                }
                match layout.node_dof(term.node, term.dof) {
                    Some(dof_idx) => {
                        let g_val = row.rhs / term.coeff;
                        if !g_val.is_finite() {
                            return Err(domain_error(
                                DOMAIN_VARIATIONAL,
                                DomainErrorCode::NonFiniteValue,
                                format!("Prescribed value overflow in constraint row {:?}", row.id),
                            ));
                        }
                        if let Some(&prev_val) = seen_single_spc.get(&dof_idx) {
                            let scale = 1.0 + prev_val.abs().max(g_val.abs());
                            if (prev_val - g_val).abs() > DUPLICATE_PRESCRIBED_TOL * scale {
                                return Err(domain_error(
                                    DOMAIN_VARIATIONAL,
                                    DomainErrorCode::SingularConstraint,
                                    format!(
                                        "Conflicting prescribed displacements on DOF {}: {} vs {}",
                                        dof_idx, prev_val, g_val
                                    ),
                                )
                                .with_context_usize("dof", dof_idx)
                                .with_context_f64("value_a", prev_val)
                                .with_context_f64("value_b", g_val));
                            }
                            continue;
                        }
                        seen_single_spc.insert(dof_idx, g_val);
                        let r_idx = g_s.len();
                        s_triplets.push((r_idx, dof_idx, term.coeff));
                        g_s.push(row.rhs);
                    }
                    None if row.rhs == 0.0 => continue,
                    None => {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidTopology,
                            format!(
                                "Constraint row {:?} references inactive DOF ({:?}, {:?}) with non-zero RHS {}",
                                row.id, term.node, term.dof, row.rhs
                            ),
                        ));
                    }
                }
                continue;
            }
            let (triplets, g_vec) = match row.kind {
                ConstraintRowKind::Support => (&mut s_triplets, &mut g_s),
                ConstraintRowKind::InternalMpc => (&mut m_triplets, &mut g_m),
            };
            let r_idx = g_vec.len();
            for term in &row.terms {
                if !term.coeff.is_finite() {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::NonFiniteValue,
                        format!("Non-finite coefficient in constraint row {:?}", row.id),
                    ));
                }
                let dof_idx = layout.node_dof(term.node, term.dof).ok_or_else(|| {
                    domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!(
                            "Constraint row {:?} references inactive DOF ({:?}, {:?})",
                            row.id, term.node, term.dof
                        ),
                    )
                })?;
                triplets.push((r_idx, dof_idx, term.coeff));
            }
            g_vec.push(row.rhs);
        }

        let support = if g_s.is_empty() {
            None
        } else {
            let c_s = CscMatrix::from_triplets(g_s.len(), n, MatrixStorage::General, &s_triplets)?;
            Some((c_s, g_s))
        };
        let mpc = if g_m.is_empty() {
            None
        } else {
            let c_m = CscMatrix::from_triplets(g_m.len(), n, MatrixStorage::General, &m_triplets)?;
            Some((c_m, g_m))
        };
        Self::try_new(support, mpc)
    }

    /// Returns the plugin descriptor for `constraint.elimination_mpc`.
    pub fn descriptor(&self) -> PluginDescriptor {
        elimination_mpc_descriptor()
    }

    /// Returns the support constraint block `(C_s, g_s)`, if any.
    pub fn support_constraints(&self) -> Option<&(CscMatrix, Vec<f64>)> {
        self.support.as_ref()
    }

    /// Returns the internal MPC constraint block `(C_m, g_m)`, if any.
    pub fn mpc_constraints(&self) -> Option<&(CscMatrix, Vec<f64>)> {
        self.mpc.as_ref()
    }

    /// Recovers exact Lagrange multipliers `(lambda_support, lambda_mpc)` from the physical-space
    /// residual `r = f_int(u) - f_ext` using the §4.3 convention `f_int - f_ext + C^T lambda = 0`.
    ///
    /// Uses `lambda = -C_S^{-T} r_S` on the slave pivot DOFs `S`, allowing callers to compute
    /// exact support reactions `R_s = r - q_m = r + C_m^T lambda_m` via `compute_support_reactions`.
    pub fn recover_multipliers(
        &self,
        f_int: &[f64],
        f_ext: &[f64],
        token: &UndoToken,
    ) -> KernelResult<(Option<Vec<f64>>, Option<Vec<f64>>)> {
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
        let undo = extract_mpc_undo(token)?;
        if f_int.len() != undo.full_dim || f_ext.len() != undo.full_dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "f_int ({}) / f_ext ({}) length does not match full_dim {}",
                    f_int.len(),
                    f_ext.len(),
                    undo.full_dim
                ),
            ));
        }
        if f_int.iter().any(|v| !v.is_finite()) || f_ext.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite f_int or f_ext in recover_multipliers",
            ));
        }

        let m = undo.support_rows + undo.mpc_rows;
        if m == 0 {
            return Ok((None, None));
        }
        let r_slave: Vec<f64> = undo
            .slave_cols
            .iter()
            .map(|&s| f_int[s] - f_ext[s])
            .collect();

        // lambda = -W^T * r_slave, where W = C_S^{-1} (stored row-sparse in `c_s_inv_rows`).
        let mut lambda = vec![0.0; m];
        for (k, &rk) in r_slave.iter().enumerate() {
            if rk == 0.0 {
                continue;
            }
            for &(orig_r, w_val) in &undo.c_s_inv_rows[k] {
                lambda[orig_r] -= w_val * rk;
            }
        }

        let lambda_support = if undo.support_rows > 0 {
            Some(lambda[..undo.support_rows].to_vec())
        } else {
            None
        };
        let lambda_mpc = if undo.mpc_rows > 0 {
            Some(lambda[undo.support_rows..].to_vec())
        } else {
            None
        };
        Ok((lambda_support, lambda_mpc))
    }
    /// Returns the ascending full-space DOF index for each surviving master DOF in `token`.
    pub fn master_to_full_dofs(token: &UndoToken) -> Option<Vec<usize>> {
        let undo = extract_mpc_undo(token).ok()?;
        let mut is_slave = vec![false; undo.full_dim];
        for &s in &undo.slave_cols {
            if s < undo.full_dim {
                is_slave[s] = true;
            }
        }
        let mut out = Vec::with_capacity(undo.master_dim);
        for d in 0..undo.full_dim {
            if !is_slave[d] {
                out.push(d);
            }
        }
        Some(out)
    }

    /// Applies the exact nullspace congruence `A_red = P_full^T A P_full` to a secondary
    /// matrix `A` (such as mass `M` or geometric stiffness `K_g`), preserving `MatrixStorage`.
    pub fn transform_matrix(
        &self,
        matrix: &CscMatrix,
        token: &UndoToken,
    ) -> KernelResult<CscMatrix> {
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
        let undo = extract_mpc_undo(token)?;
        let n = undo.full_dim;
        if matrix.nrows() != n || matrix.ncols() != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "EliminationConstraintPass::transform_matrix dimension mismatch: {}x{}, expected {}x{}",
                    matrix.nrows(),
                    matrix.ncols(),
                    n,
                    n
                ),
            ));
        }
        if undo.support_rows + undo.mpc_rows == 0 {
            return Ok(matrix.clone());
        }
        let storage = matrix.storage();
        let mut triplets = Vec::new();
        for col in 0..n {
            for idx in matrix.col_ptrs()[col]..matrix.col_ptrs()[col + 1] {
                let row = matrix.row_indices()[idx];
                let val = matrix.values()[idx];
                if val == 0.0 {
                    continue;
                }
                let mut emit = |r: usize, c: usize, v: f64| {
                    for &(a, pa) in &undo.p_rows[r] {
                        for &(b, pb) in &undo.p_rows[c] {
                            let prod = pa * v * pb;
                            if prod == 0.0 {
                                continue;
                            }
                            match storage {
                                MatrixStorage::General => triplets.push((a, b, prod)),
                                MatrixStorage::SymmetricLower => {
                                    if a >= b {
                                        triplets.push((a, b, prod));
                                    }
                                }
                                MatrixStorage::SymmetricUpper => {
                                    if a <= b {
                                        triplets.push((a, b, prod));
                                    }
                                }
                            }
                        }
                    }
                };
                emit(row, col, val);
                if storage != MatrixStorage::General && row != col {
                    emit(col, row, val);
                }
            }
        }
        CscMatrix::from_triplets(undo.master_dim, undo.master_dim, storage, &triplets)
    }

    /// Applies the exact nullspace projection `v_red = P_full^T v` to a full-space vector `v`
    /// (for homogeneous constraints `g = 0`, matching `transform_matrix`).
    pub fn transform_vector(&self, v: &[f64], token: &UndoToken) -> KernelResult<Vec<f64>> {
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
        let undo = extract_mpc_undo(token)?;
        if v.len() != undo.full_dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "EliminationConstraintPass::transform_vector length mismatch: {}, expected {}",
                    v.len(),
                    undo.full_dim
                ),
            ));
        }
        if undo.support_rows + undo.mpc_rows == 0 {
            return Ok(v.to_vec());
        }
        let mut out = vec![0.0_f64; undo.master_dim];
        for (r, &vr) in v.iter().enumerate() {
            if vr == 0.0 {
                continue;
            }
            for &(a, pa) in &undo.p_rows[r] {
                out[a] += pa * vr;
            }
        }
        Ok(out)
    }
}

fn extract_mpc_undo(token: &UndoToken) -> KernelResult<&EliminationMpcUndo> {
    match &token.payload {
        UndoPayload::Custom(any) => any.downcast_ref::<EliminationMpcUndo>().ok_or_else(|| {
            domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                "UndoToken Custom payload does not match EliminationConstraintPass",
            )
        }),
        _ => Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::UndoTokenMismatch,
            "UndoToken does not carry EliminationConstraintPass payload",
        )),
    }
}

impl SystemPass for EliminationConstraintPass {
    fn id(&self) -> &str {
        CONSTRAINT_ELIMINATION_MPC_ID
    }

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
        if sys.matrix.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!(
                    "EliminationConstraintPass supports CPU only, got {:?}",
                    sys.matrix.device()
                ),
            ));
        }
        if sys.properties.device != sys.matrix.device() {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::DEVICE_MISMATCH,
                format!(
                    "ReducedSystem properties device {:?} != matrix device {:?}",
                    sys.properties.device,
                    sys.matrix.device()
                ),
            ));
        }
        let n = sys.matrix.nrows();
        if sys.matrix.ncols() != n || sys.rhs.len() != n || sys.active_dof_count != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "Inconsistent ReducedSystem dimensions: {}x{}, rhs {}, active {}",
                    n,
                    sys.matrix.ncols(),
                    sys.rhs.len(),
                    sys.active_dof_count
                ),
            ));
        }
        validate_finite_matrix_and_rhs(&sys.matrix, &sys.rhs)?;

        let support_rows = self.support.as_ref().map(|(_, g)| g.len()).unwrap_or(0);
        let mpc_rows = self.mpc.as_ref().map(|(_, g)| g.len()).unwrap_or(0);
        let m = support_rows + mpc_rows;

        if m == 0 {
            let p_rows: Vec<Vec<(usize, f64)>> = (0..n).map(|i| vec![(i, 1.0)]).collect();
            let undo = EliminationMpcUndo {
                full_dim: n,
                master_dim: n,
                support_rows: 0,
                mpc_rows: 0,
                p_rows,
                u0: vec![0.0; n],
                slave_cols: Vec::new(),
                c_s_inv_rows: Vec::new(),
            };
            let token = UndoToken {
                pass_id: self.id().to_string(),
                before_versions: sys.versions,
                after_versions: sys.versions,
                subcase_id: sys.subcase_id,
                payload: UndoPayload::Custom(Arc::new(undo)),
            };
            return Ok((sys, token));
        }

        if m > n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::SingularConstraint,
                format!(
                    "Overconstrained system: {} constraint rows exceed {} DOFs",
                    m, n
                ),
            ));
        }

        // Extract sparse row lists of C = [C_s; C_m] and RHS g = [g_s; g_m].
        // Decompose the constraint bipartite graph (rows <-> active columns) into connected
        // components so independent 1x1 SPCs and small RBE2/RBE3 clusters are eliminated in
        // O(sum(m_c^2 * k_c)) time and O(nnz(C)) memory instead of O(m^2 * n) dense RREF.
        let mut c_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        let mut g_all = vec![0.0_f64; m];

        let mut copy_block = |c: &CscMatrix, g: &[f64], row_offset: usize| -> KernelResult<()> {
            if c.ncols() != n {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Constraint matrix ncols {} != system dim {}", c.ncols(), n),
                ));
            }
            for col in 0..c.ncols() {
                for idx in c.col_ptrs()[col]..c.col_ptrs()[col + 1] {
                    let r = row_offset + c.row_indices()[idx];
                    let v = c.values()[idx];
                    if v != 0.0 {
                        if let Some(last) = c_rows[r].last_mut() {
                            if last.0 == col {
                                last.1 += v;
                                continue;
                            }
                        }
                        c_rows[r].push((col, v));
                    }
                }
            }
            for (local_r, &rhs_val) in g.iter().enumerate() {
                g_all[row_offset + local_r] = rhs_val;
            }
            Ok(())
        };

        if let Some((cs, gs)) = &self.support {
            copy_block(cs, gs, 0)?;
        }
        if let Some((cm, gm)) = &self.mpc {
            copy_block(cm, gm, support_rows)?;
        }

        let mut row_norms = vec![0.0_f64; m];
        let mut col_to_rows: std::collections::HashMap<usize, Vec<usize>> =
            std::collections::HashMap::new();
        for r in 0..m {
            c_rows[r].retain(|&(_, v)| v != 0.0);
            let norm = c_rows[r]
                .iter()
                .map(|&(_, v)| v * v)
                .sum::<f64>()
                .sqrt();
            if norm <= self.pivot_tol {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::SingularConstraint,
                    format!("Zero or near-zero constraint row {} (norm = {})", r, norm),
                )
                .with_context_usize("row", r));
            }
            row_norms[r] = norm;
            for &(col, _) in &c_rows[r] {
                col_to_rows.entry(col).or_default().push(r);
            }
        }

        // Partition rows into connected components via deterministic BFS.
        let mut row_visited = vec![false; m];
        let mut is_slave = vec![false; n];
        let mut slave_cols = Vec::with_capacity(m);
        let mut u0 = vec![0.0_f64; n];
        // Store raw slave relations in full-space column indices before mapping to master indices:
        // (slave_col, Vec<(master_full_col, coeff)>)
        let mut raw_slave_relations: Vec<(usize, Vec<(usize, f64)>)> = Vec::with_capacity(m);
        let mut c_s_inv_rows: Vec<Vec<(usize, f64)>> = Vec::with_capacity(m);

        let mut queue = std::collections::VecDeque::new();
        for start_r in 0..m {
            if row_visited[start_r] {
                continue;
            }
            // Fast path: isolated single-term row (covers almost all SPCs in O(1)).
            if c_rows[start_r].len() == 1 {
                let (col, coeff) = c_rows[start_r][0];
                if col_to_rows.get(&col).map(|v| v.len()).unwrap_or(0) == 1 {
                    row_visited[start_r] = true;
                    is_slave[col] = true;
                    slave_cols.push(col);
                    u0[col] = g_all[start_r] / coeff;
                    raw_slave_relations.push((col, Vec::new()));
                    c_s_inv_rows.push(vec![(start_r, 1.0 / coeff)]);
                    continue;
                }
            }

            // General connected component BFS.
            let mut comp_rows = Vec::new();
            let mut comp_cols_set = BTreeSet::new();
            row_visited[start_r] = true;
            queue.push_back(start_r);
            while let Some(r) = queue.pop_front() {
                comp_rows.push(r);
                for &(col, _) in &c_rows[r] {
                    if comp_cols_set.insert(col) {
                        if let Some(nbrs) = col_to_rows.get(&col) {
                            for &nr in nbrs {
                                if !row_visited[nr] {
                                    row_visited[nr] = true;
                                    queue.push_back(nr);
                                }
                            }
                        }
                    }
                }
            }
            comp_rows.sort_unstable();
            let comp_cols: Vec<usize> = comp_cols_set.into_iter().collect();
            let mc = comp_rows.len();
            let nc = comp_cols.len();

            if mc > nc {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::SingularConstraint,
                    format!(
                        "Overconstrained constraint component: {} equations on {} active DOFs",
                        mc, nc
                    ),
                )
                .with_context_usize("component_rows", mc)
                .with_context_usize("component_cols", nc));
            }

            let mut col_to_local: std::collections::HashMap<usize, usize> =
                std::collections::HashMap::with_capacity(nc);
            for (lc, &fc) in comp_cols.iter().enumerate() {
                col_to_local.insert(fc, lc);
            }

            // Dense complete-pivoting Gauss-Jordan on this tiny component: mc x (nc + 1 + mc).
            let stride = nc + 1 + mc;
            let mut aug = vec![0.0_f64; mc * stride];
            let mut comp_norms = vec![0.0_f64; mc];
            for (lr, &orig_r) in comp_rows.iter().enumerate() {
                for &(fc, v) in &c_rows[orig_r] {
                    let lc = col_to_local[&fc];
                    aug[lr * stride + lc] = v;
                }
                aug[lr * stride + nc] = g_all[orig_r];
                aug[lr * stride + nc + 1 + lr] = 1.0;
                comp_norms[lr] = row_norms[orig_r];
            }

            let mut local_slave_cols = vec![0usize; mc];
            let mut local_is_slave = vec![false; nc];
            for step in 0..mc {
                let mut best_r = step;
                let mut best_c = 0usize;
                let mut best_abs = 0.0_f64;
                for r in step..mc {
                    for c in 0..nc {
                        if !local_is_slave[c] {
                            let a = aug[r * stride + c].abs();
                            if a > best_abs {
                                best_abs = a;
                                best_r = r;
                                best_c = c;
                            }
                        }
                    }
                }

                let scale = comp_norms[best_r].max(1.0);
                if best_abs <= self.pivot_tol * scale {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::SingularConstraint,
                        format!(
                            "Duplicate or linearly dependent constraint equation detected at elimination step {} (max pivot = {})",
                            slave_cols.len() + step,
                            best_abs
                        ),
                    )
                    .with_context_usize("step", slave_cols.len() + step)
                    .with_context_f64("pivot", best_abs));
                }

                if best_r != step {
                    for col in 0..stride {
                        aug.swap(step * stride + col, best_r * stride + col);
                    }
                    comp_norms.swap(step, best_r);
                }

                local_slave_cols[step] = best_c;
                local_is_slave[best_c] = true;

                let pivot = aug[step * stride + best_c];
                for col in 0..stride {
                    aug[step * stride + col] /= pivot;
                }

                for r in 0..mc {
                    if r == step {
                        continue;
                    }
                    let factor = aug[r * stride + best_c];
                    if factor != 0.0 {
                        for col in 0..stride {
                            let v = aug[step * stride + col];
                            aug[r * stride + col] -= factor * v;
                        }
                    }
                }
            }

            for s_row in 0..mc {
                let s_local = local_slave_cols[s_row];
                let s_full = comp_cols[s_local];
                is_slave[s_full] = true;
                slave_cols.push(s_full);
                u0[s_full] = aug[s_row * stride + nc];

                let mut rel = Vec::new();
                for (lc, &fc) in comp_cols.iter().enumerate() {
                    if !local_is_slave[lc] {
                        let t_val = -aug[s_row * stride + lc];
                        if t_val.abs() > 1e-15 {
                            rel.push((fc, t_val));
                        }
                    }
                }
                raw_slave_relations.push((s_full, rel));

                let mut w_row = Vec::new();
                for (lr, &orig_r) in comp_rows.iter().enumerate() {
                    let w_val = aug[s_row * stride + nc + 1 + lr];
                    if w_val.abs() > 1e-18 {
                        w_row.push((orig_r, w_val));
                    }
                }
                c_s_inv_rows.push(w_row);
            }
        }

        // Partition master DOFs in ascending order and build O(1) lookup full_col -> master_idx.
        let mut master_cols = Vec::with_capacity(n - m);
        let mut full_to_master = vec![usize::MAX; n];
        for c in 0..n {
            if !is_slave[c] {
                let m_idx = master_cols.len();
                full_to_master[c] = m_idx;
                master_cols.push(c);
            }
        }
        let n_master = master_cols.len();

        // Build sparse P_full rows (`u = P_full u_M + u_0`).
        let mut p_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (m_idx, &col) in master_cols.iter().enumerate() {
            p_rows[col].push((m_idx, 1.0));
        }
        for (s_col, rel) in raw_slave_relations {
            for (m_full, t_val) in rel {
                let m_idx = full_to_master[m_full];
                debug_assert!(m_idx != usize::MAX);
                p_rows[s_col].push((m_idx, t_val));
            }
        }

        // Compute f_red = P_full^T (f - K u_0).
        let mut k_u0 = vec![0.0_f64; n];
        sys.matrix.spmv(&u0, &mut k_u0)?;
        let mut rhs_red = vec![0.0_f64; n_master];
        for i in 0..n {
            let diff = sys.rhs[i] - k_u0[i];
            if diff != 0.0 {
                for &(m_idx, coeff) in &p_rows[i] {
                    rhs_red[m_idx] += coeff * diff;
                }
            }
        }
        if rhs_red.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite reduced RHS after master-slave static condensation",
            ));
        }

        // Compute K_red = P_full^T K P_full preserving MatrixStorage.
        let storage = sys.matrix.storage();
        let mut triplets = Vec::new();
        for col in 0..n {
            for idx in sys.matrix.col_ptrs()[col]..sys.matrix.col_ptrs()[col + 1] {
                let row = sys.matrix.row_indices()[idx];
                let val = sys.matrix.values()[idx];
                if val == 0.0 {
                    continue;
                }
                let mut emit = |r: usize, c: usize, v: f64| {
                    for &(a, pa) in &p_rows[r] {
                        for &(b, pb) in &p_rows[c] {
                            let prod = pa * v * pb;
                            if prod == 0.0 {
                                continue;
                            }
                            match storage {
                                MatrixStorage::General => triplets.push((a, b, prod)),
                                MatrixStorage::SymmetricLower => {
                                    if a >= b {
                                        triplets.push((a, b, prod));
                                    }
                                }
                                MatrixStorage::SymmetricUpper => {
                                    if a <= b {
                                        triplets.push((a, b, prod));
                                    }
                                }
                            }
                        }
                    }
                };
                emit(row, col, val);
                if storage != MatrixStorage::General && row != col {
                    emit(col, row, val);
                }
            }
        }

        let k_red = CscMatrix::from_triplets(n_master, n_master, storage, &triplets)?;
        let before_versions = sys.versions;
        let after_versions = before_versions.bump_dof_layout().bump_rhs_only();

        let mut properties = sys.properties;
        properties.dim = Some((n_master, n_master));
        properties.storage = storage;

        let undo = EliminationMpcUndo {
            full_dim: n,
            master_dim: n_master,
            support_rows,
            mpc_rows,
            p_rows,
            u0,
            slave_cols,
            c_s_inv_rows,
        };

        let reduced = ReducedSystem {
            versions: after_versions,
            subcase_id: sys.subcase_id,
            matrix: k_red,
            rhs: rhs_red,
            properties,
            active_dof_count: n_master,
        };

        let token = UndoToken {
            pass_id: self.id().to_string(),
            before_versions,
            after_versions,
            subcase_id: sys.subcase_id,
            payload: UndoPayload::Custom(Arc::new(undo)),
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
                format!("UndoToken version mismatch in '{}'", self.id()),
            ));
        }

        let undo = extract_mpc_undo(token)?;
        if sol.u.len() != undo.master_dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "Reduced solution length {} != master_dim {}",
                    sol.u.len(),
                    undo.master_dim
                ),
            ));
        }
        if sol.u.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite value in reduced solution during EliminationConstraintPass::backward",
            ));
        }

        let mut u_full = vec![0.0_f64; undo.full_dim];
        for i in 0..undo.full_dim {
            let mut val = undo.u0[i];
            for &(m_idx, coeff) in &undo.p_rows[i] {
                val += coeff * sol.u[m_idx];
            }
            if !val.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite recovered displacement at DOF {}", i),
                ));
            }
            u_full[i] = val;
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
